// SPDX-License-Identifier: Apache-2.0
// muse_rmsn_rowpar_dm.cpp: Zero-barrier 1-core-per-tile-row L1-resident 23-bit IEEE FP32 RMSNorm
// for prefill (M >= 512, H=6656, HT=208 tiles). Chunked by CH=8 (26 chunks = 208 tiles).
// Zero cross-core NOC, zero semaphores, zero DRAM re-reads for X/RESID/MID!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t CB_X     = 0;   // bf16 (208 tiles, L1 resident)
constexpr uint32_t CB_W     = 1;   // bf16 (16 tiles = 2*8 double-buf stream)
constexpr uint32_t CB_RESID = 2;   // bf16 (208 tiles, L1 resident)
constexpr uint32_t CB_PRE_W = 3;   // bf16 (16 tiles = 2*8 double-buf stream)
constexpr uint32_t CB_RSQRT = 9;   // fp32 (1 tile)
constexpr uint32_t CB_MID   = 11;  // bf16 (208 tiles, L1 resident when HAS_PRE)
constexpr uint32_t CB_OUT   = 16;  // bf16 (16 tiles = 2*8 double-buf stream)
constexpr uint32_t CB_OUT2  = 17;  // bf16 (16 tiles = 2*8 double-buf stream)

constexpr uint32_t TB = 2048u;
constexpr uint32_t HT = 208u;
constexpr uint32_t CH = 8u;
constexpr uint32_t NCH = HT / CH;  // 26

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_W     = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_RESID = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_PRE   = get_compile_time_arg_val(3);
    constexpr uint32_t TB_X      = get_compile_time_arg_val(4);
    constexpr uint32_t TB_O1     = get_compile_time_arg_val(5);
    constexpr uint32_t TB_O2     = get_compile_time_arg_val(6);
    constexpr auto x_a    = TensorAccessorArgs<7>();
    constexpr auto out_a  = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto w_a    = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();
    constexpr auto res_a  = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto pw_a   = TensorAccessorArgs<res_a.next_compile_time_args_offset()>();
    constexpr auto out2_a = TensorAccessorArgs<pw_a.next_compile_time_args_offset()>();

    const uint32_t x_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t res_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t pw_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t out2_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t tm_start = get_arg_val<uint32_t>(0);
    const uint32_t tm_cnt   = get_arg_val<uint32_t>(1);

    if constexpr (IS_WRITER == 0) {
        const auto xT   = TensorAccessor(x_a, x_addr, TB_X);
        const auto wT   = TensorAccessor(w_a, w_addr, TB);
        const auto resT = TensorAccessor(res_a, res_addr, TB);
        const auto pwT  = TensorAccessor(pw_a, pw_addr, TB);

        for (uint32_t t = 0u; t < tm_cnt; ++t) {
            const uint32_t row_off = (tm_start + t) * HT;
            // Read full X (208 tiles) into L1
            cb_reserve_back(CB_X, HT);
            uint32_t px = get_write_ptr(CB_X);
            for (uint32_t k = 0u; k < HT; ++k) {
                noc_async_read(xT.get_noc_addr(row_off + k), px + k * TB_X, TB_X);
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, HT);

            // Read full RESID (208 tiles) into L1 (overlaps with compute sum_sq!)
            if constexpr (HAS_RESID) {
                cb_reserve_back(CB_RESID, HT);
                uint32_t pr = get_write_ptr(CB_RESID);
                for (uint32_t k = 0u; k < HT; ++k) {
                    noc_async_read(resT.get_noc_addr(row_off + k), pr + k * TB, TB);
                }
                noc_async_read_barrier();
                cb_push_back(CB_RESID, HT);
            }

            // Stream W in chunks of 8
            if constexpr (HAS_W) {
                for (uint32_t c = 0u; c < NCH; ++c) {
                    cb_reserve_back(CB_W, CH);
                    uint32_t pw = get_write_ptr(CB_W);
                    const uint32_t k0 = c * CH;
                    for (uint32_t j = 0u; j < CH; ++j) {
                        noc_async_read(wT.get_noc_addr(k0 + j), pw + j * TB, TB);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_W, CH);
                }
            }

            // Stream PRE_W in chunks of 8
            if constexpr (HAS_PRE) {
                for (uint32_t c = 0u; c < NCH; ++c) {
                    cb_reserve_back(CB_PRE_W, CH);
                    uint32_t ppw = get_write_ptr(CB_PRE_W);
                    const uint32_t k0 = c * CH;
                    for (uint32_t j = 0u; j < CH; ++j) {
                        noc_async_read(pwT.get_noc_addr(k0 + j), ppw + j * TB, TB);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_PRE_W, CH);
                }
            }
        }
    } else {
        const auto outT  = TensorAccessor(out_a, out_addr, TB_O1);
        const auto out2T = TensorAccessor(out2_a, out2_addr, TB_O2);

        for (uint32_t t = 0u; t < tm_cnt; ++t) {
            const uint32_t row_off = (tm_start + t) * HT;
            for (uint32_t c = 0u; c < NCH; ++c) {
                cb_wait_front(CB_OUT, CH);
                uint32_t po = get_read_ptr(CB_OUT);
                const uint32_t k0 = row_off + c * CH;
                for (uint32_t j = 0u; j < CH; ++j) {
                    noc_async_write(po + j * TB_O1, outT.get_noc_addr(k0 + j), TB_O1);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT, CH);
            }
            if constexpr (HAS_PRE) {
                for (uint32_t c = 0u; c < NCH; ++c) {
                    cb_wait_front(CB_OUT2, CH);
                    uint32_t po2 = get_read_ptr(CB_OUT2);
                    const uint32_t k0 = row_off + c * CH;
                    for (uint32_t j = 0u; j < CH; ++j) {
                        noc_async_write(po2 + j * TB_O2, out2T.get_noc_addr(k0 + j), TB_O2);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT2, CH);
                }
            }
        }
        noc_async_write_barrier();
    }
}
