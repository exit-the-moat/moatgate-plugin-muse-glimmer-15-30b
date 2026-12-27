// SPDX-License-Identifier: Apache-2.0
// muse_rmsn_grp_dm.cpp: Multi-group parallel 104-core 23-bit IEEE FP32 RMSNorm [+ResidAdd [+PreNorm]]
// for M=64 (N_GROUPS=2, G_CORES=52, TPC=4) and M=128 (N_GROUPS=4, G_CORES=26, TPC=8).
// Each group owns 1 tile-row (32 rows) independently with 1-stage reduction to its group root!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t CB_X         = 0;   // bf16 (TPC tiles)
constexpr uint32_t CB_W         = 1;   // bf16 (TPC tiles)
constexpr uint32_t CB_RESID     = 2;   // bf16 (TPC tiles)
constexpr uint32_t CB_PRE_W     = 3;   // bf16 (TPC tiles)
constexpr uint32_t CB_PART      = 4;   // fp32 (1 tile)
constexpr uint32_t CB_GRP_G     = 5;   // fp32 (2 * G_CORES tiles, double-buf)
constexpr uint32_t CB_RSQRT_SRC = 8;   // fp32 (1 tile)
constexpr uint32_t CB_RSQRT     = 9;   // fp32 (2 tiles, double-buf)
constexpr uint32_t CB_XNW       = 10;  // fp32 (TPC tiles)
constexpr uint32_t CB_MID       = 11;  // fp32 (TPC tiles)
constexpr uint32_t CB_OUT       = 16;  // bf16 (TPC tiles)
constexpr uint32_t CB_OUT2      = 17;  // bf16 (TPC tiles)

constexpr uint32_t TB     = 2048u;
constexpr uint32_t TB_F32 = 4096u;
constexpr uint32_t HT     = 208u;

FORCE_INLINE uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return (noc_index == 1)
        ? get_noc_multicast_addr(x1, y1, x0, y0, addr)
        : get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t G_CORES   = get_compile_time_arg_val(1);
    constexpr uint32_t TPC       = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_W     = get_compile_time_arg_val(3);
    constexpr uint32_t HAS_RESID = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_PRE   = get_compile_time_arg_val(5);
    constexpr uint32_t TB_X      = get_compile_time_arg_val(6);
    constexpr uint32_t TB_O1     = get_compile_time_arg_val(7);
    constexpr uint32_t TB_O2     = get_compile_time_arg_val(8);
    constexpr auto x_a    = TensorAccessorArgs<9>();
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

    // Per-core args:
    // 0: tm (group id), 1: local_id (0..G_CORES-1), 2: rt_x, 3: rt_y, 4: n_rects
    // 5..5+5*n_rects-1: [x0, y0, x1, y1, nd]
    const uint32_t tm       = get_arg_val<uint32_t>(0);
    const uint32_t lid      = get_arg_val<uint32_t>(1);
    const uint32_t rt_x     = get_arg_val<uint32_t>(2);
    const uint32_t rt_y     = get_arg_val<uint32_t>(3);
    const uint32_t n_rects  = get_arg_val<uint32_t>(4);
    const bool is_root = (lid == 0u);
    const uint32_t t0 = lid * TPC;
    const uint32_t row_off = tm * HT;

    if constexpr (IS_WRITER == 0) {
        const auto xT = TensorAccessor(x_a, x_addr, TB_X);
        cb_reserve_back(CB_X, TPC);
        const uint32_t px = get_write_ptr(CB_X);
        for (uint32_t k = 0u; k < TPC; ++k) {
            noc_async_read(xT.get_noc_addr(row_off + t0 + k), px + k * TB_X, TB_X);
        }
        if constexpr (HAS_W) {
            const auto wT = TensorAccessor(w_a, w_addr, TB);
            cb_reserve_back(CB_W, TPC);
            const uint32_t pw = get_write_ptr(CB_W);
            for (uint32_t k = 0u; k < TPC; ++k) {
                noc_async_read(wT.get_noc_addr(t0 + k), pw + k * TB, TB);
            }
        }
        if constexpr (HAS_RESID) {
            const auto rT = TensorAccessor(res_a, res_addr, TB);
            cb_reserve_back(CB_RESID, TPC);
            const uint32_t pr = get_write_ptr(CB_RESID);
            for (uint32_t k = 0u; k < TPC; ++k) {
                noc_async_read(rT.get_noc_addr(row_off + t0 + k), pr + k * TB, TB);
            }
        }
        if constexpr (HAS_PRE) {
            const auto pwT = TensorAccessor(pw_a, pw_addr, TB);
            cb_reserve_back(CB_PRE_W, TPC);
            const uint32_t ppw = get_write_ptr(CB_PRE_W);
            for (uint32_t k = 0u; k < TPC; ++k) {
                noc_async_read(pwT.get_noc_addr(t0 + k), ppw + k * TB, TB);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_X, TPC);
        if constexpr (HAS_W) cb_push_back(CB_W, TPC);
        if constexpr (HAS_RESID) cb_push_back(CB_RESID, TPC);
        if constexpr (HAS_PRE) cb_push_back(CB_PRE_W, TPC);
    } else {
        const auto outT  = TensorAccessor(out_a, out_addr, TB_O1);
        const auto out2T = TensorAccessor(out2_a, out2_addr, TB_O2);
        const uint32_t sem_arr_addr = get_semaphore(0);
        const uint32_t sem_rsq_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr_addr);
        volatile tt_l1_ptr uint32_t* sem_rsq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rsq_addr);

        const uint32_t g_base   = get_write_ptr(CB_GRP_G);
        const uint32_t rsq_base = get_write_ptr(CB_RSQRT);

        auto do_reduce_bcast = [&](uint32_t p_idx) __attribute__((always_inline)) {
            const uint32_t slot = p_idx & 1u;
            if (is_root) cb_reserve_back(CB_GRP_G, G_CORES);
            cb_wait_front(CB_PART, 1);
            noc_async_write(
                get_read_ptr(CB_PART),
                get_noc_addr(rt_x, rt_y, g_base + (slot * G_CORES + lid) * TB_F32),
                TB_F32);
            noc_async_write_barrier();
            cb_pop_front(CB_PART, 1);

            if (!is_root) {
                noc_semaphore_inc(get_noc_addr(rt_x, rt_y, sem_arr_addr), 1u);
                cb_reserve_back(CB_RSQRT, 1);
                noc_semaphore_wait_min(sem_rsq, p_idx + 1u);
                cb_push_back(CB_RSQRT, 1);
            } else {
                noc_semaphore_wait_min(sem_arr, (G_CORES - 1u) * (p_idx + 1u));
                cb_push_back(CB_GRP_G, G_CORES);

                cb_wait_front(CB_RSQRT_SRC, 1);
                const uint32_t p_rsq = get_read_ptr(CB_RSQRT_SRC);
                cb_reserve_back(CB_RSQRT, 1);
                const uint32_t rsq_dst = rsq_base + slot * TB_F32;
                noc_async_write(p_rsq, get_noc_addr(rt_x, rt_y, rsq_dst), TB_F32);
                for (uint32_t r = 0u; r < n_rects; ++r) {
                    const uint32_t b = 5u + r * 5u;
                    const uint32_t x0 = get_arg_val<uint32_t>(b + 0u);
                    const uint32_t y0 = get_arg_val<uint32_t>(b + 1u);
                    const uint32_t x1 = get_arg_val<uint32_t>(b + 2u);
                    const uint32_t y1 = get_arg_val<uint32_t>(b + 3u);
                    const uint32_t nd = get_arg_val<uint32_t>(b + 4u);
                    if (nd > 0u) {
                        noc_async_write_multicast(p_rsq, mcast_rect_addr(x0, y0, x1, y1, rsq_dst), TB_F32, nd);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(CB_RSQRT_SRC, 1);
                cb_push_back(CB_RSQRT, 1);

                *sem_rsq = p_idx + 1u;
                asm volatile("fence" ::: "memory");
                for (uint32_t r = 0u; r < n_rects; ++r) {
                    const uint32_t b = 5u + r * 5u;
                    const uint32_t x0 = get_arg_val<uint32_t>(b + 0u);
                    const uint32_t y0 = get_arg_val<uint32_t>(b + 1u);
                    const uint32_t x1 = get_arg_val<uint32_t>(b + 2u);
                    const uint32_t y1 = get_arg_val<uint32_t>(b + 3u);
                    const uint32_t nd = get_arg_val<uint32_t>(b + 4u);
                    if (nd > 0u) {
                        noc_semaphore_set_multicast(sem_rsq_addr, mcast_rect_addr(x0, y0, x1, y1, sem_rsq_addr), nd);
                    }
                }
                noc_async_write_barrier();
            }
        };

        do_reduce_bcast(0u);
        cb_wait_front(CB_OUT, TPC);
        const uint32_t po = get_read_ptr(CB_OUT);
        for (uint32_t k = 0u; k < TPC; ++k) {
            noc_async_write(po + k * TB_O1, outT.get_noc_addr(row_off + t0 + k), TB_O1);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, TPC);

        if constexpr (HAS_PRE) {
            do_reduce_bcast(1u);
            cb_wait_front(CB_OUT2, TPC);
            const uint32_t po2 = get_read_ptr(CB_OUT2);
            for (uint32_t k = 0u; k < TPC; ++k) {
                noc_async_write(po2 + k * TB_O2, out2T.get_noc_addr(row_off + t0 + k), TB_O2);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT2, TPC);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
