// SPDX-License-Identifier: Apache-2.0
// bs2bf_dense_dm.cpp: 110-core on-device bsfp4 dense matrix decoder -> bfloat8_b TILE layout.
// TRANSPOSE_OUT=0: outputs standard [1, 1, K, N] TILE layout (page = kt * NT + nt) for ttnn.matmul(A, W_bf8).
// TRANSPOSE_OUT=1: outputs [1, 1, N, K] TILE layout (page = nt * KT + kt) for ttnn.matmul(A, W_bf8_T, transpose_b=True).
//
// CTAs: [ROLE, KT, NT, BT, SPG, GOFF, NC, TRANSPOSE_OUT] + acc(codes, scales, sel, out)
// Common RTAs: [codes_addr, scales_addr, sel_addr, out_addr]
// Per-core RTAs: [n0, nn]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_g = 3, cb_sel = 7, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE          = get_compile_time_arg_val(0);
    constexpr uint32_t KT            = get_compile_time_arg_val(1);
    constexpr uint32_t NT            = get_compile_time_arg_val(2);
    constexpr uint32_t BT            = get_compile_time_arg_val(3);
    constexpr uint32_t SPG           = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF          = get_compile_time_arg_val(5);
    constexpr uint32_t NC            = get_compile_time_arg_val(6);
    constexpr uint32_t TRANSPOSE_OUT = get_compile_time_arg_val(7);

    constexpr uint32_t NB      = KT / BT;
    constexpr uint32_t NSO     = (KT + 15) / 16;
    constexpr uint32_t WTB     = 1088;   // bfloat8_b tile bytes
    constexpr uint32_t BLK_B   = BT * 512;
    constexpr uint32_t CHUNK_T = 4;      // tiles pushed/drained per step

    constexpr auto c_a = TensorAccessorArgs<8>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();

    (void)NC;
    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t nn = get_arg_val<uint32_t>(1);
    if (nn == 0) return;

    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(0), BLK_B);
        CircularBuffer cw(cb_w);
        constexpr uint32_t BATCH = (NB >= 4) ? 4 : NB;
        constexpr uint32_t RB_B  = 16;  // cb_w holds 16 * BT tiles (32 KB)
        uint32_t w_blk = 0;
        for (uint32_t q = 0; q < nn; q++) {
            const uint32_t nt = n0 + q;
            const uint32_t page0 = nt * NB;
            uint32_t i0 = 0;
            while (i0 < NB) {
                uint32_t cnt = (NB - i0) < BATCH ? (NB - i0) : BATCH;
                const uint32_t rem = RB_B - (w_blk % RB_B);
                if (cnt > rem) cnt = rem;
                cw.reserve_back(cnt * BT);
                const uint32_t wp = cw.get_write_ptr();
                for (uint32_t b = 0; b < cnt; b++) {
                    noc_async_read(cc.get_noc_addr(page0 + i0 + b), wp + b * BLK_B, BLK_B);
                }
                noc_async_read_barrier();
                cw.push_back(cnt * BT);
                i0 += cnt;
                w_blk += cnt;
            }
        }
    } else {
        const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(1), SPG);
        const auto sl = TensorAccessor(l_a, get_common_arg_val<uint32_t>(2), 2048);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(3), WTB);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), co(cb_out);

        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) {
            noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        }
        noc_async_read_barrier();
        cl.push_back(16);

        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        // Prefetch first column's scales + g before draining outputs
        for (uint32_t q = 0; q < nn; q++) {
            const uint32_t nt = n0 + q;
            cs.reserve_back(NSO);
            cg.reserve_back(1);
            const uint32_t sp = cs.get_write_ptr();
            const uint64_t saddr = ss.get_noc_addr(nt);
            noc_async_read(saddr, sp, GOFF);
            noc_async_read(saddr + GOFF, cg.get_write_ptr(), 128);
            for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                const uint32_t len = (NSO * 1024 - z) < 512 ? (NSO * 1024 - z) : 512;
                noc_async_read(zeros, sp + z, len);
            }
            noc_async_read_barrier();
            cs.push_back(NSO);
            cg.push_back(1);

            // Drain current column's output tiles (overlaps with TRISC decoding chunks)
            for (uint32_t kt = 0; kt < KT; kt += CHUNK_T) {
                co.wait_front(CHUNK_T);
                const uint32_t rp = co.get_read_ptr();
                for (uint32_t i = 0; i < CHUNK_T; i++) {
                    const uint32_t pg = TRANSPOSE_OUT ? (nt * KT + kt + i) : ((kt + i) * NT + nt);
                    noc_async_write(rp + i * WTB, oo.get_noc_addr(pg), WTB);
                }
                noc_async_writes_flushed();
                co.pop_front(CHUNK_T);
            }
        }
        noc_async_write_barrier();
    }
}
