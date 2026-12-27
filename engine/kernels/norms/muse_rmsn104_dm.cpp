// SPDX-License-Identifier: Apache-2.0
// muse_rmsn104_dm.cpp: 104-core 23-bit IEEE FP32 RMSNorm / Fused PostNorm+ResidAdd / Fused PostNorm+ResidAdd+PreNorm
// DM kernel for Muse-Glimmer-1.5 (H=6656, HT=208 tiles -> 104 cores x 2 tiles/core, M=32*NT_M).
//
// Logical grid: (0,0)..(10,8) [99 cores, 11/row] + (0,9)..(4,9) [5 cores, row 9] = 104 cores.
// 2-stage reduction: 10 row leaders (0,y) sum row_cnt cores -> root (0,0) sums 10 row leaders
// -> physical horizontal-rect multicast of fp32 rsqrt tile to all 104 cores.
// Pass count per tile-row tm: 1 (MODE 0/1) or 2 (MODE 2: post-norm eps=1e-8 + resid, then pre-norm eps=1e-5).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t CB_X         = 0;   // bf16 (double-buf: 4 tiles)
constexpr uint32_t CB_W         = 1;   // bf16 (2 tiles)
constexpr uint32_t CB_RESID     = 2;   // bf16 (double-buf: 4 tiles)
constexpr uint32_t CB_PRE_W     = 3;   // bf16 (2 tiles)
constexpr uint32_t CB_PART      = 4;   // fp32 (1 tile)
constexpr uint32_t CB_ROW_G     = 5;   // fp32 (double-buf: 22 tiles = 2 * 11)
constexpr uint32_t CB_RSUM      = 6;   // fp32 (1 tile)
constexpr uint32_t CB_COL_G     = 7;   // fp32 (double-buf: 20 tiles = 2 * 10)
constexpr uint32_t CB_RSQRT_SRC = 8;   // fp32 (1 tile)
constexpr uint32_t CB_RSQRT     = 9;   // fp32 (double-buf: 2 tiles)
constexpr uint32_t CB_XNW       = 10;  // fp32 (2 tiles)
constexpr uint32_t CB_MID       = 11;  // fp32 (2 tiles)
constexpr uint32_t CB_OUT       = 16;  // bf16 (double-buf: 4 tiles)
constexpr uint32_t CB_OUT2      = 17;  // bf16 (double-buf: 4 tiles)

constexpr uint32_t TB      = 2048u;
constexpr uint32_t TB_F32  = 4096u;
constexpr uint32_t HT      = 208u;
constexpr uint32_t MAX_ROW = 11u;
constexpr uint32_t N_ROWS  = 10u;

FORCE_INLINE uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return (noc_index == 1)
        ? get_noc_multicast_addr(x1, y1, x0, y0, addr)
        : get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_W     = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_RESID = get_compile_time_arg_val(3);
    constexpr uint32_t HAS_PRE   = get_compile_time_arg_val(4);
    constexpr uint32_t TB_X      = get_compile_time_arg_val(5);
    constexpr uint32_t TB_O1     = get_compile_time_arg_val(6);
    constexpr uint32_t TB_O2     = get_compile_time_arg_val(7);
    constexpr auto x_a    = TensorAccessorArgs<8>();
    constexpr auto out_a  = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto w_a    = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();
    constexpr auto res_a  = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto pw_a   = TensorAccessorArgs<res_a.next_compile_time_args_offset()>();
    constexpr auto out2_a = TensorAccessorArgs<pw_a.next_compile_time_args_offset()>();

    // Common runtime args:
    // 0: x_addr, 1: out_addr, 2: w_addr, 3: res_addr, 4: pw_addr, 5: out2_addr
    // 6: rt_x, 7: rt_y, 8: n_rects
    // 9..9+6*n_rects-1: [x0, y0, x1, y1, n_dests, includes_root]
    const uint32_t x_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t res_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t pw_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t out2_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t rt_x      = get_common_arg_val<uint32_t>(6);
    const uint32_t rt_y      = get_common_arg_val<uint32_t>(7);
    const uint32_t n_rects   = get_common_arg_val<uint32_t>(8);

    // Per-core args: c, lx, ly, row_cnt, rl_x, rl_y
    const uint32_t c       = get_arg_val<uint32_t>(0);
    const uint32_t lx      = get_arg_val<uint32_t>(1);
    const uint32_t ly      = get_arg_val<uint32_t>(2);
    const uint32_t row_cnt = get_arg_val<uint32_t>(3);
    const uint32_t rl_x    = get_arg_val<uint32_t>(4);
    const uint32_t rl_y    = get_arg_val<uint32_t>(5);

    const uint32_t t0 = c * 2u;
    const uint32_t t1 = t0 + 1u;
    const bool is_rl   = (lx == 0u);
    const bool is_root = (c == 0u);

    if constexpr (IS_WRITER == 0) {
        const auto xT = TensorAccessor(x_a, x_addr, TB_X);

        // Read weight tiles once (broadcasted [1,1,32,6656] bf16 TILE -> 2 tiles/core)
        if constexpr (HAS_W) {
            const auto wT = TensorAccessor(w_a, w_addr, TB);
            cb_reserve_back(CB_W, 2);
            const uint32_t pw = get_write_ptr(CB_W);
            noc_async_read(wT.get_noc_addr(t0), pw, TB);
            noc_async_read(wT.get_noc_addr(t1), pw + TB, TB);
        }
        if constexpr (HAS_PRE) {
            const auto pwT = TensorAccessor(pw_a, pw_addr, TB);
            cb_reserve_back(CB_PRE_W, 2);
            const uint32_t ppw = get_write_ptr(CB_PRE_W);
            noc_async_read(pwT.get_noc_addr(t0), ppw, TB);
            noc_async_read(pwT.get_noc_addr(t1), ppw + TB, TB);
        }

        // Prefetch tile-row 0 of X (and RESID)
        const uint32_t res_en = HAS_RESID;
        const auto resT = TensorAccessor(res_a, res_addr, TB);
        cb_reserve_back(CB_X, 2);
        const uint32_t px0 = get_write_ptr(CB_X);
        noc_async_read(xT.get_noc_addr(t0), px0, TB_X);
        noc_async_read(xT.get_noc_addr(t1), px0 + TB_X, TB_X);
        if constexpr (HAS_RESID) {
            cb_reserve_back(CB_RESID, 2);
            const uint32_t pr0 = get_write_ptr(CB_RESID);
            noc_async_read(resT.get_noc_addr(t0), pr0, TB);
            noc_async_read(resT.get_noc_addr(t1), pr0 + TB, TB);
        }
        noc_async_read_barrier();
        if constexpr (HAS_W) cb_push_back(CB_W, 2);
        if constexpr (HAS_PRE) cb_push_back(CB_PRE_W, 2);
        cb_push_back(CB_X, 2);
        if constexpr (HAS_RESID) cb_push_back(CB_RESID, 2);

        // Stream remaining tile-rows 1..NT_M-1
        for (uint32_t tm = 1u; tm < NT_M; ++tm) {
            const uint32_t row_off = tm * HT;
            cb_reserve_back(CB_X, 2);
            const uint32_t px = get_write_ptr(CB_X);
            noc_async_read(xT.get_noc_addr(row_off + t0), px, TB_X);
            noc_async_read(xT.get_noc_addr(row_off + t1), px + TB_X, TB_X);
            if constexpr (HAS_RESID) {
                cb_reserve_back(CB_RESID, 2);
                const uint32_t pr = get_write_ptr(CB_RESID);
                noc_async_read(resT.get_noc_addr(row_off + t0), pr, TB);
                noc_async_read(resT.get_noc_addr(row_off + t1), pr + TB, TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, 2);
            if constexpr (HAS_RESID) cb_push_back(CB_RESID, 2);
        }
        (void)res_en;
    } else {
        const auto outT = TensorAccessor(out_a, out_addr, TB_O1);
        const auto out2T = TensorAccessor(out2_a, out2_addr, TB_O2);

        const uint32_t sem_row_addr = get_semaphore(0);
        const uint32_t sem_col_addr = get_semaphore(1);
        const uint32_t sem_rsq_addr = get_semaphore(2);
        volatile tt_l1_ptr uint32_t* sem_row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_row_addr);
        volatile tt_l1_ptr uint32_t* sem_col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_col_addr);
        volatile tt_l1_ptr uint32_t* sem_rsq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rsq_addr);

        const uint32_t row_g_base = get_write_ptr(CB_ROW_G);
        const uint32_t col_g_base = get_write_ptr(CB_COL_G);
        const uint32_t rsq_base   = get_write_ptr(CB_RSQRT);

        constexpr uint32_t N_PASS = HAS_PRE ? 2u : 1u;
        uint32_t pass_idx = 0u;

        auto do_reduce_bcast = [&](uint32_t p_idx) __attribute__((always_inline)) {
            const uint32_t slot = p_idx & 1u;
            if (is_rl) {
                cb_reserve_back(CB_ROW_G, MAX_ROW);
            }
            cb_wait_front(CB_PART, 1);
            noc_async_write(
                get_read_ptr(CB_PART),
                get_noc_addr(rl_x, rl_y, row_g_base + (slot * MAX_ROW + lx) * TB_F32),
                TB_F32);
            noc_async_write_barrier();
            cb_pop_front(CB_PART, 1);

            if (!is_rl) {
                noc_semaphore_inc(get_noc_addr(rl_x, rl_y, sem_row_addr), 1u);
            } else {
                if (row_cnt > 1u) {
                    noc_semaphore_wait_min(sem_row, (row_cnt - 1u) * (p_idx + 1u));
                }
                cb_push_back(CB_ROW_G, MAX_ROW);

                if (is_root) {
                    cb_reserve_back(CB_COL_G, N_ROWS);
                }
                cb_wait_front(CB_RSUM, 1);
                noc_async_write(
                    get_read_ptr(CB_RSUM),
                    get_noc_addr(rt_x, rt_y, col_g_base + (slot * N_ROWS + ly) * TB_F32),
                    TB_F32);
                noc_async_write_barrier();
                cb_pop_front(CB_RSUM, 1);

                if (!is_root) {
                    noc_semaphore_inc(get_noc_addr(rt_x, rt_y, sem_col_addr), 1u);
                } else {
                    noc_semaphore_wait_min(sem_col, (N_ROWS - 1u) * (p_idx + 1u));
                    cb_push_back(CB_COL_G, N_ROWS);
                }
            }

            if (is_root) {
                cb_wait_front(CB_RSQRT_SRC, 1);
                const uint32_t p_rsq = get_read_ptr(CB_RSQRT_SRC);
                cb_reserve_back(CB_RSQRT, 1);
                const uint32_t rsq_dst = rsq_base + slot * TB_F32;
                noc_async_write(p_rsq, get_noc_addr(rt_x, rt_y, rsq_dst), TB_F32);
                for (uint32_t r = 0u; r < n_rects; ++r) {
                    const uint32_t base = 9u + r * 6u;
                    const uint32_t x0 = get_common_arg_val<uint32_t>(base + 0u);
                    const uint32_t y0 = get_common_arg_val<uint32_t>(base + 1u);
                    const uint32_t x1 = get_common_arg_val<uint32_t>(base + 2u);
                    const uint32_t y1 = get_common_arg_val<uint32_t>(base + 3u);
                    const uint32_t nd = get_common_arg_val<uint32_t>(base + 4u);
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
                    const uint32_t base = 9u + r * 6u;
                    const uint32_t x0 = get_common_arg_val<uint32_t>(base + 0u);
                    const uint32_t y0 = get_common_arg_val<uint32_t>(base + 1u);
                    const uint32_t x1 = get_common_arg_val<uint32_t>(base + 2u);
                    const uint32_t y1 = get_common_arg_val<uint32_t>(base + 3u);
                    const uint32_t nd = get_common_arg_val<uint32_t>(base + 4u);
                    if (nd > 0u) {
                        noc_semaphore_set_multicast(sem_rsq_addr, mcast_rect_addr(x0, y0, x1, y1, sem_rsq_addr), nd);
                    }
                }
                noc_async_write_barrier();
            } else {
                cb_reserve_back(CB_RSQRT, 1);
                noc_semaphore_wait_min(sem_rsq, p_idx + 1u);
                cb_push_back(CB_RSQRT, 1);
            }
        };

        for (uint32_t tm = 0u; tm < NT_M; ++tm) {
            const uint32_t row_off = tm * HT;
            do_reduce_bcast(pass_idx++);

            cb_wait_front(CB_OUT, 2);
            const uint32_t po = get_read_ptr(CB_OUT);
            noc_async_write(po,         outT.get_noc_addr(row_off + t0), TB_O1);
            noc_async_write(po + TB_O1, outT.get_noc_addr(row_off + t1), TB_O1);
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 2);

            if constexpr (HAS_PRE) {
                do_reduce_bcast(pass_idx++);
                cb_wait_front(CB_OUT2, 2);
                const uint32_t po2 = get_read_ptr(CB_OUT2);
                noc_async_write(po2,         out2T.get_noc_addr(row_off + t0), TB_O2);
                noc_async_write(po2 + TB_O2, out2T.get_noc_addr(row_off + t1), TB_O2);
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT2, 2);
            }
        }
        (void)N_PASS;
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
