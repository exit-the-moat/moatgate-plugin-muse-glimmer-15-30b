// SPDX-License-Identifier: Apache-2.0
// df2_muse_rmsn_dm.cpp: 104-core 2-tile/core 23-bit IEEE FP32 RMSNorm DM kernel for H=6656 (HT=208).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t NC           = 104u;
constexpr uint32_t HT           = 208u;
constexpr uint32_t ROW_MAX      = 11u;
constexpr uint32_t N_ROWS       = 10u;
constexpr uint32_t TB           = 2048u;
constexpr uint32_t TB_F32       = 4096u;

constexpr uint32_t CB_X         = 0;
constexpr uint32_t CB_NW        = 1;
constexpr uint32_t CB_PART      = 4;
constexpr uint32_t CB_ROW_G     = 5;
constexpr uint32_t CB_RSUM      = 6;
constexpr uint32_t CB_COL_G     = 7;
constexpr uint32_t CB_RSQRT_SRC = 8;
constexpr uint32_t CB_RSQRT     = 9;
constexpr uint32_t CB_XNW       = 10;
constexpr uint32_t CB_H_OUT     = 16;

FORCE_INLINE uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return (noc_index == 1)
        ? get_noc_multicast_addr(x1, y1, x0, y0, addr)
        : get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

FORCE_INLINE void bcast_nw_row0(uint32_t p_nw) {
    volatile tt_l1_ptr uint32_t* nf0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_nw);
    volatile tt_l1_ptr uint32_t* nf1 = nf0 + 128u;
    volatile tt_l1_ptr uint32_t* nf2 = nf0 + 256u;
    volatile tt_l1_ptr uint32_t* nf3 = nf0 + 384u;
    uint32_t w0[8], w1[8];
    #pragma GCC unroll 8
    for (uint32_t w = 0; w < 8u; ++w) {
        w0[w] = nf0[w];
        w1[w] = nf1[w];
    }
    for (uint32_t t = 0; t < 16u; ++t) {
        const uint32_t off = t * 8u;
        #pragma GCC unroll 8
        for (uint32_t w = 0; w < 8u; ++w) {
            nf0[off + w] = w0[w]; nf2[off + w] = w0[w];
            nf1[off + w] = w1[w]; nf3[off + w] = w1[w];
        }
    }
}

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(1);
    constexpr auto x_a  = TensorAccessorArgs<2>();
    constexpr auto nw_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto ho_a = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();

    const uint32_t x_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t nw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t ho_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t rt_x    = get_common_arg_val<uint32_t>(3);
    const uint32_t rt_y    = get_common_arg_val<uint32_t>(4);
    const uint32_t n_rects = get_common_arg_val<uint32_t>(5); // up to 4 rects at offset 6 + 5*r

    const uint32_t cid  = get_arg_val<uint32_t>(0);
    const uint32_t rl_x = get_arg_val<uint32_t>(1);
    const uint32_t rl_y = get_arg_val<uint32_t>(2);
    const uint32_t lx   = get_arg_val<uint32_t>(3);
    const uint32_t ly   = get_arg_val<uint32_t>(4);
    const uint32_t rlen = get_arg_val<uint32_t>(5);

    const uint32_t c0 = cid, c1 = cid + NC;
    const bool is_rl   = (lx == 0u);
    const bool is_root = (cid == 0u);

    if constexpr (IS_WRITER == 0) {
        const auto xx  = TensorAccessor(x_a,  x_addr,  TB);
        const auto nwT = TensorAccessor(nw_a, nw_addr, TB);

        cb_reserve_back(CB_NW, 2);
        const uint32_t p_nw = get_write_ptr(CB_NW);
        noc_async_read(nwT.get_noc_addr(c0), p_nw,      TB);
        noc_async_read(nwT.get_noc_addr(c1), p_nw + TB, TB);
        noc_async_read_barrier();
        invalidate_l1_cache();
        bcast_nw_row0(p_nw);
        bcast_nw_row0(p_nw + TB);
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_NW, 2);

        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            cb_reserve_back(CB_X, 2);
            const uint32_t px = get_write_ptr(CB_X);
            noc_async_read(xx.get_noc_addr(tm * HT + c0), px,      TB);
            noc_async_read(xx.get_noc_addr(tm * HT + c1), px + TB, TB);
            noc_async_read_barrier();
            cb_push_back(CB_X, 2);
        }
    } else {
        const auto hoT = TensorAccessor(ho_a, ho_addr, TB);
        const uint32_t sem_row_addr = get_semaphore(0);
        const uint32_t sem_col_addr = get_semaphore(1);
        const uint32_t sem_rsq_addr = get_semaphore(2);
        volatile tt_l1_ptr uint32_t* sem_row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_row_addr);
        volatile tt_l1_ptr uint32_t* sem_col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_col_addr);
        volatile tt_l1_ptr uint32_t* sem_rsq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rsq_addr);

        const uint32_t row_g_base = get_write_ptr(CB_ROW_G);
        const uint32_t col_g_base = get_write_ptr(CB_COL_G);
        const uint32_t rsq_base   = get_write_ptr(CB_RSQRT);

        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            const uint32_t slot = tm & 1u;
            if (is_rl) {
                cb_reserve_back(CB_ROW_G, ROW_MAX);
            }
            cb_wait_front(CB_PART, 1);
            noc_async_write(
                get_read_ptr(CB_PART),
                get_noc_addr(rl_x, rl_y, row_g_base + (slot * ROW_MAX + lx) * TB_F32),
                TB_F32);
            noc_async_write_barrier();
            cb_pop_front(CB_PART, 1);

            if (!is_rl) {
                noc_semaphore_inc(get_noc_addr(rl_x, rl_y, sem_row_addr), 1u);
            } else {
                noc_semaphore_wait_min(sem_row, (rlen - 1u) * (tm + 1u));
                cb_push_back(CB_ROW_G, ROW_MAX);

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
                    noc_semaphore_wait_min(sem_col, (N_ROWS - 1u) * (tm + 1u));
                    cb_push_back(CB_COL_G, N_ROWS);
                }
            }

            if (is_root) {
                cb_wait_front(CB_RSQRT_SRC, 1);
                const uint32_t p_rsq = get_read_ptr(CB_RSQRT_SRC);
                cb_reserve_back(CB_RSQRT, 1);
                const uint32_t rsq_dst = rsq_base + slot * TB_F32;
                noc_async_write(p_rsq, get_noc_addr(rt_x, rt_y, rsq_dst), TB_F32);
                for (uint32_t r = 0; r < n_rects; ++r) {
                    const uint32_t base = 6u + r * 5u;
                    const uint32_t xa = get_common_arg_val<uint32_t>(base + 0u);
                    const uint32_t ya = get_common_arg_val<uint32_t>(base + 1u);
                    const uint32_t xb = get_common_arg_val<uint32_t>(base + 2u);
                    const uint32_t yb = get_common_arg_val<uint32_t>(base + 3u);
                    const uint32_t nd = get_common_arg_val<uint32_t>(base + 4u);
                    if (nd > 0u) {
                        noc_async_write_multicast(p_rsq, mcast_rect_addr(xa, ya, xb, yb, rsq_dst), TB_F32, nd);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(CB_RSQRT_SRC, 1);
                cb_push_back(CB_RSQRT, 1);

                *sem_rsq = tm + 1u;
                asm volatile("fence" ::: "memory");
                for (uint32_t r = 0; r < n_rects; ++r) {
                    const uint32_t base = 6u + r * 5u;
                    const uint32_t xa = get_common_arg_val<uint32_t>(base + 0u);
                    const uint32_t ya = get_common_arg_val<uint32_t>(base + 1u);
                    const uint32_t xb = get_common_arg_val<uint32_t>(base + 2u);
                    const uint32_t yb = get_common_arg_val<uint32_t>(base + 3u);
                    const uint32_t nd = get_common_arg_val<uint32_t>(base + 4u);
                    if (nd > 0u) {
                        noc_semaphore_set_multicast(sem_rsq_addr, mcast_rect_addr(xa, ya, xb, yb, sem_rsq_addr), nd);
                    }
                }
                noc_async_write_barrier();
            } else {
                cb_reserve_back(CB_RSQRT, 1);
                noc_semaphore_wait_min(sem_rsq, tm + 1u);
                cb_push_back(CB_RSQRT, 1);
            }

            cb_wait_front(CB_H_OUT, 2);
            const uint32_t hp = get_read_ptr(CB_H_OUT);
            noc_async_write(hp,      hoT.get_noc_addr(tm * HT + c0), TB);
            noc_async_write(hp + TB, hoT.get_noc_addr(tm * HT + c1), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_H_OUT, 2);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
