// SPDX-License-Identifier: Apache-2.0
// df2_muse_gconv_rmsn_dm.cpp: 104-core (10x9+5=104 inside 11x10) 2-tile/core fused
//   GroupedConv (SIDE=0 or 1) + [ResidualAdd] + 2-Stage 23-bit IEEE FP32 RMSNorm
// for Muse-Glimmer-1.5 DFlash2 (H=6656, HT=208, PT=13, BLOCK=16, TAPS=2, GS=16).
// Each core cid in 0..103 owns two H-tiles: c0 = cid, c1 = cid + 104.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 16u
#endif
#ifndef DF2_HT
#define DF2_HT 208u
#endif
#ifndef DF2_PT
#define DF2_PT 13u
#endif

constexpr uint32_t NC           = 104u;
constexpr uint32_t CB_X0        = 0;
constexpr uint32_t CB_X1        = 1;
constexpr uint32_t CB_B0        = 2;
constexpr uint32_t CB_D0        = 3;
constexpr uint32_t CB_B1        = 4;
constexpr uint32_t CB_D1        = 5;
constexpr uint32_t CB_RES       = 6;
constexpr uint32_t CB_SCR       = 7;
constexpr uint32_t CB_NW        = 8;
constexpr uint32_t CB_XNORM     = 10;
constexpr uint32_t CB_PART      = 12;
constexpr uint32_t CB_ROW_G     = 13;
constexpr uint32_t CB_RSUM      = 14;
constexpr uint32_t CB_COL_G     = 15;
constexpr uint32_t CB_RES_OUT   = 16;
constexpr uint32_t CB_RSQRT_SRC = 17;
constexpr uint32_t CB_RSQRT     = 18;
constexpr uint32_t CB_XNW       = 19;
constexpr uint32_t CB_H_OUT     = 20;

constexpr uint32_t TB     = 2048u;
constexpr uint32_t TB_F32 = 4096u;
constexpr uint32_t ROW_MAX = 11u;
constexpr uint32_t N_ROWS  = 10u;

FORCE_INLINE uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return (noc_index == 1)
        ? get_noc_multicast_addr(x1, y1, x0, y0, addr)
        : get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

FORCE_INLINE void bcast_base_pk(uint32_t bp_addr, uint32_t b0_addr, uint32_t b1_addr) {
    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bp_addr);
    volatile tt_l1_ptr uint32_t* b0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b0_addr);
    volatile tt_l1_ptr uint32_t* b0_f1 = b0_f0 + 128u;
    volatile tt_l1_ptr uint32_t* b0_f2 = b0_f0 + 256u;
    volatile tt_l1_ptr uint32_t* b0_f3 = b0_f0 + 384u;
    volatile tt_l1_ptr uint32_t* b1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b1_addr);
    volatile tt_l1_ptr uint32_t* b1_f1 = b1_f0 + 128u;
    volatile tt_l1_ptr uint32_t* b1_f2 = b1_f0 + 256u;
    volatile tt_l1_ptr uint32_t* b1_f3 = b1_f0 + 384u;
    for (uint32_t t = 0; t < 16u; ++t) {
        const uint32_t off = t * 8u;
        #pragma GCC unroll 8
        for (uint32_t w = 0; w < 8u; ++w) {
            const uint32_t v00 = bp[w], v01 = bp[8u + w], v10 = bp[16u + w], v11 = bp[24u + w];
            b0_f0[off + w] = v00; b0_f2[off + w] = v00;
            b0_f1[off + w] = v01; b0_f3[off + w] = v01;
            b1_f0[off + w] = v10; b1_f2[off + w] = v10;
            b1_f1[off + w] = v11; b1_f3[off + w] = v11;
        }
    }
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

FORCE_INLINE void bcast_deltas(uint32_t pscr, uint32_t col_in_face, uint32_t d0_addr, uint32_t d1_addr) {
    volatile tt_l1_ptr uint32_t* d0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0_addr);
    volatile tt_l1_ptr uint32_t* d1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d1_addr);
    for (uint32_t half = 0; half < 2u; ++half) {
        const volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + half * 512u);
        const volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pscr + 1024u + half * 512u);
        const uint32_t f0 = half * 256u;
        const uint32_t f1 = f0 + 128u;
        for (uint32_t t = 0; t < 16u; ++t) {
            const uint32_t idx = t * 16u + col_in_face;
            const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1u];
            const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1u];
            const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
            const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
            const uint32_t off = t * 8u;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; ++w) {
                d0_u[f0 + off + w] = w00;
                d0_u[f1 + off + w] = w01;
                d1_u[f0 + off + w] = w10;
                d1_u[f1 + off + w] = w11;
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t SIDE      = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_RES   = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_RES = get_compile_time_arg_val(3);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(4);

    constexpr auto x_a  = TensorAccessorArgs<5>();
    constexpr auto p_a  = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto b_a  = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr auto r_a  = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto nw_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto ro_a = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
    constexpr auto ho_a = TensorAccessorArgs<ro_a.next_compile_time_args_offset()>();

    const uint32_t x_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t r_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t nw_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t ro_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t ho_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t rt_x    = get_common_arg_val<uint32_t>(7);
    const uint32_t rt_y    = get_common_arg_val<uint32_t>(8);
    const uint32_t n_rects = get_common_arg_val<uint32_t>(9); // up to 4 rects: (xa, ya, xb, yb, n_dest) at offset 10 + 5*r

    const uint32_t cid  = get_arg_val<uint32_t>(0);
    const uint32_t rl_x = get_arg_val<uint32_t>(1);
    const uint32_t rl_y = get_arg_val<uint32_t>(2);
    const uint32_t lx   = get_arg_val<uint32_t>(3);
    const uint32_t ly   = get_arg_val<uint32_t>(4);
    const uint32_t rlen = get_arg_val<uint32_t>(5);

    const uint32_t cols[2] = {cid, cid + NC};
    const bool is_rl   = (lx == 0u);
    const bool is_root = (cid == 0u);

    if constexpr (IS_WRITER == 0) {
        const auto xx  = TensorAccessor(x_a,  x_addr,  TB);
        const auto pp  = TensorAccessor(p_a,  p_addr,  TB);
        const auto bb  = TensorAccessor(b_a,  b_addr,  128u);
        const auto nwT = TensorAccessor(nw_a, nw_addr, TB);

        cb_reserve_back(CB_SCR, 1);
        const uint32_t pscr = get_write_ptr(CB_SCR); // 2560 B

        // 1. Load base_pk[c0, c1] and norm_w[c0, c1] ONCE into L1
        cb_reserve_back(CB_B0, 2);
        cb_reserve_back(CB_B1, 2);
        cb_reserve_back(CB_NW, 2);
        const uint32_t p_b0 = get_write_ptr(CB_B0);
        const uint32_t p_b1 = get_write_ptr(CB_B1);
        const uint32_t p_nw = get_write_ptr(CB_NW);
        noc_async_read(bb.get_noc_addr(cols[0]), pscr + 2048u, 128u);
        noc_async_read(bb.get_noc_addr(cols[1]), pscr + 2176u, 128u);
        noc_async_read(nwT.get_noc_addr(cols[0]), p_nw, TB);
        noc_async_read(nwT.get_noc_addr(cols[1]), p_nw + TB, TB);
        noc_async_read_barrier();
        invalidate_l1_cache();

        bcast_base_pk(pscr + 2048u, p_b0,      p_b1);
        bcast_base_pk(pscr + 2176u, p_b0 + TB, p_b1 + TB);
        bcast_nw_row0(p_nw);
        bcast_nw_row0(p_nw + TB);
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_B0, 2);
        cb_push_back(CB_B1, 2);
        cb_push_back(CB_NW, 2);

        const uint64_t zeros_addr = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t BSZ = DF2_BLOCK_SZ;
        constexpr uint32_t SUBS = 16u / BSZ;
        constexpr uint32_t SHIFT_B = (BSZ - 1u) * 32u;

        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            for (uint32_t k = 0; k < 2u; ++k) {
                const uint32_t c = cols[k];
                const uint32_t dt = c >> 4;
                const uint32_t col0 = (c << 1) & 31u;
                const uint32_t face_off = (col0 >> 4) * 512u;
                const uint32_t col_in_face = col0 & 15u;

                cb_reserve_back(CB_X0, 1);
                cb_reserve_back(CB_X1, 1);
                cb_reserve_back(CB_D0, 1);
                cb_reserve_back(CB_D1, 1);
                if constexpr (HAS_RES) {
                    cb_reserve_back(CB_RES, 1);
                }

                const uint32_t px0 = get_write_ptr(CB_X0);
                const uint32_t px1 = get_write_ptr(CB_X1);
                const uint32_t x_tid = tm * DF2_HT + c;
                const uint32_t p0_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + dt;
                const uint32_t p1_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + DF2_PT + dt;

                noc_async_read(pp.get_noc_addr(p0_tid, face_off),          pscr,          512u);
                noc_async_read(pp.get_noc_addr(p0_tid, face_off + 1024u),  pscr + 512u,   512u);
                noc_async_read(pp.get_noc_addr(p1_tid, face_off),          pscr + 1024u,  512u);
                noc_async_read(pp.get_noc_addr(p1_tid, face_off + 1024u),  pscr + 1536u,  512u);
                noc_async_read(xx.get_noc_addr(x_tid), px0, TB);
                if constexpr (HAS_RES) {
                    const auto rr = TensorAccessor(r_a, r_addr, TB);
                    noc_async_read(rr.get_noc_addr(x_tid), get_write_ptr(CB_RES), TB);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                // Hardware local-NOC shift overlapped with CPU d0/d1 broadcast
                for (uint32_t f = 0; f < 4u; ++f) {
                    const uint32_t sf = px0 + f * 512u;
                    const uint32_t df = px1 + f * 512u;
                    for (uint32_t sub = 0; sub < SUBS; ++sub) {
                        const uint32_t r0_b = sub * (BSZ * 32u);
                        noc_async_read(zeros_addr, df + r0_b, 32u);
                        noc_async_read(get_noc_addr(sf + r0_b), df + r0_b + 32u, SHIFT_B);
                    }
                }
                bcast_deltas(pscr, col_in_face, get_write_ptr(CB_D0), get_write_ptr(CB_D1));
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");

                cb_push_back(CB_X0, 1);
                cb_push_back(CB_X1, 1);
                if constexpr (HAS_RES) {
                    cb_push_back(CB_RES, 1);
                }
                cb_push_back(CB_D0, 1);
                cb_push_back(CB_D1, 1);
            }
        }
    } else {
        const auto roT = TensorAccessor(ro_a, ro_addr, TB);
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

            if constexpr (WRITE_RES) {
                cb_wait_front(CB_RES_OUT, 2);
                const uint32_t rp = get_read_ptr(CB_RES_OUT);
                noc_async_write(rp,      roT.get_noc_addr(tm * DF2_HT + cols[0]), TB);
                noc_async_write(rp + TB, roT.get_noc_addr(tm * DF2_HT + cols[1]), TB);
            }

            // Stage 1: send combined partial sum-of-squares tile (fp32) to row leader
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
            if constexpr (WRITE_RES) {
                cb_pop_front(CB_RES_OUT, 2);
            }

            if (!is_rl) {
                noc_semaphore_inc(get_noc_addr(rl_x, rl_y, sem_row_addr), 1u);
            } else {
                noc_semaphore_wait_min(sem_row, (rlen - 1u) * (tm + 1u));
                cb_push_back(CB_ROW_G, ROW_MAX);

                // Stage 2: send row-sum tile (fp32) to root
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

            // Stage 3: harvesting-safe multi-rect physical multicast of fp32 rsqrt tile from root to all 104 workers
            if (is_root) {
                cb_wait_front(CB_RSQRT_SRC, 1);
                const uint32_t p_rsq = get_read_ptr(CB_RSQRT_SRC);
                cb_reserve_back(CB_RSQRT, 1);
                const uint32_t rsq_dst = rsq_base + slot * TB_F32;
                noc_async_write(p_rsq, get_noc_addr(rt_x, rt_y, rsq_dst), TB_F32);
                for (uint32_t r = 0; r < n_rects; ++r) {
                    const uint32_t base = 10u + r * 5u;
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
                    const uint32_t base = 10u + r * 5u;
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

            // Stage 4: write normalized h_out[c0, c1]
            cb_wait_front(CB_H_OUT, 2);
            const uint32_t hp = get_read_ptr(CB_H_OUT);
            noc_async_write(hp,      hoT.get_noc_addr(tm * DF2_HT + cols[0]), TB);
            noc_async_write(hp + TB, hoT.get_noc_addr(tm * DF2_HT + cols[1]), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_H_OUT, 2);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
