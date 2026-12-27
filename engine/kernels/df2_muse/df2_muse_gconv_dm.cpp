// SPDX-License-Identifier: Apache-2.0
// df2_muse_gconv_dm.cpp: 104-core 2-tile/core grouped_conv (SIDE=0 or 1, + optional res)
// for Muse-Glimmer-1.5 DFlash2 (H=6656, HT=208, PT=13, BLOCK=16, TAPS=2, GS=16).
// When DF2_SWIGLU_MODE is defined: 1-op fused FP32 silu(gate) * up over M=32*NT_M, FF_loc=32*DF2_FF_T.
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

constexpr uint32_t NC = 104u;
constexpr uint32_t TB = 2048u;
constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_scr = 7, cb_out = 16;

#ifndef DF2_SWIGLU_MODE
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
#endif

void kernel_main() {
#ifdef DF2_SWIGLU_MODE
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(1);
    constexpr uint32_t FF_T      = get_compile_time_arg_val(2);
    constexpr auto gua = TensorAccessorArgs<3>();
    constexpr auto oua = TensorAccessorArgs<gua.next_compile_time_args_offset()>();
    const uint32_t c_start = get_arg_val<uint32_t>(0);
    const uint32_t c_count = get_arg_val<uint32_t>(1);
    if constexpr (IS_WRITER == 0) {
        const auto gu = TensorAccessor(gua, get_common_arg_val<uint32_t>(0), TB);
        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            const uint32_t rb = tm * (2u * FF_T);
            for (uint32_t i = 0; i < c_count; ++i) {
                const uint32_t c = c_start + i;
                cb_reserve_back(cb_x0, 1);
                cb_reserve_back(cb_x1, 1);
                noc_async_read(gu.get_noc_addr(rb + c),        get_write_ptr(cb_x0), TB);
                noc_async_read(gu.get_noc_addr(rb + FF_T + c), get_write_ptr(cb_x1), TB);
                noc_async_read_barrier();
                cb_push_back(cb_x0, 1);
                cb_push_back(cb_x1, 1);
            }
        }
    } else {
        const auto out = TensorAccessor(oua, get_common_arg_val<uint32_t>(1), TB);
        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            const uint32_t rb = tm * FF_T;
            for (uint32_t i = 0; i < c_count; ++i) {
                const uint32_t c = c_start + i;
                cb_wait_front(cb_out, 1);
                noc_async_write(get_read_ptr(cb_out), out.get_noc_addr(rb + c), TB);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        noc_async_write_barrier();
    }
#else
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t SIDE      = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_RES   = get_compile_time_arg_val(2);
    constexpr uint32_t NT_M      = get_compile_time_arg_val(3);
    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ra = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<ra.next_compile_time_args_offset()>();

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t cols[2] = {cid, cid + NC};

    if constexpr (IS_WRITER == 0) {
        const auto xx = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), TB);
        const auto pp = TensorAccessor(pa, get_common_arg_val<uint32_t>(1), TB);
        const auto bb = TensorAccessor(ba, get_common_arg_val<uint32_t>(2), 128u);
        const uint32_t r_addr = get_common_arg_val<uint32_t>(3);

        cb_reserve_back(cb_scr, 1);
        const uint32_t pscr = get_write_ptr(cb_scr);

        cb_reserve_back(cb_b0, 2);
        cb_reserve_back(cb_b1, 2);
        const uint32_t p_b0 = get_write_ptr(cb_b0);
        const uint32_t p_b1 = get_write_ptr(cb_b1);
        noc_async_read(bb.get_noc_addr(cols[0]), pscr + 2048u, 128u);
        noc_async_read(bb.get_noc_addr(cols[1]), pscr + 2176u, 128u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        bcast_base_pk(pscr + 2048u, p_b0,      p_b1);
        bcast_base_pk(pscr + 2176u, p_b0 + TB, p_b1 + TB);
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_b0, 2);
        cb_push_back(cb_b1, 2);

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

                cb_reserve_back(cb_x0, 1);
                cb_reserve_back(cb_x1, 1);
                cb_reserve_back(cb_d0, 1);
                cb_reserve_back(cb_d1, 1);
                if constexpr (HAS_RES) cb_reserve_back(cb_res, 1);

                const uint32_t px0 = get_write_ptr(cb_x0);
                const uint32_t px1 = get_write_ptr(cb_x1);
                const uint32_t x_tid = tm * DF2_HT + c;
                const uint32_t p0_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + dt;
                const uint32_t p1_tid = tm * (4u * DF2_PT) + SIDE * (2u * DF2_PT) + DF2_PT + dt;

                noc_async_read(pp.get_noc_addr(p0_tid, face_off),         pscr,          512u);
                noc_async_read(pp.get_noc_addr(p0_tid, face_off + 1024u), pscr + 512u,   512u);
                noc_async_read(pp.get_noc_addr(p1_tid, face_off),         pscr + 1024u,  512u);
                noc_async_read(pp.get_noc_addr(p1_tid, face_off + 1024u), pscr + 1536u,  512u);
                noc_async_read(xx.get_noc_addr(x_tid), px0, TB);
                if constexpr (HAS_RES) {
                    const auto rr = TensorAccessor(ra, r_addr, TB);
                    noc_async_read(rr.get_noc_addr(x_tid), get_write_ptr(cb_res), TB);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                for (uint32_t f = 0; f < 4u; ++f) {
                    const uint32_t sf = px0 + f * 512u;
                    const uint32_t df = px1 + f * 512u;
                    for (uint32_t sub = 0; sub < SUBS; ++sub) {
                        const uint32_t r0_b = sub * (BSZ * 32u);
                        noc_async_read(zeros_addr, df + r0_b, 32u);
                        noc_async_read(get_noc_addr(sf + r0_b), df + r0_b + 32u, SHIFT_B);
                    }
                }
                bcast_deltas(pscr, col_in_face, get_write_ptr(cb_d0), get_write_ptr(cb_d1));
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");

                cb_push_back(cb_x0, 1);
                cb_push_back(cb_x1, 1);
                if constexpr (HAS_RES) cb_push_back(cb_res, 1);
                cb_push_back(cb_d0, 1);
                cb_push_back(cb_d1, 1);
            }
        }
    } else {
        const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(4), TB);
        for (uint32_t tm = 0; tm < NT_M; ++tm) {
            for (uint32_t k = 0; k < 2u; ++k) {
                cb_wait_front(cb_out, 1);
                noc_async_write(get_read_ptr(cb_out), out.get_noc_addr(tm * DF2_HT + cols[k]), TB);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        noc_async_write_barrier();
    }
#endif
}
