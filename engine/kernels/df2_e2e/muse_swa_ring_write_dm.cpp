// SPDX-License-Identifier: Apache-2.0
// muse_swa_ring_write_dm.cpp: Ultra-fast on-device single-stream ring-buffer write for:
//   - IS_DF2_LAYOUT=0: Target SWA KV pool [S*SWA_BLKS, NKV_LOC, 64, 128] (BF16 or BF8)
//   - IS_DF2_LAYOUT=1: DF2 context KV pool [S, NKV_LOC, KV_NT*32, 128]  (BF16 or BF8)
//
// Source: src_k, src_v of shape [1, NKV_LOC, src_nt*32, 128] (same dtype as dst!).
// Copies src rows [src_off .. src_off + n_valid - 1] into dst stream `stream_idx` at
// ring slots (start_abs + i) % win_rows.
//
// Core mapping: 2 * NKV_LOC cores (0..NKV_LOC-1 = K, NKV_LOC..2*NKV_LOC-1 = V).
// Zero compute kernel, zero cross-core sync, zero compile-time dependence on lengths!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_src = 0, cb_dst = 1;

static FORCE_INLINE uint32_t bf16_row_u16_off(uint32_t row, uint32_t fc) {
    return (row >> 4) * 512u + fc * 256u + (row & 15u) * 16u;
}

static FORCE_INLINE uint32_t dst_tile_idx(
    uint32_t is_df2, uint32_t stream_idx, uint32_t h, uint32_t d_tr,
    uint32_t nkv_loc, uint32_t swa_blks, uint32_t kv_nt
) {
    if (is_df2 != 0u) {
        return ((stream_idx * nkv_loc + h) * kv_nt + d_tr) * 4u;
    }
    const uint32_t blk = stream_idx * swa_blks + (d_tr >> 1);
    const uint32_t tr_b = d_tr & 1u;
    return ((blk * nkv_loc + h) * 2u + tr_b) * 4u;
}

static FORCE_INLINE void copy_row_4tiles(
    uint32_t src_scr, uint32_t dst_scr, uint32_t sr_row, uint32_t dr_row, uint32_t is_bf8
) {
    if (is_bf8 == 0u) {
        for (uint32_t c = 0; c < 4u; c++) {
            const volatile tt_l1_ptr uint16_t* st16 =
                reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src_scr + c * 2048u);
            volatile tt_l1_ptr uint16_t* dt16 =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_scr + c * 2048u);
            for (uint32_t fc = 0; fc < 2u; fc++) {
                const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(sr_row, fc);
                volatile tt_l1_ptr uint16_t* dr = dt16 + bf16_row_u16_off(dr_row, fc);
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 16u; i++) dr[i] = sr[i];
            }
        }
    } else {
        const uint32_t sf_row = sr_row >> 4;
        const uint32_t s_r16  = sr_row & 15u;
        const uint32_t df_row = dr_row >> 4;
        const uint32_t d_r16  = dr_row & 15u;
        for (uint32_t c = 0; c < 4u; c++) {
            const volatile tt_l1_ptr uint8_t* st8 =
                reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(src_scr + c * 2048u);
            volatile tt_l1_ptr uint8_t* dt8 =
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst_scr + c * 2048u);
            for (uint32_t fc = 0; fc < 2u; fc++) {
                const uint32_t sf = sf_row * 2u + fc;
                const uint32_t df = df_row * 2u + fc;
                dt8[df * 16u + d_r16] = st8[sf * 16u + s_r16];
                const volatile tt_l1_ptr uint32_t* sm32 =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(st8 + 64u + sf * 256u + s_r16 * 16u);
                volatile tt_l1_ptr uint32_t* dm32 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dt8 + 64u + df * 256u + d_r16 * 16u);
                dm32[0] = sm32[0];
                dm32[1] = sm32[1];
                dm32[2] = sm32[2];
                dm32[3] = sm32[3];
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t IS_DF2  = get_compile_time_arg_val(0);
    constexpr uint32_t IS_BF8  = get_compile_time_arg_val(1);
    constexpr uint32_t NKV_LOC = get_compile_time_arg_val(2);

    constexpr auto sk_a = TensorAccessorArgs<3>();
    constexpr auto sv_a = TensorAccessorArgs<sk_a.next_compile_time_args_offset()>();
    constexpr auto dk_a = TensorAccessorArgs<sv_a.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto dv_a = TensorAccessorArgs<dk_a.next_compile_time_args_offset()>();

    constexpr uint32_t TBYTES = (IS_BF8 != 0u) ? 1088u : 2048u;

    const uint32_t cid  = get_arg_val<uint32_t>(0);
    const bool is_k     = (cid < NKV_LOC);
    const uint32_t h    = is_k ? cid : (cid - NKV_LOC);

    const uint32_t src_addr   = get_common_arg_val<uint32_t>(is_k ? 0 : 1);
    const uint32_t dst_addr   = get_common_arg_val<uint32_t>(is_k ? 2 : 3);
    const uint32_t stream_idx = get_common_arg_val<uint32_t>(4);
    const uint32_t start_abs  = get_common_arg_val<uint32_t>(5);
    const uint32_t src_off    = get_common_arg_val<uint32_t>(6);
    const uint32_t n_valid    = get_common_arg_val<uint32_t>(7);
    const uint32_t src_nt     = get_common_arg_val<uint32_t>(8);
    const uint32_t swa_blks   = get_common_arg_val<uint32_t>(9);
    const uint32_t win_rows   = get_common_arg_val<uint32_t>(10);
    const uint32_t kv_nt      = get_common_arg_val<uint32_t>(11);

    const auto srcT = TensorAccessor(sk_a, src_addr, TBYTES);
    const auto dstT = TensorAccessor(dk_a, dst_addr, TBYTES);

    const uint32_t src_scr = CircularBuffer(cb_src).get_write_ptr();
    const uint32_t dst_scr = CircularBuffer(cb_dst).get_write_ptr();

    uint32_t i = 0u;
    while (i < n_valid) {
        const uint32_t s_row  = src_off + i;
        const uint32_t d_slot = (start_abs + i) % win_rows;
        const uint32_t d_tr   = d_slot >> 5;
        const uint32_t d_t0   = dst_tile_idx(IS_DF2, stream_idx, h, d_tr, NKV_LOC, swa_blks, kv_nt);

        // Fast aligned full-tile DMA copy (zero scalar row loop, zero RMW!)
        if ((s_row & 31u) == 0u && (d_slot & 31u) == 0u && (i + 32u) <= n_valid) {
            const uint32_t s_t0 = (h * src_nt + (s_row >> 5)) * 4u;
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(srcT.get_noc_addr(s_t0 + c), src_scr + c * 2048u, TBYTES);
            }
            noc_async_read_barrier();
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_write(src_scr + c * 2048u, dstT.get_noc_addr(d_t0 + c), TBYTES);
            }
            noc_async_write_barrier();
            i += 32u;
            continue;
        }

        // General unaligned / partial / wrap-safe tile-row copy
        const uint32_t rem_dtr  = 32u - (d_slot & 31u);
        const uint32_t rem_wrap = win_rows - d_slot;
        uint32_t cnt = n_valid - i;
        if (cnt > rem_dtr) cnt = rem_dtr;
        if (cnt > rem_wrap) cnt = rem_wrap;

        const bool full_dst = ((d_slot & 31u) == 0u && cnt == 32u);
        if (!full_dst) {
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(dstT.get_noc_addr(d_t0 + c), dst_scr + c * 2048u, TBYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        uint32_t loaded_s_tr = 0xFFFFFFFFu;
        for (uint32_t k = 0; k < cnt; k++) {
            const uint32_t sr   = src_off + i + k;
            const uint32_t s_tr = sr >> 5;
            if (s_tr != loaded_s_tr) {
                const uint32_t s_t0 = (h * src_nt + s_tr) * 4u;
                for (uint32_t c = 0; c < 4u; c++) {
                    noc_async_read(srcT.get_noc_addr(s_t0 + c), src_scr + c * 2048u, TBYTES);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                loaded_s_tr = s_tr;
            }
            copy_row_4tiles(src_scr, dst_scr, sr & 31u, (d_slot + k) & 31u, IS_BF8);
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t c = 0; c < 4u; c++) {
            noc_async_write(dst_scr + c * 2048u, dstT.get_noc_addr(d_t0 + c), TBYTES);
        }
        noc_async_write_barrier();
        i += cnt;
    }
}
