// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_verify_attn_dm.cpp: 110-core Split-K Flash-Verify Attention data movement (BRISC + NCRISC)
// for Muse-Glimmer-1.5-30B (HD=128, BLK=64, R=16 packed 2 heads/tile, BF16 & BF8 paged KV,
// Global NoPE + SWA-2048 ring wrap, single-op L1 LSE reduction).
//
// Compile-time args:
//   [0] QT          (Q-tiles per KV head = (NH_loc / NKV_loc) / 2; 4 for TP4, 8 for TP1/TP2)
//   [1] NKV_LOC     (local KV heads per card; 1 for TP2/TP4, 2 for TP1)
//   [2] MAX_BLKS    (page_table row width in blocks)
//   [3] IS_SWA      (0 = Global NoPE, 1 = SWA-2048 ring buffer)
//   [4] SWA_WIN     (e.g. 2048)
//   [5] SWA_BLKS    (swa_cap / 64, e.g. 36 for swa_cap=2304)
//   [6] K_IS_BF8    (1 if KV cache is bfloat8_b, 0 if bfloat16)
//   [7] SK_MAX      (max split-K workers per (b, h_kv) group)
//   [8] RED_CORES   (number of reducer cores per group = min(SK, QT * 4); each handles subset of (qt, d) tiles)
//   [9] SEM_DONE    (L1 semaphore id: workers -> reducer arrival)
//   [10] SEM_ACK    (L1 semaphore id: reducer -> workers safe-to-overwrite/exit — here 1-shot so only DONE needed)
//   Then TensorAccessorArgs for: q, k_cache, v_cache, page_table, pos_tensor, out
//
// Runtime args per core:
//   [0] q_addr, [1] k_addr, [2] v_addr, [3] pt_addr, [4] pos_addr, [5] out_addr
//   [6] batch_b, [7] h_kv, [8] sk_rank (0..sk_n-1), [9] sk_n
//   [10] red_x0..red_y0? Passed via static array of worker/reducer NOC coords!
//   Wait: simpler! Pass contiguous flat args:
//     [10] group_core_x[0..sk_n-1] packed as (x | (y << 8))!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t BLK_TOKS = 64u;
constexpr uint32_t KT_BLK   = 2u;    // 64 / 32
constexpr uint32_t DT       = 4u;    // 128 / 32
constexpr uint32_t KV_TILES = KT_BLK * DT;  // 8 tiles per 64-tok block

constexpr uint32_t cb_q     = 0u;    // QT * 4 bf16
constexpr uint32_t cb_k     = 1u;    // 2 * 8 (bf16 or bf8)
constexpr uint32_t cb_v     = 2u;    // 2 * 8 (bf16 or bf8)
constexpr uint32_t cb_mask  = 3u;    // 2 * 2 bf16 (double-buffered for boundary blocks)
constexpr uint32_t cb_zero  = 4u;    // 1 bf16
constexpr uint32_t cb_ctl   = 5u;    // 4 words (u32[4]) -> [n_blks, red_mode, 0, 0]
constexpr uint32_t cb_mblk  = 6u;    // 1 word flag per block: [has_mask]

constexpr uint32_t cb_part_o = 16u;  // QT * 4 fp32 (worker final unnormalized O_w)
constexpr uint32_t cb_part_m = 17u;  // QT fp32 (worker final m_w)
constexpr uint32_t cb_part_l = 18u;  // QT fp32 (worker final l_w)

// Reducer streaming CBs (only populated on reducer cores, size 1 tile each!)
constexpr uint32_t cb_r_o    = 20u;  // 2 fp32 tiles (double-buffered pull of worker O[qt, d])
constexpr uint32_t cb_r_m    = 21u;  // 2 fp32 tiles (worker m[qt])
constexpr uint32_t cb_r_l    = 22u;  // 2 fp32 tiles (worker l[qt])
constexpr uint32_t cb_r_ctl  = 23u;  // 16B ctl tile: [n_active_workers]
constexpr uint32_t cb_out    = 24u;  // 1 bf16 tile (final reduced output tile!)

FORCE_INLINE uint32_t tile_face_idx(uint32_t r, uint32_t c) {
    uint32_t f = ((r >= 16u) ? 2u : 0u) + ((c >= 16u) ? 1u : 0u);
    return (f << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE uint32_t f32_to_bf16_bits(float v) {
    union { float f; uint32_t u; } x;
    x.f = v;
    return x.u >> 16;
}

FORCE_INLINE void build_mask_tiles(
    uint32_t l1_addr,
    uint32_t abs_blk,
    uint32_t pos_b,
    uint32_t is_swa,
    uint32_t swa_win
) {
    volatile tt_l1_ptr uint16_t* dst0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_addr);
    volatile tt_l1_ptr uint16_t* dst1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_addr + 2048u);
    constexpr uint16_t ZERO_BF16 = 0x0000u;
    // -1e30f in bf16: 0xF149 (-1.0e30 approx, << any real attention logit)
    // Wait: exact f32 -1e30f >> 16 = 0xF149 -> -9.98e29f!
    constexpr uint16_t NEGINF_BF16 = 0xF149u;

    const uint32_t blk_base = abs_blk * BLK_TOKS;
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t q_pos = pos_b + r;
        const uint32_t lo = (is_swa && q_pos + 1u > swa_win) ? (q_pos + 1u - swa_win) : 0u;
        // Row r (upper half, head 2*qt) and row r+16 (lower half, head 2*qt+1) share exact same mask!
        for (uint32_t c = 0u; c < 32u; ++c) {
            const uint32_t k0 = blk_base + c;
            const uint32_t k1 = blk_base + 32u + c;
            const uint16_t v0 = (k0 >= lo && k0 <= q_pos) ? ZERO_BF16 : NEGINF_BF16;
            const uint16_t v1 = (k1 >= lo && k1 <= q_pos) ? ZERO_BF16 : NEGINF_BF16;
            dst0[tile_face_idx(r, c)]       = v0;
            dst0[tile_face_idx(r + 16u, c)] = v0;
            dst1[tile_face_idx(r, c)]       = v1;
            dst1[tile_face_idx(r + 16u, c)] = v1;
        }
    }
}

} // namespace

void kernel_main() {
    constexpr uint32_t QT        = get_compile_time_arg_val(0);
    constexpr uint32_t NKV_LOC   = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_BLKS  = get_compile_time_arg_val(2);
    constexpr uint32_t IS_SWA    = get_compile_time_arg_val(3);
    constexpr uint32_t SWA_WIN   = get_compile_time_arg_val(4);
    constexpr uint32_t SWA_BLKS  = get_compile_time_arg_val(5);
    constexpr uint32_t K_IS_BF8  = get_compile_time_arg_val(6);
    constexpr uint32_t SK_MAX    = get_compile_time_arg_val(7);
    constexpr uint32_t RED_CORES = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_DONE  = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_ACK   = get_compile_time_arg_val(10);

    constexpr uint32_t cta_off = 11u;
    constexpr auto q_args   = TensorAccessorArgs<cta_off>();
    constexpr auto k_args   = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

    const uint32_t q_addr   = get_arg_val<uint32_t>(0);
    const uint32_t k_addr   = get_arg_val<uint32_t>(1);
    const uint32_t v_addr   = get_arg_val<uint32_t>(2);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_arg_val<uint32_t>(4);
    const uint32_t out_addr = get_arg_val<uint32_t>(5);
    const uint32_t batch_b  = get_arg_val<uint32_t>(6);
    const uint32_t h_kv     = get_arg_val<uint32_t>(7);
    const uint32_t sk_rank  = get_arg_val<uint32_t>(8);
    const uint32_t sk_n     = get_arg_val<uint32_t>(9);
    const uint32_t red_n    = get_arg_val<uint32_t>(10); // actual reducer count (<= sk_n)
    // args [11 .. 11 + sk_n - 1]: packed noc_x | (noc_y << 8) of all cores in this (b, h_kv) group

    // Read pos[batch_b] from DRAM (int32 RM tensor, 1 page = B * 4 bytes)
    const uint32_t pos_tile_bytes = get_arg_val<uint32_t>(11u + sk_n);
    const uint32_t pt_row_bytes   = get_arg_val<uint32_t>(12u + sk_n);
    const uint32_t g_idx          = batch_b * NKV_LOC + h_kv;

#if defined(COMPILE_FOR_NCRISC)
    // NCRISC: Reads pos_b, page_table row, zero tile, Q, K, V blocks, and builds boundary mask!
    const auto q_acc  = TensorAccessor(q_args, q_addr);
    const auto k_acc  = TensorAccessor(k_args, k_addr);
    const auto v_acc  = TensorAccessor(v_args, v_addr);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    // Zero tile into cb_zero (1 page)
    cb_reserve_back(cb_zero, 1u);
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t i = 0u; i < 512u; ++i) z[i] = 0u;
    }
    cb_push_back(cb_zero, 1u);

    // Read pos_b (use cb_ctl temporarily as scratch buffer — safe before pushing!)
    const uint32_t scratch_addr = get_write_ptr(cb_ctl);
    noc_async_read(pos_acc.get_noc_addr(0u), scratch_addr, pos_tile_bytes);
    noc_async_read_barrier();
    const uint32_t pos_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr)[batch_b];

    const uint32_t win_min = (IS_SWA && pos_b + 1u > SWA_WIN) ? (pos_b + 1u - SWA_WIN) : 0u;
    const uint32_t abs_b0  = win_min / BLK_TOKS;
    const uint32_t abs_b1  = (pos_b + 16u + BLK_TOKS - 1u) / BLK_TOKS;
    const uint32_t total_blks = (abs_b1 > abs_b0) ? (abs_b1 - abs_b0) : 0u;
    const uint32_t eff_sk = (total_blks > 0u && total_blks < sk_n) ? total_blks : (total_blks == 0u ? 1u : sk_n);
    const uint32_t is_red = (sk_rank < red_n) ? 1u : 0u;

    // Partition blocks evenly across ONLY eff_sk active workers!
    uint32_t my_n = 0u, my_b0 = abs_b0, my_b1 = abs_b0;
    if (sk_rank < eff_sk) {
        const uint32_t per = total_blks / eff_sk;
        const uint32_t rem = total_blks % eff_sk;
        my_n = per + (sk_rank < rem ? 1u : 0u);
        const uint32_t my_off = sk_rank * per + (sk_rank < rem ? sk_rank : rem);
        my_b0 = abs_b0 + my_off;
        my_b1 = my_b0 + my_n;
    }

    // Compute exact interior (unmasked) block index range [unmask_b0, unmask_b1)
    const uint32_t hi_mask_start = (pos_b / BLK_TOKS);
    const uint32_t lo_mask_end   = IS_SWA ? ((pos_b + 16u > SWA_WIN) ? ((pos_b + 16u - SWA_WIN) / BLK_TOKS + 1u) : 0u) : 0u;
    const uint32_t unmask_lo = (lo_mask_end > my_b0) ? lo_mask_end : my_b0;
    const uint32_t unmask_hi = (hi_mask_start < my_b1) ? hi_mask_start : my_b1;
    // Pack into cb_ctl[0..3]: [my_n, is_red, mask_lo_cnt, mask_hi_start_ch]
    //   mask_lo_cnt: ch in [0, mask_lo_cnt) has mask
    //   mask_hi_start_ch: ch >= mask_hi_start_ch has mask
    const uint32_t mask_lo_cnt = (unmask_lo > my_b0) ? ((unmask_lo < my_b1 ? unmask_lo : my_b1) - my_b0) : 0u;
    const uint32_t mask_hi_ch  = (unmask_hi > my_b0) ? (unmask_hi - my_b0) : 0u;

    // Tell compute: cb_ctl = [my_n, is_red], cb_mblk = [mask_lo_cnt, mask_hi_ch] (1-shot, zero per-block sync!)
    cb_reserve_back(cb_ctl, 1u);
    {
        volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
        p0[0] = my_n;
        p0[1] = is_red;
    }
    cb_push_back(cb_ctl, 1u);
    cb_reserve_back(cb_mblk, 1u);
    {
        volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mblk));
        p1[0] = mask_lo_cnt;
        p1[1] = mask_hi_ch;
    }
    cb_push_back(cb_mblk, 1u);

    if (my_n > 0u) {
        // Load page_table row for batch_b into L1 stack/scratch (max 2048 blocks = 8KB? No, read 1 block at a time if >256!)
        // Wait: better to read page_table entries directly per block OR read full row into scratch if small.
        // Here we read page_table row chunk directly via DRAM address offset (pt_acc.get_noc_addr(batch_b) + vblk * 4)!
        const uint64_t pt_row_noc = pt_acc.get_noc_addr(batch_b);

        // Read Q tiles for group g_idx: [1, B*NKV_LOC, QT*32, 128]
        const uint32_t q_base_tile = g_idx * QT * DT;
        cb_reserve_back(cb_q, QT * DT);
        uint32_t q_l1 = get_write_ptr(cb_q);
        for (uint32_t i = 0u; i < QT * DT; ++i) {
            noc_async_read_page(q_base_tile + i, q_acc, q_l1);
            q_l1 += 2048u;
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, QT * DT);

        constexpr uint32_t kv_tile_bytes = K_IS_BF8 ? 1088u : 2048u;
        const uint32_t hi_mask_start = (pos_b / BLK_TOKS);  // blocks >= pos_b/64 may mask upper bound
        const uint32_t lo_mask_end   = IS_SWA ? ((pos_b + 16u > SWA_WIN) ? ((pos_b + 16u - SWA_WIN) / BLK_TOKS + 1u) : 0u) : 0u;

        // Read page table entries into small local buffer (cache 64 entries at a time in L1 — super fast!)
        uint32_t pt_cache_base = 0xFFFFFFFFu;
        uint32_t pt_cache[64];

        auto get_phys_blk = [&](uint32_t abs_blk) -> uint32_t {
            const uint32_t vblk = IS_SWA ? (abs_blk % SWA_BLKS) : abs_blk;
            const uint32_t cbase = vblk & ~63u;
            if (cbase != pt_cache_base) {
                uint32_t cnt = 64u;
                const uint32_t row_elems = IS_SWA ? SWA_BLKS : MAX_BLKS;
                if (cbase + cnt > row_elems) cnt = row_elems - cbase;
                // Read directly into scratch after cb_ctl (use stack? No, use noc_async_read into local L1 address!)
                const uint32_t tmp_l1 = get_write_ptr(cb_mblk);
                // Safe 1-shot read of cnt*4 <= 256 bytes into stack? Use tmp_l1! Wait cb_mblk is small, read 64*4=256B!
                noc_async_read(pt_row_noc + cbase * 4u, tmp_l1, cnt * 4u);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp_l1);
                for (uint32_t i = 0u; i < cnt; ++i) pt_cache[i] = tp[i];
                pt_cache_base = cbase;
            }
            return pt_cache[vblk & 63u];
        };

        // Wait: reuse a dedicated scratch buffer? Even simpler: cb_mblk has >= 256B page size!
        for (uint32_t abs_blk = my_b0; abs_blk < my_b1; ++abs_blk) {
            const uint32_t phys_blk = get_phys_blk(abs_blk);
            const uint32_t kv_base_tile = (phys_blk * NKV_LOC + h_kv) * KV_TILES;
            const bool has_mask = (abs_blk >= hi_mask_start) || (IS_SWA && abs_blk < lo_mask_end);

            // Issue K + V reads in parallel (cb_k and cb_v both double-buffered!)
            cb_reserve_back(cb_k, KV_TILES);
            uint32_t kl1 = get_write_ptr(cb_k);
            for (uint32_t i = 0u; i < KV_TILES; ++i) {
                noc_async_read_page(kv_base_tile + i, k_acc, kl1);
                kl1 += kv_tile_bytes;
            }
            cb_reserve_back(cb_v, KV_TILES);
            uint32_t vl1 = get_write_ptr(cb_v);
            for (uint32_t i = 0u; i < KV_TILES; ++i) {
                noc_async_read_page(kv_base_tile + i, v_acc, vl1);
                vl1 += kv_tile_bytes;
            }
            if (has_mask) {
                cb_reserve_back(cb_mask, 2u);
                build_mask_tiles(get_write_ptr(cb_mask), abs_blk, pos_b, IS_SWA, SWA_WIN);
                cb_push_back(cb_mask, 2u);
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, KV_TILES);
            cb_push_back(cb_v, KV_TILES);
        }
    }
#endif

#if defined(COMPILE_FOR_BRISC)
    // BRISC: Waits for worker partial (O_w, m_w, l_w) in L1, signals reducer cores,
    // and on reducer cores pulls assigned (qt, d) tiles from ONLY eff_sk active workers -> final out!
    const uint32_t sem_done_addr = get_semaphore(SEM_DONE);
    const uint32_t sem_ack_addr  = get_semaphore(SEM_ACK);
    const uint32_t is_red = (sk_rank < red_n) ? 1u : 0u;

    // Read pos[batch_b] to compute exact same eff_sk (tiny 4-byte*B read into cb_r_ctl temp!)
    const auto pos_acc_b = TensorAccessor(pos_args, pos_addr);
    const uint32_t b_scratch = get_write_ptr(cb_r_ctl);
    noc_async_read(pos_acc_b.get_noc_addr(0u), b_scratch, pos_tile_bytes);
    noc_async_read_barrier();
    const uint32_t pos_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_scratch)[batch_b];
    const uint32_t win_min = (IS_SWA && pos_b + 1u > SWA_WIN) ? (pos_b + 1u - SWA_WIN) : 0u;
    const uint32_t abs_b0  = win_min / BLK_TOKS;
    const uint32_t abs_b1  = (pos_b + 16u + BLK_TOKS - 1u) / BLK_TOKS;
    const uint32_t total_blks = (abs_b1 > abs_b0) ? (abs_b1 - abs_b0) : 0u;
    const uint32_t eff_sk = (total_blks > 0u && total_blks < sk_n) ? total_blks : (total_blks == 0u ? 1u : sk_n);

    // Inactive non-reducer workers exit IMMEDIATELY (zero NOC traffic, zero barrier overhead!)
    if (sk_rank >= eff_sk && !is_red) {
        return;
    }

    // Wait for worker partial tiles pushed by TRISC
    cb_wait_front(cb_part_o, QT * DT);
    cb_wait_front(cb_part_m, QT);
    cb_wait_front(cb_part_l, QT);
    const uint32_t my_po_addr = get_read_ptr(cb_part_o);
    const uint32_t my_pm_addr = get_read_ptr(cb_part_m);
    const uint32_t my_pl_addr = get_read_ptr(cb_part_l);

    if (sk_rank < eff_sk) {
        // Signal ALL reducer cores in this (b, h_kv) group that this active worker's partial is ready!
        for (uint32_t r = 0u; r < red_n; ++r) {
            const uint32_t packed = get_arg_val<uint32_t>(11u + r);
            const uint32_t rx = packed & 0xFFu;
            const uint32_t ry = (packed >> 8) & 0xFFu;
            noc_semaphore_inc(get_noc_addr(rx, ry, sem_done_addr), 1u);
        }
    }

    if (is_red) {
        const auto out_acc = TensorAccessor(out_args, out_addr);
        // Wait until ALL eff_sk active workers in this group have finished writing their L1 partials!
        volatile tt_l1_ptr uint32_t* done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);
        noc_semaphore_wait(done_ptr, eff_sk);
        noc_semaphore_set(done_ptr, 0u);

        constexpr uint32_t OUT_TILES = QT * DT;
        const uint32_t out_base = g_idx * OUT_TILES;

        for (uint32_t ti = sk_rank; ti < OUT_TILES; ti += red_n) {
            const uint32_t qt = ti / DT;

            cb_reserve_back(cb_r_ctl, 1u);
            volatile tt_l1_ptr uint32_t* rc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_r_ctl));
            rc[0] = eff_sk;
            rc[1] = (ti + red_n >= OUT_TILES) ? 1u : 0u;
            cb_push_back(cb_r_ctl, 1u);

            for (uint32_t w = 0u; w < eff_sk; ++w) {
                const uint32_t packed = get_arg_val<uint32_t>(11u + w);
                const uint32_t wx = packed & 0xFFu;
                const uint32_t wy = (packed >> 8) & 0xFFu;
                cb_reserve_back(cb_r_o, 1u);
                cb_reserve_back(cb_r_m, 1u);
                cb_reserve_back(cb_r_l, 1u);
                noc_async_read(get_noc_addr(wx, wy, my_po_addr + ti * 4096u), get_write_ptr(cb_r_o), 4096u);
                noc_async_read(get_noc_addr(wx, wy, my_pm_addr + qt * 4096u), get_write_ptr(cb_r_m), 4096u);
                noc_async_read(get_noc_addr(wx, wy, my_pl_addr + qt * 4096u), get_write_ptr(cb_r_l), 4096u);
                noc_async_read_barrier();
                cb_push_back(cb_r_o, 1u);
                cb_push_back(cb_r_m, 1u);
                cb_push_back(cb_r_l, 1u);
            }

            cb_wait_front(cb_out, 1u);
            noc_async_write_page(out_base + ti, out_acc, get_read_ptr(cb_out));
            cb_pop_front(cb_out, 1u);
        }
        noc_async_write_barrier();

        // Notify only active workers that reducer finished reading their L1 partials
        for (uint32_t w = 0u; w < eff_sk; ++w) {
            const uint32_t packed = get_arg_val<uint32_t>(11u + w);
            const uint32_t wx = packed & 0xFFu;
            const uint32_t wy = (packed >> 8) & 0xFFu;
            noc_semaphore_inc(get_noc_addr(wx, wy, sem_ack_addr), 1u);
        }
    }

    if (sk_rank < eff_sk) {
        volatile tt_l1_ptr uint32_t* ack_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ack_addr);
        noc_semaphore_wait(ack_ptr, red_n);
        noc_semaphore_set(ack_ptr, 0u);
    }

    cb_pop_front(cb_part_o, QT * DT);
    cb_pop_front(cb_part_m, QT);
    cb_pop_front(cb_part_l, QT);
#endif
}
