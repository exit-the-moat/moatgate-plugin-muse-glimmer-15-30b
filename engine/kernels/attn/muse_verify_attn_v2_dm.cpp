// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_verify_attn_v2_dm.cpp: Round 2 High-Speed Binary-Tree Split-K Flash-Verify Attention DM
// for Muse-Glimmer-1.5-30B (HD=128, BLK=64, R=16 packed 2 heads/tile, BF16 & BF8 paged KV,
// Global NoPE + SWA-2048 ring wrap, QPC Q-tile splitting, O(log2 SK) FP32 binary-tree merge!).
//
// Compile-time args:
//   [0] QPC         (Q-tiles per core: 1, 2, 4, or 8; QPC=1 splits QT=4 across 4x more cores!)
//   [1] QT          (total Q-tiles per KV head = (NH_loc / NKV_loc) / 2; 4 for TP4, 8 for TP1/TP2)
//   [2] NKV_LOC     (1 for TP2/TP4, 2 for TP1)
//   [3] MAX_BLKS    (page_table row width in blocks)
//   [4] IS_SWA      (0 = Global NoPE, 1 = SWA-2048 ring buffer)
//   [5] SWA_WIN     (2048)
//   [6] SWA_BLKS    (swa_cap / 64, e.g. 36)
//   [7] K_IS_BF8    (1 if KV is bfloat8_b, 0 if bfloat16)
//   [8] SEM_TREE    (L1 semaphore id: child -> parent tree ready)
//   [9] SEM_ACK     (L1 semaphore id: parent -> child pull complete)
//   Then TensorAccessorArgs for: q, k_cache, v_cache, page_table, pos_tensor, out
//
// Runtime args per core:
//   [0] q_addr, [1] k_addr, [2] v_addr, [3] pt_addr, [4] pos_addr, [5] out_addr
//   [6] batch_b, [7] h_kv, [8] qt_base (0, QPC, 2*QPC, ...), [9] sk_rank (0..sk_n-1), [10] sk_n
//   [11 .. 11+sk_n-1] packed (noc_x | (noc_y << 8)) of all sk_n cores in this group
//   [11+sk_n] pos_tile_bytes

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t BLK_TOKS = 64u;
constexpr uint32_t KT_BLK   = 2u;
constexpr uint32_t DT       = 4u;
constexpr uint32_t KV_TILES = KT_BLK * DT;  // 8

constexpr uint32_t cb_q      = 0u;   // QPC * 4 bf16
constexpr uint32_t cb_k      = 1u;   // 2 * 8 (bf16 or bf8)
constexpr uint32_t cb_v      = 2u;   // 2 * 8 (bf16 or bf8)
constexpr uint32_t cb_mask   = 3u;   // 2 * 2 bf16
constexpr uint32_t cb_zero   = 4u;   // 1 bf16
constexpr uint32_t cb_ctl    = 5u;   // 2 * 256B u32
constexpr uint32_t cb_mblk   = 6u;   // 2 * 256B u32

constexpr uint32_t cb_po0    = 16u;  // QPC * 4 fp32 (ping-pong self O)
constexpr uint32_t cb_pm0    = 17u;  // QPC fp32
constexpr uint32_t cb_pl0    = 18u;  // QPC fp32
constexpr uint32_t cb_peer_o = 19u;  // QPC * 4 fp32 (incoming peer O)
constexpr uint32_t cb_peer_m = 20u;  // QPC fp32
constexpr uint32_t cb_peer_l = 21u;  // QPC fp32
constexpr uint32_t cb_tctl   = 22u;  // 2 * 64B u32: [cmd] (1=merge, 2=finalize_exit, 0=exit)
constexpr uint32_t cb_out    = 23u;  // QPC * 4 bf16 (final output tiles written by sk_rank==0)

FORCE_INLINE uint32_t tile_face_idx(uint32_t r, uint32_t c) {
    uint32_t f = ((r >= 16u) ? 2u : 0u) + ((c >= 16u) ? 1u : 0u);
    return (f << 8) + ((r & 15u) << 4) + (c & 15u);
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
    constexpr uint16_t NEGINF_BF16 = 0xF149u; // -1e30f approx in bf16
    const uint32_t blk_base = abs_blk * BLK_TOKS;
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t q_pos = pos_b + r;
        const uint32_t lo = (is_swa && q_pos + 1u > swa_win) ? (q_pos + 1u - swa_win) : 0u;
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
    constexpr uint32_t QPC      = get_compile_time_arg_val(0);
    constexpr uint32_t QT       = get_compile_time_arg_val(1);
    constexpr uint32_t NKV_LOC  = get_compile_time_arg_val(2);
    constexpr uint32_t MAX_BLKS = get_compile_time_arg_val(3);
    constexpr uint32_t IS_SWA   = get_compile_time_arg_val(4);
    constexpr uint32_t SWA_WIN  = get_compile_time_arg_val(5);
    constexpr uint32_t SWA_BLKS = get_compile_time_arg_val(6);
    constexpr uint32_t K_IS_BF8 = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_TREE = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_ACK  = get_compile_time_arg_val(9);

    constexpr uint32_t cta_off = 10u;
    constexpr auto q_args   = TensorAccessorArgs<cta_off>();
    constexpr auto k_args   = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    (void)out_args;

    const uint32_t q_addr   = get_arg_val<uint32_t>(0);
    const uint32_t k_addr   = get_arg_val<uint32_t>(1);
    const uint32_t v_addr   = get_arg_val<uint32_t>(2);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_arg_val<uint32_t>(4);
    const uint32_t out_addr = get_arg_val<uint32_t>(5);
    const uint32_t batch_b  = get_arg_val<uint32_t>(6);
    const uint32_t h_kv     = get_arg_val<uint32_t>(7);
    const uint32_t qt_base  = get_arg_val<uint32_t>(8);
    const uint32_t sk_rank  = get_arg_val<uint32_t>(9);
    const uint32_t sk_n     = get_arg_val<uint32_t>(10);
    const uint32_t pos_tile_bytes = get_arg_val<uint32_t>(11u + sk_n);
    const uint32_t g_idx    = batch_b * NKV_LOC + h_kv;

#if defined(COMPILE_FOR_NCRISC)
    const auto q_acc   = TensorAccessor(q_args, q_addr);
    const auto k_acc   = TensorAccessor(k_args, k_addr);
    const auto v_acc   = TensorAccessor(v_args, v_addr);
    const auto pt_acc  = TensorAccessor(pt_args, pt_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    cb_reserve_back(cb_zero, 1u);
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t i = 0u; i < 512u; ++i) z[i] = 0u;
    }
    cb_push_back(cb_zero, 1u);

    const uint32_t scratch_addr = get_write_ptr(cb_ctl);
    noc_async_read(pos_acc.get_noc_addr(0u), scratch_addr, pos_tile_bytes);
    noc_async_read_barrier();
    const uint32_t pos_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr)[batch_b];

    const uint32_t win_min = (IS_SWA && pos_b + 1u > SWA_WIN) ? (pos_b + 1u - SWA_WIN) : 0u;
    const uint32_t abs_b0  = win_min / BLK_TOKS;
    const uint32_t abs_b1  = (pos_b + 16u + BLK_TOKS - 1u) / BLK_TOKS;
    const uint32_t total_blks = (abs_b1 > abs_b0) ? (abs_b1 - abs_b0) : 0u;
    const uint32_t eff_sk = (total_blks > 0u && total_blks < sk_n) ? total_blks : (total_blks == 0u ? 1u : sk_n);

    uint32_t my_n = 0u, my_b0 = abs_b0, my_b1 = abs_b0;
    if (sk_rank < eff_sk) {
        const uint32_t per = total_blks / eff_sk;
        const uint32_t rem = total_blks % eff_sk;
        my_n = per + (sk_rank < rem ? 1u : 0u);
        const uint32_t my_off = sk_rank * per + (sk_rank < rem ? sk_rank : rem);
        my_b0 = abs_b0 + my_off;
        my_b1 = my_b0 + my_n;
    }

    const uint32_t hi_mask_start = (pos_b / BLK_TOKS);
    const uint32_t lo_mask_end   = IS_SWA ? ((pos_b + 16u > SWA_WIN) ? ((pos_b + 16u - SWA_WIN) / BLK_TOKS + 1u) : 0u) : 0u;
    const uint32_t unmask_lo = (lo_mask_end > my_b0) ? lo_mask_end : my_b0;
    const uint32_t unmask_hi = (hi_mask_start < my_b1) ? hi_mask_start : my_b1;
    const uint32_t mask_lo_cnt = (unmask_lo > my_b0) ? ((unmask_lo < my_b1 ? unmask_lo : my_b1) - my_b0) : 0u;
    const uint32_t mask_hi_ch  = (unmask_hi > my_b0) ? (unmask_hi - my_b0) : 0u;

    cb_reserve_back(cb_ctl, 1u);
    {
        volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
        p0[0] = my_n;
        p0[1] = (sk_rank < eff_sk) ? 1u : 0u;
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
        const uint64_t pt_row_noc = pt_acc.get_noc_addr(batch_b);
        const uint32_t q_base_tile = (g_idx * QT + qt_base) * DT;
        cb_reserve_back(cb_q, QPC * DT);
        uint32_t q_l1 = get_write_ptr(cb_q);
        for (uint32_t i = 0u; i < QPC * DT; ++i) {
            noc_async_read_page(q_base_tile + i, q_acc, q_l1);
            q_l1 += 2048u;
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, QPC * DT);

        constexpr uint32_t kv_tile_bytes = K_IS_BF8 ? 1088u : 2048u;
        uint32_t pt_cache_base = 0xFFFFFFFFu;
        uint32_t pt_cache[64];

        auto get_phys_blk = [&](uint32_t abs_blk) -> uint32_t {
            const uint32_t vblk = IS_SWA ? (abs_blk % SWA_BLKS) : abs_blk;
            const uint32_t cbase = vblk & ~63u;
            if (cbase != pt_cache_base) {
                uint32_t cnt = 64u;
                const uint32_t row_elems = IS_SWA ? SWA_BLKS : MAX_BLKS;
                if (cbase + cnt > row_elems) cnt = row_elems - cbase;
                const uint32_t tmp_l1 = get_write_ptr(cb_mblk);
                noc_async_read(pt_row_noc + cbase * 4u, tmp_l1, cnt * 4u);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp_l1);
                for (uint32_t i = 0u; i < cnt; ++i) pt_cache[i] = tp[i];
                pt_cache_base = cbase;
            }
            return pt_cache[vblk & 63u];
        };

        for (uint32_t abs_blk = my_b0; abs_blk < my_b1; ++abs_blk) {
            const uint32_t phys_blk = get_phys_blk(abs_blk);
            const uint32_t kv_base_tile = (phys_blk * NKV_LOC + h_kv) * KV_TILES;
            const bool has_mask = (abs_blk >= hi_mask_start) || (IS_SWA && abs_blk < lo_mask_end);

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
    // Per-level tree semaphores (id = 0..6 for stride = 1,2,4,8,16,32,64 -> up to 128 cores)
    // eliminates cross-level arrival races! SEM_ACK = 7.
    uint32_t sem_lvl_addrs[7];
    for (uint32_t lv = 0u; lv < 7u; ++lv) {
        sem_lvl_addrs[lv] = get_semaphore(lv);
    }
    const uint32_t sem_ack_addr  = get_semaphore(SEM_ACK);

    const auto pos_acc_b = TensorAccessor(pos_args, pos_addr);
    const uint32_t b_scratch = get_write_ptr(cb_tctl);
    noc_async_read(pos_acc_b.get_noc_addr(0u), b_scratch, pos_tile_bytes);
    noc_async_read_barrier();
    const uint32_t pos_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_scratch)[batch_b];
    const uint32_t win_min = (IS_SWA && pos_b + 1u > SWA_WIN) ? (pos_b + 1u - SWA_WIN) : 0u;
    const uint32_t abs_b0  = win_min / BLK_TOKS;
    const uint32_t abs_b1  = (pos_b + 16u + BLK_TOKS - 1u) / BLK_TOKS;
    const uint32_t total_blks = (abs_b1 > abs_b0) ? (abs_b1 - abs_b0) : 0u;
    const uint32_t eff_sk = (total_blks > 0u && total_blks < sk_n) ? total_blks : (total_blks == 0u ? 1u : sk_n);

    // Inactive workers exit immediately!
    if (sk_rank >= eff_sk) {
        return;
    }

    // Static L1 addresses of self partial buffers (identical on all cores!)
    constexpr uint32_t O_BYTES = QPC * DT * 4096u;
    constexpr uint32_t M_BYTES = QPC * 4096u;
    constexpr uint32_t L_BYTES = QPC * 4096u;
    const uint32_t po_base = get_read_ptr(cb_po0);
    const uint32_t pm_base = get_read_ptr(cb_pm0);
    const uint32_t pl_base = get_read_ptr(cb_pl0);

    // Wait for TRISC to produce initial worker partial in cb_po0 / cb_pm0 / cb_pl0
    cb_wait_front(cb_po0, QPC * DT);
    cb_wait_front(cb_pm0, QPC);
    cb_wait_front(cb_pl0, QPC);

    // O(log2 eff_sk) Binary-Tree Merge with per-level semaphores (100% race-free for ANY eff_sk!)
    volatile tt_l1_ptr uint32_t* ack_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ack_addr);

    uint32_t lvl = 0u;
    for (uint32_t stride = 1u; stride < eff_sk; stride <<= 1u, ++lvl) {
        const uint32_t step = stride << 1u;
        if ((sk_rank & (step - 1u)) == 0u) {
            const uint32_t peer = sk_rank + stride;
            if (peer < eff_sk) {
                volatile tt_l1_ptr uint32_t* tree_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_lvl_addrs[lvl]);
                noc_semaphore_wait(tree_ptr, 1u);
                noc_semaphore_set(tree_ptr, 0u);

                const uint32_t packed = get_arg_val<uint32_t>(11u + peer);
                const uint32_t px = packed & 0xFFu;
                const uint32_t py = (packed >> 8) & 0xFFu;

                // Pull peer (O, m, l) in ONE parallel async NOC burst!
                cb_reserve_back(cb_peer_o, QPC * DT);
                cb_reserve_back(cb_peer_m, QPC);
                cb_reserve_back(cb_peer_l, QPC);
                noc_async_read(get_noc_addr(px, py, po_base), get_write_ptr(cb_peer_o), O_BYTES);
                noc_async_read(get_noc_addr(px, py, pm_base), get_write_ptr(cb_peer_m), M_BYTES);
                noc_async_read(get_noc_addr(px, py, pl_base), get_write_ptr(cb_peer_l), L_BYTES);
                noc_async_read_barrier();

                // Ack peer immediately so peer can exit!
                noc_semaphore_inc(get_noc_addr(px, py, sem_ack_addr), 1u);

                cb_push_back(cb_peer_o, QPC * DT);
                cb_push_back(cb_peer_m, QPC);
                cb_push_back(cb_peer_l, QPC);

                // Tell TRISC to merge (self, peer) -> self (cmd = 1).
                // TRISC pops cb_tctl ONLY after pushing & waiting updated cb_p{o,m,l}0,
                // so cb_reserve_back(cb_tctl, 2u) is a strict happens-before barrier!
                cb_reserve_back(cb_tctl, 1u);
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tctl))[0] = 1u;
                cb_push_back(cb_tctl, 1u);
                cb_reserve_back(cb_tctl, 2u);
            }
        } else if ((sk_rank & (step - 1u)) == stride) {
            const uint32_t parent = sk_rank - stride;
            const uint32_t packed = get_arg_val<uint32_t>(11u + parent);
            const uint32_t px = packed & 0xFFu;
            const uint32_t py = (packed >> 8) & 0xFFu;
            noc_semaphore_inc(get_noc_addr(px, py, sem_lvl_addrs[lvl]), 1u);
            noc_semaphore_wait(ack_ptr, 1u);
            noc_semaphore_set(ack_ptr, 0u);
            // Tell TRISC to exit cleanly (cmd = 0)
            cb_reserve_back(cb_tctl, 1u);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tctl))[0] = 0u;
            cb_push_back(cb_tctl, 1u);
            return;
        }
    }

    // Only sk_rank == 0 reaches here! Tell TRISC to finalize O / l -> cb_out (cmd = 2)
    cb_reserve_back(cb_tctl, 1u);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tctl))[0] = 2u;
    cb_push_back(cb_tctl, 1u);

    const auto out_acc = TensorAccessor(out_args, out_addr);
    const uint32_t out_base = (g_idx * QT + qt_base) * DT;
    cb_wait_front(cb_out, QPC * DT);
    uint32_t ol1 = get_read_ptr(cb_out);
    for (uint32_t i = 0u; i < QPC * DT; ++i) {
        noc_async_write_page(out_base + i, out_acc, ol1);
        ol1 += 2048u;
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, QPC * DT);
#endif
}
