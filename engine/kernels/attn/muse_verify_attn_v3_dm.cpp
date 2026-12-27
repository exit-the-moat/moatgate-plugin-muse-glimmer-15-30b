// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_verify_attn_v3_dm.cpp: Round 2 Wait-Free Push-Tree Split-K Flash-Verify Attention DM
// for Muse-Glimmer-1.5-30B (HD=128, BLK=64, R=16 packed 2 heads/tile, BF16 & BF8 paged KV).
//
// Key v3 wins over v2:
//   - Wait-free per-level PUSH-tree: child blasts (O, m, l) DIRECTLY into parent's cb_peer[lvl]
//     slot via noc_async_write -> barrier -> noc_semaphore_inc(parent, sem_lvl[lvl]) -> EXIT!
//   - ZERO SEM_ACK round-trip latency!
//   - ZERO Stage-1 final copy (cb_o_fin -> cb_po0)!
//   - ZERO Stage-2 copy-back (cb_o0 -> cb_po0)! Ping-pongs directly between slot 0 & slot 1!
//   - Per-level semaphores (id=0..6, up to 128 cores) -> 100% race-free for ANY non-pow2 eff_sk!
//
// Compile-time args:
//   [0] QPC, [1] QT, [2] NKV_LOC, [3] MAX_BLKS, [4] IS_SWA, [5] SWA_WIN, [6] SWA_BLKS,
//   [7] K_IS_BF8, [8] LVL_CAP (7)
//   Then TensorAccessorArgs for: q, k_cache, v_cache, page_table, pos_tensor, out
//
// Runtime args per core:
//   [0..5] q, k, v, pt, pos, out addrs
//   [6] batch_b, [7] h_kv, [8] qt_base, [9] sk_rank, [10] sk_n
//   [11 .. 11+sk_n-1] packed (noc_x | (noc_y << 8))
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

constexpr uint32_t cb_m0     = 10u;  // QPC fp32 (slot 0)
constexpr uint32_t cb_m1     = 11u;  // QPC fp32 (slot 1)
constexpr uint32_t cb_l0     = 12u;  // QPC fp32 (slot 0)
constexpr uint32_t cb_l1     = 13u;  // QPC fp32 (slot 1)
constexpr uint32_t cb_o0     = 14u;  // QPC * 4 fp32 (slot 0)
constexpr uint32_t cb_o1     = 15u;  // QPC * 4 fp32 (slot 1)

// Per-level incoming peer buffers (size = LVL_CAP * slot_size; static base L1 addrs!)
constexpr uint32_t cb_peer_o = 16u;  // LVL_CAP * QPC * 4 fp32
constexpr uint32_t cb_peer_m = 17u;  // LVL_CAP * QPC fp32
constexpr uint32_t cb_peer_l = 18u;  // LVL_CAP * QPC fp32

// Control mailbox BRISC -> TRISC: packed u32 = cmd | (src_slot << 4) | (lvl << 8)
//   cmd: 0=exit, 1=merge(src_slot, peer[lvl]) -> (1-src_slot), 2=finalize(src_slot) -> cb_out
constexpr uint32_t cb_tctl   = 19u;  // 2 * 64B u32
constexpr uint32_t cb_out    = 20u;  // QPC * 4 bf16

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
    constexpr uint16_t NEGINF_BF16 = 0xF149u;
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
    constexpr uint32_t LVL_CAP  = get_compile_time_arg_val(8);
    (void)LVL_CAP;

    constexpr uint32_t cta_off = 9u;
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
    uint32_t sem_lvl_addrs[7];
    for (uint32_t lv = 0u; lv < 7u; ++lv) sem_lvl_addrs[lv] = get_semaphore(lv);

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

    if (sk_rank >= eff_sk) {
        return;
    }

    const uint32_t per = total_blks / eff_sk;
    const uint32_t rem = total_blks % eff_sk;
    const uint32_t my_n = per + (sk_rank < rem ? 1u : 0u);

    // Compute exact initial slot produced by Stage 1:
    //   my_n == 0 -> slot 0
    //   my_n == 1 -> ch=0 wrote slot 1 -> slot 1
    //   my_n == 2 -> ch=0 wrote slot 1, ch=1 wrote slot 0 -> slot 0
    //   In general: cur_slot = (my_n & 1u)
    uint32_t cur_slot = (my_n & 1u);

    constexpr uint32_t O_BYTES = QPC * DT * 4096u;
    constexpr uint32_t M_BYTES = QPC * 4096u;
    constexpr uint32_t L_BYTES = QPC * 4096u;

    const uint32_t o_addr_slot[2] = {get_read_ptr(cb_o0), get_read_ptr(cb_o1)};
    const uint32_t m_addr_slot[2] = {get_read_ptr(cb_m0), get_read_ptr(cb_m1)};
    const uint32_t l_addr_slot[2] = {get_read_ptr(cb_l0), get_read_ptr(cb_l1)};
    const uint32_t peer_o_base = get_write_ptr(cb_peer_o);
    const uint32_t peer_m_base = get_write_ptr(cb_peer_m);
    const uint32_t peer_l_base = get_write_ptr(cb_peer_l);

    // Wait for TRISC Stage 1 to signal completion via cb_tctl? NO, use cb_wait_front on
    // the exact output slot! Since Stage 1 exits leaving cur_slot full, wait on cb_o{0/1}!
    // Wait: if my_n is odd, TRISC finishes leaving cb_o1 full (slot 1); if even, cb_o0 (slot 0)!
    // Even safer: wait on cb_tctl? No, TRISC is producer of cb_o{0,1}/cb_m{0,1}/cb_l{0,1},
    // so BRISC simply waits on the exact Stage 1 completion flag: cb_peer_o is NOT pushed by TRISC,
    // wait — BRISC only sees cb_o0.tiles_received written by PACK!
    // Wait: Stage 1 runs ch = 0..my_n-1, so cb_o{0/1} gets pushed multiple times; to wait for the
    // *FINAL* push, wait for cb_o0/o1 to hold QPC*DT? No, in Stage 1 TRISC pops old slot AFTER
    // pushing new slot, so checking `cb_wait_front(cb_o{s}, QPC*DT)` could catch an intermediate ch!
    // Fix: use 1-word Stage-1 done signal via `sem_lvl_addrs[7]`? NO, use `cb_ctl`?
    // Even cleaner: TRISC packs a 1-slot dummy push to `cb_out`? NO — `cb_s1done` (1 u32 cb_id=21)!
    constexpr uint32_t cb_s1done = 21u;
    cb_wait_front(cb_s1done, 1u);
    cb_pop_front(cb_s1done, 1u);

    uint32_t lvl = 0u;
    for (uint32_t stride = 1u; stride < eff_sk; stride <<= 1u, ++lvl) {
        const uint32_t step = stride << 1u;
        if ((sk_rank & (step - 1u)) == 0u) {
            const uint32_t peer = sk_rank + stride;
            if (peer < eff_sk) {
                volatile tt_l1_ptr uint32_t* tree_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_lvl_addrs[lvl]);
                noc_semaphore_wait(tree_ptr, 1u);
                noc_semaphore_set(tree_ptr, 0u);

                // Tell TRISC: cmd=1 (merge), src_slot=cur_slot, lvl=lvl -> writes dst=(1-cur_slot)!
                const uint32_t msg = 1u | (cur_slot << 4) | (lvl << 8);
                cb_reserve_back(cb_tctl, 1u);
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tctl))[0] = msg;
                cb_push_back(cb_tctl, 1u);
                // Happens-before barrier: waits until TRISC finishes merge & commits dst=(1-cur_slot)!
                cb_reserve_back(cb_tctl, 2u);
                cur_slot ^= 1u;
            }
        } else if ((sk_rank & (step - 1u)) == stride) {
            // WAIT-FREE PUSH: blast (O, m, l) directly into parent's peer[lvl] slot and EXIT!
            const uint32_t parent = sk_rank - stride;
            const uint32_t packed = get_arg_val<uint32_t>(11u + parent);
            const uint32_t px = packed & 0xFFu;
            const uint32_t py = (packed >> 8) & 0xFFu;
            noc_async_write(o_addr_slot[cur_slot], get_noc_addr(px, py, peer_o_base + lvl * O_BYTES), O_BYTES);
            noc_async_write(m_addr_slot[cur_slot], get_noc_addr(px, py, peer_m_base + lvl * M_BYTES), M_BYTES);
            noc_async_write(l_addr_slot[cur_slot], get_noc_addr(px, py, peer_l_base + lvl * L_BYTES), L_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, sem_lvl_addrs[lvl]), 1u);
            // Tell TRISC to exit cleanly (cmd=0)
            cb_reserve_back(cb_tctl, 1u);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tctl))[0] = 0u;
            cb_push_back(cb_tctl, 1u);
            return;
        }
    }

    // Only sk_rank == 0 reaches here! Tell TRISC to finalize (cur_slot) -> cb_out (cmd=2)
    cb_reserve_back(cb_tctl, 1u);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tctl))[0] = 2u | (cur_slot << 4);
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
