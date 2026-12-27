#ifndef MUSE_FAST_EXP
#define MUSE_FAST_EXP 0
#endif
// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_verify_attn_v4_compute.cpp: Round 2 SyncFull (8 FP32 DEST tiles) K_BLK=2 (128 keys/softmax)
// + Zero-PassB + Fused SFPU + Wait-Free Push-Tree Flash-Verify Attention Compute!
//
// Requires dst_full_sync_en=True + fp32_dest_acc_en=True (Blackhole gives dst[0..7] FP32!).
//
// For unmasked 2-block pairs (128 keys, 95%+ of all blocks at SWA-2048 & 64k/128k!):
//   dst[0..3] = S0, S1, S2, S3 -> P0, P1, P2, P3 (packed bf16 -> cb_p)
//   dst[4]    = m_new                            (packed fp32 -> m_cur)
//   dst[5]    = alpha = exp(m_prev - m_new)      (packed fp32 -> cb_alpha)
//   dst[6]    = l_new = rowsum(P0..P3) + l_prev * alpha  (packed fp32 -> l_new)
//   dst[7]    = l_prev (scratch)
//
// Result:
//   - 100% ELIMINATES Pass B (copy_tile(cb_p) + extra tile_regs barrier)!
//   - 2.0x FEWER O_prev pack/unpack/rescale passes!
//   - 2.0x FEWER exp(alpha) / m_prev / l_prev passes!
//   - 3.0x FEWER tile_regs barriers & HW reconfigs!
//   - Fused rowmax+clamp+max_diff+sub in ONE SFPI dispatch!
//   - Exact exp_tile<false>, pure FP32 DEST online softmax & merge!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Fused rowmax(dst[0..NKT-1]) + clamp(-1e15) + update w/ m_prev(dst[5]) + subtract m_new!
// Writes m_new -> dst[4] (128), (m_prev - m_new) -> dst[5] (160) when has_prev!=0.
template <int NKT>
FORCE_INLINE void rowmax_n_update_sub_sfpi(const std::uint32_t has_prev) {
    const sfpi::vFloat floor_v = -1.0e15f;
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat m = sfpi::dst_reg[rb];
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[rb + 1]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[8 + rb]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[9 + rb]));
#pragma GCC unroll 4
        for (int kt = 1; kt < NKT; ++kt) {
            const int b = kt * 32;
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[b + rb]));
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[b + rb + 1]));
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[b + 8 + rb]));
            m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[b + 9 + rb]));
        }
        sfpi::vFloat v = sfpi::vFloat(sfpi::subvec_shflror1(m));
        m = sfpi::max(m, v);
        v = sfpi::vFloat(sfpi::subvec_shflror1(m));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        m = sfpi::max(m, v);
        v = sfpi::vFloat(sfpi::subvec_shflror1(m));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        m = sfpi::max(m, v);
        m = sfpi::max(m, floor_v);
        if (has_prev) {
            sfpi::vFloat mp = sfpi::dst_reg[160 + rb];
            sfpi::vFloat mn = sfpi::max(m, mp);
            sfpi::dst_reg[160 + rb]     = mp - mn;
            sfpi::dst_reg[160 + rb + 1] = mp - mn;
            sfpi::dst_reg[160 + 8 + rb] = mp - mn;
            sfpi::dst_reg[160 + 9 + rb] = mp - mn;
            m = mn;
        }
        sfpi::dst_reg[128 + rb]     = m;
        sfpi::dst_reg[128 + rb + 1] = m;
        sfpi::dst_reg[128 + 8 + rb] = m;
        sfpi::dst_reg[128 + 9 + rb] = m;
#pragma GCC unroll 4
        for (int kt = 0; kt < NKT; ++kt) {
            const int b = kt * 32;
            sfpi::dst_reg[b + rb]          = sfpi::vFloat(sfpi::dst_reg[b + rb]) - m;
            sfpi::dst_reg[b + rb + 1]      = sfpi::vFloat(sfpi::dst_reg[b + rb + 1]) - m;
            sfpi::dst_reg[b + 8 + rb]      = sfpi::vFloat(sfpi::dst_reg[b + 8 + rb]) - m;
            sfpi::dst_reg[b + 9 + rb]      = sfpi::vFloat(sfpi::dst_reg[b + 9 + rb]) - m;
        }
    }
}

// Fused rowsum(dst[0..NKT-1]) (+ l_prev(dst[7]) * alpha(dst[5]) when has_prev!=0) -> dst[6] (192)!
template <int NKT>
FORCE_INLINE void rowsum_n_update_l_sfpi(const std::uint32_t has_prev) {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
#pragma GCC unroll 4
        for (int kt = 1; kt < NKT; ++kt) {
            const int b = kt * 32;
            s = s + ((sfpi::vFloat(sfpi::dst_reg[b + rb]) + sfpi::vFloat(sfpi::dst_reg[b + rb + 1]))
                  +  (sfpi::vFloat(sfpi::dst_reg[b + 8 + rb]) + sfpi::vFloat(sfpi::dst_reg[b + 9 + rb])));
        }
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(s));
        sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        if (has_prev) {
            s = s + sfpi::vFloat(sfpi::dst_reg[224 + rb]) * sfpi::vFloat(sfpi::dst_reg[160 + rb]);
        }
        sfpi::dst_reg[192 + rb]     = s;
        sfpi::dst_reg[192 + rb + 1] = s;
        sfpi::dst_reg[192 + 8 + rb] = s;
        sfpi::dst_reg[192 + 9 + rb] = s;
    }
}

FORCE_INLINE void lse_max_diffs_sfpi() {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat mn = sfpi::dst_reg[0 * dst_tile_size_sfpi];
        sfpi::vFloat ma = sfpi::dst_reg[1 * dst_tile_size_sfpi];
        sfpi::vFloat mx = sfpi::max(mn, ma);
        sfpi::dst_reg[2 * dst_tile_size_sfpi] = mx;
        sfpi::dst_reg[0 * dst_tile_size_sfpi] = mn - mx;
        sfpi::dst_reg[1 * dst_tile_size_sfpi] = ma - mx;
        sfpi::dst_reg++;
    }
}

FORCE_INLINE void fill_const_tile_sfpi() {
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::dst_reg[d] = -1.0e15f;
        sfpi::dst_reg[8 + d] = -1.0e15f;
        sfpi::dst_reg[16 + d] = -1.0e15f;
        sfpi::dst_reg[24 + d] = -1.0e15f;
    }
}

} // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t DT = 4u;

FORCE_INLINE void copy_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
}
FORCE_INLINE void add_init(uint32_t cb0, uint32_t cb1, bool acc_to_dest = false) {
    reconfig_data_format(cb0, cb1);
    add_tiles_init(cb0, cb1, acc_to_dest);
}
FORCE_INLINE void mul_init(uint32_t cb0, uint32_t cb1) {
    reconfig_data_format(cb0, cb1);
    mul_tiles_init(cb0, cb1);
}
FORCE_INLINE void mul_bcast_cols_init(uint32_t cb0, uint32_t cb1) {
    reconfig_data_format(cb0, cb1);
    mul_bcast_cols_init_short(cb0, cb1);
}

constexpr uint32_t cb_q      = 0u;
constexpr uint32_t cb_k      = 1u;   // 4 * 8 kv
constexpr uint32_t cb_v      = 2u;   // 4 * 8 kv
constexpr uint32_t cb_mask   = 3u;
constexpr uint32_t cb_zero   = 4u;
constexpr uint32_t cb_ctl    = 5u;
constexpr uint32_t cb_mblk   = 6u;

constexpr uint32_t cb_p      = 7u;   // QPC * 4 bf16 (up to 4 K-tiles per QT!)
constexpr uint32_t cb_alpha  = 8u;   // QPC fp32
constexpr uint32_t cb_aself  = 9u;   // 1 fp32

constexpr uint32_t cb_m0     = 10u;
constexpr uint32_t cb_m1     = 11u;
constexpr uint32_t cb_l0     = 12u;
constexpr uint32_t cb_l1     = 13u;
constexpr uint32_t cb_o0     = 14u;
constexpr uint32_t cb_o1     = 15u;

constexpr uint32_t cb_peer_o = 16u;
constexpr uint32_t cb_peer_m = 17u;
constexpr uint32_t cb_peer_l = 18u;
constexpr uint32_t cb_tctl   = 19u;
constexpr uint32_t cb_out    = 20u;
constexpr uint32_t cb_s1done = 21u;
constexpr uint32_t cb_mtmp   = 22u;  // 4 fp32

FORCE_INLINE uint32_t cb_peek_u32(uint32_t cb_id) {
    uint32_t val = 0u;
    CircularBuffer cb(cb_id);
    cb.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_id).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        val = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, val);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, val);
    }));
    MATH(({ val = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ val = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return val;
}

FORCE_INLINE void cb_pop_2u32(uint32_t cb_id, uint32_t& w0, uint32_t& w1) {
    CircularBuffer cb(cb_id);
    cb.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_id).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        w0 = p[0]; w1 = p[1];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, w0);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, w0);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, w1);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, w1);
    }));
    MATH(({
        w0 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    PACK(({
        w0 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        w1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    cb.pop_front(1);
}

} // namespace

void kernel_main() {
    constexpr uint32_t QPC = get_compile_time_arg_val(0);
    constexpr uint32_t NEGINF15_BITS = 0xD8635FA9u;

    CircularBuffer cq(cb_q), ck(cb_k), cv(cb_v), cmask(cb_mask), czero(cb_zero);
    CircularBuffer cp(cb_p), calpha(cb_alpha), caself(cb_aself), cmtmp(cb_mtmp);
    CircularBuffer cout(cb_out), cs1done(cb_s1done), ctctl(cb_tctl);

    const uint32_t m_slots[2] = {cb_m0, cb_m1};
    const uint32_t l_slots[2] = {cb_l0, cb_l1};
    const uint32_t o_slots[2] = {cb_o0, cb_o1};

    compute_kernel_hw_startup(cb_k, cb_q, cb_p);
    czero.wait_front(1);

    uint32_t my_n = 0u, is_active = 0u, mask_lo_cnt = 0u, mask_hi_ch = 0u;
    cb_pop_2u32(cb_ctl, my_n, is_active);
    cb_pop_2u32(cb_mblk, mask_lo_cnt, mask_hi_ch);
    if (!is_active) {
        czero.pop_front(1);
        return;
    }

    uint32_t prev_s = 0u;
    uint32_t cur_s  = 1u;

    if (my_n == 0u) {
        CircularBuffer cm0(cb_m0), cl0(cb_l0), co0(cb_o0);
        co0.reserve_back(QPC * DT);
        cm0.reserve_back(QPC);
        cl0.reserve_back(QPC);
        copy_init(cb_zero);
        tile_regs_acquire();
        copy_tile(cb_zero, 0u, 0u);
        add_binary_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::fill_const_tile_sfpi, 1, VectorMode::RC)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_o0);
        for (uint32_t i = 0u; i < QPC * DT; ++i) pack_tile(0u, cb_o0);
        for (uint32_t qt = 0u; qt < QPC; ++qt) pack_tile(1u, cb_m0);
        for (uint32_t qt = 0u; qt < QPC; ++qt) pack_tile(0u, cb_l0);
        tile_regs_release();
        co0.push_back(QPC * DT);
        cm0.push_back(QPC);
        cl0.push_back(QPC);
        co0.wait_front(QPC * DT);
        cm0.wait_front(QPC);
        cl0.wait_front(QPC);
        prev_s = 0u;
    } else {
        cq.wait_front(QPC * DT);

        for (uint32_t ch = 0u; ch < my_n; ) {
            const bool can_pair = ((ch & 1u) == 0u) && (ch + 1u < my_n) && (ch >= mask_lo_cnt) && (ch + 1u < mask_hi_ch);
            const uint32_t step_blks = can_pair ? 2u : 1u;
            const uint32_t kv_t      = can_pair ? 16u : 8u;
            const uint32_t n_kt      = can_pair ? 4u : 2u;
            const bool has_mask      = !can_pair && ((ch < mask_lo_cnt) || (ch >= mask_hi_ch));
            const bool has_prev      = (ch > 0u);

            const uint32_t m_prev_id = m_slots[prev_s], m_cur_id = m_slots[cur_s];
            const uint32_t l_prev_id = l_slots[prev_s], l_new_id = l_slots[cur_s];
            const uint32_t o_prev_id = o_slots[prev_s], o_next_id = o_slots[cur_s];

            CircularBuffer cm_prev(m_prev_id), cm_cur(m_cur_id);
            CircularBuffer cl_prev(l_prev_id), cl_new(l_new_id);
            CircularBuffer co_prev(o_prev_id), co_next(o_next_id);

            ck.wait_front(kv_t);
            if (has_mask) cmask.wait_front(2u);
            if (has_prev) {
                cm_prev.wait_front(QPC);
                cl_prev.wait_front(QPC);
                co_prev.wait_front(QPC * DT);
            }
            cm_cur.reserve_back(QPC);
            cl_new.reserve_back(QPC);
            co_next.reserve_back(QPC * DT);
            cp.reserve_back(QPC * 4u);
            if (has_prev) calpha.reserve_back(QPC);

            // ---------------- Phase A (SyncFull 8 FP32 tiles — ZERO Pass B!!) ----------------
            for (uint32_t qt = 0u; qt < QPC; ++qt) {
                const uint32_t qb = qt * DT;
                tile_regs_acquire();
                reconfig_data_format(cb_k, cb_q);
                matmul_init(cb_q, cb_k, /*transpose=*/1);
                if (can_pair) {
                    for (uint32_t kt = 0u; kt < 4u; ++kt) {
                        const uint32_t kb = kt * DT;
                        for (uint32_t d = 0u; d < DT; ++d) {
                            matmul_tiles(cb_q, cb_k, qb + d, kb + d, kt);
                        }
                    }
                } else {
                    for (uint32_t kt = 0u; kt < 2u; ++kt) {
                        const uint32_t kb = kt * DT;
                        for (uint32_t d = 0u; d < DT; ++d) {
                            matmul_tiles(cb_q, cb_k, qb + d, kb + d, kt);
                        }
                    }
                    if (has_mask) {
                        add_init(cb_zero, cb_mask, /*acc_to_dest=*/true);
                        add_tiles(cb_zero, cb_mask, 0u, 0u, 0u);
                        add_tiles(cb_zero, cb_mask, 0u, 1u, 1u);
                    }
                }
                if (has_prev) {
                    copy_init(m_prev_id);
                    copy_tile(m_prev_id, qt, 5u);
                    copy_tile(l_prev_id, qt, 7u);
                }
                add_binary_tile_init();
                if (can_pair) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_n_update_sub_sfpi<4>, 0, VectorMode::C, has_prev ? 1u : 0u)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_n_update_sub_sfpi<2>, 0, VectorMode::C, has_prev ? 1u : 0u)));
                }
                exp_tile_init<(MUSE_FAST_EXP != 0), 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<(MUSE_FAST_EXP != 0), false, InputClamping::ClampToNegative>(0u);
                exp_tile<(MUSE_FAST_EXP != 0), false, InputClamping::ClampToNegative>(1u);
                if (can_pair) {
                    exp_tile<(MUSE_FAST_EXP != 0), false, InputClamping::ClampToNegative>(2u);
                    exp_tile<(MUSE_FAST_EXP != 0), false, InputClamping::ClampToNegative>(3u);
                }
                if (has_prev) {
                    exp_tile<(MUSE_FAST_EXP != 0), false, InputClamping::ClampToNegative>(5u);
                }
                add_binary_tile_init();
                if (can_pair) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_n_update_l_sfpi<4>, 0, VectorMode::C, has_prev ? 1u : 0u)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_n_update_l_sfpi<2>, 0, VectorMode::C, has_prev ? 1u : 0u)));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_p);
                pack_tile(0u, cb_p);
                pack_tile(1u, cb_p);
                if (can_pair) {
                    pack_tile(2u, cb_p);
                    pack_tile(3u, cb_p);
                } else {
                    // Pad 2 dummy tiles so cb_p fifo_rd_ptr/wr_ptr stays 0-aligned & qt stride is always 4!
                    pack_tile(0u, cb_p);
                    pack_tile(0u, cb_p);
                }
                pack_reconfig_data_format(m_cur_id);
                pack_tile(4u, m_cur_id);
                pack_tile(6u, l_new_id);
                if (has_prev) pack_tile(5u, cb_alpha);
                tile_regs_release();
            }

            cp.push_back(QPC * 4u);
            cp.wait_front(QPC * 4u);
            if (has_prev) {
                calpha.push_back(QPC);
                calpha.wait_front(QPC);
            }

            // ---------------- Phase C: O_next = O_prev * alpha + P @ V ----------------
            cv.wait_front(kv_t);
            if (!has_prev) {
                reconfig_data_format(cb_v, cb_p);
                matmul_init(cb_p, cb_v, /*transpose=*/0);
                for (uint32_t qt = 0u; qt < QPC; ++qt) {
                    const uint32_t pb = qt * 4u;
                    tile_regs_acquire();
                    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                        const uint32_t vb = kt * DT;
                        for (uint32_t d = 0u; d < DT; ++d) {
                            matmul_tiles(cb_p, cb_v, pb + kt, vb + d, d);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, o_next_id);
                    tile_regs_release();
                }
            } else {
                for (uint32_t qt = 0u; qt < QPC; ++qt) {
                    const uint32_t qb = qt * DT;
                    const uint32_t pb = qt * 4u;
                    tile_regs_acquire();
                    mul_bcast_cols_init(o_prev_id, cb_alpha);
                    for (uint32_t d = 0u; d < DT; ++d) {
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qb + d, qt, d);
                    }
                    reconfig_data_format(cb_v, cb_p);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                        const uint32_t vb = kt * DT;
                        for (uint32_t d = 0u; d < DT; ++d) {
                            matmul_tiles(cb_p, cb_v, pb + kt, vb + d, d);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, o_next_id);
                    tile_regs_release();
                }
                calpha.pop_front(QPC);
            }

            cp.pop_front(QPC * 4u);
            cm_cur.push_back(QPC);
            cl_new.push_back(QPC);
            co_next.push_back(QPC * DT);

            ck.pop_front(kv_t);
            if (has_mask) cmask.pop_front(2u);
            cv.pop_front(kv_t);
            if (has_prev) {
                cm_prev.pop_front(QPC);
                cl_prev.pop_front(QPC);
                co_prev.pop_front(QPC * DT);
            }
            const uint32_t tmp = prev_s;
            prev_s = cur_s;
            cur_s = tmp;
            ch += step_blks;
        }
        cq.pop_front(QPC * DT);

        CircularBuffer cm_fin(m_slots[prev_s]), cl_fin(l_slots[prev_s]), co_fin(o_slots[prev_s]);
        cm_fin.wait_front(QPC);
        cl_fin.wait_front(QPC);
        co_fin.wait_front(QPC * DT);
    }

    // Write exact final Stage-1 slot into cb_s1done and push (ordered AFTER all Stage-1 PACK pushes!)
    cs1done.reserve_back(1u);
    PACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_s1done).fifo_wr_ptr << 4);
        p[0] = prev_s;
    }));
    cs1done.push_back(1u);

    // ------------------------------------------------------------------ Stage 2: Zero-Copy Ping-Pong Push-Tree Merge
    while (true) {
        const uint32_t msg = cb_peek_u32(cb_tctl);
        const uint32_t cmd = msg & 0xFu;
        if (cmd == 0u) {
            ctctl.pop_front(1);
            break;
        }
        const uint32_t src_s = (msg >> 4) & 0x1u;
        const uint32_t dst_s = src_s ^ 1u;
        const uint32_t m_src = m_slots[src_s], l_src = l_slots[src_s], o_src = o_slots[src_s];
        const uint32_t m_dst = m_slots[dst_s], l_dst = l_slots[dst_s], o_dst = o_slots[dst_s];
        CircularBuffer cm_src(m_src), cl_src(l_src), co_src(o_src);

        if (cmd == 1u) {
            const uint32_t lvl = (msg >> 8) & 0xFu;
            const uint32_t p_m_off = lvl * QPC;
            const uint32_t p_l_off = lvl * QPC;
            const uint32_t p_o_off = lvl * QPC * DT;

            CircularBuffer cm_dst(m_dst), cl_dst(l_dst), co_dst(o_dst);
            cm_dst.reserve_back(QPC);
            cl_dst.reserve_back(QPC);
            co_dst.reserve_back(QPC * DT);

            for (uint32_t qt = 0u; qt < QPC; ++qt) {
                calpha.reserve_back(1u);
                caself.reserve_back(1u);
                copy_init(cb_peer_m);
                tile_regs_acquire();
                copy_tile(cb_peer_m, p_m_off + qt, 0u);
                copy_tile(m_src, qt, 1u);
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::lse_max_diffs_sfpi, 0, VectorMode::RC)));
                exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<false, false, InputClamping::ClampToNegative>(0u);
                exp_tile<false, false, InputClamping::ClampToNegative>(1u);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_alpha);
                pack_tile(0u, cb_alpha);
                pack_tile(1u, cb_aself);
                pack_tile(2u, m_dst);
                tile_regs_release();
                calpha.push_back(1u);
                caself.push_back(1u);
                calpha.wait_front(1u);
                caself.wait_front(1u);

                mul_init(cb_peer_l, cb_alpha);
                tile_regs_acquire();
                mul_tiles(cb_peer_l, cb_alpha, p_l_off + qt, 0u, 0u);
                mul_tiles(l_src, cb_aself, qt, 0u, 1u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, l_dst);
                tile_regs_release();

                const uint32_t qb = qt * DT;
                cmtmp.reserve_back(DT);
                mul_bcast_cols_init(cb_peer_o, cb_alpha);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < DT; ++d) {
                    mul_tiles_bcast_cols(cb_peer_o, cb_alpha, p_o_off + qb + d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, cb_mtmp);
                tile_regs_release();
                cmtmp.push_back(DT);
                cmtmp.wait_front(DT);

                // SyncFull 8-tile: ALL 4 O tiles in ONE pass (was 2 passes in v3!!)!
                tile_regs_acquire();
                mul_bcast_cols_init(o_src, cb_aself);
                for (uint32_t d = 0u; d < DT; ++d) {
                    mul_tiles_bcast_cols(o_src, cb_aself, qb + d, 0u, d);
                }
                copy_init(cb_mtmp);
                for (uint32_t d = 0u; d < DT; ++d) {
                    copy_tile(cb_mtmp, d, DT + d);
                }
                add_binary_tile_init();
                for (uint32_t d = 0u; d < DT; ++d) {
                    add_binary_tile(d, DT + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, o_dst);
                tile_regs_release();

                cmtmp.pop_front(DT);
                calpha.pop_front(1u);
                caself.pop_front(1u);
            }

            cm_dst.push_back(QPC);
            cl_dst.push_back(QPC);
            co_dst.push_back(QPC * DT);
            cm_src.pop_front(QPC);
            cl_src.pop_front(QPC);
            co_src.pop_front(QPC * DT);

            cm_dst.wait_front(QPC);
            cl_dst.wait_front(QPC);
            co_dst.wait_front(QPC * DT);
            ctctl.pop_front(1);
        } else if (cmd == 2u) {
            cout.reserve_back(QPC * DT);
            for (uint32_t qt = 0u; qt < QPC; ++qt) {
                const uint32_t qb = qt * DT;
                calpha.reserve_back(1u);
                copy_init(l_src);
                recip_tile_init();
                tile_regs_acquire();
                copy_tile(l_src, qt, 0u);
                recip_tile(0u, VectorMode::C);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_alpha);
                pack_tile(0u, cb_alpha);
                tile_regs_release();
                calpha.push_back(1u);
                calpha.wait_front(1u);

                mul_bcast_cols_init(o_src, cb_alpha);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < DT; ++d) {
                    mul_tiles_bcast_cols(o_src, cb_alpha, qb + d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, cb_out);
                tile_regs_release();
                calpha.pop_front(1u);
            }
            cout.push_back(QPC * DT);
            cm_src.pop_front(QPC);
            cl_src.pop_front(QPC);
            co_src.pop_front(QPC * DT);
            ctctl.pop_front(1);
            break;
        }
    }

    czero.pop_front(1);
}
