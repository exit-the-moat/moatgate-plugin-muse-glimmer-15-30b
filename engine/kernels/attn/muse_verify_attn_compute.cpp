// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_verify_attn_compute.cpp: Split-K Flash-Verify Attention compute (TRISC)
// for Muse-Glimmer-1.5-30B (HD=128, BLK=64, R=16 packed 2 heads/tile, FP32 DEST & online softmax).
//
// Adapts proven FORCE_INLINE SFPI helpers from df2_sdpa_batch_compute.cpp:
//   - Q is expected ALREADY pre-scaled by SDPA_SCALE = 3.87 / sqrt(128) (zero per-item scale pass!).
//   - Clamps m_cur >= -1e15f so SWA boundary rows with all-masked keys produce exact P=0, l=0, O=0!
//   - Outputs unnormalized FP32 (O_w, m_w, l_w) per worker, then reducer cores perform exact
//     FP32 LSE combine across all sk_n workers -> final bf16 output tile.
//
// Compile-time args:
//   [0] QT (4 for TP4, 8 for TP1/TP2)
// Runtime args:
//   [0] n_items (always 1 per call)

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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

FORCE_INLINE void rowmax_kchunk2_to_dst2_clamp_sfpi() {
    const sfpi::vFloat floor_v = -1.0e15f;
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat m = sfpi::dst_reg[rb];
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[rb + 1]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[8 + rb]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[9 + rb]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[32 + rb]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[32 + rb + 1]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[32 + 8 + rb]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[32 + 9 + rb]));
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
        // Clamp all-masked rows to -1e15f so (-1e30f - m) << 0 -> exp() == 0!
        m = sfpi::max(m, floor_v);
        sfpi::dst_reg[64 + rb]     = m;
        sfpi::dst_reg[64 + rb + 1] = m;
        sfpi::dst_reg[64 + 8 + rb] = m;
        sfpi::dst_reg[64 + 9 + rb] = m;
    }
}

FORCE_INLINE void rowsum_kchunk2_to_dst3_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
        s = s + ((sfpi::vFloat(sfpi::dst_reg[32 + rb]) + sfpi::vFloat(sfpi::dst_reg[32 + rb + 1]))
              +  (sfpi::vFloat(sfpi::dst_reg[32 + 8 + rb]) + sfpi::vFloat(sfpi::dst_reg[32 + 9 + rb])));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(s));
        sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        sfpi::dst_reg[96 + rb]     = s;
        sfpi::dst_reg[96 + rb + 1] = s;
        sfpi::dst_reg[96 + 8 + rb] = s;
        sfpi::dst_reg[96 + 9 + rb] = s;
    }
}

FORCE_INLINE void rowsum_kchunk2_to_dst0_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
        s = s + ((sfpi::vFloat(sfpi::dst_reg[32 + rb]) + sfpi::vFloat(sfpi::dst_reg[32 + rb + 1]))
              +  (sfpi::vFloat(sfpi::dst_reg[32 + 8 + rb]) + sfpi::vFloat(sfpi::dst_reg[32 + 9 + rb])));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(s));
        sfpi::vFloat t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(s));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        t = sfpi::vFloat(sfpi::subvec_shflror1(t));
        s = s + sfpi::vFloat(sfpi::subvec_shflror1(t));
        sfpi::dst_reg[rb]     = s;
        sfpi::dst_reg[rb + 1] = s;
        sfpi::dst_reg[8 + rb] = s;
        sfpi::dst_reg[9 + rb] = s;
    }
}

FORCE_INLINE void sdpa_max_and_diff_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat m = sfpi::dst_reg[in0 * dst_tile_size_sfpi];
        const sfpi::vFloat mp = sfpi::dst_reg[in1 * dst_tile_size_sfpi];
        v_if(mp > m) { m = mp; } v_endif;
        sfpi::dst_reg[out * dst_tile_size_sfpi] = m;
        sfpi::dst_reg[in1 * dst_tile_size_sfpi] = mp - m;
        sfpi::dst_reg++;
    }
}

FORCE_INLINE void sdpa_sub_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::dst_reg[out * dst_tile_size_sfpi] = sfpi::vFloat(sfpi::dst_reg[in0 * dst_tile_size_sfpi])
                                                - sfpi::vFloat(sfpi::dst_reg[in1 * dst_tile_size_sfpi]);
        sfpi::dst_reg++;
    }
}

// Compute online LSE combine factors in DEST:
//   dst[0] = o_new, dst[1] = m_new, dst[2] = l_new, dst[3] = o_acc, dst[4] = m_acc, dst[5] = l_acc
//Wait: simpler — compute (m_out, alpha_old, alpha_new) in DEST:
//   dst[0] = m_new, dst[1] = m_acc ->
//   dst[2] = max(m_new, m_acc), dst[0] = m_new - dst[2], dst[1] = m_acc - dst[2]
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

FORCE_INLINE void fill_const_tile_sfpi(const std::uint32_t val_bits) {
    union { uint32_t u; float f; } x;
    x.u = val_bits;
    const sfpi::vFloat v = x.f;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::dst_reg[d] = v;
        sfpi::dst_reg[8 + d] = v;
        sfpi::dst_reg[16 + d] = v;
        sfpi::dst_reg[24 + d] = v;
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
FORCE_INLINE void mul_init(uint32_t cb0, uint32_t cb1, bool /*acc_to_dest*/ = false) {
    reconfig_data_format(cb0, cb1);
    mul_tiles_init(cb0, cb1);
}
FORCE_INLINE void mul_bcast_cols_init(uint32_t cb0, uint32_t cb1) {
    reconfig_data_format(cb0, cb1);
    mul_bcast_cols_init_short(cb0, cb1);
}

constexpr uint32_t cb_q      = 0u;
constexpr uint32_t cb_k      = 1u;
constexpr uint32_t cb_v      = 2u;
constexpr uint32_t cb_mask   = 3u;
constexpr uint32_t cb_zero   = 4u;
constexpr uint32_t cb_ctl    = 5u;
constexpr uint32_t cb_mblk   = 6u;

constexpr uint32_t cb_p      = 7u;   // 2 bf16 tiles (reused per qt)
constexpr uint32_t cb_alpha  = 8u;   // 1 fp32 tile (reused per qt)

constexpr uint32_t cb_m0     = 9u;   // QT fp32 tiles
constexpr uint32_t cb_m1     = 10u;  // QT fp32 tiles
constexpr uint32_t cb_l0     = 11u;  // QT fp32 tiles
constexpr uint32_t cb_l1     = 12u;  // QT fp32 tiles
constexpr uint32_t cb_o0     = 13u;  // QT * 4 fp32 tiles
constexpr uint32_t cb_o1     = 14u;  // QT * 4 fp32 tiles

constexpr uint32_t cb_part_o = 16u;  // QT * 4 fp32 tiles (worker final out)
constexpr uint32_t cb_part_m = 17u;  // QT fp32 tiles
constexpr uint32_t cb_part_l = 18u;  // QT fp32 tiles

// Reducer CBs
constexpr uint32_t cb_r_o    = 20u;
constexpr uint32_t cb_r_m    = 21u;
constexpr uint32_t cb_r_l    = 22u;
constexpr uint32_t cb_r_ctl  = 23u;
constexpr uint32_t cb_out    = 24u;
constexpr uint32_t cb_r_acc  = 25u;  // 1 fp32 tile (O accumulator)
constexpr uint32_t cb_r_macc = 26u;  // 1 fp32 tile (m accumulator)
constexpr uint32_t cb_r_lacc = 27u;  // 1 fp32 tile (l accumulator)
constexpr uint32_t cb_r_anew = 28u;  // 1 fp32 tile (alpha_new)
constexpr uint32_t cb_r_aold = 29u;  // 1 fp32 tile (alpha_old)

FORCE_INLINE uint32_t cb_pop_u32(uint32_t cb_id, uint32_t idx) {
    uint32_t val = 0u;
    CircularBuffer cb(cb_id);
    cb.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_id).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        val = p[idx];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, val);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, val);
    }));
    MATH(({ val = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ val = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    cb.pop_front(1);
    return val;
}

FORCE_INLINE void cb_pop_2u32(uint32_t cb_id, uint32_t& w0, uint32_t& w1) {
    CircularBuffer cb(cb_id);
    cb.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_id).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        w0 = p[0];
        w1 = p[1];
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

FORCE_INLINE void cb_pop_4u32(uint32_t cb_id, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
    // Read 4 words sequentially using 2 proven 2-word mailbox transfers (Blackhole mailbox FIFO safe!)
    cb_pop_2u32(cb_id, w0, w1);
    cb_pop_2u32(cb_id, w2, w3);
}

} // namespace

void kernel_main() {
    constexpr uint32_t QT       = get_compile_time_arg_val(0);
    constexpr uint32_t RED_EN   = 1u;
    // Exact IEEE-754 float32 -1.0e15f: 0xD8635FA9!
    constexpr uint32_t NEGINF15_BITS = 0xD8635FA9u;

    CircularBuffer cq(cb_q), ck(cb_k), cv(cb_v), cmask(cb_mask), czero(cb_zero);
    CircularBuffer cp(cb_p), calpha(cb_alpha);
    CircularBuffer cpo(cb_part_o), cpm(cb_part_m), cpl(cb_part_l);

    compute_kernel_hw_startup(cb_k, cb_q, cb_p);
    czero.wait_front(1);

    uint32_t my_n = 0u, is_red = 0u, mask_lo_cnt = 0u, mask_hi_ch = 0u;
    cb_pop_2u32(cb_ctl, my_n, is_red);
    cb_pop_2u32(cb_mblk, mask_lo_cnt, mask_hi_ch);
    if (my_n == 0u && is_red == 0u) {
        // Inactive worker (sk_rank >= eff_sk): exit immediately!
        czero.pop_front(1);
        return;
    }

    if (my_n == 0u) {
        // Empty worker: emit O=0, m=-1e15f, l=0 directly into cb_part_*
        cpo.reserve_back(QT * DT);
        cpm.reserve_back(QT);
        cpl.reserve_back(QT);
        copy_init(cb_zero);
        tile_regs_acquire();
        copy_tile(cb_zero, 0u, 0u);
        add_binary_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::fill_const_tile_sfpi, 1, VectorMode::RC, NEGINF15_BITS)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0u; i < QT * DT; ++i) pack_tile(0u, cb_part_o);
        for (uint32_t qt = 0u; qt < QT; ++qt) pack_tile(1u, cb_part_m);
        for (uint32_t qt = 0u; qt < QT; ++qt) pack_tile(0u, cb_part_l);
        tile_regs_release();
        cpo.push_back(QT * DT);
        cpm.push_back(QT);
        cpl.push_back(QT);
    } else {
        cq.wait_front(QT * DT);

        uint32_t m_prev_id = cb_m0, m_cur_id = cb_m1;
        uint32_t l_prev_id = cb_l0, l_new_id = cb_l1;
        uint32_t o_prev_id = cb_o0, o_next_id = cb_o1;

        for (uint32_t ch = 0u; ch < my_n; ++ch) {
            ck.wait_front(8u);
            const bool has_mask = (ch < mask_lo_cnt) || (ch >= mask_hi_ch);
            if (has_mask) cmask.wait_front(2u);

            CircularBuffer cm_prev(m_prev_id), cm_cur(m_cur_id);
            CircularBuffer cl_prev(l_prev_id), cl_new(l_new_id);
            CircularBuffer co_prev(o_prev_id), co_next(o_next_id);

            if (ch > 0u) {
                cm_prev.wait_front(QT);
                cl_prev.wait_front(QT);
                co_prev.wait_front(QT * DT);
            }
            cm_cur.reserve_back(QT);
            cl_new.reserve_back(QT);
            co_next.reserve_back(QT * DT);

            // Process each Q-tile qt in [0..QT) against the SAME K/V block in L1!
            // First pass: Q[qt] @ K^T -> softmax -> P[qt] -> l_new[qt] -> wait V once -> P[qt] @ V!
            // Wait: wait V before loop so all qt reuse V cleanly, or wait V after qt=0 softmax!
            for (uint32_t qt = 0u; qt < QT; ++qt) {
                const uint32_t qb = qt * DT;

                cp.reserve_back(2u);
                if (ch > 0u) calpha.reserve_back(1u);

                tile_regs_acquire();
                reconfig_data_format(cb_k, cb_q);
                matmul_init(cb_q, cb_k, /*transpose=*/1);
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
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_kchunk2_to_dst2_clamp_sfpi, 0, VectorMode::C)));
                if (ch > 0u) {
                    copy_init(m_prev_id);
                    copy_tile(m_prev_id, qt, 3u);
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_max_and_diff_sfpi, 2, 3, 2, VectorMode::RC)));
                }
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 0, 2, 0, VectorMode::RC)));
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_sub_sfpi, 1, 2, 1, VectorMode::RC)));
                exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<false, false, InputClamping::ClampToNegative>(0u);
                exp_tile<false, false, InputClamping::ClampToNegative>(1u);
                if (ch > 0u) {
                    exp_tile<false, false, InputClamping::ClampToNegative>(3u);
                } else {
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk2_to_dst3_sfpi, 0, VectorMode::C)));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_p);
                pack_tile(0u, cb_p);
                pack_tile(1u, cb_p);
                pack_reconfig_data_format(m_cur_id);
                pack_tile(2u, m_cur_id);
                if (ch > 0u) pack_tile(3u, cb_alpha);
                else pack_tile(3u, l_new_id);
                tile_regs_release();

                cp.push_back(2u);
                if (ch > 0u) {
                    calpha.push_back(1u);
                    calpha.wait_front(1u);
                }
                cp.wait_front(2u);

                if (ch > 0u) {
                    copy_init(cb_p);
                    tile_regs_acquire();
                    copy_tile(cb_p, 0u, 0u);
                    copy_tile(cb_p, 1u, 1u);
                    add_binary_tile_init();
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk2_to_dst0_sfpi, 0, VectorMode::C)));
                    // IMPORTANT: dst[1] still holds P1! Write l_prev * alpha to clean dst[2]!
                    mul_init(l_prev_id, cb_alpha, /*acc_to_dest=*/false);
                    mul_tiles(l_prev_id, cb_alpha, qt, 0u, 2u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, l_new_id);
                    tile_regs_release();
                }

                // Overlap V DRAM fetch with qt=0 softmax!
                if (qt == 0u) cv.wait_front(8u);

                tile_regs_acquire();
                if (ch == 0u) {
                    reconfig_data_format(cb_v, cb_p);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    for (uint32_t d = 0u; d < DT; ++d) {
                        matmul_tiles(cb_p, cb_v, 0u, d, d);
                        matmul_tiles(cb_p, cb_v, 1u, DT + d, d);
                    }
                } else {
                    mul_bcast_cols_init(o_prev_id, cb_alpha);
                    for (uint32_t d = 0u; d < DT; ++d) {
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qb + d, 0u, d);
                    }
                    reconfig_data_format(cb_v, cb_p);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                    for (uint32_t d = 0u; d < DT; ++d) {
                        matmul_tiles(cb_p, cb_v, 0u, d, d);
                        matmul_tiles(cb_p, cb_v, 1u, DT + d, d);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, o_next_id);
                tile_regs_release();

                cp.pop_front(2u);
                if (ch > 0u) calpha.pop_front(1u);
            }

            cm_cur.push_back(QT);
            cl_new.push_back(QT);
            co_next.push_back(QT * DT);

            ck.pop_front(8u);
            if (has_mask) cmask.pop_front(2u);
            cv.pop_front(8u);
            if (ch > 0u) {
                cm_prev.pop_front(QT);
                cl_prev.pop_front(QT);
                co_prev.pop_front(QT * DT);
            }
            uint32_t tmp;
            tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
            tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
            tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
        }

        // Copy final unnormalized (O, m, l) into cb_part_* for reducers to pull via L1 NOC!
        CircularBuffer cm_fin(m_prev_id), cl_fin(l_prev_id), co_fin(o_prev_id);
        cm_fin.wait_front(QT);
        cl_fin.wait_front(QT);
        co_fin.wait_front(QT * DT);

        cpo.reserve_back(QT * DT);
        cpm.reserve_back(QT);
        cpl.reserve_back(QT);

        copy_init(o_prev_id);
        for (uint32_t i = 0u; i < QT * DT; i += 4u) {
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 4u && (i + j) < QT * DT; ++j) copy_tile(o_prev_id, i + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < 4u && (i + j) < QT * DT; ++j) pack_tile(j, cb_part_o);
            tile_regs_release();
        }
        copy_init(m_prev_id);
        for (uint32_t qt = 0u; qt < QT; ++qt) {
            tile_regs_acquire();
            copy_tile(m_prev_id, qt, 0u);
            copy_init(l_prev_id);
            copy_tile(l_prev_id, qt, 1u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_part_m);
            pack_tile(1u, cb_part_l);
            tile_regs_release();
            copy_init(m_prev_id);
        }

        cpo.push_back(QT * DT);
        cpm.push_back(QT);
        cpl.push_back(QT);

        cm_fin.pop_front(QT);
        cl_fin.pop_front(QT);
        co_fin.pop_front(QT * DT);
        cq.pop_front(QT * DT);
    }

    // ------------------------------------------------------------------ Stage 2: Reducer LSE Combine
    if (is_red && RED_EN) {
        CircularBuffer cro(cb_r_o), crm(cb_r_m), crl(cb_r_l), crctl(cb_r_ctl), cout(cb_out);
        CircularBuffer cracc(cb_r_acc), crmacc(cb_r_macc), crlacc(cb_r_lacc), cran(cb_r_anew), crao(cb_r_aold);

        // Wait on cb_r_ctl for each tile assigned to this reducer core!
        // Note: BRISC pushes sk_n for each assigned tile, and 0 sentinel? No, we pass red_tiles count via cb_ctl[3]?
        // Better: compute exact red_tiles identically? Wait — BRISC knows exact loop `for (ti = sk_rank; ti < OUT_TILES; ti += red_n)`.
        // Here TRISC simply receives `n_workers` or `0xFFFFFFFF` sentinel? Let's pass `n_workers` in cb_r_ctl[0] and `is_last` in cb_r_ctl[1]!
        while (true) {
            uint32_t sk_n = 0u, is_last = 0u;
            cb_pop_2u32(cb_r_ctl, sk_n, is_last);
            if (sk_n == 0u) break;

            // Worker 0 initializes accumulator (cb_r_o is bf16, cb_r_acc is fp32)
            cro.wait_front(1u); crm.wait_front(1u); crl.wait_front(1u);
            cracc.reserve_back(1u); crmacc.reserve_back(1u); crlacc.reserve_back(1u);
            pack_reconfig_data_format(cb_r_acc);
            copy_init(cb_r_o);
            tile_regs_acquire();
            copy_tile(cb_r_o, 0u, 0u);
            copy_init(cb_r_m);
            copy_tile(cb_r_m, 0u, 1u);
            copy_init(cb_r_l);
            copy_tile(cb_r_l, 0u, 2u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_r_acc);
            pack_tile(1u, cb_r_macc);
            pack_tile(2u, cb_r_lacc);
            tile_regs_release();
            cracc.push_back(1u); crmacc.push_back(1u); crlacc.push_back(1u);
            cro.pop_front(1u); crm.pop_front(1u); crl.pop_front(1u);

            // Combine workers 1..sk_n-1 in FP32!
            for (uint32_t w = 1u; w < sk_n; ++w) {
                cro.wait_front(1u); crm.wait_front(1u); crl.wait_front(1u);
                cracc.wait_front(1u); crmacc.wait_front(1u); crlacc.wait_front(1u);

                cran.reserve_back(1u); crao.reserve_back(1u);
                // dst[0] = m_new, dst[1] = m_acc -> mx, alpha_new, alpha_old
                copy_init(cb_r_m);
                tile_regs_acquire();
                copy_tile(cb_r_m, 0u, 0u);
                copy_init(cb_r_macc);
                copy_tile(cb_r_macc, 0u, 1u);
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::lse_max_diffs_sfpi, 0, VectorMode::RC)));
                exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<false, false, InputClamping::ClampToNegative>(0u);
                exp_tile<false, false, InputClamping::ClampToNegative>(1u);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_r_anew);
                pack_tile(1u, cb_r_aold);
                // Wait: update m_acc using dst[2] right after!
                crmacc.pop_front(1u);
                crmacc.reserve_back(1u);
                pack_tile(2u, cb_r_macc);
                tile_regs_release();
                crmacc.push_back(1u);
                cran.push_back(1u); crao.push_back(1u);

                cran.wait_front(1u); crao.wait_front(1u);

                // Update l_acc = l_new * alpha_new + l_acc * alpha_old
                mul_init(cb_r_l, cb_r_anew, false);
                tile_regs_acquire();
                mul_tiles(cb_r_l, cb_r_anew, 0u, 0u, 0u);
                mul_init(cb_r_lacc, cb_r_aold, false);
                mul_tiles(cb_r_lacc, cb_r_aold, 0u, 0u, 1u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                crlacc.pop_front(1u);
                crlacc.reserve_back(1u);
                pack_tile(0u, cb_r_lacc);
                tile_regs_release();
                crlacc.push_back(1u);

                // Update O_acc = O_new * alpha_new + O_acc * alpha_old (bcast_cols!)
                mul_bcast_cols_init(cb_r_o, cb_r_anew);
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_r_o, cb_r_anew, 0u, 0u, 0u);
                mul_bcast_cols_init(cb_r_acc, cb_r_aold);
                mul_tiles_bcast_cols(cb_r_acc, cb_r_aold, 0u, 0u, 1u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                cracc.pop_front(1u);
                cracc.reserve_back(1u);
                pack_tile(0u, cb_r_acc);
                tile_regs_release();
                cracc.push_back(1u);

                cro.pop_front(1u); crm.pop_front(1u); crl.pop_front(1u);
                cran.pop_front(1u); crao.pop_front(1u);
            }

            // Final divide: O_final = O_acc * (1 / l_acc) -> cb_out (bf16!)
            cracc.wait_front(1u); crmacc.wait_front(1u); crlacc.wait_front(1u);
            cran.reserve_back(1u);
            copy_init(cb_r_lacc);
            recip_tile_init();
            tile_regs_acquire();
            copy_tile(cb_r_lacc, 0u, 0u);
            recip_tile(0u, VectorMode::C);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_r_anew);
            tile_regs_release();
            cran.push_back(1u);
            cran.wait_front(1u);

            cout.reserve_back(1u);
            mul_bcast_cols_init(cb_r_acc, cb_r_anew);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_r_acc, cb_r_anew, 0u, 0u, 0u);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            pack_tile(0u, cb_out);
            tile_regs_release();
            cout.push_back(1u);
            pack_reconfig_data_format(cb_r_acc);

            cracc.pop_front(1u); crmacc.pop_front(1u); crlacc.pop_front(1u); cran.pop_front(1u);
            if (is_last) break;
        }
    }

    czero.pop_front(1);
}
