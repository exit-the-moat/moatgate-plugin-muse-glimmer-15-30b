// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_verify_attn_v2_compute.cpp: Round 2 High-Speed Binary-Tree Split-K Flash-Verify Compute
// for Muse-Glimmer-1.5-30B (HD=128, BLK=64, R=16 packed 2 heads/tile, FP32 DEST & online softmax).
//
// Key Round 2 wins:
//   - QPC Q-tiles/core (compile-time 1, 2, 4, or 8): QPC=1 splits QT=4 across 4x more cores on
//     SWA-2048 & small-depth Global (4x less compute/core, 4x smaller tree messages!).
//   - O(log2 SK) FP32 binary-tree merge (5 hops @ sk=32 vs 32 flat, 7 hops @ sk=110 vs 110 flat!).
//   - Uses clean dst[2] for l_prev * alpha (proven PCC 0.999999 in Round 1!).
//   - Keeps cb_po0 / cb_pm0 / cb_pl0 in FP32 across ALL tree levels (full 32-bit accuracy!).
//   - Supports HiFi2 (testing PCC >= 0.9995 vs HiFi4!).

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

// dst[0] = m_peer, dst[1] = m_self -> dst[2] = max, dst[0] = m_peer - max, dst[1] = m_self - max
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
FORCE_INLINE void mul_init(uint32_t cb0, uint32_t cb1) {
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

constexpr uint32_t cb_p      = 7u;   // 2 bf16
constexpr uint32_t cb_alpha  = 8u;   // 1 fp32 (reused as peer_alpha during merge!)
constexpr uint32_t cb_aself  = 9u;   // 1 fp32 (self_alpha during merge!)

constexpr uint32_t cb_m0     = 10u;  // QPC fp32
constexpr uint32_t cb_m1     = 11u;  // QPC fp32
constexpr uint32_t cb_l0     = 12u;  // QPC fp32
constexpr uint32_t cb_l1     = 13u;  // QPC fp32
constexpr uint32_t cb_o0     = 14u;  // QPC * 4 fp32
constexpr uint32_t cb_o1     = 15u;  // QPC * 4 fp32

constexpr uint32_t cb_po0    = 16u;  // QPC * 4 fp32 (stable self O for tree merge!)
constexpr uint32_t cb_pm0    = 17u;  // QPC fp32
constexpr uint32_t cb_pl0    = 18u;  // QPC fp32
constexpr uint32_t cb_peer_o = 19u;  // QPC * 4 fp32
constexpr uint32_t cb_peer_m = 20u;  // QPC fp32
constexpr uint32_t cb_peer_l = 21u;  // QPC fp32
constexpr uint32_t cb_tctl   = 22u;  // u32 cmd
constexpr uint32_t cb_out    = 23u;  // QPC * 4 bf16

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
    CircularBuffer cp(cb_p), calpha(cb_alpha), caself(cb_aself);
    CircularBuffer cpo(cb_po0), cpm(cb_pm0), cpl(cb_pl0);
    CircularBuffer cpeer_o(cb_peer_o), cpeer_m(cb_peer_m), cpeer_l(cb_peer_l), cout(cb_out);

    compute_kernel_hw_startup(cb_k, cb_q, cb_p);
    czero.wait_front(1);

    uint32_t my_n = 0u, is_active = 0u, mask_lo_cnt = 0u, mask_hi_ch = 0u;
    cb_pop_2u32(cb_ctl, my_n, is_active);
    cb_pop_2u32(cb_mblk, mask_lo_cnt, mask_hi_ch);
    if (!is_active) {
        czero.pop_front(1);
        return;
    }

    // ------------------------------------------------------------------ Stage 1: Worker KV loop
    if (my_n == 0u) {
        cpo.reserve_back(QPC * DT);
        cpm.reserve_back(QPC);
        cpl.reserve_back(QPC);
        copy_init(cb_zero);
        tile_regs_acquire();
        copy_tile(cb_zero, 0u, 0u);
        add_binary_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::fill_const_tile_sfpi, 1, VectorMode::RC, NEGINF15_BITS)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_po0);
        for (uint32_t i = 0u; i < QPC * DT; ++i) pack_tile(0u, cb_po0);
        for (uint32_t qt = 0u; qt < QPC; ++qt) pack_tile(1u, cb_pm0);
        for (uint32_t qt = 0u; qt < QPC; ++qt) pack_tile(0u, cb_pl0);
        tile_regs_release();
        cpo.push_back(QPC * DT);
        cpm.push_back(QPC);
        cpl.push_back(QPC);
    } else {
        cq.wait_front(QPC * DT);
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
                cm_prev.wait_front(QPC);
                cl_prev.wait_front(QPC);
                co_prev.wait_front(QPC * DT);
            }
            cm_cur.reserve_back(QPC);
            cl_new.reserve_back(QPC);
            co_next.reserve_back(QPC * DT);

            for (uint32_t qt = 0u; qt < QPC; ++qt) {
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
                    // Clean dst[2] for l_prev * alpha (dst[1] holds P1!)
                    mul_init(l_prev_id, cb_alpha);
                    mul_tiles(l_prev_id, cb_alpha, qt, 0u, 2u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, l_new_id);
                    tile_regs_release();
                }

                if (qt == 0u) cv.wait_front(8u);

                tile_regs_acquire();
                if (ch == 0u) {
                    reconfig_data_format(cb_v, cb_p);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                } else {
                    mul_bcast_cols_init(o_prev_id, cb_alpha);
                    for (uint32_t d = 0u; d < DT; ++d) {
                        mul_tiles_bcast_cols(o_prev_id, cb_alpha, qb + d, 0u, d);
                    }
                    reconfig_data_format(cb_v, cb_p);
                    matmul_init(cb_p, cb_v, /*transpose=*/0);
                }
                for (uint32_t d = 0u; d < DT; ++d) {
                    matmul_tiles(cb_p, cb_v, 0u, d, d);
                    matmul_tiles(cb_p, cb_v, 1u, DT + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, o_next_id);
                tile_regs_release();

                cp.pop_front(2u);
                if (ch > 0u) calpha.pop_front(1u);
            }

            cm_cur.push_back(QPC);
            cl_new.push_back(QPC);
            co_next.push_back(QPC * DT);

            ck.pop_front(8u);
            if (has_mask) cmask.pop_front(2u);
            cv.pop_front(8u);
            if (ch > 0u) {
                cm_prev.pop_front(QPC);
                cl_prev.pop_front(QPC);
                co_prev.pop_front(QPC * DT);
            }
            uint32_t tmp;
            tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
            tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
            tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
        }

        // Copy final worker state into cb_po0 / cb_pm0 / cb_pl0 (FP32, stable address for NOC peer pulls!)
        CircularBuffer cm_fin(m_prev_id), cl_fin(l_prev_id), co_fin(o_prev_id);
        cm_fin.wait_front(QPC);
        cl_fin.wait_front(QPC);
        co_fin.wait_front(QPC * DT);

        cpo.reserve_back(QPC * DT);
        cpm.reserve_back(QPC);
        cpl.reserve_back(QPC);
        pack_reconfig_data_format(cb_po0);

        copy_init(o_prev_id);
        for (uint32_t i = 0u; i < QPC * DT; i += 4u) {
            tile_regs_acquire();
            for (uint32_t j = 0u; j < 4u && (i + j) < QPC * DT; ++j) copy_tile(o_prev_id, i + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < 4u && (i + j) < QPC * DT; ++j) pack_tile(j, cb_po0);
            tile_regs_release();
        }
        copy_init(m_prev_id);
        for (uint32_t qt = 0u; qt < QPC; ++qt) {
            tile_regs_acquire();
            copy_tile(m_prev_id, qt, 0u);
            copy_tile(l_prev_id, qt, 1u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_pm0);
            pack_tile(1u, cb_pl0);
            tile_regs_release();
        }

        cpo.push_back(QPC * DT);
        cpm.push_back(QPC);
        cpl.push_back(QPC);

        cm_fin.pop_front(QPC);
        cl_fin.pop_front(QPC);
        co_fin.pop_front(QPC * DT);
        cq.pop_front(QPC * DT);
    }

    // ------------------------------------------------------------------ Stage 2: Binary-Tree Merge
    CircularBuffer ctctl(cb_tctl);
    while (true) {
        const uint32_t cmd = cb_peek_u32(cb_tctl);
        if (cmd == 0u) {
            ctctl.pop_front(1);
            break;
        }

        if (cmd == 1u) {
            // Merge (self=cb_p{o,m,l}0, peer=cb_peer_{o,m,l}) -> write into cb_{o,m,l}0 then copy back to cb_p{o,m,l}0!
            cpeer_o.wait_front(QPC * DT);
            cpeer_m.wait_front(QPC);
            cpeer_l.wait_front(QPC);
            cpo.wait_front(QPC * DT);
            cpm.wait_front(QPC);
            cpl.wait_front(QPC);

            CircularBuffer cm_tmp(cb_m0), cl_tmp(cb_l0), co_tmp(cb_o0);
            cm_tmp.reserve_back(QPC);
            cl_tmp.reserve_back(QPC);
            co_tmp.reserve_back(QPC * DT);

            for (uint32_t qt = 0u; qt < QPC; ++qt) {
                const uint32_t qb = qt * DT;
                calpha.reserve_back(1u);
                caself.reserve_back(1u);
                // dst[0]=m_peer, dst[1]=m_self -> dst[2]=mx, dst[0]=m_peer-mx, dst[1]=m_self-mx
                copy_init(cb_peer_m);
                tile_regs_acquire();
                copy_tile(cb_peer_m, qt, 0u);
                copy_tile(cb_pm0, qt, 1u);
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
                pack_tile(2u, cb_m0);
                tile_regs_release();
                calpha.push_back(1u);
                caself.push_back(1u);
                calpha.wait_front(1u);
                caself.wait_front(1u);

                // l_new = l_peer * a_peer + l_self * a_self
                mul_init(cb_peer_l, cb_alpha);
                tile_regs_acquire();
                mul_tiles(cb_peer_l, cb_alpha, qt, 0u, 0u);
                mul_tiles(cb_pl0, cb_aself, qt, 0u, 1u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_l0);
                tile_regs_release();

                // O_peer * a_peer -> cb_o1 (FP32 temp)
                CircularBuffer co_p1(cb_o1);
                co_p1.reserve_back(DT);
                mul_bcast_cols_init(cb_peer_o, cb_alpha);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < DT; ++d) {
                    mul_tiles_bcast_cols(cb_peer_o, cb_alpha, qb + d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, cb_o1);
                tile_regs_release();
                co_p1.push_back(DT);
                co_p1.wait_front(DT);

                // Pure FP32 DEST addition: O_new = O_self * a_self + cb_o1 (2 tiles per pass in 4-tile FP32 DEST)
                for (uint32_t d = 0u; d < DT; d += 2u) {
                    tile_regs_acquire();
                    mul_bcast_cols_init(cb_po0, cb_aself);
                    mul_tiles_bcast_cols(cb_po0, cb_aself, qb + d, 0u, 0u);
                    mul_tiles_bcast_cols(cb_po0, cb_aself, qb + d + 1u, 0u, 1u);
                    copy_init(cb_o1);
                    copy_tile(cb_o1, d, 2u);
                    copy_tile(cb_o1, d + 1u, 3u);
                    add_binary_tile_init();
                    add_binary_tile(0u, 2u, 0u);
                    add_binary_tile(1u, 3u, 1u);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0u, cb_o0);
                    pack_tile(1u, cb_o0);
                    tile_regs_release();
                }
                co_p1.pop_front(DT);

                calpha.pop_front(1u);
                caself.pop_front(1u);
            }

            // Cleanly replace cb_po0, cb_pm0, cb_pl0
            cpo.pop_front(QPC * DT);
            cpm.pop_front(QPC);
            cpl.pop_front(QPC);
            cpeer_o.pop_front(QPC * DT);
            cpeer_m.pop_front(QPC);
            cpeer_l.pop_front(QPC);
            cm_tmp.push_back(QPC);
            cl_tmp.push_back(QPC);
            co_tmp.push_back(QPC * DT);
            cm_tmp.wait_front(QPC);
            cl_tmp.wait_front(QPC);
            co_tmp.wait_front(QPC * DT);

            cpo.reserve_back(QPC * DT);
            cpm.reserve_back(QPC);
            cpl.reserve_back(QPC);
            copy_init(cb_o0);
            for (uint32_t i = 0u; i < QPC * DT; i += 4u) {
                tile_regs_acquire();
                for (uint32_t j = 0u; j < 4u && (i + j) < QPC * DT; ++j) copy_tile(cb_o0, i + j, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0u; j < 4u && (i + j) < QPC * DT; ++j) pack_tile(j, cb_po0);
                tile_regs_release();
            }
            copy_init(cb_m0);
            for (uint32_t qt = 0u; qt < QPC; ++qt) {
                tile_regs_acquire();
                copy_tile(cb_m0, qt, 0u);
                copy_tile(cb_l0, qt, 1u);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_pm0);
                pack_tile(1u, cb_pl0);
                tile_regs_release();
            }
            cpo.push_back(QPC * DT);
            cpm.push_back(QPC);
            cpl.push_back(QPC);
            cm_tmp.pop_front(QPC);
            cl_tmp.pop_front(QPC);
            co_tmp.pop_front(QPC * DT);
            // Happens-before barrier: wait on UNPACK until PACK has committed all updated cpo/cpm/cpl!
            cpo.wait_front(QPC * DT);
            cpm.wait_front(QPC);
            cpl.wait_front(QPC);
            ctctl.pop_front(1);
        } else if (cmd == 2u) {
            // Root (sk_rank == 0): O_final = O_self * (1 / l_self) -> cb_out (bf16)!
            cpo.wait_front(QPC * DT);
            cpm.wait_front(QPC);
            cpl.wait_front(QPC);
            cout.reserve_back(QPC * DT);
            for (uint32_t qt = 0u; qt < QPC; ++qt) {
                const uint32_t qb = qt * DT;
                calpha.reserve_back(1u);
                copy_init(cb_pl0);
                recip_tile_init();
                tile_regs_acquire();
                copy_tile(cb_pl0, qt, 0u);
                recip_tile(0u, VectorMode::C);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_alpha);
                pack_tile(0u, cb_alpha);
                tile_regs_release();
                calpha.push_back(1u);
                calpha.wait_front(1u);

                mul_bcast_cols_init(cb_po0, cb_alpha);
                tile_regs_acquire();
                for (uint32_t d = 0u; d < DT; ++d) {
                    mul_tiles_bcast_cols(cb_po0, cb_alpha, qb + d, 0u, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                for (uint32_t d = 0u; d < DT; ++d) pack_tile(d, cb_out);
                tile_regs_release();
                calpha.pop_front(1u);
            }
            cout.push_back(QPC * DT);
            cpo.pop_front(QPC * DT);
            cpm.pop_front(QPC);
            cpl.pop_front(QPC);
            ctctl.pop_front(1);
            break;
        }
    }

    czero.pop_front(1);
}
