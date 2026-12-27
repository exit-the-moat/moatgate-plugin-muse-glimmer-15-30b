// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// df2_sdpa_batch_compute.cpp: GQA-Packed Custom Batched DFlash2 Exact Online FlashAttention (HiFi2, FP32 DEST)!
//   - Packs G GQA Q-heads x BLOCK rows (<= 32 rows, SQ_T = 1) into 1 Q-tile (4 D-tiles for HD=128).
//   - Fused K_CHUNK_T=2 single-DEST Q@K^T (+ optional mask) + rowmax + max_and_diff + sub + exp + alpha pass!
//   - Unmasked fast path skips add_tiles(cb_zero, cb_mask) completely on all full context chunks (ch < mask_start_ch)!
//   - Deferred cv.wait_front right before P@V (overlaps V DRAM fetch with Q@K^T + softmax!).
//   - All 4 D-tiles of P@V and final O * inv_l fit in ONE FP32 DEST pass!
//   - All SFPU helpers marked FORCE_INLINE so GCC never outlines and never clobbers matmul_init replay slots!
// Compile-time args: [SCALE_BITS]
// Runtime args: [n_items]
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

FORCE_INLINE void rowmax_kchunk2_to_dst2_sfpi() {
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

} // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t cb_q     = 0u;
constexpr uint32_t cb_q_sc  = 1u;
constexpr uint32_t cb_k     = 2u;
constexpr uint32_t cb_v     = 3u;
constexpr uint32_t cb_mask  = 4u;
constexpr uint32_t cb_zero  = 5u;
constexpr uint32_t cb_ctl   = 6u;

constexpr uint32_t cb_p     = 16u;
constexpr uint32_t cb_m0    = 17u;
constexpr uint32_t cb_m1    = 18u;
constexpr uint32_t cb_l0    = 19u;
constexpr uint32_t cb_l1    = 20u;
constexpr uint32_t cb_alpha = 21u;
constexpr uint32_t cb_o0    = 22u;
constexpr uint32_t cb_o1    = 23u;
constexpr uint32_t cb_out   = 24u;

FORCE_INLINE void ctl_pop_2words(CircularBuffer& cct, uint32_t& w0, uint32_t& w1) {
    cct.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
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
    cct.pop_front(1);
}
} // namespace

void kernel_main() {
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(0);
    const uint32_t n_items        = get_arg_val<uint32_t>(0);

    CircularBuffer cq(cb_q), cq_sc(cb_q_sc), ck(cb_k), cv(cb_v), cmask(cb_mask), czero(cb_zero), cctl(cb_ctl);
    CircularBuffer cp(cb_p), calpha(cb_alpha), cout(cb_out);

    compute_kernel_hw_startup(cb_k, cb_q_sc, cb_p);
    czero.wait_front(1);

    for (uint32_t it = 0u; it < n_items; ++it) {
        uint32_t n_chunks = 0u, mask_start_ch = 0u;
        ctl_pop_2words(cctl, n_chunks, mask_start_ch);

        // Pre-scale Q once per item: cb_q_sc[0..3] = cb_q[0..3] * scale
        cq.wait_front(4);
        cq_sc.reserve_back(4);
        copy_tile_to_dst_init_short(cb_q);
        binop_with_scalar_tile_init();
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) copy_tile(cb_q, d, d);
        for (uint32_t d = 0u; d < 4u; ++d) mul_unary_tile(d, SCALE_BITS);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) pack_tile(d, cb_q_sc);
        tile_regs_release();
        cq_sc.push_back(4);
        cq.pop_front(4);
        cq_sc.wait_front(4);

        uint32_t m_prev_id = cb_m0, m_cur_id = cb_m1;
        uint32_t l_prev_id = cb_l0, l_new_id = cb_l1;
        uint32_t o_prev_id = cb_o0, o_next_id = cb_o1;

        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const bool has_mask = (ch >= mask_start_ch);
            ck.wait_front(8);
            if (has_mask) cmask.wait_front(2);

            CircularBuffer cm_prev(m_prev_id), cm_cur(m_cur_id);
            CircularBuffer cl_prev(l_prev_id), cl_new(l_new_id);
            CircularBuffer co_prev(o_prev_id), co_next(o_next_id);

            if (ch > 0u) {
                cm_prev.wait_front(1);
                cl_prev.wait_front(1);
                co_prev.wait_front(4);
            }

            // Fused Steps 1+2+3 (and Step 4 when ch==0) in ONE FP32 DEST pass!
            cp.reserve_back(2);
            cm_cur.reserve_back(1);
            if (ch > 0u) calpha.reserve_back(1);
            else cl_new.reserve_back(1);

            tile_regs_acquire();
            matmul_init(cb_q_sc, cb_k, 1);
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                const uint32_t kb = kt * 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_q_sc, cb_k, d, kb + d, kt);
                }
            }
            if (has_mask) {
                add_tiles_init(cb_zero, cb_mask, true);
                add_tiles(cb_zero, cb_mask, 0u, 0u, 0u);
                add_tiles(cb_zero, cb_mask, 0u, 1u, 1u);
            }
            add_binary_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowmax_kchunk2_to_dst2_sfpi, 0, VectorMode::C)));
            if (ch > 0u) {
                copy_tile_to_dst_init_short(m_prev_id);
                copy_tile(m_prev_id, 0u, 3u);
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
            pack_tile(0u, cb_p);
            pack_tile(1u, cb_p);
            pack_tile(2u, m_cur_id);
            if (ch > 0u) pack_tile(3u, cb_alpha);
            else pack_tile(3u, l_new_id);
            tile_regs_release();

            cp.push_back(2);
            cm_cur.push_back(1);
            if (ch > 0u) {
                calpha.push_back(1);
                calpha.wait_front(1);
            } else {
                cl_new.push_back(1);
            }
            cp.wait_front(2);

            if (ch > 0u) {
                cl_new.reserve_back(1);
                copy_tile_to_dst_init_short(cb_p);
                tile_regs_acquire();
                copy_tile(cb_p, 0u, 0u);
                copy_tile(cb_p, 1u, 1u);
                add_binary_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_kchunk2_to_dst0_sfpi, 0, VectorMode::C)));
                mul_tiles_init(l_prev_id, cb_alpha);
                mul_tiles(l_prev_id, cb_alpha, 0u, 0u, 1u);
                add_binary_tile_init();
                add_binary_tile(0u, 1u, 0u);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, l_new_id);
                tile_regs_release();
                cl_new.push_back(1);
            }

            // Deferred cv.wait_front right before P @ V (overlaps V DRAM fetch with Q@K^T + softmax!)
            cv.wait_front(8);
            co_next.reserve_back(4);
            tile_regs_acquire();
            if (ch == 0u) {
                matmul_init(cb_p, cb_v, 0);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_p, cb_v, 0u, d, d);
                    matmul_tiles(cb_p, cb_v, 1u, 4u + d, d);
                }
            } else {
                mul_bcast_cols_init_short(o_prev_id, cb_alpha);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    mul_tiles_bcast_cols(o_prev_id, cb_alpha, d, 0u, d);
                }
                matmul_init(cb_p, cb_v, 0);
                for (uint32_t d = 0u; d < 4u; ++d) {
                    matmul_tiles(cb_p, cb_v, 0u, d, d);
                    matmul_tiles(cb_p, cb_v, 1u, 4u + d, d);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0u; d < 4u; ++d) pack_tile(d, o_next_id);
            tile_regs_release();
            co_next.push_back(4);

            cp.pop_front(2);
            if (ch > 0u) calpha.pop_front(1);
            ck.pop_front(8);
            if (has_mask) cmask.pop_front(2);
            cv.pop_front(8);
            if (ch > 0u) {
                cm_prev.pop_front(1);
                cl_prev.pop_front(1);
                co_prev.pop_front(4);
            }
            uint32_t tmp;
            tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
            tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
            tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
        }

        // Finalize: inv_l = 1.0 / l_prev -> O_final = O_prev * inv_l -> cb_out [4 tiles]
        CircularBuffer cm_prev(m_prev_id), cl_prev(l_prev_id), cl_inv(l_new_id), co_prev(o_prev_id);
        cm_prev.wait_front(1);
        cl_prev.wait_front(1);
        co_prev.wait_front(4);

        cl_inv.reserve_back(1);
        copy_tile_to_dst_init_short(l_prev_id);
        recip_tile_init();
        tile_regs_acquire();
        copy_tile(l_prev_id, 0u, 0u);
        recip_tile(0u, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, l_new_id);
        tile_regs_release();
        cl_inv.push_back(1);
        cl_inv.wait_front(1);

        cout.reserve_back(4);
        mul_bcast_cols_init_short(o_prev_id, l_new_id);
        tile_regs_acquire();
        for (uint32_t d = 0u; d < 4u; ++d) {
            mul_tiles_bcast_cols(o_prev_id, l_new_id, d, 0u, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) pack_tile(d, cb_out);
        tile_regs_release();
        cout.push_back(4);

        cm_prev.pop_front(1);
        cl_prev.pop_front(1);
        cl_inv.pop_front(1);
        co_prev.pop_front(4);
        cq_sc.pop_front(4);
    }

    czero.pop_front(1);
}
