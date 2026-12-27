// SPDX-License-Identifier: Apache-2.0
// df2_muse_sdpa_sk_compute.cpp: Split-K (SK=2 or 4) HiFi2 FP32-DEST Online FlashAttention for Muse-Glimmer-1.5.
// Each core runs [ch_start, ch_end) chunks of exact online softmax.
//   - Non-root cores (sk_idx > 0) emit 6 bf16 partial tiles [m, l, o0..o3] to cb_part_out.
//   - Root core (sk_idx == 0) merges SK partials in FP32 DEST using exact online softmax, divides by l,
//     and emits 4 bf16 output tiles [o0..o3] to cb_out.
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
        sfpi::vFloat s = sfpi::dst_reg[rb];
        s = s + sfpi::vFloat(sfpi::dst_reg[rb + 1]);
        s = s + sfpi::vFloat(sfpi::dst_reg[8 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[9 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + rb + 1]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + 8 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + 9 + rb]);
        sfpi::vFloat v = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + v;
        v = sfpi::vFloat(sfpi::subvec_shflror1(s));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        s = s + v;
        v = sfpi::vFloat(sfpi::subvec_shflror1(s));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        s = s + v;
        sfpi::dst_reg[96 + rb]     = s;
        sfpi::dst_reg[96 + rb + 1] = s;
        sfpi::dst_reg[96 + 8 + rb] = s;
        sfpi::dst_reg[96 + 9 + rb] = s;
    }
}

FORCE_INLINE void rowsum_kchunk2_to_dst0_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = sfpi::dst_reg[rb];
        s = s + sfpi::vFloat(sfpi::dst_reg[rb + 1]);
        s = s + sfpi::vFloat(sfpi::dst_reg[8 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[9 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + rb + 1]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + 8 + rb]);
        s = s + sfpi::vFloat(sfpi::dst_reg[32 + 9 + rb]);
        sfpi::vFloat v = sfpi::vFloat(sfpi::subvec_shflror1(s));
        s = s + v;
        v = sfpi::vFloat(sfpi::subvec_shflror1(s));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        s = s + v;
        v = sfpi::vFloat(sfpi::subvec_shflror1(s));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        v = sfpi::vFloat(sfpi::subvec_shflror1(v));
        s = s + v;
        sfpi::dst_reg[rb]     = s;
        sfpi::dst_reg[rb + 1] = s;
        sfpi::dst_reg[8 + rb] = s;
        sfpi::dst_reg[9 + rb] = s;
    }
}

FORCE_INLINE void sdpa_max_and_diff_sfpi(const uint32_t dst_index_in0, const uint32_t dst_index_in1, const uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const uint32_t off0 = dst_index_in0 * dst_tile_size_sfpi;
    const uint32_t off1 = dst_index_in1 * dst_tile_size_sfpi;
    const uint32_t offo = dst_index_out * dst_tile_size_sfpi;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat a = sfpi::dst_reg[off0 + d];
        sfpi::vFloat b = sfpi::dst_reg[off1 + d];
        sfpi::vFloat m = sfpi::max(a, b);
        sfpi::dst_reg[offo + d] = m;
        sfpi::dst_reg[off1 + d] = b - m;
    }
}

FORCE_INLINE void sdpa_merge_m_diffs_sfpi(const uint32_t dst_mc, const uint32_t dst_ms, const uint32_t dst_ac) {
    // dst[mc] = m_cur, dst[ms] = m_s
    // out: dst[mc] = m_new = max(m_cur, m_s), dst[ac] = m_cur - m_new, dst[ms] = m_s - m_new
    const uint32_t oc = dst_mc * 32;
    const uint32_t os = dst_ms * 32;
    const uint32_t oa = dst_ac * 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat mc = sfpi::dst_reg[oc + d];
        sfpi::vFloat ms = sfpi::dst_reg[os + d];
        sfpi::vFloat mn = sfpi::max(mc, ms);
        sfpi::dst_reg[oc + d] = mn;
        sfpi::dst_reg[oa + d] = mc - mn;
        sfpi::dst_reg[os + d] = ms - mn;
    }
}

FORCE_INLINE void sdpa_sub_sfpi(const uint32_t dst_index_in0, const uint32_t dst_index_in1, const uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const uint32_t off0 = dst_index_in0 * dst_tile_size_sfpi;
    const uint32_t off1 = dst_index_in1 * dst_tile_size_sfpi;
    const uint32_t offo = dst_index_out * dst_tile_size_sfpi;
    for (int d = 0; d < 8; ++d) {
        sfpi::dst_reg[offo + d] = sfpi::vFloat(sfpi::dst_reg[off0 + d]) - sfpi::vFloat(sfpi::dst_reg[off1 + d]);
    }
}

FORCE_INLINE void sdpa_fill_neg_sfpi() {
    sfpi::vFloat v = sfpi::vFloat(-131072.0f);
    for (int d = 0; d < 8; ++d) {
        sfpi::dst_reg[d] = v;
    }
}

} // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t cb_q        = 0u;
constexpr uint32_t cb_q_sc     = 1u;
constexpr uint32_t cb_k        = 2u;
constexpr uint32_t cb_v        = 3u;
constexpr uint32_t cb_mask     = 4u;
constexpr uint32_t cb_zero     = 5u;
constexpr uint32_t cb_ctl      = 6u;
constexpr uint32_t cb_p        = 16u;
constexpr uint32_t cb_m0       = 17u;
constexpr uint32_t cb_m1       = 18u;
constexpr uint32_t cb_l0       = 19u;
constexpr uint32_t cb_l1       = 20u;
constexpr uint32_t cb_alpha    = 21u;
constexpr uint32_t cb_o0       = 22u;
constexpr uint32_t cb_o1       = 23u;
constexpr uint32_t cb_part_out = 24u;
constexpr uint32_t cb_sk_in    = 25u;
constexpr uint32_t cb_out      = 26u;
constexpr uint32_t cb_ac       = 27u; // root alpha_cur tile (1)
constexpr uint32_t cb_as       = 28u; // root alpha_s tile (1)

FORCE_INLINE void ctl_pop_3words(CircularBuffer& cct, uint32_t& a, uint32_t& b, uint32_t& c) {
    cct.wait_front(1);
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        a = p[0]; b = p[1]; c = p[2];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, a);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, a);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, b);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, b);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, c);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, c);
    }));
    MATH(({
        a = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        b = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        c = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    PACK(({
        a = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        b = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        c = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    }));
    cct.pop_front(1);
}
} // namespace

void kernel_main() {
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(0);
    constexpr uint32_t SK         = get_compile_time_arg_val(1);
    const uint32_t sk_idx         = get_arg_val<uint32_t>(0);

    CircularBuffer cq(cb_q), cq_sc(cb_q_sc), ck(cb_k), cv(cb_v), cmask(cb_mask), czero(cb_zero), cctl(cb_ctl);
    CircularBuffer cp(cb_p), calpha(cb_alpha), cpo(cb_part_out), cski(cb_sk_in), cout(cb_out), cac(cb_ac), cas(cb_as);

    compute_kernel_hw_startup(cb_k, cb_q_sc, cb_p);
    czero.wait_front(1);

    uint32_t ch_start = 0u, ch_end = 0u, mask_start_ch = 0u;
    ctl_pop_3words(cctl, ch_start, ch_end, mask_start_ch);

    // Pre-scale Q once per item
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

    if (ch_start >= ch_end) {
        // Empty split: emit identity (m = -131072, l = 0, o = 0)
        CircularBuffer cm(m_prev_id), cl(l_prev_id), co(o_prev_id);
        cm.reserve_back(1);
        cl.reserve_back(1);
        co.reserve_back(4);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_zero);
        copy_tile(cb_zero, 0u, 0u);
        copy_tile(cb_zero, 0u, 1u);
        binop_with_scalar_tile_init();
        add_unary_tile(1u, 0xC8000000u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1u, m_prev_id);
        pack_tile(0u, l_prev_id);
        for (uint32_t d = 0u; d < 4u; ++d) pack_tile(0u, o_prev_id);
        tile_regs_release();
        cm.push_back(1);
        cl.push_back(1);
        co.push_back(4);
    } else {
        for (uint32_t ch = ch_start; ch < ch_end; ++ch) {
            const bool is_first = (ch == ch_start);
            const bool has_mask = (ch >= mask_start_ch);
            ck.wait_front(8);
            if (has_mask) cmask.wait_front(2);

            CircularBuffer cm_prev(m_prev_id), cm_cur(m_cur_id);
            CircularBuffer cl_prev(l_prev_id), cl_new(l_new_id);
            CircularBuffer co_prev(o_prev_id), co_next(o_next_id);

            if (!is_first) {
                cm_prev.wait_front(1);
                cl_prev.wait_front(1);
                co_prev.wait_front(4);
            }

            cp.reserve_back(2);
            cm_cur.reserve_back(1);
            if (!is_first) calpha.reserve_back(1);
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
            if (!is_first) {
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
            if (!is_first) {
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
            if (!is_first) pack_tile(3u, cb_alpha);
            else pack_tile(3u, l_new_id);
            tile_regs_release();

            cp.push_back(2);
            cm_cur.push_back(1);
            if (!is_first) {
                calpha.push_back(1);
                calpha.wait_front(1);
            } else {
                cl_new.push_back(1);
            }
            cp.wait_front(2);

            if (!is_first) {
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

            cv.wait_front(8);
            co_next.reserve_back(4);
            tile_regs_acquire();
            if (is_first) {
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
            if (!is_first) calpha.pop_front(1);
            ck.pop_front(8);
            if (has_mask) cmask.pop_front(2);
            cv.pop_front(8);
            if (!is_first) {
                cm_prev.pop_front(1);
                cl_prev.pop_front(1);
                co_prev.pop_front(4);
            }
            uint32_t tmp;
            tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
            tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
            tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;
        }
    }

    CircularBuffer cm_prev(m_prev_id), cl_prev(l_prev_id), co_prev(o_prev_id);
    cm_prev.wait_front(1);
    cl_prev.wait_front(1);
    co_prev.wait_front(4);

    if (sk_idx > 0u) {
        // Pack 6 partial bf16 tiles [m, l, o0..o3] -> cb_part_out
        cpo.reserve_back(6);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(m_prev_id);
        copy_tile(m_prev_id, 0u, 0u);
        copy_tile_to_dst_init_short(l_prev_id);
        copy_tile(l_prev_id, 0u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, cb_part_out);
        pack_tile(1u, cb_part_out);
        tile_regs_release();

        tile_regs_acquire();
        copy_tile_to_dst_init_short(o_prev_id);
        for (uint32_t d = 0u; d < 4u; ++d) copy_tile(o_prev_id, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < 4u; ++d) pack_tile(d, cb_part_out);
        tile_regs_release();
        cpo.push_back(6);
        cm_prev.pop_front(1);
        cl_prev.pop_front(1);
        co_prev.pop_front(4);
        cq_sc.pop_front(4);
        return;
    }

    // Root (sk_idx == 0): wait for SK-1 peers and merge online softmax in FP32 DEST!
    cski.wait_front((SK - 1u) * 6u);
    for (uint32_t s = 1u; s < SK; ++s) {
        const uint32_t base_t = (s - 1u) * 6u;
        CircularBuffer cm_cur(m_cur_id), cl_new(l_new_id), co_next(o_next_id);
        CircularBuffer cm_p(m_prev_id), cl_p(l_prev_id), co_p(o_prev_id);
        cm_cur.reserve_back(1);
        cac.reserve_back(1);
        cas.reserve_back(1);

        // 1. m_new, a_cur = exp(m_cur - m_new), a_s = exp(m_s - m_new)
        tile_regs_acquire();
        copy_tile_to_dst_init_short(m_prev_id);
        copy_tile(m_prev_id, 0u, 0u);
        copy_tile_to_dst_init_short(cb_sk_in);
        copy_tile(cb_sk_in, base_t + 0u, 1u);
        add_binary_tile_init();
        MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::sdpa_merge_m_diffs_sfpi, 0u, 1u, 2u, VectorMode::RC)));
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
        exp_tile<false, false, InputClamping::ClampToNegative>(2u);
        exp_tile<false, false, InputClamping::ClampToNegative>(1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, m_cur_id);
        pack_tile(2u, cb_ac);
        pack_tile(1u, cb_as);
        tile_regs_release();
        cm_cur.push_back(1);
        cac.push_back(1);
        cas.push_back(1);
        cac.wait_front(1);
        cas.wait_front(1);

        // 2. l_new = l_cur * a_cur + l_s * a_s
        cl_new.reserve_back(1);
        tile_regs_acquire();
        mul_tiles_init(l_prev_id, cb_ac);
        mul_tiles(l_prev_id, cb_ac, 0u, 0u, 0u);
        mul_tiles_init(cb_sk_in, cb_as);
        mul_tiles(cb_sk_in, cb_as, base_t + 1u, 0u, 1u);
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, l_new_id);
        tile_regs_release();
        cl_new.push_back(1);

        // 3. o_new[d] = o_cur[d] * a_cur + o_s[d] * a_s in two 2-tile FP32 DEST passes
        co_next.reserve_back(4);
        for (uint32_t grp = 0u; grp < 2u; ++grp) {
            tile_regs_acquire();
            mul_bcast_cols_init_short(o_prev_id, cb_ac);
            mul_tiles_bcast_cols(o_prev_id, cb_ac, grp * 2u + 0u, 0u, 0u);
            mul_tiles_bcast_cols(o_prev_id, cb_ac, grp * 2u + 1u, 0u, 1u);
            mul_bcast_cols_init_short(cb_sk_in, cb_as);
            mul_tiles_bcast_cols(cb_sk_in, cb_as, base_t + 2u + grp * 2u + 0u, 0u, 2u);
            mul_tiles_bcast_cols(cb_sk_in, cb_as, base_t + 2u + grp * 2u + 1u, 0u, 3u);
            add_binary_tile_init();
            add_binary_tile(0u, 2u, 0u);
            add_binary_tile(1u, 3u, 1u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, o_next_id);
            pack_tile(1u, o_next_id);
            tile_regs_release();
        }
        co_next.push_back(4);

        cac.pop_front(1);
        cas.pop_front(1);
        cm_p.pop_front(1);
        cl_p.pop_front(1);
        co_p.pop_front(4);

        uint32_t tmp;
        tmp = m_prev_id; m_prev_id = m_cur_id; m_cur_id = tmp;
        tmp = l_prev_id; l_prev_id = l_new_id; l_new_id = tmp;
        tmp = o_prev_id; o_prev_id = o_next_id; o_next_id = tmp;

        CircularBuffer cm_w(m_prev_id), cl_w(l_prev_id), co_w(o_prev_id);
        cm_w.wait_front(1);
        cl_w.wait_front(1);
        co_w.wait_front(4);
    }

    // Finalize: inv_l = 1.0 / l_prev -> O_final = O_prev * inv_l -> cb_out [4 tiles]
    CircularBuffer cm_f(m_prev_id), cl_f(l_prev_id), cl_inv(l_new_id), co_f(o_prev_id);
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

    cl_inv.pop_front(1);
    cm_f.pop_front(1);
    cl_f.pop_front(1);
    co_f.pop_front(4);
    cski.pop_front((SK - 1u) * 6u);
    cq_sc.pop_front(4);
}
