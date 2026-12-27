// SPDX-License-Identifier: Apache-2.0
// bs2bf_dense_compute_r5.cpp: Round 5 on-device bsfp4 dense decoder -> bfloat8_b TILE layout.
// Eliminates ALL S^T @ Sel^T matmuls, cb_sx (32 KB), and cb_sel (32 KB) via UNP_B BroadcastType::COL
// + TT_SETADC (full 0..15 Ch0_X; TT_SETADCXY is only 3 bits!).
//
// Default (Option A, recommended): converts NSO (<=39) FP8 scale tiles -> BF16 cb_sb ONCE per column
//   with per-nt g pre-multiplied (16x fewer SFPU multiplies, zero 2^-112 exponent shift, exact parity!).
// Optional (-DBS2BF_DIRECT_FP8=1, Option B for A/B): reads FP8 cb_s directly with +0x3800 g compensation.
//
// TRANSPOSE_OUT=0: transposes each decoded tile in DEST -> standard [1, 1, K, N] TILE layout.
// TRANSPOSE_OUT=1: keeps transposed W^T [1, 1, N, K] TILE layout (for transpose_b=True).
//
// CTAs: [KT, NT, TRANSPOSE_OUT]; Per-core RTA: [nn]
// Drop-in replacement for bs2bf_dense_compute.cpp (leaves bs2bf_dense_dm.cpp untouched; cb_sel & cb_sx
// can be dropped from Bs2BfDense in bsfp4_dense.py when promoting!).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {
inline void bs_lutmac_init() {
    TTI_SFPLUTFP32(12, 6);
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(0x110, 8, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}
inline void bs_lut4_mac() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vUInt(0x3C003C00u);  // slopes 1.0, 1.0
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vUInt(0x3C003C00u);  // slopes 1.0, 1.0
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vUInt(0x44004000u);  // slopes 2.0 (lo), 4.0 (hi)
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vUInt(0x00000000u);  // intercepts 0.0, 0.0
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vUInt(0x00000000u);  // intercepts 0.0, 0.0
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vUInt(0xC800C000u);  // intercepts -2.0 (lo), -8.0 (hi)
#pragma GCC unroll 64
    for (int s = 0; s < 128; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
template <int NTILES>
inline void bsd_gout_gw(uint32_t gw) {
#ifdef BS2BF_DIRECT_FP8
    const uint32_t hi16 = gw & 0xFFFFu;
    const uint32_t lo16 = gw >> 16;
    const sfpi::vFloat ghi = Converter::as_float(((hi16 & 0x7FFFu) ? (hi16 + 0x3800u) : 0u) << 16);
    const sfpi::vFloat glo = Converter::as_float(((lo16 & 0x7FFFu) ? (lo16 + 0x3800u) : 0u) << 16);
#else
    const sfpi::vFloat ghi = Converter::as_float((gw & 0xFFFFu) << 16);
    const sfpi::vFloat glo = Converter::as_float(gw & 0xFFFF0000u);
#endif
    const sfpi::vFloat g = ghi + glo;
    constexpr int NVEC = NTILES * 32;
#pragma GCC unroll 32
    for (int s = 0; s < NVEC; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
}
}  // namespace ckernel::sfpu
#endif

// Proven Round 5 UNP_B BroadcastType::COL 4-face scale broadcast multiply (F0=s0, F1=s1, F2=s0, F3=s1).
inline void elwmul_col4_init(uint32_t cb_scale_id) {
    state_configure(cb_scale_id, __builtin_LINE());
    UNPACK((llk_unpack_A_init<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, cb_scale_id)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::LoFi, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scale_id, cb_scale_id, false)));
}

inline void elwmul_col4_tile(uint32_t cb_scale_id, uint32_t s_tile_idx, uint32_t k_tile_i, uint32_t dst_idx) {
    UNPACK(({
        const auto& cb = get_local_cb_interface(cb_scale_id);
        uint32_t raw = cb.fifo_rd_ptr + s_tile_idx * cb.fifo_page_size;
        if (raw >= cb.fifo_limit) raw -= cb.fifo_size;
        const uint32_t addr = raw - 1;
        const uint32_t zb = (k_tile_i < 8) ? 0u : 1u;
        const uint32_t c0 = (k_tile_i & 7u) * 2u;
        const uint32_t c1 = c0 + 1u;

        TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
        volatile std::uint32_t tt_reg_ptr *cfg = get_cfg_pointer();
        wait_for_next_context(2);
        const uint32_t upk1_reg = (unp_cfg_context == 0)
                                ? THCON_SEC1_REG3_Base_address_ADDR32
                                : THCON_SEC1_REG3_Base_cntx1_address_ADDR32;
        cfg[upk1_reg] = addr;
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

        // Must use TT_SETADC (TT_SETADCXY Ch0_X immediate is only 3 bits = 0..7!)
        TT_SETADCZW(p_setadc::UNP_B, 0, 0, 0, zb,     0b0001);
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_X, c0);
        TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SrcB, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);

        TT_SETADCZW(p_setadc::UNP_B, 0, 0, 0, zb,     0b0001);
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_X, c1);
        TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SrcB, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);

        TT_SETADCZW(p_setadc::UNP_B, 0, 0, 0, zb + 2, 0b0001);
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_X, c0);
        TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SrcB, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);

        TT_SETADCZW(p_setadc::UNP_B, 0, 0, 0, zb + 2, 0b0001);
        TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_X, c1);
        TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SrcB, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);

        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
    }));
    MATH(({
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_idx);
        for (uint32_t f = 0; f < 4; f++) {
            eltwise_binary_run_with_dest_reuse<DST_ACCUM_MODE, EltwiseBinaryReuseDestType::DEST_TO_SRCA, MathFidelity::LoFi>(1, f, true, dst_idx, 16);
            TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0);
        }
        math::clear_dst_reg_addr();
    }));
}

constexpr uint32_t cb_w = 0, cb_s = 1, cb_g = 3, cb_out = 16, cb_sb = 25;

inline uint32_t read_g_word() {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_g).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return v;
}

inline void forced_exp(uint32_t on) {
    UNPACK(TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK));
    if (on) {
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    }
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(on)));
    UNPACK(TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG));
}

void kernel_main() {
    constexpr uint32_t KT            = get_compile_time_arg_val(0);
    constexpr uint32_t NT            = get_compile_time_arg_val(1);
    constexpr uint32_t TRANSPOSE_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t NSO           = (KT + 15) / 16;
    (void)NT;

    const uint32_t nn = get_arg_val<uint32_t>(0);
    if (nn == 0) return;

#ifdef BS2BF_DIRECT_FP8
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), co(cb_out);
    compute_kernel_hw_startup(cb_w, cb_s);
#else
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), co(cb_out), csb(cb_sb);
    compute_kernel_hw_startup(cb_w, cb_sb);
#endif
    MATH((ckernel::sfpu::bs_lutmac_init()));

    for (uint32_t q = 0; q < nn; q++) {
        cg.wait_front(1);
        const uint32_t gw = read_g_word();
        cg.pop_front(1);

        cs.wait_front(NSO);
#ifndef BS2BF_DIRECT_FP8
        // Convert NSO FP8 scale tiles -> BF16 cb_sb AND apply per-nt g ONCE (16x fewer SFPU multiplies,
        // zero 2^-112 exponent shift!). cb_sb has capacity NSO, so s_tile_idx == o cleanly every column.
        csb.reserve_back(NSO);
        pack_reconfig_data_format(cb_sb);
        reconfig_data_format_srca(cb_s);
        copy_tile_init(cb_s);
        for (uint32_t o0 = 0; o0 < NSO; o0 += 4) {
            const uint32_t cnt = (NSO - o0) < 4 ? (NSO - o0) : 4;
            tile_regs_acquire();
            for (uint32_t i = 0; i < cnt; i++) copy_tile(cb_s, o0 + i, i);
            if (cnt == 4) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<4>, 0, VectorMode::RC_custom, gw)));
            } else if (cnt == 3) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<3>, 0, VectorMode::RC_custom, gw)));
            } else if (cnt == 2) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<2>, 0, VectorMode::RC_custom, gw)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<1>, 0, VectorMode::RC_custom, gw)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < cnt; i++) pack_tile(i, cb_sb);
            tile_regs_release();
        }
        csb.push_back(NSO);
        cs.pop_front(NSO);
        csb.wait_front(NSO);
#endif

        pack_reconfig_data_format(cb_out);
        forced_exp(1);
        for (uint32_t o = 0; o < NSO; o++) {
            const uint32_t k0    = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            for (uint32_t i = 0; i < k_cnt; i += 4) {
                cw.wait_front(4);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_w);
                copy_tile_init(cb_w);
                copy_tile(cb_w, 0, 0);
                copy_tile(cb_w, 1, 1);
                copy_tile(cb_w, 2, 2);
                copy_tile(cb_w, 3, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
#ifdef BS2BF_DIRECT_FP8
                reconfig_data_format_srcb(cb_s);
                elwmul_col4_init(cb_s);
                elwmul_col4_tile(cb_s, o, i + 0, 0);
                elwmul_col4_tile(cb_s, o, i + 1, 1);
                elwmul_col4_tile(cb_s, o, i + 2, 2);
                elwmul_col4_tile(cb_s, o, i + 3, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<4>, 0, VectorMode::RC_custom, gw)));
#else
                reconfig_data_format_srcb(cb_sb);
                elwmul_col4_init(cb_sb);
                elwmul_col4_tile(cb_sb, o, i + 0, 0);
                elwmul_col4_tile(cb_sb, o, i + 1, 1);
                elwmul_col4_tile(cb_sb, o, i + 2, 2);
                elwmul_col4_tile(cb_sb, o, i + 3, 3);
#endif
                if constexpr (TRANSPOSE_OUT == 0) {
                    transpose_dest_init<true, true>();
                    transpose_dest<true, true>(0);
                    transpose_dest<true, true>(1);
                    transpose_dest<true, true>(2);
                    transpose_dest<true, true>(3);
                }
                tile_regs_commit();
                co.reserve_back(4);
                tile_regs_wait();
                pack_tile(0, cb_out);
                pack_tile(1, cb_out);
                pack_tile(2, cb_out);
                pack_tile(3, cb_out);
                tile_regs_release();
                co.push_back(4);
                cw.pop_front(4);
            }
        }
        forced_exp(0);
#ifdef BS2BF_DIRECT_FP8
        cs.pop_front(NSO);
#else
        csb.pop_front(NSO);
#endif
    }
}
