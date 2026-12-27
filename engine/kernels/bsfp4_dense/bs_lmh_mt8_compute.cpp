// SPDX-License-Identifier: Apache-2.0
// bs_lmh_mt8_compute.cpp: Single-weight-read MT=1..8 (B=1..16) fused NVFP4 LM Head compute.
// Uses Round 5 zero-copy UNP_B direct FP8_E4M3 cb_s COL4 + TT_SETADC + +0x3800 2^112 g.
// Loops over N_SUB = (MT + 3) / 4 sub-batches (<=4 tiles fitting FP32 SyncHalf DEST) so every
// weight tile in cb_wt is read from DRAM and decoded EXACTLY ONCE across all MT=6 or MT=8 row tiles!
// Pairs directly with unmodified bs_lmh_dm.cpp (exact same cb_out, cb_acc0/1, cb_g, cack contracts).
//
// CTAs: [KT, NT, MT, G_MAX, NC]; Per-core RTA: [nn]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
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
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vUInt(0x3C003C00u);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vUInt(0x3C003C00u);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vUInt(0x44004000u);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vUInt(0x00000000u);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vUInt(0x00000000u);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vUInt(0xC800C000u);
#pragma GCC unroll 64
    for (int s = 0; s < 128; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
template <int NTILES>
inline void bsd_gout_gw(uint32_t gw) {
    const uint32_t hi16 = gw & 0xFFFFu;
    const uint32_t lo16 = gw >> 16;
    const sfpi::vFloat ghi = Converter::as_float(((hi16 & 0x7FFFu) ? (hi16 + 0x3800u) : 0u) << 16);
    const sfpi::vFloat glo = Converter::as_float(((lo16 & 0x7FFFu) ? (lo16 + 0x3800u) : 0u) << 16);
    const sfpi::vFloat g = ghi + glo;
    constexpr int NVEC = NTILES * 32;
#pragma GCC unroll 32
    for (int s = 0; s < NVEC; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
}
}  // namespace ckernel::sfpu
#endif

template <MathFidelity F, uint32_t TR = 0>
inline void mmf_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR)));
}
template <MathFidelity F>
inline void mmf(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}

inline void elwmul_col4_s_init(uint32_t cb_s_id) {
    state_configure(cb_s_id, __builtin_LINE());
    UNPACK((llk_unpack_A_init<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, cb_s_id)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::LoFi, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s_id, cb_s_id, false)));
}

inline void elwmul_col4_s_tile(uint32_t cb_s_id, uint32_t s_tile_idx, uint32_t k_tile_i, uint32_t dst_idx) {
    UNPACK(({
        const uint32_t addr = get_local_cb_interface(cb_s_id).fifo_rd_ptr - 1
                            + s_tile_idx * get_local_cb_interface(cb_s_id).fifo_page_size;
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

inline void apply_gout(uint32_t m_cnt, uint32_t gw) {
    if (m_cnt == 4) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<4>, 0, VectorMode::RC_custom, gw)));
    } else if (m_cnt == 3) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<3>, 0, VectorMode::RC_custom, gw)));
    } else if (m_cnt == 2) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<2>, 0, VectorMode::RC_custom, gw)));
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_gw<1>, 0, VectorMode::RC_custom, gw)));
    }
}

constexpr uint32_t cb_w    = 0;
constexpr uint32_t cb_s    = 1;
constexpr uint32_t cb_a    = 2;
constexpr uint32_t cb_g    = 3;
constexpr uint32_t cb_out  = 16;
constexpr uint32_t cb_acc0 = 20;
constexpr uint32_t cb_acc1 = 21;
constexpr uint32_t cb_ack  = 23;
constexpr uint32_t cb_wt   = 24;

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
    constexpr uint32_t KT       = get_compile_time_arg_val(0);
    constexpr uint32_t NT       = get_compile_time_arg_val(1);
    constexpr uint32_t MT       = get_compile_time_arg_val(2);
    constexpr uint32_t G_MAX    = get_compile_time_arg_val(3);
    constexpr uint32_t NC       = get_compile_time_arg_val(4);
    constexpr uint32_t NSO      = (KT + 15) / 16;
    constexpr uint32_t A_SLOT_T = 16 * MT;
    constexpr uint32_t MAX_NN   = (NT + NC - 1) / NC;
    constexpr uint32_t N_GRP    = (MAX_NN + G_MAX - 1) / G_MAX;
    constexpr uint32_t N_SUB    = (MT + 3) / 4;

#ifdef BSDM_HIFI2
    constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
    constexpr MathFidelity MF = MathFidelity::HiFi3;
#endif

    const uint32_t nn = get_arg_val<uint32_t>(0);
    if (nn == 0) return;

    CircularBuffer cw(cb_w), cs(cb_s), ca(cb_a), cg(cb_g), co(cb_out);
    CircularBuffer cwt(cb_wt), cack(cb_ack), cacc0(cb_acc0), cacc1(cb_acc1);

    compute_kernel_hw_startup(cb_w, cb_s);
    MATH((ckernel::sfpu::bs_lutmac_init()));

    uint32_t global_o = 0;
    for (uint32_t gi = 0; gi < N_GRP; gi++) {
        const uint32_t gn = gi * G_MAX;
        if (gn >= nn) break;
        const uint32_t gc = (nn - gn) < G_MAX ? (nn - gn) : G_MAX;
        constexpr uint32_t ACC_CAP = G_MAX * MT;

        cg.wait_front(G_MAX);

        for (uint32_t o = 0; o < NSO; o++) {
            const uint32_t k0    = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            const bool is_first  = (o == 0);
            const bool is_last   = (o == NSO - 1);

            CircularBuffer& c_in_acc  = (o & 1u) ? cacc0 : cacc1;
            CircularBuffer& c_out_acc = (o & 1u) ? cacc1 : cacc0;
            const uint32_t id_in_acc  = (o & 1u) ? cb_acc0 : cb_acc1;
            const uint32_t id_out_acc = (o & 1u) ? cb_acc1 : cb_acc0;

            ca.wait_front(A_SLOT_T);
            cs.wait_front(G_MAX);
            if (!is_last)  c_out_acc.reserve_back(ACC_CAP);
            if (!is_first) c_in_acc.wait_front(ACC_CAP);

            for (uint32_t c = 0; c < gc; c++) {
                // Decode 16 weight tiles ONCE across all MT=6/8 row tiles!
                cw.wait_front(16);
                cwt.reserve_back(16);
                pack_reconfig_data_format(cb_wt);
                forced_exp(1);
                for (uint32_t i = 0; i < k_cnt; i += 4) {
                    tile_regs_acquire();
                    reconfig_data_format_srca(cb_w);
                    copy_tile_init(cb_w);
                    copy_tile(cb_w, i + 0, 0);
                    copy_tile(cb_w, i + 1, 1);
                    copy_tile(cb_w, i + 2, 2);
                    copy_tile(cb_w, i + 3, 3);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
                    reconfig_data_format_srcb(cb_s);
                    elwmul_col4_s_init(cb_s);
                    elwmul_col4_s_tile(cb_s, c, i + 0, 0);
                    elwmul_col4_s_tile(cb_s, c, i + 1, 1);
                    elwmul_col4_s_tile(cb_s, c, i + 2, 2);
                    elwmul_col4_s_tile(cb_s, c, i + 3, 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_wt);
                    pack_tile(1, cb_wt);
                    pack_tile(2, cb_wt);
                    pack_tile(3, cb_wt);
                    tile_regs_release();
                }
                forced_exp(0);
                cw.pop_front(16);
                cwt.push_back(16);
                cwt.wait_front(16);

                uint32_t gw = 0;
                if (is_last) {
                    gw = read_g_word();
                    cg.pop_front(1);
                }

                // Sub-batch loop over MT (<=4 tiles per SyncHalf FP32 DEST acquire)
                for (uint32_t s = 0; s < N_SUB; s++) {
                    const uint32_t m0    = s * 4;
                    const uint32_t m_cnt = (MT - m0) < 4 ? (MT - m0) : 4;

                    tile_regs_acquire();
                    if (!is_first) {
                        reconfig_data_format_srca(id_in_acc);
                        copy_tile_init(id_in_acc);
                        for (uint32_t m = 0; m < m_cnt; m++) {
                            copy_tile(id_in_acc, c * MT + m0 + m, m);
                        }
                    }
                    reconfig_data_format(cb_a, cb_wt);
                    mmf_init<MF, 1>(cb_wt, cb_a);
                    for (uint32_t k = 0; k < k_cnt; k++) {
                        for (uint32_t m = 0; m < m_cnt; m++) {
                            mmf<MF>(cb_wt, cb_a, k, k * MT + m0 + m, m);
                        }
                    }
                    if (!is_last) {
                        tile_regs_commit();
                        pack_reconfig_data_format(id_out_acc);
                        tile_regs_wait();
                        for (uint32_t m = 0; m < m_cnt; m++) pack_tile(m, id_out_acc);
                        tile_regs_release();
                    } else {
                        apply_gout(m_cnt, gw);
                        transpose_dest_init<true, true>();
                        for (uint32_t m = 0; m < m_cnt; m++) transpose_dest<true, true>(m);
                        tile_regs_commit();
                        co.reserve_back(m_cnt);
                        pack_reconfig_data_format(cb_out);
                        tile_regs_wait();
                        for (uint32_t m = 0; m < m_cnt; m++) pack_tile(m, cb_out);
                        tile_regs_release();
                        co.push_back(m_cnt);
                    }
                }
                cwt.pop_front(16);
            }

            cs.pop_front(G_MAX);
            ca.pop_front(A_SLOT_T);
            if (!is_first) c_in_acc.pop_front(ACC_CAP);
            if (!is_last)  c_out_acc.push_back(ACC_CAP);
            if (global_o < N_GRP * NSO - 2) {
                cack.reserve_back(1);
                cack.push_back(1);
            }
            global_o++;
        }
        if (gc < G_MAX) cg.pop_front(G_MAX - gc);
    }
}
