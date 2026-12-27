// SPDX-License-Identifier: Apache-2.0
// muse_rmsn_rowpar_compute.cpp: Zero-barrier 1-core-per-tile-row L1-resident 23-bit IEEE FP32 RMSNorm.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
FORCE_INLINE void rowsum_dst0_sfpi() {
#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        sfpi::vFloat s = (sfpi::vFloat(sfpi::dst_reg[rb]) + sfpi::vFloat(sfpi::dst_reg[rb + 1]))
                       + (sfpi::vFloat(sfpi::dst_reg[8 + rb]) + sfpi::vFloat(sfpi::dst_reg[9 + rb]));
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
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t CB_X     = 0;
constexpr uint32_t CB_W     = 1;
constexpr uint32_t CB_RESID = 2;
constexpr uint32_t CB_PRE_W = 3;
constexpr uint32_t CB_RSQRT = 9;
constexpr uint32_t CB_MID   = 11;
constexpr uint32_t CB_OUT   = 16;
constexpr uint32_t CB_OUT2  = 17;

constexpr uint32_t HT  = 208u;
constexpr uint32_t CH  = 8u;
constexpr uint32_t NCH = HT / CH;  // 26

void kernel_main() {
    constexpr uint32_t HAS_W        = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_RESID    = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_PRE      = get_compile_time_arg_val(2);
    constexpr uint32_t INV_H_BITS   = get_compile_time_arg_val(3);
    constexpr uint32_t EPS_BITS     = get_compile_time_arg_val(4);
    constexpr uint32_t PRE_EPS_BITS = get_compile_time_arg_val(5);

    const uint32_t tm_cnt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_X, CB_X, CB_OUT);

    auto compute_rsqrt_from_cb = [&](uint32_t cb_src, uint32_t eps_bits) __attribute__((always_inline)) {
        cb_reserve_back(CB_RSQRT, 1);
        reconfig_data_format(cb_src, cb_src);
        pack_reconfig_data_format(CB_RSQRT);
        tile_regs_acquire();
        mul_tiles_init(cb_src, cb_src);
        for (uint32_t k = 0u; k < HT; ++k) {
            mul_tiles(cb_src, cb_src, k, k, 0);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H_BITS);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_RSQRT);
        tile_regs_release();
        cb_push_back(CB_RSQRT, 1);
    };

    for (uint32_t t = 0u; t < tm_cnt; ++t) {
        cb_wait_front(CB_X, HT);
        compute_rsqrt_from_cb(CB_X, EPS_BITS);

        if constexpr (HAS_RESID) cb_wait_front(CB_RESID, HT);
        cb_wait_front(CB_RSQRT, 1);

        // Normalize pass 1 (26 chunks of 8; inner 2 tiles per DEST batch)
        for (uint32_t c = 0u; c < NCH; ++c) {
            if constexpr (HAS_W) cb_wait_front(CB_W, CH);
            cb_reserve_back(CB_OUT, CH);
            if constexpr (HAS_PRE) cb_reserve_back(CB_MID, CH);
            const uint32_t k0 = c * CH;
            for (uint32_t j = 0u; j < CH; j += 2u) {
                tile_regs_acquire();
                if constexpr (HAS_W) {
                    reconfig_data_format(CB_X, CB_W);
                    mul_tiles_init(CB_X, CB_W);
                    mul_tiles(CB_X, CB_W, k0 + j, j, 0);
                    mul_tiles(CB_X, CB_W, k0 + j + 1u, j + 1u, 1);
                } else {
                    reconfig_data_format_srca(CB_X);
                    copy_tile_to_dst_init_short(CB_X);
                    copy_tile(CB_X, k0 + j, 0);
                    copy_tile(CB_X, k0 + j + 1u, 1);
                }
                reconfig_data_format_srca(CB_RSQRT);
                copy_tile_to_dst_init_short(CB_RSQRT);
                copy_tile(CB_RSQRT, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 2, 1);
                if constexpr (HAS_RESID) {
                    reconfig_data_format_srca(CB_RESID);
                    copy_tile_to_dst_init_short(CB_RESID);
                    copy_tile(CB_RESID, k0 + j, 2);
                    copy_tile(CB_RESID, k0 + j + 1u, 3);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 0);
                    add_binary_tile(1, 3, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_OUT);
                pack_tile(0, CB_OUT);
                pack_tile(1, CB_OUT);
                if constexpr (HAS_PRE) {
                    pack_reconfig_data_format(CB_MID);
                    pack_tile(0, CB_MID);
                    pack_tile(1, CB_MID);
                }
                tile_regs_release();
            }
            cb_push_back(CB_OUT, CH);
            if constexpr (HAS_PRE) cb_push_back(CB_MID, CH);
            if constexpr (HAS_W) cb_pop_front(CB_W, CH);
        }
        cb_pop_front(CB_RSQRT, 1);
        cb_pop_front(CB_X, HT);
        if constexpr (HAS_RESID) cb_pop_front(CB_RESID, HT);

        // Optional fused pre-norm pass 2 (100% L1-resident from CB_MID!)
        if constexpr (HAS_PRE) {
            cb_wait_front(CB_MID, HT);
            compute_rsqrt_from_cb(CB_MID, PRE_EPS_BITS);
            cb_wait_front(CB_RSQRT, 1);

            for (uint32_t c = 0u; c < NCH; ++c) {
                cb_wait_front(CB_PRE_W, CH);
                cb_reserve_back(CB_OUT2, CH);
                const uint32_t k0 = c * CH;
                for (uint32_t j = 0u; j < CH; j += 2u) {
                    tile_regs_acquire();
                    reconfig_data_format(CB_MID, CB_PRE_W);
                    mul_tiles_init(CB_MID, CB_PRE_W);
                    mul_tiles(CB_MID, CB_PRE_W, k0 + j, j, 0);
                    mul_tiles(CB_MID, CB_PRE_W, k0 + j + 1u, j + 1u, 1);
                    reconfig_data_format_srca(CB_RSQRT);
                    copy_tile_to_dst_init_short(CB_RSQRT);
                    copy_tile(CB_RSQRT, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 0);
                    mul_binary_tile(1, 2, 1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT2);
                    pack_tile(0, CB_OUT2);
                    pack_tile(1, CB_OUT2);
                    tile_regs_release();
                }
                cb_push_back(CB_OUT2, CH);
                cb_pop_front(CB_PRE_W, CH);
            }
            cb_pop_front(CB_RSQRT, 1);
            cb_pop_front(CB_MID, HT);
        }
    }
}
