// SPDX-License-Identifier: Apache-2.0
// df2_muse_gconv_rmsn_compute.cpp: 104-core 2-tile/core fused GroupedConv + [ResAdd] + 23-bit IEEE FP32 RMSNorm.
// Zero sfpi::max (Blackhole A0 safe).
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
} // namespace ckernel::sfpu
#endif

constexpr uint32_t CB_X0        = 0;
constexpr uint32_t CB_X1        = 1;
constexpr uint32_t CB_B0        = 2;
constexpr uint32_t CB_D0        = 3;
constexpr uint32_t CB_B1        = 4;
constexpr uint32_t CB_D1        = 5;
constexpr uint32_t CB_RES       = 6;
constexpr uint32_t CB_NW        = 8;
constexpr uint32_t CB_XNORM     = 10;
constexpr uint32_t CB_PART      = 12;
constexpr uint32_t CB_ROW_G     = 13;
constexpr uint32_t CB_RSUM      = 14;
constexpr uint32_t CB_COL_G     = 15;
constexpr uint32_t CB_RES_OUT   = 16;
constexpr uint32_t CB_RSQRT_SRC = 17;
constexpr uint32_t CB_RSQRT     = 18;
constexpr uint32_t CB_XNW       = 19;
constexpr uint32_t CB_H_OUT     = 20;

constexpr uint32_t ROW_MAX = 11u;
constexpr uint32_t N_ROWS  = 10u;

void kernel_main() {
    constexpr uint32_t HAS_RES    = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_RES  = get_compile_time_arg_val(1);
    constexpr uint32_t NT_M       = get_compile_time_arg_val(2);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(3);
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(4);

    const uint32_t cid  = get_arg_val<uint32_t>(0);
    const uint32_t lx   = get_arg_val<uint32_t>(1);
    const uint32_t rlen = get_arg_val<uint32_t>(2);
    const bool is_rl   = (lx == 0u);
    const bool is_root = (cid == 0u);

    compute_kernel_hw_startup(CB_B0, CB_D0, CB_XNORM);
    cb_wait_front(CB_B0, 2);
    cb_wait_front(CB_B1, 2);
    cb_wait_front(CB_NW, 2);

    for (uint32_t tm = 0; tm < NT_M; ++tm) {
        // 1. GroupedConv + [ResAdd] for both tiles k=0,1 -> CB_XNORM (2) (+ CB_RES_OUT (2))
        for (uint32_t k = 0; k < 2u; ++k) {
            cb_wait_front(CB_X0, 1);
            cb_wait_front(CB_X1, 1);
            cb_wait_front(CB_D0, 1);
            cb_wait_front(CB_D1, 1);
            if constexpr (HAS_RES) {
                cb_wait_front(CB_RES, 1);
            }

            reconfig_data_format(CB_X0, CB_X0);
            pack_reconfig_data_format(CB_XNORM);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_X0);
            copy_tile(CB_X0, 0, 1);
            copy_tile_to_dst_init_short(CB_X1);
            copy_tile(CB_X1, 0, 3);
            add_tiles_init(CB_B0, CB_D0);
            add_tiles(CB_B0, CB_D0, k, 0, 0);
            add_tiles_init(CB_B1, CB_D1);
            add_tiles(CB_B1, CB_D1, k, 0, 2);

            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(2, 3, 2);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);

            if constexpr (HAS_RES) {
                copy_tile_to_dst_init_short(CB_RES);
                copy_tile(CB_RES, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();

            cb_reserve_back(CB_XNORM, 1);
            if constexpr (WRITE_RES) {
                cb_reserve_back(CB_RES_OUT, 1);
            }
            tile_regs_wait();
            pack_tile(0, CB_XNORM);
            if constexpr (WRITE_RES) {
                pack_tile(0, CB_RES_OUT);
            }
            tile_regs_release();
            cb_push_back(CB_XNORM, 1);
            if constexpr (WRITE_RES) {
                cb_push_back(CB_RES_OUT, 1);
            }

            cb_pop_front(CB_X0, 1);
            cb_pop_front(CB_X1, 1);
            cb_pop_front(CB_D0, 1);
            cb_pop_front(CB_D1, 1);
            if constexpr (HAS_RES) {
                cb_pop_front(CB_RES, 1);
            }
        }

        // 2. Exact 23-bit FP32 rowsum(xnorm[0]^2 + xnorm[1]^2) -> CB_PART (1 fp32 tile)
        cb_wait_front(CB_XNORM, 2);
        cb_reserve_back(CB_PART, 1);
        reconfig_data_format(CB_XNORM, CB_XNORM);
        pack_reconfig_data_format(CB_PART);
        mul_tiles_init(CB_XNORM, CB_XNORM);
        tile_regs_acquire();
        mul_tiles(CB_XNORM, CB_XNORM, 0, 0, 0);
        mul_tiles(CB_XNORM, CB_XNORM, 1, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_PART);
        tile_regs_release();
        cb_push_back(CB_PART, 1);

        // 3. Overlap xnw[0..1] = xnorm[0..1] * nw[0..1] -> CB_XNW (2 fp32 tiles)
        cb_reserve_back(CB_XNW, 2);
        reconfig_data_format(CB_XNORM, CB_NW);
        pack_reconfig_data_format(CB_XNW);
        mul_tiles_init(CB_XNORM, CB_NW);
        tile_regs_acquire();
        mul_tiles(CB_XNORM, CB_NW, 0, 0, 0);
        mul_tiles(CB_XNORM, CB_NW, 1, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_XNW);
        pack_tile(1, CB_XNW);
        tile_regs_release();
        cb_push_back(CB_XNW, 2);
        cb_pop_front(CB_XNORM, 2);

        // 4. 2-stage 23-bit IEEE FP32 reduction
        if (is_rl) {
            cb_wait_front(CB_ROW_G, ROW_MAX);
            cb_reserve_back(CB_RSUM, 1);
            reconfig_data_format_srca(CB_ROW_G);
            pack_reconfig_data_format(CB_RSUM);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_ROW_G);
            copy_tile(CB_ROW_G, 0, 0);
            for (uint32_t i = 1u; i < rlen; ++i) {
                copy_tile_to_dst_init_short(CB_ROW_G);
                copy_tile(CB_ROW_G, i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RSUM);
            tile_regs_release();
            cb_push_back(CB_RSUM, 1);
            cb_pop_front(CB_ROW_G, ROW_MAX);
        }
        if (is_root) {
            cb_wait_front(CB_COL_G, N_ROWS);
            cb_reserve_back(CB_RSQRT_SRC, 1);
            reconfig_data_format_srca(CB_COL_G);
            pack_reconfig_data_format(CB_RSQRT_SRC);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_COL_G);
            copy_tile(CB_COL_G, 0, 0);
            for (uint32_t i = 1u; i < N_ROWS; ++i) {
                copy_tile_to_dst_init_short(CB_COL_G);
                copy_tile(CB_COL_G, i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_H_BITS);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RSQRT_SRC);
            tile_regs_release();
            cb_push_back(CB_RSQRT_SRC, 1);
            cb_pop_front(CB_COL_G, N_ROWS);
        }

        // 5. Final normalize xnw[0..1] * rsqrt -> CB_H_OUT (2 bf16 tiles)
        cb_wait_front(CB_XNW, 2);
        cb_wait_front(CB_RSQRT, 1);
        cb_reserve_back(CB_H_OUT, 2);
        pack_reconfig_data_format(CB_H_OUT);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XNW);
        copy_tile_to_dst_init_short(CB_XNW);
        copy_tile(CB_XNW, 0, 0);
        copy_tile(CB_XNW, 1, 2);
        reconfig_data_format_srca(CB_RSQRT);
        copy_tile_to_dst_init_short(CB_RSQRT);
        copy_tile(CB_RSQRT, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(2, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_H_OUT);
        pack_tile(2, CB_H_OUT);
        tile_regs_release();
        cb_push_back(CB_H_OUT, 2);
        cb_pop_front(CB_RSQRT, 1);
        cb_pop_front(CB_XNW, 2);
    }

    cb_pop_front(CB_B0, 2);
    cb_pop_front(CB_B1, 2);
    cb_pop_front(CB_NW, 2);
}
