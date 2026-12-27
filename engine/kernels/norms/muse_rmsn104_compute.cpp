// SPDX-License-Identifier: Apache-2.0
// muse_rmsn104_compute.cpp: 104-core 23-bit IEEE FP32 RMSNorm / Fused PostNorm+ResidAdd / Fused PostNorm+ResidAdd+PreNorm
// Compute kernel for Muse-Glimmer-1.5 (H=6656, HT=208 tiles -> 104 cores x 2 tiles/core).
// Zero 7-bit FPU truncation on reductions (full 23-bit FP32 SFPI rowsum + UnpackToDestFp32 add/mul).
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

constexpr uint32_t CB_X         = 0;   // bf16 (Default)
constexpr uint32_t CB_W         = 1;   // bf16 (Default)
constexpr uint32_t CB_RESID     = 2;   // bf16 (Default)
constexpr uint32_t CB_PRE_W     = 3;   // bf16 (Default)
constexpr uint32_t CB_PART      = 4;   // fp32 (pack-only)
constexpr uint32_t CB_ROW_G     = 5;   // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_RSUM      = 6;   // fp32 (pack-only)
constexpr uint32_t CB_COL_G     = 7;   // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_RSQRT_SRC = 8;   // fp32 (pack-only)
constexpr uint32_t CB_RSQRT     = 9;   // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_XNW       = 10;  // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_MID       = 11;  // fp32 (UnpackToDestFp32!)
constexpr uint32_t CB_OUT       = 16;  // bf16 (pack-only)
constexpr uint32_t CB_OUT2      = 17;  // bf16 (pack-only)

constexpr uint32_t MAX_ROW = 11u;
constexpr uint32_t N_ROWS  = 10u;

void kernel_main() {
    constexpr uint32_t NT_M         = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_W        = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_RESID    = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_PRE      = get_compile_time_arg_val(3);
    constexpr uint32_t INV_H_BITS   = get_compile_time_arg_val(4);
    constexpr uint32_t EPS_BITS     = get_compile_time_arg_val(5);
    constexpr uint32_t PRE_EPS_BITS = get_compile_time_arg_val(6);

    const uint32_t c       = get_arg_val<uint32_t>(0);
    const uint32_t lx      = get_arg_val<uint32_t>(1);
    const uint32_t row_cnt = get_arg_val<uint32_t>(2);
    const bool is_rl   = (lx == 0u);
    const bool is_root = (c == 0u);

    compute_kernel_hw_startup(CB_X, CB_X, CB_OUT);
    if constexpr (HAS_W) cb_wait_front(CB_W, 2);
    if constexpr (HAS_PRE) cb_wait_front(CB_PRE_W, 2);

    auto do_reduce_rsqrt = [&](uint32_t eps_bits) __attribute__((always_inline)) {
        if (is_rl) {
            cb_wait_front(CB_ROW_G, MAX_ROW);
            cb_reserve_back(CB_RSUM, 1);
            reconfig_data_format_srca(CB_ROW_G);
            pack_reconfig_data_format(CB_RSUM);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_ROW_G);
            copy_tile(CB_ROW_G, 0, 0);
            for (uint32_t i = 1u; i < row_cnt; ++i) {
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
            cb_pop_front(CB_ROW_G, MAX_ROW);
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
            add_unary_tile(0, eps_bits);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RSQRT_SRC);
            tile_regs_release();
            cb_push_back(CB_RSQRT_SRC, 1);
            cb_pop_front(CB_COL_G, N_ROWS);
        }
    };

    for (uint32_t tm = 0u; tm < NT_M; ++tm) {
        cb_wait_front(CB_X, 2);

        // 1. Exact 23-bit FP32 rowsum(x0^2 + x1^2) -> CB_PART (1 fp32 tile)
        cb_reserve_back(CB_PART, 1);
        reconfig_data_format(CB_X, CB_X);
        pack_reconfig_data_format(CB_PART);
        mul_tiles_init(CB_X, CB_X);
        tile_regs_acquire();
        mul_tiles(CB_X, CB_X, 0, 0, 0);
        mul_tiles(CB_X, CB_X, 1, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_PART);
        tile_regs_release();
        cb_push_back(CB_PART, 1);

        // 2. Overlap xnw[0..1] = x[0..1] * w[0..1] (or x if weightless) -> CB_XNW (2 fp32 tiles)
        cb_reserve_back(CB_XNW, 2);
        pack_reconfig_data_format(CB_XNW);
        if constexpr (HAS_W) {
            reconfig_data_format(CB_X, CB_W);
            mul_tiles_init(CB_X, CB_W);
            tile_regs_acquire();
            mul_tiles(CB_X, CB_W, 0, 0, 0);
            mul_tiles(CB_X, CB_W, 1, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XNW);
            pack_tile(1, CB_XNW);
            tile_regs_release();
        } else {
            reconfig_data_format_srca(CB_X);
            copy_tile_to_dst_init_short(CB_X);
            tile_regs_acquire();
            copy_tile(CB_X, 0, 0);
            copy_tile(CB_X, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XNW);
            pack_tile(1, CB_XNW);
            tile_regs_release();
        }
        cb_push_back(CB_XNW, 2);
        cb_pop_front(CB_X, 2);

        // 3. 2-stage FP32 reduction + rsqrt
        do_reduce_rsqrt(EPS_BITS);

        // 4. Normalize (and optionally add residual!) in 23-bit FP32
        cb_wait_front(CB_XNW, 2);
        cb_wait_front(CB_RSQRT, 1);
        if constexpr (HAS_RESID) cb_wait_front(CB_RESID, 2);
        cb_reserve_back(CB_OUT, 2);
        if constexpr (HAS_PRE) cb_reserve_back(CB_MID, 2);

        tile_regs_acquire();
        reconfig_data_format_srca(CB_XNW);
        copy_tile_to_dst_init_short(CB_XNW);
        copy_tile(CB_XNW, 0, 0);
        copy_tile(CB_XNW, 1, 1);
        reconfig_data_format_srca(CB_RSQRT);
        copy_tile_to_dst_init_short(CB_RSQRT);
        copy_tile(CB_RSQRT, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        if constexpr (HAS_RESID) {
            // Note: CB_RESID is bf16 -> unpack into srca via copy_tile (fp32 DEST!), add via SFPU!
            reconfig_data_format_srca(CB_RESID);
            copy_tile_to_dst_init_short(CB_RESID);
            copy_tile(CB_RESID, 0, 2);
            copy_tile(CB_RESID, 1, 3);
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

        cb_push_back(CB_OUT, 2);
        if constexpr (HAS_PRE) cb_push_back(CB_MID, 2);
        cb_pop_front(CB_RSQRT, 1);
        cb_pop_front(CB_XNW, 2);
        if constexpr (HAS_RESID) cb_pop_front(CB_RESID, 2);

        // 5. Optional fused Pre-Norm on resid_new (already in CB_MID as exact FP32!)
        if constexpr (HAS_PRE) {
            cb_wait_front(CB_MID, 2);

            // rowsum(mid0^2 + mid1^2) -> CB_PART
            cb_reserve_back(CB_PART, 1);
            reconfig_data_format_srca(CB_MID);
            pack_reconfig_data_format(CB_PART);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_MID);
            copy_tile(CB_MID, 0, 0);
            copy_tile(CB_MID, 1, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            mul_binary_tile(1, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_PART);
            tile_regs_release();
            cb_push_back(CB_PART, 1);

            // Overlap mnw[0..1] = mid[0..1] * pre_w[0..1] -> CB_XNW (2 fp32 tiles)
            cb_reserve_back(CB_XNW, 2);
            pack_reconfig_data_format(CB_XNW);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_MID);
            copy_tile_to_dst_init_short(CB_MID);
            copy_tile(CB_MID, 0, 0);
            copy_tile(CB_MID, 1, 1);
            reconfig_data_format_srca(CB_PRE_W);
            copy_tile_to_dst_init_short(CB_PRE_W);
            copy_tile(CB_PRE_W, 0, 2);
            copy_tile(CB_PRE_W, 1, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XNW);
            pack_tile(1, CB_XNW);
            tile_regs_release();
            cb_push_back(CB_XNW, 2);
            cb_pop_front(CB_MID, 2);

            // 2-stage reduction with PRE_EPS_BITS
            do_reduce_rsqrt(PRE_EPS_BITS);

            // Final pre-norm normalize -> CB_OUT2 (bf16)
            cb_wait_front(CB_XNW, 2);
            cb_wait_front(CB_RSQRT, 1);
            cb_reserve_back(CB_OUT2, 2);
            pack_reconfig_data_format(CB_OUT2);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XNW);
            copy_tile_to_dst_init_short(CB_XNW);
            copy_tile(CB_XNW, 0, 0);
            copy_tile(CB_XNW, 1, 1);
            reconfig_data_format_srca(CB_RSQRT);
            copy_tile_to_dst_init_short(CB_RSQRT);
            copy_tile(CB_RSQRT, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 2, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT2);
            pack_tile(1, CB_OUT2);
            tile_regs_release();
            cb_push_back(CB_OUT2, 2);
            cb_pop_front(CB_RSQRT, 1);
            cb_pop_front(CB_XNW, 2);
        }
    }

    if constexpr (HAS_W) cb_pop_front(CB_W, 2);
    if constexpr (HAS_PRE) cb_pop_front(CB_PRE_W, 2);
}
