// SPDX-License-Identifier: Apache-2.0
// muse_rmsn_grp_compute.cpp: Multi-group parallel 104-core 23-bit IEEE FP32 RMSNorm compute kernel.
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

constexpr uint32_t CB_X         = 0;
constexpr uint32_t CB_W         = 1;
constexpr uint32_t CB_RESID     = 2;
constexpr uint32_t CB_PRE_W     = 3;
constexpr uint32_t CB_PART      = 4;
constexpr uint32_t CB_GRP_G     = 5;
constexpr uint32_t CB_RSQRT_SRC = 8;
constexpr uint32_t CB_RSQRT     = 9;
constexpr uint32_t CB_XNW       = 10;
constexpr uint32_t CB_MID       = 11;
constexpr uint32_t CB_OUT       = 16;
constexpr uint32_t CB_OUT2      = 17;

void kernel_main() {
    constexpr uint32_t G_CORES      = get_compile_time_arg_val(0);
    constexpr uint32_t TPC          = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_W        = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_RESID    = get_compile_time_arg_val(3);
    constexpr uint32_t HAS_PRE      = get_compile_time_arg_val(4);
    constexpr uint32_t INV_H_BITS   = get_compile_time_arg_val(5);
    constexpr uint32_t EPS_BITS     = get_compile_time_arg_val(6);
    constexpr uint32_t PRE_EPS_BITS = get_compile_time_arg_val(7);

    const uint32_t lid = get_arg_val<uint32_t>(0);
    const bool is_root = (lid == 0u);

    compute_kernel_hw_startup(CB_X, CB_X, CB_OUT);
    cb_wait_front(CB_X, TPC);
    if constexpr (HAS_W) cb_wait_front(CB_W, TPC);
    if constexpr (HAS_PRE) cb_wait_front(CB_PRE_W, TPC);

    // 1. Sum x[k]^2 across k=0..TPC-1 in DEST[0] -> rowsum -> CB_PART
    cb_reserve_back(CB_PART, 1);
    reconfig_data_format(CB_X, CB_X);
    pack_reconfig_data_format(CB_PART);
    mul_tiles_init(CB_X, CB_X);
    tile_regs_acquire();
    for (uint32_t k = 0u; k < TPC; ++k) {
        mul_tiles(CB_X, CB_X, k, k, 0);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_PART);
    tile_regs_release();
    cb_push_back(CB_PART, 1);

    // 2. Overlap xnw = x * w -> CB_XNW (chunked by 4 to stay inside DEST[0..3])
    cb_reserve_back(CB_XNW, TPC);
    pack_reconfig_data_format(CB_XNW);
    for (uint32_t k0 = 0u; k0 < TPC; k0 += 4u) {
        const uint32_t cnt = (k0 + 4u <= TPC) ? 4u : (TPC - k0);
        if constexpr (HAS_W) {
            reconfig_data_format(CB_X, CB_W);
            mul_tiles_init(CB_X, CB_W);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cnt; ++j) mul_tiles(CB_X, CB_W, k0 + j, k0 + j, j);
        } else {
            reconfig_data_format_srca(CB_X);
            copy_tile_to_dst_init_short(CB_X);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cnt; ++j) copy_tile(CB_X, k0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < cnt; ++j) pack_tile(j, CB_XNW);
        tile_regs_release();
    }
    cb_push_back(CB_XNW, TPC);
    cb_pop_front(CB_X, TPC);

    // 3. 1-stage root reduction + rsqrt(EPS_BITS)
    auto root_reduce = [&](uint32_t eps_bits) __attribute__((always_inline)) {
        if (is_root) {
            cb_wait_front(CB_GRP_G, G_CORES);
            cb_reserve_back(CB_RSQRT_SRC, 1);
            reconfig_data_format_srca(CB_GRP_G);
            pack_reconfig_data_format(CB_RSQRT_SRC);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(CB_GRP_G);
            copy_tile(CB_GRP_G, 0, 0);
            for (uint32_t i = 1u; i < G_CORES; ++i) {
                copy_tile_to_dst_init_short(CB_GRP_G);
                copy_tile(CB_GRP_G, i, 1);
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
            cb_pop_front(CB_GRP_G, G_CORES);
        }
    };
    root_reduce(EPS_BITS);

    // 4. Normalize [+ resid] (chunked by 2 to fit DEST[0..3])
    cb_wait_front(CB_XNW, TPC);
    cb_wait_front(CB_RSQRT, 1);
    if constexpr (HAS_RESID) cb_wait_front(CB_RESID, TPC);
    cb_reserve_back(CB_OUT, TPC);
    if constexpr (HAS_PRE) cb_reserve_back(CB_MID, TPC);
    for (uint32_t k0 = 0u; k0 < TPC; k0 += 2u) {
        const uint32_t cnt = (k0 + 2u <= TPC) ? 2u : (TPC - k0);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XNW);
        copy_tile_to_dst_init_short(CB_XNW);
        for (uint32_t j = 0u; j < cnt; ++j) copy_tile(CB_XNW, k0 + j, j);
        reconfig_data_format_srca(CB_RSQRT);
        copy_tile_to_dst_init_short(CB_RSQRT);
        copy_tile(CB_RSQRT, 0, 2);
        mul_binary_tile_init();
        for (uint32_t j = 0u; j < cnt; ++j) mul_binary_tile(j, 2, j);
        if constexpr (HAS_RESID) {
            reconfig_data_format_srca(CB_RESID);
            copy_tile_to_dst_init_short(CB_RESID);
            for (uint32_t j = 0u; j < cnt; ++j) copy_tile(CB_RESID, k0 + j, 2 + j);
            add_binary_tile_init();
            for (uint32_t j = 0u; j < cnt; ++j) add_binary_tile(j, 2 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t j = 0u; j < cnt; ++j) pack_tile(j, CB_OUT);
        if constexpr (HAS_PRE) {
            pack_reconfig_data_format(CB_MID);
            for (uint32_t j = 0u; j < cnt; ++j) pack_tile(j, CB_MID);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUT, TPC);
    if constexpr (HAS_PRE) cb_push_back(CB_MID, TPC);
    cb_pop_front(CB_RSQRT, 1);
    cb_pop_front(CB_XNW, TPC);
    if constexpr (HAS_RESID) cb_pop_front(CB_RESID, TPC);

    // 5. Optional fused pre-norm
    if constexpr (HAS_PRE) {
        cb_wait_front(CB_MID, TPC);
        cb_reserve_back(CB_PART, 1);
        reconfig_data_format_srca(CB_MID);
        pack_reconfig_data_format(CB_PART);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(CB_MID);
        copy_tile(CB_MID, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        for (uint32_t k = 1u; k < TPC; ++k) {
            copy_tile_to_dst_init_short(CB_MID);
            copy_tile(CB_MID, k, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rowsum_dst0_sfpi, 0, VectorMode::C)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_PART);
        tile_regs_release();
        cb_push_back(CB_PART, 1);

        cb_reserve_back(CB_XNW, TPC);
        pack_reconfig_data_format(CB_XNW);
        for (uint32_t k0 = 0u; k0 < TPC; k0 += 2u) {
            const uint32_t cnt = (k0 + 2u <= TPC) ? 2u : (TPC - k0);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_MID);
            copy_tile_to_dst_init_short(CB_MID);
            for (uint32_t j = 0u; j < cnt; ++j) copy_tile(CB_MID, k0 + j, j);
            reconfig_data_format_srca(CB_PRE_W);
            copy_tile_to_dst_init_short(CB_PRE_W);
            for (uint32_t j = 0u; j < cnt; ++j) copy_tile(CB_PRE_W, k0 + j, 2 + j);
            mul_binary_tile_init();
            for (uint32_t j = 0u; j < cnt; ++j) mul_binary_tile(j, 2 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < cnt; ++j) pack_tile(j, CB_XNW);
            tile_regs_release();
        }
        cb_push_back(CB_XNW, TPC);
        cb_pop_front(CB_MID, TPC);

        root_reduce(PRE_EPS_BITS);

        cb_wait_front(CB_XNW, TPC);
        cb_wait_front(CB_RSQRT, 1);
        cb_reserve_back(CB_OUT2, TPC);
        pack_reconfig_data_format(CB_OUT2);
        for (uint32_t k0 = 0u; k0 < TPC; k0 += 2u) {
            const uint32_t cnt = (k0 + 2u <= TPC) ? 2u : (TPC - k0);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XNW);
            copy_tile_to_dst_init_short(CB_XNW);
            for (uint32_t j = 0u; j < cnt; ++j) copy_tile(CB_XNW, k0 + j, j);
            reconfig_data_format_srca(CB_RSQRT);
            copy_tile_to_dst_init_short(CB_RSQRT);
            copy_tile(CB_RSQRT, 0, 2);
            mul_binary_tile_init();
            for (uint32_t j = 0u; j < cnt; ++j) mul_binary_tile(j, 2, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < cnt; ++j) pack_tile(j, CB_OUT2);
            tile_regs_release();
        }
        cb_push_back(CB_OUT2, TPC);
        cb_pop_front(CB_RSQRT, 1);
        cb_pop_front(CB_XNW, TPC);
    }

    if constexpr (HAS_W) cb_pop_front(CB_W, TPC);
    if constexpr (HAS_PRE) cb_pop_front(CB_PRE_W, TPC);
}
