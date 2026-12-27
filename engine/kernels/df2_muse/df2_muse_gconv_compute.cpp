// SPDX-License-Identifier: Apache-2.0
// df2_muse_gconv_compute.cpp: 104-core 2-tile/core grouped_conv (+ optional res) or fused FP32 SwiGLU.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef DF2_SWIGLU_MODE
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#endif
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_out = 16;

void kernel_main() {
#ifdef DF2_SWIGLU_MODE
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    const uint32_t c_count = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_x0, cb_x1, cb_out);
    for (uint32_t tm = 0; tm < NT_M; ++tm) {
        for (uint32_t i = 0; i < c_count; ++i) {
            cb_wait_front(cb_x0, 1);
            cb_wait_front(cb_x1, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_x0);
            copy_tile(cb_x0, 0, 0);
            silu_tile_init();
            silu_tile(0);
            copy_tile_to_dst_init_short(cb_x1);
            copy_tile(cb_x1, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            cb_pop_front(cb_x0, 1);
            cb_pop_front(cb_x1, 1);
        }
    }
#else
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M    = get_compile_time_arg_val(1);
    binary_op_init_common(cb_b0, cb_d0, cb_out);
    cb_wait_front(cb_b0, 2);
    cb_wait_front(cb_b1, 2);

    for (uint32_t tm = 0; tm < NT_M; ++tm) {
        for (uint32_t k = 0; k < 2u; ++k) {
            cb_wait_front(cb_x0, 1);
            cb_wait_front(cb_x1, 1);
            cb_wait_front(cb_d0, 1);
            cb_wait_front(cb_d1, 1);
            if constexpr (HAS_RES) cb_wait_front(cb_res, 1);

            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_x0);
            copy_tile(cb_x0, 0, 1);
            copy_tile_to_dst_init_short(cb_x1);
            copy_tile(cb_x1, 0, 3);
            add_tiles_init(cb_b0, cb_d0);
            add_tiles(cb_b0, cb_d0, k, 0, 0);
            add_tiles_init(cb_b1, cb_d1);
            add_tiles(cb_b1, cb_d1, k, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(2, 3, 2);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            if constexpr (HAS_RES) {
                copy_tile_to_dst_init_short(cb_res);
                copy_tile(cb_res, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                cb_pop_front(cb_res, 1);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);

            cb_pop_front(cb_x0, 1);
            cb_pop_front(cb_x1, 1);
            cb_pop_front(cb_d0, 1);
            cb_pop_front(cb_d1, 1);
        }
    }
    cb_pop_front(cb_b0, 2);
    cb_pop_front(cb_b1, 2);
#endif
}
