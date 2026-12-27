// SPDX-License-Identifier: Apache-2.0
// muse_verify_gate_compute.cpp: fused attn_out * sigmoid(gate) in FP32 DEST.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_g = 1, cb_gs = 2, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(cb_g, cb_g, cb_gs);

    CircularBuffer ca(cb_a), cg(cb_g), cgs(cb_gs), co(cb_out);
    for (uint32_t tm = 0; tm < NT_M; tm++) {
        // 1. gs = sigmoid(gate) (exact SFPU sigmoid)
        cg.wait_front(4);
        cgs.reserve_back(4);
        copy_tile_to_dst_init_short(cb_g);
        sigmoid_tile_init();
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) {
            copy_tile(cb_g, c, c);
            sigmoid_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_gs);
        tile_regs_release();
        cgs.push_back(4);
        cg.pop_front(4);

        // 2. out = attn * gs
        ca.wait_front(4);
        cgs.wait_front(4);
        co.reserve_back(4);
        mul_tiles_init(cb_a, cb_gs);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_a, cb_gs, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_out);
        tile_regs_release();
        co.push_back(4);
        ca.pop_front(4);
        cgs.pop_front(4);
    }
}
