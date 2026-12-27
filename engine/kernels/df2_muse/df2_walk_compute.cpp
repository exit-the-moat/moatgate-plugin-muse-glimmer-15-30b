// SPDX-License-Identifier: Apache-2.0
// df2_walk_compute.cpp: On-device DFlash2 candidate selector lattice compute (1 core per stream, B cores in parallel).
// For each draft slot e = 0..6:
//   1. p_vec[0..255] (FP32) = pred[prev_id] (bf16) * hproj[e] (bf16) -> packed to cb_ph (float32, zero truncation)
//   2. ed[0..15] (FP32) = sum_{j=0..7} succ[0..15, 32j..32j+31] (bf16) @ p_vec[32j..32j+31] (fp32)
//   3. Hardware RNE pack DST[0] -> cb_ed (bfloat16) matching CPU ed_bf bit-for-bit!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_p = 0, cb_h = 1, cb_s = 2, cb_ph = 3, cb_ed = 16;

void kernel_main() {
    constexpr uint32_t N_DRAFT = get_compile_time_arg_val(0); // 7

    compute_kernel_hw_startup(cb_p, cb_h, cb_ph);
    CircularBuffer cp(cb_p), ch(cb_h), cs(cb_s), cph(cb_ph), ced(cb_ed);

    for (uint32_t e = 0; e < N_DRAFT; e++) {
        // 1. p_vec = pred * hproj (8 tiles, packed as float32 into cb_ph)
        cp.wait_front(8);
        ch.wait_front(8);
        cph.reserve_back(8);
        reconfig_data_format(cb_h, cb_p);
        mul_tiles_init(cb_p, cb_h);
        pack_reconfig_data_format(cb_ph);
        for (uint32_t grp = 0; grp < 2u; grp++) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4u; i++) {
                const uint32_t j = grp * 4u + i;
                mul_tiles(cb_p, cb_h, j, j, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4u; i++) {
                pack_tile(i, cb_ph);
            }
            tile_regs_release();
        }
        cph.push_back(8);
        cp.pop_front(8);
        ch.pop_front(8);

        // 2. ed[0..15] = succ[16, 256] @ p_vec[256, 1] -> pack to bfloat16 (hardware RNE!)
        cs.wait_front(8);
        cph.wait_front(8);
        ced.reserve_back(1);
        reconfig_data_format(cb_ph, cb_s);
        matmul_init(cb_s, cb_ph, 0);
        pack_reconfig_data_format(cb_ed);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 8u; j++) {
            matmul_tiles(cb_s, cb_ph, j, j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ed);
        tile_regs_release();
        ced.push_back(1);
        cs.pop_front(8);
        cph.pop_front(8);
    }
}
