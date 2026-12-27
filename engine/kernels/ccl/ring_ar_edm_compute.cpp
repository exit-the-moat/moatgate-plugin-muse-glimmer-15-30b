// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// ring_ar_edm_compute.cpp: Exact FP32 fused local+peer reduction for RingAR2 & RingAR4!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_a   = 3u;
constexpr uint32_t cb_b   = 4u;
constexpr uint32_t cb_c   = 5u;
constexpr uint32_t cb_d   = 6u;
constexpr uint32_t cb_out = 16u;
} // namespace

void kernel_main() {
    constexpr uint32_t ND = get_compile_time_arg_val(0);
    const uint32_t loc_nt = get_arg_val<uint32_t>(0);

    constexpr uint32_t BATCH = 4u;
    CircularBuffer ca(cb_a), cb(cb_b), cc(cb_c), cd(cb_d), cout(cb_out);

    compute_kernel_hw_startup(cb_a, cb_b, cb_out);
    if constexpr (ND == 2u) {
        add_tiles_init(cb_a, cb_b, /*acc_to_dest=*/false);
    } else {
        add_tiles_init(cb_a, cb_b, /*acc_to_dest=*/true);
    }

    for (uint32_t off = 0u; off < loc_nt; off += BATCH) {
        const uint32_t n = (loc_nt - off >= BATCH) ? BATCH : (loc_nt - off);
        ca.wait_front(n);
        cb.wait_front(n);
        if constexpr (ND == 4u) {
            cc.wait_front(n);
            cd.wait_front(n);
        }
        cout.reserve_back(n);

        tile_regs_acquire();
        for (uint32_t j = 0u; j < n; ++j) {
            add_tiles(cb_a, cb_b, j, j, j);
        }
        if constexpr (ND == 4u) {
            for (uint32_t j = 0u; j < n; ++j) {
                add_tiles(cb_c, cb_d, j, j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < n; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();

        cout.push_back(n);
        ca.pop_front(n);
        cb.pop_front(n);
        if constexpr (ND == 4u) {
            cc.pop_front(n);
            cd.pop_front(n);
        }
    }
}
