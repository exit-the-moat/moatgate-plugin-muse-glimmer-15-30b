// SPDX-License-Identifier: Apache-2.0
// muse_verify_qkvg_compute.cpp: weightless FP32 QK-RMSNorm (eps=1e-5) + optional Q scale (3.87)
// + optional HF rotate_half RoPE (IS_SWA=1) for Muse-Glimmer-1.5 target verify (B x 16 tokens).
//
// Core mapping (cid = 0 .. NH_LOC + 2*NKV_LOC - 1):
//   0 .. NH_LOC-1               : Q heads (scale = 3.87, norm = True, RoPE = IS_SWA)
//   NH_LOC .. NH_LOC+NKV_LOC-1  : K heads (scale = 1.0,  norm = True, RoPE = IS_SWA)
//   NH_LOC+NKV_LOC .. end       : V heads (DM pass-through only; compute exits immediately)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_ones = 4;
constexpr uint32_t cb_sq = 12, cb_inv = 13, cb_xn = 15, cb_out = 16, cb_t0 = 17, cb_t1 = 18;

void kernel_main() {
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(0);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t NH_LOC     = get_compile_time_arg_val(2);
    constexpr uint32_t N_COMP     = get_compile_time_arg_val(3); // NH_LOC + NKV_LOC
    constexpr uint32_t NT_M       = get_compile_time_arg_val(4);
    constexpr uint32_t IS_SWA     = get_compile_time_arg_val(5);

    const uint32_t cid = get_arg_val<uint32_t>(0);
    if (cid >= N_COMP) return;
    const bool is_q = (cid < NH_LOC);

    compute_kernel_hw_startup(cb_x, cb_x, cb_out);

    CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), c1(cb_ones);
    CircularBuffer csq(cb_sq), cinv(cb_inv), cxn(cb_xn), co(cb_out), ct0(cb_t0), ct1(cb_t1);

    c1.wait_front(1);

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        // 1. sq[0..3] = x^2
        cx.wait_front(4);
        csq.reserve_back(4);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        mul_tiles_init(cb_x, cb_x);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_x, cb_x, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_sq);
        tile_regs_release();
        csq.push_back(4);

        // 2. inv_rms = rsqrt(mean(x^2) + eps) [* q_scale if Q]
        csq.wait_front(4);
        cinv.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
        pack_reconfig_data_format(cb_inv);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_sq, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        if (is_q) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, SCALE_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv);
        tile_regs_release();
        cinv.push_back(1);
        csq.pop_front(4);

        // 3. xn = x * inv_rms (directly to cb_out if Global NoPE!)
        cinv.wait_front(1);
        if constexpr (IS_SWA == 0u) {
            co.reserve_back(4);
            reconfig_data_format(cb_x, cb_inv);
            pack_reconfig_data_format(cb_out);
            mul_tiles_init(cb_x, cb_inv);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_x, cb_inv, c, 0, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_out);
            tile_regs_release();
            co.push_back(4);
            cx.pop_front(4);
            cinv.pop_front(1);
        } else {
            cxn.reserve_back(4);
            reconfig_data_format(cb_x, cb_inv);
            pack_reconfig_data_format(cb_xn);
            mul_tiles_init(cb_x, cb_inv);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_x, cb_inv, c, 0, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_xn);
            tile_regs_release();
            cxn.push_back(4);
            cx.pop_front(4);
            cinv.pop_front(1);

            // 4. HF rotate_half RoPE (HD=128 -> half=64 = 2 tiles)
            cxn.wait_front(4);
            cc.wait_front(4);
            ct0.reserve_back(4);
            reconfig_data_format(cb_xn, cb_c);
            pack_reconfig_data_format(cb_t0);
            mul_tiles_init(cb_xn, cb_c);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_xn, cb_c, c, c, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_t0);
            tile_regs_release();
            ct0.push_back(4);
            cc.pop_front(4);

            cs.wait_front(4);
            ct1.reserve_back(4);
            reconfig_data_format(cb_xn, cb_s);
            pack_reconfig_data_format(cb_t1);
            mul_tiles_init(cb_xn, cb_s);
            tile_regs_acquire();
            mul_tiles(cb_xn, cb_s, 2, 0, 0);
            mul_tiles(cb_xn, cb_s, 3, 1, 1);
            mul_tiles(cb_xn, cb_s, 0, 2, 2);
            mul_tiles(cb_xn, cb_s, 1, 3, 3);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_t1);
            tile_regs_release();
            ct1.push_back(4);
            cxn.pop_front(4);
            cs.pop_front(4);

            ct0.wait_front(4);
            ct1.wait_front(4);
            co.reserve_back(4);
            reconfig_data_format(cb_t0, cb_t1);
            pack_reconfig_data_format(cb_out);
            tile_regs_acquire();
            sub_tiles_init(cb_t0, cb_t1);
            sub_tiles(cb_t0, cb_t1, 0, 0, 0);
            sub_tiles(cb_t0, cb_t1, 1, 1, 1);
            add_tiles_init(cb_t0, cb_t1);
            add_tiles(cb_t0, cb_t1, 2, 2, 2);
            add_tiles(cb_t0, cb_t1, 3, 3, 3);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_out);
            tile_regs_release();
            co.push_back(4);
            ct0.pop_front(4);
            ct1.pop_front(4);
        }
    }

    c1.pop_front(1);
}
