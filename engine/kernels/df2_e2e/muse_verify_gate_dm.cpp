// SPDX-License-Identifier: Apache-2.0
// muse_verify_gate_dm.cpp: unpack attn_packed [1, B*NKV_LOC, QT*32, 128] + slice Gate from qkvg
// -> compute attn * sigmoid(gate) -> write o_in [1, 1, M_pad, q_loc].
// Core assignment: cid = 0 .. NH_LOC - 1 (1 core per local Q head!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_g = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t B_ACT   = get_compile_time_arg_val(1);
    constexpr uint32_t NH_LOC  = get_compile_time_arg_val(2);
    constexpr uint32_t NKV_LOC = get_compile_time_arg_val(3);
    constexpr uint32_t NT_M    = get_compile_time_arg_val(4);

    constexpr auto attn_a = TensorAccessorArgs<5>();
    constexpr auto qkvg_a = TensorAccessorArgs<attn_a.next_compile_time_args_offset()>();
    constexpr auto oin_a  = TensorAccessorArgs<qkvg_a.next_compile_time_args_offset()>();

    constexpr uint32_t G_HEAD  = NH_LOC / NKV_LOC;
    constexpr uint32_t QT      = G_HEAD / 2u;
    constexpr uint32_t G_OFF_T = (NH_LOC + 2u * NKV_LOC) * 4u;
    constexpr uint32_t QKVG_T  = (2u * NH_LOC + 2u * NKV_LOC) * 4u;
    constexpr uint32_t Q_T     = NH_LOC * 4u;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t kh  = cid / G_HEAD;
    const uint32_t gh  = cid % G_HEAD;
    const uint32_t qt  = gh >> 1;
    const uint32_t src_byte_off = (gh & 1u) * 1024u;

    if constexpr (ROLE == 0) {
        const auto attn = TensorAccessor(attn_a, get_common_arg_val<uint32_t>(0), 2048u);
        const auto qkvg = TensorAccessor(qkvg_a, get_common_arg_val<uint32_t>(1), 2048u);
        CircularBuffer ca(cb_a), cg(cb_g);

        for (uint32_t tm = 0; tm < NT_M; tm++) {
            ca.reserve_back(4);
            cg.reserve_back(4);
            const uint32_t pa = ca.get_write_ptr();
            const uint32_t pg = cg.get_write_ptr();
            const uint32_t g_base = tm * QKVG_T + G_OFF_T + cid * 4u;
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(qkvg.get_noc_addr(g_base + c), pg + c * 2048u, 2048u);
            }
            for (uint32_t s = 0; s < 2u; s++) {
                const uint32_t b = tm * 2u + s;
                if (b >= B_ACT) continue;
                const uint32_t bh = b * NKV_LOC + kh;
                const uint32_t t0 = (bh * QT + qt) * 4u;
                const uint32_t dst_byte_off = s * 1024u;
                for (uint32_t c = 0; c < 4u; c++) {
                    noc_async_read(attn.get_noc_addr(t0 + c, src_byte_off), pa + c * 2048u + dst_byte_off, 1024u);
                }
            }
            noc_async_read_barrier();
            ca.push_back(4);
            cg.push_back(4);
        }
    } else {
        const auto oin = TensorAccessor(oin_a, get_common_arg_val<uint32_t>(2), 2048u);
        CircularBuffer co(cb_out);
        for (uint32_t tm = 0; tm < NT_M; tm++) {
            co.wait_front(4);
            const uint32_t p = co.get_read_ptr();
            const uint32_t base = tm * Q_T + cid * 4u;
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_write(p + c * 2048u, oin.get_noc_addr(base + c), 2048u);
            }
            noc_async_write_barrier();
            co.pop_front(4);
        }
    }
}
