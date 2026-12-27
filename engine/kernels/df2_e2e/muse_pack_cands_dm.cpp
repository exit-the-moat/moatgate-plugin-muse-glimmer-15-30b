// SPDX-License-Identifier: Apache-2.0
// muse_pack_cands_dm.cpp: 1-core trace-safe compactor stripping anchor row (b*16+0)
// from BsLmhTopK output [1, 1, M_pad, 16] (vals fp32 + ids u32) -> [B*15, 16] contiguous RM.
// Also writes anchor_ids [B] if desired? No, caller already has anchor_d for drafter.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_scr = 0;

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t B_ACT   = get_compile_time_arg_val(1);
    constexpr uint32_t N_DRAFT = get_compile_time_arg_val(2); // 15

    constexpr auto iv_a = TensorAccessorArgs<3>();
    constexpr auto ii_a = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();
    constexpr auto ov_a = TensorAccessorArgs<ii_a.next_compile_time_args_offset()>();
    constexpr auto oi_a = TensorAccessorArgs<ov_a.next_compile_time_args_offset()>();

    if constexpr (ROLE == 1) return;

    const auto ivT = TensorAccessor(iv_a, get_common_arg_val<uint32_t>(0), 64u);
    const auto iiT = TensorAccessor(ii_a, get_common_arg_val<uint32_t>(1), 64u);
    const auto ovT = TensorAccessor(ov_a, get_common_arg_val<uint32_t>(2), 64u);
    const auto oiT = TensorAccessor(oi_a, get_common_arg_val<uint32_t>(3), 64u);

    const uint32_t scr = CircularBuffer(cb_scr).get_write_ptr();
    const uint32_t vb  = scr;
    const uint32_t ib  = scr + 64u;

    for (uint32_t b = 0; b < B_ACT; b++) {
        const uint32_t src_base = b * (N_DRAFT + 1u) + 1u;
        const uint32_t dst_base = b * N_DRAFT;
        for (uint32_t e = 0; e < N_DRAFT; e++) {
            noc_async_read(ivT.get_noc_addr(src_base + e), vb, 64u);
            noc_async_read(iiT.get_noc_addr(src_base + e), ib, 64u);
            noc_async_read_barrier();
            noc_async_write(vb, ovT.get_noc_addr(dst_base + e), 64u);
            noc_async_write(ib, oiT.get_noc_addr(dst_base + e), 64u);
            noc_async_write_barrier();
        }
    }
}
