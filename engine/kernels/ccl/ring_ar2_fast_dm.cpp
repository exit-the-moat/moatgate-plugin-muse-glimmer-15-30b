// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// ring_ar2_fast_dm.cpp: Ultra-fast 1-program 2-card 2-link Direct-EDM + 22-core Fused AllReduce!
// Architecture:
//   - EDM cores (0,0), (1,0): stream [0..NT/2) and [NT/2..NT) over direct-EDM links 0,1 into
//     persistent ping-pong recv_buf[slot] (DRAM or L1). ZERO local copy!
//     As soon as link i's gsem arrives (overlapping sender.close_start()!), EDM core i fires
//     1 single noc_semaphore_set_multicast to its 11 dedicated reduce cores on row y=(i+1)!
//   - Reduce cores (0,1)..(10,1) [half 0] and (0,2)..(10,2) [half 1]:
//     22 cores (or 26!) execute SyncFull BATCH=8 FP32 add_tiles with zero mid-loop write barriers!
//   - Compile-time args:
//       [0] ROLE (0=NCRISC, 1=BRISC), [1] CHUNK_B (1024/2048), [2] K_PKT, [3] NT,
//       [4] ND (2 or 4), [5] SEM_RED (id=0)
//       Then TensorAccessorArgs: in, recv, out
//   - Common runtime args: [in_addr, recv_addr, out_addr, gsem_addr, my_rank]
//   - Per-core runtime args:
//       EDM cores (is_edm=1):
//         ROLE 0: [1, tx_t0, tx_nt]
//         ROLE 1: [1, tx_t0, tx_nt, peer_x, peer_y, rx0, ry0, rx1, ry1, n_red_row, <fabric_conn_args>]
//       RED cores (is_edm=0):
//         ROLE 0: [0, loc_t0, loc_nt]
//         ROLE 1: [0, loc_t0, loc_nt]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#if defined(COMPILE_FOR_BRISC)
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

namespace {
constexpr uint32_t TILE_BYTES = 2048u;
constexpr uint32_t cb_tx   = 0u;  // 4 * PKT_BYTES (EDM only)
constexpr uint32_t cb_hdr  = 1u;  // 4 * 128B u32 (EDM only)
constexpr uint32_t cb_a    = 2u;  // 16 * 2048B bf16 (RED only, double-buffered BATCH=8)
constexpr uint32_t cb_b    = 3u;  // 16 * 2048B bf16
constexpr uint32_t cb_c    = 4u;  // 16 * 2048B bf16 (ND=4)
constexpr uint32_t cb_d    = 5u;  // 16 * 2048B bf16 (ND=4)
constexpr uint32_t cb_rdy  = 6u;  // 1 * 64B u32 (RED BRISC -> NCRISC)
constexpr uint32_t cb_out  = 16u; // 16 * 2048B bf16 (RED TRISC -> BRISC)
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK_B = get_compile_time_arg_val(1);
    constexpr uint32_t K_PKT   = get_compile_time_arg_val(2);
    constexpr uint32_t NT      = get_compile_time_arg_val(3);
    constexpr uint32_t ND      = get_compile_time_arg_val(4);
    constexpr uint32_t SEM_RED = get_compile_time_arg_val(5);
    (void)ROLE;

    constexpr auto in_args   = TensorAccessorArgs<6>();
    constexpr auto recv_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<recv_args.next_compile_time_args_offset()>();

    const uint32_t in_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t recv_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t gsem_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t my_rank   = get_common_arg_val<uint32_t>(4);

    const uint32_t is_edm = get_arg_val<uint32_t>(0);
    const uint32_t t0     = get_arg_val<uint32_t>(1);
    const uint32_t nt_cnt = get_arg_val<uint32_t>(2);

#if defined(COMPILE_FOR_NCRISC)
    const auto inT   = TensorAccessor(in_args, in_addr, TILE_BYTES);
    const auto recvT = TensorAccessor(recv_args, recv_addr, TILE_BYTES);
    (void)out_args;

    if (is_edm) {
        if (nt_cnt == 0u) return;
        uint32_t off = 0u;
        // Kick off first 2 packets individually for immediate wire start
        for (uint32_t w = 0u; w < 2u && off < nt_cnt; ++w, off += K_PKT) {
            cb_reserve_back(cb_tx, 1u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(t0 + off + k), dst + k * CHUNK_B, CHUNK_B);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 1u);
        }
        // Double-packet read batches
        while (off + 2u * K_PKT <= nt_cnt) {
            cb_reserve_back(cb_tx, 2u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t pdst = dst + p * K_PKT * CHUNK_B;
                for (uint32_t k = 0u; k < K_PKT; ++k) {
                    noc_async_read(inT.get_noc_addr(t0 + off + p * K_PKT + k), pdst + k * CHUNK_B, CHUNK_B);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 2u);
            off += 2u * K_PKT;
        }
        while (off < nt_cnt) {
            cb_reserve_back(cb_tx, 1u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(t0 + off + k), dst + k * CHUNK_B, CHUNK_B);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 1u);
            off += K_PKT;
        }
    } else {
        // RED core: wait for multicast wake from EDM core
        cb_wait_front(cb_rdy, 1u);
        cb_pop_front(cb_rdy, 1u);

        constexpr uint32_t BATCH = 8u;
        const uint32_t peer_cb[3] = {cb_b, cb_c, cb_d};
        for (uint32_t off = 0u; off < nt_cnt; off += BATCH) {
            const uint32_t n = (nt_cnt - off >= BATCH) ? BATCH : (nt_cnt - off);
            cb_reserve_back(cb_a, n);
            uint32_t a_ptr = get_write_ptr(cb_a);
            for (uint32_t j = 0u; j < n; ++j) {
                noc_async_read(inT.get_noc_addr(t0 + off + j), a_ptr + j * TILE_BYTES, CHUNK_B);
            }
            uint32_t p_idx = 0u;
            for (uint32_t rr = 0u; rr < ND; ++rr) {
                if (rr == my_rank) continue;
                const uint32_t pcb = peer_cb[p_idx++];
                cb_reserve_back(pcb, n);
                uint32_t p_ptr = get_write_ptr(pcb);
                const uint32_t rbase = rr * NT + t0 + off;
                for (uint32_t j = 0u; j < n; ++j) {
                    noc_async_read(recvT.get_noc_addr(rbase + j), p_ptr + j * TILE_BYTES, CHUNK_B);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_a, n);
            for (uint32_t k = 0u; k < (ND - 1u); ++k) {
                cb_push_back(peer_cb[k], n);
            }
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t sem_red_addr = get_semaphore(SEM_RED);

    if (is_edm) {
        const auto recvT = TensorAccessor(recv_args, recv_addr, TILE_BYTES);
        const uint32_t peer_x    = get_arg_val<uint32_t>(3);
        const uint32_t peer_y    = get_arg_val<uint32_t>(4);
        const uint32_t rx0       = get_arg_val<uint32_t>(5);
        const uint32_t ry0       = get_arg_val<uint32_t>(6);
        const uint32_t rx1       = get_arg_val<uint32_t>(7);
        const uint32_t ry1       = get_arg_val<uint32_t>(8);
        const uint32_t n_red_row = get_arg_val<uint32_t>(9);

        const uint32_t mx0 = (noc_index == 0) ? rx0 : rx1;
        const uint32_t my0 = (noc_index == 0) ? ry0 : ry1;
        const uint32_t mx1 = (noc_index == 0) ? rx1 : rx0;
        const uint32_t my1 = (noc_index == 0) ? ry1 : ry0;

        size_t fa_idx = 10;
        auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
        sender.open_start();

        cb_reserve_back(cb_hdr, 4u);
        const uint32_t hdr_base = get_write_ptr(cb_hdr);
        volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
        for (uint32_t w = 0u; w < 128u; ++w) hclear[w] = 0u;
        volatile PACKET_HEADER_TYPE* pkt_hdrs[2] = {
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base),
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u),
        };
        auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
        const uint32_t val_addr = hdr_base + 384u;
        volatile tt_l1_ptr uint32_t* val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_addr);
        *val_ptr = 1u;
        cb_push_back(cb_hdr, 4u);

        constexpr uint32_t PKT_BYTES = K_PKT * CHUNK_B;
        constexpr uint8_t NUM_CHUNKS = static_cast<uint8_t>(K_PKT);
        uint16_t chunk_szs[3] = {
            static_cast<uint16_t>(CHUNK_B),
            static_cast<uint16_t>(CHUNK_B),
            static_cast<uint16_t>(CHUNK_B),
        };
        const uint32_t out_slice = my_rank * NT;

        sender.open_finish();

        uint32_t pkt_i = 0u;
        bool has_prev = false;
        const uint32_t cb0_base = get_read_ptr(cb_tx);
        for (uint32_t off = 0u; off < nt_cnt; off += K_PKT, ++pkt_i) {
            volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
            uint64_t dst_noc[4] = {0, 0, 0, 0};
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                dst_noc[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                    recvT, out_slice + t0 + off + k, 0);
            }
            if (!has_prev) {
                cb_wait_front(cb_tx, 1u);
            } else {
                cb_wait_front(cb_tx, 2u);
                noc_async_writes_flushed();
                cb_pop_front(cb_tx, 1u);
            }
            const uint32_t src = cb0_base + (pkt_i & 3u) * PKT_BYTES;
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_scatter_write(
                &sender,
                pkt_hdr,
                src,
                PKT_BYTES,
                tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                1u);
            has_prev = true;
        }
        if (has_prev) {
            noc_async_writes_flushed();
            cb_pop_front(cb_tx, 1u);
        }

        const uint64_t remote_sem_noc =
            safe_get_noc_addr(peer_x, peer_y, gsem_addr, tt::tt_fabric::edm_to_local_chip_noc);
        tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
            &sender,
            sem_hdr,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
            1u);
        noc_async_writes_flushed();

        sender.close_start();
        volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
        noc_semaphore_wait_min(gsem_ptr, 1u);
        noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-1));
        asm volatile("fence" ::: "memory");
        // Wake ALL 11 RED cores on this link's row in ONE multicast packet!
        noc_semaphore_set_multicast(
            val_addr, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_red_addr), n_red_row);
        noc_async_atomic_barrier();
        noc_async_write_barrier();
        sender.close_finish();
    } else {
        // RED core: wait for EDM multicast wake -> notify NCRISC -> write reduced tiles to out!
        volatile tt_l1_ptr uint32_t* sptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);
        noc_semaphore_wait(sptr, 1u);
        noc_semaphore_set(sptr, 0u);
        cb_reserve_back(cb_rdy, 1u);
        cb_push_back(cb_rdy, 1u);

        const auto outT = TensorAccessor(out_args, out_addr, TILE_BYTES);
        constexpr uint32_t BATCH = 8u;
        for (uint32_t off = 0u; off < nt_cnt; off += BATCH) {
            const uint32_t n = (nt_cnt - off >= BATCH) ? BATCH : (nt_cnt - off);
            cb_wait_front(cb_out, n);
            const uint32_t o_ptr = get_read_ptr(cb_out);
            for (uint32_t j = 0u; j < n; ++j) {
                noc_async_write(o_ptr + j * TILE_BYTES, outT.get_noc_addr(t0 + off + j), CHUNK_B);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
        noc_async_write_barrier();
    }
#endif
}
