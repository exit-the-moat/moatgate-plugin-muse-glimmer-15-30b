// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// ring_ar_edm_dm.cpp: 1-program Direct-EDM Fused AllReduce (RingAR2 & RingAR4) DM kernel!
// ZERO separate ttnn.add kernel launch, ZERO local copy, 2 persistent ping-pong recv buffers + gsems!
//
// Supports:
//   - ND=2 (2 cores: links 0,1, tx_range=1, symmetric half-split!)
//   - ND=4 (4 cores: closed ring 0-3-1-2-0, symmetric 0.75x link load:
//           fwd0 range=2 [0..NT/2), fwd1 range=1 [NT/2..NT),
//           bwd0 range=2 [NT/2..NT), bwd1 range=1 [0..NT/2))
//   - CHUNK_B=1024 (Face 0+1 half-tile for M<=16!) or 2048 (full tile for M>16)
//   - Local FP32 reduction fused in the SAME program via TRISC (ring_ar_edm_compute.cpp)!
//
// Compile-time args:
//   [0] ROLE    (0 = NCRISC, 1 = BRISC)
//   [1] ND      (2 or 4)
//   [2] CHUNK_B (1024 or 2048)
//   [3] K_PKT   (tiles per fabric packet: 4 for CHUNK_B=1024 -> 4KB, 2 for CHUNK_B=2048 -> 4KB)
//   [4] NT      (tiles per rank tensor = ceil(M/32) * (W/32))
//   [5+] TensorAccessorArgs for: in, recv, out
//
// Common runtime args:
//   [0] in_addr, [1] recv_addr, [2] out_addr, [3] gsem_addr, [4] my_rank
//   [5] core0_noc_x, [6] core0_noc_y, [7] lsem_id (local L1 semaphore id for ND=4 fanout)
// Per-core runtime args:
//   [0] cid, [1] tx_t0, [2] tx_nt, [3] loc_t0, [4] loc_nt, [5] tx_range
//   ROLE==1 only: [6] expected_sem, [7] peer0_x, [8] peer0_y (remote gsem noc0 coords),
//                 [9..12] c1_x, c1_y, c2_x, c2_y (local peer noc coords for ND=4 cid==0 fanout; c3 at 13,14),
//                 [15...] fabric_conn_args (if tx_range > 0)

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
constexpr uint32_t cb_tx   = 0u;  // 4 * (K_PKT * CHUNK_B)
constexpr uint32_t cb_hdr  = 1u;  // 4 * 128B u32
constexpr uint32_t cb_rdy  = 2u;  // 1 * 64B u32 (BRISC -> NCRISC: remote peers arrived!)
constexpr uint32_t cb_a    = 3u;  // 8 * 2048B bf16 (rank 0)
constexpr uint32_t cb_b    = 4u;  // 8 * 2048B bf16 (rank 1)
constexpr uint32_t cb_c    = 5u;  // 8 * 2048B bf16 (rank 2, ND=4)
constexpr uint32_t cb_d    = 6u;  // 8 * 2048B bf16 (rank 3, ND=4)
constexpr uint32_t cb_out  = 16u; // 8 * 2048B bf16 (TRISC -> BRISC)
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t ND      = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK_B = get_compile_time_arg_val(2);
    constexpr uint32_t K_PKT   = get_compile_time_arg_val(3);
    constexpr uint32_t NT      = get_compile_time_arg_val(4);
    (void)ROLE;

    constexpr auto in_args   = TensorAccessorArgs<5>();
    constexpr auto recv_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<recv_args.next_compile_time_args_offset()>();

    const uint32_t in_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t recv_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t gsem_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t my_rank   = get_common_arg_val<uint32_t>(4);
    const uint32_t lsem_id   = get_common_arg_val<uint32_t>(5);

    const uint32_t cid      = get_arg_val<uint32_t>(0);
    const uint32_t tx_t0    = get_arg_val<uint32_t>(1);
    const uint32_t tx_nt    = get_arg_val<uint32_t>(2);
    const uint32_t loc_t0   = get_arg_val<uint32_t>(3);
    const uint32_t loc_nt   = get_arg_val<uint32_t>(4);
    const uint32_t tx_range = get_arg_val<uint32_t>(5);

#if defined(COMPILE_FOR_NCRISC)
    const auto inT   = TensorAccessor(in_args, in_addr, TILE_BYTES);
    const auto recvT = TensorAccessor(recv_args, recv_addr, TILE_BYTES);

    // 1. Stream local shard to BRISC for immediate direct-EDM fabric transmit!
    if (tx_range > 0u && tx_nt > 0u) {
        uint32_t off = 0u;
        // Push first 2 packets individually for immediate wire start
        for (uint32_t w = 0u; w < 2u && off < tx_nt; ++w, off += K_PKT) {
            cb_reserve_back(cb_tx, 1u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(tx_t0 + off + k), dst + k * CHUNK_B, CHUNK_B);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 1u);
        }
        // Then double-packet batches to halve barrier overhead
        while (off + 2u * K_PKT <= tx_nt) {
            cb_reserve_back(cb_tx, 2u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t pdst = dst + p * K_PKT * CHUNK_B;
                for (uint32_t k = 0u; k < K_PKT; ++k) {
                    noc_async_read(inT.get_noc_addr(tx_t0 + off + p * K_PKT + k), pdst + k * CHUNK_B, CHUNK_B);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 2u);
            off += 2u * K_PKT;
        }
        while (off < tx_nt) {
            cb_reserve_back(cb_tx, 1u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(tx_t0 + off + k), dst + k * CHUNK_B, CHUNK_B);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 1u);
            off += K_PKT;
        }
    }

    // 2. Wait for BRISC to signal that remote rank(s) have landed in recv_buf[slot]
    cb_wait_front(cb_rdy, 1u);
    cb_pop_front(cb_rdy, 1u);

    // 3. Stream local + remote peer tile batches into TRISC for exact FP32 sum!
    constexpr uint32_t BATCH = 4u;
    const uint32_t peer_cb[3] = {cb_b, cb_c, cb_d};
    for (uint32_t off = 0u; off < loc_nt; off += BATCH) {
        const uint32_t n = (loc_nt - off >= BATCH) ? BATCH : (loc_nt - off);
        cb_reserve_back(cb_a, n);
        uint32_t a_ptr = get_write_ptr(cb_a);
        for (uint32_t j = 0u; j < n; ++j) {
            noc_async_read(inT.get_noc_addr(loc_t0 + off + j), a_ptr + j * TILE_BYTES, CHUNK_B);
        }
        uint32_t p_idx = 0u;
        for (uint32_t rr = 0u; rr < ND; ++rr) {
            if (rr == my_rank) continue;
            const uint32_t pcb = peer_cb[p_idx++];
            cb_reserve_back(pcb, n);
            uint32_t p_ptr = get_write_ptr(pcb);
            const uint32_t rbase = rr * NT + loc_t0 + off;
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
#elif defined(COMPILE_FOR_BRISC)
    const auto recvT = TensorAccessor(recv_args, recv_addr, TILE_BYTES);
    const auto outT  = TensorAccessor(out_args, out_addr, TILE_BYTES);

    const uint32_t expected_sem = get_arg_val<uint32_t>(6);
    const uint32_t sem_noc0_x   = get_arg_val<uint32_t>(7);
    const uint32_t sem_noc0_y   = get_arg_val<uint32_t>(8);
    // For ND=4 cid==0 local fanout: coords of local cores 1, 2, 3
    const uint32_t c1_x = get_arg_val<uint32_t>(9);
    const uint32_t c1_y = get_arg_val<uint32_t>(10);
    const uint32_t c2_x = get_arg_val<uint32_t>(11);
    const uint32_t c2_y = get_arg_val<uint32_t>(12);
    const uint32_t c3_x = get_arg_val<uint32_t>(13);
    const uint32_t c3_y = get_arg_val<uint32_t>(14);

    if (tx_range > 0u && tx_nt > 0u) {
        size_t fa_idx = 15;
        auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
        sender.open_start();

        cb_reserve_back(cb_hdr, 3u);
        const uint32_t hdr_base = get_write_ptr(cb_hdr);
        volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
        for (uint32_t w = 0u; w < 96u; ++w) hclear[w] = 0u;
        volatile PACKET_HEADER_TYPE* pkt_hdrs[2] = {
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base),
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u),
        };
        auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
        cb_push_back(cb_hdr, 3u);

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
        for (uint32_t off = 0u; off < tx_nt; off += K_PKT, ++pkt_i) {
            volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
            uint64_t dst_noc[4] = {0, 0, 0, 0};
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                dst_noc[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                    recvT, out_slice + tx_t0 + off + k, 0);
            }
            if (!has_prev) {
                cb_wait_front(cb_tx, 1u);
            } else {
                cb_wait_front(cb_tx, 2u);
                noc_async_writes_flushed();
                cb_pop_front(cb_tx, 1u);
            }
            const uint32_t src = cb0_base + (pkt_i & 3u) * PKT_BYTES;
            if (tx_range == 1u) {
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_scatter_write(
                    &sender,
                    pkt_hdr,
                    src,
                    PKT_BYTES,
                    tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                    1u);
            } else {
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_scatter_write(
                    &sender,
                    pkt_hdr,
                    src,
                    PKT_BYTES,
                    tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                    1u,
                    static_cast<uint8_t>(tx_range));
            }
            has_prev = true;
        }
        if (has_prev) {
            noc_async_writes_flushed();
            cb_pop_front(cb_tx, 1u);
        }

        const uint64_t remote_sem_noc =
            safe_get_noc_addr(sem_noc0_x, sem_noc0_y, gsem_addr, tt::tt_fabric::edm_to_local_chip_noc);
        if (tx_range == 1u) {
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                &sender,
                sem_hdr,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
                1u);
        } else {
            tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                &sender,
                sem_hdr,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
                1u,
                static_cast<uint8_t>(tx_range));
        }
        noc_async_writes_flushed();

        sender.close_start();
        if constexpr (ND == 2u) {
            // Each core has its own global semaphore -> zero cross-core sync!
            if (expected_sem > 0u) {
                volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
                noc_semaphore_wait_min(gsem_ptr, expected_sem);
                noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
                noc_async_atomic_barrier();
            }
        } else {
            // ND=4: core 0 waits for all 6 peer atomic incs, then fans out local L1 semaphore to cores 1,2,3
            const uint32_t lsem_addr = get_semaphore(lsem_id);
            if (cid == 0u) {
                volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
                noc_semaphore_wait_min(gsem_ptr, expected_sem);
                noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
                noc_async_atomic_barrier();
                noc_semaphore_inc(get_noc_addr(c1_x, c1_y, lsem_addr), 1u);
                noc_semaphore_inc(get_noc_addr(c2_x, c2_y, lsem_addr), 1u);
                noc_semaphore_inc(get_noc_addr(c3_x, c3_y, lsem_addr), 1u);
                noc_async_atomic_barrier();
            } else {
                volatile tt_l1_ptr uint32_t* lptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lsem_addr);
                noc_semaphore_wait(lptr, 1u);
                noc_semaphore_set(lptr, 0u);
            }
        }
        sender.close_finish();
    } else {
        if (expected_sem > 0u) {
            volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
            noc_semaphore_wait_min(gsem_ptr, expected_sem);
            noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
            noc_async_atomic_barrier();
        }
    }

    // Wake NCRISC to begin fused local+peer reduction!
    cb_reserve_back(cb_rdy, 1u);
    cb_push_back(cb_rdy, 1u);

    // 4. Write reduced output tiles directly to out[loc]!
    constexpr uint32_t BATCH = 4u;
    for (uint32_t off = 0u; off < loc_nt; off += BATCH) {
        const uint32_t n = (loc_nt - off >= BATCH) ? BATCH : (loc_nt - off);
        cb_wait_front(cb_out, n);
        const uint32_t o_ptr = get_read_ptr(cb_out);
        for (uint32_t j = 0u; j < n; ++j) {
            noc_async_write(o_ptr + j * TILE_BYTES, outT.get_noc_addr(loc_t0 + off + j), CHUNK_B);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, n);
    }
#endif
}
