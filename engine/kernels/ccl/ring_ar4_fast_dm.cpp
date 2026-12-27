// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// ring_ar4_fast_dm.cpp: 1-program 4-card closed-ring (0-3-1-2-0) Direct-EDM + 44-core SyncFull Fused AllReduce!
// Ready for live 4-card verification as soon as Card 0 unlocks.
//
// Symmetric 0.75x link load (every link in every direction carries 0.75 * NT tiles, ZERO 3-hop!):
//   - c0 (0,0) fwd link0: tx [0..NT/2)   range=2 -> r+1, r+2
//   - c1 (1,0) fwd link1: tx [NT/2..NT)  range=1 -> r+1
//   - c2 (2,0) bwd link0: tx [NT/2..NT)  range=2 -> r-1, r-2
//   - c3 (3,0) bwd link1: tx [0..NT/2)   range=1 -> r-1
//   - c0 waits for all 6 peer atomic incs on gsem[slot], then multicasts SEM_RED to ALL 44 reduce cores (rows y=1..4)!
//
// Compile-time args:
//   [0] ROLE (0=NCRISC, 1=BRISC), [1] CHUNK_B (1024/2048), [2] K_PKT, [3] NT, [4] SEM_RED (id=0)
//   Then TensorAccessorArgs: in, recv, out
// Common runtime args: [in_addr, recv_addr, out_addr, gsem_addr, my_rank]
// Per-core runtime args:
//   EDM (is_edm=1):
//     ROLE 0: [1, tx_t0, tx_nt]
//     ROLE 1: [1, tx_t0, tx_nt, tx_range, cid, c0_x, c0_y, rx0, ry0, rx1, ry1, n_red, <fabric_conn_args>]
//   RED (is_edm=0):
//     ROLE 0/1: [0, loc_t0, loc_nt]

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
constexpr uint32_t ND      = 4u;
constexpr uint32_t cb_tx   = 0u;
constexpr uint32_t cb_hdr  = 1u;
constexpr uint32_t cb_a    = 2u;
constexpr uint32_t cb_b    = 3u;
constexpr uint32_t cb_c    = 4u;
constexpr uint32_t cb_d    = 5u;
constexpr uint32_t cb_rdy  = 6u;
constexpr uint32_t cb_out  = 16u;
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK_B = get_compile_time_arg_val(1);
    constexpr uint32_t K_PKT   = get_compile_time_arg_val(2);
    constexpr uint32_t NT      = get_compile_time_arg_val(3);
    constexpr uint32_t SEM_RED = get_compile_time_arg_val(4);
    (void)ROLE;

    constexpr auto in_args   = TensorAccessorArgs<5>();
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
        for (uint32_t w = 0u; w < 2u && off < nt_cnt; ++w, off += K_PKT) {
            cb_reserve_back(cb_tx, 1u);
            const uint32_t dst = get_write_ptr(cb_tx);
            for (uint32_t k = 0u; k < K_PKT; ++k) {
                noc_async_read(inT.get_noc_addr(t0 + off + k), dst + k * CHUNK_B, CHUNK_B);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tx, 1u);
        }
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
        const uint32_t tx_range = get_arg_val<uint32_t>(3);
        const uint32_t cid      = get_arg_val<uint32_t>(4);
        const uint32_t c0_x     = get_arg_val<uint32_t>(5);
        const uint32_t c0_y     = get_arg_val<uint32_t>(6);
        const uint32_t rx0      = get_arg_val<uint32_t>(7);
        const uint32_t ry0      = get_arg_val<uint32_t>(8);
        const uint32_t rx1      = get_arg_val<uint32_t>(9);
        const uint32_t ry1      = get_arg_val<uint32_t>(10);
        const uint32_t n_red    = get_arg_val<uint32_t>(11);

        const uint32_t mx0 = (noc_index == 0) ? rx0 : rx1;
        const uint32_t my0 = (noc_index == 0) ? ry0 : ry1;
        const uint32_t mx1 = (noc_index == 0) ? rx1 : rx0;
        const uint32_t my1 = (noc_index == 0) ? ry1 : ry0;

        size_t fa_idx = 12;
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
            if (tx_range == 1u) {
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_scatter_write(
                    &sender, pkt_hdr, src, PKT_BYTES,
                    tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS), 1u);
            } else {
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_scatter_write(
                    &sender, pkt_hdr, src, PKT_BYTES,
                    tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                    1u, static_cast<uint8_t>(tx_range));
            }
            has_prev = true;
        }
        if (has_prev) {
            noc_async_writes_flushed();
            cb_pop_front(cb_tx, 1u);
        }

        const uint64_t remote_sem_noc =
            safe_get_noc_addr(c0_x, c0_y, gsem_addr, tt::tt_fabric::edm_to_local_chip_noc);
        if (tx_range == 1u) {
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                &sender, sem_hdr,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true}, 1u);
        } else {
            tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                &sender, sem_hdr,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u, true},
                1u, static_cast<uint8_t>(tx_range));
        }
        noc_async_writes_flushed();

        sender.close_start();
        if (cid == 0u) {
            // Wait for all 6 remote peer atomic incs: fwd0(2)+fwd1(1)+bwd0(2)+bwd1(1) = 6
            volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
            noc_semaphore_wait_min(gsem_ptr, 6u);
            noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-6));
            asm volatile("fence" ::: "memory");
            // 1 multicast packet wakes ALL 44 RED cores (rows y=1..4)!
            noc_semaphore_set_multicast(
                val_addr, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_red_addr), n_red);
            noc_async_atomic_barrier();
            noc_async_write_barrier();
        }
        sender.close_finish();
    } else {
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
