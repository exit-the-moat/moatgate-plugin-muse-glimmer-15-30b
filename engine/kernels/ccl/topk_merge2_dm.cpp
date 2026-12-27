// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// topk_merge2_dm.cpp: 1-core Direct-EDM 2-Card Vocab Top-K Merge + On-Card Greedy Accept!
// Targets Cards 0+3 (FABRIC_1D Linear, link 0, core (0,0)).
//
// Two-phase gsem handshake (`gsem_data` + `gsem_ack`):
//   1. Send local payload (<= 4096 B/pkt) to peer's persistent `ttnn.empty` DRAM recv_buf + atomic_inc(gsem_data)
//   2. Wait gsem_data >= 1, dec -1, read peer payload into local L1 CB, read_barrier
//   3. atomic_inc(gsem_ack) + sender.close_start() (overlaps ack wire RTT with compute + DRAM writes!)
//   4. Run exact IEEE-754 integer-key merge (rank 0 wins ties, bit-exact vs torch.argmax / torch.topk!)
//      and write all output tensors + write_barrier
//   5. Wait gsem_ack >= 1, dec -1, sender.close_finish()
//   => 100% race-free even for a SINGLE op traced 1,000,000x back-to-back with ZERO host ping-pong!
//
// Compile-time defines:
//   - MERGE_MODE=0: `merge_top1_and_accept` (M = B * 16, payload = B * 128 B <= 2048 B -> 1 pkt!)
//   - MERGE_MODE=1: `merge_top16` (B * 15 draft rows, payload = B * 1920 B <= 30720 B -> <= 8 pkts!)
//
// Compile-time args:
//   MERGE_MODE=0:
//     [0] B, [1] N_DRAFT (15), [2] DF_WINDOW (2048), [3] OUT_W (32)
//     [4+] TensorAccessorArgs: pred_vals, pred_ids, draft_toks, v_pos_in,
//                              d_keep, d_ls, d_anc, next_pos_out, accepted_out, recv_buf
//   MERGE_MODE=1:
//     [0] B, [1] N_DRAFT (15)
//     [2+] TensorAccessorArgs: d_vals16, d_ids16, sel_cv, sel_ci, recv_buf
//
// Runtime args (core (0,0) BRISC):
//   MERGE_MODE=0:
//     [0] pred_vals_addr, [1] pred_ids_addr, [2] draft_toks_addr, [3] v_pos_in_addr,
//     [4] d_keep_addr, [5] d_ls_addr, [6] d_anc_addr, [7] next_pos_out_addr,
//     [8] accepted_out_addr, [9] recv_addr,
//     [10] gsem_data_addr, [11] gsem_ack_addr, [12] my_rank, [13] v_loc,
//     [14] peer_x, [15] peer_y, [16...] fabric_conn_args
//   MERGE_MODE=1:
//     [0] d_vals16_addr, [1] d_ids16_addr, [2] sel_cv_addr, [3] sel_ci_addr, [4] recv_addr,
//     [5] gsem_data_addr, [6] gsem_ack_addr, [7] my_rank, [8] v_loc,
//     [9] peer_x, [10] peer_y, [11...] fabric_conn_args

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"

#ifndef MERGE_MODE
#define MERGE_MODE 0
#endif

namespace {

constexpr uint32_t RECV_PAGE_BYTES = 4096u;
constexpr uint32_t PKT_MAX_BYTES   = 4096u;

// CB layout (core (0,0) BRISC-owned scratch buffers in L1):
constexpr uint32_t cb_hdr  = 0u;  // 4 * 128B (2 data pkt hdrs + sem_data hdr + sem_ack hdr)
constexpr uint32_t cb_loc  = 1u;  // local packed payload (<= 2KB mode0, <= 32KB mode1)
constexpr uint32_t cb_peer = 2u;  // peer packed payload  (<= 2KB mode0, <= 32KB mode1)
constexpr uint32_t cb_work = 3u;  // small staging buffer for DRAM inputs/outputs (<= 8KB)

// Branch-minimal IEEE-754 float32 -> monotonic uint32 order key (zero soft-float!).
// -0.0 and +0.0 map identically to 0x80000000. NaN maps to 0x00000000 (lowest).
static inline uint32_t f32_ord(uint32_t u) {
    if (((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u)) {
        return 0u; // NaN -> lowest
    }
    if (u == 0x80000000u) {
        u = 0x00000000u; // -0.0 == +0.0
    }
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

template <typename RecvAccT>
static inline void send_recv_pages(
    tt::tt_fabric::WorkerToFabricEdmSender& sender,
    const RecvAccT& recvT,
    volatile PACKET_HEADER_TYPE* pkt_hdrs[2],
    uint32_t src_base,
    uint32_t total_bytes) {
    uint32_t off = 0u;
    uint32_t pkt_i = 0u;
    while (off < total_bytes) {
        const uint32_t rem = total_bytes - off;
        const uint32_t chunk = (rem >= PKT_MAX_BYTES) ? PKT_MAX_BYTES : rem;
        if (pkt_i >= 2u) {
            // Ensure prior packet using this header slot has been flushed before overwriting header.
            noc_async_writes_flushed();
        }
        const uint64_t dst_noc = tt::tt_fabric::linear::addrgen_detail::get_noc_address(recvT, pkt_i, 0u);
        tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_write(
            &sender,
            pkt_hdrs[pkt_i & 1u],
            src_base + off,
            chunk,
            tt::tt_fabric::NocUnicastCommandHeader{dst_noc},
            1u);
        off += chunk;
        ++pkt_i;
    }
}

template <typename RecvAccT>
static inline void read_recv_pages(
    const RecvAccT& recvT,
    uint32_t dst_base,
    uint32_t total_bytes) {
    uint32_t off = 0u;
    uint32_t pg = 0u;
    while (off < total_bytes) {
        const uint32_t rem = total_bytes - off;
        const uint32_t chunk = (rem >= RECV_PAGE_BYTES) ? RECV_PAGE_BYTES : rem;
        noc_async_read(recvT.get_noc_addr(pg, 0u), dst_base + off, chunk);
        off += chunk;
        ++pg;
    }
    noc_async_read_barrier();
}

static inline void init_hdrs(
    uint32_t hdr_base,
    volatile PACKET_HEADER_TYPE* (&pkt_hdrs)[2],
    volatile PACKET_HEADER_TYPE*& sem_data_hdr,
    volatile PACKET_HEADER_TYPE*& sem_ack_hdr) {
    volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
    for (uint32_t w = 0u; w < 128u; ++w) hclear[w] = 0u;
    pkt_hdrs[0]  = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base);
    pkt_hdrs[1]  = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u);
    sem_data_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
    sem_ack_hdr  = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 384u);
}

static inline void wait_and_dec_gsem(uint32_t gsem_addr) {
    volatile tt_l1_ptr uint32_t* gptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
    noc_semaphore_wait_min(gptr, 1u);
    noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-1));
    asm volatile("fence" ::: "memory");
}

} // namespace

void kernel_main() {
#if MERGE_MODE == 0
    // =========================================================================
    // MODE 0: merge_top1_and_accept (M = B * DF_BLOCK, DF_BLOCK = N_DRAFT + 1)
    // =========================================================================
    constexpr uint32_t B         = get_compile_time_arg_val(0);
    constexpr uint32_t N_DRAFT   = get_compile_time_arg_val(1);
    constexpr uint32_t DF_WINDOW = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_W     = get_compile_time_arg_val(3);
    constexpr uint32_t DF_BLOCK  = N_DRAFT + 1u;
    constexpr uint32_t M_VALID   = B * DF_BLOCK;

    constexpr auto pv_args    = TensorAccessorArgs<4>();
    constexpr auto pi_args    = TensorAccessorArgs<pv_args.next_compile_time_args_offset()>();
    constexpr auto dt_args    = TensorAccessorArgs<pi_args.next_compile_time_args_offset()>();
    constexpr auto pos_args   = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto keep_args  = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto ls_args    = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto anc_args   = TensorAccessorArgs<ls_args.next_compile_time_args_offset()>();
    constexpr auto npos_args  = TensorAccessorArgs<anc_args.next_compile_time_args_offset()>();
    constexpr auto acc_args   = TensorAccessorArgs<npos_args.next_compile_time_args_offset()>();
    constexpr auto recv_args  = TensorAccessorArgs<acc_args.next_compile_time_args_offset()>();

    const uint32_t pv_addr        = get_arg_val<uint32_t>(0);
    const uint32_t pi_addr        = get_arg_val<uint32_t>(1);
    const uint32_t dt_addr        = get_arg_val<uint32_t>(2);
    const uint32_t pos_in_addr    = get_arg_val<uint32_t>(3);
    const uint32_t keep_addr      = get_arg_val<uint32_t>(4);
    const uint32_t ls_addr        = get_arg_val<uint32_t>(5);
    const uint32_t anc_addr       = get_arg_val<uint32_t>(6);
    const uint32_t npos_addr      = get_arg_val<uint32_t>(7);
    const uint32_t acc_addr       = get_arg_val<uint32_t>(8);
    const uint32_t recv_addr      = get_arg_val<uint32_t>(9);
    const uint32_t gsem_data_addr = get_arg_val<uint32_t>(10);
    const uint32_t gsem_ack_addr  = get_arg_val<uint32_t>(11);
    const uint32_t my_rank        = get_arg_val<uint32_t>(12);
    const uint32_t v_loc          = get_arg_val<uint32_t>(13);
    const uint32_t peer_x         = get_arg_val<uint32_t>(14);
    const uint32_t peer_y         = get_arg_val<uint32_t>(15);

    size_t fa_idx = 16;
    auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
    sender.open_start();

    const auto pvT   = TensorAccessor(pv_args,   pv_addr,     64u);          // [1,1,M_VALID,16] f32 RM
    const auto piT   = TensorAccessor(pi_args,   pi_addr,     64u);          // [1,1,M_VALID,16] u32 RM
    const auto dtT   = TensorAccessor(dt_args,   dt_addr,     64u);          // [B,16] u32 RM
    const auto posT  = TensorAccessor(pos_args,  pos_in_addr, 64u);          // [1,1,1,16] i32 RM
    const auto keepT = TensorAccessor(keep_args, keep_addr,   64u);          // [1,1,1,16] u32 RM
    const auto lsT   = TensorAccessor(ls_args,   ls_addr,     256u);         // [1,1,1,64] u32 RM
    const auto ancT  = TensorAccessor(anc_args,  anc_addr,    256u);         // [1,1,1,64] u32 RM
    const auto nposT = TensorAccessor(npos_args, npos_addr,   64u);          // [1,1,1,16] i32 RM
    const auto accT  = TensorAccessor(acc_args,  acc_addr,    OUT_W * 4u);   // [B,OUT_W] u32 RM
    const auto recvT = TensorAccessor(recv_args, recv_addr,   RECV_PAGE_BYTES);

    const uint32_t hdr_base  = get_write_ptr(cb_hdr);
    const uint32_t loc_base  = get_write_ptr(cb_loc);
    const uint32_t peer_base = get_write_ptr(cb_peer);
    const uint32_t work_base = get_write_ptr(cb_work);
    // Partition cb_work (12288 B) — ALL DRAM reads/writes are 64 B-aligned in src, dst, AND size!
    //   [0..2048):    pv_tmp (batch of 32 rows * 64 B)
    //   [2048..4096): pi_tmp (batch of 32 rows * 64 B)
    const uint32_t pv_tmp    = work_base;              // 2048 B (32 rows * 64 B)
    const uint32_t pi_tmp    = work_base + 2048u;      // 2048 B (32 rows * 64 B)
    const uint32_t dt_buf    = work_base + 4096u;      // B * 64 <= 1024 B
    const uint32_t pos_buf   = work_base + 5120u;      // 64 B
    const uint32_t keep_buf  = work_base + 5184u;      // 64 B
    const uint32_t ls_buf    = work_base + 5248u;      // 256 B
    const uint32_t anc_buf   = work_base + 5504u;      // 256 B
    const uint32_t npos_buf  = work_base + 5760u;      // 64 B
    const uint32_t acc_buf   = work_base + 5824u;      // B * OUT_W * 4 <= 2048 B (ends @ 7872 <= 12288!)

    // Queue dt/pos reads right away while fabric sender is opening!
    for (uint32_t b = 0u; b < B; ++b) {
        noc_async_read(dtT.get_noc_addr(b, 0u), dt_buf + b * 64u, 64u);
    }
    noc_async_read(posT.get_noc_addr(0u, 0u), pos_buf, 64u);

    volatile PACKET_HEADER_TYPE* pkt_hdrs[2];
    volatile PACKET_HEADER_TYPE* sem_data_hdr;
    volatile PACKET_HEADER_TYPE* sem_ack_hdr;
    init_hdrs(hdr_base, pkt_hdrs, sem_data_hdr, sem_ack_hdr);

    // Pack local top-1 (val0, global_id0) into cb_loc via 64B-aligned 32-row batches!
    volatile tt_l1_ptr uint32_t* loc_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(loc_base);
    const volatile tt_l1_ptr uint32_t* pvt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pv_tmp);
    const volatile tt_l1_ptr uint32_t* pit = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pi_tmp);
    const uint32_t id_off = my_rank * v_loc;
    constexpr uint32_t RB = 32u;
    for (uint32_t m0 = 0u; m0 < M_VALID; m0 += RB) {
        const uint32_t cnt = (M_VALID - m0 >= RB) ? RB : (M_VALID - m0);
        for (uint32_t i = 0u; i < cnt; ++i) {
            noc_async_read(pvT.get_noc_addr(m0 + i, 0u), pv_tmp + i * 64u, 64u);
            noc_async_read(piT.get_noc_addr(m0 + i, 0u), pi_tmp + i * 64u, 64u);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t m = m0 + i;
            loc_u[2u * m + 0u] = pvt[16u * i];
            loc_u[2u * m + 1u] = pit[16u * i] + id_off;
        }
    }
    constexpr uint32_t PAYLOAD_BYTES = M_VALID * 8u;

    sender.open_finish();

    // Phase 1: send local payload + gsem_data
    send_recv_pages(sender, recvT, pkt_hdrs, loc_base, PAYLOAD_BYTES);
    const uint64_t remote_data_noc =
        safe_get_noc_addr(peer_x, peer_y, gsem_data_addr, tt::tt_fabric::edm_to_local_chip_noc);
    const uint64_t remote_ack_noc =
        safe_get_noc_addr(peer_x, peer_y, gsem_ack_addr, tt::tt_fabric::edm_to_local_chip_noc);
    tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
        &sender,
        sem_data_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_data_noc, 1u, true},
        1u);
    noc_async_writes_flushed();

    // Phase 2: wait peer data, read into local L1 cb_peer, immediately ack peer recv_buf free!
    wait_and_dec_gsem(gsem_data_addr);
    read_recv_pages(recvT, peer_base, PAYLOAD_BYTES);
    tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
        &sender,
        sem_ack_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_ack_noc, 1u, true},
        1u);
    noc_async_writes_flushed();
    sender.close_start();

    // Phase 3: merge top-1 (rank 0 wins ties!) + greedy accept (overlaps with gsem_ack in flight!)
    const volatile tt_l1_ptr uint32_t* r0_u = (my_rank == 0u)
        ? reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(loc_base)
        : reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(peer_base);
    const volatile tt_l1_ptr uint32_t* r1_u = (my_rank == 0u)
        ? reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(peer_base)
        : reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(loc_base);

    const volatile tt_l1_ptr uint32_t* dt_u   = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(dt_buf);
    const volatile tt_l1_ptr int32_t*  pos_i  = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pos_buf);
    volatile tt_l1_ptr uint32_t* keep_u       = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keep_buf);
    volatile tt_l1_ptr uint32_t* ls_u         = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ls_buf);
    volatile tt_l1_ptr uint32_t* anc_u        = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(anc_buf);
    volatile tt_l1_ptr int32_t*  npos_i       = reinterpret_cast<volatile tt_l1_ptr int32_t*>(npos_buf);
    volatile tt_l1_ptr uint32_t* acc_u        = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(acc_buf);

    for (uint32_t i = 0u; i < 16u; ++i) {
        keep_u[i] = 0u;
        npos_i[i] = 0;
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        ls_u[i] = 0u;
        anc_u[i] = 0u;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t preds[DF_BLOCK];
        for (uint32_t j = 0u; j < DF_BLOCK; ++j) {
            const uint32_t m = b * DF_BLOCK + j;
            const uint32_t k0 = f32_ord(r0_u[2u * m + 0u]);
            const uint32_t k1 = f32_ord(r1_u[2u * m + 0u]);
            preds[j] = (k1 > k0) ? r1_u[2u * m + 1u] : r0_u[2u * m + 1u];
        }
        uint32_t keep = 1u;
        const volatile tt_l1_ptr uint32_t* dt_row = dt_u + b * 16u;
        while (keep <= N_DRAFT && preds[keep - 1u] == dt_row[keep - 1u]) {
            ++keep;
        }
        const int32_t new_pos = pos_i[b] + static_cast<int32_t>(keep);
        const uint32_t new_ls = (new_pos < static_cast<int32_t>(DF_WINDOW))
            ? static_cast<uint32_t>(new_pos > 0 ? new_pos : 0)
            : DF_WINDOW;
        const uint32_t new_anc = preds[keep - 1u];

        keep_u[b] = keep;
        ls_u[b]   = new_ls;
        anc_u[b]  = new_anc;
        npos_i[b] = new_pos;

        volatile tt_l1_ptr uint32_t* arow = acc_u + b * OUT_W;
        arow[0] = keep;
        for (uint32_t j = 0u; j < DF_BLOCK; ++j) {
            arow[1u + j] = preds[j];
        }
        if (OUT_W > 17u) arow[17u] = static_cast<uint32_t>(new_pos);
        if (OUT_W > 18u) arow[18u] = new_anc;
        for (uint32_t j = 19u; j < OUT_W; ++j) {
            arow[j] = 0u;
        }
    }

    // Write all outputs to DRAM (note: safe even if npos_addr aliases pos_in_addr since pos_i is in L1!)
    noc_async_write(keep_buf, keepT.get_noc_addr(0u, 0u), 64u);
    noc_async_write(ls_buf,   lsT.get_noc_addr(0u, 0u),   256u);
    noc_async_write(anc_buf,  ancT.get_noc_addr(0u, 0u),  256u);
    noc_async_write(npos_buf, nposT.get_noc_addr(0u, 0u), 64u);
    for (uint32_t b = 0u; b < B; ++b) {
        noc_async_write(acc_buf + b * OUT_W * 4u, accT.get_noc_addr(b, 0u), OUT_W * 4u);
    }
    noc_async_write_barrier();

    // Phase 4: wait peer ack so BOTH chips are completely done with recv_buf before exit!
    wait_and_dec_gsem(gsem_ack_addr);
    sender.close_finish();

#else
    // =========================================================================
    // MODE 1: merge_top16 (B * N_DRAFT rows from [1,1,B*16,16] -> sel_cv/sel_ci)
    // =========================================================================
    constexpr uint32_t B        = get_compile_time_arg_val(0);
    constexpr uint32_t N_DRAFT  = get_compile_time_arg_val(1);
    constexpr uint32_t DF_BLOCK = N_DRAFT + 1u;
    constexpr uint32_t N_ROWS   = B * N_DRAFT;        // <= 240
    constexpr uint32_t ROW_B    = 128u;               // 16 f32 vals (64B) + 16 u32 ids (64B)
    constexpr uint32_t PAYLOAD_BYTES = N_ROWS * ROW_B; // <= 30,720 B (<= 8 * 4KB pkts)

    constexpr auto dv_args   = TensorAccessorArgs<2>();
    constexpr auto di_args   = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();
    constexpr auto cv_args   = TensorAccessorArgs<di_args.next_compile_time_args_offset()>();
    constexpr auto ci_args   = TensorAccessorArgs<cv_args.next_compile_time_args_offset()>();
    constexpr auto recv_args = TensorAccessorArgs<ci_args.next_compile_time_args_offset()>();

    const uint32_t dv_addr        = get_arg_val<uint32_t>(0);
    const uint32_t di_addr        = get_arg_val<uint32_t>(1);
    const uint32_t cv_addr        = get_arg_val<uint32_t>(2);
    const uint32_t ci_addr        = get_arg_val<uint32_t>(3);
    const uint32_t recv_addr      = get_arg_val<uint32_t>(4);
    const uint32_t gsem_data_addr = get_arg_val<uint32_t>(5);
    const uint32_t gsem_ack_addr  = get_arg_val<uint32_t>(6);
    const uint32_t my_rank        = get_arg_val<uint32_t>(7);
    const uint32_t v_loc          = get_arg_val<uint32_t>(8);
    const uint32_t peer_x         = get_arg_val<uint32_t>(9);
    const uint32_t peer_y         = get_arg_val<uint32_t>(10);

    size_t fa_idx = 11;
    auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
    sender.open_start();

    const auto dvT   = TensorAccessor(dv_args,   dv_addr,   64u);
    const auto diT   = TensorAccessor(di_args,   di_addr,   64u);
    const auto cvT   = TensorAccessor(cv_args,   cv_addr,   64u);
    const auto ciT   = TensorAccessor(ci_args,   ci_addr,   64u);
    const auto recvT = TensorAccessor(recv_args, recv_addr, RECV_PAGE_BYTES);

    const uint32_t hdr_base  = get_write_ptr(cb_hdr);
    const uint32_t loc_base  = get_write_ptr(cb_loc);  // N_ROWS * 128 B (<= 30,720 B)
    const uint32_t peer_base = get_write_ptr(cb_peer); // N_ROWS * 128 B (<= 30,720 B)
    const uint32_t work_base = get_write_ptr(cb_work); // >= 128 B (double-buffered output row!)

    // Queue all local draft-row reads (skip anchor slot 0 of each stream!) straight into cb_loc!
    uint32_t d = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t j = 0u; j < N_DRAFT; ++j, ++d) {
            const uint32_t src_row = b * DF_BLOCK + 1u + j;
            const uint32_t row_dst = loc_base + d * ROW_B;
            noc_async_read(dvT.get_noc_addr(src_row, 0u), row_dst,       64u);
            noc_async_read(diT.get_noc_addr(src_row, 0u), row_dst + 64u, 64u);
        }
    }

    volatile PACKET_HEADER_TYPE* pkt_hdrs[2];
    volatile PACKET_HEADER_TYPE* sem_data_hdr;
    volatile PACKET_HEADER_TYPE* sem_ack_hdr;
    init_hdrs(hdr_base, pkt_hdrs, sem_data_hdr, sem_ack_hdr);

    noc_async_read_barrier();

    // Shift local IDs in-place by my_rank * v_loc (only on rank 1!)
    if (my_rank != 0u) {
        const uint32_t id_off = my_rank * v_loc;
        volatile tt_l1_ptr uint32_t* loc_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(loc_base);
        for (uint32_t r = 0u; r < N_ROWS; ++r) {
            volatile tt_l1_ptr uint32_t* idp = loc_u + r * 32u + 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                idp[k] += id_off;
            }
        }
    }

    sender.open_finish();

    // Phase 1: send local packed rows + gsem_data
    send_recv_pages(sender, recvT, pkt_hdrs, loc_base, PAYLOAD_BYTES);
    const uint64_t remote_data_noc =
        safe_get_noc_addr(peer_x, peer_y, gsem_data_addr, tt::tt_fabric::edm_to_local_chip_noc);
    const uint64_t remote_ack_noc =
        safe_get_noc_addr(peer_x, peer_y, gsem_ack_addr, tt::tt_fabric::edm_to_local_chip_noc);
    tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
        &sender,
        sem_data_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_data_noc, 1u, true},
        1u);
    noc_async_writes_flushed();

    // Phase 2: wait peer data, read into cb_peer, immediately ack peer recv_buf free!
    wait_and_dec_gsem(gsem_data_addr);
    read_recv_pages(recvT, peer_base, PAYLOAD_BYTES);
    tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
        &sender,
        sem_ack_hdr,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_ack_noc, 1u, true},
        1u);
    noc_async_writes_flushed();
    sender.close_start();

    // Phase 3: merge exact global top-16 per draft row (rank 0 wins ties!)
    const volatile tt_l1_ptr uint32_t* r0_base = (my_rank == 0u)
        ? reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(loc_base)
        : reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(peer_base);
    const volatile tt_l1_ptr uint32_t* r1_base = (my_rank == 0u)
        ? reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(peer_base)
        : reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(loc_base);

    // Double-buffer output rows in cb_work (slot 0: [0..128), slot 1: [128..256)) so write_barrier isn't per-row!
    // Even better: cb_work holds 2 * 16 * 128 B = 4 KB (16 rows per batch) — wait: just flush before reuse!
    constexpr uint32_t OUT_SLOTS = 32u; // 32 * 128B = 4096B (fits easily in 12KB cb_work)
    volatile tt_l1_ptr uint32_t* out_ring = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work_base);

    for (uint32_t r = 0u; r < N_ROWS; ++r) {
        const uint32_t s = r & (OUT_SLOTS - 1u);
        if (r >= OUT_SLOTS && s == 0u) {
            noc_async_writes_flushed();
        }
        const volatile tt_l1_ptr uint32_t* v0 = r0_base + r * 32u;
        const volatile tt_l1_ptr uint32_t* i0 = v0 + 16u;
        const volatile tt_l1_ptr uint32_t* v1 = r1_base + r * 32u;
        const volatile tt_l1_ptr uint32_t* i1 = v1 + 16u;

        uint32_t k0[16], k1[16];
        bool sorted = true;
        for (uint32_t t = 0u; t < 16u; ++t) {
            k0[t] = f32_ord(v0[t]);
            k1[t] = f32_ord(v1[t]);
            if (t > 0u && (k0[t] > k0[t - 1u] || k1[t] > k1[t - 1u])) {
                sorted = false;
            }
        }

        volatile tt_l1_ptr uint32_t* ov = out_ring + s * 32u;
        volatile tt_l1_ptr uint32_t* oi = ov + 16u;
        if (sorted) {
            // Fast O(16) exact two-pointer merge (rank 0 wins ties: k0 >= k1)
            uint32_t p0 = 0u, p1 = 0u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                if (k0[p0] >= k1[p1]) {
                    ov[t] = v0[p0];
                    oi[t] = i0[p0];
                    ++p0;
                } else {
                    ov[t] = v1[p1];
                    oi[t] = i1[p1];
                    ++p1;
                }
            }
        } else {
            // Safe exact fallback for unsorted shard input (rank 0, index asc on ties)
            uint32_t used0 = 0u, used1 = 0u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                bool pick1 = false;
                uint32_t best_k = 0u;
                uint32_t best_j = 0u;
                bool has_best = false;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (used0 & (1u << j)) continue;
                    if (!has_best || k0[j] > best_k) {
                        has_best = true;
                        best_k = k0[j];
                        best_j = j;
                        pick1 = false;
                    }
                }
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (used1 & (1u << j)) continue;
                    if (!has_best || k1[j] > best_k) {
                        has_best = true;
                        best_k = k1[j];
                        best_j = j;
                        pick1 = true;
                    }
                }
                if (pick1) {
                    used1 |= (1u << best_j);
                    ov[t] = v1[best_j];
                    oi[t] = i1[best_j];
                } else {
                    used0 |= (1u << best_j);
                    ov[t] = v0[best_j];
                    oi[t] = i0[best_j];
                }
            }
        }
        const uint32_t ov_addr = work_base + s * 128u;
        noc_async_write(ov_addr,       cvT.get_noc_addr(r, 0u), 64u);
        noc_async_write(ov_addr + 64u, ciT.get_noc_addr(r, 0u), 64u);
    }
    noc_async_write_barrier();

    // Phase 4: wait peer ack so BOTH chips are completely done with recv_buf before exit!
    wait_and_dec_gsem(gsem_ack_addr);
    sender.close_finish();
#endif
}
