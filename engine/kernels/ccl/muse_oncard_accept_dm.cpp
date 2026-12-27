// SPDX-FileCopyrightText: © 2026 Exit the Moat / Tenstorrent Blackhole
// SPDX-License-Identifier: Apache-2.0
//
// muse_oncard_accept_dm.cpp: 1-core Zero-Fabric On-Card Greedy Accept & Next-Verify ID Packer!
// Works for BOTH ND=1 (single card) and ND=2 (Cards 0+3, runs identically on each rank in lockstep!).
//
// Compile-time defines:
//   - ACCEPT_OP=0: `accept_nd1` — reads pred_ids [1,1,B*16,16] u32, draft_toks [B,16] u32,
//                  v_pos_in [1,1,1,16] i32; writes d_keep [1,1,1,16] u32, d_ls [1,1,1,64] u32,
//                  d_anc [1,1,1,64] u32, next_pos_out [1,1,1,16] i32 (may alias v_pos_in!),
//                  accepted_out [B,OUT_W] u32 ([0]=keep, [1..16]=pred0..15, [17]=new_pos, [18]=new_anc).
//   - ACCEPT_OP=1: `pack_next_verify_ids` — reads d_anc [1,1,1,64] u32, draft_toks [B,16] u32
//                  (and optionally next_pos_in [1,1,1,16] i32 when COPY_POS=1);
//                  writes tok_ids_d [1,1,1,B*16] u32 (b*16+0=anc[b], b*16+1..15=draft_toks[b,0..14])
//                  and optionally v_pos_out [1,1,1,16] i32 = next_pos_in!
//   - ACCEPT_OP=2: `pack_top16_nd1` — copies draft rows b*16+1..15 from d_vals16/d_ids16
//                  ([1,1,B*16,16]) into sel_cv/sel_ci ([B*15,16]) directly on-card!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef ACCEPT_OP
#define ACCEPT_OP 0
#endif

namespace {
constexpr uint32_t cb_work = 0u; // 12288 B BRISC-owned scratch buffer in L1
} // namespace

void kernel_main() {
#if ACCEPT_OP == 0
    // =========================================================================
    // OP 0: accept_nd1 (zero-fabric greedy accept!)
    // CTA: [0] B, [1] N_DRAFT, [2] DF_WINDOW, [3] OUT_W,
    //      [4+] TensorAccessorArgs: pred_ids, draft_toks, v_pos_in,
    //                               d_keep, d_ls, d_anc, next_pos_out, accepted_out
    // RTA: [0] pi_addr, [1] dt_addr, [2] pos_in_addr,
    //      [3] keep_addr, [4] ls_addr, [5] anc_addr, [6] npos_addr, [7] acc_addr
    // =========================================================================
    constexpr uint32_t B         = get_compile_time_arg_val(0);
    constexpr uint32_t N_DRAFT   = get_compile_time_arg_val(1);
    constexpr uint32_t DF_WINDOW = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_W     = get_compile_time_arg_val(3);
    constexpr uint32_t DF_BLOCK  = N_DRAFT + 1u;
    constexpr uint32_t M_VALID   = B * DF_BLOCK;

    constexpr auto pi_args   = TensorAccessorArgs<4>();
    constexpr auto dt_args   = TensorAccessorArgs<pi_args.next_compile_time_args_offset()>();
    constexpr auto pos_args  = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto ls_args   = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto anc_args  = TensorAccessorArgs<ls_args.next_compile_time_args_offset()>();
    constexpr auto npos_args = TensorAccessorArgs<anc_args.next_compile_time_args_offset()>();
    constexpr auto acc_args  = TensorAccessorArgs<npos_args.next_compile_time_args_offset()>();

    const auto piT   = TensorAccessor(pi_args,   get_arg_val<uint32_t>(0), 64u);
    const auto dtT   = TensorAccessor(dt_args,   get_arg_val<uint32_t>(1), 64u);
    const auto posT  = TensorAccessor(pos_args,  get_arg_val<uint32_t>(2), 64u);
    const auto keepT = TensorAccessor(keep_args, get_arg_val<uint32_t>(3), 64u);
    const auto lsT   = TensorAccessor(ls_args,   get_arg_val<uint32_t>(4), 256u);
    const auto ancT  = TensorAccessor(anc_args,  get_arg_val<uint32_t>(5), 256u);
    const auto nposT = TensorAccessor(npos_args, get_arg_val<uint32_t>(6), 64u);
    const auto accT  = TensorAccessor(acc_args,  get_arg_val<uint32_t>(7), OUT_W * 4u);

    const uint32_t work_base = get_write_ptr(cb_work);
    const uint32_t pi_tmp    = work_base;              // 2048 B (32 rows * 64 B, 64 B aligned!)
    const uint32_t pred_buf  = work_base + 2048u;      // M_VALID * 4 <= 1024 B
    const uint32_t dt_buf    = work_base + 4096u;      // B * 64 <= 1024 B
    const uint32_t pos_buf   = work_base + 5120u;      // 64 B
    const uint32_t keep_buf  = work_base + 5184u;      // 64 B
    const uint32_t ls_buf    = work_base + 5248u;      // 256 B
    const uint32_t anc_buf   = work_base + 5504u;      // 256 B
    const uint32_t npos_buf  = work_base + 5760u;      // 64 B
    const uint32_t acc_buf   = work_base + 5824u;      // B * OUT_W * 4 <= 2048 B

    for (uint32_t b = 0u; b < B; ++b) {
        noc_async_read(dtT.get_noc_addr(b, 0u), dt_buf + b * 64u, 64u);
    }
    noc_async_read(posT.get_noc_addr(0u, 0u), pos_buf, 64u);

    const volatile tt_l1_ptr uint32_t* pit = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pi_tmp);
    volatile tt_l1_ptr uint32_t* pred_u    = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pred_buf);
    constexpr uint32_t RB = 32u;
    for (uint32_t m0 = 0u; m0 < M_VALID; m0 += RB) {
        const uint32_t cnt = (M_VALID - m0 >= RB) ? RB : (M_VALID - m0);
        for (uint32_t i = 0u; i < cnt; ++i) {
            noc_async_read(piT.get_noc_addr(m0 + i, 0u), pi_tmp + i * 64u, 64u);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0u; i < cnt; ++i) {
            pred_u[m0 + i] = pit[16u * i];
        }
    }

    const volatile tt_l1_ptr uint32_t* dt_u  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(dt_buf);
    const volatile tt_l1_ptr int32_t*  pos_i = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pos_buf);
    volatile tt_l1_ptr uint32_t* keep_u      = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keep_buf);
    volatile tt_l1_ptr uint32_t* ls_u        = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ls_buf);
    volatile tt_l1_ptr uint32_t* anc_u       = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(anc_buf);
    volatile tt_l1_ptr int32_t*  npos_i      = reinterpret_cast<volatile tt_l1_ptr int32_t*>(npos_buf);
    volatile tt_l1_ptr uint32_t* acc_u       = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(acc_buf);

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
            preds[j] = pred_u[b * DF_BLOCK + j];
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

    noc_async_write(keep_buf, keepT.get_noc_addr(0u, 0u), 64u);
    noc_async_write(ls_buf,   lsT.get_noc_addr(0u, 0u),   256u);
    noc_async_write(anc_buf,  ancT.get_noc_addr(0u, 0u),  256u);
    noc_async_write(npos_buf, nposT.get_noc_addr(0u, 0u), 64u);
    for (uint32_t b = 0u; b < B; ++b) {
        noc_async_write(acc_buf + b * OUT_W * 4u, accT.get_noc_addr(b, 0u), OUT_W * 4u);
    }
    noc_async_write_barrier();

#elif ACCEPT_OP == 1
    // =========================================================================
    // OP 1: pack_next_verify_ids (+ optional v_pos update from next_pos_d!)
    // CTA: [0] B, [1] N_DRAFT, [2] COPY_POS (0 or 1),
    //      [3+] TensorAccessorArgs: d_anc, draft_toks, tok_ids_out (, next_pos_in, v_pos_out)
    // RTA: [0] anc_addr, [1] dt_addr, [2] tok_out_addr (, [3] npos_in_addr, [4] vpos_out_addr)
    // =========================================================================
    constexpr uint32_t B        = get_compile_time_arg_val(0);
    constexpr uint32_t N_DRAFT  = get_compile_time_arg_val(1);
    constexpr uint32_t COPY_POS = get_compile_time_arg_val(2);
    constexpr uint32_t DF_BLOCK = N_DRAFT + 1u;
    constexpr uint32_t TOK_PAGE = B * DF_BLOCK * 4u;

    constexpr auto anc_args = TensorAccessorArgs<3>();
    constexpr auto dt_args  = TensorAccessorArgs<anc_args.next_compile_time_args_offset()>();
    constexpr auto tok_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();

    const auto ancT = TensorAccessor(anc_args, get_arg_val<uint32_t>(0), 256u);
    const auto dtT  = TensorAccessor(dt_args,  get_arg_val<uint32_t>(1), 64u);
    const auto tokT = TensorAccessor(tok_args, get_arg_val<uint32_t>(2), TOK_PAGE);

    const uint32_t work_base = get_write_ptr(cb_work);
    const uint32_t anc_buf   = work_base;              // 256 B
    const uint32_t dt_buf    = work_base + 256u;       // B * 64 <= 1024 B
    const uint32_t tok_buf   = work_base + 1280u;      // B * 64 <= 1024 B
    const uint32_t pos_buf   = work_base + 2304u;      // 64 B

    noc_async_read(ancT.get_noc_addr(0u, 0u), anc_buf, 256u);
    for (uint32_t b = 0u; b < B; ++b) {
        noc_async_read(dtT.get_noc_addr(b, 0u), dt_buf + b * 64u, 64u);
    }
    if constexpr (COPY_POS == 1u) {
        constexpr auto np_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
        const auto npT = TensorAccessor(np_args, get_arg_val<uint32_t>(3), 64u);
        noc_async_read(npT.get_noc_addr(0u, 0u), pos_buf, 64u);
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* anc_u = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(anc_buf);
    const volatile tt_l1_ptr uint32_t* dt_u  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(dt_buf);
    volatile tt_l1_ptr uint32_t* tok_u       = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_buf);

    for (uint32_t b = 0u; b < B; ++b) {
        tok_u[b * DF_BLOCK] = anc_u[b];
        for (uint32_t j = 0u; j < N_DRAFT; ++j) {
            tok_u[b * DF_BLOCK + 1u + j] = dt_u[b * 16u + j];
        }
    }
    noc_async_write(tok_buf, tokT.get_noc_addr(0u, 0u), TOK_PAGE);
    if constexpr (COPY_POS == 1u) {
        constexpr auto np_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
        constexpr auto vp_args = TensorAccessorArgs<np_args.next_compile_time_args_offset()>();
        const auto vpT = TensorAccessor(vp_args, get_arg_val<uint32_t>(4), 64u);
        noc_async_write(pos_buf, vpT.get_noc_addr(0u, 0u), 64u);
    }
    noc_async_write_barrier();

#else
    // =========================================================================
    // OP 2: pack_top16_nd1 (d_vals16/d_ids16 [1,1,B*16,16] -> sel_cv/sel_ci [B*15,16])
    // CTA: [0] B, [1] N_DRAFT,
    //      [2+] TensorAccessorArgs: d_vals16, d_ids16, sel_cv, sel_ci
    // RTA: [0] dv_addr, [1] di_addr, [2] cv_addr, [3] ci_addr
    // =========================================================================
    constexpr uint32_t B        = get_compile_time_arg_val(0);
    constexpr uint32_t N_DRAFT  = get_compile_time_arg_val(1);
    constexpr uint32_t DF_BLOCK = N_DRAFT + 1u;

    constexpr auto dv_args = TensorAccessorArgs<2>();
    constexpr auto di_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();
    constexpr auto cv_args = TensorAccessorArgs<di_args.next_compile_time_args_offset()>();
    constexpr auto ci_args = TensorAccessorArgs<cv_args.next_compile_time_args_offset()>();

    const auto dvT = TensorAccessor(dv_args, get_arg_val<uint32_t>(0), 64u);
    const auto diT = TensorAccessor(di_args, get_arg_val<uint32_t>(1), 64u);
    const auto cvT = TensorAccessor(cv_args, get_arg_val<uint32_t>(2), 64u);
    const auto ciT = TensorAccessor(ci_args, get_arg_val<uint32_t>(3), 64u);

    const uint32_t work_base = get_write_ptr(cb_work);
    constexpr uint32_t N_ROWS = B * N_DRAFT;
    constexpr uint32_t SLOTS = 64u; // 64 * 128 B = 8192 B <= 12288 B
    for (uint32_t base = 0u; base < N_ROWS; base += SLOTS) {
        const uint32_t n = (N_ROWS - base >= SLOTS) ? SLOTS : (N_ROWS - base);
        for (uint32_t s = 0u; s < n; ++s) {
            const uint32_t d = base + s;
            const uint32_t b = d / N_DRAFT;
            const uint32_t j = d - b * N_DRAFT;
            const uint32_t src_row = b * DF_BLOCK + 1u + j;
            const uint32_t buf = work_base + s * 128u;
            noc_async_read(dvT.get_noc_addr(src_row, 0u), buf,       64u);
            noc_async_read(diT.get_noc_addr(src_row, 0u), buf + 64u, 64u);
        }
        noc_async_read_barrier();
        for (uint32_t s = 0u; s < n; ++s) {
            const uint32_t d = base + s;
            const uint32_t buf = work_base + s * 128u;
            noc_async_write(buf,       cvT.get_noc_addr(d, 0u), 64u);
            noc_async_write(buf + 64u, ciT.get_noc_addr(d, 0u), 64u);
        }
        noc_async_write_barrier();
    }
#endif
}
