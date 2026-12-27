// SPDX-License-Identifier: Apache-2.0
// bs_dense_mm_swbal_dm.cpp: Balanced-column fused SwiGLU NVFP4 dense matmul data movement.
// Assigns ALL NT columns (gate + up) evenly across all NC cores (e.g. TP4 gu: 312/110 -> max 3 cols/core
// instead of 4 cols/core when paired -> -25% max work!), exchanges silu(gate) BF16 tiles over L1 NOC
// directly to matching up-owner core, fuses silu(gate)*up at HiFi3 in DEST, writes [MT*32, I_loc]!
//
// CTAs: [ROLE, KT, NT, BT, SPG, GOFF, MT, NC, X0, Y0, X1, Y1, C0X, C0Y, RECT_W, XL0..3, YL0..3]
//       + acc(A, codes, scales, sel, out)
// Common RTAs: [a_addr, codes_addr, scales_addr, sel_addr, out_addr]
// Per-core RTAs: [core_i, u0, nu]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w    = 0;   // codes bfloat4_b (512 B)
constexpr uint32_t cb_s    = 1;   // scales FP8_E4M3 (1024 B)
constexpr uint32_t cb_a    = 2;   // A_octet bfloat16 (2048 B), double-buffered: 2 * 16 * MT
constexpr uint32_t cb_g    = 3;   // g word uint32 (128 B)
constexpr uint32_t cb_sel  = 7;   // 16 sel tiles bfloat16 (2048 B)
constexpr uint32_t cb_out  = 16;  // final fused output bfloat16 (2048 B)
constexpr uint32_t cb_peer = 18;  // received silu(gate) tiles bfloat16 (MAX_NU * MT tiles)
constexpr uint32_t cb_one  = 19;  // constant word=1 (64 B)
constexpr uint32_t cb_silu = 22;  // local silu(gate) outgoing FIFO bfloat16 (2 * MT tiles)
constexpr uint32_t cb_ack  = 23;  // TRISC -> ROLE 1 ack per octet (64 B)

constexpr uint32_t SEM_A_ARR0 = 0;
constexpr uint32_t SEM_A_ARR1 = 1;
constexpr uint32_t SEM_A_RDY0 = 2;
constexpr uint32_t SEM_A_RDY1 = 3;
constexpr uint32_t SEM_F_ARR  = 4;
constexpr uint32_t SEM_F_GO   = 5;
constexpr uint32_t SEM_SW     = 6;
constexpr uint32_t SEM_H1_GO  = 7;

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t KT     = get_compile_time_arg_val(1);
    constexpr uint32_t NT     = get_compile_time_arg_val(2);
    constexpr uint32_t BT     = get_compile_time_arg_val(3);
    constexpr uint32_t SPG    = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF   = get_compile_time_arg_val(5);
    constexpr uint32_t MT     = get_compile_time_arg_val(6);
    constexpr uint32_t NC     = get_compile_time_arg_val(7);
    constexpr uint32_t X0     = get_compile_time_arg_val(8);
    constexpr uint32_t Y0     = get_compile_time_arg_val(9);
    constexpr uint32_t X1     = get_compile_time_arg_val(10);
    constexpr uint32_t Y1     = get_compile_time_arg_val(11);
    constexpr uint32_t C0X    = get_compile_time_arg_val(12);
    constexpr uint32_t C0Y    = get_compile_time_arg_val(13);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(14);
    constexpr uint32_t XL0    = get_compile_time_arg_val(15);
    constexpr uint32_t XL1    = get_compile_time_arg_val(16);
    constexpr uint32_t XL2    = get_compile_time_arg_val(17);
    constexpr uint32_t XL3    = get_compile_time_arg_val(18);
    constexpr uint32_t YL0    = get_compile_time_arg_val(19);
    constexpr uint32_t YL1    = get_compile_time_arg_val(20);
    constexpr uint32_t YL2    = get_compile_time_arg_val(21);
    constexpr uint32_t YL3    = get_compile_time_arg_val(22);

    auto phys_x = [&](uint32_t lx) -> uint32_t {
        const uint32_t w = (lx < 4) ? XL0 : (lx < 8) ? XL1 : (lx < 12) ? XL2 : XL3;
        return (w >> ((lx & 3u) * 8u)) & 0xFFu;
    };
    auto phys_y = [&](uint32_t ly) -> uint32_t {
        const uint32_t w = (ly < 4) ? YL0 : (ly < 8) ? YL1 : (ly < 12) ? YL2 : YL3;
        return (w >> ((ly & 3u) * 8u)) & 0xFFu;
    };

    constexpr uint32_t NB       = KT / BT;
    constexpr uint32_t NSO      = (KT + 15) / 16;
    constexpr uint32_t BLK_B    = BT * 512;
    constexpr uint32_t HALF_NT  = NT / 2;
    constexpr uint32_t A_SLOT_T = 16 * MT;
    constexpr uint32_t PER      = NT / NC;
    constexpr uint32_t EX       = NT % NC;
    constexpr uint32_t SPLIT    = EX * (PER + 1);
    constexpr uint32_t MAX_NU   = (NT + NC - 1) / NC;

    auto owner_of = [&](uint32_t nt) -> uint32_t {
        return (nt < SPLIT) ? (nt / (PER + 1)) : (EX + (nt - SPLIT) / PER);
    };
    auto start_of = [&](uint32_t cid) -> uint32_t {
        return (cid < EX) ? (cid * (PER + 1)) : (SPLIT + (cid - EX) * PER);
    };

    constexpr auto a_a = TensorAccessorArgs<23>();
    constexpr auto c_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();

    const uint32_t core_i = get_arg_val<uint32_t>(0);
    const uint32_t u0     = get_arg_val<uint32_t>(1);
    const uint32_t nu     = get_arg_val<uint32_t>(2);

    if constexpr (ROLE == 0) {
        const bool is_h1 = (NC > 1) && (core_i == NC - 1);
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(1), BLK_B);
        const auto aa_h1 = TensorAccessor(a_a, get_common_arg_val<uint32_t>(0), 2048);
        CircularBuffer cw(cb_w), ca(cb_a), cone(cb_one);
        const uint32_t ca_base = ca.get_write_ptr();
        const uint32_t one_h1 = cone.get_write_ptr() + 16;
        if (is_h1) *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_h1) = 1u;
        auto do_load_h1 = [&](uint32_t o) {
            const uint32_t slot = o & 1u;
            const uint32_t k0 = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t t_tot = k_cnt * MT;
            const uint32_t t_half = t_tot / 2;
            const uint32_t t_len = t_tot - t_half;
            if (t_len == 0) return;
            const uint32_t dst_slot = ca_base + slot * A_SLOT_T * 2048 + t_half * 2048;
            const uint32_t sem_id = slot ? SEM_A_ARR1 : SEM_A_ARR0;
            for (uint32_t i = t_half; i < t_tot; i++) {
                const uint32_t k_rel = i / MT;
                const uint32_t m = i % MT;
                noc_async_read(aa_h1.get_noc_addr(m * KT + (k0 + k_rel)), dst_slot + (i - t_half) * 2048, 2048);
            }
            noc_async_read_barrier();
            const uint64_t mc = get_noc_multicast_addr(X0, Y0, X1, Y1, dst_slot);
            noc_async_write_multicast(dst_slot, mc, t_len * 2048, NC - 1);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(one_h1, get_noc_multicast_addr(X0, Y0, X1, Y1, get_semaphore(sem_id)), NC - 1);
            noc_async_write_barrier();
        };
        if (is_h1) do_load_h1(0);
        constexpr uint32_t CB_COLS  = 2;
        constexpr uint32_t RB_SLOTS = 8;
        uint32_t w_slot = 0;
        for (uint32_t o = 0; o < NSO; o++) {
            if (is_h1 && o + 1 < NSO) {
                if (o >= 1) {
                    volatile tt_l1_ptr uint32_t* sh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H1_GO));
                    noc_semaphore_wait(sh, 1);
                    noc_semaphore_set(sh, 0);
                }
                do_load_h1(o + 1);
            }
            if (nu == 0) continue;
            const uint32_t k0    = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t b0    = k0 / BT;
            const uint32_t nb_o  = k_cnt / BT;
            uint32_t c0 = 0;
            while (c0 < nu) {
                uint32_t c_cnt = (nu - c0) < CB_COLS ? (nu - c0) : CB_COLS;
                const uint32_t rem = RB_SLOTS - (w_slot % RB_SLOTS);
                if (c_cnt > rem) c_cnt = rem;
                cw.reserve_back(c_cnt * 16);
                const uint32_t wp0 = cw.get_write_ptr();
                for (uint32_t i = 0; i < c_cnt; i++) {
                    const uint32_t nt = u0 + c0 + i;
                    const uint32_t page0 = nt * NB + b0;
                    const uint32_t wp = wp0 + i * 16 * 512;
                    for (uint32_t b = 0; b < nb_o; b++) {
                        noc_async_read(cc.get_noc_addr(page0 + b), wp + b * BLK_B, BLK_B);
                    }
                }
                noc_async_read_barrier();
                cw.push_back(c_cnt * 16);
                c0 += c_cnt;
                w_slot += c_cnt;
            }
        }
    } else {
        const auto aa = TensorAccessor(a_a, get_common_arg_val<uint32_t>(0), 2048);
        const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(2), SPG);
        const auto sl = TensorAccessor(l_a, get_common_arg_val<uint32_t>(3), 2048);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(4), 2048);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), ca(cb_a), co(cb_out);
        CircularBuffer cpeer(cb_peer), csilu(cb_silu), cone(cb_one), cak(cb_ack);

        const uint32_t one_l1 = cone.get_write_ptr();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_l1) = 1u;

        if (nu > 0) {
            cl.reserve_back(16);
            for (uint32_t t = 0; t < 16; t++) {
                noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
            }
            cg.reserve_back(nu);
            const uint32_t gp = cg.get_write_ptr();
            for (uint32_t c = 0; c < nu; c++) {
                noc_async_read(ss.get_noc_addr(u0 + c) + GOFF, gp + c * 128, 128);
            }
            noc_async_read_barrier();
            cl.push_back(16);
            cg.push_back(nu);
        }

        const uint64_t zeros   = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t ca_base = ca.get_write_ptr();
        auto mcast_addr = [&](uint32_t addr) -> uint64_t {
            return (noc_index == 0)
                ? get_noc_multicast_addr(X0, Y0, X1, Y1, addr)
                : get_noc_multicast_addr(X1, Y1, X0, Y0, addr);
        };

        const bool is_h1 = (NC > 1) && (core_i == NC - 1);
        auto do_load_a = [&](uint32_t o) {
            const uint32_t slot  = o & 1u;
            const uint32_t k0    = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t t_tot = k_cnt * MT;
            const uint32_t t_half = (NC > 1) ? (t_tot / 2) : t_tot;
            const uint32_t dst_slot = ca_base + slot * A_SLOT_T * 2048;
            const uint32_t sem_rdy_id = slot ? SEM_A_RDY1 : SEM_A_RDY0;
            const uint32_t sem_arr_id = slot ? SEM_A_ARR1 : SEM_A_ARR0;

            if (core_i == 0) {
                for (uint32_t i = 0; i < t_half; i++) {
                    const uint32_t k_rel = i / MT;
                    const uint32_t m     = i % MT;
                    const uint32_t page  = m * KT + (k0 + k_rel);
                    noc_async_read(aa.get_noc_addr(page), dst_slot + i * 2048, 2048);
                }
                noc_async_read_barrier();
                if constexpr (NC > 1) {
                    noc_async_write_multicast(dst_slot, mcast_addr(dst_slot), t_half * 2048, NC - 1);
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(one_l1, mcast_addr(get_semaphore(sem_rdy_id)), NC - 1);
                    noc_async_write_barrier();
                }
            } else {
                volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rdy_id));
                noc_semaphore_wait(sr, 1);
                noc_semaphore_set(sr, 0);
            }
            if constexpr (NC > 1) {
                if (!is_h1 && (t_tot - t_half) > 0) {
                    volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_arr_id));
                    noc_semaphore_wait(s1, 1);
                    noc_semaphore_set(s1, 0);
                }
            }
            if (nu > 0) {
                ca.reserve_back(A_SLOT_T);
                ca.push_back(A_SLOT_T);
            }
        };

        auto do_slot_free_barrier = [&]() {
            if constexpr (NC > 1) {
                if (core_i == 0) {
                    volatile tt_l1_ptr uint32_t* sf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_F_ARR));
                    noc_semaphore_wait(sf, NC - 1);
                    noc_semaphore_set(sf, 0);
                    noc_semaphore_set_multicast(one_l1, mcast_addr(get_semaphore(SEM_F_GO)), NC - 1);
                    noc_async_write_barrier();
                } else {
                    noc_semaphore_inc(get_noc_addr(C0X, C0Y, get_semaphore(SEM_F_ARR)), 1);
                    noc_async_atomic_barrier();
                    volatile tt_l1_ptr uint32_t* sg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_F_GO));
                    noc_semaphore_wait(sg, 1);
                    noc_semaphore_set(sg, 0);
                }
                if (is_h1) {
                    volatile tt_l1_ptr uint32_t* sh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H1_GO));
                    noc_semaphore_set(sh, 1);
                }
            }
        };

        auto do_scales = [&](uint32_t o) {
            if (nu == 0) return;
            const uint32_t soff = o * 1024;
            const uint32_t slen = (soff + 1024 <= GOFF) ? 1024 : (soff < GOFF ? GOFF - soff : 0);
            cs.reserve_back(MAX_NU);
            const uint32_t sp0 = cs.get_write_ptr();
            for (uint32_t c = 0; c < nu; c++) {
                const uint32_t nt = u0 + c;
                const uint32_t sp = sp0 + c * 1024;
                if (slen > 0) noc_async_read(ss.get_noc_addr(nt) + soff, sp, slen);
                for (uint32_t z = slen; z < 1024; z += 512) {
                    const uint32_t len = (1024 - z) < 512 ? (1024 - z) : 512;
                    noc_async_read(zeros, sp + z, len);
                }
            }
            noc_async_read_barrier();
            cs.push_back(MAX_NU);
        };

        do_load_a(0);
        for (uint32_t o = 0; o < NSO; o++) {
            do_scales(o);
            if (o + 1 < NSO) {
                if (o >= 1) {
                    if (nu > 0) {
                        cak.wait_front(1);
                        cak.pop_front(1);
                    }
                    do_slot_free_barrier();
                }
                do_load_a(o + 1);
            }
        }

        // L1 peer-to-peer silu(gate) exchange (ZERO DRAM scratch!)
        if (nu > 0) {
            const uint32_t peer_base = cpeer.get_write_ptr();
            uint32_t n_up = 0, n_local = 0;
            for (uint32_t c = 0; c < nu; c++) {
                const uint32_t nt = u0 + c;
                if (nt >= HALF_NT) {
                    n_up++;
                } else {
                    const uint32_t nt_u = nt + HALF_NT;
                    const uint32_t p_core = owner_of(nt_u);
                    const uint32_t p_slot = nt_u - start_of(p_core);
                    const uint32_t dst_addr = peer_base + p_slot * MT * 2048;
                    csilu.wait_front(MT);
                    const uint32_t rp = csilu.get_read_ptr();
                    if (p_core == core_i) {
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(rp);
                        uint32_t* dp = reinterpret_cast<uint32_t*>(dst_addr);
                        for (uint32_t i = 0; i < MT * 512; i++) dp[i] = sp[i];
                        n_local++;
                    } else {
                        const uint32_t px = phys_x(p_core % RECT_W);
                        const uint32_t py = phys_y(p_core / RECT_W);
                        noc_async_write(rp, get_noc_addr(px, py, dst_addr), MT * 2048);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(SEM_SW)), 1);
                    }
                    csilu.pop_front(MT);
                }
            }
            if (n_up > 0) {
                const uint32_t n_remote = n_up - n_local;
                if (n_remote > 0) {
                    volatile tt_l1_ptr uint32_t* sw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SW));
                    noc_semaphore_wait(sw, n_remote);
                    noc_semaphore_set(sw, 0);
                }
                cpeer.reserve_back(MAX_NU * MT);
                cpeer.push_back(MAX_NU * MT);

                // Drain fused silu(gate)*up output tiles to DRAM [MT*32, HALF_N]
                for (uint32_t c = 0; c < nu; c++) {
                    const uint32_t nt = u0 + c;
                    if (nt < HALF_NT) continue;
                    const uint32_t out_nt = nt - HALF_NT;
                    co.wait_front(MT);
                    const uint32_t rp = co.get_read_ptr();
                    for (uint32_t m = 0; m < MT; m++) {
                        noc_async_write(rp + m * 2048, oo.get_noc_addr(m * HALF_NT + out_nt), 2048);
                    }
                    noc_async_writes_flushed();
                    co.pop_front(MT);
                }
                noc_async_write_barrier();
            }
            noc_async_atomic_barrier();
        }
    }
}
