// SPDX-License-Identifier: Apache-2.0
// bs_dense_mm_dm.cpp: 110-core fused on-the-fly NVFP4 dense matmul data movement (NO DRAM scratch!).
// Supports MT = 1..4 (M = 16..128) and FUSE_SWIGLU = 0/1 (gate_up fused silu(gate)*up).
//
// Octet-outer loop so A_octet (<= 128 KB) is read from DRAM ONCE across all 110 cores via
// cooperative parallel DRAM reads + NOC_1 multicast (double-buffered cb_a).
//   ROLE 0 (NOC_0): streams code blocks (BT=4 tiles = 2048 B) for each (octet, col).
//   ROLE 1 (NOC_1): sel (once), g (once), cooperative A_octet mcast (double-buffered),
//                   scale tiles per (octet, col), output drain (final octet), TRISC ack.
//
// CTAs: [ROLE, KT, NT, BT, SPG, GOFF, MT, FUSE_SWIGLU, NC, X0, Y0, X1, Y1, C0X, C0Y]
//       + acc(A, codes, scales, sel, out)
// Common RTAs: [a_addr, codes_addr, scales_addr, sel_addr, out_addr]
// Per-core RTAs: [core_i, u0, nu]   (u = col if !FUSE_SWIGLU, pair if FUSE_SWIGLU)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w    = 0;   // codes bfloat4_b (512 B)
constexpr uint32_t cb_s    = 1;   // scales FP8_E4M3 (1024 B)
constexpr uint32_t cb_a    = 2;   // A_octet bfloat16 (2048 B), double-buffered: 2 * 16 * MT
constexpr uint32_t cb_g    = 3;   // g word uint32 (128 B)
constexpr uint32_t cb_sel  = 7;   // 16 sel tiles bfloat16 (2048 B)
constexpr uint32_t cb_out  = 16;  // out bfloat16 (2048 B)
constexpr uint32_t cb_one  = 19;  // constant word=1 for semaphore mcast (64 B)
constexpr uint32_t cb_ack  = 23;  // TRISC -> ROLE 1 ack per octet (16 B)

// Semaphores (allocated 0..4)
constexpr uint32_t SEM_A_ARR0  = 0;  // core 0 counts T_tot multicast senders (slot 0)
constexpr uint32_t SEM_A_ARR1  = 1;  // core 0 counts T_tot multicast senders (slot 1)
constexpr uint32_t SEM_A_RDY0  = 2;  // core 0 mcasts ready to all cores (slot 0)
constexpr uint32_t SEM_A_RDY1  = 3;  // core 0 mcasts ready to all cores (slot 1)
constexpr uint32_t SEM_F_ARR   = 4;  // core 0 counts NC cores done with slot (reused alternating)
constexpr uint32_t SEM_F_GO    = 5;  // core 0 mcasts slot-free release to all cores

void kernel_main() {
    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);
    constexpr uint32_t KT          = get_compile_time_arg_val(1);
    constexpr uint32_t NT          = get_compile_time_arg_val(2);
    constexpr uint32_t BT          = get_compile_time_arg_val(3);
    constexpr uint32_t SPG         = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF        = get_compile_time_arg_val(5);
    constexpr uint32_t MT          = get_compile_time_arg_val(6);
    constexpr uint32_t FUSE_SWIGLU = get_compile_time_arg_val(7);
    constexpr uint32_t NC          = get_compile_time_arg_val(8);
    constexpr uint32_t X0          = get_compile_time_arg_val(9);
    constexpr uint32_t Y0          = get_compile_time_arg_val(10);
    constexpr uint32_t X1          = get_compile_time_arg_val(11);
    constexpr uint32_t Y1          = get_compile_time_arg_val(12);
    constexpr uint32_t C0X         = get_compile_time_arg_val(13);
    constexpr uint32_t C0Y         = get_compile_time_arg_val(14);

    constexpr uint32_t NB      = KT / BT;
    constexpr uint32_t NSO     = (KT + 15) / 16;
    constexpr uint32_t BLK_B   = BT * 512;
    constexpr uint32_t HALF_NT = NT / 2;
    constexpr uint32_t NT_OUT  = FUSE_SWIGLU ? HALF_NT : NT;
    constexpr uint32_t A_SLOT_T = 16 * MT;

    constexpr auto a_a = TensorAccessorArgs<15>();
    constexpr auto c_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();

    const uint32_t core_i = get_arg_val<uint32_t>(0);
    const uint32_t u0     = get_arg_val<uint32_t>(1);
    const uint32_t nu     = get_arg_val<uint32_t>(2);
    const uint32_t nc_tot = FUSE_SWIGLU ? (2 * nu) : nu;

    auto col_to_nt = [&](uint32_t c) -> uint32_t {
        if constexpr (FUSE_SWIGLU) {
            const uint32_t p = u0 + (c >> 1);
            return (c & 1) ? (HALF_NT + p) : p;
        } else {
            return u0 + c;
        }
    };

    if constexpr (ROLE == 0) {
        if (nu == 0) return;
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(1), BLK_B);
        CircularBuffer cw(cb_w);
        // Burst up to 2 columns (<= 8 blocks = 16 KB) per barrier for 8-bank DRAM parallelism
        constexpr uint32_t CB_COLS = 2;
        constexpr uint32_t RB_SLOTS = 8;  // cb_w holds 8 * 16 tiles
        uint32_t w_slot = 0;
        for (uint32_t o = 0; o < NSO; o++) {
            const uint32_t k0    = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t b0    = k0 / BT;
            const uint32_t nb_o  = k_cnt / BT;
            uint32_t c0 = 0;
            while (c0 < nc_tot) {
                uint32_t c_cnt = (nc_tot - c0) < CB_COLS ? (nc_tot - c0) : CB_COLS;
                const uint32_t rem = RB_SLOTS - (w_slot % RB_SLOTS);
                if (c_cnt > rem) c_cnt = rem;
                cw.reserve_back(c_cnt * 16);
                const uint32_t wp0 = cw.get_write_ptr();
                for (uint32_t i = 0; i < c_cnt; i++) {
                    const uint32_t nt = col_to_nt(c0 + i);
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
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), ca(cb_a), co(cb_out), cone(cb_one), cak(cb_ack);

        // Dedicated constant word=1 source for semaphore mcast
        const uint32_t one_l1 = cone.get_write_ptr();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_l1) = 1u;

        // 1. Load sel (16 tiles) and g words (nc_tot entries) once
        if (nu > 0) {
            cl.reserve_back(16);
            for (uint32_t t = 0; t < 16; t++) {
                noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
            }
            if (nc_tot > 0) {
                cg.reserve_back(nc_tot);
                const uint32_t gp = cg.get_write_ptr();
                for (uint32_t c = 0; c < nc_tot; c++) {
                    const uint32_t nt = col_to_nt(c);
                    noc_async_read(ss.get_noc_addr(nt) + GOFF, gp + c * 128, 128);
                }
            }
            noc_async_read_barrier();
            cl.push_back(16);
            cg.push_back(nc_tot);
        }

        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t ca_base = ca.get_write_ptr();

        auto mcast_addr = [&](uint32_t addr) -> uint64_t {
            // ROLE 1 defaults to NOC_1: box order (X1, Y1, X0, Y0)
            return (noc_index == 0)
                ? get_noc_multicast_addr(X0, Y0, X1, Y1, addr)
                : get_noc_multicast_addr(X1, Y1, X0, Y0, addr);
        };

        auto do_load_a = [&](uint32_t o) {
            const uint32_t slot  = o & 1u;
            const uint32_t k0    = o * 16;
            const uint32_t k_cnt = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t t_tot = k_cnt * MT;
            const uint32_t dst_slot = ca_base + slot * A_SLOT_T * 2048;
            const uint32_t sem_rdy_id = slot ? SEM_A_RDY1 : SEM_A_RDY0;

            if (core_i == 0) {
                // Contention-free single-sender DRAM read (all t_tot tiles in flight) + single NOC_1 mcast
                for (uint32_t i = 0; i < t_tot; i++) {
                    const uint32_t k_rel = i / MT;
                    const uint32_t m     = i % MT;
                    const uint32_t page  = m * KT + (k0 + k_rel);
                    noc_async_read(aa.get_noc_addr(page), dst_slot + i * 2048, 2048);
                }
                noc_async_read_barrier();
                if constexpr (NC > 1) {
                    noc_async_write_multicast(dst_slot, mcast_addr(dst_slot), t_tot * 2048, NC - 1);
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(one_l1, mcast_addr(get_semaphore(sem_rdy_id)), NC - 1);
                    noc_async_write_barrier();
                }
            } else {
                volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rdy_id));
                noc_semaphore_wait(sr, 1);
                noc_semaphore_set(sr, 0);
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
            }
        };

        constexpr uint32_t MAX_NU = (NT_OUT + NC - 1) / NC;
        constexpr uint32_t MAX_NC_TOT = FUSE_SWIGLU ? (2 * MAX_NU) : MAX_NU;
        auto do_scales = [&](uint32_t o) {
            if (nu == 0) return;
            const uint32_t soff = o * 1024;
            const uint32_t slen = (soff + 1024 <= GOFF) ? 1024 : (soff < GOFF ? GOFF - soff : 0);
            cs.reserve_back(MAX_NC_TOT);
            const uint32_t sp0 = cs.get_write_ptr();
            for (uint32_t c = 0; c < nc_tot; c++) {
                const uint32_t nt = col_to_nt(c);
                const uint32_t sp = sp0 + c * 1024;
                if (slen > 0) {
                    noc_async_read(ss.get_noc_addr(nt) + soff, sp, slen);
                }
                for (uint32_t z = slen; z < 1024; z += 512) {
                    const uint32_t len = (1024 - z) < 512 ? (1024 - z) : 512;
                    noc_async_read(zeros, sp + z, len);
                }
            }
            noc_async_read_barrier();
            cs.push_back(MAX_NC_TOT);
        };

        // Pipeline: issue A_0 immediately; inside loop prefetch A_{o+1} while TRISC computes octet o
        do_load_a(0);
        for (uint32_t o = 0; o < NSO; o++) {
            do_scales(o);
            if (o + 1 < NSO) {
                if (o >= 1) {
                    // Wait for TRISC to finish octet o-1 (which used slot (o+1)&1)
                    if (nu > 0) {
                        cak.wait_front(1);
                        cak.pop_front(1);
                    }
                    do_slot_free_barrier();
                }
                do_load_a(o + 1);
            }
        }
        // Drain final outputs
        if (nu > 0) {
            for (uint32_t u = 0; u < nu; u++) {
                co.wait_front(MT);
                const uint32_t rp = co.get_read_ptr();
                for (uint32_t m = 0; m < MT; m++) {
                    noc_async_write(rp + m * 2048, oo.get_noc_addr(m * NT_OUT + (u0 + u)), 2048);
                }
                noc_async_writes_flushed();
                co.pop_front(MT);
            }
            noc_async_write_barrier();
        }
    }
}
