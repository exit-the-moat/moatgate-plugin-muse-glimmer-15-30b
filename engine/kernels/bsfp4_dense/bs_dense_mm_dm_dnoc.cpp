// SPDX-License-Identifier: Apache-2.0
// bs_dense_mm_dm_dnoc.cpp: Dual-NOC A_octet mcast probe for BsDenseMM.
// core 0    ROLE 1 (NOC_1): reads + mcasts tiles [0, t_half)     of A_octet -> SEM_A_RDY0/1
// core NC-1 ROLE 0 (NOC_0): reads + mcasts tiles [t_half, t_tot) of A_octet -> SEM_A_ARR0/1
// Opposite ring directions, zero NOC contention, 2x DRAM read + 2x mcast bandwidth for A!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w    = 0;
constexpr uint32_t cb_s    = 1;
constexpr uint32_t cb_a    = 2;
constexpr uint32_t cb_g    = 3;
constexpr uint32_t cb_sel  = 7;
constexpr uint32_t cb_out  = 16;
constexpr uint32_t cb_one  = 19;
constexpr uint32_t cb_silu = 22;
constexpr uint32_t cb_ack  = 23;

constexpr uint32_t SEM_A_ARR0 = 0;  // half-1 (NOC_0 from core NC-1) ready
constexpr uint32_t SEM_A_ARR1 = 1;
constexpr uint32_t SEM_A_RDY0 = 2;  // half-0 (NOC_1 from core 0) ready
constexpr uint32_t SEM_A_RDY1 = 3;
constexpr uint32_t SEM_F_ARR  = 4;
constexpr uint32_t SEM_F_GO   = 5;
constexpr uint32_t SEM_H1_GO  = 6;  // local ROLE 1 -> ROLE 0 slot-free signal on core NC-1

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

    constexpr uint32_t NB       = KT / BT;
    constexpr uint32_t NSO      = (KT + 15) / 16;
    constexpr uint32_t BLK_B    = BT * 512;
    constexpr uint32_t NT_OUT   = FUSE_SWIGLU ? (NT / 2) : NT;
    constexpr uint32_t HALF_NT  = NT / 2;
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
            const uint32_t u = c >> 1;
            return (c & 1u) ? (HALF_NT + u0 + u) : (u0 + u);
        }
        return u0 + c;
    };

    if constexpr (ROLE == 0) {
        const bool is_h1 = (NC > 1) && (core_i == NC - 1);
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(1), BLK_B);
        CircularBuffer cw(cb_w);
        constexpr uint32_t CB_COLS  = 2;
        constexpr uint32_t RB_SLOTS = 8;

        auto aa_h1 = TensorAccessor(a_a, get_common_arg_val<uint32_t>(0), 2048);
        CircularBuffer ca(cb_a), cone(cb_one);
        const uint32_t ca_base = ca.get_write_ptr();
        const uint32_t one_h1  = cone.get_write_ptr() + 16;
        if (is_h1) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_h1) = 1u;
        }
        auto mcast_noc0 = [&](uint32_t addr) -> uint64_t {
            return get_noc_multicast_addr(X0, Y0, X1, Y1, addr);
        };
        auto do_load_h1 = [&](uint32_t o) {
            const uint32_t slot   = o & 1u;
            const uint32_t k0     = o * 16;
            const uint32_t k_cnt  = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t t_tot  = k_cnt * MT;
            const uint32_t t_half = t_tot / 2;
            const uint32_t t_len  = t_tot - t_half;
            if (t_len == 0) return;
            const uint32_t dst_slot = ca_base + slot * A_SLOT_T * 2048 + t_half * 2048;
            const uint32_t sem_id   = slot ? SEM_A_ARR1 : SEM_A_ARR0;
            for (uint32_t i = t_half; i < t_tot; i++) {
                const uint32_t k_rel = i / MT;
                const uint32_t m     = i % MT;
                const uint32_t page  = m * KT + (k0 + k_rel);
                noc_async_read(aa_h1.get_noc_addr(page), dst_slot + (i - t_half) * 2048, 2048);
            }
            noc_async_read_barrier();
            noc_async_write_multicast(dst_slot, mcast_noc0(dst_slot), t_len * 2048, NC - 1);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(one_h1, mcast_noc0(get_semaphore(sem_id)), NC - 1);
            noc_async_write_barrier();
        };

        // Kick off A_0 half-1 immediately before reading weights!
        if (is_h1) {
            do_load_h1(0);
        }
        uint32_t w_slot = 0;
        for (uint32_t o = 0; o < NSO; o++) {
            // Prefetch A_{o+1} half-1 ASAP (wait for local ROLE 1 slot-free if o >= 1)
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
        const bool is_h0 = (core_i == 0);
        const bool is_h1 = (NC > 1) && (core_i == NC - 1);

        const uint32_t one_l1 = cone.get_write_ptr();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_l1) = 1u;

        if (nu > 0) {
            cl.reserve_back(16);
            for (uint32_t t = 0; t < 16; t++) {
                noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
            }
            cg.reserve_back(nc_tot);
            const uint32_t gp = cg.get_write_ptr();
            for (uint32_t c = 0; c < nc_tot; c++) {
                noc_async_read(ss.get_noc_addr(col_to_nt(c)) + GOFF, gp + c * 128, 128);
            }
            noc_async_read_barrier();
            cl.push_back(16);
            cg.push_back(nc_tot);
        }

        const uint64_t zeros   = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t ca_base = ca.get_write_ptr();
        auto mcast_addr = [&](uint32_t addr) -> uint64_t {
            return (noc_index == 0)
                ? get_noc_multicast_addr(X0, Y0, X1, Y1, addr)
                : get_noc_multicast_addr(X1, Y1, X0, Y0, addr);
        };

        auto do_load_a = [&](uint32_t o) {
            const uint32_t slot   = o & 1u;
            const uint32_t k0     = o * 16;
            const uint32_t k_cnt  = (KT - k0) < 16 ? (KT - k0) : 16;
            const uint32_t t_tot  = k_cnt * MT;
            const uint32_t t_half = (NC > 1) ? (t_tot / 2) : t_tot;
            const uint32_t dst_slot = ca_base + slot * A_SLOT_T * 2048;
            const uint32_t sem0_id  = slot ? SEM_A_RDY1 : SEM_A_RDY0;
            const uint32_t sem1_id  = slot ? SEM_A_ARR1 : SEM_A_ARR0;

            if (is_h0) {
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
                    noc_semaphore_set_multicast(one_l1, mcast_addr(get_semaphore(sem0_id)), NC - 1);
                    noc_async_write_barrier();
                }
            } else {
                volatile tt_l1_ptr uint32_t* sr0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem0_id));
                noc_semaphore_wait(sr0, 1);
                noc_semaphore_set(sr0, 0);
            }
            if constexpr (NC > 1) {
                if (!is_h1 && (t_tot - t_half) > 0) {
                    volatile tt_l1_ptr uint32_t* sr1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem1_id));
                    noc_semaphore_wait(sr1, 1);
                    noc_semaphore_set(sr1, 0);
                }
            }
            if (nu > 0) {
                ca.reserve_back(A_SLOT_T);
                ca.push_back(A_SLOT_T);
            }
        };

        auto do_slot_free_barrier = [&]() {
            if constexpr (NC > 1) {
                if (is_h0) {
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
                if (slen > 0) noc_async_read(ss.get_noc_addr(nt) + soff, sp, slen);
                for (uint32_t z = slen; z < 1024; z += 512) {
                    const uint32_t len = (1024 - z) < 512 ? (1024 - z) : 512;
                    noc_async_read(zeros, sp + z, len);
                }
            }
            noc_async_read_barrier();
            cs.push_back(MAX_NC_TOT);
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
