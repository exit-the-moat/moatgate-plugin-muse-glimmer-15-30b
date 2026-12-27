// SPDX-License-Identifier: Apache-2.0
// muse_verify_qkvg_dm_v2.cpp: Batch-parallel fused target verify QK-norm + RoPE + Q-pack + paged KV scatter.
//
// Core assignment (nc = NH_LOC + 2 * B_ACT * NKV_LOC cores):
//   0 .. NH_LOC-1                                  : Q head h (loops tm = 0..NT_M-1)
//   NH_LOC .. NH_LOC + B_ACT*NKV_LOC - 1           : K (stream b, head kh) -> 1 stream ONLY!
//   NH_LOC + B_ACT*NKV_LOC .. end                  : V (stream b, head kh) -> 1 stream ONLY!
//
// Result: O(1) constant KV scatter latency from B=1 to B=16 (on ND=1,2,4 — fits in <= 96/110 cores!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_ones = 4, cb_v = 5, cb_wscr = 6, cb_out = 16;
constexpr uint32_t cb_pt = 7, cb_pos = 8;

static FORCE_INLINE uint32_t bf16_row_u16_off(uint32_t row, uint32_t fc) {
    return (row >> 4) * 512u + fc * 256u + (row & 15u) * 16u;
}

static FORCE_INLINE void encode_bf8_face_row(
    const volatile tt_l1_ptr uint16_t* src16,
    volatile tt_l1_ptr uint8_t* exp_out,
    volatile tt_l1_ptr uint8_t* mant_out
) {
    uint32_t max_exp = 0u;
    #pragma GCC unroll 8
    for (uint32_t c = 0; c < 16u; c++) {
        uint16_t b = src16[c];
        uint32_t mag15 = b & 0x7FFFu;
        if (mag15 == 0u) continue;
        uint32_t e = (mag15 >> 7) & 0xFFu;
        if (e > max_exp) max_exp = e;
    }
    *exp_out = static_cast<uint8_t>(max_exp);
    if (max_exp == 0u) {
        #pragma GCC unroll 8
        for (uint32_t c = 0; c < 16u; c++) mant_out[c] = 0u;
        return;
    }
    #pragma GCC unroll 8
    for (uint32_t c = 0; c < 16u; c++) {
        uint16_t b = src16[c];
        uint32_t mag15 = b & 0x7FFFu;
        if (mag15 == 0u) {
            mant_out[c] = 0u;
            continue;
        }
        uint32_t sign = (b >> 8) & 0x80u;
        uint32_t e = (mag15 >> 7) & 0xFFu;
        uint32_t m = mag15 & 0x7Fu;
        uint32_t sig = 0x80u | m;
        uint32_t sh = max_exp - e;
        if (sh >= 8u) {
            mant_out[c] = 0u;
        } else {
            uint32_t shifted = (sig + (1u << sh)) >> (sh + 1u);
            if (shifted > 0x7Fu) shifted = 0x7Fu;
            mant_out[c] = static_cast<uint8_t>(shifted == 0u ? 0u : (sign | shifted));
        }
    }
}


static FORCE_INLINE void encode_bf4_face_row(
    const volatile tt_l1_ptr uint16_t* src16,
    volatile tt_l1_ptr uint8_t* exp_out,
    volatile tt_l1_ptr uint8_t* mant_out
) {
    uint32_t max_exp = 0u;
    #pragma GCC unroll 8
    for (uint32_t c = 0; c < 16u; c++) {
        uint16_t b = src16[c];
        uint32_t e = (b >> 7) & 0xFFu;
        if (e > max_exp) max_exp = e;
    }
    *exp_out = static_cast<uint8_t>(max_exp);
    if (max_exp == 0u) {
        #pragma GCC unroll 8
        for (uint32_t k = 0; k < 8u; k++) mant_out[k] = 0u;
        return;
    }
    auto enc1 = [&](uint16_t b) -> uint32_t {
        uint32_t e = (b >> 7) & 0xFFu;
        if (e == 0u) return 0u;
        uint32_t sign = (b >> 15) & 1u;
        uint32_t m24 = (0x80u | (b & 0x7Fu)) << 16u;
        uint32_t sh = max_exp - e;
        if (sh >= 24u) return 0u;
        m24 >>= sh;
        uint32_t round_val = m24 & 0x1FFFFFu;
        uint32_t q = m24 >> 21u;
        if (round_val > 0x100000u || (round_val == 0x100000u && (q & 1u))) q += 1u;
        if (q > 7u) q = 7u;
        return (q == 0u) ? 0u : ((sign << 3u) | q);
    };
    #pragma GCC unroll 8
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t lo = enc1(src16[2u * k]);
        uint32_t hi = enc1(src16[2u * k + 1u]);
        mant_out[k] = static_cast<uint8_t>((hi << 4u) | lo);
    }
}

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t B_ACT    = get_compile_time_arg_val(1);
    constexpr uint32_t NH_LOC   = get_compile_time_arg_val(2);
    constexpr uint32_t NKV_LOC  = get_compile_time_arg_val(3);
    constexpr uint32_t NT_M     = get_compile_time_arg_val(4);
    constexpr uint32_t IS_SWA   = get_compile_time_arg_val(5);
    constexpr uint32_t SWA_BLKS = get_compile_time_arg_val(6);
    constexpr uint32_t MAX_BLKS = get_compile_time_arg_val(7);
    constexpr uint32_t KV_BF8   = get_compile_time_arg_val(8);
    constexpr uint32_t POS_B    = get_compile_time_arg_val(9);

    constexpr auto qkvg_a = TensorAccessorArgs<10>();
    constexpr auto cos_a  = TensorAccessorArgs<qkvg_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<pt_a.next_compile_time_args_offset()>();
    constexpr auto qp_a   = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto kc_a   = TensorAccessorArgs<qp_a.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto vc_a = TensorAccessorArgs<kc_a.next_compile_time_args_offset()>();

    constexpr uint32_t N_K_CORES = B_ACT * NKV_LOC;
    constexpr uint32_t N_COMP    = NH_LOC + N_K_CORES;
    constexpr uint32_t QKVG_T    = (2u * NH_LOC + 2u * NKV_LOC) * 4u;
    constexpr uint32_t G_HEAD    = NH_LOC / NKV_LOC;
    constexpr uint32_t QT        = G_HEAD / 2u;
    constexpr uint32_t KV_TBYTES = (KV_BF8 == 2u) ? 576u : ((KV_BF8 == 1u) ? 1088u : 2048u);
    constexpr uint32_t PT_ROW_B  = MAX_BLKS * 4u;

    const uint32_t cid = get_arg_val<uint32_t>(0);

    if constexpr (ROLE == 0) {
        const auto qkvg = TensorAccessor(qkvg_a, get_common_arg_val<uint32_t>(0), 2048u);

        if (cid >= N_COMP) {
            // V (stream b, head kh): read ONLY 1 tile-row tm = b >> 1
            const uint32_t vb = cid - N_COMP;
            const uint32_t b  = vb / NKV_LOC;
            const uint32_t kh = vb % NKV_LOC;
            const uint32_t tm = b >> 1;
            const uint32_t col_blk = NH_LOC + NKV_LOC + kh;
            CircularBuffer cv(cb_v);
            cv.reserve_back(4);
            const uint32_t p = cv.get_write_ptr();
            const uint32_t base = tm * QKVG_T + col_blk * 4u;
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(qkvg.get_noc_addr(base + c), p + c * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cv.push_back(4);
            return;
        }

        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), 2048u);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), 2048u);
        CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), c1(cb_ones);

        c1.reserve_back(1);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c1.get_write_ptr());
        for (uint32_t w = 0; w < 512u; w++) o32[w] = 0x3C003C00u;
        c1.push_back(1);

        const bool is_q = (cid < NH_LOC);
        const uint32_t col_blk = is_q ? cid : (NH_LOC + ((cid - NH_LOC) % NKV_LOC));
        const uint32_t tm_start = is_q ? 0u : (((cid - NH_LOC) / NKV_LOC) >> 1);
        const uint32_t tm_end   = is_q ? NT_M : (tm_start + 1u);

        for (uint32_t tm = tm_start; tm < tm_end; tm++) {
            cx.reserve_back(4);
            const uint32_t px = cx.get_write_ptr();
            const uint32_t base = tm * QKVG_T + col_blk * 4u;
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(qkvg.get_noc_addr(base + c), px + c * 2048u, 2048u);
            }
            if constexpr (IS_SWA != 0u) {
                cc.reserve_back(4);
                cs.reserve_back(4);
                const uint32_t pc = cc.get_write_ptr();
                const uint32_t ps = cs.get_write_ptr();
                const uint32_t cs0 = tm * 4u;
                for (uint32_t c = 0; c < 4u; c++) {
                    noc_async_read(cos_t.get_noc_addr(cs0 + c), pc + c * 2048u, 2048u);
                    noc_async_read(sin_t.get_noc_addr(cs0 + c), ps + c * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cx.push_back(4); cc.push_back(4); cs.push_back(4);
            } else {
                noc_async_read_barrier();
                cx.push_back(4);
            }
        }
    } else {
        // ROLE == 1: writer
        if (cid < NH_LOC) {
            const auto qp = TensorAccessor(qp_a, get_common_arg_val<uint32_t>(5), 2048u);
            const uint32_t kh   = cid / G_HEAD;
            const uint32_t gh   = cid % G_HEAD;
            const uint32_t qt   = gh >> 1;
            const uint32_t dst_byte_off = (gh & 1u) * 1024u;
            CircularBuffer co(cb_out);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                co.wait_front(4);
                invalidate_l1_cache();
                const uint32_t p = co.get_read_ptr();
                for (uint32_t s = 0; s < 2u; s++) {
                    const uint32_t b = tm * 2u + s;
                    if (b >= B_ACT) continue;
                    const uint32_t src_byte_off = s * 1024u;
                    const uint32_t bh = b * NKV_LOC + kh;
                    const uint32_t t0 = (bh * QT + qt) * 4u;
                    for (uint32_t c = 0; c < 4u; c++) {
                        noc_async_write(p + c * 2048u + src_byte_off, qp.get_noc_addr(t0 + c, dst_byte_off), 1024u);
                    }
                    noc_async_writes_flushed();
                }
                noc_async_write_barrier();
                co.pop_front(4);
            }
            return;
        }

        // K or V (stream b, head kh): scatter ONLY 1 stream!
        const bool is_k = (cid < N_COMP);
        const uint32_t kb = is_k ? (cid - NH_LOC) : (cid - N_COMP);
        const uint32_t b  = kb / NKV_LOC;
        const uint32_t kh = kb % NKV_LOC;
        const uint32_t s  = b & 1u;

        const auto kv   = TensorAccessor(kc_a, get_common_arg_val<uint32_t>(is_k ? 6 : 7), KV_TBYTES);
        const auto ptT  = TensorAccessor(pt_a,  get_common_arg_val<uint32_t>(3), PT_ROW_B);
        const auto posT = TensorAccessor(pos_a, get_common_arg_val<uint32_t>(4), POS_B);

        const uint32_t pt_buf  = CircularBuffer(cb_pt).get_write_ptr();
        const uint32_t pos_buf = CircularBuffer(cb_pos).get_write_ptr();
        const uint32_t scr     = CircularBuffer(cb_wscr).get_write_ptr();

        // Prefetch pos & page table row BEFORE waiting for compute!
        noc_async_read(posT.get_noc_addr(0u), pos_buf, POS_B);
        noc_async_read(ptT.get_noc_addr(b), pt_buf, PT_ROW_B);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* pos_arr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_buf);
        const volatile tt_l1_ptr uint32_t* pt      = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pt_buf);
        const uint32_t p0 = pos_arr[b];

        // Determine the 1..2 touched (phys_blk, tr) tile-rows while compute finishes
        uint32_t g_phys[2] = {0u, 0u};
        uint32_t g_tr[2]   = {0u, 0u};
        uint32_t n_grp = 0u;
        for (uint32_t r = 0; r < 16u; r++) {
            const uint32_t p = p0 + r;
            const uint32_t abs_blk = p >> 6;
            const uint32_t vblk = (IS_SWA != 0u) ? (abs_blk % SWA_BLKS) : abs_blk;
            const uint32_t phys = pt[vblk];
            const uint32_t tr = (p >> 5) & 1u;
            bool found = false;
            for (uint32_t g = 0; g < n_grp; g++) {
                if (g_phys[g] == phys && g_tr[g] == tr) { found = true; break; }
            }
            if (!found && n_grp < 2u) {
                g_phys[n_grp] = phys;
                g_tr[n_grp] = tr;
                n_grp++;
            }
        }

        // Wait for our computed K (or pass-through V) tile-row
        CircularBuffer cin(is_k ? cb_out : cb_v);
        cin.wait_front(4);
        invalidate_l1_cache();
        const uint32_t src_base = cin.get_read_ptr();

        for (uint32_t g = 0; g < n_grp; g++) {
            const uint32_t phys = g_phys[g];
            const uint32_t tr   = g_tr[g];
            const uint32_t kv_t0 = ((phys * NKV_LOC + kh) * 2u + tr) * 4u;

            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(kv.get_noc_addr(kv_t0 + c), scr + c * 2048u, KV_TBYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            for (uint32_t r = 0; r < 16u; r++) {
                const uint32_t p = p0 + r;
                const uint32_t abs_blk = p >> 6;
                const uint32_t vblk = (IS_SWA != 0u) ? (abs_blk % SWA_BLKS) : abs_blk;
                if (pt[vblk] != phys || ((p >> 5) & 1u) != tr) continue;

                const uint32_t src_row = s * 16u + r;
                const uint32_t dst_row = p & 31u;
                const uint32_t dst_f_row = dst_row >> 4;
                const uint32_t dst_r16   = dst_row & 15u;

                for (uint32_t c = 0; c < 4u; c++) {
                    const volatile tt_l1_ptr uint16_t* st16 =
                        reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src_base + c * 2048u);
                    if constexpr (KV_BF8 == 0u) {
                        volatile tt_l1_ptr uint16_t* dt16 =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + c * 2048u);
                        for (uint32_t fc = 0; fc < 2u; fc++) {
                            const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(src_row, fc);
                            volatile tt_l1_ptr uint16_t* dr = dt16 + bf16_row_u16_off(dst_row, fc);
                            #pragma GCC unroll 8
                            for (uint32_t i = 0; i < 16u; i++) dr[i] = sr[i];
                        }
                    } else if constexpr (KV_BF8 == 1u) {
                        volatile tt_l1_ptr uint8_t* dt8 =
                            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scr + c * 2048u);
                        for (uint32_t fc = 0; fc < 2u; fc++) {
                            const uint32_t face = dst_f_row * 2u + fc;
                            const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(src_row, fc);
                            volatile tt_l1_ptr uint8_t* exp_p  = dt8 + face * 16u + dst_r16;
                            volatile tt_l1_ptr uint8_t* mant_p = dt8 + 64u + face * 256u + dst_r16 * 16u;
                            encode_bf8_face_row(sr, exp_p, mant_p);
                        }
                    } else {
                        volatile tt_l1_ptr uint8_t* dt8 =
                            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scr + c * 2048u);
                        for (uint32_t fc = 0; fc < 2u; fc++) {
                            const uint32_t face = dst_f_row * 2u + fc;
                            const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(src_row, fc);
                            volatile tt_l1_ptr uint8_t* exp_p  = dt8 + face * 16u + dst_r16;
                            volatile tt_l1_ptr uint8_t* mant_p = dt8 + 64u + face * 128u + dst_r16 * 8u;
                            encode_bf4_face_row(sr, exp_p, mant_p);
                        }
                    }
                }
            }

            asm volatile("fence" ::: "memory");
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_write(scr + c * 2048u, kv.get_noc_addr(kv_t0 + c), KV_TBYTES);
            }
            noc_async_write_barrier();
        }
        cin.pop_front(4);
    }
}
