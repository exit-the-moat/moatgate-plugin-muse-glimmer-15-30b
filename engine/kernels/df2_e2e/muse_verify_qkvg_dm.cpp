// SPDX-License-Identifier: Apache-2.0
// muse_verify_qkvg_dm.cpp: Fused target verify QK-norm + RoPE + Q-pack + paged KV scatter.
//
// Core assignment (nc = NH_LOC + 2*NKV_LOC cores):
//   0 .. NH_LOC-1                       : Q head h -> q_packed [1, B*NKV_LOC, QT*32, 128]
//   NH_LOC .. NH_LOC+NKV_LOC-1          : K head kh -> k_cache [num_blks, NKV_LOC, 64, 128] (BF16 or BF8!)
//   NH_LOC+NKV_LOC .. NH_LOC+2*NKV-1    : V head kh -> v_cache [num_blks, NKV_LOC, 64, 128] (BF16 or BF8!)
//
// qkvg layout: [Q (nh_loc*128), K (nkv_loc*128), V (nkv_loc*128), Gate (nh_loc*128)]
//   -> total tile width = (2*NH_LOC + 2*NKV_LOC) * 4 tiles.
// Stream b (0..B-1) occupies rows 0..15 of half (b&1) inside tile-row tm = (b >> 1).
//
// In q_packed: bh = b*NKV_LOC + (h / G), qt = (h % G) >> 1, half = h & 1 (0 -> faces 0/1, 1 -> faces 2/3).
// Disjoint 1024 B half-tile writes allow all NH_LOC Q heads to write in parallel with zero race!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_ones = 4, cb_v = 5, cb_wscr = 6, cb_out = 16;
constexpr uint32_t cb_pt = 7, cb_pos = 8;

// BF16 tile row pointer (in uint16 units, 16 elems = 32 B)
// row in 0..31, face_col in 0..1 -> byte offset = (row>>4)*1024 + face_col*512 + (row&15)*32
static FORCE_INLINE uint32_t bf16_row_u16_off(uint32_t row, uint32_t fc) {
    return (row >> 4) * 512u + fc * 256u + (row & 15u) * 16u;
}

// Decode a 16-elem face row of BF16 (at src16[0..15]) into a 16-elem BF8 face row
// (1 shared uint8 exponent at *exp_out, 16 signed-magnitude uint8 mantissas at mant_out[0..15]).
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
        uint32_t sig = 0x80u | m; // 8-bit significand: 1.m7
        uint32_t sh = max_exp - e;
        if (sh >= 8u) {
            mant_out[c] = 0u;
        } else {
            // Sign-magnitude 7-bit mantissa with round-to-nearest-away on dropped LSB
            uint32_t shifted = (sig + (1u << sh)) >> (sh + 1u);
            if (shifted > 0x7Fu) shifted = 0x7Fu;
            mant_out[c] = static_cast<uint8_t>(shifted == 0u ? 0u : (sign | shifted));
        }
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
    constexpr uint32_t POS_B    = get_compile_time_arg_val(9); // row bytes of pos_tensor

    constexpr auto qkvg_a = TensorAccessorArgs<10>();
    constexpr auto cos_a  = TensorAccessorArgs<qkvg_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto pt_a   = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<pt_a.next_compile_time_args_offset()>();
    constexpr auto qp_a   = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto kc_a   = TensorAccessorArgs<qp_a.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto vc_a   = TensorAccessorArgs<kc_a.next_compile_time_args_offset()>();

    constexpr uint32_t N_COMP    = NH_LOC + NKV_LOC;
    constexpr uint32_t QKVG_T    = (2u * NH_LOC + 2u * NKV_LOC) * 4u;
    constexpr uint32_t G_HEAD    = NH_LOC / NKV_LOC;
    constexpr uint32_t QT        = G_HEAD / 2u;
    constexpr uint32_t KV_TBYTES = (KV_BF8 != 0u) ? 1088u : 2048u;
    constexpr uint32_t PT_ROW_B  = MAX_BLKS * 4u;

    const uint32_t cid = get_arg_val<uint32_t>(0);

    if constexpr (ROLE == 0) {
        const auto qkvg = TensorAccessor(qkvg_a, get_common_arg_val<uint32_t>(0), 2048u);
        if (cid >= N_COMP) {
            // V head: raw pass-through to cb_v
            CircularBuffer cv(cb_v);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                cv.reserve_back(4);
                const uint32_t p = cv.get_write_ptr();
                const uint32_t base = tm * QKVG_T + cid * 4u;
                for (uint32_t c = 0; c < 4u; c++) {
                    noc_async_read(qkvg.get_noc_addr(base + c), p + c * 2048u, 2048u);
                }
                noc_async_read_barrier();
                cv.push_back(4);
            }
            return;
        }

        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), 2048u);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), 2048u);
        CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), c1(cb_ones);

        // Push 1 tile of 1/128 (=0x3C00) for mean reduction via matmul_tiles
        c1.reserve_back(1);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c1.get_write_ptr());
        for (uint32_t w = 0; w < 512u; w++) o32[w] = 0x3C003C00u;
        c1.push_back(1);

        for (uint32_t tm = 0; tm < NT_M; tm++) {
            cx.reserve_back(4);
            const uint32_t px = cx.get_write_ptr();
            const uint32_t base = tm * QKVG_T + cid * 4u;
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
                cx.push_back(4);
                cc.push_back(4);
                cs.push_back(4);
            } else {
                noc_async_read_barrier();
                cx.push_back(4);
            }
        }
    } else {
        // ROLE == 1: writer
        if (cid < NH_LOC) {
            // Q head -> write 1024 B half-tile (faces 0 & 1) directly into q_packed!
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

        // K or V head -> scatter B*16 rows into paged KV cache [num_blks, NKV_LOC, 64, 128]
        const bool is_k = (cid < N_COMP);
        const uint32_t kh = is_k ? (cid - NH_LOC) : (cid - N_COMP);
        const auto kv = TensorAccessor(kc_a, get_common_arg_val<uint32_t>(is_k ? 6 : 7), KV_TBYTES);
        const auto ptT  = TensorAccessor(pt_a,  get_common_arg_val<uint32_t>(3), PT_ROW_B);
        const auto posT = TensorAccessor(pos_a, get_common_arg_val<uint32_t>(4), POS_B);

        const uint32_t pt_buf  = CircularBuffer(cb_pt).get_write_ptr();
        const uint32_t pos_buf = CircularBuffer(cb_pos).get_write_ptr();
        const uint32_t scr     = CircularBuffer(cb_wscr).get_write_ptr(); // 4 * 2048 B scratch

        // Read pos_tensor once
        noc_async_read(posT.get_noc_addr(0u), pos_buf, POS_B);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* pos_arr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_buf);

        CircularBuffer cin(is_k ? cb_out : cb_v);

        for (uint32_t tm = 0; tm < NT_M; tm++) {
            cin.wait_front(4);
            invalidate_l1_cache();
            const uint32_t src_base = cin.get_read_ptr();

            for (uint32_t s = 0; s < 2u; s++) {
                const uint32_t b = tm * 2u + s;
                if (b >= B_ACT) continue;
                const uint32_t p0 = pos_arr[b];
                const uint32_t pt_row = (IS_SWA != 0u) ? (get_common_arg_val<uint32_t>(8) + b) : b;
                // Wait: for SWA, stream id = stream_idx stored in pt_row_map?
                // Caller passes per-batch page_table [B, SWA_BLKS] OR direct stream page_table row!
                // Even cleaner: caller passes page_table with row b already mapped for stream b!
                (void)pt_row;
                noc_async_read(ptT.get_noc_addr(b), pt_buf, PT_ROW_B);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pt_buf);

                // Collect up to 2 distinct (phys_blk, tr) groups for r = 0..15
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

                // Read-modify-write each touched (phys_blk, tr) tile-row (4 tiles wide)
                for (uint32_t g = 0; g < n_grp; g++) {
                    const uint32_t phys = g_phys[g];
                    const uint32_t tr   = g_tr[g];
                    const uint32_t kv_t0 = ((phys * NKV_LOC + kh) * 2u + tr) * 4u;

                    // Load existing 4 tiles into scr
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

                        const uint32_t src_row = s * 16u + r;   // 0..31 in src tile
                        const uint32_t dst_row = p & 31u;       // 0..31 in cache tile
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
                            } else {
                                volatile tt_l1_ptr uint8_t* dt8 =
                                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scr + c * 2048u);
                                for (uint32_t fc = 0; fc < 2u; fc++) {
                                    const uint32_t face = dst_f_row * 2u + fc;
                                    const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(src_row, fc);
                                    volatile tt_l1_ptr uint8_t* exp_p  = dt8 + face * 16u + dst_r16;
                                    volatile tt_l1_ptr uint8_t* mant_p = dt8 + 64u + face * 256u + dst_r16 * 16u;
                                    encode_bf8_face_row(sr, exp_p, mant_p);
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
            }
            cin.pop_front(4);
        }
    }
}
