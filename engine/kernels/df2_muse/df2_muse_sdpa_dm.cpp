// SPDX-License-Identifier: Apache-2.0
// df2_muse_sdpa_dm.cpp: GQA-packed batched bidirectional DFlash2 FlashAttention DM kernel
// for Muse-Glimmer-1.5 (BLOCK=16, G_FULL=4 split into two G=2 items -> exact 1 Q-tile per item!,
// IS_CAUSAL=0, NT_H=65 = 64-tile 2048-tok circular ring + 1 active draft-block tail tile).
// Ring invariant: token at global pos p lives at row p % 2048.
//   - If L_b >= 2048 (clamped to 2048): ALL 64 ring tiles [0..63] hold exact [pos_b-2048, pos_b) -> zero wrap masking!
//   - If L_b < 2048: rows [0..L_b-1] are valid, standard prefix mask.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_q     = 0u;
constexpr uint32_t cb_k     = 2u;
constexpr uint32_t cb_v     = 3u;
constexpr uint32_t cb_mask  = 4u;
constexpr uint32_t cb_zero  = 5u;
constexpr uint32_t cb_ctl   = 6u;
constexpr uint32_t cb_meta  = 7u;
constexpr uint32_t cb_ls    = 8u;
constexpr uint32_t cb_out   = 24u;

constexpr uint32_t TB16     = 2048u;
constexpr uint16_t NEG_BF16 = 0xC800u; // -131072.0f exact finite bf16, exp(-131072) == 0.0f
constexpr uint32_t NEG_W32  = (uint32_t(NEG_BF16) << 16) | NEG_BF16;

FORCE_INLINE constexpr uint32_t rowoff_bf16(uint32_t r, uint32_t f) {
    return ((r >> 4) * 1024u) + (f * 512u) + ((r & 15u) * 32u);
}

FORCE_INLINE void fill_tile_u32(uint32_t addr, uint32_t val) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 512u; ++i) d[i] = val;
}

template <uint32_t G, uint32_t BLOCK, uint32_t IS_CAUSAL>
FORCE_INLINE void build_df2_mask_tile(
    uint32_t dst_addr,
    uint32_t ti,
    uint32_t n_full_t,
    uint32_t n_ctx_t,
    uint32_t L_b
) {
    constexpr uint32_t Q_ROWS = G * BLOCK;
    if (ti < n_full_t) {
        fill_tile_u32(dst_addr, 0u);
    } else if (ti < n_ctx_t) {
        // Straddling context tile: cols 0..(k-1) valid (0.0f), cols k..31 masked (-131072.0f)
        fill_tile_u32(dst_addr, NEG_W32);
        const uint32_t k  = L_b & 31u;
        const uint32_t k0 = (k < 16u) ? k : 16u;
        const uint32_t k1 = (k > 16u) ? (k - 16u) : 0u;
        for (uint32_t r = 0u; r < Q_ROWS; ++r) {
            volatile tt_l1_ptr uint16_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_addr + rowoff_bf16(r, 0u));
            for (uint32_t c = 0u; c < k0; ++c) f0[c] = 0u;
            if (k1 > 0u) {
                volatile tt_l1_ptr uint16_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_addr + rowoff_bf16(r, 1u));
                for (uint32_t c = 0u; c < k1; ++c) f1[c] = 0u;
            }
        }
    } else if (ti == n_ctx_t) {
        // Tail draft-block tile: BLOCK=16 fills Face 0 exactly; Face 1 masked (-131072.0f)
        fill_tile_u32(dst_addr, NEG_W32);
        for (uint32_t g = 0u; g < G; ++g) {
            for (uint32_t r = 0u; r < BLOCK; ++r) {
                const uint32_t qrow = g * BLOCK + r;
                const uint32_t lim  = (IS_CAUSAL != 0u) ? (r + 1u) : BLOCK;
                volatile tt_l1_ptr uint16_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_addr + rowoff_bf16(qrow, 0u));
                for (uint32_t c = 0u; c < lim; ++c) f0[c] = 0u;
            }
        }
    } else {
        // Odd-tile dummy padding slot: fully masked
        fill_tile_u32(dst_addr, NEG_W32);
    }
}
} // namespace

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t B         = get_compile_time_arg_val(1);
    constexpr uint32_t NH        = get_compile_time_arg_val(2);
    constexpr uint32_t NKV       = get_compile_time_arg_val(3);
    constexpr uint32_t BLOCK     = get_compile_time_arg_val(4); // 16
    constexpr uint32_t MAXC      = get_compile_time_arg_val(5); // 2048
    constexpr uint32_t NT_H      = get_compile_time_arg_val(6); // 65
    constexpr uint32_t IS_CAUSAL = get_compile_time_arg_val(7); // 0
    constexpr uint32_t N_CORES   = get_compile_time_arg_val(8);
    constexpr uint32_t LS_ROW    = get_compile_time_arg_val(9);
    constexpr uint32_t LS_PAGE_B = get_compile_time_arg_val(10);

    constexpr uint32_t G_FULL    = NH / NKV;     // 4
    constexpr uint32_t G         = 2u;           // 2 Q-heads x 16 rows = 32 rows = 1 Q-tile
    constexpr uint32_t G_SPLITS  = G_FULL / G;   // 2
    constexpr uint32_t N_WORK    = B * NKV * G_SPLITS;
    constexpr uint32_t STRIP_B   = BLOCK * 32u;  // 512 B
    constexpr uint32_t S_PER_T   = 32u / BLOCK;  // 2
    constexpr uint32_t S_HALF    = 16u / BLOCK;  // 1

    constexpr auto q_a   = TensorAccessorArgs<11>();
    constexpr auto k_a   = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a   = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto ls_a  = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<ls_a.next_compile_time_args_offset()>();

    const uint32_t q_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t ls_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(0);

    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);

    if constexpr (ROLE == 0u) {
        CircularBuffer ck(cb_k), cctl(cb_ctl), cmeta(cb_meta);
        const auto kT  = TensorAccessor(k_a,  k_addr,  TB16);
        const auto lsT = TensorAccessor(ls_a, ls_addr, LS_PAGE_B);

        const uint32_t ls_l1 = get_write_ptr(cb_ls);
        noc_async_read(lsT.get_noc_addr(LS_ROW, 0u), ls_l1, 128u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t ls_arr[32];
        const volatile tt_l1_ptr uint32_t* ls_p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ls_l1);
        for (uint32_t b = 0u; b < B; ++b) {
            uint32_t lb = ls_p[b];
            if (lb > MAXC) lb = MAXC;
            ls_arr[b] = lb;
        }

        for (uint32_t item = cid; item < N_WORK; item += N_CORES) {
            const uint32_t kv_item = item / G_SPLITS;
            const uint32_t b       = kv_item / NKV;
            const uint32_t kv_h    = kv_item - b * NKV;
            const uint32_t L_b     = ls_arr[b];
            const uint32_t n_ctx_t       = (L_b + 31u) >> 5;
            const uint32_t n_full_t      = L_b >> 5;
            const uint32_t n_tiles       = n_ctx_t + 1u;
            const uint32_t n_chunks      = (n_tiles + 1u) >> 1;
            const uint32_t mask_start_ch = n_full_t >> 1;

            cctl.reserve_back(1);
            volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr());
            ctl[0] = n_chunks;
            ctl[1] = mask_start_ch;
            asm volatile("fence" ::: "memory");
            cctl.push_back(1);

            cmeta.reserve_back(1);
            volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmeta.get_write_ptr());
            mp[0] = n_chunks;
            mp[1] = mask_start_ch;
            mp[2] = L_b;
            asm volatile("fence" ::: "memory");
            cmeta.push_back(1);

            const uint32_t kv_base = (b * NKV + kv_h) * NT_H * 4u;
            const uint32_t tail_t0 = kv_base + (NT_H - 1u) * 4u;

            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                ck.reserve_back(8);
                const uint32_t k_dst = ck.get_write_ptr();
                for (uint32_t slot = 0u; slot < 2u; ++slot) {
                    const uint32_t ti = (ch << 1) + slot;
                    const uint32_t dst_slot = k_dst + slot * 4u * TB16;
                    if (ti < n_ctx_t) {
                        const uint32_t t0 = kv_base + ti * 4u;
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read(kT.get_noc_addr(t0 + d), dst_slot + d * TB16, TB16);
                        }
                    } else if (ti == n_ctx_t) {
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read(kT.get_noc_addr(tail_t0 + d), dst_slot + d * TB16, TB16);
                        }
                    } else {
                        for (uint32_t off = 0u; off < 4u * TB16; off += 512u) {
                            noc_async_read(zeros_noc, dst_slot + off, 512u);
                        }
                    }
                }
                noc_async_read_barrier();
                ck.push_back(8);
            }
        }
    } else {
        CircularBuffer cq(cb_q), cv(cb_v), cmask(cb_mask), czero(cb_zero), cmeta(cb_meta), cout(cb_out);
        const auto qT   = TensorAccessor(q_a,   q_addr,   TB16);
        const auto vT   = TensorAccessor(v_a,   v_addr,   TB16);
        const auto outT = TensorAccessor(out_a, out_addr, TB16);

        czero.reserve_back(1);
        fill_tile_u32(czero.get_write_ptr(), 0u);
        asm volatile("fence" ::: "memory");
        czero.push_back(1);

        for (uint32_t item = cid; item < N_WORK; item += N_CORES) {
            const uint32_t g_half  = item % G_SPLITS;
            const uint32_t kv_item = item / G_SPLITS;
            const uint32_t b       = kv_item / NKV;
            const uint32_t kv_h    = kv_item - b * NKV;

            cq.reserve_back(4);
            const uint32_t q_l1 = cq.get_write_ptr();
            for (uint32_t g = 0u; g < G; ++g) {
                const uint32_t h     = kv_h * G_FULL + g_half * G + g;
                const uint32_t qrow0 = g * BLOCK;
                const uint32_t qoff0 = (qrow0 >> 4) * 1024u + (qrow0 & 15u) * 32u;
                const uint32_t qoff1 = qoff0 + 512u;
                const uint32_t q_tid = (b * NH + h) * 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const uint32_t dst_t = q_l1 + d * TB16;
                    noc_async_read(qT.get_noc_addr(q_tid + d, 0u),   dst_t + qoff0, STRIP_B);
                    noc_async_read(qT.get_noc_addr(q_tid + d, 512u), dst_t + qoff1, STRIP_B);
                }
            }
            noc_async_read_barrier();
            cq.push_back(4);

            cmeta.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cmeta.get_read_ptr());
            const uint32_t n_chunks      = mp[0];
            const uint32_t mask_start_ch = mp[1];
            const uint32_t L_b           = mp[2];
            cmeta.pop_front(1);

            const uint32_t n_ctx_t  = (L_b + 31u) >> 5;
            const uint32_t n_full_t = L_b >> 5;
            const uint32_t kv_base  = (b * NKV + kv_h) * NT_H * 4u;
            const uint32_t tail_t0  = kv_base + (NT_H - 1u) * 4u;

            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                cv.reserve_back(8);
                const uint32_t v_dst = cv.get_write_ptr();
                for (uint32_t slot = 0u; slot < 2u; ++slot) {
                    const uint32_t ti = (ch << 1) + slot;
                    const uint32_t dst_slot = v_dst + slot * 4u * TB16;
                    if (ti < n_ctx_t) {
                        const uint32_t t0 = kv_base + ti * 4u;
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read(vT.get_noc_addr(t0 + d), dst_slot + d * TB16, TB16);
                        }
                    } else if (ti == n_ctx_t) {
                        for (uint32_t d = 0u; d < 4u; ++d) {
                            noc_async_read(vT.get_noc_addr(tail_t0 + d), dst_slot + d * TB16, TB16);
                        }
                    } else {
                        for (uint32_t off = 0u; off < 4u * TB16; off += 512u) {
                            noc_async_read(zeros_noc, dst_slot + off, 512u);
                        }
                    }
                }

                if (ch >= mask_start_ch) {
                    cmask.reserve_back(2);
                    const uint32_t m_dst = cmask.get_write_ptr();
                    build_df2_mask_tile<G, BLOCK, IS_CAUSAL>(m_dst,        (ch << 1) + 0u, n_full_t, n_ctx_t, L_b);
                    build_df2_mask_tile<G, BLOCK, IS_CAUSAL>(m_dst + TB16, (ch << 1) + 1u, n_full_t, n_ctx_t, L_b);
                    asm volatile("fence" ::: "memory");
                    cmask.push_back(2);
                }

                noc_async_read_barrier();
                cv.push_back(8);
            }

            cout.wait_front(4);
            const uint32_t o_l1 = cout.get_read_ptr();
            const uint32_t tm   = b / S_PER_T;
            const uint32_t s    = b - tm * S_PER_T;
            const uint32_t out_off0 = (s / S_HALF) * 1024u + (s % S_HALF) * STRIP_B;
            const uint32_t out_off1 = out_off0 + 512u;
            const uint32_t out_tm0  = tm * (NH * 4u);

            for (uint32_t g = 0u; g < G; ++g) {
                const uint32_t h     = kv_h * G_FULL + g_half * G + g;
                const uint32_t qrow0 = g * BLOCK;
                const uint32_t soff0 = (qrow0 >> 4) * 1024u + (qrow0 & 15u) * 32u;
                const uint32_t soff1 = soff0 + 512u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const uint32_t src_t = o_l1 + d * TB16;
                    const uint32_t pg    = out_tm0 + h * 4u + d;
                    noc_async_write(src_t + soff0, outT.get_noc_addr(pg, out_off0), STRIP_B);
                    noc_async_write(src_t + soff1, outT.get_noc_addr(pg, out_off1), STRIP_B);
                }
            }
            noc_async_write_barrier();
            cout.pop_front(4);
        }
    }
}
