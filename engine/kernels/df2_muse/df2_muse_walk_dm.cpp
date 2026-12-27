// SPDX-License-Identifier: Apache-2.0
// df2_muse_walk_dm.cpp: B-core on-device DFlash2 candidate selector + greedy lattice walk
// for Muse-Glimmer-1.5 (N_DRAFT=15, TK=16, RANK=256, output_multiplier + softcap=20.0!).
//
// Inputs (DRAM):
//   cand_ids  : [B * N_DRAFT, 16] uint32 RM (64 B/row)
//   cand_vals : [B * N_DRAFT, 16] float32 RM (64 B/row, raw logits if APPLY_UNARY=1 else pre-transformed)
//   hp_tile   : [1, 1, M_pad, 256] bf16 TILE (M_pad = ceil(B*16/32)*32, 8 tiles wide)
//   anchor_d  : [1, 1, 1, 64] uint32 RM (stream b anchor at [b])
//   pred_tab  : [V, 256] bf16 RM (512 B/row)
//   succ_tab  : [V, 256] bf16 RM (512 B/row)
// Output (DRAM):
//   out_toks  : [B, 16] uint32 RM (64 B/row: tokens 0..14, [15]=0)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_p = 0, cb_h = 1, cb_s = 2, cb_scr = 4, cb_ed = 16;
constexpr uint32_t TK = 16u;
constexpr uint32_t RANK_B = 512u; // 256 bf16 = 512 B

static FORCE_INLINE float my_expf_neg(float x) {
    // Accurate IEEE FP32 exp(x) for x <= 0 (max rel err < 2e-7).
    if (x < -88.0f) return 0.0f;
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2_HI  = 0.693145751953125f;
    constexpr float LN2_LO  = 1.428606765330187e-6f;
    float kf = x * INV_LN2;
    int32_t k = static_cast<int32_t>(kf - 0.5f);
    float r = (x - static_cast<float>(k) * LN2_HI) - static_cast<float>(k) * LN2_LO;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    uint32_t exp_bits = static_cast<uint32_t>(k + 127) << 23;
    float pow2k;
    __builtin_memcpy(&pow2k, &exp_bits, 4);
    return p * pow2k;
}

static FORCE_INLINE float my_tanhf(float x) {
    if (x >= 9.0f) return 1.0f;
    if (x <= -9.0f) return -1.0f;
    float ax = (x < 0.0f) ? -x : x;
    float e = my_expf_neg(-2.0f * ax);
    float t = (1.0f - e) / (1.0f + e);
    return (x < 0.0f) ? -t : t;
}

static FORCE_INLINE float f32_from_bits(uint32_t b) {
    float f;
    __builtin_memcpy(&f, &b, 4);
    return f;
}

static FORCE_INLINE void pack_col0_8tiles(uint32_t cb_base, const volatile tt_l1_ptr uint16_t* vec256) {
    for (uint32_t j = 0; j < 8u; j++) {
        uint16_t* t = reinterpret_cast<uint16_t*>(cb_base + j * 2048u);
        const volatile tt_l1_ptr uint16_t* v = vec256 + j * 32u;
        #pragma GCC unroll 8
        for (uint32_t r = 0; r < 16u; r++) {
            t[r * 16u] = v[r];
            t[512u + r * 16u] = v[16u + r];
        }
    }
}

static FORCE_INLINE void pack_succ_8tiles(uint32_t cb_base, const volatile tt_l1_ptr uint32_t* succ_raw) {
    for (uint32_t k = 0; k < TK; k++) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(reinterpret_cast<uint32_t>(succ_raw) + k * 512u);
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t* t32 = reinterpret_cast<uint32_t*>(cb_base + j * 2048u);
            uint32_t* f0 = t32 + k * 8u;
            uint32_t* f1 = f0 + 128u;
            const uint32_t* src = row + j * 16u;
            #pragma GCC unroll 8
            for (uint32_t w = 0; w < 8u; w++) {
                f0[w] = src[w];
                f1[w] = src[8u + w];
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);
    constexpr uint32_t N_DRAFT     = get_compile_time_arg_val(1); // 15
    constexpr uint32_t APPLY_UNARY = get_compile_time_arg_val(2); // 1
    constexpr uint32_t MULT_BITS   = get_compile_time_arg_val(3);
    constexpr uint32_t CAP_BITS    = get_compile_time_arg_val(4);
    constexpr uint32_t INVCAP_BITS = get_compile_time_arg_val(5);

    constexpr auto cid_a  = TensorAccessorArgs<6>();
    constexpr auto cval_a = TensorAccessorArgs<cid_a.next_compile_time_args_offset()>();
    constexpr auto hp_a   = TensorAccessorArgs<cval_a.next_compile_time_args_offset()>();
    constexpr auto anc_a  = TensorAccessorArgs<hp_a.next_compile_time_args_offset()>();
    constexpr auto pred_a = TensorAccessorArgs<anc_a.next_compile_time_args_offset()>();
    constexpr auto succ_a = TensorAccessorArgs<pred_a.next_compile_time_args_offset()>();
    constexpr auto out_a  = TensorAccessorArgs<succ_a.next_compile_time_args_offset()>();

    const uint32_t cid_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t cval_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t hp_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t anc_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t pred_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t succ_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(6);
    const uint32_t b         = get_arg_val<uint32_t>(0);

    // Scratch L1 layout (32 KB)
    const uint32_t scr_base   = CircularBuffer(cb_scr).get_write_ptr();
    const uint32_t cids_a     = scr_base;            //  960 B (15 * 16 * 4)
    const uint32_t cvals_a    = scr_base + 1024u;    //  960 B (15 * 16 * 4)
    const uint32_t hp_raw_a   = scr_base + 2048u;    // 7680 B (15 * 512)
    const uint32_t succ_raw_a = scr_base + 9728u;    // 8192 B (16 * 512)
    const uint32_t pred_raw_a = scr_base + 17920u;   //  512 B (1 * 512)
    const uint32_t anc_raw_a  = scr_base + 18432u;   //  256 B (64 uint32s)
    const uint32_t sh_prev_a  = scr_base + 18688u;   //    4 B
    const uint32_t out_loc_a  = scr_base + 18752u;   //   64 B (16 uint32s)

    volatile tt_l1_ptr uint32_t* cids    = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cids_a);
    volatile tt_l1_ptr uint32_t* cvals   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cvals_a);
    volatile tt_l1_ptr uint32_t* sh_prev = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sh_prev_a);

    if constexpr (ROLE == 0) {
        const auto cidT  = TensorAccessor(cid_a,  cid_addr,  64u);
        const auto cvalT = TensorAccessor(cval_a, cval_addr, 64u);
        const auto hpT   = TensorAccessor(hp_a,   hp_addr,   2048u);
        const auto ancT  = TensorAccessor(anc_a,  anc_addr,  256u);
        const auto predT = TensorAccessor(pred_a, pred_addr, RANK_B);
        const auto succT = TensorAccessor(succ_a, succ_addr, RANK_B);
        CircularBuffer cp(cb_p), ch(cb_h), cs(cb_s);

        // Read candidate IDs/vals (15 rows x 64 B), anchor (256 B), and hp tile-row (8 tiles)
        const uint32_t row0 = b * N_DRAFT;
        for (uint32_t e = 0; e < N_DRAFT; ++e) {
            noc_async_read(cidT.get_noc_addr(row0 + e),  cids_a + e * 64u,  64u);
            noc_async_read(cvalT.get_noc_addr(row0 + e), cvals_a + e * 64u, 64u);
        }
        noc_async_read(ancT.get_noc_addr(0u), anc_raw_a, 256u);

        // Each stream has 16 rows inside 32-row tile: tm_b = b >> 1, half = b & 1 (0 -> faces 0/1, 1 -> faces 2/3)
        const uint32_t tm_b = b >> 1;
        const uint32_t hp_tile_buf = ch.get_write_ptr();
        for (uint32_t j = 0; j < 8u; ++j) {
            noc_async_read(hpT.get_noc_addr(tm_b * 8u + j), hp_tile_buf + j * 2048u, 2048u);
        }

        // Zero cb_p (8 tiles)
        {
            const uint64_t z0 = get_noc_addr(MEM_ZEROS_BASE);
            const uint32_t zp_base = cp.get_write_ptr();
            for (uint32_t z = 0; z < 2048u; z += 512u) noc_async_read(z0, zp_base + z, 512u);
            noc_async_read_barrier();
            const uint64_t zt = get_noc_addr(zp_base);
            noc_async_read(zt, zp_base + 2048u, 2048u);
            noc_async_read_barrier();
            noc_async_read(zt, zp_base + 4096u, 4096u);
            noc_async_read_barrier();
            noc_async_read(zt, zp_base + 8192u, 8192u);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        // Unpack draft slots 1..15 of stream b from hp_tile_buf -> hp_raw_a[0..14][0..255] bf16
        const uint32_t half_off = (b & 1u) * 512u; // in uint16 units (1024 B)
        for (uint32_t e = 0; e < N_DRAFT; ++e) {
            const uint32_t r = e + 1u; // rows 1..15 inside the 16-row stream block (always Face 0 & 1 of half!)
            volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hp_raw_a + e * RANK_B);
            for (uint32_t j = 0; j < 8u; ++j) {
                const volatile tt_l1_ptr uint16_t* t16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(hp_tile_buf + j * 2048u);
                const volatile tt_l1_ptr uint16_t* f0 = t16 + half_off + r * 16u;
                const volatile tt_l1_ptr uint16_t* f1 = f0 + 256u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    dst[j * 32u + c]       = f0[c];
                    dst[j * 32u + 16u + c] = f1[c];
                }
            }
        }

        const uint32_t anchor_id = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(anc_raw_a)[b];

        // Optional unary transform in place on BRISC? Better: signal sem0 AFTER cids/cvals are in L1!
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        asm volatile("fence" ::: "memory");
        *sem0 = 1u;
        asm volatile("fence" ::: "memory");

        // Slot 0: fetch pred[anchor_id] + succ[cids[0][0..15]]
        noc_async_read(predT.get_noc_addr(anchor_id), pred_raw_a, RANK_B);
        for (uint32_t k = 0; k < TK; ++k) {
            noc_async_read(succT.get_noc_addr(cids[k]), succ_raw_a + k * RANK_B, RANK_B);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        cs.reserve_back(8);
        cp.reserve_back(8);
        ch.reserve_back(8);
        pack_succ_8tiles(cs.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(succ_raw_a));
        pack_col0_8tiles(cp.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pred_raw_a));
        pack_col0_8tiles(ch.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(hp_raw_a));
        asm volatile("fence" ::: "memory");
        cs.push_back(8);
        cp.push_back(8);
        ch.push_back(8);

        for (uint32_t e = 1; e < N_DRAFT; ++e) {
            // Prefetch succ[e] while BRISC resolves slot e-1
            for (uint32_t k = 0; k < TK; ++k) {
                noc_async_read(succT.get_noc_addr(cids[e * TK + k]), succ_raw_a + k * RANK_B, RANK_B);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            cs.reserve_back(8);
            pack_succ_8tiles(cs.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(succ_raw_a));
            asm volatile("fence" ::: "memory");
            cs.push_back(8);

            while (true) {
                invalidate_l1_cache();
                if (*sem1 >= e) break;
            }
            const uint32_t prev_id = *sh_prev;
            noc_async_read(predT.get_noc_addr(prev_id), pred_raw_a, RANK_B);
            ch.reserve_back(8);
            pack_col0_8tiles(ch.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(hp_raw_a + e * RANK_B));
            noc_async_read_barrier();
            invalidate_l1_cache();
            cp.reserve_back(8);
            pack_col0_8tiles(cp.get_write_ptr(), reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pred_raw_a));
            asm volatile("fence" ::: "memory");
            cp.push_back(8);
            ch.push_back(8);
        }
    } else {
        const auto outT = TensorAccessor(out_a, out_addr, 64u);
        CircularBuffer ced(cb_ed);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        while (true) {
            invalidate_l1_cache();
            if (*sem0 >= 1u) break;
        }
        invalidate_l1_cache();

        const float mult    = f32_from_bits(MULT_BITS);
        const float cap     = f32_from_bits(CAP_BITS);
        const float inv_cap = f32_from_bits(INVCAP_BITS);

        volatile tt_l1_ptr uint32_t* out_loc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_loc_a);
        for (uint32_t i = 0; i < 16u; ++i) out_loc[i] = 0u;

        for (uint32_t e = 0; e < N_DRAFT; ++e) {
            ced.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* ed16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ced.get_read_ptr());
            uint32_t best_k = 0u;
            float best_sc = -1e38f;
            for (uint32_t k = 0; k < TK; ++k) {
                const uint32_t ed_bits = static_cast<uint32_t>(ed16[k * 16u]) << 16;
                const float ed_f = f32_from_bits(ed_bits);
                float uv_f = f32_from_bits(cvals[e * TK + k]);
                if constexpr (APPLY_UNARY != 0u) {
                    uv_f = cap * my_tanhf((uv_f * mult) * inv_cap);
                }
                const float sc = ed_f + uv_f;
                if (k == 0u || sc > best_sc) {
                    best_sc = sc;
                    best_k = k;
                }
            }
            const uint32_t tok = cids[e * TK + best_k];
            out_loc[e] = tok;
            *sh_prev = tok;
            asm volatile("fence" ::: "memory");
            ced.pop_front(1);
            if (e + 1u < N_DRAFT) {
                *sem1 = e + 1u;
                asm volatile("fence" ::: "memory");
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write(out_loc_a, outT.get_noc_addr(b), 64u);
        noc_async_write_barrier();
    }
}
