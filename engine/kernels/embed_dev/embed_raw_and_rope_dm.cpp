// SPDX-License-Identifier: Apache-2.0
// embed_raw_and_rope_dm.cpp: Pure integer-LUT NVFP4 embed lookup + parallel RoPE tile gather.
//
// Zero TRISC, zero soft-float, zero cross-core barriers!
//   ROLE 0 (BRISC)  : 104-core tile-pair parallel NVFP4 embed -> BF16 TILE [1, 1, M_pad, 6656]
//                     Uses 4 KB L1 lut_bf16[256][8] indexed by (scale_byte << 3) | (nib & 7)
//                     plus sign XOR -> exact bit-for-bit match with host FastEmbedNVFP4 raw!
//                     In DRAFT mode (MODE=1), decodes DF_MASK_ID once into L1 (16x fewer DRAM reads).
//   ROLE 1 (NCRISC) : Parallel RoPE cos/sin gather -> BF16 TILE [1, 1, M_pad, 128]
//                     Batch-reads all 32 rows per tile in flight before 1 barrier, then packs
//                     2 full 2048B tiles (cos + sin). Runs simultaneously with ROLE 0!
//
// Compile-time args:
//   0: ROLE         (0=BRISC, 1=NCRISC)
//   1: MODE         (0=VERIFY [ids_d[row]], 1=DRAFT [i==0 ? anc_d[b] : MASK_ID])
//   2: B_ACT        (active streams, 1..16)
//   3: M_PAD        (multiple of 32, >= B_ACT * 16)
//   4: VOCAB_SIZE   (strict bounds clamp on token IDs)
//   5: MASK_ID      (DF_MASK_ID = 201818)
//   6: MAX_POS      (strict bounds clamp on RoPE positions)
//   7: IDS_BYTES    (page size of ids_d RM row in bytes, e.g. 64..1024)
//   8: POS_BYTES    (page size of pos_d RM row in bytes, e.g. 64..256)
//   9..: 10 x TensorAccessorArgs (codes, scales, lut, cos_tab, sin_tab, ids_d, pos_d, out_emb, out_cos, out_sin)
//
// Common runtime args (10 x uint32 buffer addresses):
//   0: codes_addr, 1: scales_addr, 2: lut_addr, 3: cos_tab_addr, 4: sin_tab_addr,
//   5: ids_addr, 6: pos_addr, 7: out_emb_addr, 8: out_cos_addr, 9: out_sin_addr
//
// Per-core runtime args (1 x uint32):
//   0: core_idx (0..103)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

// Disjoint L1 CBs for ROLE 0 (BRISC) and ROLE 1 (NCRISC)
constexpr uint32_t cb_lut   = 0;   // 4096 B (2048 x uint16)
constexpr uint32_t cb_ids   = 1;   // 2048 B (up to 512 x uint32)
constexpr uint32_t cb_rd    = 2;   // 4096 B (32 rows x 64B = 2048B + mask scratch 256B)
constexpr uint32_t cb_out   = 16;  // 4 x 2048 B (ping-pong tile0/tile1)

constexpr uint32_t cb_pos   = 3;   // 1024 B (up to 256 x int32)
constexpr uint32_t cb_r_rd  = 4;   // 4096 B (32 x 64B cos + 32 x 64B sin)
constexpr uint32_t cb_r_out = 17;  // 2 x 2048 B (cos_tile, sin_tile)

constexpr uint32_t CODES_ROW_BYTES  = 3328u;  // 6656 / 2 (52 * 64)
constexpr uint32_t SCALES_ROW_BYTES = 448u;   // 416 padded to 7 * 64 for 64B DRAM alignment
constexpr uint32_t NT_H             = 208u;   // 6656 / 32
constexpr uint32_t NC_EMB           = 104u;   // 208 / 2 (1 tile-pair = 64 cols/core)
constexpr uint32_t ROPE_ROW_BYTES   = 256u;   // 128 * 2 B
constexpr uint32_t NT_ROPE          = 4u;     // 128 / 32
constexpr uint32_t DF_BLOCK         = 16u;

static FORCE_INLINE void decode_pair_from_l1(
    const volatile tt_l1_ptr uint16_t* lut,
    const volatile tt_l1_ptr uint8_t* codes32,
    const volatile tt_l1_ptr uint8_t* scales4,
    volatile tt_l1_ptr uint16_t* t0_base,
    volatile tt_l1_ptr uint16_t* t1_base
) {
    // 4 faces of 16 cols (2 tiles x 2 face-cols):
    //   q=0 -> tile0 face-col 0 (cols  0..15)
    //   q=1 -> tile0 face-col 1 (cols 16..31)
    //   q=2 -> tile1 face-col 0 (cols 32..47)
    //   q=3 -> tile1 face-col 1 (cols 48..63)
    volatile tt_l1_ptr uint16_t* dsts[4] = {
        t0_base, t0_base + 256u, t1_base, t1_base + 256u
    };
    #pragma GCC unroll 4
    for (uint32_t q = 0; q < 4u; q++) {
        const uint32_t s_idx = static_cast<uint32_t>(scales4[q]) << 3;
        volatile tt_l1_ptr uint16_t* dst = dsts[q];
        const volatile tt_l1_ptr uint8_t* cp = codes32 + (q << 3);
        #pragma GCC unroll 8
        for (uint32_t k = 0; k < 8u; k++) {
            const uint8_t cb = cp[k];
            const uint32_t n0 = cb & 0x0Fu;
            const uint32_t n1 = (cb >> 4) & 0x0Fu;
            uint16_t m0 = lut[s_idx | (n0 & 7u)];
            uint16_t m1 = lut[s_idx | (n1 & 7u)];
            if ((m0 & 0x7FFFu) == 0u) {
                m0 = 0u;
            } else if ((n0 & 8u) != 0u) {
                m0 ^= 0x8000u;
            }
            if ((m1 & 0x7FFFu) == 0u) {
                m1 = 0u;
            } else if ((n1 & 8u) != 0u) {
                m1 ^= 0x8000u;
            }
            dst[2u * k]      = m0;
            dst[2u * k + 1u] = m1;
        }
    }
}

static FORCE_INLINE void zero_pair_row(
    volatile tt_l1_ptr uint16_t* t0_base,
    volatile tt_l1_ptr uint16_t* t1_base
) {
    volatile tt_l1_ptr uint32_t* p00 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t0_base);
    volatile tt_l1_ptr uint32_t* p01 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t0_base + 256u);
    volatile tt_l1_ptr uint32_t* p10 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t1_base);
    volatile tt_l1_ptr uint32_t* p11 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t1_base + 256u);
    #pragma GCC unroll 8
    for (uint32_t k = 0; k < 8u; k++) {
        p00[k] = 0u;
        p01[k] = 0u;
        p10[k] = 0u;
        p11[k] = 0u;
    }
}

static FORCE_INLINE void copy_pair_row_from_l1(
    const volatile tt_l1_ptr uint32_t* src_mask64,
    volatile tt_l1_ptr uint16_t* t0_base,
    volatile tt_l1_ptr uint16_t* t1_base
) {
    volatile tt_l1_ptr uint32_t* p00 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t0_base);
    volatile tt_l1_ptr uint32_t* p01 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t0_base + 256u);
    volatile tt_l1_ptr uint32_t* p10 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t1_base);
    volatile tt_l1_ptr uint32_t* p11 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t1_base + 256u);
    #pragma GCC unroll 8
    for (uint32_t k = 0; k < 8u; k++) {
        p00[k] = src_mask64[k];
        p01[k] = src_mask64[8u + k];
        p10[k] = src_mask64[16u + k];
        p11[k] = src_mask64[24u + k];
    }
}

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t MODE       = get_compile_time_arg_val(1);
    constexpr uint32_t B_ACT      = get_compile_time_arg_val(2);
    constexpr uint32_t M_PAD      = get_compile_time_arg_val(3);
    constexpr uint32_t VOCAB_SIZE = get_compile_time_arg_val(4);
    constexpr uint32_t MASK_ID    = get_compile_time_arg_val(5);
    constexpr uint32_t MAX_POS    = get_compile_time_arg_val(6);
    constexpr uint32_t IDS_BYTES  = get_compile_time_arg_val(7);
    constexpr uint32_t POS_BYTES  = get_compile_time_arg_val(8);

    constexpr auto codes_a   = TensorAccessorArgs<9>();
    constexpr auto scales_a  = TensorAccessorArgs<codes_a.next_compile_time_args_offset()>();
    constexpr auto lut_a     = TensorAccessorArgs<scales_a.next_compile_time_args_offset()>();
    constexpr auto costab_a  = TensorAccessorArgs<lut_a.next_compile_time_args_offset()>();
    constexpr auto sintab_a  = TensorAccessorArgs<costab_a.next_compile_time_args_offset()>();
    constexpr auto ids_a     = TensorAccessorArgs<sintab_a.next_compile_time_args_offset()>();
    constexpr auto pos_a     = TensorAccessorArgs<ids_a.next_compile_time_args_offset()>();
    constexpr auto out_emb_a = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto out_cos_a = TensorAccessorArgs<out_emb_a.next_compile_time_args_offset()>();
    constexpr auto out_sin_a = TensorAccessorArgs<out_cos_a.next_compile_time_args_offset()>();

    constexpr uint32_t M_VALID = B_ACT * DF_BLOCK;
    constexpr uint32_t NT_M    = M_PAD / 32u;

    const uint32_t core_idx = get_arg_val<uint32_t>(0);

    if constexpr (ROLE == 0) {
        // -----------------------------------------------------------------
        // BRISC: NVFP4 embed lookup via 4 KB L1 LUT -> full 2048B BF16 tiles
        // -----------------------------------------------------------------
        if (core_idx >= NC_EMB) return;

        const auto codesT   = TensorAccessor(codes_a,   get_common_arg_val<uint32_t>(0), CODES_ROW_BYTES);
        const auto scalesT  = TensorAccessor(scales_a,  get_common_arg_val<uint32_t>(1), SCALES_ROW_BYTES);
        const auto lutT     = TensorAccessor(lut_a,     get_common_arg_val<uint32_t>(2), 4096u);
        const auto idsT     = TensorAccessor(ids_a,     get_common_arg_val<uint32_t>(5), IDS_BYTES);
        const auto outEmbT  = TensorAccessor(out_emb_a, get_common_arg_val<uint32_t>(7), 2048u);

        const uint32_t lut_l1 = CircularBuffer(cb_lut).get_write_ptr();
        const uint32_t ids_l1 = CircularBuffer(cb_ids).get_write_ptr();
        const uint32_t rd_l1  = CircularBuffer(cb_rd).get_write_ptr();
        const uint32_t out_l1 = CircularBuffer(cb_out).get_write_ptr();

        // Issue LUT + token ID reads together
        noc_async_read(lutT.get_noc_addr(0), lut_l1, 4096u);
        noc_async_read(idsT.get_noc_addr(0), ids_l1, IDS_BYTES);

        const uint32_t t0        = core_idx * 2u;
        const uint32_t t1        = t0 + 1u;
        const uint32_t c_off     = core_idx * 32u;          // 0..3296
        const uint32_t c_aligned = c_off & ~63u;            // 64B-aligned DRAM read (Blackhole GDDR6)
        const uint32_t c_rel     = c_off & 63u;             // 0 or 32
        const uint32_t s_off     = core_idx * 4u;           // 0..412
        const uint32_t s_aligned = s_off & ~63u;            // 64B-aligned DRAM read, <= 384 (384+64=448)
        const uint32_t s_rel     = s_off & 63u;             // 0, 4, ..., 60

        // Pre-fetch DF_MASK_ID codes/scales in DRAFT mode (overlapped with LUT + ids reads)
        const uint32_t mask_c_l1    = rd_l1 + 4096u;
        const uint32_t mask_s_l1    = rd_l1 + 4160u;
        const uint32_t mask_bf16_l1 = rd_l1 + 4224u;  // 128 B (4 faces x 16 uint16 = 32 uint32)
        if constexpr (MODE == 1) {
            const uint32_t mid = (MASK_ID < VOCAB_SIZE) ? MASK_ID : 0u;
            noc_async_read(codesT.get_noc_addr(mid) + c_aligned, mask_c_l1, 64u);
            noc_async_read(scalesT.get_noc_addr(mid) + s_aligned, mask_s_l1, 64u);
        }
        noc_async_read_barrier();

        const volatile tt_l1_ptr uint16_t* lut_p = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(lut_l1);
        const volatile tt_l1_ptr uint32_t* ids_p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);

        // Decode DF_MASK_ID once into contiguous [4 faces x 16 uint16] L1 cache
        if constexpr (MODE == 1) {
            const volatile tt_l1_ptr uint8_t* mc = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(mask_c_l1 + c_rel);
            const volatile tt_l1_ptr uint8_t* ms = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(mask_s_l1 + s_rel);
            volatile tt_l1_ptr uint16_t* md = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask_bf16_l1);
            #pragma GCC unroll 4
            for (uint32_t q = 0; q < 4u; q++) {
                const uint32_t s_idx = static_cast<uint32_t>(ms[q]) << 3;
                volatile tt_l1_ptr uint16_t* dst = md + (q << 4);
                const volatile tt_l1_ptr uint8_t* cp = mc + (q << 3);
                #pragma GCC unroll 8
                for (uint32_t k = 0; k < 8u; k++) {
                    const uint8_t cb = cp[k];
                    const uint32_t n0 = cb & 0x0Fu;
                    const uint32_t n1 = (cb >> 4) & 0x0Fu;
                    uint16_t m0 = lut_p[s_idx | (n0 & 7u)];
                    uint16_t m1 = lut_p[s_idx | (n1 & 7u)];
                    if ((m0 & 0x7FFFu) == 0u) {
                        m0 = 0u;
                    } else if ((n0 & 8u) != 0u) {
                        m0 ^= 0x8000u;
                    }
                    if ((m1 & 0x7FFFu) == 0u) {
                        m1 = 0u;
                    } else if ((n1 & 8u) != 0u) {
                        m1 ^= 0x8000u;
                    }
                    dst[2u * k]      = m0;
                    dst[2u * k + 1u] = m1;
                }
            }
        }
        const volatile tt_l1_ptr uint32_t* mask_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mask_bf16_l1);

        for (uint32_t tm = 0; tm < NT_M; tm++) {
            const uint32_t row0 = tm * 32u;

            // 1. Issue all needed NVFP4 row reads for tile-row tm in flight at once
            uint32_t need_read = 0u;
            for (uint32_t r = 0; r < 32u; r++) {
                const uint32_t row = row0 + r;
                if (row >= M_VALID) break;
                if constexpr (MODE == 0) {
                    uint32_t tid = ids_p[row];
                    if (tid >= VOCAB_SIZE) tid = 0u;
                    const uint32_t slot_rd = rd_l1 + r * 128u;
                    noc_async_read(codesT.get_noc_addr(tid) + c_aligned, slot_rd, 64u);
                    noc_async_read(scalesT.get_noc_addr(tid) + s_aligned, slot_rd + 64u, 64u);
                    need_read = 1u;
                } else {
                    if ((row & 15u) == 0u) {
                        const uint32_t b = row >> 4;
                        uint32_t tid = ids_p[b];
                        if (tid >= VOCAB_SIZE) tid = 0u;
                        const uint32_t slot_rd = rd_l1 + r * 128u;
                        noc_async_read(codesT.get_noc_addr(tid) + c_aligned, slot_rd, 64u);
                        noc_async_read(scalesT.get_noc_addr(tid) + s_aligned, slot_rd + 64u, 64u);
                        need_read = 1u;
                    }
                }
            }
            if (need_read) {
                noc_async_read_barrier();
            }

            // Ensure ping-pong output slot is flushed before reusing it
            if (tm >= 2u) {
                noc_async_writes_flushed();
            }
            const uint32_t slot_out = out_l1 + (tm & 1u) * 4096u;
            volatile tt_l1_ptr uint16_t* tile0_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_out);
            volatile tt_l1_ptr uint16_t* tile1_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_out + 2048u);

            // 2. Pack all 32 rows into full 2048B tile0 & tile1 in L1
            for (uint32_t r = 0; r < 32u; r++) {
                const uint32_t row = row0 + r;
                const uint32_t f_off = ((r >> 4) * 512u) + ((r & 15u) * 16u);
                volatile tt_l1_ptr uint16_t* t0_b = tile0_u16 + f_off;
                volatile tt_l1_ptr uint16_t* t1_b = tile1_u16 + f_off;
                if (row >= M_VALID) {
                    zero_pair_row(t0_b, t1_b);
                } else if constexpr (MODE == 0) {
                    const uint32_t slot_rd = rd_l1 + r * 128u;
                    const volatile tt_l1_ptr uint8_t* rc = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(slot_rd + c_rel);
                    const volatile tt_l1_ptr uint8_t* rs = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(slot_rd + 64u + s_rel);
                    decode_pair_from_l1(lut_p, rc, rs, t0_b, t1_b);
                } else {
                    if ((row & 15u) == 0u) {
                        const uint32_t slot_rd = rd_l1 + r * 128u;
                        const volatile tt_l1_ptr uint8_t* rc = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(slot_rd + c_rel);
                        const volatile tt_l1_ptr uint8_t* rs = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(slot_rd + 64u + s_rel);
                        decode_pair_from_l1(lut_p, rc, rs, t0_b, t1_b);
                    } else {
                        copy_pair_row_from_l1(mask_u32, t0_b, t1_b);
                    }
                }
            }

            // 3. Emit 2 full 2048B DRAM tile writes
            const uint32_t dst_base = tm * NT_H;
            noc_async_write(slot_out,         outEmbT.get_noc_addr(dst_base + t0), 2048u);
            noc_async_write(slot_out + 2048u, outEmbT.get_noc_addr(dst_base + t1), 2048u);
        }
        noc_async_write_barrier();
    } else {
        // -----------------------------------------------------------------
        // NCRISC: Parallel RoPE cos/sin gather -> full 2048B BF16 tiles
        // -----------------------------------------------------------------
        constexpr uint32_t TOTAL_ROPE_TILES = NT_M * NT_ROPE;  // <= 32 for B <= 16
        if (core_idx >= TOTAL_ROPE_TILES) return;

        const auto cosTabT  = TensorAccessor(costab_a,  get_common_arg_val<uint32_t>(3), ROPE_ROW_BYTES);
        const auto sinTabT  = TensorAccessor(sintab_a,  get_common_arg_val<uint32_t>(4), ROPE_ROW_BYTES);
        const auto posT     = TensorAccessor(pos_a,     get_common_arg_val<uint32_t>(6), POS_BYTES);
        const auto outCosT  = TensorAccessor(out_cos_a, get_common_arg_val<uint32_t>(8), 2048u);
        const auto outSinT  = TensorAccessor(out_sin_a, get_common_arg_val<uint32_t>(9), 2048u);

        const uint32_t pos_l1   = CircularBuffer(cb_pos).get_write_ptr();
        const uint32_t r_rd_l1  = CircularBuffer(cb_r_rd).get_write_ptr();
        const uint32_t r_out_l1 = CircularBuffer(cb_r_out).get_write_ptr();

        noc_async_read(posT.get_noc_addr(0), pos_l1, POS_BYTES);
        noc_async_read_barrier();

        const volatile tt_l1_ptr int32_t* pos_p = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pos_l1);
        const uint32_t tm    = core_idx / NT_ROPE;
        const uint32_t tc    = core_idx % NT_ROPE;
        const uint32_t c_off = tc * 64u;  // 0, 64, 128, 192 (ALWAYS 64B aligned)
        const uint32_t row0  = tm * 32u;

        // Issue all 32 rows of cos + sin in flight together
        for (uint32_t r = 0; r < 32u; r++) {
            const uint32_t row = row0 + r;
            uint32_t p = 0u;
            if (row < M_VALID) {
                const uint32_t b = row >> 4;
                const uint32_t i = row & 15u;
                int32_t pb = pos_p[b];
                if (pb < 0) pb = 0;
                uint32_t pu = static_cast<uint32_t>(pb) + i;
                p = (pu < MAX_POS) ? pu : (MAX_POS - 1u);
            } else {
                // Match host _build_rope_torch: pad rows use pos = (row & 15) from stream pos 0
                p = row & 15u;
                if (p >= MAX_POS) p = 0u;
            }
            noc_async_read(cosTabT.get_noc_addr(p) + c_off, r_rd_l1 + r * 64u, 64u);
            noc_async_read(sinTabT.get_noc_addr(p) + c_off, r_rd_l1 + 2048u + r * 64u, 64u);
        }
        noc_async_read_barrier();

        // Pack 32 rows into TT-Metal BF16 tile layout (face0/face1 or face2/face3)
        volatile tt_l1_ptr uint32_t* cos_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r_out_l1);
        volatile tt_l1_ptr uint32_t* sin_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r_out_l1 + 2048u);
        const volatile tt_l1_ptr uint32_t* cos_src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(r_rd_l1);
        const volatile tt_l1_ptr uint32_t* sin_src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(r_rd_l1 + 2048u);

        for (uint32_t r = 0; r < 32u; r++) {
            const uint32_t f_off_u32 = ((r >> 4) * 256u) + ((r & 15u) * 8u);
            const volatile tt_l1_ptr uint32_t* cs = cos_src + r * 16u;
            const volatile tt_l1_ptr uint32_t* ss = sin_src + r * 16u;
            #pragma GCC unroll 8
            for (uint32_t k = 0; k < 8u; k++) {
                cos_out[f_off_u32 + k]        = cs[k];
                cos_out[f_off_u32 + 128u + k] = cs[8u + k];
                sin_out[f_off_u32 + k]        = ss[k];
                sin_out[f_off_u32 + 128u + k] = ss[8u + k];
            }
        }

        const uint32_t dst_tile = tm * NT_ROPE + tc;
        noc_async_write(r_out_l1,         outCosT.get_noc_addr(dst_tile), 2048u);
        noc_async_write(r_out_l1 + 2048u, outSinT.get_noc_addr(dst_tile), 2048u);
        noc_async_write_barrier();
    }
}
