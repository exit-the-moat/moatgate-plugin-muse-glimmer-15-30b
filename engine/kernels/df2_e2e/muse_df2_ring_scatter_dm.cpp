// SPDX-License-Identifier: Apache-2.0
// muse_df2_ring_scatter_dm.cpp: On-device DFlash2 context KV append into k_buf/v_buf ring (WINDOW=2048).
// Handles BOTH:
//   - VERIFY_MODE=1: qkv [1, 1, M_pad, qkv_loc] (B streams x 16 rows), reads pos_d [B] and keep_d [B],
//                    scatters r = 0..keep_d[b]-1 into (pos_d[b] + r) % 2048 (ZERO pollution of old ring!).
//   - VERIFY_MODE=0: qkv [1, 1, M_pad, qkv_loc] (single stream s_idx, N_VALID rows starting at START_POS),
//                    scatters i = 0..N_VALID-1 into (START_POS + i) % 2048!
//
// Core mapping: 2 * NKV_LOC cores (0..NKV_LOC-1 = K, NKV_LOC..2*NKV_LOC-1 = V).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_g = 3, cb_ones = 4, cb_v = 5, cb_wscr = 6, cb_out = 16;
constexpr uint32_t cb_pos = 7, cb_keep = 8;

static FORCE_INLINE uint32_t bf16_row_u16_off(uint32_t row, uint32_t fc) {
    return (row >> 4) * 512u + fc * 256u + (row & 15u) * 16u;
}

static FORCE_INLINE void bcast_row0_to_all32(uint32_t tile_addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < 16u; r++) {
        const uint32_t ro = r << 3;
        for (uint32_t w = 0; w < 8u; w++) {
            const uint32_t v0 = t[w];
            const uint32_t v1 = t[128u + w];
            if (r > 0u) { t[ro + w] = v0; t[128u + ro + w] = v1; }
            t[256u + ro + w] = v0;
            t[384u + ro + w] = v1;
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);
    constexpr uint32_t VERIFY_MODE = get_compile_time_arg_val(1);
    constexpr uint32_t B_ACT       = get_compile_time_arg_val(2);
    constexpr uint32_t DF_NH       = get_compile_time_arg_val(3);
    constexpr uint32_t DF_NKV      = get_compile_time_arg_val(4);
    constexpr uint32_t NT_M        = get_compile_time_arg_val(5);
    constexpr uint32_t KV_NT       = get_compile_time_arg_val(6); // 65
    constexpr uint32_t WINDOW      = get_compile_time_arg_val(7); // 2048
    constexpr uint32_t POS_B       = get_compile_time_arg_val(8);

    constexpr auto qkv_a  = TensorAccessorArgs<9>();
    constexpr auto cos_a  = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto kn_a   = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<kn_a.next_compile_time_args_offset()>();
    constexpr auto keep_a = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto kb_a   = TensorAccessorArgs<keep_a.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto vb_a   = TensorAccessorArgs<kb_a.next_compile_time_args_offset()>();

    constexpr uint32_t QKV_T = (DF_NH + 2u * DF_NKV) * 4u;
    const uint32_t cid = get_arg_val<uint32_t>(0);
    const bool is_k = (cid < DF_NKV);
    const uint32_t h = is_k ? cid : (cid - DF_NKV);
    const uint32_t qkv_col_t = (is_k ? (DF_NH + h) : (DF_NH + DF_NKV + h)) * 4u;

    if constexpr (ROLE == 0) {
        const auto qkv = TensorAccessor(qkv_a, get_common_arg_val<uint32_t>(0), 2048u);
        if (!is_k) {
            CircularBuffer cv(cb_v);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                cv.reserve_back(4);
                const uint32_t p = cv.get_write_ptr();
                const uint32_t base = tm * QKV_T + qkv_col_t;
                for (uint32_t c = 0; c < 4u; c++) noc_async_read(qkv.get_noc_addr(base + c), p + c * 2048u, 2048u);
                noc_async_read_barrier();
                cv.push_back(4);
            }
            return;
        }
        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), 2048u);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), 2048u);
        const auto kn_t  = TensorAccessor(kn_a,  get_common_arg_val<uint32_t>(3), 2048u);
        CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), cg(cb_g), c1(cb_ones);

        cg.reserve_back(4);
        c1.reserve_back(1);
        const uint32_t pg = cg.get_write_ptr();
        for (uint32_t c = 0; c < 4u; c++) noc_async_read(kn_t.get_noc_addr(c), pg + c * 2048u, 2048u);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c1.get_write_ptr());
        for (uint32_t w = 0; w < 512u; w++) o32[w] = 0x3C003C00u;
        c1.push_back(1);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t c = 0; c < 4u; c++) bcast_row0_to_all32(pg + c * 2048u);
        cg.push_back(4);

        for (uint32_t tm = 0; tm < NT_M; tm++) {
            cx.reserve_back(4); cc.reserve_back(4); cs.reserve_back(4);
            const uint32_t px = cx.get_write_ptr();
            const uint32_t pc = cc.get_write_ptr();
            const uint32_t ps = cs.get_write_ptr();
            const uint32_t base = tm * QKV_T + qkv_col_t;
            const uint32_t cs0 = tm * 4u;
            for (uint32_t c = 0; c < 4u; c++) {
                noc_async_read(qkv.get_noc_addr(base + c), px + c * 2048u, 2048u);
                noc_async_read(cos_t.get_noc_addr(cs0 + c), pc + c * 2048u, 2048u);
                noc_async_read(sin_t.get_noc_addr(cs0 + c), ps + c * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cx.push_back(4); cc.push_back(4); cs.push_back(4);
        }
    } else {
        const auto kv = TensorAccessor(kb_a, get_common_arg_val<uint32_t>(is_k ? 6 : 7), 2048u);
        const uint32_t scr = CircularBuffer(cb_wscr).get_write_ptr();
        CircularBuffer cin(is_k ? cb_out : cb_v);

        if constexpr (VERIFY_MODE != 0u) {
            const auto posT  = TensorAccessor(pos_a,  get_common_arg_val<uint32_t>(4), POS_B);
            const auto keepT = TensorAccessor(keep_a, get_common_arg_val<uint32_t>(5), POS_B);
            const uint32_t pos_buf  = CircularBuffer(cb_pos).get_write_ptr();
            const uint32_t keep_buf = CircularBuffer(cb_keep).get_write_ptr();
            noc_async_read(posT.get_noc_addr(0u), pos_buf, POS_B);
            noc_async_read(keepT.get_noc_addr(0u), keep_buf, POS_B);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint32_t* pos_arr  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_buf);
            const volatile tt_l1_ptr uint32_t* keep_arr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(keep_buf);

            for (uint32_t tm = 0; tm < NT_M; tm++) {
                cin.wait_front(4);
                invalidate_l1_cache();
                const uint32_t src_base = cin.get_read_ptr();
                for (uint32_t s = 0; s < 2u; s++) {
                    const uint32_t b = tm * 2u + s;
                    if (b >= B_ACT) continue;
                    const uint32_t p0 = pos_arr[b];
                    const uint32_t kp = keep_arr[b];
                    if (kp == 0u) continue;
                    const uint32_t kp_c = kp > 16u ? 16u : kp;
                    // At most 2 distinct 32-row tile indices inside [0..63]
                    uint32_t g_tr[2] = {0u, 0u};
                    uint32_t n_grp = 0u;
                    for (uint32_t r = 0; r < kp_c; r++) {
                        const uint32_t tr = ((p0 + r) % WINDOW) >> 5;
                        if (n_grp == 0u || g_tr[0] != tr) {
                            if (n_grp < 2u) g_tr[n_grp++] = tr;
                        }
                    }
                    for (uint32_t g = 0; g < n_grp; g++) {
                        const uint32_t tr = g_tr[g];
                        const uint32_t dst_t0 = ((b * DF_NKV + h) * KV_NT + tr) * 4u;
                        for (uint32_t c = 0; c < 4u; c++) noc_async_read(kv.get_noc_addr(dst_t0 + c), scr + c * 2048u, 2048u);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        for (uint32_t r = 0; r < kp_c; r++) {
                            const uint32_t slot = (p0 + r) % WINDOW;
                            if ((slot >> 5) != tr) continue;
                            const uint32_t sr_row = s * 16u + r;
                            const uint32_t dr_row = slot & 31u;
                            for (uint32_t c = 0; c < 4u; c++) {
                                const volatile tt_l1_ptr uint16_t* st16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src_base + c * 2048u);
                                volatile tt_l1_ptr uint16_t* dt16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + c * 2048u);
                                for (uint32_t fc = 0; fc < 2u; fc++) {
                                    const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(sr_row, fc);
                                    volatile tt_l1_ptr uint16_t* dr = dt16 + bf16_row_u16_off(dr_row, fc);
                                    #pragma GCC unroll 8
                                    for (uint32_t i = 0; i < 16u; i++) dr[i] = sr[i];
                                }
                            }
                        }
                        asm volatile("fence" ::: "memory");
                        for (uint32_t c = 0; c < 4u; c++) noc_async_write(scr + c * 2048u, kv.get_noc_addr(dst_t0 + c), 2048u);
                        noc_async_write_barrier();
                    }
                }
                cin.pop_front(4);
            }
        } else {
            // Prefill mode: single stream `stream_idx = common[8]`, `start_pos = common[9]`, `n_valid = common[10]`
            const uint32_t stream_idx = get_common_arg_val<uint32_t>(8);
            const uint32_t start_pos  = get_common_arg_val<uint32_t>(9);
            const uint32_t n_valid    = get_common_arg_val<uint32_t>(10);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                cin.wait_front(4);
                invalidate_l1_cache();
                const uint32_t src_base = cin.get_read_ptr();
                const uint32_t row0 = tm * 32u;
                if (row0 < n_valid) {
                    const uint32_t cnt = (n_valid - row0 > 32u) ? 32u : (n_valid - row0);
                    // Collect up to 2 distinct tile rows in [0..63]
                    uint32_t g_tr[2] = {0u, 0u};
                    uint32_t n_grp = 0u;
                    for (uint32_t r = 0; r < cnt; r++) {
                        const uint32_t tr = ((start_pos + row0 + r) % WINDOW) >> 5;
                        if (n_grp == 0u || (g_tr[0] != tr && (n_grp < 2u))) {
                            if (n_grp == 0u || g_tr[0] != tr) g_tr[n_grp++] = tr;
                        }
                    }
                    for (uint32_t g = 0; g < n_grp; g++) {
                        const uint32_t tr = g_tr[g];
                        const uint32_t dst_t0 = ((stream_idx * DF_NKV + h) * KV_NT + tr) * 4u;
                        const bool full_tile = (cnt == 32u && n_grp == 1u);
                        if (!full_tile) {
                            for (uint32_t c = 0; c < 4u; c++) noc_async_read(kv.get_noc_addr(dst_t0 + c), scr + c * 2048u, 2048u);
                            noc_async_read_barrier();
                            invalidate_l1_cache();
                        }
                        for (uint32_t r = 0; r < cnt; r++) {
                            const uint32_t slot = (start_pos + row0 + r) % WINDOW;
                            if ((slot >> 5) != tr) continue;
                            const uint32_t dr_row = slot & 31u;
                            for (uint32_t c = 0; c < 4u; c++) {
                                const volatile tt_l1_ptr uint16_t* st16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src_base + c * 2048u);
                                volatile tt_l1_ptr uint16_t* dt16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + c * 2048u);
                                for (uint32_t fc = 0; fc < 2u; fc++) {
                                    const volatile tt_l1_ptr uint16_t* sr = st16 + bf16_row_u16_off(r, fc);
                                    volatile tt_l1_ptr uint16_t* dr = dt16 + bf16_row_u16_off(dr_row, fc);
                                    #pragma GCC unroll 8
                                    for (uint32_t i = 0; i < 16u; i++) dr[i] = sr[i];
                                }
                            }
                        }
                        asm volatile("fence" ::: "memory");
                        for (uint32_t c = 0; c < 4u; c++) noc_async_write(scr + c * 2048u, kv.get_noc_addr(dst_t0 + c), 2048u);
                        noc_async_write_barrier();
                    }
                }
                cin.pop_front(4);
            }
        }
    }
}
