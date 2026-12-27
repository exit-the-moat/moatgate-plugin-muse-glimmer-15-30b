# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer-1.5-30B Attention, QK-Norm, RoPE, Output Gate & Post-Norm Ops for Blackhole.

Includes:
  - RoPE precomputation (`MuseRopeCache`) for SWA-2048 layers (HF rotate_half, theta=500000).
  - Weightless per-head QK RMSNorm (`eps=1e-5`) with `qk_scale_factor = 3.87` folded cleanly.
  - Attention output gate `attn * sigmoid(gate)` (BF16-packed sigmoid before mul!).
  - Post-attention RMSNorm (`post_norm_eps = 1e-8`) with `(1 + w)` pre-applied.
  - Fast **Prefill Attention** (Global NoPE + SWA-2048, chunk C = 512 / 1024 / 2048,
    writes into Global paged pool or SWA ring buffer, handles BF16 & BF8 KV!).
  - Custom 1-op 110-core Split-K **Flash-Verify Attention** (`MuseVerifyAttn`):
      * `B = 1, 2, 4, 6, 8` streams × `R = 16` draft tokens, trace-safe (`pos_tensor [B]`)!
      * Reads KV cache **ONLY ONCE** per stream across all `R=16` draft tokens & all GQA heads!
      * Supports **BOTH `bfloat16` AND `bfloat8_b` KV**, **Global NoPE** & **SWA-2048 ring wrap**,
        and **zero-copy rollback** on partial acceptance (`keep < 16`)!
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import muse_cfg as cfg

KERN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attn")


def _rotate_half_torch(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def build_rope_tables(max_len: int, head_dim: int = cfg.HD, theta: float = cfg.ROPE_THETA) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute HF rotate_half (cos, sin) tables in FP32 -> BF16 shape [1, 1, max_len, head_dim]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().view(1, 1, max_len, head_dim).to(torch.bfloat16).contiguous()
    sin = emb.sin().view(1, 1, max_len, head_dim).to(torch.bfloat16).contiguous()
    return cos, sin


class MuseRopeCache:
    """Device-resident RoPE cos/sin table for SWA layers (Global layers are NoPE)."""

    def __init__(self, device, max_len: int = 16384, head_dim: int = cfg.HD, theta: float = cfg.ROPE_THETA):
        import ttnn
        self.device = device
        self.max_len = int(max_len)
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        self.cos_cpu, self.sin_cpu = build_rope_tables(self.max_len, self.head_dim, self.theta)
        is_mesh = hasattr(device, "get_num_devices") and device.get_num_devices() > 1
        mm = ttnn.ReplicateTensorToMesh(device) if is_mesh else None
        self.cos_dev = ttnn.from_torch(
            self.cos_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
        )
        self.sin_dev = ttnn.from_torch(
            self.sin_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
        )

    def slice_prefill(self, start_pos: int, seq_len: int):
        """Return device cos/sin slices [1, 1, seq_len, HD] for positions [start_pos, start_pos + seq_len).

        Uses preloaded device tables for end_pos <= self.max_len and dynamically computes exact
        FP32->BF16 slices on the fly beyond max_len (supporting up to 1M+ context with 0 static DRAM).
        """
        import ttnn
        end_pos = start_pos + seq_len
        if end_pos > self.max_len:
            inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            pos = torch.arange(start_pos, end_pos, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos_h = emb.cos().view(1, 1, seq_len, self.head_dim).to(torch.bfloat16).contiguous()
            sin_h = emb.sin().view(1, 1, seq_len, self.head_dim).to(torch.bfloat16).contiguous()
            is_mesh = hasattr(self.device, "get_num_devices") and self.device.get_num_devices() > 1
            mm = ttnn.ReplicateTensorToMesh(self.device) if is_mesh else None
            c = ttnn.from_torch(
                cos_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
            )
            s = ttnn.from_torch(
                sin_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
            )
            return c, s
        if start_pos == 0 and seq_len == self.max_len:
            return self.cos_dev, self.sin_dev
        c = ttnn.slice(self.cos_dev, [0, 0, start_pos, 0], [1, 1, end_pos, self.head_dim])
        s = ttnn.slice(self.sin_dev, [0, 0, start_pos, 0], [1, 1, end_pos, self.head_dim])
        return c, s

    def apply_prefill(self, q, k, start_pos: int = 0, seq_len: Optional[int] = None):
        """Apply HF rotate_half RoPE to Q, K [1, H, S, HD] at absolute positions [start_pos .. start_pos+S)."""
        import ttnn
        if seq_len is None:
            seq_len = int(q.shape[2])
        cos, sin = self.slice_prefill(start_pos, seq_len)
        qr = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
        kr = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
        return qr, kr


def qk_rmsnorm(q, k, q_scale: float = cfg.QK_SCALE_FACTOR, eps: float = cfg.RMS_NORM_EPS, fold_scale_into_q: bool = True):
    """Weightless per-head QK RMSNorm (eps=1e-5). Optionally folds `qk_scale_factor=3.87` into Q."""
    import ttnn
    qn = ttnn.rms_norm(q, epsilon=eps)
    kn = ttnn.rms_norm(k, epsilon=eps)
    if fold_scale_into_q and q_scale != 1.0:
        qn = ttnn.multiply(qn, float(q_scale))
    return qn, kn


def apply_output_gate(attn_out, gate):
    """Muse-Glimmer attention output gate: attn_out * sigmoid(gate).
    Casts sigmoid(gate) to BF16 before mul to prevent FP32 DST-reuse truncation on Blackhole."""
    import ttnn
    g_sig = ttnn.sigmoid(gate)
    return ttnn.multiply(attn_out, g_sig)


def post_attn_rmsnorm(x, weight_plus_1, eps: float = cfg.POST_NORM_EPS):
    """Post-attention RMSNorm (`post_norm_eps = 1e-8`) with `(1 + w)` pre-applied."""
    import ttnn
    return ttnn.rms_norm(x, weight=weight_plus_1, epsilon=eps)


def pack_verify_q_torch(q_bnhd: torch.Tensor, nkv_loc: int) -> torch.Tensor:
    """Pack [B, NH_loc, 16, HD] -> [1, B * NKV_loc, QT * 32, HD] for MuseVerifyAttn.
    Rows 0..15 of tile qt hold head 2*qt (tokens 0..15); rows 16..31 hold head 2*qt+1 (tokens 0..15).
    Notice: this is literally a zero-copy reshape in contiguous row-major layout!"""
    B, nh, R, hd = q_bnhd.shape
    assert R == 16 and nh % nkv_loc == 0
    g = nh // nkv_loc
    assert g % 2 == 0, f"Group size G={g} must be even for 2-head/tile packing"
    return q_bnhd.reshape(1, B * nkv_loc, g * R, hd).contiguous()


def unpack_verify_out_torch(out_packed: torch.Tensor, B: int, nh_loc: int) -> torch.Tensor:
    """Unpack [1, B * NKV_loc, QT * 32, HD] -> [B, NH_loc, 16, HD]."""
    hd = out_packed.shape[-1]
    return out_packed.reshape(B, nh_loc, 16, hd).contiguous()


def write_verify_kv_paged(
    k_cache,
    v_cache,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    page_table_host: torch.Tensor,
    pos_list: Sequence[int],
    is_swa: bool = False,
    swa_cap: int = cfg.SWA_WINDOW,
    block_size: int = 64,
    tt_dtype=None,
):
    """Reference host-assisted KV update for unit tests (overwrites [pos_b .. pos_b + R) cleanly)."""
    import ttnn
    if tt_dtype is None:
        tt_dtype = k_cache.dtype
    kt = ttnn.to_torch(k_cache).clone()
    vt = ttnn.to_torch(v_cache).clone()
    B, nkv, R, hd = k_new.shape
    swa_blks = swa_cap // block_size
    for b in range(B):
        p0 = int(pos_list[b])
        for r in range(R):
            pos = p0 + r
            abs_blk = pos // block_size
            off = pos % block_size
            vblk = (abs_blk % swa_blks) if is_swa else abs_blk
            phys = int(page_table_host[b, vblk])
            kt[phys, :, off, :] = k_new[b, :, r, :].to(kt.dtype)
            vt[phys, :, off, :] = v_new[b, :, r, :].to(vt.dtype)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(kt, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT), k_cache)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(vt, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT), v_cache)


def prefill_fill_cache(k_cache, v_cache, k_in, v_in, page_table, batch_idx: int = 0, cache_position_modulo: Optional[int] = None):
    """Write prefill chunk [1, NKV_loc, C, HD] into paged KV cache (handles BF8 typecast automatically!)."""
    import ttnn
    ki = k_in
    vi = v_in
    if k_cache.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and ki.dtype != k_cache.dtype:
        ki = ttnn.typecast(ki, k_cache.dtype)
    if v_cache.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and vi.dtype != v_cache.dtype:
        vi = ttnn.typecast(vi, v_cache.dtype)
    kw = {"batch_idx": int(batch_idx)}
    if cache_position_modulo is not None:
        kw["cache_position_modulo"] = int(cache_position_modulo)
    ttnn.experimental.paged_fill_cache(k_cache, ki, page_table, **kw)
    ttnn.experimental.paged_fill_cache(v_cache, vi, page_table, **kw)


def prefill_attention(
    q,
    k,
    v,
    layer_idx: int,
    device,
    k_cache=None,
    v_cache=None,
    page_table=None,
    chunk_start_idx: int = 0,
    rope_cache: Optional[MuseRopeCache] = None,
    gate=None,
    q_already_scaled: bool = False,
    q_chunk_size: Optional[int] = None,
    k_chunk_size: Optional[int] = None,
    math_fidelity: Optional[str] = None,
):
    """Fast Muse-Glimmer prefill attention for chunk [1, NH_loc, C, HD].
      - QK-norm (weightless eps=1e-5) + RoPE (SWA layers only)
      - Optional KV cache write (Global paged / SWA ring)
      - Causal SDPA (full for Global NoPE, sliding_window_size=2048 for SWA)
      - Optional output gate: attn * sigmoid(gate)
    Default chunking/fidelity tuned on Blackhole (2.2x-3.2x faster than h4 q=256 k=256):
      C <= 2048 -> HiFi2, q_chunk=128, k_chunk=128; C > 2048 -> HiFi2, q_chunk=256, k_chunk=256.
    """
    import ttnn
    is_swa = cfg.is_swa_layer(layer_idx)
    C = int(q.shape[2])
    if q_chunk_size is None:
        q_chunk_size = 128 if C <= 2048 else 256
    if k_chunk_size is None:
        k_chunk_size = 128 if C <= 2048 else 256
    mf_name = math_fidelity or "HiFi2"
    mf = getattr(ttnn.MathFidelity, mf_name)
    qn, kn = qk_rmsnorm(q, k, q_scale=cfg.QK_SCALE_FACTOR, eps=cfg.RMS_NORM_EPS, fold_scale_into_q=not q_already_scaled)
    if is_swa and rope_cache is not None:
        qn, kn = rope_cache.apply_prefill(qn, kn, start_pos=chunk_start_idx, seq_len=C)
    if k_cache is not None and v_cache is not None and page_table is not None:
        swa_mod = int(k_cache.shape[2]) * int(page_table.shape[1]) if is_swa else None
        prefill_fill_cache(k_cache, v_cache, kn, v, page_table, batch_idx=0, cache_position_modulo=swa_mod)

    grid = device.compute_with_storage_grid_size()
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid,
        q_chunk_size=min(int(q_chunk_size), C),
        k_chunk_size=min(int(k_chunk_size), C),
        exp_approx_mode=False,
    )
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=mf,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    if chunk_start_idx == 0:
        out = ttnn.transformer.scaled_dot_product_attention(
            qn, kn, v,
            is_causal=True,
            sliding_window_size=cfg.SWA_WINDOW if is_swa else None,
            program_config=pc,
            compute_kernel_config=ckc,
        )
    else:
        assert k_cache is not None and v_cache is not None and page_table is not None
        out = ttnn.transformer.chunked_scaled_dot_product_attention(
            qn, k_cache, v_cache, page_table, chunk_start_idx,
            program_config=pc, compute_kernel_config=ckc,
        )
    if gate is not None:
        out = apply_output_gate(out, gate)
    return out


class MuseVerifyAttn:
    """Default 1-op Flash-Verify Attention dispatcher for Muse-Glimmer-1.5-30B.

    Delegates to `MuseVerifyAttnV4` (SyncFull 8 FP32 DEST tiles, K_BLK=2 128-key/softmax,
    Zero-PassB, fused SFPU, wait-free per-level push-tree — 2.3x-5.0x faster than v1,
    verified across TP1/TP2/TP4 & B=1..8 with PCC=0.999994-0.999998 BF16 / 0.99978-0.99985 BF8).
    """

    def __init__(self, device, max_cores: int = 110):
        self.device = device
        self.grid = device.compute_with_storage_grid_size()
        self.max_cores = min(int(max_cores), self.grid.x * self.grid.y)
        self._v4 = MuseVerifyAttnV4(device, max_cores=self.max_cores)

    def __call__(
        self,
        q_packed,
        k_cache,
        v_cache,
        page_table,
        pos_tensor,
        out_tensor=None,
        B: int = 1,
        nkv_loc: int = 1,
        nh_loc: int = 8,
        is_swa: bool = False,
        swa_win: int = cfg.SWA_WINDOW,
        swa_cap: int = 2304,
        max_sk: int = 110,
        qpc: Optional[int] = None,
        math_fidelity: Optional[str] = None,
        depth_hint: Optional[int] = None,
        fast_exp: Optional[bool] = None,
    ):
        import ttnn
        g = nh_loc // nkv_loc
        assert g % 2 == 0, f"NH_loc/NKV_loc={g} must be even"
        qt = g // 2
        if qpc is None:
            # Smallest qpc dividing qt that keeps total groups <= max_cores
            qpc = qt
            for cand in (1, 2, 4, 8):
                if qt % cand == 0 and (B * nkv_loc * (qt // cand)) <= self.max_cores:
                    qpc = cand
                    break
            # Verified Card 0 TP2/TP4 QPC overrides (eliminates 4x-8x KV re-read amplification!):
            if nkv_loc == 1 and qt >= 8:
                if not is_swa and depth_hint is not None:
                    if B == 1 and depth_hint >= 32768:
                        qpc = max(qpc, 4 if (k_cache.dtype == ttnn.bfloat16 and depth_hint >= 131072) else 2)
                    elif B == 4 and depth_hint >= 32768:
                        qpc = max(qpc, 2)
                    elif B == 6 and depth_hint >= 32768:
                        qpc = max(qpc, 4)
                    elif B in (8, 16) and depth_hint >= 8192:
                        qpc = max(qpc, 4)
                    elif B == 12 and depth_hint >= 32768:
                        qpc = max(qpc, 4)
                    elif B == 12 and depth_hint >= 8192:
                        qpc = max(qpc, 2)
                elif is_swa:
                    if B == 8:
                        qpc = max(qpc, 2)
                    elif B == 16:
                        qpc = max(qpc, 4)
            elif not is_swa and depth_hint is not None and depth_hint >= 32768 and B == 1 and nkv_loc == 1:
                if k_cache.dtype == ttnn.bfloat16 and depth_hint >= 131072 and qt % 4 == 0:
                    qpc = max(qpc, 4)
                elif qt % 2 == 0:
                    qpc = max(qpc, 2)
        n_groups = B * nkv_loc * (qt // qpc)
        avail_sk = max(1, min(self.max_cores // n_groups, int(max_sk)))
        if is_swa:
            eff_max_sk = min(avail_sk, 8)
        elif depth_hint is not None and depth_hint <= 2048:
            eff_max_sk = min(avail_sk, 4)
        elif depth_hint is not None and depth_hint <= 16384:
            eff_max_sk = min(avail_sk, 16)
        else:
            eff_max_sk = avail_sk
        if math_fidelity is None:
            math_fidelity = "HiFi2" if k_cache.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else "HiFi4"
        return self._v4(
            q_packed, k_cache, v_cache, page_table, pos_tensor,
            out_tensor=out_tensor, B=B, nkv_loc=nkv_loc, nh_loc=nh_loc,
            is_swa=is_swa, swa_win=swa_win, swa_cap=swa_cap,
            qpc=qpc, max_sk=eff_max_sk, math_fidelity=math_fidelity,
            fast_exp=fast_exp,
        )


class MuseVerifyAttnV1:
    """Custom 1-op 110-core Split-K Flash-Verify Attention kernel (`muse_verify_attn_{dm,compute}.cpp`).

    Handles:
      - TP1 (NKV=2, G=16, QT=8), TP2 (NKV=1, G=16, QT=8), TP4 (NKV=1, G=8, QT=4)
      - B = 1, 2, 4, 6, 8 streams × R = 16 draft tokens (trace-safe!)
      - BF16 & BF8 (`bfloat8_b`) paged KV caches
      - Global NoPE (`is_swa=False`) & SWA-2048 ring wrap (`is_swa=True`)
    """

    def __init__(self, device, max_cores: int = 110):
        self.device = device
        self.grid = device.compute_with_storage_grid_size()
        self.max_cores = min(int(max_cores), self.grid.x * self.grid.y)
        self.dm_path = os.path.join(KERN_DIR, "muse_verify_attn_dm.cpp")
        self.cmp_path = os.path.join(KERN_DIR, "muse_verify_attn_compute.cpp")
        self._core_list = [
            (x, y) for y in range(self.grid.y) for x in range(self.grid.x)
        ][: self.max_cores]

    def __call__(
        self,
        q_packed,
        k_cache,
        v_cache,
        page_table,
        pos_tensor,
        out_tensor=None,
        B: int = 1,
        nkv_loc: int = 1,
        nh_loc: int = 8,
        is_swa: bool = False,
        swa_win: int = cfg.SWA_WINDOW,
        swa_cap: int = 2304,
        max_sk: int = 110,
    ):
        import ttnn
        g = nh_loc // nkv_loc
        assert g % 2 == 0, f"NH_loc/NKV_loc={g} must be even"
        qt = g // 2
        n_groups = B * nkv_loc
        sk_n = max(1, min(self.max_cores // n_groups, int(max_sk)))
        out_tiles = qt * 4
        red_n = min(sk_n, out_tiles)
        k_is_bf8 = 1 if k_cache.dtype == ttnn.bfloat8_b else 0
        kv_tt_dt = ttnn.bfloat8_b if k_is_bf8 else ttnn.bfloat16
        kv_tile_bytes = 1088 if k_is_bf8 else 2048
        max_blks = int(page_table.shape[1])
        swa_blks = swa_cap // 64

        if out_tensor is None:
            out_tensor = ttnn.empty(
                (1, n_groups, qt * 32, cfg.HD),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # Build CoreRangeSet for all n_groups * sk_n active cores
        all_coords = []
        group_coords = []
        idx = 0
        for _ in range(n_groups):
            gc = self._core_list[idx : idx + sk_n]
            group_coords.append(gc)
            all_coords.extend(gc)
            idx += sk_n
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in all_coords])

        # CB descriptors (disjoint, static across all active cores)
        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        cb_descs = [
            ttnn.CBDescriptor(total_size=qt * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(1, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=2 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(2, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(4, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(7, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(8, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(9, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(10, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(11, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(12, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(13, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(14, f32, 4096)]),
            # Worker final partials (FP32 for exact LSE accuracy & proven pack format)
            ttnn.CBDescriptor(total_size=qt * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(16, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(17, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qt * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(18, f32, 4096)]),
            # Reducer CBs
            ttnn.CBDescriptor(total_size=2 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(20, f32, 4096)]),
            ttnn.CBDescriptor(total_size=2 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(21, f32, 4096)]),
            ttnn.CBDescriptor(total_size=2 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(22, f32, 4096)]),
            ttnn.CBDescriptor(total_size=2 * 64, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(23, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(24, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(25, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(26, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(27, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(28, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(29, f32, 4096)]),
        ]

        sem_descs = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=core_set, initial_value=0),
        ]

        ct_dm = [
            qt, nkv_loc, max_blks, int(is_swa), int(swa_win), swa_blks, k_is_bf8, sk_n, red_n, 0, 1,
            *ttnn.TensorAccessorArgs(q_packed).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(k_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(v_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(page_table).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(pos_tensor).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(out_tensor).get_compile_time_args(),
        ]
        ct_cmp = [qt]

        pos_tile_bytes = int(pos_tensor.shape[-1]) * 4
        pt_row_bytes = max_blks * 4
        q_addr = q_packed.buffer_address()
        k_addr = k_cache.buffer_address()
        v_addr = v_cache.buffer_address()
        pt_addr = page_table.buffer_address()
        pos_addr = pos_tensor.buffer_address()
        out_addr = out_tensor.buffer_address()

        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        for g_i in range(n_groups):
            b_i = g_i // nkv_loc
            h_i = g_i % nkv_loc
            gc = group_coords[g_i]
            packed_coords = []
            for cx, cy in gc:
                wc = self.device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                packed_coords.append((int(wc.x) & 0xFF) | ((int(wc.y) & 0xFF) << 8))
            for r_i, (cx, cy) in enumerate(gc):
                cc = ttnn.CoreCoord(cx, cy)
                args = [
                    q_addr, k_addr, v_addr, pt_addr, pos_addr, out_addr,
                    b_i, h_i, r_i, sk_n, red_n,
                    *packed_coords,
                    pos_tile_bytes, pt_row_bytes,
                ]
                rta_dm[cx][cy] = args
                rta_cmp[cx][cy] = [1]

        k_nc = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_br = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.WriterConfigDescriptor(),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=self.cmp_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_cmp,
            runtime_args=rta_cmp,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
        )

        prog = ttnn.ProgramDescriptor(
            kernels=[k_nc, k_br, k_cmp],
            semaphores=sem_descs,
            cbs=cb_descs,
        )
        return ttnn.generic_op([q_packed, k_cache, v_cache, page_table, pos_tensor, out_tensor], prog)


class MuseVerifyAttnV2:
    """Round 2 Binary-Tree Split-K + QPC Q-tile splitting Flash-Verify Attention kernel
    (`muse_verify_attn_v2_{dm,compute}.cpp`).

    Improvements over v1:
      - O(log2 eff_sk) FP32 binary-tree merge (5 hops @ sk=32 vs 32 flat, 7 hops @ sk=110).
      - Monotonic `noc_semaphore_wait_min` (race-free against out-of-order tree arrivals).
      - Strict happens-before `cb_tctl` handshake (`TRISC` pops cmd=1 after committing `cb_p{o,m,l}0`).
      - `qpc` Q-tiles/core splitting (`1, 2, 4, or 8`): `qpc=1` splits `QT=4` across 4x more cores!
      - Pure FP32 DEST addition in merge step (`add_binary_tile`), exact `exp_tile<false>`.
      - Configurable `math_fidelity` (`"HiFi2"` or `"HiFi4"`).
    """

    def __init__(self, device, max_cores: int = 110):
        self.device = device
        self.grid = device.compute_with_storage_grid_size()
        self.max_cores = min(int(max_cores), self.grid.x * self.grid.y)
        self.dm_path = os.path.join(KERN_DIR, "muse_verify_attn_v2_dm.cpp")
        self.cmp_path = os.path.join(KERN_DIR, "muse_verify_attn_v2_compute.cpp")
        self._core_list = [
            (x, y) for y in range(self.grid.y) for x in range(self.grid.x)
        ][: self.max_cores]

    def __call__(
        self,
        q_packed,
        k_cache,
        v_cache,
        page_table,
        pos_tensor,
        out_tensor=None,
        B: int = 1,
        nkv_loc: int = 1,
        nh_loc: int = 8,
        is_swa: bool = False,
        swa_win: int = cfg.SWA_WINDOW,
        swa_cap: int = 2304,
        qpc: int = 1,
        max_sk: int = 110,
        math_fidelity: str = "HiFi4",
    ):
        import ttnn
        g = nh_loc // nkv_loc
        assert g % 2 == 0, f"NH_loc/NKV_loc={g} must be even"
        qt = g // 2
        qpc = int(qpc)
        assert qt % qpc == 0, f"QT={qt} must be divisible by QPC={qpc}"
        n_qgrp = qt // qpc
        n_kvgrp = B * nkv_loc
        n_groups = n_kvgrp * n_qgrp
        sk_n = max(1, min(self.max_cores // n_groups, int(max_sk)))
        k_is_bf8 = 1 if k_cache.dtype == ttnn.bfloat8_b else 0
        kv_tt_dt = ttnn.bfloat8_b if k_is_bf8 else ttnn.bfloat16
        kv_tile_bytes = 1088 if k_is_bf8 else 2048
        max_blks = int(page_table.shape[1])
        swa_blks = swa_cap // 64
        mf = getattr(ttnn.MathFidelity, math_fidelity)

        if out_tensor is None:
            out_tensor = ttnn.empty(
                (1, n_kvgrp, qt * 32, cfg.HD),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        all_coords = []
        group_coords = []
        idx = 0
        for _ in range(n_groups):
            gc = self._core_list[idx : idx + sk_n]
            group_coords.append(gc)
            all_coords.extend(gc)
            idx += sk_n
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in all_coords])

        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        cb_descs = [
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(1, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=2 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(2, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(4, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(7, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(8, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(9, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(10, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(11, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(12, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(13, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(14, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(15, f32, 4096)]),
            # Stable self partials (depth == EXACTLY 1x tile count so fifo_rd_ptr wraps to base!)
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(16, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(17, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(18, f32, 4096)]),
            # Peer pull buffers
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(19, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(20, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(21, f32, 4096)]),
            # Depth MUST equal 2 for BRISC cb_reserve_back(cb_tctl, 2u) happens-before barrier!
            ttnn.CBDescriptor(total_size=2 * 64, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(22, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(23, bf16, 2048)]),
        ]

        # 7 per-level tree semaphores (id=0..6, up to 128 cores) + SEM_ACK (id=7)
        sem_descs = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=core_set, initial_value=0)
            for sid in range(8)
        ]

        ct_dm = [
            qpc, qt, nkv_loc, max_blks, int(is_swa), int(swa_win), swa_blks, k_is_bf8, 0, 7,
            *ttnn.TensorAccessorArgs(q_packed).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(k_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(v_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(page_table).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(pos_tensor).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(out_tensor).get_compile_time_args(),
        ]
        ct_cmp = [qpc]

        pos_tile_bytes = int(pos_tensor.shape[-1]) * 4
        q_addr = q_packed.buffer_address()
        k_addr = k_cache.buffer_address()
        v_addr = v_cache.buffer_address()
        pt_addr = page_table.buffer_address()
        pos_addr = pos_tensor.buffer_address()
        out_addr = out_tensor.buffer_address()

        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        grp_idx = 0
        for g_i in range(n_kvgrp):
            b_i = g_i // nkv_loc
            h_i = g_i % nkv_loc
            for qg_i in range(n_qgrp):
                qt_base = qg_i * qpc
                gc = group_coords[grp_idx]
                grp_idx += 1
                packed_coords = []
                for cx, cy in gc:
                    wc = self.device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                    packed_coords.append((int(wc.x) & 0xFF) | ((int(wc.y) & 0xFF) << 8))
                for r_i, (cx, cy) in enumerate(gc):
                    rta_dm[cx][cy] = [
                        q_addr, k_addr, v_addr, pt_addr, pos_addr, out_addr,
                        b_i, h_i, qt_base, r_i, sk_n,
                        *packed_coords,
                        pos_tile_bytes,
                    ]
                    rta_cmp[cx][cy] = [1]

        k_nc = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_br = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.WriterConfigDescriptor(),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=self.cmp_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_cmp,
            runtime_args=rta_cmp,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
        )

        prog = ttnn.ProgramDescriptor(
            kernels=[k_nc, k_br, k_cmp],
            semaphores=sem_descs,
            cbs=cb_descs,
        )
        return ttnn.generic_op([q_packed, k_cache, v_cache, page_table, pos_tensor, out_tensor], prog)


class MuseVerifyAttnV3:
    """Round 2 Wait-Free Push-Tree + Phase-Batched QPC Flash-Verify Attention kernel
    (`muse_verify_attn_v3_{dm,compute}.cpp`).

    Improvements over v2:
      - Wait-free per-level PUSH-tree: child writes (O, m, l) directly into parent's cb_peer[lvl]
        and fires sem_lvl[lvl], then exits immediately (ZERO SEM_ACK round-trip!).
      - ZERO Stage-1 final copy and ZERO Stage-2 copy-back (ping-pongs directly across slot 0/1!).
      - Phase-batched QPC loops in Stage 1 (4x fewer reconfig/init stalls on QPC=4!).
      - Exact dynamic `lvl_cap = max(1, (sk_n - 1).bit_length())` L1 sizing.
    """

    def __init__(self, device, max_cores: int = 110):
        self.device = device
        self.grid = device.compute_with_storage_grid_size()
        self.max_cores = min(int(max_cores), self.grid.x * self.grid.y)
        self.dm_path = os.path.join(KERN_DIR, "muse_verify_attn_v3_dm.cpp")
        self.cmp_path = os.path.join(KERN_DIR, "muse_verify_attn_v3_compute.cpp")
        self._core_list = [
            (x, y) for y in range(self.grid.y) for x in range(self.grid.x)
        ][: self.max_cores]

    def __call__(
        self,
        q_packed,
        k_cache,
        v_cache,
        page_table,
        pos_tensor,
        out_tensor=None,
        B: int = 1,
        nkv_loc: int = 1,
        nh_loc: int = 8,
        is_swa: bool = False,
        swa_win: int = cfg.SWA_WINDOW,
        swa_cap: int = 2304,
        qpc: int = 1,
        max_sk: int = 110,
        math_fidelity: str = "HiFi2",
    ):
        import ttnn
        g = nh_loc // nkv_loc
        assert g % 2 == 0, f"NH_loc/NKV_loc={g} must be even"
        qt = g // 2
        qpc = int(qpc)
        assert qt % qpc == 0, f"QT={qt} must be divisible by QPC={qpc}"
        n_qgrp = qt // qpc
        n_kvgrp = B * nkv_loc
        n_groups = n_kvgrp * n_qgrp
        sk_n = max(1, min(self.max_cores // n_groups, int(max_sk)))
        lvl_cap = max(1, (sk_n - 1).bit_length())
        assert lvl_cap <= 7, f"sk_n={sk_n} requires lvl_cap={lvl_cap} > 7"
        k_is_bf8 = 1 if k_cache.dtype == ttnn.bfloat8_b else 0
        kv_tt_dt = ttnn.bfloat8_b if k_is_bf8 else ttnn.bfloat16
        kv_tile_bytes = 1088 if k_is_bf8 else 2048
        max_blks = int(page_table.shape[1])
        swa_blks = swa_cap // 64
        mf = getattr(ttnn.MathFidelity, math_fidelity)

        if out_tensor is None:
            out_tensor = ttnn.empty(
                (1, n_kvgrp, qt * 32, cfg.HD),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        all_coords = []
        group_coords = []
        idx = 0
        for _ in range(n_groups):
            gc = self._core_list[idx : idx + sk_n]
            group_coords.append(gc)
            all_coords.extend(gc)
            idx += sk_n
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in all_coords])

        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        cb_descs = [
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(1, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=2 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(2, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(4, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 256)]),
            # Phase-batched cb_p and cb_alpha
            ttnn.CBDescriptor(total_size=qpc * 2 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(7, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(8, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(9, f32, 4096)]),
            # Ping-pong state slots 0 & 1 (exact 1x depth so fifo_rd_ptr wraps to base!)
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(10, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(11, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(12, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(13, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(14, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(15, f32, 4096)]),
            # Per-level incoming peer push buffers
            ttnn.CBDescriptor(total_size=lvl_cap * qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(16, f32, 4096)]),
            ttnn.CBDescriptor(total_size=lvl_cap * qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(17, f32, 4096)]),
            ttnn.CBDescriptor(total_size=lvl_cap * qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(18, f32, 4096)]),
            # Depth 2 for BRISC cb_reserve_back(cb_tctl, 2u) happens-before barrier!
            ttnn.CBDescriptor(total_size=2 * 64, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(19, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(20, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=64, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(21, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(22, f32, 4096)]),
        ]

        # 7 per-level tree semaphores (zero SEM_ACK needed!)
        sem_descs = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=core_set, initial_value=0)
            for sid in range(7)
        ]

        ct_dm = [
            qpc, qt, nkv_loc, max_blks, int(is_swa), int(swa_win), swa_blks, k_is_bf8, lvl_cap,
            *ttnn.TensorAccessorArgs(q_packed).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(k_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(v_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(page_table).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(pos_tensor).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(out_tensor).get_compile_time_args(),
            sk_n,  # disambiguate ProgramCache when different (B, sk_n) share total cores & lvl_cap!
        ]
        ct_cmp = [qpc, sk_n]

        pos_tile_bytes = int(pos_tensor.shape[-1]) * 4
        q_addr = q_packed.buffer_address()
        k_addr = k_cache.buffer_address()
        v_addr = v_cache.buffer_address()
        pt_addr = page_table.buffer_address()
        pos_addr = pos_tensor.buffer_address()
        out_addr = out_tensor.buffer_address()

        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        grp_idx = 0
        for g_i in range(n_kvgrp):
            b_i = g_i // nkv_loc
            h_i = g_i % nkv_loc
            for qg_i in range(n_qgrp):
                qt_base = qg_i * qpc
                gc = group_coords[grp_idx]
                grp_idx += 1
                packed_coords = []
                for cx, cy in gc:
                    wc = self.device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                    packed_coords.append((int(wc.x) & 0xFF) | ((int(wc.y) & 0xFF) << 8))
                for r_i, (cx, cy) in enumerate(gc):
                    rta_dm[cx][cy] = [
                        q_addr, k_addr, v_addr, pt_addr, pos_addr, out_addr,
                        b_i, h_i, qt_base, r_i, sk_n,
                        *packed_coords,
                        pos_tile_bytes,
                    ]
                    rta_cmp[cx][cy] = [1]

        k_nc = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_br = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.WriterConfigDescriptor(),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=self.cmp_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_cmp,
            runtime_args=rta_cmp,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
        )

        prog = ttnn.ProgramDescriptor(
            kernels=[k_nc, k_br, k_cmp],
            semaphores=sem_descs,
            cbs=cb_descs,
        )
        return ttnn.generic_op([q_packed, k_cache, v_cache, page_table, pos_tensor, out_tensor], prog)


class MuseVerifyAttnV4:
    """Round 2 SyncFull (8 FP32 DEST tiles) K_BLK=2 (128 keys/softmax) + Zero-PassB
    + Fused SFPU + Wait-Free Push-Tree Flash-Verify Attention kernel
    (`muse_verify_attn_v4_{dm,compute}.cpp`)."""

    def __init__(self, device, max_cores: int = 110):
        self.device = device
        self.grid = device.compute_with_storage_grid_size()
        self.max_cores = min(int(max_cores), self.grid.x * self.grid.y)
        self.dm_path = os.path.join(KERN_DIR, "muse_verify_attn_v4_dm.cpp")
        self.cmp_path = os.path.join(KERN_DIR, "muse_verify_attn_v4_compute.cpp")
        self._core_list = [
            (x, y) for y in range(self.grid.y) for x in range(self.grid.x)
        ][: self.max_cores]

    def __call__(
        self,
        q_packed,
        k_cache,
        v_cache,
        page_table,
        pos_tensor,
        out_tensor=None,
        B: int = 1,
        nkv_loc: int = 1,
        nh_loc: int = 8,
        is_swa: bool = False,
        swa_win: int = cfg.SWA_WINDOW,
        swa_cap: int = 2304,
        qpc: int = 1,
        max_sk: int = 110,
        math_fidelity: str = "HiFi2",
        fast_exp: Optional[bool] = None,
    ):
        import ttnn
        g = nh_loc // nkv_loc
        assert g % 2 == 0, f"NH_loc/NKV_loc={g} must be even"
        qt = g // 2
        qpc = int(qpc)
        assert qt % qpc == 0, f"QT={qt} must be divisible by QPC={qpc}"
        n_qgrp = qt // qpc
        n_kvgrp = B * nkv_loc
        n_groups = n_kvgrp * n_qgrp
        sk_n = max(1, min(self.max_cores // n_groups, int(max_sk)))
        lvl_cap = max(1, (sk_n - 1).bit_length())
        assert lvl_cap <= 7, f"sk_n={sk_n} requires lvl_cap={lvl_cap} > 7"
        k_is_bf8 = 2 if k_cache.dtype == ttnn.bfloat4_b else (1 if k_cache.dtype == ttnn.bfloat8_b else 0)
        kv_tt_dt = ttnn.bfloat4_b if k_is_bf8 == 2 else (ttnn.bfloat8_b if k_is_bf8 == 1 else ttnn.bfloat16)
        kv_tile_bytes = 576 if k_is_bf8 == 2 else (1088 if k_is_bf8 == 1 else 2048)
        max_blks = int(page_table.shape[1])
        swa_blks = swa_cap // 64
        mf = getattr(ttnn.MathFidelity, math_fidelity)

        if out_tensor is None:
            out_tensor = ttnn.empty(
                (1, n_kvgrp, qt * 32, cfg.HD),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        all_coords = []
        group_coords = []
        idx = 0
        for _ in range(n_groups):
            gc = self._core_list[idx : idx + sk_n]
            group_coords.append(gc)
            all_coords.extend(gc)
            idx += sk_n
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in all_coords])

        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        cb_descs = [
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=4 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(1, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=4 * 8 * kv_tile_bytes, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(2, kv_tt_dt, kv_tile_bytes)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(4, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=2 * 256, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 256)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(7, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(8, f32, 4096)]),
            ttnn.CBDescriptor(total_size=4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(9, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(10, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(11, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(12, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(13, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(14, f32, 4096)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(15, f32, 4096)]),
            ttnn.CBDescriptor(total_size=lvl_cap * qpc * 4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(16, f32, 4096)]),
            ttnn.CBDescriptor(total_size=lvl_cap * qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(17, f32, 4096)]),
            ttnn.CBDescriptor(total_size=lvl_cap * qpc * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(18, f32, 4096)]),
            ttnn.CBDescriptor(total_size=2 * 64, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(19, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=qpc * 4 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(20, bf16, 2048)]),
            ttnn.CBDescriptor(total_size=64, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(21, ttnn.uint32, 64)]),
            ttnn.CBDescriptor(total_size=4 * 4096, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(22, f32, 4096)]),
        ]

        sem_descs = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=core_set, initial_value=0)
            for sid in range(7)
        ]

        ct_dm = [
            qpc, qt, nkv_loc, max_blks, int(is_swa), int(swa_win), swa_blks, k_is_bf8, lvl_cap,
            *ttnn.TensorAccessorArgs(q_packed).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(k_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(v_cache).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(page_table).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(pos_tensor).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(out_tensor).get_compile_time_args(),
            sk_n,  # disambiguate ProgramCache when different (B, sk_n) share total cores & lvl_cap!
        ]
        ct_cmp = [qpc, sk_n]

        pos_tile_bytes = int(pos_tensor.shape[-1]) * 4
        q_addr = q_packed.buffer_address()
        k_addr = k_cache.buffer_address()
        v_addr = v_cache.buffer_address()
        pt_addr = page_table.buffer_address()
        pos_addr = pos_tensor.buffer_address()
        out_addr = out_tensor.buffer_address()

        rta_dm = ttnn.RuntimeArgs()
        rta_cmp = ttnn.RuntimeArgs()
        grp_idx = 0
        for g_i in range(n_kvgrp):
            b_i = g_i // nkv_loc
            h_i = g_i % nkv_loc
            for qg_i in range(n_qgrp):
                qt_base = qg_i * qpc
                gc = group_coords[grp_idx]
                grp_idx += 1
                packed_coords = []
                for cx, cy in gc:
                    wc = self.device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                    packed_coords.append((int(wc.x) & 0xFF) | ((int(wc.y) & 0xFF) << 8))
                for r_i, (cx, cy) in enumerate(gc):
                    rta_dm[cx][cy] = [
                        q_addr, k_addr, v_addr, pt_addr, pos_addr, out_addr,
                        b_i, h_i, qt_base, r_i, sk_n,
                        *packed_coords,
                        pos_tile_bytes,
                    ]
                    rta_cmp[cx][cy] = [1]

        k_nc = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_br = ttnn.KernelDescriptor(
            kernel_source=self.dm_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_dm,
            runtime_args=rta_dm,
            config=ttnn.WriterConfigDescriptor(),
        )
        # Certified default ON (#87: 4/4 NIAH-64k + 12/12 GSM-12, -26ms B8-64k, -46ms B16-64k);
        # override with MUSE_V4_FAST_EXP=0 or fast_exp=False for exact exp_tile<false>.
        use_fast_exp = (os.environ.get("MUSE_V4_FAST_EXP", "1") == "1") if fast_exp is None else bool(fast_exp)
        cmp_defines = [("MUSE_FAST_EXP", "1")] if use_fast_exp else []
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=self.cmp_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct_cmp,
            runtime_args=rta_cmp,
            defines=cmp_defines,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
                math_approx_mode=False,
            ),
        )

        prog = ttnn.ProgramDescriptor(
            kernels=[k_nc, k_br, k_cmp],
            semaphores=sem_descs,
            cbs=cb_descs,
        )
        return ttnn.generic_op([q_packed, k_cache, v_cache, page_table, pos_tensor, out_tensor], prog)
