# SPDX-License-Identifier: Apache-2.0
"""On-Card NVFP4 embed_tokens + RoPE Gather (MuseEmbedDev) for Muse-Glimmer-1.5.

Stores target `embed_tokens` strictly in NVFP4 in DRAM (721.4 MiB: raw `codes [V, 3328]` uint8
+ `scales [V, 416]` uint8/fp8_e4m3 + 4 KiB exact BF16 LUT), plus on-card RoPE `cos`/`sin`
tables (`[max_pos, 128]` BF16 RM, 68.0 MiB for 139,264 tokens).

Zero host interaction inside TT-Metal trace capture:
  - `verify_prep(tok_ids_d, pos_d, out_emb, out_cos, out_sin, B)`:
      1. 104-core pure integer-LUT NVFP4 embed -> `v_emb_raw` BF16 TILE
         + parallel NCRISC RoPE gather -> `out_cos`, `out_sin` BF16 TILE
      2. 23-bit IEEE FP32 weightless RMSNorm (eps=1e-5) via `MuseNorms` -> `out_emb` BF16 TILE
  - `draft_prep(anc_d, pos_d, out_emb, out_cos, out_sin, B)`:
      1. 104-core pure integer-LUT NVFP4 embed (`[anchor, MASK x 15]` RAW un-normed, with
         `DF_MASK_ID=201818` cached once per core in L1 -> 16x fewer DRAM reads!)
         + parallel NCRISC RoPE gather -> `out_cos`, `out_sin` BF16 TILE

Supports ND=1 and replicated mesh ND=2/4 seamlessly.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import ttnn

import muse_cfg as C
from muse_norms import MuseNorms

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "embed_dev")
_DM_SRC = os.path.join(_KDIR, "embed_raw_and_rope_dm.cpp")

NC_EMB = 104          # 104 cores x 2 H-tiles = 208 tiles (H=6656)
CODES_ROW_BYTES = C.H // 2   # 3328
SCALES_ROW_BYTES = C.H // 16 # 416
DF_BLOCK = C.DF_BLOCK        # 16

_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def build_nvfp4_bf16_lut(scale2: float) -> torch.Tensor:
    """Build exact 4 KiB [256, 8] BF16 LUT: (scale_byte << 3) | (nib & 7) -> bf16(e4m3 * g * e2m1_pos).

    Matches host FastEmbedNVFP4 raw BF16 output bit-for-bit (0 ULPs) after sign XOR on (nib & 8).
    Non-finite FP8 E4M3 codes (0x7F, 0xFF) are sanitized to 0.0.
    """
    e4m3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).numpy()
    e4m3 = np.where(np.isfinite(e4m3), e4m3, np.float32(0.0)).astype(np.float32)
    sc = (e4m3 * np.float32(scale2))[:, None]       # [256, 1]
    vals = sc * _E2M1_POS[None, :]                  # [256, 8] float32
    vals = np.where(np.isfinite(vals), vals, np.float32(0.0))
    return torch.from_numpy(vals).to(torch.bfloat16).reshape(1, 1, 1, 2048).contiguous()


def build_rope_tables(max_pos: int = 139264, head_dim: int = C.HD, theta: float = C.ROPE_THETA) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build [max_pos, head_dim] BF16 RoPE cos/sin tables matching Muse-Glimmer rotate_half."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(torch.bfloat16).contiguous(), emb.sin().to(torch.bfloat16).contiguous()


def _cb(crs, idx: int, total_bytes: int, page_size: int, fmt):
    return ttnn.CBDescriptor(
        total_size=total_bytes,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)],
    )


class MuseEmbedDev:
    """On-card NVFP4 embedding + RoPE gatherer (100% pure NVFP4 embed weights in DRAM)."""

    def __init__(
        self,
        device,
        norms: Optional[MuseNorms] = None,
        npz_path: Optional[str] = None,
        max_pos: int = 139264,
        rope_theta: float = C.ROPE_THETA,
        mask_id: int = C.DF_MASK_ID,
    ):
        self.device = device
        self.is_mesh = hasattr(device, "get_num_devices")
        self._rep_mapper = ttnn.ReplicateTensorToMesh(device) if self.is_mesh else None
        self.norms = norms if norms is not None else MuseNorms(device)
        self.max_pos = int(max_pos)
        self.rope_theta = float(rope_theta)
        self.mask_id = int(mask_id)

        if npz_path is None:
            npz_path = os.path.join(C.CACHE_DIR, "common", "embed_nvfp4.npz")
        z = np.load(npz_path)
        w_np = np.ascontiguousarray(z["weight"])   # [V, 3328] uint8
        s_np = np.ascontiguousarray(z["scale"])    # [V, 416]  uint8 (fp8_e4m3fn)
        self.g = float(z["scale2"][0])
        self.V = int(w_np.shape[0])
        assert w_np.shape == (self.V, CODES_ROW_BYTES), f"Unexpected embed weight shape: {w_np.shape}"
        assert s_np.shape == (self.V, SCALES_ROW_BYTES), f"Unexpected embed scale shape: {s_np.shape}"

        # Upload strictly NVFP4 codes + scales + 4 KiB BF16 LUT to DRAM (replicated on mesh)
        rk = {"mesh_mapper": self._rep_mapper} if self.is_mesh else {}
        self.codes_rm = ttnn.from_torch(
            torch.from_numpy(w_np), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        # Pad scales row 416 -> 448 (7 * 64) for exact 64B Blackhole GDDR6 DRAM read alignment
        s_np_pad = np.zeros((self.V, 448), dtype=np.uint8)
        s_np_pad[:, :SCALES_ROW_BYTES] = s_np
        self.scales_rm = ttnn.from_torch(
            torch.from_numpy(s_np_pad), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        lut_t = build_nvfp4_bf16_lut(self.g)
        self.lut_rm = ttnn.from_torch(
            lut_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )

        # On-card RoPE cos/sin tables [max_pos, 128] BF16 RM DRAM (~68 MiB for 139,264 pos)
        cos_t, sin_t = build_rope_tables(self.max_pos, C.HD, rope_theta)
        self.cos_tab_rm = ttnn.from_torch(
            cos_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        self.sin_tab_rm = ttnn.from_torch(
            sin_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )

        # 104 logical cores (matches MuseNorms layout: rows 0..8 x 11 + row 9 x 5)
        self.cores = [ttnn.CoreCoord(lx, ly) for ly in range(9) for lx in range(11)]
        self.cores += [ttnn.CoreCoord(lx, 9) for lx in range(5)]
        assert len(self.cores) == NC_EMB
        self.crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(4, 9)),
        ])
        self._rt = ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            self._rt[c.x][c.y] = [i]

        self._cbs = [
            _cb(self.crs, 0,  4096, 4096, ttnn.bfloat16),  # cb_lut
            _cb(self.crs, 1,  2048, 2048, ttnn.uint32),    # cb_ids
            _cb(self.crs, 2,  4608, 4608, ttnn.uint8),     # cb_rd (32x128B codes/scales + mask cache)
            _cb(self.crs, 16, 8192, 2048, ttnn.bfloat16),  # cb_out (ping-pong tile0/tile1)
            _cb(self.crs, 3,  1024, 1024, ttnn.int32),     # cb_pos
            _cb(self.crs, 4,  4096, 4096, ttnn.bfloat16),  # cb_r_rd (cos/sin rows)
            _cb(self.crs, 17, 4096, 2048, ttnn.bfloat16),  # cb_r_out (cos/sin tiles)
        ]

        # Cached raw scratch tensors per M_pad so verify_prep performs zero DRAM allocs inside trace
        self._raw_emb_cache: Dict[int, object] = {}


    def ensure_max_pos(self, needed_pos: int) -> bool:
        """Dynamically extend on-card RoPE cos/sin tables up to 1M+ tokens when needed.

        Returns True if the DRAM tables were reallocated (caller must invalidate captured traces).
        """
        needed_pos = int(needed_pos)
        if needed_pos <= self.max_pos:
            return False
        new_max = self.max_pos
        while new_max < needed_pos:
            new_max = min(max(new_max * 2, needed_pos + 8192), 1048576 + 16384)
            if new_max < needed_pos:
                new_max = needed_pos + 8192
        cos_t, sin_t = build_rope_tables(new_max, C.HD, self.rope_theta)
        rk = {"mesh_mapper": self._rep_mapper} if self.is_mesh else {}
        old_c, old_s = self.cos_tab_rm, self.sin_tab_rm
        self.cos_tab_rm = ttnn.from_torch(
            cos_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        self.sin_tab_rm = ttnn.from_torch(
            sin_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        try:
            ttnn.deallocate(old_c)
            ttnn.deallocate(old_s)
        except Exception:
            pass
        self.max_pos = int(new_max)
        return True

    def _get_raw_emb(self, m_pad: int):
        t = self._raw_emb_cache.get(m_pad)
        if t is None:
            t = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_pad, C.H]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            self._raw_emb_cache[m_pad] = t
        return t

    def _alloc_out(self, m_pad: int, width: int):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, m_pad, width]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.DRAM_MEMORY_CONFIG,
        )

    def _launch_raw_and_rope(
        self,
        mode: int,
        ids_d,
        pos_d,
        out_emb,
        out_cos,
        out_sin,
        B: int,
    ):
        assert 1 <= B <= 16, f"Expected 1 <= B <= 16, got {B}"
        m_pad = int(out_emb.shape[2])
        assert m_pad % 32 == 0 and m_pad >= B * DF_BLOCK, f"Bad m_pad={m_pad} for B={B}"
        assert int(out_emb.shape[3]) == C.H
        assert int(out_cos.shape[2]) == m_pad and int(out_cos.shape[3]) == C.HD
        assert int(out_sin.shape[2]) == m_pad and int(out_sin.shape[3]) == C.HD

        ids_bytes = int(ids_d.shape[-1]) * 4
        pos_bytes = int(pos_d.shape[-1]) * 4
        assert ids_bytes <= 2048 and ids_bytes >= (B * DF_BLOCK * 4 if mode == 0 else B * 4)
        assert pos_bytes <= 1024 and pos_bytes >= B * 4

        io = [
            self.codes_rm, self.scales_rm, self.lut_rm,
            self.cos_tab_rm, self.sin_tab_rm,
            ids_d, pos_d,
            out_emb, out_cos, out_sin,
        ]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [t.buffer_address() for t in io]
        cta_tail = [
            mode, B, m_pad, self.V, self.mask_id, self.max_pos, ids_bytes, pos_bytes
        ] + acc

        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=_DM_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[0] + cta_tail,
                runtime_args=self._rt,
                common_runtime_args=cra,
                config=ttnn.WriterConfigDescriptor(),  # BRISC (ROLE=0): NVFP4 embed
            ),
            ttnn.KernelDescriptor(
                kernel_source=_DM_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[1] + cta_tail,
                runtime_args=self._rt,
                common_runtime_args=cra,
                config=ttnn.ReaderConfigDescriptor(),  # NCRISC (ROLE=1): RoPE cos/sin
            ),
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=self._cbs))

    def verify_prep(
        self,
        tok_ids_d,
        pos_d,
        out_emb=None,
        out_cos=None,
        out_sin=None,
        B: int = 1,
        eps: float = C.RMS_NORM_EPS,
    ):
        """Kernel 1: NVFP4 tok_ids_d [B*16] + pos_d [B] -> normed out_emb, out_cos, out_sin (BF16 TILE).

        Trace-safe when out_emb/out_cos/out_sin are pre-allocated (e.g. vb["v_emb"], vb["v_cos"], vb["v_sin"]).
        """
        m_pad = int(out_emb.shape[2]) if out_emb is not None else ((B * DF_BLOCK + 31) // 32) * 32
        if out_emb is None:
            out_emb = self._alloc_out(m_pad, C.H)
        if out_cos is None:
            out_cos = self._alloc_out(m_pad, C.HD)
        if out_sin is None:
            out_sin = self._alloc_out(m_pad, C.HD)

        raw_emb = self._get_raw_emb(m_pad)
        self._launch_raw_and_rope(0, tok_ids_d, pos_d, raw_emb, out_cos, out_sin, B=B)
        self.norms.rms_norm(raw_emb, w=None, eps=eps, out=out_emb)
        return out_emb, out_cos, out_sin

    def draft_prep(
        self,
        anc_d,
        pos_d,
        out_emb=None,
        out_cos=None,
        out_sin=None,
        B: int = 1,
    ):
        """Kernel 2: NVFP4 anc_d [B] + pos_d [B] -> RAW un-normed [anchor, MASK x 15] out_emb, out_cos, out_sin.

        Trace-safe when out_emb/out_cos/out_sin are pre-allocated (e.g. vb["d_emb"], vb["d_cos"], vb["d_sin"]).
        """
        m_pad = int(out_emb.shape[2]) if out_emb is not None else ((B * DF_BLOCK + 31) // 32) * 32
        if out_emb is None:
            out_emb = self._alloc_out(m_pad, C.H)
        if out_cos is None:
            out_cos = self._alloc_out(m_pad, C.HD)
        if out_sin is None:
            out_sin = self._alloc_out(m_pad, C.HD)

        self._launch_raw_and_rope(1, anc_d, pos_d, out_emb, out_cos, out_sin, B=B)
        return out_emb, out_cos, out_sin
