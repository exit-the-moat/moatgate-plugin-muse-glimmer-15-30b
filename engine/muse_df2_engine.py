# SPDX-License-Identifier: Apache-2.0
"""Unified Traced 1/2/4-Card Muse-Glimmer-1.5-30B + DFlash-2 Engine (`MuseDF2Engine`).

Wraps `MuseEngine` (read-only import!) and wires:
  - Target NVFP4 `bsfp4` weights (`Bs2BfDense` prefill, `BsDenseMM` Round 4/5 verify, `BsLmhTopK`)
  - Fast `MusePrefillOpt`-parity prefill (`sp_prefill`, `direct_bf8_norm`, `fast_heads`, `bf8_ffn`,
    `fast_sdpa`, `bf8_swa_kv_only+mask`, `reuse_n=4/8`, `FastEmbedNVFP4`) with exact trailing
    `<= 2048` tap capture `[0, 12, 24, 36, 48]`!
  - Custom 1-op `muse_verify_qkvg` (QK-norm + RoPE + Q-pack + paged BF16/BF8 KV scatter)
  - `MuseVerifyAttn` v4 (110-core Split-K Flash-Verify Attention, zero-copy rollback)
  - Custom 1-op `muse_verify_gate` (`attn * sigmoid(gate)` -> `o_in`)
  - Fused `2n+r` norms (`MuseNorms`) + `RingAR2Fast`/`RingAR4Fast` (`MuseCCL`)
  - BF8 `MuseDF2` drafter (`df2_muse.py`, Split-K SDPA, on-device `select_on_device`)
  - Fast 100% on-device `append_ctx_dev` (`muse_df2_ring_scatter`, partial `keep_d[b]`, wrap@2048)
  - `PagedPrefixTree` shared 1024-tok Global KV + `MuseCheckpoint` (per-rank SWA-2048 + DF2 ring)
  - Full TT-Metal trace capture for BOTH Target Verify (52L + LMH top-1) AND Drafter (append + 5L + LMH top-16 + [walk])
  - Supports `B = 1, 2, 4, 6, 8, 12, 16` (`max_streams <= 16`; auto-uses native `MT=6,8` or `2xMT<=4` fallback!)
  - Exact `r * v_loc` vocab ID shift on `ND=2/4` multi-card `BsLmhTopK` gathers!
  - Exact continuous-batching API matching `serve_muse.py`:
      `prefill_stream(sid, prompt_ids)` -> `(prefix_hit_tokens, first_tok)`
      `step_batch_df2(sids)` -> `{sid: accepted_ids}`
      `release_stream(sid)` -> `None`
"""
from __future__ import annotations

import os
import struct
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_cfg as C
from muse_engine import MuseEngine, TAP_OUT_LAYERS
from muse_ccl import MuseCCL
from muse_attn import build_rope_tables, qk_rmsnorm, apply_output_gate, prefill_fill_cache
from muse_kv_pool import DEFAULT_BLOCK_SIZE, GLOBAL_LAYER_TO_IDX
from muse_prefix_tree import KV_PAGE_TOKENS, MuseCheckpoint
from df2_muse import MuseDF2, BF16_CKPT, BLOCK as DF_BLOCK, N_DRAFT, WINDOW as DF_WINDOW, KV_NT as DF_KV_NT

E2E_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "df2_e2e")


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cores_rect(dev, n: int):
    gsz = dev.compute_with_storage_grid_size()
    gx = gsz.x
    ranges = []
    rows, rem = divmod(n, gx)
    if rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, rows - 1)))
    if rem > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows), ttnn.CoreCoord(rem - 1, rows)))
    coords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n)]
    return ttnn.CoreRangeSet(ranges), coords


def _cb(crs, idx: int, n: int, ps: int = 2048, fmt=None):
    fmt = ttnn.bfloat16 if fmt is None else fmt
    return ttnn.CBDescriptor(
        total_size=n * ps,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
    )


def _kd(src: str, crs, cta, rt, cra, cfg):
    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(E2E_KDIR, src),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=cta,
        runtime_args=rt,
        common_runtime_args=cra,
        config=cfg,
    )


class MuseVerifyOps:
    """Thin cached launchers for custom target-verify & DF2 ring-scatter ops."""

    def __init__(self, device):
        self.dev = device
        self._cc_hifi4 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        self._eps_bits = _f32_bits(C.RMS_NORM_EPS)
        self._df_eps_bits = _f32_bits(C.DF_RMS_NORM_EPS)
        # MuseVerifyAttnV4 assumes the FULL attention scale is pre-folded into Q (no 1/sqrt(HD) inside kernel!)
        self._q_scale_bits = _f32_bits(C.SDPA_SCALE)
        self._qkvg_cbs: Dict[Tuple[int, int, int], list] = {}
        self._gate_cbs: Dict[int, list] = {}
        self._pack_cbs = None
        self._scat_cbs: Dict[Tuple[int, int], list] = {}
        self._rwr_cbs: Dict[int, list] = {}

    def ring_write(
        self, src_k, src_v, dst_k, dst_v,
        stream_idx: int, start_abs: int, src_off: int, n_valid: int,
        nkv_loc: int, is_df2: bool, swa_blks: int = 36, win_rows: int = 2304, kv_nt: int = DF_KV_NT,
    ):
        if n_valid <= 0:
            return
        is_bf8 = 1 if dst_k.dtype == ttnn.bfloat8_b else 0
        src_nt = int(src_k.shape[2]) // 32
        nc = 2 * nkv_loc
        crs, coords = _cores_rect(self.dev, nc)
        cbs = self._rwr_cbs.get(nc)
        if cbs is None:
            cbs = [_cb(crs, 0, 4, 2048, ttnn.bfloat16), _cb(crs, 1, 4, 2048, ttnn.bfloat16)]
            self._rwr_cbs[nc] = cbs
        acc = [v for t in (src_k, src_v, dst_k, dst_v)
               for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [
            src_k.buffer_address(), src_v.buffer_address(),
            dst_k.buffer_address(), dst_v.buffer_address(),
            int(stream_idx), int(start_abs), int(src_off), int(n_valid),
            int(src_nt), int(swa_blks), int(win_rows), int(kv_nt),
        ]
        rta = [(coords[i], [i]) for i in range(nc)]
        ct = [int(is_df2), is_bf8, int(nkv_loc)] + acc
        kernels = [
            _kd("muse_swa_ring_write_dm.cpp", crs, ct, rta, cra, ttnn.ReaderConfigDescriptor()),
        ]
        ttnn.generic_op(
            [src_k, src_v, dst_k, dst_v],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        )

    def verify_qkvg(self, qkvg, cos_d, sin_d, pt_d, pos_d, k_cache, v_cache,
                    B: int, nh_loc: int, nkv_loc: int, is_swa: bool, swa_blks: int):
        M_pad = int(qkvg.shape[2])
        nt_m = M_pad // 32
        qt = (nh_loc // nkv_loc) // 2
        nc = nh_loc + 2 * B * nkv_loc
        kv_bf8 = 2 if k_cache.dtype == ttnn.bfloat4_b else (1 if k_cache.dtype == ttnn.bfloat8_b else 0)
        max_blks = int(pt_d.shape[1])
        pos_b = int(pos_d.shape[-1]) * 4
        q_packed = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, B * nkv_loc, qt * 32, C.HD]),
            ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        crs, coords = _cores_rect(self.dev, nc)
        ck = (nc, max(64, max_blks * 4), max(64, pos_b))
        cbs = self._qkvg_cbs.get(ck)
        if cbs is None:
            F32 = ttnn.float32
            cbs = [
                _cb(crs, 0, 4), _cb(crs, 1, 4), _cb(crs, 2, 4), _cb(crs, 4, 1),
                _cb(crs, 5, 4), _cb(crs, 6, 4),
                _cb(crs, 7, 1, ck[1], ttnn.uint32),
                _cb(crs, 8, 1, ck[2], ttnn.uint32),
                _cb(crs, 12, 4, 4096, F32), _cb(crs, 13, 1, 4096, F32),
                _cb(crs, 15, 4, 4096, F32), _cb(crs, 16, 4),
                _cb(crs, 17, 4, 4096, F32), _cb(crs, 18, 4, 4096, F32),
            ]
            self._qkvg_cbs[ck] = cbs
        acc = [v for t in (qkvg, cos_d, sin_d, pt_d, pos_d, q_packed, k_cache, v_cache)
               for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [
            qkvg.buffer_address(), cos_d.buffer_address(), sin_d.buffer_address(),
            pt_d.buffer_address(), pos_d.buffer_address(), q_packed.buffer_address(),
            k_cache.buffer_address(), v_cache.buffer_address(), 0,
        ]
        rta = [(coords[i], [i]) for i in range(nc)]
        ct_dm = [B, nh_loc, nkv_loc, nt_m, int(is_swa), swa_blks, max_blks, kv_bf8, pos_b] + acc
        kernels = [
            _kd("muse_verify_qkvg_dm_v2.cpp", crs, [0] + ct_dm, rta, cra, ttnn.ReaderConfigDescriptor()),
            _kd("muse_verify_qkvg_dm_v2.cpp", crs, [1] + ct_dm, rta, cra, ttnn.WriterConfigDescriptor()),
            _kd("muse_verify_qkvg_compute_v2.cpp", crs,
                [self._eps_bits, self._q_scale_bits, nh_loc, nh_loc + B * nkv_loc, nt_m, int(is_swa)],
                rta, [], self._cc_hifi4),
        ]
        ttnn.generic_op(
            [qkvg, cos_d, sin_d, pt_d, pos_d, q_packed, k_cache, v_cache],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        )
        return q_packed

    def verify_gate(self, attn_packed, qkvg, B: int, nh_loc: int, nkv_loc: int):
        M_pad = int(qkvg.shape[2])
        nt_m = M_pad // 32
        o_in = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, M_pad, nh_loc * C.HD]),
            ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        crs, coords = _cores_rect(self.dev, nh_loc)
        cbs = self._gate_cbs.get(nh_loc)
        if cbs is None:
            cbs = [_cb(crs, 0, 4), _cb(crs, 1, 4), _cb(crs, 2, 4), _cb(crs, 16, 4)]
            self._gate_cbs[nh_loc] = cbs
        acc = [v for t in (attn_packed, qkvg, o_in)
               for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [attn_packed.buffer_address(), qkvg.buffer_address(), o_in.buffer_address()]
        rta = [(coords[i], [i]) for i in range(nh_loc)]
        ct_dm = [B, nh_loc, nkv_loc, nt_m] + acc
        kernels = [
            _kd("muse_verify_gate_dm.cpp", crs, [0] + ct_dm, rta, cra, ttnn.ReaderConfigDescriptor()),
            _kd("muse_verify_gate_dm.cpp", crs, [1] + ct_dm, rta, cra, ttnn.WriterConfigDescriptor()),
            _kd("muse_verify_gate_compute.cpp", crs, [nt_m], [], [], self._cc_hifi4),
        ]
        ttnn.generic_op(
            [attn_packed, qkvg, o_in],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        )
        return o_in

    def pack_cands(self, iv, ii, B: int, n_draft: int = N_DRAFT):
        ov = ttnn.allocate_tensor_on_device(
            ttnn.Shape([B * n_draft, 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )
        oi = ttnn.allocate_tensor_on_device(
            ttnn.Shape([B * n_draft, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )
        crs, _ = _cores_rect(self.dev, 1)
        if self._pack_cbs is None:
            self._pack_cbs = [_cb(crs, 0, 1, 256, ttnn.uint32)]
        acc = [v for t in (iv, ii, ov, oi)
               for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [iv.buffer_address(), ii.buffer_address(), ov.buffer_address(), oi.buffer_address()]
        ct = [B, n_draft] + acc
        kernels = [
            _kd("muse_pack_cands_dm.cpp", crs, [0] + ct, [], cra, ttnn.ReaderConfigDescriptor()),
            _kd("muse_pack_cands_dm.cpp", crs, [1] + ct, [], cra, ttnn.WriterConfigDescriptor()),
        ]
        ttnn.generic_op([iv, ii, ov, oi], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=self._pack_cbs))
        return ov, oi

    def df2_ring_scatter(self, qkv, cos_d, sin_d, kn_d, pos_d, keep_d, k_buf, v_buf,
                         verify_mode: bool, B: int, df_nh: int, df_nkv: int,
                         stream_idx: int = 0, start_pos: int = 0, n_valid: int = 0):
        M_pad = int(qkv.shape[2])
        nt_m = M_pad // 32
        nc = 2 * df_nkv
        pos_b = int(pos_d.shape[-1]) * 4
        crs, coords = _cores_rect(self.dev, nc)
        ck = (nc, max(64, pos_b))
        cbs = self._scat_cbs.get(ck)
        if cbs is None:
            F32 = ttnn.float32
            cbs = [
                _cb(crs, 0, 4), _cb(crs, 1, 4), _cb(crs, 2, 4), _cb(crs, 3, 4), _cb(crs, 4, 1),
                _cb(crs, 5, 4), _cb(crs, 6, 4),
                _cb(crs, 7, 1, ck[1], ttnn.uint32),
                _cb(crs, 8, 1, ck[1], ttnn.uint32),
                _cb(crs, 12, 4, 4096, F32), _cb(crs, 13, 1, 4096, F32),
                _cb(crs, 14, 4, 4096, F32), _cb(crs, 15, 4, 4096, F32),
                _cb(crs, 16, 4), _cb(crs, 17, 4, 4096, F32), _cb(crs, 18, 4, 4096, F32),
            ]
            self._scat_cbs[ck] = cbs
        acc = [v for t in (qkv, cos_d, sin_d, kn_d, pos_d, keep_d, k_buf, v_buf)
               for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [
            qkv.buffer_address(), cos_d.buffer_address(), sin_d.buffer_address(),
            kn_d.buffer_address(), pos_d.buffer_address(), keep_d.buffer_address(),
            k_buf.buffer_address(), v_buf.buffer_address(),
            int(stream_idx), int(start_pos), int(n_valid),
        ]
        rta = [(coords[i], [i]) for i in range(nc)]
        ct_dm = [int(verify_mode), B, df_nh, df_nkv, nt_m, DF_KV_NT, DF_WINDOW, pos_b] + acc
        kernels = [
            _kd("muse_df2_ring_scatter_dm.cpp", crs, [0] + ct_dm, rta, cra, ttnn.ReaderConfigDescriptor()),
            _kd("muse_df2_ring_scatter_dm.cpp", crs, [1] + ct_dm, rta, cra, ttnn.WriterConfigDescriptor()),
            _kd("muse_df2_ring_scatter_compute.cpp", crs, [self._df_eps_bits, df_nkv, nt_m], rta, [], self._cc_hifi4),
        ]
        ttnn.generic_op(
            [qkv, cos_d, sin_d, kn_d, pos_d, keep_d, k_buf, v_buf],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        )


@dataclass
class _StreamState:
    sid: int
    prompt_ids: List[int]
    all_ids: List[int]
    lease: object
    pos: int = 0
    anchor: int = 0
    draft_toks: List[int] = field(default_factory=list)
    verify_cycles: int = 0
    accepted_sum: int = 0
    last_swa_host: Optional[Tuple[list, list]] = None
    swa_slot: int = 0
    last_idx_qw: Optional[list] = None
    last_keep: int = 1


class MuseDF2Engine(MuseEngine):
    """End-to-end traced 1/2/4-card Muse-Glimmer-1.5 + DFlash-2 speculative decoding engine."""

    def __init__(
        self,
        nd: int = 1,
        kv_mode: str = "bf4",
        max_streams: int = 8,
        cache_dir: Optional[str] = None,
        df2_ckpt_path: Optional[str] = None,
        device=None,
        mgd_path: Optional[str] = None,
        fast_ar: Optional[bool] = None,
        trace_mb: int = 256,
        headroom_gb: float = 3.5,
        num_tree_pages: Optional[int] = None,
        use_trace: bool = True,
        max_rope_len: int = 139264,
        prefill_fidelity: str = "LoFi",
        prefill_fp32_acc: bool = False,
        verify_hifi2: bool = True,
        max_glob_pages_trace: int = 1040,
        # MusePrefillOpt fast prefill flags (matching verified #47 / #51!)
        pf_sp: bool = True,
        pf_reuse_n: int = 4,
        pf_ar_bfp8: bool = True,
        pf_fast_heads: bool = True,
        pf_bf8_ffn: bool = True,
        pf_fast_sdpa: bool = True,
        pf_direct_bf8_norm: bool = True,
        pf_bf8_swa_kv_only: bool = True,
        pf_bf8_swa_mask: bool = True,
        load_drafter: bool = True,
        use_lightning_indexer: Optional[bool] = None,
        indexer_dir: Optional[str] = None,
        indexer_top_k: Optional[int] = None,
        indexer_min_ctx: Optional[int] = None,
        indexer_refresh_every: Optional[int] = None,
        sparse_prefill: Optional[bool] = None,
    ):
        assert 1 <= int(max_streams) <= 16, f"max_streams={max_streams} must be 1..16"
        cache_dir = C.resolve_cache_dir(cache_dir)
        df2_ckpt_path = df2_ckpt_path or os.environ.get("MUSE_DF2_DIR") or BF16_CKPT
        if device is None and (mgd_path is not None or int(nd) == 4):
            from muse_ccl import open_muse_mesh
            device = open_muse_mesh(int(nd), trace_mb=trace_mb, mgd_path=mgd_path, use_ring=False)
            self._ext_owns_dev = True
        else:
            self._ext_owns_dev = False

        super().__init__(
            nd=nd,
            kv_mode=kv_mode,
            max_streams=max_streams,
            enable_df2=bool(load_drafter),
            cache_dir=cache_dir,
            device=device,
            trace_mb=trace_mb,
            headroom_gb=headroom_gb,
            num_tree_pages=num_tree_pages,
            alloc_kv=True,
            prefill_fidelity=prefill_fidelity,
            prefill_fp32_acc=prefill_fp32_acc,
        )
        # Allow explicit fast_ar override (note: on tt-metal 0.20.0, ND=4 requires FABRIC_1D + Topology.Linear, fast_ar=False per #62!)
        eff_mgd = mgd_path or os.environ.get("TT_MESH_GRAPH_DESC_PATH", "")
        if self.nd == 2:
            ar_links = 4 if "2cable" in eff_mgd.lower() else 2
            self.ccl = MuseCCL(self.device, self.nd, num_links=ar_links, fast_ar=fast_ar)
        elif self.nd == 4:
            self.ccl = MuseCCL(self.device, self.nd, num_links=2, topology=ttnn.Topology.Linear, fast_ar=bool(fast_ar) if fast_ar is not None else False)
        elif fast_ar is not None and self.nd > 1:
            self.ccl = MuseCCL(self.device, self.nd, fast_ar=fast_ar)

        t_df = time.perf_counter()
        self.use_trace = bool(use_trace)
        self.verify_hifi2 = bool(verify_hifi2)
        self.max_glob_pages_trace = min(int(max_glob_pages_trace), max(128, int(self.kv_pool.num_tree_pages)))
        self.max_glob_blks_trace = self.max_glob_pages_trace * (KV_PAGE_TOKENS // DEFAULT_BLOCK_SIZE)
        self.swa_blks = self.kv_pool.swa_blocks_per_stream
        self.swa_cap = self.kv_pool.swa_cap

        # PrefillOpt settings
        self.pf_sp = bool(pf_sp and self.nd > 1)
        self.pf_reuse_n = int(pf_reuse_n)
        self.pf_ar_bfp8 = bool(pf_ar_bfp8)
        self.pf_fast_heads = bool(pf_fast_heads)
        self.pf_bf8_ffn = bool(pf_bf8_ffn)
        self.pf_fast_sdpa = bool(pf_fast_sdpa)
        self.pf_direct_bf8_norm = bool(pf_direct_bf8_norm)
        self.pf_bf8_swa_kv_only = bool(pf_bf8_swa_kv_only)
        self.pf_bf8_swa_mask = bool(pf_bf8_swa_mask)
        self._pf_ckc_cache: Dict[Tuple[str, bool], object] = {}
        self._pf_sdpa_pc_cache: Dict[Tuple[int, int, bool], object] = {}
        self._pf_swa_masks: Dict[Tuple[int, int, str], object] = {}
        self._pf_emb_norm_bufs: Dict[int, torch.Tensor] = {}

        self.load_drafter = bool(load_drafter)
        if self.load_drafter:
            # Attach BF8 DFlash2 drafter (strictly bfloat8_b linear weights!)
            _ag_fc = (
                (lambda x, _nl=self.ccl.num_links, _t=self.ccl.topology: ttnn.all_gather(x, dim=-1, num_links=_nl, topology=_t))
                if self.is_mesh else None
            )
            self.drafter = MuseDF2(
                self.device,
                ckpt_path=df2_ckpt_path,
                tp=self.nd,
                rank=0,
                max_streams=self.max_streams,
                use_cache=True,
                cache_dir=self.cache_dir,
                all_reduce_fn=self.ccl.all_reduce if self.is_mesh else None,
                all_gather_fc_fn=_ag_fc,
            )
        else:
            self.drafter = None
        self.vops = MuseVerifyOps(self.device)

        # Precompute host RoPE table (matches MuseRopeCache exactly)
        self._cos_tab_cpu, self._sin_tab_cpu = build_rope_tables(max_rope_len, C.HD, C.ROPE_THETA)
        self._cos_tab_cpu = self._cos_tab_cpu[0, 0]  # [max_len, HD] bf16
        self._sin_tab_cpu = self._sin_tab_cpu[0, 0]  # [max_len, HD] bf16

        # Pre-cache fast AVX2 embedding lookup
        self._fast_embed = None
        try:
            from muse_embed_fast import FastEmbedNVFP4
            self._fast_embed = FastEmbedNVFP4(npz_path=self.embed_npz_path, so_path=os.path.join(self.cache_dir, "muse_embed_fast.so"))
        except Exception as _exc:
            print(f"[MuseDF2Engine] FastEmbedNVFP4 unavailable ({_exc}), using numpy fallback", flush=True)
        self._mask_emb_raw = self.embed.lookup([C.DF_MASK_ID])[0]  # [H] fp32
        self._mask_emb_bf16 = self._mask_emb_raw.to(torch.bfloat16)
        self._verbose_pf = os.environ.get("MUSE_VERBOSE_PF", "0") == "1"

        # Active stream state
        self.streams: Dict[int, _StreamState] = {}

        # Per-B persistent buffers & captured TT-Metal traces
        self._vbufs: Dict[int, dict] = {}
        self._v_traces: Dict[Tuple[int, int], object] = {}
        self._d_traces: Dict[int, tuple] = {}
        self._oncard_traces: OrderedDict = OrderedDict()
        self.max_oncard_traces: int = max(2, int(os.environ.get('MUSE_MAX_ONCARD_TRACES', '8')))
        self._oncard_warmed: set = set()
        self._oncard_sids_key: Dict[int, tuple] = {}
        self._last_step_oncard: bool = False
        self._pt_cache_key: Dict[int, tuple] = {}
        self._h_d_emb_cache: Dict[int, torch.Tensor] = {}
        self._h_v_emb_cache: Dict[int, torch.Tensor] = {}
        self._embed_rm_bufs: Dict[str, object] = {}

        # 100% On-Card Single-Trace Decode Loop (auto-ON for ND=1 and ND=2!)
        self.use_oncard_loop = (
            self.load_drafter
            and self.use_trace
            and self.nd in (1, 2)
            and os.environ.get("MUSE_ONCARD_LOOP", "1") == "1"
        )
        self.embed_dev = None
        self.topk_merge = None
        self._unpack_acc = None
        if self.use_oncard_loop:
            from muse_embed_dev import MuseEmbedDev
            from muse_topk_merge import MuseTopKMerge, unpack_accepted_out
            self.embed_dev = MuseEmbedDev(
                self.device,
                norms=self.norms,
                npz_path=self.embed_npz_path,
                max_pos=max_rope_len,
            )
            self.topk_merge = MuseTopKMerge(self.device, nd=self.nd, link_idx=0)
            self._unpack_acc = unpack_accepted_out

        # Probe whether bsfp4_dense BsDenseMM / BsLmhTopK support MT > 4 natively lazily
        self._bs_supports_mt8: Optional[bool] = None
        self._bs_lmh_supports_mt8: Optional[bool] = None

        self._dummy_u32 = ttnn.from_torch(
            torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )

        _want_idx = (os.environ.get('MUSE_LIGHTNING_INDEXER', '0') == '1') if use_lightning_indexer is None else bool(use_lightning_indexer)
        self.lightning_indexer = None
        if _want_idx:
            from muse_lightning_indexer import DEFAULT_INDEXER_DIR, MuseRuntimeLightningIndexer
            self.lightning_indexer = MuseRuntimeLightningIndexer(
                self,
                idx_dir=(indexer_dir or os.environ.get('MUSE_INDEXER_DIR') or DEFAULT_INDEXER_DIR),
                top_k=(int(indexer_top_k) if indexer_top_k is not None else int(os.environ.get('MUSE_INDEXER_TOPK', '128'))),
                min_ctx=(int(indexer_min_ctx) if indexer_min_ctx is not None else int(os.environ.get('MUSE_INDEXER_MIN_CTX', '16384'))),
                refresh_every=(int(indexer_refresh_every) if indexer_refresh_every is not None else int(os.environ.get('MUSE_INDEXER_REFRESH', '1'))),
                sparse_prefill=((os.environ.get('MUSE_SPARSE_PREFILL', '0') == '1') if sparse_prefill is None else bool(sparse_prefill)),
            )

        self.stats_timings = {
            "cycles": 0, "verify_ms": 0.0, "accept_ms": 0.0, "draft_ms": 0.0,
            "emb_ms": 0.0, "emb_lu_ms": 0.0, "emb_h2d_ms": 0.0,
            "rope_h2d_ms": 0.0, "pt_h2d_ms": 0.0,
            "drf_h2d_ms": 0.0, "drf_dev_ms": 0.0,
            "total_ms": 0.0, "accepted_toks": 0,
        }
        print(
            f"[MuseDF2Engine] drafter ready in {time.perf_counter()-t_df:.1f}s "
            f"(nd={self.nd}, kv={kv_mode}, max_s={self.max_streams}, trace={self.use_trace}, "
            f"oncard={self.use_oncard_loop}, sp_pf={self.pf_sp}, pf_fid={prefill_fidelity}, "
            f"fast_ar={self.ccl._fast_ar is not None}, swa_cap={self.swa_cap}, df2_load={f'{self.drafter.load_ms:.0f}ms' if self.drafter is not None else 'skipped'})",
            flush=True,
        )

    def set_lightning_indexer_mode(self, enabled: bool = True, top_k: Optional[int] = None, min_ctx: Optional[int] = None, refresh_every: Optional[int] = None, sparse_prefill: Optional[bool] = None, pf_top_k: Optional[int] = None, pf_tail_blks: Optional[int] = None, pf_min_ctx: Optional[int] = None, **kwargs):
        if self.lightning_indexer is None:
            raise RuntimeError('Engine initialized without use_lightning_indexer=True')
        self.lightning_indexer.set_mode(enabled=enabled, top_k=top_k, min_ctx=min_ctx, refresh_every=refresh_every, sparse_prefill=sparse_prefill, pf_top_k=pf_top_k, pf_tail_blks=pf_tail_blks, pf_min_ctx=pf_min_ctx, **kwargs)

    def reset_stats(self):
        for k in self.stats_timings:
            self.stats_timings[k] = 0 if k in ("cycles", "accepted_toks") else 0.0

    # -----------------------------------------------------------------------
    # Exact multi-rank vocab Top-K gather (shifts rank r IDs by + r * v_loc!)
    # -----------------------------------------------------------------------
    def _gather_vocab_topk(self, vals, ids, m_valid: int, k: int):
        if self.nd == 1:
            v = ttnn.to_torch(vals).float().reshape(-1, 16)[:m_valid, :k]
            i = ttnn.to_torch(ids).to(torch.int64).reshape(-1, 16)[:m_valid, :k]
            return v, i
        v_loc = self.tpc.v_loc
        mc = getattr(self, "_mc_cat3", None)
        if mc is None:
            mc = ttnn.ConcatMeshToTensor(self.device, dim=1)
            self._mc_cat3 = mc
        v_all = ttnn.to_torch(vals, mesh_composer=mc).float()      # [1, nd, M_val, 16]
        i_all = ttnn.to_torch(ids, mesh_composer=mc).to(torch.int64)
        offs = torch.arange(self.nd, dtype=torch.int64).view(1, self.nd, 1, 1) * v_loc
        i_all = i_all + offs
        v_cat = v_all[0, :, :m_valid, :k].permute(1, 0, 2).reshape(m_valid, self.nd * k)
        i_cat = i_all[0, :, :m_valid, :k].permute(1, 0, 2).reshape(m_valid, self.nd * k)
        if k == 1:
            sel = torch.argmax(v_cat, dim=-1, keepdim=True)
            return torch.gather(v_cat, -1, sel), torch.gather(i_cat, -1, sel)
        topv, sel = torch.topk(v_cat, k, dim=-1)
        return topv, torch.gather(i_cat, -1, sel)

    # -----------------------------------------------------------------------
    # Flexible BsDenseMM / BsLmhTopK wrappers (native MT<=4 or MT=6,8; 2x fallback!)
    # -----------------------------------------------------------------------
    def _bs_mm_flex(self, x, w, fuse_swiglu: bool = False, hifi2: bool = True):
        M = int(x.shape[2])
        MT = M // 32
        if MT <= 4:
            return self.bs_mm(x, w, fuse_swiglu=fuse_swiglu, hifi2=hifi2)
        if self._bs_supports_mt8 is None:
            try:
                out = self.bs_mm(x, w, fuse_swiglu=fuse_swiglu, hifi2=hifi2)
                self._bs_supports_mt8 = True
                return out
            except (AssertionError, RuntimeError):
                self._bs_supports_mt8 = False
        if self._bs_supports_mt8:
            return self.bs_mm(x, w, fuse_swiglu=fuse_swiglu, hifi2=hifi2)
        K = int(x.shape[3])
        x0 = ttnn.slice(x, [0, 0, 0, 0], [1, 1, 128, K])
        x1 = ttnn.slice(x, [0, 0, 128, 0], [1, 1, M, K])
        y0 = self.bs_mm(x0, w, fuse_swiglu=fuse_swiglu, hifi2=hifi2)
        y1 = self.bs_mm(x1, w, fuse_swiglu=fuse_swiglu, hifi2=hifi2)
        return ttnn.concat([y0, y1], dim=2)

    def _bs_lmh_flex(self, x, w, m_valid: int, topk: int, out_vals=None, out_ids=None, hifi2: bool = True):
        M = int(x.shape[2])
        MT = M // 32
        ve = min(C.V, self.tpc.v_loc)
        if MT <= 4:
            return self.bs_lmh(
                x, w, m_valid=m_valid, topk=topk, valid_end=ve,
                out_vals=out_vals, out_ids=out_ids, hifi2=hifi2,
            )
        if self._bs_lmh_supports_mt8 is None:
            try:
                out_lmh = self.bs_lmh(
                    x, w, m_valid=m_valid, topk=topk, valid_end=ve,
                    out_vals=out_vals, out_ids=out_ids, hifi2=hifi2,
                )
                self._bs_lmh_supports_mt8 = True
                return out_lmh
            except (AssertionError, RuntimeError):
                self._bs_lmh_supports_mt8 = False
        if self._bs_lmh_supports_mt8:
            return self.bs_lmh(
                x, w, m_valid=m_valid, topk=topk, valid_end=ve,
                out_vals=out_vals, out_ids=out_ids, hifi2=hifi2,
            )
        # Fallback: 2x slices of MT <= 4 (128 rows + remainder)
        K = int(x.shape[3])
        x0 = ttnn.slice(x, [0, 0, 0, 0], [1, 1, 128, K])
        x1 = ttnn.slice(x, [0, 0, 128, 0], [1, 1, M, K])
        m1 = max(16, m_valid - 128)
        v0, i0 = self.bs_lmh(x0, w, m_valid=128, topk=topk, valid_end=ve, hifi2=hifi2)
        v1, i1 = self.bs_lmh(x1, w, m_valid=m1, topk=topk, valid_end=ve, hifi2=hifi2)
        v_cat = ttnn.concat([v0, v1], dim=2)
        i_cat = ttnn.concat([i0, i1], dim=2)
        if out_vals is not None:
            ttnn.copy(v_cat, out_vals)
            v_cat = out_vals
        if out_ids is not None:
            ttnn.copy(i_cat, out_ids)
            i_cat = out_ids
        return v_cat, i_cat

    # -----------------------------------------------------------------------
    # Fast embedding & RoPE host->device builders
    # -----------------------------------------------------------------------
    def _build_target_emb_torch(self, token_rows: Sequence[Sequence[int]], M_pad: int) -> torch.Tensor:
        flat = [tok for row in token_rows for tok in row]
        n = len(flat)
        out = self._h_v_emb_cache.get(M_pad)
        if out is None:
            out = torch.zeros(M_pad, C.H, dtype=torch.bfloat16)
            self._h_v_emb_cache[M_pad] = out
        if self._fast_embed is not None:
            self._fast_embed.lookup_into(flat, out_norm=out[:n])
            if M_pad > n:
                out[n:].zero_()
            return out.reshape(1, 1, M_pad, C.H)
        raw = self.embed.lookup(flat)
        rms = torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + C.RMS_NORM_EPS)
        out[:n].copy_((raw * rms).to(torch.bfloat16))
        if M_pad > n:
            out[n:].zero_()
        return out.reshape(1, 1, M_pad, C.H)

    def _build_df2_emb_torch(self, anchors: Sequence[int], M_pad: int) -> torch.Tensor:
        B = len(anchors)
        out = self._h_d_emb_cache.get(M_pad)
        if out is None:
            out = torch.zeros(M_pad, C.H, dtype=torch.bfloat16)
            for b in range(M_pad // DF_BLOCK):
                r0 = b * DF_BLOCK
                out[r0 + 1 : r0 + DF_BLOCK] = self._mask_emb_bf16
            self._h_d_emb_cache[M_pad] = out
        if self._fast_embed is not None:
            tmp = getattr(self, "_h_anc_tmp", None)
            if tmp is None or tmp.shape[0] < B:
                tmp = torch.empty(16, C.H, dtype=torch.bfloat16)
                self._h_anc_tmp = tmp
            self._fast_embed.lookup_into(anchors, out_raw=tmp[:B])
            for b in range(B):
                out[b * DF_BLOCK].copy_(tmp[b])
            return out.reshape(1, 1, M_pad, C.H)
        anc_emb = self.embed.lookup(anchors).to(torch.bfloat16)
        for b in range(B):
            out[b * DF_BLOCK].copy_(anc_emb[b])
        return out.reshape(1, 1, M_pad, C.H)

    def _upload_bf16_tile_fast(self, host_t: torch.Tensor, dev_tile_t, key: str):
        """Fast H2D into persistent ROW_MAJOR bf16 buffer -> device to_layout(TILE)."""
        rm_buf = self._embed_rm_bufs.get(key)
        mm = self._rep_mapper if self.is_mesh else None
        mk = {"mesh_mapper": mm} if mm else {}
        if rm_buf is None or tuple(rm_buf.shape) != tuple(host_t.shape):
            rm_buf = ttnn.from_torch(
                host_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **mk,
            )
            self._embed_rm_bufs[key] = rm_buf
        else:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(host_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, **mk),
                rm_buf,
            )
        t_tmp = ttnn.to_layout(rm_buf, ttnn.TILE_LAYOUT)
        ttnn.copy(t_tmp, dev_tile_t)

    def _build_rope_torch(self, positions: Sequence[int], M_pad: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(positions)
        B_pad = M_pad // DF_BLOCK
        idx = [torch.arange(int(positions[b]) if b < B else 0, (int(positions[b]) if b < B else 0) + DF_BLOCK)
               for b in range(B_pad)]
        pos = torch.cat(idx, dim=0)
        return (
            self._cos_tab_cpu[pos].reshape(1, 1, M_pad, C.HD).contiguous(),
            self._sin_tab_cpu[pos].reshape(1, 1, M_pad, C.HD).contiguous(),
        )

    def _upload_into(self, host_t: torch.Tensor, dev_t, dtype, layout):
        mm = self._rep_mapper if self.is_mesh else None
        ht = ttnn.from_torch(host_t, dtype=dtype, layout=layout, **({"mesh_mapper": mm} if mm else {}))
        ttnn.copy_host_to_device_tensor(ht, dev_t)

    def _depth_bucket(self, max_pos: int) -> int:
        if max_pos <= 2048:
            return 2048
        if max_pos <= 16384:
            return 16384
        if max_pos <= 65536:
            return 65536
        return 131072

    def _ensure_vbufs(self, B: int) -> dict:
        vb = self._vbufs.get(B)
        if vb is not None:
            return vb
        M_pad = ((B * DF_BLOCK + 31) // 32) * 32
        M_valid = B * DF_BLOCK
        rk = {"mesh_mapper": self._rep_mapper} if self.is_mesh else {}
        def _alloc(t, dt, lay):
            return ttnn.from_torch(t, dtype=dt, layout=lay, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk)
        vb = {
            "B": B, "M_pad": M_pad, "M_valid": M_valid,
            "v_emb": _alloc(torch.zeros(1, 1, M_pad, C.H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "v_cos": _alloc(torch.zeros(1, 1, M_pad, C.HD, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "v_sin": _alloc(torch.zeros(1, 1, M_pad, C.HD, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "v_pt_glob": _alloc(torch.zeros(B, self.max_glob_blks_trace, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "v_pt_swa": _alloc(torch.zeros(B, self.swa_blks, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "v_pos": _alloc(torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "d_emb": _alloc(torch.zeros(1, 1, M_pad, C.H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "d_cos": _alloc(torch.zeros(1, 1, M_pad, C.HD, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "d_sin": _alloc(torch.zeros(1, 1, M_pad, C.HD, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "d_keep": _alloc(torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "d_ls": _alloc(torch.zeros(1, 1, 1, 64, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "d_anc": _alloc(torch.zeros(1, 1, 1, 64, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "next_pos_d": _alloc(torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "draft_toks_d": _alloc(torch.zeros(B, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "tok_ids_d": (self.topk_merge.alloc_tok_ids(B, N_DRAFT) if self.topk_merge is not None else None),
            "accepted_out": (self.topk_merge.alloc_accepted_out(B) if self.topk_merge is not None else None),
            "taps": [
                _alloc(torch.zeros(1, 1, M_pad, C.H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                for _ in range(len(TAP_OUT_LAYERS))
            ],
            "pred_vals": _alloc(torch.zeros(1, 1, M_valid, 16, dtype=torch.float32), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            "pred_ids": _alloc(torch.zeros(1, 1, M_valid, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "d_vals16": _alloc(torch.zeros(1, 1, M_valid, 16, dtype=torch.float32), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            "d_ids16": _alloc(torch.zeros(1, 1, M_valid, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "sel_cv": _alloc(torch.zeros(B * N_DRAFT, 16, dtype=torch.float32), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            "sel_ci": _alloc(torch.zeros(B * N_DRAFT, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "h_sel_cv": torch.zeros(B * N_DRAFT, 16, dtype=torch.float32),
            "h_sel_ci": torch.zeros(B * N_DRAFT, 16, dtype=torch.int32),
            "h_pos": torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            "h_keep": torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            "h_ls": torch.zeros(1, 1, 1, 64, dtype=torch.int32),
            "h_anc": torch.zeros(1, 1, 1, 64, dtype=torch.int32),
            "h_pt_glob": torch.zeros(B, self.max_glob_blks_trace, dtype=torch.int32),
            "h_pt_swa": torch.zeros(B, self.swa_blks, dtype=torch.int32),
        }
        self._vbufs[B] = vb
        return vb

    # -----------------------------------------------------------------------
    # Multi-card-safe SWA & DF2 KV ring snapshot/restore helpers
    # -----------------------------------------------------------------------
    def _restore_swa_stream_all(self, stream: int, swa_k_list, swa_v_list, pos: int):
        """Restore per-rank SWA ring buffer [nd, nkv_loc, valid_len, HD] (or [nkv_loc, valid_len, HD] for ND=1)
        strictly on-device via muse_swa_ring_write_dm (ZERO full-pool D2H/H2D!)."""
        kvp = self.kv_pool
        nkv = self.tpc.nkv_loc
        sm = self._shard_mapper if self.nd > 1 else None
        mk = {"mesh_mapper": sm} if sm is not None else {}
        for idx, l in enumerate(C.SWA_LAYERS):
            k_all = swa_k_list[idx]
            v_all = swa_v_list[idx]
            if self.nd == 1:
                valid_len = int(k_all.shape[1])
                k_src_t = k_all.unsqueeze(0)
                v_src_t = v_all.unsqueeze(0)
            else:
                valid_len = int(k_all.shape[2])
                k_src_t = k_all
                v_src_t = v_all
            pad_len = ((valid_len + 31) // 32) * 32
            if pad_len > valid_len:
                if self.nd == 1:
                    k_src_t = torch.cat([k_src_t, torch.zeros(1, nkv, pad_len - valid_len, C.HD, dtype=k_src_t.dtype)], dim=2)
                    v_src_t = torch.cat([v_src_t, torch.zeros(1, nkv, pad_len - valid_len, C.HD, dtype=v_src_t.dtype)], dim=2)
                else:
                    k_src_t = torch.cat([k_src_t, torch.zeros(self.nd, nkv, pad_len - valid_len, C.HD, dtype=k_src_t.dtype)], dim=2)
                    v_src_t = torch.cat([v_src_t, torch.zeros(self.nd, nkv, pad_len - valid_len, C.HD, dtype=v_src_t.dtype)], dim=2)
            sk_d = ttnn.from_torch(
                k_src_t.to(torch.bfloat16).contiguous(), dtype=kvp.swa_tt_dtype, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **mk,
            )
            sv_d = ttnn.from_torch(
                v_src_t.to(torch.bfloat16).contiguous(), dtype=kvp.swa_tt_dtype, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **mk,
            )
            self.vops.ring_write(
                sk_d, sv_d, kvp.swa_k[l], kvp.swa_v[l],
                stream_idx=stream, start_abs=max(0, int(pos) - valid_len), src_off=0, n_valid=valid_len,
                nkv_loc=nkv, is_df2=False, swa_blks=kvp.swa_blocks_per_stream, win_rows=kvp.swa_cap,
            )
        kvp.swa_pos[stream] = int(pos)

    def _snapshot_swa_stream_all(self, stream: int, pos: int):
        if self.nd == 1:
            return self.kv_pool.snapshot_swa_stream(stream, pos, out_dtype="bf16")
        kvp = self.kv_pool
        valid_len = min(int(pos), C.SWA_WINDOW)
        start_abs = int(pos) - valid_len
        b0 = stream * kvp.swa_blocks_per_stream
        b1 = b0 + kvp.swa_blocks_per_stream
        nkv = self.tpc.nkv_loc
        ridx = torch.tensor([(start_abs + i) % kvp.swa_cap for i in range(valid_len)], dtype=torch.long)
        out_k, out_v = [], []
        for l in C.SWA_LAYERS:
            k_devs = ttnn.get_device_tensors(kvp.swa_k[l])
            v_devs = ttnn.get_device_tensors(kvp.swa_v[l])
            kr_l, vr_l = [], []
            for r in range(self.nd):
                kt = ttnn.to_torch(k_devs[r])
                vt = ttnn.to_torch(v_devs[r])
                kl = kt[b0:b1].permute(1, 0, 2, 3).reshape(nkv, kvp.swa_cap, C.HD)
                vl = vt[b0:b1].permute(1, 0, 2, 3).reshape(nkv, kvp.swa_cap, C.HD)
                kr_l.append(kl[:, ridx, :].to(torch.bfloat16))
                vr_l.append(vl[:, ridx, :].to(torch.bfloat16))
            out_k.append(torch.stack(kr_l, dim=0).contiguous())
            out_v.append(torch.stack(vr_l, dim=0).contiguous())
        return out_k, out_v

    def _df2_append_prefill(self, stream_idx: int, taps_list: List[torch.Tensor], start_pos: int = 0):
        T = int(taps_list[0].shape[0])
        if T <= 0:
            return
        if T > DF_WINDOW:
            start_pos = start_pos + (T - DF_WINDOW)
            taps_list = [t[-DF_WINDOW:] for t in taps_list]
            T = DF_WINDOW

        dft = self.drafter
        off = 0
        while off < T:
            n = min(1024, T - off)
            n_pad = max(32, (n + 31) // 32 * 32)
            cat_cpu = torch.cat([t[off : off + n].to(torch.bfloat16) for t in taps_list], dim=-1)
            if n_pad > n:
                cat_cpu = torch.cat([cat_cpu, torch.zeros(n_pad - n, 5 * C.H, dtype=torch.bfloat16)], dim=0)
            cat_d = ttnn.from_torch(
                cat_cpu.reshape(1, 1, n_pad, 5 * C.H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )
            ctx = dft._mm(cat_d, dft.fc_w)
            if dft.all_gather_fc_fn is not None:
                ctx = dft.all_gather_fc_fn(ctx)
            ctx = dft.rmsn(ctx, dft.hidden_norm_w)

            pos_idx = torch.arange(start_pos + off, start_pos + off + n_pad)
            cos_pd = ttnn.from_torch(
                self._cos_tab_cpu[pos_idx].reshape(1, 1, n_pad, C.HD).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )
            sin_pd = ttnn.from_torch(
                self._sin_tab_cpu[pos_idx].reshape(1, 1, n_pad, C.HD).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )
            for l in range(len(dft.layers)):
                qkv = ttnn.matmul(ctx, dft.layers[l]["qkv_w"], compute_kernel_config=dft.ckc, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                self.vops.df2_ring_scatter(
                    qkv, cos_pd, sin_pd, dft.layers[l]["k_nw"],
                    self._dummy_u32, self._dummy_u32,
                    dft.k_buf[l], dft.v_buf[l],
                    verify_mode=False, B=1, df_nh=dft.nh_loc, df_nkv=dft.nkv_loc,
                    stream_idx=stream_idx, start_pos=start_pos + off, n_valid=n,
                )
            off += n
        dft.pos[stream_idx] = start_pos + T
        ttnn.synchronize_device(self.device)

    def _df2_snapshot_dev_ring(self, stream_idx: int, pos: int) -> dict:
        dft = self.drafter
        k_list, v_list = [], []
        for l in range(len(dft.layers)):
            if self.is_mesh:
                kt = torch.cat([ttnn.to_torch(t)[stream_idx, :, :DF_WINDOW, :].clone()
                                for t in ttnn.get_device_tensors(dft.k_buf[l])], dim=0)
                vt = torch.cat([ttnn.to_torch(t)[stream_idx, :, :DF_WINDOW, :].clone()
                                for t in ttnn.get_device_tensors(dft.v_buf[l])], dim=0)
            else:
                kt = ttnn.to_torch(dft.k_buf[l])[stream_idx, :, :DF_WINDOW, :].clone()
                vt = ttnn.to_torch(dft.v_buf[l])[stream_idx, :, :DF_WINDOW, :].clone()
            k_list.append(kt)
            v_list.append(vt)
        return {"pos": int(pos), "k_list": k_list, "v_list": v_list}

    def _df2_restore_dev_ring(self, stream_idx: int, ckpt: dict):
        """Restore 1 stream's DF2 context KV ring strictly on-device (ZERO full-pool D2H/H2D!)."""
        dft = self.drafter
        sm = ttnn.ShardTensorToMesh(self.device, dim=1) if self.is_mesh else None
        mk = {"mesh_mapper": sm} if sm is not None else {}
        for l in range(len(dft.layers)):
            kl = ckpt["k_list"][l].unsqueeze(0).to(torch.bfloat16).contiguous()  # [1, nkv_total, 2048, HD]
            vl = ckpt["v_list"][l].unsqueeze(0).to(torch.bfloat16).contiguous()
            sk_d = ttnn.from_torch(kl, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **mk)
            sv_d = ttnn.from_torch(vl, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **mk)
            self.vops.ring_write(
                sk_d, sv_d, dft.k_buf[l], dft.v_buf[l],
                stream_idx=stream_idx, start_abs=0, src_off=0, n_valid=DF_WINDOW,
                nkv_loc=dft.nkv_loc, is_df2=True, swa_blks=1, win_rows=DF_WINDOW, kv_nt=DF_KV_NT,
            )
        dft.pos[stream_idx] = int(ckpt["pos"])

    # -----------------------------------------------------------------------
    # Fast MusePrefillOpt-parity Prefill with exact tap capture [0,12,24,36,48]
    # -----------------------------------------------------------------------
    def _pf_get_ckc(self, fid_name: str, fp32_acc: bool):
        key = (fid_name, bool(fp32_acc))
        ckc = self._pf_ckc_cache.get(key)
        if ckc is None:
            ckc = ttnn.init_device_compute_kernel_config(
                self.device.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, fid_name),
                math_approx_mode=False,
                fp32_dest_acc_en=bool(fp32_acc),
                packer_l1_acc=True,
            )
            self._pf_ckc_cache[key] = ckc
        return ckc

    def _pf_get_sdpa_pc(self, q_chunk: int, k_chunk: int, exp_approx: bool = False):
        key = (int(q_chunk), int(k_chunk), bool(exp_approx))
        pc = self._pf_sdpa_pc_cache.get(key)
        if pc is None:
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                q_chunk_size=int(q_chunk), k_chunk_size=int(k_chunk), exp_approx_mode=bool(exp_approx),
            )
            self._pf_sdpa_pc_cache[key] = pc
        return pc

    def _pf_get_swa_mask(self, q_len: int, prev_len: int, use_bf8: bool = False):
        key = (q_len, prev_len, "bf8" if use_bf8 else "bf16")
        m = self._pf_swa_masks.get(key)
        if m is None:
            k_len = prev_len + q_len
            qi = torch.arange(prev_len, k_len).view(q_len, 1)
            kj = torch.arange(0, k_len).view(1, k_len)
            ok = (kj <= qi) & ((qi - kj) < C.SWA_WINDOW)
            mt = torch.where(ok, 0.0, -1.0e4).reshape(1, 1, q_len, k_len).to(torch.bfloat16)
            m = ttnn.from_torch(
                mt, dtype=(ttnn.bfloat8_b if use_bf8 else ttnn.bfloat16), layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )
            self._pf_swa_masks[key] = m
        return m

    def _pf_embed_fast(self, ids: Sequence[int], pad_to: int, sp_shard: bool):
        T = len(ids)
        if self._fast_embed is not None:
            buf = self._pf_emb_norm_bufs.get(pad_to)
            if buf is None:
                buf = torch.zeros((pad_to, C.H), dtype=torch.bfloat16)
                self._pf_emb_norm_bufs[pad_to] = buf
            if pad_to > T:
                buf[T:].zero_()
            self._fast_embed.lookup_into(ids, out_raw=None, out_norm=buf[:T], eps=C.RMS_NORM_EPS)
            if sp_shard and self.nd > 1:
                x_rm = ttnn.from_torch(
                    buf.reshape(self.nd, 1, pad_to // self.nd, C.H),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard_mapper,
                )
            else:
                x_rm = ttnn.from_torch(
                    buf.reshape(1, 1, pad_to, C.H),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
                )
            return ttnn.to_layout(x_rm, ttnn.TILE_LAYOUT)
        raw, _ = self._embed_to_device(ids, pad_to, apply_rms=True)
        if sp_shard and self.nd > 1:
            raw_host = ttnn.to_torch(ttnn.get_device_tensors(raw)[0]) if self.is_mesh else ttnn.to_torch(raw)
            return ttnn.from_torch(
                raw_host.reshape(self.nd, 1, pad_to // self.nd, C.H),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard_mapper,
            )
        return raw

    def _prefill_with_taps(
        self,
        ids: Sequence[int],
        page_table_host: torch.Tensor,
        stream: int,
        start_pos: int = 0,
        swa_prev_host: Optional[Tuple[list, list]] = None,
        chunk_size: int = 2048,
        need_swa_host: bool = False,
        teacher_capture: Optional[dict] = None,
        last_idx_qw_out: Optional[list] = None,
    ):
        T = len(ids)
        total_end = start_pos + T
        mm_ckc = self._pf_get_ckc(self.prefill_fidelity, self.prefill_fp32_acc)
        sdpa_ckc = self._pf_get_ckc("LoFi", False) if self.pf_fast_sdpa else self._pf_get_ckc("HiFi2", True)
        q_loc, kv_loc = self.tpc.q_loc, self.tpc.kv_loc
        nh_loc, nkv_loc, i_loc = self.tpc.nh_loc, self.tpc.nkv_loc, self.tpc.i_loc
        nl = self.ccl.num_links
        topo = self.ccl.topology
        swa_is_bf8 = (self.kv_pool is not None and self.kv_pool.swa_dtype_str == "bf8")
        use_sp_base = self.pf_sp and self.nd > 1
        pad_align = max(128, self.nd * 32)
        reuse_n = max(1, self.pf_reuse_n)

        pt_full_d = ttnn.from_torch(
            page_table_host.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )
        swa_prev: Dict[int, Tuple[object, object]] = {}
        if swa_prev_host is not None:
            kl0, vl0 = swa_prev_host
            for idx, l in enumerate(C.SWA_LAYERS):
                if self.nd == 1:
                    kt = ttnn.from_torch(kl0[idx].unsqueeze(0).to(torch.bfloat16),
                                         dtype=(ttnn.bfloat8_b if (self.pf_bf8_swa_kv_only and swa_is_bf8) else ttnn.bfloat16),
                                         layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    vt = ttnn.from_torch(vl0[idx].unsqueeze(0).to(torch.bfloat16),
                                         dtype=(ttnn.bfloat8_b if (self.pf_bf8_swa_kv_only and swa_is_bf8) else ttnn.bfloat16),
                                         layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                else:
                    # [nd, nkv_loc, valid_len, HD] -> shard dim=0!
                    dt_s = ttnn.bfloat8_b if (self.pf_bf8_swa_kv_only and swa_is_bf8) else ttnn.bfloat16
                    kt = ttnn.from_torch(kl0[idx].to(torch.bfloat16), dtype=dt_s, layout=ttnn.TILE_LAYOUT,
                                         device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard_mapper)
                    vt = ttnn.from_torch(vl0[idx].to(torch.bfloat16), dtype=dt_s, layout=ttnn.TILE_LAYOUT,
                                         device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard_mapper)
                swa_prev[l] = (kt, vt)

        cap_q_pos = None
        cap_cr = 0
        if teacher_capture is not None:
            if start_pos != 0:
                raise ValueError(f"teacher_capture requires start_pos=0, got {start_pos}")
            cap_cr = int(teacher_capture["compress_ratio"])
            if cap_cr <= 0 or (chunk_size % cap_cr) != 0:
                raise ValueError(f"chunk_size={chunk_size} must be divisible by compress_ratio={cap_cr}")
            cap_q_pos = torch.as_tensor(teacher_capture["query_pos"], dtype=torch.int64, device="cpu").reshape(-1).contiguous()
            if cap_q_pos.numel() > 0:
                if int(cap_q_pos[0].item()) < 0 or int(cap_q_pos[-1].item()) >= T:
                    raise ValueError(f"query_pos out of range [0, {T})")
                if cap_q_pos.numel() > 1 and not bool((cap_q_pos[1:] > cap_q_pos[:-1]).all()):
                    raise ValueError("teacher_capture['query_pos'] must be strictly sorted and unique")

        tap_pos = {lid: i for i, lid in enumerate(TAP_OUT_LAYERS)}
        need_taps_from = (total_end + 1) if teacher_capture is not None else max(start_pos, total_end - DF_WINDOW)
        taps_accum: List[List[torch.Tensor]] = [[] for _ in range(len(TAP_OUT_LAYERS))]

        def _capture_chunk_taps(chunk_taps_d, c_pos: int, c_len: int, use_sp: bool):
            c_end = c_pos + c_len
            if c_end <= need_taps_from:
                return
            lo = max(0, need_taps_from - c_pos)
            for ti, td in enumerate(chunk_taps_d):
                if use_sp:
                    td_full = ttnn.all_gather(td, dim=2, num_links=nl, topology=topo)
                    td_h = ttnn.to_torch(ttnn.get_device_tensors(td_full)[0]) if self.is_mesh else ttnn.to_torch(td_full)
                else:
                    td_h = ttnn.to_torch(ttnn.get_device_tensors(td)[0]) if self.is_mesh else ttnn.to_torch(td)
                taps_accum[ti].append(td_h.reshape(-1, C.H)[lo:c_len].to(torch.bfloat16).contiguous())

        def _ar_or_rs(x, wb, use_sp: bool, use_d_bf8: bool):
            out_dt = ttnn.bfloat8_b if (self.pf_ar_bfp8 and self.nd > 1) else ttnn.bfloat16
            y = ttnn.matmul(x, wb, dtype=out_dt, compute_kernel_config=mm_ckc)
            if self.nd > 1:
                y = ttnn.reduce_scatter(y, dim=2, num_links=nl, topology=topo) if use_sp else ttnn.all_reduce(y, num_links=nl, topology=topo)
                if self.pf_ar_bfp8 and not use_d_bf8:
                    y = ttnn.typecast(y, ttnn.bfloat16)
            return y

        def attn_one(h, l: int, c_pad: int, c_len: int, c_pos: int, pt_shift_d, pos_d, wb_qkvg, wb_o, use_sp: bool, use_d_bf8: bool):
            qkvg = ttnn.matmul(h, wb_qkvg, dtype=ttnn.bfloat16, compute_kernel_config=mm_ckc)
            if self.pf_fast_heads and c_pad >= 32:
                if nkv_loc == 1:
                    qkv_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, c_pad, q_loc + 2 * kv_loc])
                    g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, c_pad, 2 * q_loc + 2 * kv_loc])
                    q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                        qkv_2d, num_heads=nh_loc, num_kv_heads=nkv_loc, transpose_k_heads=False,
                    )
                else:
                    q_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, c_pad, q_loc])
                    k_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, c_pad, q_loc + kv_loc])
                    v_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + kv_loc], [1, 1, c_pad, q_loc + 2 * kv_loc])
                    g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, c_pad, 2 * q_loc + 2 * kv_loc])
                    q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                        q_2d, ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, c_pad, q_loc + 2 * kv_loc]),
                        num_heads=nh_loc, num_kv_heads=nkv_loc, transpose_k_heads=False,
                    )
                    k = ttnn.permute(ttnn.reshape(k_2d, (1, c_pad, nkv_loc, C.HD)), (0, 2, 1, 3))
                    v = ttnn.permute(ttnn.reshape(v_2d, (1, c_pad, nkv_loc, C.HD)), (0, 2, 1, 3))
                g = None
            else:
                q_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, c_pad, q_loc])
                k_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, c_pad, q_loc + kv_loc])
                v_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + kv_loc], [1, 1, c_pad, q_loc + 2 * kv_loc])
                g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, c_pad, 2 * q_loc + 2 * kv_loc])
                q = ttnn.permute(ttnn.reshape(q_2d, (1, c_pad, nh_loc, C.HD)), (0, 2, 1, 3))
                k = ttnn.permute(ttnn.reshape(k_2d, (1, c_pad, nkv_loc, C.HD)), (0, 2, 1, 3))
                v = ttnn.permute(ttnn.reshape(v_2d, (1, c_pad, nkv_loc, C.HD)), (0, 2, 1, 3))
                g = ttnn.permute(ttnn.reshape(g_2d, (1, c_pad, nh_loc, C.HD)), (0, 2, 1, 3))

            qn, kn = qk_rmsnorm(q, k, q_scale=C.QK_SCALE_FACTOR, eps=C.RMS_NORM_EPS, fold_scale_into_q=True)
            is_swa = C.is_swa_layer(l)
            pf_sparse_tuple = None
            if (not is_swa) and (self.lightning_indexer is not None) and (teacher_capture is None):
                _want_sp_pf = (
                    self.lightning_indexer.sparse_prefill
                    and (c_pos >= self.lightning_indexer.pf_min_ctx)
                    and (c_pos + c_len < total_end)
                )
                pf_sparse_tuple = self.lightning_indexer.record_prefill_chunk(
                    l, h, c_pad, c_len, c_pos, page_table_host[0], mm_ckc, want_sparse_pt=_want_sp_pf,
                )
                if last_idx_qw_out is not None and (c_pos + c_len == total_end):
                    last_idx_qw_out[GLOBAL_LAYER_TO_IDX[l]] = self.lightning_indexer.record_last_token_qw(l, h, c_pad, c_len)
            if teacher_capture is not None and not is_swa:
                if (c_pos % cap_cr) != 0:
                    raise ValueError(f"c_pos={c_pos} must be divisible by compress_ratio={cap_cr}")
                q_lo = int(torch.searchsorted(cap_q_pos, c_pos, right=False)) if cap_q_pos.numel() > 0 else 0
                q_hi = int(torch.searchsorted(cap_q_pos, c_pos + c_len, right=False)) if cap_q_pos.numel() > 0 else 0
                oncard_probs = bool(teacher_capture.get("oncard_probs", False))
                quest_layers = teacher_capture.get("quest_layers", ())
                n_full_sub = c_len // cap_cr

                # 1. h_pool (on-card 64x smaller D2H via cached [c_pad//cr, c_pad] mean-pool matmul!) + h_q (only if q_hi > q_lo)
                used_oncard_hpool = False
                if oncard_probs and n_full_sub > 0 and c_len == c_pad and (c_pad % cap_cr) == 0 and (n_full_sub % 32) == 0:
                    pw_d = self._get_hpool_weight(c_pad, cap_cr)
                    hp_d = ttnn.matmul(pw_d, h, dtype=ttnn.bfloat16, compute_kernel_config=mm_ckc)
                    hp_d0 = ttnn.get_device_tensors(hp_d)[0] if self.is_mesh else hp_d
                    hp_host = ttnn.to_torch(hp_d0).reshape(n_full_sub, C.H).to(torch.bfloat16)
                    b0 = c_pos // cap_cr
                    teacher_capture["h_pool"][l][b0 : b0 + n_full_sub].copy_(hp_host)
                    ttnn.deallocate(hp_d)
                    del hp_host
                    used_oncard_hpool = True

                if (not used_oncard_hpool) or (q_hi > q_lo):
                    h_d0 = ttnn.get_device_tensors(h)[0] if self.is_mesh else h
                    h_host = ttnn.to_torch(h_d0).reshape(c_pad, C.H)[:c_len]
                    if (not used_oncard_hpool) and n_full_sub > 0:
                        b0 = c_pos // cap_cr
                        hp = h_host[: n_full_sub * cap_cr].float().view(n_full_sub, cap_cr, C.H).mean(dim=1).to(torch.bfloat16)
                        teacher_capture["h_pool"][l][b0 : b0 + n_full_sub].copy_(hp)
                    if q_hi > q_lo:
                        q_local = cap_q_pos[q_lo:q_hi] - c_pos
                        teacher_capture["h_q"][l][q_lo:q_hi].copy_(h_host[q_local].to(torch.bfloat16))
                    del h_host

                # 2. q_t (sampled queries only; concat TP heads; divide out folded QK_SCALE_FACTOR=3.87!)
                if q_hi > q_lo:
                    q_local = cap_q_pos[q_lo:q_hi] - c_pos
                    qn_devs = ttnn.get_device_tensors(qn) if self.is_mesh else [qn]
                    q_parts = [None] * C.NH
                    for r in range(self.nd):
                        qh0, qh1 = self.tpc.q_head_slice(r)
                        qr = ttnn.to_torch(qn_devs[r]).float().reshape(nh_loc, c_pad, C.HD)[:, q_local, :].permute(1, 0, 2)
                        for j in range(qh1 - qh0):
                            q_parts[qh0 + j] = qr[:, j : j + 1, :]
                    q_cat = torch.cat(q_parts, dim=1)
                    teacher_capture["q_t"][l][q_lo:q_hi].copy_((q_cat / float(C.QK_SCALE_FACTOR)).to(torch.bfloat16))
                    del q_parts, q_cat

                # 3. K capture: full k_t only when oncard_probs=False; otherwise ONLY tiny k_diag (if q_hi>q_lo) & quest min/max (on eval layers)!
                need_k_host = (not oncard_probs) or (q_hi > q_lo) or (l in quest_layers)
                if need_k_host:
                    kn_devs = ttnn.get_device_tensors(kn) if self.is_mesh else [kn]
                    k_parts = [None] * C.NKV
                    for r in range(self.nd):
                        kv0, kv1 = self.tpc.kv_head_slice(r)
                        if k_parts[kv0] is not None:
                            continue
                        kr = ttnn.to_torch(kn_devs[r]).reshape(nkv_loc, c_pad, C.HD)[:, :c_len, :].permute(1, 0, 2).to(torch.bfloat16)
                        for j in range(kv1 - kv0):
                            k_parts[kv0 + j] = kr[:, j : j + 1, :]
                    k_cat = torch.cat(k_parts, dim=1)
                    if not oncard_probs:
                        teacher_capture["k_t"][l][c_pos : c_pos + c_len].copy_(k_cat)
                    else:
                        if q_hi > q_lo:
                            q_local = cap_q_pos[q_lo:q_hi] - c_pos
                            b_loc = (q_local // DEFAULT_BLOCK_SIZE).tolist()
                            kd_dst = teacher_capture["k_diag"][l]
                            for idx_q, bl in enumerate(b_loc):
                                s0 = bl * DEFAULT_BLOCK_SIZE
                                s1 = min(c_len, s0 + DEFAULT_BLOCK_SIZE)
                                kd_dst[q_lo + idx_q].zero_()
                                kd_dst[q_lo + idx_q, : s1 - s0].copy_(k_cat[s0:s1])
                        if l in quest_layers:
                            n_b64 = c_len // DEFAULT_BLOCK_SIZE
                            if n_b64 > 0:
                                b0_64 = c_pos // DEFAULT_BLOCK_SIZE
                                kb = k_cat[: n_b64 * DEFAULT_BLOCK_SIZE].view(n_b64, DEFAULT_BLOCK_SIZE, C.NKV, C.HD)
                                teacher_capture["quest_k_min"][l][b0_64 : b0_64 + n_b64].copy_(kb.amin(dim=1))
                                teacher_capture["quest_k_max"][l][b0_64 : b0_64 + n_b64].copy_(kb.amax(dim=1))
                                if teacher_capture.get("quest_eval_bf4", False):
                                    fn_bf4 = teacher_capture["fake_quant_bf4_fn"]
                                    kb4 = fn_bf4(k_cat[: n_b64 * DEFAULT_BLOCK_SIZE]).view(n_b64, DEFAULT_BLOCK_SIZE, C.NKV, C.HD)
                                    teacher_capture["quest_k_min_bf4"][l][b0_64 : b0_64 + n_b64].copy_(kb4.amin(dim=1).to(torch.bfloat16))
                                    teacher_capture["quest_k_max_bf4"][l][b0_64 : b0_64 + n_b64].copy_(kb4.amax(dim=1).to(torch.bfloat16))
                    del k_parts, k_cat
            if is_swa:
                qn, kn = self.rope.apply_prefill(qn, kn, start_pos=c_pos, seq_len=c_pad)

            if not is_swa:
                qc = 256 if (self.pf_fast_sdpa and c_pad >= 256 and c_pad % 256 == 0 and c_pos % 256 == 0) else 128
                qc = min(qc, c_pad)
                pc_g = self._pf_get_sdpa_pc(qc, qc, exp_approx=self.pf_fast_sdpa)
                kc, vc = self.kv_pool.get_kv(l)
                kn_q = ttnn.typecast(kn, kc.dtype) if (kc.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and kn.dtype != kc.dtype) else kn
                v_q = ttnn.typecast(v, vc.dtype) if (vc.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and v.dtype != vc.dtype) else v
                prefill_fill_cache(kc, vc, kn_q, v_q, pt_shift_d, batch_idx=0)
                if c_pos == 0:
                    out = ttnn.transformer.scaled_dot_product_attention(
                        qn, kn_q, v_q, is_causal=True, program_config=pc_g, compute_kernel_config=sdpa_ckc,
                    )
                elif pf_sparse_tuple is not None:
                    pt_sp_d, pos_sp_d, pos_sp_int = pf_sparse_tuple
                    if self.pf_fast_sdpa:
                        out = ttnn.transformer.chunked_scaled_dot_product_attention(
                            qn, kc, vc, pt_sp_d, chunk_start_idx_tensor=pos_sp_d,
                            program_config=pc_g, compute_kernel_config=sdpa_ckc,
                        )
                    else:
                        out = ttnn.transformer.chunked_scaled_dot_product_attention(
                            qn, kc, vc, pt_sp_d, pos_sp_int,
                            program_config=pc_g, compute_kernel_config=sdpa_ckc,
                        )
                elif self.pf_fast_sdpa and pos_d is not None:
                    out = ttnn.transformer.chunked_scaled_dot_product_attention(
                        qn, kc, vc, pt_full_d, chunk_start_idx_tensor=pos_d,
                        program_config=pc_g, compute_kernel_config=sdpa_ckc,
                    )
                else:
                    out = ttnn.transformer.chunked_scaled_dot_product_attention(
                        qn, kc, vc, pt_full_d, c_pos, program_config=pc_g, compute_kernel_config=sdpa_ckc,
                    )
            else:
                prev = swa_prev.get(l)
                use_bf8_kv = bool(self.pf_bf8_swa_kv_only and swa_is_bf8)
                use_bf8_m = bool(self.pf_bf8_swa_mask and swa_is_bf8)
                if use_bf8_kv:
                    kn_s = ttnn.typecast(kn, ttnn.bfloat8_b) if kn.dtype != ttnn.bfloat8_b else kn
                    v_s = ttnn.typecast(v, ttnn.bfloat8_b) if v.dtype != ttnn.bfloat8_b else v
                elif swa_is_bf8:
                    kn_s = ttnn.typecast(ttnn.typecast(kn, ttnn.bfloat8_b), ttnn.bfloat16)
                    v_s = ttnn.typecast(ttnn.typecast(v, ttnn.bfloat8_b), ttnn.bfloat16)
                else:
                    kn_s, v_s = kn, v
                if prev is None:
                    qc0 = 256 if (self.pf_fast_sdpa and c_pad >= 256 and c_pad % 256 == 0) else 128
                    qc0 = min(qc0, c_pad)
                    out = ttnn.transformer.scaled_dot_product_attention(
                        qn, kn_s, v_s, is_causal=True, sliding_window_size=C.SWA_WINDOW,
                        program_config=self._pf_get_sdpa_pc(qc0, qc0, exp_approx=self.pf_fast_sdpa),
                        compute_kernel_config=sdpa_ckc,
                    )
                    k_cat, v_cat = kn_s, v_s
                else:
                    kp, vp = prev
                    prev_len = int(kp.shape[2])
                    k_cat = ttnn.concat([kp, kn_s], dim=2)
                    v_cat = ttnn.concat([vp, v_s], dim=2)
                    mask = self._pf_get_swa_mask(c_pad, prev_len, use_bf8=use_bf8_m)
                    out = ttnn.transformer.scaled_dot_product_attention(
                        qn, k_cat, v_cat, attn_mask=mask, is_causal=False,
                        program_config=self._pf_get_sdpa_pc(min(128, c_pad), min(128, c_pad), exp_approx=self.pf_fast_sdpa),
                        compute_kernel_config=sdpa_ckc,
                    )
                tot = int(k_cat.shape[2])
                valid_end = tot - (c_pad - c_len)
                if valid_end > C.SWA_WINDOW:
                    s0 = ((valid_end - C.SWA_WINDOW) // 32) * 32
                    swa_prev[l] = (
                        ttnn.slice(k_cat, [0, 0, s0, 0], [1, nkv_loc, tot, C.HD]),
                        ttnn.slice(v_cat, [0, 0, s0, 0], [1, nkv_loc, tot, C.HD]),
                    )
                else:
                    swa_prev[l] = (k_cat, v_cat)

            if self.pf_fast_heads and c_pad >= 32:
                out_2d = ttnn.experimental.nlp_concat_heads(out)
                attn_2d = ttnn.multiply(
                    out_2d, g_2d,
                    input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID],
                    dtype=(ttnn.bfloat8_b if (self.pf_bf8_ffn or self.pf_ar_bfp8) else ttnn.bfloat16),
                )
            else:
                out = apply_output_gate(out, g)
                attn_2d = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (1, 1, c_pad, q_loc))
            return _ar_or_rs(attn_2d, wb_o, use_sp, use_d_bf8)

        def run_group(group_items: List[Tuple[Sequence[int], int, int]], need_final: bool = True):
            K = len(group_items)
            use_sp = use_sp_base and all((cp % (self.nd * 32) == 0) for _, _, cp in group_items)
            use_d_bf8 = bool(self.pf_direct_bf8_norm and all((cp // (self.nd if use_sp else 1) >= 64) for _, _, cp in group_items))
            norm_out_dt = ttnn.bfloat8_b if (use_d_bf8 and (use_sp or self.pf_bf8_ffn)) else ttnn.bfloat16

            def sp_ag(x_sp, cast_bf8: bool):
                if cast_bf8 and x_sp.dtype != ttnn.bfloat8_b:
                    x_sp = ttnn.typecast(x_sp, ttnn.bfloat8_b)
                return ttnn.all_gather(x_sp, dim=2, num_links=nl, topology=topo)

            pt_shifts, pos_ds, resids, hs = [], [], [], []
            for c_ids, c_pos, c_pad in group_items:
                pts = page_table_host[:, c_pos // 64 : c_pos // 64 + c_pad // 64].contiguous().to(torch.int32)
                pt_shifts.append(ttnn.from_torch(
                    pts, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
                ))
                pos_ds.append(ttnn.from_torch(
                    torch.tensor([c_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
                ) if (self.pf_fast_sdpa and c_pos > 0) else None)
                r_i = self._pf_embed_fast(c_ids, c_pad, sp_shard=use_sp)
                resids.append(r_i)
                hs.append(self.norms.rms_norm(r_i, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS, out_dtype=norm_out_dt))

            gtaps = [[None] * len(TAP_OUT_LAYERS) for _ in range(K)]
            for l in range(C.NL):
                lw = self.layers_w[l]; nw = self.norm_w[l]
                wb_qkvg = self._get_pf_scratch("qkvg", lw["qkvg"]); self.bs2bf(lw["qkvg"], out=wb_qkvg)
                wb_o = self._get_pf_scratch("o", lw["o"]); self.bs2bf(lw["o"], out=wb_o)
                os_ = [
                    attn_one(sp_ag(hs[k], cast_bf8=True) if use_sp else hs[k],
                             l, group_items[k][2], len(group_items[k][0]), group_items[k][1], pt_shifts[k], pos_ds[k],
                             wb_qkvg, wb_o, use_sp, use_d_bf8)
                    for k in range(K)
                ]
                fs, hfs = [], []
                for k in range(K):
                    fk, hfk = self.norms.post_norm_resid_pre_norm(
                        os_[k], nw["post_attn"], resids[k], nw["pre_ffn"],
                        post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                        out_norm_dtype=norm_out_dt,
                    )
                    fs.append(fk); hfs.append(hfk)

                wb_gu = self._get_pf_scratch("gu", lw["gu"]); self.bs2bf(lw["gu"], out=wb_gu)
                acts = []
                for k in range(K):
                    c_pad = group_items[k][2]
                    hf_in = sp_ag(hfs[k], cast_bf8=True) if use_sp else (
                        ttnn.typecast(hfs[k], ttnn.bfloat8_b) if (self.pf_bf8_ffn and hfs[k].dtype != ttnn.bfloat8_b) else hfs[k]
                    )
                    gu_dt = ttnn.bfloat8_b if self.pf_bf8_ffn else ttnn.bfloat16
                    gu = ttnn.matmul(hf_in, wb_gu, dtype=gu_dt, compute_kernel_config=mm_ckc)
                    gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, c_pad, i_loc])
                    up = ttnn.slice(gu, [0, 0, 0, i_loc], [1, 1, c_pad, 2 * i_loc])
                    acts.append(ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]))

                wb_dn = self._get_pf_scratch("dn", lw["dn"]); self.bs2bf(lw["dn"], out=wb_dn)
                dns = [_ar_or_rs(acts[k], wb_dn, use_sp, use_d_bf8) for k in range(K)]

                new_r, new_h = [], []
                for k in range(K):
                    if l < C.NL - 1:
                        rk, hk = self.norms.post_norm_resid_pre_norm(
                            dns[k], nw["post_ffn"], fs[k], self.norm_w[l + 1]["in"],
                            post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                            out_norm_dtype=norm_out_dt,
                        )
                        new_r.append(rk); new_h.append(hk)
                    else:
                        new_r.append(self.norms.post_norm_resid_add(dns[k], nw["post_ffn"], fs[k], post_eps=C.POST_NORM_EPS))
                resids = new_r
                if l < C.NL - 1:
                    hs = new_h
                if l in tap_pos:
                    ti = tap_pos[l]
                    for k in range(K):
                        if group_items[k][1] + len(group_items[k][0]) > need_taps_from:
                            gtaps[k][ti] = resids[k]
                if self._verbose_pf and l in (0, 12, 24, 36, 48, 51):
                    print(f"      [pf:L{l:02d}] ok (K={K} sp={use_sp})", flush=True)

            for k in range(K):
                if gtaps[k][0] is not None:
                    _capture_chunk_taps(gtaps[k], group_items[k][1], len(group_items[k][0]), use_sp)
            if not need_final:
                return None
            fn = self.norms.rms_norm(resids[-1], self.final_norm_w, eps=C.RMS_NORM_EPS)
            return ttnn.all_gather(fn, dim=2, num_links=nl, topology=topo) if use_sp else fn

        off = 0
        last_fn = None
        last_len = 0
        last_pad = 0
        if self._verbose_pf:
            print(f"    [pf:sub] running chunks T={T} start_pos={start_pos} sp={use_sp_base}", flush=True)
        while off < T:
            rem = T - off
            if rem >= reuse_n * chunk_size:
                step = reuse_n * chunk_size
                grp = [(ids[off + k * chunk_size : off + (k + 1) * chunk_size], start_pos + off + k * chunk_size, chunk_size)
                       for k in range(reuse_n)]
                last_fn = run_group(grp, need_final=(teacher_capture is None and (off + step >= T)))
                last_len = chunk_size; last_pad = chunk_size; off += step
            elif reuse_n >= 2 and rem >= 2 * chunk_size:
                step = 2 * chunk_size
                grp = [(ids[off + k * chunk_size : off + (k + 1) * chunk_size], start_pos + off + k * chunk_size, chunk_size)
                       for k in range(2)]
                last_fn = run_group(grp, need_final=(teacher_capture is None and (off + step >= T)))
                last_len = chunk_size; last_pad = chunk_size; off += step
            else:
                c_len = min(chunk_size, rem)
                c_pad = max(pad_align, (c_len + pad_align - 1) // pad_align * pad_align)
                last_fn = run_group([(ids[off : off + c_len], start_pos + off, c_pad)], need_final=(teacher_capture is None and (off + c_len >= T)))
                last_len = c_len; last_pad = c_pad; off += c_len

        ttnn.synchronize_device(self.device)
        if self.lightning_indexer is not None:
            self.lightning_indexer.reset_prefill_dev_cache()
        if teacher_capture is not None:
            return -1, [], ([], []), total_end
        fn_t = ttnn.get_device_tensors(last_fn)[0] if self.is_mesh else last_fn
        fn_h = ttnn.to_torch(fn_t).float().reshape(last_pad, C.H)
        last_row = torch.zeros(1, 1, 32, C.H, dtype=torch.bfloat16)
        last_row[0, 0, 0] = fn_h[last_len - 1].to(torch.bfloat16)
        last_row_d = ttnn.from_torch(
            last_row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )
        vals1, ids1 = self.bs_lmh(last_row_d, self.lm_head_w, m_valid=16, topk=1, valid_end=min(C.V, self.tpc.v_loc), hifi2=True)
        _, topi = self._gather_vocab_topk(vals1, ids1, m_valid=1, k=1)
        first_tok = int(topi[0, 0].item())

        # Commit trailing SWA KV directly on-device via muse_swa_ring_write_dm (ZERO D2H/H2D of 16-stream pool!)
        pad_tail = last_pad - last_len
        kvp = self.kv_pool
        swa_k_host, swa_v_host = [], []
        for l in C.SWA_LAYERS:
            kp, vp = swa_prev[l]
            if kp.dtype != kvp.swa_tt_dtype:
                kp = ttnn.typecast(kp, kvp.swa_tt_dtype)
                vp = ttnn.typecast(vp, kvp.swa_tt_dtype)
            tot = int(kp.shape[2])
            valid_tot = tot - pad_tail
            src_off = max(0, valid_tot - C.SWA_WINDOW)
            n_valid = valid_tot - src_off
            start_abs = total_end - n_valid
            # Note: if src_off > 0 (only when valid_tot > 2048), muse_swa_ring_write_dm handles arbitrary src_off cleanly
            self.vops.ring_write(
                kp, vp, kvp.swa_k[l], kvp.swa_v[l],
                stream_idx=stream, start_abs=start_abs, src_off=src_off, n_valid=n_valid,
                nkv_loc=nkv_loc, is_df2=False, swa_blks=kvp.swa_blocks_per_stream, win_rows=kvp.swa_cap,
            )
            if need_swa_host:
                if self.nd == 1:
                    kl = ttnn.to_torch(kp).reshape(nkv_loc, -1, C.HD)
                    vl = ttnn.to_torch(vp).reshape(nkv_loc, -1, C.HD)
                    swa_k_host.append(kl[:, src_off : src_off + n_valid, :].to(torch.bfloat16).contiguous())
                    swa_v_host.append(vl[:, src_off : src_off + n_valid, :].to(torch.bfloat16).contiguous())
                else:
                    k_devs = ttnn.get_device_tensors(kp)
                    v_devs = ttnn.get_device_tensors(vp)
                    kr_l, vr_l = [], []
                    for r in range(self.nd):
                        kl = ttnn.to_torch(k_devs[r]).reshape(nkv_loc, -1, C.HD)
                        vl = ttnn.to_torch(v_devs[r]).reshape(nkv_loc, -1, C.HD)
                        kr_l.append(kl[:, src_off : src_off + n_valid, :].to(torch.bfloat16))
                        vr_l.append(vl[:, src_off : src_off + n_valid, :].to(torch.bfloat16))
                    swa_k_host.append(torch.stack(kr_l, dim=0).contiguous())
                    swa_v_host.append(torch.stack(vr_l, dim=0).contiguous())
        kvp.swa_pos[stream] = int(total_end)
        taps_cat_list = [torch.cat(chunks, dim=0) for chunks in taps_accum] if taps_accum[0] else []
        return first_tok, taps_cat_list, (swa_k_host, swa_v_host), need_taps_from

    def _get_hpool_weight(self, c_pad: int, cr: int):
        cache = getattr(self, "_hpool_w_cache", None)
        if cache is None:
            cache = {}
            self._hpool_w_cache = cache
        key = (int(c_pad), int(cr))
        w_d = cache.get(key)
        if w_d is None:
            n_sub = c_pad // cr
            pw = torch.zeros((1, 1, n_sub, c_pad), dtype=torch.bfloat16)
            inv = 1.0 / float(cr)
            for b in range(n_sub):
                pw[0, 0, b, b * cr : (b + 1) * cr] = inv
            w_d = ttnn.from_torch(
                pw, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self._rep_mapper,
            )
            cache[key] = w_d
        return w_d

    def _compute_oncard_teacher_block_probs(
        self,
        cap: dict,
        lease,
        dense_tail_blocks: int = 2,
        dense_sink_blocks: int = 1,
        q_chunk: int = 128,
        k_blocks_chunk: int = 256,
    ) -> None:
        """Compute exact 1-pass full-causal head-averaged teacher block probabilities ON BLACKHOLE!

        Uses the KV cache `kc_d` already sitting on Cards (0,3) in DRAM (`[total_blocks, nkv_loc, 64, 128]`),
        avoiding all `k_t` D2H traffic and cutting 1M teacher prob computation from ~47 min (CPU) to ~12s!
        """
        T = int(cap["seq_len"])
        block_size = DEFAULT_BLOCK_SIZE
        num_blocks = T // block_size
        q_pos_cpu = cap["query_pos"]
        M = int(q_pos_cpu.numel())
        n_pages_needed = (num_blocks * block_size + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS
        if list(lease.logical_to_phys[:n_pages_needed]) != list(range(n_pages_needed)):
            raise RuntimeError(
                f"On-card teacher probs requires contiguous physical pages [0..{n_pages_needed-1}], "
                f"got {lease.logical_to_phys[:min(8, n_pages_needed)]}..."
            )

        sdpa_scale = float(C.QK_SCALE_FACTOR) / (float(C.HD) ** 0.5)
        ckc = ttnn.init_device_compute_kernel_config(
            self.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        shard_mapper = ttnn.ShardTensorToMesh(self.device, dim=0) if self.is_mesh else None
        nh_loc = self.tpc.nh_loc
        nkv_loc = self.tpc.nkv_loc
        g_per_kv = C.NH // C.NKV

        valid_blocks = ((q_pos_cpu // block_size) - (dense_tail_blocks - 1)).clamp(min=0, max=num_blocks)
        b_diag_all = (q_pos_cpu // block_size).clamp(max=max(0, num_blocks - 1))
        cap["valid_blocks"] = valid_blocks
        cap["t_probs"] = {}
        cap["eligible"] = {}

        for l in C.GLOBAL_LAYERS:
            kc_d = self.kv_pool.get_kv(l)[0]  # [total_blocks, nkv_loc, 64, 128]
            q_scaled = (cap["q_t"][l].float() * sdpa_scale).to(torch.bfloat16)  # [M, NH, HD]
            k_diag_l = cap["k_diag"][l]  # [M, 64, NKV, HD]
            probs_out = torch.zeros((M, num_blocks), dtype=torch.float32)
            eligible = torch.zeros((M,), dtype=torch.bool)

            for i0 in range(0, M, q_chunk):
                i1 = min(M, i0 + q_chunk)
                bq = i1 - i0
                qpos_c = q_pos_cpu[i0:i1]
                vb_c = valid_blocks[i0:i1]
                b_diag_c = b_diag_all[i0:i1]
                max_b_needed = int(b_diag_c.max().item()) + 1
                vb_max = int(vb_c.max().item())
                if vb_max <= dense_sink_blocks:
                    continue

                block_lse_c = torch.full((bq, C.NH, max_b_needed), float("-inf"), dtype=torch.float32)

                if self.nd == 2 and nkv_loc == 1:
                    # Fast TP2 path: Card 0 owns Q[0..15] x KV[0], Card 3 owns Q[16..31] x KV[1] in parallel!
                    rows = bq * nh_loc
                    rows_pad = ((rows + 31) // 32) * 32
                    q_pair = torch.zeros((2, 1, rows_pad, C.HD), dtype=torch.bfloat16)
                    for r in range(2):
                        qh0, qh1 = self.tpc.q_head_slice(r)
                        q_pair[r, 0, :rows] = q_scaled[i0:i1, qh0:qh1, :].reshape(rows, C.HD)
                    q_d = ttnn.from_torch(
                        q_pair, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=shard_mapper,
                    )
                    for b0 in range(0, max_b_needed, k_blocks_chunk):
                        b1 = min(max_b_needed, b0 + k_blocks_chunk)
                        nb = b1 - b0
                        k_sl = ttnn.slice(kc_d, [b0, 0, 0, 0], [b1, 1, block_size, C.HD])
                        k_4d = ttnn.reshape(k_sl, (1, nb, block_size, C.HD))  # ZERO-COPY view of k_sl (do NOT deallocate k_4d!)
                        lg = ttnn.matmul(q_d, k_4d, transpose_b=True, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
                        m_d = ttnn.max(lg, dim=-1, keepdim=True)
                        sh = ttnn.subtract(lg, m_d)
                        ex = ttnn.exp(sh, fast_and_approximate_mode=False)
                        sm = ttnn.sum(ex, dim=-1, keepdim=True)
                        lse_d = ttnn.add(m_d, ttnn.log(sm))
                        devs = ttnn.get_device_tensors(lse_d)
                        for r in range(2):
                            qh0, qh1 = self.tpc.q_head_slice(r)
                            lr = ttnn.to_torch(devs[r]).float().reshape(nb, rows_pad)[:, :rows].transpose(0, 1).reshape(bq, nh_loc, nb)
                            block_lse_c[:, qh0:qh1, b0:b1] = lr
                        ttnn.deallocate(lse_d); ttnn.deallocate(sm); ttnn.deallocate(ex)
                        ttnn.deallocate(sh); ttnn.deallocate(m_d); ttnn.deallocate(lg)
                        ttnn.deallocate(k_sl)
                    ttnn.deallocate(q_d)
                else:
                    # General TP1 / multi-KV-per-card path
                    rows = bq * g_per_kv
                    rows_pad = ((rows + 31) // 32) * 32
                    for kv_j in range(nkv_loc):
                        qh0 = kv_j * g_per_kv
                        qh1 = qh0 + g_per_kv
                        q_one = torch.zeros((1, 1, rows_pad, C.HD), dtype=torch.bfloat16)
                        q_one[0, 0, :rows] = q_scaled[i0:i1, qh0:qh1, :].reshape(rows, C.HD)
                        q_d = ttnn.from_torch(
                            q_one, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=self._rep_mapper if self.is_mesh else None,
                        )
                        for b0 in range(0, max_b_needed, k_blocks_chunk):
                            b1 = min(max_b_needed, b0 + k_blocks_chunk)
                            nb = b1 - b0
                            k_sl = ttnn.slice(kc_d, [b0, kv_j, 0, 0], [b1, kv_j + 1, block_size, C.HD])
                            k_4d = ttnn.reshape(k_sl, (1, nb, block_size, C.HD))
                            lg = ttnn.matmul(q_d, k_4d, transpose_b=True, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
                            m_d = ttnn.max(lg, dim=-1, keepdim=True)
                            sh = ttnn.subtract(lg, m_d)
                            ex = ttnn.exp(sh, fast_and_approximate_mode=False)
                            sm = ttnn.sum(ex, dim=-1, keepdim=True)
                            lse_d = ttnn.add(m_d, ttnn.log(sm))
                            lse_t = ttnn.get_device_tensors(lse_d)[0] if self.is_mesh else lse_d
                            lr = ttnn.to_torch(lse_t).float().reshape(nb, rows_pad)[:, :rows].transpose(0, 1).reshape(bq, g_per_kv, nb)
                            block_lse_c[:, qh0:qh1, b0:b1] = lr
                            ttnn.deallocate(lse_d); ttnn.deallocate(sm); ttnn.deallocate(ex)
                            ttnn.deallocate(sh); ttnn.deallocate(m_d); ttnn.deallocate(lg)
                            ttnn.deallocate(k_sl)
                        ttnn.deallocate(q_d)

                # Mask future blocks b > b_diag_c and replace partial diagonal block b == b_diag_c with exact causal LSE
                b_idx = torch.arange(max_b_needed).view(1, 1, max_b_needed)
                block_lse_c = block_lse_c.masked_fill(b_idx > b_diag_c.view(bq, 1, 1), float("-inf"))

                qd = q_scaled[i0:i1].float().reshape(bq, C.NKV, g_per_kv, C.HD)
                kd = k_diag_l[i0:i1].float()  # [bq, 64, NKV, HD]
                sc_d = torch.einsum("bngd,bknd->bngk", qd, kd).reshape(bq, C.NH, block_size)
                rem = (qpos_c % block_size).view(bq, 1, 1)
                j_idx = torch.arange(block_size).view(1, 1, block_size)
                sc_d = sc_d.masked_fill(j_idx > rem, float("-inf"))
                diag_lse = torch.logsumexp(sc_d, dim=-1)  # [bq, NH]
                block_lse_c[torch.arange(bq), :, b_diag_c] = diag_lse

                lse_causal = torch.logsumexp(block_lse_c, dim=-1, keepdim=True)
                p_blk = torch.exp(block_lse_c - lse_causal).mean(dim=1)  # [bq, max_b_needed]

                b_idx2 = torch.arange(max_b_needed).view(1, max_b_needed)
                sparse_mask = (b_idx2 >= dense_sink_blocks) & (b_idx2 < vb_c.view(bq, 1))
                p_row = torch.where(sparse_mask, p_blk, torch.zeros_like(p_blk))
                row_sum = p_row.sum(dim=-1, keepdim=True)
                has_mass = (row_sum.squeeze(-1) > 1e-6) & ((vb_c - dense_sink_blocks) >= 2)
                p_norm = torch.where(has_mass.unsqueeze(-1), p_row / row_sum.clamp(min=1e-12), torch.zeros_like(p_row))
                probs_out[i0:i1, :max_b_needed] = p_norm
                eligible[i0:i1] = has_mass

            cap["t_probs"][l] = probs_out
            cap["eligible"][l] = eligible

    def prefill_teacher_capture(
        self,
        prompt_ids: Sequence[int],
        query_pos: torch.Tensor,
        compress_ratio: int = 64,
        chunk_size: int = 2048,
        oncard_teacher_probs: bool = False,
        dense_tail_blocks: int = 2,
        dense_sink_blocks: int = 1,
        quest_eval_layers: Sequence[int] = (),
        quest_eval_bf4: bool = False,
        fake_quant_bf4_fn=None,
    ) -> dict:
        """Run frozen target prefill and capture Global NoPE teacher activations for Lightning Indexer training.

        Acquires a single private KV lease (zero prefix-tree commits) and releases it in `finally` so
        zero KV pages leak across repeated sequences.
        When `oncard_teacher_probs=True`:
          - Uses on-card `h_pool` mean-pool matmul (64x smaller D2H!)
          - Computes exact 1-pass full-causal `t_probs[l]` ON BLACKHOLE using `kv_pool` (100x faster at 1M, 0 GiB `k_t`!)
          - Optionally captures compact per-64-block `quest_k_min/max` only on `quest_eval_layers`.
        """
        from muse_prefix_tree import PrefixMatch
        ids = [int(x) for x in prompt_ids]
        T = len(ids)
        cr = int(compress_ratio)
        if T < cr:
            raise ValueError(f"prompt_ids length {T} must be >= compress_ratio={cr}")
        if (chunk_size % cr) != 0 or (chunk_size % 256) != 0:
            raise ValueError(f"chunk_size={chunk_size} must be divisible by compress_ratio={cr} and 256")
        q_pos_cpu = torch.as_tensor(query_pos, dtype=torch.int64, device="cpu").reshape(-1).contiguous()
        M = int(q_pos_cpu.numel())
        if M > 0:
            if int(q_pos_cpu[0].item()) < 0 or int(q_pos_cpu[-1].item()) >= T:
                raise ValueError(f"query_pos out of range [0, {T})")
            if M > 1 and not bool((q_pos_cpu[1:] > q_pos_cpu[:-1]).all()):
                raise ValueError("query_pos must be strictly sorted and unique")

        n_sub = T // cr
        n_blk64 = T // DEFAULT_BLOCK_SIZE
        q_layers = tuple(int(x) for x in quest_eval_layers)
        cap = {
            "query_pos": q_pos_cpu,
            "compress_ratio": cr,
            "seq_len": T,
            "n_sub": n_sub,
            "oncard_probs": bool(oncard_teacher_probs),
            "quest_layers": q_layers,
            "quest_eval_bf4": bool(quest_eval_bf4 and fake_quant_bf4_fn is not None),
            "fake_quant_bf4_fn": fake_quant_bf4_fn,
            "h_pool": {l: torch.empty((n_sub, C.H), dtype=torch.bfloat16) for l in C.GLOBAL_LAYERS},
            "h_q": {l: torch.empty((M, C.H), dtype=torch.bfloat16) for l in C.GLOBAL_LAYERS},
            "q_t": {l: torch.empty((M, C.NH, C.HD), dtype=torch.bfloat16) for l in C.GLOBAL_LAYERS},
        }
        if not oncard_teacher_probs:
            cap["k_t"] = {l: torch.empty((T, C.NKV, C.HD), dtype=torch.bfloat16) for l in C.GLOBAL_LAYERS}
        else:
            cap["k_diag"] = {l: torch.empty((M, DEFAULT_BLOCK_SIZE, C.NKV, C.HD), dtype=torch.bfloat16) for l in C.GLOBAL_LAYERS}
            if q_layers:
                cap["quest_k_min"] = {l: torch.empty((n_blk64, C.NKV, C.HD), dtype=torch.bfloat16) for l in q_layers}
                cap["quest_k_max"] = {l: torch.empty((n_blk64, C.NKV, C.HD), dtype=torch.bfloat16) for l in q_layers}
                if cap["quest_eval_bf4"]:
                    cap["quest_k_min_bf4"] = {l: torch.empty((n_blk64, C.NKV, C.HD), dtype=torch.bfloat16) for l in q_layers}
                    cap["quest_k_max_bf4"] = {l: torch.empty((n_blk64, C.NKV, C.HD), dtype=torch.bfloat16) for l in q_layers}

        pad_align = max(128, self.nd * 32)
        total_pages_need = max(2, (T + pad_align + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS)
        empty_match = PrefixMatch(kv_hit_pages=0, ckpt_hit_pages=0, matched_keys=[], matched_phys_pages=[], ckpt_key=None)
        # Ensure contiguous physical page allocation [0, 1, ..., N-1] when the prefix tree is idle!
        if oncard_teacher_probs and hasattr(self.kv_pool.tree, "_free_pages"):
            if len(self.kv_pool.tree._free_pages) == self.kv_pool.tree.num_phys_pages:
                self.kv_pool.tree._free_pages.sort(reverse=True)
        lease = self.kv_pool.tree.acquire_for_request(ids, total_pages_need, match=empty_match)
        try:
            max_blks = len(lease.logical_to_phys) * (KV_PAGE_TOKENS // DEFAULT_BLOCK_SIZE)
            pt_host = self.kv_pool.build_global_page_table([lease.logical_to_phys], max_blks, on_device=False)
            self._prefill_with_taps(
                ids, pt_host, stream=0, start_pos=0, swa_prev_host=None,
                chunk_size=chunk_size, need_swa_host=False, teacher_capture=cap,
            )
            if oncard_teacher_probs:
                self._compute_oncard_teacher_block_probs(
                    cap, lease,
                    dense_tail_blocks=dense_tail_blocks,
                    dense_sink_blocks=dense_sink_blocks,
                )
        finally:
            self.kv_pool.tree.release_lease(lease)

        if oncard_teacher_probs:
            # Drop scratch k_diag and non-eval q_t immediately so host RAM stays tiny!
            cap.pop("k_diag", None)
            cap.pop("fake_quant_bf4_fn", None)
            for l in C.GLOBAL_LAYERS:
                if l not in q_layers:
                    cap["q_t"].pop(l, None)
        return cap

    # -----------------------------------------------------------------------
    # Continuous-Batching API matching serve_muse.py
    # -----------------------------------------------------------------------
    def _ensure_rope_capacity(self, needed_pos: int) -> None:
        """Dynamically extend host & on-card RoPE tables beyond 136k up to 1M+ tokens."""
        needed = int(needed_pos) + C.DF_BLOCK + 64
        if needed > int(self._cos_tab_cpu.shape[0]):
            new_cap = max(int(self._cos_tab_cpu.shape[0]) * 2, needed + 8192)
            c_cpu, s_cpu = build_rope_tables(new_cap, C.HD, C.ROPE_THETA)
            self._cos_tab_cpu = c_cpu[0, 0]
            self._sin_tab_cpu = s_cpu[0, 0]
        if self.embed_dev is not None and self.embed_dev.ensure_max_pos(needed):
            for tid in list(self._oncard_traces.values()):
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            self._oncard_traces.clear()
            self._oncard_warmed.clear()

    def prefill_stream(self, sid: int, prompt_ids: Sequence[int], save_ckpt: bool = True) -> Tuple[int, int]:
        if self.drafter is None:
            raise RuntimeError("MuseDF2Engine initialized with load_drafter=False")
        ids = [int(x) for x in prompt_ids]
        T = len(ids)
        self._ensure_rope_capacity(T + 1024)
        assert T >= 1 and 0 <= sid < self.max_streams
        used_swa = {st.swa_slot for k, st in self.streams.items() if k != sid}
        swa_slot = next(i for i in range(self.max_streams) if i not in used_swa)

        match = self.kv_pool.tree.match_prefix(ids)
        total_pages_need = max(2, (T + 256 + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS)
        lease = self.kv_pool.tree.acquire_for_request(ids, total_pages_need, match=match)

        start_pos = 0
        swa_prev_host = None
        if match.ckpt_hit_pages > 0 and match.ckpt_key is not None:
            ckpt = self.kv_pool.tree.get_swa_ckpt(match.ckpt_key)
            if ckpt is not None and ckpt.pos % 128 == 0 and ckpt.df2_taps is not None:
                start_pos = ckpt.pos
                swa_prev_host = (ckpt.swa_k, ckpt.swa_v)
                self._df2_restore_dev_ring(sid, ckpt.df2_taps)

        max_blks = len(lease.logical_to_phys) * (KV_PAGE_TOKENS // DEFAULT_BLOCK_SIZE)
        pt_host = self.kv_pool.build_global_page_table([lease.logical_to_phys], max_blks, on_device=False)

        last_idx_qw_out = ([None] * len(C.GLOBAL_LAYERS)) if self.lightning_indexer is not None else None
        n_full = T // KV_PAGE_TOKENS
        boundary = n_full * KV_PAGE_TOKENS
        need_new_ckpt = bool(save_ckpt and n_full > lease.committed_pages and boundary > start_pos)
        if need_new_ckpt and T > boundary:
            # Split at exact 1024-tok page boundary so arbitrary HTTP prompts commit full SWA+DF2 checkpoints!
            _, taps_b, swa_b, ts_b = self._prefill_with_taps(
                ids[start_pos:boundary], pt_host, stream=swa_slot, start_pos=start_pos,
                swa_prev_host=swa_prev_host, need_swa_host=True,
            )
            if taps_b:
                self._df2_append_prefill(sid, taps_b, start_pos=ts_b)
            def _save_fn_b(_k, _pos):
                if _pos != boundary:
                    return None
                df2_ckpt = self._df2_snapshot_dev_ring(sid, boundary)
                return MuseCheckpoint(
                    pos=boundary, swa_k=swa_b[0], swa_v=swa_b[1],
                    valid_len=min(boundary, C.SWA_WINDOW), df2_taps=df2_ckpt,
                    swa_pos_start=max(0, boundary - min(boundary, C.SWA_WINDOW)),
                )
            self.kv_pool.tree.commit_full_pages(lease, ids[:boundary], n_full, ckpt_pages={n_full}, save_ckpt_fn=_save_fn_b)
            first_tok, taps_tail, swa_host, taps_start = self._prefill_with_taps(
                ids[boundary:T], pt_host, stream=swa_slot, start_pos=boundary,
                swa_prev_host=swa_b, need_swa_host=False, last_idx_qw_out=last_idx_qw_out,
            )
            if taps_tail:
                self._df2_append_prefill(sid, taps_tail, start_pos=taps_start)
        else:
            want_ckpt = bool(need_new_ckpt and T == boundary)
            suffix_ids = ids[start_pos:]
            if self._verbose_pf:
                print(f"    [pf sid={sid}] 1/4 chunks start_pos={start_pos} len={len(suffix_ids)}", flush=True)
            first_tok, taps_tail, swa_host, taps_start = self._prefill_with_taps(
                suffix_ids, pt_host, stream=swa_slot, start_pos=start_pos, swa_prev_host=swa_prev_host,
                need_swa_host=want_ckpt, last_idx_qw_out=last_idx_qw_out,
            )
            if self._verbose_pf:
                print(f"    [pf sid={sid}] 2/4 chunks done first_tok={first_tok}", flush=True)

            if taps_tail:
                self._df2_append_prefill(sid, taps_tail, start_pos=taps_start)
            if self._verbose_pf:
                print(f"    [pf sid={sid}] 3/4 df2_append done", flush=True)

            if n_full > lease.committed_pages:
                ckpt_pages = {n_full} if want_ckpt else set()
                def _save_fn(_k, _pos):
                    if _pos != T:
                        return None
                    df2_ckpt = self._df2_snapshot_dev_ring(sid, T)
                    return MuseCheckpoint(
                        pos=T, swa_k=swa_host[0], swa_v=swa_host[1],
                        valid_len=min(T, C.SWA_WINDOW), df2_taps=df2_ckpt,
                        swa_pos_start=max(0, T - min(T, C.SWA_WINDOW)),
                    )
                self.kv_pool.tree.commit_full_pages(lease, ids, n_full, ckpt_pages=ckpt_pages, save_ckpt_fn=_save_fn)

        self.streams[sid] = _StreamState(
            sid=sid, prompt_ids=list(ids), all_ids=list(ids) + [first_tok],
            lease=lease, pos=T, anchor=first_tok, draft_toks=[], last_swa_host=swa_host, swa_slot=swa_slot,
            last_idx_qw=(last_idx_qw_out if (last_idx_qw_out is not None and all(x is not None for x in last_idx_qw_out)) else None),
        )
        self._oncard_sids_key.clear()
        if self._verbose_pf:
            print(f"    [pf sid={sid}] 4/4 commit done", flush=True)
        return start_pos, first_tok

    def save_prefix_checkpoint(self, sid: int) -> bool:
        if self.drafter is None:
            raise RuntimeError("MuseDF2Engine initialized with load_drafter=False")
        st = self.streams[sid]
        pos = st.pos
        if pos <= 0 or pos % KV_PAGE_TOKENS != 0:
            return False
        pg = pos // KV_PAGE_TOKENS
        df2_ckpt = self._df2_snapshot_dev_ring(sid, pos)
        swa_k, swa_v = self._snapshot_swa_stream_all(st.swa_slot, pos)
        def _save_fn(_k, _p):
            return MuseCheckpoint(
                pos=_p, swa_k=swa_k, swa_v=swa_v,
                valid_len=min(_p, C.SWA_WINDOW), df2_taps=df2_ckpt,
                swa_pos_start=max(0, _p - min(_p, C.SWA_WINDOW)),
            )
        self.kv_pool.tree.commit_full_pages(st.lease, st.all_ids[:pos], pg, ckpt_pages={pg}, save_ckpt_fn=_save_fn)
        return True

    def release_stream(self, sid: int) -> None:
        st = self.streams.pop(sid, None)
        self._oncard_sids_key.clear()
        if st is not None and st.lease is not None:
            self.kv_pool.tree.release_lease(st.lease)

    def move_stream_slot(self, src_sid: int, dst_sid: int) -> None:
        """Compact active stream from src_sid -> dst_sid so sids stay [0..B-1] on-card."""
        if self.drafter is None:
            raise RuntimeError("MuseDF2Engine initialized with load_drafter=False")
        if src_sid == dst_sid:
            return
        assert src_sid in self.streams and dst_sid not in self.streams
        st = self.streams.pop(src_sid)
        snap = self._df2_snapshot_dev_ring(src_sid, st.pos)
        self._df2_restore_dev_ring(dst_sid, snap)
        st.sid = dst_sid
        st.draft_toks = []
        self.streams[dst_sid] = st
        self._oncard_sids_key.clear()
        self._pt_cache_key.clear()

    # -----------------------------------------------------------------------
    # Core Target Verify & Drafter Step (traced or eager!)
    # -----------------------------------------------------------------------
    def _verify_body(self, vb: dict, depth_bucket: int, use_sparse: bool = False):
        B = vb["B"]
        nh_loc = self.tpc.nh_loc
        nkv_loc = self.tpc.nkv_loc
        hifi2 = self.verify_hifi2
        tap_pos = {lid: i for i, lid in enumerate(TAP_OUT_LAYERS)}
        idx_sb = self.lightning_indexer.ensure_sbufs(B, vb["M_pad"]) if (use_sparse and self.lightning_indexer is not None) else None

        resid = vb["v_emb"]
        h = self.norms.rms_norm(resid, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)
        cos_d, sin_d = vb["v_cos"], vb["v_sin"]
        pt_glob_d, pt_swa_d, pos_d = vb["v_pt_glob"], vb["v_pt_swa"], vb["v_pos"]

        for l in range(C.NL):
            lw = self.layers_w[l]; nw = self.norm_w[l]
            is_swa = C.is_swa_layer(l)
            kc, vc = self.kv_pool.get_kv(l)
            pt_d = pt_swa_d if is_swa else pt_glob_d

            qkvg = self._bs_mm_flex(h, lw["qkvg"], hifi2=hifi2)
            q_packed = self.vops.verify_qkvg(
                qkvg, cos_d, sin_d, pt_d, pos_d, kc, vc,
                B=B, nh_loc=nh_loc, nkv_loc=nkv_loc, is_swa=is_swa, swa_blks=self.swa_blks,
            )
            if (not is_swa) and (idx_sb is not None):
                gi = GLOBAL_LAYER_TO_IDX[l]
                qw_out = self._bs_mm_flex(h, self.lightning_indexer.qw_w[gi], hifi2=True)
                ttnn.copy(qw_out, idx_sb["v_qw"][gi])
                attn_packed = self.verify_attn(
                    q_packed, kc, vc, idx_sb["v_pt_sparse"][gi], idx_sb["v_pos_sparse"],
                    B=B, nkv_loc=nkv_loc, nh_loc=nh_loc,
                    is_swa=False, swa_win=C.SWA_WINDOW, swa_cap=self.swa_cap,
                    depth_hint=depth_bucket,
                )
            else:
                attn_packed = self.verify_attn(
                    q_packed, kc, vc, pt_d, pos_d,
                    B=B, nkv_loc=nkv_loc, nh_loc=nh_loc,
                    is_swa=is_swa, swa_win=C.SWA_WINDOW, swa_cap=self.swa_cap,
                    depth_hint=depth_bucket,
                )
            o_in = self.vops.verify_gate(attn_packed, qkvg, B=B, nh_loc=nh_loc, nkv_loc=nkv_loc)
            o_out = self.ccl.all_reduce(self._bs_mm_flex(o_in, lw["o"], hifi2=hifi2))

            ffn_inp, hf = self.norms.post_norm_resid_pre_norm(
                o_out, nw["post_attn"], resid, nw["pre_ffn"],
                post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
            )
            act = self._bs_mm_flex(hf, lw["gu"], fuse_swiglu=True, hifi2=hifi2)
            dn = self.ccl.all_reduce(self._bs_mm_flex(act, lw["dn"], hifi2=hifi2))

            if l < C.NL - 1:
                resid, h = self.norms.post_norm_resid_pre_norm(
                    dn, nw["post_ffn"], ffn_inp, self.norm_w[l + 1]["in"],
                    post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                )
            else:
                resid = self.norms.post_norm_resid_add(dn, nw["post_ffn"], ffn_inp, post_eps=C.POST_NORM_EPS)

            if l in tap_pos:
                ttnn.copy(resid, vb["taps"][tap_pos[l]])

        final_out = self.norms.rms_norm(resid, self.final_norm_w, eps=C.RMS_NORM_EPS)
        self._bs_lmh_flex(
            final_out, self.lm_head_w, m_valid=vb["M_valid"], topk=1,
            out_vals=vb["pred_vals"], out_ids=vb["pred_ids"], hifi2=hifi2,
        )

    def _draft_body_raw(self, vb: dict, append_taps: bool):
        B = vb["B"]
        dft = self.drafter
        if append_taps:
            taps_cat = ttnn.concat(vb["taps"], dim=3)
            ctx = dft._mm(taps_cat, dft.fc_w)
            if dft.all_gather_fc_fn is not None:
                ctx = dft.all_gather_fc_fn(ctx)
            ctx = dft.rmsn(ctx, dft.hidden_norm_w)
            for l in range(len(dft.layers)):
                qkv = dft._mm(ctx, dft.layers[l]["qkv_w"])
                self.vops.df2_ring_scatter(
                    qkv, vb["v_cos"], vb["v_sin"], dft.layers[l]["k_nw"],
                    vb["v_pos"], vb["d_keep"], dft.k_buf[l], dft.v_buf[l],
                    verify_mode=True, B=B, df_nh=dft.nh_loc, df_nkv=dft.nkv_loc,
                )
        h = dft.block_fwd(vb["d_emb"], vb["d_cos"], vb["d_sin"], b_active=B, ls_d=vb["d_ls"])
        vals16, ids16 = self._bs_lmh_flex(
            h, self.lm_head_w, m_valid=vb["M_valid"], topk=16,
            out_vals=vb["d_vals16"], out_ids=vb["d_ids16"], hifi2=self.verify_hifi2,
        )
        hp = dft._mm(h, dft.sel_hp_w)
        return (hp, vals16, ids16)

    def _oncard_step_body(self, vb: dict, depth_bucket: int, use_sparse: bool = False):
        B = vb["B"]
        self.embed_dev.verify_prep(vb["tok_ids_d"], vb["v_pos"], vb["v_emb"], vb["v_cos"], vb["v_sin"], B=B)
        self._verify_body(vb, depth_bucket, use_sparse=use_sparse)
        self.topk_merge.merge_top1_and_accept(
            vb["pred_vals"], vb["pred_ids"], vb["draft_toks_d"], vb["v_pos"],
            vb["d_keep"], vb["d_ls"], vb["d_anc"], vb["next_pos_d"], vb["accepted_out"],
            B=B, v_loc=self.tpc.v_loc,
        )
        self.embed_dev.draft_prep(vb["d_anc"], vb["next_pos_d"], vb["d_emb"], vb["d_cos"], vb["d_sin"], B=B)
        hp, vals16, ids16 = self._draft_body_raw(vb, append_taps=True)
        self.topk_merge.merge_top16(vals16, ids16, vb["sel_cv"], vb["sel_ci"], B=B, v_loc=self.tpc.v_loc)
        self.drafter.select_on_device(
            None, vb["sel_ci"], vb["sel_cv"], anc_d=vb["d_anc"], b_active=B, apply_unary=False,
            hp_d=hp, out_toks=vb["draft_toks_d"],
        )
        self.topk_merge.pack_next_verify_ids(
            vb["d_anc"], vb["draft_toks_d"], vb["tok_ids_d"],
            B=B, next_pos_in=vb["next_pos_d"], v_pos_out=vb["v_pos"],
        )

    def _capture_oncard_step(self, vb: dict, depth_bucket: int, use_sparse: bool = False):
        key = (vb["B"], depth_bucket, bool(use_sparse))
        if key in self._oncard_traces:
            self._oncard_traces.move_to_end(key)
            return
        while len(self._oncard_traces) >= self.max_oncard_traces:
            _, old_tid = self._oncard_traces.popitem(last=False)
            ttnn.synchronize_device(self.device)
            ttnn.release_trace(self.device, old_tid)
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        self._oncard_step_body(vb, depth_bucket, use_sparse=use_sparse)
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        self._oncard_traces[key] = tid

    def _draft_initial_for_batch_oncard(self, sids: Sequence[int], vb: dict):
        B = len(sids)
        anchors = [self.streams[s].anchor for s in sids]
        positions = [self.streams[s].pos for s in sids]
        vb["h_pos"].zero_(); vb["h_ls"].zero_(); vb["h_anc"].zero_()
        for b in range(B):
            vb["h_pos"][0, 0, 0, b] = positions[b]
            vb["h_ls"][0, 0, 0, b] = min(positions[b], DF_WINDOW)
            vb["h_anc"][0, 0, 0, b] = anchors[b]
        self._upload_into(vb["h_pos"], vb["v_pos"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(vb["h_ls"], vb["d_ls"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(vb["h_anc"], vb["d_anc"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.embed_dev.draft_prep(vb["d_anc"], vb["v_pos"], vb["d_emb"], vb["d_cos"], vb["d_sin"], B=B)
        hp, vals16, ids16 = self._draft_body_raw(vb, append_taps=False)
        self.topk_merge.merge_top16(vals16, ids16, vb["sel_cv"], vb["sel_ci"], B=B, v_loc=self.tpc.v_loc)
        self.drafter.select_on_device(
            None, vb["sel_ci"], vb["sel_cv"], anc_d=vb["d_anc"], b_active=B, apply_unary=False,
            hp_d=hp, out_toks=vb["draft_toks_d"],
        )
        self.topk_merge.pack_next_verify_ids(
            vb["d_anc"], vb["draft_toks_d"], vb["tok_ids_d"],
            B=B, next_pos_in=vb["v_pos"], v_pos_out=vb["v_pos"],
        )
        t_first = ttnn.get_device_tensors(vb["draft_toks_d"])[0] if self.is_mesh else vb["draft_toks_d"]
        toks_h = ttnn.to_torch(t_first).to(torch.int64)
        for b, s in enumerate(sids):
            self.streams[s].draft_toks = [int(x) for x in toks_h[b, :N_DRAFT].tolist()]
            self.drafter.pos[s] = int(positions[b])
        self._oncard_sids_key[B] = tuple(sids)

    def _draft_body(self, vb: dict, append_taps: bool):
        B = vb["B"]
        dft = self.drafter
        if append_taps:
            taps_cat = ttnn.concat(vb["taps"], dim=3)
            ctx = dft._mm(taps_cat, dft.fc_w)
            if dft.all_gather_fc_fn is not None:
                ctx = dft.all_gather_fc_fn(ctx)
            ctx = dft.rmsn(ctx, dft.hidden_norm_w)
            for l in range(len(dft.layers)):
                qkv = dft._mm(ctx, dft.layers[l]["qkv_w"])
                self.vops.df2_ring_scatter(
                    qkv, vb["v_cos"], vb["v_sin"], dft.layers[l]["k_nw"],
                    vb["v_pos"], vb["d_keep"], dft.k_buf[l], dft.v_buf[l],
                    verify_mode=True, B=B, df_nh=dft.nh_loc, df_nkv=dft.nkv_loc,
                )
        h = dft.block_fwd(vb["d_emb"], vb["d_cos"], vb["d_sin"], b_active=B, ls_d=vb["d_ls"])
        vals16, ids16 = self._bs_lmh_flex(
            h, self.lm_head_w, m_valid=vb["M_valid"], topk=16,
            out_vals=vb["d_vals16"], out_ids=vb["d_ids16"], hifi2=self.verify_hifi2,
        )
        if not self.is_mesh:
            cv, ci = self.vops.pack_cands(vals16, ids16, B=B, n_draft=N_DRAFT)
            return dft.select_on_device(h, ci, cv, anc_d=vb["d_anc"], b_active=B, apply_unary=False)
        hp = dft._mm(h, dft.sel_hp_w)
        return (hp, vals16, ids16)

    def _run_verify(self, vb: dict, depth_bucket: int):
        if not self.use_trace:
            self._verify_body(vb, depth_bucket)
            return
        key = (vb["B"], depth_bucket)
        tid = self._v_traces.get(key)
        if tid is None:
            self._verify_body(vb, depth_bucket)
            ttnn.synchronize_device(self.device)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._verify_body(vb, depth_bucket)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            self._v_traces[key] = tid
        ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)

    def _run_draft(self, vb: dict, append_taps: bool):
        if not append_taps or not self.use_trace:
            return self._draft_body(vb, append_taps=append_taps)
        B = vb["B"]
        tr = self._d_traces.get(B)
        if tr is None:
            self._draft_body(vb, append_taps=True)
            ttnn.synchronize_device(self.device)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            out_d = self._draft_body(vb, append_taps=True)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            tr = (tid, out_d)
            self._d_traces[B] = tr
        tid, out_d = tr
        ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
        return out_d

    def _select_multi_from_lmh(self, hp, vals16, ids16, vb: dict, sids: Sequence[int], new_positions: Sequence[int]):
        B = len(sids)
        gv, gi = self._gather_vocab_topk(vals16, ids16, m_valid=B * DF_BLOCK, k=16)
        h_cv = vb["h_sel_cv"]
        h_ci = vb["h_sel_ci"]
        for b in range(B):
            h_cv[b * N_DRAFT : (b + 1) * N_DRAFT].copy_(gv[b * DF_BLOCK + 1 : b * DF_BLOCK + DF_BLOCK])
            h_ci[b * N_DRAFT : (b + 1) * N_DRAFT].copy_(gi[b * DF_BLOCK + 1 : b * DF_BLOCK + DF_BLOCK].to(torch.int32))
        self._upload_into(h_cv, vb["sel_cv"], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(h_ci, vb["sel_ci"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        toks_d = self.drafter.select_on_device(
            None, vb["sel_ci"], vb["sel_cv"], anc_d=vb["d_anc"], b_active=B, apply_unary=False, hp_d=hp,
        )
        t_first = ttnn.get_device_tensors(toks_d)[0] if self.is_mesh else toks_d
        toks_h = ttnn.to_torch(t_first).to(torch.int64)
        for b, s in enumerate(sids):
            self.streams[s].draft_toks = [int(x) for x in toks_h[b, :N_DRAFT].tolist()]
            self.drafter.pos[s] = int(new_positions[b])

    def _draft_initial_for_batch(self, sids: Sequence[int], vb: dict):
        B = len(sids)
        anchors = [self.streams[s].anchor for s in sids]
        positions = [self.streams[s].pos for s in sids]
        self._upload_bf16_tile_fast(self._build_df2_emb_torch(anchors, vb["M_pad"]), vb["d_emb"], f"de_{B}")
        dc, ds = self._build_rope_torch(positions, vb["M_pad"])
        self._upload_bf16_tile_fast(dc, vb["d_cos"], f"dc_{B}")
        self._upload_bf16_tile_fast(ds, vb["d_sin"], f"ds_{B}")
        vb["h_ls"].zero_(); vb["h_anc"].zero_()
        for b in range(B):
            vb["h_ls"][0, 0, 0, b] = min(positions[b], DF_WINDOW)
            vb["h_anc"][0, 0, 0, b] = anchors[b]
        self._upload_into(vb["h_ls"], vb["d_ls"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(vb["h_anc"], vb["d_anc"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        out_d = self._draft_body(vb, append_taps=False)
        if not self.is_mesh:
            toks_h = ttnn.to_torch(out_d).to(torch.int64)
            for b, s in enumerate(sids):
                self.streams[s].draft_toks = [int(x) for x in toks_h[b, :N_DRAFT].tolist()]
        else:
            h, vals16, ids16 = out_d
            self._select_multi_from_lmh(h, vals16, ids16, vb, sids, positions)

    def _sync_page_tables(self, sids: Sequence[int], vb: dict):
        B = len(sids)
        bpt = KV_PAGE_TOKENS // DEFAULT_BLOCK_SIZE
        for s in sids:
            st = self.streams[s]
            # Keep the block after the current one allocated too: the 16-token verify block can spill into it
            # and the Lightning Indexer page table always references (cur_blk + 1).
            while len(st.lease.logical_to_phys) * KV_PAGE_TOKENS < st.pos + 2 * DEFAULT_BLOCK_SIZE:
                self.kv_pool.tree.grow_lease(st.lease, 1)
        ck = tuple(
            (s, self.streams[s].swa_slot, len(self.streams[s].lease.logical_to_phys),
             self.streams[s].lease.logical_to_phys[0], self.streams[s].lease.logical_to_phys[-1])
            for s in sids
        )
        if self._pt_cache_key.get(B) == ck:
            return
        self._pt_cache_key[B] = ck
        vb["h_pt_glob"].zero_()
        vb["h_pt_swa"].zero_()
        for b, s in enumerate(sids):
            st = self.streams[s]
            blk = 0
            for pg in st.lease.logical_to_phys:
                base = int(pg) * bpt
                for off in range(bpt):
                    if blk >= self.max_glob_blks_trace:
                        break
                    vb["h_pt_glob"][b, blk] = base + off
                    blk += 1
            vb["h_pt_swa"][b] = torch.arange(st.swa_slot * self.swa_blks, (st.swa_slot + 1) * self.swa_blks, dtype=torch.int32)
        self._upload_into(vb["h_pt_glob"], vb["v_pt_glob"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(vb["h_pt_swa"], vb["v_pt_swa"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    def _step_batch_df2_oncard(self, sids: Sequence[int], vb: dict) -> Dict[int, List[int]]:
        t_all = time.perf_counter()
        B = len(sids)
        if any(len(self.streams[s].draft_toks) != N_DRAFT for s in sids) or self._oncard_sids_key.get(B) != tuple(sids):
            self._draft_initial_for_batch_oncard(sids, vb)
            t_all = time.perf_counter()

        t0 = time.perf_counter()
        self._sync_page_tables(sids, vb)
        t_emb = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        positions = [self.streams[s].pos for s in sids]
        use_sparse = False
        if self.lightning_indexer is not None and self.lightning_indexer.enabled:
            is_first = any(self.streams[s].verify_cycles == 0 for s in sids)
            qw_init = None
            if is_first and all(self.streams[s].last_idx_qw is not None for s in sids):
                qw_init = [torch.stack([self.streams[s].last_idx_qw[gi] for s in sids], dim=0) for gi in range(len(C.GLOBAL_LAYERS))]
            last_keeps = [self.streams[s].last_keep for s in sids]
            use_sparse = self.lightning_indexer.update_sparse_tables(
                sids, vb, qw_rows_by_layer=qw_init, last_keeps=last_keeps, force_refresh=is_first,
            )
        db = self.lightning_indexer.sparse_depth_bucket() if use_sparse else self._depth_bucket(max(positions) + DF_BLOCK)
        key = (B, db, bool(use_sparse))
        if key not in self._oncard_warmed:
            self._oncard_step_body(vb, db, use_sparse=use_sparse)
            ttnn.synchronize_device(self.device)
            self._oncard_warmed.add(key)
        else:
            if key not in self._oncard_traces:
                self._capture_oncard_step(vb, db, use_sparse=use_sparse)
            else:
                self._oncard_traces.move_to_end(key)
            ttnn.execute_trace(self.device, self._oncard_traces[key], cq_id=0, blocking=False)

        acc_t = ttnn.get_device_tensors(vb["accepted_out"])[0] if self.is_mesh else vb["accepted_out"]
        acc_h = ttnn.to_torch(acc_t)
        t_ver = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        unpacked = self._unpack_acc(acc_h, B)
        out_accepted: Dict[int, List[int]] = {}
        keeps: List[int] = []
        for b, s in enumerate(sids):
            keep, acc, new_pos, new_anc = unpacked[b]
            st = self.streams[s]
            st.all_ids.extend(acc)
            st.pos = int(new_pos)
            st.anchor = int(new_anc)
            st.verify_cycles += 1
            st.accepted_sum += keep
            st.last_keep = int(keep)
            self.drafter.pos[s] = int(new_pos)
            out_accepted[s] = acc
            keeps.append(keep)
        t_acc = (time.perf_counter() - t2) * 1000.0
        t_tot = (time.perf_counter() - t_all) * 1000.0

        self.stats_timings["cycles"] += 1
        self.stats_timings["emb_ms"] += t_emb
        self.stats_timings["pt_h2d_ms"] += t_emb
        self.stats_timings["verify_ms"] += t_ver
        self.stats_timings["accept_ms"] += t_acc
        self.stats_timings["total_ms"] += t_tot
        self.stats_timings["accepted_toks"] += sum(keeps)
        self._last_step_oncard = True
        return out_accepted

    def step_batch_df2(self, sids: Sequence[int]) -> Dict[int, List[int]]:
        if self.drafter is None:
            raise RuntimeError("MuseDF2Engine initialized with load_drafter=False")
        sids = list(sids)
        B = len(sids)
        assert 1 <= B <= self.max_streams
        self._ensure_rope_capacity(max(self.streams[s].pos for s in sids) + 64)
        vb = self._ensure_vbufs(B)
        if self.use_oncard_loop and sids == list(range(B)):
            return self._step_batch_df2_oncard(sids, vb)
        if self._last_step_oncard:
            for s in self.streams:
                self.streams[s].draft_toks = []
            self._last_step_oncard = False
        t_all = time.perf_counter()

        if any(len(self.streams[s].draft_toks) != N_DRAFT for s in sids):
            self._draft_initial_for_batch(sids, vb)

        t0 = time.perf_counter()
        tok_rows = [[self.streams[s].anchor] + self.streams[s].draft_toks for s in sids]
        positions = [self.streams[s].pos for s in sids]
        te_t = self._build_target_emb_torch(tok_rows, vb["M_pad"])
        t_lu = (time.perf_counter() - t0) * 1000.0
        t0b = time.perf_counter()
        self._upload_bf16_tile_fast(te_t, vb["v_emb"], f"ve_{B}")
        t_eh2d = (time.perf_counter() - t0b) * 1000.0
        t0c = time.perf_counter()
        vc, vs = self._build_rope_torch(positions, vb["M_pad"])
        self._upload_bf16_tile_fast(vc, vb["v_cos"], f"vc_{B}")
        self._upload_bf16_tile_fast(vs, vb["v_sin"], f"vs_{B}")
        vb["h_pos"].zero_()
        for b in range(B):
            vb["h_pos"][0, 0, 0, b] = positions[b]
        self._upload_into(vb["h_pos"], vb["v_pos"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        t_rh2d = (time.perf_counter() - t0c) * 1000.0
        t0d = time.perf_counter()
        self._sync_page_tables(sids, vb)
        t_ph2d = (time.perf_counter() - t0d) * 1000.0
        t_emb = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        db = self._depth_bucket(max(positions) + DF_BLOCK)
        self._run_verify(vb, db)
        ttnn.synchronize_device(self.device)
        t_ver = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        _, gi = self._gather_vocab_topk(vb["pred_vals"], vb["pred_ids"], m_valid=B * DF_BLOCK, k=1)
        pred_all = gi[:, 0].tolist()

        out_accepted: Dict[int, List[int]] = {}
        keeps: List[int] = []
        new_positions: List[int] = []
        new_anchors: List[int] = []
        for b, s in enumerate(sids):
            st = self.streams[s]
            p_row = pred_all[b * DF_BLOCK : (b + 1) * DF_BLOCK]
            dt = st.draft_toks
            keep = 1
            while keep <= N_DRAFT and p_row[keep - 1] == dt[keep - 1]:
                keep += 1
            acc = [int(p_row[k]) for k in range(keep)]
            nxt_anc = acc[-1]
            st.all_ids.extend(acc)
            st.pos += keep
            st.anchor = nxt_anc
            st.verify_cycles += 1
            st.accepted_sum += keep
            out_accepted[s] = acc
            keeps.append(keep)
            new_positions.append(st.pos)
            new_anchors.append(nxt_anc)
        t_acc = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        self._upload_bf16_tile_fast(self._build_df2_emb_torch(new_anchors, vb["M_pad"]), vb["d_emb"], f"de_{B}")
        dc, ds = self._build_rope_torch(new_positions, vb["M_pad"])
        self._upload_bf16_tile_fast(dc, vb["d_cos"], f"dc_{B}")
        self._upload_bf16_tile_fast(ds, vb["d_sin"], f"ds_{B}")
        vb["h_keep"].zero_(); vb["h_ls"].zero_(); vb["h_anc"].zero_()
        for b in range(B):
            vb["h_keep"][0, 0, 0, b] = keeps[b]
            vb["h_ls"][0, 0, 0, b] = min(new_positions[b], DF_WINDOW)
            vb["h_anc"][0, 0, 0, b] = new_anchors[b]
        self._upload_into(vb["h_keep"], vb["d_keep"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(vb["h_ls"], vb["d_ls"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._upload_into(vb["h_anc"], vb["d_anc"], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        t_dh2d = (time.perf_counter() - t3) * 1000.0
        t3b = time.perf_counter()

        d_out = self._run_draft(vb, append_taps=True)
        if not self.is_mesh:
            toks_h = ttnn.to_torch(d_out).to(torch.int64)
            for b, s in enumerate(sids):
                self.streams[s].draft_toks = [int(x) for x in toks_h[b, :N_DRAFT].tolist()]
                self.drafter.pos[s] = new_positions[b]
        else:
            h, vals16, ids16 = d_out
            self._select_multi_from_lmh(h, vals16, ids16, vb, sids, new_positions)
        t_ddev = (time.perf_counter() - t3b) * 1000.0
        t_drf = (time.perf_counter() - t3) * 1000.0
        t_tot = (time.perf_counter() - t_all) * 1000.0

        self.stats_timings["cycles"] += 1
        self.stats_timings["emb_ms"] += t_emb
        self.stats_timings["emb_lu_ms"] += t_lu
        self.stats_timings["emb_h2d_ms"] += t_eh2d
        self.stats_timings["rope_h2d_ms"] += t_rh2d
        self.stats_timings["pt_h2d_ms"] += t_ph2d
        self.stats_timings["verify_ms"] += t_ver
        self.stats_timings["accept_ms"] += t_acc
        self.stats_timings["draft_ms"] += t_drf
        self.stats_timings["drf_h2d_ms"] += t_dh2d
        self.stats_timings["drf_dev_ms"] += t_ddev
        self.stats_timings["total_ms"] += t_tot
        self.stats_timings["accepted_toks"] += sum(keeps)
        return out_accepted

    def release_traces(self):
        for tid in self._v_traces.values():
            ttnn.release_trace(self.device, tid)
        self._v_traces.clear()
        for tid, _ in self._d_traces.values():
            ttnn.release_trace(self.device, tid)
        self._d_traces.clear()
        for tid in self._oncard_traces.values():
            ttnn.release_trace(self.device, tid)
        self._oncard_traces.clear()
        self._oncard_warmed.clear()

    def close(self):
        if getattr(self, 'lightning_indexer', None) is not None:
            try:
                self.lightning_indexer.close()
            except Exception:
                pass
        try:
            self.release_traces()
        except Exception:
            pass
        if getattr(self, "_ext_owns_dev", False) and self.device is not None:
            from muse_ccl import close_muse_mesh
            self.clear_prefill_scratch()
            close_muse_mesh(self.device, self.nd)
            self.device = None
        else:
            super().close()
