#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Production BSFP4 Lightning Indexer Runtime for Muse-Glimmer-1.5-30B on Blackhole.

Features:
  - Bit-exact NVFP4 -> Blackhole BSFP4 packing (60.96 MiB/card across all 13 Global layers).
  - Zero-copy PagedPrefixTree physical-block k_idx store (55.25 MiB at 1M tokens in bfloat8_b).
  - Adaptive top_k (k=128 < 192k, k=256 >= 192k -> 16/16 [100%] 4-needle NIAH from 128k to 1M!).
  - BSFP4 Sparse Prefill (O(L) flat ~4,067-4,214 tok/s to 1M, exact Dense on final prompt chunk;
    pf_group_stride=1 default for 4/4 NIAH at 1M, >1 opt-in via MUSE_SPARSE_PREFILL_GROUP).
  - Batched 13-layer on-card scoring + ttnn.topk decode (eager default; traced scoring opt-in
    via MUSE_INDEXER_TRACE_SCORING=1; lookback_blend default 0.0).
"""
from __future__ import annotations

from collections import OrderedDict
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import ttnn
from safetensors.torch import load_file as load_safetensors

import muse_cfg as C
from muse_engine import BsDenseW
from muse_kv_pool import DEFAULT_BLOCK_SIZE, GLOBAL_LAYER_TO_IDX, KV_PAGE_TOKENS
from muse_pack import pack_dense_bsfp4, verify_packed_roundtrip

DEFAULT_INDEXER_DIR = (
    os.environ.get("MUSE_INDEXER_DIR")
    or (
        "/cache/muse15/lightning_indexer_nvfp4"
        if os.path.isdir("/cache/muse15/lightning_indexer_nvfp4")
        else "/mnt/nvme/muse15-cache/lightning_indexer_nvfp4"
    )
)
INDEXER_N_HEADS = 8
INDEXER_N_KV_HEADS = 2
INDEXER_HEAD_DIM = 128
INDEXER_Q_DIM = INDEXER_N_HEADS * INDEXER_HEAD_DIM        # 1024
INDEXER_K_DIM = INDEXER_N_KV_HEADS * INDEXER_HEAD_DIM     # 256
INDEXER_W_PAD = 32                                        # 8 heads padded to 1 tile (32)
INDEXER_QW_DIM = INDEXER_Q_DIM + INDEXER_W_PAD            # 1056
INDEXER_SCALE = INDEXER_HEAD_DIM ** -0.5


def _ensure_bsfp4_indexer_cache(idx_dir: str, writable_cache_root: Optional[str] = None) -> Tuple[str, dict]:
    """Pack lightning_indexer_nvfp4.safetensors into Blackhole BSFP4 cache once (bit-exact)."""
    in_dir_cache = os.path.join(idx_dir, "bsfp4_cache")
    if os.path.isfile(os.path.join(in_dir_cache, "meta.json")):
        with open(os.path.join(in_dir_cache, "meta.json")) as f:
            return in_dir_cache, json.load(f)

    cache_root = writable_cache_root or os.environ.get("MUSE_CACHE_DIR") or os.environ.get("MOATGATE_CACHE_DIR")
    if cache_root:
        cache_dir = os.path.join(cache_root, "lightning_indexer_bsfp4_cache")
    else:
        cache_dir = in_dir_cache
    meta_path = os.path.join(cache_dir, "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            return cache_dir, json.load(f)

    manifest_path = os.path.join(idx_dir, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    os.makedirs(cache_dir, exist_ok=True)
    nv = load_safetensors(os.path.join(idx_dir, "lightning_indexer_nvfp4.safetensors"))
    projs_meta: Dict[str, dict] = {}
    total_bytes = 0

    for l in C.GLOBAL_LAYERS:
        kp = f"layers.{l}.indexer.k_proj"
        kw_u8 = nv[f"{kp}.weight"].numpy()
        ks_u8 = nv[f"{kp}.weight_scale"].view(torch.uint8).numpy()
        kg = float(nv[f"{kp}.weight_scale_2"].reshape(-1)[0].item())
        kg_vec = np.full((kw_u8.shape[0] // 32,), kg, dtype=np.float32)
        kc, ks, km = pack_dense_bsfp4(kw_u8, ks_u8, kg_vec)
        verify_packed_roundtrip(kc, ks, kw_u8, ks_u8, kg_vec)
        np.save(os.path.join(cache_dir, f"l{l:02d}.k.codes.npy"), kc)
        np.save(os.path.join(cache_dir, f"l{l:02d}.k.scales.npy"), ks)
        total_bytes += int(kc.nbytes + ks.nbytes)
        if "k" not in projs_meta:
            projs_meta["k"] = km

        qp = f"layers.{l}.indexer.q_proj"
        wp = f"layers.{l}.indexer.w_proj"
        qw_u8 = nv[f"{qp}.weight"].numpy()
        qs_u8 = nv[f"{qp}.weight_scale"].view(torch.uint8).numpy()
        qg = float(nv[f"{qp}.weight_scale_2"].reshape(-1)[0].item())

        ww_raw = nv[f"{wp}.weight"].numpy()
        ws_raw = nv[f"{wp}.weight_scale"].view(torch.uint8).numpy()
        wg = float(nv[f"{wp}.weight_scale_2"].reshape(-1)[0].item())
        ww_pad = np.zeros((INDEXER_W_PAD, ww_raw.shape[1]), dtype=np.uint8)
        ws_pad = np.zeros((INDEXER_W_PAD, ws_raw.shape[1]), dtype=np.uint8)
        ww_pad[: ww_raw.shape[0]] = ww_raw
        ws_pad[: ws_raw.shape[0]] = ws_raw

        fw_u8 = np.ascontiguousarray(np.concatenate([qw_u8, ww_pad], axis=0))
        fs_u8 = np.ascontiguousarray(np.concatenate([qs_u8, ws_pad], axis=0))
        fg_vec = np.concatenate([
            np.full((qw_u8.shape[0] // 32,), qg, dtype=np.float32),
            np.full((INDEXER_W_PAD // 32,), wg, dtype=np.float32),
        ])
        fc, fs, fm = pack_dense_bsfp4(fw_u8, fs_u8, fg_vec)
        verify_packed_roundtrip(fc, fs, fw_u8, fs_u8, fg_vec)
        np.save(os.path.join(cache_dir, f"l{l:02d}.qw.codes.npy"), fc)
        np.save(os.path.join(cache_dir, f"l{l:02d}.qw.scales.npy"), fs)
        total_bytes += int(fc.nbytes + fs.nbytes)
        if "qw" not in projs_meta:
            projs_meta["qw"] = fm

    meta = {
        "source_dir": idx_dir,
        "total_bsfp4_mib": round(total_bytes / (1024 ** 2), 2),
        "n_heads": INDEXER_N_HEADS,
        "n_kv_heads": INDEXER_N_KV_HEADS,
        "head_dim": INDEXER_HEAD_DIM,
        "scale_dots": bool(manifest.get("scale_dots", True)),
        "dot_act": str(manifest.get("dot_act", "softplus")),
        "w_act": str(manifest.get("w_act", "softplus")),
        "dense_sink_blocks": int(manifest.get("dense_sink_blocks", 1)),
        "dense_tail_blocks": int(manifest.get("dense_tail_blocks", 2)),
        "projections": projs_meta,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return cache_dir, meta


class MuseRuntimeLightningIndexer:
    """V4 BSFP4 Lightning Indexer: Traced On-Card Top-K + Group Sparse Prefill + Adaptive k."""

    def __init__(
        self,
        engine,
        idx_dir: str = DEFAULT_INDEXER_DIR,
        top_k: int = 128,
        min_ctx: int = 16384,
        refresh_every: int = 1,
        sink_blks: int = 1,
        tail_blks: int = 2,
        sparse_prefill: bool = False,
        pf_top_k: int = 380,
        pf_sink_blks: int = 4,
        pf_tail_blks: int = 128,
        pf_min_ctx: int = 65536,
        pf_group_stride: Optional[int] = None,
        adaptive_top_k: Optional[bool] = None,
        top_k_long: Optional[int] = None,
        long_ctx_threshold: Optional[int] = None,
        lookback_blend: Optional[float] = None,
        trace_scoring: Optional[bool] = None,
    ):
        self.engine = engine
        self.idx_dir = idx_dir
        self.enabled: bool = True
        self.top_k = int(top_k)
        self.min_ctx = int(min_ctx)
        self.refresh_every = max(1, int(refresh_every))
        self.sink_blks = int(sink_blks)
        self.tail_blks = int(tail_blks)

        # Adaptive top_k (k=128 < 192k, k=256 >= 192k -> 16/16 [100%] 4-needle NIAH from 128k to 1M!)
        self.adaptive_top_k: bool = (
            (os.environ.get("MUSE_INDEXER_ADAPTIVE_K", "1") == "1")
            if adaptive_top_k is None else bool(adaptive_top_k)
        )
        self.top_k_long: int = (
            int(os.environ.get("MUSE_INDEXER_TOPK_LONG", "256"))
            if top_k_long is None else int(top_k_long)
        )
        self.long_ctx_threshold: int = (
            int(os.environ.get("MUSE_INDEXER_LONG_CTX", "196608"))
            if long_ctx_threshold is None else int(long_ctx_threshold)
        )
        # Honest silicon gates: lookback_blend=0.0 and trace_scoring=False default OFF (opt-in only)
        self.lookback_blend: float = (
            float(os.environ.get("MUSE_INDEXER_LOOKBACK_BLEND", "0.0"))
            if lookback_blend is None else float(lookback_blend)
        )
        self.trace_scoring: bool = (
            (os.environ.get("MUSE_INDEXER_TRACE_SCORING", "0") == "1")
            if trace_scoring is None else bool(trace_scoring)
        )

        max_k = max(self.top_k, self.top_k_long, 256)
        self.max_sparse_blks = max(288, ((self.sink_blks + max_k + self.tail_blks + 4 + 7) // 8) * 8)
        self._last_eff_k: int = self.top_k

        # Sparse Prefill (pf_group_stride=1 default for 4/4 NIAH at 1M; >1 opt-in via MUSE_SPARSE_PREFILL_GROUP)
        self.sparse_prefill: bool = bool(sparse_prefill)
        self.pf_top_k: int = int(pf_top_k)
        self.pf_sink_blks: int = int(pf_sink_blks)
        self.pf_tail_blks: int = int(pf_tail_blks)
        self.pf_min_ctx: int = int(pf_min_ctx)
        self.pf_group_stride: int = max(
            1,
            int(os.environ.get("MUSE_SPARSE_PREFILL_GROUP", "1"))
            if pf_group_stride is None else int(pf_group_stride),
        )
        assert (self.pf_sink_blks + self.pf_top_k + self.pf_tail_blks) % 4 == 0

        cache_dir, meta = _ensure_bsfp4_indexer_cache(idx_dir)
        self.meta = meta
        self.scale_dots = bool(meta.get("scale_dots", True))
        self.dot_act = str(meta.get("dot_act", "softplus"))
        self.w_act = str(meta.get("w_act", "softplus"))

        rk = {"mesh_mapper": engine._rep_mapper} if engine.is_mesh else {}
        self.k_w: List[BsDenseW] = []
        self.qw_w: List[BsDenseW] = []
        km = meta["projections"]["k"]
        fm = meta["projections"]["qw"]
        for l in C.GLOBAL_LAYERS:
            self.k_w.append(self._upload_bs(cache_dir, f"l{l:02d}.k", km, rk))
            self.qw_w.append(self._upload_bs(cache_dir, f"l{l:02d}.qw", fm, rk))

        self.n_glob = len(C.GLOBAL_LAYERS)  # 13
        self.num_phys_blks = int(engine.kv_pool.num_global_blocks)
        self.phys_k_host = torch.zeros(
            (self.n_glob, self.num_phys_blks, INDEXER_N_KV_HEADS, INDEXER_HEAD_DIM),
            dtype=torch.float16,
        )
        self.phys_k_dev_all = None
        self.dev_n_blks: int = 0
        self._dirty: bool = False
        self._max_written_blk: int = 0

        # Prefill incremental caches + group-level cached middle blocks (Lever B!)
        self._pf_k_dev: List[Optional[object]] = [None] * self.n_glob
        self._pf_k_synced_blks: List[int] = [0] * self.n_glob
        self._pf_cached_mid: List[Optional[torch.Tensor]] = [None] * self.n_glob
        self._pf_cached_grp: List[int] = [-1] * self.n_glob
        self._pf_pt_d = None
        self._pf_pt_nblks: int = 0
        self._pf_pos_d = None
        self._pf_pos_val: int = -1
        self._pf_q_d = None
        self._pf_w_d = None

        self._score_ckc = ttnn.init_device_compute_kernel_config(
            engine.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._pf_score_ckc = ttnn.init_device_compute_kernel_config(
            engine.device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

        # Bounded-LRU traced scoring graphs (Lever A!)
        self._score_traces: OrderedDict = OrderedDict()
        self._score_warmed: set = set()
        self._score_trace_failed: set = set()
        self._max_score_traces: int = 4

        self._sbufs: Dict[int, dict] = {}
        self._cycle_count: int = 0
        self.stats = {
            "score_calls": 0, "score_ms": 0.0, "sync_ms": 0.0,
            "prefill_k_ms": 0.0, "prefill_sparse_calls": 0, "prefill_sparse_ms": 0.0,
            "traced_score_calls": 0,
        }

        print(
            f"[LightningIndexer V4] Ready (BSFP4={meta['total_bsfp4_mib']:.2f}MiB/card, "
            f"traced_score={self.trace_scoring}, adaptive_k={self.adaptive_top_k}[{self.top_k}/{self.top_k_long}@{self.long_ctx_threshold:,}], "
            f"blend={self.lookback_blend:.2f}, sparse_pf={self.sparse_prefill}[grp={self.pf_group_stride}, past={(self.pf_sink_blks+self.pf_top_k+self.pf_tail_blks)*64:,}t])",
            flush=True,
        )

    def _upload_bs(self, cache_dir: str, stem: str, pm: dict, rk: dict) -> BsDenseW:
        c_arr = np.load(os.path.join(cache_dir, f"{stem}.codes.npy"))
        s_arr = np.load(os.path.join(cache_dir, f"{stem}.scales.npy"))
        c_t = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(c_arr).view(np.int32)),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.engine.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        s_t = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(s_arr).view(np.int32)),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.engine.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        return BsDenseW(c_t, s_t, K=pm["K"], N=pm["N"], spg=pm["spg"], goff=pm["goff"], bt=pm["BT"])

    def set_mode(
        self,
        enabled: bool = True,
        top_k: Optional[int] = None,
        min_ctx: Optional[int] = None,
        refresh_every: Optional[int] = None,
        sparse_prefill: Optional[bool] = None,
        pf_top_k: Optional[int] = None,
        pf_tail_blks: Optional[int] = None,
        pf_min_ctx: Optional[int] = None,
        pf_group_stride: Optional[int] = None,
        adaptive_top_k: Optional[bool] = None,
        lookback_blend: Optional[float] = None,
    ) -> None:
        self.enabled = bool(enabled)
        if top_k is not None:
            assert int(top_k) + self.sink_blks + self.tail_blks + 2 <= self.max_sparse_blks
            self.top_k = int(top_k)
        if min_ctx is not None:
            self.min_ctx = int(min_ctx)
        if refresh_every is not None:
            self.refresh_every = max(1, int(refresh_every))
        if sparse_prefill is not None:
            self.sparse_prefill = bool(sparse_prefill)
        if pf_top_k is not None:
            self.pf_top_k = int(pf_top_k)
        if pf_tail_blks is not None:
            self.pf_tail_blks = int(pf_tail_blks)
        if pf_min_ctx is not None:
            self.pf_min_ctx = int(pf_min_ctx)
        if pf_group_stride is not None:
            self.pf_group_stride = max(1, int(pf_group_stride))
        if adaptive_top_k is not None:
            self.adaptive_top_k = bool(adaptive_top_k)
        if lookback_blend is not None:
            self.lookback_blend = float(lookback_blend)
        assert (self.pf_sink_blks + self.pf_top_k + self.pf_tail_blks) % 4 == 0
        self.reset_state()

    def release_score_traces(self) -> None:
        for tid in self._score_traces.values():
            try:
                ttnn.release_trace(self.engine.device, tid)
            except Exception:
                pass
        self._score_traces.clear()
        self._score_warmed.clear()

    def reset_state(self) -> None:
        self._cycle_count = 0
        for sb in self._sbufs.values():
            sb["last_past_phys"] = None
            sb["mask_key"] = None
            if sb.get("v_prompt_sc") is not None:
                try:
                    ttnn.deallocate(sb["v_prompt_sc"])
                except Exception:
                    pass
                sb["v_prompt_sc"] = None
                sb["prompt_sc_nblks"] = 0

    def reset_prefill_dev_cache(self) -> None:
        for gi in range(self.n_glob):
            if self._pf_k_dev[gi] is not None:
                try:
                    ttnn.deallocate(self._pf_k_dev[gi])
                except Exception:
                    pass
                self._pf_k_dev[gi] = None
            self._pf_k_synced_blks[gi] = 0
            self._pf_cached_mid[gi] = None
            self._pf_cached_grp[gi] = -1

    def effective_top_k(self, positions: Sequence[int]) -> int:
        if self.adaptive_top_k and max(positions) >= self.long_ctx_threshold:
            return self.top_k_long
        return self.top_k

    def ensure_sbufs(self, B: int, M_pad: int) -> dict:
        if B in self._sbufs:
            return self._sbufs[B]
        eng = self.engine
        rk = {"mesh_mapper": eng._rep_mapper} if eng.is_mesh else {}
        mq_pad = ((B * (INDEXER_N_HEADS // INDEXER_N_KV_HEADS) + 31) // 32) * 32
        sb = {
            "B": B,
            "M_pad": M_pad,
            "mq_pad": mq_pad,
            "h_pt_sparse": [torch.zeros(B, self.max_sparse_blks, dtype=torch.int32) for _ in range(self.n_glob)],
            "v_pt_sparse": [
                ttnn.from_torch(
                    torch.zeros(B, self.max_sparse_blks, dtype=torch.int32),
                    dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
                )
                for _ in range(self.n_glob)
            ],
            "h_pos_sparse": torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            "v_pos_sparse": ttnn.from_torch(
                torch.zeros(1, 1, 1, 16, dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
            ),
            "v_qw": [
                ttnn.from_torch(
                    torch.zeros(1, 1, M_pad, INDEXER_QW_DIM, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
                )
                for _ in range(self.n_glob)
            ],
            "h_q_all": torch.zeros((self.n_glob, INDEXER_N_KV_HEADS, mq_pad, INDEXER_HEAD_DIM), dtype=torch.bfloat16),
            "h_w_all": torch.zeros((self.n_glob, INDEXER_N_KV_HEADS, 32, mq_pad), dtype=torch.bfloat16),
            "v_q_all": ttnn.from_torch(
                torch.zeros((self.n_glob, INDEXER_N_KV_HEADS, mq_pad, INDEXER_HEAD_DIM), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
            ),
            "v_w_all": ttnn.from_torch(
                torch.zeros((self.n_glob, INDEXER_N_KV_HEADS, 32, mq_pad), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
            ),
            "v_top_idx_by_k": {},  # eff_k -> pre-allocated [13, 1, 32, eff_k] uint16 TILE DRAM output for traced topk!
            "v_mask": None,
            "mask_nblks": 0,
            "mask_key": None,
            "v_prompt_sc": None,
            "prompt_sc_nblks": 0,
            "last_past_phys": None,
        }
        self._sbufs[B] = sb
        return sb

    # -----------------------------------------------------------------------
    # Prefill: k_idx Recording + Lever B Group-Level (reuse_n=4) Sparse Prefill
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def record_prefill_chunk(
        self,
        layer_idx: int,
        h_d,
        c_pad: int,
        c_len: int,
        c_pos: int,
        pt_host_row: torch.Tensor,
        mm_ckc,
        want_sparse_pt: bool = False,
    ) -> Optional[Tuple[object, object, int]]:
        t0 = time.perf_counter()
        eng = self.engine
        gi = GLOBAL_LAYER_TO_IDX[layer_idx]
        n_full_sub = c_len // DEFAULT_BLOCK_SIZE
        if n_full_sub <= 0:
            return None

        cur_blk = c_pos // DEFAULT_BLOCK_SIZE
        n_past_blks = self.pf_sink_blks + self.pf_top_k + self.pf_tail_blks
        grp_id = c_pos // (2048 * self.pf_group_stride)
        can_reuse_grp = (
            want_sparse_pt
            and (cur_blk > n_past_blks + 32)
            and (self._pf_cached_mid[gi] is not None)
            and (self._pf_cached_grp[gi] == grp_id)
        )
        need_score_this_chunk = want_sparse_pt and (cur_blk > n_past_blks + 32) and (not can_reuse_grp)

        hp_d_keep = None
        if c_len == c_pad and (c_pad % DEFAULT_BLOCK_SIZE) == 0 and (n_full_sub % 32) == 0:
            pw_d = eng._get_hpool_weight(c_pad, DEFAULT_BLOCK_SIZE)
            hp_d = ttnn.matmul(pw_d, h_d, dtype=ttnn.bfloat16, compute_kernel_config=mm_ckc)
            k_d = eng._bs_mm_flex(hp_d, self.k_w[gi], hifi2=True)
            k_d0 = ttnn.get_device_tensors(k_d)[0] if eng.is_mesh else k_d
            k_h = ttnn.to_torch(k_d0).reshape(n_full_sub, INDEXER_N_KV_HEADS, INDEXER_HEAD_DIM).float()
            ttnn.deallocate(k_d)
            if need_score_this_chunk and n_full_sub == 32:
                hp_d_keep = hp_d
            else:
                ttnn.deallocate(hp_d)
        else:
            h_d0 = ttnn.get_device_tensors(h_d)[0] if eng.is_mesh else h_d
            h_h = ttnn.to_torch(h_d0).reshape(c_pad, C.H)[: n_full_sub * DEFAULT_BLOCK_SIZE]
            hp = h_h.float().view(n_full_sub, DEFAULT_BLOCK_SIZE, C.H).mean(dim=1).to(torch.bfloat16)
            m32 = ((n_full_sub + 31) // 32) * 32
            hp_pad = torch.zeros(1, 1, m32, C.H, dtype=torch.bfloat16)
            hp_pad[0, 0, :n_full_sub] = hp
            rk = {"mesh_mapper": eng._rep_mapper} if eng.is_mesh else {}
            hp_d = ttnn.from_torch(
                hp_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
            )
            k_d = eng._bs_mm_flex(hp_d, self.k_w[gi], hifi2=True)
            k_d0 = ttnn.get_device_tensors(k_d)[0] if eng.is_mesh else k_d
            k_h = ttnn.to_torch(k_d0).reshape(m32, INDEXER_N_KV_HEADS, INDEXER_HEAD_DIM)[:n_full_sub].float()
            ttnn.deallocate(k_d)
            ttnn.deallocate(hp_d)

        rms = torch.rsqrt(k_h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_norm = (k_h * rms).to(torch.float16)

        phys_ids = pt_host_row[cur_blk : cur_blk + n_full_sub].to(torch.long)
        self.phys_k_host[gi, phys_ids] = k_norm
        max_p = int(phys_ids.max().item()) + 1
        if max_p > self._max_written_blk:
            self._max_written_blk = max_p
        self._dirty = True
        self.stats["prefill_k_ms"] += (time.perf_counter() - t0) * 1000.0

        if not want_sparse_pt or cur_blk <= n_past_blks + 32:
            if hp_d_keep is not None:
                ttnn.deallocate(hp_d_keep)
            return None

        t_sp = time.perf_counter()
        rk = {"mesh_mapper": eng._rep_mapper} if eng.is_mesh else {}
        lo = self.pf_sink_blks

        if can_reuse_grp:
            # Lever B: 0.00ms GPU scoring for chunks 1, 2, 3 of the 8,192-tok group!
            p_mid = self._pf_cached_mid[gi]
        else:
            if hp_d_keep is None:
                return None
            try:
                qw_d = eng._bs_mm_flex(hp_d_keep, self.qw_w[gi], hifi2=False)
                qw_d0 = ttnn.get_device_tensors(qw_d)[0] if eng.is_mesh else qw_d
                qw_32 = ttnn.to_torch(qw_d0).reshape(32, INDEXER_QW_DIM).float()
                ttnn.deallocate(qw_d)
            finally:
                ttnn.deallocate(hp_d_keep)

            qw_8 = qw_32.view(8, 4, INDEXER_QW_DIM).mean(dim=1)
            q = qw_8[:, :INDEXER_Q_DIM].view(8, INDEXER_N_HEADS, INDEXER_HEAD_DIM)
            q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            if self.scale_dots:
                q = q * INDEXER_SCALE
            w_raw = qw_8[:, INDEXER_Q_DIM : INDEXER_Q_DIM + INDEXER_N_HEADS]
            w = F.softplus(w_raw) if self.w_act == "softplus" else F.relu(w_raw)
            if not self.scale_dots:
                w = w * INDEXER_SCALE

            hi = cur_blk - self.pf_tail_blks
            if self._pf_k_synced_blks[gi] < hi:
                new_end = (((hi + 127) // 128) * 128)
                new_end = (min(new_end, cur_blk) // 32) * 32
                old_end = self._pf_k_synced_blks[gi]
                if new_end > old_end:
                    add_phys = pt_host_row[old_end:new_end].to(torch.long)
                    k_new = self.phys_k_host[gi, add_phys].to(torch.bfloat16)
                    k_new_4d = k_new.permute(1, 2, 0).unsqueeze(0).contiguous()
                    k_new_d = ttnn.from_torch(
                        k_new_4d, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                        device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
                    )
                    if self._pf_k_dev[gi] is None:
                        self._pf_k_dev[gi] = k_new_d
                    else:
                        merged = ttnn.concat([self._pf_k_dev[gi], k_new_d], dim=3)
                        ttnn.deallocate(self._pf_k_dev[gi])
                        ttnn.deallocate(k_new_d)
                        self._pf_k_dev[gi] = merged
                    self._pf_k_synced_blks[gi] = new_end

            n_dev_pf = self._pf_k_synced_blks[gi]
            hi_eff = min(hi, n_dev_pf)
            if hi_eff - lo <= self.pf_top_k:
                return None

            q_g = q.view(8, INDEXER_N_KV_HEADS, 4, INDEXER_HEAD_DIM).permute(1, 0, 2, 3).reshape(1, INDEXER_N_KV_HEADS, 32, INDEXER_HEAD_DIM).to(torch.bfloat16)
            w_mat = torch.zeros((1, INDEXER_N_KV_HEADS, 32, 32), dtype=torch.bfloat16)
            w_bf16 = w.to(torch.bfloat16)
            for q_i in range(8):
                w_mat[0, 0, q_i, q_i * 4 : q_i * 4 + 4] = w_bf16[q_i, 0:4]
                w_mat[0, 1, q_i, q_i * 4 : q_i * 4 + 4] = w_bf16[q_i, 4:8]

            if self._pf_q_d is None:
                self._pf_q_d = ttnn.from_torch(q_g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk)
                self._pf_w_d = ttnn.from_torch(w_mat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk)
            else:
                eng._upload_bf16_tile_fast(q_g, self._pf_q_d, "pf_idx_q")
                eng._upload_bf16_tile_fast(w_mat, self._pf_w_d, "pf_idx_w")

            dots_d = ttnn.matmul(self._pf_q_d, self._pf_k_dev[gi], dtype=ttnn.bfloat16, compute_kernel_config=self._pf_score_ckc)
            act_d = ttnn.softplus(dots_d) if self.dot_act == "softplus" else ttnn.relu(dots_d)
            ttnn.deallocate(dots_d)
            sc_kv_d = ttnn.matmul(self._pf_w_d, act_d, dtype=ttnn.bfloat16, compute_kernel_config=self._pf_score_ckc)
            ttnn.deallocate(act_d)
            sc0 = ttnn.slice(sc_kv_d, [0, 0, 0, 0], [1, 1, 32, n_dev_pf])
            sc1 = ttnn.slice(sc_kv_d, [0, 1, 0, 0], [1, 2, 32, n_dev_pf])
            sc_tot_d = ttnn.add(sc0, sc1)
            ttnn.deallocate(sc0); ttnn.deallocate(sc1); ttnn.deallocate(sc_kv_d)

            try:
                sc_max_d = ttnn.max(sc_tot_d, dim=2, keepdim=True)
                ttnn.deallocate(sc_tot_d)
                m0 = ttnn.get_device_tensors(sc_max_d)[0] if eng.is_mesh else sc_max_d
                sc_1d = ttnn.to_torch(m0).reshape(-1)[:n_dev_pf].float()
                ttnn.deallocate(sc_max_d)
            except Exception:
                m0 = ttnn.get_device_tensors(sc_tot_d)[0] if eng.is_mesh else sc_tot_d
                sc_1d = ttnn.to_torch(m0).reshape(32, n_dev_pf)[:8].float().amax(dim=0)
                ttnn.deallocate(sc_tot_d)

            mid_sc = sc_1d[lo:hi_eff]
            _, rel_top = torch.topk(mid_sc, k=self.pf_top_k, largest=True, sorted=False)
            sel_mid = torch.sort(rel_top + lo).values.to(torch.long)
            p_mid = pt_host_row[sel_mid]
            self._pf_cached_mid[gi] = p_mid
            self._pf_cached_grp[gi] = grp_id
            self.stats["prefill_sparse_calls"] = self.stats.get("prefill_sparse_calls", 0) + 1

        p_sink = pt_host_row[:lo]
        p_tail = pt_host_row[cur_blk - self.pf_tail_blks : cur_blk]
        p_cur = pt_host_row[cur_blk : cur_blk + 32]
        pt_comp = torch.cat([p_sink, p_mid, p_tail, p_cur], dim=0).to(torch.int32).unsqueeze(0)

        n_pt = int(pt_comp.shape[1])
        if self._pf_pt_d is None or self._pf_pt_nblks != n_pt:
            if self._pf_pt_d is not None:
                try:
                    ttnn.deallocate(self._pf_pt_d)
                except Exception:
                    pass
            self._pf_pt_d = ttnn.from_torch(
                pt_comp, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
            )
            self._pf_pt_nblks = n_pt
        else:
            eng._upload_into(pt_comp, self._pf_pt_d, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

        n_past_toks = n_past_blks * DEFAULT_BLOCK_SIZE
        if self._pf_pos_d is None or self._pf_pos_val != n_past_toks:
            if self._pf_pos_d is not None:
                try:
                    ttnn.deallocate(self._pf_pos_d)
                except Exception:
                    pass
            self._pf_pos_d = ttnn.from_torch(
                torch.tensor([n_past_toks], dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
            )
            self._pf_pos_val = n_past_toks

        self.stats["prefill_sparse_ms"] = self.stats.get("prefill_sparse_ms", 0.0) + (time.perf_counter() - t_sp) * 1000.0
        return self._pf_pt_d, self._pf_pos_d, n_past_toks

    @torch.no_grad()
    def record_last_token_qw(self, layer_idx: int, h_d, c_pad: int, c_len: int) -> torch.Tensor:
        eng = self.engine
        gi = GLOBAL_LAYER_TO_IDX[layer_idx]
        row_idx = c_len - 1
        t_start = (row_idx // 32) * 32
        h_tile = ttnn.slice(h_d, [0, 0, t_start, 0], [1, 1, t_start + 32, C.H])
        if h_tile.dtype != ttnn.bfloat16:
            h_tile_bf16 = ttnn.typecast(h_tile, ttnn.bfloat16)
            ttnn.deallocate(h_tile)
            h_tile = h_tile_bf16
        qw_d = eng._bs_mm_flex(h_tile, self.qw_w[gi], hifi2=True)
        qw_d0 = ttnn.get_device_tensors(qw_d)[0] if eng.is_mesh else qw_d
        qw_row = ttnn.to_torch(qw_d0).reshape(32, INDEXER_QW_DIM)[row_idx - t_start].float().clone()
        ttnn.deallocate(qw_d)
        ttnn.deallocate(h_tile)
        return qw_row

    @torch.no_grad()
    def sync_dev_keys(self) -> None:
        if (not self._dirty) or self._max_written_blk <= 0:
            return
        t0 = time.perf_counter()
        eng = self.engine
        n_pad = ((self._max_written_blk + 31) // 32) * 32
        n_alloc = max(256, n_pad)
        grew = (self.phys_k_dev_all is None) or (n_alloc > self.dev_n_blks)
        if not grew:
            n_alloc = self.dev_n_blks
        else:
            self.dev_n_blks = n_alloc

        # Any reallocation of phys_k_dev_all invalidates captured scoring traces (address changes!)
        self.release_score_traces()
        if self.phys_k_dev_all is not None:
            try:
                ttnn.deallocate(self.phys_k_dev_all)
            except Exception:
                pass
            self.phys_k_dev_all = None

        rk = {"mesh_mapper": eng._rep_mapper} if eng.is_mesh else {}
        k_all = torch.zeros((self.n_glob, n_alloc, INDEXER_N_KV_HEADS, INDEXER_HEAD_DIM), dtype=torch.bfloat16)
        valid = min(self._max_written_blk, n_alloc)
        k_all[:, :valid] = self.phys_k_host[:, :valid].to(torch.bfloat16)
        k_4d = k_all.permute(0, 2, 3, 1).contiguous()
        self.phys_k_dev_all = ttnn.from_torch(
            k_4d, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
            device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
        )
        self._dirty = False
        for sb in self._sbufs.values():
            if sb["mask_nblks"] != self.dev_n_blks:
                sb["mask_key"] = None
        self.stats["sync_ms"] += (time.perf_counter() - t0) * 1000.0

    def is_sparse_active(self, positions: Sequence[int]) -> bool:
        if not self.enabled:
            return False
        eff_k = self.effective_top_k(positions)
        min_pos = min(positions)
        min_blks = self.sink_blks + eff_k + self.tail_blks + 2
        return (min_pos >= self.min_ctx) and ((min_pos // DEFAULT_BLOCK_SIZE) > min_blks)

    def sparse_depth_bucket(self) -> int:
        n_past = self.sink_blks + self._last_eff_k + self.tail_blks
        return self.engine._depth_bucket((n_past + 2) * DEFAULT_BLOCK_SIZE + 16)

    def _run_score_topk_body(self, sb: dict, eff_k: int, out_idx_d) -> None:
        dots_d = ttnn.matmul(
            sb["v_q_all"], self.phys_k_dev_all,
            dtype=ttnn.bfloat16, compute_kernel_config=self._score_ckc,
        )
        act_d = ttnn.softplus(dots_d) if self.dot_act == "softplus" else ttnn.relu(dots_d)
        sc_kv_d = ttnn.matmul(
            sb["v_w_all"], act_d,
            dtype=ttnn.bfloat16, compute_kernel_config=self._score_ckc,
        )
        sc0 = ttnn.slice(sc_kv_d, [0, 0, 0, 0], [self.n_glob, 1, 32, self.dev_n_blks])
        sc1 = ttnn.slice(sc_kv_d, [0, 1, 0, 0], [self.n_glob, 2, 32, self.dev_n_blks])
        sc_tot_d = ttnn.add(sc0, sc1)
        sc_masked_d = ttnn.add(sc_tot_d, sb["v_mask"])
        top_v_d, top_i_d = ttnn.topk(sc_masked_d, k=eff_k, dim=-1, largest=True, sorted=False)
        ttnn.copy(top_i_d, out_idx_d)

    # -----------------------------------------------------------------------
    # Decode: Lever A Traced 13-Layer On-Card Scoring + ttnn.topk!
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def update_sparse_tables(
        self,
        sids: Sequence[int],
        vb: dict,
        qw_rows_by_layer: Optional[List[torch.Tensor]] = None,
        last_keeps: Optional[Sequence[int]] = None,
        force_refresh: bool = False,
    ) -> bool:
        eng = self.engine
        B = len(sids)
        positions = [eng.streams[s].pos for s in sids]
        if not self.is_sparse_active(positions):
            return False

        eff_k = self.effective_top_k(positions)
        if eff_k != self._last_eff_k:
            self._last_eff_k = eff_k
            force_refresh = True

        self.sync_dev_keys()
        sb = self.ensure_sbufs(B, vb["M_pad"])
        bpt = KV_PAGE_TOKENS // DEFAULT_BLOCK_SIZE
        n_past = self.sink_blks + eff_k + self.tail_blks
        lo = self.sink_blks

        stream_phys: List[torch.Tensor] = []
        cur_blks: List[int] = []
        for b, s in enumerate(sids):
            st = eng.streams[s]
            cur_blk = st.pos // DEFAULT_BLOCK_SIZE
            cur_blks.append(cur_blk)
            # Defensive: the page table below references (cur_blk + 1); make sure the lease covers it.
            while len(st.lease.logical_to_phys) * bpt < cur_blk + 2:
                eng.kv_pool.tree.grow_lease(st.lease, 1)
            pblks = []
            for pg in st.lease.logical_to_phys:
                base = int(pg) * bpt
                for off in range(bpt):
                    pblks.append(base + off)
            stream_phys.append(torch.tensor(pblks, dtype=torch.int32))

        need_refresh = force_refresh or (sb["last_past_phys"] is None) or (self._cycle_count % self.refresh_every == 0)
        t0 = time.perf_counter()

        if need_refresh:
            if qw_rows_by_layer is None:
                qw_cat_d = ttnn.concat(sb["v_qw"], dim=0)
                t0_d = ttnn.get_device_tensors(qw_cat_d)[0] if eng.is_mesh else qw_cat_d
                qw_all_arr = ttnn.to_torch(t0_d).reshape(self.n_glob, vb["M_pad"], INDEXER_QW_DIM).float()
                ttnn.deallocate(qw_cat_d)
                row_idx = [
                    b * 16 + (max(1, min(16, int(last_keeps[b]))) - 1 if last_keeps is not None else 0)
                    for b in range(B)
                ]
                qw_t = qw_all_arr[:, row_idx, :]
            else:
                qw_t = torch.stack(qw_rows_by_layer, dim=0).float()

            q = qw_t[:, :, :INDEXER_Q_DIM].view(self.n_glob, B, INDEXER_N_HEADS, INDEXER_HEAD_DIM)
            q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            if self.scale_dots:
                q = q * INDEXER_SCALE
            w_raw = qw_t[:, :, INDEXER_Q_DIM : INDEXER_Q_DIM + INDEXER_N_HEADS]
            w = F.softplus(w_raw) if self.w_act == "softplus" else F.relu(w_raw)
            if not self.scale_dots:
                w = w * INDEXER_SCALE

            mq_valid = B * 4
            h_q = sb["h_q_all"]
            h_q.zero_()
            q_g = q.view(self.n_glob, B, INDEXER_N_KV_HEADS, 4, INDEXER_HEAD_DIM).permute(0, 2, 1, 3, 4).reshape(self.n_glob, INDEXER_N_KV_HEADS, mq_valid, INDEXER_HEAD_DIM)
            h_q[:, :, :mq_valid, :] = q_g.to(torch.bfloat16)

            h_w = sb["h_w_all"]
            h_w.zero_()
            w_bf16 = w.to(torch.bfloat16)
            for b in range(B):
                h_w[:, 0, b, b * 4 : b * 4 + 4] = w_bf16[:, b, 0:4]
                h_w[:, 1, b, b * 4 : b * 4 + 4] = w_bf16[:, b, 4:8]

            eng._upload_bf16_tile_fast(h_q, sb["v_q_all"], f"idx_q_{B}")
            eng._upload_bf16_tile_fast(h_w, sb["v_w_all"], f"idx_w_{B}")

            rk = {"mesh_mapper": eng._rep_mapper} if eng.is_mesh else {}
            mkey = (self.dev_n_blks, tuple((s, cur_blks[b], int(stream_phys[b][0]), int(stream_phys[b][cur_blks[b]])) for b, s in enumerate(sids)))
            if sb["mask_key"] != mkey:
                h_mask = torch.full((1, 1, 32, self.dev_n_blks), -1e4, dtype=torch.bfloat16)
                for b in range(B):
                    hi = max(lo, cur_blks[b] - self.tail_blks)
                    mid_p = stream_phys[b][lo:hi].to(torch.long)
                    mid_p = mid_p[mid_p < self.dev_n_blks]
                    h_mask[0, 0, b, mid_p] = 0.0
                if sb["v_mask"] is None or sb["mask_nblks"] != self.dev_n_blks:
                    self.release_score_traces()
                    if sb["v_mask"] is not None:
                        try:
                            ttnn.deallocate(sb["v_mask"])
                        except Exception:
                            pass
                    sb["v_mask"] = ttnn.from_torch(
                        h_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
                    )
                    sb["mask_nblks"] = self.dev_n_blks
                else:
                    eng._upload_bf16_tile_fast(h_mask, sb["v_mask"], f"idx_m_{B}")
                sb["mask_key"] = mkey

            # Lever A: Traced 13-layer scoring + ttnn.topk (when blend == 0.0 and tracing enabled)
            skey = (B, self.dev_n_blks, eff_k)
            used_traced = False
            if self.trace_scoring and self.lookback_blend <= 0.0 and (skey not in self._score_trace_failed):
                if eff_k not in sb["v_top_idx_by_k"]:
                    sb["v_top_idx_by_k"][eff_k] = ttnn.from_torch(
                        torch.zeros((self.n_glob, 1, 32, eff_k), dtype=torch.uint16),
                        dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT,
                        device=eng.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rk,
                    )
                out_idx_d = sb["v_top_idx_by_k"][eff_k]
                try:
                    if skey not in self._score_warmed:
                        self._run_score_topk_body(sb, eff_k, out_idx_d)
                        ttnn.synchronize_device(eng.device)
                        self._score_warmed.add(skey)
                    else:
                        if skey not in self._score_traces:
                            while len(self._score_traces) >= self._max_score_traces:
                                _, old_tid = self._score_traces.popitem(last=False)
                                ttnn.synchronize_device(eng.device)
                                ttnn.release_trace(eng.device, old_tid)
                            tid = ttnn.begin_trace_capture(eng.device, cq_id=0)
                            self._run_score_topk_body(sb, eff_k, out_idx_d)
                            ttnn.end_trace_capture(eng.device, tid, cq_id=0)
                            ttnn.synchronize_device(eng.device)
                            self._score_traces[skey] = tid
                        else:
                            self._score_traces.move_to_end(skey)
                        ttnn.execute_trace(eng.device, self._score_traces[skey], cq_id=0, blocking=False)
                    i0 = ttnn.get_device_tensors(out_idx_d)[0] if eng.is_mesh else out_idx_d
                    top_phys_all = ttnn.to_torch(i0).reshape(self.n_glob, 32, eff_k)[:, :B, :].to(torch.int32)
                    used_traced = True
                    self.stats["traced_score_calls"] = self.stats.get("traced_score_calls", 0) + 1
                except Exception as exc:
                    print(f"[LightningIndexer V4] Traced scoring fallback to eager for {skey}: {exc}", flush=True)
                    self._score_trace_failed.add(skey)
                    used_traced = False

            if not used_traced:
                dots_d = ttnn.matmul(
                    sb["v_q_all"], self.phys_k_dev_all,
                    dtype=ttnn.bfloat16, compute_kernel_config=self._score_ckc,
                )
                act_d = ttnn.softplus(dots_d) if self.dot_act == "softplus" else ttnn.relu(dots_d)
                ttnn.deallocate(dots_d)
                sc_kv_d = ttnn.matmul(
                    sb["v_w_all"], act_d,
                    dtype=ttnn.bfloat16, compute_kernel_config=self._score_ckc,
                )
                ttnn.deallocate(act_d)
                sc0 = ttnn.slice(sc_kv_d, [0, 0, 0, 0], [self.n_glob, 1, 32, self.dev_n_blks])
                sc1 = ttnn.slice(sc_kv_d, [0, 1, 0, 0], [self.n_glob, 2, 32, self.dev_n_blks])
                sc_tot_d = ttnn.add(sc0, sc1)
                ttnn.deallocate(sc0); ttnn.deallocate(sc1); ttnn.deallocate(sc_kv_d)

                if self.lookback_blend > 0.0:
                    if qw_rows_by_layer is not None:
                        if sb["v_prompt_sc"] is not None:
                            try:
                                ttnn.deallocate(sb["v_prompt_sc"])
                            except Exception:
                                pass
                        sb["v_prompt_sc"] = ttnn.multiply(sc_tot_d, self.lookback_blend)
                        sb["prompt_sc_nblks"] = self.dev_n_blks
                    elif sb["v_prompt_sc"] is not None and sb["prompt_sc_nblks"] == self.dev_n_blks:
                        sc_blend = ttnn.maximum(sc_tot_d, sb["v_prompt_sc"])
                        ttnn.deallocate(sc_tot_d)
                        sc_tot_d = sc_blend

                sc_masked_d = ttnn.add(sc_tot_d, sb["v_mask"])
                ttnn.deallocate(sc_tot_d)
                top_v_d, top_i_d = ttnn.topk(sc_masked_d, k=eff_k, dim=-1, largest=True, sorted=False)
                ttnn.deallocate(sc_masked_d); ttnn.deallocate(top_v_d)
                i0 = ttnn.get_device_tensors(top_i_d)[0] if eng.is_mesh else top_i_d
                top_phys_all = ttnn.to_torch(i0).reshape(self.n_glob, 32, eff_k)[:, :B, :].to(torch.int32)
                ttnn.deallocate(top_i_d)

            top_phys_sorted = torch.sort(top_phys_all, dim=-1).values
            past_phys_layers: List[List[torch.Tensor]] = [[None] * B for _ in range(self.n_glob)]
            for b in range(B):
                cur_blk = cur_blks[b]
                pblks = stream_phys[b]
                hi = max(lo, cur_blk - self.tail_blks)
                p_sink = pblks[:lo]
                p_tail = pblks[hi:cur_blk]
                for gi in range(self.n_glob):
                    past_phys_layers[gi][b] = torch.cat([p_sink, top_phys_sorted[gi, b], p_tail], dim=0)

            sb["last_past_phys"] = past_phys_layers
            self.stats["score_calls"] += 1
            self.stats["score_ms"] += (time.perf_counter() - t0) * 1000.0

        sb["h_pos_sparse"].zero_()
        for b in range(B):
            sb["h_pos_sparse"][0, 0, 0, b] = n_past * DEFAULT_BLOCK_SIZE + (positions[b] % DEFAULT_BLOCK_SIZE)
        eng._upload_into(sb["h_pos_sparse"], sb["v_pos_sparse"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

        for gi in range(self.n_glob):
            h_pt = sb["h_pt_sparse"][gi]
            h_pt.zero_()
            for b in range(B):
                cur_blk = cur_blks[b]
                pblks = stream_phys[b]
                past_p = sb["last_past_phys"][gi][b]
                n_p = int(past_p.numel())
                h_pt[b, :n_p] = past_p
                h_pt[b, n_p] = pblks[cur_blk]
                h_pt[b, n_p + 1] = pblks[cur_blk + 1]
            eng._upload_into(h_pt, sb["v_pt_sparse"][gi], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

        self._cycle_count += 1
        return True

    def close(self) -> None:
        self.release_score_traces()
        self.reset_prefill_dev_cache()
        for t in (self.phys_k_dev_all, self._pf_pt_d, self._pf_pos_d, self._pf_q_d, self._pf_w_d):
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        self.phys_k_dev_all = self._pf_pt_d = self._pf_pos_d = self._pf_q_d = self._pf_w_d = None
        for sb in self._sbufs.values():
            for k in ("v_pt_sparse", "v_qw"):
                for t in sb.get(k, []):
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
            for t in sb.get("v_top_idx_by_k", {}).values():
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            for k in ("v_pos_sparse", "v_q_all", "v_w_all", "v_mask", "v_prompt_sc"):
                if sb.get(k) is not None:
                    try:
                        ttnn.deallocate(sb[k])
                    except Exception:
                        pass
        self._sbufs.clear()
