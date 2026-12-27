# SPDX-License-Identifier: Apache-2.0
"""Optimized Multi-Card Prefill Engine (`1c / 2c / 4c`) for Muse-Glimmer-1.5-30B-NVFP4.

Round 2 optimizations over baseline `muse_engine.py` prefill:
  1. N-chunk single-decode reuse (`reuse_n = 1, 2, 4` -> 1 Bs2BfDense decode amortized over 2k/4k/8k tok).
  2. Configurable `LoFi` / `HiFi2` `ttnn.matmul` (`packer_l1_acc=True`, cached `ckc` & `SDPAProgramConfig`).
  3. Zero-encode `BFP8_raw` Prefill AllReduce (`ar_bfp8=True`): `o_proj` & `mlp.down` emit `bfloat8_b`
     directly -> `all_reduce(BFP8)` -> `typecast(bfloat16)`.
  4. `fast_heads=True` (11.2x faster than slice+reshape+permute!): `nlp_create_qkv_heads` +
     `nlp_concat_heads` + fused `multiply(o_2d, g_2d, input_tensor_b_activations=[SIGMOID])`
     (bit-exact `diff=0.00000` for `nkv_loc==1` on TP2/TP4!).
  5. `fast_embed=True`: multi-threaded NVFP4 lookup + `ROW_MAJOR` H2D -> device `to_layout(TILE)`
     (12.9x faster H2D than CPU-tilized `from_torch(TILE_LAYOUT)`!).
  6. `bf8_ffn=True`: `hf -> bfloat8_b` -> `mm_gu(dtype=bfloat8_b)` -> fused
     `slice + multiply(gate, up, input_tensor_a_activations=[SILU])` in `bfloat8_b` -> `mm_dn`.
  7. `fast_sdpa=True`: `LoFi + exp_approx_mode=True` SDPA (`pc256` causal/chunked, `pc128` SWA),
     native `bfloat8_b` rolling `swa_prev` + `mask8` (zero BF8<->BF16 roundtrip!), and flexible
     device-tensor `chunk_start_idx_tensor` for `chunked_sdpa` (0 JIT recompiles at 32k/64k/128k!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_cfg as C
from muse_ccl import MuseCCL, close_muse_mesh, open_muse_mesh
from muse_norms import MuseNorms
from muse_kv_pool import MuseKVPool
from muse_attn import MuseRopeCache, qk_rmsnorm, apply_output_gate, prefill_fill_cache
from muse_engine import EmbedTableNVFP4, _E2M1_BYTE_LUT, _E4M3_LUT
try:
    from muse_embed_fast import FastEmbedNVFP4
except Exception:
    FastEmbedNVFP4 = None
from kernels.bsfp4_dense import Bs2BfDense, BsDenseW, BsLmhTopK


def open_tp2_mesh_1cable(trace_mb: int = 192, num_cq: int = 1):
    """Open 1x2 mesh on 1-cable pair (Cards 1+2, 2 eth channels/hop)."""
    mgd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ccl", "mgd_1x2_1cable.textproto")
    return open_muse_mesh(2, trace_mb=trace_mb, num_cq=num_cq, mgd_path=mgd, use_ring=False)


def _fast_embed_lookup(emb: EmbedTableNVFP4, ids: Sequence[int], n_threads: int = 8) -> torch.Tensor:
    """Exact NVFP4 embedding lookup returning contiguous bfloat16 [T, H] with minimal CPU temp allocs."""
    idx = np.asarray(ids, dtype=np.int64)
    T = len(idx)
    out = torch.empty((T, C.H), dtype=torch.bfloat16)
    g = np.float32(emb.g)
    w_tbl = emb.w
    s_tbl = emb.s
    if T < 512 or n_threads <= 1:
        vals = _E2M1_BYTE_LUT[w_tbl[idx]].reshape(T, C.H // 16, 16)
        sc = _E4M3_LUT[s_tbl[idx]][..., None] * g
        vals *= sc
        out.copy_(torch.from_numpy(vals.reshape(T, C.H)))
        return out

    # Parallel slice dequant into preallocated bfloat16 buffer (zero huge 8k fp32 temp!)
    chunk = max(128, (T + n_threads - 1) // n_threads)
    ranges = [(i, min(T, i + chunk)) for i in range(0, T, chunk)]

    def worker(ab: Tuple[int, int]):
        a, b = ab
        sub = idx[a:b]
        n = b - a
        vals = _E2M1_BYTE_LUT[w_tbl[sub]].reshape(n, C.H // 16, 16)
        sc = _E4M3_LUT[s_tbl[sub]][..., None] * g
        vals *= sc
        out[a:b].copy_(torch.from_numpy(vals.reshape(n, C.H)))

    with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        list(ex.map(worker, ranges))
    return out


class MusePrefillOpt:
    """Standalone optimized 1/2/4-card prefill engine reusing `/mnt/nvme/muse15-cache/tp{nd}/`."""

    def __init__(
        self,
        nd: int = 2,
        kv_mode: str = "bf8",
        cache_dir: str = C.CACHE_DIR,
        device=None,
        trace_mb: int = 192,
        headroom_gb: float = 3.5,
        alloc_kv: bool = True,
        num_tree_pages: Optional[int] = None,
        fast_ar: bool = False,
        mgd_path: Optional[str] = None,
    ):
        t0 = time.time()
        self.nd = int(nd)
        self.tpc = C.get_tp_config(self.nd)
        self.kv_mode = kv_mode
        self.cache_dir = cache_dir
        self._owns_device = device is None
        if device is None:
            if mgd_path is not None:
                self.device = open_muse_mesh(self.nd, trace_mb=trace_mb, mgd_path=mgd_path)
            elif self.nd == 2:
                self.device = open_tp2_mesh_1cable(trace_mb=trace_mb)
            else:
                self.device = open_muse_mesh(self.nd, trace_mb=trace_mb)
        else:
            self.device = device
        self.is_mesh = hasattr(self.device, "get_num_devices") and self.device.get_num_devices() > 1
        self._rep_mapper = ttnn.ReplicateTensorToMesh(self.device) if self.is_mesh else None
        self._shard_mapper = ttnn.ShardTensorToMesh(self.device, dim=0) if self.is_mesh else None

        self.ccl = MuseCCL(self.device, self.nd, fast_ar=fast_ar)
        self.norms = MuseNorms(self.device)
        self.bs2bf = Bs2BfDense(self.device)
        self.bs_lmh = BsLmhTopK(self.device)
        self.rope = MuseRopeCache(self.device, max_len=139264, head_dim=C.HD, theta=C.ROPE_THETA)
        self.embed = EmbedTableNVFP4(os.path.join(cache_dir, "common", "embed_nvfp4.npz"))
        self.fast_embed_tbl = None
        if FastEmbedNVFP4 is not None:
            try:
                self.fast_embed_tbl = FastEmbedNVFP4(os.path.join(cache_dir, "common", "embed_nvfp4.npz"))
            except Exception as e:
                print(f"[MusePrefillOpt] FastEmbedNVFP4 fallback ({e})", flush=True)
        self._emb_norm_bufs: Dict[int, torch.Tensor] = {}
        self._load_norms(os.path.join(cache_dir, "common", "norms.npz"))
        self._load_target_weights(os.path.join(cache_dir, f"tp{self.nd}"))
        self._pf_scratch: Dict[str, object] = {}
        self._swa_masks: Dict[Tuple[int, int, str], object] = {}
        self._ckc_cache: Dict[Tuple[str, bool], object] = {}
        self._sdpa_pc_cache: Dict[Tuple[int, int, bool], object] = {}

        self.kv_pool: Optional[MuseKVPool] = None
        if alloc_kv:
            self.kv_pool = MuseKVPool(
                self.device, tp=self.nd, kv_dtype=kv_mode, max_streams=1,
                headroom_gb=headroom_gb, include_drafter=False, num_tree_pages=num_tree_pages,
            )
        print(
            f"[MusePrefillOpt] nd={self.nd} kv={kv_mode} loaded in {time.time()-t0:.1f}s "
            f"(qkvg={self.meta['projections']['qkvg']['N']}, gu={self.meta['projections']['gu']['N']})",
            flush=True,
        )

    def close(self):
        self._pf_scratch.clear()
        self._swa_masks.clear()
        if self._owns_device and self.device is not None:
            close_muse_mesh(self.device, self.nd)
            self.device = None

    def _load_norms(self, npz_path: str):
        nz = np.load(npz_path)
        self.norm_w = []
        for l in range(C.NL):
            self.norm_w.append({
                "in": self.norms.prep_weight(nz[f"l{l:02d}.input_layernorm"], mesh_mapper=self._rep_mapper),
                "post_attn": self.norms.prep_weight(nz[f"l{l:02d}.post_attention_layernorm"], mesh_mapper=self._rep_mapper),
                "pre_ffn": self.norms.prep_weight(nz[f"l{l:02d}.pre_feedforward_layernorm"], mesh_mapper=self._rep_mapper),
                "post_ffn": self.norms.prep_weight(nz[f"l{l:02d}.post_feedforward_layernorm"], mesh_mapper=self._rep_mapper),
            })
        self.final_norm_w = self.norms.prep_weight(nz["final_norm"], mesh_mapper=self._rep_mapper)

    def _load_bs_w(self, tp_dir: str, stem: str, proj: str) -> BsDenseW:
        pm = self.meta["projections"][proj]
        if self.nd == 1:
            rdir = os.path.join(tp_dir, "r0")
            c_t = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(rdir, f"{stem}.codes.npy"))).view(np.int32)),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            s_t = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(rdir, f"{stem}.scales.npy"))).view(np.int32)),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            c_cat = np.ascontiguousarray(np.concatenate(
                [np.load(os.path.join(tp_dir, f"r{r}", f"{stem}.codes.npy")) for r in range(self.nd)], axis=0
            )).view(np.int32)
            s_cat = np.ascontiguousarray(np.concatenate(
                [np.load(os.path.join(tp_dir, f"r{r}", f"{stem}.scales.npy")) for r in range(self.nd)], axis=0
            )).view(np.int32)
            c_t = ttnn.from_torch(
                torch.from_numpy(c_cat), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard_mapper,
            )
            s_t = ttnn.from_torch(
                torch.from_numpy(s_cat), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._shard_mapper,
            )
        return BsDenseW(c_t, s_t, K=pm["K"], N=pm["N"], spg=pm["spg"], goff=pm["goff"], bt=pm["BT"])

    def _load_target_weights(self, tp_dir: str):
        with open(os.path.join(tp_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.layers_w = []
        for l in range(C.NL):
            self.layers_w.append({
                "qkvg": self._load_bs_w(tp_dir, f"l{l:02d}.qkvg", "qkvg"),
                "o": self._load_bs_w(tp_dir, f"l{l:02d}.o", "o"),
                "gu": self._load_bs_w(tp_dir, f"l{l:02d}.gu", "gu"),
                "dn": self._load_bs_w(tp_dir, f"l{l:02d}.dn", "dn"),
            })
        self.lm_head_w = self._load_bs_w(tp_dir, "lm_head", "lm_head")

    def _get_scratch(self, proj: str, w: BsDenseW):
        buf = self._pf_scratch.get(proj)
        if buf is None:
            buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, w.K, w.N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT,
                self.device, ttnn.DRAM_MEMORY_CONFIG,
            )
            self._pf_scratch[proj] = buf
        return buf

    def _get_ckc(self, fid_name: str, fp32_acc: bool):
        key = (fid_name, bool(fp32_acc))
        ckc = self._ckc_cache.get(key)
        if ckc is None:
            ckc = ttnn.init_device_compute_kernel_config(
                self.device.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, fid_name),
                math_approx_mode=False,
                fp32_dest_acc_en=bool(fp32_acc),
                packer_l1_acc=True,
            )
            self._ckc_cache[key] = ckc
        return ckc

    def _get_sdpa_pc(self, q_chunk: int, k_chunk: int, exp_approx: bool = False):
        key = (int(q_chunk), int(k_chunk), bool(exp_approx))
        pc = self._sdpa_pc_cache.get(key)
        if pc is None:
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                q_chunk_size=int(q_chunk), k_chunk_size=int(k_chunk), exp_approx_mode=bool(exp_approx),
            )
            self._sdpa_pc_cache[key] = pc
        return pc

    def _get_swa_mask(self, q_len: int, prev_len: int, use_bf8: bool = False):
        dt_key = "bf8" if use_bf8 else "bf16"
        key = (q_len, prev_len, dt_key)
        m = self._swa_masks.get(key)
        if m is None:
            k_len = prev_len + q_len
            qi = torch.arange(prev_len, k_len).view(q_len, 1)
            kj = torch.arange(0, k_len).view(1, k_len)
            ok = (kj <= qi) & ((qi - kj) < C.SWA_WINDOW)
            mt = torch.where(ok, 0.0, -1.0e4).reshape(1, 1, q_len, k_len).to(torch.bfloat16)
            tt_dt = ttnn.bfloat8_b if use_bf8 else ttnn.bfloat16
            m = ttnn.from_torch(
                mt, dtype=tt_dt, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )
            self._swa_masks[key] = m
        return m

    def _embed_to_device(
        self,
        ids: Sequence[int],
        pad_to: int,
        apply_rms: bool = True,
        fast_embed: bool = True,
        sp_shard: bool = False,
    ):
        if fast_embed and self.fast_embed_tbl is not None and apply_rms:
            buf = self._emb_norm_bufs.get(pad_to)
            if buf is None:
                buf = torch.zeros((pad_to, C.H), dtype=torch.bfloat16)
                self._emb_norm_bufs[pad_to] = buf
            T = len(ids)
            if pad_to > T:
                buf[T:].zero_()
            self.fast_embed_tbl.lookup_into(ids, out_raw=None, out_norm=buf[:T], eps=C.RMS_NORM_EPS)
            if sp_shard and self.nd > 1:
                c_sp = pad_to // self.nd
                x_rm = ttnn.from_torch(
                    buf.reshape(self.nd, 1, c_sp, C.H),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._shard_mapper,
                )
            else:
                x_rm = ttnn.from_torch(
                    buf.reshape(1, 1, pad_to, C.H),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._rep_mapper,
                )
            return ttnn.to_layout(x_rm, ttnn.TILE_LAYOUT)
        if fast_embed:
            raw_bf16 = _fast_embed_lookup(self.embed, ids, n_threads=8)
            T = raw_bf16.shape[0]
            if pad_to > T:
                z = torch.zeros(pad_to - T, C.H, dtype=torch.bfloat16)
                raw_bf16 = torch.cat([raw_bf16, z], dim=0)
            if sp_shard and self.nd > 1:
                c_sp = pad_to // self.nd
                x_rm = ttnn.from_torch(
                    raw_bf16.reshape(self.nd, 1, c_sp, C.H),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._shard_mapper,
                )
            else:
                x_rm = ttnn.from_torch(
                    raw_bf16.reshape(1, 1, pad_to, C.H),
                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._rep_mapper,
                )
            x = ttnn.to_layout(x_rm, ttnn.TILE_LAYOUT)
        else:
            raw = self.embed.lookup(ids)
            T = raw.shape[0]
            if pad_to > T:
                raw = torch.cat([raw, torch.zeros(pad_to - T, C.H, dtype=torch.float32)], dim=0)
            if sp_shard and self.nd > 1:
                c_sp = pad_to // self.nd
                x = ttnn.from_torch(
                    raw.reshape(self.nd, 1, c_sp, C.H).to(torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._shard_mapper,
                )
            else:
                x = ttnn.from_torch(
                    raw.reshape(1, 1, pad_to, C.H).to(torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=self._rep_mapper,
                )
        if apply_rms:
            x = self.norms.rms_norm(x, w=None, eps=C.RMS_NORM_EPS)
        return x

    @staticmethod
    def _mm_fast(x, wb, dtype, ckc):
        """Avoid tt-metal 0.20.0's 2.4x slower default matmul tiling cliff at M>=4096 & N>=6656."""
        m = int(x.shape[2])
        n = int(wb.shape[3])
        if m >= 4096 and n >= 6656:
            h = m // 2
            k = int(x.shape[3])
            y0 = ttnn.matmul(ttnn.slice(x, [0, 0, 0, 0], [1, 1, h, k]), wb, dtype=dtype, compute_kernel_config=ckc)
            y1 = ttnn.matmul(ttnn.slice(x, [0, 0, h, 0], [1, 1, m, k]), wb, dtype=dtype, compute_kernel_config=ckc)
            return ttnn.concat([y0, y1], dim=2)
        return ttnn.matmul(x, wb, dtype=dtype, compute_kernel_config=ckc)

    def _ar_or_rs_proj(
        self, x, wb, mm_ckc, ar_bfp8: bool, use_sp: bool, direct_bf8_norm: bool = False,
        tmap=None, key_mm="mm_o", nl=None, topo=None,
    ):
        def tick():
            if tmap is not None:
                ttnn.synchronize_device(self.device)
                return time.perf_counter()
            return 0.0
        t = tick()
        out_dt = ttnn.bfloat8_b if (ar_bfp8 and self.nd > 1) else ttnn.bfloat16
        y = self._mm_fast(x, wb, out_dt, mm_ckc)
        if tmap is not None:
            t1 = tick(); tmap[key_mm] += t1 - t; t = t1
        if self.nd > 1:
            if use_sp:
                y = ttnn.reduce_scatter(y, dim=2, num_links=nl, topology=topo)
            else:
                y = ttnn.all_reduce(y, num_links=nl, topology=topo)
            if tmap is not None:
                t1 = tick(); tmap["all_reduce"] += t1 - t; t = t1
            if ar_bfp8 and not direct_bf8_norm:
                y = ttnn.typecast(y, ttnn.bfloat16)
                if tmap is not None:
                    t1 = tick(); tmap["cast_8to16"] += t1 - t
        return y

    def prefill(
        self,
        ids: Sequence[int],
        page_table_host: Optional[torch.Tensor] = None,
        start_pos: int = 0,
        chunk_size: int = 2048,
        reuse_n: int = 2,
        mm_fidelity: str = "LoFi",
        fp32_acc: bool = False,
        ar_bfp8: bool = True,
        use_kv: bool = True,
        profile: bool = False,
        record_layers: Sequence[int] = (),
        mm_qkvg_bf8: bool = False,
        fast_heads: bool = True,
        fast_embed: bool = True,
        bf8_ffn: bool = True,
        fast_sdpa: bool = True,
        bf8_swa_sdpa: bool = False,
        bf8_swa_kv_only: bool = False,
        bf8_swa_mask: bool = False,
        fused_swiglu: bool = True,
        sp_prefill: bool = False,
        sp_ag_bf8: bool = True,
        direct_bf8_norm: bool = True,
    ) -> Dict[str, object]:
        """Run optimized 52-layer prefill over `ids` (length T)."""
        T = len(ids)
        mm_ckc = self._get_ckc(mm_fidelity, fp32_acc)
        sdpa_ckc_hi = self._get_ckc("HiFi2", True)
        sdpa_ckc_lo = self._get_ckc("LoFi", False)
        sdpa_ckc = sdpa_ckc_lo if fast_sdpa else sdpa_ckc_hi
        q_loc, kv_loc = self.tpc.q_loc, self.tpc.kv_loc
        nh_loc, nkv_loc, i_loc = self.tpc.nh_loc, self.tpc.nkv_loc, self.tpc.i_loc
        nl = self.ccl.num_links
        topo = self.ccl.topology
        swa_is_bf8 = (self.kv_pool is not None and self.kv_pool.swa_dtype_str == "bf8")
        use_nlp_heads = bool(fast_heads)
        use_sp_base = bool(sp_prefill and self.nd > 1)

        pt_full_d = None
        if use_kv and self.kv_pool is not None and page_table_host is not None:
            pt_full_d = ttnn.from_torch(
                page_table_host.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )

        swa_prev: Dict[int, Tuple[object, object]] = {}
        tmap = {
            "bs2bf": 0.0, "mm_qkvg": 0.0, "mm_o": 0.0, "mm_gu": 0.0, "mm_dn": 0.0,
            "heads_gate": 0.0, "attn_global": 0.0, "attn_swa": 0.0,
            "norms": 0.0, "swiglu": 0.0, "all_reduce": 0.0, "all_gather": 0.0,
            "cast_8to16": 0.0, "cast_ffn": 0.0, "embed": 0.0,
        } if profile else None

        def tick():
            if tmap is not None:
                ttnn.synchronize_device(self.device)
                return time.perf_counter()
            return 0.0

        rec: Dict[int, object] = {}

        def attn_one(h, l: int, c_pad: int, c_pos: int, pt_shift_d, pos_d, wb_qkvg, wb_o, use_sp: bool, use_d_bf8: bool):
            t = tick()
            qkvg = ttnn.matmul(
                h, wb_qkvg,
                dtype=(ttnn.bfloat8_b if mm_qkvg_bf8 else ttnn.bfloat16),
                compute_kernel_config=mm_ckc,
            )
            if tmap is not None:
                t1 = tick(); tmap["mm_qkvg"] += t1 - t; t = t1

            if use_nlp_heads and c_pad >= 32:
                if nkv_loc == 1:
                    qkv_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, c_pad, q_loc + 2 * kv_loc])
                    g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, c_pad, 2 * q_loc + 2 * kv_loc])
                    q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                        qkv_2d, num_heads=nh_loc, num_kv_heads=nkv_loc, transpose_k_heads=False,
                    )
                else:
                    # Contiguous [Q, K, V, G] layout with nkv_loc > 1 (e.g. TP1: NH=32, NKV=2):
                    # split Q (4096) via nlp_create_qkv_heads(q_2d, kv_dummy) -> NO, use tiny K/V permute (256 wide!)
                    # and fast nlp_create_qkv_heads on [Q_half, K_i, V_i] OR separate reshape on K/V only!
                    q_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, c_pad, q_loc])
                    k_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, c_pad, q_loc + kv_loc])
                    v_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + kv_loc], [1, 1, c_pad, q_loc + 2 * kv_loc])
                    g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, c_pad, 2 * q_loc + 2 * kv_loc])
                    # nlp_create_qkv_heads expects [B,1,S,nh*hd] for input and [B,1,S,nkv*hd*2] (interleaved? checked in parity!)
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
            if tmap is not None:
                t1 = tick(); tmap["heads_gate"] += t1 - t; t = t1

            qn, kn = qk_rmsnorm(q, k, q_scale=C.QK_SCALE_FACTOR, eps=C.RMS_NORM_EPS, fold_scale_into_q=True)
            is_swa = C.is_swa_layer(l)
            if is_swa:
                qn, kn = self.rope.apply_prefill(qn, kn, start_pos=c_pos, seq_len=c_pad)

            if not is_swa:
                qc = min(256 if (fast_sdpa and c_pad >= 256) else (128 if c_pad <= 2048 else 256), c_pad)
                pc_g = self._get_sdpa_pc(qc, qc, exp_approx=fast_sdpa)
                if use_kv and pt_full_d is not None:
                    kc, vc = self.kv_pool.get_kv(l)
                    prefill_fill_cache(kc, vc, kn, v, pt_shift_d, batch_idx=0)
                    if c_pos == 0:
                        out = ttnn.transformer.scaled_dot_product_attention(
                            qn, kn, v, is_causal=True, program_config=pc_g, compute_kernel_config=sdpa_ckc,
                        )
                    else:
                        if fast_sdpa and pos_d is not None:
                            out = ttnn.transformer.chunked_scaled_dot_product_attention(
                                qn, kc, vc, pt_full_d, chunk_start_idx_tensor=pos_d,
                                program_config=pc_g, compute_kernel_config=sdpa_ckc,
                            )
                        else:
                            out = ttnn.transformer.chunked_scaled_dot_product_attention(
                                qn, kc, vc, pt_full_d, c_pos,
                                program_config=pc_g, compute_kernel_config=sdpa_ckc,
                            )
                else:
                    out = ttnn.transformer.scaled_dot_product_attention(
                        qn, kn, v, is_causal=True, program_config=pc_g, compute_kernel_config=sdpa_ckc,
                    )
                if tmap is not None:
                    t1 = tick(); tmap["attn_global"] += t1 - t; t = t1
            else:
                prev = swa_prev.get(l)
                use_bf8_qkv = bool(bf8_swa_sdpa and swa_is_bf8)
                use_bf8_kv = bool((bf8_swa_sdpa or bf8_swa_kv_only) and swa_is_bf8)
                use_bf8_mask = bool((bf8_swa_sdpa or bf8_swa_mask) and swa_is_bf8)
                if use_bf8_kv:
                    kn_s = ttnn.typecast(kn, ttnn.bfloat8_b) if kn.dtype != ttnn.bfloat8_b else kn
                    v_s = ttnn.typecast(v, ttnn.bfloat8_b) if v.dtype != ttnn.bfloat8_b else v
                else:
                    if swa_is_bf8:
                        kn_s = ttnn.typecast(ttnn.typecast(kn, ttnn.bfloat8_b), ttnn.bfloat16)
                        v_s = ttnn.typecast(ttnn.typecast(v, ttnn.bfloat8_b), ttnn.bfloat16)
                    else:
                        kn_s, v_s = kn, v
                qn_s = ttnn.typecast(qn, ttnn.bfloat8_b) if use_bf8_qkv else qn
                if prev is None:
                    qc0 = min(256 if (fast_sdpa and c_pad >= 256) else (128 if c_pad <= 2048 else 256), c_pad)
                    pc_s0 = self._get_sdpa_pc(qc0, qc0, exp_approx=fast_sdpa)
                    out = ttnn.transformer.scaled_dot_product_attention(
                        qn_s, kn_s, v_s, is_causal=True, sliding_window_size=C.SWA_WINDOW,
                        program_config=pc_s0, compute_kernel_config=sdpa_ckc,
                    )
                    k_cat, v_cat = kn_s, v_s
                else:
                    kp, vp = prev
                    prev_len = int(kp.shape[2])
                    k_cat = ttnn.concat([kp, kn_s], dim=2)
                    v_cat = ttnn.concat([vp, v_s], dim=2)
                    pc_s = self._get_sdpa_pc(min(128, c_pad), min(128, c_pad), exp_approx=fast_sdpa)
                    mask = self._get_swa_mask(c_pad, prev_len, use_bf8=use_bf8_mask)
                    out = ttnn.transformer.scaled_dot_product_attention(
                        qn_s, k_cat, v_cat, attn_mask=mask, is_causal=False,
                        program_config=pc_s, compute_kernel_config=sdpa_ckc,
                    )
                if use_kv:
                    tot = int(k_cat.shape[2])
                    if tot > C.SWA_WINDOW:
                        s0 = tot - C.SWA_WINDOW
                        swa_prev[l] = (
                            ttnn.slice(k_cat, [0, 0, s0, 0], [1, nkv_loc, tot, C.HD]),
                            ttnn.slice(v_cat, [0, 0, s0, 0], [1, nkv_loc, tot, C.HD]),
                        )
                    else:
                        swa_prev[l] = (k_cat, v_cat)
                if tmap is not None:
                    t1 = tick(); tmap["attn_swa"] += t1 - t; t = t1

            if use_nlp_heads and c_pad >= 32:
                out_2d = ttnn.experimental.nlp_concat_heads(out)
                attn_2d = ttnn.multiply(
                    out_2d, g_2d,
                    input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID],
                    dtype=(ttnn.bfloat8_b if (bf8_ffn or ar_bfp8) else ttnn.bfloat16),
                )
            else:
                out = apply_output_gate(out, g)
                attn_2d = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (1, 1, c_pad, q_loc))
            if tmap is not None:
                t1 = tick(); tmap["heads_gate"] += t1 - t
            return self._ar_or_rs_proj(
                attn_2d, wb_o, mm_ckc, ar_bfp8, use_sp,
                direct_bf8_norm=use_d_bf8, tmap=tmap, key_mm="mm_o", nl=nl, topo=topo,
            )

        def run_group(group_items: List[Tuple[Sequence[int], int, int]], need_final: bool = True):
            K = len(group_items)
            use_sp = use_sp_base and all((cp % (self.nd * 32) == 0) for _, _, cp in group_items)
            use_d_bf8 = bool(direct_bf8_norm and all((cp // (self.nd if use_sp else 1) >= 64) for _, _, cp in group_items))
            norm_out_dt = ttnn.bfloat8_b if (
                use_d_bf8 and ((use_sp and sp_ag_bf8) or (not use_sp and bf8_ffn))
            ) else ttnn.bfloat16
            pt_shifts = []
            pos_ds = []
            resids = []
            hs = []
            t = tick()
            for c_ids, c_pos, c_pad in group_items:
                if use_kv and pt_full_d is not None:
                    pts = page_table_host[:, c_pos // 64 : c_pos // 64 + c_pad // 64].contiguous().to(torch.int32)
                    pt_shifts.append(ttnn.from_torch(
                        pts, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
                    ))
                    if fast_sdpa and c_pos > 0:
                        pos_ds.append(ttnn.from_torch(
                            torch.tensor([c_pos], dtype=torch.int32),
                            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
                        ))
                    else:
                        pos_ds.append(None)
                else:
                    pt_shifts.append(None)
                    pos_ds.append(None)
                r_i = self._embed_to_device(c_ids, c_pad, apply_rms=True, fast_embed=fast_embed, sp_shard=use_sp)
                resids.append(r_i)
                hs.append(self.norms.rms_norm(r_i, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS, out_dtype=norm_out_dt))
            if tmap is not None:
                t1 = tick(); tmap["embed"] += t1 - t

            def sp_ag(x_sp, cast_bf8: bool):
                t0_ = tick()
                if cast_bf8 and x_sp.dtype != ttnn.bfloat8_b:
                    x_sp = ttnn.typecast(x_sp, ttnn.bfloat8_b)
                    if tmap is not None:
                        t1_ = tick(); tmap["cast_ffn"] += t1_ - t0_; t0_ = t1_
                x_full = ttnn.all_gather(x_sp, dim=2, num_links=nl, topology=topo)
                if tmap is not None:
                    t1_ = tick(); tmap["all_gather"] += t1_ - t0_
                return x_full

            for l in range(C.NL):
                lw = self.layers_w[l]
                nw = self.norm_w[l]
                t = tick()
                wb_qkvg = self._get_scratch("qkvg", lw["qkvg"]); self.bs2bf(lw["qkvg"], out=wb_qkvg)
                wb_o = self._get_scratch("o", lw["o"]); self.bs2bf(lw["o"], out=wb_o)
                if tmap is not None:
                    t1 = tick(); tmap["bs2bf"] += t1 - t
                os_ = []
                for k in range(K):
                    hk = sp_ag(hs[k], cast_bf8=sp_ag_bf8) if use_sp else hs[k]
                    os_.append(attn_one(hk, l, group_items[k][2], group_items[k][1], pt_shifts[k], pos_ds[k], wb_qkvg, wb_o, use_sp, use_d_bf8))
                t = tick()
                fs, hfs = [], []
                for k in range(K):
                    fk, hfk = self.norms.post_norm_resid_pre_norm(
                        os_[k], nw["post_attn"], resids[k], nw["pre_ffn"],
                        post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                        out_norm_dtype=norm_out_dt,
                    )
                    fs.append(fk); hfs.append(hfk)
                if tmap is not None:
                    t1 = tick(); tmap["norms"] += t1 - t; t = t1

                wb_gu = self._get_scratch("gu", lw["gu"]); self.bs2bf(lw["gu"], out=wb_gu)
                if tmap is not None:
                    t1 = tick(); tmap["bs2bf"] += t1 - t; t = t1
                acts = []
                acts_split = []
                for k in range(K):
                    c_pad = group_items[k][2]
                    if use_sp:
                        hf_in = sp_ag(hfs[k], cast_bf8=(bf8_ffn or sp_ag_bf8))
                        t = tick()
                    else:
                        hf_in = hfs[k]
                        if bf8_ffn and hf_in.dtype != ttnn.bfloat8_b:
                            hf_in = ttnn.typecast(hf_in, ttnn.bfloat8_b)
                            if tmap is not None:
                                t1 = tick(); tmap["cast_ffn"] += t1 - t; t = t1
                    gu_dt = ttnn.bfloat8_b if bf8_ffn else ttnn.bfloat16
                    if c_pad >= 4096 and int(wb_gu.shape[3]) >= 6656:
                        half = c_pad // 2
                        hk_dim = int(hf_in.shape[3])
                        hf0 = ttnn.slice(hf_in, [0, 0, 0, 0], [1, 1, half, hk_dim])
                        hf1 = ttnn.slice(hf_in, [0, 0, half, 0], [1, 1, c_pad, hk_dim])
                        gu0 = ttnn.matmul(hf0, wb_gu, dtype=gu_dt, compute_kernel_config=mm_ckc)
                        gu1 = ttnn.matmul(hf1, wb_gu, dtype=gu_dt, compute_kernel_config=mm_ckc)
                        if tmap is not None:
                            t1 = tick(); tmap["mm_gu"] += t1 - t; t = t1
                        g0 = ttnn.slice(gu0, [0, 0, 0, 0], [1, 1, half, i_loc])
                        u0 = ttnn.slice(gu0, [0, 0, 0, i_loc], [1, 1, half, 2 * i_loc])
                        g1 = ttnn.slice(gu1, [0, 0, 0, 0], [1, 1, half, i_loc])
                        u1 = ttnn.slice(gu1, [0, 0, 0, i_loc], [1, 1, half, 2 * i_loc])
                        if fused_swiglu:
                            a0 = ttnn.multiply(g0, u0, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
                            a1 = ttnn.multiply(g1, u1, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
                        else:
                            a0 = ttnn.multiply(ttnn.silu(g0), u0)
                            a1 = ttnn.multiply(ttnn.silu(g1), u1)
                        acts_split.append((a0, a1))
                        acts.append(None)
                        if tmap is not None:
                            t1 = tick(); tmap["swiglu"] += t1 - t; t = t1
                    else:
                        gu = ttnn.matmul(hf_in, wb_gu, dtype=gu_dt, compute_kernel_config=mm_ckc)
                        if tmap is not None:
                            t1 = tick(); tmap["mm_gu"] += t1 - t; t = t1
                        gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, c_pad, i_loc])
                        up = ttnn.slice(gu, [0, 0, 0, i_loc], [1, 1, c_pad, 2 * i_loc])
                        if fused_swiglu:
                            acts.append(ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU]))
                        else:
                            acts.append(ttnn.multiply(ttnn.silu(gate), up))
                        acts_split.append(None)
                        if tmap is not None:
                            t1 = tick(); tmap["swiglu"] += t1 - t; t = t1

                wb_dn = self._get_scratch("dn", lw["dn"]); self.bs2bf(lw["dn"], out=wb_dn)
                if tmap is not None:
                    t1 = tick(); tmap["bs2bf"] += t1 - t
                dns = []
                for k in range(K):
                    if acts_split[k] is not None:
                        # Zero-concat FFN: run mm_dn directly on (a0, a1) halves -> single concat -> RS/AR!
                        t = tick()
                        a0, a1 = acts_split[k]
                        out_dt = ttnn.bfloat8_b if (ar_bfp8 and self.nd > 1) else ttnn.bfloat16
                        d0 = ttnn.matmul(a0, wb_dn, dtype=out_dt, compute_kernel_config=mm_ckc)
                        d1 = ttnn.matmul(a1, wb_dn, dtype=out_dt, compute_kernel_config=mm_ckc)
                        y = ttnn.concat([d0, d1], dim=2)
                        if tmap is not None:
                            t1 = tick(); tmap["mm_dn"] += t1 - t; t = t1
                        if self.nd > 1:
                            y = ttnn.reduce_scatter(y, dim=2, num_links=nl, topology=topo) if use_sp else ttnn.all_reduce(y, num_links=nl, topology=topo)
                            if tmap is not None:
                                t1 = tick(); tmap["all_reduce"] += t1 - t; t = t1
                            if ar_bfp8 and not use_d_bf8:
                                y = ttnn.typecast(y, ttnn.bfloat16)
                                if tmap is not None:
                                    t1 = tick(); tmap["cast_8to16"] += t1 - t
                        dns.append(y)
                    else:
                        dns.append(self._ar_or_rs_proj(
                            acts[k], wb_dn, mm_ckc, ar_bfp8, use_sp,
                            direct_bf8_norm=use_d_bf8, tmap=tmap, key_mm="mm_dn", nl=nl, topo=topo,
                        ))
                t = tick()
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
                if tmap is not None:
                    t1 = tick(); tmap["norms"] += t1 - t
                resids = new_r
                if l < C.NL - 1:
                    hs = new_h
                if l in record_layers:
                    rec[l] = ttnn.all_gather(resids[-1], dim=2, num_links=nl, topology=topo) if use_sp else resids[-1]
            if not need_final:
                return None
            fn = self.norms.rms_norm(resids[-1], self.final_norm_w, eps=C.RMS_NORM_EPS)
            return ttnn.all_gather(fn, dim=2, num_links=nl, topology=topo) if use_sp else fn

        t_start = time.perf_counter()
        off = 0
        last_fn = None
        last_len = 0
        last_pad = 0
        while off < T:
            rem = T - off
            if rem >= reuse_n * chunk_size:
                step = reuse_n * chunk_size
                grp = [(ids[off + k * chunk_size : off + (k + 1) * chunk_size], start_pos + off + k * chunk_size, chunk_size)
                       for k in range(reuse_n)]
                last_fn = run_group(grp, need_final=(off + step >= T))
                last_len = chunk_size
                last_pad = chunk_size
                off += step
            elif reuse_n >= 2 and rem >= 2 * chunk_size:
                step = 2 * chunk_size
                grp = [(ids[off + k * chunk_size : off + (k + 1) * chunk_size], start_pos + off + k * chunk_size, chunk_size)
                       for k in range(2)]
                last_fn = run_group(grp, need_final=(off + step >= T))
                last_len = chunk_size
                last_pad = chunk_size
                off += step
            else:
                c_len = min(chunk_size, rem)
                c_pad = max(64, (c_len + 63) // 64 * 64)
                last_fn = run_group([(ids[off : off + c_len], start_pos + off, c_pad)], need_final=(off + c_len >= T))
                last_len = c_len
                last_pad = c_pad
                off += c_len
        ttnn.synchronize_device(self.device)
        pf_s = time.perf_counter() - t_start

        return dict(
            final_norm_out=last_fn,
            last_len=last_len,
            last_pad=last_pad,
            layers=rec,
            prefill_s=pf_s,
            prefill_tok_s=T / max(pf_s, 1e-6),
            profile_ms=({k: v * 1e3 for k, v in tmap.items()} if tmap is not None else None),
        )

    def lm_head_topk_multi(self, final_norm_out, m_valid: int, topk: int = 16, hifi2: bool = True):
        """Multi-rank exact LM Head Top-K (correctly shifts rank r vocab IDs by r * v_loc!)."""
        m_call = max(16, int(m_valid))
        v_loc = self.tpc.v_loc
        vals, ids = self.bs_lmh(
            final_norm_out, self.lm_head_w, m_valid=m_call, topk=topk,
            valid_end=min(C.V, v_loc), v_base=0, hifi2=hifi2,
        )
        if self.nd == 1:
            v = ttnn.to_torch(vals).float().reshape(-1, topk)[:m_valid]
            i = ttnn.to_torch(ids).to(torch.int64).reshape(-1, topk)[:m_valid]
            return v, i
        v_shards = [ttnn.to_torch(t).float().reshape(-1, topk) for t in ttnn.get_device_tensors(vals)]
        i_shards = [ttnn.to_torch(t).to(torch.int64).reshape(-1, topk) + r * v_loc for r, t in enumerate(ttnn.get_device_tensors(ids))]
        v_cat = torch.cat(v_shards, dim=-1)
        i_cat = torch.cat(i_shards, dim=-1)
        if topk == 1:
            sel = torch.argmax(v_cat, dim=-1, keepdim=True)
            return torch.gather(v_cat, -1, sel)[:m_valid], torch.gather(i_cat, -1, sel)[:m_valid]
        topv, sel = torch.topk(v_cat, topk, dim=-1)
        return topv[:m_valid], torch.gather(i_cat, -1, sel)[:m_valid]
