"""Unified Muse-Glimmer-1.5-30B-NVFP4 engine for TP=1, 2, 4 on Tenstorrent Blackhole.

Integrates:
  - ONLY NVFP4 `bsfp4` persistent target weights (`Bs2BfDense` prefill, `BsDenseMM` decode/verify,
    `BsLmhTopK` LM head) from `/mnt/nvme/muse15-cache/tp{nd}/r{rank}/`
  - Fast 3-path 23-bit IEEE FP32 `MuseNorms` (fused `post_norm_resid_pre_norm` collapses 208 norms
    + 104 residual adds into 104 launches!)
  - `MuseKVPool` (max-VRAM auto-provisioned 13L Global NoPE paged pool + 39L SWA-2048 ring pool,
    supporting `bf16`, `hybrid`, and `bf8`) + `PagedPrefixTree` shared tree prefix cache
  - `MuseAttn` (`prefill_attention` + custom 110-core `MuseVerifyAttn` with rollback)
  - `MuseCCL` (`open_muse_mesh`, `all_reduce`, `all_gather_vocab_topk`)
  - DFlash-2 tap capture at empirically verified layer **inputs** [1, 13, 25, 37, 49]
    (= outputs of target layers [0, 12, 24, 36, 48]!) and optional `df2_muse` drafter hook.
"""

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
from muse_attn import MuseRopeCache, MuseVerifyAttn, prefill_attention, prefill_fill_cache, qk_rmsnorm, apply_output_gate
from muse_prefix_tree import MuseCheckpoint
from kernels.bsfp4_dense import Bs2BfDense, BsDenseMM, BsDenseW, BsLmhTopK, to_bs_dense_w

# Exact E2M1 / E4M3 lookup tables for instant CPU NVFP4 embedding lookup
_E2M1_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_E2M1_BYTE_LUT = np.empty((256, 2), dtype=np.float32)
for _b in range(256):
    _E2M1_BYTE_LUT[_b, 0] = _E2M1_NP[_b & 0xF]
    _E2M1_BYTE_LUT[_b, 1] = _E2M1_NP[_b >> 4]
_E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).numpy()

# Empirically verified DFlash-2 tap layers: inputs to [1,13,25,37,49] = outputs of [0,12,24,36,48]
TAP_OUT_LAYERS = tuple(lid - 1 for lid in C.DF_TARGET_LAYERS)  # (0, 12, 24, 36, 48)


def _open_safetensor(model_dir: str, wmap: dict, handles: dict, key: str):
    from safetensors import safe_open
    fn = wmap[key] if wmap else "model.safetensors"
    h = handles.get(fn)
    if h is None:
        h = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
        handles[fn] = h
    return h.get_tensor(key)


def _load_weight_map(model_dir: str) -> dict:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            return json.load(f).get("weight_map", {})
    return {}


def ensure_embed_nvfp4(cache_dir: str, model_dir: Optional[str] = None) -> str:
    """Return path to embed_nvfp4.npz in cache_dir, auto-building from model_dir if missing."""
    cache_dir = C.resolve_cache_dir(cache_dir)
    common_path = os.path.join(cache_dir, "common", "embed_nvfp4.npz")
    if os.path.isfile(common_path):
        return common_path
    flat_path = os.path.join(cache_dir, "embed_nvfp4.npz")
    if os.path.isfile(flat_path):
        return flat_path

    mdir = C.resolve_model_dir(model_dir)
    if not mdir or not os.path.isdir(mdir):
        raise FileNotFoundError(
            f"embed_nvfp4.npz not found at {common_path} (or {flat_path}) and MUSE_MODEL_DIR={mdir!r} is unavailable"
        )
    os.makedirs(os.path.dirname(common_path), exist_ok=True)
    print(f"[MuseEngine] packing common/embed_nvfp4.npz into {common_path} from {mdir}...", flush=True)
    wmap = _load_weight_map(mdir)
    handles: Dict[str, object] = {}
    prefix = "model.language_model.embed_tokens"
    ew = _open_safetensor(mdir, wmap, handles, prefix + ".weight").numpy()
    es = _open_safetensor(mdir, wmap, handles, prefix + ".weight_scale").view(torch.uint8).numpy()
    eg = float(_open_safetensor(mdir, wmap, handles, prefix + ".weight_scale_2").reshape(-1)[0].item())
    tmp_path = common_path + ".tmp.npz"
    np.savez(tmp_path, weight=ew, scale=es, scale2=np.array([eg], dtype=np.float32))
    os.replace(tmp_path, common_path)
    print(f"[MuseEngine] Auto-built {common_path} from {mdir} (weight={ew.shape} g={eg:.8g})", flush=True)
    return common_path


def ensure_norms_npz(cache_dir: str, model_dir: Optional[str] = None) -> str:
    """Return path to norms.npz in cache_dir, auto-building from model_dir if missing."""
    cache_dir = C.resolve_cache_dir(cache_dir)
    common_path = os.path.join(cache_dir, "common", "norms.npz")
    if os.path.isfile(common_path):
        return common_path
    flat_path = os.path.join(cache_dir, "norms.npz")
    if os.path.isfile(flat_path):
        return flat_path

    mdir = C.resolve_model_dir(model_dir)
    if not mdir or not os.path.isdir(mdir):
        raise FileNotFoundError(
            f"norms.npz not found at {common_path} (or {flat_path}) and MUSE_MODEL_DIR={mdir!r} is unavailable"
        )
    os.makedirs(os.path.dirname(common_path), exist_ok=True)
    print(f"[MuseEngine] packing common/norms.npz into {common_path} from {mdir}...", flush=True)
    wmap = _load_weight_map(mdir)
    handles: Dict[str, object] = {}
    norms = {}
    for l in range(C.NL):
        p = C.target_key_prefix(l)
        for nm in ("input_layernorm", "post_attention_layernorm",
                   "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            t = _open_safetensor(mdir, wmap, handles, p + nm + ".weight").float().numpy()
            norms[f"l{l:02d}.{nm}"] = (t + C.LAYER_NORM_SHIFT).astype(np.float32)
    fn = _open_safetensor(mdir, wmap, handles, "model.language_model.norm.weight").float().numpy()
    norms["final_norm"] = (fn + C.FINAL_NORM_SHIFT).astype(np.float32)
    tmp_path = common_path + ".tmp.npz"
    np.savez(tmp_path, **norms)
    os.replace(tmp_path, common_path)
    print(f"[MuseEngine] Auto-built {common_path} from {mdir} ({len(norms)} arrays)", flush=True)
    return common_path


class EmbedTableNVFP4:
    """Fast host-side row-wise NVFP4 embedding lookup (no GPU VRAM used!)."""

    def __init__(self, npz_path: str):
        z = np.load(npz_path)
        self.w = z["weight"]              # [202048, 3328] uint8
        self.s = z["scale"]               # [202048, 416] uint8 (raw E4M3)
        self.g = float(z["scale2"][0])

    def lookup(self, ids: Sequence[int]) -> torch.Tensor:
        """Return exact FP32 [len(ids), H] raw (un-normed) embeddings."""
        idx = np.asarray(ids, dtype=np.int64)
        vals = _E2M1_BYTE_LUT[self.w[idx]].reshape(len(idx), C.H // 16, 16)
        sc = _E4M3_LUT[self.s[idx]][..., None]
        return torch.from_numpy((vals * sc * self.g).reshape(len(idx), C.H))


class MuseEngine:
    """Unified 1/2/4-card Muse-Glimmer-1.5-30B-NVFP4 inference engine."""

    def __init__(
        self,
        nd: int = 1,
        kv_mode: str = "bf16",
        max_streams: int = 8,
        enable_df2: bool = False,
        cache_dir: Optional[str] = None,
        device=None,
        trace_mb: int = 192,
        headroom_gb: float = 3.5,
        num_tree_pages: Optional[int] = None,
        alloc_kv: bool = True,
        prefill_fidelity: str = "HiFi2",
        prefill_fp32_acc: bool = False,
    ):
        t0 = time.time()
        self.nd = int(nd)
        self.tpc = C.get_tp_config(self.nd)
        self.kv_mode = kv_mode
        self.max_streams = int(max_streams)
        self.cache_dir = C.resolve_cache_dir(cache_dir)
        cache_dir = self.cache_dir
        self.prefill_fidelity = prefill_fidelity
        self.prefill_fp32_acc = bool(prefill_fp32_acc)

        # Ensure CPU-only caches (embed, norms, packed tp{nd} bsfp4 weights) BEFORE opening Blackhole hardware
        from muse_pack import ensure_tp_cache
        self.embed_npz_path = ensure_embed_nvfp4(self.cache_dir)
        norms_npz_path = ensure_norms_npz(self.cache_dir)
        tp_dir = ensure_tp_cache(self.cache_dir, self.nd)

        self._owns_device = device is None
        self.device = open_muse_mesh(self.nd, trace_mb=trace_mb) if device is None else device
        self.is_mesh = hasattr(self.device, "get_num_devices") and self.device.get_num_devices() > 1
        self._rep_mapper = ttnn.ReplicateTensorToMesh(self.device) if self.is_mesh else None
        self._shard_mapper = ttnn.ShardTensorToMesh(self.device, dim=0) if self.is_mesh else None

        # Core modules
        self.ccl = MuseCCL(self.device, self.nd)
        self.norms = MuseNorms(self.device)
        self.bs2bf = Bs2BfDense(self.device)
        self.bs_mm = BsDenseMM(self.device)
        self.bs_lmh = BsLmhTopK(self.device)
        self.rope = MuseRopeCache(self.device, max_len=139264, head_dim=C.HD, theta=C.ROPE_THETA)
        self.verify_attn = MuseVerifyAttn(self.device, max_cores=110)

        # Host embedding table + norms (pre-shifted +1.0 for layer norms, 0.0 for final_norm)
        self.embed = EmbedTableNVFP4(self.embed_npz_path)
        self._load_norms(norms_npz_path)

        # Load ONLY NVFP4 bsfp4 target weights
        self._load_target_weights(tp_dir)

        # Reusable single-projection BF8 scratch buffers for prefill (created lazily, freed on clear_scratch)
        self._pf_scratch: Dict[str, object] = {}

        # Optional KV pool + prefix tree
        self.kv_pool: Optional[MuseKVPool] = None
        if alloc_kv:
            self.kv_pool = MuseKVPool(
                self.device,
                tp=self.nd,
                kv_dtype=kv_mode,
                max_streams=self.max_streams,
                headroom_gb=headroom_gb,
                include_drafter=enable_df2,
                num_tree_pages=num_tree_pages,
            )

        # Optional DFlash-2 drafter hook (attached externally or lazily when df2_muse is ready)
        self.drafter = None
        self.enable_df2 = enable_df2
        print(
            f"[MuseEngine] nd={self.nd} kv={kv_mode} weights loaded in {time.time()-t0:.1f}s "
            f"(qkvg={self.meta['projections']['qkvg']['N']}, gu={self.meta['projections']['gu']['N']}, "
            f"v_loc={self.meta['projections']['lm_head']['N']})",
            flush=True,
        )

    def close(self):
        self.clear_prefill_scratch()
        if self._owns_device and self.device is not None:
            close_muse_mesh(self.device, self.nd)
            self.device = None

    def _load_norms(self, npz_path: str):
        nz = np.load(npz_path)
        self.norm_w: Dict[int, Dict[str, object]] = {}
        for l in range(C.NL):
            self.norm_w[l] = {
                "in": self.norms.prep_weight(nz[f"l{l:02d}.input_layernorm"], mesh_mapper=self._rep_mapper),
                "post_attn": self.norms.prep_weight(nz[f"l{l:02d}.post_attention_layernorm"], mesh_mapper=self._rep_mapper),
                "pre_ffn": self.norms.prep_weight(nz[f"l{l:02d}.pre_feedforward_layernorm"], mesh_mapper=self._rep_mapper),
                "post_ffn": self.norms.prep_weight(nz[f"l{l:02d}.post_feedforward_layernorm"], mesh_mapper=self._rep_mapper),
            }
        self.final_norm_w = self.norms.prep_weight(nz["final_norm"], mesh_mapper=self._rep_mapper)

    def _load_bs_w(self, tp_dir: str, stem: str, proj: str) -> BsDenseW:
        pm = self.meta["projections"][proj]
        if self.nd == 1:
            rdir = os.path.join(tp_dir, "r0")
            c_arr = np.load(os.path.join(rdir, f"{stem}.codes.npy"))
            s_arr = np.load(os.path.join(rdir, f"{stem}.scales.npy"))
            c_t = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(c_arr).view(np.int32)),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            s_t = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(s_arr).view(np.int32)),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            c_parts = [np.load(os.path.join(tp_dir, f"r{r}", f"{stem}.codes.npy")) for r in range(self.nd)]
            s_parts = [np.load(os.path.join(tp_dir, f"r{r}", f"{stem}.scales.npy")) for r in range(self.nd)]
            c_cat = np.ascontiguousarray(np.concatenate(c_parts, axis=0)).view(np.int32)
            s_cat = np.ascontiguousarray(np.concatenate(s_parts, axis=0)).view(np.int32)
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
        mpath = os.path.join(tp_dir, "meta.json")
        if not os.path.isfile(mpath):
            from muse_pack import ensure_tp_cache
            tp_dir = ensure_tp_cache(os.path.dirname(os.path.abspath(tp_dir)), self.nd)
            mpath = os.path.join(tp_dir, "meta.json")
        with open(mpath) as f:
            self.meta = json.load(f)
        self.layers_w: List[Dict[str, BsDenseW]] = []
        for l in range(C.NL):
            self.layers_w.append({
                "qkvg": self._load_bs_w(tp_dir, f"l{l:02d}.qkvg", "qkvg"),
                "o": self._load_bs_w(tp_dir, f"l{l:02d}.o", "o"),
                "gu": self._load_bs_w(tp_dir, f"l{l:02d}.gu", "gu"),
                "dn": self._load_bs_w(tp_dir, f"l{l:02d}.dn", "dn"),
            })
        self.lm_head_w = self._load_bs_w(tp_dir, "lm_head", "lm_head")

    def _get_pf_scratch(self, proj: str, w: BsDenseW):
        buf = self._pf_scratch.get(proj)
        if buf is None:
            buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, w.K, w.N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT,
                self.device, ttnn.DRAM_MEMORY_CONFIG,
            )
            self._pf_scratch[proj] = buf
        return buf

    def clear_prefill_scratch(self):
        for k in list(self._pf_scratch.keys()):
            del self._pf_scratch[k]
        self._pf_scratch.clear()

    def _embed_to_device(self, ids: Sequence[int], pad_to: int, apply_rms: bool = True):
        """Host NVFP4 embed lookup -> [1, 1, pad_to, H] bf16 TILE on device (optionally weightless RMSNormed)."""
        raw = self.embed.lookup(ids)  # [T, H] fp32
        T = raw.shape[0]
        if pad_to > T:
            raw = torch.cat([raw, torch.zeros(pad_to - T, C.H, dtype=torch.float32)], dim=0)
        x = ttnn.from_torch(
            raw.reshape(1, 1, pad_to, C.H).to(torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._rep_mapper,
        )
        if apply_rms:
            x = self.norms.rms_norm(x, w=None, eps=C.RMS_NORM_EPS)
        return x, raw[:T]

    def _pf_linear(self, x, w: BsDenseW, proj: str, hifi2: bool = True):
        """Prefill linear via reusable single-projection BF8 scratch + peak-FPU ttnn.matmul.
        Default uses HiFi2_bf16acc (L51 PCC=0.999172, 8/8 exact, +25.6% faster than HiFi2_fp32)."""
        wb = self._get_pf_scratch(proj, w)
        self.bs2bf(w, out=wb, transpose_out=False)
        fid = getattr(ttnn.MathFidelity, self.prefill_fidelity) if hifi2 else ttnn.MathFidelity.LoFi
        ckc = ttnn.init_device_compute_kernel_config(
            self.device.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=self.prefill_fp32_acc, packer_l1_acc=True,
        )
        return ttnn.matmul(x, wb, dtype=ttnn.bfloat16, compute_kernel_config=ckc)

    def _pf_mm_only(self, x, wb):
        """Run prefill matmul against an already-decoded BF8 weight scratch (2x2048 reuse)."""
        fid = getattr(ttnn.MathFidelity, self.prefill_fidelity)
        ckc = ttnn.init_device_compute_kernel_config(
            self.device.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=self.prefill_fp32_acc, packer_l1_acc=True,
        )
        return ttnn.matmul(x, wb, dtype=ttnn.bfloat16, compute_kernel_config=ckc)

    def _make_swa_chunk_mask(self, q_len: int, prev_len: int):
        """Build causal+SWA-2048 additive mask [1, 1, q_len, prev_len + q_len] bf16 on device."""
        k_len = prev_len + q_len
        qi = torch.arange(prev_len, k_len).view(q_len, 1)
        kj = torch.arange(0, k_len).view(1, k_len)
        ok = (kj <= qi) & ((qi - kj) < C.SWA_WINDOW)
        m = torch.where(ok, 0.0, -1.0e4).reshape(1, 1, q_len, k_len).to(torch.bfloat16)
        return ttnn.from_torch(
            m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )

    def _swa_quant_kv(self, k, v):
        """Apply genuine BF8 KV quantization roundtrip when kv_mode uses bf8 for SWA layers."""
        if self.kv_pool is not None and self.kv_pool.swa_dtype_str == "bf8":
            return ttnn.typecast(ttnn.typecast(k, ttnn.bfloat8_b), ttnn.bfloat16), \
                   ttnn.typecast(ttnn.typecast(v, ttnn.bfloat8_b), ttnn.bfloat16)
        return k, v

    def _pf_attn_step_kv(
        self, h, l: int, C_len: int, start_pos: int, pt_full_d, pt_shift_d,
        swa_prev: Dict[int, Tuple[object, object]], swa_masks: Dict[Tuple[int, int], object],
        wb_qkvg=None, wb_o=None,
    ):
        """Single-chunk prefill attention with exact Global NoPE paged KV and exact SWA-2048 rolling KV."""
        lw = self.layers_w[l]
        q_loc, kv_loc = self.tpc.q_loc, self.tpc.kv_loc
        nh_loc, nkv_loc = self.tpc.nh_loc, self.tpc.nkv_loc

        qkvg = self._pf_mm_only(h, wb_qkvg) if wb_qkvg is not None else self._pf_linear(h, lw["qkvg"], "qkvg")
        q_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, C_len, q_loc])
        k_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, C_len, q_loc + kv_loc])
        v_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + kv_loc], [1, 1, C_len, q_loc + 2 * kv_loc])
        g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, C_len, q_loc + 2 * kv_loc + q_loc])

        q = ttnn.permute(ttnn.reshape(q_2d, (1, C_len, nh_loc, C.HD)), (0, 2, 1, 3))
        k = ttnn.permute(ttnn.reshape(k_2d, (1, C_len, nkv_loc, C.HD)), (0, 2, 1, 3))
        v = ttnn.permute(ttnn.reshape(v_2d, (1, C_len, nkv_loc, C.HD)), (0, 2, 1, 3))
        g = ttnn.permute(ttnn.reshape(g_2d, (1, C_len, nh_loc, C.HD)), (0, 2, 1, 3))

        qn, kn = qk_rmsnorm(q, k, q_scale=C.QK_SCALE_FACTOR, eps=C.RMS_NORM_EPS, fold_scale_into_q=True)
        is_swa = C.is_swa_layer(l)
        if is_swa:
            qn, kn = self.rope.apply_prefill(qn, kn, start_pos=start_pos, seq_len=C_len)
            kn, v = self._swa_quant_kv(kn, v)

        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
            q_chunk_size=min(128 if C_len <= 2048 else 256, C_len),
            k_chunk_size=min(128 if C_len <= 2048 else 256, C_len),
            exp_approx_mode=False,
        )
        ckc = ttnn.init_device_compute_kernel_config(
            self.device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )

        if not is_swa:
            kc, vc = self.kv_pool.get_kv(l)
            kn_q = ttnn.typecast(kn, kc.dtype) if (kc.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and kn.dtype != kc.dtype) else kn
            v_q = ttnn.typecast(v, vc.dtype) if (vc.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and v.dtype != vc.dtype) else v
            prefill_fill_cache(kc, vc, kn_q, v_q, pt_shift_d, batch_idx=0)
            if start_pos == 0:
                out = ttnn.transformer.scaled_dot_product_attention(
                    qn, kn_q, v_q, is_causal=True, program_config=pc, compute_kernel_config=ckc,
                )
            else:
                out = ttnn.transformer.chunked_scaled_dot_product_attention(
                    qn, kc, vc, pt_full_d, start_pos, program_config=pc, compute_kernel_config=ckc,
                )
        else:
            prev = swa_prev.get(l)
            if prev is None:
                out = ttnn.transformer.scaled_dot_product_attention(
                    qn, kn, v, is_causal=True, sliding_window_size=C.SWA_WINDOW,
                    program_config=pc, compute_kernel_config=ckc,
                )
                k_cat, v_cat = kn, v
            else:
                kp, vp = prev
                prev_len = int(kp.shape[2])
                k_cat = ttnn.concat([kp, kn], dim=2)
                v_cat = ttnn.concat([vp, v], dim=2)
                mk = (C_len, prev_len)
                if mk not in swa_masks:
                    swa_masks[mk] = self._make_swa_chunk_mask(C_len, prev_len)
                out = ttnn.transformer.scaled_dot_product_attention(
                    qn, k_cat, v_cat, attn_mask=swa_masks[mk], is_causal=False,
                    program_config=pc, compute_kernel_config=ckc,
                )
            # Keep trailing min(2048, len) tokens for next chunk / SWA snapshot
            tot = int(k_cat.shape[2])
            if tot > C.SWA_WINDOW:
                s0 = tot - C.SWA_WINDOW
                swa_prev[l] = (
                    ttnn.slice(k_cat, [0, 0, s0, 0], [1, nkv_loc, tot, C.HD]),
                    ttnn.slice(v_cat, [0, 0, s0, 0], [1, nkv_loc, tot, C.HD]),
                )
            else:
                swa_prev[l] = (k_cat, v_cat)

        out = apply_output_gate(out, g)
        attn_2d = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (1, 1, C_len, q_loc))
        o_out = self._pf_mm_only(attn_2d, wb_o) if wb_o is not None else self._pf_linear(attn_2d, lw["o"], "o")
        return self.ccl.all_reduce(o_out)

    def _commit_swa_prev_to_ring(self, swa_prev: Dict[int, Tuple[object, object]], valid_end: int, stream: int = 0):
        """Write trailing min(2048, valid_end) tokens from swa_prev into kv_pool.swa_k/v ring buffer."""
        swa_k_host, swa_v_host = [], []
        nkv = self.tpc.nkv_loc
        for l in C.SWA_LAYERS:
            kp, vp = swa_prev[l]
            kl = ttnn.to_torch(kp).reshape(nkv, -1, C.HD)
            vl = ttnn.to_torch(vp).reshape(nkv, -1, C.HD)
            # Trim any right-side padding if last chunk was padded!
            keep = min(int(kl.shape[1]), C.SWA_WINDOW)
            swa_k_host.append(kl[:, -keep:, :].contiguous())
            swa_v_host.append(vl[:, -keep:, :].contiguous())
        self.kv_pool.restore_swa_stream(stream, swa_k_host, swa_v_host, valid_end)
        return swa_k_host, swa_v_host

    def prefill_long(
        self,
        ids: Sequence[int],
        page_table_host: torch.Tensor,
        stream: int = 0,
        start_pos: int = 0,
        swa_prev_host: Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]] = None,
        chunk_size: int = 2048,
        use_pair_2x: bool = True,
        return_swa_host: bool = True,
    ):
        """Exact multi-chunk prefill (up to 128k-1M+ tokens) using:
          - Global NoPE: shifted-page-table paged_fill_cache + chunked_sdpa
          - SWA-2048: rolling swa_prev concat + causal+SWA mask (genuinely BF8-quantized in bf8 mode!)
          - 2x2048 single-decode reuse (Bs2BfDense once per 4096 tokens!)
        Returns dict(last_hidden_d [1,1,32,H], valid_end, swa_host=(k_list,v_list), prefill_s).
        """
        assert self.kv_pool is not None, "prefill_long requires alloc_kv=True"
        assert start_pos % 128 == 0, f"start_pos={start_pos} must be a multiple of 128"
        t0 = time.perf_counter()
        T = len(ids)
        total_end = start_pos + T
        # Build Global page table on device (full [1, max_blks])
        pt_full_d = ttnn.from_torch(
            page_table_host.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )
        # Initialize SWA rolling state from optional host checkpoint (prefix-tree hit!)
        swa_prev: Dict[int, Tuple[object, object]] = {}
        if swa_prev_host is not None:
            k_list, v_list = swa_prev_host
            for idx, l in enumerate(C.SWA_LAYERS):
                kt = ttnn.from_torch(k_list[idx].unsqueeze(0).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                     layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                vt = ttnn.from_torch(v_list[idx].unsqueeze(0).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                     layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                swa_prev[l] = (kt, vt)
        swa_masks: Dict[Tuple[int, int], object] = {}

        i_loc = self.tpc.i_loc
        # Helper to run a chunk [c_off .. c_off + c_len] padded to c_pad (mult of 64)
        def run_single_chunk(c_ids, c_pos, c_pad):
            pt_shift = page_table_host[:, c_pos // 64 : c_pos // 64 + c_pad // 64].contiguous().to(torch.int32)
            pt_shift_d = ttnn.from_torch(pt_shift, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                         device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper)
            resid, _ = self._embed_to_device(c_ids, c_pad, apply_rms=True)
            h = self.norms.rms_norm(resid, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)
            for l in range(C.NL):
                lw = self.layers_w[l]; nw = self.norm_w[l]
                o_out = self._pf_attn_step_kv(h, l, c_pad, c_pos, pt_full_d, pt_shift_d, swa_prev, swa_masks)
                ffn_inp, hf = self.norms.post_norm_resid_pre_norm(
                    o_out, nw["post_attn"], resid, nw["pre_ffn"],
                    post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                )
                gu = self._pf_linear(hf, lw["gu"], "gu")
                gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, c_pad, i_loc])
                up = ttnn.slice(gu, [0, 0, 0, i_loc], [1, 1, c_pad, 2 * i_loc])
                act = ttnn.multiply(ttnn.silu(gate), up)
                dn = self.ccl.all_reduce(self._pf_linear(act, lw["dn"], "dn"))
                if l < C.NL - 1:
                    resid, h = self.norms.post_norm_resid_pre_norm(
                        dn, nw["post_ffn"], ffn_inp, self.norm_w[l + 1]["in"],
                        post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                    )
                else:
                    resid = self.norms.post_norm_resid_add(dn, nw["post_ffn"], ffn_inp, post_eps=C.POST_NORM_EPS)
            return self.norms.rms_norm(resid, self.final_norm_w, eps=C.RMS_NORM_EPS)

        # Helper to run TWO consecutive full chunk_size (2048) chunks sharing ONE Bs2BfDense decode per layer!
        def run_pair_2x(ids_a, pos_a, ids_b, pos_b):
            cs = chunk_size
            pt_sa = ttnn.from_torch(page_table_host[:, pos_a // 64 : pos_a // 64 + cs // 64].contiguous().to(torch.int32),
                                    dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper)
            pt_sb = ttnn.from_torch(page_table_host[:, pos_b // 64 : pos_b // 64 + cs // 64].contiguous().to(torch.int32),
                                    dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper)
            ra, _ = self._embed_to_device(ids_a, cs, apply_rms=True)
            rb, _ = self._embed_to_device(ids_b, cs, apply_rms=True)
            ha = self.norms.rms_norm(ra, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)
            hb = self.norms.rms_norm(rb, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)
            for l in range(C.NL):
                lw = self.layers_w[l]; nw = self.norm_w[l]
                wb_qkvg = self._get_pf_scratch("qkvg", lw["qkvg"]); self.bs2bf(lw["qkvg"], out=wb_qkvg)
                wb_o = self._get_pf_scratch("o", lw["o"]); self.bs2bf(lw["o"], out=wb_o)
                oa = self._pf_attn_step_kv(ha, l, cs, pos_a, pt_full_d, pt_sa, swa_prev, swa_masks, wb_qkvg=wb_qkvg, wb_o=wb_o)
                ob = self._pf_attn_step_kv(hb, l, cs, pos_b, pt_full_d, pt_sb, swa_prev, swa_masks, wb_qkvg=wb_qkvg, wb_o=wb_o)
                fa, hfa = self.norms.post_norm_resid_pre_norm(oa, nw["post_attn"], ra, nw["pre_ffn"], post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS)
                fb, hfb = self.norms.post_norm_resid_pre_norm(ob, nw["post_attn"], rb, nw["pre_ffn"], post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS)
                wb_gu = self._get_pf_scratch("gu", lw["gu"]); self.bs2bf(lw["gu"], out=wb_gu)
                gua = self._pf_mm_only(hfa, wb_gu)
                gub = self._pf_mm_only(hfb, wb_gu)
                acta = ttnn.multiply(ttnn.silu(ttnn.slice(gua, [0, 0, 0, 0], [1, 1, cs, i_loc])),
                                     ttnn.slice(gua, [0, 0, 0, i_loc], [1, 1, cs, 2 * i_loc]))
                actb = ttnn.multiply(ttnn.silu(ttnn.slice(gub, [0, 0, 0, 0], [1, 1, cs, i_loc])),
                                     ttnn.slice(gub, [0, 0, 0, i_loc], [1, 1, cs, 2 * i_loc]))
                wb_dn = self._get_pf_scratch("dn", lw["dn"]); self.bs2bf(lw["dn"], out=wb_dn)
                dna = self.ccl.all_reduce(self._pf_mm_only(acta, wb_dn))
                dnb = self.ccl.all_reduce(self._pf_mm_only(actb, wb_dn))
                if l < C.NL - 1:
                    ra, ha = self.norms.post_norm_resid_pre_norm(dna, nw["post_ffn"], fa, self.norm_w[l + 1]["in"], post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS)
                    rb, hb = self.norms.post_norm_resid_pre_norm(dnb, nw["post_ffn"], fb, self.norm_w[l + 1]["in"], post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS)
                else:
                    ra = self.norms.post_norm_resid_add(dna, nw["post_ffn"], fa, post_eps=C.POST_NORM_EPS)
                    rb = self.norms.post_norm_resid_add(dnb, nw["post_ffn"], fb, post_eps=C.POST_NORM_EPS)
            return self.norms.rms_norm(rb, self.final_norm_w, eps=C.RMS_NORM_EPS)

        off = 0
        last_fn = None
        last_len = 0
        last_pad = 0
        while off < T:
            rem = T - off
            if use_pair_2x and rem >= 2 * chunk_size:
                last_fn = run_pair_2x(
                    ids[off : off + chunk_size], start_pos + off,
                    ids[off + chunk_size : off + 2 * chunk_size], start_pos + off + chunk_size,
                )
                last_len = chunk_size
                last_pad = chunk_size
                off += 2 * chunk_size
            else:
                c_len = min(chunk_size, rem)
                c_pad = max(64, (c_len + 63) // 64 * 64)
                last_fn = run_single_chunk(ids[off : off + c_len], start_pos + off, c_pad)
                last_len = c_len
                last_pad = c_pad
                off += c_len

        ttnn.synchronize_device(self.device)
        pf_s = time.perf_counter() - t0

        # Extract last valid hidden row [1, 1, 32, H] for BsLmhTopK
        fn_t = ttnn.get_device_tensors(last_fn)[0] if self.is_mesh else last_fn
        fn_h = ttnn.to_torch(fn_t).float().reshape(last_pad, C.H)
        last_row = torch.zeros(1, 1, 32, C.H, dtype=torch.bfloat16)
        last_row[0, 0, 0] = fn_h[last_len - 1].to(torch.bfloat16)
        last_row_d = ttnn.from_torch(
            last_row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )

        # Trim trailing pad from swa_prev and commit to SWA ring buffer!
        swa_trim: Dict[int, Tuple[object, object]] = {}
        pad_tail = last_pad - last_len
        nkv = self.tpc.nkv_loc
        swa_k_host, swa_v_host = [], []
        for l in C.SWA_LAYERS:
            kp, vp = swa_prev[l]
            kl = ttnn.to_torch(kp).reshape(nkv, -1, C.HD)
            vl = ttnn.to_torch(vp).reshape(nkv, -1, C.HD)
            if pad_tail > 0:
                kl = kl[:, :-pad_tail, :]
                vl = vl[:, :-pad_tail, :]
            keep = min(int(kl.shape[1]), C.SWA_WINDOW)
            swa_k_host.append(kl[:, -keep:, :].contiguous())
            swa_v_host.append(vl[:, -keep:, :].contiguous())
        self.kv_pool.restore_swa_stream(stream, swa_k_host, swa_v_host, total_end)

        return dict(
            last_hidden_d=last_row_d,
            last_hidden_h=fn_h[last_len - 1].clone(),
            valid_end=total_end,
            swa_host=(swa_k_host, swa_v_host) if return_swa_host else None,
            prefill_s=pf_s,
            prefill_tok_s=T / max(pf_s, 1e-6),
        )

    def decode_step_kv(self, tok_id: int, pos: int, pt_full_d, stream: int = 0, swa_host=None):
        """Exact single-token KV-cached decode using BsDenseMM (M=32), on-device paged_update_cache +
        paged_scaled_dot_product_attention_decode on Global NoPE (bf16 & bf8 up to 128k+!),
        and exact trailing-2048 window attention on SWA (genuinely BF8-quantized when swa_dtype==bf8!)."""
        assert self.kv_pool is not None
        nh_loc = self.tpc.nh_loc
        nkv_loc = self.tpc.nkv_loc
        q_loc = self.tpc.q_loc
        kv_loc = self.tpc.kv_loc
        swa_is_bf8 = (self.kv_pool.swa_dtype_str == "bf8")

        resid, _ = self._embed_to_device([tok_id], pad_to=32, apply_rms=True)
        h = self.norms.rms_norm(resid, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)

        pos_t = ttnn.from_torch(
            torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
        )
        sh_cfg = ttnn.create_sharded_memory_config(
            shape=(32, C.HD), core_grid=ttnn.CoreGrid(y=1, x=1),
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        inv_freq = 1.0 / (C.ROPE_THETA ** (torch.arange(0, C.HD, 2, dtype=torch.float32) / C.HD))
        freqs = float(pos) * inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        ct = emb.cos().reshape(1, C.HD)
        st = emb.sin().reshape(1, C.HD)
        swa_idx_map = {l: i for i, l in enumerate(C.SWA_LAYERS)}

        for l in range(C.NL):
            lw = self.layers_w[l]; nw = self.norm_w[l]
            qkvg = self.bs_mm(h, lw["qkvg"], hifi2=True)
            q_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 32, q_loc])
            k_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, 32, q_loc + kv_loc])
            v_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + kv_loc], [1, 1, 32, q_loc + 2 * kv_loc])
            g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, 32, q_loc + 2 * kv_loc + q_loc])

            q_t = ttnn.to_torch(q_2d).reshape(32, nh_loc, C.HD)[:1].permute(1, 0, 2)  # [NH, 1, HD]
            k_t = ttnn.to_torch(k_2d).reshape(32, nkv_loc, C.HD)[:1].permute(1, 0, 2)  # [NKV, 1, HD]
            v_t = ttnn.to_torch(v_2d).reshape(32, nkv_loc, C.HD)[:1].permute(1, 0, 2)
            g_t = ttnn.to_torch(g_2d).reshape(32, nh_loc, C.HD)[:1].permute(1, 0, 2)

            qf = q_t.float() * torch.rsqrt(q_t.float().pow(2).mean(-1, keepdim=True) + C.RMS_NORM_EPS) * C.QK_SCALE_FACTOR
            kf = k_t.float() * torch.rsqrt(k_t.float().pow(2).mean(-1, keepdim=True) + C.RMS_NORM_EPS)
            is_swa = C.is_swa_layer(l)
            if is_swa:
                def _rot(x):
                    return torch.cat([-x[..., C.HD // 2:], x[..., :C.HD // 2]], dim=-1)
                qf = qf * ct + _rot(qf) * st
                kf = kf * ct + _rot(kf) * st
                si = swa_idx_map[l]
                if swa_is_bf8:
                    # Genuine BF8 roundtrip on newly appended SWA K/V token
                    kf_d = ttnn.from_torch(kf.reshape(1, nkv_loc, 1, C.HD).to(torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
                    vf_d = ttnn.from_torch(v_t.reshape(1, nkv_loc, 1, C.HD).to(torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
                    k_new = ttnn.to_torch(kf_d).float().reshape(nkv_loc, 1, C.HD)
                    v_new = ttnn.to_torch(vf_d).float().reshape(nkv_loc, 1, C.HD)
                else:
                    k_new = kf.to(torch.bfloat16).float()
                    v_new = v_t.to(torch.bfloat16).float()
                sk = torch.cat([swa_host[0][si].float(), k_new], dim=1)
                sv = torch.cat([swa_host[1][si].float(), v_new], dim=1)
                if sk.shape[1] > C.SWA_WINDOW:
                    sk = sk[:, -C.SWA_WINDOW:, :]
                    sv = sv[:, -C.SWA_WINDOW:, :]
                swa_host[0][si] = sk.to(torch.bfloat16)
                swa_host[1][si] = sv.to(torch.bfloat16)
                # Exact FP32 GQA attention over trailing <= 2048 window (scale already folded in qf!)
                kr = sk.repeat_interleave(nh_loc // nkv_loc, dim=0)
                vr = sv.repeat_interleave(nh_loc // nkv_loc, dim=0)
                sc = torch.einsum("hqd,hkd->hqk", qf, kr) * (C.HD ** -0.5)
                ao_t = torch.einsum("hqk,hkd->hqd", torch.softmax(sc, dim=-1), vr)[:, 0, :]
            else:
                # On-device Global NoPE paged KV update + paged_sdpa_decode (real bf16 & bf8 up to 128k+!)
                kc, vc = self.kv_pool.get_kv(l)
                ks = ttnn.to_memory_config(
                    ttnn.from_torch(kf.reshape(1, 1, nkv_loc, C.HD).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                    sh_cfg,
                )
                vs = ttnn.to_memory_config(
                    ttnn.from_torch(v_t.reshape(1, 1, nkv_loc, C.HD).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                    sh_cfg,
                )
                ttnn.experimental.paged_update_cache(kc, ks, update_idxs_tensor=pos_t, page_table=pt_full_d, num_kv_heads=nkv_loc)
                ttnn.experimental.paged_update_cache(vc, vs, update_idxs_tensor=pos_t, page_table=pt_full_d, num_kv_heads=nkv_loc)
                # paged_scaled_dot_product_attention_decode expects Q [1, 1, NH_loc, HD] (1x1x32x128 for TP1!)
                q_dec = ttnn.from_torch(
                    qf.reshape(1, 1, nh_loc, C.HD).to(torch.bfloat16), dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ao_d = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q_dec, kc, vc, page_table_tensor=pt_full_d, cur_pos_tensor=pos_t,
                    scale=(C.HD ** -0.5),
                )
                ao_t = ttnn.to_torch(ao_d).float().reshape(nh_loc, C.HD)

            ao_gated = ao_t * torch.sigmoid(g_t.float()[:, 0, :])
            a_row = torch.zeros(1, 1, 32, q_loc, dtype=torch.bfloat16)
            a_row[0, 0, 0] = ao_gated.reshape(q_loc).to(torch.bfloat16)
            a_d = ttnn.from_torch(a_row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            o_out = self.ccl.all_reduce(self.bs_mm(a_d, lw["o"], hifi2=True))
            ffn_inp, hf = self.norms.post_norm_resid_pre_norm(
                o_out, nw["post_attn"], resid, nw["pre_ffn"], post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
            )
            act = self.bs_mm(hf, lw["gu"], fuse_swiglu=True, hifi2=True)
            dn = self.ccl.all_reduce(self.bs_mm(act, lw["dn"], hifi2=True))
            if l < C.NL - 1:
                resid, h = self.norms.post_norm_resid_pre_norm(
                    dn, nw["post_ffn"], ffn_inp, self.norm_w[l + 1]["in"], post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                )
            else:
                resid = self.norms.post_norm_resid_add(dn, nw["post_ffn"], ffn_inp, post_eps=C.POST_NORM_EPS)

        return self.norms.rms_norm(resid, self.final_norm_w, eps=C.RMS_NORM_EPS)

    def _pf_attn_block(self, h, l: int, C_len: int, start_pos: int, page_table=None, use_kv: bool = False):
        """Prefill attention sub-block for layer l on h [1, 1, C_len, H]."""
        lw = self.layers_w[l]
        q_loc = self.tpc.q_loc
        kv_loc = self.tpc.kv_loc
        nh_loc = self.tpc.nh_loc
        nkv_loc = self.tpc.nkv_loc

        qkvg = self._pf_linear(h, lw["qkvg"], "qkvg")
        q_2d = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, C_len, q_loc])
        k_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc], [1, 1, C_len, q_loc + kv_loc])
        v_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + kv_loc], [1, 1, C_len, q_loc + 2 * kv_loc])
        g_2d = ttnn.slice(qkvg, [0, 0, 0, q_loc + 2 * kv_loc], [1, 1, C_len, q_loc + 2 * kv_loc + q_loc])

        # [1, 1, C, NH*HD] -> [1, NH, C, HD]
        q = ttnn.permute(ttnn.reshape(q_2d, (1, C_len, nh_loc, C.HD)), (0, 2, 1, 3))
        k = ttnn.permute(ttnn.reshape(k_2d, (1, C_len, nkv_loc, C.HD)), (0, 2, 1, 3))
        v = ttnn.permute(ttnn.reshape(v_2d, (1, C_len, nkv_loc, C.HD)), (0, 2, 1, 3))
        g = ttnn.permute(ttnn.reshape(g_2d, (1, C_len, nh_loc, C.HD)), (0, 2, 1, 3))

        kc = vc = pt = None
        if use_kv and self.kv_pool is not None:
            kc, vc = self.kv_pool.get_kv(l)
            pt = self.kv_pool.swa_page_table if C.is_swa_layer(l) else page_table

        attn = prefill_attention(
            q, k, v, layer_idx=l, device=self.device,
            k_cache=kc, v_cache=vc, page_table=pt,
            chunk_start_idx=start_pos, rope_cache=self.rope, gate=g,
        )
        # [1, NH, C, HD] -> [1, 1, C, NH*HD]
        attn_2d = ttnn.reshape(ttnn.permute(attn, (0, 2, 1, 3)), (1, 1, C_len, q_loc))
        o_out = self._pf_linear(attn_2d, lw["o"], "o")
        o_out = self.ccl.all_reduce(o_out)
        return o_out

    def prefill_chunk(
        self,
        ids: Sequence[int],
        start_pos: int = 0,
        pad_to: Optional[int] = None,
        page_table=None,
        use_kv: bool = False,
        record_layers: Sequence[int] = (),
        capture_taps: bool = False,
    ) -> Dict[str, object]:
        """Run full 52-layer prefill forward pass on `ids` (padded to multiple of 32).
        Returns dict with `final_norm_out`, `seq_len`, optional `layers` dict, optional `taps` list."""
        T = len(ids)
        if pad_to is None:
            pad_to = max(32, (T + 31) // 32 * 32)
        assert pad_to % 32 == 0 and pad_to >= T

        resid, emb_raw = self._embed_to_device(ids, pad_to, apply_rms=True)
        h = self.norms.rms_norm(resid, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)

        rec = {}
        taps = [None] * len(TAP_OUT_LAYERS) if capture_taps else None
        tap_pos = {lid: i for i, lid in enumerate(TAP_OUT_LAYERS)}
        i_loc = self.tpc.i_loc

        for l in range(C.NL):
            lw = self.layers_w[l]
            nw = self.norm_w[l]
            # Attention
            o_out = self._pf_attn_block(h, l, pad_to, start_pos, page_table=page_table, use_kv=use_kv)
            ffn_inp, hf = self.norms.post_norm_resid_pre_norm(
                o_out, nw["post_attn"], resid, nw["pre_ffn"],
                post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
            )
            # MLP (prefill via Bs2BfDense + ttnn.matmul + SiLU*up)
            gu = self._pf_linear(hf, lw["gu"], "gu")
            gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, pad_to, i_loc])
            up = ttnn.slice(gu, [0, 0, 0, i_loc], [1, 1, pad_to, 2 * i_loc])
            act = ttnn.multiply(ttnn.silu(gate), up)
            dn = self._pf_linear(act, lw["dn"], "dn")
            dn = self.ccl.all_reduce(dn)

            if l < C.NL - 1:
                resid, h = self.norms.post_norm_resid_pre_norm(
                    dn, nw["post_ffn"], ffn_inp, self.norm_w[l + 1]["in"],
                    post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                )
            else:
                resid = self.norms.post_norm_resid_add(dn, nw["post_ffn"], ffn_inp, post_eps=C.POST_NORM_EPS)

            if l in record_layers:
                rec[l] = resid
            if capture_taps and l in tap_pos:
                taps[tap_pos[l]] = resid

        final_out = self.norms.rms_norm(resid, self.final_norm_w, eps=C.RMS_NORM_EPS)
        return dict(
            final_norm_out=final_out,
            embed_raw=emb_raw,
            seq_len=T,
            pad_to=pad_to,
            layers=rec,
            taps=taps,
        )

    def lm_head_topk(self, final_norm_out, m_valid: int, topk: int = 16, hifi2: bool = True):
        """Run fused NVFP4 LM Head (`BsLmhTopK`) across TP ranks and gather global top-k on host."""
        v_base = 0
        # Pad m_valid to >= 16 (verified BsLmhTopK path) and slice back to [:m_valid]
        m_call = max(16, int(m_valid))
        vals, ids = self.bs_lmh(
            final_norm_out, self.lm_head_w, m_valid=m_call, topk=topk,
            valid_end=min(C.V, self.tpc.v_loc), v_base=v_base, hifi2=hifi2,
        )
        gv, gi = self.ccl.all_gather_vocab_topk(vals, ids, k=topk)
        return gv[:m_valid], gi[:m_valid]

    def verify_forward_dense_only(self, x_tile, hifi2: bool = True):
        """Benchmark helper: 52L BsDenseMM (`qkvg`, `o`, `gu` fused SwiGLU, `dn`) + fused `2n+r` norms
        + `BsLmhTopK(topk=1)` at M in {32, 64, 96, 128} (no KV attention)."""
        M = int(x_tile.shape[-2])
        resid = x_tile
        h = self.norms.rms_norm(resid, self.norm_w[0]["in"], eps=C.RMS_NORM_EPS)
        q_loc = self.tpc.q_loc
        for l in range(C.NL):
            lw = self.layers_w[l]
            nw = self.norm_w[l]
            qkvg = self.bs_mm(h, lw["qkvg"], hifi2=hifi2)
            # Mock q-slice for o_proj benchmark parity (matches real shape!)
            q_sl = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, M, q_loc])
            o_out = self.bs_mm(q_sl, lw["o"], hifi2=hifi2)
            o_out = self.ccl.all_reduce(o_out)
            ffn_inp, hf = self.norms.post_norm_resid_pre_norm(
                o_out, nw["post_attn"], resid, nw["pre_ffn"],
                post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
            )
            act = self.bs_mm(hf, lw["gu"], fuse_swiglu=True, hifi2=hifi2)
            dn = self.bs_mm(act, lw["dn"], hifi2=hifi2)
            dn = self.ccl.all_reduce(dn)
            if l < C.NL - 1:
                resid, h = self.norms.post_norm_resid_pre_norm(
                    dn, nw["post_ffn"], ffn_inp, self.norm_w[l + 1]["in"],
                    post_eps=C.POST_NORM_EPS, pre_eps=C.RMS_NORM_EPS,
                )
            else:
                resid = self.norms.post_norm_resid_add(dn, nw["post_ffn"], ffn_inp, post_eps=C.POST_NORM_EPS)
        final_out = self.norms.rms_norm(resid, self.final_norm_w, eps=C.RMS_NORM_EPS)
        vals, ids = self.bs_lmh(final_out, self.lm_head_w, m_valid=min(16, M), topk=1,
                                valid_end=min(C.V, self.tpc.v_loc), hifi2=hifi2)
        return vals, ids

    def generate_greedy_simple(self, prompt_ids: Sequence[int], n_gen: int = 16, tokenizer=None) -> List[int]:
        """Exact end-to-end target greedy generation (no KV cache, validates full 52L math)."""
        ids = list(prompt_ids)
        gen = []
        for step in range(n_gen):
            out = self.prefill_chunk(ids, start_pos=0, use_kv=False)
            T = len(ids)
            # Extract last valid row padded to 32 for BsLmhTopK
            fn_t = ttnn.get_device_tensors(out["final_norm_out"])[0] if self.is_mesh else out["final_norm_out"]
            fn = ttnn.to_torch(fn_t).float().reshape(out["pad_to"], C.H)
            last = torch.zeros(1, 1, 32, C.H, dtype=torch.bfloat16)
            last[0, 0, 0] = fn[T - 1].to(torch.bfloat16)
            last_d = ttnn.from_torch(
                last, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self._rep_mapper,
            )
            _, topi = self.lm_head_topk(last_d, m_valid=1, topk=1, hifi2=True)
            nxt = int(topi[0, 0].item())
            gen.append(nxt)
            ids.append(nxt)
        if tokenizer is not None:
            print(f"  [gen] {tokenizer.decode(gen)!r}", flush=True)
        return gen
