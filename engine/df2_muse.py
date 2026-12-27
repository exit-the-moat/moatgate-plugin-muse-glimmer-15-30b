"""Muse-Glimmer-1.5-30B DFlash2 BF8 Drafter + Candidate Selector for Tenstorrent Blackhole.

Supports:
  - TP=1, TP=2, TP=4 (rank-selectable for multi-card or single-card shard benchmarks)
  - Single-stream (B=1, M=16 padded to 32) and multi-stream (B=2,4,6,8, M=32..128) in ONE traced forward
  - 2048-token circular context KV ring per stream (tile 0..63 ring + tile 64 active draft block)
  - Fast append_ctx(taps) + zero-recompute KV-ring checkpoint save/restore + raw taps tail restore
  - Strict bfloat8_b linear weights (bfloat16 norms, conv base_kernel, selector codebooks)
  - Disk tensorbin caching in /mnt/nvme/muse15-cache/df2_bf8_tp{tp}/
  - Exact Candidate Selector with output_multiplier & softcap=20.0 (on-device B-core walk + host ref)
  - Checkpoint loader supporting BOTH BF16 and NVFP4 assistant checkpoints
"""
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    import ttnn
except ImportError:
    ttnn = None

# ---------------------------------------------------------------------------
# Architecture Constants (Muse-Glimmer-1.5-30B-assistant config.json)
# ---------------------------------------------------------------------------
H = 6656
HT = H // 32            # 208
FF = 19968
FFT = FF // 32          # 624
NL = 5
NH = 32
NKV = 8
HD = 128
G_FULL = NH // NKV      # 4
V = 202048
V_PAD = 202752
BLOCK = 16
N_DRAFT = BLOCK - 1     # 15
MASK_ID = 201818
TARGET_LAYERS = (1, 13, 25, 37, 49)
N_TAPS = len(TARGET_LAYERS)  # 5
FC_IN = N_TAPS * H      # 33280
TAPS = 2                # conv_kernel_size
GS = 16                 # conv_group_size
GROUPS = H // GS        # 416
KP_OUT = 2 * TAPS * GROUPS  # 1664
PT = GROUPS // 32       # 13
SEL_RANK = 256
SEL_TOPK = 16
WINDOW = 2048
CTX_T = WINDOW // 32    # 64
KV_NT = CTX_T + 1       # 65 (tiles 0..63 circular ring, tile 64 active draft block)
KV_ROWS = KV_NT * 32    # 2080
IS_CAUSAL = False
RMS_EPS = 1e-5
ROPE_THETA = 500000.0
SCALE = HD ** -0.5
OUTPUT_MULT = 0.19611613513818404
SOFTCAP = 20.0

BF16_CKPT = os.environ.get("MUSE_DF2_DIR") or "/mnt/nvme/moatgate/data/models/hf/meta-models/Muse-Glimmer-1.5-30B-assistant@main"
NVFP4_CKPT = os.environ.get("MUSE_DF2_NVFP4_DIR") or "/mnt/nvme/moatgate/data/models/hf/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@main"
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "df2_muse")
CACHE_ROOT = os.environ.get("MUSE_CACHE_DIR") or os.environ.get("MOATGATE_CACHE_DIR") or "/mnt/nvme/muse15-cache"


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


# ---------------------------------------------------------------------------
# Checkpoint Loading (BF16 or NVFP4 -> FP32/BF16 host tensors)
# ---------------------------------------------------------------------------
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _e4m3fn_to_f32_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = s * (man / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_LUT = _e4m3fn_to_f32_lut()


def _dequant_nvfp4_np(packed_u8: np.ndarray, scale_u8: np.ndarray, scale2_f32: float) -> np.ndarray:
    """Dequantize ModelOpt NVFP4 [out, in/2] uint8 + [out, in/16] E4M3 + scalar scale2 -> [out, in] float32."""
    out, half_k = packed_u8.shape
    lo = packed_u8 & 0xF
    hi = (packed_u8 >> 4) & 0xF
    q = np.empty((out, half_k * 2), dtype=np.float32)
    q[:, 0::2] = _E2M1_LUT[lo]
    q[:, 1::2] = _E2M1_LUT[hi]
    sf = _E4M3_LUT[scale_u8] * np.float32(scale2_f32)
    q = q.reshape(out, half_k // 8, 16) * sf[:, :, None]
    return q.reshape(out, half_k * 2)


def load_drafter_ckpt(ckpt_path: str, dtype_out: str = "bf16") -> dict:
    """Load DFlash2 assistant checkpoint (BF16 or NVFP4) into a clean dict of torch tensors."""
    from safetensors import safe_open

    st_path = os.path.join(ckpt_path, "model.safetensors")
    if not os.path.exists(st_path):
        raise FileNotFoundError(st_path)
    out = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
                continue
            t = f.get_tensor(k)
            if t.dtype == torch.uint8 and (k + "_scale") in keys:
                s_raw = f.get_tensor(k + "_scale").view(torch.uint8).numpy()
                s2 = float(f.get_tensor(k + "_scale_2").float().item())
                arr = _dequant_nvfp4_np(t.numpy(), s_raw, s2)
                w = torch.from_numpy(arr)
                out[k] = w.to(torch.bfloat16) if dtype_out == "bf16" else w
            else:
                out[k] = t.to(torch.bfloat16) if (dtype_out == "bf16" and t.is_floating_point()) else t.float()
    return out


# ---------------------------------------------------------------------------
# Exact PyTorch Reference (CPU)
# ---------------------------------------------------------------------------
def cos_sin_torch(positions: torch.Tensor, theta: float = ROPE_THETA, dim: int = HD):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(torch.bfloat16).float(), emb.sin().to(torch.bfloat16).float()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x.float() * cos + rotate_half(x.float()) * sin).to(torch.bfloat16)


def rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(v + eps) * w.float()).to(torch.bfloat16)


def grouped_conv_ref(x: torch.Tensor, delta: torch.Tensor, base_side: torch.Tensor) -> torch.Tensor:
    """Block-local grouped dynamic conv. x [BLOCK, H], delta [BLOCK, 2, GROUPS], base_side [2, H]."""
    m = x.shape[0]
    blocks = x.float().view(m, GROUPS, GS)
    out = torch.zeros((m, GROUPS, GS), dtype=torch.float32)
    for j in range(TAPS):
        coef = base_side[j].float().view(GROUPS, GS) + delta[:, j, :].float().unsqueeze(-1)
        if j == 0:
            xs = blocks
        else:
            xs = torch.zeros_like(blocks)
            xs[j:] = blocks[: m - j]
        out = out + coef * xs
    return out.view(m, H).to(torch.bfloat16)


def transform_unary_ref(values: torch.Tensor, mult: float = OUTPUT_MULT, softcap: float = SOFTCAP) -> torch.Tensor:
    v = values.float()
    if mult != 1.0:
        v = v * mult
    if softcap is not None and softcap > 0.0:
        v = torch.tanh(v / softcap) * softcap
    return v


def selector_scores_ref(
    cand_ids: torch.Tensor,
    raw_vals: torch.Tensor,
    hidden_draft: torch.Tensor,
    anchor: int,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    proj_w: torch.Tensor,
    mult: float = OUTPUT_MULT,
    softcap: float = SOFTCAP,
):
    """Exact Muse-Glimmer DFlash2 candidate selector lattice scores.
    cand_ids: [15, 16] long, raw_vals: [15, 16] f32/bf16, hidden_draft: [15, H] bf16
    Returns (scores [15, 16, 16] f32, tokens [15] list[int], indices [15] list[int]).
    """
    unary = transform_unary_ref(raw_vals, mult, softcap)
    hproj = (hidden_draft.float() @ proj_w.float().T).to(torch.bfloat16).float()
    k = cand_ids.shape[1]
    anc_row = torch.full((1, k), int(anchor), dtype=torch.long)
    pred_ids = torch.cat([anc_row, cand_ids[:-1].long()], dim=0)
    preds = pred_table[pred_ids].float()
    succs = succ_table[cand_ids.long()].float()
    edges = torch.einsum("spr,scr->spc", preds * hproj[:, None, :], succs)
    scores = edges.to(torch.bfloat16).float() + unary[:, None, :]
    idx = [int(torch.argmax(scores[0, 0]))]
    for e in range(1, scores.shape[0]):
        idx.append(int(torch.argmax(scores[e, idx[-1]])))
    tokens = [int(cand_ids[e, idx[e]]) for e in range(scores.shape[0])]
    return scores, tokens, idx


def _sim_bf8(w: torch.Tensor) -> torch.Tensor:
    """Approximate bfloat8_b (shared E8 exp per 32x32 tile + 7-bit mantissa truncation) on CPU."""
    if ttnn is not None:
        return ttnn.to_torch(ttnn.from_torch(w.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT))
    return w.float()


class MuseDF2TorchRef:
    """Exact CPU PyTorch reference for Muse-Glimmer-1.5 DFlash2."""

    def __init__(self, sd: dict, sim_bf8: bool = False):
        self.sd = dict(sd)
        if sim_bf8:
            for k in list(self.sd.keys()):
                if k.endswith("_proj.weight") or k == "fc.weight":
                    self.sd[k] = _sim_bf8(self.sd[k]).to(torch.bfloat16)

    def _lin(self, x: torch.Tensor, key: str) -> torch.Tensor:
        return (x.float() @ self.sd[key].float().T).to(torch.bfloat16)

    def project_ctx(self, taps_cat: torch.Tensor) -> torch.Tensor:
        return rmsnorm_ref(self._lin(taps_cat, "fc.weight"), self.sd["hidden_norm.weight"])

    def build_ctx_kv(self, ctx: torch.Tensor, positions: torch.Tensor):
        cos_c, sin_c = cos_sin_torch(positions)
        k_list, v_list = [], []
        n = ctx.shape[0]
        for l in range(NL):
            p = f"layers.{l}."
            kc = self._lin(ctx, p + "self_attn.k_proj.weight").view(n, NKV, HD)
            kc = rmsnorm_ref(kc.reshape(n * NKV, HD), self.sd[p + "self_attn.k_norm.weight"]).view(n, NKV, HD)
            kc = apply_rope(kc, cos_c.unsqueeze(1), sin_c.unsqueeze(1))
            vc = self._lin(ctx, p + "self_attn.v_proj.weight").view(n, NKV, HD)
            k_list.append(kc)
            v_list.append(vc)
        return k_list, v_list

    def block_fwd(self, embeds: torch.Tensor, k_ctx_list: list, v_ctx_list: list, ctx_pos: int):
        """Run 1 block (embeds [BLOCK, H]) attending to context [0..ctx_pos-1] (sliding window 2048)."""
        sd = self.sd
        m = embeds.shape[0]
        assert m == BLOCK
        win_len = min(ctx_pos, WINDOW)
        block_pos = torch.arange(ctx_pos, ctx_pos + BLOCK)
        cos_b, sin_b = cos_sin_torch(block_pos)
        residual = embeds.to(torch.bfloat16)

        for l in range(NL):
            p = f"layers.{l}."
            h = rmsnorm_ref(residual, sd[p + "input_layernorm.weight"])
            proj = self._lin(h, p + "attention_conv.kernel_projection.weight").view(m, 2, TAPS, GROUPS)
            a_base = sd[p + "attention_conv.base_kernel"]
            h_attn = grouped_conv_ref(h, proj[:, 0], a_base[0])
            a_d1 = proj[:, 1]

            q = self._lin(h_attn, p + "self_attn.q_proj.weight").view(m * NH, HD)
            q = rmsnorm_ref(q, sd[p + "self_attn.q_norm.weight"]).view(m, NH, HD)
            q = apply_rope(q, cos_b.unsqueeze(1), sin_b.unsqueeze(1))

            kb = self._lin(h_attn, p + "self_attn.k_proj.weight").view(m * NKV, HD)
            kb = rmsnorm_ref(kb, sd[p + "self_attn.k_norm.weight"]).view(m, NKV, HD)
            kb = apply_rope(kb, cos_b.unsqueeze(1), sin_b.unsqueeze(1))
            vb = self._lin(h_attn, p + "self_attn.v_proj.weight").view(m, NKV, HD)

            if win_len > 0:
                kc = k_ctx_list[l][-win_len:]
                vc = v_ctx_list[l][-win_len:]
                kk = torch.cat([kc, kb], dim=0).float()
                vv = torch.cat([vc, vb], dim=0).float()
            else:
                kk = kb.float()
                vv = vb.float()

            kk = kk.repeat_interleave(G_FULL, dim=1)
            vv = vv.repeat_interleave(G_FULL, dim=1)
            scores = torch.einsum("ihd,jhd->hij", q.float(), kk) * SCALE
            # Bidirectional within block AND attends to all window context tokens -> NO mask!
            probs = torch.softmax(scores, dim=-1)
            attn_pre = torch.einsum("hij,jhd->ihd", probs, vv).reshape(m, NH * HD).to(torch.bfloat16)
            attn = self._lin(attn_pre, p + "self_attn.o_proj.weight")

            residual = (grouped_conv_ref(attn, a_d1, a_base[1]).float() + residual.float()).to(torch.bfloat16)
            h = rmsnorm_ref(residual, sd[p + "post_attention_layernorm.weight"])

            mproj = self._lin(h, p + "mlp_conv.kernel_projection.weight").view(m, 2, TAPS, GROUPS)
            m_base = sd[p + "mlp_conv.base_kernel"]
            h_mlp = grouped_conv_ref(h, mproj[:, 0], m_base[0])
            m_d1 = mproj[:, 1]

            gate = self._lin(h_mlp, p + "mlp.gate_proj.weight")
            up = self._lin(h_mlp, p + "mlp.up_proj.weight")
            act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
            mlp_out = self._lin(act, p + "mlp.down_proj.weight")

            residual = (grouped_conv_ref(mlp_out, m_d1, m_base[1]).float() + residual.float()).to(torch.bfloat16)

        return rmsnorm_ref(residual, sd["norm.weight"])

    def select(self, hidden: torch.Tensor, cand_ids: torch.Tensor, raw_vals: torch.Tensor, anchor: int):
        return selector_scores_ref(
            cand_ids,
            raw_vals,
            hidden[1:BLOCK],
            anchor,
            self.sd["candidate_selector.predecessor_codebook"],
            self.sd["candidate_selector.successor_codebook"],
            self.sd["candidate_selector.hidden_projection.weight"],
        )


# ---------------------------------------------------------------------------
# Harvesting-safe 104-core Geometry (10 rows: 9x11 + 1x5 inside Blackhole 11x10)
# ---------------------------------------------------------------------------
_GEOM104_CACHE = {}


def _df2_geom104(dev):
    key = id(dev)
    cached = _GEOM104_CACHE.get(key)
    if cached is not None:
        return cached

    gsz = dev.compute_with_storage_grid_size()
    if gsz.x < 11 or gsz.y < 10:
        raise RuntimeError(f"df2_muse 104-core kernels require >= 11x10 grid, got {gsz.x}x{gsz.y}")

    w_crs = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
        ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(4, 9)),
    ])
    nc = 104
    pw = []
    log_xy = []
    for cid in range(nc):
        if cid < 99:
            lx, ly = cid % 11, cid // 11
            rlen = 11
        else:
            lx, ly = cid - 99, 9
            rlen = 5
        log_xy.append((lx, ly, rlen))
        pw.append(dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly)))

    pset = {(p.x, p.y) for p in pw}
    rt = pw[0]
    # Build minimal disjoint physical rectangles covering exactly pset (harvesting-safe!)
    cols_by_x = {}
    for x, y in pset:
        cols_by_x.setdefault(x, []).append(y)
    # Split each x column into contiguous y segments
    col_segs = {}
    for x, ys in cols_by_x.items():
        ys.sort()
        segs = []
        for y in ys:
            if segs and y == segs[-1][1] + 1:
                segs[-1][1] = y
            else:
                segs.append([y, y])
        col_segs[x] = [tuple(s) for s in segs]
    # Group contiguous x columns that share the exact same (ya, yb) segment
    seg_x = {}
    for x in sorted(col_segs):
        for seg in col_segs[x]:
            seg_x.setdefault(seg, []).append(x)
    rects = []
    for (ya, yb), xs in seg_x.items():
        runs = []
        for x in sorted(xs):
            if runs and x == runs[-1][1] + 1:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        for xa, xb in runs:
            cnt = (xb - xa + 1) * (yb - ya + 1)
            has_rt = (xa <= rt.x <= xb) and (ya <= rt.y <= yb)
            nd = cnt - (1 if has_rt else 0)
            rects.append((xa, ya, xb, yb, nd))
    cover = {(x, y) for (xa, ya, xb, yb, _) in rects for x in range(xa, xb + 1) for y in range(ya, yb + 1)}
    if cover != pset or len(rects) > 4:
        raise RuntimeError(f"Physical mcast rect mismatch: rects={rects} cover={len(cover)} pset={len(pset)}")
    rect_args = [len(rects)]
    for r in rects:
        rect_args.extend(r)

    rta_dm = []
    rta_cmp = []
    for cid in range(nc):
        lx, ly, rlen = log_xy[cid]
        rl_cid = (ly * 11) if ly < 9 else 99
        rl_p = pw[rl_cid]
        cc = ttnn.CoreCoord(lx, ly)
        rta_dm.append((cc, [cid, rl_p.x, rl_p.y, lx, ly, rlen]))
        rta_cmp.append((cc, [cid, lx, rlen]))

    geom = (w_crs, pw, rect_args, rta_dm, rta_cmp)
    _GEOM104_CACHE[key] = geom
    return geom


def _make_mcfg(grid_x, grid_y, k_t, n_t, m_t, per_core_m=1, per_core_n=None, in0_bw=None):
    """Build MatmulMultiCoreReuseMultiCast1DProgramConfig safely for Blackhole 11x10."""
    if per_core_n is None:
        ncores = min(grid_x * grid_y, n_t)
        per_core_n = math.ceil(n_t / ncores)
    if in0_bw is None:
        in0_bw = 4 if (k_t % 4 == 0) else (2 if (k_t % 2 == 0) else 1)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid_x, grid_y),
        in0_block_w=in0_bw,
        out_subblock_h=1,
        out_subblock_w=min(4, per_core_n),
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def _pack_base_pk(base_side: torch.Tensor) -> torch.Tensor:
    """[2, H] bf16 -> [1, 1, HT, 64] bf16 RM (128 B/row matching bcast_base_pk)."""
    return base_side.to(torch.bfloat16).view(2, HT, 32).permute(1, 0, 2).reshape(1, 1, HT, 64).contiguous()


def _load_or_cache_bf8(dev, cache_dir, name, host_tensor, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b):
    """Upload tensor (strictly bfloat8_b for linears!) with disk tensorbin caching."""
    os.makedirs(cache_dir, exist_ok=True)
    fn = os.path.join(cache_dir, f"{name}.tensorbin")
    if os.path.exists(fn):
        return ttnn.load_tensor(fn, device=dev)
    t_host = ttnn.from_torch(host_tensor.contiguous(), dtype=dtype, layout=layout)
    ttnn.dump_tensor(fn, t_host)
    return t_host.to(dev, ttnn.DRAM_MEMORY_CONFIG)


# ---------------------------------------------------------------------------
# On-Device Muse-Glimmer-1.5 DFlash2 Drafter
# ---------------------------------------------------------------------------
class MuseDF2:
    def __init__(
        self,
        dev,
        ckpt_path: str = BF16_CKPT,
        tp: int = 1,
        rank: int = 0,
        max_streams: int = 8,
        use_cache: bool = True,
        cache_dir: str = None,
        math_fidelity: str = None,
        all_reduce_fn=None,
        all_gather_fc_fn=None,
    ):
        assert tp in (1, 2, 4), f"tp must be 1, 2, or 4, got {tp}"
        assert 0 <= rank < tp, f"rank {rank} out of range for tp={tp}"
        assert max_streams in (1, 2, 4, 6, 8, 12, 16), f"max_streams must be in (1,2,4,6,8,12,16), got {max_streams}"
        self.dev = dev
        self.tp = tp
        self.rank = rank
        self.max_streams = max_streams
        self.nh_loc = NH // tp
        self.nkv_loc = NKV // tp
        self.ff_loc = FF // tp
        self.h_fc_loc = H // tp
        self.q_dim = self.nh_loc * HD
        self.kv_dim = self.nkv_loc * HD
        self.qkv_dim = self.q_dim + 2 * self.kv_dim
        self.all_reduce_fn = all_reduce_fn
        self.all_gather_fc_fn = all_gather_fc_fn
        self.use_cache = use_cache
        self._num_devs = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
        self.is_mesh = self._num_devs > 1
        if self.is_mesh and self.all_reduce_fn is None:
            from muse_ccl import MuseCCL
            self._ccl = MuseCCL(dev, self._num_devs)
            self.all_reduce_fn = self._ccl.all_reduce
        else:
            self._ccl = None
        if self.is_mesh and self.all_gather_fc_fn is None:
            topo = ttnn.Topology.Linear
            self.all_gather_fc_fn = lambda x, _t=topo: ttnn.all_gather(x, dim=-1, num_links=2, topology=_t)

        fid_name = math_fidelity or os.environ.get("MUSE_DF2_FID", "HiFi2")
        self.fid = getattr(ttnn.MathFidelity, fid_name)
        fp32_acc = os.environ.get("MUSE_DF2_FP32_ACC", "1") == "1"
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=self.fid,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=True,
        )
        def _mk_cc_fp32(utd_cbs=(), fid=ttnn.MathFidelity.HiFi4):
            cc_ = ttnn.ComputeConfigDescriptor(
                math_fidelity=fid,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            )
            if utd_cbs:
                utd = [ttnn.UnpackToDestMode.Default] * 64
                for _ci in utd_cbs:
                    utd[_ci] = ttnn.UnpackToDestMode.UnpackToDestFp32
                cc_.unpack_to_dest_mode = utd
            return cc_

        self.cc_rmsn = _mk_cc_fp32((5, 7, 9, 10), ttnn.MathFidelity.HiFi4)
        self.cc_gconv_rmsn = _mk_cc_fp32((13, 15, 18, 19), ttnn.MathFidelity.HiFi4)
        self.cc_gconv = _mk_cc_fp32((), ttnn.MathFidelity.HiFi4)
        self.cc_sdpa = _mk_cc_fp32((), ttnn.MathFidelity.HiFi2)
        self.cc_qkv = _mk_cc_fp32((), ttnn.MathFidelity.HiFi4)
        self.cc_walk = _mk_cc_fp32((), ttnn.MathFidelity.HiFi4)

        # Geometry
        gsz = dev.compute_with_storage_grid_size()
        self.grid_x, self.grid_y = gsz.x, gsz.y
        self.n_cores = gsz.x * gsz.y
        self._geom104 = _df2_geom104(dev)
        self._inv_h_bits = _f32_bits(1.0 / H)
        self._eps_bits = _f32_bits(RMS_EPS)
        self._scale_bits = _f32_bits(SCALE)
        self._mult_bits = _f32_bits(OUTPUT_MULT)
        self._cap_bits = _f32_bits(SOFTCAP)
        self._invcap_bits = _f32_bits(1.0 / SOFTCAP)

        # Precompute RoPE table up to 65536 (dynamically extended if needed)
        self._cos_tab, self._sin_tab = cos_sin_torch(torch.arange(65536))

        # CB caches
        self._gconv_rmsn_cbs = {}
        self._gconv_cbs = {}
        self._swiglu_cbs = None
        self._rmsn_cbs = None
        self._qkv_cbs = None
        self._sdpa_cbs = None
        self._sdpa_sk_cbs = {}
        self._walk_cbs = None

        # Preload weights (strictly bfloat8_b for ALL linear layers!)
        tag = "nvfp4" if "NVFP4" in ckpt_path else "bf16"
        cache_root = (
            cache_dir
            or os.environ.get("MUSE_CACHE_DIR")
            or os.environ.get("MOATGATE_CACHE_DIR")
            or CACHE_ROOT
        )
        self.cache_dir = os.path.join(cache_root, f"df2_bf8_tp{tp}", f"{tag}_r{rank}")
        self._load_weights(ckpt_path, tag)

        # Allocate KV ring buffers: [buf_streams, nkv_loc, 65*32, 128] bf16 TILE
        # Note: qkv_rope writes 2 streams per 32-row tile (b_pad >= 2), so allocate >= 2 slots even for max_streams=1!
        self.buf_streams = max(2, max_streams)
        self.k_buf = []
        self.v_buf = []
        zeros_kv = torch.zeros((self.buf_streams, self.nkv_loc, KV_ROWS, HD), dtype=torch.bfloat16)
        _rep = ttnn.ReplicateTensorToMesh(dev) if self.is_mesh else None
        _rep_kw = {"mesh_mapper": _rep} if _rep is not None else {}
        for _ in range(NL):
            self.k_buf.append(ttnn.from_torch(zeros_kv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw))
            self.v_buf.append(ttnn.from_torch(zeros_kv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw))
        # Host mirror per stream for zero-recompute save_kv_ckpt / restore_kv_ckpt
        # (On MeshDevice, stores ALL NKV=8 heads and shards dim=1 across ranks on flush!)
        nkv_host = NKV if self.is_mesh else self.nkv_loc
        self.k_host = [torch.zeros((NL, nkv_host, WINDOW, HD), dtype=torch.bfloat16) for _ in range(self.buf_streams)]
        self.v_host = [torch.zeros((NL, nkv_host, WINDOW, HD), dtype=torch.bfloat16) for _ in range(self.buf_streams)]
        self.pos = [0] * self.buf_streams

        # Persistent per-step device metadata buffers (for trace safety)
        self._ls_host = torch.zeros((1, 1, 1, 64), dtype=torch.int32)
        self._ls_d = ttnn.from_torch(self._ls_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw)
        self._anc_host = torch.zeros((1, 1, 1, 64), dtype=torch.int32)
        self._anc_d = ttnn.from_torch(self._anc_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw)
        self._cos_d = {}
        self._sin_d = {}
        self._traces = {}
        self._mm_cfg_cache = {}

    def _w(self, name, tensor_fn, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, shard_dim=None):
        if self.is_mesh:
            t_torch = tensor_fn()
            mapper = ttnn.ShardTensorToMesh(self.dev, dim=shard_dim) if shard_dim is not None else ttnn.ReplicateTensorToMesh(self.dev)
            return ttnn.from_torch(t_torch.contiguous(), dtype=dtype, layout=layout, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)
        fn = os.path.join(self.cache_dir, f"{name}.tensorbin")
        if self.use_cache and os.path.exists(fn):
            return ttnn.load_tensor(fn, device=self.dev)
        t_torch = tensor_fn()
        if self.use_cache:
            os.makedirs(self.cache_dir, exist_ok=True)
            t_host = ttnn.from_torch(t_torch.contiguous(), dtype=dtype, layout=layout)
            ttnn.dump_tensor(fn, t_host)
            return t_host.to(self.dev, ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.from_torch(t_torch.contiguous(), dtype=dtype, layout=layout, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _load_weights(self, ckpt_path: str, tag: str):
        t0 = time.time()
        all_cached = (not self.is_mesh) and self.use_cache and os.path.exists(os.path.join(self.cache_dir, "_COMPLETE"))
        if (not self.is_mesh) and self.use_cache and not all_cached:
            print(f"[MuseDF2] packing df2_bf8_tp{self.tp} tensorbin cache into {self.cache_dir} from {ckpt_path}...", flush=True)
        sd = None if all_cached else load_drafter_ckpt(ckpt_path, dtype_out="bf16")
        tp, rk = self.tp, self.rank
        q0, q1 = rk * self.q_dim, (rk + 1) * self.q_dim
        k0, k1 = rk * self.kv_dim, (rk + 1) * self.kv_dim
        f0, f1 = rk * self.ff_loc, (rk + 1) * self.ff_loc
        fc0, fc1 = rk * self.h_fc_loc, (rk + 1) * self.h_fc_loc

        BF8 = ttnn.bfloat8_b
        BF16 = ttnn.bfloat16
        TILE = ttnn.TILE_LAYOUT
        RM = ttnn.ROW_MAJOR_LAYOUT

        # fc: column-parallel [33280, H // tp] strictly BF8
        if self.is_mesh:
            self.fc_w = self._w("fc_w", lambda: sd["fc.weight"].T.contiguous(), BF8, TILE, shard_dim=1)
        else:
            self.fc_w = self._w("fc_w", lambda: sd["fc.weight"][fc0:fc1, :].T.contiguous(), BF8, TILE)
        self.hidden_norm_w = self._w("hidden_norm_w", lambda: sd["hidden_norm.weight"].view(1, 1, 1, H).expand(1, 1, 32, H).contiguous(), BF16, TILE)
        self.norm_w = self._w("norm_w", lambda: sd["norm.weight"].view(1, 1, 1, H).expand(1, 1, 32, H).contiguous(), BF16, TILE)

        # Candidate selector: linear projection BF8, codebooks BF16 RM
        self.sel_hp_w = self._w("sel_hp_w", lambda: sd["candidate_selector.hidden_projection.weight"].T.contiguous(), BF8, TILE)
        self.sel_pred = self._w("sel_pred", lambda: sd["candidate_selector.predecessor_codebook"].contiguous(), BF16, RM)
        self.sel_succ = self._w("sel_succ", lambda: sd["candidate_selector.successor_codebook"].contiguous(), BF16, RM)

        def _mk_qkv(p):
            if not self.is_mesh:
                return torch.cat([
                    sd[p + "self_attn.q_proj.weight"][q0:q1, :],
                    sd[p + "self_attn.k_proj.weight"][k0:k1, :],
                    sd[p + "self_attn.v_proj.weight"][k0:k1, :],
                ], dim=0).T.contiguous()
            parts = []
            for r in range(tp):
                parts.append(torch.cat([
                    sd[p + "self_attn.q_proj.weight"][r * self.q_dim : (r + 1) * self.q_dim, :],
                    sd[p + "self_attn.k_proj.weight"][r * self.kv_dim : (r + 1) * self.kv_dim, :],
                    sd[p + "self_attn.v_proj.weight"][r * self.kv_dim : (r + 1) * self.kv_dim, :],
                ], dim=0).T)
            return torch.cat(parts, dim=1).contiguous()

        def _mk_gu(p):
            if not self.is_mesh:
                return torch.cat([
                    sd[p + "mlp.gate_proj.weight"][f0:f1, :],
                    sd[p + "mlp.up_proj.weight"][f0:f1, :],
                ], dim=0).T.contiguous()
            parts = []
            for r in range(tp):
                parts.append(torch.cat([
                    sd[p + "mlp.gate_proj.weight"][r * self.ff_loc : (r + 1) * self.ff_loc, :],
                    sd[p + "mlp.up_proj.weight"][r * self.ff_loc : (r + 1) * self.ff_loc, :],
                ], dim=0).T)
            return torch.cat(parts, dim=1).contiguous()

        self.layers = []
        for l in range(NL):
            p = f"layers.{l}."
            lay = {
                "in_nw": self._w(f"L{l}_in_nw", lambda p=p: sd[p + "input_layernorm.weight"].view(1, 1, 1, H).expand(1, 1, 32, H).contiguous(), BF16, TILE),
                "post_nw": self._w(f"L{l}_post_nw", lambda p=p: sd[p + "post_attention_layernorm.weight"].view(1, 1, 1, H).expand(1, 1, 32, H).contiguous(), BF16, TILE),
                "q_nw": self._w(f"L{l}_q_nw", lambda p=p: sd[p + "self_attn.q_norm.weight"].view(1, 1, 1, HD).expand(1, 1, 32, HD).contiguous(), BF16, TILE),
                "k_nw": self._w(f"L{l}_k_nw", lambda p=p: sd[p + "self_attn.k_norm.weight"].view(1, 1, 1, HD).expand(1, 1, 32, HD).contiguous(), BF16, TILE),
                "a_b0": self._w(f"L{l}_a_b0", lambda p=p: _pack_base_pk(sd[p + "attention_conv.base_kernel"][0]), BF16, RM),
                "a_b1": self._w(f"L{l}_a_b1", lambda p=p: _pack_base_pk(sd[p + "attention_conv.base_kernel"][1]), BF16, RM),
                "m_b0": self._w(f"L{l}_m_b0", lambda p=p: _pack_base_pk(sd[p + "mlp_conv.base_kernel"][0]), BF16, RM),
                "m_b1": self._w(f"L{l}_m_b1", lambda p=p: _pack_base_pk(sd[p + "mlp_conv.base_kernel"][1]), BF16, RM),
                "a_kp": self._w(f"L{l}_a_kp", lambda p=p: sd[p + "attention_conv.kernel_projection.weight"].T.contiguous(), BF8, TILE),
                "m_kp": self._w(f"L{l}_m_kp", lambda p=p: sd[p + "mlp_conv.kernel_projection.weight"].T.contiguous(), BF8, TILE),
                "qkv_w": self._w(f"L{l}_qkv_w", lambda p=p: _mk_qkv(p), BF8, TILE, shard_dim=1 if self.is_mesh else None),
                "o_w": self._w(f"L{l}_o_w", lambda p=p: (sd[p + "self_attn.o_proj.weight"] if self.is_mesh else sd[p + "self_attn.o_proj.weight"][:, q0:q1]).T.contiguous(), BF8, TILE, shard_dim=0 if self.is_mesh else None),
                "gu_w": self._w(f"L{l}_gu_w", lambda p=p: _mk_gu(p), BF8, TILE, shard_dim=1 if self.is_mesh else None),
                "dn_w": self._w(f"L{l}_dn_w", lambda p=p: (sd[p + "mlp.down_proj.weight"] if self.is_mesh else sd[p + "mlp.down_proj.weight"][:, f0:f1]).T.contiguous(), BF8, TILE, shard_dim=0 if self.is_mesh else None),
                "k_w_host": None,
                "v_w_host": None,
                "kn_host": None,
            }
            if sd is not None and not self.is_mesh:
                lay["k_w_host"] = sd[p + "self_attn.k_proj.weight"][k0:k1, :].float()
                lay["v_w_host"] = sd[p + "self_attn.v_proj.weight"][k0:k1, :].float()
                lay["kn_host"] = sd[p + "self_attn.k_norm.weight"].float()
            self.layers.append(lay)

        if (not self.is_mesh) and self.use_cache and not all_cached:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(os.path.join(self.cache_dir, "_COMPLETE"), "w") as f:
                f.write(f"ckpt={ckpt_path} tag={tag} tp={tp} rank={rk} bf8_linears=1\n")

        self.ckpt_path = ckpt_path
        self.load_ms = (time.time() - t0) * 1000.0
        # Keep cpu ref helper for ctx append (lazy-loaded if cache hit)
        self._ctx_cpu = None

    def _ensure_ctx_cpu(self):
        if self._ctx_cpu is not None:
            return self._ctx_cpu
        sd = load_drafter_ckpt(self.ckpt_path, dtype_out="bf16")
        self._ctx_cpu = MuseDF2TorchRef(sd, sim_bf8=True)
        return self._ctx_cpu

    # -----------------------------------------------------------------------
    # Custom kernel launchers (104-core gconv/rmsn, qkv_rope, bidirectional SDPA, walk)
    # -----------------------------------------------------------------------
    def _cb(self, crs, idx, n, ps=2048, fmt=None):
        fmt = ttnn.bfloat16 if fmt is None else fmt
        return ttnn.CBDescriptor(
            total_size=n * ps,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
        )

    def _kd(self, src, crs, cta, rt, cra, cfg, dfs=None):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=cra,
            defines=dfs or [],
            config=cfg,
        )

    def rmsn(self, x, norm_w):
        """104-core 2-tile/core 23-bit IEEE FP32 RMSNorm (H=6656, M=32*NT_M)."""
        M = int(x.shape[2])
        nt_m = M // 32
        w_crs, pw, rect_args, rta_dm, rta_cmp = self._geom104
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        if self._rmsn_cbs is None:
            F32 = ttnn.float32
            self._rmsn_cbs = [
                self._cb(w_crs, 0, 2), self._cb(w_crs, 1, 2),
                self._cb(w_crs, 4, 2, 4096, F32),
                self._cb(w_crs, 5, 22, 4096, F32),
                self._cb(w_crs, 6, 2, 4096, F32),
                self._cb(w_crs, 7, 20, 4096, F32),
                self._cb(w_crs, 8, 2, 4096, F32),
                self._cb(w_crs, 9, 2, 4096, F32),
                self._cb(w_crs, 10, 4, 4096, F32),
                self._cb(w_crs, 16, 2),
            ]
        acc = [v for t in (x, norm_w, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [x.buffer_address(), norm_w.buffer_address(), out.buffer_address(), pw[0].x, pw[0].y] + list(rect_args)
        kernels = [
            self._kd("df2_muse_rmsn_dm.cpp", w_crs, [0, nt_m] + acc, rta_dm, cra, ttnn.ReaderConfigDescriptor()),
            self._kd("df2_muse_rmsn_dm.cpp", w_crs, [1, nt_m] + acc, rta_dm, cra, ttnn.WriterConfigDescriptor()),
            self._kd("df2_muse_rmsn_compute.cpp", w_crs, [nt_m, self._inv_h_bits, self._eps_bits], rta_cmp, [], self.cc_rmsn),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=w_crs, initial_value=0) for i in range(3)]
        ttnn.generic_op([x, norm_w, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._rmsn_cbs))
        return out

    def gconv(self, x, proj, base_pk, side=0, res=None):
        """104-core 2-tile/core grouped dynamic conv (H=6656, BLOCK=16)."""
        M = int(x.shape[2])
        nt_m = M // 32
        has_res = 1 if res is not None else 0
        w_crs = self._geom104[0]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        cbs = self._gconv_cbs.get(has_res)
        if cbs is None:
            cbs = [
                self._cb(w_crs, 0, 2), self._cb(w_crs, 1, 2),
                self._cb(w_crs, 2, 2), self._cb(w_crs, 3, 2),
                self._cb(w_crs, 4, 2), self._cb(w_crs, 5, 2),
                self._cb(w_crs, 7, 1, 2560),
                self._cb(w_crs, 16, 2),
            ]
            if has_res:
                cbs.append(self._cb(w_crs, 6, 2))
            self._gconv_cbs[has_res] = cbs
        res_use = res if has_res else x
        acc = [v for t in (x, proj, base_pk, res_use, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [x.buffer_address(), proj.buffer_address(), base_pk.buffer_address(), res_use.buffer_address(), out.buffer_address()]
        rta = [(ttnn.CoreCoord(cid % 11, cid // 11) if cid < 99 else ttnn.CoreCoord(cid - 99, 9), [cid]) for cid in range(104)]
        gdefs = [("DF2_BLOCK_SZ", f"{BLOCK}u"), ("DF2_HT", f"{HT}u"), ("DF2_PT", f"{PT}u")]
        kernels = [
            self._kd("df2_muse_gconv_dm.cpp", w_crs, [0, side, has_res, nt_m] + acc, rta, cra, ttnn.ReaderConfigDescriptor(), gdefs),
            self._kd("df2_muse_gconv_dm.cpp", w_crs, [1, side, has_res, nt_m] + acc, rta, cra, ttnn.WriterConfigDescriptor(), gdefs),
            self._kd("df2_muse_gconv_compute.cpp", w_crs, [has_res, nt_m], [], [], self.cc_gconv, gdefs),
        ]
        io = [x, proj, base_pk, out] + ([res] if has_res else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def gconv_rmsn(self, x, proj, base_pk, norm_w, side=1, res=None, write_res=True):
        """104-core 2-tile/core fused GroupedConv + [ResAdd] + 23-bit IEEE FP32 RMSNorm."""
        M = int(x.shape[2])
        nt_m = M // 32
        has_res = 1 if res is not None else 0
        w_res = 1 if write_res else 0
        w_crs, pw, rect_args, rta_dm, rta_cmp = self._geom104
        h_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        res_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG) if w_res else None
        key = (has_res, w_res)
        cbs = self._gconv_rmsn_cbs.get(key)
        if cbs is None:
            F32 = ttnn.float32
            cbs = [
                self._cb(w_crs, 0, 2), self._cb(w_crs, 1, 2),
                self._cb(w_crs, 2, 2), self._cb(w_crs, 3, 2),
                self._cb(w_crs, 4, 2), self._cb(w_crs, 5, 2),
                self._cb(w_crs, 7, 1, 2560), self._cb(w_crs, 8, 2),
                self._cb(w_crs, 10, 4),
                self._cb(w_crs, 12, 2, 4096, F32),
                self._cb(w_crs, 13, 22, 4096, F32),
                self._cb(w_crs, 14, 2, 4096, F32),
                self._cb(w_crs, 15, 20, 4096, F32),
                self._cb(w_crs, 17, 2, 4096, F32),
                self._cb(w_crs, 18, 2, 4096, F32),
                self._cb(w_crs, 19, 4, 4096, F32),
                self._cb(w_crs, 20, 2),
            ]
            if has_res:
                cbs.append(self._cb(w_crs, 6, 2))
            if w_res:
                cbs.append(self._cb(w_crs, 16, 2))
            self._gconv_rmsn_cbs[key] = cbs
        res_use = res if has_res else x
        ro_use = res_out if w_res else h_out
        acc = [v for t in (x, proj, base_pk, res_use, norm_w, ro_use, h_out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [
            x.buffer_address(), proj.buffer_address(), base_pk.buffer_address(),
            res_use.buffer_address(), norm_w.buffer_address(), ro_use.buffer_address(), h_out.buffer_address(),
            pw[0].x, pw[0].y,
        ] + list(rect_args)
        gdefs = [("DF2_BLOCK_SZ", f"{BLOCK}u"), ("DF2_HT", f"{HT}u"), ("DF2_PT", f"{PT}u")]
        ct = [side, has_res, w_res, nt_m] + acc
        kernels = [
            self._kd("df2_muse_gconv_rmsn_dm.cpp", w_crs, [0] + ct, rta_dm, cra, ttnn.ReaderConfigDescriptor(), gdefs),
            self._kd("df2_muse_gconv_rmsn_dm.cpp", w_crs, [1] + ct, rta_dm, cra, ttnn.WriterConfigDescriptor(), gdefs),
            self._kd("df2_muse_gconv_rmsn_compute.cpp", w_crs, [has_res, w_res, nt_m, self._inv_h_bits, self._eps_bits], rta_cmp, [], self.cc_gconv_rmsn, gdefs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=w_crs, initial_value=0) for i in range(3)]
        io = [x, proj, base_pk, norm_w, h_out] + ([res] if has_res else []) + ([res_out] if w_res else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return h_out, res_out

    def swiglu(self, gu):
        """1-op fused FP32 silu(gate) * up across up to 104 cores."""
        M = int(gu.shape[2])
        nt_m = M // 32
        ff_t = self.ff_loc // 32
        nc = min(104, ff_t)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, self.ff_loc]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        # Partition [0..ff_t) across nc cores in contiguous logical ranges
        w_crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(4, 9)),
        ]) if nc == 104 else ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nc - 1, 0))])
        if self._swiglu_cbs is None or self._swiglu_cbs[0] != nc:
            self._swiglu_cbs = (nc, [self._cb(w_crs, 0, 2), self._cb(w_crs, 1, 2), self._cb(w_crs, 16, 2)])
        cbs = self._swiglu_cbs[1]
        base, rem = divmod(ff_t, nc)
        rta_dm, rta_cmp = [], []
        cur = 0
        for cid in range(nc):
            cnt = base + (1 if cid < rem else 0)
            cc = ttnn.CoreCoord(cid % 11, cid // 11) if cid < 99 else ttnn.CoreCoord(cid - 99, 9)
            rta_dm.append((cc, [cur, cnt]))
            rta_cmp.append((cc, [cnt]))
            cur += cnt
        acc = [v for t in (gu, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [gu.buffer_address(), out.buffer_address()]
        dfs = [("DF2_SWIGLU_MODE", "1")]
        kernels = [
            self._kd("df2_muse_gconv_dm.cpp", w_crs, [0, nt_m, ff_t] + acc, rta_dm, cra, ttnn.ReaderConfigDescriptor(), dfs),
            self._kd("df2_muse_gconv_dm.cpp", w_crs, [1, nt_m, ff_t] + acc, rta_dm, cra, ttnn.WriterConfigDescriptor(), dfs),
            self._kd("df2_muse_gconv_compute.cpp", w_crs, [nt_m], rta_cmp, [], self.cc_gconv, dfs),
        ]
        ttnn.generic_op([gu, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def _cores_rect(self, n):
        ranges = []
        rows, rem = divmod(n, self.grid_x)
        if rows > 0:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.grid_x - 1, rows - 1)))
        if rem > 0:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows), ttnn.CoreCoord(rem - 1, rows)))
        coords = [ttnn.CoreCoord(i % self.grid_x, i // self.grid_x) for i in range(n)]
        return ttnn.CoreRangeSet(ranges), coords

    def qkv_rope(self, qkv, cos_t, sin_t, q_nw, k_nw, k_buf, v_buf, b_active):
        """Fused Q/K RMSNorm + HD=128 HF RoPE + KV-tail scatter into tile 64 of k_buf/v_buf."""
        M = int(qkv.shape[2])
        nt_m = M // 32
        b_pad = nt_m * 2
        q_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([b_pad, self.nh_loc, 32, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        nc = self.nh_loc + 2 * self.nkv_loc
        crs, coords = self._cores_rect(nc)
        if self._qkv_cbs is None:
            F32 = ttnn.float32
            self._qkv_cbs = [
                self._cb(crs, 0, 8), self._cb(crs, 1, 8), self._cb(crs, 2, 8),
                self._cb(crs, 3, 4), self._cb(crs, 4, 1), self._cb(crs, 5, 8),
                self._cb(crs, 6, 4),
                self._cb(crs, 12, 4, 4096, F32), self._cb(crs, 13, 1, 4096, F32),
                self._cb(crs, 14, 4, 4096, F32), self._cb(crs, 15, 4, 4096, F32),
                self._cb(crs, 16, 8), self._cb(crs, 17, 4, 4096, F32), self._cb(crs, 18, 4, 4096, F32),
            ]
        acc = [v for t in (qkv, cos_t, sin_t, q_nw, k_nw, q_dr, k_buf, v_buf) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [qkv.buffer_address(), cos_t.buffer_address(), sin_t.buffer_address(), q_nw.buffer_address(), k_nw.buffer_address(), q_dr.buffer_address(), k_buf.buffer_address(), v_buf.buffer_address()]
        rta = [(coords[i], [i]) for i in range(nc)]
        dfs = [("DF2_BLOCK_SZ", f"{BLOCK}u"), ("DF2_NH", f"{self.nh_loc}u"), ("DF2_NKV", f"{self.nkv_loc}u")]
        ct_dm = [KV_NT, nt_m] + acc
        kernels = [
            self._kd("df2_qkv_rope_batch_dm.cpp", crs, [0] + ct_dm, rta, cra, ttnn.ReaderConfigDescriptor(), dfs),
            self._kd("df2_qkv_rope_batch_dm.cpp", crs, [1] + ct_dm, rta, cra, ttnn.WriterConfigDescriptor(), dfs),
            self._kd("df2_qkv_rope_batch_compute.cpp", crs, [self._eps_bits, self.nh_loc + self.nkv_loc, nt_m], rta, [], self.cc_qkv, dfs),
        ]
        ttnn.generic_op([qkv, cos_t, sin_t, q_nw, k_nw, q_dr, k_buf, v_buf], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=self._qkv_cbs))
        return q_dr

    def sdpa(self, q_dr, k_buf, v_buf, ls_d, b_active):
        """Bidirectional GQA FlashAttention (G=2 per item, BLOCK=16, window=2048 ring, auto Split-K SK=4/2/1)."""
        M_pad = int(q_dr.shape[0]) * BLOCK
        n_work = b_active * self.nkv_loc * 2
        use_sk = os.environ.get("MUSE_DF2_SDPA_SK", "1") == "1"
        sk = 4 if (use_sk and n_work * 4 <= self.n_cores) else (2 if (use_sk and n_work * 2 <= self.n_cores) else 1)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M_pad, self.q_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        if sk > 1:
            nc = n_work * sk
            crs, coords = self._cores_rect(nc)
            key = (nc, sk)
            cbs = self._sdpa_sk_cbs.get(key)
            if cbs is None:
                U32 = ttnn.uint32
                cbs = [
                    self._cb(crs, 0, 4),                   # cb_q
                    self._cb(crs, 1, 4),                   # cb_q_sc
                    self._cb(crs, 2, 16),                  # cb_k
                    self._cb(crs, 3, 16),                  # cb_v
                    self._cb(crs, 4, 4),                   # cb_mask
                    self._cb(crs, 5, 1),                   # cb_zero
                    self._cb(crs, 6, 2, 64, U32),          # cb_ctl
                    self._cb(crs, 7, 2, 64, U32),          # cb_meta
                    self._cb(crs, 8, 1, 128, U32),         # cb_ls
                    self._cb(crs, 16, 2),                  # cb_p
                    self._cb(crs, 17, 1),                  # cb_m0
                    self._cb(crs, 18, 1),                  # cb_m1
                    self._cb(crs, 19, 1),                  # cb_l0
                    self._cb(crs, 20, 1),                  # cb_l1
                    self._cb(crs, 21, 1),                  # cb_alpha
                    self._cb(crs, 22, 4),                  # cb_o0
                    self._cb(crs, 23, 4),                  # cb_o1
                    self._cb(crs, 24, 6),                  # cb_part_out
                    self._cb(crs, 25, (sk - 1) * 6),       # cb_sk_in
                    self._cb(crs, 26, 4),                  # cb_out
                    self._cb(crs, 27, 1),                  # cb_ac
                    self._cb(crs, 28, 1),                  # cb_as
                ]
                self._sdpa_sk_cbs[key] = cbs
            acc = [v for t in (q_dr, k_buf, v_buf, ls_d, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            cra = [q_dr.buffer_address(), k_buf.buffer_address(), v_buf.buffer_address(), ls_d.buffer_address(), out.buffer_address()]
            rta_dm, rta_cmp = [], []
            for item in range(n_work):
                rc = coords[item * sk]
                if self.is_mesh:
                    # Physical coord mapping on worker_core_from_logical_core is identical across identical harvested skus,
                    # fallback safe: query mesh view 0 if available
                    d0 = self.dev.get_devices()[0] if hasattr(self.dev, "get_devices") else self.dev
                    rp = d0.worker_core_from_logical_core(rc)
                else:
                    rp = self.dev.worker_core_from_logical_core(rc)
                for s in range(sk):
                    cc = coords[item * sk + s]
                    rta_dm.append((cc, [item, s, rp.x, rp.y]))
                    rta_cmp.append((cc, [s]))
            ct_dm = [b_active, self.nh_loc, self.nkv_loc, BLOCK, WINDOW, KV_NT, 0, sk, 0, 256] + acc
            kernels = [
                self._kd("df2_muse_sdpa_sk_dm.cpp", crs, [0] + ct_dm, rta_dm, cra, ttnn.ReaderConfigDescriptor()),
                self._kd("df2_muse_sdpa_sk_dm.cpp", crs, [1] + ct_dm, rta_dm, cra, ttnn.WriterConfigDescriptor()),
                self._kd("df2_muse_sdpa_sk_compute.cpp", crs, [self._scale_bits, sk], rta_cmp, [], self.cc_sdpa),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
            ttnn.generic_op([q_dr, k_buf, v_buf, ls_d, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
            return out

        nc = min(self.n_cores, n_work)
        crs, coords = self._cores_rect(nc)
        key = nc
        if self._sdpa_cbs is None or self._sdpa_cbs[0] != key:
            U32 = ttnn.uint32
            self._sdpa_cbs = (key, [
                self._cb(crs, 0, 4),                   # cb_q
                self._cb(crs, 1, 4),                   # cb_q_sc
                self._cb(crs, 2, 16),                  # cb_k (2x 8 tiles)
                self._cb(crs, 3, 16),                  # cb_v (2x 8 tiles)
                self._cb(crs, 4, 4),                   # cb_mask (2x 2 tiles)
                self._cb(crs, 5, 1),                   # cb_zero
                self._cb(crs, 6, 2, 64, U32),          # cb_ctl
                self._cb(crs, 7, 2, 64, U32),          # cb_meta
                self._cb(crs, 8, 1, 128, U32),         # cb_ls
                self._cb(crs, 16, 2),                  # cb_p
                self._cb(crs, 17, 1),                  # cb_m0
                self._cb(crs, 18, 1),                  # cb_m1
                self._cb(crs, 19, 1),                  # cb_l0
                self._cb(crs, 20, 1),                  # cb_l1
                self._cb(crs, 21, 1),                  # cb_alpha
                self._cb(crs, 22, 4),                  # cb_o0
                self._cb(crs, 23, 4),                  # cb_o1
                self._cb(crs, 24, 4),                  # cb_out
            ])
        cbs = self._sdpa_cbs[1]
        acc = [v for t in (q_dr, k_buf, v_buf, ls_d, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [q_dr.buffer_address(), k_buf.buffer_address(), v_buf.buffer_address(), ls_d.buffer_address(), out.buffer_address()]
        rta = [(coords[i], [i]) for i in range(nc)]
        ct_dm = [b_active, self.nh_loc, self.nkv_loc, BLOCK, WINDOW, KV_NT, 0, nc, 0, 256] + acc
        kernels = [
            self._kd("df2_muse_sdpa_dm.cpp", crs, [0] + ct_dm, rta, cra, ttnn.ReaderConfigDescriptor()),
            self._kd("df2_muse_sdpa_dm.cpp", crs, [1] + ct_dm, rta, cra, ttnn.WriterConfigDescriptor()),
            self._kd("df2_sdpa_batch_compute.cpp", crs, [self._scale_bits], [(coords[i], [((n_work - 1 - i) // nc + 1) if i < n_work else 0]) for i in range(nc)], [], self.cc_sdpa),
        ]
        ttnn.generic_op([q_dr, k_buf, v_buf, ls_d, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def _mm(self, x, w):
        mt = max(1, int(x.shape[-2]) // 32)
        kt = int(x.shape[-1]) // 32
        nt = int(w.shape[-1]) // 32
        cfg = self._mm_cfg_cache.get((mt, kt, nt))
        if cfg is False:
            return ttnn.matmul(x, w, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if cfg is None:
            # Tuned 1D multicast configs for Blackhole 11x10 (huge win on small-N & mid-N BF8 linears!)
            if mt <= 4 and kt == 1040:
                if nt <= 52:
                    gx, gy, pcn, bw, osw = 11, 5, 1, 13, 1
                elif nt <= 104:
                    gx, gy, pcn, bw, osw = 11, 5, 2, 13, 2
                else:
                    gx, gy, pcn, bw, osw = 11, 10, 2, 13, 2
            elif nt <= 52 and kt == 208:
                gx, gy = (11, 5) if nt > 48 else (8, 6)
                bw = 13 if (mt == 1 and nt > 48) else 16
                if kt % bw != 0:
                    bw = 13
                if mt >= 3:
                    gx, gy, bw = 10, 10, 26
                pcn = 1
                osw = 1
            elif mt <= 4 and nt <= 208 and kt <= 208 and self.tp >= 2:
                if nt <= 104:
                    gx, gy = 11, 10
                    pcn = math.ceil(nt / 110)
                    bw = 16 if kt % 16 == 0 else (13 if kt % 13 == 0 else (4 if kt % 4 == 0 else 2))
                elif kt == 32:
                    gx, gy, pcn, bw = 10, 10, 3, 16
                else:
                    gx, gy = 11, 10
                    pcn = math.ceil(nt / 110)
                    bw = 4 if kt % 4 == 0 else 2
                osw = min(4, pcn)
            else:
                cfg = False
            if cfg is None:
                cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=(gx, gy),
                    in0_block_w=bw,
                    out_subblock_h=1,
                    out_subblock_w=osw,
                    per_core_M=mt,
                    per_core_N=pcn,
                    fuse_batch=True,
                    fused_activation=None,
                    mcast_in0=True,
                )
            self._mm_cfg_cache[(mt, kt, nt)] = cfg
        if cfg is False:
            return ttnn.matmul(x, w, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.matmul(x, w, program_config=cfg, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _get_rope_tensors(self, positions_per_stream):
        """Build [1, 1, M_pad, HD] bf16 TILE cos/sin tensors for active streams."""
        b_act = len(positions_per_stream)
        b_pad = math.ceil(b_act / 2) * 2
        pos_list = []
        for b in range(b_pad):
            p0 = positions_per_stream[b] if b < b_act else 0
            pos_list.append(torch.arange(p0, p0 + BLOCK))
        pos = torch.cat(pos_list, dim=0)
        if int(pos.max().item()) + 16 > self._cos_tab.shape[0]:
            self._cos_tab, self._sin_tab = cos_sin_torch(torch.arange(int(pos.max().item()) + 16384))
        cos_t = self._cos_tab[pos].to(torch.bfloat16).view(1, 1, b_pad * BLOCK, HD).contiguous()
        sin_t = self._sin_tab[pos].to(torch.bfloat16).view(1, 1, b_pad * BLOCK, HD).contiguous()
        return cos_t, sin_t

    def sync_ctx_meta(self, positions_per_stream, anchors=None):
        """Update device ls_d (context lengths) and optional anc_d (anchor tokens)."""
        b_act = len(positions_per_stream)
        self._ls_host.zero_()
        for b in range(b_act):
            self._ls_host[0, 0, 0, b] = int(min(positions_per_stream[b], WINDOW))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._ls_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            **({"mesh_mapper": ttnn.ReplicateTensorToMesh(self.dev)} if self.is_mesh else {})),
            self._ls_d,
        )
        if anchors is not None:
            self._anc_host.zero_()
            for b in range(len(anchors)):
                self._anc_host[0, 0, 0, b] = int(anchors[b])
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._anc_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                **({"mesh_mapper": ttnn.ReplicateTensorToMesh(self.dev)} if self.is_mesh else {})),
                self._anc_d,
            )

    def _upload_kv_slice(self, stream_idx: int, layer_idx: int, start_pos: int, k_new: torch.Tensor, v_new: torch.Tensor):
        """Write k_new/v_new [N, nkv_loc, HD] into k_buf/v_buf ring slots (p % WINDOW)."""
        n = k_new.shape[0]
        if n == 0:
            return
        # Update host ring mirror
        for i in range(n):
            slot = (start_pos + i) % WINDOW
            self.k_host[stream_idx][layer_idx, :, slot, :] = k_new[i]
            self.v_host[stream_idx][layer_idx, :, slot, :] = v_new[i]
        # Build full stream ring slice [1, nkv_loc, KV_ROWS, HD] and copy into device buffer row
        # Fast path: copy entire stream's 2080 rows? Only needed on prefill/restore; small appends stay fast too.
        k_full = torch.zeros((self.max_streams, self.nkv_loc, KV_ROWS, HD), dtype=torch.bfloat16)
        v_full = torch.zeros((self.max_streams, self.nkv_loc, KV_ROWS, HD), dtype=torch.bfloat16)
        # Only valid stream rows matter; for single-stream or multi-stream update we refresh device buffer
        # using cached full host mirror across streams!
        for s in range(self.max_streams):
            k_full[s, :, :WINDOW, :] = self.k_host[s][layer_idx]
            v_full[s, :, :WINDOW, :] = self.v_host[s][layer_idx]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(k_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.k_buf[layer_idx])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(v_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.v_buf[layer_idx])

    def append_ctx(self, stream_idx: int, taps_cat: torch.Tensor, start_pos: int = None):
        """Append context target taps [N, 5*H] to stream's 2048-tok circular KV ring.
        Runs fc (BF8) + hidden_norm + k/v projection + k_norm + RoPE (500k theta).
        """
        assert 0 <= stream_idx < self.max_streams
        n = taps_cat.shape[0]
        if start_pos is None:
            start_pos = self.pos[stream_idx]
        # If more than WINDOW tokens are appended at once, only the last WINDOW matter!
        if n > WINDOW:
            start_pos = start_pos + (n - WINDOW)
            taps_cat = taps_cat[-WINDOW:]
            n = WINDOW

        ref = self._ensure_ctx_cpu()
        # Use BF8-simulated fc/k/v for exact parity with on-device weights
        ctx = ref.project_ctx(taps_cat)
        positions = torch.arange(start_pos, start_pos + n)
        k_list, v_list = ref.build_ctx_kv(ctx, positions)
        k0, k1 = (0, NKV) if self.is_mesh else (self.rank * self.nkv_loc, (self.rank + 1) * self.nkv_loc)
        for l in range(NL):
            kl = k_list[l][:, k0:k1, :]   # [n, nkv_loc, HD]
            vl = v_list[l][:, k0:k1, :]
            for i in range(n):
                slot = (start_pos + i) % WINDOW
                self.k_host[stream_idx][l, :, slot, :] = kl[i]
                self.v_host[stream_idx][l, :, slot, :] = vl[i]
        self.pos[stream_idx] = start_pos + n
        self.flush_kv_ring()

    def flush_kv_ring(self):
        """Push all streams' host ring mirrors to device k_buf/v_buf."""
        nkv_h = NKV if self.is_mesh else self.nkv_loc
        mkw = {"mesh_mapper": ttnn.ShardTensorToMesh(self.dev, dim=1)} if self.is_mesh else {}
        for l in range(NL):
            k_full = torch.zeros((self.buf_streams, nkv_h, KV_ROWS, HD), dtype=torch.bfloat16)
            v_full = torch.zeros((self.buf_streams, nkv_h, KV_ROWS, HD), dtype=torch.bfloat16)
            for s in range(self.buf_streams):
                k_full[s, :, :WINDOW, :] = self.k_host[s][l]
                v_full[s, :, :WINDOW, :] = self.v_host[s][l]
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(k_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, **mkw), self.k_buf[l])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(v_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, **mkw), self.v_buf[l])

    def set_kv_direct(self, stream_idx: int, k_ctx_list: list, v_ctx_list: list, start_pos: int = 0, flush: bool = True):
        """Write precomputed context KV lists (len=NL, [N, NKV_full_or_loc, HD]) into stream ring."""
        n = k_ctx_list[0].shape[0]
        k0, k1 = (0, NKV) if self.is_mesh else (self.rank * self.nkv_loc, (self.rank + 1) * self.nkv_loc)
        for l in range(NL):
            kl = k_ctx_list[l][:, k0:k1, :] if (k_ctx_list[l].shape[1] == NKV and not self.is_mesh) else k_ctx_list[l]
            vl = v_ctx_list[l][:, k0:k1, :] if (v_ctx_list[l].shape[1] == NKV and not self.is_mesh) else v_ctx_list[l]
            for i in range(n):
                slot = (start_pos + i) % WINDOW
                self.k_host[stream_idx][l, :, slot, :] = kl[i].to(torch.bfloat16)
                self.v_host[stream_idx][l, :, slot, :] = vl[i].to(torch.bfloat16)
        self.pos[stream_idx] = start_pos + n
        if flush:
            self.flush_kv_ring()

    # -----------------------------------------------------------------------
    # Prefix-Tree Checkpoint Save / Restore
    # -----------------------------------------------------------------------
    def save_kv_ckpt(self, stream_idx: int) -> dict:
        """Zero-recompute snapshot of a stream's valid drafter KV ring (<=2048 tokens) + pos."""
        pos = self.pos[stream_idx]
        n_valid = min(pos, WINDOW)
        return {
            "pos": pos,
            "n_valid": n_valid,
            "k": self.k_host[stream_idx].clone(),
            "v": self.v_host[stream_idx].clone(),
        }

    def restore_kv_ckpt(self, stream_idx: int, ckpt: dict, flush: bool = True):
        """Restore a stream's drafter KV ring from a saved checkpoint (zero fc/proj recompute!)."""
        self.pos[stream_idx] = int(ckpt["pos"])
        self.k_host[stream_idx].copy_(ckpt["k"])
        self.v_host[stream_idx].copy_(ckpt["v"])
        if flush:
            self.flush_kv_ring()

    def restore_from_taps(self, stream_idx: int, taps_cat: torch.Tensor, start_pos: int = 0):
        """Restore a stream's drafter KV ring from raw target taps tail (<=2048 tokens)."""
        self.pos[stream_idx] = start_pos
        self.k_host[stream_idx].zero_()
        self.v_host[stream_idx].zero_()
        self.append_ctx(stream_idx, taps_cat, start_pos=start_pos)

    # -----------------------------------------------------------------------
    # Core 5-Layer Block Forward (trace-safe!)
    # -----------------------------------------------------------------------
    def block_fwd(self, embeds_d, cos_d, sin_d, b_active: int = None, ls_d=None):
        """Run 5-layer DFlash2 block forward on device tensors.
        embeds_d: [1, 1, M_pad, H] bf16 TILE
        cos_d, sin_d: [1, 1, M_pad, HD] bf16 TILE
        Returns hidden_d: [1, 1, M_pad, H] bf16 TILE (post final norm).
        """
        if b_active is None:
            b_active = self.max_streams
        if ls_d is None:
            ls_d = self._ls_d

        residual = embeds_d
        h = self.rmsn(residual, self.layers[0]["in_nw"])

        for l in range(NL):
            lay = self.layers[l]
            # Attention conv prep
            ap = self._mm(h, lay["a_kp"])
            h_attn = self.gconv(h, ap, lay["a_b0"], side=0, res=None)

            # QKV + RMSNorm + RoPE + tail KV write (tile 64)
            qkv = self._mm(h_attn, lay["qkv_w"])
            q_dr = self.qkv_rope(qkv, cos_d, sin_d, lay["q_nw"], lay["k_nw"], self.k_buf[l], self.v_buf[l], b_active)

            # Bidirectional FlashAttention over 2048-tok ring + active 16-tok block
            attn_pre = self.sdpa(q_dr, self.k_buf[l], self.v_buf[l], ls_d, b_active)

            # O projection (+ optional TP all-reduce)
            attn = self._mm(attn_pre, lay["o_w"])
            if self.all_reduce_fn is not None:
                attn = self.all_reduce_fn(attn)

            # Fused attn conv finish + residual + post_attention_layernorm
            h, residual = self.gconv_rmsn(attn, ap, lay["a_b1"], lay["post_nw"], side=1, res=residual, write_res=True)

            # MLP conv prep
            mp = self._mm(h, lay["m_kp"])
            h_mlp = self.gconv(h, mp, lay["m_b0"], side=0, res=None)

            # Fused gate_up + 1-op FP32 SwiGLU + down (+ optional TP all-reduce)
            gu = self._mm(h_mlp, lay["gu_w"])
            act = self.swiglu(gu)
            mlp_out = self._mm(act, lay["dn_w"])
            if self.all_reduce_fn is not None:
                mlp_out = self.all_reduce_fn(mlp_out)

            # Fused mlp conv finish + residual + (next input_layernorm OR final norm!)
            next_nw = self.layers[l + 1]["in_nw"] if (l + 1 < NL) else self.norm_w
            h, residual = self.gconv_rmsn(mlp_out, mp, lay["m_b1"], next_nw, side=1, res=residual, write_res=(l + 1 < NL))

        return h

    def draft_step(self, embeds_d, cos_d, sin_d, cand_ids_d=None, cand_vals_d=None, anc_d=None, b_active: int = None, ls_d=None):
        """Convenience wrapper: run block_fwd (+ optional select_on_device when cand_ids_d/cand_vals_d given)."""
        h = self.block_fwd(embeds_d, cos_d, sin_d, b_active=b_active, ls_d=ls_d)
        if cand_ids_d is not None and cand_vals_d is not None:
            toks = self.select_on_device(h, cand_ids_d, cand_vals_d, anc_d=anc_d, b_active=b_active, apply_unary=False)
            return h, toks
        return h

    # -----------------------------------------------------------------------
    # Candidate Selector (on-device B-core walk!)
    # -----------------------------------------------------------------------
    def select_on_device(self, hidden_d, cand_ids_d, cand_vals_d, anc_d=None, b_active: int = None, apply_unary: bool = False, hp_d=None, out_toks=None):
        """Run hidden_projection (BF8) + B-core pipelined codebook gather + HiFi4 FP32 lattice + greedy walk.
        cand_ids_d:  [B * 15, 16] uint32 RM
        cand_vals_d: [B * 15, 16] float32 RM
        Returns out_toks_d: [B, 16] uint32 RM (slots 0..14 valid, [15]=0).
        """
        if b_active is None:
            b_active = self.max_streams
        if anc_d is None:
            anc_d = self._anc_d
        hp = self._mm(hidden_d, self.sel_hp_w) if hp_d is None else hp_d
        if out_toks is None:
            out_toks = ttnn.allocate_tensor_on_device(ttnn.Shape([b_active, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        crs, coords = self._cores_rect(b_active)
        if self._walk_cbs is None or self._walk_cbs[0] != b_active:
            self._walk_cbs = (b_active, [
                self._cb(crs, 0, 8),
                self._cb(crs, 1, 8),
                self._cb(crs, 2, 8),
                self._cb(crs, 3, 8, 4096, ttnn.float32),
                self._cb(crs, 4, 1, 32768, ttnn.uint32),
                self._cb(crs, 16, 1),
            ])
        cbs = self._walk_cbs[1]
        acc = [v for t in (cand_ids_d, cand_vals_d, hp, anc_d, self.sel_pred, self.sel_succ, out_toks) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [
            cand_ids_d.buffer_address(), cand_vals_d.buffer_address(), hp.buffer_address(),
            anc_d.buffer_address(), self.sel_pred.buffer_address(), self.sel_succ.buffer_address(),
            out_toks.buffer_address(),
        ]
        rta = [(coords[i], [i]) for i in range(b_active)]
        ct_dm = [N_DRAFT, 1 if apply_unary else 0, self._mult_bits, self._cap_bits, self._invcap_bits] + acc
        kernels = [
            self._kd("df2_muse_walk_dm.cpp", crs, [0] + ct_dm, rta, cra, ttnn.ReaderConfigDescriptor()),
            self._kd("df2_muse_walk_dm.cpp", crs, [1] + ct_dm, rta, cra, ttnn.WriterConfigDescriptor()),
            self._kd("df2_walk_compute.cpp", crs, [N_DRAFT], [], [], self.cc_walk),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(2)]
        ttnn.generic_op(
            [cand_ids_d, cand_vals_d, hp, anc_d, self.sel_pred, self.sel_succ, out_toks],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out_toks
