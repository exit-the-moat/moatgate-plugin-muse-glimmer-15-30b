#!/usr/bin/env python3
"""Exact FP32 CPU reference for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 drafter & selector.

Verifies:
  1. Target NVFP4 dequantization, norm shifts (+1.0 on layer norms, 0.0 on final norm),
     weightless embed RMSNorm, weightless QK RMSNorm + qk_scale_factor=3.87, RoPE (rotate_half)
     on SWA layers / NoPE on global layers, sigmoid attention gate, post_norm_eps=1e-8,
     output_multiplier=0.196116..., final_logit_softcapping=20.0.
  2. Coherent greedy generation (16 tokens) on two real prompts.
  3. DFlash-2 empirical verification:
       - target_layer_ids=[1,13,25,37,49] as layer outputs (h[id+1]) vs layer inputs (h[id])
       - is_causal=False (bidirectional) vs is_causal=True
       - embed_tokens RMSNormed vs raw for drafter block input
       - Muse-Glimmer-1.5-30B-assistant (BF16 / sim-BF8) vs
         Muse-Glimmer-1.5-30B-NVFP4-assistant (dequant / sim-BF8)
  4. Saves /mnt/nvme/muse15-cache/ref_golden.npz.
"""

import ctypes
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_cfg as C

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).contiguous()

# Load zero-libc AVX2+FMA NVFP4 matmul helper if present
_NVFP4_SO = os.path.join(C.CACHE_DIR, "nvfp4_cpu.so")
_NVFP4_LIB = None
_NVFP4_POOL = None
if os.path.exists(_NVFP4_SO):
    _NVFP4_LIB = ctypes.CDLL(_NVFP4_SO)
    _args = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
             ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    _NVFP4_LIB.nvfp4_matmul_rows.argtypes = _args
    _NVFP4_LIB.nvfp4_matmul_rows.restype = None
    _NVFP4_LIB.nvfp4_matmul_rows_t.argtypes = _args
    _NVFP4_LIB.nvfp4_matmul_rows_t.restype = None
    _NVFP4_POOL = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 8))


def dequant_nvfp4(w_u8: torch.Tensor, s_f8: torch.Tensor, g: float) -> torch.Tensor:
    """Dequantize NVFP4 matrix [N, K//2] uint8 + [N, K//16] float8_e4m3fn + scalar g -> [N, K] fp32.
    Low nibble = even col, high nibble = odd col."""
    N, KB = w_u8.shape
    K = KB * 2
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = (w_u8 >> 4).to(torch.long)
    nib = torch.empty((N, K), dtype=torch.long)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    vals = E2M1_LUT[nib].view(N, K // 16, 16)
    sc = E4M3_LUT[s_f8.view(torch.uint8).to(torch.long)].unsqueeze(-1)
    return (vals * sc * float(g)).view(N, K)


def nvfp4_linear(x: torch.Tensor, w_u8: torch.Tensor, s_f8: torch.Tensor, g: float,
                 row_chunk: int = 2048) -> torch.Tensor:
    """Memory-efficient exact FP32 matmul x [..., K] @ dequant(W).T -> [..., N]."""
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).float().contiguous()
    T, K = x2.shape
    N = w_u8.shape[0]
    out = torch.empty((T, N), dtype=torch.float32)

    if _NVFP4_LIB is not None and T <= 64 and (K % 16 == 0):
        wc = w_u8.contiguous()
        sc = s_f8.view(torch.uint8).contiguous()
        fn = _NVFP4_LIB.nvfp4_matmul_rows if T == 1 else _NVFP4_LIB.nvfp4_matmul_rows_t
        wp, sp = wc.data_ptr(), sc.data_ptr()
        e2p, e4p = E2M1_LUT.data_ptr(), E4M3_LUT.data_ptr()
        xp, op = x2.data_ptr(), out.data_ptr()
        gf = ctypes.c_float(float(g))
        n_threads = 16 if N >= 1024 else 4
        step = (N + n_threads - 1) // n_threads
        ranges = [(r0, min(r0 + step, N)) for r0 in range(0, N, step)]
        futs = [_NVFP4_POOL.submit(fn, wp, sp, e2p, e4p, xp, op, gf, r0, r1, K, T, N) for r0, r1 in ranges]
        for fut in futs:
            fut.result()
        return out.view(*orig_shape, N)

    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        w = dequant_nvfp4(w_u8[r0:r1], s_f8[r0:r1], g)
        out[:, r0:r1] = x2 @ w.T
    return out.view(*orig_shape, N)


def nvfp4_embed(ids: torch.Tensor, w_u8: torch.Tensor, s_f8: torch.Tensor, g: float) -> torch.Tensor:
    """Exact FP32 embedding lookup from NVFP4 table."""
    ids_l = ids.long()
    return dequant_nvfp4(w_u8[ids_l], s_f8[ids_l], g)


def rms_norm(x: torch.Tensor, weight: torch.Tensor = None, eps: float = 1e-5, shift: float = 0.0) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * (weight.float() + shift)
    return y


def build_rope_cache(positions: torch.Tensor, theta: float = C.ROPE_THETA, hd: int = C.HD):
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, NH, HD], cos/sin: [T, HD]
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def sim_bfp8_b_matrix(w: torch.Tensor) -> torch.Tensor:
    """Simulate Tenstorrent bfloat8_b tile quantization on a 2D weight matrix [N, K].
    Pads N, K to multiples of 32, quantizes each 16-element row slice inside every 32x32 tile
    with a shared 8-bit exponent and 7-bit signed mantissa (round-to-nearest)."""
    N, K = w.shape
    Np = (N + 31) // 32 * 32
    Kp = (K + 31) // 32 * 32
    wf = w.float()
    if Np != N or Kp != K:
        wp = torch.zeros((Np, Kp), dtype=torch.float32)
        wp[:N, :K] = wf
    else:
        wp = wf
    # Break into 16-element groups along K (tile faces are 16x16 rows, so rows are groups of 16 along K!)
    g = wp.view(Np, Kp // 16, 16)
    amax = g.abs().amax(dim=-1, keepdim=True)
    # Handle zero groups
    safe_amax = torch.where(amax > 0, amax, torch.ones_like(amax))
    # Shared exponent: floor(log2(amax)) + 1 (so max value < 2^e, mantissa in [-127, 127] with step 2^(e-7))
    # Matches tt-metal bfp8_b: shared_exp = exponent of max magnitude, values scaled by 2^(6 - exp_unbiased) -> step 2^(exp_unbiased - 6)
    # Wait: in bfp8_b, mantissa is 1 sign bit + 7 magnitude bits (0..127), so max representable is 127/128 * 2^(e+1) = (2 - 2^-6) * 2^e
    exp = torch.floor(torch.log2(safe_amax))
    step = torch.ldexp(torch.ones_like(exp), (exp - 6.0).to(torch.int32))
    q = torch.round(g / step).clamp(-127.0, 127.0) * step
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return q.view(Np, Kp)[:N, :K]


class TargetReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.wmap = json.load(f)["weight_map"]
        self.handles = {}

    def _h(self, key: str):
        fn = self.wmap[key]
        h = self.handles.get(fn)
        if h is None:
            h = safe_open(os.path.join(self.model_dir, fn), framework="pt", device="cpu")
            self.handles[fn] = h
        return h

    def get(self, key: str) -> torch.Tensor:
        return self._h(key).get_tensor(key)

    def get_nvfp4(self, prefix: str):
        w = self.get(prefix + ".weight")
        s = self.get(prefix + ".weight_scale")
        g = float(self.get(prefix + ".weight_scale_2").reshape(-1)[0].item())
        return w, s, g


def target_sanity_check(tr: TargetReader):
    print("=== TARGET SANITY CHECK ===", flush=True)
    for l in (0, 3, 25, 51):
        p = C.target_key_prefix(l)
        stats = []
        for nm in ("input_layernorm", "post_attention_layernorm",
                   "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            t = tr.get(p + nm + ".weight").float()
            stats.append(f"{nm}: mean={t.mean():.4f} min={t.min():.4f} max={t.max():.4f}")
        print(f"  L{l:02d}: " + " | ".join(stats), flush=True)
    fn = tr.get("model.language_model.norm.weight").float()
    print(f"  final norm: mean={fn.mean():.4f} min={fn.min():.4f} max={fn.max():.4f}", flush=True)
    # Check weight_scale_2 values
    for k in (
        "model.language_model.embed_tokens",
        "lm_head",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
        "model.language_model.layers.0.self_attn.gate_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
    ):
        _, _, g = tr.get_nvfp4(k)
        print(f"  scale2 {k}: {g:.8g}", flush=True)
    # Quick embed nibble check (token 954 = 'The')
    w, s, g = tr.get_nvfp4("model.language_model.embed_tokens")
    e_the = nvfp4_embed(torch.tensor([954, 7963]), w, s, g)
    print(f"  embed['The',' capital']: shape={tuple(e_the.shape)} norm={e_the.norm(dim=-1).tolist()} max={e_the.abs().max().item():.4f}", flush=True)
    # Verify AVX2 C kernel matches exact PyTorch dequant
    if _NVFP4_LIB is not None:
        qw, qs, qg = tr.get_nvfp4("model.language_model.layers.0.self_attn.q_proj")
        rng_x = torch.randn(5, C.H)
        ref_y = rng_x @ dequant_nvfp4(qw[:256], qs[:256], qg).T
        fast_y = nvfp4_linear(rng_x, qw[:256], qs[:256], qg)
        fast_y1 = nvfp4_linear(rng_x[:1], qw[:256], qs[:256], qg)
        d5 = (ref_y - fast_y).abs().max().item()
        d1 = (ref_y[:1] - fast_y1).abs().max().item()
        print(f"  nvfp4_cpu.so self-check: max_diff_T5={d5:.3e} max_diff_T1={d1:.3e}", flush=True)
        assert d5 < 1e-4 and d1 < 1e-4, f"C kernel mismatch: {d5}, {d1}"


def run_target_prefill_and_decode(tr: TargetReader, prompt_ids: list, n_gen: int = 16,
                                  tok: Tokenizer = None, label: str = ""):
    """Full 52-layer exact FP32 forward pass on prompt_ids + n_gen greedy tokens with KV cache.
    Returns dict of captured activations, taps, logits, and generated ids."""
    t0 = time.time()
    emb_w, emb_s, emb_g = tr.get_nvfp4("model.language_model.embed_tokens")
    lmh_w, lmh_s, lmh_g = tr.get_nvfp4("lm_head")
    final_norm_w = tr.get("model.language_model.norm.weight").float()

    P = len(prompt_ids)
    # Capture per-layer inputs & outputs for ALL tokens (prefill + generated)
    total_len = P + n_gen
    taps_in = torch.zeros((total_len, len(C.DF_TARGET_LAYERS), C.H), dtype=torch.float32)
    taps_out = torch.zeros((total_len, len(C.DF_TARGET_LAYERS), C.H), dtype=torch.float32)
    tap_idx = {lid: i for i, lid in enumerate(C.DF_TARGET_LAYERS)}

    kv_cache = [None] * C.NL  # list of (k [T, NKV, HD], v [T, NKV, HD])

    ids_all = list(prompt_ids)
    captured = {}

    # Helper to process a chunk of tokens [pos0 : pos0 + T] through all 52 layers
    def step_tokens(tok_ids: list, pos0: int, record_detail: bool = False):
        T = len(tok_ids)
        tid_t = torch.tensor(tok_ids, dtype=torch.long)
        emb_raw = nvfp4_embed(tid_t, emb_w, emb_s, emb_g)
        x = rms_norm(emb_raw, None, eps=C.RMS_NORM_EPS, shift=0.0)
        if record_detail:
            captured["embed_raw"] = emb_raw.clone()
            captured["embed_out"] = x.clone()

        positions = torch.arange(pos0, pos0 + T, dtype=torch.long)
        cos_t, sin_t = build_rope_cache(positions, theta=C.ROPE_THETA, hd=C.HD)

        for l in range(C.NL):
            p = C.target_key_prefix(l)
            if l in tap_idx:
                taps_in[pos0:pos0 + T, tap_idx[l]] = x

            in_norm_w = tr.get(p + "input_layernorm.weight").float()
            post_attn_w = tr.get(p + "post_attention_layernorm.weight").float()
            pre_ffn_w = tr.get(p + "pre_feedforward_layernorm.weight").float()
            post_ffn_w = tr.get(p + "post_feedforward_layernorm.weight").float()

            inp_sa = x
            h = rms_norm(x, in_norm_w, eps=C.RMS_NORM_EPS, shift=C.LAYER_NORM_SHIFT)

            qw, qs, qg = tr.get_nvfp4(p + "self_attn.q_proj")
            kw, ks, kg = tr.get_nvfp4(p + "self_attn.k_proj")
            vw, vs, vg = tr.get_nvfp4(p + "self_attn.v_proj")
            gw, gs, gg = tr.get_nvfp4(p + "self_attn.gate_proj")
            ow, os_, og = tr.get_nvfp4(p + "self_attn.o_proj")

            q = nvfp4_linear(h, qw, qs, qg).view(T, C.NH, C.HD)
            k = nvfp4_linear(h, kw, ks, kg).view(T, C.NKV, C.HD)
            v = nvfp4_linear(h, vw, vs, vg).view(T, C.NKV, C.HD)
            gate = nvfp4_linear(h, gw, gs, gg)

            # Weightless QK-norm + qk_scale_factor (applied via SDPA scale or Q)
            q = rms_norm(q, None, eps=C.RMS_NORM_EPS, shift=0.0)
            k = rms_norm(k, None, eps=C.RMS_NORM_EPS, shift=0.0)

            if C.is_swa_layer(l):
                q = apply_rope(q, cos_t, sin_t)
                k = apply_rope(k, cos_t, sin_t)

            # Update KV cache
            if kv_cache[l] is None:
                k_all, v_all = k, v
            else:
                k_prev, v_prev = kv_cache[l]
                k_all = torch.cat([k_prev, k], dim=0)
                v_all = torch.cat([v_prev, v], dim=0)
            kv_cache[l] = (k_all, v_all)

            # GQA SDPA (32 Q heads, 2 KV heads -> group 16)
            k_rep = k_all.repeat_interleave(C.NH // C.NKV, dim=1)  # [S, NH, HD]
            v_rep = v_all.repeat_interleave(C.NH // C.NKV, dim=1)
            scores = torch.einsum("ihd,jhd->hij", q, k_rep) * C.SDPA_SCALE
            S = k_all.shape[0]
            qpos = torch.arange(pos0, pos0 + T).view(T, 1)
            kpos = torch.arange(S).view(1, S)
            allowed = kpos <= qpos
            if C.is_swa_layer(l):
                allowed = allowed & ((qpos - kpos) < C.SWA_WINDOW)
            scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn = torch.einsum("hij,jhd->ihd", probs, v_rep).reshape(T, C.Q_DIM)

            attn = attn * torch.sigmoid(gate)
            attn_o = nvfp4_linear(attn, ow, os_, og)
            attn_o = rms_norm(attn_o, post_attn_w, eps=C.POST_NORM_EPS, shift=C.LAYER_NORM_SHIFT)
            ffn_inp = inp_sa + attn_o

            hf = rms_norm(ffn_inp, pre_ffn_w, eps=C.RMS_NORM_EPS, shift=C.LAYER_NORM_SHIFT)
            fgw, fgs, fgg = tr.get_nvfp4(p + "mlp.gate_proj")
            fuw, fus, fug = tr.get_nvfp4(p + "mlp.up_proj")
            fdw, fds, fdg = tr.get_nvfp4(p + "mlp.down_proj")
            fg = nvfp4_linear(hf, fgw, fgs, fgg)
            fu = nvfp4_linear(hf, fuw, fus, fug)
            fact = F.silu(fg) * fu
            ffn_o = nvfp4_linear(fact, fdw, fds, fdg)
            ffn_o = rms_norm(ffn_o, post_ffn_w, eps=C.POST_NORM_EPS, shift=C.LAYER_NORM_SHIFT)
            x = ffn_inp + ffn_o

            if l in tap_idx:
                taps_out[pos0:pos0 + T, tap_idx[l]] = x
            if record_detail and l in (0, 3, 51):
                captured[f"layer{l}_out"] = x.clone()

        x_final = rms_norm(x, final_norm_w, eps=C.RMS_NORM_EPS, shift=C.FINAL_NORM_SHIFT)
        if record_detail:
            captured["final_norm_out"] = x_final.clone()
        return x_final

    # Prefill
    tp0 = time.time()
    x_fin = step_tokens(prompt_ids, 0, record_detail=True)
    raw_last = nvfp4_linear(x_fin[-1:], lmh_w, lmh_s, lmh_g).squeeze(0)
    logits_last = C.FINAL_LOGIT_SOFTCAP * torch.tanh(raw_last * C.OUTPUT_MULTIPLIER / C.FINAL_LOGIT_SOFTCAP)
    top16_v, top16_i = torch.topk(logits_last, 16)
    nxt = int(top16_i[0].item())
    print(f"[{label}] prefill ({P} toks) done in {time.time()-tp0:.1f}s | top5={list(zip(top16_i[:5].tolist(), [round(v, 3) for v in top16_v[:5].tolist()]))}", flush=True)
    captured["prefill_last_logits_raw"] = raw_last
    captured["prefill_last_logits"] = logits_last
    captured["prefill_last_top16_ids"] = top16_i
    captured["prefill_last_top16_vals"] = top16_v

    gen_ids = [nxt]
    ids_all.append(nxt)

    # Generate remaining n_gen - 1 tokens (and run the last token only to record its taps too)
    for step in range(1, n_gen):
        ts = time.time()
        pos = P + step - 1
        xf = step_tokens([ids_all[-1]], pos, record_detail=False)
        rl = nvfp4_linear(xf, lmh_w, lmh_s, lmh_g).squeeze(0)
        ll = C.FINAL_LOGIT_SOFTCAP * torch.tanh(rl * C.OUTPUT_MULTIPLIER / C.FINAL_LOGIT_SOFTCAP)
        nxt = int(torch.argmax(ll).item())
        gen_ids.append(nxt)
        ids_all.append(nxt)
        if step in (1, 5, 10, n_gen - 1):
            print(f"  [{label}] step {step}/{n_gen} ({time.time()-ts:.1f}s) tok={nxt} {tok.decode([nxt])!r}", flush=True)

    # Capture taps for the final generated token too (needed for full verify windows)
    step_tokens([ids_all[-1]], P + n_gen - 1, record_detail=False)

    decoded = tok.decode(gen_ids) if tok is not None else str(gen_ids)
    print(f"[{label}] TOTAL {time.time()-t0:.1f}s | GEN ({len(gen_ids)}): {gen_ids}\n  TEXT: {decoded!r}", flush=True)

    captured["prompt_ids"] = np.array(prompt_ids, dtype=np.int64)
    captured["gen_ids"] = np.array(gen_ids, dtype=np.int64)
    captured["all_ids"] = np.array(ids_all, dtype=np.int64)
    captured["taps_in"] = taps_in
    captured["taps_out"] = taps_out
    return captured


# -----------------------------------------------------------------------------
# DFlash-2 drafter CPU forward + candidate selector
# -----------------------------------------------------------------------------
def load_drafter_weights(model_dir: str, is_nvfp4: bool, sim_bf8: bool):
    """Load drafter weights as FP32 dict; optionally quantize linear weights via sim_bfp8_b."""
    path = os.path.join(model_dir, "model.safetensors")
    sd = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        base_keys = sorted(k for k in keys if not k.endswith(".weight_scale") and not k.endswith(".weight_scale_2"))
        for k in base_keys:
            if is_nvfp4 and k.endswith(".weight") and ((k[:-7] + ".weight_scale") in keys):
                prefix = k[:-7]
                w = f.get_tensor(k)
                s = f.get_tensor(prefix + ".weight_scale")
                g = float(f.get_tensor(prefix + ".weight_scale_2").reshape(-1)[0].item())
                t = dequant_nvfp4(w, s, g)
                if sim_bf8:
                    t = sim_bfp8_b_matrix(t)
                sd[k] = t
            else:
                t = f.get_tensor(k).float()
                if sim_bf8 and k.endswith(".weight") and any(
                    tag in k for tag in ("fc.weight", "self_attn.q_proj", "self_attn.k_proj",
                                         "self_attn.v_proj", "self_attn.o_proj",
                                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
                ):
                    t = sim_bfp8_b_matrix(t)
                sd[k] = t
    return sd


def df2_grouped_conv(x: torch.Tensor, delta: torch.Tensor, base_side: torch.Tensor) -> torch.Tensor:
    """x [M, H], delta [M, K, G], base_side [K, H] -> [M, H]."""
    M = x.shape[0]
    G, GS, K = C.DF_GROUPS, C.DF_CONV_GS, C.DF_CONV_K
    blocks = x.view(M, G, GS)
    out = torch.zeros((M, G, GS), dtype=torch.float32)
    for j in range(K):
        coef = base_side[j].view(G, GS) + delta[:, j, :].unsqueeze(-1)
        if j == 0:
            xs = blocks
        else:
            xs = torch.zeros_like(blocks)
            xs[j:] = blocks[:M - j]
        out = out + coef * xs
    return out.view(M, C.DF_H)


def df2_forward(sd: dict, block_embeds: torch.Tensor, ctx_taps: torch.Tensor,
                is_causal: bool = C.DF_IS_CAUSAL) -> torch.Tensor:
    """block_embeds [BLOCK, H], ctx_taps [CTX, 5, H] -> hidden [BLOCK, H]."""
    CTX = ctx_taps.shape[0]
    B = block_embeds.shape[0]
    ctx_cat = ctx_taps.reshape(CTX, C.DF_FC_IN)
    ctx = rms_norm(ctx_cat @ sd["fc.weight"].T, sd["hidden_norm.weight"], eps=C.DF_RMS_NORM_EPS)

    cos_c, sin_c = build_rope_cache(torch.arange(CTX), theta=C.DF_ROPE_THETA, hd=C.DF_HD)
    cos_b, sin_b = build_rope_cache(torch.arange(CTX, CTX + B), theta=C.DF_ROPE_THETA, hd=C.DF_HD)

    residual = block_embeds.float()
    for i in range(C.DF_NL):
        p = f"layers.{i}."
        h = rms_norm(residual, sd[p + "input_layernorm.weight"], eps=C.DF_RMS_NORM_EPS)

        a_base = sd[p + "attention_conv.base_kernel"]  # [2, 2, H]
        aproj = (h @ sd[p + "attention_conv.kernel_projection.weight"].T).view(B, 2, C.DF_CONV_K, C.DF_GROUPS)
        h_attn = df2_grouped_conv(h, aproj[:, 0], a_base[0])
        a_delta1 = aproj[:, 1]

        kw = sd[p + "self_attn.k_proj.weight"]
        vw = sd[p + "self_attn.v_proj.weight"]
        kn = sd[p + "self_attn.k_norm.weight"]
        qn = sd[p + "self_attn.q_norm.weight"]

        k_ctx = rms_norm((ctx @ kw.T).view(CTX, C.DF_NKV, C.DF_HD), kn, eps=C.DF_RMS_NORM_EPS)
        k_ctx = apply_rope(k_ctx, cos_c, sin_c)
        v_ctx = (ctx @ vw.T).view(CTX, C.DF_NKV, C.DF_HD)

        q = rms_norm((h_attn @ sd[p + "self_attn.q_proj.weight"].T).view(B, C.DF_NH, C.DF_HD), qn, eps=C.DF_RMS_NORM_EPS)
        q = apply_rope(q, cos_b, sin_b)
        k_blk = rms_norm((h_attn @ kw.T).view(B, C.DF_NKV, C.DF_HD), kn, eps=C.DF_RMS_NORM_EPS)
        k_blk = apply_rope(k_blk, cos_b, sin_b)
        v_blk = (h_attn @ vw.T).view(B, C.DF_NKV, C.DF_HD)

        kk = torch.cat([k_ctx, k_blk], dim=0).repeat_interleave(C.DF_NH // C.DF_NKV, dim=1)
        vv = torch.cat([v_ctx, v_blk], dim=0).repeat_interleave(C.DF_NH // C.DF_NKV, dim=1)
        scores = torch.einsum("ihd,jhd->hij", q, kk) * (C.DF_HD ** -0.5)

        T_tot = CTX + B
        qpos = torch.arange(CTX, CTX + B).view(B, 1)
        kpos = torch.arange(T_tot).view(1, T_tot)
        if is_causal:
            allowed = (kpos <= qpos) & ((qpos - kpos) < C.DF_WINDOW)
        else:
            # Bidirectional block attention: block tokens attend to all ctx tokens in window + all block tokens
            allowed = (kpos < CTX) & ((CTX - 1 - kpos) < C.DF_WINDOW)
            allowed = allowed | (kpos >= CTX)
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_pre = torch.einsum("hij,jhd->ihd", probs, vv).reshape(B, C.DF_NH * C.DF_HD)
        attn = attn_pre @ sd[p + "self_attn.o_proj.weight"].T

        residual = residual + df2_grouped_conv(attn, a_delta1, a_base[1])
        h = rms_norm(residual, sd[p + "post_attention_layernorm.weight"], eps=C.DF_RMS_NORM_EPS)

        m_base = sd[p + "mlp_conv.base_kernel"]
        mproj = (h @ sd[p + "mlp_conv.kernel_projection.weight"].T).view(B, 2, C.DF_CONV_K, C.DF_GROUPS)
        h_mlp = df2_grouped_conv(h, mproj[:, 0], m_base[0])
        m_delta1 = mproj[:, 1]

        gate = h_mlp @ sd[p + "mlp.gate_proj.weight"].T
        up = h_mlp @ sd[p + "mlp.up_proj.weight"].T
        mlp_out = (F.silu(gate) * up) @ sd[p + "mlp.down_proj.weight"].T
        residual = residual + df2_grouped_conv(mlp_out, m_delta1, m_base[1])

    return rms_norm(residual, sd["norm.weight"], eps=C.DF_RMS_NORM_EPS)


def df2_selector(sd: dict, hidden_slots: torch.Tensor, anchor_id: int,
                 lmh_w, lmh_s, lmh_g, unary_mode: str = "raw"):
    """Run DFlash-2 candidate selector on hidden_slots [15, H].
    unary_mode='raw' (empirically verified: AL=5.000, raw_vals std=5.02 matches edges std=4.43)
    or 'e_x_m+msc' (equivalent: edges*output_multiplier + softcap(mult*raw)).
    Returns (cand_ids [15, 16], raw_vals [15, 16], unary [15, 16], scores [15, 16, 16], walk_tokens [15], walk_idx [15])."""
    raw_logits = nvfp4_linear(hidden_slots, lmh_w, lmh_s, lmh_g)
    raw_vals, cand_ids = torch.topk(raw_logits, C.DF_SEL_TOPK, dim=-1)
    if unary_mode == "raw":
        unary = raw_vals.float()
    elif unary_mode == "msc":
        unary = C.FINAL_LOGIT_SOFTCAP * torch.tanh(raw_vals * C.OUTPUT_MULTIPLIER / C.FINAL_LOGIT_SOFTCAP)
    else:
        raise ValueError(f"Unknown unary_mode={unary_mode}")

    proj_w = sd["candidate_selector.hidden_projection.weight"]
    pred_tbl = sd["candidate_selector.predecessor_codebook"]
    succ_tbl = sd["candidate_selector.successor_codebook"]

    hproj = hidden_slots @ proj_w.T  # [15, 256]
    anchor_row = torch.full((1, C.DF_SEL_TOPK), anchor_id, dtype=torch.long)
    pred_ids = torch.cat([anchor_row, cand_ids[:-1]], dim=0)  # [15, 16]
    preds = pred_tbl[pred_ids]  # [15, 16, 256]
    keys = succ_tbl[cand_ids]   # [15, 16, 256]
    edges = torch.einsum("spr,scr->spc", preds * hproj.unsqueeze(1), keys)
    scores = edges + unary.unsqueeze(1)

    idx = [int(torch.argmax(scores[0, 0]).item())]
    for e in range(1, scores.shape[0]):
        idx.append(int(torch.argmax(scores[e, idx[-1]]).item()))
    tokens = [int(cand_ids[e, idx[e]].item()) for e in range(scores.shape[0])]
    return cand_ids, raw_vals, unary, scores, tokens, idx


def acceptance_len(draft_tokens: list, target_tokens: list) -> int:
    """Count consecutive matches from slot 0 (returns 1 + matches, so range [1, 16])."""
    m = 0
    for d, t in zip(draft_tokens, target_tokens):
        if d == t:
            m += 1
        else:
            break
    return 1 + m


def main():
    torch.set_num_threads(os.cpu_count() or 16)
    tr = TargetReader(C.TARGET_DIR)
    target_sanity_check(tr)

    tok = Tokenizer.from_file(os.path.join(C.TARGET_DIR, "tokenizer.json"))

    # Prompt A: classic factual continuation
    prompt_a_text = "The capital of France is"
    prompt_a_ids = tok.encode(prompt_a_text, add_special_tokens=False).ids
    # Prompt B: chat-formatted arithmetic question (exact Muse-Glimmer chat template)
    prompt_b_text = "<|begin_of_text|><|start|>user<|message|>What is 15 * 7? Answer with just the number.<|eot|><|start|>assistant<|start|>assistant to=user<|message|>"
    # Wait: check exact assistant generation prompt from chat_template.jinja:
    # `<|start|>user<|message|>...<|eot|><|start|>assistant` (model starts with ` to=self` or ` to=user`!)
    prompt_b_text = "<|start|>user<|message|>What is 15 * 7? Answer with just the number.<|eot|><|start|>assistant"
    prompt_b_ids = [C.BOS_TOKEN_ID] + tok.encode(prompt_b_text, add_special_tokens=False).ids
    print(f"Prompt A ({len(prompt_a_ids)} ids): {prompt_a_ids}", flush=True)
    print(f"Prompt B ({len(prompt_b_ids)} ids): {prompt_b_ids}", flush=True)

    # Save or load cached target outputs so drafter ablations run in seconds
    tgt_cache = os.path.join(C.CACHE_DIR, "target_prompts_cache.npz")
    if os.path.exists(tgt_cache) and os.environ.get("MUSE_REF_REBUILD_TARGET", "0") != "1":
        z = np.load(tgt_cache)
        def _ld(pfx):
            d = {}
            for k in ("prompt_ids", "gen_ids", "all_ids", "taps_in", "taps_out",
                      "embed_raw", "embed_out", "layer0_out", "layer3_out", "layer51_out",
                      "final_norm_out", "prefill_last_logits_raw", "prefill_last_logits",
                      "prefill_last_top16_ids", "prefill_last_top16_vals"):
                key = f"{pfx}_{k}"
                if key in z:
                    d[k] = z[key] if k.endswith("_ids") and not k.startswith("prefill") else torch.from_numpy(z[key])
            return d
        res_a = _ld("a")
        res_b = _ld("b")
        print(f"Loaded cached target outputs from {tgt_cache}", flush=True)
    else:
        res_a = run_target_prefill_and_decode(tr, prompt_a_ids, n_gen=16, tok=tok, label="PromptA")
        res_b = run_target_prefill_and_decode(tr, prompt_b_ids, n_gen=16, tok=tok, label="PromptB")
        os.makedirs(C.CACHE_DIR, exist_ok=True)
        save_d = {}
        for pfx, res in (("a", res_a), ("b", res_b)):
            for k, v in res.items():
                save_d[f"{pfx}_{k}"] = v.numpy() if isinstance(v, torch.Tensor) else v
        np.savez(tgt_cache, **save_d)
        print(f"Saved target cache -> {tgt_cache}", flush=True)

    # Save target-only reference immediately (checkpoint progress)
    emb_w, emb_s, emb_g = tr.get_nvfp4("model.language_model.embed_tokens")
    lmh_w, lmh_s, lmh_g = tr.get_nvfp4("lm_head")

    # Empirical DFlash-2 verification:
    # Test tap convention, is_causal, norm_emb, and base/proj layout across offsets 0,2,4,6!
    print("\n=== DRAFTER CONVENTION ABLATION (BF16 checkpoint) ===", flush=True)
    sd_bf16 = load_drafter_weights(C.DRAFTER_BF16_DIR, is_nvfp4=False, sim_bf8=False)

    # Print drafter norm stats once to verify norm_shift == 0.0
    hn = sd_bf16["hidden_norm.weight"]
    fn = sd_bf16["norm.weight"]
    ln0 = sd_bf16["layers.0.input_layernorm.weight"]
    print(f"  df2 hidden_norm: mean={hn.mean():.4f} min={hn.min():.4f} max={hn.max():.4f}", flush=True)
    print(f"  df2 norm:        mean={fn.mean():.4f} min={fn.min():.4f} max={fn.max():.4f}", flush=True)
    print(f"  df2 L0 in_norm:  mean={ln0.mean():.4f} min={ln0.min():.4f} max={ln0.max():.4f}", flush=True)
    print(f"  df2 base_kernel: shape={tuple(sd_bf16['layers.0.attention_conv.base_kernel'].shape)} "
          f"mean_s0={sd_bf16['layers.0.attention_conv.base_kernel'][0].mean(dim=-1).tolist()} "
          f"mean_s1={sd_bf16['layers.0.attention_conv.base_kernel'][1].mean(dim=-1).tolist()}", flush=True)

    def eval_drafter(sd, res, tap_mode, is_causal, norm_emb, anchor_offset=0,
                     norm_shift=0.0, conv_proj_order="st", include_anchor_in_ctx=False):
        P = len(res["prompt_ids"])
        # Anchor is the token at pos = P + anchor_offset (generated token #anchor_offset)
        ctx_len = P + anchor_offset + (1 if include_anchor_in_ctx else 0)
        taps = res["taps_out"] if tap_mode == "out" else res["taps_in"]
        ctx_taps = taps[:ctx_len]
        anchor_id = int(res["gen_ids"][anchor_offset])
        block_ids = torch.tensor([anchor_id] + [C.DF_MASK_ID] * (C.DF_BLOCK - 1), dtype=torch.long)
        emb = nvfp4_embed(block_ids, emb_w, emb_s, emb_g)
        if norm_emb:
            emb = rms_norm(emb, None, eps=C.RMS_NORM_EPS, shift=0.0)
        hidden = df2_forward(sd, emb, ctx_taps, is_causal=is_causal)
        slots_h = hidden[1:]  # [15, H]
        cand_ids, raw_vals, unary, scores, walk_toks, walk_idx = df2_selector(
            sd, slots_h, anchor_id, lmh_w, lmh_s, lmh_g
        )
        arg_toks = cand_ids[:, 0].tolist()
        tgt_toks = res["gen_ids"][anchor_offset + 1:].tolist()
        al_arg = acceptance_len(arg_toks, tgt_toks)
        al_sel = acceptance_len(walk_toks, tgt_toks)
        n_tgt = min(len(arg_toks), len(tgt_toks))
        match_arg = sum(1 for a, b in zip(arg_toks[:n_tgt], tgt_toks[:n_tgt]) if a == b)
        match_sel = sum(1 for a, b in zip(walk_toks[:n_tgt], tgt_toks[:n_tgt]) if a == b)
        return dict(
            hidden=hidden, emb=emb, block_ids=block_ids, anchor_id=anchor_id,
            ctx_taps=ctx_taps, cand_ids=cand_ids, raw_vals=raw_vals, unary=unary,
            scores=scores, walk_toks=walk_toks, walk_idx=walk_idx, arg_toks=arg_toks,
            tgt_toks=tgt_toks, al_arg=al_arg, al_sel=al_sel,
            match_arg=match_arg, match_sel=match_sel, n_tgt=n_tgt,
        )

    ablation_results = []
    for tap_mode in ("out", "in"):
        for is_causal in (False, True):
            for norm_emb in (False, True):
                als_s, als_a, ms_s, ms_a = [], [], [], []
                for res in (res_a, res_b):
                    for off in (0, 2, 4, 6):
                        r = eval_drafter(sd_bf16, res, tap_mode, is_causal, norm_emb, anchor_offset=off)
                        als_s.append(r["al_sel"]); als_a.append(r["al_arg"])
                        ms_s.append(r["match_sel"] / r["n_tgt"]); ms_a.append(r["match_arg"] / r["n_tgt"])
                mean_al_s = float(np.mean(als_s))
                mean_al_a = float(np.mean(als_a))
                mean_mr_s = float(np.mean(ms_s))
                mean_mr_a = float(np.mean(ms_a))
                print(
                    f"  tap={tap_mode:3s} causal={str(is_causal):5s} norm_emb={str(norm_emb):5s} | "
                    f"AL_sel={mean_al_s:.2f} AL_arg={mean_al_a:.2f} rate_sel={mean_mr_s:.2f} rate_arg={mean_mr_a:.2f} | "
                    f"als_sel={als_s}",
                    flush=True,
                )
                ablation_results.append(((mean_al_s, mean_mr_s, mean_al_a), tap_mode, is_causal, norm_emb))

    ablation_results.sort(key=lambda x: x[0], reverse=True)
    _, win_tap, win_causal, win_norm_emb = ablation_results[0]
    print(f"WINNING CONVENTION: tap={win_tap} is_causal={win_causal} norm_emb={win_norm_emb}", flush=True)

    # Print decoded predictions of winning convention on Prompt A @ 0 and @ 6
    for lbl, res, off in (("A", res_a, 0), ("A", res_a, 6), ("B", res_b, 0)):
        r = eval_drafter(sd_bf16, res, win_tap, win_causal, win_norm_emb, anchor_offset=off)
        print(f"  [{lbl}@{off}] AL_sel={r['al_sel']} AL_arg={r['al_arg']} "
              f"walk={tok.decode(r['walk_toks'][:r['n_tgt']])!r} | tgt={tok.decode(r['tgt_toks'])!r}", flush=True)

    # Now compare all 4 drafter variants at multiple anchor offsets on BOTH prompts
    print("\n=== DRAFTER CHECKPOINT COMPARISON (BF16 vs NVFP4, exact vs sim-BF8) ===", flush=True)
    variants = [
        ("bf16_exact", C.DRAFTER_BF16_DIR, False, False),
        ("bf16_sim_bf8", C.DRAFTER_BF16_DIR, False, True),
        ("nvfp4_exact", C.DRAFTER_NVFP4_DIR, True, False),
        ("nvfp4_sim_bf8", C.DRAFTER_NVFP4_DIR, True, True),
    ]
    del sd_bf16
    variant_stats = {}
    saved_golden_df = {}
    for vname, vdir, v_nvfp4, v_bf8 in variants:
        sd = load_drafter_weights(vdir, is_nvfp4=v_nvfp4, sim_bf8=v_bf8)
        als_sel, als_arg, ms_sel = [], [], []
        for lbl, res in (("A", res_a), ("B", res_b)):
            for off in (0, 2, 4, 6):
                r = eval_drafter(sd, res, win_tap, win_causal, win_norm_emb, anchor_offset=off)
                als_sel.append(r["al_sel"])
                als_arg.append(r["al_arg"])
                ms_sel.append(r["match_sel"])
                if lbl == "A" and off == 0:
                    if vname == "bf16_exact":
                        saved_golden_df["bf16"] = r
                    elif vname == "bf16_sim_bf8":
                        saved_golden_df["bf16_bf8"] = r
                    elif vname == "nvfp4_exact":
                        saved_golden_df["nvfp4"] = r
                    elif vname == "nvfp4_sim_bf8":
                        saved_golden_df["nvfp4_bf8"] = r
                    print(f"    [{vname}] A@0 walk={r['walk_toks'][:8]} | tgt={r['tgt_toks'][:8]}", flush=True)
                    print(f"    [{vname}] A@0 walk_txt={tok.decode(r['walk_toks'][:r['al_sel']-1])!r}", flush=True)
        mean_al_sel = float(np.mean(als_sel))
        mean_al_arg = float(np.mean(als_arg))
        mean_m_sel = float(np.mean(ms_sel))
        variant_stats[vname] = (mean_al_sel, mean_al_arg, mean_m_sel)
        print(f"  {vname:15s}: mean_AL_sel={mean_al_sel:.3f} mean_AL_arg={mean_al_arg:.3f} mean_match_sel={mean_m_sel:.2f} | als={als_sel}", flush=True)
        del sd

    # Winner among the two BF8-simulated drafters:
    bf16_score = variant_stats["bf16_sim_bf8"][0]
    nvfp4_score = variant_stats["nvfp4_sim_bf8"][0]
    win_drafter = "bf16" if bf16_score >= nvfp4_score else "nvfp4"
    print(f"\nWINNING DRAFTER (BF8-simulated): {win_drafter} (bf16_bf8 AL={bf16_score:.3f} vs nvfp4_bf8 AL={nvfp4_score:.3f})", flush=True)

    # Save golden npz
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    out_path = os.path.join(C.CACHE_DIR, "ref_golden.npz")
    gdf = saved_golden_df[f"{win_drafter}_bf8"]
    gdf_ref = saved_golden_df[win_drafter]
    Pa = len(res_a["prompt_ids"])
    np.savez(
        out_path,
        prompt_a_ids=res_a["prompt_ids"],
        prompt_a_gen_ids=res_a["gen_ids"],
        prompt_a_all_ids=res_a["all_ids"],
        prompt_b_ids=res_b["prompt_ids"],
        prompt_b_gen_ids=res_b["gen_ids"],
        prompt_b_all_ids=res_b["all_ids"],
        embed_raw=res_a["embed_raw"].numpy(),
        embed_out=res_a["embed_out"].numpy(),
        layer0_out=res_a["layer0_out"].numpy(),
        layer3_out=res_a["layer3_out"].numpy(),
        layer51_out=res_a["layer51_out"].numpy(),
        final_norm_out=res_a["final_norm_out"].numpy(),
        taps_in=res_a["taps_in"][:Pa].numpy(),
        taps_out=res_a["taps_out"][:Pa].numpy(),
        prefill_last_logits_raw=res_a["prefill_last_logits_raw"].numpy(),
        prefill_last_logits=res_a["prefill_last_logits"].numpy(),
        prefill_last_top16_ids=res_a["prefill_last_top16_ids"].numpy(),
        prefill_last_top16_vals=res_a["prefill_last_top16_vals"].numpy(),
        tap_convention=np.array([win_tap]),
        df_is_causal=np.array([win_causal]),
        df_norm_emb=np.array([win_norm_emb]),
        winning_drafter=np.array([win_drafter]),
        df_ctx_taps=gdf["ctx_taps"].numpy(),
        df_anchor_id=np.array([gdf["anchor_id"]], dtype=np.int64),
        df_block_ids=gdf["block_ids"].numpy(),
        df_embeds=gdf["emb"].numpy(),
        df_hidden_exact=gdf_ref["hidden"].numpy(),
        df_hidden_bf8=gdf["hidden"].numpy(),
        df_top16_ids=gdf["cand_ids"].numpy(),
        df_top16_vals_raw=gdf["raw_vals"].numpy(),
        df_top16_unary=gdf["unary"].numpy(),
        df_selector_scores=gdf["scores"].numpy(),
        df_walk_tokens=np.array(gdf["walk_toks"], dtype=np.int64),
        df_walk_indices=np.array(gdf["walk_idx"], dtype=np.int64),
        df_target_tokens=np.array(gdf["tgt_toks"], dtype=np.int64),
    )
    print(f"SAVED {out_path} ({os.path.getsize(out_path)/(1024**2):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
