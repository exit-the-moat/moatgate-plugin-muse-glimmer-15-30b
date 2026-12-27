#!/usr/bin/env python3
"""Multi-process packer for Muse-Glimmer-1.5-30B-NVFP4 target (bsfp4 dense layout)
and its winning DFlash-2 drafter (BF8 linear weights + BF16 norms/convs/selector).

Target bsfp4 dense layout (exact match to ink_bsfp4.py & bsfp4_dense, SWAP=1, BT=4):
  codes : uint32 RM [1, 1, NT * NB, BT * 128]  (BT*512 = 2048 B/row, row = nt*NB + b)
  scales: uint32 RM [1, 1, NT, SPG // 4]       (SPG B/row; 0..ext-1 = transposed face-major
          E4M3 scale tile image; goff..goff+127 = per-nt g as (bf16_hi | bf16_lo<<16) x 32)
  Fused projections:
    qkvg: [q_loc, kv_loc, kv_loc, q_loc] (each aligned to 32-col tiles, exact per-nt g!)
    gu  : [gate_loc (0..NT/2-1), up_loc (NT/2..NT-1)] (matches FUSE_SWIGLU=1!)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import sys
import time
from typing import Optional
import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_cfg as C


def _face(t: np.ndarray) -> np.ndarray:
    """[..., 32, 32] -> [..., 1024] face-major."""
    s = t.shape[:-2]
    return t.reshape(*s, 2, 16, 2, 16).swapaxes(-3, -2).reshape(*s, 1024)


def _unface(f: np.ndarray) -> np.ndarray:
    """[..., 1024] face-major -> [..., 32, 32]."""
    s = f.shape[:-1]
    return f.reshape(*s, 2, 2, 16, 16).swapaxes(-3, -2).reshape(*s, 32, 32)


def _g_to_words(g_vec: np.ndarray) -> np.ndarray:
    """Convert float32 [NT] -> uint32 [NT] packed as (bf16_hi | bf16_lo << 16)."""
    gt = torch.from_numpy(np.ascontiguousarray(g_vec, dtype=np.float32))
    ghi = gt.bfloat16()
    glo = (gt - ghi.float()).bfloat16()
    hi = ghi.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF
    lo = glo.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF
    return hi | (lo << 16)


def pack_dense_bsfp4(w_u8: np.ndarray, s_u8: np.ndarray, g_vec: np.ndarray,
                     bt: int = C.BSFP4_BT, swap: bool = C.BSFP4_SWAP):
    """Pack a single dense NVFP4 matrix [N, K//2] uint8 + [N, K//16] uint8 (E4M3 raw bytes)
    + g_vec [NT] float32 into (codes_u32, scales_u32, meta_dict)."""
    N, KB = w_u8.shape
    K = KB * 2
    assert N % 32 == 0 and K % 32 == 0, f"Shape {(N, K)} not multiple of 32"
    KT, NT = K // 32, N // 32
    assert KT % bt == 0, f"KT={KT} not divisible by BT={bt}"
    assert s_u8.shape == (N, K // 16), f"s_u8 {s_u8.shape} != {(N, K // 16)}"
    assert len(g_vec) == NT, f"g_vec {len(g_vec)} != {NT}"
    NB = KT // bt

    # Unpack E2M1 nibbles (low = even col, high = odd col), canonicalize -0 (8) -> +0 (0)
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = w_u8 & 0x0F
    nib[:, 1::2] = w_u8 >> 4
    nib[nib == 8] = 0

    # Tile into [NT, KT, 32, 32]: SWAP=1 -> [NT, KT, n, k]
    if swap:
        t = nib.reshape(NT, 32, KT, 32).transpose(0, 2, 1, 3)
    else:
        t = nib.reshape(NT, 32, KT, 32).transpose(0, 2, 3, 1)
    fo = _face(np.ascontiguousarray(t))  # [NT, KT, 1024]
    codes = (fo[:, :, 0::2] | (fo[:, :, 1::2] << 4)).astype(np.uint8)
    codes_u32 = np.ascontiguousarray(codes).reshape(NT * NB, bt * 512).view(np.uint32).reshape(1, 1, NT * NB, bt * 128)

    # Scales image
    NSO = (KT + 15) // 16
    ext, goff, spg = C.s_layout(KT, swap=swap)
    simg = np.zeros((NT, NSO * 32, 32), dtype=np.uint8)
    simg[:, :2 * KT, :] = s_u8.reshape(NT, 32, 2 * KT).transpose(0, 2, 1)
    simg = simg.reshape(NT, NSO, 32, 32)
    if swap:
        simg = np.ascontiguousarray(simg.swapaxes(-1, -2))
    simg = _face(simg).reshape(NT, NSO * 1024)

    scales = np.zeros((NT, spg), dtype=np.uint8)
    scales[:, :ext] = simg[:, :ext]
    gw = _g_to_words(g_vec)
    scales[:, goff:goff + 128] = np.repeat(gw[:, None], 32, axis=1).view(np.uint8).reshape(NT, 128)
    scales_u32 = np.ascontiguousarray(scales).view(np.uint32).reshape(1, 1, NT, spg // 4)

    meta = dict(K=K, N=N, KT=KT, NT=NT, NB=NB, BT=bt, ext=ext, goff=goff, spg=spg, swap=int(swap))
    return codes_u32, scales_u32, meta


def verify_packed_roundtrip(codes_u32: np.ndarray, scales_u32: np.ndarray,
                            w_u8: np.ndarray, s_u8: np.ndarray, g_vec: np.ndarray,
                            bt: int = C.BSFP4_BT, swap: bool = C.BSFP4_SWAP):
    """Exact bit-for-bit verification of packed codes & scales against source NVFP4."""
    N, KB = w_u8.shape
    K = KB * 2
    KT, NT = K // 32, N // 32
    NB = KT // bt
    ext, goff, spg = C.s_layout(KT, swap=swap)
    NSO = (KT + 15) // 16

    # Unpack codes
    cb = codes_u32.view(np.uint8).reshape(NT, KT, 512)
    fo = np.empty((NT, KT, 1024), dtype=np.uint8)
    fo[:, :, 0::2] = cb & 0x0F
    fo[:, :, 1::2] = cb >> 4
    t = _unface(fo)
    if swap:
        nib = t.transpose(0, 2, 1, 3).reshape(N, K)
    else:
        nib = t.transpose(0, 3, 1, 2).reshape(N, K)

    src_nib = np.empty((N, K), dtype=np.uint8)
    src_nib[:, 0::2] = w_u8 & 0x0F
    src_nib[:, 1::2] = w_u8 >> 4
    src_nib[src_nib == 8] = 0
    assert np.array_equal(nib, src_nib), "CODE ROUNDTRIP MISMATCH"

    # Unpack scales
    sb = scales_u32.view(np.uint8).reshape(NT, spg)
    simg = np.zeros((NT, NSO * 1024), dtype=np.uint8)
    simg[:, :ext] = sb[:, :ext]
    st = _unface(simg.reshape(NT, NSO, 1024))
    if swap:
        st = st.swapaxes(-1, -2)
    sc_rec = st.reshape(NT, NSO * 32, 32)[:, :2 * KT, :].transpose(0, 2, 1).reshape(N, 2 * KT)
    assert np.array_equal(sc_rec, s_u8), "SCALE ROUNDTRIP MISMATCH"

    # Unpack g
    gw = sb[:, goff:goff + 128].copy().view(np.uint32).reshape(NT, 32)
    assert np.all(gw == gw[:, :1]), "G WORD NOT REPEATED 32X"
    hi_i16 = (gw[:, 0] & 0xFFFF).astype(np.uint16).view(np.int16)
    lo_i16 = (gw[:, 0] >> 16).astype(np.uint16).view(np.int16)
    g_rec = torch.from_numpy(hi_i16).view(torch.bfloat16).float() + torch.from_numpy(lo_i16).view(torch.bfloat16).float()
    max_g_err = float((g_rec - torch.from_numpy(g_vec.astype(np.float32))).abs().max().item())
    rel_g_err = max_g_err / max(float(np.abs(g_vec).max()), 1e-12)
    assert rel_g_err < 2e-5, f"G ROUNDTRIP REL ERR {rel_g_err}"
    return rel_g_err


def _read_nvfp4(handles, wmap, model_dir, prefix):
    def get(k):
        fn = wmap[k] if wmap else "model.safetensors"
        h = handles.get(fn)
        if h is None:
            h = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
            handles[fn] = h
        return h.get_tensor(k)
    w = get(prefix + ".weight").numpy()
    s = get(prefix + ".weight_scale").view(torch.uint8).numpy()
    g = float(get(prefix + ".weight_scale_2").reshape(-1)[0].item())
    return w, s, g


def _save_pair(out_dir, stem, codes_u32, scales_u32):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{stem}.codes.npy"), codes_u32)
    np.save(os.path.join(out_dir, f"{stem}.scales.npy"), scales_u32)


def pack_layer_worker(args):
    layer, tps, model_dir, wmap, out_root, verify = args
    handles = {}
    p = C.target_key_prefix(layer)
    qw, qs, qg = _read_nvfp4(handles, wmap, model_dir, p + "self_attn.q_proj")
    kw, ks, kg = _read_nvfp4(handles, wmap, model_dir, p + "self_attn.k_proj")
    vw, vs, vg = _read_nvfp4(handles, wmap, model_dir, p + "self_attn.v_proj")
    gw, gs, gg = _read_nvfp4(handles, wmap, model_dir, p + "self_attn.gate_proj")
    ow, os_, og = _read_nvfp4(handles, wmap, model_dir, p + "self_attn.o_proj")
    fgw, fgs, fgg = _read_nvfp4(handles, wmap, model_dir, p + "mlp.gate_proj")
    fuw, fus, fug = _read_nvfp4(handles, wmap, model_dir, p + "mlp.up_proj")
    fdw, fds, fdg = _read_nvfp4(handles, wmap, model_dir, p + "mlp.down_proj")

    metas = {}
    for tp in tps:
        cfg = C.get_tp_config(tp)
        for r in range(tp):
            rdir = os.path.join(out_root, f"tp{tp}", f"r{r}")
            q0, q1 = cfg.q_head_slice(r)
            k0, k1 = cfg.kv_head_slice(r)
            i0, i1 = cfg.i_slice(r)
            qr0, qr1 = q0 * C.HD, q1 * C.HD
            kr0, kr1 = k0 * C.HD, k1 * C.HD

            # 1. fused qkvg
            wqkvg = np.concatenate([qw[qr0:qr1], kw[kr0:kr1], vw[kr0:kr1], gw[qr0:qr1]], axis=0)
            sqkvg = np.concatenate([qs[qr0:qr1], ks[kr0:kr1], vs[kr0:kr1], gs[qr0:qr1]], axis=0)
            gqkvg = np.concatenate([
                np.full((qr1 - qr0) // 32, qg, np.float32),
                np.full((kr1 - kr0) // 32, kg, np.float32),
                np.full((kr1 - kr0) // 32, vg, np.float32),
                np.full((qr1 - qr0) // 32, gg, np.float32),
            ])
            cu, su, m = pack_dense_bsfp4(wqkvg, sqkvg, gqkvg)
            if verify and layer == 0 and r == 0:
                verify_packed_roundtrip(cu, su, wqkvg, sqkvg, gqkvg)
            _save_pair(rdir, f"l{layer:02d}.qkvg", cu, su)
            if r == 0:
                metas[(tp, "qkvg")] = m

            # 2. o_proj (shard K cols)
            wo = ow[:, qr0 // 2:qr1 // 2]
            so = os_[:, qr0 // 16:qr1 // 16]
            go = np.full(wo.shape[0] // 32, og, np.float32)
            cu, su, m = pack_dense_bsfp4(wo, so, go)
            if verify and layer == 0 and r == 0:
                verify_packed_roundtrip(cu, su, wo, so, go)
            _save_pair(rdir, f"l{layer:02d}.o", cu, su)
            if r == 0:
                metas[(tp, "o")] = m

            # 3. fused gu (gate 0..NT/2-1, up NT/2..NT-1)
            wgu = np.concatenate([fgw[i0:i1], fuw[i0:i1]], axis=0)
            sgu = np.concatenate([fgs[i0:i1], fus[i0:i1]], axis=0)
            ggu = np.concatenate([
                np.full((i1 - i0) // 32, fgg, np.float32),
                np.full((i1 - i0) // 32, fug, np.float32),
            ])
            cu, su, m = pack_dense_bsfp4(wgu, sgu, ggu)
            if verify and layer == 0 and r == 0:
                verify_packed_roundtrip(cu, su, wgu, sgu, ggu)
            _save_pair(rdir, f"l{layer:02d}.gu", cu, su)
            if r == 0:
                metas[(tp, "gu")] = m

            # 4. dn (shard K cols)
            wdn = fdw[:, i0 // 2:i1 // 2]
            sdn = fds[:, i0 // 16:i1 // 16]
            gdn = np.full(wdn.shape[0] // 32, fdg, np.float32)
            cu, su, m = pack_dense_bsfp4(wdn, sdn, gdn)
            if verify and layer == 0 and r == 0:
                verify_packed_roundtrip(cu, su, wdn, sdn, gdn)
            _save_pair(rdir, f"l{layer:02d}.dn", cu, su)
            if r == 0:
                metas[(tp, "dn")] = m

    return layer, metas


def pack_lmhead(model_dir, wmap, out_root, tps, verify=True, handles=None):
    if handles is None:
        handles = {}
    lw, ls, lg = _read_nvfp4(handles, wmap, model_dir, "lm_head")
    pad_rows = C.V_PAD - lw.shape[0]
    assert pad_rows >= 0
    if pad_rows > 0:
        lw_p = np.concatenate([lw, np.zeros((pad_rows, lw.shape[1]), dtype=np.uint8)], axis=0)
        ls_p = np.concatenate([ls, np.zeros((pad_rows, ls.shape[1]), dtype=np.uint8)], axis=0)
    else:
        lw_p, ls_p = lw, ls

    lm_metas = {}
    for tp in tps:
        cfg = C.get_tp_config(tp)
        for r in range(tp):
            v0, v1 = cfg.v_slice(r)
            wv = lw_p[v0:v1]
            sv = ls_p[v0:v1]
            gv = np.full((v1 - v0) // 32, lg, np.float32)
            cu, su, m = pack_dense_bsfp4(wv, sv, gv)
            if verify and r == tp - 1:
                verify_packed_roundtrip(cu, su, wv, sv, gv)
            _save_pair(os.path.join(out_root, f"tp{tp}", f"r{r}"), "lm_head", cu, su)
            if r == 0:
                lm_metas[tp] = m
        print(f"Packed lm_head tp{tp}: {lm_metas[tp]}", flush=True)
    return lm_metas


def pack_common_and_lmhead(model_dir, wmap, out_root, tps, verify=True):
    handles = {}
    common_dir = os.path.join(out_root, "common")
    os.makedirs(common_dir, exist_ok=True)

    # 1. Embed table (raw NVFP4 for fast row-wise CPU lookup)
    ew, es, eg = _read_nvfp4(handles, wmap, model_dir, "model.language_model.embed_tokens")
    np.savez(os.path.join(common_dir, "embed_nvfp4.npz"),
             weight=ew, scale=es, scale2=np.array([eg], dtype=np.float32))
    print(f"Saved embed_nvfp4.npz: weight={ew.shape} scale={es.shape} g={eg:.8g}", flush=True)

    # 2. Layer norms with +1.0 pre-applied, final norm with 0.0 shift
    norms = {}
    def get_t(k):
        fn = wmap[k] if wmap else "model.safetensors"
        h = handles.get(fn)
        if h is None:
            h = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
            handles[fn] = h
        return h.get_tensor(k).float().numpy()

    for l in range(C.NL):
        p = C.target_key_prefix(l)
        for nm in ("input_layernorm", "post_attention_layernorm",
                   "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            norms[f"l{l:02d}.{nm}"] = (get_t(p + nm + ".weight") + C.LAYER_NORM_SHIFT).astype(np.float32)
    norms["final_norm"] = (get_t("model.language_model.norm.weight") + C.FINAL_NORM_SHIFT).astype(np.float32)
    np.savez(os.path.join(common_dir, "norms.npz"), **norms)
    print(f"Saved norms.npz ({len(norms)} arrays, layer shift=+{C.LAYER_NORM_SHIFT}, final shift=+{C.FINAL_NORM_SHIFT})", flush=True)

    # 3. LM Head padded to V_PAD=202752 and sharded for each TP
    return pack_lmhead(model_dir, wmap, out_root, tps, verify=verify, handles=handles)


def _write_tp_meta(out_root: str, tp: int, all_metas: dict, lm_metas: dict) -> str:
    mpath = os.path.join(out_root, f"tp{tp}", "meta.json")
    existing = {}
    if os.path.exists(mpath):
        with open(mpath) as f:
            existing = json.load(f).get("projections", {})
    tp_meta = {
        "tp": tp,
        "bt": C.BSFP4_BT,
        "swap": int(C.BSFP4_SWAP),
        "v_orig": C.V,
        "v_pad": C.V_PAD,
        "nl": C.NL,
        "projections": dict(existing),
    }
    for proj in ("qkvg", "o", "gu", "dn"):
        if (tp, proj) in all_metas:
            tp_meta["projections"][proj] = all_metas[(tp, proj)]
    if tp in lm_metas:
        tp_meta["projections"]["lm_head"] = lm_metas[tp]
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    tmp_path = mpath + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(tp_meta, f, indent=2)
    os.replace(tmp_path, mpath)
    return mpath


def ensure_tp_cache(
    cache_dir: str,
    tp: int,
    model_dir: Optional[str] = None,
    workers: Optional[int] = None,
    verify: bool = False,
) -> str:
    """Return path to cache_dir/tp{tp}, auto-packing CPU-only from model_dir if meta.json is missing."""
    tp = int(tp)
    cache_dir = C.resolve_cache_dir(cache_dir)
    tp_dir = os.path.join(cache_dir, f"tp{tp}")
    mpath = os.path.join(tp_dir, "meta.json")
    if os.path.isfile(mpath):
        return tp_dir

    mdir = C.resolve_model_dir(model_dir)
    if not mdir or not os.path.isdir(mdir):
        raise FileNotFoundError(
            f"tp{tp} packed weight cache not found at {mpath} and MUSE_MODEL_DIR={mdir!r} is unavailable"
        )
    idx_path = os.path.join(mdir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wmap = json.load(f).get("weight_map", {})
    else:
        wmap = {}

    t0 = time.time()
    n_workers = workers if workers is not None else int(
        os.environ.get("MUSE_PACK_WORKERS") or min(8, max(1, os.cpu_count() or 4))
    )
    print(f"[MusePack] packing tp{tp} cache into {tp_dir} from {mdir} (workers={n_workers})...", flush=True)
    lm_metas = pack_lmhead(mdir, wmap, cache_dir, [tp], verify=verify)

    layers = list(range(C.NL))
    tasks = [(l, [tp], mdir, wmap, cache_dir, verify) for l in layers]
    all_metas = {}
    if n_workers <= 1 or len(tasks) == 1:
        for task in tasks:
            l, ms = pack_layer_worker(task)
            all_metas.update(ms)
            if l % 8 == 0 or l == layers[-1]:
                print(f"[MusePack] packing tp{tp} cache: layer {l + 1}/{len(layers)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        done = 0
        # Use spawn so packing is 100% CPU-safe even if the parent process already opened TT-Metal devices.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for l, ms in ex.map(pack_layer_worker, tasks):
                all_metas.update(ms)
                done += 1
                if done % 8 == 0 or done == len(tasks):
                    print(f"[MusePack] packing tp{tp} cache: {done}/{len(tasks)} layers (last={l:02d}, {time.time() - t0:.1f}s)", flush=True)

    _write_tp_meta(cache_dir, tp, all_metas, lm_metas)
    print(f"[MusePack] DONE packing tp{tp} cache ({len(layers)} layers + lm_head) in {time.time() - t0:.1f}s -> {mpath}", flush=True)
    return tp_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=C.CACHE_DIR)
    ap.add_argument("--layers", default="all", help="'all' or comma list e.g. '0,1'")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--skip-common", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    with open(os.path.join(C.TARGET_DIR, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]

    lm_metas = {}
    if not args.skip_common:
        lm_metas = pack_common_and_lmhead(C.TARGET_DIR, wmap, args.out, args.tp, verify=not args.no_verify)

    layers = list(range(C.NL)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    tasks = [(l, args.tp, C.TARGET_DIR, wmap, args.out, not args.no_verify) for l in layers]
    all_metas = {}
    if args.workers <= 1 or len(tasks) == 1:
        for task in tasks:
            l, ms = pack_layer_worker(task)
            all_metas.update(ms)
            if l % 8 == 0 or l == layers[-1]:
                print(f"  packed layer {l:02d} ({time.time()-t0:.1f}s)", flush=True)
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for l, ms in ex.map(pack_layer_worker, tasks):
                all_metas.update(ms)
                done += 1
                if done % 8 == 0 or done == len(tasks):
                    print(f"  packed {done}/{len(tasks)} layers (last={l:02d}, {time.time()-t0:.1f}s)", flush=True)

    for tp in args.tp:
        mpath = _write_tp_meta(args.out, tp, all_metas, lm_metas)
        print(f"Wrote {mpath}", flush=True)

    print(f"DONE packing {len(layers)} layers for TP={args.tp} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
