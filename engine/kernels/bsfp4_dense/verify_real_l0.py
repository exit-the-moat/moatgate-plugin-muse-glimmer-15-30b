# SPDX-License-Identifier: Apache-2.0
"""Verify bsfp4_dense Kernels A, B, C on real packed Layer 0 Muse-Glimmer-1.5-30B-NVFP4 weights (TP4 r0)."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import ttnn

sys.path.insert(0, "/opt/muse15")
from kernels.bsfp4_dense import Bs2BfDense, BsDenseMM, BsLmhTopK, to_bs_dense_w, s_layout

def pcc(a, b):
    x = a.double().reshape(-1); y = b.double().reshape(-1)
    vx = x - x.mean(); vy = y - y.mean()
    return float((vx @ vy) / (vx.norm() * vy.norm()))

def unpack_ref_fp32(codes_u32, scales_u32, K, N, goff, bt=4):
    """Reference CPU unpacker straight from packed BsDenseW .npy files -> [K, N] FP32."""
    KT, NT = K // 32, N // 32
    NB = KT // bt
    NSO = (KT + 15) // 16
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    c = codes_u32.view(np.uint8).reshape(NT, KT, 1024 // 2)
    nib = np.empty((NT, KT, 1024), dtype=np.uint8)
    nib[..., 0::2] = c & 15
    nib[..., 1::2] = c >> 4
    # unface [NT, KT, 2, 2, 16, 16] -> swapaxes(-3,-2) -> [NT, KT, 32(n), 32(k)]
    v = lut[nib].reshape(NT, KT, 2, 2, 16, 16).swapaxes(-3, -2).reshape(NT, KT, 32, 32)
    v = v.transpose(0, 2, 1, 3).reshape(N, K)  # [N, K]

    s = scales_u32.view(np.uint8).reshape(NT, -1)
    simg = np.zeros((NT, NSO * 1024), dtype=np.uint8)
    simg[:, :goff] = s[:, :goff]
    st = simg.reshape(NT, NSO, 2, 2, 16, 16).swapaxes(-3, -2).reshape(NT, NSO, 32, 32)
    st = np.ascontiguousarray(st.swapaxes(-1, -2)).reshape(NT, NSO * 32, 32)[:, :2 * KT, :]
    sc = st.transpose(0, 2, 1).reshape(N, 2 * KT)
    sc_f = torch.from_numpy(sc.copy()).view(torch.float8_e4m3fn).float().numpy()
    sc_full = np.repeat(sc_f, 16, axis=1)

    gw = s[:, goff:goff + 4].copy().view(np.uint32).reshape(NT)
    ghi = ((gw & 0xFFFF).astype(np.uint32) << 16).view(np.float32)
    glo = (gw & 0xFFFF0000).view(np.float32)
    g = np.repeat(ghi + glo, 32)
    return torch.from_numpy((v * sc_full * g[:, None]).T.copy()).float()

def main():
    dev = ttnn.open_device(device_id=0, l1_small_size=16384, trace_region_size=16 * 1024 * 1024)
    try:
        op_a = Bs2BfDense(dev)
        op_b = BsDenseMM(dev)
        op_c = BsLmhTopK(dev)
        base = "/mnt/nvme/muse15-cache/tp4/r0"
        specs = [
            ("l00.qkvg", 6656, 2304, False),
            ("l00.o",    1024, 6656, False),
            ("l00.gu",   6656, 9984, True),
            ("l00.dn",   4992, 6656, False),
        ]
        for stem, K, N, sw in specs:
            c = np.load(f"{base}/{stem}.codes.npy")
            s = np.load(f"{base}/{stem}.scales.npy")
            ext, goff, spg = s_layout(K // 32, swap=True)
            assert s.shape[-1] == spg // 4, f"{stem}: {s.shape} vs {spg//4}"
            w_ref = unpack_ref_fp32(c, s, K, N, goff)
            wd = to_bs_dense_w(dev, c, s, K, N, spg, goff)
            # Kernel A
            oa = op_a(wd, transpose_out=False)
            ttnn.synchronize_device(dev)
            pa = pcc(ttnn.to_torch(oa).float().reshape(K, N), w_ref)
            ttnn.deallocate(oa)
            # Kernel B (MT=1, HiFi2)
            a_t = (torch.randn(1, 1, 32, K) * 0.25).bfloat16()
            a_d = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ob = op_b(a_d, wd, fuse_swiglu=sw, hifi2=True)
            ttnn.synchronize_device(dev)
            yb = a_t.float().reshape(32, K) @ w_ref
            if sw:
                yb = F.silu(yb[:, :N // 2]) * yb[:, N // 2:]
            pb = pcc(ttnn.to_torch(ob).float().reshape(32, yb.shape[-1]), yb)
            print(f"[REAL TP4 r0] {stem:<8}: Bs2BfDense PCC={pa:.6f} | BsDenseMM(MT=1,sw={int(sw)},h2) PCC={pb:.6f}")
            assert pa >= 0.999 and pb >= 0.9995
            ttnn.deallocate(ob); ttnn.deallocate(a_d)
            ttnn.deallocate(wd.codes); ttnn.deallocate(wd.scales)

        # Kernel C on real lm_head (TP4 r0)
        c = np.load(f"{base}/lm_head.codes.npy")
        s = np.load(f"{base}/lm_head.scales.npy")
        ext, goff, spg = s_layout(6656 // 32, swap=True)
        w_ref = unpack_ref_fp32(c, s, 6656, 50688, goff)
        wd = to_bs_dense_w(dev, c, s, 6656, 50688, spg, goff)
        a_t = (torch.randn(1, 1, 32, 6656) * 0.25).bfloat16()
        a_d = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        logits_ref = a_t.float().reshape(32, 6656)[:16] @ w_ref
        rv, ri = torch.topk(logits_ref, k=16, dim=-1)
        ov, oi = op_c(a_d, wd, m_valid=16, topk=16, valid_end=50688, v_base=0, hifi2=True)
        ttnn.synchronize_device(dev)
        gv = ttnn.to_torch(ov).float().reshape(16, 16)
        gi = ttnn.to_torch(oi).to(torch.int64).reshape(16, 16)
        top1 = int((gi[:, 0] == ri[:, 0]).sum())
        rec = sum(len(set(gi[r].tolist()) & set(ri[r].tolist())) for r in range(16)) / 256.0
        print(f"[REAL TP4 r0] lm_head : top1={top1}/16 recall={rec:.4f} val_PCC={pcc(gv, rv):.6f}")
        assert top1 == 16 and rec >= 0.99
        ttnn.deallocate(ov); ttnn.deallocate(oi); ttnn.deallocate(a_d)
        ttnn.deallocate(wd.codes); ttnn.deallocate(wd.scales)
        print("REAL_LAYER0_PARITY_OK")
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
