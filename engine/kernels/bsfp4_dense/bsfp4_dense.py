# SPDX-License-Identifier: Apache-2.0
"""bsfp4_dense: Custom Blackhole C++ NVFP4 (bsfp4) dense matmul, on-device decoder, and LM head.

Exact packed weight layout (`BsDenseW`, matching `ink_bsfp4.py` SWAP=1, BT=4):
  codes : uint32 ROW_MAJOR [1, 1, NT * NB, BT * 128] (BT * 512 = 2048 B/row), NB = KT // BT,
          row = nt * NB + block, transposed face-major E2M1 nibbles (low nibble first), -0 -> +0.
  scales: uint32 ROW_MAJOR [1, 1, NT, SPG // 4] (SPG B/row), transposed face-major FP8_E4M3
          scale tile image in bytes 0..GOFF-1, per-nt g = (bf16_hi | (bf16_lo << 16)) repeated 32x
          at bytes GOFF..GOFF+127.

Kernels:
  - Bs2BfDense : NVFP4 -> bfloat8_b TILE [1, 1, K, N] (or [1, 1, N, K] with transpose_out=True)
                 for peak Blackhole FPU prefill matmul.
  - BsDenseMM  : Fused on-the-fly NVFP4 dense matmul A [MT*32, K] bf16 @ W_nvfp4 [K, N] -> [MT*32, N] bf16
                 with ZERO DRAM scratch, MT in {1, 2, 3, 4}, optional fused SwiGLU (fuse_swiglu=True).
  - BsLmhTopK  : Fused on-the-fly NVFP4 LM Head (K=6656, V_loc=50688/101376/202752) returning compact
                 per-row Argmax (topk=1) or Top-16 (topk=16) with ZERO full logit write to DRAM.
"""
from dataclasses import dataclass
import os
import numpy as np
import torch
import ttnn

KDIR = os.path.dirname(os.path.abspath(__file__))
BT_DEFAULT = 4


@dataclass
class BsDenseW:
    codes: object
    scales: object
    K: int
    N: int
    spg: int
    goff: int
    bt: int = BT_DEFAULT

    @property
    def KT(self) -> int:
        return self.K // 32

    @property
    def NT(self) -> int:
        return self.N // 32

    @property
    def NB(self) -> int:
        return self.KT // self.bt

    @property
    def NSO(self) -> int:
        return (self.KT + 15) // 16


def s_layout(KT: int, swap: bool = True):
    """Return (ext, goff, spg) matching ink_bsfp4.s_layout(KT, swap=True)."""
    NSO = (KT + 15) // 16
    used = 2 * (KT - 16 * (NSO - 1))
    if swap:
        last = 768 if used <= 16 else 1024
    else:
        last = 256 + used * 16 if used <= 16 else 768 + (used - 16) * 16
    ext = ((NSO - 1) * 1024 + last + 63) // 64 * 64
    return ext, ext, ext + 128


def _face(t: np.ndarray) -> np.ndarray:
    s = t.shape[:-2]
    return t.reshape(*s, 2, 16, 2, 16).swapaxes(-3, -2).reshape(*s, 1024)


def pack_bs_dense_np(w_q: np.ndarray, w_scale_u8: np.ndarray, g_per_row, bt: int = BT_DEFAULT):
    """Pack a single NVFP4 dense matrix [N, K] into (codes_u32, scales_u32, spg, goff).

    Args:
        w_q       : uint8 [N, K // 2] packed E2M1 (low nibble = even k, high nibble = odd k)
        w_scale_u8: uint8 [N, K // 16] raw FP8_E4M3 block scale bytes
        g_per_row : float scalar or 1D array [N] (float32 weight_scale_2 per output row)
        bt        : block tile count (default 4; must divide KT = K // 32)
    """
    N, KB = w_q.shape
    K = KB * 2
    assert K % 32 == 0 and N % 32 == 0, f"Shape ({N}, {K}) must be multiples of 32"
    KT, NT = K // 32, N // 32
    assert KT % bt == 0, f"KT={KT} must be divisible by bt={bt}"
    NB = KT // bt
    assert w_scale_u8.shape == (N, K // 16), f"Bad scale shape {w_scale_u8.shape}"

    g_arr = np.broadcast_to(np.asarray(g_per_row, dtype=np.float32).reshape(-1), (N,)).copy()
    g_nt = g_arr.reshape(NT, 32)[:, 0]  # constant within each 32-col tile (sub-projections align to 32)
    assert np.allclose(g_arr.reshape(NT, 32), g_nt[:, None], rtol=0, atol=0), \
        "weight_scale_2 must be constant within each 32-row output tile"

    # Unpack E2M1 nibbles, -0 (8) -> +0 (0), SWAP=1 transposed face-major
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = w_q & 15
    nib[:, 1::2] = w_q >> 4
    nib[nib == 8] = 0
    t = nib.reshape(NT, 32, KT, 32).transpose(0, 2, 1, 3)  # [NT, KT, n, k]
    fo = _face(np.ascontiguousarray(t))  # [NT, KT, 1024]
    codes = (fo[..., 0::2] | (fo[..., 1::2] << 4)).astype(np.uint8)
    codes_u32 = np.ascontiguousarray(codes).view(np.uint32).reshape(1, 1, NT * NB, bt * 128)

    # Transposed face-major FP8_E4M3 scale tile image + per-nt g word
    NSO = (KT + 15) // 16
    ext, goff, spg = s_layout(KT, swap=True)
    simg = np.zeros((NT, NSO * 32, 32), dtype=np.uint8)
    simg[:, :2 * KT, :] = w_scale_u8.reshape(NT, 32, 2 * KT).transpose(0, 2, 1)
    simg = np.ascontiguousarray(simg.reshape(NT, NSO, 32, 32).swapaxes(-1, -2))
    simg = _face(simg).reshape(NT, NSO * 1024)
    scales = np.zeros((NT, spg), dtype=np.uint8)
    scales[:, :ext] = simg[:, :ext]

    gt = torch.from_numpy(g_nt).float()
    ghi = gt.bfloat16()
    glo = (gt - ghi.float()).bfloat16()
    gw = (
        (ghi.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF)
        | ((glo.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF) << 16)
    )
    scales[:, goff:goff + 128] = np.repeat(gw.reshape(NT, 1), 32, axis=1).view(np.uint8).reshape(NT, 128)
    scales_u32 = np.ascontiguousarray(scales).view(np.uint32).reshape(1, 1, NT, spg // 4)
    return codes_u32, scales_u32, spg, goff


def to_bs_dense_w(dev, codes_u32, scales_u32, K: int, N: int, spg: int, goff: int, bt: int = BT_DEFAULT) -> BsDenseW:
    ct = ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(codes_u32).view(np.int32)),
        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    st = ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(scales_u32).view(np.int32)),
        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return BsDenseW(ct, st, K, N, spg, goff, bt)


def dequant_nvfp4_fp32(w_q: np.ndarray, w_scale_u8: np.ndarray, g_per_row) -> torch.Tensor:
    """Exact FP32 reference dequantizer: W [K, N] (transposed to match A @ W)."""
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    N, KB = w_q.shape
    K = KB * 2
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = w_q & 15
    nib[:, 1::2] = w_q >> 4
    val = lut[nib]
    sc = torch.from_numpy(w_scale_u8.copy()).view(torch.float8_e4m3fn).float().numpy()
    sc_full = np.repeat(sc, 16, axis=1)
    g_arr = np.broadcast_to(np.asarray(g_per_row, dtype=np.float32).reshape(-1), (N,))
    w_nk = val * sc_full * g_arr[:, None]
    return torch.from_numpy(w_nk.T.copy()).float()


def _make_sel_tensor(dev):
    sel = torch.zeros(16, 32, 32, dtype=torch.bfloat16)
    for t in range(16):
        sel[t, :16, 2 * t] = 1.0
        sel[t, 16:, 2 * t + 1] = 1.0
    return ttnn.from_torch(
        sel.reshape(1, 16, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _cb(idx, num_pages, dtype, page_size, crs):
    return ttnn.CBDescriptor(
        total_size=page_size * num_pages,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)],
    )


def _acc(*tensors):
    return [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _get_grid_info(dev, rect=None):
    g = dev.compute_with_storage_grid_size()
    if rect is None:
        w, h = g.x, g.y
    else:
        w, h = (int(v) for v in rect.split("x"))
    cores = [ttnn.CoreCoord(i % w, i // w) for i in range(w * h)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w - 1, h - 1))])
    p0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    p1 = dev.worker_core_from_logical_core(ttnn.CoreCoord(w - 1, h - 1))
    # Verify physical rect bounds & linearity
    xs = [dev.worker_core_from_logical_core(c).x for c in cores]
    ys = [dev.worker_core_from_logical_core(c).y for c in cores]
    assert len(set(xs)) * len(set(ys)) == w * h, f"Non-rectangular physical core grid {w}x{h}"
    xs_sorted = sorted(set(xs))
    ys_sorted = sorted(set(ys))
    x0, x1 = xs_sorted[0], xs_sorted[-1]
    y0, y1 = ys_sorted[0], ys_sorted[-1]
    # Note: Blackhole p150a has non-Tensix columns inside (x0,y0)..(x1,y1); verify Cartesian product
    assert all(
        (dev.worker_core_from_logical_core(c).x == xs_sorted[i % w])
        and (dev.worker_core_from_logical_core(c).y == ys_sorted[i // w])
        for i, c in enumerate(cores)
    ), "Physical grid is not a Cartesian product of sorted x/y coordinates"
    linear = ((x1 - x0 + 1) * (y1 - y0 + 1) == w * h)
    # Pack up to 16 x/y physical coords into 4 uint32 words each (4 bytes/word)
    def _pack_u8_4words(vals):
        assert len(vals) <= 16
        arr = list(vals) + [0] * (16 - len(vals))
        return [
            arr[4 * k] | (arr[4 * k + 1] << 8) | (arr[4 * k + 2] << 16) | (arr[4 * k + 3] << 24)
            for k in range(4)
        ]
    return w, h, cores, crs, x0, y0, x1, y1, p0.x, p0.y, linear, _pack_u8_4words(xs_sorted), _pack_u8_4words(ys_sorted)


class Bs2BfDense:
    """Kernel A: Decode NVFP4 BsDenseW -> bfloat8_b TILE [1, 1, K, N] (or [1, 1, N, K])."""

    def __init__(self, dev, rect=None):
        self.dev = dev
        self.w, self.h, self.cores, self.crs, *_ = _get_grid_info(dev, rect)
        self.sel = _make_sel_tensor(dev)

    @staticmethod
    def _cc():
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        cc.bfp8_pack_precise = True
        return cc

    def __call__(self, w: BsDenseW, out=None, transpose_out: bool = False):
        KT, NT = w.KT, w.NT
        assert KT % w.bt == 0 and KT % 4 == 0
        out_shape = [1, 1, w.N, w.K] if transpose_out else [1, 1, w.K, w.N]
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape(out_shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT,
                self.dev, ttnn.DRAM_MEMORY_CONFIG,
            )
        nc = len(self.cores)
        per, ex = divmod(NT, nc)
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        for i, c in enumerate(self.cores):
            nn = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n0, nn]
            rw[c.x][c.y] = [n0, nn]
            rc[c.x][c.y] = [nn]
            n0 += nn
        tr_flag = 1 if transpose_out else 0
        common = [w.codes.buffer_address(), w.scales.buffer_address(), self.sel.buffer_address(), out.buffer_address()]
        ct = [KT, NT, w.bt, w.spg, w.goff, nc, tr_flag] + _acc(w.codes, w.scales, self.sel, out)
        kd = lambda src, cta, rt, crta, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=crta,
            config=cfg,
        )
        kernels = [
            kd("bs2bf_dense_dm.cpp", [0] + ct, rr, common, ttnn.ReaderConfigDescriptor()),
            kd("bs2bf_dense_dm.cpp", [1] + ct, rw, common, ttnn.WriterConfigDescriptor()),
            kd("bs2bf_dense_compute.cpp", [KT, NT, tr_flag], rc, [], self._cc()),
        ]
        NSO = w.NSO
        cbs = [
            _cb(0, 16 * w.bt, ttnn.bfloat4_b, 512, self.crs),
            _cb(1, 2 * NSO, ttnn.DataType.FP8_E4M3, 1024, self.crs),
            _cb(3, 2, ttnn.uint32, 128, self.crs),
            _cb(7, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(16, 16, ttnn.bfloat8_b, 1088, self.crs),
            _cb(25, NSO, ttnn.bfloat16, 2048, self.crs),
            _cb(27, 16, ttnn.bfloat16, 2048, self.crs),
        ]
        ttnn.generic_op(
            [w.codes, w.scales, self.sel, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        )
        return out


class BsDenseMM:
    """Kernel B: 110-core fused on-the-fly NVFP4 dense matmul (MT = 1..4, optional FUSE_SWIGLU)."""

    def __init__(self, dev, rect=None):
        self.dev = dev
        (self.w, self.h, self.cores, self.crs,
         self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y, self.linear,
         self.xlut, self.ylut) = _get_grid_info(dev, rect)
        self.sel = _make_sel_tensor(dev)

    @staticmethod
    def _cc(extra_utd_fp32=()):
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[20] = ttnn.UnpackToDestMode.UnpackToDestFp32
        utd[21] = ttnn.UnpackToDestMode.UnpackToDestFp32
        for cid in extra_utd_fp32:
            utd[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        return cc

    def _call_swbal(self, a, w: BsDenseW, out, MT: int, hifi2: bool):
        KT, NT = w.KT, w.NT
        nc = len(self.cores)
        per, ex = divmod(NT, nc)
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0, max_nu = 0, 0
        for i, c in enumerate(self.cores):
            nu = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [i, u0, nu]
            rw[c.x][c.y] = [i, u0, nu]
            rc[c.x][c.y] = [u0, nu]
            u0 += nu
            if nu > max_nu:
                max_nu = nu
        acc_n = max(1, max_nu * MT)
        common = [
            a.buffer_address(), w.codes.buffer_address(), w.scales.buffer_address(),
            self.sel.buffer_address(), out.buffer_address(),
        ]
        ct = [
            KT, NT, w.bt, w.spg, w.goff, MT, nc,
            self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y, self.w,
            *self.xlut, *self.ylut,
        ] + _acc(a, w.codes, w.scales, self.sel, out)
        defs = [("BSDM_HIFI2", "1")] if hifi2 else []
        use_dnoc = (nc > 1 and MT >= 3)
        dm_src = "bs_dense_mm_swbal_dm_dnoc.cpp" if use_dnoc else "bs_dense_mm_swbal_dm.cpp"
        n_sems = 8 if use_dnoc else 7
        kd = lambda src, cta, rt, crta, cfg, d: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=crta,
            config=cfg,
            defines=d,
        )
        kernels = [
            kd(dm_src, [0] + ct, rr, common, ttnn.ReaderConfigDescriptor(), defs),
            kd(dm_src, [1] + ct, rw, common, ttnn.WriterConfigDescriptor(), defs),
            kd("bs_dense_mm_swbal_compute.cpp", [KT, NT, MT, nc], rc, [], self._cc(), defs),
        ]
        a_slot_t = 16 * MT
        cbs = [
            _cb(0, 8 * 16, ttnn.bfloat4_b, 512, self.crs),
            _cb(1, 2 * max(1, max_nu), ttnn.DataType.FP8_E4M3, 1024, self.crs),
            _cb(2, 2 * a_slot_t, ttnn.bfloat16, 2048, self.crs),
            _cb(3, max(1, max_nu), ttnn.uint32, 128, self.crs),
            _cb(7, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(16, 2 * MT, ttnn.bfloat16, 2048, self.crs),
            _cb(17, acc_n, ttnn.bfloat16, 2048, self.crs),
            _cb(18, acc_n, ttnn.bfloat16, 2048, self.crs),
            _cb(19, 1, ttnn.uint32, 64, self.crs),
            _cb(20, acc_n, ttnn.float32, 4096, self.crs),
            _cb(21, acc_n, ttnn.float32, 4096, self.crs),
            _cb(22, 2 * MT, ttnn.bfloat16, 2048, self.crs),
            _cb(23, 4, ttnn.uint32, 64, self.crs),
            _cb(24, 16, ttnn.bfloat16, 2048, self.crs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0) for sid in range(n_sems)]
        ttnn.generic_op(
            [a, w.codes, w.scales, self.sel, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out

    def _call_dnoc(self, a, w: BsDenseW, out, MT: int, fuse_swiglu: bool, hifi2: bool):
        KT, NT = w.KT, w.NT
        nt_out = NT // 2 if fuse_swiglu else NT
        nc = len(self.cores)
        per, ex = divmod(nt_out, nc)
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0, max_nu = 0, 0
        for i, c in enumerate(self.cores):
            nu = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [i, u0, nu]
            rw[c.x][c.y] = [i, u0, nu]
            rc[c.x][c.y] = [nu]
            u0 += nu
            if nu > max_nu:
                max_nu = nu
        max_nc_tot = (2 * max_nu) if fuse_swiglu else max_nu
        acc_n = max(1, max_nc_tot * MT)
        sw_flag = 1 if fuse_swiglu else 0
        common = [
            a.buffer_address(), w.codes.buffer_address(), w.scales.buffer_address(),
            self.sel.buffer_address(), out.buffer_address(),
        ]
        ct = [
            KT, NT, w.bt, w.spg, w.goff, MT, sw_flag, nc,
            self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y,
        ] + _acc(a, w.codes, w.scales, self.sel, out)
        defs = []
        if fuse_swiglu:
            defs.append(("BSDM_FUSE_SWIGLU", "1"))
        if hifi2:
            defs.append(("BSDM_HIFI2", "1"))
        kd = lambda src, cta, rt, crta, cfg, d: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=crta,
            config=cfg,
            defines=d,
        )
        kernels = [
            kd("bs_dense_mm_dm_dnoc.cpp", [0] + ct, rr, common, ttnn.ReaderConfigDescriptor(), defs),
            kd("bs_dense_mm_dm_dnoc.cpp", [1] + ct, rw, common, ttnn.WriterConfigDescriptor(), defs),
            kd("bs_dense_mm_compute.cpp", [KT, NT, MT, sw_flag, nc], rc, [], self._cc(), defs),
        ]
        a_slot_t = 16 * MT
        cbs = [
            _cb(0, 8 * 16, ttnn.bfloat4_b, 512, self.crs),
            _cb(1, 2 * max(1, max_nc_tot), ttnn.DataType.FP8_E4M3, 1024, self.crs),
            _cb(2, 2 * a_slot_t, ttnn.bfloat16, 2048, self.crs),
            _cb(3, max(1, max_nc_tot), ttnn.uint32, 128, self.crs),
            _cb(7, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(16, 2 * MT, ttnn.bfloat16, 2048, self.crs),
            _cb(19, 1, ttnn.uint32, 64, self.crs),
            _cb(20, acc_n, ttnn.float32, 4096, self.crs),
            _cb(21, acc_n, ttnn.float32, 4096, self.crs),
            _cb(23, 4, ttnn.uint32, 64, self.crs),
            _cb(24, 16, ttnn.bfloat16, 2048, self.crs),
        ]
        if fuse_swiglu:
            cbs.append(_cb(22, MT, ttnn.bfloat16, 2048, self.crs))
        sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0) for sid in range(7)]
        ttnn.generic_op(
            [a, w.codes, w.scales, self.sel, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out

    def _call_mt8(self, a, w: BsDenseW, out, MT: int, fuse_swiglu: bool, hifi2: bool):
        KT, NT = w.KT, w.NT
        nc = len(self.cores)
        if fuse_swiglu:
            per, ex = divmod(NT, nc)
            rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            u0, max_nu = 0, 0
            for i, c in enumerate(self.cores):
                nu = per + (1 if i < ex else 0)
                rr[c.x][c.y] = [i, u0, nu]
                rw[c.x][c.y] = [i, u0, nu]
                rc[c.x][c.y] = [u0, nu]
                u0 += nu
                if nu > max_nu:
                    max_nu = nu
            acc_n = max(1, max_nu * MT)
            a_slot_t = 16 * MT
            fixed_b = (8 * 16 * 512) + (2 * max(1, max_nu) * 1024) + (max(1, max_nu) * 128) \
                + (2 * MT * 2048) + (acc_n * 2048 * 2) + 64 + (acc_n * 4096 * 2) + (2 * MT * 2048) + 256 + (16 * 2048)
            db_l1 = fixed_b + (2 * a_slot_t * 2048)
            sb_l1 = fixed_b + (a_slot_t * 2048)
            if sb_l1 > 1340 * 1024:
                # Shape exceeds single-core L1 for single-read MT>4 (e.g. TP1 gu): slice into MT<=4 calls.
                M, K, n_out = a.shape[-2], w.K, w.N // 2
                m0 = 128
                a0 = ttnn.slice(a, [0, 0, 0, 0], [1, 1, m0, K])
                a1 = ttnn.slice(a, [0, 0, m0, 0], [1, 1, M, K])
                o0 = self(a0, w, fuse_swiglu=True, hifi2=hifi2)
                o1 = self(a1, w, fuse_swiglu=True, hifi2=hifi2)
                cat = ttnn.concat([o0, o1], dim=2)
                ttnn.copy(cat, out)
                return out
            use_sb = (db_l1 > 1280 * 1024)
            common = [a.buffer_address(), w.codes.buffer_address(), w.scales.buffer_address(), out.buffer_address()]
            ct = [
                KT, NT, w.bt, w.spg, w.goff, MT, nc,
                self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y, self.w,
                *self.xlut, *self.ylut,
            ] + _acc(a, w.codes, w.scales, out)
            defs = []
            if hifi2:
                defs.append(("BSDM_HIFI2", "1"))
            if use_sb:
                defs.append(("BSDM_SINGLE_BUF_A", "1"))
            kd = lambda src, cta, rt, crta, cfg: ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/{src}",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=cta,
                runtime_args=rt,
                common_runtime_args=crta,
                config=cfg,
                defines=defs,
            )
            kernels = [
                kd("bs_dense_mm_mt8_swbal_dm.cpp", [0] + ct, rr, common, ttnn.ReaderConfigDescriptor()),
                kd("bs_dense_mm_mt8_swbal_dm.cpp", [1] + ct, rw, common, ttnn.WriterConfigDescriptor()),
                kd("bs_dense_mm_mt8_swbal_compute.cpp", [KT, NT, MT, nc], rc, [], self._cc()),
            ]
            cbs = [
                _cb(0, 8 * 16, ttnn.bfloat4_b, 512, self.crs),
                _cb(1, 2 * max(1, max_nu), ttnn.DataType.FP8_E4M3, 1024, self.crs),
                _cb(2, (a_slot_t if use_sb else 2 * a_slot_t), ttnn.bfloat16, 2048, self.crs),
                _cb(3, max(1, max_nu), ttnn.uint32, 128, self.crs),
                _cb(16, 2 * MT, ttnn.bfloat16, 2048, self.crs),
                _cb(17, acc_n, ttnn.bfloat16, 2048, self.crs),
                _cb(18, acc_n, ttnn.bfloat16, 2048, self.crs),
                _cb(19, 1, ttnn.uint32, 64, self.crs),
                _cb(20, acc_n, ttnn.float32, 4096, self.crs),
                _cb(21, acc_n, ttnn.float32, 4096, self.crs),
                _cb(22, 2 * MT, ttnn.bfloat16, 2048, self.crs),
                _cb(23, 4, ttnn.uint32, 64, self.crs),
                _cb(24, 16, ttnn.bfloat16, 2048, self.crs),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0) for sid in range(7)]
            ttnn.generic_op([a, w.codes, w.scales, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
            return out

        per, ex = divmod(NT, nc)
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0, max_nu = 0, 0
        for i, c in enumerate(self.cores):
            nu = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [i, u0, nu]
            rw[c.x][c.y] = [i, u0, nu]
            rc[c.x][c.y] = [nu]
            u0 += nu
            if nu > max_nu:
                max_nu = nu
        acc_n = max(1, max_nu * MT)
        a_slot_t = 16 * MT
        common = [
            a.buffer_address(), w.codes.buffer_address(), w.scales.buffer_address(),
            self.sel.buffer_address(), out.buffer_address(),
        ]
        ct = [
            KT, NT, w.bt, w.spg, w.goff, MT, 0, nc,
            self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y,
        ] + _acc(a, w.codes, w.scales, self.sel, out)
        defs = [("BSDM_HIFI2", "1")] if hifi2 else []
        use_dnoc = (nc > 1 and max_nu <= 2 and w.NSO <= 13 and (NT < nc or MT >= 2))
        dm_src = "bs_dense_mm_dm_dnoc.cpp" if use_dnoc else "bs_dense_mm_dm.cpp"
        n_sems = 7 if use_dnoc else 6
        kd = lambda src, cta, rt, crta, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=crta,
            config=cfg,
            defines=defs,
        )
        kernels = [
            kd(dm_src, [0] + ct, rr, common, ttnn.ReaderConfigDescriptor()),
            kd(dm_src, [1] + ct, rw, common, ttnn.WriterConfigDescriptor()),
            kd("bs_dense_mm_mt8_compute.cpp", [KT, NT, MT, 0, nc], rc, [], self._cc()),
        ]
        cbs = [
            _cb(0, 8 * 16, ttnn.bfloat4_b, 512, self.crs),
            _cb(1, 2 * max(1, max_nu), ttnn.DataType.FP8_E4M3, 1024, self.crs),
            _cb(2, 2 * a_slot_t, ttnn.bfloat16, 2048, self.crs),
            _cb(3, max(1, max_nu), ttnn.uint32, 128, self.crs),
            _cb(7, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(16, 2 * MT, ttnn.bfloat16, 2048, self.crs),
            _cb(19, 1, ttnn.uint32, 64, self.crs),
            _cb(20, acc_n, ttnn.float32, 4096, self.crs),
            _cb(21, acc_n, ttnn.float32, 4096, self.crs),
            _cb(23, 4, ttnn.uint32, 64, self.crs),
            _cb(24, 16, ttnn.bfloat16, 2048, self.crs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0) for sid in range(n_sems)]
        ttnn.generic_op(
            [a, w.codes, w.scales, self.sel, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out

    def __call__(self, a, w: BsDenseW, out=None, fuse_swiglu: bool = False, hifi2: bool = True, mode: str = "auto"):
        M = a.shape[-2]
        assert M % 32 == 0, f"M={M} must be multiple of 32"
        MT = M // 32
        assert 1 <= MT <= 8, f"MT={MT} must be in 1..8"
        assert a.shape[-1] == w.K, f"K mismatch: {a.shape[-1]} vs {w.K}"
        KT, NT = w.KT, w.NT
        assert KT % w.bt == 0 and KT % 4 == 0
        assert mode in ("auto", "legacy", "swbal", "dnoc"), f"Unknown mode={mode}"
        if fuse_swiglu:
            assert NT % 2 == 0, "fuse_swiglu requires even NT"
            nt_out = NT // 2
            n_out = w.N // 2
        else:
            nt_out = NT
            n_out = w.N
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, M, n_out]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                self.dev, ttnn.DRAM_MEMORY_CONFIG,
            )
        if MT > 4:
            return self._call_mt8(a, w, out, MT, fuse_swiglu, hifi2)
        nc = len(self.cores)
        if mode == "swbal" or (mode == "auto" and fuse_swiglu and ((NT + nc - 1) // nc) < 2 * ((nt_out + nc - 1) // nc)):
            assert fuse_swiglu, "mode='swbal' requires fuse_swiglu=True"
            return self._call_swbal(a, w, out, MT, hifi2)
        max_nu = (nt_out + nc - 1) // nc
        if mode == "dnoc" or (mode == "auto" and (not fuse_swiglu) and nc > 1 and max_nu <= 2 and w.NSO <= 13 and (NT < nc or MT >= 2)):
            return self._call_dnoc(a, w, out, MT, fuse_swiglu, hifi2)
        per, ex = divmod(nt_out, nc)
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0, max_nu = 0, 0
        for i, c in enumerate(self.cores):
            nu = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [i, u0, nu]
            rw[c.x][c.y] = [i, u0, nu]
            rc[c.x][c.y] = [nu]
            u0 += nu
            if nu > max_nu:
                max_nu = nu
        max_nc_tot = (2 * max_nu) if fuse_swiglu else max_nu
        acc_n = max(1, max_nc_tot * MT)
        sw_flag = 1 if fuse_swiglu else 0
        common = [
            a.buffer_address(), w.codes.buffer_address(), w.scales.buffer_address(),
            self.sel.buffer_address(), out.buffer_address(),
        ]
        ct = [
            KT, NT, w.bt, w.spg, w.goff, MT, sw_flag, nc,
            self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y,
        ] + _acc(a, w.codes, w.scales, self.sel, out)
        defs = []
        if fuse_swiglu:
            defs.append(("BSDM_FUSE_SWIGLU", "1"))
        if hifi2:
            defs.append(("BSDM_HIFI2", "1"))
        kd = lambda src, cta, rt, crta, cfg, d: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=crta,
            config=cfg,
            defines=d,
        )
        kernels = [
            kd("bs_dense_mm_dm.cpp", [0] + ct, rr, common, ttnn.ReaderConfigDescriptor(), defs),
            kd("bs_dense_mm_dm.cpp", [1] + ct, rw, common, ttnn.WriterConfigDescriptor(), defs),
            kd("bs_dense_mm_compute.cpp", [KT, NT, MT, sw_flag, nc], rc, [], self._cc(), defs),
        ]
        a_slot_t = 16 * MT
        # Keep 8 slots (64 KB) for multi-column ROLE 0 burst reads (2 cols = 32 tiles/burst)
        cbs = [
            _cb(0, 8 * 16, ttnn.bfloat4_b, 512, self.crs),
            _cb(1, 2 * max(1, max_nc_tot), ttnn.DataType.FP8_E4M3, 1024, self.crs),
            _cb(2, 2 * a_slot_t, ttnn.bfloat16, 2048, self.crs),
            _cb(3, max(1, max_nc_tot), ttnn.uint32, 128, self.crs),
            _cb(7, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(16, 2 * MT, ttnn.bfloat16, 2048, self.crs),
            _cb(19, 1, ttnn.uint32, 64, self.crs),
            _cb(20, acc_n, ttnn.float32, 4096, self.crs),
            _cb(21, acc_n, ttnn.float32, 4096, self.crs),
            _cb(23, 4, ttnn.uint32, 64, self.crs),
            _cb(24, 16, ttnn.bfloat16, 2048, self.crs),
        ]
        if fuse_swiglu:
            cbs.append(_cb(22, MT, ttnn.bfloat16, 2048, self.crs))
        sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0) for sid in range(6)]
        ttnn.generic_op(
            [a, w.codes, w.scales, self.sel, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out


class BsLmhTopK:
    """Kernel C: 110-core fused NVFP4 LM Head returning compact per-row Argmax (topk=1) or Top-16 (topk=16)."""

    def __init__(self, dev, rect=None):
        self.dev = dev
        (self.w, self.h, self.cores, self.crs,
         self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y, self.linear,
         self.xlut, self.ylut) = _get_grid_info(dev, rect)
        self.sel = _make_sel_tensor(dev)

    @staticmethod
    def _cc():
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[20] = ttnn.UnpackToDestMode.UnpackToDestFp32
        utd[21] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        return cc

    def __call__(
        self, a, w: BsDenseW, m_valid: int = None, topk: int = 16,
        valid_end: int = None, v_base: int = 0, out_vals=None, out_ids=None,
        g_max: int = None, hifi2: bool = True,
    ):
        assert topk in (1, 16), f"topk must be 1 or 16, got {topk}"
        M = a.shape[-2]
        assert M % 32 == 0
        MT = M // 32
        assert 1 <= MT <= 8, f"MT={MT} must be in 1..8"
        if m_valid is None:
            m_valid = M
        assert 1 <= m_valid <= M
        KT, NT = w.KT, w.NT
        assert KT % w.bt == 0 and KT % 4 == 0
        if valid_end is None:
            valid_end = w.N
        nc = len(self.cores)
        max_nn = (NT + nc - 1) // nc
        max_r_per_core = (m_valid + nc - 1) // nc
        entry_b = ((topk * 8 + 15) // 16) * 16
        red_bytes = max_r_per_core * nc * entry_b
        loc_bytes = max(m_valid * entry_b, 2 * m_valid * 64)
        fixed_b = (8 * 16 * 512) + (2 * 16 * MT * 2048) + (16 * 2048) + (16 * 2048) \
            + ((red_bytes + 63) // 64) * 64 + ((loc_bytes + 63) // 64) * 64 + 1024
        if g_max is None:
            # Target <= 1.25 MB L1 total so single-group g_max=15 fits TP4 M=128 (N_GRP=1 -> +26%!)
            # and TP2/TP1 M=16/32 also run N_GRP=1 with zero extra group barriers.
            rem_b = max(0, 1280 * 1024 - fixed_b)
            # With cb_out_mult == min(g_max, 16): per-g cost = (8*MT + 2)*1024 + 128 + (4*MT*1024 if g<=16)
            per_g_with_out = (8 * MT + 2 + 4 * MT) * 1024 + 128
            per_g_no_out = (8 * MT + 2) * 1024 + 128
            g_fit = rem_b // per_g_with_out
            if g_fit >= 16:
                g_fit = 16 + max(0, (rem_b - 16 * per_g_with_out) // per_g_no_out)
            g_max = min(max_nn, max(1, g_fit))
        cb_out_mult = min(g_max, 16)
        # Safety clamp in case caller passed an explicit large g_max
        while cb_out_mult > 2 and fixed_b + g_max * ((8 * MT + 2) * 1024 + 128) + cb_out_mult * MT * 4096 > 1320 * 1024:
            cb_out_mult -= 1
        if out_vals is None:
            out_vals = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_valid, 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                self.dev, ttnn.DRAM_MEMORY_CONFIG,
            )
        if out_ids is None:
            out_ids = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_valid, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                self.dev, ttnn.DRAM_MEMORY_CONFIG,
            )
        per, ex = divmod(NT, nc)
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        n0 = 0
        for i, c in enumerate(self.cores):
            nn = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [i, n0, nn]
            rw[c.x][c.y] = [i, n0, nn]
            rc[c.x][c.y] = [nn]
            n0 += nn
        common = [
            a.buffer_address(), w.codes.buffer_address(), w.scales.buffer_address(),
            self.sel.buffer_address(), out_vals.buffer_address(), out_ids.buffer_address(),
        ]
        ct = [
            KT, NT, w.bt, w.spg, w.goff, MT, m_valid, topk, g_max, valid_end, v_base,
            nc, self.x0, self.y0, self.x1, self.y1, self.c0x, self.c0y, self.w,
            *self.xlut, *self.ylut,
        ] + _acc(a, w.codes, w.scales, self.sel, out_vals, out_ids)
        defs = [("BSDM_HIFI2", "1")] if hifi2 else []
        kd = lambda src, cta, rt, crta, cfg, d: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=cta,
            runtime_args=rt,
            common_runtime_args=crta,
            config=cfg,
            defines=d,
        )
        cm_src = "bs_lmh_mt8_compute.cpp" if MT > 4 else "bs_lmh_compute.cpp"
        kernels = [
            kd("bs_lmh_dm.cpp", [0] + ct, rr, common, ttnn.ReaderConfigDescriptor(), defs),
            kd("bs_lmh_dm.cpp", [1] + ct, rw, common, ttnn.WriterConfigDescriptor(), defs),
            kd(cm_src, [KT, NT, MT, g_max, nc], rc, [], self._cc(), defs),
        ]
        a_slot_t = 16 * MT
        acc_n = g_max * MT
        # Keep 8 slots (64 KB) for multi-column ROLE 0 burst reads (4 cols = 64 tiles/burst)
        cbs = [
            _cb(0, 8 * 16, ttnn.bfloat4_b, 512, self.crs),
            _cb(1, 2 * g_max, ttnn.DataType.FP8_E4M3, 1024, self.crs),
            _cb(2, 2 * a_slot_t, ttnn.bfloat16, 2048, self.crs),
            _cb(3, g_max, ttnn.uint32, 128, self.crs),
            _cb(7, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(16, cb_out_mult * MT, ttnn.float32, 4096, self.crs),
            _cb(17, 1, ttnn.uint32, ((red_bytes + 63) // 64) * 64, self.crs),
            _cb(18, 1, ttnn.uint32, ((loc_bytes + 63) // 64) * 64, self.crs),
            _cb(19, 1, ttnn.uint32, 64, self.crs),
            _cb(20, acc_n, ttnn.float32, 4096, self.crs),
            _cb(21, acc_n, ttnn.float32, 4096, self.crs),
            _cb(23, 4, ttnn.uint32, 64, self.crs),
            _cb(24, 16, ttnn.bfloat16, 2048, self.crs),
            _cb(26, 2, ttnn.uint32, 64, self.crs),
            _cb(28, 2, ttnn.uint32, 64, self.crs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0) for sid in range(7)]
        ttnn.generic_op(
            [a, w.codes, w.scales, self.sel, out_vals, out_ids],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return out_vals, out_ids
