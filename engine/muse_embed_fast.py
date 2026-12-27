"""Ultra-fast zero-libc AVX2+FMA NVFP4 embedding lookup into pre-allocated BF16 buffers.

Targets:
  - M=16..128 decode: < 0.10 ms (100x+ faster than 10.42 ms numpy path!)
  - M=8192 prefill  : < 25 ms  (10x+ faster than 156 ms path!)
Supports returning raw BF16 (for DFlash-2), weightless RMSNormed BF16 (for Target), or BOTH in 1 pass.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import numpy as np
import torch

import muse_cfg as C

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).numpy().copy()
_SO_PATH = os.path.join(C.CACHE_DIR, "muse_embed_fast.so")


class FastEmbedNVFP4:
    """Fast AVX2+FMA NVFP4 embedding lookup writing directly into contiguous BF16 torch/numpy buffers."""

    def __init__(self, npz_path: str = None, so_path: str = _SO_PATH, max_threads: int = 8):
        if npz_path is None:
            npz_path = os.path.join(C.CACHE_DIR, "common", "embed_nvfp4.npz")
        z = np.load(npz_path)
        self.w = np.ascontiguousarray(z["weight"])       # [V, H/2] uint8
        self.s = np.ascontiguousarray(z["scale"])        # [V, H/16] uint8
        self.g = float(z["scale2"][0])
        self.V, self.KB = self.w.shape
        self.H = self.KB * 2
        self._e2 = np.ascontiguousarray(_E2M1_LUT)
        self._e4 = np.ascontiguousarray(_E4M3_LUT)

        self._lib = ctypes.CDLL(so_path)
        self._fn = self._lib.embed_lookup_nvfp4_bf16
        self._fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        self._fn.restype = None
        self._max_threads = max_threads
        self._pool = ThreadPoolExecutor(max_workers=max_threads) if max_threads > 1 else None
        self._ids_buf = np.empty(16384, dtype=np.int64)

    def lookup_into(
        self,
        ids,
        out_raw: torch.Tensor = None,
        out_norm: torch.Tensor = None,
        eps: float = C.RMS_NORM_EPS,
        parallel_min: int = 256,
    ):
        """Fill caller-provided contiguous BF16 torch tensors `out_raw` and/or `out_norm` (shape [T, H]).
        Passing pre-allocated buffers makes M=16..128 zero-allocation (< 0.05 ms)!"""
        if isinstance(ids, np.ndarray) and ids.dtype == np.int64 and ids.flags["C_CONTIGUOUS"]:
            ids_arr = ids
            T = ids_arr.shape[0]
        else:
            T = len(ids)
            if T <= self._ids_buf.shape[0]:
                ids_arr = self._ids_buf[:T]
                ids_arr[:] = ids
            else:
                ids_arr = np.asarray(ids, dtype=np.int64)

        p_raw = out_raw.data_ptr() if out_raw is not None else 0
        p_nrm = out_norm.data_ptr() if out_norm is not None else 0
        wp = self.w.ctypes.data
        sp = self.s.ctypes.data
        e2p = self._e2.ctypes.data
        e4p = self._e4.ctypes.data
        idp = ids_arr.ctypes.data
        gf = ctypes.c_float(self.g)
        ef = ctypes.c_float(eps)
        H = self.H

        if self._pool is None or T < parallel_min:
            self._fn(wp, sp, e2p, e4p, idp, p_raw, p_nrm, gf, ef, 0, T, H)
        else:
            nt = min(self._max_threads, (T + 63) // 64)
            step = (T + nt - 1) // nt
            futs = [
                self._pool.submit(self._fn, wp, sp, e2p, e4p, idp, p_raw, p_nrm, gf, ef, t0, min(t0 + step, T), H)
                for t0 in range(0, T, step)
            ]
            for f in futs:
                f.result()
        return out_raw, out_norm

    def lookup(self, ids, need_raw: bool = True, need_norm: bool = True, eps: float = C.RMS_NORM_EPS):
        """Allocate & return (raw_bf16 [T, H], normed_bf16 [T, H]) (None for skipped output)."""
        T = len(ids)
        out_raw = torch.empty((T, self.H), dtype=torch.bfloat16) if need_raw else None
        out_norm = torch.empty((T, self.H), dtype=torch.bfloat16) if need_norm else None
        return self.lookup_into(ids, out_raw=out_raw, out_norm=out_norm, eps=eps)
