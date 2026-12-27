"""Fast 104-core 23-bit IEEE FP32 RMSNorm & fused PostNorm+ResidAdd[+PreNorm] ops
for Muse-Glimmer-1.5 (H=6656, HT=208 tiles on Blackhole 11x10).

Auto-dispatches by M = 32 * NT_M:
  - NT_M == 1 (M=32)        : muse_rmsn104   (104 cores x 2 H-tiles, 2-stage FP32 reduce)
  - NT_M == 2 (M=64)        : muse_rmsn_grp  (2 parallel groups x 52 cores x 4 H-tiles, 1-stage reduce)
  - NT_M == 4 (M=128)       : muse_rmsn_grp  (4 parallel groups x 26 cores x 8 H-tiles, 1-stage reduce)
  - NT_M >= 8 (M>=256)      : muse_rmsn_rowpar (1 core per tile-row, 100% L1-resident X/RESID/MID, 0 barriers!)
  - other NT_M (e.g. 3, 5)  : muse_rmsn104   (multi-row streaming fallback)

Ops:
  - rms_norm(x, w=None, eps=1e-5)
  - post_norm_resid_add(x, post_w, resid, post_eps=1e-8)
  - post_norm_resid_pre_norm(x, post_w, resid, pre_w, post_eps=1e-8, pre_eps=1e-5) -> (resid_new, h_next)

Note on norm weights:
  pass pre-shifted weights (`w + 1.0` for layer norms, `w` unshifted for final_norm) prepared via
  `prep_weight(w_1d)` -> [1, 1, 32, 6656] bfloat16 TILE in DRAM (row 0 replicated across all 32 rows).
"""

import os
import struct
import torch
import ttnn

H = 6656
HT = H // 32  # 208
NC = 104      # 104 cores (0,0)..(10,8) + (0,9)..(4,9)
MAX_ROW = 11
N_ROWS = 10
TB = 2048
TB_F32 = 4096

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "norms")
_DM_104 = os.path.join(_KDIR, "muse_rmsn104_dm.cpp")
_CM_104 = os.path.join(_KDIR, "muse_rmsn104_compute.cpp")
_DM_GRP = os.path.join(_KDIR, "muse_rmsn_grp_dm.cpp")
_CM_GRP = os.path.join(_KDIR, "muse_rmsn_grp_compute.cpp")
_DM_RP = os.path.join(_KDIR, "muse_rmsn_rowpar_dm.cpp")
_CM_RP = os.path.join(_KDIR, "muse_rmsn_rowpar_compute.cpp")


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _compute_mcast_rects(phys_coords):
    """Group physical (px, py) coords into maximal contiguous horizontal rectangles.
    Returns list of (x0, y0, x1, y1, num_dests_excl_root, has_root) with x0 <= x1, y0 <= y1."""
    rt_x, rt_y = phys_coords[0]
    by_y = {}
    for px, py in phys_coords:
        by_y.setdefault(py, set()).add(px)
    runs_by_y = {}
    for py, xs in by_y.items():
        sxs = sorted(xs)
        runs = []
        a = b = sxs[0]
        for x in sxs[1:]:
            if x == b + 1:
                b = x
            else:
                runs.append((a, b))
                a = b = x
        runs.append((a, b))
        runs_by_y[py] = runs

    open_rects = {}
    finished = []
    for py in sorted(runs_by_y):
        cur = set(runs_by_y[py])
        for k in list(open_rects):
            if k not in cur:
                y0, y1 = open_rects.pop(k)
                finished.append((k[0], y0, k[1], y1))
        for k in cur:
            if k in open_rects and open_rects[k][1] == py - 1:
                open_rects[k][1] = py
            else:
                if k in open_rects:
                    y0, y1 = open_rects.pop(k)
                    finished.append((k[0], y0, k[1], y1))
                open_rects[k] = [py, py]
    for k, (y0, y1) in open_rects.items():
        finished.append((k[0], y0, k[1], y1))

    out = []
    total = 0
    for x0, y0, x1, y1 in finished:
        cnt = (x1 - x0 + 1) * (y1 - y0 + 1)
        has_root = (x0 <= rt_x <= x1) and (y0 <= rt_y <= y1)
        nd = cnt - (1 if has_root else 0)
        out.append((x0, y0, x1, y1, nd, 1 if has_root else 0))
        total += cnt
    assert total == len(phys_coords), f"Rect cover mismatch: {total} != {len(phys_coords)}"
    return out


class MuseNorms:
    """Fast 23-bit IEEE FP32 RMSNorm + fused residual/pre-norm ops for Muse-Glimmer-1.5."""

    def __init__(self, device):
        self.device = device
        # 104 logical cores: rows 0..8 x 11 + row 9 x 5
        self.cores = [ttnn.CoreCoord(lx, ly) for ly in range(9) for lx in range(11)]
        self.cores += [ttnn.CoreCoord(lx, 9) for lx in range(5)]
        assert len(self.cores) == NC
        self.crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(4, 9)),
        ])

        phys = [(device.worker_core_from_logical_core(c).x,
                 device.worker_core_from_logical_core(c).y) for c in self.cores]
        self.phys = phys
        self.rt_x, self.rt_y = phys[0]
        self.rects = _compute_mcast_rects(phys)
        self.n_rects = len(self.rects)
        self._rect_flat = [v for r in self.rects for v in r]

        # All 110 cores for row-parallel prefill (up to 110 tile-rows = M=3520 in 1 wave!)
        self.cores_all = [ttnn.CoreCoord(lx, ly) for ly in range(10) for lx in range(11)]
        self.crs_all = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])

        # Static RT templates for muse_rmsn104
        row_leaders = {ly: phys[ly * MAX_ROW] for ly in range(N_ROWS)}
        self._dm_rt_104 = ttnn.RuntimeArgs()
        self._cm_rt_104 = ttnn.RuntimeArgs()
        for idx, c in enumerate(self.cores):
            lx, ly = c.x, c.y
            row_cnt = MAX_ROW if ly < 9 else 5
            rl_x, rl_y = row_leaders[ly]
            self._dm_rt_104[lx][ly] = [idx, lx, ly, row_cnt, rl_x, rl_y]
            self._cm_rt_104[lx][ly] = [idx, lx, row_cnt]

        self._sems_104 = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(3)]
        self._sems_grp = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(2)]

        # Precompute group RT templates:
        #   ng=2 (M=64): 2x52=104 cores, TPC=4
        #   ng=4 (M=128): 4x26=104 cores, TPC=8
        #   ng=8 (M=256): 8x13=104 cores, TPC=16
        #   ng=16 (M=512, SP4!): 16x4=64 cores, TPC=52
        self._grp_cache = {}
        grp_specs = [(2, 52), (4, 26), (8, 13), (16, 4)]
        order = sorted(range(NC), key=lambda i: (phys[i][1], phys[i][0]))
        for ng, g_cores in grp_specs:
            dm_rt = ttnn.RuntimeArgs()
            cm_rt = ttnn.RuntimeArgs()
            active_crs = []
            for g in range(ng):
                g_idxs = order[g * g_cores:(g + 1) * g_cores]
                g_phys = [phys[i] for i in g_idxs]
                grx, gry = g_phys[0]
                g_rects = _compute_mcast_rects(g_phys)
                g_rflat = [v for (x0, y0, x1, y1, nd, _hr) in g_rects for v in (x0, y0, x1, y1, nd)]
                for lid, i in enumerate(g_idxs):
                    c = self.cores[i]
                    dm_rt[c.x][c.y] = [g, lid, grx, gry, len(g_rects)] + g_rflat
                    cm_rt[c.x][c.y] = [lid]
                    active_crs.append(ttnn.CoreRange(c, c))
            crs_g = self.crs if (ng * g_cores == NC) else ttnn.CoreRangeSet(active_crs)
            sems_g = self._sems_grp if (ng * g_cores == NC) else [
                ttnn.SemaphoreDescriptor(id=i, core_ranges=crs_g, initial_value=0) for i in range(2)
            ]
            self._grp_cache[ng] = (g_cores, HT // g_cores, dm_rt, cm_rt, crs_g, sems_g)

        self._inv_h_bits = _f32_bits(1.0 / H)
        self._utd_104 = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (5, 7, 9, 10, 11):
            self._utd_104[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        self._utd_rp = [ttnn.UnpackToDestMode.Default] * 64
        self._utd_rp[9] = ttnn.UnpackToDestMode.UnpackToDestFp32

        self._ccfg_104 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        self._ccfg_104.unpack_to_dest_mode = self._utd_104

        self._ccfg_rp = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        self._ccfg_rp.unpack_to_dest_mode = self._utd_rp

    def prep_weight(self, w_1d, mesh_mapper=None):
        """Prepare 1D norm weight [H] (pre-shifted +1.0 for layer norms) -> [1, 1, 32, H] bf16 TILE."""
        wt = torch.as_tensor(w_1d, dtype=torch.float32).reshape(1, 1, 1, H).expand(1, 1, 32, H).to(torch.bfloat16).contiguous()
        kw = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if mesh_mapper is not None:
            kw["mesh_mapper"] = mesh_mapper
        return ttnn.from_torch(wt, **kw)

    def _cb(self, crs, i, n, fmt, page):
        return ttnn.CBDescriptor(
            total_size=page * n, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
        )

    def _launch_104(self, x, out, dw, dres, dpw, do2, nt_m, has_w, has_resid, has_pre, eps, pre_eps):
        B16, F32 = ttnn.bfloat16, ttnn.float32
        x_dt = x.dtype
        o1_dt = out.dtype
        o2_dt = do2.dtype if has_pre else o1_dt
        tb_x = 1088 if x_dt == ttnn.bfloat8_b else TB
        tb_o1 = 1088 if o1_dt == ttnn.bfloat8_b else TB
        tb_o2 = 1088 if o2_dt == ttnn.bfloat8_b else TB
        cb = lambda i, n, fmt, page: self._cb(self.crs, i, n, fmt, page)  # noqa: E731
        cbs = [
            cb(0, 4, x_dt, tb_x), cb(4, 1, F32, TB_F32), cb(5, 2 * MAX_ROW, F32, TB_F32),
            cb(6, 1, F32, TB_F32), cb(7, 2 * N_ROWS, F32, TB_F32), cb(8, 1, F32, TB_F32),
            cb(9, 2, F32, TB_F32), cb(10, 2, F32, TB_F32), cb(16, 4, o1_dt, tb_o1),
        ]
        if has_w:
            cbs.append(cb(1, 2, B16, TB))
        if has_resid:
            cbs.append(cb(2, 4, B16, TB))
        if has_pre:
            cbs += [cb(3, 2, B16, TB), cb(11, 2, F32, TB_F32), cb(17, 4, o2_dt, tb_o2)]

        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct_tail = [nt_m, has_w, has_resid, has_pre, tb_x, tb_o1, tb_o2] + acc(x, out, dw, dres, dpw, do2)
        common_rt = [
            x.buffer_address(), out.buffer_address(), dw.buffer_address(),
            dres.buffer_address(), dpw.buffer_address(), do2.buffer_address(),
            self.rt_x, self.rt_y, self.n_rects,
        ] + self._rect_flat
        ccfg = self._ccfg_104
        if x_dt == ttnn.bfloat8_b or o1_dt == ttnn.bfloat8_b or o2_dt == ttnn.bfloat8_b:
            ccfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                math_approx_mode=False, bfp8_pack_precise=True,
            )
            ccfg.unpack_to_dest_mode = self._utd_104
        kernels = [
            ttnn.KernelDescriptor(kernel_source=_DM_104, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=self.crs, compile_time_args=[0] + ct_tail,
                                  runtime_args=self._dm_rt_104, common_runtime_args=common_rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=_DM_104, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=self.crs, compile_time_args=[1] + ct_tail,
                                  runtime_args=self._dm_rt_104, common_runtime_args=common_rt,
                                  config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=_CM_104, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=self.crs,
                                  compile_time_args=[nt_m, has_w, has_resid, has_pre, self._inv_h_bits,
                                                     _f32_bits(eps), _f32_bits(pre_eps)],
                                  runtime_args=self._cm_rt_104, config=ccfg),
        ]
        io = [x, dw, dres, dpw, out] + ([do2] if has_pre else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=self._sems_104, cbs=cbs))

    def _launch_grp(self, ng, x, out, dw, dres, dpw, do2, has_w, has_resid, has_pre, eps, pre_eps):
        g_cores, tpc, dm_rt, cm_rt, crs_g, sems_g = self._grp_cache[ng]
        B16, F32 = ttnn.bfloat16, ttnn.float32
        x_dt = x.dtype
        o1_dt = out.dtype
        o2_dt = do2.dtype if has_pre else o1_dt
        tb_x = 1088 if x_dt == ttnn.bfloat8_b else TB
        tb_o1 = 1088 if o1_dt == ttnn.bfloat8_b else TB
        tb_o2 = 1088 if o2_dt == ttnn.bfloat8_b else TB
        cb = lambda i, n, fmt, page: self._cb(crs_g, i, n, fmt, page)  # noqa: E731
        cbs = [
            cb(0, tpc, x_dt, tb_x), cb(4, 1, F32, TB_F32), cb(5, 2 * g_cores, F32, TB_F32),
            cb(8, 1, F32, TB_F32), cb(9, 2, F32, TB_F32), cb(10, tpc, F32, TB_F32),
            cb(16, tpc, o1_dt, tb_o1),
        ]
        if has_w:
            cbs.append(cb(1, tpc, B16, TB))
        if has_resid:
            cbs.append(cb(2, tpc, B16, TB))
        if has_pre:
            cbs += [cb(3, tpc, B16, TB), cb(11, tpc, F32, TB_F32), cb(17, tpc, o2_dt, tb_o2)]

        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct_tail = [g_cores, tpc, has_w, has_resid, has_pre, tb_x, tb_o1, tb_o2] + acc(x, out, dw, dres, dpw, do2)
        common_rt = [
            x.buffer_address(), out.buffer_address(), dw.buffer_address(),
            dres.buffer_address(), dpw.buffer_address(), do2.buffer_address(),
        ]
        ccfg = self._ccfg_104
        if x_dt == ttnn.bfloat8_b or o1_dt == ttnn.bfloat8_b or o2_dt == ttnn.bfloat8_b:
            ccfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                math_approx_mode=False, bfp8_pack_precise=True,
            )
            ccfg.unpack_to_dest_mode = self._utd_104
        kernels = [
            ttnn.KernelDescriptor(kernel_source=_DM_GRP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs_g, compile_time_args=[0] + ct_tail,
                                  runtime_args=dm_rt, common_runtime_args=common_rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=_DM_GRP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs_g, compile_time_args=[1] + ct_tail,
                                  runtime_args=dm_rt, common_runtime_args=common_rt,
                                  config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=_CM_GRP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs_g,
                                  compile_time_args=[g_cores, tpc, has_w, has_resid, has_pre, self._inv_h_bits,
                                                     _f32_bits(eps), _f32_bits(pre_eps)],
                                  runtime_args=cm_rt, config=ccfg),
        ]
        io = [x, dw, dres, dpw, out] + ([do2] if has_pre else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems_g, cbs=cbs))

    def _launch_rowpar(self, x, out, dw, dres, dpw, do2, nt_m, has_w, has_resid, has_pre, eps, pre_eps):
        n_active = min(nt_m, 110)
        crs = ttnn.num_cores_to_corerangeset(n_active, ttnn.CoreCoord(11, 10), row_wise=True)
        B16, F32 = ttnn.bfloat16, ttnn.float32
        x_dt = x.dtype
        o1_dt = out.dtype
        o2_dt = do2.dtype if has_pre else o1_dt
        tb_x = 1088 if x_dt == ttnn.bfloat8_b else TB
        tb_o1 = 1088 if o1_dt == ttnn.bfloat8_b else TB
        tb_o2 = 1088 if o2_dt == ttnn.bfloat8_b else TB

        cb = lambda i, n, fmt, page: self._cb(crs, i, n, fmt, page)  # noqa: E731
        cbs = [cb(0, HT, x_dt, tb_x), cb(9, 1, F32, TB_F32), cb(16, 16, o1_dt, tb_o1)]
        if has_w:
            cbs.append(cb(1, 16, B16, TB))
        if has_resid:
            cbs.append(cb(2, HT, B16, TB))
        if has_pre:
            cbs += [cb(3, 16, B16, TB), cb(11, HT, B16, TB), cb(17, 16, o2_dt, tb_o2)]

        base, extra = divmod(nt_m, n_active)
        dm_rt = ttnn.RuntimeArgs()
        cm_rt = ttnn.RuntimeArgs()
        t0 = 0
        for i in range(n_active):
            c = self.cores_all[i]
            cnt = base + (1 if i < extra else 0)
            dm_rt[c.x][c.y] = [t0, cnt]
            cm_rt[c.x][c.y] = [cnt]
            t0 += cnt

        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct_tail = [has_w, has_resid, has_pre, tb_x, tb_o1, tb_o2] + acc(x, out, dw, dres, dpw, do2)
        common_rt = [
            x.buffer_address(), out.buffer_address(), dw.buffer_address(),
            dres.buffer_address(), dpw.buffer_address(), do2.buffer_address(),
        ]
        ccfg = self._ccfg_rp
        if x_dt == ttnn.bfloat8_b or o1_dt == ttnn.bfloat8_b or o2_dt == ttnn.bfloat8_b:
            ccfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                math_approx_mode=False, bfp8_pack_precise=True,
            )
            ccfg.unpack_to_dest_mode = self._utd_rp
        kernels = [
            ttnn.KernelDescriptor(kernel_source=_DM_RP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs, compile_time_args=[0] + ct_tail,
                                  runtime_args=dm_rt, common_runtime_args=common_rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=_DM_RP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs, compile_time_args=[1] + ct_tail,
                                  runtime_args=dm_rt, common_runtime_args=common_rt,
                                  config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=_CM_RP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs,
                                  compile_time_args=[has_w, has_resid, has_pre, self._inv_h_bits,
                                                     _f32_bits(eps), _f32_bits(pre_eps)],
                                  runtime_args=cm_rt, config=ccfg),
        ]
        io = [x, dw, dres, dpw, out] + ([do2] if has_pre else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))

    def _launch(self, x, out, w=None, resid=None, pre_w=None, out2=None, eps=1e-5, pre_eps=1e-5):
        M = x.shape[-2]
        assert x.shape[-1] == H and (M % 32 == 0), f"Expected [..., k*32, {H}], got {tuple(x.shape)}"
        nt_m = M // 32
        has_w = 1 if w is not None else 0
        has_resid = 1 if resid is not None else 0
        has_pre = 1 if pre_w is not None else 0
        assert (not has_pre) or has_resid, "pre_norm fusion requires resid"

        dw = w if has_w else x
        dres = resid if has_resid else x
        dpw = pre_w if has_pre else x
        do2 = out2 if has_pre else out

        if nt_m in (2, 4, 8, 16):
            self._launch_grp(nt_m, x, out, dw, dres, dpw, do2, has_w, has_resid, has_pre, eps, pre_eps)
        elif nt_m >= 8:
            self._launch_rowpar(x, out, dw, dres, dpw, do2, nt_m, has_w, has_resid, has_pre, eps, pre_eps)
        else:
            self._launch_104(x, out, dw, dres, dpw, do2, nt_m, has_w, has_resid, has_pre, eps, pre_eps)
        return (out, out2) if has_pre else out

    def rms_norm(self, x, w=None, eps=1e-5, out=None, mem_cfg=ttnn.DRAM_MEMORY_CONFIG, out_dtype=None):
        if out is None:
            dt = ttnn.bfloat16 if out_dtype is None else out_dtype
            out = ttnn.allocate_tensor_on_device(x.shape, dt, ttnn.TILE_LAYOUT, self.device, mem_cfg)
        return self._launch(x, out, w=w, eps=eps)

    def post_norm_resid_add(self, x, post_w, resid, post_eps=1e-8, out=None, mem_cfg=ttnn.DRAM_MEMORY_CONFIG, out_dtype=None):
        if out is None:
            dt = ttnn.bfloat16 if out_dtype is None else out_dtype
            out = ttnn.allocate_tensor_on_device(x.shape, dt, ttnn.TILE_LAYOUT, self.device, mem_cfg)
        return self._launch(x, out, w=post_w, resid=resid, eps=post_eps)

    def post_norm_resid_pre_norm(self, x, post_w, resid, pre_w, post_eps=1e-8, pre_eps=1e-5,
                                 out_resid=None, out_norm=None, mem_cfg=ttnn.DRAM_MEMORY_CONFIG,
                                 out_norm_dtype=None):
        if out_resid is None:
            out_resid = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mem_cfg)
        if out_norm is None:
            dt_n = ttnn.bfloat16 if out_norm_dtype is None else out_norm_dtype
            out_norm = ttnn.allocate_tensor_on_device(x.shape, dt_n, ttnn.TILE_LAYOUT, self.device, mem_cfg)
        return self._launch(x, out_resid, w=post_w, resid=resid, pre_w=pre_w, out2=out_norm,
                            eps=post_eps, pre_eps=pre_eps)
