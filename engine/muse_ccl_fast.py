# SPDX-License-Identifier: Apache-2.0
"""Fast Direct-EDM Fused AllReduce (`RingAR2`, `RingAR4`) & BFP8 Prefill AllReduce for Muse-Glimmer-1.5-30B.

Targets:
  - Decode/Verify (`M = 16, 32, 64, 128`, `H = 6656`): 1-program direct-EDM exchange + fused FP32 sum
    (zero separate ttnn.add launch, zero local copy, 2 persistent ping-pong buffers + gsems,
     1024 B/tile half-tile optimization when M <= 16!).
  - Prefill (`C = 1024, 2048`, `H = 6656`): BFP8-compressed AllReduce vs raw BF16.
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ccl")
_DM_SRC = os.path.join(_KDIR, "ring_ar_edm_dm.cpp")
_CMP_SRC = os.path.join(_KDIR, "ring_ar_edm_compute.cpp")
_FAST2_DM_SRC = os.path.join(_KDIR, "ring_ar2_fast_dm.cpp")
_FAST2_CMP_SRC = os.path.join(_KDIR, "ring_ar2_fast_compute.cpp")
_FAST4_DM_SRC = os.path.join(_KDIR, "ring_ar4_fast_dm.cpp")

MGD_2C_1CABLE = os.path.join(_KDIR, "mgd_1x2_1cable.textproto")
MGD_2C_2CABLE = os.path.join(_KDIR, "mgd_1x2_2cable.textproto")
MGD_4C_RING = "/opt/qwen4/flash_next/p4/mgd_1x4_ring_ink.textproto"


class _RingARBase:
    """Shared direct-EDM fused AllReduce engine for ND=2 and ND=4."""

    def __init__(self, mesh, nd: int, recv_in_l1: bool = False):
        assert nd in (2, 4)
        self.mesh = mesh
        self.nd = nd
        self.recv_in_l1 = bool(recv_in_l1)
        self.n_cores = 2 if nd == 2 else 4
        self.cores = [ttnn.CoreCoord(i, 0) for i in range(self.n_cores)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        self.fids = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, r)) for r in range(nd)]
        self.defines = ttnn.get_fabric_kernel_defines("Linear")
        grid = mesh.compute_with_storage_grid_size()
        self._all_cores_crs = ttnn.num_cores_to_corerangeset(grid.x * grid.y, grid, row_wise=True)
        self.gsems = [ttnn.create_global_semaphore(mesh, self._all_cores_crs, 0) for _ in range(2)]
        self.gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self.gsems]
        self.nocs = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        self._recv_slots = {}
        self._out_slots = {}
        self._cbs_cache = {}
        self._seq = 0
        self._sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)] if nd == 4 else []

    def _get_cbs(self, chunk_b: int, k_pkt: int):
        key = (chunk_b, k_pkt)
        cbs = self._cbs_cache.get(key)
        if cbs is None:
            pkt_b = k_pkt * chunk_b
            bf16 = ttnn.bfloat16
            cbs = [
                ttnn.CBDescriptor(total_size=4 * pkt_b, core_ranges=self.crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, pkt_b)]),
                ttnn.CBDescriptor(total_size=3 * 128, core_ranges=self.crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 128)]),
                ttnn.CBDescriptor(total_size=64, core_ranges=self.crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, 64)]),
                ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=self.crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=self.crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(4, bf16, 2048)]),
            ]
            if self.nd == 4:
                cbs.extend([
                    ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=self.crs,
                                      format_descriptors=[ttnn.CBFormatDescriptor(5, bf16, 2048)]),
                    ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=self.crs,
                                      format_descriptors=[ttnn.CBFormatDescriptor(6, bf16, 2048)]),
                ])
            cbs.append(
                ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=self.crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(16, bf16, 2048)])
            )
            self._cbs_cache[key] = cbs
        return cbs

    def _get_recv_pair(self, M: int, W: int, dtype):
        use_l1 = self.recv_in_l1 and (M <= 32)
        key = (M, W, str(dtype), use_l1)
        pair = self._recv_slots.get(key)
        if pair is None:
            mc = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
            pair = [
                ttnn.empty((1, self.nd, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh, memory_config=mc),
                ttnn.empty((1, self.nd, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh, memory_config=mc),
            ]
            self._recv_slots[key] = pair
        return pair

    def _get_out_tensor(self, M: int, W: int, dtype, mem_cfg):
        key = (M, W, str(dtype), str(mem_cfg))
        out = self._out_slots.get(key)
        if out is None:
            out = ttnn.empty((1, 1, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                             device=self.mesh, memory_config=mem_cfg)
            self._out_slots[key] = out
        return out

    def __call__(self, x, out=None, memory_config=None):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        M, W = int(x.shape[2]), int(x.shape[3])
        assert W % 32 == 0, f"W={W} must be multiple of 32"
        mt = (M + 31) // 32
        wt = W // 32
        nt = mt * wt
        chunk_b = 1024 if M <= 16 else 2048
        k_pkt = 4 if chunk_b == 1024 else 2
        tx_half = nt // 2
        assert nt % 2 == 0 and tx_half % k_pkt == 0, f"nt={nt} incompatible with k_pkt={k_pkt}"

        slot = self._seq & 1
        self._seq += 1
        recv = self._get_recv_pair(M, W, x.dtype)[slot]
        gsem_addr = self.gsem_addrs[slot]
        if out is None:
            mc = memory_config if memory_config is not None else x.memory_config()
            out = ttnn.empty((1, 1, M, W), dtype=x.dtype, layout=ttnn.TILE_LAYOUT,
                             device=self.mesh, memory_config=mc)

        in_dts = ttnn.get_device_tensors(x)
        recv_dts = ttnn.get_device_tensors(recv)
        out_dts = ttnn.get_device_tensors(out)
        acc = (
            ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(recv).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        )
        cbs = self._get_cbs(chunk_b, k_pkt)
        mesh_pd = ttnn.MeshProgramDescriptor()

        for r in range(self.nd):
            in_addr = in_dts[r].buffer_address()
            recv_addr = recv_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            common = [in_addr, recv_addr, out_addr, gsem_addr, r, 0]

            rr0, rr1, rrc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = []
            dst_ranks = []
            link_idxs = []

            if self.nd == 2:
                # 2 links directly between r and (1-r); zero cross-core sync!
                loc_q = tx_half
                for i, c in enumerate(self.cores):
                    tx_t0 = 0 if i == 0 else tx_half
                    loc_t0 = tx_t0
                    tx_ranges.append(1)
                    dst_ranks.append(1 - r)
                    link_idxs.append(i)
                    nc = self.nocs[i]
                    rr0[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, 1]
                    rr1[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, 1, 1, nc.x, nc.y, 0, 0, 0, 0, 0, 0]
                    rrc[c.x][c.y] = [loc_q]
            else:
                # Closed 4-ring symmetric 0.75x load:
                #   c0 (fwd link0): [0..nt/2)   range=2 -> r+1, r+2
                #   c1 (fwd link1): [nt/2..nt)  range=1 -> r+1
                #   c2 (bwd link0): [nt/2..nt)  range=2 -> r-1, r-2
                #   c3 (bwd link1): [0..nt/2)   range=1 -> r-1
                loc_q = nt // 4
                c0, c1, c2, c3 = self.nocs
                plan = [
                    (0, tx_half, 2, (r + 1) % 4, 0),
                    (tx_half, tx_half, 1, (r + 1) % 4, 1),
                    (tx_half, tx_half, 2, (r + 3) % 4, 0),
                    (0, tx_half, 1, (r + 3) % 4, 1),
                ]
                for i, c in enumerate(self.cores):
                    tx_t0, tx_n, tx_r, dr, li = plan[i]
                    loc_t0 = i * loc_q
                    loc_n = (nt - loc_t0) if i == 3 else loc_q
                    tx_ranges.append(tx_r)
                    dst_ranks.append(dr)
                    link_idxs.append(li)
                    exp_sem = 6 if i == 0 else 0
                    rr0[c.x][c.y] = [i, tx_t0, tx_n, loc_t0, loc_n, tx_r]
                    rr1[c.x][c.y] = [
                        i, tx_t0, tx_n, loc_t0, loc_n, tx_r,
                        exp_sem, c0.x, c0.y,
                        c1.x, c1.y, c2.x, c2.y, c3.x, c3.y,
                    ]
                    rrc[c.x][c.y] = [loc_n]

            k0 = ttnn.KernelDescriptor(
                kernel_source=_DM_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[0, self.nd, chunk_b, k_pkt, nt] + acc,
                runtime_args=rr0, common_runtime_args=common, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_DM_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[1, self.nd, chunk_b, k_pkt, nt] + acc,
                runtime_args=rr1, common_runtime_args=common, defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            kc = ttnn.KernelDescriptor(
                kernel_source=_CMP_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[self.nd], runtime_args=rrc,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    fp32_dest_acc_en=True,
                    math_approx_mode=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=self._sems, cbs=cbs)
            for i, c in enumerate(self.cores):
                if tx_ranges[i] > 0:
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_ranks[i]], link_idxs[i], prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, recv, out], mesh_pd)
        return out


class RingAR2Fast:
    """2-card 2-link direct-EDM + 22-core SyncFull BATCH=8 fused AllReduce (`ring_ar2_fast_{dm,compute}.cpp`).

    EDM cores (0,0), (1,0) stream [0..NT/2) and [NT/2..NT) independently over links 0,1 and wake
    rows y=1 (11 cores) and y=2 (11 cores) via 1 single multicast packet each!
    """

    def __init__(self, mesh, recv_in_l1: bool = True, n_red_per_row: int = 11, num_links: int = 2):
        self.mesh = mesh
        self.nd = 2
        self.num_links = int(num_links)
        assert self.num_links in (2, 4), f"RingAR2Fast supports num_links=2 or 4, got {num_links}"
        self.recv_in_l1 = bool(recv_in_l1)
        self.n_red_row = int(n_red_per_row)
        self.edm_cores = [ttnn.CoreCoord(i, 0) for i in range(self.num_links)]
        self.red_rows = [
            [ttnn.CoreCoord(x, 1 + i) for x in range(self.n_red_row)]
            for i in range(self.num_links)
        ]
        self.red_row0 = self.red_rows[0]
        self.red_row1 = self.red_rows[1]
        self.all_cores = self.edm_cores + [c for row in self.red_rows for c in row]
        self.edm_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.edm_cores[0], self.edm_cores[-1])])
        self.red_crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(row[0], row[-1]) for row in self.red_rows
        ])
        self.all_crs = ttnn.CoreRangeSet(
            [ttnn.CoreRange(self.edm_cores[0], self.edm_cores[-1])]
            + [ttnn.CoreRange(row[0], row[-1]) for row in self.red_rows]
        )
        self.fids = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, r)) for r in range(2)]
        self.defines = ttnn.get_fabric_kernel_defines("Linear")
        grid = mesh.compute_with_storage_grid_size()
        self._grid_crs = ttnn.num_cores_to_corerangeset(grid.x * grid.y, grid, row_wise=True)
        self.gsems = [ttnn.create_global_semaphore(mesh, self._grid_crs, 0) for _ in range(2)]
        self.gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self.gsems]
        self.edm_nocs = [mesh.worker_core_from_logical_core(c) for c in self.edm_cores]
        self.red_rects = [
            (mesh.worker_core_from_logical_core(row[0]), mesh.worker_core_from_logical_core(row[-1]))
            for row in self.red_rows
        ]
        self.red_rect0, self.red_rect1 = self.red_rects[0], self.red_rects[1]
        self._sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.all_crs, initial_value=0)]
        self._recv_slots = {}
        self._cbs_cache = {}
        self._seq = 0

    def _get_cbs(self, chunk_b: int, k_pkt: int):
        key = (chunk_b, k_pkt)
        cbs = self._cbs_cache.get(key)
        if cbs is None:
            pkt_b = k_pkt * chunk_b
            bf16 = ttnn.bfloat16
            cbs = [
                ttnn.CBDescriptor(total_size=4 * pkt_b, core_ranges=self.edm_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, pkt_b)]),
                ttnn.CBDescriptor(total_size=4 * 128, core_ranges=self.edm_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 128)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(2, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=64, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 64)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(16, bf16, 2048)]),
            ]
            self._cbs_cache[key] = cbs
        return cbs

    def _get_recv_pair(self, M: int, W: int, dtype):
        use_l1 = self.recv_in_l1 and (M <= 32)
        key = (M, W, str(dtype), use_l1)
        pair = self._recv_slots.get(key)
        if pair is None:
            mc = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
            pair = [
                ttnn.empty((1, 2, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh, memory_config=mc),
                ttnn.empty((1, 2, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh, memory_config=mc),
            ]
            self._recv_slots[key] = pair
        return pair

    def __call__(self, x, out=None, memory_config=None, k_pkt: Optional[int] = None):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
        M, W = int(x.shape[2]), int(x.shape[3])
        nt = ((M + 31) // 32) * (W // 32)
        chunk_b = 1024 if M <= 16 else 2048
        if k_pkt is None:
            k_pkt = 4 if chunk_b == 1024 else 2
        nl = self.num_links
        tx_per = nt // nl
        assert nt % nl == 0 and tx_per % k_pkt == 0, f"nt={nt}, nl={nl}, k_pkt={k_pkt}"

        slot = self._seq & 1
        self._seq += 1
        recv = self._get_recv_pair(M, W, x.dtype)[slot]
        gsem_addr = self.gsem_addrs[slot]
        if out is None:
            mc = memory_config if memory_config is not None else x.memory_config()
            out = ttnn.empty((1, 1, M, W), dtype=x.dtype, layout=ttnn.TILE_LAYOUT,
                             device=self.mesh, memory_config=mc)

        in_dts = ttnn.get_device_tensors(x)
        recv_dts = ttnn.get_device_tensors(recv)
        out_dts = ttnn.get_device_tensors(out)
        acc = (
            ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(recv).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        )
        cbs = self._get_cbs(chunk_b, k_pkt)
        rects = self.red_rects
        red_rows = self.red_rows
        mesh_pd = ttnn.MeshProgramDescriptor()

        for r in range(2):
            common = [in_dts[r].buffer_address(), recv_dts[r].buffer_address(), out_dts[r].buffer_address(), gsem_addr, r]
            rr0, rr1, rrc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(self.edm_cores):
                tx_t0 = i * tx_per
                nc = self.edm_nocs[i]
                rc0, rc1 = rects[i]
                rr0[c.x][c.y] = [1, tx_t0, tx_per]
                rr1[c.x][c.y] = [1, tx_t0, tx_per, nc.x, nc.y, rc0.x, rc0.y, rc1.x, rc1.y, self.n_red_row]
                rrc[c.x][c.y] = [1, 0]
                # Evenly split tx_per tiles across n_red_row cores
                per = tx_per // self.n_red_row
                rem = tx_per % self.n_red_row
                off = tx_t0
                for j, rc in enumerate(red_rows[i]):
                    cnt = per + (1 if j < rem else 0)
                    rr0[rc.x][rc.y] = [0, off, cnt]
                    rr1[rc.x][rc.y] = [0, off, cnt]
                    rrc[rc.x][rc.y] = [0, cnt]
                    off += cnt

            k0 = ttnn.KernelDescriptor(
                kernel_source=_FAST2_DM_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[0, chunk_b, k_pkt, nt, 2, 0] + acc,
                runtime_args=rr0, common_runtime_args=common, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_FAST2_DM_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[1, chunk_b, k_pkt, nt, 2, 0] + acc,
                runtime_args=rr1, common_runtime_args=common, defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            kc = ttnn.KernelDescriptor(
                kernel_source=_FAST2_CMP_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[2], runtime_args=rrc,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                    math_approx_mode=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=self._sems, cbs=cbs)
            for i, c in enumerate(self.edm_cores):
                fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[1 - r], i, prog, c)
                prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, recv, out], mesh_pd)
        return out


class RingAR4Fast:
    """4-card closed-ring (0-3-1-2-0) symmetric 0.75x Direct-EDM + 44-core SyncFull BATCH=8 AllReduce.

    Uses `ring_ar4_fast_dm.cpp` + `ring_ar2_fast_compute.cpp` (compiled with ND=4).
    Note: Opt-in via `MuseCCL(..., fast_ar=True)` or `MUSE_FAST_AR4=1` pending live 4-card gate.
    """

    def __init__(self, mesh, recv_in_l1: bool = False, red_rows: int = 4):
        self.mesh = mesh
        self.nd = 4
        self.recv_in_l1 = bool(recv_in_l1)
        self.red_rows = int(red_rows)
        grid = mesh.compute_with_storage_grid_size()
        self.row_w = int(grid.x)
        self.n_red = self.red_rows * self.row_w
        self.edm_cores = [ttnn.CoreCoord(i, 0) for i in range(4)]
        self.red_cores = [ttnn.CoreCoord(x, y) for y in range(1, 1 + self.red_rows) for x in range(self.row_w)]
        self.edm_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.edm_cores[0], self.edm_cores[-1])])
        self.red_crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(self.row_w - 1, self.red_rows))
        ])
        self.all_crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(self.edm_cores[0], self.edm_cores[-1]),
            ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(self.row_w - 1, self.red_rows)),
        ])
        self.fids = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, r)) for r in range(4)]
        self.defines = ttnn.get_fabric_kernel_defines("Linear")
        self._grid_crs = ttnn.num_cores_to_corerangeset(grid.x * grid.y, grid, row_wise=True)
        self.gsems = [ttnn.create_global_semaphore(mesh, self._grid_crs, 0) for _ in range(2)]
        self.gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self.gsems]
        self.c0_noc = mesh.worker_core_from_logical_core(self.edm_cores[0])
        self.red_rect = (
            mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 1)),
            mesh.worker_core_from_logical_core(ttnn.CoreCoord(self.row_w - 1, self.red_rows)),
        )
        self._sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.all_crs, initial_value=0)]
        self._recv_slots = {}
        self._cbs_cache = {}
        self._seq = 0

    def _get_cbs(self, chunk_b: int, k_pkt: int):
        key = (chunk_b, k_pkt)
        cbs = self._cbs_cache.get(key)
        if cbs is None:
            pkt_b = k_pkt * chunk_b
            bf16 = ttnn.bfloat16
            cbs = [
                ttnn.CBDescriptor(total_size=4 * pkt_b, core_ranges=self.edm_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(0, bf16, pkt_b)]),
                ttnn.CBDescriptor(total_size=4 * 128, core_ranges=self.edm_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 128)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(2, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(3, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(4, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(5, bf16, 2048)]),
                ttnn.CBDescriptor(total_size=64, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 64)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(16, bf16, 2048)]),
            ]
            self._cbs_cache[key] = cbs
        return cbs

    def _get_recv_pair(self, M: int, W: int, dtype):
        use_l1 = self.recv_in_l1 and (M <= 16)
        key = (M, W, str(dtype), use_l1)
        pair = self._recv_slots.get(key)
        if pair is None:
            mc = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
            pair = [
                ttnn.empty((1, 4, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh, memory_config=mc),
                ttnn.empty((1, 4, M, W), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh, memory_config=mc),
            ]
            self._recv_slots[key] = pair
        return pair

    def __call__(self, x, out=None, memory_config=None, k_pkt: Optional[int] = None):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
        M, W = int(x.shape[2]), int(x.shape[3])
        nt = ((M + 31) // 32) * (W // 32)
        chunk_b = 1024 if M <= 16 else 2048
        if k_pkt is None:
            k_pkt = 4 if chunk_b == 1024 else 2
        tx_half = nt // 2
        assert nt % 2 == 0 and tx_half % k_pkt == 0

        slot = self._seq & 1
        self._seq += 1
        recv = self._get_recv_pair(M, W, x.dtype)[slot]
        gsem_addr = self.gsem_addrs[slot]
        if out is None:
            mc = memory_config if memory_config is not None else x.memory_config()
            out = ttnn.empty((1, 1, M, W), dtype=x.dtype, layout=ttnn.TILE_LAYOUT,
                             device=self.mesh, memory_config=mc)

        in_dts = ttnn.get_device_tensors(x)
        recv_dts = ttnn.get_device_tensors(recv)
        out_dts = ttnn.get_device_tensors(out)
        acc = (
            ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(recv).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        )
        cbs = self._get_cbs(chunk_b, k_pkt)
        rc0, rc1 = self.red_rect
        per = nt // self.n_red
        rem = nt % self.n_red
        mesh_pd = ttnn.MeshProgramDescriptor()

        for r in range(4):
            common = [in_dts[r].buffer_address(), recv_dts[r].buffer_address(), out_dts[r].buffer_address(), gsem_addr, r]
            rr0, rr1, rrc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            plan = [
                (0, tx_half, 2, (r + 1) % 4, 0),
                (tx_half, tx_half, 1, (r + 1) % 4, 1),
                (tx_half, tx_half, 2, (r + 3) % 4, 0),
                (0, tx_half, 1, (r + 3) % 4, 1),
            ]
            for i, c in enumerate(self.edm_cores):
                tx_t0, tx_n, tx_r, _, _ = plan[i]
                rr0[c.x][c.y] = [1, tx_t0, tx_n]
                rr1[c.x][c.y] = [1, tx_t0, tx_n, tx_r, i, self.c0_noc.x, self.c0_noc.y, rc0.x, rc0.y, rc1.x, rc1.y, self.n_red]
                rrc[c.x][c.y] = [1, 0]
            off = 0
            for j, rc in enumerate(self.red_cores):
                cnt = per + (1 if j < rem else 0)
                rr0[rc.x][rc.y] = [0, off, cnt]
                rr1[rc.x][rc.y] = [0, off, cnt]
                rrc[rc.x][rc.y] = [0, cnt]
                off += cnt

            k0 = ttnn.KernelDescriptor(
                kernel_source=_FAST4_DM_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[0, chunk_b, k_pkt, nt, 0] + acc,
                runtime_args=rr0, common_runtime_args=common, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_FAST4_DM_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[1, chunk_b, k_pkt, nt, 0] + acc,
                runtime_args=rr1, common_runtime_args=common, defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            kc = ttnn.KernelDescriptor(
                kernel_source=_FAST2_CMP_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[4], runtime_args=rrc,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                    math_approx_mode=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=self._sems, cbs=cbs)
            for i, c in enumerate(self.edm_cores):
                _, _, _, dr, li = plan[i]
                fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dr], li, prog, c)
                prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, recv, out], mesh_pd)
        return out


class RingAR2(_RingARBase):
    """Direct-EDM 2-card 2-link fused AllReduce."""
    def __init__(self, mesh, recv_in_l1: bool = True):
        super().__init__(mesh, nd=2, recv_in_l1=recv_in_l1)


class RingAR4(_RingARBase):
    """Direct-EDM 4-card closed-ring symmetric 2-link/hop fused AllReduce."""
    def __init__(self, mesh, recv_in_l1: bool = True):
        super().__init__(mesh, nd=4, recv_in_l1=recv_in_l1)


def bfp8_all_reduce(x, num_links: int = 2, topology=None, memory_config=None):
    """BFP8-compressed prefill AllReduce (2x less wire traffic on C=1024/2048!)."""
    if topology is None:
        topology = ttnn.Topology.Linear
    orig_dt = x.dtype
    x8 = ttnn.typecast(x, ttnn.bfloat8_b) if orig_dt != ttnn.bfloat8_b else x
    kw = dict(num_links=num_links, topology=topology)
    if memory_config is not None:
        kw["memory_config"] = memory_config
    y8 = ttnn.all_reduce(x8, **kw)
    if orig_dt != ttnn.bfloat8_b:
        return ttnn.typecast(y8, orig_dt)
    return y8
