# SPDX-License-Identifier: Apache-2.0
"""Staged `RingAR4LineFast` (1x4 FABRIC_1D Linear direct-EDM + 44-core SyncFull AllReduce).

Zero active files modified! Ready to test & promote after Step B finishes.
Matches `qwen4`'s proven `fl_ccl4.py` forwarding scheme (zero D0<->D3 wrap needed):
  - c0 (0,0) fwd link 0: tx [0..NT/2)   range = 3 - r (skip if r==3)
  - c1 (1,0) fwd link 1: tx [NT/2..NT)  range = 3 - r (skip if r==3)
  - c2 (2,0) bwd link 0: tx [0..NT/2)   range = r     (skip if r==0)
  - c3 (3,0) bwd link 1: tx [NT/2..NT)  range = r     (skip if r==0)
Every rank receives exact `2*(3-r) + 2*r = 6` peer atomic incs on `gsem[slot]`,
matching `noc_semaphore_wait_min(gsem_ptr, 6u)` in `ring_ar4_fast_dm.cpp`!

Before running on 4 cards, apply one 2-line guard to `ring_ar4_fast_dm.cpp`:
  - ROLE 1 (BRISC, is_edm=1): `if (tx_range == 0u) { if (cid == 0u) { /* wait 6 & mcast */ } return; }`
  - Wait: rank r=3 has cid=0 with tx_range=0! So cid=0 MUST NOT skip waiting for gsem=6!
    Even cleaner: keep `sender.open_finish()` / `close()` guarded by `if (tx_range > 0u)` while
    ALWAYS running the `if (cid == 0u)` wait-6 + multicast wake block!
  - ROLE 0 (NCRISC, is_edm=1): already has `if (nt_cnt == 0u) return;` (line 75).
"""
from __future__ import annotations

from typing import Optional
import torch
import ttnn


def make_line4_plan(r: int, tx_half: int):
    """Return 4-EDM plan [(tx_t0, tx_nt, tx_range, dst_r, link_idx), ...] for rank `r` in 1x4 Linear mesh."""
    fwd_rng = 3 - r
    bwd_rng = r
    return [
        (0, tx_half if fwd_rng > 0 else 0, fwd_rng, min(3, r + 1), 0),
        (tx_half, tx_half if fwd_rng > 0 else 0, fwd_rng, min(3, r + 1), 1),
        (0, tx_half if bwd_rng > 0 else 0, bwd_rng, max(0, r - 1), 0),
        (tx_half, tx_half if bwd_rng > 0 else 0, bwd_rng, max(0, r - 1), 1),
    ]


class RingAR4LineFastStage:
    """Drop-in replacement candidate for `RingAR4Fast` on `1x4` `FABRIC_1D` `Linear` meshes (`0.20.0`)."""

    def __init__(self, mesh, dm_src: str, cmp_src: str, red_rows: int = 4):
        self.mesh = mesh
        self.nd = 4
        self.dm_src = dm_src
        self.cmp_src = cmp_src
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
                ttnn.CBDescriptor(total_size=16, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 16)]),
                ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=self.red_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(16, bf16, 2048)]),
            ]
            self._cbs_cache[key] = cbs
        return cbs

    def _get_recv_pair(self, M: int, W: int, dtype):
        key = (M, W, str(dtype))
        pair = self._recv_slots.get(key)
        if pair is None:
            z = torch.zeros(1, 4, M, W, dtype=torch.bfloat16)
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            pair = [
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep),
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
        per, rem = divmod(nt, self.n_red)
        mesh_pd = ttnn.MeshProgramDescriptor()

        for r in range(4):
            common = [in_dts[r].buffer_address(), recv_dts[r].buffer_address(), out_dts[r].buffer_address(), gsem_addr, r]
            rr0, rr1, rrc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            plan = make_line4_plan(r, tx_half)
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
                kernel_source=self.dm_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[0, chunk_b, k_pkt, nt, 0] + acc,
                runtime_args=rr0, common_runtime_args=common, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=self.dm_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.all_crs, compile_time_args=[1, chunk_b, k_pkt, nt, 0] + acc,
                runtime_args=rr1, common_runtime_args=common, defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            kc = ttnn.KernelDescriptor(
                kernel_source=self.cmp_src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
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
                _, _, tx_r, dr, li = plan[i]
                if tx_r > 0:
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dr], li, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, recv, out], mesh_pd)
        return out


if __name__ == "__main__":
    # CPU self-check: verify every rank receives exact 6 peer notifications (2 from each of the 3 other ranks)!
    for r in range(4):
        got = [0, 0, 0, 0]
        for s in range(4):
            for _, _, tx_r, dr, _ in make_line4_plan(s, 104):
                if tx_r == 0:
                    continue
                step = 1 if dr > s else -1
                for h in range(1, tx_r + 1):
                    got[s + h * step] += 1
        assert got[r] == 6, f"rank {r} got {got[r]} != 6"
    print("LINE4_PLAN_SELF_CHECK_OK (6 peer incs/rank, zero D0<->D3 wrap!)")
