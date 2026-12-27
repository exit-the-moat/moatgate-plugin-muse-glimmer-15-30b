# SPDX-License-Identifier: Apache-2.0
"""Ethernet TopKMerge2 + On-Card Greedy Accept & Next-Verify ID Packer for Muse-Glimmer-1.5-30B.

Eliminates ALL host round-trips between verify -> accept -> draft -> select -> next_verify:
  - `merge_top1_and_accept`: exchanges (val0, id0) [M, 1] over EDM link 0 (B*128 B <= 2 KB, 1 pkt!),
    merges global top-1 (rank 0 wins ties, bit-exact vs torch.argmax), computes keep/new_pos/new_ls/
    new_anc on-card, writes d_keep/d_ls/d_anc/next_pos_out + compact accepted_out [B, 32] (for ONE
    single tiny D2H readback). Works for ND=1 (zero fabric) and ND=2 (Cards 0+3, FABRIC_1D Linear).
  - `merge_top16`: exchanges B*15 draft rows of (vals16, ids16) (B*1920 B <= 30.72 KB, <= 8 pkts!),
    merges exact sorted global top-16 per row (rank 0 wins ties, bit-exact vs torch.topk) directly
    into sel_cv [B*15, 16] f32 + sel_ci [B*15, 16] u32 on BOTH cards! Works for ND=1 (OP=2 copy) too.
  - `pack_next_verify_ids`: packs tok_ids_d[b, 0] = anc_d[b], tok_ids_d[b, 1..15] = draft_out[b, 0..14]
    and optionally copies next_pos_d -> v_pos right after draft_body(append_taps=True)!

Safety & trace guarantees:
  - `recv_buf` uses `ttnn.empty` (ZERO `from_torch(torch.zeros(...))` H2D-vs-fabric race!).
  - Two-phase `gsem_data` + `gsem_ack` handshake per fabric call => 100% race-free even when a
    SINGLE op is traced back-to-back with ZERO host ping-pong!
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import torch
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ccl")
_MERGE2_SRC = os.path.join(_KDIR, "topk_merge2_dm.cpp")
_ACCEPT_SRC = os.path.join(_KDIR, "muse_oncard_accept_dm.cpp")

DEFAULT_N_DRAFT = 15
DEFAULT_DF_WINDOW = 2048
DEFAULT_OUT_W = 32  # 128 B/row (64B/128B aligned!): [keep, pred0..15, new_pos, new_anc, 0..]
_RECV_PAGES = 8
_RECV_PAGE_U32 = 1024  # 8 * 4096 B = 32 KB (fits max B=16 top-16 payload 30,720 B!)


def _cb_u32(crs, idx: int, n_pages: int, page_bytes: int):
    return ttnn.CBDescriptor(
        total_size=n_pages * page_bytes,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.uint32, page_bytes)],
    )


class MuseTopKMerge:
    """On-card Top-K merge, greedy accept, and next-verify token packing for ND=1 and ND=2."""

    def __init__(self, device, nd: int = 1, link_idx: int = 0):
        if nd not in (1, 2):
            raise ValueError(f"MuseTopKMerge supports nd=1 or nd=2, got {nd}")
        self.dev = device
        self.nd = int(nd)
        self.link_idx = int(link_idx)
        self.core = ttnn.CoreCoord(0, 0)
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])

        self._cbs_accept_nd1 = [_cb_u32(self.crs, 0, 1, 12288)]
        self._cbs_merge0 = [
            _cb_u32(self.crs, 0, 4, 128),    # cb_hdr  (512 B)
            _cb_u32(self.crs, 1, 1, 2048),   # cb_loc  (<= 2048 B)
            _cb_u32(self.crs, 2, 1, 2048),   # cb_peer (<= 2048 B)
            _cb_u32(self.crs, 3, 1, 12288),  # cb_work (12288 B)
        ]
        self._cbs_merge1 = [
            _cb_u32(self.crs, 0, 4, 128),    # cb_hdr  (512 B)
            _cb_u32(self.crs, 1, 1, 32768),  # cb_loc  (<= 30720 B)
            _cb_u32(self.crs, 2, 1, 32768),  # cb_peer (<= 30720 B)
            _cb_u32(self.crs, 3, 1, 12288),  # cb_work (12288 B)
        ]

        if self.nd == 2:
            self.fids = [device.get_fabric_node_id(ttnn.MeshCoordinate(0, r)) for r in range(2)]
            self._fab_defines = list(ttnn.get_fabric_kernel_defines("Linear"))
            grid = device.compute_with_storage_grid_size()
            self._grid_crs = ttnn.num_cores_to_corerangeset(grid.x * grid.y, grid, row_wise=True)
            self._core_noc = device.worker_core_from_logical_core(self.core)
            # Dedicated persistent global semaphores per op (two-phase data+ack => trace-safe!)
            self._gsem_m0_data = ttnn.create_global_semaphore(device, self._grid_crs, 0)
            self._gsem_m0_ack = ttnn.create_global_semaphore(device, self._grid_crs, 0)
            self._gsem_m1_data = ttnn.create_global_semaphore(device, self._grid_crs, 0)
            self._gsem_m1_ack = ttnn.create_global_semaphore(device, self._grid_crs, 0)
            self._gsem_m0_data_addr = ttnn.get_global_semaphore_address(self._gsem_m0_data)
            self._gsem_m0_ack_addr = ttnn.get_global_semaphore_address(self._gsem_m0_ack)
            self._gsem_m1_data_addr = ttnn.get_global_semaphore_address(self._gsem_m1_data)
            self._gsem_m1_ack_addr = ttnn.get_global_semaphore_address(self._gsem_m1_ack)
            # Persistent ttnn.empty DRAM recv buffers (ZERO H2D-vs-fabric race!)
            self._recv_m0 = ttnn.empty(
                (_RECV_PAGES, _RECV_PAGE_U32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._recv_m1 = ttnn.empty(
                (_RECV_PAGES, _RECV_PAGE_U32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            self.fids = []
            self._fab_defines = []
            self._recv_m0 = None
            self._recv_m1 = None

    def alloc_accepted_out(self, B: int, out_w: int = DEFAULT_OUT_W):
        """Allocate persistent compact `accepted_out [B, out_w]` uint32 RM buffer."""
        return ttnn.empty(
            (B, out_w), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def alloc_tok_ids(self, B: int, n_draft: int = DEFAULT_N_DRAFT):
        """Allocate persistent `tok_ids_d [1, 1, 1, B*(n_draft+1)]` uint32 RM buffer."""
        return ttnn.empty(
            (1, 1, 1, B * (n_draft + 1)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _run_local_op(self, tensors: list, src: str, cta: list, rta: list, defines: list, cbs: list):
        c = self.core
        if self.nd == 1:
            rr = ttnn.RuntimeArgs()
            rr[c.x][c.y] = rta
            k = ttnn.KernelDescriptor(
                kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=cta, runtime_args=rr,
                defines=defines, config=ttnn.WriterConfigDescriptor(),
            )
            ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
        else:
            dts = [ttnn.get_device_tensors(t) for t in tensors]
            mesh_pd = ttnn.MeshProgramDescriptor()
            for r in range(2):
                rta_r = [d[r].buffer_address() for d in dts]
                rr = ttnn.RuntimeArgs()
                rr[c.x][c.y] = rta_r
                k = ttnn.KernelDescriptor(
                    kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs, compile_time_args=cta, runtime_args=rr,
                    defines=defines, config=ttnn.WriterConfigDescriptor(),
                )
                mc = ttnn.MeshCoordinate(0, r)
                mesh_pd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(
                    kernels=[k], semaphores=[], cbs=cbs
                )
            ttnn.generic_op(tensors, mesh_pd)

    def merge_top1_and_accept(
        self,
        pred_vals,
        pred_ids,
        draft_toks_d,
        v_pos_in,
        d_keep,
        d_ls,
        d_anc,
        next_pos_out,
        accepted_out,
        B: int,
        v_loc: int = 0,
        n_draft: int = DEFAULT_N_DRAFT,
        df_window: int = DEFAULT_DF_WINDOW,
    ):
        """Merge global top-1 (ND=2) or use local top-1 (ND=1) and run greedy accept on-card.

        Note: `next_pos_out` may alias `v_pos_in` safely (old pos is read to L1 before write).
        When integrating with `df2_ring_scatter`, pass a separate `next_pos_d` and copy it into
        `v_pos` inside `pack_next_verify_ids(..., next_pos_in=next_pos_d, v_pos_out=v_pos)`!
        """
        assert 1 <= B <= 16, f"Expected 1 <= B <= 16, got {B}"
        out_w = int(accepted_out.shape[-1])
        assert out_w >= n_draft + 2, f"accepted_out width {out_w} < {n_draft + 2}"

        if self.nd == 1:
            tensors = [pred_ids, draft_toks_d, v_pos_in, d_keep, d_ls, d_anc, next_pos_out, accepted_out]
            acc = [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            cta = [B, n_draft, df_window, out_w] + acc
            rta = [t.buffer_address() for t in tensors]
            self._run_local_op(
                tensors, _ACCEPT_SRC, cta, rta, [("ACCEPT_OP", "0")], self._cbs_accept_nd1
            )
            return accepted_out

        assert v_loc > 0, "v_loc must be > 0 for ND=2 merge_top1_and_accept"
        tensors = [
            pred_vals, pred_ids, draft_toks_d, v_pos_in,
            d_keep, d_ls, d_anc, next_pos_out, accepted_out, self._recv_m0,
        ]
        acc = [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cta = [B, n_draft, df_window, out_w] + acc
        dts = [ttnn.get_device_tensors(t) for t in tensors]
        defines = list(self._fab_defines) + [("MERGE_MODE", "0")]
        c = self.core
        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(2):
            rr = ttnn.RuntimeArgs()
            rr[c.x][c.y] = [d[r].buffer_address() for d in dts] + [
                self._gsem_m0_data_addr,
                self._gsem_m0_ack_addr,
                r,
                int(v_loc),
                self._core_noc.x,
                self._core_noc.y,
            ]
            k = ttnn.KernelDescriptor(
                kernel_source=_MERGE2_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=cta, runtime_args=rr,
                defines=defines, config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=self._cbs_merge0)
            fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[1 - r], self.link_idx, prog, c)
            prog.kernels[0].runtime_args[c.x][c.y].extend(fa)
            mc = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc, mc)] = prog
        ttnn.generic_op(tensors, mesh_pd)
        return accepted_out

    def merge_top16(
        self,
        d_vals16,
        d_ids16,
        sel_cv,
        sel_ci,
        B: int,
        v_loc: int = 0,
        n_draft: int = DEFAULT_N_DRAFT,
    ):
        """Merge exact sorted global top-16 per draft row (b*16+1..15) into sel_cv/sel_ci on BOTH cards.

        On ND=1, runs zero-fabric OP=2 (`pack_top16_nd1`) directly into sel_cv/sel_ci.
        """
        assert 1 <= B <= 16, f"Expected 1 <= B <= 16, got {B}"
        if self.nd == 1:
            tensors = [d_vals16, d_ids16, sel_cv, sel_ci]
            acc = [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            cta = [B, n_draft] + acc
            rta = [t.buffer_address() for t in tensors]
            self._run_local_op(
                tensors, _ACCEPT_SRC, cta, rta, [("ACCEPT_OP", "2")], self._cbs_accept_nd1
            )
            return sel_cv, sel_ci

        assert v_loc > 0, "v_loc must be > 0 for ND=2 merge_top16"
        tensors = [d_vals16, d_ids16, sel_cv, sel_ci, self._recv_m1]
        acc = [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cta = [B, n_draft] + acc
        dts = [ttnn.get_device_tensors(t) for t in tensors]
        defines = list(self._fab_defines) + [("MERGE_MODE", "1")]
        c = self.core
        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(2):
            rr = ttnn.RuntimeArgs()
            rr[c.x][c.y] = [d[r].buffer_address() for d in dts] + [
                self._gsem_m1_data_addr,
                self._gsem_m1_ack_addr,
                r,
                int(v_loc),
                self._core_noc.x,
                self._core_noc.y,
            ]
            k = ttnn.KernelDescriptor(
                kernel_source=_MERGE2_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=cta, runtime_args=rr,
                defines=defines, config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=self._cbs_merge1)
            fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[1 - r], self.link_idx, prog, c)
            prog.kernels[0].runtime_args[c.x][c.y].extend(fa)
            mc = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc, mc)] = prog
        ttnn.generic_op(tensors, mesh_pd)
        return sel_cv, sel_ci

    def pack_next_verify_ids(
        self,
        d_anc,
        draft_toks_d,
        tok_ids_out,
        B: int,
        n_draft: int = DEFAULT_N_DRAFT,
        next_pos_in=None,
        v_pos_out=None,
    ):
        """Pack `[anc[b], draft_toks[b, 0..14]]` into `tok_ids_out [1,1,1,B*16]` u32 on-card.

        If both `next_pos_in` and `v_pos_out` are given, also updates `v_pos_out = next_pos_in`
        so `df2_ring_scatter` sees the old `v_pos` and the next verify step sees the new `v_pos`!
        """
        assert 1 <= B <= 16, f"Expected 1 <= B <= 16, got {B}"
        copy_pos = (next_pos_in is not None) and (v_pos_out is not None)
        assert (next_pos_in is None) == (v_pos_out is None), "Pass both next_pos_in and v_pos_out or neither"
        tensors = [d_anc, draft_toks_d, tok_ids_out]
        if copy_pos:
            tensors.extend([next_pos_in, v_pos_out])
        acc = [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cta = [B, n_draft, 1 if copy_pos else 0] + acc
        rta = [t.buffer_address() for t in tensors] if self.nd == 1 else []
        self._run_local_op(
            tensors, _ACCEPT_SRC, cta, rta, [("ACCEPT_OP", "1")], self._cbs_accept_nd1
        )
        return tok_ids_out


def unpack_accepted_out(acc_host: torch.Tensor, B: int) -> List[Tuple[int, List[int], int, int]]:
    """Decode `accepted_out [B, >=19]` uint32 host tensor -> list of `(keep, accepted_toks, new_pos, new_anc)`."""
    t = acc_host.to(torch.int64).reshape(B, -1)
    out = []
    for b in range(B):
        keep = int(t[b, 0].item())
        toks = [int(x) for x in t[b, 1 : 1 + keep].tolist()]
        new_pos = int(t[b, 17].item()) if t.shape[1] > 17 else 0
        new_anc = int(t[b, 18].item()) if t.shape[1] > 18 else toks[-1]
        out.append((keep, toks, new_pos, new_anc))
    return out
