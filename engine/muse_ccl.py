"""Mesh setup, AllReduce, and Vocab Top-K gather helpers for Muse-Glimmer-1.5 on TP=1, 2, 4.

Supported topologies:
  - nd=1: single card, no fabric, all_reduce is a no-op
  - nd=2: 1x2 2-cable (4-link) or 1-cable (2-link) pair via mgd_1x2_*.textproto
  - nd=4: 1x4 closed ring via mgd_1x4_ring_ink.textproto (2 eth channels/hop)
"""

import os
import torch
import ttnn

_CCL_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ccl")
MGD_2C_1CABLE = os.path.join(_CCL_KDIR, "mgd_1x2_1cable.textproto")
MGD_2C = os.path.join(_CCL_KDIR, "mgd_1x2_2cable.textproto")
MGD_4C = os.path.join(_CCL_KDIR, "mgd_1x4_ring_ink.textproto")


def open_muse_mesh(nd: int, trace_mb: int = 192, num_cq: int = 1, mgd_path: str = None,
                     use_ring: bool = None):
    """Open a 1x{nd} Blackhole mesh device with fabric enabled for nd > 1."""
    if nd not in (1, 2, 4):
        raise ValueError(f"Unsupported nd={nd}; expected 1, 2, or 4")
    if nd == 1:
        dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=trace_mb << 20)
        return dev

    if mgd_path is None:
        mgd_path = os.environ.get("MUSE_MGD_PATH") or os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    if mgd_path is None:
        mgd_path = MGD_2C_1CABLE if nd == 2 else MGD_4C
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd_path
    if use_ring is None:
        use_ring = (nd == 4) and ("ring" in mgd_path.lower())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if use_ring else ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, nd),
        l1_small_size=32768,
        trace_region_size=trace_mb << 20,
        num_command_queues=num_cq,
    )
    return mesh


def close_muse_mesh(mesh, nd: int):
    """Close device/mesh and disable fabric if nd > 1."""
    if nd == 1:
        ttnn.close_device(mesh)
    else:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


class MuseCCL:
    """Thin TP=1/2/4 collective wrapper for Muse-Glimmer-1.5."""

    def __init__(self, mesh, nd: int, num_links: int = None, topology=None, fast_ar: bool = None):
        self.mesh = mesh
        self.nd = nd
        self._fast_ar = None
        if nd == 1:
            self.num_links = 0
            self.topology = None
        else:
            if num_links is not None:
                self.num_links = num_links
            elif nd == 2 and "2cable" in os.environ.get("TT_MESH_GRAPH_DESC_PATH", "").lower():
                self.num_links = 4
            else:
                self.num_links = 2
            self.topology = topology if topology is not None else (
                ttnn.Topology.Ring if nd == 4 else ttnn.Topology.Linear
            )
            if fast_ar is None:
                if nd == 2:
                    fast_ar = os.environ.get("MUSE_FAST_AR2", "1") == "1"
                else:
                    fast_ar = os.environ.get("MUSE_FAST_AR4", "0") == "1"
            if fast_ar:
                import muse_ccl_fast as mcf
                if nd == 2:
                    ar_nl = self.num_links if self.num_links in (2, 4) else 2
                    self._fast_ar = mcf.RingAR2Fast(mesh, num_links=ar_nl)
                else:
                    self._fast_ar = mcf.RingAR4Fast(mesh)

    def all_reduce(self, x, memory_config=None, num_links: int = None, topology=None):
        """AllReduce across TP ranks (identity no-op for nd=1).

        Automatically uses direct-EDM fused `RingAR2Fast` on nd=2 (4-link auto-default on
        `mgd_1x2_2cable`, 2-link on 1-cable) and opt-in `RingAR4Fast` on nd=4 for decode/verify
        BF16 TILE tensors with M <= 256 and W % 64 == 0.
        """
        if self.nd == 1:
            return x
        if (
            self._fast_ar is not None
            and x.dtype == ttnn.bfloat16
            and x.layout == ttnn.TILE_LAYOUT
            and int(x.shape[2]) <= 256
            and (int(x.shape[3]) % 64 == 0)
        ):
            m_val = int(x.shape[2])
            nt = ((m_val + 31) // 32) * (int(x.shape[3]) // 32)
            nl_ar = self._fast_ar.num_links if self.nd == 2 else 2
            k_req = 4 if m_val <= 16 else 2
            if (nt % nl_ar == 0) and ((nt // nl_ar) % k_req == 0):
                return self._fast_ar(x, memory_config=memory_config)
        nl = self.num_links if num_links is None else num_links
        topo = self.topology if topology is None else topology
        kw = dict(num_links=nl, topology=topo)
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.all_reduce(x, **kw)

    def prefill_all_reduce(self, x, memory_config=None, num_links: int = None, topology=None, use_bfp8: bool = False):
        """Prefill AllReduce helper (C=1024/2048).

        Note: On 2-link cables, `use_bfp8=True` wins 1.31x-1.35x ONLY when input is already `bfloat8_b`
        (BF16<->BFP8 typecast round-trip costs 110-224 us on 2 cards, yielding 0.94x net).
        """
        if self.nd == 1:
            return x
        nl = self.num_links if num_links is None else num_links
        topo = self.topology if topology is None else topology
        if use_bfp8:
            import muse_ccl_fast as mcf
            return mcf.bfp8_all_reduce(x, num_links=nl, topology=topo, memory_config=memory_config)
        kw = dict(num_links=nl, topology=topo)
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.all_reduce(x, **kw)

    def all_gather_vocab_topk(self, vals, ids, k: int = 16):
        """Combine per-rank BsLmhTopK outputs (`vals [1,1,M,k]` fp32, `ids [1,1,M,k]` uint32
        with global vocab IDs already shifted by `v_base`) across TP=2/4 ranks on host or device.

        Returns `(global_vals [M, k] float32, global_ids [M, k] int64)` on host for fast selector
        walk (or argmax for k=1 verify).
        """
        if self.nd == 1:
            v = ttnn.to_torch(vals).float().reshape(-1, k)
            i = ttnn.to_torch(ids).to(torch.int64).reshape(-1, k)
            return v, i

        v_shards = [ttnn.to_torch(t).float().reshape(-1, k) for t in ttnn.get_device_tensors(vals)]
        i_shards = [ttnn.to_torch(t).to(torch.int64).reshape(-1, k) for t in ttnn.get_device_tensors(ids)]
        v_cat = torch.cat(v_shards, dim=-1)  # [M, nd*k]
        i_cat = torch.cat(i_shards, dim=-1)  # [M, nd*k]
        if k == 1:
            sel = torch.argmax(v_cat, dim=-1, keepdim=True)
            return torch.gather(v_cat, -1, sel), torch.gather(i_cat, -1, sel)
        topv, sel = torch.topk(v_cat, k, dim=-1)
        topi = torch.gather(i_cat, -1, sel)
        return topv, topi
