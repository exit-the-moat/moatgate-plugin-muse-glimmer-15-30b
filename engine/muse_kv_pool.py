# SPDX-License-Identifier: Apache-2.0
"""Maximum-VRAM Hybrid KV Pool Provisioning & Management for Muse-Glimmer-1.5-30B on Blackhole.

Pool layout:
  - 13 Global NoPE layers (indices 3, 7, ..., 51):
      k_global[gi], v_global[gi]: [num_blocks, NKV_loc, block_size, HD] TILE DRAM
      Default block_size = 64 -> 1 prefix-tree page (1024 tokens) = 16 contiguous blocks.
  - 39 Sliding-Window RoPE layers (window = 2048, all other indices):
      k_swa[si], v_swa[si]: [max_streams * swa_blocks_per_stream, NKV_loc, block_size, HD] TILE DRAM
      Default swa_cap = 2176 (34 blocks of 64 = 2048 + 128 headroom) or 2304 (36 blocks of 64).
      Static `swa_page_table` [max_streams, swa_blocks_per_stream] maps stream `s` to its
      dedicated contiguous ring blocks -> native `paged_fill_cache` / `paged_update_cache` with
      `cache_position_modulo = swa_cap`, zero-copy rollback (`pos += keep`), and instant
      per-stream host<->device snapshot/restore for `MuseCheckpoint`.

Supported `kv_dtype` modes:
  - "bf16"             : Global=bfloat16, SWA=bfloat16
  - "bf8"              : Global=bfloat8_b, SWA=bfloat8_b
  - "hybrid"           : Global=bfloat8_b, SWA=bfloat16
  - "hybrid_bf16_glob" : Global=bfloat16, SWA=bfloat8_b
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import muse_cfg as cfg
from muse_prefix_tree import KV_PAGE_TOKENS, PagedPrefixTree

# Blackhole p150a nominal allocatable DRAM per card (32 GiB GDDR6 minus FW/runtime ~0.5 GiB).
P150A_DEFAULT_DRAM_BYTES = int(31.5 * (1024 ** 3))
DEFAULT_BLOCK_SIZE = 64
DEFAULT_SWA_CAP = 2304  # 36 * 64 = 2048 + 256 headroom
DEFAULT_HEADROOM_GB = 3.5

# Exact per-element storage bytes for TILE layout (32x32 tiles):
#   bfloat16  = 2048 B / 1024 elems = 2.0 B/elem
#   bfloat8_b = 1088 B / 1024 elems = 1.0625 B/elem (1024 mantissas + 64 shared exponents)
DTYPE_BYTES_PER_ELEM = {
    "bf16": 2048.0 / 1024.0,
    "bf8": 1088.0 / 1024.0,
    "bf4": 576.0 / 1024.0,
}

KV_DTYPE_MODES: Dict[str, Tuple[str, str]] = {
    "bf16": ("bf16", "bf16"),
    "bf8": ("bf8", "bf8"),
    "bf4": ("bf4", "bf8"),
    "bf4_swa8": ("bf4", "bf8"),
    "bf4_swa16": ("bf4", "bf16"),
    "hybrid": ("bf8", "bf16"),
    "hybrid_bf16_glob": ("bf16", "bf8"),
}

GLOBAL_LAYER_TO_IDX: Dict[int, int] = {l: i for i, l in enumerate(cfg.GLOBAL_LAYERS)}
SWA_LAYER_TO_IDX: Dict[int, int] = {l: i for i, l in enumerate(cfg.SWA_LAYERS)}


def resolve_kv_dtypes(kv_dtype: str) -> Tuple[str, str]:
    key = kv_dtype.lower()
    if key == "bfloat16":
        key = "bf16"
    elif key == "bfloat8_b":
        key = "bf8"
    elif key == "bfloat4_b":
        key = "bf4"
    if key not in KV_DTYPE_MODES:
        raise ValueError(f"Unknown kv_dtype={kv_dtype!r}; choose from {sorted(KV_DTYPE_MODES)}")
    return KV_DTYPE_MODES[key]


def _bsfp4_proj_bytes(k: int, n: int, bt: int = cfg.BSFP4_BT) -> int:
    """Exact byte size of a single BsDenseW packed matrix on 1 card (codes + scales)."""
    assert k % 32 == 0 and n % 32 == 0, f"Unaligned shape ({k}, {n})"
    kt = k // 32
    nt = n // 32
    assert kt % bt == 0, f"KT={kt} not divisible by BT={bt}"
    nb = kt // bt
    codes_bytes = nt * nb * bt * 512
    _, _, spg = cfg.s_layout(kt, swap=cfg.BSFP4_SWAP)
    scales_bytes = nt * spg
    return codes_bytes + scales_bytes


def target_weights_bytes_per_card(tp: int, include_lm_head: bool = True, include_norms: bool = True) -> int:
    """Exact per-card DRAM bytes for NVFP4 target model weights (bsfp4 BT=4 SWAP=1)."""
    shapes = cfg.target_projection_shapes(tp)
    per_layer = (
        _bsfp4_proj_bytes(*shapes["qkvg"])
        + _bsfp4_proj_bytes(*shapes["o"])
        + _bsfp4_proj_bytes(*shapes["gu"])
        + _bsfp4_proj_bytes(*shapes["dn"])
    )
    total = cfg.NL * per_layer
    if include_lm_head:
        total += _bsfp4_proj_bytes(*shapes["lm_head"])
    if include_norms:
        # 4 norms/layer * H * 2B (bf16) + final norm H * 2B
        total += (cfg.NL * 4 + 1) * cfg.H * 2
    return total


def drafter_weights_bytes_per_card(tp: int) -> int:
    """Exact per-card DRAM bytes for BF8 DFlash2 drafter weights (all linears bfloat8_b, norms/conv/selector bf16)."""
    c = cfg.get_tp_config(tp)
    bf8_b = DTYPE_BYTES_PER_ELEM["bf8"]
    # fc: [DF_FC_IN, DF_H] sharded or replicated (sharded by output or input -> 1/tp per card)
    fc_elems = (cfg.DF_FC_IN * cfg.DF_H) // tp
    qkv_elems = cfg.DF_H * (c.df_q_loc + 2 * c.df_kv_loc)
    o_elems = c.df_q_loc * cfg.DF_H
    gu_elems = 2 * cfg.DF_H * c.df_ff_loc
    dn_elems = c.df_ff_loc * cfg.DF_H
    lin_elems = fc_elems + cfg.DF_NL * (qkv_elems + o_elems + gu_elems + dn_elems)
    lin_bytes = int(round(lin_elems * bf8_b))
    # Norms, conv kernels (DF_GROUPS * DF_CONV_K * DF_CONV_GS), selector codebooks (tiny, ~100 MiB total)
    misc_bytes = int(
        (cfg.DF_NL * 4 + 2) * cfg.DF_H * 2
        + cfg.DF_NL * cfg.DF_H * cfg.DF_CONV_K * 2
        + (cfg.DF_H * cfg.DF_SEL_RANK + 2 * cfg.V_PAD * cfg.DF_SEL_RANK) * 2
    )
    return lin_bytes + misc_bytes


@dataclass(frozen=True)
class VRAMBudget:
    tp: int
    kv_dtype: str
    global_dtype: str
    swa_dtype: str
    max_streams: int
    block_size: int
    swa_cap: int
    card_dram_bytes: int
    target_bytes: int
    drafter_bytes: int
    headroom_bytes: int
    swa_pool_bytes: int
    avail_global_bytes: int
    bytes_per_global_tok: float
    bytes_per_tree_page: int
    num_tree_pages: int
    num_global_blocks: int
    total_global_tokens: int
    global_pool_bytes: int
    swa_ckpt_host_bytes_bf16: int
    swa_ckpt_host_bytes_bf8: int

    def summary(self) -> str:
        gib = 1024 ** 3
        mib = 1024 ** 2
        return (
            f"TP{self.tp} ({self.kv_dtype}: G={self.global_dtype}/SWA={self.swa_dtype}, "
            f"streams={self.max_streams}, swa_cap={self.swa_cap}): "
            f"card={self.card_dram_bytes/gib:.2f}GiB | "
            f"target={self.target_bytes/gib:.2f}GiB + df2={self.drafter_bytes/gib:.2f}GiB + "
            f"headroom={self.headroom_bytes/gib:.2f}GiB + swa={self.swa_pool_bytes/mib:.0f}MiB | "
            f"global_KV={self.global_pool_bytes/gib:.2f}GiB -> "
            f"{self.num_tree_pages} pages ({self.num_global_blocks} blks, "
            f"{self.total_global_tokens:,} tok = {self.total_global_tokens/1024:.0f}k tok)"
        )


def compute_vram_budget(
    tp: int,
    kv_dtype: str = "bf16",
    max_streams: int = 8,
    block_size: int = DEFAULT_BLOCK_SIZE,
    swa_cap: int = DEFAULT_SWA_CAP,
    card_dram_bytes: int = P150A_DEFAULT_DRAM_BYTES,
    headroom_gb: float = DEFAULT_HEADROOM_GB,
    include_drafter: bool = True,
    max_tokens_cap: Optional[int] = None,
) -> VRAMBudget:
    """Compute exact per-card VRAM budget and maximum Global NoPE KV page count."""
    if KV_PAGE_TOKENS % block_size != 0:
        raise ValueError(f"KV_PAGE_TOKENS ({KV_PAGE_TOKENS}) must be divisible by block_size ({block_size})")
    if swa_cap < cfg.SWA_WINDOW + 16 or (swa_cap % block_size) != 0:
        raise ValueError(f"swa_cap ({swa_cap}) must be >= {cfg.SWA_WINDOW + 16} and divisible by block_size ({block_size})")

    g_dt, s_dt = resolve_kv_dtypes(kv_dtype)
    c = cfg.get_tp_config(tp)
    n_global = len(cfg.GLOBAL_LAYERS)  # 13
    n_swa = len(cfg.SWA_LAYERS)        # 39

    target_b = target_weights_bytes_per_card(tp)
    df2_b = drafter_weights_bytes_per_card(tp) if include_drafter else 0
    headroom_b = int(round(headroom_gb * (1024 ** 3)))

    s_bpe = DTYPE_BYTES_PER_ELEM[s_dt]
    g_bpe = DTYPE_BYTES_PER_ELEM[g_dt]

    # SWA fixed ring buffer per active stream (K + V across 39 layers)
    swa_pool_b = int(round(n_swa * 2 * max_streams * c.nkv_loc * swa_cap * cfg.HD * s_bpe))

    avail_g_b = card_dram_bytes - target_b - df2_b - headroom_b - swa_pool_b
    if avail_g_b <= 0:
        raise MemoryError(
            f"No VRAM left for Global KV on TP{tp}: card={card_dram_bytes}, target={target_b}, "
            f"df2={df2_b}, headroom={headroom_b}, swa={swa_pool_b}"
        )

    # Exact bytes per token across all 13 Global NoPE layers (K + V)
    bytes_per_tok = n_global * 2 * c.nkv_loc * cfg.HD * g_bpe
    bytes_per_page = int(round(bytes_per_tok * KV_PAGE_TOKENS))
    num_pages = int(avail_g_b // bytes_per_page)
    if max_tokens_cap is not None:
        num_pages = min(num_pages, max(1, int(max_tokens_cap) // KV_PAGE_TOKENS))
    blocks_per_page = KV_PAGE_TOKENS // block_size
    num_blocks = num_pages * blocks_per_page
    total_toks = num_pages * KV_PAGE_TOKENS
    global_pool_b = num_pages * bytes_per_page

    # Host-RAM checkpoint size for full model (NKV=2, 39 SWA layers, K+V, 2048 tokens)
    swa_ckpt_bf16 = int(round(n_swa * 2 * cfg.NKV * cfg.SWA_WINDOW * cfg.HD * DTYPE_BYTES_PER_ELEM["bf16"]))
    swa_ckpt_bf8 = int(round(n_swa * 2 * cfg.NKV * cfg.SWA_WINDOW * cfg.HD * DTYPE_BYTES_PER_ELEM["bf8"]))

    return VRAMBudget(
        tp=tp,
        kv_dtype=kv_dtype,
        global_dtype=g_dt,
        swa_dtype=s_dt,
        max_streams=max_streams,
        block_size=block_size,
        swa_cap=swa_cap,
        card_dram_bytes=card_dram_bytes,
        target_bytes=target_b,
        drafter_bytes=df2_b,
        headroom_bytes=headroom_b,
        swa_pool_bytes=swa_pool_b,
        avail_global_bytes=avail_g_b,
        bytes_per_global_tok=bytes_per_tok,
        bytes_per_tree_page=bytes_per_page,
        num_tree_pages=num_pages,
        num_global_blocks=num_blocks,
        total_global_tokens=total_toks,
        global_pool_bytes=global_pool_b,
        swa_ckpt_host_bytes_bf16=swa_ckpt_bf16,
        swa_ckpt_host_bytes_bf8=swa_ckpt_bf8,
    )


def print_capacity_table(
    card_dram_bytes: int = P150A_DEFAULT_DRAM_BYTES,
    max_streams: int = 8,
    headroom_gb: float = DEFAULT_HEADROOM_GB,
    swa_cap: int = DEFAULT_SWA_CAP,
) -> List[VRAMBudget]:
    """Print exact VRAM budget and maximum Global NoPE KV capacity table for TP=1,2,4 × BF16/BF8/hybrid."""
    budgets: List[VRAMBudget] = []
    print(f"=== Muse-Glimmer-1.5-30B MAX-VRAM KV Provisioning Table (card={card_dram_bytes/(1024**3):.2f} GiB, headroom={headroom_gb:.1f} GiB, streams={max_streams}, swa_cap={swa_cap}) ===")
    for tp in (1, 2, 4):
        for dt in ("bf16", "hybrid", "bf8"):
            b = compute_vram_budget(
                tp=tp, kv_dtype=dt, max_streams=max_streams,
                card_dram_bytes=card_dram_bytes, headroom_gb=headroom_gb,
                swa_cap=swa_cap,
            )
            budgets.append(b)
            print("  " + b.summary())
    b0 = budgets[0]
    print(f"  Host SWA-2048 ckpt (39L, NKV=2, K+V): BF16={b0.swa_ckpt_host_bytes_bf16/(1024**2):.1f} MiB, BF8={b0.swa_ckpt_host_bytes_bf8/(1024**2):.1f} MiB")
    print(f"  Bytes/tok Global (13L, K+V): TP1 BF16={13*2*2*128*2:,} B | TP1 BF8={int(13*2*2*128*1.0625):,} B | TP2/4 BF16={13*2*1*128*2:,} B | TP2/4 BF8={int(13*2*1*128*1.0625):,} B")
    return budgets


def _to_ttnn_dtype(dt_str: str):
    import ttnn
    if dt_str == "bf16":
        return ttnn.bfloat16
    if dt_str == "bf4":
        return ttnn.bfloat4_b
    return ttnn.bfloat8_b


def _to_torch_dtype(dt_str: str):
    return torch.bfloat16 if dt_str == "bf16" else torch.float16


def query_device_dram_bytes(device) -> int:
    """Best-effort query of usable DRAM bytes per card on Blackhole; falls back to 31.5 GiB."""
    try:
        if hasattr(device, "num_dram_channels") and hasattr(device, "dram_size_per_channel"):
            return int(device.num_dram_channels()) * int(device.dram_size_per_channel())
        if hasattr(device, "get_devices"):
            d0 = device.get_devices()[0]
            if hasattr(d0, "num_dram_channels") and hasattr(d0, "dram_size_per_channel"):
                return int(d0.num_dram_channels()) * int(d0.dram_size_per_channel())
    except Exception:
        pass
    return P150A_DEFAULT_DRAM_BYTES


def _alloc_kv_tensor(device, num_blocks: int, nkv_loc: int, block_size: int, hd: int, tt_dtype, replicate: bool = True):
    import ttnn
    is_mesh = hasattr(device, "get_num_devices") and device.get_num_devices() > 1
    z = torch.zeros((num_blocks, nkv_loc, block_size, hd), dtype=torch.bfloat16)
    mm = ttnn.ReplicateTensorToMesh(device) if (is_mesh and replicate) else None
    return ttnn.from_torch(
        z,
        dtype=tt_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mm,
    )


def _alloc_swa_page_table_tensor(device, max_streams: int, swa_blocks_per_stream: int):
    import ttnn
    pt = torch.arange(max_streams * swa_blocks_per_stream, dtype=torch.int32).reshape(max_streams, swa_blocks_per_stream)
    is_mesh = hasattr(device, "get_num_devices") and device.get_num_devices() > 1
    mm = ttnn.ReplicateTensorToMesh(device) if is_mesh else None
    return ttnn.from_torch(
        pt,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mm,
    )


class MuseKVPool:
    """Device KV pool for Muse-Glimmer-1.5-30B:
      - 13 Global NoPE paged pools + PagedPrefixTree
      - 39 SWA-2048 ring pools (stored as paged blocks with static per-stream page table)
    """

    def __init__(
        self,
        device,
        tp: int = 1,
        kv_dtype: str = "bf16",
        max_streams: int = 8,
        block_size: int = DEFAULT_BLOCK_SIZE,
        swa_cap: int = DEFAULT_SWA_CAP,
        num_tree_pages: Optional[int] = None,
        headroom_gb: float = DEFAULT_HEADROOM_GB,
        include_drafter: bool = True,
        max_swa_ckpts: int = 64,
        alloc_all_layers: bool = True,
        card_dram_bytes: Optional[int] = None,
    ):
        self.device = device
        self.tp = int(tp)
        self.tpc = cfg.get_tp_config(self.tp)
        self.kv_dtype = kv_dtype
        self.global_dtype_str, self.swa_dtype_str = resolve_kv_dtypes(kv_dtype)
        self.global_tt_dtype = _to_ttnn_dtype(self.global_dtype_str)
        self.swa_tt_dtype = _to_ttnn_dtype(self.swa_dtype_str)
        self.max_streams = int(max_streams)
        self.block_size = int(block_size)
        self.swa_cap = int(swa_cap)
        self.blocks_per_tree_page = KV_PAGE_TOKENS // self.block_size
        self.swa_blocks_per_stream = self.swa_cap // self.block_size

        dram_b = card_dram_bytes if card_dram_bytes is not None else query_device_dram_bytes(device)
        self.budget = compute_vram_budget(
            tp=self.tp,
            kv_dtype=kv_dtype,
            max_streams=self.max_streams,
            block_size=self.block_size,
            swa_cap=self.swa_cap,
            card_dram_bytes=dram_b,
            headroom_gb=headroom_gb,
            include_drafter=include_drafter,
        )
        self.num_tree_pages = int(num_tree_pages) if num_tree_pages is not None else self.budget.num_tree_pages
        self.num_global_blocks = self.num_tree_pages * self.blocks_per_tree_page

        self.tree = PagedPrefixTree(num_phys_pages=self.num_tree_pages, max_swa_ckpts=max_swa_ckpts)
        self.swa_pos: List[int] = [0] * self.max_streams

        self.global_k: Dict[int, object] = {}
        self.global_v: Dict[int, object] = {}
        self.swa_k: Dict[int, object] = {}
        self.swa_v: Dict[int, object] = {}
        self.swa_page_table = _alloc_swa_page_table_tensor(device, self.max_streams, self.swa_blocks_per_stream)

        if alloc_all_layers:
            for l in cfg.GLOBAL_LAYERS:
                self.ensure_global_layer(l)
            for l in cfg.SWA_LAYERS:
                self.ensure_swa_layer(l)

    def ensure_global_layer(self, layer_idx: int):
        if layer_idx not in self.global_k:
            self.global_k[layer_idx] = _alloc_kv_tensor(
                self.device, self.num_global_blocks, self.tpc.nkv_loc, self.block_size, cfg.HD, self.global_tt_dtype
            )
            self.global_v[layer_idx] = _alloc_kv_tensor(
                self.device, self.num_global_blocks, self.tpc.nkv_loc, self.block_size, cfg.HD, self.global_tt_dtype
            )
        return self.global_k[layer_idx], self.global_v[layer_idx]

    def ensure_swa_layer(self, layer_idx: int):
        if layer_idx not in self.swa_k:
            total_swa_blks = self.max_streams * self.swa_blocks_per_stream
            self.swa_k[layer_idx] = _alloc_kv_tensor(
                self.device, total_swa_blks, self.tpc.nkv_loc, self.block_size, cfg.HD, self.swa_tt_dtype
            )
            self.swa_v[layer_idx] = _alloc_kv_tensor(
                self.device, total_swa_blks, self.tpc.nkv_loc, self.block_size, cfg.HD, self.swa_tt_dtype
            )
        return self.swa_k[layer_idx], self.swa_v[layer_idx]

    def get_kv(self, layer_idx: int):
        if cfg.is_global_layer(layer_idx):
            return self.ensure_global_layer(layer_idx)
        return self.ensure_swa_layer(layer_idx)

    def build_global_page_table(
        self,
        logical_pages_per_stream: Sequence[Sequence[int]],
        max_blocks_per_seq: int,
        on_device: bool = True,
    ):
        """Build int32 RM page table [B, max_blocks_per_seq] expanding 1024-tok pages -> 16x 64-tok blocks."""
        B = len(logical_pages_per_stream)
        pt = torch.zeros((B, max_blocks_per_seq), dtype=torch.int32)
        for b, pages in enumerate(logical_pages_per_stream):
            blk_idx = 0
            for pg in pages:
                base = int(pg) * self.blocks_per_tree_page
                for off in range(self.blocks_per_tree_page):
                    if blk_idx >= max_blocks_per_seq:
                        break
                    pt[b, blk_idx] = base + off
                    blk_idx += 1
        if not on_device:
            return pt
        import ttnn
        is_mesh = hasattr(self.device, "get_num_devices") and self.device.get_num_devices() > 1
        mm = ttnn.ReplicateTensorToMesh(self.device) if is_mesh else None
        return ttnn.from_torch(
            pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm,
        )

    def snapshot_swa_stream(
        self, stream: int, pos: int, out_dtype: str = "bf16"
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Copy all allocated SWA layers' trailing min(pos, 2048) tokens for `stream` to chronological host tensors.

        Returns (swa_k_list, swa_v_list), each tensor shape [NKV_loc, valid_len, HD].
        """
        import ttnn
        valid_len = min(int(pos), cfg.SWA_WINDOW)
        start_abs = int(pos) - valid_len
        b0 = stream * self.swa_blocks_per_stream
        b1 = b0 + self.swa_blocks_per_stream
        dt = torch.bfloat16 if out_dtype == "bf16" else torch.float16
        # Ring indices in chronological order
        idx = torch.tensor([(start_abs + i) % self.swa_cap for i in range(valid_len)], dtype=torch.long)

        out_k: List[torch.Tensor] = []
        out_v: List[torch.Tensor] = []
        for l in cfg.SWA_LAYERS:
            if l not in self.swa_k:
                continue
            kt = ttnn.to_torch(self.swa_k[l])  # [S*B_swa, NKV_loc, block_size, HD]
            vt = ttnn.to_torch(self.swa_v[l])
            # Reassemble [NKV_loc, swa_cap, HD] for this stream
            kl = kt[b0:b1].permute(1, 0, 2, 3).reshape(self.tpc.nkv_loc, self.swa_cap, cfg.HD)
            vl = vt[b0:b1].permute(1, 0, 2, 3).reshape(self.tpc.nkv_loc, self.swa_cap, cfg.HD)
            out_k.append(kl[:, idx, :].to(dt).contiguous())
            out_v.append(vl[:, idx, :].to(dt).contiguous())
        return out_k, out_v

    def restore_swa_stream(
        self,
        stream: int,
        swa_k_list: Sequence[torch.Tensor],
        swa_v_list: Sequence[torch.Tensor],
        pos: int,
    ) -> None:
        """Restore chronological [NKV_loc, valid_len, HD] host snapshots into `stream`'s ring buffer at `pos`."""
        import ttnn
        b0 = stream * self.swa_blocks_per_stream
        b1 = b0 + self.swa_blocks_per_stream
        idx = 0
        for l in cfg.SWA_LAYERS:
            if l not in self.swa_k or idx >= len(swa_k_list):
                continue
            k_lin = swa_k_list[idx]
            v_lin = swa_v_list[idx]
            valid_len = k_lin.shape[1]
            start_abs = int(pos) - valid_len
            ring_idx = torch.tensor([(start_abs + i) % self.swa_cap for i in range(valid_len)], dtype=torch.long)

            kt = ttnn.to_torch(self.swa_k[l]).clone()
            vt = ttnn.to_torch(self.swa_v[l]).clone()
            kl = kt[b0:b1].permute(1, 0, 2, 3).reshape(self.tpc.nkv_loc, self.swa_cap, cfg.HD)
            vl = vt[b0:b1].permute(1, 0, 2, 3).reshape(self.tpc.nkv_loc, self.swa_cap, cfg.HD)
            kl[:, ring_idx, :] = k_lin.to(kl.dtype)
            vl[:, ring_idx, :] = v_lin.to(vl.dtype)
            kt[b0:b1] = kl.reshape(self.tpc.nkv_loc, self.swa_blocks_per_stream, self.block_size, cfg.HD).permute(1, 0, 2, 3)
            vt[b0:b1] = vl.reshape(self.tpc.nkv_loc, self.swa_blocks_per_stream, self.block_size, cfg.HD).permute(1, 0, 2, 3)

            hk = ttnn.from_torch(kt, dtype=self.swa_tt_dtype, layout=ttnn.TILE_LAYOUT)
            hv = ttnn.from_torch(vt, dtype=self.swa_tt_dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(hk, self.swa_k[l])
            ttnn.copy_host_to_device_tensor(hv, self.swa_v[l])
            idx += 1
        self.swa_pos[stream] = int(pos)


if __name__ == "__main__":
    print_capacity_table()
