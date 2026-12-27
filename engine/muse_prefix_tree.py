# SPDX-License-Identifier: Apache-2.0
"""1024-token Shared Paged KV + Hybrid SWA-2048 / DFlash2 Prefix Tree & Eviction Manager
for Muse-Glimmer-1.5-30B on Tenstorrent Blackhole.

Adapted directly from Qwen 3.8 Flash Next's PagedPrefixTree (`prefix_tree_kv.py`).

Architecture:
  - Physical Global NoPE KV pool has `num_phys_pages` pages, each holding
    `KV_PAGE_TOKENS = 1024` tokens (= 16 contiguous 64-token blocks in `MuseKVPool`).
  - Shared immutable prefix tree keys full 1024-token pages with chained 16-byte blake2b hashes:
      key = blake2b(parent_key + uint32[1024], digest_size=16)
  - Active/partial <1024 tail pages and in-progress decode/verify pages use private unshared
    physical pages (never mutating shared tree nodes). Only completed full 1024-token pages are
    committed into the tree (deduplicating identically hashed concurrent branches).
  - Eviction invariant (tail-first leaf walk):
      Eviction walks upward from the LRU evictable leaf (`refcount == 0 and len(children) == 0`)
      and STOPS IMMEDIATELY at any parent with `parent.refcount > 0 or len(parent.children) > 0`
      ("the 1st shared KV page"). On an unshared branch, if enough pages have been freed AND
      `parent.has_swa_ckpt`, eviction stops there so the prefix remains resumable; otherwise it
      continues back to the nearest checkpoint or the 1st shared KV page.
  - Muse-Glimmer hybrid checkpoints (`MuseCheckpoint`) live in host RAM (~81.8 MiB/ckpt in BF16,
    ~43.4 MiB/ckpt in BF8 for all 39 SWA layers × K/V × 2048 tokens + optional `df2_taps` tail),
    keyed by tree node key, with fork protection and bounded LRU capacity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import struct
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

KV_PAGE_TOKENS = 1024
GLOBAL_BLOCK_SIZE = 64
BLOCKS_PER_TREE_PAGE = KV_PAGE_TOKENS // GLOBAL_BLOCK_SIZE  # 16
SWA_WINDOW = 2048
_ROOT_HASH = b"\x00" * 16


def hash_kv_block(parent_key: bytes, tokens_1024: Sequence[int]) -> bytes:
    """Compute chained 16-byte blake2b content hash for a full 1024-token page."""
    if len(tokens_1024) != KV_PAGE_TOKENS:
        raise ValueError(f"Expected {KV_PAGE_TOKENS} tokens, got {len(tokens_1024)}")
    h = hashlib.blake2b(digest_size=16)
    h.update(parent_key)
    h.update(struct.pack(f"<{KV_PAGE_TOKENS}I", *(int(t) & 0xFFFFFFFF for t in tokens_1024)))
    return h.digest()


def compute_page_hashes(tokens: Sequence[int], max_full_pages: Optional[int] = None) -> List[bytes]:
    """Compute chained block hashes for every full 1024-token page in `tokens`."""
    n_full = len(tokens) // KV_PAGE_TOKENS
    if max_full_pages is not None:
        n_full = min(n_full, int(max_full_pages))
    keys: List[bytes] = []
    cur = _ROOT_HASH
    for p in range(n_full):
        blk = tokens[p * KV_PAGE_TOKENS : (p + 1) * KV_PAGE_TOKENS]
        cur = hash_kv_block(cur, blk)
        keys.append(cur)
    return keys


def logical_to_block_table(
    logical_to_phys_pages: Sequence[int],
    blocks_per_page: int = BLOCKS_PER_TREE_PAGE,
) -> List[int]:
    """Expand 1024-token physical tree page IDs into contiguous 64-token KV block IDs."""
    out: List[int] = []
    for pg in logical_to_phys_pages:
        base = int(pg) * blocks_per_page
        out.extend(range(base, base + blocks_per_page))
    return out


@dataclass
class MuseCheckpoint:
    """Host-RAM checkpoint for resuming Muse-Glimmer hybrid attention + DFlash2 at a tree node.

    Attributes:
        pos: Absolute sequence position (multiple of KV_PAGE_TOKENS, e.g. 1024, 2048, ...).
        swa_k: List of 39 SWA layers' K windows, each tensor shape [NKV, valid_len, HD] (valid_len <= 2048).
        swa_v: List of 39 SWA layers' V windows, each tensor shape [NKV, valid_len, HD] (valid_len <= 2048).
        valid_len: Number of trailing valid tokens stored (min(pos, SWA_WINDOW)).
        df2_taps: Optional drafter context taps/KV snapshot for the last 256..2048 tokens
                  (opaque dict or tensor payload owned by drafter).
        swa_pos_start: Absolute token index of index 0 in the linearised window (`pos - valid_len`).
    """
    pos: int
    swa_k: list
    swa_v: list
    valid_len: int
    df2_taps: Optional[object] = None
    swa_pos_start: int = 0

    def nbytes(self) -> int:
        total = 0
        for arr in self.swa_k:
            total += _tensor_nbytes(arr)
        for arr in self.swa_v:
            total += _tensor_nbytes(arr)
        if self.df2_taps is not None:
            total += _obj_nbytes(self.df2_taps)
        return total


def _tensor_nbytes(t: object) -> int:
    if t is None:
        return 0
    if hasattr(t, "numel") and hasattr(t, "element_size"):
        return int(t.numel()) * int(t.element_size())
    if hasattr(t, "nbytes"):
        return int(t.nbytes)
    return 0


def _obj_nbytes(obj: object) -> int:
    if obj is None:
        return 0
    nb = _tensor_nbytes(obj)
    if nb > 0:
        return nb
    if isinstance(obj, dict):
        return sum(_obj_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_obj_nbytes(v) for v in obj)
    return 0


@dataclass
class PrefixNode:
    key: bytes
    parent_key: Optional[bytes]
    depth: int                     # 1-indexed page depth (depth=1 => page index 0, tokens [0..1024))
    phys_page: int
    children: Set[bytes] = field(default_factory=set)
    refcount: int = 0
    last_access: int = 0
    has_swa_ckpt: bool = False
    pinned_fork: bool = False


@dataclass
class PrefixMatch:
    kv_hit_pages: int              # Deepest full-page Global NoPE KV match
    ckpt_hit_pages: int            # Deepest resumable checkpointed page (<= kv_hit_pages, strictly < len(tokens)/1024)
    matched_keys: List[bytes]      # Keys [0 .. kv_hit_pages - 1]
    matched_phys_pages: List[int]  # Physical pages [0 .. kv_hit_pages - 1]
    ckpt_key: Optional[bytes]      # Key at ckpt_hit_pages - 1 (or None if ckpt_hit_pages == 0)


@dataclass
class ActiveLease:
    logical_to_phys: List[int]
    pinned_keys: List[bytes]       # Nodes whose refcount is currently incremented by this lease
    committed_pages: int           # Number of full pages already committed into the tree (0..N)
    released: bool = False


class PagedPrefixTree:
    """Shared 1024-token Global NoPE prefix tree with host SWA-2048 + DFlash2 checkpoint store
    and strict shared-page eviction."""

    def __init__(self, num_phys_pages: int, max_swa_ckpts: int = 64):
        if int(num_phys_pages) < 1:
            raise ValueError(f"num_phys_pages must be >= 1, got {num_phys_pages}")
        self.num_phys_pages = int(num_phys_pages)
        self.max_swa_ckpts = max(1, int(max_swa_ckpts))

        self._free_pages: List[int] = list(range(self.num_phys_pages - 1, -1, -1))
        self.nodes: Dict[bytes, PrefixNode] = {}
        self.swa_ckpts: Dict[bytes, MuseCheckpoint] = {}
        self._ckpt_last_access: Dict[bytes, int] = {}
        self._tick: int = 0

        self.stats_counts = {
            "requests": 0,
            "prefix_token_hits": 0,
            "kv_page_hits": 0,
            "evictions": 0,
            "shared_stops": 0,
            "swa_ckpt_saves": 0,
            "swa_ckpt_trims": 0,
            "dedup_reclaims": 0,
        }

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _touch_node(self, node: PrefixNode, tick: int) -> None:
        node.last_access = tick
        if node.key in self.swa_ckpts:
            self._ckpt_last_access[node.key] = tick

    def match_prefix(self, tokens: Sequence[int]) -> PrefixMatch:
        """Walk the prefix tree along full 1024-token blocks of `tokens`."""
        page_keys = compute_page_hashes(tokens)
        matched_keys: List[bytes] = []
        matched_phys: List[int] = []

        for k in page_keys:
            node = self.nodes.get(k)
            if node is None:
                break
            matched_keys.append(k)
            matched_phys.append(node.phys_page)

        kv_hit_pages = len(matched_keys)
        # Must leave >= 1 token to evaluate through model forward / verify!
        max_start_pages = max(0, (len(tokens) - 1) // KV_PAGE_TOKENS)
        ckpt_hit_pages = 0
        ckpt_key: Optional[bytes] = None
        for idx in range(min(kv_hit_pages, max_start_pages) - 1, -1, -1):
            cand_k = matched_keys[idx]
            node = self.nodes.get(cand_k)
            if node is not None and node.has_swa_ckpt and cand_k in self.swa_ckpts:
                ckpt_hit_pages = idx + 1
                ckpt_key = cand_k
                break

        return PrefixMatch(
            kv_hit_pages=kv_hit_pages,
            ckpt_hit_pages=ckpt_hit_pages,
            matched_keys=matched_keys,
            matched_phys_pages=matched_phys,
            ckpt_key=ckpt_key,
        )

    def _alloc_phys_pages(self, need: int) -> List[int]:
        if need <= 0:
            return []
        if len(self._free_pages) < need:
            self._evict_pages(need)
        if len(self._free_pages) < need:
            raise RuntimeError(
                f"KV pool exhausted: need {need} free pages, have {len(self._free_pages)} "
                f"(total={self.num_phys_pages}, tree={len(self.nodes)})"
            )
        return [self._free_pages.pop() for _ in range(need)]

    def acquire_for_request(
        self,
        tokens: Sequence[int],
        total_pages_needed: int,
        match: Optional[PrefixMatch] = None,
    ) -> ActiveLease:
        """Pin matched prefix pages (0..ckpt_hit_pages-1) and allocate private pages for suffix + decode."""
        if match is None:
            match = self.match_prefix(tokens)
        total_pages_needed = max(1, int(total_pages_needed))
        start_pages = min(match.ckpt_hit_pages, total_pages_needed)

        tick = self._next_tick()
        self.stats_counts["requests"] += 1
        self.stats_counts["prefix_token_hits"] += start_pages * KV_PAGE_TOKENS
        self.stats_counts["kv_page_hits"] += start_pages

        pinned_keys: List[bytes] = []
        logical_to_phys: List[int] = []
        for idx in range(start_pages):
            k = match.matched_keys[idx]
            node = self.nodes[k]
            node.refcount += 1
            self._touch_node(node, tick)
            pinned_keys.append(k)
            logical_to_phys.append(node.phys_page)

        priv_need = total_pages_needed - start_pages
        logical_to_phys.extend(self._alloc_phys_pages(priv_need))
        return ActiveLease(
            logical_to_phys=logical_to_phys,
            pinned_keys=pinned_keys,
            committed_pages=start_pages,
        )

    def grow_lease(self, lease: ActiveLease, extra_pages: int = 1) -> List[int]:
        """Allocate extra private physical pages for active decode growth."""
        if lease.released:
            raise RuntimeError("Cannot grow a released KV lease")
        pages = self._alloc_phys_pages(int(extra_pages))
        lease.logical_to_phys.extend(pages)
        return pages

    def commit_full_pages(
        self,
        lease: ActiveLease,
        tokens: Sequence[int],
        up_to_pages: int,
        ckpt_pages: Optional[Set[int]] = None,
        save_ckpt_fn: Optional[Callable[[bytes, int], Optional[MuseCheckpoint]]] = None,
    ) -> None:
        """Promote newly filled full 1024-token pages [lease.committed_pages .. up_to_pages) into the tree."""
        if lease.released:
            return
        max_avail = len(tokens) // KV_PAGE_TOKENS
        target_pages = min(int(up_to_pages), max_avail, len(lease.logical_to_phys))
        ckpt_pages = ckpt_pages or set()
        tick = self._next_tick()

        already = min(target_pages, lease.committed_pages, len(lease.pinned_keys))
        if save_ckpt_fn is not None and ckpt_pages:
            for cp in sorted(ckpt_pages):
                if 1 <= cp <= already:
                    k_cp = lease.pinned_keys[cp - 1]
                    node_cp = self.nodes.get(k_cp)
                    if node_cp is not None:
                        self._touch_node(node_cp, tick)
                        if k_cp not in self.swa_ckpts:
                            payload = save_ckpt_fn(k_cp, cp * KV_PAGE_TOKENS)
                            if payload is not None:
                                self.save_swa_ckpt(k_cp, payload)

        if target_pages <= lease.committed_pages:
            return

        page_keys = compute_page_hashes(tokens, max_full_pages=target_pages)

        for p_idx in range(lease.committed_pages, target_pages):
            k = page_keys[p_idx]
            parent_k = page_keys[p_idx - 1] if p_idx > 0 else None
            existing = self.nodes.get(k)
            if existing is not None:
                # Duplicate concurrent branch -> reuse existing shared node and free private page!
                priv_pg = lease.logical_to_phys[p_idx]
                if priv_pg != existing.phys_page:
                    self._free_pages.append(priv_pg)
                    lease.logical_to_phys[p_idx] = existing.phys_page
                    self.stats_counts["dedup_reclaims"] += 1
                existing.refcount += 1
                self._touch_node(existing, tick)
                if len(lease.pinned_keys) == p_idx:
                    lease.pinned_keys.append(k)
            else:
                phys_pg = lease.logical_to_phys[p_idx]
                node = PrefixNode(
                    key=k,
                    parent_key=parent_k,
                    depth=p_idx + 1,
                    phys_page=phys_pg,
                    refcount=1,
                    last_access=tick,
                )
                self.nodes[k] = node
                if parent_k is not None:
                    parent = self.nodes[parent_k]
                    parent.children.add(k)
                    if len(parent.children) >= 2:
                        parent.pinned_fork = True
                lease.pinned_keys.append(k)

            if (p_idx + 1) in ckpt_pages and save_ckpt_fn is not None and k not in self.swa_ckpts:
                payload = save_ckpt_fn(k, (p_idx + 1) * KV_PAGE_TOKENS)
                if payload is not None:
                    self.save_swa_ckpt(k, payload)

        lease.committed_pages = target_pages

    def release_lease(self, lease: ActiveLease) -> None:
        """Release pinned tree nodes and return any uncommitted tail/decode pages to free pool."""
        if lease.released:
            return
        lease.released = True
        tick = self._next_tick()
        for k in lease.pinned_keys:
            node = self.nodes.get(k)
            if node is not None:
                node.refcount = max(0, node.refcount - 1)
                self._touch_node(node, tick)
        # Any pages beyond committed_pages are unshared private tail/decode buffers
        for priv_pg in lease.logical_to_phys[lease.committed_pages :]:
            self._free_pages.append(priv_pg)

    def _evict_pages(self, need: int) -> int:
        """Evict LRU unshared tails backward, STOPPING STRICTLY at the 1st shared KV page."""
        freed = 0
        while len(self._free_pages) < need:
            leaves = [n for n in self.nodes.values() if n.refcount == 0 and len(n.children) == 0]
            if not leaves:
                break
            cur: Optional[PrefixNode] = min(leaves, key=lambda n: (n.last_access, -n.depth))
            while cur is not None:
                p_key = cur.parent_key
                # Remove cur from tree and reclaim its physical KV page + checkpoint
                self.nodes.pop(cur.key, None)
                self._free_pages.append(cur.phys_page)
                freed += 1
                self.stats_counts["evictions"] += 1
                if cur.key in self.swa_ckpts:
                    self._drop_swa_ckpt(cur.key)

                if p_key is None:
                    break
                parent = self.nodes.get(p_key)
                if parent is None:
                    break
                parent.children.discard(cur.key)
                parent.pinned_fork = len(parent.children) >= 2

                # STRICT INVARIANT: STOP IMMEDIATELY at the 1st shared KV page!
                if parent.refcount > 0 or len(parent.children) > 0:
                    self.stats_counts["shared_stops"] += 1
                    break

                # Parent is now an unshared leaf (refcount == 0, len(children) == 0).
                # Stop here ONLY if we already freed enough AND parent has a valid SWA checkpoint
                # so the remaining prefix stays resumable without orphan KV blocks.
                if len(self._free_pages) >= need and parent.has_swa_ckpt and (parent.key in self.swa_ckpts):
                    break
                cur = parent
        return freed

    def save_swa_ckpt(self, key: bytes, payload: MuseCheckpoint) -> None:
        node = self.nodes.get(key)
        if node is None:
            return
        self.swa_ckpts[key] = payload
        node.has_swa_ckpt = True
        self._ckpt_last_access[key] = max(node.last_access, self._next_tick())
        self.stats_counts["swa_ckpt_saves"] += 1
        self._trim_swa_ckpts()

    def get_swa_ckpt(self, key: Optional[bytes]) -> Optional[MuseCheckpoint]:
        if key is None:
            return None
        val = self.swa_ckpts.get(key)
        if val is not None:
            tick = self._next_tick()
            self._ckpt_last_access[key] = tick
            node = self.nodes.get(key)
            if node is not None:
                node.last_access = tick
        return val

    def _drop_swa_ckpt(self, key: bytes) -> None:
        self.swa_ckpts.pop(key, None)
        self._ckpt_last_access.pop(key, None)
        node = self.nodes.get(key)
        if node is not None:
            node.has_swa_ckpt = False

    def _trim_swa_ckpts(self) -> None:
        """Evict oldest interior periodic checkpoints first; protect fork & leaf/active checkpoints longer."""
        while len(self.swa_ckpts) > self.max_swa_ckpts:
            def _prio(k: bytes) -> Tuple[int, int]:
                node = self.nodes.get(k)
                if node is None:
                    return (0, 0)
                is_fork = len(node.children) >= 2 or node.pinned_fork
                is_leaf = len(node.children) == 0
                is_active = node.refcount > 0
                tier = 3 if is_fork else (2 if (is_leaf or is_active) else 1)
                return (tier, self._ckpt_last_access.get(k, node.last_access))

            victim = min(self.swa_ckpts.keys(), key=_prio)
            self._drop_swa_ckpt(victim)
            self.stats_counts["swa_ckpt_trims"] += 1

    def ckpt_host_bytes(self) -> int:
        return sum(
            c.nbytes() if isinstance(c, MuseCheckpoint) else _obj_nbytes(c)
            for c in self.swa_ckpts.values()
        )

    def check_invariants(self, active_leases: Optional[Sequence[ActiveLease]] = None) -> None:
        """Verify disjointness, child pointers, shared-node safety, refcounts, and page conservation."""
        free_set = set(self._free_pages)
        assert len(free_set) == len(self._free_pages), "Duplicate physical page in free list"
        tree_pages = [n.phys_page for n in self.nodes.values()]
        assert len(set(tree_pages)) == len(tree_pages), "Duplicate physical page in prefix tree"
        assert free_set.isdisjoint(tree_pages), "Physical page in both free list and prefix tree"

        for k, n in self.nodes.items():
            assert n.key == k
            assert n.refcount >= 0
            if n.parent_key is not None:
                p = self.nodes.get(n.parent_key)
                assert p is not None, f"Orphan node {k.hex()[:8]} missing parent"
                assert k in p.children, f"Parent missing child link for {k.hex()[:8]}"
                assert n.depth == p.depth + 1
            else:
                assert n.depth == 1
            for ck in n.children:
                assert ck in self.nodes, f"Missing child {ck.hex()[:8]} of {k.hex()[:8]}"
            if n.has_swa_ckpt:
                assert k in self.swa_ckpts, f"Node {k.hex()[:8]} claims has_swa_ckpt=True without payload"
            elif k in self.swa_ckpts:
                raise AssertionError(f"Orphan checkpoint {k.hex()[:8]} with has_swa_ckpt=False")

        for k in self.swa_ckpts:
            assert k in self.nodes, f"Checkpoint {k.hex()[:8]} has no tree node"

        if active_leases is not None:
            expected_rc: Dict[bytes, int] = {k: 0 for k in self.nodes}
            priv_pages: List[int] = []
            for lease in active_leases:
                if lease.released:
                    continue
                for k in lease.pinned_keys:
                    assert k in expected_rc, f"Active lease pins missing node {k.hex()[:8]}"
                    expected_rc[k] += 1
                priv_pages.extend(lease.logical_to_phys[lease.committed_pages :])
            for k, n in self.nodes.items():
                assert n.refcount == expected_rc[k], (
                    f"Refcount mismatch on {k.hex()[:8]}: actual={n.refcount} expected={expected_rc[k]}"
                )
            priv_set = set(priv_pages)
            assert len(priv_set) == len(priv_pages), "Duplicate private page across active leases"
            assert priv_set.isdisjoint(free_set), "Private page also in free list"
            assert priv_set.isdisjoint(tree_pages), "Private page also in tree"
            assert len(free_set) + len(tree_pages) + len(priv_set) == self.num_phys_pages, (
                f"Page leak: free={len(free_set)} tree={len(tree_pages)} priv={len(priv_set)} "
                f"total={self.num_phys_pages}"
            )

    def stats(self) -> dict:
        used_tree = len(self.nodes)
        free_n = len(self._free_pages)
        pinned_n = sum(1 for n in self.nodes.values() if n.refcount > 0)
        fork_n = sum(1 for n in self.nodes.values() if len(n.children) >= 2)
        return {
            "total_pages": self.num_phys_pages,
            "tree_pages": used_tree,
            "pinned_pages": pinned_n,
            "fork_nodes": fork_n,
            "free_pages": free_n,
            "swa_ckpts": len(self.swa_ckpts),
            "swa_ckpt_host_mb": round(self.ckpt_host_bytes() / (1024 * 1024), 2),
            **self.stats_counts,
        }


def extract_swa_df2_checkpoint(
    kv_pool,
    stream: int,
    pos: int,
    df2_taps: Optional[object] = None,
    ckpt_dtype: str = "bf16",
) -> MuseCheckpoint:
    """Snapshot all 39 SWA layers' trailing <=2048 tokens of K/V from `kv_pool` to host RAM."""
    swa_k, swa_v = kv_pool.snapshot_swa_stream(stream, pos, out_dtype=ckpt_dtype)
    valid_len = min(int(pos), SWA_WINDOW)
    return MuseCheckpoint(
        pos=int(pos),
        swa_k=swa_k,
        swa_v=swa_v,
        valid_len=valid_len,
        df2_taps=df2_taps,
        swa_pos_start=max(0, int(pos) - valid_len),
    )


def restore_swa_df2_checkpoint(
    kv_pool,
    stream: int,
    ckpt: MuseCheckpoint,
) -> Optional[object]:
    """Restore all 39 SWA layers' trailing <=2048 tokens of K/V from host `ckpt` into `kv_pool`.

    Returns `ckpt.df2_taps` so the caller can restore the DFlash2 drafter context ring/taps.
    """
    kv_pool.restore_swa_stream(stream, ckpt.swa_k, ckpt.swa_v, ckpt.pos)
    return ckpt.df2_taps
