"""Exact geometry constants and TP=1/2/4 sharding helpers for Muse-Glimmer-1.5-30B-NVFP4
and its DFlash-2 assistant drafter."""

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple

# -----------------------------------------------------------------------------
# Checkpoint and cache paths (env-configurable with clean defaults)
# -----------------------------------------------------------------------------
_DEFAULT_TARGET_DIR = "/mnt/nvme/moatgate/data/models/hf/meta-models/Muse-Glimmer-1.5-30B-NVFP4@main"
_DEFAULT_DRAFTER_NVFP4_DIR = "/mnt/nvme/moatgate/data/models/hf/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@main"
_DEFAULT_DRAFTER_BF16_DIR = "/mnt/nvme/moatgate/data/models/hf/meta-models/Muse-Glimmer-1.5-30B-assistant@main"
_DEFAULT_CACHE_DIR = "/mnt/nvme/muse15-cache"

TARGET_DIR = os.environ.get("MUSE_MODEL_DIR") or _DEFAULT_TARGET_DIR
DRAFTER_NVFP4_DIR = os.environ.get("MUSE_DF2_NVFP4_DIR") or _DEFAULT_DRAFTER_NVFP4_DIR
DRAFTER_BF16_DIR = os.environ.get("MUSE_DF2_DIR") or _DEFAULT_DRAFTER_BF16_DIR
CACHE_DIR = (
    os.environ.get("MUSE_CACHE_DIR")
    or os.environ.get("MOATGATE_CACHE_DIR")
    or _DEFAULT_CACHE_DIR
)


def resolve_cache_dir(cache_dir: Optional[str] = None) -> str:
    return (
        cache_dir
        or os.environ.get("MUSE_CACHE_DIR")
        or os.environ.get("MOATGATE_CACHE_DIR")
        or CACHE_DIR
    )


def resolve_model_dir(model_dir: Optional[str] = None) -> str:
    return model_dir or os.environ.get("MUSE_MODEL_DIR") or TARGET_DIR

# -----------------------------------------------------------------------------
# Target model geometry (Muse-Glimmer-1.5-30B-NVFP4 text tower)
# -----------------------------------------------------------------------------
H = 6656
I = 19968
NL = 52
NH = 32
NKV = 2
HD = 128
Q_DIM = NH * HD          # 4096
KV_DIM = NKV * HD        # 256
G_DIM = NH * HD          # 4096
QKVG_DIM = Q_DIM + KV_DIM + KV_DIM + G_DIM  # 8704

V = 202048
V_PAD = 202752           # 4 * 50688 = 4 * 1584 * 32 = 4 * 396 * 128 (clean TP1/2/4 sharding)

SWA_WINDOW = 2048
ROPE_THETA = 500000.0
RMS_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8
QK_SCALE_FACTOR = 3.87
SDPA_SCALE = QK_SCALE_FACTOR * (HD ** -0.5)
OUTPUT_MULTIPLIER = 0.19611613513818404
FINAL_LOGIT_SOFTCAP = 20.0

# Layer norms in Muse-Glimmer use (1.0 + weight) except final norm (0.0 + weight).
LAYER_NORM_SHIFT = 1.0
FINAL_NORM_SHIFT = 0.0
# embed_tokens is followed by a weightless RMSNorm (eps=RMS_NORM_EPS).
EMBED_RMS_NORM = True

BOS_TOKEN_ID = 200000
EOS_TOKEN_ID = 200001
PAD_TOKEN_ID = 200018

# Layer types: l % 4 != 3 -> SWA (39 layers, RoPE theta=500000); l % 4 == 3 -> Global NoPE (13 layers)
GLOBAL_LAYERS: Tuple[int, ...] = tuple(l for l in range(NL) if l % 4 == 3)
SWA_LAYERS: Tuple[int, ...] = tuple(l for l in range(NL) if l % 4 != 3)

# bsfp4 dense packing constants (locked with bsfp4-kern)
BSFP4_BT = 4
BSFP4_SWAP = True
BSFP4_GROUP = 16


def is_global_layer(layer: int) -> bool:
    return (layer % 4) == 3


def is_swa_layer(layer: int) -> bool:
    return (layer % 4) != 3


def layer_rope_theta(layer: int) -> float:
    return 0.0 if is_global_layer(layer) else ROPE_THETA


# -----------------------------------------------------------------------------
# DFlash-2 drafter geometry (Muse-Glimmer-1.5-30B[-NVFP4]-assistant)
# -----------------------------------------------------------------------------
DF_H = 6656
DF_FF = 19968
DF_NL = 5
DF_NH = 32
DF_NKV = 8
DF_HD = 128
DF_RMS_NORM_EPS = 1e-5
DF_ROPE_THETA = 500000.0
DF_BLOCK = 16            # 1 anchor + 15 draft tokens
DF_MASK_ID = 201818
DF_TARGET_LAYERS: Tuple[int, ...] = (1, 13, 25, 37, 49)
DF_CONV_K = 2
DF_CONV_GS = 16
DF_GROUPS = DF_H // DF_CONV_GS   # 416 (13 tiles)
DF_SEL_RANK = 256
DF_SEL_TOPK = 16
DF_WINDOW = 2048
DF_IS_CAUSAL = False
DF_FC_IN = DF_H * len(DF_TARGET_LAYERS)  # 33280


# -----------------------------------------------------------------------------
# Tensor Parallel sharding helpers (TP in {1, 2, 4})
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class TPConfig:
    tp: int
    nh_loc: int
    nkv_loc: int
    q_loc: int
    kv_loc: int
    qkvg_loc: int
    o_k_loc: int
    i_loc: int
    gu_loc: int
    dn_k_loc: int
    v_loc: int
    # Drafter local dims
    df_nh_loc: int
    df_nkv_loc: int
    df_q_loc: int
    df_kv_loc: int
    df_ff_loc: int

    def kv_head_slice(self, rank: int) -> Tuple[int, int]:
        """Target KV head index range [kv0, kv1) on `rank`.
        TP1: [0,2). TP2: rank0->[0,1), rank1->[1,2).
        TP4: ranks 0,1 replicate KV head 0; ranks 2,3 replicate KV head 1.
        """
        assert 0 <= rank < self.tp
        if self.tp == 1:
            return (0, 2)
        if self.tp == 2:
            return (rank, rank + 1)
        kv_id = rank // 2
        return (kv_id, kv_id + 1)

    def q_head_slice(self, rank: int) -> Tuple[int, int]:
        assert 0 <= rank < self.tp
        return (rank * self.nh_loc, (rank + 1) * self.nh_loc)

    def i_slice(self, rank: int) -> Tuple[int, int]:
        assert 0 <= rank < self.tp
        return (rank * self.i_loc, (rank + 1) * self.i_loc)

    def v_slice(self, rank: int) -> Tuple[int, int]:
        assert 0 <= rank < self.tp
        return (rank * self.v_loc, (rank + 1) * self.v_loc)

    def df_q_head_slice(self, rank: int) -> Tuple[int, int]:
        assert 0 <= rank < self.tp
        return (rank * self.df_nh_loc, (rank + 1) * self.df_nh_loc)

    def df_kv_head_slice(self, rank: int) -> Tuple[int, int]:
        assert 0 <= rank < self.tp
        return (rank * self.df_nkv_loc, (rank + 1) * self.df_nkv_loc)

    def df_ff_slice(self, rank: int) -> Tuple[int, int]:
        assert 0 <= rank < self.tp
        return (rank * self.df_ff_loc, (rank + 1) * self.df_ff_loc)


def get_tp_config(tp: int) -> TPConfig:
    if tp not in (1, 2, 4):
        raise ValueError(f"Unsupported TP={tp}; expected 1, 2, or 4")
    nh_loc = NH // tp
    nkv_loc = NKV if tp == 1 else 1
    q_loc = nh_loc * HD
    kv_loc = nkv_loc * HD
    i_loc = I // tp
    v_loc = V_PAD // tp
    df_nh_loc = DF_NH // tp
    df_nkv_loc = DF_NKV // tp
    df_ff_loc = DF_FF // tp
    return TPConfig(
        tp=tp,
        nh_loc=nh_loc,
        nkv_loc=nkv_loc,
        q_loc=q_loc,
        kv_loc=kv_loc,
        qkvg_loc=q_loc + kv_loc + kv_loc + q_loc,
        o_k_loc=q_loc,
        i_loc=i_loc,
        gu_loc=2 * i_loc,
        dn_k_loc=i_loc,
        v_loc=v_loc,
        df_nh_loc=df_nh_loc,
        df_nkv_loc=df_nkv_loc,
        df_q_loc=df_nh_loc * DF_HD,
        df_kv_loc=df_nkv_loc * DF_HD,
        df_ff_loc=df_ff_loc,
    )


def target_projection_shapes(tp: int):
    """Return dict of dense (K, N) shapes per card for target projections."""
    c = get_tp_config(tp)
    return {
        "qkvg": (H, c.qkvg_loc),
        "o": (c.o_k_loc, H),
        "gu": (H, c.gu_loc),
        "dn": (c.dn_k_loc, H),
        "lm_head": (H, c.v_loc),
    }


def s_layout(KT: int, swap: bool = BSFP4_SWAP) -> Tuple[int, int, int]:
    """Scale page layout matching ink_bsfp4.py and bsfp4_dense:
    returns (prefix_bytes, goff_bytes, page_bytes_spg)."""
    NSO = (KT + 15) // 16
    used = 2 * (KT - 16 * (NSO - 1))
    if swap:
        last = 768 if used <= 16 else 1024
    else:
        last = 256 + used * 16 if used <= 16 else 768 + (used - 16) * 16
    ext = ((NSO - 1) * 1024 + last + 63) // 64 * 64
    return ext, ext, ext + 128


def target_key_prefix(layer: int) -> str:
    return f"model.language_model.layers.{layer}."


def target_proj_keys(layer: int) -> List[str]:
    p = target_key_prefix(layer)
    return [
        p + "self_attn.q_proj",
        p + "self_attn.k_proj",
        p + "self_attn.v_proj",
        p + "self_attn.gate_proj",
        p + "self_attn.o_proj",
        p + "mlp.gate_proj",
        p + "mlp.up_proj",
        p + "mlp.down_proj",
    ]
