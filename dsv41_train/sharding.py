"""Exact tensor classification, EP/VP/Engram sharding rules, and PEFT LoRA target mapping
for DeepSeek-V4.1-Flash-1017.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum

from .config import DeepSeekV41Config

_EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")
_ENGRAM_EMBED_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

LORA_ATTN_PROJS = ("wq_a", "wkv", "wo_b")


class ShardPolicy(str, Enum):
    SKIP = "skip"
    REPLICATE = "replicate"
    EP_EXPERT = "ep_expert"
    ENGRAM_ROW_SHARD = "engram_row_shard"
    VOCAB_ROW_SHARD = "vocab_row_shard"


@dataclass(frozen=True)
class TensorPlacement:
    """How a single checkpoint tensor is handled on a given rank."""

    key: str
    policy: ShardPolicy
    layer_id: int | None = None
    expert_id: int | None = None
    local_expert_id: int | None = None
    row_start: int | None = None
    row_end: int | None = None
    pad_to_rows: int | None = None


def classify_tensor(
    key: str,
    rank: int,
    world_size: int,
    cfg: DeepSeekV41Config,
) -> TensorPlacement:
    """Classify any tensor key from DeepSeek-V4.1-Flash-1017's safetensors index."""
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"rank={rank} out of range for world_size={world_size}")

    # Skip vision tower, multimodal aligner/tokens, and DSpark MTP draft layers.
    if (
        key.startswith("vision.")
        or key.startswith("aligner.")
        or key.startswith("mtp.")
        or key in ("image_start", "image_end", "image_newline")
    ):
        return TensorPlacement(key=key, policy=ShardPolicy.SKIP)

    # Top-level text weights.
    if key in ("embed.weight", "norm.weight"):
        return TensorPlacement(key=key, policy=ShardPolicy.REPLICATE)

    if key == "head.weight":
        if cfg.vocab_size % world_size != 0:
            raise ValueError(f"vocab_size={cfg.vocab_size} is not divisible by world_size={world_size}")
        shard_rows = cfg.vocab_size // world_size
        start = rank * shard_rows
        return TensorPlacement(
            key=key,
            policy=ShardPolicy.VOCAB_ROW_SHARD,
            row_start=start,
            row_end=start + shard_rows,
            pad_to_rows=shard_rows,
        )

    # Routed MXFP4 experts: EP=world_size, contiguous expert block per rank.
    m = _EXPERT_RE.match(key)
    if m is not None:
        layer_id = int(m.group(1))
        expert_id = int(m.group(2))
        if layer_id >= cfg.num_hidden_layers:
            return TensorPlacement(key=key, policy=ShardPolicy.SKIP)
        if expert_id >= cfg.n_routed_experts:
            raise ValueError(
                f"expert_id={expert_id} >= n_routed_experts={cfg.n_routed_experts} in key {key!r}"
            )
        if cfg.n_routed_experts % world_size != 0:
            raise ValueError(
                f"n_routed_experts={cfg.n_routed_experts} is not divisible by world_size={world_size}"
            )
        experts_per_rank = cfg.n_routed_experts // world_size
        start_e = rank * experts_per_rank
        end_e = start_e + experts_per_rank
        if start_e <= expert_id < end_e:
            return TensorPlacement(
                key=key,
                policy=ShardPolicy.EP_EXPERT,
                layer_id=layer_id,
                expert_id=expert_id,
                local_expert_id=expert_id - start_e,
            )
        return TensorPlacement(key=key, policy=ShardPolicy.SKIP, layer_id=layer_id, expert_id=expert_id)

    # Engram embedding tables: global ceil-row shard along dim 0 (matches ParallelEngramEmbedding).
    m = _ENGRAM_EMBED_RE.match(key)
    if m is not None:
        layer_id = int(m.group(1))
        if layer_id not in cfg.engram_layer_ids:
            raise ValueError(f"unexpected Engram layer {layer_id} in key {key}")
        idx = cfg.engram_layer_ids.index(layer_id)
        table_rows = cfg.engram_num_embeddings[idx]
        shard_rows = math.ceil(table_rows / world_size)
        start = min(table_rows, rank * shard_rows)
        end = min(table_rows, start + shard_rows)
        return TensorPlacement(
            key=key,
            policy=ShardPolicy.ENGRAM_ROW_SHARD,
            layer_id=layer_id,
            row_start=start,
            row_end=end,
            pad_to_rows=shard_rows,
        )

    # All remaining text layer weights (norms, mHC, attention, compressor, indexer,
    # router gate, shared experts, small Engram q/k/wkv) are replicated.
    m = _LAYER_RE.match(key)
    if m is not None:
        layer_id = int(m.group(1))
        if layer_id >= cfg.num_hidden_layers:
            return TensorPlacement(key=key, policy=ShardPolicy.SKIP)
        return TensorPlacement(key=key, policy=ShardPolicy.REPLICATE, layer_id=layer_id)

    raise ValueError(f"unrecognized DeepSeek-V4.1-Flash checkpoint key: {key!r}")


def lora_target_map(
    cfg: DeepSeekV41Config,
    *,
    train_attn: bool = True,
    train_unembed: bool = True,
) -> dict[str, str]:
    """Return {checkpoint_weight_key: peft_module_name} matching merge_ds1017_v3.py exactly.

    PEFT safetensors files written by dsv41-train must use flat keys
    `<peft_module_name>.lora_A.weight` and `<peft_module_name>.lora_B.weight`
    (no `.default.` infix), with `base_model.model.model.lm_head` for `head.weight`.
    """
    targets: dict[str, str] = {}
    if train_attn:
        for layer in range(cfg.num_hidden_layers):
            for proj in LORA_ATTN_PROJS:
                ckpt_key = f"layers.{layer}.attn.{proj}.weight"
                peft_mod = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
                targets[ckpt_key] = peft_mod
    if train_unembed:
        targets["head.weight"] = "base_model.model.model.lm_head"
    return targets
