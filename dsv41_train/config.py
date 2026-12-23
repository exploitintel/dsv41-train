"""Model, training, and 256K-context memory-plan configuration for DeepSeek-V4.1-Flash."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ENGRAM_ON_DISK_ENV = "DSV41_ENGRAM_ON_DISK"
SPILL_BOUNDARIES_ENV = "DSV41_SPILL_BOUNDARIES"
_VALID_SPILL_MODES = ("auto", "1", "0")


def engram_on_disk_default() -> bool:
    """Whether this cluster reads Engram rows on demand from NVMe (`dsv41_train/engram_disk.py`)."""
    return os.environ.get(ENGRAM_ON_DISK_ENV, "0") == "1"


def spill_boundaries_default() -> str:
    """Boundary spilling policy (`auto`, `1`, or `0`) from `DSV41_SPILL_BOUNDARIES`."""
    raw = os.environ.get(SPILL_BOUNDARIES_ENV, "auto").strip().lower()
    if raw in ("true", "yes", "on"):
        return "1"
    if raw in ("false", "no", "off"):
        return "0"
    return raw if raw in _VALID_SPILL_MODES else "auto"


@dataclass(frozen=True)
class DeepSeekV41Config:
    """Exact text + quantization configuration of DeepSeek-V4.1-Flash (`1214` / `1017`)."""

    vocab_size: int = 129_280
    hidden_size: int = 5_120
    moe_intermediate_size: int = 2_304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1_280
    o_lora_rank: int = 1_024
    o_groups: int = 8
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20
    max_position_embeddings: int = 1_048_576
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.5
    sliding_window: int = 128
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    compress_ratios: tuple[int, ...] = (
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    )
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384_006_168, 384_016_682)
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16_000_000
    engram_compressed_vocab_size: int = 99_092
    weight_block_size: tuple[int, int] = (32, 32)
    quant_method: str = "fp8"
    scale_fmt: str = "ue8m0"
    expert_dtype: str = "fp4"

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> DeepSeekV41Config:
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"config.json not found under {model_dir}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls.from_hf_dict(raw)

    @classmethod
    def from_hf_dict(cls, raw: dict[str, Any]) -> DeepSeekV41Config:
        text = raw.get("text_config", raw)
        quant = raw.get("quantization_config", {})
        num_layers = int(text["num_hidden_layers"])
        ratios = tuple(int(x) for x in text["compress_ratios"][:num_layers])
        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            qk_rope_head_dim=int(text["qk_rope_head_dim"]),
            q_lora_rank=int(text["q_lora_rank"]),
            o_lora_rank=int(text["o_lora_rank"]),
            o_groups=int(text["o_groups"]),
            swiglu_limit=float(text.get("swiglu_limit", 10.0)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-20)),
            max_position_embeddings=int(text["max_position_embeddings"]),
            n_routed_experts=int(text["n_routed_experts"]),
            n_shared_experts=int(text["n_shared_experts"]),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            routed_scaling_factor=float(text["routed_scaling_factor"]),
            sliding_window=int(text["sliding_window"]),
            index_n_heads=int(text["index_n_heads"]),
            index_head_dim=int(text["index_head_dim"]),
            index_topk=int(text["index_topk"]),
            candidate_source_layer_id=int(text["candidate_source_layer_id"]),
            candidate_topk_blocks=int(text["candidate_topk_blocks"]),
            candidate_block_size=int(text["candidate_block_size"]),
            hc_mult=int(text["hc_mult"]),
            hc_sinkhorn_iters=int(text["hc_sinkhorn_iters"]),
            hc_eps=float(text["hc_eps"]),
            kv_source_layer_ids=tuple(int(x) for x in text["kv_source_layer_ids"]),
            index_source_layer_ids=tuple(int(x) for x in text["index_source_layer_ids"]),
            compress_ratios=ratios,
            engram_layer_ids=tuple(int(x) for x in text["engram_layer_ids"]),
            engram_num_embeddings=tuple(int(x) for x in text["engram_num_embeddings"]),
            engram_n_heads=int(text["engram_n_heads"]),
            engram_head_dim=int(text["engram_head_dim"]),
            engram_max_ngram_size=int(text.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(text.get("engram_vocab_size", 16_000_000)),
            engram_compressed_vocab_size=int(text.get("engram_compressed_vocab_size", 99_092)),
            weight_block_size=tuple(int(x) for x in quant.get("weight_block_size", (32, 32))),
            quant_method=str(quant.get("quant_method", "fp8")),
            scale_fmt=str(quant.get("scale_fmt", "ue8m0")),
            expert_dtype=str(quant.get("expert_dtype", "fp4")),
        )

    def validate_ep_alignment(self, world_size: int) -> None:
        """Refuse any world_size that breaks EP/VP/attention alignment on SM121."""
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        checks = [
            ("n_routed_experts", self.n_routed_experts),
            ("num_attention_heads", self.num_attention_heads),
            ("index_n_heads", self.index_n_heads),
            ("o_groups", self.o_groups),
            ("vocab_size", self.vocab_size),
        ]
        for name, value in checks:
            if value % world_size != 0:
                raise ValueError(f"{name}={value} is not divisible by world_size={world_size}")
        if self.moe_intermediate_size % 128 != 0:
            raise ValueError(
                f"moe_intermediate_size={self.moe_intermediate_size} must be a multiple of 128 for TMA FP4"
            )
        if self.hidden_size % 128 != 0:
            raise ValueError(f"hidden_size={self.hidden_size} must be a multiple of 128")
        if self.weight_block_size != (32, 32):
            raise ValueError(f"expected square [32, 32] FP8 blocks, got {self.weight_block_size}")


@dataclass(frozen=True)
class TrainConfig:
    """Training, sharding, and unified-memory execution configuration."""

    world_size: int = 8
    max_seq_len: int = 262_144
    lora_rank: int = 32
    lora_alpha: float = 64.0
    train_attn: bool = True
    train_unembed: bool = True
    train_mlp: bool = False
    batch_size: int = 4
    epochs: int = 2
    learning_rate: float = 1e-4
    lr_schedule: str = "linear"
    loss_weighting: str = "example"
    max_grad_norm: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    seed: int = 0
    checkpoint_segment_layers: int = 4
    adaptive_checkpointing: bool = True
    ce_chunk_tokens: int = 4_096
    moe_chunk_tokens: int = 8_192
    # Matches proven --memory=112g container cap on 123.18 GiB DGX Sparks (launch-vllm-tp6.sh).
    available_gib_per_node: float = 112.0
    engram_on_disk: bool = field(default_factory=engram_on_disk_default)
    spill_boundaries: str = field(default_factory=spill_boundaries_default)

    def validate(self, model: DeepSeekV41Config) -> None:
        model.validate_ep_alignment(self.world_size)
        if self.spill_boundaries not in _VALID_SPILL_MODES:
            raise ValueError(
                f"spill_boundaries must be one of {_VALID_SPILL_MODES}, got {self.spill_boundaries!r}"
            )
        if self.train_mlp:
            raise ValueError("train_mlp=True is not supported in v1; experts stay frozen")
        if not (self.train_attn or self.train_unembed):
            raise ValueError("at least one of train_attn or train_unembed must be True")
        if self.lora_rank < 1 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError("lora_rank, batch_size, and epochs must be >= 1")
        if self.max_seq_len < 2 or self.ce_chunk_tokens < 1 or self.moe_chunk_tokens < 1:
            raise ValueError("max_seq_len >= 2, ce_chunk_tokens >= 1, and moe_chunk_tokens >= 1 required")
        if self.learning_rate <= 0.0 or self.available_gib_per_node <= 0.0:
            raise ValueError("learning_rate and available_gib_per_node must be > 0")
        if self.loss_weighting not in ("example", "token"):
            raise ValueError(f"loss_weighting must be 'example' or 'token', got {self.loss_weighting!r}")
        if self.max_grad_norm < 0.0 or self.adam_eps <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("max_grad_norm >= 0, adam_eps > 0, and weight_decay >= 0 required")
        if not (0.0 <= self.beta1 < 1.0 and 0.0 <= self.beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if self.checkpoint_segment_layers < 1 or model.num_hidden_layers % self.checkpoint_segment_layers != 0:
            raise ValueError(
                f"checkpoint_segment_layers={self.checkpoint_segment_layers} must divide "
                f"num_hidden_layers={model.num_hidden_layers}"
            )
        if self.max_seq_len > model.max_position_embeddings:
            raise ValueError(
                f"max_seq_len={self.max_seq_len} exceeds model max_position_embeddings={model.max_position_embeddings}"
            )


@dataclass(frozen=True)
class MemoryEstimate:
    """Per-rank unified-memory budget on DGX Spark (GiB)."""

    world_size: int
    seq_len: int
    local_tokens: int
    dense_weights_gib: float
    routed_experts_gib: float
    engram_gib: float
    lora_and_optim_gib: float
    checkpoint_boundaries_gib: float
    kv_and_indices_gib: float
    workspace_gib: float
    total_gib: float
    available_gib: float

    @property
    def headroom_gib(self) -> float:
        return self.available_gib - self.total_gib

    @property
    def fits(self) -> bool:
        return self.headroom_gib >= 8.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "seq_len": self.seq_len,
            "local_tokens": self.local_tokens,
            "dense_weights_gib": round(self.dense_weights_gib, 2),
            "routed_experts_gib": round(self.routed_experts_gib, 2),
            "engram_gib": round(self.engram_gib, 2),
            "lora_and_optim_gib": round(self.lora_and_optim_gib, 2),
            "checkpoint_boundaries_gib": round(self.checkpoint_boundaries_gib, 2),
            "kv_and_indices_gib": round(self.kv_and_indices_gib, 2),
            "workspace_gib": round(self.workspace_gib, 2),
            "total_gib": round(self.total_gib, 2),
            "available_gib": round(self.available_gib, 2),
            "headroom_gib": round(self.headroom_gib, 2),
            "fits": self.fits,
        }


def _compute_plan_components_gib(
    model: DeepSeekV41Config,
    train: TrainConfig,
    *,
    seq: int,
    use_spill: bool,
    seg_layers: int,
    moe_chunk: int,
    ce_chunk: int,
) -> tuple[int, float, float, float, float, float, float, float]:
    w = train.world_size
    gib = float(1 << 30)

    embed_bytes = model.vocab_size * model.hidden_size * 2
    head_bytes = (model.vocab_size // w) * model.hidden_size * 2
    dense_weights_gib = 10.7 + (embed_bytes + head_bytes) / gib

    local_experts = model.n_routed_experts // w
    elems_per_expert = 3 * model.hidden_size * model.moe_intermediate_size
    bytes_per_expert = elems_per_expert * (17.0 / 32.0)
    routed_experts_gib = (model.num_hidden_layers * local_experts * bytes_per_expert) / gib

    engram_bytes = sum(
        math.ceil(rows / w) * (model.engram_head_dim + model.engram_head_dim // 32)
        for rows in model.engram_num_embeddings
    )
    if train.engram_on_disk:
        slots = (model.engram_max_ngram_size - 1) * model.engram_n_heads
        engram_bytes = (
            len(model.engram_layer_ids)
            * math.ceil(seq / w)
            * slots
            * (model.engram_head_dim + model.engram_head_dim // 32)
        )
    engram_gib = engram_bytes / gib

    lora_params = 0
    if train.train_attn:
        wo_b_in = model.o_groups * model.o_lora_rank
        per_layer = (
            (model.q_lora_rank + model.hidden_size)
            + (model.head_dim + model.hidden_size)
            + (model.hidden_size + wo_b_in)
        ) * train.lora_rank
        lora_params += model.num_hidden_layers * per_layer
    if train.train_unembed:
        lora_params += (model.vocab_size + model.hidden_size) * train.lora_rank
    lora_and_optim_gib = (lora_params * 16.0) / gib

    local_tokens = math.ceil(seq / w)
    num_segments = model.num_hidden_layers // seg_layers
    one_residual_bytes = local_tokens * model.hc_mult * model.hidden_size * 2
    if train.train_attn:
        resident_boundaries = min(num_segments, 2) if use_spill else num_segments
        checkpoint_boundaries_gib = (resident_boundaries * one_residual_bytes) / gib
    else:
        checkpoint_boundaries_gib = 0.0

    kv_bytes = 0
    for layer_id in model.kv_source_layer_ids:
        ratio = max(1, model.compress_ratios[layer_id])
        kv_bytes += seq * 528 + math.ceil(seq / ratio) * 288
    idx_bytes = (
        len(model.index_source_layer_ids) * local_tokens * model.index_topk * 4
        if train.train_attn
        else 0
    )
    kv_and_indices_gib = (kv_bytes + idx_bytes) / gib

    segment_recompute_gib = (
        ((2 * seg_layers - 1) * one_residual_bytes) / gib if train.train_attn else 0.0
    )
    moe_bwd_gib = (
        (
            4.0
            * float(moe_chunk)
            * float(model.num_experts_per_tok)
            * float(model.hidden_size)
            * 2.0
        )
        / gib
        if train.train_attn
        else 0.0
    )
    ce_chunk_gib = (float(ce_chunk) * float(model.vocab_size // w) * 4.0 * 2.0) / gib
    base_runtime_gib = 4.5 - (
        (4.0 * 8_192.0 * float(model.num_experts_per_tok) * float(model.hidden_size) * 2.0) / gib
        + (4_096.0 * float(model.vocab_size // 8) * 8.0) / gib
    )
    chunk_scratch_gib = max(0.5, base_runtime_gib) + moe_bwd_gib + ce_chunk_gib
    workspace_gib = segment_recompute_gib + chunk_scratch_gib
    return (
        local_tokens,
        dense_weights_gib,
        routed_experts_gib,
        engram_gib,
        lora_and_optim_gib,
        checkpoint_boundaries_gib,
        kv_and_indices_gib,
        workspace_gib,
    )


def resolve_execution_plan(
    model: DeepSeekV41Config,
    train: TrainConfig,
    *,
    seq_len: int | None = None,
) -> tuple[bool, int, int, int]:
    """Resolve `(use_spill, eff_seg_layers, eff_moe_chunk, eff_ce_chunk)` for `seq_len`.

    When `spill_boundaries == '1'`, or when `spill_boundaries == 'auto'` with `engram_on_disk`
    active and in-RAM segment boundaries would leave `< 8.0 GiB` headroom (e.g. >110K..256K on
    4 Sparks), enables lossless NVMe boundary spilling and tightens segment/chunk sizes.
    """
    train.validate(model)
    seq = train.max_seq_len if seq_len is None else seq_len
    if seq < 1 or seq > model.max_position_embeddings:
        raise ValueError(
            f"seq_len={seq} must be within [1, {model.max_position_embeddings}]"
        )
    if not train.train_attn or train.spill_boundaries == "0":
        return False, train.checkpoint_segment_layers, train.moe_chunk_tokens, train.ce_chunk_tokens

    base_parts = _compute_plan_components_gib(
        model,
        train,
        seq=seq,
        use_spill=False,
        seg_layers=train.checkpoint_segment_layers,
        moe_chunk=train.moe_chunk_tokens,
        ce_chunk=train.ce_chunk_tokens,
    )
    base_total = sum(base_parts[1:])
    need_auto_spill = (
        train.spill_boundaries == "auto"
        and train.engram_on_disk
        and (train.available_gib_per_node - base_total < 8.0)
    )
    if train.spill_boundaries == "1" or need_auto_spill:
        # 1-layer segments perform the exact same 80 Attention + 80 MoE forwards as 2-layer
        # segments while eliminating layer_entries[0] residency (~10.4 GiB at Engram layer 14).
        eff_seg = 1
        eff_moe = min(train.moe_chunk_tokens, 4_096)
        eff_ce = min(train.ce_chunk_tokens, 2_048)
        return True, eff_seg, eff_moe, eff_ce

    return False, train.checkpoint_segment_layers, train.moe_chunk_tokens, train.ce_chunk_tokens


def estimate_memory_gib(
    model: DeepSeekV41Config,
    train: TrainConfig,
    *,
    seq_len: int | None = None,
) -> MemoryEstimate:
    """Estimate per-rank peak unified memory (GiB) under EP=W, SP=W, VP=W."""
    seq = train.max_seq_len if seq_len is None else seq_len
    use_spill, eff_seg, eff_moe, eff_ce = resolve_execution_plan(model, train, seq_len=seq)
    (
        local_tokens,
        dense_weights_gib,
        routed_experts_gib,
        engram_gib,
        lora_and_optim_gib,
        checkpoint_boundaries_gib,
        kv_and_indices_gib,
        workspace_gib,
    ) = _compute_plan_components_gib(
        model,
        train,
        seq=seq,
        use_spill=use_spill,
        seg_layers=eff_seg,
        moe_chunk=eff_moe,
        ce_chunk=eff_ce,
    )
    total_gib = (
        dense_weights_gib
        + routed_experts_gib
        + engram_gib
        + lora_and_optim_gib
        + checkpoint_boundaries_gib
        + kv_and_indices_gib
        + workspace_gib
    )
    return MemoryEstimate(
        world_size=train.world_size,
        seq_len=seq,
        local_tokens=local_tokens,
        dense_weights_gib=dense_weights_gib,
        routed_experts_gib=routed_experts_gib,
        engram_gib=engram_gib,
        lora_and_optim_gib=lora_and_optim_gib,
        checkpoint_boundaries_gib=checkpoint_boundaries_gib,
        kv_and_indices_gib=kv_and_indices_gib,
        workspace_gib=workspace_gib,
        total_gib=total_gib,
        available_gib=train.available_gib_per_node,
    )
