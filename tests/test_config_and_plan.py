"""Tests for DeepSeek-V4.1-Flash-1017 config, EP=8 alignment, and 256K memory plan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dsv41_train.cli import main as cli_main
from dsv41_train.config import DeepSeekV41Config, TrainConfig, estimate_memory_gib


def test_default_config_matches_1017_dimensions() -> None:
    cfg = DeepSeekV41Config()
    assert cfg.num_hidden_layers == 40
    assert cfg.hidden_size == 5120
    assert cfg.n_routed_experts == 384
    assert cfg.moe_intermediate_size == 2304
    assert cfg.vocab_size == 129280
    assert cfg.hc_mult == 4
    assert cfg.kv_source_layer_ids == (2, 8, 14, 20)
    assert cfg.engram_layer_ids == (1, 14)
    cfg.validate_ep_alignment(8)
    cfg.validate_ep_alignment(4)


def test_from_hf_dict_and_from_model_dir(tmp_path: Path) -> None:
    hf_raw = {
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "max_position_embeddings": 1048576,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "routed_scaling_factor": 1.5,
            "sliding_window": 128,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_n_heads": 8,
            "engram_head_dim": 256,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_raw), encoding="utf-8")
    loaded = DeepSeekV41Config.from_model_dir(tmp_path)
    assert loaded == DeepSeekV41Config()

    with pytest.raises(FileNotFoundError):
        DeepSeekV41Config.from_model_dir(tmp_path / "missing")


def test_alignment_refuses_non_divisible_world_sizes() -> None:
    cfg = DeepSeekV41Config()
    for bad in (0, 3, 5, 6, 7):
        with pytest.raises(ValueError):
            cfg.validate_ep_alignment(bad)


def test_256k_memory_plan_fits_8_sparks_under_112g_cap_and_refuses_4_sparks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DSV41_ENGRAM_ON_DISK", raising=False)
    monkeypatch.delenv("DSV41_SPILL_BOUNDARIES", raising=False)
    cfg = DeepSeekV41Config()
    est8 = estimate_memory_gib(cfg, TrainConfig(world_size=8), seq_len=243_042)
    assert est8.available_gib == 112.0
    assert est8.fits is True
    assert est8.total_gib < 100.0
    assert est8.headroom_gib >= 15.0
    assert 23.0 <= est8.engram_gib <= 24.5
    # 36,741,120 LoRA params * 16 B (FP32 LoRA + FP32 master + AdamW m, v) ~= 0.55 GiB
    assert 0.52 <= est8.lora_and_optim_gib <= 0.58

    est4 = estimate_memory_gib(cfg, TrainConfig(world_size=4), seq_len=243_042)
    assert est4.fits is False
    assert est4.total_gib > est4.available_gib


def test_train_config_and_seq_len_validation() -> None:
    cfg = DeepSeekV41Config()
    with pytest.raises(ValueError, match="train_mlp"):
        TrainConfig(train_mlp=True).validate(cfg)
    with pytest.raises(ValueError, match="train_attn"):
        TrainConfig(train_attn=False, train_unembed=False).validate(cfg)
    with pytest.raises(ValueError, match="checkpoint_segment_layers"):
        TrainConfig(checkpoint_segment_layers=3).validate(cfg)
    with pytest.raises(ValueError, match="learning_rate"):
        TrainConfig(learning_rate=0.0).validate(cfg)
    with pytest.raises(ValueError, match="max_seq_len"):
        TrainConfig(max_seq_len=0).validate(cfg)
    with pytest.raises(ValueError, match="seq_len"):
        estimate_memory_gib(cfg, TrainConfig(), seq_len=0)
    with pytest.raises(ValueError, match="seq_len"):
        estimate_memory_gib(cfg, TrainConfig(), seq_len=cfg.max_position_embeddings + 1)


def test_cli_plan_exit_codes_and_model_dir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DSV41_ENGRAM_ON_DISK", raising=False)
    monkeypatch.delenv("DSV41_SPILL_BOUNDARIES", raising=False)
    assert cli_main(["plan", "--world-size", "8", "--seq-len", "243042"]) == 0
    out8 = json.loads(capsys.readouterr().out)
    assert out8["lora_target_tensors"] == 121
    assert out8["lora_adapter_tensors"] == 242
    assert out8["memory_plan"]["available_gib"] == 112.0

    assert cli_main(["plan", "--world-size", "4", "--seq-len", "243042"]) == 2
    capsys.readouterr()

    # With --model-dir containing config.json + index
    hf_raw = {
        "text_config": {
            "vocab_size": 129280, "hidden_size": 5120, "moe_intermediate_size": 2304,
            "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 1,
            "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024,
            "o_groups": 8, "max_position_embeddings": 1048576, "n_routed_experts": 384,
            "n_shared_experts": 1, "num_experts_per_tok": 6, "routed_scaling_factor": 1.5,
            "sliding_window": 128, "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
            "candidate_source_layer_id": 20, "candidate_topk_blocks": 2048, "candidate_block_size": 8,
            "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "engram_layer_ids": [1, 14], "engram_num_embeddings": [384006168, 384016682],
            "engram_n_heads": 8, "engram_head_dim": 256,
        },
        "quantization_config": {"weight_block_size": [32, 32], "quant_method": "fp8", "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_raw), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"head.weight": "s0.safetensors", "embed.weight": "s0.safetensors"}}),
        encoding="utf-8",
    )
    assert cli_main(["plan", "--model-dir", str(tmp_path), "--world-size", "8"]) == 0
    out_dir = json.loads(capsys.readouterr().out)
    assert out_dir["rank0_load_plan"]["loaded_keys"] == 2
