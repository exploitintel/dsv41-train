"""Comprehensive M4 tests: flat PEFT export matching merge_ds1017_v3.py, linear LR schedule,
single-rank training convergence, bit-exact checkpoint resume, and real 2-rank distributed training.
"""

from __future__ import annotations

import json
import math
import os
import socket
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from dsv41_train.config import DeepSeekV41Config, TrainConfig  # noqa: E402
from dsv41_train.fabric import DistContext  # noqa: E402
from dsv41_train.loader import read_safetensors_header  # noqa: E402
from dsv41_train.model import LoRAAdapter  # noqa: E402
from dsv41_train.peft_io import (  # noqa: E402
    export_peft_adapter,
    load_safetensors_file,
)
from dsv41_train.trainer import linear_lr_for_step, run_training  # noqa: E402
from tests.test_backward_m3 import (  # noqa: E402
    _cross_segment_cfg,
    _write_synthetic_checkpoint,
)


def _merge_ds1017_v3_map_keys(akeys: list[str]) -> dict[str, str]:
    """Exact target mapping logic copied verbatim from merge_ds1017_v3.py:29-39."""
    targets: dict[str, str] = {}
    for k in akeys:
        assert ".default." not in k, f"unexpected .default. infix in {k}"
        mod = k.rsplit(".lora_", 1)[0]
        if mod.endswith(".self_attn.wq_a") or mod.endswith(".self_attn.wkv") or mod.endswith(".self_attn.wo_b"):
            layer = mod.split(".layers.")[1].split(".")[0]
            proj = mod.rsplit(".", 1)[1]
            targets[f"layers.{layer}.attn.{proj}.weight"] = mod
        elif mod == "base_model.model.model.lm_head":
            targets["head.weight"] = mod
        else:
            raise AssertionError(f"unmapped adapter module: {mod}")
    return targets


def test_peft_export_matches_merge_ds1017_v3_contract(tmp_path: Path) -> None:
    """Exported PEFT config + safetensors must map 100% cleanly through merge_ds1017_v3.py's exact parser."""
    # Full 40-layer 1017 target set (rank=2 to keep test instant while checking all 121 targets / 242 tensors!).
    cfg_40 = DeepSeekV41Config(
        hidden_size=64,
        q_lora_rank=32,
        head_dim=32,
        o_lora_rank=16,
        o_groups=2,
        vocab_size=64,
        num_hidden_layers=40,
    )
    lora = LoRAAdapter(cfg_40, rank=2, alpha=4.0, vp_rank=0, vp_world_size=1, seed=7)
    with torch.no_grad():
        lora.pairs["head.weight"].lora_b.fill_(0.25)

    out_dir = export_peft_adapter(lora, tmp_path / "peft_out", rank=0)
    cfg_json = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert int(cfg_json["r"]) == 2
    assert float(cfg_json["lora_alpha"]) == 4.0
    assert cfg_json["peft_type"] == "LORA"

    st_path = out_dir / "adapter_model.safetensors"
    _data_start, hdr = read_safetensors_header(st_path)
    akeys = [k for k in hdr if k != "__metadata__"]
    assert len(akeys) == 242
    mapped = _merge_ds1017_v3_map_keys(akeys)
    assert len(mapped) == 121
    assert mapped["head.weight"] == "base_model.model.model.lm_head"
    assert mapped["layers.39.attn.wo_b.weight"] == "base_model.model.model.layers.39.self_attn.wo_b"

    loaded = load_safetensors_file(st_path)
    assert len(loaded) == 242
    assert loaded["base_model.model.model.lm_head.lora_B.weight"].dtype == torch.float32
    assert torch.allclose(
        loaded["base_model.model.model.lm_head.lora_B.weight"],
        torch.full((64, 2), 0.25),
    )


def _write_synthetic_token_dataset(tmp_path: Path, vocab_size: int) -> tuple[Path, Path]:
    gen = torch.Generator().manual_seed(909)
    train_path = tmp_path / "train.tokens.jsonl"
    val_path = tmp_path / "val.tokens.jsonl"
    # Repeat a structured pattern so LoRA can quickly reduce NLL in 4 steps!
    base_pattern = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49]
    train_lines = []
    for i in range(4):
        seq = [(tok + i) % vocab_size for tok in base_pattern]
        lw = [0.0, 0.0, 0.0] + [1.0] * (len(seq) - 3)
        train_lines.append(json.dumps({"ids": seq, "loss_weights": lw}))
    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")

    val_seq = [(tok + 1) % vocab_size for tok in base_pattern]
    val_lw = [0.0, 0.0, 0.0] + [1.0] * (len(val_seq) - 3)
    val_path.write_text(json.dumps({"ids": val_seq, "loss_weights": val_lw}) + "\n", encoding="utf-8")
    return train_path, val_path


def test_linear_lr_schedule_and_single_rank_training_decreases_loss(tmp_path: Path) -> None:
    assert linear_lr_for_step(0, 10, 1e-4) == pytest.approx(1e-4)
    assert linear_lr_for_step(5, 10, 1e-4) == pytest.approx(5e-5)
    assert linear_lr_for_step(10, 10, 1e-4) == pytest.approx(0.0)
    assert linear_lr_for_step(0, 10, 1e-4, warmup_steps=2) == pytest.approx(5e-5)
    assert linear_lr_for_step(1, 10, 1e-4, warmup_steps=2) == pytest.approx(1e-4)

    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model"
    _write_synthetic_checkpoint(model_dir, cfg, seed=51)
    train_jsonl, val_jsonl = _write_synthetic_token_dataset(tmp_path, cfg.vocab_size)

    tcfg = TrainConfig(
        world_size=1,
        max_seq_len=64,
        lora_rank=4,
        lora_alpha=8.0,
        batch_size=2,
        epochs=2,
        learning_rate=5e-3,
        lr_schedule="linear",
        checkpoint_segment_layers=2,
        seed=12,
    )
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")
    run_dir = tmp_path / "run_single"
    summary = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=run_dir,
        train_cfg=tcfg,
        train_tokens_jsonl=train_jsonl,
        val_tokens_jsonl=val_jsonl,
        backend="torch_ref",
        eval_every=2,
        save_every=2,
        check_memory_plan=False,
    )
    assert summary["status"] == "completed"
    assert summary["total_steps"] == 4
    assert summary["skipped_steps"] == 0

    lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["step"] == 0 and "test/nll" in lines[0]
    step_recs = [r for r in lines if r["step"] > 0]
    assert len(step_recs) == 4
    assert step_recs[0]["learning_rate"] > step_recs[-1]["learning_rate"]
    # Loss must strictly decrease across steps.
    assert step_recs[-1]["train_mean_nll"] < step_recs[0]["train_mean_nll"]
    assert summary["final_val_nll"] < summary["step0_val_nll"]

    # Both intermediate checkpoint and final export must be merge_ds1017_v3-compatible.
    for ckpt in (run_dir / "checkpoints" / "step-000002", run_dir / "checkpoints" / "final"):
        assert (ckpt / "adapter_config.json").is_file()
        assert (ckpt / "adapter_model.safetensors").is_file()
        sd = load_safetensors_file(ckpt / "adapter_model.safetensors")
        assert len(_merge_ds1017_v3_map_keys(list(sd.keys()))) == 13


def test_checkpoint_resume_matches_uninterrupted_training_bit_for_bit(tmp_path: Path) -> None:
    """2 steps -> checkpoint -> resume 2 steps must match 4 uninterrupted steps bit-for-bit."""
    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model"
    _write_synthetic_checkpoint(model_dir, cfg, seed=61)
    train_jsonl, val_jsonl = _write_synthetic_token_dataset(tmp_path, cfg.vocab_size)

    tcfg = TrainConfig(
        world_size=1,
        max_seq_len=64,
        lora_rank=4,
        lora_alpha=8.0,
        batch_size=2,
        epochs=2,
        learning_rate=3e-3,
        lr_schedule="linear",
        checkpoint_segment_layers=2,
        seed=99,
    )
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")

    # 1. Straight 4-step run
    straight_dir = tmp_path / "straight"
    s_straight = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=straight_dir,
        train_cfg=tcfg,
        train_tokens_jsonl=train_jsonl,
        val_tokens_jsonl=val_jsonl,
        backend="torch_ref",
        eval_every=4,
        save_every=0,
        check_memory_plan=False,
    )

    # 2. Split run: 2 steps -> save -> resume steps 3..4
    split_dir = tmp_path / "split"
    run_training(
        ctx,
        model_dir=model_dir,
        output_dir=split_dir,
        train_cfg=tcfg,
        train_tokens_jsonl=train_jsonl,
        val_tokens_jsonl=val_jsonl,
        backend="torch_ref",
        eval_every=0,
        save_every=2,
        max_steps=2,
        check_memory_plan=False,
    )
    # Note: max_steps=2 saved final checkpoint at step 2; resume from checkpoints/final for full 4 steps!
    s_resumed = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=split_dir / "resumed",
        train_cfg=tcfg,
        train_tokens_jsonl=train_jsonl,
        val_tokens_jsonl=val_jsonl,
        resume_from=split_dir / "checkpoints" / "final",
        backend="torch_ref",
        eval_every=4,
        save_every=0,
        check_memory_plan=False,
    )

    assert s_resumed["start_step"] == 2
    assert s_resumed["final_train_mean_nll"] == s_straight["final_train_mean_nll"]
    assert s_resumed["final_val_nll"] == s_straight["final_val_nll"]

    sd_a = load_safetensors_file(straight_dir / "checkpoints" / "final" / "adapter_model.safetensors")
    sd_b = load_safetensors_file(split_dir / "resumed" / "checkpoints" / "final" / "adapter_model.safetensors")
    assert set(sd_a.keys()) == set(sd_b.keys())
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"resume mismatch on {k}"

    # Guard: resuming from step 2 with max_steps=1 must be refused rather than overwriting final.
    with pytest.raises(ValueError, match="exceeds target total_steps"):
        run_training(
            ctx,
            model_dir=model_dir,
            output_dir=split_dir / "bad_resume",
            train_cfg=tcfg,
            train_tokens_jsonl=train_jsonl,
            val_tokens_jsonl=val_jsonl,
            resume_from=split_dir / "checkpoints" / "final",
            backend="torch_ref",
            max_steps=1,
            check_memory_plan=False,
        )

    # Guard: resuming from step 2 with mismatched seed/loss_weighting must be refused.
    bad_seed_cfg = TrainConfig(
        world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
        batch_size=2, epochs=2, learning_rate=3e-3, checkpoint_segment_layers=2, seed=123,
    )
    with pytest.raises(ValueError, match="resume hyperparameter mismatch"):
        run_training(
            ctx,
            model_dir=model_dir,
            output_dir=split_dir / "bad_seed_resume",
            train_cfg=bad_seed_cfg,
            train_tokens_jsonl=train_jsonl,
            val_tokens_jsonl=val_jsonl,
            resume_from=split_dir / "checkpoints" / "final",
            backend="torch_ref",
            check_memory_plan=False,
        )

    # Guard: max_seq_len=1 refused by TrainConfig.validate; partial final batch included via ceiling.
    with pytest.raises(ValueError, match="max_seq_len"):
        TrainConfig(world_size=1, max_seq_len=1, checkpoint_segment_layers=2).validate(cfg)

    tcfg_partial = TrainConfig(
        world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
        batch_size=3, epochs=1, learning_rate=1e-3, checkpoint_segment_layers=2, seed=1,
    )
    s_part = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=tmp_path / "partial",
        train_cfg=tcfg_partial,
        train_tokens_jsonl=train_jsonl,
        val_tokens_jsonl=val_jsonl,
        backend="torch_ref",
        eval_every=0,
        save_every=0,
        check_memory_plan=False,
    )
    assert s_part["total_steps"] == 2  # ceil(4 / 3) = 2 matching smoke-test


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_train_worker(
    rank: int,
    world_size: int,
    port: int,
    model_dir: str,
    train_jsonl: str,
    val_jsonl: str,
    out_dir: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ctx = DistContext(rank=rank, local_rank=0, world_size=world_size, backend="gloo", device="cpu")
        tcfg = TrainConfig(
            world_size=world_size,
            max_seq_len=64,
            lora_rank=4,
            lora_alpha=8.0,
            batch_size=2,
            epochs=1,
            learning_rate=5e-4,
            lr_schedule="linear",
            checkpoint_segment_layers=2,
            seed=7,
        )
        res = run_training(
            ctx,
            model_dir=model_dir,
            output_dir=out_dir,
            train_cfg=tcfg,
            train_tokens_jsonl=train_jsonl,
            val_tokens_jsonl=val_jsonl,
            backend="torch_ref",
            eval_every=2,
            save_every=0,
            check_memory_plan=False,
        )
        if rank == 0:
            (Path(out_dir) / "summary.json").write_text(json.dumps(res), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_2rank_distributed_training_and_peft_export_match_single_rank(tmp_path: Path) -> None:
    """Real 2-rank Gloo distributed training (SP=2, EP=2, VP=2) matches single-rank loss and PEFT export."""
    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model"
    _write_synthetic_checkpoint(model_dir, cfg, seed=71)
    train_jsonl, val_jsonl = _write_synthetic_token_dataset(tmp_path, cfg.vocab_size)

    # Single-rank baseline
    ctx1 = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")
    tcfg1 = TrainConfig(
        world_size=1,
        max_seq_len=64,
        lora_rank=4,
        lora_alpha=8.0,
        batch_size=2,
        epochs=1,
        learning_rate=5e-4,
        lr_schedule="linear",
        checkpoint_segment_layers=2,
        seed=7,
    )
    single_dir = tmp_path / "single"
    s1 = run_training(
        ctx1,
        model_dir=model_dir,
        output_dir=single_dir,
        train_cfg=tcfg1,
        train_tokens_jsonl=train_jsonl,
        val_tokens_jsonl=val_jsonl,
        backend="torch_ref",
        eval_every=2,
        save_every=0,
        check_memory_plan=False,
    )

    # 2-rank distributed run
    dist_dir = tmp_path / "dist2"
    port = _free_port()
    mp.spawn(
        _gloo_train_worker,
        args=(2, port, str(model_dir), str(train_jsonl), str(val_jsonl), str(dist_dir)),
        nprocs=2,
        join=True,
    )
    s2 = json.loads((dist_dir / "summary.json").read_text(encoding="utf-8"))

    # Step 1 train NLL must match tightly; step 2 can shift by ~1e-3 on discrete MoE/indexer tie-flips.
    m1 = [json.loads(l) for l in (single_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    m2 = [json.loads(l) for l in (dist_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert abs(m2[1]["train_mean_nll"] - m1[1]["train_mean_nll"]) < 1e-4
    assert abs(s2["final_train_mean_nll"] - s1["final_train_mean_nll"]) < 2e-3
    # Discrete MoE/indexer top-k tie-flips on a 10-token val row can shift val NLL by ~0.01 even at 1e-5 weight diff.
    assert abs(s2["final_val_nll"] - s1["final_val_nll"]) < 2e-2

    sd1 = load_safetensors_file(single_dir / "checkpoints" / "final" / "adapter_model.safetensors")
    sd2 = load_safetensors_file(dist_dir / "checkpoints" / "final" / "adapter_model.safetensors")
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1:
        mean_d = float((sd1[k] - sd2[k]).abs().mean().item())
        max_d = float((sd1[k] - sd2[k]).abs().max().item())
        assert mean_d < 2e-5 and max_d < 2e-3, f"distributed adapter {k}: mean={mean_d}, max={max_d}"


def test_loss_weighting_example_vs_token_and_fp64_grad_norm_and_unembed_only(tmp_path: Path) -> None:
    """Verify example-equal vs token-weighted NLL, FP64 grad-norm overflow safety, and train_attn=False."""
    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model_lw"
    _write_synthetic_checkpoint(model_dir, cfg, seed=71)

    # Row 0: 1 loss token; Row 1: 9 loss tokens (9x spread).
    rows = [
        {"ids": [1, 2, 3, 4], "loss_weights": [0.0, 0.0, 0.0, 1.0]},
        {"ids": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14], "loss_weights": [0.0] + [1.0] * 9},
    ]
    tr_path = tmp_path / "tr.jsonl"
    tr_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")

    # Example-weighted vs token-weighted must produce distinct step-1 NLLs and adapters on unequal lengths.
    s_ex = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=tmp_path / "ex",
        train_cfg=TrainConfig(
            world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
            batch_size=2, epochs=1, learning_rate=1e-3, loss_weighting="example",
            checkpoint_segment_layers=2, seed=0,
        ),
        train_tokens_jsonl=tr_path,
        val_tokens_jsonl=tr_path,
        backend="torch_ref",
        eval_every=0,
        save_every=0,
        check_memory_plan=False,
    )
    s_tok = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=tmp_path / "tok",
        train_cfg=TrainConfig(
            world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
            batch_size=2, epochs=1, learning_rate=1e-3, loss_weighting="token",
            checkpoint_segment_layers=2, seed=0,
        ),
        train_tokens_jsonl=tr_path,
        val_tokens_jsonl=tr_path,
        backend="torch_ref",
        eval_every=0,
        save_every=0,
        check_memory_plan=False,
    )
    assert s_ex["step0_val_nll"] != s_tok["step0_val_nll"]
    assert s_ex["final_train_mean_nll"] != s_tok["final_train_mean_nll"]

    # train_attn=False, train_unembed=True short-circuits Phase 3 and trains head.weight cleanly.
    s_unembed = run_training(
        ctx,
        model_dir=model_dir,
        output_dir=tmp_path / "unembed_only",
        train_cfg=TrainConfig(
            world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
            train_attn=False, train_unembed=True,
            batch_size=2, epochs=1, learning_rate=1e-3, loss_weighting="example",
            checkpoint_segment_layers=2, seed=0,
        ),
        train_tokens_jsonl=tr_path,
        backend="torch_ref",
        eval_every=0,
        save_every=0,
        check_memory_plan=False,
    )
    assert s_unembed["skipped_steps"] == 0
    sd_u = load_safetensors_file(tmp_path / "unembed_only" / "checkpoints" / "final" / "adapter_model.safetensors")
    assert set(sd_u.keys()) == {
        "base_model.model.model.lm_head.lora_A.weight",
        "base_model.model.model.lm_head.lora_B.weight",
    }
    assert float(sd_u["base_model.model.model.lm_head.lora_B.weight"].abs().max().item()) > 0.0

    # FP64 grad-norm must handle large finite FP32 grads (>1.84e19) without overflowing to inf/0-clip.
    lora = LoRAAdapter(cfg, rank=4, alpha=8.0, train_attn=False, train_unembed=True, seed=0)
    masters = [p.detach().float().clone() for p in lora.parameters()]
    for p in lora.parameters():
        p.grad = torch.full_like(p, 1e25)
    gnorm, missing, non_finite = lora.copy_and_clip_grads_to_master(masters, world_size=1, max_grad_norm=1.0)
    assert math.isfinite(gnorm) and gnorm > 1e25
    assert missing == 0 and non_finite == 0
    # Clipped global norm must be ~1.0 (NOT zeroed by inf clip_coef!).
    clipped_sq = sum(float(m.grad.double().square().sum().item()) for m in masters if m.grad is not None)
    assert abs(math.sqrt(clipped_sq) - 1.0) < 1e-3
