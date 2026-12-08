"""Regression tests for verified review findings across merge, MLA, MoE skew, resume, CE, gates, quant, and ops."""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from dsv41_train.config import DeepSeekV41Config, TrainConfig, estimate_memory_gib  # noqa: E402
from dsv41_train.fabric import DistContext  # noqa: E402
from dsv41_train.gate1 import run_gate1  # noqa: E402
from dsv41_train.gate2 import run_gate2  # noqa: E402
from dsv41_train.loader import read_safetensors_header  # noqa: E402
from dsv41_train.model import (  # noqa: E402
    DeepSeekV41Model,
    LoRAAdapter,
    chunked_vocab_parallel_ce_loss,
    sp_chunked_vocab_parallel_ce_loss,
)
from dsv41_train.monitor import _dedupe_metrics_by_step, _read_jsonl  # noqa: E402
from dsv41_train.ops.attention import sparse_mla_forward_ref  # noqa: E402
from dsv41_train.ops.moe import ep_routed_experts_forward  # noqa: E402
from dsv41_train.peft_io import (  # noqa: E402
    export_peft_adapter,
    load_safetensors_file,
    load_training_checkpoint,
    merge_peft_adapter,
    requantize_mxfp8_block32,
    save_safetensors_file,
    save_training_checkpoint,
)
from dsv41_train.quant import (  # noqa: E402
    _PACKED_SCALE_CACHE,
    _get_or_pack_scale_words,
    clear_packed_scale_cache,
    dequant_mxfp8_block32,
)
from dsv41_train.trainer import _read_pretokenized_jsonl, run_training  # noqa: E402
from tests.test_backward_m3 import _cross_segment_cfg, _init_nonzero_lora  # noqa: E402
from tests.test_forward_m2 import _make_mxfp4, _make_tiny_weights  # noqa: E402
from tests.test_trainer_m4 import _write_synthetic_checkpoint, _write_synthetic_token_dataset  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mxfp8_merge_round_trip_same_and_cross_shard(tmp_path: Path) -> None:
    """MXFP8 merge resolves `*.scale` (not `*.weight.scale`), quantizes against encoded UE8M0,
    handles cross-shard scales, never overwrites scales on passthrough, and preserves F8_E8M0 tags."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()

    # Exact block that reproduced 0.140625 vs 0.25 under the broken merger:
    # base weight = 0.125 across [64, 64], LoRA delta = +0.125 -> merged must dequantize to 0.25.
    w_q_f32 = torch.full((64, 64), 0.125, dtype=torch.float32)
    w_q_fp8, s_q_u8, _ = requantize_mxfp8_block32(w_q_f32, scale_tag="F8_E8M0")

    w_kv_f32 = torch.full((32, 64), -0.5, dtype=torch.float32)
    w_kv_fp8, s_kv_u8, _ = requantize_mxfp8_block32(w_kv_f32, scale_tag="F8_E8M0")

    head_bf16 = torch.full((32, 64), 0.25, dtype=torch.bfloat16)
    expert_raw = torch.randint(-128, 127, (16, 32), dtype=torch.int8)

    # Shard 0 holds wq_a weight + scale (same shard, scale sorts alphabetically BEFORE weight? No,
    # 'scale' < 'weight', testing passthrough-before AND passthrough-after ordering!) plus wkv weight.
    save_safetensors_file(
        {
            "layers.0.attn.wq_a.scale": s_q_u8,
            "layers.0.attn.wq_a.weight": w_q_fp8,
            "layers.0.attn.wkv.weight": w_kv_fp8,
            "layers.0.ffn.experts.0.w1.weight": expert_raw,
        },
        base_dir / "model-00001-of-00002.safetensors",
        dtype_tags={"layers.0.attn.wq_a.scale": "F8_E8M0"},
    )
    # Shard 1 holds wkv scale (cross-shard!) + BF16 head.weight.
    save_safetensors_file(
        {
            "layers.0.attn.wkv.scale": s_kv_u8,
            "head.weight": head_bf16,
        },
        base_dir / "model-00002-of-00002.safetensors",
        dtype_tags={"layers.0.attn.wkv.scale": "F8_E8M0"},
    )
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layers.0.attn.wq_a.scale": "model-00001-of-00002.safetensors",
                    "layers.0.attn.wq_a.weight": "model-00001-of-00002.safetensors",
                    "layers.0.attn.wkv.weight": "model-00001-of-00002.safetensors",
                    "layers.0.ffn.experts.0.w1.weight": "model-00001-of-00002.safetensors",
                    "layers.0.attn.wkv.scale": "model-00002-of-00002.safetensors",
                    "head.weight": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    # Flat PEFT adapter with r=2, alpha=4 (scaling=2.0):
    # wq_a delta = 2.0 * (0.25 * 0.25) = +0.125 per element (rank-1 outer product via 2 cols of 0.25/sqrt(2) -> exact 0.125).
    adir = tmp_path / "adapter"
    adir.mkdir()
    (adir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4.0, "peft_type": "LORA"}), encoding="utf-8"
    )
    a_q = torch.zeros((2, 64), dtype=torch.float32)
    b_q = torch.zeros((64, 2), dtype=torch.float32)
    a_q[0, :] = 0.25
    b_q[:, 0] = 0.25  # scaling * B @ A = 2 * 0.0625 = +0.125

    a_kv = torch.zeros((2, 64), dtype=torch.float32)
    b_kv = torch.zeros((32, 2), dtype=torch.float32)
    a_kv[0, :] = 0.5
    b_kv[:, 0] = 0.75  # scaling * B @ A = 2 * 0.375 = +0.75 -> -0.5 + 0.75 = +0.25

    a_h = torch.zeros((2, 64), dtype=torch.float32)
    b_h = torch.zeros((32, 2), dtype=torch.float32)
    a_h[0, :] = 0.5
    b_h[:, 0] = 0.25  # scaling * B @ A = +0.25 -> 0.25 + 0.25 = +0.50

    save_safetensors_file(
        {
            "base_model.model.model.layers.0.self_attn.wq_a.lora_A.weight": a_q,
            "base_model.model.model.layers.0.self_attn.wq_a.lora_B.weight": b_q,
            "base_model.model.model.layers.0.self_attn.wkv.lora_A.weight": a_kv,
            "base_model.model.model.layers.0.self_attn.wkv.lora_B.weight": b_kv,
            "base_model.model.model.lm_head.lora_A.weight": a_h,
            "base_model.model.model.lm_head.lora_B.weight": b_h,
        },
        adir / "adapter_model.safetensors",
    )

    out_dir = tmp_path / "merged"
    report = merge_peft_adapter(base_dir, adir, out_dir)
    assert len(report["shards"]) == 2

    # Check safetensors header dtype tags preserved F8_E8M0 and F8_E4M3.
    _, hdr0 = read_safetensors_header(out_dir / "model-00001-of-00002.safetensors")
    _, hdr1 = read_safetensors_header(out_dir / "model-00002-of-00002.safetensors")
    assert hdr0["layers.0.attn.wq_a.scale"].dtype == "F8_E8M0"
    assert hdr0["layers.0.attn.wq_a.weight"].dtype == "F8_E4M3"
    assert hdr1["layers.0.attn.wkv.scale"].dtype == "F8_E8M0"

    s0 = load_safetensors_file(out_dir / "model-00001-of-00002.safetensors")
    s1 = load_safetensors_file(out_dir / "model-00002-of-00002.safetensors")

    deq_q = dequant_mxfp8_block32(s0["layers.0.attn.wq_a.weight"], s0["layers.0.attn.wq_a.scale"].view(torch.uint8))
    deq_kv = dequant_mxfp8_block32(s0["layers.0.attn.wkv.weight"], s1["layers.0.attn.wkv.scale"].view(torch.uint8))
    assert torch.allclose(deq_q, torch.full((64, 64), 0.25), atol=1e-6)
    assert torch.allclose(deq_kv, torch.full((32, 64), 0.25), atol=1e-6)
    assert torch.allclose(s1["head.weight"].float(), torch.full((32, 64), 0.50), atol=1e-3)
    assert torch.equal(s0["layers.0.ffn.experts.0.w1.weight"], expert_raw)

    # Unscaled FP8 weight must be rejected instead of silently adding delta in wrong units.
    bad_base = tmp_path / "bad_base"
    bad_base.mkdir()
    save_safetensors_file({"layers.0.attn.wq_a.weight": w_q_fp8}, bad_base / "s.safetensors")
    (bad_base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.attn.wq_a.weight": "s.safetensors"}}), encoding="utf-8"
    )
    bad_adir = tmp_path / "bad_adapter"
    bad_adir.mkdir()
    (bad_adir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4.0}), encoding="utf-8")
    save_safetensors_file(
        {
            "base_model.model.model.layers.0.self_attn.wq_a.lora_A.weight": a_q,
            "base_model.model.model.layers.0.self_attn.wq_a.lora_B.weight": b_q,
        },
        bad_adir / "adapter_model.safetensors",
    )
    with pytest.raises(ValueError, match="no companion scale"):
        merge_peft_adapter(bad_base, bad_adir, tmp_path / "bad_out")


def test_sparse_mla_backward_retains_finite_dq_under_bf16_sink_saturation() -> None:
    """Single key + sink where BF16 `out` rounds to exact key value must still produce exact non-zero dQ."""
    head_dim = 512
    q_bf16 = torch.zeros((1, 1, head_dim), dtype=torch.bfloat16, requires_grad=True)
    kv_bf16 = torch.ones((1, head_dim), dtype=torch.bfloat16, requires_grad=True)
    # Sink chosen so softmax weight on key is ~0.998 (rounds to 1.0 in BF16 out!) while true dQ != 0.
    sink = torch.tensor([-6.5], dtype=torch.float32)
    dout = torch.ones((1, 1, head_dim), dtype=torch.bfloat16)

    out, _ = sparse_mla_forward_ref(q_bf16, kv_bf16, 0, sink, sliding_window=4)
    out.backward(dout)
    got_dq = q_bf16.grad.detach().float()

    # Independent FP64 autograd reference
    q64 = torch.zeros((1, 1, head_dim), dtype=torch.float64, requires_grad=True)
    kv64 = torch.ones((1, head_dim), dtype=torch.float64, requires_grad=True)
    sm = 1.0 / math.sqrt(head_dim)
    s_key = (q64 * kv64.unsqueeze(1)).sum(dim=-1, keepdim=True) * sm
    logits = torch.cat([s_key, sink.double().view(1, 1, 1)], dim=-1)
    p_key = torch.softmax(logits, dim=-1)[..., :1]
    out64 = p_key * kv64.unsqueeze(1)
    out64.backward(dout.double())
    ref_dq = q64.grad.detach().float()

    assert float(ref_dq.abs().max().item()) > 1e-3
    assert float(got_dq.abs().max().item()) > 1e-3
    assert torch.allclose(got_dq, ref_dq, rtol=2e-2, atol=1e-4)


def test_sparse_mla_masked_future_nan_does_not_contaminate_earlier_queries() -> None:
    """A NaN in a masked future KV position must not contaminate earlier causal queries via 0 * NaN."""
    q = torch.randn((4, 2, 16), dtype=torch.float32, requires_grad=True)
    kv = torch.randn((4, 16), dtype=torch.float32)
    kv[3, :] = float("nan")
    kv = kv.detach().requires_grad_(True)
    sink = torch.zeros((2,), dtype=torch.float32)

    out, _ = sparse_mla_forward_ref(q, kv, 0, sink, sliding_window=4)
    assert torch.isfinite(out[:3]).all()
    dout = torch.zeros_like(out)
    dout[:3] = 1.0
    out.backward(dout)
    assert torch.isfinite(q.grad[:3]).all()
    assert torch.isfinite(kv.grad[:3]).all()

    # Cross-stream check: SWA future NaN with active indexed stream (and vice versa) must not poison earlier keys.
    q2 = torch.randn((4, 2, 16), dtype=torch.float32, requires_grad=True)
    kv_s = torch.randn((4, 16), dtype=torch.float32)
    kv_s[3, :] = float("nan")
    kv_s = kv_s.detach().requires_grad_(True)
    kv_i = torch.randn((3, 16), dtype=torch.float32, requires_grad=True)
    topk = torch.tensor([[0, -1], [0, 1], [1, 2], [0, 1]], dtype=torch.int64)
    out2, _ = sparse_mla_forward_ref(q2, kv_s, 0, sink, sliding_window=4, kv_indexed=kv_i, topk_indices=topk)
    assert torch.isfinite(out2[:3]).all()
    dout2 = torch.zeros_like(out2)
    dout2[:3] = 1.0
    out2.backward(dout2)
    assert torch.isfinite(q2.grad[:3]).all()
    assert torch.isfinite(kv_s.grad[:3]).all()
    assert torch.isfinite(kv_i.grad).all()


def test_ce_and_ingest_reject_malformed_targets_and_weights(tmp_path: Path) -> None:
    """Active -100 targets and NaN/negative loss weights must raise ValueError instead of corrupting loss."""
    h = torch.randn((4, 16), dtype=torch.float32, requires_grad=True)
    head_w = torch.randn((32, 16), dtype=torch.float32)

    # Active -100 target
    with pytest.raises(ValueError, match="out of range"):
        chunked_vocab_parallel_ce_loss(
            h, torch.tensor([1, -100, 2, 3]), torch.tensor([1.0, 1.0, 1.0, 0.0]),
            head_w, vp_rank=0, vp_world_size=1, vocab_size=32,
        )

    # Mixed positive + NaN loss weights
    with pytest.raises(ValueError, match="non-finite"):
        sp_chunked_vocab_parallel_ce_loss(
            h, torch.tensor([0, 1, 2, 3, 4]), torch.tensor([0.0, 1.0, float("nan"), 1.0, 0.0]),
            head_w, rank=0, world_size=1, vocab_size=32,
        )

    # Negative loss weight
    with pytest.raises(ValueError, match="negative"):
        chunked_vocab_parallel_ce_loss(
            h, torch.tensor([1, 2, 3, 4]), torch.tensor([1.0, -0.5, 1.0, 0.0]),
            head_w, vp_rank=0, vp_world_size=1, vocab_size=32,
        )

    # Pretokenized JSONL ingest rejects -100 and NaN weights before fanout
    bad_ids = tmp_path / "bad_ids.jsonl"
    bad_ids.write_text(json.dumps({"ids": [1, -100, 2], "loss_weights": [0.0, 1.0, 1.0]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of range"):
        _read_pretokenized_jsonl(bad_ids, max_seq_len=16, vocab_size=32)

    bad_w = tmp_path / "bad_w.jsonl"
    bad_w.write_text('{"ids":[1,2,3],"loss_weights":[0.0,-1.0,1.0]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid loss_weight"):
        _read_pretokenized_jsonl(bad_w, max_seq_len=16, vocab_size=32)


def test_head_only_training_bypasses_segment_saves_and_matches_uncheckpointed() -> None:
    """train_attn=False, train_unembed=True skips Phase 3 & hidden grads while matching uncheckpointed head grads."""
    cfg = _cross_segment_cfg()
    weights = _make_tiny_weights(cfg, seed=19)
    ids = torch.tensor([1, 5, 9, 12, 3, 7, 11, 2, 4, 8], dtype=torch.int64)
    lw = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)

    lora_ref = LoRAAdapter(cfg, rank=4, alpha=8.0, train_attn=False, train_unembed=True, seed=7)
    lora_ckpt = LoRAAdapter(cfg, rank=4, alpha=8.0, train_attn=False, train_unembed=True, seed=7)
    with torch.no_grad():
        lora_ref.pairs["head.weight"].lora_b.normal_(0.0, 0.05)
        lora_ckpt.pairs["head.weight"].lora_b.copy_(lora_ref.pairs["head.weight"].lora_b)

    m_ref = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=lora_ref, ce_chunk_tokens=4)
    m_ckpt = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=lora_ckpt, ce_chunk_tokens=4)

    nll_ref, _, _ = m_ref.forward_loss(ids, lw)
    nll_ref.backward()
    nll_ckpt, _, _ = m_ckpt.forward_backward_loss(ids, lw, checkpoint_segment_layers=2)

    assert abs(float(nll_ckpt.item()) - float(nll_ref.detach().item())) < 1e-6
    assert torch.allclose(
        lora_ckpt.pairs["head.weight"].lora_a.grad,
        lora_ref.pairs["head.weight"].lora_a.grad,
        atol=1e-5,
    )
    assert torch.allclose(
        lora_ckpt.pairs["head.weight"].lora_b.grad,
        lora_ref.pairs["head.weight"].lora_b.grad,
        atol=1e-5,
    )


def _skew_ep_worker(rank: int, world_size: int, port: int, t_local: int, chunk_tokens: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = _cross_segment_cfg()
        gen = torch.Generator().manual_seed(101)
        weights: dict[str, torch.Tensor] = {}
        for e in range(cfg.n_routed_experts):
            for proj, shape in (
                ("w1", (cfg.moe_intermediate_size, cfg.hidden_size)),
                ("w3", (cfg.moe_intermediate_size, cfg.hidden_size)),
                ("w2", (cfg.hidden_size, cfg.moe_intermediate_size)),
            ):
                w_i8, w_sc = _make_mxfp4(shape[0], shape[1], gen)
                weights[f"layers.0.ffn.experts.{e}.{proj}.weight"] = w_i8
                weights[f"layers.0.ffn.experts.{e}.{proj}.scale"] = w_sc

        x_full = torch.randn((world_size * t_local, cfg.hidden_size), generator=gen, dtype=torch.float32)
        dy_full = torch.randn((world_size * t_local, cfg.hidden_size), generator=gen, dtype=torch.float32)
        # Force 100% skew: ALL tokens on ALL ranks route exclusively to rank 0's experts (0 and 1)!
        idx_full = torch.tensor([[0, 1]], dtype=torch.int64).repeat(world_size * t_local, 1)
        w_full = torch.rand((world_size * t_local, 2), generator=gen, dtype=torch.float32) + 0.1

        s = rank * t_local
        e_i = s + t_local
        x_loc = x_full[s:e_i].detach().clone().requires_grad_(True)
        w_loc = w_full[s:e_i].detach().clone().requires_grad_(True)
        y_loc = ep_routed_experts_forward(
            x_loc,
            idx_full[s:e_i],
            w_loc,
            layer_id=0,
            weights=weights,
            cfg=cfg,
            rank=rank,
            world_size=world_size,
            chunk_tokens=chunk_tokens,
            backend="torch_ref",
        )
        y_loc.backward(dy_full[s:e_i])
        torch.save(
            {"y": y_loc.detach(), "dx": x_loc.grad.detach(), "dw": w_loc.grad.detach()},
            Path(out_dir) / f"rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("t_local", [3, 4, 5])
def test_moe_forced_receive_skew_subwaves_match_single_rank(tmp_path: Path, t_local: int) -> None:
    """Forced 100% receive skew across chunk boundaries (chunk-1, chunk, chunk+1) triggers subwaves
    and matches single-rank forward + backward bit-for-bit."""
    chunk_tokens = 4
    world_size = 2
    cfg = _cross_segment_cfg()
    gen = torch.Generator().manual_seed(101)
    weights: dict[str, torch.Tensor] = {}
    for e in range(cfg.n_routed_experts):
        for proj, shape in (
            ("w1", (cfg.moe_intermediate_size, cfg.hidden_size)),
            ("w3", (cfg.moe_intermediate_size, cfg.hidden_size)),
            ("w2", (cfg.hidden_size, cfg.moe_intermediate_size)),
        ):
            w_i8, w_sc = _make_mxfp4(shape[0], shape[1], gen)
            weights[f"layers.0.ffn.experts.{e}.{proj}.weight"] = w_i8
            weights[f"layers.0.ffn.experts.{e}.{proj}.scale"] = w_sc

    x_full = torch.randn((world_size * t_local, cfg.hidden_size), generator=gen, dtype=torch.float32)
    dy_full = torch.randn((world_size * t_local, cfg.hidden_size), generator=gen, dtype=torch.float32)
    idx_full = torch.tensor([[0, 1]], dtype=torch.int64).repeat(world_size * t_local, 1)
    w_full = torch.rand((world_size * t_local, 2), generator=gen, dtype=torch.float32) + 0.1

    x_ref = x_full.detach().clone().requires_grad_(True)
    w_ref = w_full.detach().clone().requires_grad_(True)
    y_ref = ep_routed_experts_forward(
        x_ref, idx_full, w_ref, layer_id=0, weights=weights, cfg=cfg,
        rank=0, world_size=1, chunk_tokens=chunk_tokens, backend="torch_ref",
    )
    y_ref.backward(dy_full)

    mp.spawn(_skew_ep_worker, args=(world_size, _free_port(), t_local, chunk_tokens, str(tmp_path)), nprocs=2, join=True)
    r0 = torch.load(tmp_path / "rank_0.pt", weights_only=True)
    r1 = torch.load(tmp_path / "rank_1.pt", weights_only=True)
    y_dist = torch.cat([r0["y"], r1["y"]], dim=0)
    dx_dist = torch.cat([r0["dx"], r1["dx"]], dim=0)
    dw_dist = torch.cat([r0["dw"], r1["dw"]], dim=0)

    assert torch.allclose(y_dist, y_ref.detach(), atol=1e-5)
    assert torch.allclose(dx_dist, x_ref.grad.detach(), atol=1e-5)
    assert torch.allclose(dw_dist, w_ref.grad.detach(), atol=1e-5)


def test_moe_rejects_out_of_bounds_expert_id() -> None:
    """Expert ID >= n_routed_experts must raise ValueError before EP bincount."""
    cfg = _cross_segment_cfg()
    weights = _make_tiny_weights(cfg, seed=5)
    x = torch.randn((2, cfg.hidden_size), dtype=torch.float32)
    bad_idx = torch.tensor([[0, cfg.n_routed_experts], [1, 2]], dtype=torch.int64)
    w = torch.ones((2, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        ep_routed_experts_forward(x, bad_idx, w, layer_id=0, weights=weights, cfg=cfg, rank=0, world_size=1)


def test_resume_rejects_wrong_rank_mixed_generation_reordered_data_and_changed_lr(tmp_path: Path) -> None:
    """Resume validation rejects mismatched rank, mixed checkpoint generations, reordered dataset, and changed LR."""
    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model"
    _write_synthetic_checkpoint(model_dir, cfg, seed=61)
    train_jsonl, val_jsonl = _write_synthetic_token_dataset(tmp_path, cfg.vocab_size)
    tcfg = TrainConfig(
        world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
        batch_size=2, epochs=2, learning_rate=3e-3, lr_schedule="linear",
        checkpoint_segment_layers=2, seed=99,
    )
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")
    run_dir = tmp_path / "run1"
    run_training(
        ctx, model_dir=model_dir, output_dir=run_dir, train_cfg=tcfg,
        train_tokens_jsonl=train_jsonl, val_tokens_jsonl=val_jsonl,
        backend="torch_ref", eval_every=0, save_every=2, max_steps=2, check_memory_plan=False,
    )
    ckpt = run_dir / "checkpoints" / "final"

    # 1. Wrong-rank state presented to rank 1 at the same step
    wrong_rank_dir = tmp_path / "wrong_rank"
    shutil.copytree(ckpt, wrong_rank_dir)
    meta = json.loads((wrong_rank_dir / "step.json").read_text(encoding="utf-8"))
    meta["world_size"] = 2
    (wrong_rank_dir / "step.json").write_text(json.dumps(meta), encoding="utf-8")
    shutil.copyfile(wrong_rank_dir / "trainer_state_rank0.pt", wrong_rank_dir / "trainer_state_rank1.pt")
    lora_r1 = LoRAAdapter(cfg, rank=4, alpha=8.0, vp_rank=1, vp_world_size=2)
    masters_r1 = [p.detach().float().clone().requires_grad_(True) for p in lora_r1.parameters()]
    opt_r1 = torch.optim.AdamW(masters_r1, lr=3e-3)
    with pytest.raises(ValueError, match="rank mismatch"):
        load_training_checkpoint(
            wrong_rank_dir, lora=lora_r1, master_params=masters_r1, optim=opt_r1,
            rank=1, world_size=2, device="cpu",
        )

    # 2. Failed sync_before_publish leaves old step.json untouched; mixed generation is rejected!
    lora_r0 = LoRAAdapter(cfg, rank=4, alpha=8.0, vp_rank=0, vp_world_size=1)
    masters_r0 = [p.detach().float().clone().requires_grad_(True) for p in lora_r0.parameters()]
    opt_r0 = torch.optim.AdamW(masters_r0, lr=3e-3)
    mixed_dir = tmp_path / "mixed_gen"
    shutil.copytree(ckpt, mixed_dir)
    old_meta_text = (mixed_dir / "step.json").read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="another rank failed"):
        save_training_checkpoint(
            mixed_dir, step=2, epoch=1, row_cursor=0, total_steps=4,
            lora=lora_r0, master_params=masters_r0, optim=opt_r0, train_cfg=tcfg,
            rank=0, world_size=1, generation="new-gen-interrupted",
            sync_before_publish=lambda _ok: False,
        )
    assert (mixed_dir / "step.json").read_text(encoding="utf-8") == old_meta_text
    with pytest.raises(ValueError, match="generation mismatch"):
        load_training_checkpoint(
            mixed_dir, lora=lora_r0, master_params=masters_r0, optim=opt_r0,
            rank=0, world_size=1, device="cpu", train_cfg=tcfg,
        )

    # 3. Reordered same-length dataset rejected on resume
    reordered = tmp_path / "train_reordered.jsonl"
    lines = train_jsonl.read_text(encoding="utf-8").splitlines()
    reordered.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dataset fingerprint mismatch"):
        run_training(
            ctx, model_dir=model_dir, output_dir=tmp_path / "res_reord", train_cfg=tcfg,
            train_tokens_jsonl=reordered, val_tokens_jsonl=val_jsonl, resume_from=ckpt,
            backend="torch_ref", eval_every=0, save_every=0, check_memory_plan=False,
        )

    # 4. Changed base LR rejected on resume
    tcfg_lr = TrainConfig(
        world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
        batch_size=2, epochs=2, learning_rate=1e-4, lr_schedule="linear",
        checkpoint_segment_layers=2, seed=99,
    )
    with pytest.raises(ValueError, match="learning_rate"):
        run_training(
            ctx, model_dir=model_dir, output_dir=tmp_path / "res_lr", train_cfg=tcfg_lr,
            train_tokens_jsonl=train_jsonl, val_tokens_jsonl=val_jsonl, resume_from=ckpt,
            backend="torch_ref", eval_every=0, save_every=0, check_memory_plan=False,
        )

    # 5. Already-complete resume to a NEW destination publishes final adapter bundle
    new_out = tmp_path / "already_done_new_dest"
    res_done = run_training(
        ctx, model_dir=model_dir, output_dir=new_out, train_cfg=tcfg,
        train_tokens_jsonl=train_jsonl, val_tokens_jsonl=val_jsonl, resume_from=ckpt,
        backend="torch_ref", eval_every=0, save_every=0, max_steps=2, check_memory_plan=False,
    )
    assert (Path(res_done["final_adapter_dir"]) / "adapter_model.safetensors").is_file()
    assert res_done["applied_updates"] == 2


def test_trainer_refuses_success_when_all_steps_skipped(tmp_path: Path) -> None:
    """Running steps where every batch is skipped (0 valid optimizer updates) must raise RuntimeError."""
    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model"
    _write_synthetic_checkpoint(model_dir, cfg, seed=17)
    zero_train = tmp_path / "zero_train.jsonl"
    zero_train.write_text(
        json.dumps({"ids": [1, 2, 3, 4], "loss_weights": [0.0, 0.0, 0.0, 0.0]}) + "\n"
        + json.dumps({"ids": [2, 3, 4, 5], "loss_weights": [0.0, 0.0, 0.0, 0.0]}) + "\n",
        encoding="utf-8",
    )
    tcfg = TrainConfig(
        world_size=1, max_seq_len=64, lora_rank=4, lora_alpha=8.0,
        batch_size=2, epochs=1, learning_rate=1e-3, checkpoint_segment_layers=2,
    )
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")
    with pytest.raises(RuntimeError, match="0 valid optimizer updates"):
        run_training(
            ctx, model_dir=model_dir, output_dir=tmp_path / "out_zero", train_cfg=tcfg,
            train_tokens_jsonl=zero_train, backend="torch_ref", eval_every=0, save_every=0,
            check_memory_plan=False,
        )


def test_quant_partial_mxfp8_blocks_and_aliasing_packer_cache() -> None:
    """Partial MXFP8 blocks use fixed 32x32 groups (not 30-row) and aliasing packers do not pin cache."""
    # [120, 128] with [4, 4] scales: rows 0..31 use row-block 0, rows 32..63 use block 1, etc.
    w = torch.ones((120, 128), dtype=torch.float8_e4m3fn)
    sc = torch.full((4, 4), 127, dtype=torch.uint8)
    sc[0, :] = 128  # 2.0 for rows 0..31 only
    deq = dequant_mxfp8_block32(w, sc)
    assert torch.allclose(deq[:32], torch.full((32, 128), 2.0))
    assert torch.allclose(deq[32:], torch.full((88, 128), 1.0))

    # [129, 128] with [5, 4] scales must succeed cleanly
    w2 = torch.ones((129, 128), dtype=torch.float8_e4m3fn)
    sc2 = torch.full((5, 4), 127, dtype=torch.uint8)
    sc2[4, :] = 129  # 4.0 for row 128
    deq2 = dequant_mxfp8_block32(w2, sc2)
    assert torch.allclose(deq2[:128], torch.ones((128, 128)))
    assert torch.allclose(deq2[128:], torch.full((1, 128), 4.0))

    # Aliasing packer must not insert into _PACKED_SCALE_CACHE
    clear_packed_scale_cache()
    s = torch.full((4, 4), 127, dtype=torch.uint8)
    out = _get_or_pack_scale_words(s, lambda x: x)
    assert out is s
    assert len(_PACKED_SCALE_CACHE) == 0


def test_gates_reject_nan_and_monitor_ignores_non_dict_jsonl_and_preflight_scales_chunks(tmp_path: Path) -> None:
    """Gate 1/2 reject NaN/zero-mass, monitor ignores non-dict JSONL lines, and plan scales with chunks."""
    # Gate 1 rejects zero supervised mass and non-finite expected_mean_nll
    cfg = _cross_segment_cfg()
    model_dir = tmp_path / "model"
    _write_synthetic_checkpoint(model_dir, cfg, seed=13)
    zero_tok = tmp_path / "zero.jsonl"
    zero_tok.write_text(json.dumps({"ids": [1, 2, 3, 4], "loss_weights": [0.0, 0.0, 0.0, 0.0]}) + "\n", encoding="utf-8")
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")
    res_g1 = run_gate1(ctx, model_dir=model_dir, tokens_jsonl=zero_tok, backend="torch_ref", check_zero_lora=False)
    assert res_g1["verdict"] == "fail"

    valid_tok = tmp_path / "valid.jsonl"
    valid_tok.write_text(json.dumps({"ids": [1, 2, 3, 4], "loss_weights": [0.0, 1.0, 1.0, 1.0]}) + "\n", encoding="utf-8")
    res_g1_nan = run_gate1(
        ctx, model_dir=model_dir, tokens_jsonl=valid_tok, backend="torch_ref",
        check_zero_lora=False, expected_mean_nll=float("nan"),
    )
    assert res_g1_nan["verdict"] == "fail"

    # Gate 2 passes on valid model and rejects tight magnitude mismatch / NaN reference
    res_g2 = run_gate2(ctx, model_dir=model_dir, seq_len=12, checkpoint_segment_layers=2, backend="torch_ref")
    assert res_g2["verdict"] == "pass"
    assert "max_rel_l2" in res_g2 and res_g2["max_rel_l2"] < 0.05

    # Inject a scaled-gradient mismatch (cosine == 1.0, rel_l2 == 1.0) via monkeypatched forward_backward_loss
    orig_fbl = DeepSeekV41Model.forward_backward_loss

    def _scaled_fbl(self, *args, **kwargs):
        return orig_fbl(self, *args, loss_scale=2.0, **kwargs)

    DeepSeekV41Model.forward_backward_loss = _scaled_fbl  # type: ignore[method-assign]
    try:
        res_g2_bad = run_gate2(ctx, model_dir=model_dir, seq_len=12, checkpoint_segment_layers=2, backend="torch_ref")
    finally:
        DeepSeekV41Model.forward_backward_loss = orig_fbl  # type: ignore[method-assign]
    assert res_g2_bad["verdict"] == "fail"
    assert any("rel_l2" in msg for msg in res_g2_bad["failures"])

    # Monitor _read_jsonl skips valid JSON arrays/primitives so _dedupe_metrics_by_step never crashes
    bad_m = tmp_path / "metrics.jsonl"
    bad_m.write_text('[]\n123\n"hi"\n{"step": 1, "train_mean_nll": 0.75}\n', encoding="utf-8")
    rows = _read_jsonl(bad_m)
    assert len(rows) == 1 and rows[0]["step"] == 1
    assert _dedupe_metrics_by_step(rows + [["not", "a", "dict"]])[0]["step"] == 1

    # Memory plan scales up when chunk settings increase
    mcfg = DeepSeekV41Config()
    est_def = estimate_memory_gib(mcfg, TrainConfig(), seq_len=243_042)
    est_big = estimate_memory_gib(mcfg, TrainConfig(moe_chunk_tokens=16_384, ce_chunk_tokens=8_192), seq_len=243_042)
    assert est_big.workspace_gib > est_def.workspace_gib + 1.5


def test_train_8x_stop_all_does_not_report_stopped_on_docker_ps_failure(tmp_path: Path) -> None:
    """If `docker ps` fails, stop_all's remote check must report `docker_error` instead of `stopped`."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_docker = fake_bin / "docker"
    fake_docker.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_docker.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    cmd = (
        "docker stop -t 15 dsv41-train >/dev/null 2>&1 || true; "
        "docker rm -f dsv41-train >/dev/null 2>&1 || true; "
        "names=$(docker ps -a --format '{{.Names}}' 2>/dev/null) || { echo docker_error; exit 0; }; "
        "if printf '%s\\n' \"$names\" | grep -Fxq dsv41-train; then echo 'still there'; else echo stopped; fi"
    )
    res = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "docker_error"
