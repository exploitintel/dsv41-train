"""Unit and distributed parity tests for lossless training speedups:
- `dequant_mxfp8_block32_bf16` and `linear_grouped_quant_or_bf16` forward/backward parity
- `moe_layer_forward` cached routed output (`cached_routed_out` / `return_routed`) gradient parity
- Monotonic-position `indexer_topk_select` fast bound parity
- Adaptive full-layer cache (`adaptive_checkpointing=True`) and segment-cached (`False`) LoRA gradient parity
- 2-rank distributed Gloo (`SP=2, EP=2, VP=2`) parity with coalesced EP collectives
- Causal trailing-zero `loss_weights` trimming parity and malformed-tail rejection
"""

from __future__ import annotations

import socket

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from dsv41_train.kernels.moe_mxfp4_grouped import (  # noqa: E402
    build_expert_offsets,
    get_packed_layer_experts,
    pack_local_experts_in_place,
)
from dsv41_train.model import DeepSeekV41Model  # noqa: E402
from dsv41_train.ops.attention import indexer_topk_select  # noqa: E402
from dsv41_train.ops.moe import ep_routed_experts_forward, moe_layer_forward  # noqa: E402
from dsv41_train.quant import (  # noqa: E402
    dequant_mxfp8_block32,
    dequant_mxfp8_block32_bf16,
    linear_grouped_quant_or_bf16,
    linear_quant_or_bf16,
)
from tests.test_backward_m3 import _cross_segment_cfg, _init_nonzero_lora  # noqa: E402
from tests.test_forward_m2 import (  # noqa: E402
    _make_mxfp8,
    _make_tiny_weights,
    _shard_weights_for_rank,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_dequant_mxfp8_bf16_and_grouped_linear_parity() -> None:
    import math

    torch.manual_seed(17)
    gen = torch.Generator().manual_seed(17)
    for rows, cols in ((128, 256), (37, 65)):
        w_fp8 = (torch.randn((rows, cols), generator=gen) * 0.2).to(torch.float8_e4m3fn)
        s_u8 = torch.randint(120, 132, (math.ceil(rows / 32), math.ceil(cols / 32)), generator=gen, dtype=torch.uint8)
        s_u8[0, 0] = 0  # subnormal UE8M0
        ref = dequant_mxfp8_block32(w_fp8, s_u8).to(torch.bfloat16)
        got = dequant_mxfp8_block32_bf16(w_fp8, s_u8)
        assert torch.equal(got, ref)

    # NaN exponent 0xFF propagates NaN identically
    w_nan, s_nan = _make_mxfp8(32, 32, gen)
    s_nan[0, 0] = 255
    assert torch.isnan(dequant_mxfp8_block32_bf16(w_nan, s_nan)).all()

    # Grouped MXFP8 linear forward + backward vs per-group linear_quant_or_bf16
    groups = 8
    n_g = 64
    k_g = 128
    t = 11
    w_fp8, s_u8 = _make_mxfp8(groups * n_g, k_g, gen)
    x1 = torch.randn((t, groups, k_g), dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn((t, groups * n_g), dtype=torch.bfloat16)

    y_grouped = linear_grouped_quant_or_bf16(x1, w_fp8, s_u8, groups=groups)
    y_grouped.backward(dy)

    parts = []
    for g in range(groups):
        r0, r1 = g * n_g, (g + 1) * n_g
        parts.append(linear_quant_or_bf16(x2[:, g, :], w_fp8[r0:r1], s_u8[r0 // 32 : r1 // 32]))
    y_ref = torch.cat(parts, dim=-1)
    y_ref.backward(dy)

    assert torch.allclose(y_grouped.float(), y_ref.float(), atol=1e-2, rtol=1e-2)
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=1e-2, rtol=1e-2)

    # Grouped BF16 (scale=None) forward + backward parity
    w_bf16 = torch.randn((groups * n_g, k_g), dtype=torch.bfloat16)
    xb1 = torch.randn((t, groups, k_g), dtype=torch.bfloat16, requires_grad=True)
    xb2 = xb1.detach().clone().requires_grad_(True)
    yb_g = linear_grouped_quant_or_bf16(xb1, w_bf16, None, groups=groups)
    yb_g.backward(dy)
    yb_r = torch.cat(
        [linear_quant_or_bf16(xb2[:, g, :], w_bf16[g * n_g : (g + 1) * n_g], None) for g in range(groups)],
        dim=-1,
    )
    yb_r.backward(dy)
    assert torch.allclose(yb_g.float(), yb_r.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(xb1.grad.float(), xb2.grad.float(), atol=1e-2, rtol=1e-2)


def test_moe_cached_routed_out_matches_uncached_forward_and_backward() -> None:
    cfg = _cross_segment_cfg()
    weights = _make_tiny_weights(cfg, seed=21)
    torch.manual_seed(22)
    x0 = torch.randn((9, cfg.hidden_size), dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    x_ref = x0.clone().requires_grad_(True)
    y_ref = moe_layer_forward(0, x_ref, weights, cfg, rank=0, world_size=1, chunk_tokens=4)
    y_ref.backward(dy)

    with torch.no_grad():
        y_ng, y_routed_ng = moe_layer_forward(
            0, x0, weights, cfg, rank=0, world_size=1, chunk_tokens=4, return_routed=True
        )
        y_ng_cached = moe_layer_forward(
            0, x0, weights, cfg, rank=0, world_size=1, chunk_tokens=4, cached_routed_out=y_routed_ng
        )
    assert torch.equal(y_ng, y_ref.detach())
    assert torch.equal(y_ng_cached, y_ref.detach())

    x_cached = x0.clone().requires_grad_(True)
    y_cached = moe_layer_forward(
        0, x_cached, weights, cfg, rank=0, world_size=1, chunk_tokens=4, cached_routed_out=y_routed_ng
    )
    y_cached.backward(dy)
    assert torch.equal(y_cached.detach(), y_ref.detach())
    assert x_cached.grad is not None and x_ref.grad is not None
    assert torch.equal(x_cached.grad, x_ref.grad)

    # Guard checks: mismatched cached_out rejected; build_expert_offsets rejects out-of-bounds expert IDs.
    with pytest.raises(ValueError, match="cached_out"):
        ep_routed_experts_forward(
            x0,
            torch.zeros((9, 2), dtype=torch.int64),
            torch.ones((9, 2), dtype=torch.float32),
            layer_id=0,
            weights=weights,
            cfg=cfg,
            rank=0,
            world_size=1,
            cached_out=torch.zeros((8, cfg.hidden_size), dtype=torch.bfloat16),
        )
    offs = build_expert_offsets(torch.tensor([0, 2, 2, 3]), experts_per_rank=4)
    assert offs.tolist() == [0, 1, 1, 3, 4]
    with pytest.raises(ValueError, match="experts_per_rank"):
        build_expert_offsets(torch.tensor([0, 4]), experts_per_rank=4)
    # Non-CUDA weights gracefully no-op in pack_local_experts_in_place and return None from get_packed_layer_experts.
    assert (
        pack_local_experts_in_place(
            weights,
            num_hidden_layers=cfg.num_hidden_layers,
            expert_start=0,
            experts_per_rank=cfg.n_routed_experts,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
        )
        == 0
    )
    assert get_packed_layer_experts(weights, 0, expert_start=0, experts_per_rank=4) is None


def test_indexer_monotonic_pos_bound_bit_identical() -> None:
    torch.manual_seed(33)
    t_local = 20
    t_comp = 18
    q = torch.randn((t_local, 4, 64), dtype=torch.bfloat16)
    w = torch.randn((t_local, 4), dtype=torch.bfloat16)
    k = torch.randn((t_comp, 64), dtype=torch.bfloat16)
    sp_start = 8
    full_len = 25
    pos = torch.arange(sp_start, sp_start + t_local, dtype=torch.int64).clamp(max=full_len - 1)

    idx_ref, cand_ref = indexer_topk_select(
        q,
        w,
        k,
        pos,
        compress_ratio=2,
        top_k=4,
        candidate_block_size=2,
        emit_candidate_blocks=4,
        query_chunk=6,
        key_chunk=4,
    )
    idx_fast, cand_fast = indexer_topk_select(
        q,
        w,
        k,
        pos,
        compress_ratio=2,
        top_k=4,
        candidate_block_size=2,
        emit_candidate_blocks=4,
        query_chunk=6,
        key_chunk=4,
        monotonic_pos_start=sp_start,
        monotonic_pos_cap=full_len - 1,
    )
    assert torch.equal(idx_fast, idx_ref)
    assert cand_fast is not None and cand_ref is not None
    assert torch.equal(cand_fast, cand_ref)


def test_adaptive_and_segment_checkpointing_and_trailing_zero_trim_match_uncheckpointed() -> None:
    cfg = _cross_segment_cfg()
    weights = _make_tiny_weights(cfg, seed=77)
    torch.manual_seed(78)

    # Sequence of length 16 where active targets end at index 10 (both odd/even boundary + trailing zeros).
    ids_full = torch.randint(0, cfg.vocab_size, (16,), dtype=torch.int64)
    lw_full = torch.zeros((16,), dtype=torch.float32)
    lw_full[3:11] = 1.0  # trailing positions 11..15 have exact 0.0 weight

    # Reference: uncheckpointed forward_loss().backward() on untrimmed slice vs trimmed full
    lora_ref = _init_nonzero_lora(cfg, seed=91)
    model_ref = DeepSeekV41Model(cfg, weights, lora=lora_ref, allow_synthetic_engram=True)
    nll_ref, sum_ref, w_ref = model_ref.forward_loss(ids_full[:11], lw_full[:11])
    nll_ref.backward()

    # Test all 3 cache tiers explicitly:
    # - Tier 1: full_layer_cache (adaptive=True, full_max=32)
    # - Tier 2: cache_all_y_routed + seg_boundaries (adaptive=True, full_max=2, routed_max=32)
    # - Tier 3: seg_boundaries + top/replay y_routed (adaptive=False, seg=2 and seg=1)
    cases = (
        (True, 2, 32, 32),
        (True, 2, 2, 32),
        (False, 2, 8192, 20480),
        (False, 1, 8192, 20480),
    )
    for adaptive, seg_layers, full_max, routed_max in cases:
        lora_got = _init_nonzero_lora(cfg, seed=91)
        model_got = DeepSeekV41Model(cfg, weights, lora=lora_got, allow_synthetic_engram=True)
        nll_got, sum_got, w_got = model_got.forward_backward_loss(
            ids_full,
            lw_full,
            checkpoint_segment_layers=seg_layers,
            adaptive_checkpointing=adaptive,
            full_cache_max_t_local=full_max,
            routed_cache_max_t_local=routed_max,
        )
        assert abs(float(nll_got.item()) - float(nll_ref.item())) < 1e-5
        assert abs(sum_got - sum_ref) < 1e-4
        assert w_got == w_ref
        for key in lora_ref.pairs:
            p_r = lora_ref.pairs[key]
            p_g = lora_got.pairs[key]
            assert p_g.lora_a.grad is not None and p_r.lora_a.grad is not None
            assert p_g.lora_b.grad is not None and p_r.lora_b.grad is not None
            assert torch.allclose(p_g.lora_a.grad, p_r.lora_a.grad, atol=2e-3, rtol=2e-2), (
                f"mismatch on {key}.lora_A (adaptive={adaptive}, seg={seg_layers}, full_max={full_max})"
            )
            assert torch.allclose(p_g.lora_b.grad, p_r.lora_b.grad, atol=2e-3, rtol=2e-2), (
                f"mismatch on {key}.lora_B (adaptive={adaptive}, seg={seg_layers}, full_max={full_max})"
            )

    # Malformed negative / NaN / wrong-length / 0-D inputs must fail fast with ValueError.
    with pytest.raises(ValueError, match="length"):
        model_ref.forward_backward_loss(ids_full, lw_full[:5], checkpoint_segment_layers=2)
    with pytest.raises(ValueError, match="1D"):
        model_ref.forward_backward_loss(ids_full, torch.tensor(1.0), checkpoint_segment_layers=2)

    # Malformed negative / NaN trailing weights must NOT be trimmed away silently.
    lw_neg = lw_full.clone()
    lw_neg[14] = -0.5
    with pytest.raises(ValueError, match="negative"):
        model_ref.forward_loss(ids_full, lw_neg)

    lw_nan = lw_full.clone()
    lw_nan[15] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        model_ref.forward_backward_loss(ids_full, lw_nan, checkpoint_segment_layers=2)


def _dist_worker_speedups(
    rank: int,
    world_size: int,
    port: int,
    adaptive: bool,
    ids: torch.Tensor,
    lw: torch.Tensor,
    result_queue: mp.SimpleQueue,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = _cross_segment_cfg()
        full_weights = _make_tiny_weights(cfg, seed=105)
        rank_weights = _shard_weights_for_rank(full_weights, cfg, rank=rank, world_size=world_size)
        lora = _init_nonzero_lora(cfg, vp_rank=rank, vp_world_size=world_size, seed=205)
        model = DeepSeekV41Model(
            cfg,
            rank_weights,
            rank=rank,
            world_size=world_size,
            lora=lora,
            allow_synthetic_engram=True,
            moe_chunk_tokens=3,  # exercises multi-chunk + multi-wave coalesced EP collectives
            ce_chunk_tokens=4,
        )
        nll, _, _ = model.forward_backward_loss(
            ids,
            lw,
            checkpoint_segment_layers=2,
            adaptive_checkpointing=adaptive,
        )
        lora.sync_grads(world_size)
        exported = lora.export_peft_state_dict()
        grads = {}
        for k, pair in lora.pairs.items():
            assert pair.lora_a.grad is not None and pair.lora_b.grad is not None
            ga = pair.lora_a.grad.detach().float().cpu()
            gb_local = pair.lora_b.grad.detach().float()
            if k == "head.weight":
                parts = [torch.empty_like(gb_local) for _ in range(world_size)]
                dist.all_gather(parts, gb_local.contiguous())
                gb = torch.cat(parts, dim=0).cpu()
            else:
                gb = gb_local.cpu()
            grads[k] = (ga, gb)
        if rank == 0:
            result_queue.put((float(nll.item()), grads, len(exported)))
    finally:
        dist.destroy_process_group()


def test_distributed_2rank_adaptive_and_coalesced_ep_match_single_rank() -> None:
    cfg = _cross_segment_cfg()
    full_weights = _make_tiny_weights(cfg, seed=105)
    torch.manual_seed(106)
    ids = torch.randint(0, cfg.vocab_size, (15,), dtype=torch.int64)
    lw = torch.zeros((15,), dtype=torch.float32)
    lw[2:12] = 1.0  # includes trailing zeros across SP rank boundary

    lora_1 = _init_nonzero_lora(cfg, vp_rank=0, vp_world_size=1, seed=205)
    model_1 = DeepSeekV41Model(cfg, full_weights, lora=lora_1, allow_synthetic_engram=True)
    nll_1, _, _ = model_1.forward_loss(ids, lw)
    nll_1.backward()

    ctx_mp = mp.get_context("spawn")
    for adaptive in (True, False):
        port = _free_port()
        q = ctx_mp.Queue()
        procs = [
            ctx_mp.Process(
                target=_dist_worker_speedups,
                args=(r, 2, port, adaptive, ids, lw, q),
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        nll_2, grads_2, n_exported = q.get(timeout=60)
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0

        assert n_exported == 26
        assert abs(nll_2 - float(nll_1.item())) < 2e-3
        for k, pair_1 in lora_1.pairs.items():
            ga_2, gb_2 = grads_2[k]
            assert pair_1.lora_a.grad is not None and pair_1.lora_b.grad is not None
            assert torch.allclose(ga_2, pair_1.lora_a.grad.float(), atol=5e-3, rtol=3e-2), (
                f"2-rank mismatch on {k}.lora_A (adaptive={adaptive})"
            )
            assert torch.allclose(gb_2, pair_1.lora_b.grad.float(), atol=5e-3, rtol=3e-2), (
                f"2-rank mismatch on {k}.lora_B (adaptive={adaptive})"
            )


def test_1214_and_1017_provenance_and_peft_defaults(tmp_path, monkeypatch) -> None:
    import hashlib
    import json

    from dsv41_train.dataset import DatasetReport, verify_dataset_integrity
    from dsv41_train.peft_io import build_peft_adapter_config, infer_base_model_name

    monkeypatch.delenv("DSV41_MODEL_NAME", raising=False)
    assert infer_base_model_name(None) == "DeepSeek-V4.1-Flash-1214"
    assert infer_base_model_name("/model") == "DeepSeek-V4.1-Flash-1214"
    assert infer_base_model_name("/var/tmp/models/DeepSeek-V4.1-Flash-1017") == "DeepSeek-V4.1-Flash-1017"
    monkeypatch.setenv("DSV41_MODEL_NAME", "DeepSeek-V4.1-Flash-1214")
    assert infer_base_model_name("/model") == "DeepSeek-V4.1-Flash-1214"

    cfg = _cross_segment_cfg()
    lora = _init_nonzero_lora(cfg, seed=7)
    peft_cfg = build_peft_adapter_config(lora)
    assert peft_cfg["base_model_name_or_path"] == "DeepSeek-V4.1-Flash-1214"

    train_p = tmp_path / "ds.train.jsonl"
    val_p = tmp_path / "ds.val.jsonl"
    train_p.write_text('{"messages": []}\n', encoding="utf-8")
    val_p.write_text('{"messages": []}\n', encoding="utf-8")
    sha_train = hashlib.sha256(train_p.read_bytes()).hexdigest()
    sha_val = hashlib.sha256(val_p.read_bytes()).hexdigest()

    for model_id in (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144",
    ):
        raw = {
            "model": model_id,
            "renderer": "deepseekv4_1",
            "max_len": 262144,
            "rendering": {
                "model": model_id,
                "renderer": "deepseekv4_1",
                "preserve_thinking": True,
                "has_extension_property": True,
            },
            "files_sha256": {
                "train": sha_train,
                "val": sha_val,
            },
        }
        rep_p = tmp_path / "ds.report.json"
        rep_p.write_text(json.dumps(raw), encoding="utf-8")
        verify_dataset_integrity(DatasetReport(path=rep_p, raw=raw), "ds")

    bad_raw = dict(raw)
    bad_raw["model"] = "Qwen/Qwen3-32B"
    bad_raw["rendering"] = dict(raw["rendering"], model="Qwen/Qwen3-32B")
    with pytest.raises(ValueError, match="target prefix"):
        verify_dataset_integrity(DatasetReport(path=rep_p, raw=bad_raw), "ds")
