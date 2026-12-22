"""Gate 2: gradient parity check (segment-checkpointed backward vs uncheckpointed reference)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from .config import DeepSeekV41Config
from .fabric import DistContext, barrier
from .loader import load_rank_weights
from .model import DeepSeekV41Model, LoRAAdapter


def _grad_metrics(a: Any, b: Any) -> tuple[float, float]:
    """Return `(cosine_similarity, max_abs_diff)` between two FP32 tensors."""
    import torch

    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    max_diff = float((af - bf).abs().max().item()) if af.numel() > 0 else 0.0
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    if na == 0.0 and nb == 0.0:
        return 1.0, max_diff
    if na == 0.0 or nb == 0.0:
        return 0.0, max_diff
    cos = float(torch.dot(af, bf).item() / (na * nb))
    return cos, max_diff


def run_gate2(
    ctx: DistContext,
    *,
    model_dir: str | Path,
    seq_len: int = 128,
    checkpoint_segment_layers: int = 4,
    adaptive_checkpointing: bool = True,
    backend: str = "torch_ref",
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    min_cosine: float = 0.995,
    max_rel_l2: float = 0.05,
    allow_synthetic_engram: bool = False,
) -> dict[str, Any]:
    """Verify LoRA gradient parity between segment-checkpointed backward and uncheckpointed backward.

    Initializes non-zero LoRA A and B (so every layer receives non-trivial gradients on both A and B),
    runs uncheckpointed `forward_loss().backward()` and segment-checkpointed `forward_backward_loss()`,
    syncs grads across ranks, and checks finiteness + cosine similarity across all LoRA tensors.
    """
    import torch

    cfg = DeepSeekV41Config.from_model_dir(model_dir)
    cfg.validate_ep_alignment(ctx.world_size)

    loaded = load_rank_weights(model_dir, ctx.rank, ctx.world_size, cfg, device=ctx.device)
    barrier(ctx)

    # Deterministic token sequence identical across ranks (generate on CPU, then move to ctx.device).
    gen = torch.Generator(device="cpu").manual_seed(2026)
    ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64).to(device=ctx.device)
    lw = torch.ones((seq_len,), dtype=torch.float32, device=ctx.device)
    lw[0] = 0.0

    def _make_nonzero_lora() -> LoRAAdapter:
        adapter = LoRAAdapter(
            cfg,
            rank=lora_rank,
            alpha=lora_alpha,
            vp_rank=ctx.rank,
            vp_world_size=ctx.world_size,
            device=ctx.device,
            seed=101,
        )
        # Non-zero B so both A and B get non-zero gradients on step 0.
        gb = torch.Generator(device="cpu").manual_seed(202)
        with torch.no_grad():
            for ckpt_key, pair in adapter.pairs.items():
                if ckpt_key == "head.weight":
                    full_b = torch.randn((cfg.vocab_size, lora_rank), generator=gb) * 0.01
                    v_shard = cfg.vocab_size // ctx.world_size
                    local_b = full_b[ctx.rank * v_shard : (ctx.rank + 1) * v_shard]
                    pair.lora_b.copy_(local_b.to(device=ctx.device, dtype=pair.lora_b.dtype))
                else:
                    b_init = torch.randn(pair.lora_b.shape, generator=gb) * 0.01
                    pair.lora_b.copy_(b_init.to(device=ctx.device, dtype=pair.lora_b.dtype))
        return adapter

    t0 = time.monotonic()

    # 1. Uncheckpointed backward reference (single-threaded autograd guarantees deterministic collective order on CUDA).
    lora_ref = _make_nonzero_lora()
    model_ref = DeepSeekV41Model(
        cfg,
        loaded.tensors,
        rank=ctx.rank,
        world_size=ctx.world_size,
        lora=lora_ref,
        backend=backend,
        model_dir=model_dir,
        allow_synthetic_engram=allow_synthetic_engram,
    )
    nll_ref, _, _ = model_ref.forward_loss(ids, lw)
    with torch.autograd.set_multithreading_enabled(False):
        nll_ref.backward()
    lora_ref.sync_grads(ctx.world_size)
    ref_grads = {
        k: (
            p.lora_a.grad.detach().float().cpu() if p.lora_a.grad is not None else None,
            p.lora_b.grad.detach().float().cpu() if p.lora_b.grad is not None else None,
        )
        for k, p in lora_ref.pairs.items()
    }
    del model_ref, lora_ref

    # 2. Checkpointed backward parity:
    # Verify 4-layer segment checkpointing (`segment`), NVMe-spilled 1-layer boundaries (`spilled`),
    # and adaptive full-layer caching (`adaptive`) against the same uncheckpointed reference.
    modes_to_check: list[tuple[str, bool, str]] = [("segment", False, "0"), ("spilled", False, "1")]
    if adaptive_checkpointing:
        modes_to_check.append(("adaptive", True, "0"))
    failures: list[str] = []
    worst_cos = 1.0
    worst_diff = 0.0
    worst_rel_l2 = 0.0
    checked_tensors = 0
    nll_ref_f = float(nll_ref.detach().item())
    nll_ckpt_f = float("nan")
    nll_diff = 0.0

    for mode_tag, mode_adaptive, mode_spill in modes_to_check:
        lora_ckpt = _make_nonzero_lora()
        model_ckpt = DeepSeekV41Model(
            cfg,
            loaded.tensors,
            rank=ctx.rank,
            world_size=ctx.world_size,
            lora=lora_ckpt,
            backend=backend,
            model_dir=model_dir,
            allow_synthetic_engram=allow_synthetic_engram,
        )
        nll_ckpt, _, _ = model_ckpt.forward_backward_loss(
            ids,
            lw,
            checkpoint_segment_layers=checkpoint_segment_layers,
            adaptive_checkpointing=mode_adaptive,
            spill_boundaries=mode_spill,
        )
        lora_ckpt.sync_grads(ctx.world_size)

        cur_nll = float(nll_ckpt.item())
        nll_ckpt_f = cur_nll
        if not (math.isfinite(nll_ref_f) and math.isfinite(cur_nll)):
            nll_diff = float("nan")
            failures.append(f"[{mode_tag}] non-finite loss: ckpt={cur_nll!r}, ref={nll_ref_f!r}")
        else:
            cur_diff = abs(cur_nll - nll_ref_f)
            nll_diff = max(nll_diff, cur_diff) if math.isfinite(nll_diff) else cur_diff
            if cur_diff > 1e-4:
                failures.append(f"[{mode_tag}] loss mismatch ckpt={cur_nll:.6f} vs ref={nll_ref_f:.6f}")

        mode_checked = 0
        for ckpt_key, pair in lora_ckpt.pairs.items():
            ref_a, ref_b = ref_grads[ckpt_key]
            for suffix, got_g, ref_g in (("lora_A", pair.lora_a.grad, ref_a), ("lora_B", pair.lora_b.grad, ref_b)):
                mode_checked += 1
                if got_g is None:
                    failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} grad is None")
                    continue
                if ref_g is None:
                    failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} ref grad is None")
                    continue
                gf = got_g.detach().float().cpu()
                rf = ref_g.detach().float().cpu()
                if not torch.isfinite(rf).all():
                    failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} ref grad has non-finite values")
                    continue
                if not torch.isfinite(gf).all():
                    failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} has non-finite grad")
                    continue
                cos, max_d = _grad_metrics(gf, rf)
                ref_norm = float(rf.norm().item())
                diff_norm = float((gf - rf).norm().item())
                rel_l2 = diff_norm / ref_norm if ref_norm > 1e-6 else (0.0 if diff_norm == 0.0 else float("inf"))
                if math.isfinite(cos):
                    worst_cos = min(worst_cos, cos)
                if math.isfinite(max_d):
                    worst_diff = max(worst_diff, max_d)
                if ref_norm > 1e-6 and math.isfinite(rel_l2):
                    worst_rel_l2 = max(worst_rel_l2, rel_l2)
                if not math.isfinite(cos) or cos < min_cosine:
                    failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} cosine {cos:.6f} < {min_cosine}")
                if ref_norm > 1e-6:
                    if not math.isfinite(rel_l2) or rel_l2 > max_rel_l2:
                        failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} rel_l2 {rel_l2:.6f} > {max_rel_l2}")
                elif not math.isfinite(max_d) or max_d > 1e-4:
                    failures.append(f"[{mode_tag}] {ckpt_key}.{suffix} small-ref max_abs_diff {max_d:.6f} > 1e-4")
        checked_tensors = mode_checked
        del model_ckpt, lora_ckpt

    barrier(ctx)
    elapsed = time.monotonic() - t0
    del loaded
    return {
        "gate": "gate2",
        "rank": ctx.rank,
        "world_size": ctx.world_size,
        "backend": backend,
        "seq_len": seq_len,
        "checkpoint_segment_layers": checkpoint_segment_layers,
        "adaptive_checkpointing": adaptive_checkpointing,
        "checked_lora_tensors": checked_tensors,
        "nll_ref": round(nll_ref_f, 6) if math.isfinite(nll_ref_f) else None,
        "nll_ckpt": round(nll_ckpt_f, 6) if math.isfinite(nll_ckpt_f) else None,
        "nll_diff": nll_diff if math.isfinite(nll_diff) else None,
        "min_cosine": round(worst_cos, 6) if math.isfinite(worst_cos) else None,
        "max_abs_diff": worst_diff if math.isfinite(worst_diff) else None,
        "max_rel_l2": round(worst_rel_l2, 6) if math.isfinite(worst_rel_l2) else None,
        "elapsed_s": round(elapsed, 2),
        "failures": failures,
        "verdict": "pass" if not failures else "fail",
    }
