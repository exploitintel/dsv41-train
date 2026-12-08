"""Gate 1: forward-pass parity check (zero-adapter == base, step-0 NLL over token sequences)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from .config import DeepSeekV41Config
from .fabric import DistContext, barrier
from .loader import load_rank_weights
from .model import DeepSeekV41Model, LoRAAdapter


def _load_and_broadcast_rows(
    ctx: DistContext,
    tokens_jsonl: str | Path,
    *,
    max_rows: int,
    max_seq_len: int,
) -> list[tuple[list[int], list[float]]]:
    """Read `tokens_jsonl` on rank 0 BEFORE weight loading and broadcast to all ranks."""
    import torch.distributed as dist

    rows: list[tuple[list[int], list[float]]] = []
    err_msg: str | None = None
    if ctx.rank == 0:
        try:
            with open(tokens_jsonl, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    ids = obj["ids"][:max_seq_len]
                    if len(ids) < 2:
                        continue
                    weights = obj.get("loss_weights")
                    if weights is None:
                        weights = [0.0] + [1.0] * (len(ids) - 1)
                    else:
                        weights = weights[:max_seq_len]
                    rows.append((ids, weights))
                    if len(rows) >= max_rows:
                        break
            if not rows:
                err_msg = f"no valid rows (len >= 2) found in {tokens_jsonl}"
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

    if ctx.world_size > 1 and dist.is_initialized():
        payload = [rows, err_msg] if ctx.rank == 0 else [None, None]
        dist.broadcast_object_list(payload, src=0)
        rows, err_msg = payload[0], payload[1]

    if err_msg is not None:
        raise RuntimeError(f"failed loading tokens_jsonl {tokens_jsonl}: {err_msg}")
    return rows


def run_gate1(
    ctx: DistContext,
    *,
    model_dir: str | Path,
    tokens_jsonl: str | Path,
    max_rows: int = 4,
    max_seq_len: int = 4_096,
    backend: str = "torch_ref",
    expected_mean_nll: float | None = None,
    tolerance_nats: float = 5e-3,
    check_zero_lora: bool = True,
    allow_synthetic_engram: bool = False,
) -> dict[str, Any]:
    """Load sharded 1017 weights, evaluate step-0 NLL, and verify zero-init LoRA bit-identity."""
    import torch

    cfg = DeepSeekV41Config.from_model_dir(model_dir)
    cfg.validate_ep_alignment(ctx.world_size)

    # Validate and broadcast token sequences from rank 0 BEFORE loading ~70 GiB of weights.
    rows = _load_and_broadcast_rows(
        ctx, tokens_jsonl, max_rows=max_rows, max_seq_len=max_seq_len
    )

    loaded = load_rank_weights(model_dir, ctx.rank, ctx.world_size, cfg, device=ctx.device)
    barrier(ctx)

    base_model = DeepSeekV41Model(
        cfg,
        loaded.tensors,
        rank=ctx.rank,
        world_size=ctx.world_size,
        lora=None,
        backend=backend,
        model_dir=model_dir,
        allow_synthetic_engram=allow_synthetic_engram,
    )

    t0 = time.monotonic()
    total_nll = 0.0
    total_w = 0.0
    row_results = []
    has_nonfinite_row = False
    zero_lora_row_idx = 0
    zero_lora_ref_nll = 0.0
    found_active_row = False
    with torch.no_grad():
        for i, (ids, w) in enumerate(rows):
            ids_t = torch.tensor(ids, dtype=torch.int64, device=ctx.device)
            w_t = torch.tensor(w, dtype=torch.float32, device=ctx.device)
            mean_nll, nll_sum, w_sum = base_model.forward_loss(ids_t, w_t)
            nll_val = float(mean_nll.item())
            if not math.isfinite(nll_val):
                has_nonfinite_row = True
            if (not found_active_row and w_sum > 0.0) or (i == 0 and not found_active_row):
                zero_lora_row_idx = i
                zero_lora_ref_nll = nll_val
                if w_sum > 0.0:
                    found_active_row = True
            total_nll += nll_sum
            total_w += w_sum
            row_results.append(
                {
                    "row": i,
                    "tokens": len(ids),
                    "loss_tokens": w_sum,
                    "nll": round(nll_val, 6) if math.isfinite(nll_val) else None,
                }
            )

        zero_lora_max_diff = 0.0
        if check_zero_lora:
            lora = LoRAAdapter(
                cfg,
                rank=32,
                alpha=64.0,
                vp_rank=ctx.rank,
                vp_world_size=ctx.world_size,
                device=ctx.device,
            )
            lora_model = DeepSeekV41Model(
                cfg,
                loaded.tensors,
                rank=ctx.rank,
                world_size=ctx.world_size,
                lora=lora,
                backend=backend,
                model_dir=model_dir,
                allow_synthetic_engram=allow_synthetic_engram,
            )
            ids0, w0 = rows[zero_lora_row_idx]
            ids_t = torch.tensor(ids0, dtype=torch.int64, device=ctx.device)
            w_t = torch.tensor(w0, dtype=torch.float32, device=ctx.device)
            lora_nll, _, _ = lora_model.forward_loss(ids_t, w_t)
            zero_lora_max_diff = abs(float(lora_nll.item()) - zero_lora_ref_nll)

    barrier(ctx)
    elapsed = time.monotonic() - t0
    mean_nll = total_nll / total_w if total_w > 0 else float("nan")

    failures: list[str] = []
    if total_w <= 0.0:
        failures.append("total_loss_tokens <= 0 (no positive supervised mass)")
    if not math.isfinite(mean_nll):
        failures.append(f"non-finite mean_nll={mean_nll!r}")
    if has_nonfinite_row:
        failures.append("one or more row NLL values are non-finite")
    if check_zero_lora:
        if not math.isfinite(zero_lora_max_diff) or not math.isfinite(zero_lora_ref_nll):
            failures.append(
                f"non-finite zero-init LoRA check: ref={zero_lora_ref_nll!r}, diff={zero_lora_max_diff!r}"
            )
        elif zero_lora_max_diff > 1e-6:
            failures.append(f"zero-init LoRA diff {zero_lora_max_diff:.3e} > 1e-6")
    if expected_mean_nll is not None:
        if not math.isfinite(expected_mean_nll):
            failures.append(f"expected_mean_nll is non-finite: {expected_mean_nll!r}")
        elif not math.isfinite(mean_nll) or abs(mean_nll - expected_mean_nll) > tolerance_nats:
            failures.append(
                f"mean_nll {mean_nll:.6f} vs expected {expected_mean_nll:.6f} "
                f"(diff {abs(mean_nll - expected_mean_nll):.6f} > {tolerance_nats})"
            )

    del loaded
    return {
        "gate": "gate1",
        "rank": ctx.rank,
        "world_size": ctx.world_size,
        "backend": backend,
        "rows_evaluated": len(rows),
        "total_loss_tokens": total_w,
        "mean_nll": round(mean_nll, 6) if math.isfinite(mean_nll) else None,
        "zero_lora_max_diff": zero_lora_max_diff if math.isfinite(zero_lora_max_diff) else None,
        "elapsed_s": round(elapsed, 2),
        "rows": row_results,
        "failures": failures,
        "verdict": "pass" if not failures else "fail",
    }
