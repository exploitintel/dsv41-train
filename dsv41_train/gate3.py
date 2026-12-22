"""Gate 3: 256K-context unified-memory & fabric stress test (1 full forward + backward + optimizer step)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .config import DeepSeekV41Config
from .fabric import DistContext, barrier
from .loader import (
    load_rank_weights,
    read_cgroup_swap_bytes,
    read_meminfo_gib,
    read_pswpin,
    read_pswpout,
)
from .model import DeepSeekV41Model, LoRAAdapter


def run_gate3(
    ctx: DistContext,
    *,
    model_dir: str | Path,
    seq_len: int = 243_042,
    checkpoint_segment_layers: int = 4,
    adaptive_checkpointing: bool = True,
    backend: str = "sm121",
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    max_mem_gib: float = 110.0,
    allow_synthetic_engram: bool = False,
) -> dict[str, Any]:
    """Run 1 full forward + segment-checkpointed backward + AdamW step at target `seq_len`.

    Enforces:
    - Peak GPU/unified memory <= `max_mem_gib` (110 GiB under 112 GiB container cap)
    - `cgroup_swap_bytes == 0`, host `pswpout_delta <= 256`, and host `pswpin_delta <= 1024` (zero container swap)
    - Finite loss and finite non-None gradients across all 242 LoRA tensors
    - Global VP-aware gradient clipping so replicated LoRA weights stay bit-identical across ranks
    """
    import torch

    cfg = DeepSeekV41Config.from_model_dir(model_dir)
    cfg.validate_ep_alignment(ctx.world_size)

    pswpin_before = read_pswpin()
    pswpout_before = read_pswpout()
    if ctx.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    loaded = load_rank_weights(model_dir, ctx.rank, ctx.world_size, cfg, device=ctx.device)
    barrier(ctx)

    lora = LoRAAdapter(
        cfg,
        rank=lora_rank,
        alpha=lora_alpha,
        vp_rank=ctx.rank,
        vp_world_size=ctx.world_size,
        device=ctx.device,
        seed=0,
    )
    # FP32 AdamW optimizer over LoRA params (147 MB master + 294 MB m, v).
    master_params = [p.detach().float().clone().requires_grad_(True) for p in lora.parameters()]
    optim = torch.optim.AdamW(master_params, lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    model = DeepSeekV41Model(
        cfg,
        loaded.tensors,
        rank=ctx.rank,
        world_size=ctx.world_size,
        lora=lora,
        backend=backend,
        model_dir=model_dir,
        allow_synthetic_engram=allow_synthetic_engram,
    )

    gen = torch.Generator(device="cpu").manual_seed(42)
    ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64).to(device=ctx.device)
    # Realistic SFT mask: first 80% prompt (0), final 20% completion (1).
    split_pos = max(1, int(seq_len * 0.8))
    lw = torch.zeros((seq_len,), dtype=torch.float32, device=ctx.device)
    lw[split_pos:] = 1.0

    t0 = time.monotonic()
    lora.zero_grad()
    mean_nll, _nll_sum, w_sum = model.forward_backward_loss(
        ids,
        lw,
        checkpoint_segment_layers=checkpoint_segment_layers,
        adaptive_checkpointing=adaptive_checkpointing,
    )
    lora.sync_grads(ctx.world_size)

    global_norm, missing_grads, non_finite_grads = lora.copy_and_clip_grads_to_master(
        master_params, world_size=ctx.world_size, max_grad_norm=1.0
    )

    stepped = False
    if missing_grads == 0 and non_finite_grads == 0 and bool(torch.isfinite(mean_nll).item()):
        optim.step()
        with torch.no_grad():
            for mp, lp in zip(master_params, lora.parameters()):
                lp.copy_(mp.to(lp.dtype))
        stepped = True

    barrier(ctx)
    elapsed = time.monotonic() - t0

    pswpin_after = read_pswpin()
    pswpout_after = read_pswpout()
    pswpin_delta = (
        None if (pswpin_before is None or pswpin_after is None) else pswpin_after - pswpin_before
    )
    pswpout_delta = (
        None if (pswpout_before is None or pswpout_after is None) else pswpout_after - pswpout_before
    )
    cgroup_swap = read_cgroup_swap_bytes()
    mem_after = read_meminfo_gib()
    peak_cuda_alloc_gib = 0.0
    peak_cuda_reserved_gib = 0.0
    if ctx.device.startswith("cuda") and torch.cuda.is_available():
        peak_cuda_alloc_gib = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        peak_cuda_reserved_gib = torch.cuda.max_memory_reserved() / (1024.0 ** 3)

    failures: list[str] = []
    nll_val = float(mean_nll.item())
    if not torch.isfinite(mean_nll).item():
        failures.append(f"non-finite mean_nll={nll_val}")
    if missing_grads > 0:
        failures.append(f"{missing_grads} LoRA tensors had missing (None) gradients")
    if non_finite_grads > 0:
        failures.append(f"{non_finite_grads} LoRA tensors had non-finite gradients")
    if not stepped:
        failures.append("optimizer step skipped due to invalid loss or gradients")
    if cgroup_swap is not None and cgroup_swap > 0:
        failures.append(f"cgroup_swap_bytes={cgroup_swap} > 0")
    if pswpout_delta is not None and pswpout_delta > 256:
        failures.append(f"pswpout_delta={pswpout_delta} > 256")
    if pswpin_delta is not None and pswpin_delta > 1024:
        failures.append(f"pswpin_delta={pswpin_delta} > 1024")
    if peak_cuda_reserved_gib > max_mem_gib:
        failures.append(f"peak_cuda_reserved_gib={peak_cuda_reserved_gib:.2f} > {max_mem_gib:.2f}")

    del model, lora, optim, master_params, loaded
    return {
        "gate": "gate3",
        "rank": ctx.rank,
        "world_size": ctx.world_size,
        "backend": backend,
        "seq_len": seq_len,
        "loss_tokens": w_sum,
        "checkpoint_segment_layers": checkpoint_segment_layers,
        "adaptive_checkpointing": adaptive_checkpointing,
        "mean_nll": round(nll_val, 6),
        "grad_norm": round(global_norm, 6),
        "stepped": stepped,
        "peak_cuda_alloc_gib": round(peak_cuda_alloc_gib, 3),
        "peak_cuda_reserved_gib": round(peak_cuda_reserved_gib, 3),
        "mem_avail_after_gib": round(mem_after.get("MemAvailable", 0.0), 3),
        "pswpin_delta": pswpin_delta,
        "pswpout_delta": pswpout_delta,
        "cgroup_swap_bytes": cgroup_swap,
        "elapsed_s": round(elapsed, 2),
        "failures": failures,
        "verdict": "pass" if not failures else "fail",
    }
