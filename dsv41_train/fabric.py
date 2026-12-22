"""Distributed process-group init and Gate 0 fabric verification (all_reduce + all_to_all)."""

from __future__ import annotations

import datetime
import inspect
import os
import time
from dataclasses import dataclass
from typing import Any

from .ops.exchange import exchange_rows


@dataclass(frozen=True)
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    backend: str
    device: str


def init_distributed(device: str = "cuda", *, timeout_s: int = 300) -> DistContext:
    """Initialize torch.distributed from torchrun env vars (or single-rank fallback)."""
    import torch
    import torch.distributed as dist

    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        local_rank = int(device.split(":", 1)[1]) if ":" in device else int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        resolved_device = f"cuda:{local_rank}"
    elif device == "cpu":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "gloo"
        resolved_device = "cpu"
    else:
        raise ValueError(f"unsupported device {device!r}; expected 'cuda', 'cuda:<idx>', or 'cpu'")

    if dist.is_initialized():
        return DistContext(
            rank=dist.get_rank(),
            local_rank=local_rank,
            world_size=dist.get_world_size(),
            backend=dist.get_backend(),
            device=resolved_device,
        )

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        kwargs: dict[str, Any] = {
            "backend": backend,
            "timeout": datetime.timedelta(seconds=timeout_s),
        }
        if backend == "nccl" and "device_id" in inspect.signature(dist.init_process_group).parameters:
            kwargs["device_id"] = torch.device(resolved_device)
        dist.init_process_group(**kwargs)
    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        backend=backend,
        device=resolved_device,
    )


def barrier(ctx: DistContext) -> None:
    import torch.distributed as dist

    if ctx.world_size > 1 and dist.is_initialized():
        dist.barrier()


def destroy_distributed() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def _sync(device: str) -> None:
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def run_fabric_gate(
    ctx: DistContext,
    *,
    allreduce_mb: int = 74,
    alltoall_tokens: int = 8_192,
    hidden_size: int = 5_120,
    iters: int = 5,
) -> dict[str, Any]:
    """Verify exact values and measure bandwidth for all_reduce (LoRA grads) and all_to_all (EP MoE)."""
    import torch
    import torch.distributed as dist

    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    if allreduce_mb < 1:
        raise ValueError(f"allreduce_mb must be >= 1, got {allreduce_mb}")
    if alltoall_tokens < 1 or hidden_size < 1:
        raise ValueError("alltoall_tokens and hidden_size must be >= 1")

    dev = torch.device(ctx.device)
    # 1. All-reduce check: 74 MB matches BF16 gradients for 36.74M LoRA params (147 MB in FP32).
    ar_elems = (allreduce_mb * (1 << 20)) // 2  # BF16 = 2 bytes
    # Use small bounded sentinels (exact in BF16 for world_size <= 16).
    sentinel_dtype = torch.bfloat16 if ctx.world_size <= 16 else torch.float32
    ar_buf = torch.full((ar_elems,), float(ctx.rank + 1), dtype=sentinel_dtype, device=dev)
    expected_sum = float(ctx.world_size * (ctx.world_size + 1) // 2)

    if ctx.world_size > 1:
        dist.all_reduce(ar_buf, op=dist.ReduceOp.SUM)
    _sync(ctx.device)
    got_min = float(ar_buf.min().item())
    got_max = float(ar_buf.max().item())
    if got_min != expected_sum or got_max != expected_sum:
        raise RuntimeError(
            f"rank {ctx.rank}: all_reduce correctness failed: expected {expected_sum}, "
            f"got min={got_min} max={got_max}"
        )
    del ar_buf

    ar_bench = torch.ones((ar_elems,), dtype=torch.bfloat16, device=dev)
    ar_times: list[float] = []
    for _ in range(iters):
        ar_bench.fill_(1.0)
        _sync(ctx.device)
        barrier(ctx)
        t0 = time.monotonic()
        if ctx.world_size > 1:
            dist.all_reduce(ar_bench, op=dist.ReduceOp.SUM)
        _sync(ctx.device)
        ar_times.append(time.monotonic() - t0)
    del ar_bench

    # 2. All-to-all check: models chunked EP=8 dispatch (alltoall_tokens x hidden_size BF16).
    rows_per_peer = max(1, alltoall_tokens // ctx.world_size)
    a2a_send = torch.empty((ctx.world_size, rows_per_peer, hidden_size), dtype=sentinel_dtype, device=dev)
    for dst in range(ctx.world_size):
        a2a_send[dst].fill_(float(ctx.rank * max(16, ctx.world_size) + dst))
    a2a_recv = torch.empty_like(a2a_send)

    if ctx.world_size > 1:
        exchange_rows(a2a_recv.flatten(0, 1), a2a_send.flatten(0, 1))
    else:
        a2a_recv.copy_(a2a_send)
    _sync(ctx.device)
    stride = max(16, ctx.world_size)
    for src in range(ctx.world_size):
        want = float(src * stride + ctx.rank)
        lo = float(a2a_recv[src].min().item())
        hi = float(a2a_recv[src].max().item())
        if lo != want or hi != want:
            raise RuntimeError(
                f"rank {ctx.rank}: all_to_all from src {src} failed: expected {want}, got [{lo}, {hi}]"
            )
    del a2a_send, a2a_recv

    a2a_send_bf16 = torch.ones((ctx.world_size, rows_per_peer, hidden_size), dtype=torch.bfloat16, device=dev)
    a2a_recv_bf16 = torch.empty_like(a2a_send_bf16)
    a2a_times: list[float] = []
    for _ in range(iters):
        _sync(ctx.device)
        barrier(ctx)
        t0 = time.monotonic()
        if ctx.world_size > 1:
            exchange_rows(a2a_recv_bf16.flatten(0, 1), a2a_send_bf16.flatten(0, 1))
        _sync(ctx.device)
        a2a_times.append(time.monotonic() - t0)
    a2a_bytes = a2a_send_bf16.numel() * a2a_send_bf16.element_size()
    del a2a_send_bf16, a2a_recv_bf16

    ar_median = sorted(ar_times)[len(ar_times) // 2]
    a2a_median = sorted(a2a_times)[len(a2a_times) // 2]
    ar_bytes = ar_elems * 2
    w = ctx.world_size
    ar_bus_gbps = (2.0 * (w - 1) / w * ar_bytes / ar_median / 1e9) if (w > 1 and ar_median > 0) else 0.0
    a2a_bus_gbps = ((w - 1) / w * a2a_bytes / a2a_median / 1e9) if (w > 1 and a2a_median > 0) else 0.0

    return {
        "rank": ctx.rank,
        "world_size": ctx.world_size,
        "backend": ctx.backend,
        "device": ctx.device,
        "allreduce_mb": allreduce_mb,
        "allreduce_median_ms": round(ar_median * 1000.0, 2),
        "allreduce_bus_gb_s": round(ar_bus_gbps, 2),
        "alltoall_mb": round(a2a_bytes / float(1 << 20), 2),
        "alltoall_median_ms": round(a2a_median * 1000.0, 2),
        "alltoall_bus_gb_s": round(a2a_bus_gbps, 2),
        "verdict": "pass",
    }
