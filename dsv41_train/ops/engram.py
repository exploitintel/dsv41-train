"""Frozen Engram conditional memory lookup and gate mixing for DeepSeek-V4.1-Flash (layers 1 and 14).

Exact contract verified against `deepseek_v4_1/common/engram.py` and `tile_kernels/modeling/engram/engram_gate.py`:
- Global table (`engram.embed.weight` `[table_rows, 256]` E4M3 + `scale` `[table_rows, 8]` UE8M0)
  is row-sharded across ranks (`ceil(table_rows / world_size)` rows/rank).
- Each token hashes 2-, 3-, and 4-grams across 8 heads -> 24 table indices (`3 * 8 = 24`).
- Under SP=W + table-sharded Engram, every rank holds the full `[T_full, 24]` hash IDs (~46 MB at 243K),
  looks up its own shard `[shard_start, shard_end)` across all ranks' token slices in bounded chunks,
  and reduce-scatters so every rank receives the exact full-table `[T_local, 6144]` rows for its own tokens.
- `kv = linear(rows, engram.wkv)` -> `[T_local, 5 * 5120]` (`k = kv[:, :4]`, `v = kv[:, 4:5]`).
- `gate = sigmoid(signed_sqrt(dot(RMSNorm(x, q_weight), RMSNorm(k, k_weight)) / sqrt(5120)))`
- `out = where(token_mask, residual + gate * v, residual)` (`[T_local, 4, 5120]`).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

from ..config import DeepSeekV41Config
from ..engram_disk import DiskRows, lookup_disk_engram_rows
from ..quant import linear_quant_or_bf16, ue8m0_to_float32

IMAGE_TOKEN_ID = 129264
PAD_TOKEN_ID = 2


def _engram_rmsnorm_f32(x: Any, weight: Any, eps: float) -> Any:
    import torch

    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf * rstd * weight.float()


@lru_cache(maxsize=1)
def _get_engram_gate_fn():
    """Differentiable chunked EngramGate (frozen kv/q_weight/k_weight; <= 3.5 GiB transient at 243K)."""
    import torch

    chunk_tokens = 4_096

    class _EngramGateFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden_states, kv, q_weight, k_weight, eps: float, clamp_value: float, token_mask, backend: str):
            t, hc_mult, hidden_size = hidden_states.shape
            use_tk_gate = False
            if backend == "sm121" and hidden_states.is_cuda:
                try:
                    from tile_kernels.modeling.engram.engram_gate import engram_gate

                    use_tk_gate = True
                except ImportError:
                    use_tk_gate = False
            if use_tk_gate:
                image_mask = None if token_mask is None else (~token_mask.to(torch.bool)).contiguous()
                out = engram_gate(
                    hidden_states.detach().to(torch.bfloat16).contiguous(),
                    kv.detach().to(torch.bfloat16).contiguous(),
                    q_weight.detach().to(torch.bfloat16).contiguous(),
                    k_weight.detach().to(torch.bfloat16).contiguous(),
                    clamp_value,
                    eps,
                    image_mask,
                ).to(hidden_states.dtype)
            else:
                out = torch.empty_like(hidden_states)
                kv_views = kv.detach().view(t, hc_mult + 1, hidden_size)
                qw = q_weight.detach().float().unsqueeze(0)
                kw = k_weight.detach().float().unsqueeze(0)
                inv_sqrt_h = 1.0 / math.sqrt(float(hidden_size))
                keep_all = token_mask.to(torch.bool) if token_mask is not None else None

                for start in range(0, t, chunk_tokens):
                    end = min(t, start + chunk_tokens)
                    x_c = hidden_states.detach()[start:end]
                    k_c = kv_views[start:end, :hc_mult, :]
                    v_c = kv_views[start:end, hc_mult : hc_mult + 1, :]
                    q_norm = _engram_rmsnorm_f32(x_c, qw, eps)
                    k_norm = _engram_rmsnorm_f32(k_c, kw, eps)
                    dot = (q_norm * k_norm).sum(dim=-1, keepdim=True) * inv_sqrt_h
                    signed_sqrt = torch.sign(dot) * torch.sqrt(dot.abs().clamp(min=clamp_value))
                    gate = torch.sigmoid(signed_sqrt)
                    out_c = (x_c.float() + gate * v_c.float()).to(hidden_states.dtype)
                    if keep_all is not None:
                        out_c = torch.where(keep_all[start:end].view(end - start, 1, 1), out_c, x_c)
                    out[start:end] = out_c

            ctx.save_for_backward(hidden_states, kv, q_weight, k_weight, token_mask)
            ctx.eps = eps
            ctx.clamp_value = clamp_value
            ctx.backend = backend
            return out

        @staticmethod
        def backward(ctx, grad_out):
            hidden_states, kv, q_weight, k_weight, token_mask = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None, None, None, None

            t, hc_mult, hidden_size = hidden_states.shape
            dx_out = torch.empty_like(hidden_states)
            kv_views = kv.detach().view(t, hc_mult + 1, hidden_size)
            qw = q_weight.detach().float().unsqueeze(0)
            kw = k_weight.detach().float().unsqueeze(0)
            inv_sqrt_h = 1.0 / math.sqrt(float(hidden_size))
            keep_all = token_mask.to(torch.bool) if token_mask is not None else None

            for start in range(0, t, chunk_tokens):
                end = min(t, start + chunk_tokens)
                x = hidden_states.detach()[start:end].float()
                k = kv_views[start:end, :hc_mult, :].float()
                v = kv_views[start:end, hc_mult : hc_mult + 1, :].float()
                g = grad_out.detach()[start:end].float()

                rstd_x = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + ctx.eps)
                rstd_k = torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + ctx.eps)
                q_norm = x * rstd_x * qw
                k_norm = k * rstd_k * kw
                dot = (q_norm * k_norm).sum(dim=-1, keepdim=True) * inv_sqrt_h
                abs_clamped = dot.abs().clamp(min=ctx.clamp_value)
                sqrt_abs = torch.sqrt(abs_clamped)
                signed_sqrt = torch.sign(dot) * sqrt_abs
                gate = torch.sigmoid(signed_sqrt)

                dgate = (g * v).sum(dim=-1, keepdim=True)
                dsigned = dgate * gate * (1.0 - gate)
                dsqrt_ddot = torch.where(dot.abs() > ctx.clamp_value, 0.5 / sqrt_abs, torch.zeros_like(dot))
                ddot = dsigned * dsqrt_ddot

                dq_norm = ddot * inv_sqrt_h * k_norm
                gw = dq_norm * qw
                mean_gwx = (gw * x).mean(dim=-1, keepdim=True)
                dx = g + rstd_x * (gw - x * (rstd_x * rstd_x) * mean_gwx)

                if keep_all is not None:
                    dx = torch.where(keep_all[start:end].view(end - start, 1, 1), dx, g)
                dx_out[start:end] = dx.to(hidden_states.dtype)

            return dx_out, None, None, None, None, None, None, None

    return _EngramGateFn


def engram_gate_ref(
    hidden_states: Any,
    kv: Any,
    q_weight: Any,
    k_weight: Any,
    *,
    eps: float = 1e-20,
    clamp_value: float = 1e-6,
    token_mask: Any | None = None,
) -> Any:
    """Differentiable reference matching `TileKernels.modeling.engram.engram_gate.EngramGateFn`."""
    return _get_engram_gate_fn().apply(
        hidden_states, kv, q_weight, k_weight, float(eps), float(clamp_value), token_mask, "torch_ref"
    )


def _lookup_local_shard_chunk(
    hash_chunk: Any,
    embed_weight_fp8: Any,
    embed_scale_u8: Any,
    *,
    shard_start: int,
    shard_end: int,
) -> Any:
    """Look up arbitrary `[..., num_slots]` hash IDs in this rank's shard `[shard_start, shard_end)`."""
    import torch

    dim = embed_weight_fp8.shape[1]
    out_shape = (*hash_chunk.shape, dim)
    if shard_end <= shard_start or embed_weight_fp8.shape[0] == 0:
        return torch.zeros(out_shape, dtype=torch.bfloat16, device=embed_weight_fp8.device)

    in_shard = (hash_chunk >= shard_start) & (hash_chunk < shard_end)
    local_idx = (hash_chunk - shard_start).clamp(min=0, max=shard_end - shard_start - 1)
    w_sel = embed_weight_fp8[local_idx].to(torch.float32)
    s_sel = ue8m0_to_float32(embed_scale_u8[local_idx]).repeat_interleave(32, dim=-1)
    # NaN-safe mask via torch.where (0 * NaN would propagate if row 0 held 0xFF scale).
    vals = torch.where(in_shard.unsqueeze(-1), w_sel * s_sel, torch.zeros_like(w_sel))
    return vals.to(torch.bfloat16)


def lookup_sharded_engram_rows_sp(
    hash_ids_full: Any,
    embed_weight_fp8: Any,
    embed_scale_u8: Any,
    *,
    t_local: int,
    shard_start: int,
    shard_end: int,
    rank: int = 0,
    world_size: int = 1,
    chunk_local: int = 1_024,
) -> Any:
    """Gather exact `[t_local, 24 * 256]` Engram rows for this rank's SP tokens from row-sharded tables.

    Uses chunked `reduce_scatter_tensor` (NCCL) or per-dst `reduce` (Gloo) over padded
    `[world_size, t_local, 24]` hashes so every rank gets exact full-table rows for its own
    sequence slice `[rank * t_local : (rank + 1) * t_local]` with bounded scratch (~96 MiB at W=8).
    """
    import torch
    import torch.distributed as dist

    if isinstance(embed_weight_fp8, DiskRows):
        return lookup_disk_engram_rows(
            hash_ids_full,
            embed_weight_fp8,
            embed_scale_u8,
            t_local=t_local,
            rank=rank,
            chunk_local=chunk_local,
        )

    full_len, num_slots = hash_ids_full.shape
    dim = embed_weight_fp8.shape[1]
    device = embed_weight_fp8.device
    padded_len = world_size * t_local

    # Pad trailing SP positions with -1 so they never match any table shard.
    if full_len < padded_len:
        pad = torch.full(
            (padded_len - full_len, num_slots), -1, dtype=hash_ids_full.dtype, device=device
        )
        hashes_padded = torch.cat((hash_ids_full.to(device=device), pad), dim=0)
    else:
        hashes_padded = hash_ids_full[:padded_len].to(device=device)

    distributed = world_size > 1 and dist.is_initialized()
    if not distributed:
        local_hashes = hashes_padded[rank * t_local : (rank + 1) * t_local]
        rows = _lookup_local_shard_chunk(
            local_hashes,
            embed_weight_fp8,
            embed_scale_u8,
            shard_start=shard_start,
            shard_end=shard_end,
        )
        return rows.reshape(t_local, num_slots * dim)

    hashes_by_rank = hashes_padded.view(world_size, t_local, num_slots)
    out = torch.empty((t_local, num_slots * dim), dtype=torch.bfloat16, device=device)
    use_nccl = dist.get_backend() == "nccl"

    for c_start in range(0, t_local, chunk_local):
        c_end = min(t_local, c_start + chunk_local)
        c_len = c_end - c_start
        h_chunk = hashes_by_rank[:, c_start:c_end, :]  # [W, c_len, 24]
        partial = _lookup_local_shard_chunk(
            h_chunk,
            embed_weight_fp8,
            embed_scale_u8,
            shard_start=shard_start,
            shard_end=shard_end,
        ).reshape(world_size, c_len, num_slots * dim).contiguous()

        if use_nccl:
            out_chunk = torch.empty((c_len, num_slots * dim), dtype=torch.bfloat16, device=device)
            dist.reduce_scatter_tensor(out_chunk, partial, op=dist.ReduceOp.SUM)
            out[c_start:c_end] = out_chunk
        else:
            for dst in range(world_size):
                dist.reduce(partial[dst], dst=dst, op=dist.ReduceOp.SUM)
            out[c_start:c_end] = partial[rank]

    return out


def lookup_sharded_engram_rows(
    hash_ids: Any,
    embed_weight_fp8: Any,
    embed_scale_u8: Any,
    *,
    shard_start: int,
    shard_end: int,
    world_size: int = 1,
) -> Any:
    """Gather `[T, 24]` identical hash IDs (non-SP / replicated sequence) across table-sharded ranks."""
    import torch
    import torch.distributed as dist

    if isinstance(embed_weight_fp8, DiskRows):
        return lookup_disk_engram_rows(
            hash_ids,
            embed_weight_fp8,
            embed_scale_u8,
            t_local=int(hash_ids.shape[0]),
            rank=0,
        )

    t, num_slots = hash_ids.shape
    dim = embed_weight_fp8.shape[1]
    rows = _lookup_local_shard_chunk(
        hash_ids,
        embed_weight_fp8,
        embed_scale_u8,
        shard_start=shard_start,
        shard_end=shard_end,
    ).reshape(t, num_slots * dim)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(rows, op=dist.ReduceOp.SUM)
    return rows


def _import_engram_hash_module() -> Any:
    """Import native DeepSeek-V4.1 Engram hash module from spark-ds41f (1120 or 1209/1214) or b12x."""
    import importlib

    for mod_path in (
        "spark_ds41.tilelang.engram_hash",
        "vllm.models.deepseek_v4_1.tilelang.engram_hash",
        "b12x.sequence.engram",
    ):
        try:
            return importlib.import_module(mod_path)
        except ImportError:
            continue
    raise ImportError("Unable to import native DeepSeek-V4.1 engram_hash module")


@lru_cache(maxsize=4)
def _load_engram_assets(
    model_dir: str,
    layer_ids: tuple[int, ...],
    base_table_size: int,
    compressed_vocab_size: int,
) -> tuple[Any, Any]:
    """Load and cache `(token_map, geometry)` from native `engram_hash` for a DeepSeek-V4.1 checkpoint."""
    engram_mod = _import_engram_hash_module()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    token_map, actual_compressed = engram_mod.build_compressed_token_map(tokenizer)
    if actual_compressed != compressed_vocab_size:
        raise ValueError(
            f"Engram compressed vocab mismatch: got {actual_compressed}, expected {compressed_vocab_size}"
        )
    geometry = engram_mod.build_geometry(
        layer_ids=layer_ids,
        base_table_size=base_table_size,
        compressed_vocab_size=compressed_vocab_size,
    )
    return token_map, geometry


def compute_engram_hashes_from_geometry(
    input_ids: Any,
    token_map_raw: Any,
    geometry: Any,
    cfg: DeepSeekV41Config,
) -> tuple[dict[int, Any], Any]:
    """Compute exact DeepSeek-V4.1 Engram hashes matching `tilelang/engram_hash.py` bit-for-bit."""
    import torch

    if tuple(geometry.num_embeddings) != tuple(cfg.engram_num_embeddings):
        raise ValueError(
            f"Engram geometry num_embeddings {geometry.num_embeddings} != config {cfg.engram_num_embeddings}"
        )

    device = input_ids.device
    ids = input_ids.to(dtype=torch.int64, device="cpu")
    t = ids.shape[0]
    image_mask = ids == IMAGE_TOKEN_ID
    token_mask = ~image_mask

    token_map = torch.as_tensor(token_map_raw, dtype=torch.int64, device="cpu")
    map_len = min(cfg.vocab_size, int(token_map.shape[0]))
    pad_val = int(token_map[PAD_TOKEN_ID].item()) if map_len > PAD_TOKEN_ID else 0
    valid = (ids >= 0) & (ids < map_len) & token_mask
    compressed = torch.where(
        valid,
        token_map[ids.clamp(0, max(0, map_len - 1))],
        torch.full_like(ids, -1),
    )

    # Exact sticky-blocked lag propagation matching `tilelang/engram_hash.py`:
    # from the first missing or image-sentinel lag onward, every lag takes `token_map[PAD_TOKEN_ID]`.
    max_ngram = cfg.engram_max_ngram_size
    blocked = torch.zeros(t, dtype=torch.bool)
    cols = []
    for lag in range(max_ngram):
        if lag == 0:
            src = compressed
        else:
            pad_prefix = torch.full((min(lag, t),), -1, dtype=torch.int64)
            src = torch.cat((pad_prefix, compressed[: max(0, t - lag)]), dim=0)
        blocked = blocked | (src == -1)
        cols.append(torch.where(blocked, torch.full_like(src, pad_val), src))
    ngram_ids = torch.stack(cols, dim=-1)  # [T, max_ngram]

    multipliers = torch.as_tensor(geometry.multipliers, dtype=torch.int64, device="cpu")  # [L, max_ngram]
    primes_raw = getattr(geometry, "primes", None)
    if primes_raw is None:
        primes_raw = geometry.vocab_sizes
    num_layers = len(cfg.engram_layer_ids)
    primes = torch.as_tensor(primes_raw, dtype=torch.int64, device="cpu").reshape(
        num_layers, max_ngram - 1, cfg.engram_n_heads
    )
    offsets = torch.as_tensor(geometry.offsets, dtype=torch.int64, device="cpu").reshape(
        num_layers, (max_ngram - 1) * cfg.engram_n_heads
    )

    prod = ngram_ids.unsqueeze(0) * multipliers.unsqueeze(1)  # [L, T, max_ngram]
    out_by_layer: dict[int, Any] = {}
    for layer_idx, layer_id in enumerate(cfg.engram_layer_ids):
        h = prod[layer_idx, :, 0].clone()
        parts = []
        for order_idx in range(1, max_ngram):
            h.bitwise_xor_(prod[layer_idx, :, order_idx])
            vsz = primes[layer_idx, order_idx - 1].unsqueeze(0)  # [1, n_heads]
            parts.append(torch.remainder(h.unsqueeze(-1), vsz))
        layer_hashes = torch.cat(parts, dim=-1) + offsets[layer_idx].unsqueeze(0)
        out_by_layer[layer_id] = layer_hashes.to(device=device, dtype=torch.int64)

    return out_by_layer, token_mask.to(device=device)


def compute_engram_hashes_1017(
    input_ids: Any,
    model_dir: str | Path,
    cfg: DeepSeekV41Config,
) -> tuple[dict[int, Any], Any]:
    """Compute exact DeepSeek-V4.1 Engram hashes using native `engram_hash` geometry + token map.

    Returns `(hashes_by_layer: dict[int, Tensor[T, 24] int64], token_mask: Tensor[T] bool)`
    where `token_mask` is False on image sentinel tokens (`129264`).
    """
    token_map_raw, geometry = _load_engram_assets(
        str(Path(model_dir).resolve()),
        tuple(cfg.engram_layer_ids),
        cfg.engram_vocab_size,
        cfg.engram_compressed_vocab_size,
    )
    return compute_engram_hashes_from_geometry(input_ids, token_map_raw, geometry, cfg)


def compute_engram_hashes_synthetic(
    input_ids: Any,
    *,
    layer_id: int,
    table_rows: int,
    num_heads: int = 8,
    max_ngram_size: int = 4,
    pad_token_id: int = 2,
) -> Any:
    """Deterministic synthetic n-gram hash for unit tests when native DeepSeek-V4.1 tokenizer is absent."""
    import torch

    t = input_ids.shape[0]
    device = input_ids.device
    ids = input_ids.to(torch.int64)
    out_cols = []
    for order in range(2, max_ngram_size + 1):
        shifted = []
        for k in range(order):
            if k == 0:
                shifted.append(ids)
            else:
                pad = torch.full((min(k, t),), pad_token_id, dtype=torch.int64, device=device)
                shifted.append(torch.cat((pad, ids[: max(0, t - k)]), dim=0))
        for h in range(num_heads):
            acc = torch.zeros(t, dtype=torch.int64, device=device)
            mult = 1315423911 + layer_id * 1000003 + order * 65537 + h * 97
            for k, tok in enumerate(shifted):
                acc = (acc * mult + tok + (k + 1) * 31) & 0x7FFF_FFFF_FFFF_FFFF
            out_cols.append(acc % table_rows)
    return torch.stack(out_cols, dim=-1)


def compute_engram_kv_sp(
    hash_ids_full: Any,
    *,
    t_local: int,
    embed_weight_fp8: Any,
    embed_scale_u8: Any,
    wkv_weight: Any,
    wkv_scale: Any | None,
    shard_start: int,
    shard_end: int,
    rank: int = 0,
    world_size: int = 1,
    backend: str = "torch_ref",
) -> Any:
    """Compute frozen Engram `kv` (`[t_local, 5 * H]`) from sharded table rows + MXFP8 `wkv`."""
    import torch

    with torch.no_grad():
        rows = lookup_sharded_engram_rows_sp(
            hash_ids_full,
            embed_weight_fp8,
            embed_scale_u8,
            t_local=t_local,
            shard_start=shard_start,
            shard_end=shard_end,
            rank=rank,
            world_size=world_size,
        )
        return linear_quant_or_bf16(rows, wkv_weight, wkv_scale, backend=backend)


def engram_gate_apply(
    residual: Any,
    kv: Any,
    q_weight: Any,
    k_weight: Any,
    *,
    eps: float = 1e-20,
    clamp_value: float = 1e-6,
    token_mask: Any | None = None,
    backend: str = "torch_ref",
) -> Any:
    """Apply differentiable chunked EngramGate given precomputed frozen `kv`."""
    return _get_engram_gate_fn().apply(
        residual, kv, q_weight, k_weight, float(eps), float(clamp_value), token_mask, backend
    )


def engram_forward(
    residual: Any,
    hash_ids_full: Any,
    *,
    embed_weight_fp8: Any,
    embed_scale_u8: Any,
    wkv_weight: Any,
    wkv_scale: Any | None,
    q_weight: Any,
    k_weight: Any,
    shard_start: int,
    shard_end: int,
    rank: int = 0,
    world_size: int = 1,
    eps: float = 1e-20,
    token_mask_local: Any | None = None,
    backend: str = "torch_ref",
) -> Any:
    """Full Engram layer forward under SP=W + table-sharding: frozen lookup/wkv -> differentiable EngramGate."""
    kv = compute_engram_kv_sp(
        hash_ids_full,
        t_local=residual.shape[0],
        embed_weight_fp8=embed_weight_fp8,
        embed_scale_u8=embed_scale_u8,
        wkv_weight=wkv_weight,
        wkv_scale=wkv_scale,
        shard_start=shard_start,
        shard_end=shard_end,
        rank=rank,
        world_size=world_size,
        backend=backend,
    )
    return engram_gate_apply(
        residual,
        kv,
        q_weight,
        k_weight,
        eps=eps,
        token_mask=token_mask_local,
        backend=backend,
    )
