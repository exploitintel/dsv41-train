"""DeepSeek-V4.1-Flash Compressed Sparse Attention 2 (CSA2), KV compressor, indexer, and grouped WO projection.

Differentiable under SP=W with exact adjoints for:
- SWA left-neighbor halo exchange (`_ExchangeSWAHaloFn`)
- SP-aware KV compression (`_SPAllGatherTokensFn` + `compress_kv_latent_sp`)
- Chunked CSA2 Sparse MLA forward & backward (`_SparseMLAFn` -> `sparse_mla_backward_chunked`)
- Inverse tail-64 RoPE + grouped `wo_a` + `wo_b` (+ LoRA)

Supports `precomputed_topk_by_layer` so 4-layer segment checkpoint recomputation reuses exact
forward top-k indices without re-running the non-differentiable indexer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any

from ..config import DeepSeekV41Config
from ..kernels.sparse_mla_bwd import sparse_mla_backward_chunked
from ..quant import bmm_f32, linear_grouped_quant_or_bf16, linear_quant_or_bf16, mm_f32, rmsnorm
from .rope import apply_rope_tail_interleaved, build_cos_sin


@dataclass
class AttentionSharedState:
    """Cross-layer shared compressed KV, indexer K, top-k indices, and layer-20 candidate blocks."""

    kv_cache_by_source: dict[int, Any] = field(default_factory=dict)       # layer_id -> [T_comp, 512] BF16
    kv_pos_by_source: dict[int, Any] = field(default_factory=dict)         # layer_id -> [T_comp] int64
    idx_k_by_source: dict[int, Any] = field(default_factory=dict)          # layer_id -> [T_comp, 128] BF16
    active_topk_indices: Any | None = None                                 # [T_local, index_topk] int64
    candidate_blocks: Any | None = None                                    # [T_local, candidate_topk_blocks] int64
    active_kv_source_layer: int | None = None
    # Optional checkpointing hooks:
    # - `saved_topk_by_layer`: if dict provided, records int32 topk indices at each index_source_layer.
    # - `precomputed_topk_by_layer`: if dict provided, skips indexer and reuses saved topk indices.
    saved_topk_by_layer: dict[int, Any] | None = None
    precomputed_topk_by_layer: dict[int, Any] | None = None


def active_source_layer(layer_id: int, source_layers: tuple[int, ...]) -> int | None:
    """Return the latest source layer <= `layer_id`, or None if none precedes it."""
    best: int | None = None
    for s in source_layers:
        if s <= layer_id:
            best = s
        else:
            break
    return best


@lru_cache(maxsize=1)
def _get_sp_all_gather_fn():
    import torch
    import torch.distributed as dist

    class _SPAllGatherTokensFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_local, full_len: int, rank: int, world_size: int):
            ctx.full_len = full_len
            ctx.rank = rank
            ctx.world_size = world_size
            ctx.t_local = x_local.shape[0]
            if world_size <= 1 or not dist.is_initialized():
                return x_local[:full_len].clone()
            parts = [torch.empty_like(x_local) for _ in range(world_size)]
            dist.all_gather(parts, x_local.detach().contiguous())
            return torch.cat(parts, dim=0)[:full_len]

        @staticmethod
        def backward(ctx, grad_full):
            if not ctx.needs_input_grad[0]:
                return None, None, None, None
            t_local = ctx.t_local
            if ctx.world_size <= 1 or not dist.is_initialized():
                if grad_full.shape[0] < t_local:
                    pad = grad_full.new_zeros((t_local - grad_full.shape[0], *grad_full.shape[1:]))
                    return torch.cat((grad_full, pad), dim=0), None, None, None
                return grad_full[:t_local], None, None, None

            # Every SP rank received the replicated full tensor; total grad w.r.t. full is the SUM across ranks.
            # Guarantee a single fresh contiguous FP32 buffer before in-place all_reduce, and slice locally
            # so only the small tail on the last rank is padded (avoids allocating a second full-seq tensor).
            g_sum = grad_full.detach().to(dtype=torch.float32, copy=True).contiguous()
            dist.all_reduce(g_sum, op=dist.ReduceOp.SUM)
            start = ctx.rank * t_local
            end = min(g_sum.shape[0], start + t_local)
            if start >= g_sum.shape[0]:
                out_local = g_sum.new_zeros((t_local, *g_sum.shape[1:]), dtype=grad_full.dtype)
            elif end - start < t_local:
                out_local = g_sum.new_zeros((t_local, *g_sum.shape[1:]), dtype=grad_full.dtype)
                out_local[: end - start].copy_(g_sum[start:end].to(grad_full.dtype))
            else:
                out_local = g_sum[start:end].to(grad_full.dtype).contiguous()
            del g_sum
            return out_local, None, None, None

    return _SPAllGatherTokensFn


def _sp_all_gather_tokens(x_local: Any, full_len: int, world_size: int, *, rank: int = 0) -> Any:
    """Differentiable sequence-parallel all-gather across SP ranks, sliced to `full_len`."""
    return _get_sp_all_gather_fn().apply(x_local, int(full_len), int(rank), int(world_size))


@lru_cache(maxsize=1)
def _get_exchange_swa_halo_fn():
    import torch
    import torch.distributed as dist

    class _ExchangeSWAHaloFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, kv_local, window: int, rank: int, world_size: int):
            halo = max(0, window - 1)
            t_local = kv_local.shape[0]
            distributed = world_size > 1 and halo > 0 and dist.is_initialized()
            ctx.halo = halo
            ctx.rank = rank
            ctx.world_size = world_size
            ctx.t_local = t_local
            ctx.distributed = distributed

            if not distributed:
                ctx.halo_len = 0
                ctx.small_seq = False
                return kv_local.clone()

            if t_local < halo:
                ctx.small_seq = True
                parts = [torch.empty_like(kv_local) for _ in range(world_size)]
                dist.all_gather(parts, kv_local.detach().contiguous())
                full = torch.cat(parts, dim=0)
                start = rank * t_local
                left_start = max(0, start - halo)
                prefix = full[left_start:start]
                ctx.halo_len = int(prefix.shape[0])
                ctx.left_start = left_start
                ctx.start = start
                return torch.cat((prefix, kv_local.detach()), dim=0)

            ctx.small_seq = False
            send_tail = kv_local.detach()[-halo:].contiguous()
            recv_halo = torch.empty_like(send_tail)
            ops = []
            if rank < world_size - 1:
                ops.append(dist.P2POp(dist.isend, send_tail, rank + 1))
            if rank > 0:
                ops.append(dist.P2POp(dist.irecv, recv_halo, rank - 1))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            if rank == 0:
                ctx.halo_len = 0
                return kv_local.detach().clone()
            ctx.halo_len = halo
            return torch.cat((recv_halo, kv_local.detach()), dim=0)

        @staticmethod
        def backward(ctx, grad_out):
            if not ctx.needs_input_grad[0]:
                return None, None, None, None
            if not ctx.distributed:
                return grad_out, None, None, None

            g = grad_out.detach()
            if ctx.small_seq:
                # Exact adjoint of slice [left_start : start + t_local] from full [W * t_local, D].
                full_grad = g.new_zeros((ctx.world_size * ctx.t_local, *g.shape[1:]), dtype=torch.float32)
                full_grad[ctx.left_start : ctx.start + ctx.t_local] = g.float()
                dist.all_reduce(full_grad, op=dist.ReduceOp.SUM)
                start = ctx.rank * ctx.t_local
                return full_grad[start : start + ctx.t_local].to(g.dtype).contiguous(), None, None, None

            # Standard case (t_local >= halo): rank > 0 sends grad_out[:halo] back to rank - 1.
            halo = ctx.halo
            grad_local = g[ctx.halo_len :].float().clone()
            send_halo_grad = g[:halo].float().contiguous() if ctx.rank > 0 else None
            recv_tail_grad = (
                torch.empty((halo, *g.shape[1:]), dtype=torch.float32, device=g.device)
                if ctx.rank < ctx.world_size - 1
                else None
            )
            ops = []
            if ctx.rank > 0 and send_halo_grad is not None:
                ops.append(dist.P2POp(dist.isend, send_halo_grad, ctx.rank - 1))
            if ctx.rank < ctx.world_size - 1 and recv_tail_grad is not None:
                ops.append(dist.P2POp(dist.irecv, recv_tail_grad, ctx.rank + 1))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            if recv_tail_grad is not None:
                grad_local[-halo:] += recv_tail_grad
            return grad_local.to(g.dtype), None, None, None

    return _ExchangeSWAHaloFn


def exchange_swa_halo(
    kv_local: Any,
    window: int,
    *,
    rank: int,
    world_size: int,
) -> tuple[Any, int]:
    """Differentiable left-neighbor SWA halo exchange across SP ranks (~130 KB/layer)."""
    halo = max(0, window - 1)
    t_local = kv_local.shape[0]
    out = _get_exchange_swa_halo_fn().apply(kv_local, int(window), int(rank), int(world_size))
    halo_len = int(out.shape[0] - t_local)
    return out, halo_len


def compress_kv_latent_sp(
    x_local: Any,
    positions_full: Any,
    *,
    wkv: Any,
    wgate: Any | None,
    norm_weight: Any,
    compress_ratio: int,
    rms_eps: float,
    full_seq_len: int,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[Any, Any]:
    """Differentiable SP-aware KV compression: project `wkv`/`wgate` locally `[T_local, 512]` BEFORE all-gather.

    Cuts both network bandwidth and peak memory by 10x at 256K (`~0.5 GiB` vs `~8.5 GiB`)
    compared to gathering `[T_full, 5120]` and casting to FP32.
    """
    import torch
    import torch.nn.functional as F

    if compress_ratio not in (1, 2):
        raise ValueError(f"unsupported compress_ratio={compress_ratio}; expected 1 or 2")

    kv_raw_local = F.linear(x_local.float(), wkv.float())

    if compress_ratio == 1:
        kv_raw_full = _sp_all_gather_tokens(kv_raw_local, full_seq_len, world_size, rank=rank)
        latent = rmsnorm(kv_raw_full, norm_weight, rms_eps, backend="torch_ref").to(torch.bfloat16)
        return latent, positions_full

    if wgate is None:
        raise ValueError("compress_ratio=2 requires compressor.wgate.weight")
    num_pairs = full_seq_len // 2
    if num_pairs == 0:
        empty = x_local.new_empty((0, wkv.shape[0]), dtype=torch.bfloat16)
        return empty, positions_full.new_empty((0,))

    score_raw_local = F.linear(x_local.float(), wgate.float())
    # Single coalesced SP all-gather for [kv_raw, score_raw] prevents concurrent collective reordering in backward.
    packed_local = torch.cat((kv_raw_local, score_raw_local), dim=-1)
    packed_full = _sp_all_gather_tokens(packed_local, full_seq_len, world_size, rank=rank)
    kv_raw_full, score_raw_full = packed_full.chunk(2, dim=-1)

    t_even = num_pairs * 2
    kv_pairs = kv_raw_full[:t_even].view(num_pairs, 2, -1)
    score_pairs = score_raw_full[:t_even].view(num_pairs, 2, -1)
    weights = torch.softmax(score_pairs, dim=1)
    pooled = (kv_pairs * weights).sum(dim=1)
    latent = rmsnorm(pooled, norm_weight, rms_eps, backend="torch_ref").to(torch.bfloat16)
    comp_pos = (positions_full[1:t_even:2] // 2) * 2
    return latent, comp_pos


def compress_kv_latent(
    hidden_full: Any,
    positions_full: Any,
    *,
    wkv: Any,
    wgate: Any | None,
    norm_weight: Any,
    compress_ratio: int,
    rms_eps: float,
    backend: str = "torch_ref",
) -> tuple[Any, Any]:
    """Compress `[T, H]` into pre-RoPE normalized latent `[T_comp, 512]` and compressed positions `[T_comp]`."""
    return compress_kv_latent_sp(
        hidden_full,
        positions_full,
        wkv=wkv,
        wgate=wgate,
        norm_weight=norm_weight,
        compress_ratio=compress_ratio,
        rms_eps=rms_eps,
        full_seq_len=hidden_full.shape[0],
        rank=0,
        world_size=1,
    )


def _deterministic_topk(scores: Any, k: int) -> tuple[Any, Any]:
    """Return `(vals, idxs)` matching `torch.sort(scores, dim=-1, descending=True, stable=True)[:, :k]`
    on all valid (`> -inf`, non-NaN) entries, with exact lowest-index-wins tie-breaking.

    Runs in O(N) via `torch.topk` and resolves any boundary ties across all tied rows in one
    vectorized GPU batch (zero per-row Python loops or syncs).
    """
    import torch

    b, n = scores.shape
    if k <= 0 or n == 0:
        return scores.new_empty((b, 0)), torch.empty((b, 0), dtype=torch.int64, device=scores.device)

    neg_inf = float("-inf")
    vals, idxs = torch.topk(scores, k=k, dim=-1, largest=True, sorted=True)

    # Canonicalize internal ties among the selected k items (lowest index first).
    idx_order = torch.argsort(idxs, dim=-1)
    idxs = torch.gather(idxs, -1, idx_order)
    vals = torch.gather(vals, -1, idx_order)
    val_order = torch.argsort(vals, dim=-1, descending=True, stable=True)
    idxs = torch.gather(idxs, -1, val_order)
    vals = torch.gather(vals, -1, val_order)

    # Vectorized boundary-tie resolution when an unselected lower-index entry equals vals[:, -1].
    kth = vals[:, -1:]  # [B, 1]
    kth_valid = kth.squeeze(-1) > neg_inf
    has_tie = kth_valid & ((scores == kth).sum(dim=-1) > (vals == kth).sum(dim=-1))
    if has_tie.any():
        s_tie = scores[has_tie]
        t_tie = kth[has_tie]
        is_gt = s_tie > t_tie
        is_eq = s_tie == t_tie
        need = k - is_gt.sum(dim=-1, keepdim=True)
        selected = is_gt | (is_eq & (is_eq.cumsum(dim=-1) <= need))
        if bool(selected.sum(dim=-1).eq(k).all().item()):
            # nonzero() visits columns in ascending index order, so sel_idx is already sorted ascending.
            sel_idx = selected.nonzero(as_tuple=False)[:, 1].view(-1, k)
            sel_val = torch.gather(s_tie, 1, sel_idx)
            o1 = torch.argsort(sel_val, dim=-1, descending=True, stable=True)
            idxs[has_tie] = torch.gather(sel_idx, 1, o1)
            vals[has_tie] = torch.gather(sel_val, 1, o1)
        else:
            # Defensive fallback if input contains NaN rows.
            sv, si = torch.sort(s_tie, dim=-1, descending=True, stable=True)
            vals[has_tie] = sv[:, :k]
            idxs[has_tie] = si[:, :k]

    return vals, idxs


def indexer_topk_select(
    q_idx_local: Any,
    head_weights_local: Any,
    k_idx_full: Any,
    query_positions_local: Any,
    *,
    compress_ratio: int,
    top_k: int,
    candidate_blocks: Any | None = None,
    candidate_block_size: int = 8,
    emit_candidate_blocks: int = 0,
    query_chunk: int = 64,
    key_chunk: int = 16_384,
    backend: str = "torch_ref",
    monotonic_pos_start: int | None = None,
    monotonic_pos_cap: int | None = None,
) -> tuple[Any, Any | None]:
    """Deterministic DeepSeek-V4.1 indexer scoring and top-k selection with bounded memory at 256K.

    Matches `tilelang/indexer.py`:
      dot   = bf16(q_h . k_j)
      c_h   = bf16(relu(dot) * (w_h / sqrt(index_n_heads * index_head_dim)))
      score = bf16(sum_h c_h)
    Visible compressed entries for query at `pos_q` are `0 .. (pos_q + 1) // compress_ratio - 1`.
    When `candidate_blocks` is provided and covers fewer keys than `t_comp`, scores only those
    deduplicated candidate keys instead of scanning all `t_comp` keys.
    """
    import torch
    import torch.nn.functional as F

    t_local, num_idx_heads, idx_head_dim = q_idx_local.shape
    t_comp = k_idx_full.shape[0]
    device = q_idx_local.device
    out_idx = torch.full((t_local, top_k), -1, dtype=torch.int64, device=device)
    out_cand = (
        torch.full((t_local, emit_candidate_blocks), -1, dtype=torch.int64, device=device)
        if emit_candidate_blocks > 0
        else None
    )
    if t_comp == 0 or t_local == 0:
        return out_idx, out_cand

    weight_scale = 1.0 / math.sqrt(float(num_idx_heads * idx_head_dim))
    w_scaled = (head_weights_local.float() * weight_scale).to(torch.bfloat16)
    use_bf16_tc = backend == "sm121" and q_idx_local.is_cuda
    work_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    k_work = k_idx_full.to(work_dtype)
    num_blocks = math.ceil(t_comp / candidate_block_size)
    neg_inf = float("-inf")
    k_eff = min(top_k, t_comp)

    use_sparse_cand = (
        candidate_blocks is not None
        and out_cand is None
        and (candidate_blocks.shape[1] + 1) * candidate_block_size < t_comp
    )

    if use_sparse_cand:
        assert candidate_blocks is not None
        blk_offs = torch.arange(candidate_block_size, device=device, dtype=torch.int64)
        cand_key_chunk = min(key_chunk, 4_096)
        sparse_q_chunk = min(query_chunk, 128 if use_bf16_tc else 32)
        for start in range(0, t_local, sparse_q_chunk):
            end = min(t_local, start + sparse_q_chunk)
            b = end - start
            q_c = q_idx_local[start:end].to(work_dtype)
            w_c = w_scaled[start:end].float()
            pos_c = query_positions_local[start:end].to(dtype=torch.int64)
            vis_counts = (pos_c + 1) // compress_ratio

            cand_c = candidate_blocks[start:end].to(dtype=torch.int64)
            valid_cand = (cand_c >= 0) & (cand_c < num_blocks)
            cand_clean = torch.where(valid_cand, cand_c, torch.full_like(cand_c, -1))
            last_blk = torch.where(
                vis_counts > 0,
                ((vis_counts - 1).clamp(min=0) // candidate_block_size).clamp(max=num_blocks - 1),
                torch.full_like(vis_counts, -1),
            ).unsqueeze(1)
            blocks_c = torch.cat((cand_clean, last_blk), dim=1)  # [B, C + 1]
            # Sort ascending and deduplicate so every candidate key appears at most once in ascending order.
            b_sorted = blocks_c.sort(dim=-1).values
            dup = torch.zeros_like(b_sorted, dtype=torch.bool)
            dup[:, 1:] = (b_sorted[:, 1:] == b_sorted[:, :-1]) & (b_sorted[:, 1:] >= 0)
            b_sorted = b_sorted.masked_fill(dup, -1)

            m_keys = b_sorted.shape[1] * candidate_block_size
            cand_keys = (b_sorted.unsqueeze(-1) * candidate_block_size + blk_offs.view(1, 1, -1)).reshape(b, m_keys)
            cand_valid = (
                (b_sorted >= 0).unsqueeze(-1).expand(-1, -1, candidate_block_size).reshape(b, m_keys)
                & (cand_keys < vis_counts.unsqueeze(1))
                & (cand_keys < t_comp)
            )

            cand_scores = torch.full((b, m_keys), neg_inf, dtype=torch.float32, device=device)
            for m0 in range(0, m_keys, cand_key_chunk):
                m1 = min(m_keys, m0 + cand_key_chunk)
                sub_valid = cand_valid[:, m0:m1]
                if (not q_idx_local.is_cuda) and (not sub_valid.any()):
                    continue
                sub_keys = cand_keys[:, m0:m1].clamp(0, t_comp - 1)
                k_sub = k_work[sub_keys]  # [B, km, D]
                dots = torch.bmm(q_c, k_sub.transpose(1, 2)).to(torch.bfloat16).float()
                dots.relu_()
                contrib = (dots * w_c.unsqueeze(-1)).to(torch.bfloat16).float()
                del dots, k_sub
                tile_scores = contrib.sum(dim=1).to(torch.bfloat16).float()
                del contrib
                cand_scores[:, m0:m1] = tile_scores.masked_fill(~sub_valid, neg_inf)

            k_sel = min(k_eff, m_keys)
            vals, local_idxs = _deterministic_topk(cand_scores, k_sel)
            global_idxs = torch.gather(cand_keys, 1, local_idxs)
            global_idxs = torch.where(vals > neg_inf, global_idxs, torch.full_like(global_idxs, -1))
            sort_key = torch.where(global_idxs >= 0, global_idxs, torch.full_like(global_idxs, t_comp + 1))
            order = torch.argsort(sort_key, dim=-1, stable=True)
            out_idx[start:end, :k_sel] = torch.gather(global_idxs, -1, order)
        return out_idx, out_cand

    comp_arange = torch.arange(t_comp, device=device, dtype=torch.int64)
    block_arange = torch.arange(num_blocks, device=device, dtype=torch.int64)

    for start in range(0, t_local, query_chunk):
        end = min(t_local, start + query_chunk)
        b = end - start
        q_c = q_idx_local[start:end].to(work_dtype)
        q_flat = q_c.reshape(b * num_idx_heads, idx_head_dim)
        w_c = w_scaled[start:end].float()
        pos_c = query_positions_local[start:end].to(dtype=torch.int64)
        vis_counts = (pos_c + 1) // compress_ratio

        eligible_mask = comp_arange.unsqueeze(0) < vis_counts.unsqueeze(1)
        if candidate_blocks is not None:
            cand_c = candidate_blocks[start:end].to(dtype=torch.int64)
            valid_cand = (cand_c >= 0) & (cand_c < num_blocks)
            cand_blk_mask = torch.zeros((b, num_blocks + 1), dtype=torch.bool, device=device)
            safe_cand = torch.where(valid_cand, cand_c, torch.full_like(cand_c, num_blocks))
            cand_blk_mask.scatter_(1, safe_cand, True)
            last_vis_blk = torch.where(
                vis_counts > 0,
                ((vis_counts - 1).clamp(min=0) // candidate_block_size).clamp(max=num_blocks - 1),
                torch.full_like(vis_counts, num_blocks),
            )
            cand_blk_mask.scatter_(1, last_vis_blk.unsqueeze(1), True)
            cand_blk_mask = cand_blk_mask[:, :num_blocks]
            cand_mask = cand_blk_mask.repeat_interleave(candidate_block_size, dim=1)[:, :t_comp]
            eligible_mask = eligible_mask & cand_mask

        if monotonic_pos_start is not None and monotonic_pos_cap is not None:
            max_pos_chunk = min(monotonic_pos_cap, monotonic_pos_start + end - 1)
            max_k_end = min(t_comp, max(0, (max_pos_chunk + 1) // compress_ratio))
        else:
            max_k_end = t_comp

        masked_scores = torch.full((b, t_comp), neg_inf, dtype=torch.float32, device=device)
        for k0 in range(0, max_k_end, key_chunk):
            k1 = min(max_k_end, k0 + key_chunk)
            tile_mask = eligible_mask[:, k0:k1]
            if (not q_idx_local.is_cuda) and (not tile_mask.any()):
                continue
            dots = torch.matmul(q_flat, k_work[k0:k1].t()).view(b, num_idx_heads, k1 - k0).to(torch.bfloat16).float()
            dots.relu_()
            contrib = (dots * w_c.unsqueeze(-1)).to(torch.bfloat16).float()
            del dots
            tile_scores = contrib.sum(dim=1).to(torch.bfloat16).float()
            del contrib
            masked_scores[:, k0:k1] = tile_scores.masked_fill(~tile_mask, neg_inf)

        vals, idxs = _deterministic_topk(masked_scores, k_eff)
        valid_sel = vals > neg_inf
        idxs = torch.where(valid_sel, idxs, torch.full_like(idxs, -1))
        sort_key = torch.where(idxs >= 0, idxs, torch.full_like(idxs, t_comp + 1))
        order = torch.argsort(sort_key, dim=-1, stable=True)
        idxs = torch.gather(idxs, -1, order)
        out_idx[start:end, :k_eff] = idxs

        if out_cand is not None:
            pad_len = num_blocks * candidate_block_size - t_comp
            s_pad = F.pad(masked_scores, (0, pad_len), value=neg_inf) if pad_len > 0 else masked_scores
            block_scores = s_pad.view(b, num_blocks, candidate_block_size).amax(dim=-1)
            last_blk = ((vis_counts - 1).clamp(min=0) // candidate_block_size).unsqueeze(1)
            has_vis = (vis_counts > 0).unsqueeze(1)
            block_scores = torch.where(
                has_vis & (block_arange.unsqueeze(0) == last_blk),
                torch.full_like(block_scores, float("inf")),
                block_scores,
            )
            cb_eff = min(emit_candidate_blocks, num_blocks)
            bvals, bidxs = _deterministic_topk(block_scores, cb_eff)
            bvalid = bvals > neg_inf
            bidxs = torch.where(bvalid, bidxs, torch.full_like(bidxs, -1))
            out_cand[start:end, :cb_eff] = bidxs

    return out_idx, out_cand


def _sparse_mla_forward_impl(
    q: Any,
    kv_swa_with_halo: Any,
    halo_len: int,
    attn_sink: Any,
    *,
    sliding_window: int,
    kv_indexed: Any | None = None,
    topk_indices: Any | None = None,
    query_chunk: int = 128,
    backend: str = "torch_ref",
) -> tuple[Any, Any]:
    """Chunked forward CSA2 sparse MLA using contiguous SWA windows and batched Tensor Core GEMMs."""
    import torch

    t_local, num_heads, head_dim = q.shape
    device = q.device
    sm_scale = 1.0 / math.sqrt(float(head_dim))

    out = torch.empty((t_local, num_heads, head_dim), dtype=q.dtype, device=device)
    lse = torch.empty((t_local, num_heads), dtype=torch.float32, device=device)
    if t_local == 0:
        return out, lse

    use_bf16_tc = backend == "sm121" and q.is_cuda
    work_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    kv_swa_work = kv_swa_with_halo.to(work_dtype)
    has_idx = (
        kv_indexed is not None
        and topk_indices is not None
        and kv_indexed.shape[0] > 0
        and topk_indices.shape[1] > 0
    )
    kv_idx_work = kv_indexed.to(work_dtype) if has_idx else None
    sink_f32 = attn_sink.float().view(1, num_heads, 1)
    neg_inf = float("-inf")

    for start in range(0, t_local, query_chunk):
        end = min(t_local, start + query_chunk)
        b = end - start
        q_c = q[start:end].to(work_dtype)
        q_flat = q_c.reshape(b * num_heads, head_dim)

        # Contiguous SWA slice [lo : hi] (L <= B + W - 1; zero gather, zero cat).
        lo = max(0, start + halo_len - (sliding_window - 1))
        hi = end + halo_len
        win_len = hi - lo
        kv_win = kv_swa_work[lo:hi]  # [L, D]

        q_pos = torch.arange(start + halo_len, end + halo_len, device=device, dtype=torch.int64)
        k_pos = torch.arange(lo, hi, device=device, dtype=torch.int64)
        swa_valid = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
            k_pos.unsqueeze(0) >= q_pos.unsqueeze(1) - (sliding_window - 1)
        )
        swa_valid_3d = swa_valid.unsqueeze(1)
        swa_scores = mm_f32(q_flat, kv_win.t()).view(b, num_heads, win_len) * sm_scale
        swa_scores.masked_fill_(~swa_valid_3d, neg_inf)
        swa_nonfinite_kv = (not q.is_cuda) and (not bool(torch.isfinite(kv_win).all().item()))

        use_idx_chunk = False
        if has_idx and kv_idx_work is not None and topk_indices is not None:
            idx_c = topk_indices[start:end]
            idx_valid = idx_c >= 0
            use_idx_chunk = True if q.is_cuda else bool(idx_valid.any().item())

        if use_idx_chunk and kv_idx_work is not None:
            idx_clamped = idx_c.clamp(min=0)
            idx_kv = kv_idx_work[idx_clamped]  # [B, K, D]
            idx_kv.masked_fill_(~idx_valid.unsqueeze(-1), 0.0)
            idx_scores = bmm_f32(q_c, idx_kv.transpose(1, 2)) * sm_scale
            idx_scores.masked_fill_(~idx_valid.unsqueeze(1), neg_inf)

            max_s = torch.maximum(
                torch.maximum(swa_scores.amax(dim=-1, keepdim=True), idx_scores.amax(dim=-1, keepdim=True)),
                sink_f32,
            )
            exp_swa = torch.exp(swa_scores - max_s)
            del swa_scores
            exp_idx = torch.exp(idx_scores - max_s)
            del idx_scores
            denom = exp_swa.sum(dim=-1, keepdim=True) + exp_idx.sum(dim=-1, keepdim=True) + torch.exp(sink_f32 - max_s)
            p_swa_f32 = exp_swa / denom
            del exp_swa
            p_idx = (exp_idx / denom).to(work_dtype)
            del exp_idx
            if swa_nonfinite_kv:
                terms = p_swa_f32.unsqueeze(-1) * kv_win.float()[None, None, :, :]
                out_c = torch.where(swa_valid_3d.unsqueeze(-1), terms, 0.0).sum(dim=2)
            else:
                p_swa = p_swa_f32.to(work_dtype).reshape(b * num_heads, win_len)
                out_c = mm_f32(p_swa, kv_win).view(b, num_heads, head_dim)
                del p_swa
            del p_swa_f32
            out_c.add_(bmm_f32(p_idx, idx_kv))
            del p_idx, idx_kv
        else:
            max_s = torch.maximum(swa_scores.amax(dim=-1, keepdim=True), sink_f32)
            exp_swa = torch.exp(swa_scores - max_s)
            del swa_scores
            denom = exp_swa.sum(dim=-1, keepdim=True) + torch.exp(sink_f32 - max_s)
            p_swa_f32 = exp_swa / denom
            del exp_swa
            if swa_nonfinite_kv:
                terms = p_swa_f32.unsqueeze(-1) * kv_win.float()[None, None, :, :]
                out_c = torch.where(swa_valid_3d.unsqueeze(-1), terms, 0.0).sum(dim=2)
            else:
                p_swa = p_swa_f32.to(work_dtype).reshape(b * num_heads, win_len)
                out_c = mm_f32(p_swa, kv_win).view(b, num_heads, head_dim)
                del p_swa
            del p_swa_f32

        out[start:end] = out_c.to(q.dtype)
        lse[start:end] = (max_s + torch.log(denom)).squeeze(-1)

    return out, lse


@lru_cache(maxsize=1)
def _get_sparse_mla_fn():
    import torch

    class _SparseMLAFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q,
            kv_swa_with_halo,
            kv_indexed,
            attn_sink,
            topk_indices,
            halo_len: int,
            sliding_window: int,
            query_chunk: int,
            backend: str,
        ):
            out, lse = _sparse_mla_forward_impl(
                q.detach(),
                kv_swa_with_halo.detach(),
                halo_len,
                attn_sink.detach(),
                sliding_window=sliding_window,
                kv_indexed=kv_indexed.detach() if kv_indexed is not None else None,
                topk_indices=topk_indices,
                query_chunk=query_chunk,
                backend=backend,
            )
            # Do not save `out`: backward computes exact FP32 `D = sum(p * dp)` directly,
            # fixing BF16-rounded `out` cancellation and saving ~1.85 GiB at 243K tokens.
            ctx.save_for_backward(q, kv_swa_with_halo, kv_indexed, lse, topk_indices)
            ctx.halo_len = halo_len
            ctx.sliding_window = sliding_window
            ctx.query_chunk = query_chunk
            ctx.backend = backend
            ctx.mark_non_differentiable(lse)
            return out, lse

        @staticmethod
        def backward(ctx, grad_out, _grad_lse):
            q, kv_swa_with_halo, kv_indexed, lse, topk_indices = ctx.saved_tensors
            need_dq = ctx.needs_input_grad[0]
            need_dkv_swa = ctx.needs_input_grad[1]
            need_dkv_idx = kv_indexed is not None and ctx.needs_input_grad[2]
            if not (need_dq or need_dkv_swa or need_dkv_idx):
                return None, None, None, None, None, None, None, None, None

            dq, dkv_swa, dkv_idx = sparse_mla_backward_chunked(
                grad_out,
                q,
                None,
                lse,
                kv_swa_with_halo,
                ctx.halo_len,
                sliding_window=ctx.sliding_window,
                kv_indexed=kv_indexed,
                topk_indices=topk_indices,
                need_dq=need_dq,
                need_dkv_swa=need_dkv_swa,
                need_dkv_idx=need_dkv_idx,
                query_chunk=ctx.query_chunk,
                backend=ctx.backend,
            )
            return dq, dkv_swa, dkv_idx, None, None, None, None, None, None

    return _SparseMLAFn


def sparse_mla_forward_ref(
    q: Any,
    kv_swa_with_halo: Any,
    halo_len: int,
    attn_sink: Any,
    *,
    sliding_window: int,
    kv_indexed: Any | None = None,
    topk_indices: Any | None = None,
    query_chunk: int = 128,
    backend: str = "torch_ref",
) -> tuple[Any, Any]:
    """Differentiable CSA2 sparse MLA forward + chunked analytical backward over `[SWA | indexed]`."""
    return _get_sparse_mla_fn().apply(
        q,
        kv_swa_with_halo,
        kv_indexed,
        attn_sink,
        topk_indices,
        int(halo_len),
        int(sliding_window),
        int(query_chunk),
        backend,
    )


def wo_projection_forward(
    attn_out: Any,
    cos: Any,
    sin: Any,
    *,
    wo_a_weight: Any,
    wo_a_scale: Any | None,
    wo_b_weight: Any,
    wo_b_scale: Any | None,
    o_groups: int,
    o_lora_rank: int,
    lora_wo_b: tuple[Any, Any, float] | None = None,
    backend: str = "torch_ref",
) -> Any:
    """Inverse RoPE on last 64 dims -> grouped `wo_a` -> `wo_b` (+ optional LoRA)."""
    import torch

    t_local, num_heads, head_dim = attn_out.shape
    heads_per_group = num_heads // o_groups
    k_per_group = heads_per_group * head_dim
    can_grouped = wo_a_scale is None or (o_lora_rank % 32 == 0 and k_per_group % 32 == 0)
    wo_chunk = 8_192

    def _project_wo_a_slice(a_slice: Any, c_slice: Any, s_slice: Any) -> Any:
        s_len = a_slice.shape[0]
        o_g = apply_rope_tail_interleaved(a_slice, c_slice, s_slice, inverse=True).reshape(
            s_len, o_groups, k_per_group
        )
        if can_grouped:
            return linear_grouped_quant_or_bf16(
                o_g, wo_a_weight, wo_a_scale, groups=o_groups, backend=backend
            )
        group_outs = []
        for g in range(o_groups):
            r0, r1 = g * o_lora_rank, (g + 1) * o_lora_rank
            w_g = wo_a_weight[r0:r1]
            s_g = wo_a_scale[r0 // 32 : r1 // 32] if wo_a_scale is not None else None
            group_outs.append(linear_quant_or_bf16(o_g[:, g, :], w_g, s_g, backend=backend))
        return torch.cat(group_outs, dim=-1)

    if t_local <= wo_chunk:
        mid = _project_wo_a_slice(attn_out, cos, sin)
    else:
        mid_chunks = [
            _project_wo_a_slice(a_c, c_c, s_c)
            for a_c, c_c, s_c in zip(
                torch.split(attn_out, wo_chunk, dim=0),
                torch.split(cos, wo_chunk, dim=0),
                torch.split(sin, wo_chunk, dim=0),
            )
        ]
        mid = torch.cat(mid_chunks, dim=0)
        del mid_chunks
    del attn_out

    la, lb, lscale = lora_wo_b if lora_wo_b is not None else (None, None, 0.0)
    return linear_quant_or_bf16(
        mid, wo_b_weight, wo_b_scale, lora_a=la, lora_b=lb, lora_scaling=lscale, backend=backend
    )


def compute_compressed_kv_for_source(
    layer_id: int,
    x_local: Any,
    positions_full: Any,
    weights: dict[str, Any],
    cfg: DeepSeekV41Config,
    *,
    inv_freq: Any,
    full_seq_len: int,
    rank: int,
    world_size: int,
) -> tuple[Any, Any, Any]:
    """Compute `(kv_comp_post_rope, pre_rope_latent, comp_pos)` for a KV source layer."""
    prefix = f"layers.{layer_id}.attn"
    pre_rope_latent, comp_pos = compress_kv_latent_sp(
        x_local,
        positions_full,
        wkv=weights[f"{prefix}.compressor.wkv.weight"],
        wgate=weights.get(f"{prefix}.compressor.wgate.weight"),
        norm_weight=weights[f"{prefix}.compressor.norm.weight"],
        compress_ratio=cfg.compress_ratios[layer_id],
        rms_eps=cfg.rms_norm_eps,
        full_seq_len=full_seq_len,
        rank=rank,
        world_size=world_size,
    )
    cos_comp, sin_comp = build_cos_sin(comp_pos, inv_freq)
    kv_comp = apply_rope_tail_interleaved(pre_rope_latent, cos_comp, sin_comp, inverse=False)
    return kv_comp, pre_rope_latent, comp_pos


def attention_layer_forward(
    layer_id: int,
    x_local: Any,
    positions_local: Any,
    positions_full: Any,
    weights: dict[str, Any],
    cfg: DeepSeekV41Config,
    shared: AttentionSharedState,
    *,
    inv_freq: Any,
    full_seq_len: int,
    rank: int,
    world_size: int,
    lora_tensors: dict[str, tuple[Any, Any, float]] | None = None,
    backend: str = "torch_ref",
    skip_kv_compress: bool = False,
    monotonic_positions: bool = False,
) -> tuple[Any, Any]:
    """Run one differentiable DeepSeek-V4.1 attention layer under SP=world_size."""
    import torch

    prefix = f"layers.{layer_id}.attn"
    lora_tensors = lora_tensors or {}
    t_local = x_local.shape[0]
    compress_ratio = cfg.compress_ratios[layer_id]

    cos_local, sin_local = build_cos_sin(positions_local, inv_freq)

    wqa_lora = lora_tensors.get(f"{prefix}.wq_a.weight", (None, None, 0.0))
    wkv_lora = lora_tensors.get(f"{prefix}.wkv.weight", (None, None, 0.0))
    wob_lora = lora_tensors.get(f"{prefix}.wo_b.weight", (None, None, 0.0))

    qr = linear_quant_or_bf16(
        x_local,
        weights[f"{prefix}.wq_a.weight"],
        weights.get(f"{prefix}.wq_a.scale"),
        lora_a=wqa_lora[0], lora_b=wqa_lora[1], lora_scaling=wqa_lora[2],
        backend=backend,
    )
    qr = rmsnorm(qr, weights[f"{prefix}.q_norm.weight"], cfg.rms_norm_eps, backend=backend)

    kv_swa = linear_quant_or_bf16(
        x_local,
        weights[f"{prefix}.wkv.weight"],
        weights.get(f"{prefix}.wkv.scale"),
        lora_a=wkv_lora[0], lora_b=wkv_lora[1], lora_scaling=wkv_lora[2],
        backend=backend,
    )
    kv_swa = rmsnorm(kv_swa, weights[f"{prefix}.kv_norm.weight"], cfg.rms_norm_eps, backend=backend)
    kv_swa = apply_rope_tail_interleaved(kv_swa, cos_local, sin_local, inverse=False)

    q = linear_quant_or_bf16(
        qr,
        weights[f"{prefix}.wq_b.weight"],
        weights.get(f"{prefix}.wq_b.scale"),
        backend=backend,
    ).view(t_local, cfg.num_attention_heads, cfg.head_dim)
    q = apply_rope_tail_interleaved(q, cos_local, sin_local, inverse=False)

    # Zero SP padded tail tokens via scalar 0.0 torch.where (cleanses non-finite tail slots with 0 extra zeros_like buffer).
    sp_start = rank * t_local
    if sp_start + t_local > full_seq_len:
        valid_n = max(0, full_seq_len - sp_start)
        valid_mask = torch.arange(t_local, device=x_local.device) < valid_n
        kv_swa = torch.where(valid_mask.unsqueeze(-1), kv_swa, 0.0)
        q = torch.where(valid_mask.view(t_local, 1, 1), q, 0.0)

    # 2. Sliding-window left-neighbor halo exchange across SP ranks (~130 KB/layer).
    kv_swa_halo, halo_len = exchange_swa_halo(
        kv_swa, cfg.sliding_window, rank=rank, world_size=world_size
    )

    # 3. Compressed KV source layers ([2, 8, 14, 20]): project locally [T_local, 512] before SP gather.
    if layer_id in cfg.kv_source_layer_ids and not skip_kv_compress:
        kv_comp, pre_rope_latent, comp_pos = compute_compressed_kv_for_source(
            layer_id,
            x_local,
            positions_full,
            weights,
            cfg,
            inv_freq=inv_freq,
            full_seq_len=full_seq_len,
            rank=rank,
            world_size=world_size,
        )
        shared.kv_cache_by_source[layer_id] = kv_comp
        shared.kv_pos_by_source[layer_id] = comp_pos
        shared.active_kv_source_layer = layer_id

        # Indexer K is only needed when computing top-k (skip during checkpoint recompute!).
        if shared.precomputed_topk_by_layer is None:
            cos_comp, sin_comp = build_cos_sin(comp_pos, inv_freq)
            with torch.no_grad():
                idx_k = linear_quant_or_bf16(
                    pre_rope_latent.detach(), weights[f"{prefix}.indexer.wk.weight"], None, backend=backend
                )
                idx_k = rmsnorm(idx_k, weights[f"{prefix}.indexer.k_norm.weight"], cfg.rms_norm_eps, backend=backend)
                idx_k = apply_rope_tail_interleaved(idx_k, cos_comp, sin_comp, inverse=False)
                shared.idx_k_by_source[layer_id] = idx_k

    # 4. Indexer source layers ([2, 8, 14, 20, 24, 28, 32, 36]): select or reuse top-k compressed indices.
    if layer_id in cfg.index_source_layer_ids:
        if shared.precomputed_topk_by_layer is not None and layer_id in shared.precomputed_topk_by_layer:
            shared.active_topk_indices = shared.precomputed_topk_by_layer[layer_id].to(
                device=x_local.device, dtype=torch.int64
            )
        else:
            kv_src = active_source_layer(layer_id, cfg.kv_source_layer_ids)
            assert kv_src is not None
            idx_k_full = shared.idx_k_by_source[kv_src]
            with torch.no_grad():
                iq = linear_quant_or_bf16(
                    qr.detach(),
                    weights[f"{prefix}.indexer.wq_b.weight"],
                    weights.get(f"{prefix}.indexer.wq_b.scale"),
                    backend=backend,
                ).view(t_local, cfg.index_n_heads, cfg.index_head_dim)
                iq = apply_rope_tail_interleaved(iq, cos_local, sin_local, inverse=False)
                iw = linear_quant_or_bf16(
                    x_local.detach(), weights[f"{prefix}.indexer.weights_proj.weight"], None, backend=backend
                )
                use_cand = (
                    shared.candidate_blocks
                    if layer_id > cfg.candidate_source_layer_id and cfg.candidate_topk_blocks > 0
                    else None
                )
                emit_cand = cfg.candidate_topk_blocks if layer_id == cfg.candidate_source_layer_id else 0
                idx_q_chunk = 256 if (backend == "sm121" and iq.is_cuda) else 64
                topk_idx, cand_out = indexer_topk_select(
                    iq,
                    iw,
                    idx_k_full,
                    positions_local,
                    compress_ratio=compress_ratio,
                    top_k=cfg.index_topk,
                    candidate_blocks=use_cand,
                    candidate_block_size=cfg.candidate_block_size,
                    emit_candidate_blocks=emit_cand,
                    query_chunk=idx_q_chunk,
                    backend=backend,
                    monotonic_pos_start=(sp_start if monotonic_positions else None),
                    monotonic_pos_cap=(max(0, full_seq_len - 1) if monotonic_positions else None),
                )
            shared.active_topk_indices = topk_idx
            if shared.saved_topk_by_layer is not None:
                shared.saved_topk_by_layer[layer_id] = topk_idx.to(torch.int32)
            if cand_out is not None:
                shared.candidate_blocks = cand_out

    # 5. CSA2 Sparse MLA forward over [SWA | indexed].
    if compress_ratio > 0:
        kv_src = active_source_layer(layer_id, cfg.kv_source_layer_ids)
        idx_src = active_source_layer(layer_id, cfg.index_source_layer_ids)
        assert kv_src is not None and idx_src is not None
        kv_indexed = shared.kv_cache_by_source[kv_src]
        if shared.precomputed_topk_by_layer is not None and idx_src in shared.precomputed_topk_by_layer:
            topk_indices = shared.precomputed_topk_by_layer[idx_src].to(
                device=x_local.device, dtype=torch.int64
            )
        else:
            topk_indices = shared.active_topk_indices
    else:
        kv_indexed = None
        topk_indices = None

    mla_chunk = 256 if (backend == "sm121" and q.is_cuda) else 128
    attn_out, lse = sparse_mla_forward_ref(
        q,
        kv_swa_halo,
        halo_len,
        weights[f"{prefix}.attn_sink"],
        sliding_window=cfg.sliding_window,
        kv_indexed=kv_indexed,
        topk_indices=topk_indices,
        query_chunk=mla_chunk,
        backend=backend,
    )
    del q, kv_swa_halo

    # 6. Inverse RoPE -> grouped wo_a -> wo_b (+ LoRA); pop attn_box so 3.7 GiB attn_out frees inside wo_projection_forward.
    attn_box = [attn_out]
    del attn_out
    out = wo_projection_forward(
        attn_box.pop(),
        cos_local,
        sin_local,
        wo_a_weight=weights[f"{prefix}.wo_a.weight"],
        wo_a_scale=weights.get(f"{prefix}.wo_a.scale"),
        wo_b_weight=weights[f"{prefix}.wo_b.weight"],
        wo_b_scale=weights.get(f"{prefix}.wo_b.scale"),
        o_groups=cfg.o_groups,
        o_lora_rank=cfg.o_lora_rank,
        lora_wo_b=wob_lora,
        backend=backend,
    )
    return out, lse
