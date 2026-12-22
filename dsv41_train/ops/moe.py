"""DeepSeek-V4.1-Flash MoE router (`sqrtsoftplus` + `noaux_tc`), differentiable EP=8 dispatch/combine, and shared expert."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

from ..config import DeepSeekV41Config
from ..kernels.moe_mxfp4_bwd import local_mxfp4_experts_backward
from ..kernels.moe_mxfp4_grouped import (
    GROUPED_TRITON_MAX_ROWS,
    build_expert_offsets,
    get_packed_layer_experts,
    grouped_mxfp4_nt,
    triton_swiglu_weighted_fwd,
)
from ..quant import dequant_mxfp4_packed, dequant_mxfp4_packed_bf16, linear_quant_or_bf16, swiglu_clamped
from .exchange import exchange_rows


@lru_cache(maxsize=1)
def _get_route_sqrtsoftplus_fn():
    import torch
    import torch.nn.functional as F

    class _RouteSqrtSoftplusFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, gate_weight, gate_bias, num_experts_per_tok: int, routed_scaling_factor: float):
            logits = F.linear(x.detach().float(), gate_weight.detach().float())
            scores_wo_bias = torch.sqrt(F.softplus(logits))
            scores_biased = scores_wo_bias + gate_bias.detach().float().unsqueeze(0)

            # Deterministic top-k selection (stable on ties: lower expert ID wins).
            topk_idx = torch.sort(scores_biased, dim=-1, descending=True, stable=True).indices[
                :, :num_experts_per_tok
            ].to(torch.int64)
            topk_u = scores_wo_bias.gather(1, topk_idx)
            topk_sum = topk_u.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = ((topk_u / topk_sum) * routed_scaling_factor).to(torch.float32)

            ctx.save_for_backward(scores_wo_bias, topk_idx, topk_weights, gate_weight)
            ctx.routed_scaling_factor = routed_scaling_factor
            ctx.x_dtype = x.dtype
            ctx.mark_non_differentiable(topk_idx)
            return topk_idx, topk_weights

        @staticmethod
        def backward(ctx, _grad_idx, grad_topk_weights):
            scores_wo_bias, topk_idx, topk_weights, gate_weight = ctx.saved_tensors
            if not ctx.needs_input_grad[0] or grad_topk_weights is None:
                return None, None, None, None, None

            # Exact analytical backward matching TileKernels `moe_topk_gate_backward`.
            u = scores_wo_bias.float()
            valid = topk_idx >= 0
            idx = topk_idx.clamp(min=0)
            u_j = u.gather(1, idx) * valid
            g = grad_topk_weights.detach().float() * valid
            w = topk_weights.float()

            topk_sum = u_j.sum(dim=-1, keepdim=True) + 1e-20
            route_grad = (
                (ctx.routed_scaling_factor * g - (g * w).sum(dim=-1, keepdim=True)) / topk_sum
            ) * valid
            grad_u = torch.zeros_like(u).scatter_add_(1, idx, route_grad)
            # dy/dx for y = sqrt(softplus(x)): sigmoid(x) / (2y) = -expm1(-y^2) / (2y)
            dydx = torch.where(u > 0, -torch.expm1(-(u * u)) / (2.0 * u), torch.zeros_like(u))
            dlogits = dydx * grad_u
            dx = dlogits @ gate_weight.detach().float()
            return dx.to(ctx.x_dtype), None, None, None, None

    return _RouteSqrtSoftplusFn


def route_tokens_sqrtsoftplus(
    x: Any,
    gate_weight: Any,
    gate_bias: Any,
    *,
    num_experts_per_tok: int = 6,
    routed_scaling_factor: float = 1.5,
) -> tuple[Any, Any]:
    """Differentiable DeepSeek-V4.1 top-k router matching `tile_kernels/torch/topk.py`."""
    return _get_route_sqrtsoftplus_fn().apply(
        x, gate_weight, gate_bias, int(num_experts_per_tok), float(routed_scaling_factor)
    )


def _validate_expert_ids(flat_e: Any, n_routed_experts: int) -> None:
    if flat_e.numel() == 0:
        return
    max_e = int(flat_e.max().item())
    if max_e >= n_routed_experts:
        raise ValueError(f"expert id {max_e} out of bounds for n_routed_experts={n_routed_experts}")


def _exchange_ep_counts(
    send_counts: Any, rank: int, world_size: int
) -> tuple[list[int], list[int], int, int]:
    """Exchange `[W, W]` EP token counts in one 512-byte collective and compute global `max_recv`."""
    import torch
    import torch.distributed as dist

    if dist.get_backend() == "nccl":
        all_counts = torch.empty((world_size, world_size), dtype=torch.int64, device=send_counts.device)
        dist.all_gather_into_tensor(all_counts, send_counts.contiguous())
        counts_mat = all_counts.cpu().tolist()
    else:
        parts = [torch.empty_like(send_counts) for _ in range(world_size)]
        dist.all_gather(parts, send_counts.contiguous())
        counts_mat = torch.stack(parts, dim=0).cpu().tolist()

    in_splits = [int(x) for x in counts_mat[rank]]
    out_splits = [int(counts_mat[s][rank]) for s in range(world_size)]
    total_recv = sum(out_splits)
    max_recv = max(sum(int(counts_mat[s][d]) for s in range(world_size)) for d in range(world_size))
    return in_splits, out_splits, total_recv, max_recv


def _pack_ew_meta(send_e: Any, send_w: Any) -> Any:
    """Pack `(local_expert_id int64, route_weight float32)` into `[N, 2]` int32 for 1 `all_to_all_single`."""
    import torch

    return torch.stack(
        (send_e.to(torch.int32), send_w.to(torch.float32).contiguous().view(torch.int32)),
        dim=-1,
    ).contiguous()


def _unpack_ew_meta(recv_ew: Any) -> tuple[Any, Any]:
    """Unpack `[N, 2]` int32 into `(recv_e int64, recv_w float32)`."""
    import torch

    recv_e = recv_ew[:, 0].to(torch.int64)
    recv_w = recv_ew[:, 1].contiguous().view(torch.float32)
    return recv_e, recv_w


def _build_ep_waves(
    in_splits: list[int],
    out_splits: list[int],
    num_waves: int,
    device: Any,
) -> list[tuple[list[int], list[int], Any]]:
    """Deterministically split each `(src, dst)` block across `num_waves` synchronized subwaves.

    Because every sender and receiver applies the identical `divmod(n, num_waves)` rule to
    `in_splits[d]` and `out_splits[s]`, `wave_in_splits` and `wave_out_splits` match across
    all ranks with zero extra count collectives while capping peak receive memory.
    """
    import torch

    world_size = len(in_splits)
    in_offsets: list[int] = []
    acc = 0
    for n in in_splits:
        in_offsets.append(acc)
        acc += n
    cur_in = [0] * world_size

    waves: list[tuple[list[int], list[int], Any]] = []
    for w in range(num_waves):
        w_in: list[int] = []
        w_out: list[int] = []
        chunks: list[Any] = []
        for d in range(world_size):
            base_in, rem_in = divmod(in_splits[d], num_waves)
            cnt_in = base_in + (1 if w < rem_in else 0)
            w_in.append(cnt_in)
            if cnt_in > 0:
                start = in_offsets[d] + cur_in[d]
                chunks.append(torch.arange(start, start + cnt_in, device=device, dtype=torch.int64))
                cur_in[d] += cnt_in

            base_out, rem_out = divmod(out_splits[d], num_waves)
            w_out.append(base_out + (1 if w < rem_out else 0))

        perm_idx = (
            torch.cat(chunks, dim=0)
            if chunks
            else torch.empty((0,), device=device, dtype=torch.int64)
        )
        waves.append((w_in, w_out, perm_idx))
    return waves


def _accumulate_routed_to_tokens(
    restored: Any,
    flat_tok: Any,
    *,
    num_tokens: int,
    topk: int,
    all_valid: bool,
    out_dtype: Any,
) -> Any:
    """Sum `[R, H]` routed outputs into `[num_tokens, H]` in FP32 without materializing `[R, H]` FP32."""
    import torch

    hidden = restored.shape[1]
    acc = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=restored.device)
    if restored.shape[0] == 0:
        return acc.to(out_dtype)
    if all_valid and restored.shape[0] == num_tokens * topk:
        for k in range(topk):
            acc.add_(restored[k::topk])
        return acc.to(out_dtype)
    # Partial-mask fallback: slice in bounded 8192-row blocks so FP32 temp stays <= 160 MiB.
    step = 8_192
    for s0 in range(0, restored.shape[0], step):
        s1 = min(restored.shape[0], s0 + step)
        acc.index_add_(0, flat_tok[s0:s1], restored[s0:s1].float())
    return acc.to(out_dtype)


def _run_local_mxfp4_experts(
    routed_x: Any,
    local_expert_ids: Any,
    route_weights: Any,
    *,
    layer_id: int,
    expert_start: int,
    experts_per_rank: int,
    weights: dict[str, Any],
    swiglu_limit: float,
    backend: str = "torch_ref",
    known_valid: bool = False,
) -> Any:
    """Evaluate local MXFP4 routed experts with single-sort grouping and in-place output reuse."""
    import torch
    import torch.nn.functional as F

    r_count = routed_x.shape[0]
    if r_count == 0:
        return torch.zeros_like(routed_x)

    if known_valid:
        all_valid = True
        valid_e = local_expert_ids
        scatter_idx = torch.argsort(valid_e, stable=True)
    else:
        valid_mask = (local_expert_ids >= 0) & (local_expert_ids < experts_per_rank)
        all_valid = bool(valid_mask.all().item())
        if all_valid:
            valid_e = local_expert_ids
            scatter_idx = torch.argsort(valid_e, stable=True)
        else:
            valid_pos = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                return torch.zeros_like(routed_x)
            valid_e = local_expert_ids[valid_pos]
            scatter_idx = valid_pos[torch.argsort(valid_e, stable=True)]

    use_bf16_tc = backend == "sm121" and routed_x.is_cuda
    packed = (
        get_packed_layer_experts(
            weights, layer_id, expert_start=expert_start, experts_per_rank=experts_per_rank
        )
        if use_bf16_tc
        else None
    )
    if (
        packed is not None
        and (packed[0].shape[2] * 2) % 64 == 0
        and (packed[2].shape[2] * 2) % 64 == 0
    ):
        w13_u8, w13_sc, w2_u8, w2_sc = packed
        if r_count <= GROUPED_TRITON_MAX_ROWS:
            offs = build_expert_offsets(valid_e, experts_per_rank)
            x_sorted = routed_x[scatter_idx].contiguous()
            w_sorted = route_weights[scatter_idx].contiguous()

            gate_up = grouped_mxfp4_nt(x_sorted, w13_u8, w13_sc, offs, out_dtype=torch.bfloat16)
            act = triton_swiglu_weighted_fwd(gate_up, w_sorted, clamp_value=swiglu_limit)
            del gate_up, w_sorted

            if routed_x.dtype in (torch.bfloat16, torch.float32):
                grouped_mxfp4_nt(act, w2_u8, w2_sc, offs, out_dtype=routed_x.dtype, out=x_sorted)
            else:
                y_f32 = grouped_mxfp4_nt(act, w2_u8, w2_sc, offs, out_dtype=torch.float32)
                x_sorted.copy_(y_f32.to(routed_x.dtype))
                del y_f32
            del act

            out = torch.empty_like(routed_x) if all_valid else torch.zeros_like(routed_x)
            out[scatter_idx] = x_sorted
            del x_sorted
            return out

        # Large-batch compute-bound regime (r_count > 6,144): single packed-w13 dequant + cuBLAS GEMM
        # + 1-launch fused Triton SwiGLU + w2 cuBLAS GEMM (~68 MiB peak expert weight buffer).
        counts = torch.bincount(valid_e, minlength=experts_per_rank).tolist()
        x_bf16_sorted = routed_x[scatter_idx].to(torch.bfloat16).contiguous()
        w_sorted = route_weights[scatter_idx].contiguous()
        offset = 0
        for local_e in range(experts_per_rank):
            cnt = counts[local_e]
            if cnt == 0:
                continue
            end = offset + cnt
            x_e = x_bf16_sorted[offset:end]
            w_e = w_sorted[offset:end]

            w13_bf16 = dequant_mxfp4_packed_bf16(w13_u8[local_e], w13_sc[local_e])
            gu_e = F.linear(x_e, w13_bf16)
            del w13_bf16

            act_e = triton_swiglu_weighted_fwd(gu_e, w_e, clamp_value=swiglu_limit)
            del gu_e

            w2_bf16 = dequant_mxfp4_packed_bf16(w2_u8[local_e], w2_sc[local_e])
            torch.mm(act_e, w2_bf16.t(), out=x_bf16_sorted[offset:end])
            del w2_bf16, act_e
            offset = end

        del w_sorted
        out = torch.empty_like(routed_x) if all_valid else torch.zeros_like(routed_x)
        out[scatter_idx] = x_bf16_sorted.to(routed_x.dtype)
        del x_bf16_sorted
        return out

    counts = torch.bincount(valid_e, minlength=experts_per_rank).tolist()
    x_sorted = routed_x[scatter_idx].contiguous()
    w_sorted = route_weights[scatter_idx].contiguous()
    prefix = f"layers.{layer_id}.ffn.experts"
    offset = 0
    for local_e in range(experts_per_rank):
        cnt = counts[local_e]
        if cnt == 0:
            continue
        end = offset + cnt
        x_e = x_sorted[offset:end]
        w_e = w_sorted[offset:end]
        global_e = expert_start + local_e

        if use_bf16_tc:
            x_bf16 = x_e.to(torch.bfloat16)
            w1_bf16 = dequant_mxfp4_packed_bf16(
                weights[f"{prefix}.{global_e}.w1.weight"],
                weights[f"{prefix}.{global_e}.w1.scale"],
            )
            w3_bf16 = dequant_mxfp4_packed_bf16(
                weights[f"{prefix}.{global_e}.w3.weight"],
                weights[f"{prefix}.{global_e}.w3.scale"],
            )
            gate = F.linear(x_bf16, w1_bf16)
            up = F.linear(x_bf16, w3_bf16)
            del w1_bf16, w3_bf16

            act = swiglu_clamped(gate, up, clamp_value=swiglu_limit, row_weights=w_e)
            del gate, up

            w2_bf16 = dequant_mxfp4_packed_bf16(
                weights[f"{prefix}.{global_e}.w2.weight"],
                weights[f"{prefix}.{global_e}.w2.scale"],
            )
            y_e = F.linear(act.to(torch.bfloat16), w2_bf16).to(routed_x.dtype)
            del w2_bf16, act
        else:
            w1_f32 = dequant_mxfp4_packed(
                weights[f"{prefix}.{global_e}.w1.weight"],
                weights[f"{prefix}.{global_e}.w1.scale"],
            )
            w3_f32 = dequant_mxfp4_packed(
                weights[f"{prefix}.{global_e}.w3.weight"],
                weights[f"{prefix}.{global_e}.w3.scale"],
            )
            gate = F.linear(x_e.float(), w1_f32)
            up = F.linear(x_e.float(), w3_f32)
            del w1_f32, w3_f32

            act = swiglu_clamped(gate, up, clamp_value=swiglu_limit, row_weights=w_e)
            del gate, up

            w2_f32 = dequant_mxfp4_packed(
                weights[f"{prefix}.{global_e}.w2.weight"],
                weights[f"{prefix}.{global_e}.w2.scale"],
            )
            y_e = F.linear(act.float(), w2_f32).to(routed_x.dtype)
            del w2_f32, act

        # Overwrite x_sorted in-place (x_e is never read again) to avoid holding a separate y_sorted buffer.
        x_sorted[offset:end] = y_e
        offset = end

    del w_sorted
    out = torch.empty_like(routed_x) if all_valid else torch.zeros_like(routed_x)
    out[scatter_idx] = x_sorted
    del x_sorted
    return out


@lru_cache(maxsize=1)
def _get_ep_routed_experts_fn():
    import torch
    import torch.distributed as dist

    class _EPRoutedExpertsFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_local,
            topk_weights,
            topk_idx,
            layer_id: int,
            weights: dict[str, Any],
            cfg: DeepSeekV41Config,
            rank: int,
            world_size: int,
            chunk_tokens: int,
            backend: str,
            known_valid: bool = False,
            cached_out: Any | None = None,
        ):
            ctx.save_for_backward(x_local, topk_weights, topk_idx)
            ctx.layer_id = layer_id
            ctx.weights = weights
            ctx.cfg = cfg
            ctx.rank = rank
            ctx.world_size = world_size
            ctx.chunk_tokens = chunk_tokens
            ctx.backend = backend
            ctx.known_valid = known_valid

            if cached_out is not None:
                return cached_out.detach().view_as(cached_out)

            t_local, hidden = x_local.shape
            topk = topk_idx.shape[1]
            experts_per_rank = cfg.n_routed_experts // world_size
            expert_start = rank * experts_per_rank
            device = x_local.device
            distributed = world_size > 1 and dist.is_initialized()

            xd = x_local.detach()
            wd = topk_weights.detach().float()
            out = torch.zeros((t_local, hidden), dtype=xd.dtype, device=device)

            with torch.no_grad():
                for c_start in range(0, t_local, chunk_tokens):
                    c_end = min(t_local, c_start + chunk_tokens)
                    x_c = xd[c_start:c_end]
                    idx_c = topk_idx[c_start:c_end]
                    w_c = wd[c_start:c_end]
                    c = c_end - c_start

                    flat_e = idx_c.reshape(-1)
                    flat_w = w_c.reshape(-1)
                    flat_tok = torch.arange(c, device=device, dtype=torch.int64).repeat_interleave(topk)

                    if known_valid:
                        all_valid = True
                    else:
                        valid_mask = flat_e >= 0
                        all_valid = bool(valid_mask.all().item())
                        if not all_valid:
                            flat_e = flat_e[valid_mask]
                            flat_w = flat_w[valid_mask]
                            flat_tok = flat_tok[valid_mask]
                        _validate_expert_ids(flat_e, cfg.n_routed_experts)

                    if not distributed:
                        if flat_e.numel() == 0:
                            continue
                        routed_x = x_c[flat_tok]
                        local_e = flat_e - expert_start
                        y_flat = _run_local_mxfp4_experts(
                            routed_x,
                            local_e,
                            flat_w,
                            layer_id=layer_id,
                            expert_start=expert_start,
                            experts_per_rank=experts_per_rank,
                            weights=weights,
                            swiglu_limit=cfg.swiglu_limit,
                            backend=backend,
                            known_valid=(known_valid and world_size == 1),
                        )
                        del routed_x
                        out[c_start:c_end] = _accumulate_routed_to_tokens(
                            y_flat, flat_tok, num_tokens=c, topk=topk, all_valid=all_valid, out_dtype=xd.dtype
                        )
                        del y_flat
                        continue

                    dst_rank = flat_e // experts_per_rank
                    perm = torch.argsort(dst_rank, stable=True)
                    inv_perm = torch.empty_like(perm)
                    inv_perm[perm] = torch.arange(perm.numel(), device=device)
                    tok_perm = flat_tok[perm]

                    send_e = (flat_e[perm] % experts_per_rank).contiguous()
                    send_w = flat_w[perm].contiguous()

                    send_counts = torch.bincount(dst_rank, minlength=world_size).to(torch.int64)
                    in_splits, out_splits, total_recv, max_recv = _exchange_ep_counts(
                        send_counts, rank, world_size
                    )
                    max_recv_budget = max(1, chunk_tokens * topk)
                    num_waves = max(1, math.ceil(max_recv / max_recv_budget)) if max_recv > 0 else 1

                    if num_waves == 1:
                        send_x = x_c[tok_perm].contiguous()
                        send_x_shape, send_x_dtype = send_x.shape, send_x.dtype
                        send_ew = _pack_ew_meta(send_e, send_w)
                        del send_e, send_w, tok_perm

                        recv_x = torch.empty((total_recv, hidden), dtype=xd.dtype, device=device)
                        recv_ew = torch.empty((total_recv, 2), dtype=torch.int32, device=device)
                        exchange_rows(recv_x, send_x, output_split_sizes=out_splits, input_split_sizes=in_splits)
                        del send_x
                        exchange_rows(recv_ew, send_ew, output_split_sizes=out_splits, input_split_sizes=in_splits)
                        del send_ew
                        recv_e, recv_w = _unpack_ew_meta(recv_ew)
                        del recv_ew

                        y_recv = _run_local_mxfp4_experts(
                            recv_x,
                            recv_e,
                            recv_w,
                            layer_id=layer_id,
                            expert_start=expert_start,
                            experts_per_rank=experts_per_rank,
                            weights=weights,
                            swiglu_limit=cfg.swiglu_limit,
                            backend=backend,
                            known_valid=known_valid,
                        )
                        del recv_x, recv_e, recv_w

                        y_send_back = torch.empty(send_x_shape, dtype=send_x_dtype, device=device)
                        exchange_rows(
                            y_send_back,
                            y_recv.contiguous(),
                            output_split_sizes=in_splits,
                            input_split_sizes=out_splits,
                        )
                        del y_recv
                    else:
                        y_send_back = torch.empty((perm.numel(), hidden), dtype=xd.dtype, device=device)
                        for w_in, w_out, wave_idx in _build_ep_waves(in_splits, out_splits, num_waves, device):
                            w_recv = sum(w_out)
                            send_x_w = x_c[tok_perm[wave_idx]].contiguous()
                            send_ew_w = _pack_ew_meta(send_e[wave_idx], send_w[wave_idx])
                            recv_x_w = torch.empty((w_recv, hidden), dtype=xd.dtype, device=device)
                            recv_ew_w = torch.empty((w_recv, 2), dtype=torch.int32, device=device)

                            exchange_rows(recv_x_w, send_x_w, output_split_sizes=w_out, input_split_sizes=w_in)
                            del send_x_w
                            exchange_rows(recv_ew_w, send_ew_w, output_split_sizes=w_out, input_split_sizes=w_in)
                            del send_ew_w
                            recv_e_w, recv_w_w = _unpack_ew_meta(recv_ew_w)
                            del recv_ew_w

                            y_recv_w = _run_local_mxfp4_experts(
                                recv_x_w,
                                recv_e_w,
                                recv_w_w,
                                layer_id=layer_id,
                                expert_start=expert_start,
                                experts_per_rank=experts_per_rank,
                                weights=weights,
                                swiglu_limit=cfg.swiglu_limit,
                                backend=backend,
                                known_valid=known_valid,
                            )
                            del recv_x_w, recv_e_w, recv_w_w

                            y_back_w = torch.empty((sum(w_in), hidden), dtype=xd.dtype, device=device)
                            exchange_rows(
                                y_back_w,
                                y_recv_w.contiguous(),
                                output_split_sizes=w_in,
                                input_split_sizes=w_out,
                            )
                            del y_recv_w
                            y_send_back[wave_idx] = y_back_w
                            del y_back_w
                        del send_e, send_w, tok_perm

                    y_restored = y_send_back[inv_perm]
                    del y_send_back
                    out[c_start:c_end] = _accumulate_routed_to_tokens(
                        y_restored, flat_tok, num_tokens=c, topk=topk, all_valid=all_valid, out_dtype=xd.dtype
                    )
                    del y_restored

            return out

        @staticmethod
        def backward(ctx, grad_out):
            x_local, topk_weights, topk_idx = ctx.saved_tensors
            need_x = ctx.needs_input_grad[0]
            need_w = ctx.needs_input_grad[1]
            if not need_x and not need_w:
                return None, None, None, None, None, None, None, None, None, None, None, None

            t_local, hidden = x_local.shape
            topk = topk_idx.shape[1]
            experts_per_rank = ctx.cfg.n_routed_experts // ctx.world_size
            expert_start = ctx.rank * experts_per_rank
            device = x_local.device
            distributed = ctx.world_size > 1 and dist.is_initialized()
            known_valid = getattr(ctx, "known_valid", False)

            xd = x_local.detach()
            wd = topk_weights.detach().float()
            gd = grad_out.detach()

            dx_out = torch.zeros((t_local, hidden), dtype=xd.dtype, device=device)
            dw_out = torch.zeros((t_local, topk), dtype=torch.float32, device=device)

            for c_start in range(0, t_local, ctx.chunk_tokens):
                c_end = min(t_local, c_start + ctx.chunk_tokens)
                x_c = xd[c_start:c_end]
                dy_c = gd[c_start:c_end]
                idx_c = topk_idx[c_start:c_end]
                w_c = wd[c_start:c_end]
                c = c_end - c_start

                flat_e = idx_c.reshape(-1)
                flat_w = w_c.reshape(-1)
                flat_slot = torch.arange(c * topk, device=device, dtype=torch.int64)
                flat_tok = flat_slot // topk

                if known_valid:
                    all_valid = True
                else:
                    valid_mask = flat_e >= 0
                    all_valid = bool(valid_mask.all().item())
                    if not all_valid:
                        flat_e = flat_e[valid_mask]
                        flat_w = flat_w[valid_mask]
                        flat_slot = flat_slot[valid_mask]
                        flat_tok = flat_tok[valid_mask]

                if not distributed:
                    if flat_e.numel() == 0:
                        continue
                    routed_x = x_c[flat_tok]
                    routed_dy = dy_c[flat_tok]
                    local_e = flat_e - expert_start
                    dx_flat, dw_flat = local_mxfp4_experts_backward(
                        routed_x,
                        routed_dy,
                        local_e,
                        flat_w,
                        layer_id=ctx.layer_id,
                        expert_start=expert_start,
                        experts_per_rank=experts_per_rank,
                        weights=ctx.weights,
                        swiglu_limit=ctx.cfg.swiglu_limit,
                        backend=ctx.backend,
                        known_valid=(known_valid and ctx.world_size == 1),
                    )
                    del routed_x, routed_dy
                    dx_out[c_start:c_end] = _accumulate_routed_to_tokens(
                        dx_flat, flat_tok, num_tokens=c, topk=topk, all_valid=all_valid, out_dtype=xd.dtype
                    )
                    del dx_flat
                    dw_chunk = torch.zeros((c * topk,), dtype=torch.float32, device=device)
                    dw_chunk[flat_slot] = dw_flat
                    dw_out[c_start:c_end] = dw_chunk.view(c, topk)
                    continue

                dst_rank = flat_e // experts_per_rank
                perm = torch.argsort(dst_rank, stable=True)
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(perm.numel(), device=device)
                tok_perm = flat_tok[perm]

                send_e = (flat_e[perm] % experts_per_rank).contiguous()
                send_w = flat_w[perm].contiguous()
                send_w_shape, send_w_dtype = send_w.shape, send_w.dtype

                send_counts = torch.bincount(dst_rank, minlength=ctx.world_size).to(torch.int64)
                in_splits, out_splits, total_recv, max_recv = _exchange_ep_counts(
                    send_counts, ctx.rank, ctx.world_size
                )
                max_recv_budget = max(1, ctx.chunk_tokens * topk)
                num_waves = max(1, math.ceil(max_recv / max_recv_budget)) if max_recv > 0 else 1

                if num_waves == 1:
                    # Stagger x and dy all_to_all so send_x is freed before send_dy is allocated.
                    send_x = x_c[tok_perm].contiguous()
                    send_x_shape, send_x_dtype = send_x.shape, send_x.dtype
                    recv_x = torch.empty((total_recv, hidden), dtype=xd.dtype, device=device)
                    exchange_rows(recv_x, send_x, output_split_sizes=out_splits, input_split_sizes=in_splits)
                    del send_x

                    send_dy = dy_c[tok_perm].contiguous()
                    recv_dy = torch.empty((total_recv, hidden), dtype=gd.dtype, device=device)
                    exchange_rows(recv_dy, send_dy, output_split_sizes=out_splits, input_split_sizes=in_splits)
                    del send_dy, tok_perm

                    send_ew = _pack_ew_meta(send_e, send_w)
                    del send_e, send_w
                    recv_ew = torch.empty((total_recv, 2), dtype=torch.int32, device=device)
                    exchange_rows(recv_ew, send_ew, output_split_sizes=out_splits, input_split_sizes=in_splits)
                    del send_ew
                    recv_e, recv_w = _unpack_ew_meta(recv_ew)
                    del recv_ew

                    dx_recv, dw_recv = local_mxfp4_experts_backward(
                        recv_x,
                        recv_dy,
                        recv_e,
                        recv_w,
                        layer_id=ctx.layer_id,
                        expert_start=expert_start,
                        experts_per_rank=experts_per_rank,
                        weights=ctx.weights,
                        swiglu_limit=ctx.cfg.swiglu_limit,
                        backend=ctx.backend,
                        known_valid=known_valid,
                    )
                    del recv_x, recv_dy, recv_e, recv_w

                    dx_send_back = torch.empty(send_x_shape, dtype=send_x_dtype, device=device)
                    dw_send_back = torch.empty(send_w_shape, dtype=send_w_dtype, device=device)
                    exchange_rows(
                        dx_send_back, dx_recv.contiguous(),
                        output_split_sizes=in_splits, input_split_sizes=out_splits,
                    )
                    exchange_rows(
                        dw_send_back, dw_recv.contiguous(),
                        output_split_sizes=in_splits, input_split_sizes=out_splits,
                    )
                    del dx_recv, dw_recv
                else:
                    dx_send_back = torch.empty((perm.numel(), hidden), dtype=xd.dtype, device=device)
                    dw_send_back = torch.empty(send_w_shape, dtype=send_w_dtype, device=device)
                    for w_in, w_out, wave_idx in _build_ep_waves(in_splits, out_splits, num_waves, device):
                        w_recv = sum(w_out)
                        w_send = sum(w_in)
                        tok_w = tok_perm[wave_idx]
                        send_x_w = x_c[tok_w].contiguous()
                        recv_x_w = torch.empty((w_recv, hidden), dtype=xd.dtype, device=device)
                        exchange_rows(recv_x_w, send_x_w, output_split_sizes=w_out, input_split_sizes=w_in)
                        del send_x_w

                        send_dy_w = dy_c[tok_w].contiguous()
                        recv_dy_w = torch.empty((w_recv, hidden), dtype=gd.dtype, device=device)
                        exchange_rows(recv_dy_w, send_dy_w, output_split_sizes=w_out, input_split_sizes=w_in)
                        del send_dy_w, tok_w

                        send_ew_w = _pack_ew_meta(send_e[wave_idx], send_w[wave_idx])
                        recv_ew_w = torch.empty((w_recv, 2), dtype=torch.int32, device=device)
                        exchange_rows(recv_ew_w, send_ew_w, output_split_sizes=w_out, input_split_sizes=w_in)
                        del send_ew_w
                        recv_e_w, recv_w_w = _unpack_ew_meta(recv_ew_w)
                        del recv_ew_w

                        dx_recv_w, dw_recv_w = local_mxfp4_experts_backward(
                            recv_x_w,
                            recv_dy_w,
                            recv_e_w,
                            recv_w_w,
                            layer_id=ctx.layer_id,
                            expert_start=expert_start,
                            experts_per_rank=experts_per_rank,
                            weights=ctx.weights,
                            swiglu_limit=ctx.cfg.swiglu_limit,
                            backend=ctx.backend,
                            known_valid=known_valid,
                        )
                        del recv_x_w, recv_dy_w, recv_e_w, recv_w_w

                        dx_back_w = torch.empty((w_send, hidden), dtype=xd.dtype, device=device)
                        dw_back_w = torch.empty((w_send,), dtype=send_w_dtype, device=device)
                        exchange_rows(
                            dx_back_w, dx_recv_w.contiguous(),
                            output_split_sizes=w_in, input_split_sizes=w_out,
                        )
                        exchange_rows(
                            dw_back_w, dw_recv_w.contiguous(),
                            output_split_sizes=w_in, input_split_sizes=w_out,
                        )
                        del dx_recv_w, dw_recv_w
                        dx_send_back[wave_idx] = dx_back_w
                        dw_send_back[wave_idx] = dw_back_w
                        del dx_back_w, dw_back_w
                    del send_e, send_w, tok_perm

                dx_restored = dx_send_back[inv_perm]
                dw_restored = dw_send_back[inv_perm]
                del dx_send_back, dw_send_back
                dx_out[c_start:c_end] = _accumulate_routed_to_tokens(
                    dx_restored, flat_tok, num_tokens=c, topk=topk, all_valid=all_valid, out_dtype=xd.dtype
                )
                del dx_restored

                dw_chunk = torch.zeros((c * topk,), dtype=torch.float32, device=device)
                dw_chunk[flat_slot] = dw_restored
                del dw_restored
                dw_out[c_start:c_end] = dw_chunk.view(c, topk)
                del dw_chunk

            return (
                dx_out if need_x else None,
                dw_out.to(topk_weights.dtype) if need_w else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    return _EPRoutedExpertsFn


def ep_routed_experts_forward(
    x_local: Any,
    topk_idx: Any,
    topk_weights: Any,
    *,
    layer_id: int,
    weights: dict[str, Any],
    cfg: DeepSeekV41Config,
    rank: int,
    world_size: int,
    chunk_tokens: int = 8_192,
    backend: str = "torch_ref",
    known_valid: bool = False,
    cached_out: Any | None = None,
) -> Any:
    """Differentiable chunked EP=world_size routed MoE via NCCL `all_to_all_single`."""
    if world_size < 1 or cfg.n_routed_experts % world_size != 0:
        raise ValueError(
            f"n_routed_experts={cfg.n_routed_experts} must be divisible by world_size={world_size}"
        )
    cached_det = None
    if cached_out is not None:
        if (
            tuple(cached_out.shape) != tuple(x_local.shape)
            or cached_out.dtype != x_local.dtype
            or cached_out.device != x_local.device
        ):
            raise ValueError(
                f"cached_out (shape={tuple(cached_out.shape)}, dtype={cached_out.dtype}, device={cached_out.device}) "
                f"must match x_local (shape={tuple(x_local.shape)}, dtype={x_local.dtype}, device={x_local.device})"
            )
        cached_det = cached_out.detach()
    return _get_ep_routed_experts_fn().apply(
        x_local,
        topk_weights,
        topk_idx,
        int(layer_id),
        weights,
        cfg,
        int(rank),
        int(world_size),
        int(chunk_tokens),
        backend,
        bool(known_valid),
        cached_det,
    )


def shared_expert_forward(
    x_local: Any,
    *,
    layer_id: int,
    weights: dict[str, Any],
    cfg: DeepSeekV41Config,
    backend: str = "torch_ref",
    chunk_tokens: int = 8_192,
) -> Any:
    """Differentiable replicated MXFP8 shared expert: w2(swiglu_clamped(w1(x), w3(x)))."""
    import torch

    p = f"layers.{layer_id}.ffn.shared_experts"
    w1, s1 = weights[f"{p}.w1.weight"], weights.get(f"{p}.w1.scale")
    w3, s3 = weights[f"{p}.w3.weight"], weights.get(f"{p}.w3.scale")
    w2, s2 = weights[f"{p}.w2.weight"], weights.get(f"{p}.w2.scale")

    def _run_chunk(xc: Any) -> Any:
        gate = linear_quant_or_bf16(xc, w1, s1, backend=backend)
        up = linear_quant_or_bf16(xc, w3, s3, backend=backend)
        act = swiglu_clamped(gate, up, clamp_value=cfg.swiglu_limit)
        del gate, up
        return linear_quant_or_bf16(act, w2, s2, backend=backend)

    t_len = int(x_local.shape[0])
    step = max(1, int(chunk_tokens))
    if t_len <= step:
        return _run_chunk(x_local)
    return torch.cat([_run_chunk(xc) for xc in torch.split(x_local, step, dim=0)], dim=0)


def moe_layer_forward(
    layer_id: int,
    x_local: Any,
    weights: dict[str, Any],
    cfg: DeepSeekV41Config,
    *,
    rank: int,
    world_size: int,
    chunk_tokens: int = 8_192,
    backend: str = "torch_ref",
    cached_routed_out: Any | None = None,
    return_routed: bool = False,
) -> Any:
    """Full differentiable DeepSeek-V4.1 MoE sublayer: routed EP experts + replicated shared expert."""
    import torch

    p = f"layers.{layer_id}.ffn"
    gate_w = weights[f"{p}.gate.weight"]
    gate_b = weights[f"{p}.gate.bias"]
    if gate_w.shape[0] != cfg.n_routed_experts or gate_b.shape[0] != cfg.n_routed_experts:
        raise ValueError(
            f"layer {layer_id} MoE gate shapes {tuple(gate_w.shape)}/{tuple(gate_b.shape)} "
            f"do not match n_routed_experts={cfg.n_routed_experts}"
        )
    if cached_routed_out is not None and not torch.is_grad_enabled():
        y_routed = cached_routed_out
    else:
        topk_idx, topk_weights = route_tokens_sqrtsoftplus(
            x_local,
            gate_w,
            gate_b,
            num_experts_per_tok=cfg.num_experts_per_tok,
            routed_scaling_factor=cfg.routed_scaling_factor,
        )
        y_routed = ep_routed_experts_forward(
            x_local,
            topk_idx,
            topk_weights,
            layer_id=layer_id,
            weights=weights,
            cfg=cfg,
            rank=rank,
            world_size=world_size,
            chunk_tokens=chunk_tokens,
            backend=backend,
            known_valid=True,
            cached_out=cached_routed_out,
        )
    y_shared = shared_expert_forward(
        x_local,
        layer_id=layer_id,
        weights=weights,
        cfg=cfg,
        backend=backend,
        chunk_tokens=chunk_tokens,
    )
    if x_local.dtype == torch.bfloat16 and y_routed.dtype == torch.bfloat16 and y_shared.dtype == torch.bfloat16:
        out = y_routed + y_shared
    else:
        out = (y_routed.float() + y_shared.float()).to(x_local.dtype)
    if return_routed:
        return out, y_routed
    return out
