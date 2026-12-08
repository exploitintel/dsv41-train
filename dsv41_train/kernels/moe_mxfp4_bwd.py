"""Transposed MXFP4 routed expert backward (`dX`, `dRouteW`) with single-sort grouping and BF16 Tensor Cores.

Computes for each local expert `e` on its assigned tokens `(x_e [M_e, H], dy_e [M_e, H], w_e [M_e])`:
  1. Dequantize `w1`, `w3` once (bit-exact lossless MXFP4 -> BF16 on `sm121` CUDA) and recompute `gate`, `up`
  2. Dequantize `w2` and compute `dact = dy_e @ w2`
  3. Clamped SwiGLU backward -> `(dgate, dup, droute_w_e)` matching `TileKernels.swiglu_backward`
  4. Reuse already-dequantized `w1`, `w3` to compute `dx_e = dgate @ w1 + dup @ w3`

Holds at most 1 expert's weights live at a time (`<= ~68 MiB` BF16 transient on `sm121` CUDA,
`<= ~135 MiB` FP32 on `torch_ref`) and overwrites `x_sorted` in-place to minimize activation scratch.
"""

from __future__ import annotations

from typing import Any

from ..quant import dequant_mxfp4_packed, dequant_mxfp4_packed_bf16, swiglu_clamped_backward_tensors


def local_mxfp4_experts_backward(
    routed_x: Any,
    grad_y: Any,
    local_expert_ids: Any,
    route_weights: Any,
    *,
    layer_id: int,
    expert_start: int,
    experts_per_rank: int,
    weights: dict[str, Any],
    swiglu_limit: float,
    backend: str = "torch_ref",
) -> tuple[Any, Any]:
    """Compute `(dx_routed [R, H], droute_weights [R])` for local MXFP4 routed experts.

    Uses single-sort contiguous expert grouping (zero per-expert nonzero syncs), filters any
    out-of-range `local_expert_ids` cleanly to zero, overwrites `x_sorted` in-place for `dx`,
    and runs all 5 expert GEMMs on SM121 BF16 Tensor Cores when `backend == "sm121"` on CUDA.
    """
    import torch
    import torch.nn.functional as F

    r_count = routed_x.shape[0]
    if r_count == 0:
        return (
            torch.zeros_like(routed_x),
            torch.zeros((0,), dtype=torch.float32, device=routed_x.device),
        )

    valid_mask = (local_expert_ids >= 0) & (local_expert_ids < experts_per_rank)
    all_valid = bool(valid_mask.all().item())
    if all_valid:
        valid_e = local_expert_ids
        order = torch.argsort(valid_e, stable=True)
        scatter_idx = order
    else:
        valid_pos = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            return (
                torch.zeros_like(routed_x),
                torch.zeros((r_count,), dtype=torch.float32, device=routed_x.device),
            )
        valid_e = local_expert_ids[valid_pos]
        local_order = torch.argsort(valid_e, stable=True)
        scatter_idx = valid_pos[local_order]

    counts = torch.bincount(valid_e, minlength=experts_per_rank).tolist()
    x_sorted = routed_x[scatter_idx].contiguous()
    dy_sorted = grad_y[scatter_idx].contiguous()
    w_sorted = route_weights[scatter_idx].contiguous()
    dw_sorted = torch.empty((scatter_idx.numel(),), dtype=torch.float32, device=routed_x.device)

    use_bf16_tc = backend == "sm121" and routed_x.is_cuda
    prefix = f"layers.{layer_id}.ffn.experts"
    offset = 0

    for local_e in range(experts_per_rank):
        cnt = counts[local_e]
        if cnt == 0:
            continue
        end = offset + cnt
        x_e = x_sorted[offset:end]
        dy_e = dy_sorted[offset:end]
        w_e = w_sorted[offset:end]
        global_e = expert_start + local_e

        w1_i8, w1_sc = weights[f"{prefix}.{global_e}.w1.weight"], weights[f"{prefix}.{global_e}.w1.scale"]
        w3_i8, w3_sc = weights[f"{prefix}.{global_e}.w3.weight"], weights[f"{prefix}.{global_e}.w3.scale"]
        w2_i8, w2_sc = weights[f"{prefix}.{global_e}.w2.weight"], weights[f"{prefix}.{global_e}.w2.scale"]

        if use_bf16_tc:
            x_bf16 = x_e.to(torch.bfloat16)
            dy_bf16 = dy_e.to(torch.bfloat16)
            w1_bf16 = dequant_mxfp4_packed_bf16(w1_i8, w1_sc)
            w3_bf16 = dequant_mxfp4_packed_bf16(w3_i8, w3_sc)
            gate = F.linear(x_bf16, w1_bf16)
            up = F.linear(x_bf16, w3_bf16)

            w2_bf16 = dequant_mxfp4_packed_bf16(w2_i8, w2_sc)
            dact = (dy_bf16 @ w2_bf16).float()
            del w2_bf16

            dgate, dup, dw_e = swiglu_clamped_backward_tensors(
                gate, up, dact, clamp_value=swiglu_limit, row_weights=w_e
            )
            del gate, up, dact

            # Reuse already-dequantized w1_bf16 and w3_bf16 (zero second MXFP4 read).
            dx_e = (dgate.to(torch.bfloat16) @ w1_bf16).float() + (dup.to(torch.bfloat16) @ w3_bf16).float()
            del w1_bf16, w3_bf16, dgate, dup
        else:
            w1_f32 = dequant_mxfp4_packed(w1_i8, w1_sc)
            w3_f32 = dequant_mxfp4_packed(w3_i8, w3_sc)
            gate = F.linear(x_e.float(), w1_f32)
            up = F.linear(x_e.float(), w3_f32)

            w2_f32 = dequant_mxfp4_packed(w2_i8, w2_sc)
            dact = dy_e.float() @ w2_f32
            del w2_f32

            dgate, dup, dw_e = swiglu_clamped_backward_tensors(
                gate, up, dact, clamp_value=swiglu_limit, row_weights=w_e
            )
            del gate, up, dact

            dx_e = dgate @ w1_f32 + dup @ w3_f32
            del w1_f32, w3_f32, dgate, dup

        # Overwrite x_sorted in-place (x_e is never read again) to avoid holding a separate dx_sorted buffer.
        x_sorted[offset:end] = dx_e.to(routed_x.dtype)
        assert dw_e is not None
        dw_sorted[offset:end] = dw_e
        offset = end

    del dy_sorted, w_sorted
    dx_out = torch.empty_like(routed_x) if all_valid else torch.zeros_like(routed_x)
    dw_out = (
        torch.empty((r_count,), dtype=torch.float32, device=routed_x.device)
        if all_valid
        else torch.zeros((r_count,), dtype=torch.float32, device=routed_x.device)
    )
    dx_out[scatter_idx] = x_sorted
    dw_out[scatter_idx] = dw_sorted
    del x_sorted, dw_sorted
    return dx_out, dw_out
