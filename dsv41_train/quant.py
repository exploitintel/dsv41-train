"""MXFP8/MXFP4 dequantization, differentiable linear+LoRA, RMSNorm, and SwiGLU with SM121 hooks."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any
import weakref


_PACKED_SCALE_CACHE: dict[tuple[Any, ...], Any] = {}


def clear_packed_scale_cache() -> None:
    """Clear cached packed UE8M0 scale words (useful in tests or weight reloads)."""
    _PACKED_SCALE_CACHE.clear()


def _get_or_pack_scale_words(scale_u8: Any, pack_fn: Any) -> Any:
    """Cache packed UE8M0 scale words for frozen leaf scales without retaining storage aliases."""
    if getattr(scale_u8, "requires_grad", False):
        return pack_fn(scale_u8.contiguous())
    key = (
        str(scale_u8.device),
        int(scale_u8.data_ptr()),
        tuple(scale_u8.shape),
        tuple(scale_u8.stride()),
        int(getattr(scale_u8, "_version", 0)),
    )
    cached = _PACKED_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    packed = pack_fn(scale_u8.contiguous())
    # If pack_fn returns an alias of scale_u8's storage, caching it would pin the storage alive
    # and prevent weakref.finalize eviction; bypass cache for aliasing packers.
    try:
        src_storage = scale_u8.untyped_storage()
        if hasattr(packed, "untyped_storage") and int(packed.untyped_storage().data_ptr()) == int(src_storage.data_ptr()):
            return packed
        weakref.finalize(src_storage, _PACKED_SCALE_CACHE.pop, key, None)
        _PACKED_SCALE_CACHE[key] = packed
    except (AttributeError, TypeError, RuntimeError):
        return packed
    return packed


def mm_f32(a: Any, b: Any) -> Any:
    """2D GEMM returning FP32 directly from BF16 Tensor Core accumulators on CUDA."""
    import torch

    if a.shape[0] == 0 or b.shape[1] == 0:
        return a.new_zeros((a.shape[0], b.shape[1]), dtype=torch.float32)
    if a.is_cuda and a.dtype != torch.float32:
        try:
            return torch.mm(a, b, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.mm(a, b).float()


def bmm_f32(a: Any, b: Any) -> Any:
    """3D batched GEMM returning FP32 directly from BF16 Tensor Core accumulators on CUDA."""
    import torch

    if a.shape[0] == 0 or a.shape[1] == 0 or b.shape[2] == 0:
        return a.new_zeros((a.shape[0], a.shape[1], b.shape[2]), dtype=torch.float32)
    if a.is_cuda and a.dtype != torch.float32:
        try:
            return torch.bmm(a, b, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.bmm(a, b).float()

# E2M1 MXFP4 lookup table for 4-bit nibble codes 0..15 (sign bit = bit 3, exp = bits 2..1, mant = bit 0).
_FP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def ue8m0_to_float32(scale_u8: Any) -> Any:
    """Decode raw UE8M0 uint8 exponents (2^(e - 127), 0xFF -> NaN) into float32."""
    import torch

    e = scale_u8.to(torch.int32)
    # Place exponent bits directly into IEEE-754 float32 bits [30:23]; 0x00 -> 2^-127 (subnormal 0x00400000).
    bits = torch.where(e == 0, torch.full_like(e, 0x00400000), (e << 23))
    bits = torch.where(e == 255, torch.full_like(e, 0x7FC00000), bits)
    return bits.view(torch.float32)


def dequant_mxfp8_block32(weight_fp8: Any, scale_u8: Any) -> Any:
    """Dequantize [N, K] F8_E4M3 weight with fixed 32x32 UE8M0 block scales [ceil(N/32), ceil(K/32)]."""
    import torch

    if weight_fp8.ndim != 2 or scale_u8.ndim != 2:
        raise ValueError(
            f"expected 2D MXFP8 weight and scale, got {tuple(weight_fp8.shape)} and {tuple(scale_u8.shape)}"
        )
    rows, cols = weight_fp8.shape
    sr, sc = scale_u8.shape
    exp_sr = math.ceil(rows / 32)
    exp_sc = math.ceil(cols / 32)
    if (sr, sc) != (exp_sr, exp_sc):
        raise ValueError(
            f"MXFP8 weight shape {tuple(weight_fp8.shape)} expects 32x32 block scale "
            f"{(exp_sr, exp_sc)}, got {tuple(scale_u8.shape)}"
        )
    scale_f32 = ue8m0_to_float32(scale_u8)
    if rows % 32 == 0 and cols % 32 == 0:
        w_view = weight_fp8.to(torch.float32).reshape(sr, 32, sc, 32)
        return (w_view * scale_f32[:, None, :, None]).reshape(rows, cols)
    expanded = scale_f32.repeat_interleave(32, dim=0)[:rows].repeat_interleave(32, dim=1)[:, :cols]
    return weight_fp8.to(torch.float32) * expanded


_FP4_LUT_CACHE: dict[str, Any] = {}


def _get_fp4_lut(device: Any) -> Any:
    """Return cached 16-entry FP32 E2M1 LUT on `device` (avoiding per-expert H2D copies)."""
    import torch

    key = str(device)
    lut = _FP4_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=device)
        _FP4_LUT_CACHE[key] = lut
    return lut


def dequant_mxfp4_packed(weight_i8: Any, scale_u8: Any) -> Any:
    """Dequantize [N, K/2] packed E2M1 (low nibble first) with [N, K/32] UE8M0 scales to float32."""
    import torch

    u8 = weight_i8.view(torch.uint8)
    rows, half_k = u8.shape
    k = half_k * 2
    if scale_u8.shape != (rows, k // 32):
        raise ValueError(
            f"MXFP4 weight shape {weight_i8.shape} (K={k}) expects scale {(rows, k // 32)}, got {scale_u8.shape}"
        )
    lut = _get_fp4_lut(u8.device)
    lo = lut[(u8 & 0x0F).to(torch.int64)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.int64)]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(rows, k // 32, 32)
    scales = ue8m0_to_float32(scale_u8)
    return (unpacked * scales.unsqueeze(-1)).reshape(rows, k)


def _try_triton_dequant_mxfp4_bf16(weight_i8: Any, scale_u8: Any) -> Any | None:
    """Fused Triton MXFP4->BF16 dequantization (bit-exact lossless: E2M1xUE8M0 fits BF16 exactly)."""
    if not (weight_i8.is_cuda and scale_u8.is_cuda and weight_i8.device == scale_u8.device):
        return None
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:
        return None

    u8 = weight_i8.view(torch.uint8).contiguous()
    s_u8 = scale_u8.view(torch.uint8).contiguous()
    rows, half_k = u8.shape
    k = half_k * 2
    total = rows * k
    if total == 0 or k % 32 != 0:
        return None
    if s_u8.shape != (rows, k // 32):
        raise ValueError(
            f"MXFP4 weight shape {weight_i8.shape} (K={k}) expects scale {(rows, k // 32)}, got {scale_u8.shape}"
        )

    kernel = getattr(_try_triton_dequant_mxfp4_bf16, "_kernel", None)
    if kernel is None:

        @triton.jit
        def _dequant_mxfp4_bf16_kernel(w_ptr, s_ptr, out_ptr, total_elems, BLOCK: tl.constexpr):
            pid = tl.program_id(0).to(tl.int64)
            offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < total_elems
            packed = tl.load(w_ptr + (offs // 2), mask=mask, other=0).to(tl.int32)
            nib = tl.where((offs & 1) == 1, (packed >> 4) & 0xF, packed & 0xF)
            sign_bit = (nib & 8) << 12
            mag = nib & 7
            u16 = tl.where(
                mag == 0,
                sign_bit,
                sign_bit | ((126 + (mag >> 1)) << 7) | (tl.where(mag > 1, mag & 1, 0) << 6),
            ).to(tl.uint16)
            val = u16.to(tl.bfloat16, bitcast=True).to(tl.float32)
            exp_u8 = tl.load(s_ptr + (offs // 32), mask=mask, other=127).to(tl.int32)
            bits = tl.where(exp_u8 == 0, 0x00400000, exp_u8 << 23)
            bits = tl.where(exp_u8 == 255, 0x7FC00000, bits)
            scale = bits.to(tl.float32, bitcast=True)
            tl.store(out_ptr + offs, (val * scale).to(tl.bfloat16), mask=mask)

        _try_triton_dequant_mxfp4_bf16._kernel = _dequant_mxfp4_bf16_kernel
        kernel = _dequant_mxfp4_bf16_kernel

    out = torch.empty((rows, k), dtype=torch.bfloat16, device=u8.device)
    block = 1024
    grid = (triton.cdiv(total, block),)
    kernel[grid](u8, s_u8, out, total, BLOCK=block)
    return out


def dequant_mxfp4_packed_bf16(weight_i8: Any, scale_u8: Any) -> Any:
    """Dequantize packed MXFP4 weight to BF16 (lossless; fused Triton kernel on CUDA)."""
    import torch

    out = _try_triton_dequant_mxfp4_bf16(weight_i8, scale_u8)
    if out is not None:
        return out
    return dequant_mxfp4_packed(weight_i8, scale_u8).to(torch.bfloat16)


def _try_triton_dequant_mxfp8_bf16(weight_fp8: Any, scale_u8: Any) -> Any | None:
    """Fused Triton 32x32 block MXFP8->BF16 dequantization (zero FP32 DRAM temporaries, bit-exact)."""
    if not (weight_fp8.is_cuda and scale_u8.is_cuda and weight_fp8.device == scale_u8.device):
        return None
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:
        return None
    if torch.cuda.get_device_capability(weight_fp8.device) < (8, 9):
        return None

    if weight_fp8.ndim != 2 or scale_u8.ndim != 2:
        raise ValueError(
            f"expected 2D MXFP8 weight and scale, got {tuple(weight_fp8.shape)} and {tuple(scale_u8.shape)}"
        )
    rows, cols = weight_fp8.shape
    sr, sc = scale_u8.shape
    exp_sr = math.ceil(rows / 32)
    exp_sc = math.ceil(cols / 32)
    if (sr, sc) != (exp_sr, exp_sc):
        raise ValueError(
            f"MXFP8 weight shape {tuple(weight_fp8.shape)} expects 32x32 block scale "
            f"{(exp_sr, exp_sc)}, got {tuple(scale_u8.shape)}"
        )
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols), dtype=torch.bfloat16, device=weight_fp8.device)

    kernel = getattr(_try_triton_dequant_mxfp8_bf16, "_kernel", None)
    if kernel is None:

        @triton.jit
        def _dequant_mxfp8_bf16_kernel(w_ptr, s_ptr, out_ptr, rows, cols, sc):
            pid = tl.program_id(0).to(tl.int64)
            br = pid // sc
            bc = pid % sc
            exp_u8 = tl.load(s_ptr + pid).to(tl.int32)
            bits = tl.where(exp_u8 == 0, 0x00400000, exp_u8 << 23)
            bits = tl.where(exp_u8 == 255, 0x7FC00000, bits)
            scale = bits.to(tl.float32, bitcast=True)

            r_offs = br * 32 + tl.arange(0, 32)[:, None].to(tl.int64)
            c_offs = bc * 32 + tl.arange(0, 32)[None, :].to(tl.int64)
            mask = (r_offs < rows) & (c_offs < cols)
            idx = r_offs * cols + c_offs
            w_f32 = tl.load(w_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + idx, (w_f32 * scale).to(tl.bfloat16), mask=mask)

        _try_triton_dequant_mxfp8_bf16._kernel = _dequant_mxfp8_bf16_kernel
        kernel = _dequant_mxfp8_bf16_kernel

    w_c = weight_fp8.contiguous()
    s_c = scale_u8.view(torch.uint8).contiguous()
    out = torch.empty((rows, cols), dtype=torch.bfloat16, device=w_c.device)
    kernel[(sr * sc,)](w_c, s_c, out, rows, cols, sc, num_warps=4)
    return out


def dequant_mxfp8_block32_bf16(weight_fp8: Any, scale_u8: Any) -> Any:
    """Dequantize 2D MXFP8 weight with 32x32 UE8M0 scales directly to BF16 (bit-exact)."""
    import torch

    out = _try_triton_dequant_mxfp8_bf16(weight_fp8, scale_u8)
    if out is not None:
        return out
    return dequant_mxfp8_block32(weight_fp8, scale_u8).to(torch.bfloat16)


def _try_triton_rmsnorm_bwd_dx(grad_out: Any, x: Any, weight: Any, eps: float) -> Any | None:
    """Fused 1-pass Triton RMSNorm dX backward (7x less DRAM traffic than eager FP32 ops)."""
    if not (x.is_cuda and grad_out.is_cuda and weight.is_cuda):
        return None
    if (
        x.ndim < 1
        or weight.ndim != 1
        or tuple(grad_out.shape) != tuple(x.shape)
        or x.device != grad_out.device
        or x.device != weight.device
    ):
        return None
    hidden = x.shape[-1]
    if hidden <= 0 or hidden > 8192 or weight.shape[0] != hidden:
        return None
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:
        return None

    supported = (torch.bfloat16, torch.float32, torch.float16)
    if x.dtype not in supported or grad_out.dtype not in supported or weight.dtype not in supported:
        return None

    kernel = getattr(_try_triton_rmsnorm_bwd_dx, "_kernel", None)
    if kernel is None:

        @triton.jit
        def _rmsnorm_bwd_dx_kernel(g_ptr, x_ptr, w_ptr, dx_ptr, hidden, eps, BLOCK_H: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            cols = tl.arange(0, BLOCK_H)
            mask = cols < hidden
            base = row * hidden + cols
            xf = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            gf = tl.load(g_ptr + base, mask=mask, other=0.0).to(tl.float32)
            wf = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

            mean_sq = tl.sum(xf * xf, axis=0) / hidden
            rstd = tl.rsqrt(mean_sq + eps)
            gw = gf * wf
            dot = tl.sum(gw * xf, axis=0) / hidden
            dx = rstd * (gw - xf * (rstd * rstd) * dot)
            tl.store(dx_ptr + base, dx, mask=mask)

        _try_triton_rmsnorm_bwd_dx._kernel = _rmsnorm_bwd_dx_kernel
        kernel = _rmsnorm_bwd_dx_kernel

    orig_shape = x.shape
    x2d = x.detach().reshape(-1, hidden).contiguous()
    rows = x2d.shape[0]
    if rows == 0:
        return torch.empty_like(x)
    g2d = grad_out.detach().reshape(rows, hidden).contiguous()
    w_c = weight.detach().contiguous()
    dx2d = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    block_h = max(32, triton.next_power_of_2(hidden))
    num_warps = 8 if block_h >= 2048 else 4
    kernel[(rows,)](g2d, x2d, w_c, dx2d, hidden, float(eps), BLOCK_H=block_h, num_warps=num_warps)
    return dx2d.view(orig_shape)


@lru_cache(maxsize=1)
def _get_rmsnorm_fn():
    import torch

    class _RMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, eps: float, backend: str):
            hidden = x.shape[-1]
            use_tk = (
                backend == "sm121"
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and hidden % 32 == 0
                and hidden <= 8192
            )
            rstd_saved = None
            norm_fwd = None
            if use_tk:
                try:
                    from spark_ds41.tilelang.norm import norm_forward as norm_fwd
                except ImportError:
                    try:
                        import tile_kernels

                        norm_fwd = tile_kernels.quant.norm_forward
                    except ImportError:
                        norm_fwd = None
                        use_tk = False

            if use_tk and norm_fwd is not None:
                shape = x.shape
                x2d = x.detach().reshape(-1, hidden).contiguous()
                w_c = weight.detach().to(x2d.dtype).contiguous()
                out = torch.empty_like(x2d)
                ret = norm_fwd(x2d, w_c, eps, out=out)
                if isinstance(ret, tuple) and len(ret) >= 2:
                    rstd_saved = ret[1]
                out = out.view(shape)
            else:
                xf = x.detach().float()
                rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
                out = (xf * rstd * weight.detach().float()).to(x.dtype)

            ctx.save_for_backward(x, weight, rstd_saved)
            ctx.eps = eps
            ctx.use_tk = use_tk
            return out

        @staticmethod
        def backward(ctx, grad_out):
            x, weight, rstd_saved = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None

            hidden = x.shape[-1]
            if ctx.use_tk and rstd_saved is not None and x.is_cuda:
                try:
                    import tile_kernels
                except ImportError:
                    tile_kernels = None

                if tile_kernels is not None and hasattr(tile_kernels.quant, "norm_backward"):
                    shape = x.shape
                    x2d = x.detach().reshape(-1, hidden).contiguous()
                    g2d = grad_out.detach().to(x2d.dtype).reshape(-1, hidden).contiguous()
                    w_c = weight.detach().to(x2d.dtype).contiguous()
                    dx, _ = tile_kernels.quant.norm_backward(g2d, x2d, w_c, rstd_saved)
                    return dx.view(shape), None, None, None

            if x.is_cuda:
                dx_triton = _try_triton_rmsnorm_bwd_dx(grad_out, x, weight, ctx.eps)
                if dx_triton is not None:
                    return dx_triton, None, None, None

            xf = x.detach().float()
            wf = weight.detach().float()
            rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + ctx.eps)
            gw = grad_out.detach().float() * wf
            dot = (gw * xf).mean(dim=-1, keepdim=True)
            dx = rstd * (gw - xf * (rstd * rstd) * dot)
            return dx.to(x.dtype), None, None, None

    return _RMSNormFn


def rmsnorm(x: Any, weight: Any, eps: float, *, backend: str = "torch_ref") -> Any:
    """Differentiable DeepSeek-V4.1 RMSNorm (frozen weight, exact FP32 backward / SM121 hook)."""
    return _get_rmsnorm_fn().apply(x, weight, float(eps), backend)


def swiglu_clamped_backward_tensors(
    gate: Any,
    up: Any,
    grad_out: Any,
    *,
    clamp_value: float | None = 10.0,
    row_weights: Any | None = None,
) -> tuple[Any, Any, Any | None]:
    """Analytical backward of clamped SwiGLU matching `TileKernels.swiglu_backward`.

    Returns `(dgate, dup, drow_weights_or_none)` in FP32.
    """
    import torch

    g_raw = gate.detach().float()
    u_raw = up.detach().float()
    dy = grad_out.detach().float()

    if clamp_value is not None:
        g_clamped_mask = g_raw > clamp_value
        u_clamped_mask = (u_raw > clamp_value) | (u_raw < -clamp_value)
        g = torch.clamp(g_raw, max=clamp_value)
        u = torch.clamp(u_raw, min=-clamp_value, max=clamp_value)
    else:
        g_clamped_mask = None
        u_clamped_mask = None
        g = g_raw
        u = u_raw

    sig = torch.sigmoid(g)
    silu_g = g * sig
    act_unweighted = silu_g * u

    if row_weights is not None:
        w = row_weights.detach().float()
        dw = (dy * act_unweighted).sum(dim=-1)
        dy_w = dy * w.unsqueeze(-1)
    else:
        dw = None
        dy_w = dy

    dg = dy_w * u * sig * (1.0 + g * (1.0 - sig))
    du = dy_w * silu_g
    if g_clamped_mask is not None:
        dg = dg.masked_fill(g_clamped_mask, 0.0)
        du = du.masked_fill(u_clamped_mask, 0.0)
    return dg, du, dw


@lru_cache(maxsize=1)
def _get_swiglu_clamped_fn():
    import torch
    import torch.nn.functional as F

    class _SwiGLUClampedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate, up, row_weights, clamp_value):
            g = gate.detach().float()
            u = up.detach().float()
            if clamp_value is not None:
                g = torch.clamp(g, max=clamp_value)
                u = torch.clamp(u, min=-clamp_value, max=clamp_value)
            out = F.silu(g) * u
            if row_weights is not None:
                out = out * row_weights.detach().float().unsqueeze(-1)
            ctx.save_for_backward(gate, up, row_weights)
            ctx.clamp_value = clamp_value
            return out.to(gate.dtype)

        @staticmethod
        def backward(ctx, grad_out):
            gate, up, row_weights = ctx.saved_tensors
            dg, du, dw = swiglu_clamped_backward_tensors(
                gate, up, grad_out, clamp_value=ctx.clamp_value, row_weights=row_weights
            )
            return (
                dg.to(gate.dtype) if ctx.needs_input_grad[0] else None,
                du.to(up.dtype) if ctx.needs_input_grad[1] else None,
                dw.to(row_weights.dtype) if (row_weights is not None and ctx.needs_input_grad[2]) else None,
                None,
            )

    return _SwiGLUClampedFn


def swiglu_clamped(
    gate: Any,
    up: Any,
    *,
    clamp_value: float | None = 10.0,
    row_weights: Any | None = None,
) -> Any:
    """Differentiable clamped SwiGLU matching TileKernels.swiglu_forward/backward."""
    return _get_swiglu_clamped_fn().apply(gate, up, row_weights, clamp_value)


def _import_sm121_mxfp8_ops():
    try:
        from spark_ds41.tilelang.pdl import per_token_cast
    except ImportError:
        import tile_kernels

        per_token_cast = tile_kernels.quant.per_token_cast

    try:
        from spark_ds41.tilelang.gemm import (
            DECODE_ROWS,
            SF_BLOCK,
            default_config,
            mxfp8_gemm,
            pack_scale_words,
            scale_words,
        )
    except ImportError:
        from vllm.models.deepseek_v4_1.tilelang.gemm import (
            DECODE_ROWS,
            SF_BLOCK,
            default_config,
            mxfp8_gemm,
            pack_scale_words,
            scale_words,
        )
    return per_token_cast, DECODE_ROWS, SF_BLOCK, default_config, mxfp8_gemm, pack_scale_words, scale_words


def _sm121_mxfp8_linear(x: Any, weight_fp8: Any, scale_u8: Any) -> Any:
    """Invoke spark-ds41f's SM121 TileLang block-32 MXFP8 GEMM when available."""
    import torch
    import torch.nn.functional as F

    (
        per_token_cast,
        DECODE_ROWS,
        SF_BLOCK,
        default_config,
        mxfp8_gemm,
        pack_scale_words,
        scale_words,
    ) = _import_sm121_mxfp8_ops()

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(torch.bfloat16).contiguous()
    rows, k = x2d.shape
    n = weight_fp8.shape[0]
    if rows == 0:
        return x.new_empty((*orig_shape[:-1], n), dtype=torch.bfloat16)

    if k % 128 != 0 or n % 32 != 0 or scale_u8.shape != (n // 32, k // 32):
        w_f32 = dequant_mxfp8_block32(weight_fp8, scale_u8)
        out = F.linear(x2d.float(), w_f32).to(torch.bfloat16)
        del w_f32
        return out.view(*orig_shape[:-1], n)

    # Decode rows fill one whole tile in TileLang MXFP8 GEMM (matching tilelang/linear.py).
    tile_rows = DECODE_ROWS if rows <= DECODE_ROWS else rows
    x_q = torch.empty((tile_rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    x_sf = torch.empty((tile_rows, 4 * scale_words(k)), dtype=torch.uint8, device=x.device)
    if tile_rows > rows:
        x_q[rows:].zero_()
        x_sf[rows:].zero_()
    per_token_cast(
        x2d,
        "e4m3",
        SF_BLOCK,
        round_sf=True,
        use_packed_ue8m0=True,
        out=(x_q[:rows], x_sf[:rows]),
    )

    # TileLang mxfp8_gemm expects SFB as the unbroadcast [N // 32, ceil(K / 128)] uint32 grid
    # (row r reads SFB[r // 32]; see tilelang/scale_pack.py and tilelang/gemm.py).
    w_sf_words = _get_or_pack_scale_words(scale_u8, pack_scale_words)

    cfg = default_config(rows, k)
    kernel = mxfp8_gemm(n, k, **cfg, padded_rows=(rows <= DECODE_ROWS))
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    # Kernel signature: main(A, B, SFA, SFB, C).
    kernel(x_q, weight_fp8.contiguous(), x_sf.view(torch.uint32), w_sf_words, out)
    return out.view(*orig_shape[:-1], n)


@lru_cache(maxsize=1)
def _get_linear_quant_fn():
    import torch
    import torch.nn.functional as F

    class _LinearQuantOrBF16Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lora_a, lora_b, weight, scale, lora_scaling: float, backend: str):
            xd = x.detach()
            if scale is None:
                out = F.linear(xd.to(weight.dtype), weight.detach())
            elif backend == "sm121" and xd.is_cuda:
                out = _sm121_mxfp8_linear(xd, weight.detach(), scale.detach())
            else:
                w_f32 = dequant_mxfp8_block32(weight.detach(), scale.detach())
                out = F.linear(xd.float(), w_f32).to(torch.bfloat16)
                del w_f32

            has_lora = lora_a is not None and lora_b is not None and lora_scaling != 0.0
            if has_lora:
                xd_2d = xd.reshape(-1, xd.shape[-1])
                out_2d = out.reshape(-1, out.shape[-1])
                n_rows = xd_2d.shape[0]
                l_chunk = 8_192
                la_det = lora_a.detach()
                lb_det = lora_b.detach()
                if n_rows <= l_chunk:
                    h = F.linear(xd_2d.to(la_det.dtype), la_det)
                    delta = F.linear(h, lb_det) * lora_scaling
                    out = (out_2d.float() + delta.float()).to(out.dtype).view_as(out)
                else:
                    out_merged = torch.empty_like(out_2d)
                    for s in range(0, n_rows, l_chunk):
                        e = min(n_rows, s + l_chunk)
                        h = F.linear(xd_2d[s:e].to(la_det.dtype), la_det)
                        delta = F.linear(h, lb_det) * lora_scaling
                        out_merged[s:e] = (out_2d[s:e].float() + delta.float()).to(out.dtype)
                    out = out_merged.view_as(out)

            # Never save dequantized w_f32! Save x only if LoRA grads are needed.
            save_x = x if has_lora else None
            ctx.save_for_backward(save_x, lora_a, lora_b, weight, scale)
            ctx.lora_scaling = lora_scaling
            ctx.backend = backend
            ctx.x_dtype = x.dtype
            return out

        @staticmethod
        def backward(ctx, grad_out):
            save_x, lora_a, lora_b, weight, scale = ctx.saved_tensors
            g_det = grad_out.detach()
            has_lora = lora_a is not None and lora_b is not None and ctx.lora_scaling != 0.0

            need_x = ctx.needs_input_grad[0]
            need_a = has_lora and ctx.needs_input_grad[1]
            need_b = has_lora and ctx.needs_input_grad[2]

            grad_x = None
            grad_a = None
            grad_b = None

            g_2d_raw = g_det.reshape(-1, g_det.shape[-1])
            n_rows = g_2d_raw.shape[0]
            b_chunk = 8_192

            if n_rows <= b_chunk:
                if need_x:
                    if scale is None:
                        dx_base = F.linear(g_det.float(), weight.detach().float().t())
                    elif ctx.backend == "sm121" and g_det.is_cuda:
                        w_bf16 = dequant_mxfp8_block32_bf16(weight.detach(), scale.detach())
                        g_bf16_2d = g_2d_raw.to(torch.bfloat16)
                        dx_base = mm_f32(g_bf16_2d, w_bf16).view(*g_det.shape[:-1], w_bf16.shape[1])
                        del w_bf16, g_bf16_2d
                    else:
                        w_f32 = dequant_mxfp8_block32(weight.detach(), scale.detach())
                        dx_base = g_det.float() @ w_f32
                        del w_f32
                else:
                    dx_base = None

                if has_lora and (need_x or need_a or need_b):
                    assert save_x is not None
                    x_2d = save_x.detach().reshape(-1, save_x.shape[-1]).float()
                    g_2d = g_2d_raw.float()
                    la_f32 = lora_a.detach().float()
                    lb_f32 = lora_b.detach().float()
                    scale_val = ctx.lora_scaling

                    if need_b:
                        mid_2d = F.linear(x_2d, la_f32)
                        grad_b = ((g_2d.t() @ mid_2d) * scale_val).to(lora_b.dtype)

                    if need_a or need_x:
                        dmid_2d = (g_2d @ lb_f32) * scale_val
                        if need_a:
                            grad_a = (dmid_2d.t() @ x_2d).to(lora_a.dtype)
                        if need_x:
                            assert dx_base is not None
                            dx_lora = (dmid_2d @ la_f32).view_as(save_x)
                            dx_base.add_(dx_lora)
                            del dx_lora

                if need_x:
                    assert dx_base is not None
                    grad_x = dx_base.to(ctx.x_dtype)
            else:
                in_features = weight.shape[1]
                grad_x_2d = (
                    torch.empty((n_rows, in_features), dtype=ctx.x_dtype, device=g_det.device)
                    if need_x
                    else None
                )
                w_work = None
                w_is_bf16 = False
                if need_x:
                    if scale is None:
                        w_work = weight.detach().float()
                    elif ctx.backend == "sm121" and g_det.is_cuda:
                        w_work = dequant_mxfp8_block32_bf16(weight.detach(), scale.detach())
                        w_is_bf16 = True
                    else:
                        w_work = dequant_mxfp8_block32(weight.detach(), scale.detach())

                la_f32 = lora_a.detach().float() if has_lora else None
                lb_f32 = lora_b.detach().float() if has_lora else None
                x_raw_2d = (
                    save_x.detach().reshape(n_rows, save_x.shape[-1])
                    if (has_lora and save_x is not None)
                    else None
                )
                gb_acc = (
                    torch.zeros_like(lb_f32)
                    if (need_b and lb_f32 is not None)
                    else None
                )
                ga_acc = (
                    torch.zeros_like(la_f32)
                    if (need_a and la_f32 is not None)
                    else None
                )
                scale_val = ctx.lora_scaling

                for s in range(0, n_rows, b_chunk):
                    e = min(n_rows, s + b_chunk)
                    gc_raw = g_2d_raw[s:e]
                    dx_c = None
                    if need_x and w_work is not None:
                        if scale is None:
                            dx_c = F.linear(gc_raw.float(), w_work.t())
                        elif w_is_bf16:
                            dx_c = mm_f32(gc_raw.to(torch.bfloat16), w_work)
                        else:
                            dx_c = gc_raw.float() @ w_work

                    if has_lora and (need_x or need_a or need_b):
                        assert x_raw_2d is not None and la_f32 is not None and lb_f32 is not None
                        xc_f = x_raw_2d[s:e].float()
                        gc_f = gc_raw.float()
                        if gb_acc is not None:
                            mid_c = F.linear(xc_f, la_f32)
                            gb_acc.addmm_(gc_f.t(), mid_c, alpha=scale_val)
                            del mid_c
                        if need_a or need_x:
                            dmid_c = (gc_f @ lb_f32) * scale_val
                            if ga_acc is not None:
                                ga_acc.addmm_(dmid_c.t(), xc_f)
                            if dx_c is not None:
                                dx_c.addmm_(dmid_c, la_f32)
                            del dmid_c
                        del xc_f, gc_f

                    if grad_x_2d is not None and dx_c is not None:
                        grad_x_2d[s:e] = dx_c.to(ctx.x_dtype)
                    del dx_c

                del w_work
                if gb_acc is not None and lora_b is not None:
                    grad_b = gb_acc.to(lora_b.dtype)
                if ga_acc is not None and lora_a is not None:
                    grad_a = ga_acc.to(lora_a.dtype)
                if grad_x_2d is not None:
                    grad_x = grad_x_2d.view(*g_det.shape[:-1], in_features)

            return grad_x, grad_a, grad_b, None, None, None, None

    return _LinearQuantOrBF16Fn


def linear_quant_or_bf16(
    x: Any,
    weight: Any,
    scale: Any | None = None,
    *,
    lora_a: Any | None = None,
    lora_b: Any | None = None,
    lora_scaling: float = 0.0,
    backend: str = "torch_ref",
) -> Any:
    """Differentiable linear projection (frozen BF16/MXFP8 base + optional trainable LoRA)."""
    return _get_linear_quant_fn().apply(
        x, lora_a, lora_b, weight, scale, float(lora_scaling), backend
    )


def _sm121_mxfp8_grouped_linear(x_grouped: Any, weight_fp8: Any, scale_u8: Any, groups: int) -> Any:
    """Invoke SM121 TileLang grouped MXFP8 GEMM (`groups=o_groups`) in 2 launches (`per_token_cast` + `mxfp8_gemm`)."""
    import torch

    (
        per_token_cast,
        DECODE_ROWS,
        SF_BLOCK,
        default_config,
        mxfp8_gemm,
        pack_scale_words,
        scale_words,
    ) = _import_sm121_mxfp8_ops()

    lead_shape = x_grouped.shape[:-2]
    k_per_group = x_grouped.shape[-1]
    total_n = weight_fp8.shape[0]
    n_per_group = total_n // groups
    total_k = groups * k_per_group

    rows = int(x_grouped.numel() // max(1, total_k)) if x_grouped.numel() > 0 else 0
    if rows == 0:
        return x_grouped.new_empty((*lead_shape, total_n), dtype=torch.bfloat16)

    if (
        k_per_group % 128 != 0
        or n_per_group % 32 != 0
        or scale_u8.shape != (total_n // 32, k_per_group // 32)
    ):
        w_f32 = dequant_mxfp8_block32(weight_fp8, scale_u8).view(groups, n_per_group, k_per_group)
        xg_f32 = x_grouped.reshape(rows, groups, k_per_group).permute(1, 0, 2).float().contiguous()
        out_g = torch.bmm(xg_f32, w_f32.transpose(1, 2))
        return out_g.permute(1, 0, 2).contiguous().view(*lead_shape, total_n).to(torch.bfloat16)

    w_c = weight_fp8.contiguous()
    w_sf_words = _get_or_pack_scale_words(scale_u8, pack_scale_words)
    out = torch.empty((rows, total_n), dtype=torch.bfloat16, device=x_grouped.device)
    x_rows = x_grouped.reshape(rows, total_k)
    row_chunk = 8_192

    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        c_rows = r1 - r0
        cfg = default_config(c_rows, k_per_group)
        try:
            kernel = mxfp8_gemm(
                n_per_group,
                k_per_group,
                **cfg,
                groups=groups,
                padded_rows=(c_rows <= DECODE_ROWS),
            )
        except TypeError:
            parts = []
            xg_3d = x_grouped.reshape(rows, groups, k_per_group)
            for g in range(groups):
                gr0, gr1 = g * n_per_group, (g + 1) * n_per_group
                parts.append(
                    _sm121_mxfp8_linear(
                        xg_3d[:, g, :],
                        weight_fp8[gr0:gr1],
                        scale_u8[gr0 // 32 : gr1 // 32],
                    )
                )
            return torch.cat(parts, dim=-1).view(*lead_shape, total_n)

        x2d_c = x_rows[r0:r1].to(torch.bfloat16).contiguous()
        tile_rows = DECODE_ROWS if c_rows <= DECODE_ROWS else c_rows
        x_q = torch.empty((tile_rows, total_k), dtype=torch.float8_e4m3fn, device=x_grouped.device)
        x_sf = torch.empty((tile_rows, 4 * scale_words(total_k)), dtype=torch.uint8, device=x_grouped.device)
        if tile_rows > c_rows:
            x_q[c_rows:].zero_()
            x_sf[c_rows:].zero_()
        per_token_cast(
            x2d_c,
            "e4m3",
            SF_BLOCK,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(x_q[:c_rows], x_sf[:c_rows]),
        )
        del x2d_c
        kernel(x_q, w_c, x_sf.view(torch.uint32), w_sf_words, out[r0:r1])
        del x_q, x_sf

    return out.view(*lead_shape, total_n)


@lru_cache(maxsize=1)
def _get_linear_grouped_quant_fn():
    import torch

    class _LinearGroupedQuantOrBF16Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_grouped, weight, scale, groups: int, backend: str):
            xd = x_grouped.detach()
            if groups < 1 or xd.ndim < 2 or xd.shape[-2] != groups:
                raise ValueError(
                    f"expected x_grouped with shape [..., groups={groups}, K_g], got {tuple(xd.shape)}"
                )
            k_per_group = xd.shape[-1]
            if weight.ndim != 2 or weight.shape[0] % groups != 0 or weight.shape[1] != k_per_group:
                raise ValueError(
                    f"expected 2D grouped weight [groups*N_g, {k_per_group}], got {tuple(weight.shape)} for groups={groups}"
                )
            lead_shape = xd.shape[:-2]
            total_n = weight.shape[0]
            n_per_group = total_n // groups
            rows = int(xd.numel() // max(1, groups * k_per_group)) if xd.numel() > 0 else 0

            if scale is None:
                xg = xd.to(weight.dtype).reshape(rows, groups, k_per_group).permute(1, 0, 2).contiguous()
                w3d = weight.detach().view(groups, n_per_group, k_per_group)
                out = torch.bmm(xg, w3d.transpose(1, 2)).permute(1, 0, 2).contiguous().view(*lead_shape, total_n)
            elif backend == "sm121" and xd.is_cuda:
                out = _sm121_mxfp8_grouped_linear(xd, weight.detach(), scale.detach(), groups)
            else:
                w_f32 = dequant_mxfp8_block32(weight.detach(), scale.detach()).view(
                    groups, n_per_group, k_per_group
                )
                xg = xd.float().reshape(rows, groups, k_per_group).permute(1, 0, 2).contiguous()
                out = (
                    torch.bmm(xg, w_f32.transpose(1, 2))
                    .permute(1, 0, 2)
                    .contiguous()
                    .view(*lead_shape, total_n)
                    .to(torch.bfloat16)
                )
                del w_f32

            ctx.save_for_backward(weight, scale)
            ctx.groups = groups
            ctx.backend = backend
            ctx.x_shape = tuple(x_grouped.shape)
            ctx.x_dtype = x_grouped.dtype
            return out

        @staticmethod
        def backward(ctx, grad_out):
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None
            weight, scale = ctx.saved_tensors
            groups = ctx.groups
            x_shape = ctx.x_shape
            k_per_group = x_shape[-1]
            total_n = weight.shape[0]
            n_per_group = total_n // groups
            g_det = grad_out.detach()
            rows = int(g_det.numel() // max(1, total_n)) if g_det.numel() > 0 else 0
            if rows == 0:
                return g_det.new_empty(x_shape, dtype=ctx.x_dtype), None, None, None, None

            g_reshaped = g_det.reshape(rows, groups, n_per_group)
            grad_x_3d = torch.empty((rows, groups, k_per_group), dtype=ctx.x_dtype, device=g_det.device)
            row_chunk = 4_096
            if scale is None:
                w_3d = weight.detach().float().view(groups, n_per_group, k_per_group)
                for r0 in range(0, rows, row_chunk):
                    r1 = min(rows, r0 + row_chunk)
                    gc = g_reshaped[r0:r1].permute(1, 0, 2).float().contiguous()
                    grad_x_3d[r0:r1] = torch.bmm(gc, w_3d).permute(1, 0, 2).to(ctx.x_dtype)
            elif ctx.backend == "sm121" and g_det.is_cuda:
                w_bf16 = dequant_mxfp8_block32_bf16(weight.detach(), scale.detach()).view(
                    groups, n_per_group, k_per_group
                )
                for r0 in range(0, rows, row_chunk):
                    r1 = min(rows, r0 + row_chunk)
                    gc = g_reshaped[r0:r1].to(torch.bfloat16).permute(1, 0, 2).contiguous()
                    grad_x_3d[r0:r1] = bmm_f32(gc, w_bf16).permute(1, 0, 2).to(ctx.x_dtype)
                del w_bf16
            else:
                w_f32 = dequant_mxfp8_block32(weight.detach(), scale.detach()).view(
                    groups, n_per_group, k_per_group
                )
                for r0 in range(0, rows, row_chunk):
                    r1 = min(rows, r0 + row_chunk)
                    gc = g_reshaped[r0:r1].permute(1, 0, 2).float().contiguous()
                    grad_x_3d[r0:r1] = torch.bmm(gc, w_f32).permute(1, 0, 2).to(ctx.x_dtype)
                del w_f32

            return grad_x_3d.view(*x_shape), None, None, None, None

    return _LinearGroupedQuantOrBF16Fn


def linear_grouped_quant_or_bf16(
    x_grouped: Any,
    weight: Any,
    scale: Any | None = None,
    *,
    groups: int,
    backend: str = "torch_ref",
) -> Any:
    """Differentiable grouped frozen BF16/MXFP8 projection (`x_grouped [..., G, K_g]` -> `[..., G * N_g]`)."""
    return _get_linear_grouped_quant_fn().apply(x_grouped, weight, scale, int(groups), backend)
