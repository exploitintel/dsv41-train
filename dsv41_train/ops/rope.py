"""DeepSeek-V4.1-Flash RoPE (plain for SWA layers 0-1, YaRN for layers 2-39) and inverse RoPE.

Verified against local-inference-lab/vllm `deepseek_v41/common/rope.py` and
`fused_compress_quant_cache.py`:
- Interleaved (GPT-J) even/odd pairing (`is_neox_style=False`)
- Applied to the LAST `qk_rope_head_dim` (64) coordinates of a 512-dim head (`[448:512]`)
  or to all 64/128 rotated coordinates when `head_dim == 128` (indexer uses first/last?
  Note: in `b12x` rotary, `nope_dim = dim - rope_dim`, so for `dim=128, rope_dim=64`,
  last 64 dims `[64:128]` are rotated; for `dim=512, rope_dim=64`, last 64 dims `[448:512]`!).
- `compress_ratio == 0`: plain RoPE, `theta = 10000`, `factor = 1.0`.
- `compress_ratio > 0`: DeepSeek YaRN, `theta = 160000`, `factor = 16`,
  `beta_fast = 32`, `beta_slow = 1`, `original_max_position_embeddings = 65536`, `mscale = 1.0` (disabled).
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))) / (
        2.0 * math.log(base)
    )


def _yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def compute_inv_freq(
    *,
    rope_dim: int = 64,
    compress_ratio: int = 0,
    rope_theta: float = 10_000.0,
    compress_rope_theta: float = 160_000.0,
    yarn_factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    original_max_position_embeddings: int = 65_536,
    device: Any = "cpu",
) -> Any:
    """Compute float32 inverse frequencies of shape [rope_dim // 2]."""
    import torch

    theta = compress_rope_theta if compress_ratio > 0 else rope_theta
    idx = torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device)
    inv_freq_extrap = 1.0 / (theta ** (idx / rope_dim))

    if compress_ratio == 0 or yarn_factor <= 1.0:
        return inv_freq_extrap

    inv_freq_interp = 1.0 / (yarn_factor * (theta ** (idx / rope_dim)))
    low, high = _yarn_find_correction_range(
        beta_fast, beta_slow, rope_dim, theta, original_max_position_embeddings
    )
    if low == high:
        high += 0.001
    ramp = (torch.arange(rope_dim // 2, dtype=torch.float32, device=device) - low) / (high - low)
    mask = 1.0 - torch.clamp(ramp, 0.0, 1.0)
    return inv_freq_interp * (1.0 - mask) + inv_freq_extrap * mask


def build_cos_sin(
    positions: Any,
    inv_freq: Any,
) -> tuple[Any, Any]:
    """Compute float32 (cos, sin) of shape [T, rope_dim // 2] for arbitrary token positions."""
    import torch

    freqs = torch.outer(positions.to(torch.float32), inv_freq.to(positions.device))
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope_tail_interleaved_nograd(
    x: Any,
    cos: Any,
    sin: Any,
    *,
    inverse: bool = False,
    chunk_tokens: int = 8_192,
) -> Any:
    import torch

    rope_dim = cos.shape[-1] * 2
    d = x.shape[-1]
    if rope_dim > d:
        raise ValueError(f"rope_dim={rope_dim} exceeds last dim D={d}")

    t_len = x.shape[0]
    split = d - rope_dim
    out = torch.empty_like(x)
    step = max(1, int(chunk_tokens))

    for start in range(0, t_len, step):
        end = min(t_len, start + step)
        xc = x[start:end]
        if split > 0:
            out[start:end, ..., :split] = xc[..., :split]
        if rope_dim > 0:
            rot = xc[..., split:].float()
            even = rot[..., 0::2]
            odd = rot[..., 1::2]
            c = cos[start:end].to(rot.device)
            s = sin[start:end].to(rot.device)
            if inverse:
                s = -s
            while c.ndim < even.ndim:
                c = c.unsqueeze(-2)
                s = s.unsqueeze(-2)
            out_even = even * c - odd * s
            out_odd = even * s + odd * c
            out[start:end, ..., split:] = (
                torch.stack((out_even, out_odd), dim=-1).reshape(*rot.shape).to(x.dtype)
            )
    return out


@lru_cache(maxsize=1)
def _get_rope_tail_interleaved_fn():
    import torch

    class _ApplyRoPETailInterleavedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cos, sin, inverse: bool):
            out = _apply_rope_tail_interleaved_nograd(
                x.detach(), cos.detach(), sin.detach(), inverse=inverse
            )
            ctx.save_for_backward(cos.detach(), sin.detach())
            ctx.inverse = bool(inverse)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            if not ctx.needs_input_grad[0]:
                return None, None, None, None
            cos, sin = ctx.saved_tensors
            dx = _apply_rope_tail_interleaved_nograd(
                grad_out.detach(), cos, sin, inverse=not ctx.inverse
            )
            return dx, None, None, None

    return _ApplyRoPETailInterleavedFn


def apply_rope_tail_interleaved(
    x: Any,
    cos: Any,
    sin: Any,
    *,
    inverse: bool = False,
) -> Any:
    """Apply interleaved RoPE (or inverse RoPE) to the LAST `2 * cos.shape[-1]` dims of `x`.

    Supports x of shape `[T, D]` or `[T, H, D]`. Positions match dim 0 (`T`).
    Uses a chunked single-allocation custom autograd Function to avoid PyTorch eager
    `SliceBackward0` allocating two full-width zero-padded `[T, H, D]` buffers in backward.
    """
    rope_dim = cos.shape[-1] * 2
    d = x.shape[-1]
    if rope_dim > d:
        raise ValueError(f"rope_dim={rope_dim} exceeds last dim D={d}")
    return _get_rope_tail_interleaved_fn().apply(x, cos, sin, bool(inverse))
