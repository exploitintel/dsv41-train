"""Single-pass lagged 4-stream Manifold-Constrained Hyper-Connections (mHC) forward and analytical backward.

Matches `tile_kernels/torch/mhc.py` and `B12xMHC` (`lagged_mix=True`) in `spark-ds41f`:
- Residual state has shape `[T, 4, hidden_size]` (`hc_mult = 4`).
- At layer 0 entry, `residual = x.unsqueeze(1).expand(-1, 4, -1)` and `pre_mix = [1, 0, 0, 0]`.
- At each sublayer (`attn` or `ffn`):
  1. Collapse current `residual` with incoming `pre_mix` -> `RMSNorm(..., norm_weight, rms_eps)` -> sublayer input.
  2. Compute `(next_pre, post, comb)` from current `residual` using `hc_{fn, scale, base}` and Sinkhorn (20 iters).
  3. After sublayer output `y`: `residual_next = comb @ residual + post * y`.
- After layer 39 FFN `mhc_post`: collapse with layer 39's `ffn_pre`, then final `RMSNorm(..., norm.weight)`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from ..quant import rmsnorm


def _sinkhorn_forward_and_history(x_f32: Any, iters: int, eps: float) -> tuple[Any, list[tuple[Any, Any]]]:
    """Run Sinkhorn normalization and return `(final_m, history)` for exact analytical reverse-mode."""
    import torch

    p0 = torch.softmax(x_f32, dim=-1)
    m = p0 + eps
    history: list[tuple[Any, Any]] = []
    # First column normalization
    c_den = m.sum(dim=-2, keepdim=True) + eps
    m = m / c_den
    history.append((m, c_den))
    for _ in range(iters - 1):
        r_den = m.sum(dim=-1, keepdim=True) + eps
        m = m / r_den
        history.append((m, r_den))
        c_den = m.sum(dim=-2, keepdim=True) + eps
        m = m / c_den
        history.append((m, c_den))
    return m, history


def _sinkhorn_backward(grad_m: Any, p0: Any, history: list[tuple[Any, Any]]) -> Any:
    """Exact reverse-mode through 20-iteration Sinkhorn (row/col normalization + initial softmax)."""
    dm = grad_m.float()
    # history has length 2*iters - 1: index 0 is col-norm, then alternating (row-norm, col-norm).
    for step_idx in range(len(history) - 1, -1, -1):
        y, den = history[step_idx]
        # index 0 is col-norm (dim=-2); odd indices are row-norm (dim=-1); even > 0 are col-norm (dim=-2).
        norm_dim = -1 if (step_idx % 2 == 1) else -2
        dot = (dm * y).sum(dim=norm_dim, keepdim=True)
        dm = (dm - dot) / den
    # Backprop through m0 = softmax(x, dim=-1) + eps
    sdot = (dm * p0).sum(dim=-1, keepdim=True)
    return p0 * (dm - sdot)


@lru_cache(maxsize=1)
def _get_sinkhorn_fn():
    import torch

    class _SinkhornFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, iters: int, eps: float):
            x_f32 = x.detach().float()
            m, _history = _sinkhorn_forward_and_history(x_f32, iters, eps)
            ctx.save_for_backward(x_f32)
            ctx.iters = iters
            ctx.eps = eps
            return m

        @staticmethod
        def backward(ctx, grad_m):
            (x_f32,) = ctx.saved_tensors
            p0 = torch.softmax(x_f32, dim=-1)
            _, history = _sinkhorn_forward_and_history(x_f32, ctx.iters, ctx.eps)
            dx = _sinkhorn_backward(grad_m, p0, history)
            return dx.to(grad_m.dtype), None, None

    return _SinkhornFn


def sinkhorn_normalize(x: Any, *, iters: int = 20, eps: float = 1e-6) -> Any:
    """Differentiable doubly-stochastic Sinkhorn normalization matching `tile_kernels/torch/mhc.py`."""
    return _get_sinkhorn_fn().apply(x, int(iters), float(eps))


@lru_cache(maxsize=1)
def _get_mhc_mixes_fn():
    import torch

    chunk_tokens = 4_096

    class _MHCMixesFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            residual,
            hc_fn,
            hc_scale,
            hc_base,
            rms_eps: float,
            hc_eps: float,
            sinkhorn_iters: int,
            post_mult: float,
        ):
            t, hc_mult, hidden = residual.shape
            device = residual.device
            hc_fn_f32 = hc_fn.detach().float()
            hc_base_f32 = hc_base.detach().float()
            scale_vec = torch.cat(
                [
                    hc_scale[0].expand(hc_mult),
                    hc_scale[1].expand(hc_mult),
                    hc_scale[2].expand(hc_mult * hc_mult),
                ]
            ).float()

            next_pre = torch.empty((t, hc_mult), dtype=torch.float32, device=device)
            post = torch.empty((t, hc_mult), dtype=torch.float32, device=device)
            comb = torch.empty((t, hc_mult, hc_mult), dtype=torch.float32, device=device)

            for start in range(0, t, chunk_tokens):
                end = min(t, start + chunk_tokens)
                b = end - start
                flat = residual.detach()[start:end].reshape(b, hc_mult * hidden).float()
                rstd = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
                mixes = (flat * rstd) @ hc_fn_f32.t()
                scaled = mixes * scale_vec + hc_base_f32
                next_pre[start:end] = torch.sigmoid(scaled[:, :hc_mult]) + hc_eps
                post[start:end] = torch.sigmoid(scaled[:, hc_mult : 2 * hc_mult]) * post_mult
                comb_raw = scaled[:, 2 * hc_mult :].view(b, hc_mult, hc_mult)
                comb[start:end], _ = _sinkhorn_forward_and_history(comb_raw, sinkhorn_iters, hc_eps)

            ctx.save_for_backward(residual, hc_fn, hc_scale, hc_base)
            ctx.rms_eps = rms_eps
            ctx.hc_eps = hc_eps
            ctx.sinkhorn_iters = sinkhorn_iters
            ctx.post_mult = post_mult
            return next_pre, post, comb

        @staticmethod
        def backward(ctx, dnext_pre, dpost, dcomb):
            residual, hc_fn, hc_scale, hc_base = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None, None, None, None

            t, hc_mult, hidden = residual.shape
            device = residual.device
            hc_fn_f32 = hc_fn.detach().float()
            hc_base_f32 = hc_base.detach().float()
            scale_vec = torch.cat(
                [
                    hc_scale[0].expand(hc_mult),
                    hc_scale[1].expand(hc_mult),
                    hc_scale[2].expand(hc_mult * hc_mult),
                ]
            ).float()
            dres_out = torch.empty_like(residual)

            for start in range(0, t, chunk_tokens):
                end = min(t, start + chunk_tokens)
                b = end - start
                flat = residual.detach()[start:end].reshape(b, hc_mult * hidden).float()
                rstd = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + ctx.rms_eps)
                mixes = (flat * rstd) @ hc_fn_f32.t()
                scaled = mixes * scale_vec + hc_base_f32

                sig_pre = torch.sigmoid(scaled[:, :hc_mult])
                sig_post = torch.sigmoid(scaled[:, hc_mult : 2 * hc_mult])
                comb_raw = scaled[:, 2 * hc_mult :].view(b, hc_mult, hc_mult)

                dscaled_pre = (
                    dnext_pre[start:end].float() * sig_pre * (1.0 - sig_pre)
                    if dnext_pre is not None
                    else torch.zeros_like(sig_pre)
                )
                dscaled_post = (
                    dpost[start:end].float() * ctx.post_mult * sig_post * (1.0 - sig_post)
                    if dpost is not None
                    else torch.zeros_like(sig_post)
                )
                if dcomb is not None:
                    p0 = torch.softmax(comb_raw, dim=-1)
                    _, history = _sinkhorn_forward_and_history(comb_raw, ctx.sinkhorn_iters, ctx.hc_eps)
                    dscaled_comb = _sinkhorn_backward(dcomb[start:end], p0, history).reshape(b, hc_mult * hc_mult)
                else:
                    dscaled_comb = torch.zeros((b, hc_mult * hc_mult), dtype=torch.float32, device=device)

                dscaled = torch.cat((dscaled_pre, dscaled_post, dscaled_comb), dim=-1)
                dmixes = dscaled * scale_vec
                dnorm = dmixes @ hc_fn_f32
                dot = (dnorm * flat).mean(dim=-1, keepdim=True)
                dflat = rstd * (dnorm - flat * (rstd * rstd) * dot)
                dres_out[start:end] = dflat.view(b, hc_mult, hidden).to(residual.dtype)

            return dres_out, None, None, None, None, None, None, None

    return _MHCMixesFn


def mhc_compute_mixes(
    residual: Any,
    hc_fn: Any,
    hc_scale: Any,
    hc_base: Any,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    post_mult: float = 2.0,
) -> tuple[Any, Any, Any]:
    """Compute `(next_pre [T, 4], post [T, 4], comb [T, 4, 4])` in float32 with analytical backward."""
    return _get_mhc_mixes_fn().apply(
        residual, hc_fn, hc_scale, hc_base, float(rms_eps), float(hc_eps), int(sinkhorn_iters), float(post_mult)
    )


@lru_cache(maxsize=1)
def _get_mhc_collapse_fn():
    import torch

    class _MHCCollapseFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, residual, pre_mix):
            t_len = residual.shape[0]
            chunk = 4_096
            if t_len <= chunk:
                out = (
                    residual.detach().float() * pre_mix.detach().float().unsqueeze(-1)
                ).sum(dim=-2).to(residual.dtype)
            else:
                out = torch.empty(
                    (t_len, residual.shape[-1]), dtype=residual.dtype, device=residual.device
                )
                for s in range(0, t_len, chunk):
                    e = min(t_len, s + chunk)
                    out[s:e] = (
                        residual[s:e].detach().float()
                        * pre_mix[s:e].detach().float().unsqueeze(-1)
                    ).sum(dim=-2).to(residual.dtype)
            ctx.save_for_backward(residual, pre_mix)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            residual, pre_mix = ctx.saved_tensors
            t_len = residual.shape[0]
            chunk = 4_096
            need_res = ctx.needs_input_grad[0]
            need_pre = ctx.needs_input_grad[1]
            if t_len <= chunk:
                g = grad_out.detach().float()
                dres = (
                    (g.unsqueeze(-2) * pre_mix.detach().float().unsqueeze(-1)).to(residual.dtype)
                    if need_res
                    else None
                )
                dpre = (
                    (g.unsqueeze(-2) * residual.detach().float()).sum(dim=-1).to(pre_mix.dtype)
                    if need_pre
                    else None
                )
                return dres, dpre

            dres = torch.empty_like(residual) if need_res else None
            dpre = torch.empty_like(pre_mix) if need_pre else None
            for s in range(0, t_len, chunk):
                e = min(t_len, s + chunk)
                g_c = grad_out[s:e].detach().float().unsqueeze(-2)
                if dres is not None:
                    dres[s:e] = (g_c * pre_mix[s:e].detach().float().unsqueeze(-1)).to(
                        residual.dtype
                    )
                if dpre is not None:
                    dpre[s:e] = (g_c * residual[s:e].detach().float()).sum(dim=-1).to(
                        pre_mix.dtype
                    )
            return dres, dpre

    return _MHCCollapseFn


def mhc_collapse(residual: Any, pre_mix: Any) -> Any:
    """Collapse `[T, 4, H]` residual using `[T, 4]` weights -> `[T, H]` in residual.dtype."""
    return _get_mhc_collapse_fn().apply(residual, pre_mix)


def mhc_pre_lagged(
    residual: Any,
    pre_mix: Any,
    hc_fn: Any,
    hc_scale: Any,
    hc_base: Any,
    norm_weight: Any,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    backend: str = "torch_ref",
) -> tuple[Any, Any, Any, Any]:
    """Lagged mHC pre-sublayer step: returns `(sublayer_input [T, H], post [T, 4], comb [T, 4, 4], next_pre [T, 4])`."""
    next_pre, post, comb = mhc_compute_mixes(
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
    )
    collapsed = mhc_collapse(residual, pre_mix)
    x_norm = rmsnorm(collapsed, norm_weight, rms_eps, backend=backend)
    return x_norm, post, comb, next_pre


@lru_cache(maxsize=1)
def _get_mhc_post_fn():
    import torch

    chunk_tokens = 4_096

    class _MHCPostFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, sublayer_out, residual, post_mix, comb_mix):
            t = residual.shape[0]
            updated = torch.empty_like(residual)
            for start in range(0, t, chunk_tokens):
                end = min(t, start + chunk_tokens)
                mixed = torch.einsum(
                    "tmn,tmh->tnh",
                    comb_mix.detach()[start:end].float(),
                    residual.detach()[start:end].float(),
                )
                upd_c = mixed + (
                    sublayer_out.detach()[start:end].float().unsqueeze(-2)
                    * post_mix.detach()[start:end].float().unsqueeze(-1)
                )
                updated[start:end] = upd_c.to(residual.dtype)
            ctx.save_for_backward(sublayer_out, residual, post_mix, comb_mix)
            return updated

        @staticmethod
        def backward(ctx, grad_out):
            sublayer_out, residual, post_mix, comb_mix = ctx.saved_tensors
            t = residual.shape[0]
            need_sub, need_res, need_post, need_comb = ctx.needs_input_grad[:4]
            dsub = torch.empty_like(sublayer_out) if need_sub else None
            dres = torch.empty_like(residual) if need_res else None
            dpost = torch.empty_like(post_mix) if need_post else None
            dcomb = torch.empty_like(comb_mix) if need_comb else None

            for start in range(0, t, chunk_tokens):
                end = min(t, start + chunk_tokens)
                g = grad_out.detach()[start:end].float()
                if dsub is not None:
                    dsub[start:end] = (g * post_mix.detach()[start:end].float().unsqueeze(-1)).sum(dim=-2).to(
                        sublayer_out.dtype
                    )
                if dres is not None:
                    dres[start:end] = torch.einsum(
                        "tmn,tnh->tmh", comb_mix.detach()[start:end].float(), g
                    ).to(residual.dtype)
                if dpost is not None:
                    dpost[start:end] = (g * sublayer_out.detach()[start:end].float().unsqueeze(-2)).sum(dim=-1).to(
                        post_mix.dtype
                    )
                if dcomb is not None:
                    dcomb[start:end] = torch.einsum(
                        "tnh,tmh->tmn", g, residual.detach()[start:end].float()
                    ).to(comb_mix.dtype)

            return dsub, dres, dpost, dcomb

    return _MHCPostFn


def mhc_post(sublayer_out: Any, residual: Any, post_mix: Any, comb_mix: Any) -> Any:
    """Update 4-stream residual: `comb @ residual + post * sublayer_out` -> `[T, 4, H]`."""
    return _get_mhc_post_fn().apply(sublayer_out, residual, post_mix, comb_mix)


def initial_mhc_state(hidden: Any, hc_mult: int = 4) -> tuple[Any, Any]:
    """Expand initial token embeddings `[T, H]` into `(residual [T, 4, H], pre_mix [T, 4])`."""
    import torch

    residual = hidden.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
    pre_mix = torch.zeros((hidden.shape[0], hc_mult), dtype=torch.float32, device=hidden.device)
    pre_mix[:, 0] = 1.0
    return residual, pre_mix
