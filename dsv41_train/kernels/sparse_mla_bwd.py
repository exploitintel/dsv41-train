"""CSA2 Sparse MLA backward (`dQ`, SWA `dKV_halo`, indexed `dKV`) over `[SWA | indexed]` with sinks.

Exact FlashAttention-style identity for MLA (`K == V == kv`) with per-head attention sinks:
  - `O = sum_k p_k * kv_k`, where `p_k = exp(s_k - lse)` and `p_sink = exp(sink - lse)`, `v_sink = 0`.
  - `D = sum_k p_k * (dO . kv_k)` computed directly in FP32 across SWA and indexed KV
    (exact even with attention sinks, avoids BF16-rounded `O` gradient cancellation, and avoids
    saving `out` for backward).
  - `ds_k = p_k * (dO . kv_k - D)`
  - `dQ_i = sm_scale * sum_k ds_{i,k} * kv_k`
  - `dKV_k += sum_h (p_{i,h,k} * dO_{i,h} + sm_scale * ds_{i,h,k} * Q_{i,h})`

Runs in bounded `query_chunk` tiles (`<= ~470 MiB` chunk scratch at `query_chunk=256`,
`<= ~240 MiB` at `query_chunk=128`), avoiding any `[T_local, H, 640]` materialization.
"""

from __future__ import annotations

import math
from typing import Any

from ..quant import bmm_f32, mm_f32


def sparse_mla_backward_chunked(
    dout: Any,
    q: Any,
    out: Any | None,
    lse: Any,
    kv_swa_with_halo: Any,
    halo_len: int,
    *,
    sliding_window: int,
    kv_indexed: Any | None = None,
    topk_indices: Any | None = None,
    need_dq: bool = True,
    need_dkv_swa: bool = True,
    need_dkv_idx: bool = True,
    query_chunk: int = 128,
    backend: str = "torch_ref",
) -> tuple[Any | None, Any | None, Any | None]:
    """Compute exact `(dQ, dKV_swa_with_halo, dKV_indexed)` using contiguous SWA windows and batched GEMMs.

    Computes `D = sum_k p_k * dp_k` directly in FP32 across SWA and indexed KV (ignoring any
    BF16-rounded `out` tensor so saturated sink/single-key queries retain exact finite gradients).
    Uses contiguous `[lo : hi]` SWA slices and SM121 BF16 Tensor Core matmuls with FP32 output
    when `backend == "sm121"` on CUDA.
    """
    import torch

    del out  # Intentionally unused: D is computed in exact FP32 from `probs * dp`.

    t_local, num_heads, head_dim = q.shape
    device = q.device
    sm_scale = 1.0 / math.sqrt(float(head_dim))

    dq = torch.empty((t_local, num_heads, head_dim), dtype=q.dtype, device=device) if need_dq else None
    dkv_swa = torch.zeros_like(kv_swa_with_halo, dtype=torch.float32) if need_dkv_swa else None
    has_idx = (
        kv_indexed is not None
        and topk_indices is not None
        and kv_indexed.shape[0] > 0
        and topk_indices.shape[1] > 0
    )
    dkv_idx = (
        torch.zeros_like(kv_indexed, dtype=torch.float32)
        if (has_idx and need_dkv_idx)
        else None
    )

    if t_local == 0:
        return (
            dq.to(q.dtype) if dq is not None else None,
            dkv_swa.to(kv_swa_with_halo.dtype) if dkv_swa is not None else None,
            dkv_idx.to(kv_indexed.dtype) if (dkv_idx is not None and kv_indexed is not None) else None,
        )

    use_bf16_tc = backend == "sm121" and q.is_cuda
    work_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
    kv_swa_work = kv_swa_with_halo.detach().to(work_dtype)
    kv_idx_work = kv_indexed.detach().to(work_dtype) if has_idx else None
    neg_inf = float("-inf")

    for start in range(0, t_local, query_chunk):
        end = min(t_local, start + query_chunk)
        b = end - start
        q_c = q[start:end].detach().to(work_dtype)      # [B, H, D]
        do_c = dout[start:end].detach().to(work_dtype)  # [B, H, D]
        lse_c = lse[start:end].detach().float()         # [B, H]

        # 1. Contiguous SWA window [lo : hi] (L <= B + W - 1; zero gather, zero atomic scatter).
        lo = max(0, start + halo_len - (sliding_window - 1))
        hi = end + halo_len
        win_len = hi - lo
        kv_win = kv_swa_work[lo:hi]  # [L, D]

        q_pos = torch.arange(start + halo_len, end + halo_len, device=device, dtype=torch.int64)
        k_pos = torch.arange(lo, hi, device=device, dtype=torch.int64)
        swa_valid = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
            k_pos.unsqueeze(0) >= q_pos.unsqueeze(1) - (sliding_window - 1)
        )  # [B, L]
        swa_valid_3d = swa_valid.unsqueeze(1)

        q_flat = q_c.reshape(b * num_heads, head_dim)
        do_flat = do_c.reshape(b * num_heads, head_dim)

        swa_scores = mm_f32(q_flat, kv_win.t()).view(b, num_heads, win_len) * sm_scale
        swa_scores.masked_fill_(~swa_valid_3d, neg_inf)
        swa_probs = torch.exp(swa_scores - lse_c.unsqueeze(-1))  # exact with sink via saved lse
        del swa_scores
        swa_dp = mm_f32(do_flat, kv_win.t()).view(b, num_heads, win_len)
        swa_dp.masked_fill_(~swa_valid_3d, 0.0)
        d_vec = (swa_probs * swa_dp).sum(dim=-1, keepdim=True)  # [B, H, 1], exact FP32

        # 2. Compute indexed probs & dp first so `d_vec` includes both SWA and indexed streams in FP32.
        use_idx_chunk = False
        idx_clamped = None
        idx_valid = None
        idx_kv = None
        idx_probs = None
        idx_dp = None
        if has_idx and kv_idx_work is not None and topk_indices is not None:
            idx_c = topk_indices[start:end]  # [B, K]
            idx_valid = idx_c >= 0
            if q.is_cuda or bool(idx_valid.any().item()):
                use_idx_chunk = True
                idx_clamped = idx_c.clamp(min=0)
                idx_kv = kv_idx_work[idx_clamped]  # [B, K, D]
                idx_kv.masked_fill_(~idx_valid.unsqueeze(-1), 0.0)
                idx_kv_t = idx_kv.transpose(1, 2)  # [B, D, K]
                idx_scores = bmm_f32(q_c, idx_kv_t) * sm_scale
                idx_scores.masked_fill_(~idx_valid.unsqueeze(1), neg_inf)
                idx_probs = torch.exp(idx_scores - lse_c.unsqueeze(-1))
                del idx_scores
                idx_dp = bmm_f32(do_c, idx_kv_t)
                del idx_kv_t
                idx_dp.masked_fill_(~idx_valid.unsqueeze(1), 0.0)
                d_vec = d_vec + (idx_probs * idx_dp).sum(dim=-1, keepdim=True)

        # 3. SWA gradient contributions using exact FP32 `d_vec`.
        swa_ds = swa_probs * (swa_dp - d_vec)
        swa_ds.masked_fill_(~swa_valid_3d, 0.0)
        del swa_dp

        swa_nonfinite_kv = (not q.is_cuda) and (not bool(torch.isfinite(kv_win).all().item()))
        nonfinite_any = swa_nonfinite_kv or (
            (not q.is_cuda) and (not bool(torch.isfinite(lse_c).all().item()))
        )
        do_active = (do_c.abs().sum(dim=-1, keepdim=True) > 0.0) if nonfinite_any else None

        if dq is not None:
            if swa_nonfinite_kv:
                dq_terms = swa_ds.unsqueeze(-1) * kv_win.float()[None, None, :, :]
                dq_c = torch.where(swa_valid_3d.unsqueeze(-1), dq_terms, 0.0).sum(dim=2) * sm_scale
            else:
                swa_ds_w = swa_ds.to(work_dtype).reshape(b * num_heads, win_len)
                dq_c = mm_f32(swa_ds_w, kv_win).view(b, num_heads, head_dim) * sm_scale
                del swa_ds_w
        else:
            dq_c = None

        if dkv_swa is not None:
            # MLA shared K=V: dKV = sum_h (p * dO + sm_scale * ds * Q) directly into contiguous slice.
            if do_active is not None:
                swa_p_use = torch.where(do_active & swa_valid_3d, swa_probs, 0.0)
                swa_ds_use = torch.where(do_active & swa_valid_3d, swa_ds, 0.0)
            else:
                swa_p_use = swa_probs
                swa_ds_use = swa_ds
            swa_p_w = swa_p_use.to(work_dtype).reshape(b * num_heads, win_len)
            swa_ds_w = swa_ds_use.to(work_dtype).reshape(b * num_heads, win_len)
            dkv_win = mm_f32(swa_p_w.t(), do_flat)
            dkv_win.add_(mm_f32(swa_ds_w.t(), q_flat), alpha=sm_scale)
            dkv_swa[lo:hi].add_(dkv_win)
            del swa_p_w, swa_ds_w, dkv_win
        del swa_probs, swa_ds

        # 4. Indexed gradient contributions using exact FP32 `d_vec`.
        if use_idx_chunk and idx_probs is not None and idx_dp is not None and idx_kv is not None and idx_valid is not None and idx_clamped is not None:
            idx_ds = idx_probs * (idx_dp - d_vec)
            idx_ds.masked_fill_(~idx_valid.unsqueeze(1), 0.0)
            del idx_dp

            idx_ds_for_dq = idx_ds.to(work_dtype)
            if dq_c is not None:
                dq_c.add_(bmm_f32(idx_ds_for_dq, idx_kv), alpha=sm_scale)
            del idx_kv, idx_ds_for_dq

            if dkv_idx is not None:
                flat_idx = idx_clamped.reshape(-1)
                if do_active is not None:
                    idx_p_use = torch.where(do_active & idx_valid.unsqueeze(1), idx_probs, 0.0)
                    idx_ds_use = torch.where(do_active & idx_valid.unsqueeze(1), idx_ds, 0.0)
                else:
                    idx_p_use = idx_probs
                    idx_ds_use = idx_ds
                del idx_probs, idx_ds
                idx_p_w = idx_p_use.to(work_dtype)
                dkv_p = bmm_f32(idx_p_w.transpose(1, 2), do_c)
                del idx_p_w
                dkv_p.masked_fill_(~idx_valid.unsqueeze(-1), 0.0)
                dkv_idx.index_add_(0, flat_idx, dkv_p.reshape(-1, head_dim))
                del dkv_p

                idx_ds_w = idx_ds_use.to(work_dtype)
                dkv_q = bmm_f32(idx_ds_w.transpose(1, 2), q_c)
                del idx_ds_w
                dkv_q.masked_fill_(~idx_valid.unsqueeze(-1), 0.0)
                dkv_idx.index_add_(0, flat_idx, dkv_q.reshape(-1, head_dim), alpha=sm_scale)
                del dkv_q
            else:
                del idx_probs, idx_ds

        if dq is not None and dq_c is not None:
            dq[start:end] = dq_c.to(q.dtype)

    return (
        dq,
        dkv_swa.to(kv_swa_with_halo.dtype) if dkv_swa is not None else None,
        dkv_idx.to(kv_indexed.dtype) if (dkv_idx is not None and kv_indexed is not None) else None,
    )
