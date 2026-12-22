"""Fused Triton grouped MXFP4 Tensor Core GEMMs and clamped SwiGLU for SM121 routed MoE.

Eliminates per-expert BF16 weight materialization (`~7.7 GB/layer` forward, `~10.0 GB/layer` backward),
per-expert kernel launch loops (`~480-1,050 launches/layer` -> `3-4 launches/layer`), and blocking
`bincount().tolist()` GPU-to-CPU stream synchronizations.

All MXFP4 E2M1 x UE8M0 -> BF16 unpacking occurs in registers per K-tile before feeding SM121 BF16
Tensor Cores with FP32 accumulation (`tl.dot`), matching `dequant_mxfp4_packed_bf16` + Tensor Core GEMM.
"""

from __future__ import annotations

from typing import Any

# Measured SM121 crossover on DGX Spark (48 experts, H=5120, I=2304):
# - R <= 6,144 (M_e <= 128): fused grouped Triton MXFP4 GEMM is 1.6x - 3.3x faster (DRAM-bandwidth bound).
# - R >  6,144 (M_e >  128): packed-w13 dequant + cuBLAS SM121 Tensor Core GEMM + fused Triton SwiGLU wins.
GROUPED_TRITON_MAX_ROWS = 6_144


def pack_local_experts_in_place(
    weights: dict[str, Any],
    *,
    num_hidden_layers: int,
    expert_start: int,
    experts_per_rank: int,
    hidden_size: int,
    intermediate_size: int,
) -> int:
    """Pack each layer's local MXFP4 experts into contiguous `[E, 2*I, H/2]` and `[E, H, I/2]` slabs.

    Replaces the individual per-expert `weights` entries with zero-copy contiguous slice views into
    the packed slabs one layer at a time, so net memory increase is `0.000 GiB` and all existing
    per-expert callers remain 100% compatible. Returns the number of layers packed.
    """
    import torch

    if experts_per_rank <= 0 or hidden_size % 32 != 0 or intermediate_size % 32 != 0:
        return 0

    packed_layers = 0
    half_h = hidden_size // 2
    scale_h = hidden_size // 32
    half_i = intermediate_size // 2
    scale_i = intermediate_size // 32

    for layer_id in range(num_hidden_layers):
        prefix = f"layers.{layer_id}.ffn.experts"
        k_packed_w13 = f"{prefix}._packed_w13_u8"
        k_packed_meta = f"{prefix}._packed_meta"
        if k_packed_w13 in weights and weights.get(k_packed_meta) == (expert_start, experts_per_rank):
            packed_layers += 1
            continue

        # Verify all local experts exist on CUDA with expected 1-byte MXFP4 shapes before allocating slabs.
        all_present = True
        device = None
        for local_e in range(experts_per_rank):
            ge = expert_start + local_e
            w1 = weights.get(f"{prefix}.{ge}.w1.weight")
            s1 = weights.get(f"{prefix}.{ge}.w1.scale")
            w3 = weights.get(f"{prefix}.{ge}.w3.weight")
            s3 = weights.get(f"{prefix}.{ge}.w3.scale")
            w2 = weights.get(f"{prefix}.{ge}.w2.weight")
            s2 = weights.get(f"{prefix}.{ge}.w2.scale")
            if (
                w1 is None
                or s1 is None
                or w3 is None
                or s3 is None
                or w2 is None
                or s2 is None
                or not w1.is_cuda
                or w1.element_size() != 1
                or s1.element_size() != 1
                or w3.element_size() != 1
                or s3.element_size() != 1
                or w2.element_size() != 1
                or s2.element_size() != 1
                or tuple(w1.shape) != (intermediate_size, half_h)
                or tuple(s1.shape) != (intermediate_size, scale_h)
                or tuple(w3.shape) != (intermediate_size, half_h)
                or tuple(s3.shape) != (intermediate_size, scale_h)
                or tuple(w2.shape) != (hidden_size, half_i)
                or tuple(s2.shape) != (hidden_size, scale_i)
            ):
                all_present = False
                break
            if device is None:
                device = w1.device
        # Drop local references before rebinding dict keys so per-expert storages hit refcount 0 immediately.
        w1 = s1 = w3 = s3 = w2 = s2 = None
        if not all_present or device is None:
            continue

        # Remove any stale packed slabs from a prior packing configuration before allocating new ones.
        for stale_k in (k_packed_w13, f"{prefix}._packed_w13_sc", f"{prefix}._packed_w2_u8", f"{prefix}._packed_w2_sc"):
            weights.pop(stale_k, None)

        w13_u8 = torch.empty((experts_per_rank, 2 * intermediate_size, half_h), dtype=torch.uint8, device=device)
        w13_sc = torch.empty((experts_per_rank, 2 * intermediate_size, scale_h), dtype=torch.uint8, device=device)
        w2_u8 = torch.empty((experts_per_rank, hidden_size, half_i), dtype=torch.uint8, device=device)
        w2_sc = torch.empty((experts_per_rank, hidden_size, scale_i), dtype=torch.uint8, device=device)

        for local_e in range(experts_per_rank):
            ge = expert_start + local_e
            kw1, ks1 = f"{prefix}.{ge}.w1.weight", f"{prefix}.{ge}.w1.scale"
            kw3, ks3 = f"{prefix}.{ge}.w3.weight", f"{prefix}.{ge}.w3.scale"
            kw2, ks2 = f"{prefix}.{ge}.w2.weight", f"{prefix}.{ge}.w2.scale"

            dt_w1 = weights[kw1].dtype
            dt_w3 = weights[kw3].dtype
            dt_w2 = weights[kw2].dtype
            dt_s1 = weights[ks1].dtype
            dt_s3 = weights[ks3].dtype
            dt_s2 = weights[ks2].dtype

            w13_u8[local_e, :intermediate_size].copy_(weights[kw1].view(torch.uint8))
            w13_u8[local_e, intermediate_size:].copy_(weights[kw3].view(torch.uint8))
            w13_sc[local_e, :intermediate_size].copy_(weights[ks1].view(torch.uint8))
            w13_sc[local_e, intermediate_size:].copy_(weights[ks3].view(torch.uint8))
            w2_u8[local_e].copy_(weights[kw2].view(torch.uint8))
            w2_sc[local_e].copy_(weights[ks2].view(torch.uint8))

            # Rebind per-expert keys to zero-copy views so individual storages free immediately.
            weights[kw1] = w13_u8[local_e, :intermediate_size].view(dt_w1)
            weights[kw3] = w13_u8[local_e, intermediate_size:].view(dt_w3)
            weights[ks1] = w13_sc[local_e, :intermediate_size].view(dt_s1)
            weights[ks3] = w13_sc[local_e, intermediate_size:].view(dt_s3)
            weights[kw2] = w2_u8[local_e].view(dt_w2)
            weights[ks2] = w2_sc[local_e].view(dt_s2)

        weights[k_packed_w13] = w13_u8
        weights[f"{prefix}._packed_w13_sc"] = w13_sc
        weights[f"{prefix}._packed_w2_u8"] = w2_u8
        weights[f"{prefix}._packed_w2_sc"] = w2_sc
        weights[k_packed_meta] = (expert_start, experts_per_rank)
        # Release freed 20 MiB / 2 MiB CUDACachingAllocator segments back to unified RAM every layer
        # so physical memory_reserved() never hoards +33 GiB of fragmented pre-pack pools.
        torch.cuda.empty_cache()
        packed_layers += 1

    return packed_layers


def get_packed_layer_experts(
    weights: dict[str, Any],
    layer_id: int,
    *,
    expert_start: int | None = None,
    experts_per_rank: int | None = None,
) -> tuple[Any, Any, Any, Any] | None:
    """Return `(w13_u8, w13_sc, w2_u8, w2_sc)` if layer experts are packed for this rank, else `None`."""
    prefix = f"layers.{layer_id}.ffn.experts"
    w13_u8 = weights.get(f"{prefix}._packed_w13_u8")
    if w13_u8 is None:
        return None
    meta = weights.get(f"{prefix}._packed_meta")
    if expert_start is not None and experts_per_rank is not None:
        if meta != (expert_start, experts_per_rank) or w13_u8.shape[0] != experts_per_rank:
            return None
    elif experts_per_rank is not None and w13_u8.shape[0] != experts_per_rank:
        return None
    return (
        w13_u8,
        weights[f"{prefix}._packed_w13_sc"],
        weights[f"{prefix}._packed_w2_u8"],
        weights[f"{prefix}._packed_w2_sc"],
    )


def build_expert_offsets(valid_e: Any, experts_per_rank: int) -> Any:
    """Build `[experts_per_rank + 1]` int32 cumulative token offsets on GPU with zero CPU sync."""
    import torch

    if experts_per_rank < 0:
        raise ValueError(f"experts_per_rank must be >= 0, got {experts_per_rank}")
    counts = torch.bincount(valid_e, minlength=experts_per_rank)
    if counts.shape[0] != experts_per_rank:
        raise ValueError(
            f"local expert IDs exceed experts_per_rank={experts_per_rank} (bincount len={counts.shape[0]})"
        )
    offs = torch.empty((experts_per_rank + 1,), dtype=torch.int32, device=valid_e.device)
    offs[0] = 0
    if experts_per_rank > 0:
        torch.cumsum(counts, dim=0, out=offs[1:])
    return offs


def _get_triton_grouped_kernels():
    import triton
    import triton.language as tl

    cached = getattr(_get_triton_grouped_kernels, "_cached", None)
    if cached is not None:
        return cached

    @triton.jit
    def _decode_e2m1_pair_bf16(packed_i32, scale_f32):
        lo = packed_i32 & 0xF
        lo_sign = (lo & 8) << 12
        lo_mag = lo & 7
        lo_u16 = tl.where(
            lo_mag == 0,
            lo_sign,
            lo_sign | ((126 + (lo_mag >> 1)) << 7) | (tl.where(lo_mag > 1, lo_mag & 1, 0) << 6),
        ).to(tl.uint16)
        lo_bf16 = (lo_u16.to(tl.bfloat16, bitcast=True).to(tl.float32) * scale_f32).to(tl.bfloat16)

        hi = (packed_i32 >> 4) & 0xF
        hi_sign = (hi & 8) << 12
        hi_mag = hi & 7
        hi_u16 = tl.where(
            hi_mag == 0,
            hi_sign,
            hi_sign | ((126 + (hi_mag >> 1)) << 7) | (tl.where(hi_mag > 1, hi_mag & 1, 0) << 6),
        ).to(tl.uint16)
        hi_bf16 = (hi_u16.to(tl.bfloat16, bitcast=True).to(tl.float32) * scale_f32).to(tl.bfloat16)
        return lo_bf16, hi_bf16

    @triton.jit
    def _ue8m0_u8_to_f32(exp_i32):
        bits = tl.where(exp_i32 == 0, 0x00400000, exp_i32 << 23)
        bits = tl.where(exp_i32 == 255, 0x7FC00000, bits)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _grouped_mxfp4_nt_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        offs_ptr,
        out_ptr,
        total_rows,
        N,
        K,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        e_idx = tl.arange(0, BLOCK_E)
        e_valid = e_idx < E
        s_e = tl.load(offs_ptr + e_idx, mask=e_valid, other=total_rows)
        e_e = tl.load(offs_ptr + e_idx + 1, mask=e_valid, other=total_rows)
        cnt_e = e_e - s_e
        tiles_e = (cnt_e + BLOCK_M - 1) // BLOCK_M
        total_tiles = tl.sum(tiles_e, axis=0)
        if pid_m >= total_tiles:
            return

        tile_end = tl.cumsum(tiles_e, axis=0)
        tile_start = tile_end - tiles_e
        match = (pid_m >= tile_start) & (pid_m < tile_end) & e_valid
        expert_id = tl.sum(tl.where(match, e_idx, 0), axis=0)
        row_start = tl.sum(tl.where(match, s_e, 0), axis=0)
        row_end = tl.sum(tl.where(match, e_e, 0), axis=0)
        local_tile = pid_m - tl.sum(tl.where(match, tile_start, 0), axis=0)

        m_offs = row_start + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < row_end
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        half_k = K // 2
        scale_k = K // 32
        HALF_BK: tl.constexpr = BLOCK_K // 2
        SCALE_BK: tl.constexpr = BLOCK_K // 32

        w_expert_ptr = w_ptr + expert_id.to(tl.int64) * N * half_k
        s_expert_ptr = s_ptr + expert_id.to(tl.int64) * N * scale_k

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            a_bf16 = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * K + k_offs[None, :].to(tl.int64),
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            kb_offs = (k0 // 2) + tl.arange(0, HALF_BK)
            kb_mask = kb_offs < half_k
            w_packed = tl.load(
                w_expert_ptr + n_offs[:, None].to(tl.int64) * half_k + kb_offs[None, :].to(tl.int64),
                mask=n_mask[:, None] & kb_mask[None, :],
                other=0,
            ).to(tl.int32)

            ks_offs = (k0 // 32) + tl.arange(0, SCALE_BK)
            ks_mask = ks_offs < scale_k
            exp_i32 = tl.load(
                s_expert_ptr + n_offs[:, None].to(tl.int64) * scale_k + ks_offs[None, :].to(tl.int64),
                mask=n_mask[:, None] & ks_mask[None, :],
                other=127,
            ).to(tl.int32)
            sc_f32 = _ue8m0_u8_to_f32(exp_i32)
            sc_exp = tl.broadcast_to(sc_f32[:, :, None], (BLOCK_N, SCALE_BK, 16)).reshape(BLOCK_N, HALF_BK)

            lo_bf16, hi_bf16 = _decode_e2m1_pair_bf16(w_packed, sc_exp)
            w_nk = tl.join(lo_bf16, hi_bf16).reshape(BLOCK_N, BLOCK_K)
            acc = tl.dot(a_bf16, tl.trans(w_nk), acc)

        out_ptrs = out_ptr + m_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64)
        out_mask = m_mask[:, None] & n_mask[None, :]
        if OUT_BF16:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)
        else:
            tl.store(out_ptrs, acc, mask=out_mask)

    @triton.jit
    def _grouped_mxfp4_nn_kernel(
        dy_ptr,
        w_ptr,
        s_ptr,
        offs_ptr,
        out_ptr,
        total_rows,
        N,
        K,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K_OUT: tl.constexpr,
        BLOCK_N_RED: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)

        e_idx = tl.arange(0, BLOCK_E)
        e_valid = e_idx < E
        s_e = tl.load(offs_ptr + e_idx, mask=e_valid, other=total_rows)
        e_e = tl.load(offs_ptr + e_idx + 1, mask=e_valid, other=total_rows)
        cnt_e = e_e - s_e
        tiles_e = (cnt_e + BLOCK_M - 1) // BLOCK_M
        total_tiles = tl.sum(tiles_e, axis=0)
        if pid_m >= total_tiles:
            return

        tile_end = tl.cumsum(tiles_e, axis=0)
        tile_start = tile_end - tiles_e
        match = (pid_m >= tile_start) & (pid_m < tile_end) & e_valid
        expert_id = tl.sum(tl.where(match, e_idx, 0), axis=0)
        row_start = tl.sum(tl.where(match, s_e, 0), axis=0)
        row_end = tl.sum(tl.where(match, e_e, 0), axis=0)
        local_tile = pid_m - tl.sum(tl.where(match, tile_start, 0), axis=0)

        m_offs = row_start + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < row_end

        half_k = K // 2
        scale_k = K // 32
        HALF_BKO: tl.constexpr = BLOCK_K_OUT // 2
        SCALE_BKO: tl.constexpr = BLOCK_K_OUT // 32

        ko_offs = pid_k * BLOCK_K_OUT + tl.arange(0, BLOCK_K_OUT)
        ko_mask = ko_offs < K
        kb_offs = pid_k * HALF_BKO + tl.arange(0, HALF_BKO)
        kb_mask = kb_offs < half_k
        ks_offs = pid_k * SCALE_BKO + tl.arange(0, SCALE_BKO)
        ks_mask = ks_offs < scale_k

        w_expert_ptr = w_ptr + expert_id.to(tl.int64) * N * half_k
        s_expert_ptr = s_ptr + expert_id.to(tl.int64) * N * scale_k

        acc = tl.zeros((BLOCK_M, BLOCK_K_OUT), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N_RED):
            n_offs = n0 + tl.arange(0, BLOCK_N_RED)
            n_mask = n_offs < N

            dy_bf16 = tl.load(
                dy_ptr + m_offs[:, None].to(tl.int64) * N + n_offs[None, :].to(tl.int64),
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            w_packed = tl.load(
                w_expert_ptr + n_offs[:, None].to(tl.int64) * half_k + kb_offs[None, :].to(tl.int64),
                mask=n_mask[:, None] & kb_mask[None, :],
                other=0,
            ).to(tl.int32)

            exp_i32 = tl.load(
                s_expert_ptr + n_offs[:, None].to(tl.int64) * scale_k + ks_offs[None, :].to(tl.int64),
                mask=n_mask[:, None] & ks_mask[None, :],
                other=127,
            ).to(tl.int32)
            sc_f32 = _ue8m0_u8_to_f32(exp_i32)
            sc_exp = tl.broadcast_to(sc_f32[:, :, None], (BLOCK_N_RED, SCALE_BKO, 16)).reshape(
                BLOCK_N_RED, HALF_BKO
            )

            lo_bf16, hi_bf16 = _decode_e2m1_pair_bf16(w_packed, sc_exp)
            w_nk = tl.join(lo_bf16, hi_bf16).reshape(BLOCK_N_RED, BLOCK_K_OUT)
            acc = tl.dot(dy_bf16, w_nk, acc)

        out_ptrs = out_ptr + m_offs[:, None].to(tl.int64) * K + ko_offs[None, :].to(tl.int64)
        out_mask = m_mask[:, None] & ko_mask[None, :]
        if OUT_BF16:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)
        else:
            tl.store(out_ptrs, acc, mask=out_mask)

    @triton.jit
    def _swiglu_weighted_fwd_kernel(
        gu_ptr,
        w_ptr,
        out_ptr,
        R,
        I,
        limit,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        cols = blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = (row < R) & (cols < I)

        g_raw = tl.load(gu_ptr + row * (2 * I) + cols, mask=mask, other=0.0).to(tl.float32)
        u_raw = tl.load(gu_ptr + row * (2 * I) + I + cols, mask=mask, other=0.0).to(tl.float32)
        rw = tl.load(w_ptr + row, mask=(row < R), other=0.0).to(tl.float32)

        # Use tl.where instead of tl.minimum/tl.maximum so NaN inputs propagate identically to torch.clamp.
        g = tl.where(g_raw > limit, limit, g_raw)
        u = tl.where(u_raw > limit, limit, tl.where(u_raw < -limit, -limit, u_raw))
        silu_g = g * tl.sigmoid(g)
        out = silu_g * u * rw
        tl.store(out_ptr + row * I + cols, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_weighted_bwd_kernel(
        gu_ptr,
        dy_ptr,
        w_ptr,
        dgu_ptr,
        dw_ptr,
        R,
        I,
        limit,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= R:
            return
        cols = tl.arange(0, BLOCK_I)
        mask = cols < I

        g_raw = tl.load(gu_ptr + row * (2 * I) + cols, mask=mask, other=0.0).to(tl.float32)
        u_raw = tl.load(gu_ptr + row * (2 * I) + I + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * I + cols, mask=mask, other=0.0).to(tl.float32)
        rw = tl.load(w_ptr + row).to(tl.float32)

        g_clamped = g_raw > limit
        u_clamped = (u_raw > limit) | (u_raw < -limit)
        g = tl.where(g_clamped, limit, g_raw)
        u = tl.where(u_raw > limit, limit, tl.where(u_raw < -limit, -limit, u_raw))

        sig = tl.sigmoid(g)
        silu_g = g * sig
        act_unweighted = silu_g * u
        dw = tl.sum(tl.where(mask, dy * act_unweighted, 0.0), axis=0)
        tl.store(dw_ptr + row, dw)

        dy_w = dy * rw
        dg = tl.where(g_clamped, 0.0, dy_w * u * sig * (1.0 + g * (1.0 - sig)))
        du = tl.where(u_clamped, 0.0, dy_w * silu_g)
        tl.store(dgu_ptr + row * (2 * I) + cols, dg.to(tl.bfloat16), mask=mask)
        tl.store(dgu_ptr + row * (2 * I) + I + cols, du.to(tl.bfloat16), mask=mask)

    cached = (
        _grouped_mxfp4_nt_kernel,
        _grouped_mxfp4_nn_kernel,
        _swiglu_weighted_fwd_kernel,
        _swiglu_weighted_bwd_kernel,
    )
    _get_triton_grouped_kernels._cached = cached
    return cached


def grouped_mxfp4_nt(
    x_sorted: Any,
    w_u8: Any,
    w_sc: Any,
    offs: Any,
    *,
    out_dtype: Any | None = None,
    out: Any | None = None,
) -> Any:
    """Compute grouped `Y = X @ W_e^T` across all local experts in 1 Triton Tensor Core launch."""
    import torch
    import triton

    nt_kernel, _, _, _ = _get_triton_grouped_kernels()
    r_count, k = x_sorted.shape
    w_u8_c = w_u8.view(torch.uint8).contiguous()
    w_sc_c = w_sc.view(torch.uint8).contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    num_experts, n, half_k = w_u8_c.shape
    if half_k * 2 != k or k % 64 != 0:
        raise ValueError(f"grouped_mxfp4_nt expected K={k} divisible by 64 and half_k={half_k} == K/2")
    if tuple(w_sc_c.shape) != (num_experts, n, k // 32):
        raise ValueError(f"grouped_mxfp4_nt expected scale shape {(num_experts, n, k // 32)}, got {tuple(w_sc_c.shape)}")
    if tuple(offs_c.shape) != (num_experts + 1,):
        raise ValueError(f"grouped_mxfp4_nt expected offs shape {(num_experts + 1,)}, got {tuple(offs_c.shape)}")
    dt = (out.dtype if out is not None else x_sorted.dtype) if out_dtype is None else out_dtype
    if dt not in (torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported out_dtype={dt}; expected bfloat16 or float32")
    if out is None:
        out_buf = torch.empty((r_count, n), dtype=dt, device=x_sorted.device)
    else:
        if tuple(out.shape) != (r_count, n) or out.dtype != dt or not out.is_contiguous():
            raise ValueError(f"invalid out buffer shape={tuple(out.shape)} dtype={out.dtype} contiguous={out.is_contiguous()}")
        out_buf = out
    if r_count == 0:
        return out_buf

    x_bf16 = x_sorted.to(torch.bfloat16).contiguous()
    block_m = 64
    block_n = 128
    block_k = 64
    block_e = max(16, triton.next_power_of_2(num_experts))
    max_m_tiles = (r_count // block_m) + num_experts
    grid = (max_m_tiles, triton.cdiv(n, block_n))
    nt_kernel[grid](
        x_bf16,
        w_u8_c,
        w_sc_c,
        offs_c,
        out_buf,
        r_count,
        n,
        k,
        E=num_experts,
        BLOCK_E=block_e,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        OUT_BF16=(dt == torch.bfloat16),
        num_warps=8,
        num_stages=3,
    )
    return out_buf


def grouped_mxfp4_nn(
    dy_sorted: Any,
    w_u8: Any,
    w_sc: Any,
    offs: Any,
    *,
    out_dtype: Any | None = None,
    out: Any | None = None,
) -> Any:
    """Compute grouped `Out = dY @ W_e` across all local experts in 1 Triton Tensor Core launch."""
    import torch
    import triton

    _, nn_kernel, _, _ = _get_triton_grouped_kernels()
    r_count, n = dy_sorted.shape
    w_u8_c = w_u8.view(torch.uint8).contiguous()
    w_sc_c = w_sc.view(torch.uint8).contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    num_experts, w_n, half_k = w_u8_c.shape
    k = half_k * 2
    if w_n != n or k % 64 != 0:
        raise ValueError(f"grouped_mxfp4_nn expected w_n={w_n} == {n} and K={k} divisible by 64")
    if tuple(w_sc_c.shape) != (num_experts, n, k // 32):
        raise ValueError(f"grouped_mxfp4_nn expected scale shape {(num_experts, n, k // 32)}, got {tuple(w_sc_c.shape)}")
    if tuple(offs_c.shape) != (num_experts + 1,):
        raise ValueError(f"grouped_mxfp4_nn expected offs shape {(num_experts + 1,)}, got {tuple(offs_c.shape)}")
    dt = (out.dtype if out is not None else torch.float32) if out_dtype is None else out_dtype
    if dt not in (torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported out_dtype={dt}; expected bfloat16 or float32")
    if out is None:
        out_buf = torch.empty((r_count, k), dtype=dt, device=dy_sorted.device)
    else:
        if tuple(out.shape) != (r_count, k) or out.dtype != dt or not out.is_contiguous():
            raise ValueError(f"invalid out buffer shape={tuple(out.shape)} dtype={out.dtype} contiguous={out.is_contiguous()}")
        out_buf = out
    if r_count == 0:
        return out_buf

    dy_bf16 = dy_sorted.to(torch.bfloat16).contiguous()
    block_m = 64
    block_k_out = 128
    block_n_red = 64
    block_e = max(16, triton.next_power_of_2(num_experts))
    max_m_tiles = (r_count // block_m) + num_experts
    grid = (max_m_tiles, triton.cdiv(k, block_k_out))
    nn_kernel[grid](
        dy_bf16,
        w_u8_c,
        w_sc_c,
        offs_c,
        out_buf,
        r_count,
        n,
        k,
        E=num_experts,
        BLOCK_E=block_e,
        BLOCK_M=block_m,
        BLOCK_K_OUT=block_k_out,
        BLOCK_N_RED=block_n_red,
        OUT_BF16=(dt == torch.bfloat16),
        num_warps=8,
        num_stages=3,
    )
    return out_buf


def triton_swiglu_weighted_fwd(gate_up: Any, row_weights: Any, *, clamp_value: float) -> Any:
    """Fused clamped weighted SwiGLU forward over `[R, 2 * I]` -> `[R, I]` BF16."""
    import torch
    import triton

    _, _, fwd_kernel, _ = _get_triton_grouped_kernels()
    r_count, two_i = gate_up.shape
    inter = two_i // 2
    out = torch.empty((r_count, inter), dtype=torch.bfloat16, device=gate_up.device)
    if r_count == 0:
        return out
    block_i = 512
    grid = (r_count, triton.cdiv(inter, block_i))
    fwd_kernel[grid](
        gate_up.contiguous(),
        row_weights.contiguous(),
        out,
        r_count,
        inter,
        float(clamp_value),
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out


def triton_swiglu_weighted_bwd(
    gate_up: Any,
    dact: Any,
    row_weights: Any,
    *,
    clamp_value: float,
) -> tuple[Any, Any]:
    """Fused clamped weighted SwiGLU backward over `[R, 2 * I]` -> `(dgate_up [R, 2 * I] BF16, dw [R] FP32)`."""
    import torch
    import triton

    _, _, _, bwd_kernel = _get_triton_grouped_kernels()
    r_count, two_i = gate_up.shape
    inter = two_i // 2
    dgu = torch.empty((r_count, two_i), dtype=torch.bfloat16, device=gate_up.device)
    dw = torch.empty((r_count,), dtype=torch.float32, device=gate_up.device)
    if r_count == 0:
        return dgu, dw
    block_i = max(64, triton.next_power_of_2(inter))
    if block_i > 8192:
        from ..quant import swiglu_clamped_backward_tensors

        dg, du, dw_ref = swiglu_clamped_backward_tensors(
            gate_up[:, :inter], gate_up[:, inter:], dact, clamp_value=clamp_value, row_weights=row_weights
        )
        assert dw_ref is not None
        dgu[:, :inter] = dg.to(torch.bfloat16)
        dgu[:, inter:] = du.to(torch.bfloat16)
        return dgu, dw_ref
    num_warps = 8 if block_i >= 1024 else 4
    bwd_kernel[(r_count,)](
        gate_up.contiguous(),
        dact.contiguous(),
        row_weights.contiguous(),
        dgu,
        dw,
        r_count,
        inter,
        float(clamp_value),
        BLOCK_I=block_i,
        num_warps=num_warps,
    )
    return dgu, dw
