"""Comprehensive M2 tests: MXFP8/MXFP4 quant, RoPE, lagged mHC, Engram, CSA2, MoE,
chunked VP cross-entropy, zero-LoRA parity, and real 2-rank SP/EP/VP equivalence.
"""

from __future__ import annotations

import json
import math
import os
import socket
import struct
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dsv41_train.config import DeepSeekV41Config  # noqa: E402
from dsv41_train.gate1 import run_gate1  # noqa: E402
from dsv41_train.fabric import DistContext  # noqa: E402
from dsv41_train.model import (  # noqa: E402
    DeepSeekV41Model,
    LoRAAdapter,
    chunked_vocab_parallel_ce_loss,
    sp_chunked_vocab_parallel_ce_loss,
)
from dsv41_train.ops.attention import (  # noqa: E402
    compress_kv_latent,
    indexer_topk_select,
    sparse_mla_forward_ref,
)
from dsv41_train.ops.engram import (  # noqa: E402
    engram_gate_ref,
    lookup_sharded_engram_rows_sp,
)
from dsv41_train.ops.mhc import (  # noqa: E402
    initial_mhc_state,
    mhc_collapse,
    mhc_post,
    mhc_pre_lagged,
    sinkhorn_normalize,
)
from dsv41_train.ops.moe import route_tokens_sqrtsoftplus  # noqa: E402
from dsv41_train.ops.rope import (  # noqa: E402
    apply_rope_tail_interleaved,
    build_cos_sin,
    compute_inv_freq,
)
from dsv41_train.quant import (  # noqa: E402
    dequant_mxfp4_packed,
    dequant_mxfp8_block32,
    rmsnorm,
    swiglu_clamped,
    ue8m0_to_float32,
)


def _tiny_cfg() -> DeepSeekV41Config:
    """Miniature 4-layer V4.1 config exercising SWA-only (L0), Engram (L1),
    ratio-2 KV+indexer (L2), and ratio-1 KV+candidate (L3).
    """
    return DeepSeekV41Config(
        vocab_size=64,
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        qk_rope_head_dim=32,
        q_lora_rank=64,
        o_lora_rank=32,
        o_groups=2,
        swiglu_limit=10.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=1024,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        routed_scaling_factor=1.5,
        sliding_window=4,
        index_n_heads=4,
        index_head_dim=64,
        index_topk=4,
        candidate_source_layer_id=3,
        candidate_topk_blocks=4,
        candidate_block_size=2,
        hc_mult=4,
        hc_sinkhorn_iters=10,
        hc_eps=1e-6,
        kv_source_layer_ids=(2, 3),
        index_source_layer_ids=(2, 3),
        compress_ratios=(0, 0, 2, 1),
        engram_layer_ids=(1,),
        engram_num_embeddings=(37,),
        engram_n_heads=2,
        engram_head_dim=32,
        weight_block_size=(32, 32),
    )


def _make_mxfp8(rows: int, cols: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    w_f = torch.randn((rows, cols), generator=gen) * 0.2
    w_fp8 = w_f.to(torch.float8_e4m3fn)
    scale = torch.full((rows // 32, cols // 32), 126, dtype=torch.uint8)  # 0.5
    return w_fp8, scale


def _make_mxfp4(rows: int, cols: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    # Random nibble codes 0..15 packed two per byte.
    raw = torch.randint(0, 256, (rows, cols // 2), generator=gen, dtype=torch.int64).to(torch.uint8)
    w_i8 = raw.view(torch.int8)
    scale = torch.full((rows, cols // 32), 124, dtype=torch.uint8)  # 0.125
    return w_i8, scale


def _make_tiny_weights(cfg: DeepSeekV41Config, seed: int = 7) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    h = cfg.hidden_size
    w: dict[str, torch.Tensor] = {
        "embed.weight": (torch.randn((cfg.vocab_size, h), generator=gen) * 0.1).to(torch.bfloat16),
        "norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "head.weight": (torch.randn((cfg.vocab_size, h), generator=gen) * 0.1).to(torch.bfloat16),
    }
    wo_b_in = cfg.o_groups * cfg.o_lora_rank
    heads_per_group = cfg.num_attention_heads // cfg.o_groups

    for lid in range(cfg.num_hidden_layers):
        p = f"layers.{lid}"
        w[f"{p}.attn_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        w[f"{p}.ffn_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        for sub in ("attn", "ffn"):
            w[f"{p}.hc_{sub}_fn"] = torch.randn((24, cfg.hc_mult * h), generator=gen) * 0.02
            w[f"{p}.hc_{sub}_scale"] = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
            w[f"{p}.hc_{sub}_base"] = torch.zeros((24,), dtype=torch.float32)

        w[f"{p}.attn.wq_a.weight"], w[f"{p}.attn.wq_a.scale"] = _make_mxfp8(cfg.q_lora_rank, h, gen)
        w[f"{p}.attn.wq_b.weight"], w[f"{p}.attn.wq_b.scale"] = _make_mxfp8(
            cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank, gen
        )
        w[f"{p}.attn.q_norm.weight"] = torch.ones((cfg.q_lora_rank,), dtype=torch.bfloat16)
        w[f"{p}.attn.wkv.weight"], w[f"{p}.attn.wkv.scale"] = _make_mxfp8(cfg.head_dim, h, gen)
        w[f"{p}.attn.kv_norm.weight"] = torch.ones((cfg.head_dim,), dtype=torch.bfloat16)
        w[f"{p}.attn.wo_a.weight"], w[f"{p}.attn.wo_a.scale"] = _make_mxfp8(
            wo_b_in, heads_per_group * cfg.head_dim, gen
        )
        w[f"{p}.attn.wo_b.weight"], w[f"{p}.attn.wo_b.scale"] = _make_mxfp8(h, wo_b_in, gen)
        w[f"{p}.attn.attn_sink"] = torch.randn((cfg.num_attention_heads,), generator=gen) * 0.1

        if lid in cfg.kv_source_layer_ids:
            w[f"{p}.attn.compressor.norm.weight"] = torch.ones((cfg.head_dim,), dtype=torch.bfloat16)
            w[f"{p}.attn.compressor.wkv.weight"] = (torch.randn((cfg.head_dim, h), generator=gen) * 0.05).to(torch.bfloat16)
            if cfg.compress_ratios[lid] == 2:
                w[f"{p}.attn.compressor.wgate.weight"] = (torch.randn((cfg.head_dim, h), generator=gen) * 0.05).to(torch.bfloat16)
            w[f"{p}.attn.indexer.wk.weight"] = (torch.randn((cfg.index_head_dim, cfg.head_dim), generator=gen) * 0.05).to(torch.bfloat16)
            w[f"{p}.attn.indexer.k_norm.weight"] = torch.ones((cfg.index_head_dim,), dtype=torch.bfloat16)

        if lid in cfg.index_source_layer_ids:
            w[f"{p}.attn.indexer.wq_b.weight"], w[f"{p}.attn.indexer.wq_b.scale"] = _make_mxfp8(
                cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank, gen
            )
            w[f"{p}.attn.indexer.weights_proj.weight"] = (torch.randn((cfg.index_n_heads, h), generator=gen) * 0.1).to(torch.bfloat16)

        if lid in cfg.engram_layer_ids:
            idx_i = cfg.engram_layer_ids.index(lid)
            rows = cfg.engram_num_embeddings[idx_i]
            w[f"{p}.engram.embed.weight"] = (torch.randn((rows, cfg.engram_head_dim), generator=gen) * 0.2).to(torch.float8_e4m3fn)
            w[f"{p}.engram.embed.scale"] = torch.full((rows, cfg.engram_head_dim // 32), 127, dtype=torch.uint8)
            w[f"{p}.engram.q_weight"] = torch.ones((cfg.hc_mult, h), dtype=torch.bfloat16)
            w[f"{p}.engram.k_weight"] = torch.ones((cfg.hc_mult, h), dtype=torch.bfloat16)
            engram_in = 3 * cfg.engram_n_heads * cfg.engram_head_dim
            w[f"{p}.engram.wkv.weight"], w[f"{p}.engram.wkv.scale"] = _make_mxfp8(
                (cfg.hc_mult + 1) * h, engram_in, gen
            )

        w[f"{p}.ffn.gate.weight"] = (torch.randn((cfg.n_routed_experts, h), generator=gen) * 0.1).to(torch.bfloat16)
        w[f"{p}.ffn.gate.bias"] = torch.randn((cfg.n_routed_experts,), generator=gen) * 0.05
        w[f"{p}.ffn.shared_experts.w1.weight"], w[f"{p}.ffn.shared_experts.w1.scale"] = _make_mxfp8(cfg.moe_intermediate_size, h, gen)
        w[f"{p}.ffn.shared_experts.w3.weight"], w[f"{p}.ffn.shared_experts.w3.scale"] = _make_mxfp8(cfg.moe_intermediate_size, h, gen)
        w[f"{p}.ffn.shared_experts.w2.weight"], w[f"{p}.ffn.shared_experts.w2.scale"] = _make_mxfp8(h, cfg.moe_intermediate_size, gen)
        for e in range(cfg.n_routed_experts):
            w[f"{p}.ffn.experts.{e}.w1.weight"], w[f"{p}.ffn.experts.{e}.w1.scale"] = _make_mxfp4(cfg.moe_intermediate_size, h, gen)
            w[f"{p}.ffn.experts.{e}.w3.weight"], w[f"{p}.ffn.experts.{e}.w3.scale"] = _make_mxfp4(cfg.moe_intermediate_size, h, gen)
            w[f"{p}.ffn.experts.{e}.w2.weight"], w[f"{p}.ffn.experts.{e}.w2.scale"] = _make_mxfp4(h, cfg.moe_intermediate_size, gen)

    return w


def test_ue8m0_mxfp8_mxfp4_and_swiglu_exact() -> None:
    s = ue8m0_to_float32(torch.tensor([0, 126, 127, 128, 255], dtype=torch.uint8))
    assert s[0].item() == pytest.approx(2.0 ** -127)
    assert s[1].item() == 0.5
    assert s[2].item() == 1.0
    assert s[3].item() == 2.0
    assert math.isnan(s[4].item())

    # MXFP8 block-32x32
    w_fp8 = torch.ones((32, 64), dtype=torch.float8_e4m3fn)
    sc = torch.tensor([[127, 128]], dtype=torch.uint8)  # [1.0, 2.0]
    dq = dequant_mxfp8_block32(w_fp8, sc)
    assert torch.allclose(dq[:, :32], torch.ones((32, 32)))
    assert torch.allclose(dq[:, 32:], torch.full((32, 32), 2.0))

    # MXFP4 all 16 nibble codes: pack (2i, 2i+1) across 16 bytes -> 32 elements
    packed = torch.tensor([[((2 * i + 1) << 4) | (2 * i) for i in range(8)] + [0] * 8], dtype=torch.uint8).view(torch.int8)
    sc4 = torch.tensor([[128]], dtype=torch.uint8)  # scale 2.0
    dq4 = dequant_mxfp4_packed(packed, sc4)
    expected_16 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    ) * 2.0
    assert torch.allclose(dq4[0, :16], expected_16)

    # Clamped SwiGLU
    g = torch.tensor([[20.0, -20.0]], dtype=torch.float32)
    u = torch.tensor([[15.0, -15.0]], dtype=torch.float32)
    out = swiglu_clamped(g, u, clamp_value=10.0)
    want = F.silu(torch.tensor([[10.0, -20.0]])) * torch.tensor([[10.0, -10.0]])
    assert torch.allclose(out, want)


def test_rope_roundtrip_and_yarn_differs_from_plain() -> None:
    inv_plain = compute_inv_freq(rope_dim=64, compress_ratio=0)
    inv_yarn = compute_inv_freq(rope_dim=64, compress_ratio=2)
    assert not torch.allclose(inv_plain, inv_yarn)

    pos = torch.arange(12)
    cos, sin = build_cos_sin(pos, inv_yarn)
    x = torch.randn((12, 4, 512), dtype=torch.float32)
    rot = apply_rope_tail_interleaved(x, cos, sin, inverse=False)
    # NoPE prefix [0:448] is untouched; tail [448:512] rotates and inverts exactly.
    assert torch.equal(rot[..., :448], x[..., :448])
    assert not torch.allclose(rot[..., 448:], x[..., 448:])
    unrot = apply_rope_tail_interleaved(rot, cos, sin, inverse=True)
    assert torch.allclose(unrot, x, atol=1e-5)


def test_mhc_sinkhorn_and_lagged_step() -> None:
    raw = torch.randn((6, 4, 4))
    ds = sinkhorn_normalize(raw, iters=20, eps=1e-6)
    assert torch.allclose(ds.sum(dim=-1), torch.ones((6, 4)), atol=1e-4)
    assert torch.allclose(ds.sum(dim=-2), torch.ones((6, 4)), atol=1e-4)

    x = torch.randn((6, 32), dtype=torch.bfloat16)
    res, pre = initial_mhc_state(x, hc_mult=4)
    assert torch.equal(mhc_collapse(res, pre), x)

    x_in, post, comb, next_pre = mhc_pre_lagged(
        res, pre,
        hc_fn=torch.randn((24, 128)) * 0.01,
        hc_scale=torch.tensor([0.1, 0.1, 0.1]),
        hc_base=torch.zeros(24),
        norm_weight=torch.ones(32, dtype=torch.bfloat16),
    )
    assert x_in.shape == (6, 32)
    assert next_pre.shape == (6, 4)
    res2 = mhc_post(x_in, res, post, comb)
    assert res2.shape == (6, 4, 32)


def test_engram_gate_and_router_math() -> None:
    # Engram gate: masked-off tokens pass through unchanged EVEN if v holds NaN!
    h = torch.randn((5, 4, 32), dtype=torch.bfloat16)
    kv = torch.randn((5, 5 * 32), dtype=torch.bfloat16)
    kv[1, 4 * 32 :] = float("nan")
    qw = torch.ones((4, 32), dtype=torch.bfloat16)
    kw = torch.ones((4, 32), dtype=torch.bfloat16)
    mask = torch.tensor([True, False, True, False, True])
    out = engram_gate_ref(h, kv, qw, kw, token_mask=mask)
    assert torch.equal(out[1], h[1])
    assert not torch.isnan(out[1]).any()
    assert torch.equal(out[3], h[3])
    assert not torch.equal(out[0], h[0])

    # NaN-safe Engram row lookup: row 0 with 0xFF UE8M0 scale must not leak NaN to out-of-shard hashes.
    w_fp8 = torch.ones((4, 32), dtype=torch.float8_e4m3fn)
    sc_u8 = torch.tensor([[255], [127], [127], [127]], dtype=torch.uint8)
    rows = lookup_sharded_engram_rows_sp(
        torch.tensor([[-1, 10], [1, 2]], dtype=torch.int64),
        w_fp8, sc_u8, t_local=2, shard_start=0, shard_end=4, rank=0, world_size=1,
    )
    assert not torch.isnan(rows).any()
    assert torch.equal(rows[0], torch.zeros_like(rows[0]))

    # Router: bias shifts selection without polluting weight magnitude; weights sum to 1.5;
    # exact ties deterministically pick the lowest expert IDs.
    x = torch.randn((8, 16), dtype=torch.bfloat16)
    gw = torch.randn((12, 16), dtype=torch.bfloat16)
    gb = torch.zeros(12)
    gb[7] = 100.0  # force expert 7 into top-2
    idx, wt = route_tokens_sqrtsoftplus(x, gw, gb, num_experts_per_tok=2, routed_scaling_factor=1.5)
    assert (idx[:, 0] == 7).all()
    assert torch.allclose(wt.sum(dim=-1), torch.full((8,), 1.5), atol=1e-5)

    # Tie-breaking determinism on 384 experts with identical scores: lowest IDs [0, 1, 2, 3, 4, 5] win.
    x_zero = torch.zeros((2, 16), dtype=torch.bfloat16)
    gw_zero = torch.zeros((384, 16), dtype=torch.bfloat16)
    gb_zero = torch.zeros(384)
    idx_tie, _ = route_tokens_sqrtsoftplus(x_zero, gw_zero, gb_zero, num_experts_per_tok=6)
    assert idx_tie[0].tolist() == [0, 1, 2, 3, 4, 5]


def test_compressor_indexer_causality_and_sparse_mla_matches_dense() -> None:
    torch.manual_seed(0)
    t, h, d = 10, 64, 32
    x = torch.randn((t, h), dtype=torch.bfloat16)
    pos = torch.arange(t)
    lat, cpos = compress_kv_latent(
        x, pos,
        wkv=torch.randn((d, h), dtype=torch.bfloat16) * 0.1,
        wgate=torch.randn((d, h), dtype=torch.bfloat16) * 0.1,
        norm_weight=torch.ones(d, dtype=torch.bfloat16),
        compress_ratio=2, rms_eps=1e-6,
    )
    assert lat.shape == (5, d)
    assert cpos.tolist() == [0, 2, 4, 6, 8]

    # Indexer causality, stable tie-breaking, and candidate block filtering.
    iq = torch.randn((t, 4, 16), dtype=torch.bfloat16)
    iw = torch.ones((t, 4), dtype=torch.bfloat16)
    ik = torch.randn((5, 16), dtype=torch.bfloat16)
    sel, cand = indexer_topk_select(
        iq, iw, ik, pos, compress_ratio=2, top_k=4, candidate_block_size=2, emit_candidate_blocks=2
    )
    assert (sel[0] == -1).all()  # pos 0 has 0 completed pairs
    for q in range(t):
        vis = (q + 1) // 2
        valid = sel[q][sel[q] >= 0]
        assert (valid < vis).all()
        assert torch.equal(valid, torch.sort(valid).values)

    # Reindex with candidate_blocks produces valid subset with bounded key_chunk=2.
    sel2, _ = indexer_topk_select(
        iq, iw, ik, pos, compress_ratio=2, top_k=4,
        candidate_blocks=cand, candidate_block_size=2, key_chunk=2,
    )
    assert (sel2[0] == -1).all()

    # Exact all-zero tie-breaking selects lowest indices [0, 1, 2, 3] and lowest blocks [3, 0].
    iq0 = torch.zeros((1, 4, 16), dtype=torch.bfloat16)
    iw0 = torch.ones((1, 4), dtype=torch.bfloat16)
    ik0 = torch.zeros((8, 16), dtype=torch.bfloat16)
    sel_tie, cand_tie = indexer_topk_select(
        iq0, iw0, ik0, torch.tensor([7]), compress_ratio=1, top_k=4,
        candidate_block_size=2, emit_candidate_blocks=2,
    )
    assert sel_tie[0].tolist() == [0, 1, 2, 3]
    assert cand_tie[0].tolist() == [3, 0]  # block 3 is latest visible (+inf), tie picks lowest block 0

    # Candidate block 0 must NOT be wiped out when candidate_blocks also holds -1 padding.
    iq_b0 = torch.ones((1, 4, 16), dtype=torch.bfloat16)
    ik_b0 = torch.zeros((8, 16), dtype=torch.bfloat16)
    ik_b0[0] = 5.0  # highest score lives in block 0, position 0
    cand_with_pad = torch.tensor([[3, 0, -1, -1]], dtype=torch.int64)
    sel_b0, _ = indexer_topk_select(
        iq_b0, iw0, ik_b0, torch.tensor([7]), compress_ratio=1, top_k=2,
        candidate_blocks=cand_with_pad, candidate_block_size=2,
    )
    assert 0 in sel_b0[0].tolist(), f"block 0 was dropped by -1 padding: {sel_b0[0].tolist()}"

    # Sparse MLA with SWA only matches manual causal attention with attention sink.
    q_t = torch.randn((6, 2, 16), dtype=torch.float32)
    kv_t = torch.randn((6, 16), dtype=torch.float32)
    sink = torch.tensor([0.3, -0.5], dtype=torch.float32)
    out, lse = sparse_mla_forward_ref(q_t, kv_t, halo_len=0, attn_sink=sink, sliding_window=3)
    scale = 1.0 / math.sqrt(16.0)
    for i in range(6):
        lo = max(0, i - 2)
        k_slice = kv_t[lo : i + 1]  # [W, 16]
        s = (q_t[i] @ k_slice.t()) * scale  # [2, W]
        m = torch.maximum(s.amax(dim=-1, keepdim=True), sink.unsqueeze(-1))
        e = torch.exp(s - m)
        denom = e.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m)
        want_out = (e / denom) @ k_slice
        want_lse = (m + torch.log(denom)).squeeze(-1)
        assert torch.allclose(out[i], want_out, atol=1e-5)
        assert torch.allclose(lse[i], want_lse, atol=1e-5)


def test_chunked_ce_matches_torch_cross_entropy_and_zero_lora_is_exact() -> None:
    cfg = _tiny_cfg()
    weights = _make_tiny_weights(cfg, seed=11)
    ids = torch.randint(0, cfg.vocab_size, (11,), dtype=torch.int64)
    lw = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])

    # 1. Chunked CE exactness against dense F.cross_entropy
    h_fake = torch.randn((10, cfg.hidden_size), dtype=torch.bfloat16)
    nll_chunk, nll_sum, w_sum = chunked_vocab_parallel_ce_loss(
        h_fake, ids[1:], lw[1:], weights["head.weight"],
        vp_rank=0, vp_world_size=1, vocab_size=cfg.vocab_size, chunk_tokens=3,
    )
    logits = F.linear(h_fake.float(), weights["head.weight"].float())
    per_tok = F.cross_entropy(logits, ids[1:], reduction="none")
    want = (per_tok * lw[1:]).sum() / lw[1:].sum()
    assert w_sum == float(lw[1:].sum().item())
    assert torch.allclose(nll_chunk, want, atol=1e-5)

    # 2. Full 4-layer model + zero-init LoRA bit-identity + non-zero LoRA changes loss
    base = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=None)
    lora = LoRAAdapter(cfg, rank=4, alpha=8.0, vp_rank=0, vp_world_size=1)
    with_lora = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=lora)

    nll_base, _, _ = base.forward_loss(ids, lw)
    nll_zero, _, _ = with_lora.forward_loss(ids, lw)
    assert torch.equal(nll_base, nll_zero)

    # Non-constant B on head.weight must move loss (constant B is softmax shift-invariant!).
    with torch.no_grad():
        gen_b = torch.Generator().manual_seed(99)
        lora.pairs["head.weight"].lora_b.copy_(
            torch.randn(lora.pairs["head.weight"].lora_b.shape, generator=gen_b).to(torch.bfloat16) * 0.2
        )
    nll_head_moved, _, _ = with_lora.forward_loss(ids, lw)
    assert not torch.allclose(nll_base, nll_head_moved)

    # Non-zero B on attention wo_b must also move loss.
    with torch.no_grad():
        lora.pairs["head.weight"].lora_b.zero_()
        lora.pairs["layers.0.attn.wo_b.weight"].lora_b.fill_(0.2)
    nll_attn_moved, _, _ = with_lora.forward_loss(ids, lw)
    assert not torch.allclose(nll_base, nll_attn_moved)

    # Exported PEFT keys match exact flat naming contract (4 layers * 3 attn + 1 head = 13 targets -> 26 tensors)
    sd = lora.export_peft_state_dict()
    assert len(sd) == 26
    assert "base_model.model.model.lm_head.lora_A.weight" in sd
    assert "base_model.model.model.layers.3.self_attn.wo_b.lora_B.weight" in sd

    # Validation guards: non-divisible VP, export without dist, VP mismatch, sm121 refusing synthetic Engram.
    with pytest.raises(ValueError, match="divisible"):
        LoRAAdapter(cfg, rank=4, vp_world_size=3, vp_rank=0)
    lora_vp2 = LoRAAdapter(cfg, rank=4, vp_world_size=2, vp_rank=0)
    with pytest.raises(RuntimeError, match="process group"):
        lora_vp2.export_peft_state_dict()
    with pytest.raises(ValueError, match="does not match"):
        DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=lora_vp2)
    sm_model = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, backend="sm121")
    with pytest.raises(RuntimeError, match="synthetic Engram"):
        sm_model.forward_hidden(ids)


def test_gate1_end_to_end_on_synthetic_checkpoint(tmp_path: Path) -> None:
    """Exercise run_gate1 end-to-end against a real .safetensors + config.json synthetic checkpoint."""
    cfg = _tiny_cfg()
    full_w = _make_tiny_weights(cfg, seed=31)

    # Write config.json matching HF schema.
    hf_cfg = {
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "qk_rope_head_dim": cfg.qk_rope_head_dim,
            "q_lora_rank": cfg.q_lora_rank,
            "o_lora_rank": cfg.o_lora_rank,
            "o_groups": cfg.o_groups,
            "swiglu_limit": cfg.swiglu_limit,
            "rms_norm_eps": cfg.rms_norm_eps,
            "max_position_embeddings": cfg.max_position_embeddings,
            "n_routed_experts": cfg.n_routed_experts,
            "n_shared_experts": cfg.n_shared_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "routed_scaling_factor": cfg.routed_scaling_factor,
            "sliding_window": cfg.sliding_window,
            "index_n_heads": cfg.index_n_heads,
            "index_head_dim": cfg.index_head_dim,
            "index_topk": cfg.index_topk,
            "candidate_source_layer_id": cfg.candidate_source_layer_id,
            "candidate_topk_blocks": cfg.candidate_topk_blocks,
            "candidate_block_size": cfg.candidate_block_size,
            "hc_mult": cfg.hc_mult,
            "hc_sinkhorn_iters": cfg.hc_sinkhorn_iters,
            "hc_eps": cfg.hc_eps,
            "kv_source_layer_ids": list(cfg.kv_source_layer_ids),
            "index_source_layer_ids": list(cfg.index_source_layer_ids),
            "compress_ratios": list(cfg.compress_ratios),
            "engram_layer_ids": list(cfg.engram_layer_ids),
            "engram_num_embeddings": list(cfg.engram_num_embeddings),
            "engram_n_heads": cfg.engram_n_heads,
            "engram_head_dim": cfg.engram_head_dim,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")

    dtype_tags = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float8_e4m3fn: "F8_E4M3",
        torch.uint8: "F8_E8M0",
        torch.int8: "I8",
    }
    header = {}
    offset = 0
    chunks = []
    for k, t in full_w.items():
        raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        header[k] = {"dtype": dtype_tags[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    shard = "model-00001-of-00001.safetensors"
    with open(tmp_path / shard, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard for k in full_w}}),
        encoding="utf-8",
    )

    tok_file = tmp_path / "val.tokens.jsonl"
    tok_file.write_text(
        json.dumps({"ids": [1, 5, 9, 12, 3, 7, 2, 8], "loss_weights": [0, 0, 1, 1, 1, 1, 1, 1]}) + "\n",
        encoding="utf-8",
    )

    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")
    res = run_gate1(ctx, model_dir=tmp_path, tokens_jsonl=tok_file, max_rows=1, backend="torch_ref")
    assert res["verdict"] == "pass"
    assert res["zero_lora_max_diff"] == 0.0
    assert res["total_loss_tokens"] == 6.0
    assert res["mean_nll"] > 0.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _shard_weights_for_rank(
    full_w: dict[str, torch.Tensor], cfg: DeepSeekV41Config, rank: int, world_size: int
) -> dict[str, torch.Tensor]:
    from dsv41_train.sharding import ShardPolicy, classify_tensor

    out: dict[str, torch.Tensor] = {}
    for k, t in full_w.items():
        p = classify_tensor(k, rank, world_size, cfg)
        if p.policy is ShardPolicy.SKIP:
            continue
        if p.policy in (ShardPolicy.REPLICATE, ShardPolicy.EP_EXPERT):
            out[k] = t.clone()
        elif p.policy in (ShardPolicy.VOCAB_ROW_SHARD, ShardPolicy.ENGRAM_ROW_SHARD):
            assert p.row_start is not None and p.row_end is not None and p.pad_to_rows is not None
            sl = t[p.row_start : p.row_end].clone()
            if sl.shape[0] < p.pad_to_rows:
                pad = torch.zeros((p.pad_to_rows - sl.shape[0], *sl.shape[1:]), dtype=sl.dtype)
                sl = torch.cat((sl, pad), dim=0)
            out[k] = sl
    return out


def _gloo_worker(rank: int, world_size: int, port: int, seed: int, seq_len: int, out_q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = _tiny_cfg()
        full_w = _make_tiny_weights(cfg, seed=seed)
        shard_w = _shard_weights_for_rank(full_w, cfg, rank, world_size)
        gen = torch.Generator().manual_seed(123)
        ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64)
        lw = torch.ones((seq_len,), dtype=torch.float32)
        lw[0] = 0.0

        # 1. Base model hidden + NLL parity
        model = DeepSeekV41Model(cfg, shard_w, rank=rank, world_size=world_size, ce_chunk_tokens=4)
        with torch.no_grad():
            h_local = model.forward_hidden(ids)
            nll, _, _ = model.forward_loss(ids, lw)

        # 2. Non-zero VP-sharded LoRA forward NLL + collective PEFT export
        lora = LoRAAdapter(cfg, rank=4, alpha=8.0, vp_rank=rank, vp_world_size=world_size, seed=55)
        with torch.no_grad():
            gb = torch.Generator().manual_seed(99)
            full_head_b = (torch.randn((cfg.vocab_size, 4), generator=gb) * 0.15).to(torch.bfloat16)
            v_shard = cfg.vocab_size // world_size
            lora.pairs["head.weight"].lora_b.copy_(full_head_b[rank * v_shard : (rank + 1) * v_shard])
            lora.pairs["layers.0.attn.wo_b.weight"].lora_b.fill_(0.1)
        lora_model = DeepSeekV41Model(
            cfg, shard_w, rank=rank, world_size=world_size, lora=lora, ce_chunk_tokens=4
        )
        with torch.no_grad():
            lora_nll, _, _ = lora_model.forward_loss(ids, lw)
        exported_head_b = lora.export_peft_state_dict()["base_model.model.model.lm_head.lora_B.weight"]

        out_q.put((
            rank,
            h_local.float().cpu().numpy(),
            float(nll.item()),
            float(lora_nll.item()),
            exported_head_b.float().cpu().numpy(),
        ))
    finally:
        dist.destroy_process_group()


def test_2rank_distributed_sp_ep_vp_matches_single_rank() -> None:
    """Real 2-process gloo distributed run (SP=2, EP=2, VP=2, Engram row-sharded, SWA halo,
    non-zero VP LoRA + PEFT export) must match single-rank hidden states AND NLL across all 4 layers.
    """
    cfg = _tiny_cfg()
    seed = 23
    seq_len = 13  # non-divisible by 2 to exercise SP padding + SWA halo + Engram reduce-scatter!
    full_w = _make_tiny_weights(cfg, seed=seed)
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64)
    lw = torch.ones((seq_len,), dtype=torch.float32)
    lw[0] = 0.0

    single = DeepSeekV41Model(cfg, full_w, rank=0, world_size=1, ce_chunk_tokens=4)
    lora_single = LoRAAdapter(cfg, rank=4, alpha=8.0, vp_rank=0, vp_world_size=1, seed=55)
    with torch.no_grad():
        gb = torch.Generator().manual_seed(99)
        full_head_b = (torch.randn((cfg.vocab_size, 4), generator=gb) * 0.15).to(torch.bfloat16)
        lora_single.pairs["head.weight"].lora_b.copy_(full_head_b)
        lora_single.pairs["layers.0.attn.wo_b.weight"].lora_b.fill_(0.1)
    single_lora = DeepSeekV41Model(
        cfg, full_w, rank=0, world_size=1, lora=lora_single, ce_chunk_tokens=4
    )
    with torch.no_grad():
        want_h = single.forward_hidden(ids)
        want_nll, _, _ = single.forward_loss(ids, lw)
        want_lora_nll, _, _ = single_lora.forward_loss(ids, lw)

    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    port = _free_port()
    mp.spawn(_gloo_worker, args=(2, port, seed, seq_len, out_q), nprocs=2, join=True)

    rows = [out_q.get(), out_q.get()]
    by_rank = {r[0]: r for r in rows}
    assert set(by_rank.keys()) == {0, 1}

    # Exact hidden-state parity across all 13 tokens (catches Engram SP, SWA halo, EP MoE).
    got_h = torch.cat((torch.from_numpy(by_rank[0][1]), torch.from_numpy(by_rank[1][1])), dim=0)[:seq_len]
    h_max_diff = float((got_h.float() - want_h.float()).abs().max().item())
    assert h_max_diff < 1e-3, f"distributed forward_hidden max_diff={h_max_diff}"

    for rank in (0, 1):
        _, _, got_nll, got_lora_nll, got_head_b_np = by_rank[rank]
        got_head_b = torch.from_numpy(got_head_b_np)
        assert abs(got_nll - float(want_nll.item())) < 1e-4, (
            f"rank {rank} base NLL {got_nll} vs single {want_nll.item()}"
        )
        assert abs(got_lora_nll - float(want_lora_nll.item())) < 1e-4, (
            f"rank {rank} LoRA NLL {got_lora_nll} vs single {want_lora_nll.item()}"
        )
        assert torch.equal(got_head_b, full_head_b.float()), "VP-gathered head.weight lora_B mismatch"


def _gloo_ce_bwd_worker(rank: int, world_size: int, port: int, out_q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        gen = torch.Generator().manual_seed(77)
        full_len, h_dim, vocab, r = 13, 32, 64, 4
        t_local = math.ceil(full_len / world_size)
        h_full = (torch.randn((world_size * t_local, h_dim), generator=gen) * 0.3).to(torch.bfloat16)
        head_w = (torch.randn((vocab, h_dim), generator=gen) * 0.2).to(torch.bfloat16)
        la_init = (torch.randn((r, h_dim), generator=gen) * 0.2).to(torch.bfloat16)
        lb_init = (torch.randn((vocab, r), generator=gen) * 0.2).to(torch.bfloat16)
        ids = torch.randint(0, vocab, (full_len,), generator=gen, dtype=torch.int64)
        lw = torch.tensor([0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])

        v_shard = vocab // world_size
        h_local = h_full[rank * t_local : (rank + 1) * t_local].clone().requires_grad_(True)
        head_shard = head_w[rank * v_shard : (rank + 1) * v_shard].clone()
        la = la_init.clone().requires_grad_(True)
        lb = lb_init[rank * v_shard : (rank + 1) * v_shard].clone().requires_grad_(True)

        loss, _, _ = sp_chunked_vocab_parallel_ce_loss(
            h_local,
            ids,
            lw,
            head_shard,
            rank=rank,
            world_size=world_size,
            vocab_size=vocab,
            lora_head=(la, lb, 2.0),
            chunk_tokens=3,
        )
        loss.backward()

        # Also verify prompt-only rank 0 (zero active tokens on rank 0) still receives non-None
        # zero grad on hidden_local so distributed backward never deadlocks.
        h_prompt = h_full[rank * t_local : (rank + 1) * t_local].clone().requires_grad_(True)
        lw_prompt_only_r0 = torch.tensor([0.0] * 8 + [1.0] * 5)
        loss_p, _, _ = sp_chunked_vocab_parallel_ce_loss(
            h_prompt,
            ids,
            lw_prompt_only_r0,
            head_shard,
            rank=rank,
            world_size=world_size,
            vocab_size=vocab,
            lora_head=None,
            chunk_tokens=3,
        )
        loss_p.backward()
        assert h_prompt.grad is not None, f"rank {rank} prompt-only h_local.grad was None"
        if rank == 0:
            assert torch.equal(h_prompt.grad, torch.zeros_like(h_prompt))

        out_q.put((
            rank,
            float(loss.item()),
            h_local.grad.detach().float().cpu().numpy(),
            la.grad.detach().float().cpu().numpy(),
            lb.grad.detach().float().cpu().numpy(),
        ))
    finally:
        dist.destroy_process_group()


def test_2rank_vp_chunked_ce_backward_matches_single_rank() -> None:
    """Differentiable SP+VP chunked CE backward must match dense F.cross_entropy autograd
    for hidden_local.grad, replicated lora_a.grad, and VP-sharded lora_b.grad.
    """
    gen = torch.Generator().manual_seed(77)
    full_len, h_dim, vocab, r = 13, 32, 64, 4
    t_local = math.ceil(full_len / 2)
    h_full = (torch.randn((2 * t_local, h_dim), generator=gen) * 0.3).to(torch.bfloat16)
    head_w = (torch.randn((vocab, h_dim), generator=gen) * 0.2).to(torch.bfloat16)
    la_init = (torch.randn((r, h_dim), generator=gen) * 0.2).to(torch.bfloat16)
    lb_init = (torch.randn((vocab, r), generator=gen) * 0.2).to(torch.bfloat16)
    ids = torch.randint(0, vocab, (full_len,), generator=gen, dtype=torch.int64)
    lw = torch.tensor([0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])

    # Single-rank exact PyTorch autograd reference
    h_ref = h_full[: full_len - 1].clone().float().requires_grad_(True)
    la_ref = la_init.clone().float().requires_grad_(True)
    lb_ref = lb_init.clone().float().requires_grad_(True)
    logits = F.linear(h_ref, head_w.float()) + F.linear(F.linear(h_ref, la_ref), lb_ref) * 2.0
    per_tok = F.cross_entropy(logits, ids[1:], reduction="none")
    ref_loss = (per_tok * lw[1:]).sum() / lw[1:].sum()
    ref_loss.backward()

    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    port = _free_port()
    mp.spawn(_gloo_ce_bwd_worker, args=(2, port, out_q), nprocs=2, join=True)

    by_rank = {r[0]: r for r in (out_q.get(), out_q.get())}
    got_dh = torch.cat((torch.from_numpy(by_rank[0][2]), torch.from_numpy(by_rank[1][2])), dim=0)[: full_len - 1]
    got_dlb = torch.cat((torch.from_numpy(by_rank[0][4]), torch.from_numpy(by_rank[1][4])), dim=0)

    for rank in (0, 1):
        assert abs(by_rank[rank][1] - float(ref_loss.item())) < 1e-5
        assert torch.allclose(torch.from_numpy(by_rank[rank][3]), la_ref.grad, atol=2e-3, rtol=1e-2)
    assert torch.allclose(got_dh, h_ref.grad, atol=2e-3, rtol=1e-2)
    assert torch.allclose(got_dlb, lb_ref.grad, atol=2e-3, rtol=1e-2)


def test_engram_hash_matches_tilelang_sticky_blocked_arithmetic() -> None:
    from types import SimpleNamespace
    from dsv41_train.ops.engram import IMAGE_TOKEN_ID, PAD_TOKEN_ID, compute_engram_hashes_from_geometry

    cfg = _tiny_cfg()
    token_map = [(i * 7 + 3) % 41 for i in range(cfg.vocab_size)]
    pad_val = token_map[PAD_TOKEN_ID]
    primes = (tuple(17 + 2 * h for h in range(24)),)
    offsets = (tuple(sum(primes[0][:h]) for h in range(24)),)
    total = sum(primes[0])
    cfg = DeepSeekV41Config(**{**cfg.__dict__, "engram_n_heads": 8, "engram_num_embeddings": (total,)})
    geom = SimpleNamespace(
        layer_ids=(1,),
        primes=primes,
        offsets=offsets,
        multipliers=((11, 23, 37, 53),),
        num_embeddings=(total,),
        compressed_vocab_size=41,
    )
    ids = torch.tensor([5, 9, IMAGE_TOKEN_ID, 12, 13, 14, 16, 999999, 15], dtype=torch.int64)
    got_by_layer, token_mask = compute_engram_hashes_from_geometry(ids, token_map, geom, cfg)

    assert token_mask.tolist() == [True, True, False, True, True, True, True, True, True]
    got = got_by_layer[1]
    assert got.shape == (len(ids), 24)

    # Scalar reference matching vllm/models/deepseek_v4_1/tilelang/engram_hash.py lines 252-275.
    for t in range(len(ids)):
        for head in range(24):
            order = head // 8 + 2
            blocked = False
            mixed = 0
            for lag in range(4):
                src = -1
                if t - lag >= 0:
                    raw = int(ids[t - lag].item())
                    if 0 <= raw < cfg.vocab_size and raw != IMAGE_TOKEN_ID:
                        src = token_map[raw]
                blocked = blocked or (src == -1)
                if lag < order:
                    val = pad_val if blocked else src
                    mixed ^= val * geom.multipliers[0][lag]
            want = (mixed % primes[0][head]) + offsets[0][head]
            assert int(got[t, head].item()) == want, f"mismatch at t={t}, head={head}"


def test_deterministic_topk_and_sparse_candidate_indexer_match_dense_sort() -> None:
    from dsv41_train.ops.attention import _deterministic_topk

    neg_inf = float("-inf")
    pos_inf = float("inf")
    scores = torch.tensor(
        [
            [1.0, 2.0, 2.0, 2.0, 3.0, 2.0, 0.5],           # boundary tie at 2.0 across multiple indices
            [pos_inf, 1.0, 1.0, neg_inf, 1.0, pos_inf, 0.0],  # +inf and internal ties
            [neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf],  # all -inf
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],           # all-equal ties
        ],
        dtype=torch.float32,
    )
    for k in (1, 3, 5, 7):
        got_v, got_i = _deterministic_topk(scores, k)
        ref_v, ref_i = torch.sort(scores, dim=-1, descending=True, stable=True)
        ref_v, ref_i = ref_v[:, :k], ref_i[:, :k]
        assert torch.equal(got_v, ref_v), f"vals mismatch at k={k}"
        # On valid (> -inf) entries, indices must match lowest-index-wins exactly.
        valid = ref_v > neg_inf
        assert torch.equal(got_i[valid], ref_i[valid]), f"idxs mismatch at k={k}: {got_i} vs {ref_i}"

    # Verify sparse candidate-block indexer path matches dense full-scan exactly,
    # including t_comp % candidate_block_size != 0 (like 243,042 % 8 == 2), duplicate blocks,
    # -1 padding, block 0, and last_vis_blk presence/absence.
    gen = torch.Generator().manual_seed(77)
    t_local, t_comp, h, d = 6, 50, 4, 16  # 50 % 8 == 2 (non-divisible tail block 6 has 2 keys!)
    iq = torch.randn((t_local, h, d), generator=gen, dtype=torch.bfloat16)
    iw = torch.randn((t_local, h), generator=gen, dtype=torch.bfloat16)
    ik = torch.randn((t_comp, d), generator=gen, dtype=torch.bfloat16)
    pos = torch.tensor([0, 7, 15, 31, 49, 49], dtype=torch.int64)
    # (3 + 1) * 8 = 32 < t_comp=50 -> exercises sparse path including partial tail block 6!
    cand = torch.tensor(
        [
            [0, -1, -1],
            [0, 0, -1],       # duplicate block 0
            [1, 0, 2],        # unsorted + includes last_vis_blk=1
            [1, 5, -1],       # omits last_vis_blk=3 (must be force-included)
            [6, 2, 0],        # includes partial tail block 6 + block 0
            [99, -1, 4],      # out-of-range block 99 ignored + tail block 6 force-included
        ],
        dtype=torch.int64,
    )
    got_sparse, _ = indexer_topk_select(
        iq, iw, ik, pos, compress_ratio=1, top_k=6,
        candidate_blocks=cand, candidate_block_size=8,
    )
    # Compare against dense path by emitting 1 candidate block (forces dense path when out_cand is not None).
    got_dense, _ = indexer_topk_select(
        iq, iw, ik, pos, compress_ratio=1, top_k=6,
        candidate_blocks=cand, candidate_block_size=8, emit_candidate_blocks=1,
    )
    assert torch.equal(got_sparse, got_dense), f"sparse {got_sparse} != dense {got_dense}"


def test_contiguous_swa_sparse_mla_and_mxfp4_bf16_lossless() -> None:
    from dsv41_train.kernels.moe_mxfp4_bwd import local_mxfp4_experts_backward
    from dsv41_train.ops.moe import _run_local_mxfp4_experts
    from dsv41_train.quant import dequant_mxfp4_packed_bf16

    # 1. Verify MXFP4 -> BF16 dequant is bit-exact lossless across all 16 nibbles, distinct per-block
    # exponents, exp_u8=255 (NaN), and non-contiguous slices.
    nibs = torch.arange(16, dtype=torch.uint8)
    packed = ((nibs << 4) | nibs.flip(0)).repeat(7, 2)  # [7, 32] -> K=64 (2 blocks per row)
    exps = torch.tensor(
        [[0, 1], [1, 64], [64, 127], [127, 130], [140, 200], [250, 254], [127, 255]],
        dtype=torch.uint8,
    )
    w_f32 = dequant_mxfp4_packed(packed.view(torch.int8), exps)
    w_bf16 = dequant_mxfp4_packed_bf16(packed.view(torch.int8), exps)
    assert w_bf16.dtype == torch.bfloat16
    assert torch.equal(w_bf16[:6].float(), w_f32[:6]), "MXFP4xUE8M0 must be bit-exact in BF16"
    assert torch.equal(w_bf16[6, :32].float(), w_f32[6, :32])
    assert torch.isnan(w_bf16[6, 32:]).all()
    # Non-contiguous slice check (stride > 1 on dim 0).
    w_nc = dequant_mxfp4_packed_bf16(packed[::2].view(torch.int8), exps[::2])
    assert torch.equal(w_nc[:3].float(), w_f32[::2][:3])

    # 2. Verify contiguous-SWA Sparse MLA forward + backward across chunk sizes, halo=0, W=1, and NaN safety.
    gen = torch.Generator().manual_seed(314)
    t_local, halo_len, h, d, w, k_comp, topk = 11, 5, 3, 16, 4, 10, 3
    q0 = torch.randn((t_local, h, d), generator=gen, dtype=torch.float32)
    kv_swa0 = torch.randn((t_local + halo_len, d), generator=gen, dtype=torch.float32)
    kv_idx0 = torch.randn((k_comp, d), generator=gen, dtype=torch.float32)
    sink = torch.randn((h,), generator=gen, dtype=torch.float32)
    topk_idx = torch.randint(0, k_comp, (t_local, topk), generator=gen, dtype=torch.int64)
    topk_idx[0] = -1  # all -1 row
    topk_idx[3, 1:] = -1  # partially masked row
    grad_out = torch.randn((t_local, h, d), generator=gen, dtype=torch.float32)

    outs = {}
    for q_chunk in (2, 4, 16):
        q = q0.clone().requires_grad_(True)
        ks = kv_swa0.clone().requires_grad_(True)
        ki = kv_idx0.clone().requires_grad_(True)
        out, lse = sparse_mla_forward_ref(
            q, ks, halo_len, sink, sliding_window=w, kv_indexed=ki, topk_indices=topk_idx, query_chunk=q_chunk
        )
        (out * grad_out).sum().backward()
        outs[q_chunk] = (out.detach(), lse.detach(), q.grad.detach(), ks.grad.detach(), ki.grad.detach())

    for q_chunk in (4, 16):
        for a, b in zip(outs[2], outs[q_chunk], strict=True):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)

    # Edge cases: halo_len=0, sliding_window=1, and kv_indexed[0]=NaN with masked -1 topk_indices.
    kv_nan = kv_idx0.clone()
    kv_nan[0] = float("nan")
    topk_no_zero = topk_idx.clamp(min=1)
    topk_no_zero[0] = -1
    topk_no_zero[2, 1:] = -1
    q_edge = q0.clone().requires_grad_(True)
    ks_edge = kv_swa0[:t_local].clone().requires_grad_(True)
    ki_edge = kv_nan.clone().requires_grad_(True)
    out_e, lse_e = sparse_mla_forward_ref(
        q_edge, ks_edge, 0, sink, sliding_window=1, kv_indexed=ki_edge, topk_indices=topk_no_zero, query_chunk=3
    )
    (out_e * grad_out).sum().backward()
    assert torch.isfinite(out_e).all() and torch.isfinite(lse_e).all()
    assert torch.isfinite(q_edge.grad).all() and torch.isfinite(ks_edge.grad).all()
    assert torch.isfinite(ki_edge.grad[1:]).all() and (ki_edge.grad[0] == 0).all()

    # 3. Verify single-sort MoE forward/backward safely zeroes out-of-range local_expert_ids (-1 and >= E).
    cfg = _tiny_cfg()
    w_tiny = _make_tiny_weights(cfg, seed=19)
    x_m = torch.randn((5, cfg.hidden_size), generator=gen, dtype=torch.bfloat16)
    dy_m = torch.randn((5, cfg.hidden_size), generator=gen, dtype=torch.bfloat16)
    rw_m = torch.ones((5,), dtype=torch.float32)
    e_ids = torch.tensor([-1, 0, 99, 1, -2], dtype=torch.int64)
    y_m = _run_local_mxfp4_experts(
        x_m, e_ids, rw_m, layer_id=0, expert_start=0, experts_per_rank=cfg.n_routed_experts,
        weights=w_tiny, swiglu_limit=cfg.swiglu_limit,
    )
    dx_m, dw_m = local_mxfp4_experts_backward(
        x_m, dy_m, e_ids, rw_m, layer_id=0, expert_start=0, experts_per_rank=cfg.n_routed_experts,
        weights=w_tiny, swiglu_limit=cfg.swiglu_limit,
    )
    for bad_row in (0, 2, 4):
        assert (y_m[bad_row] == 0).all() and (dx_m[bad_row] == 0).all() and float(dw_m[bad_row].item()) == 0.0
    assert torch.isfinite(y_m).all() and torch.isfinite(dx_m).all() and torch.isfinite(dw_m).all()
