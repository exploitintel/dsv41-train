"""Comprehensive M3 backward parity tests:
1. Analytical backward kernels vs pure PyTorch FP32 autograd (RMSNorm, MXFP8 linear+LoRA,
   clamped SwiGLU, Sinkhorn + lagged mHC, EngramGate, MoE sqrtsoftplus router,
   transposed MXFP4 MoE dX/dRouteW, CSA2 Sparse MLA dQ/dKV_swa/dKV_idx with sinks).
2. Segment checkpointing (`checkpoint_segment_layers=2` on 4-layer model with cross-segment
   KV source sharing!) vs uncheckpointed full-model backward across every LoRA tensor.
3. Real 2-rank distributed Gloo backward (`SP=2, EP=2, VP=2`) with segment checkpointing +
   `lora.sync_grads(2)` vs single-rank reference across all 26 LoRA tensors.
4. End-to-end Gate 2 and Gate 3 execution on synthetic checkpoint.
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
from dsv41_train.fabric import DistContext  # noqa: E402
from dsv41_train.gate2 import _grad_metrics, run_gate2  # noqa: E402
from dsv41_train.gate3 import run_gate3  # noqa: E402
from dsv41_train.model import DeepSeekV41Model, LoRAAdapter  # noqa: E402
from dsv41_train.ops.attention import sparse_mla_forward_ref  # noqa: E402
from dsv41_train.ops.engram import engram_gate_ref  # noqa: E402
from dsv41_train.ops.mhc import (  # noqa: E402
    mhc_collapse,
    mhc_compute_mixes,
    mhc_post,
    sinkhorn_normalize,
)
from dsv41_train.ops.moe import ep_routed_experts_forward, route_tokens_sqrtsoftplus  # noqa: E402
from dsv41_train.quant import (  # noqa: E402
    dequant_mxfp4_packed,
    dequant_mxfp8_block32,
    linear_quant_or_bf16,
    rmsnorm,
    swiglu_clamped,
)
from tests.test_forward_m2 import (  # noqa: E402
    _make_mxfp4,
    _make_mxfp8,
    _make_tiny_weights,
    _shard_weights_for_rank,
    _tiny_cfg,
)


def _cross_segment_cfg() -> DeepSeekV41Config:
    """4-layer config where KV source layer 1 (segment 0) is reused in layers 2 & 3 (segment 1)."""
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
        candidate_source_layer_id=1,
        candidate_topk_blocks=4,
        candidate_block_size=2,
        hc_mult=4,
        hc_sinkhorn_iters=10,
        hc_eps=1e-6,
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1, 2),
        compress_ratios=(0, 2, 2, 2),
        engram_layer_ids=(1,),
        engram_num_embeddings=(37,),
        engram_n_heads=2,
        engram_head_dim=32,
        weight_block_size=(32, 32),
    )


def _init_nonzero_lora(
    cfg: DeepSeekV41Config,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    vp_rank: int = 0,
    vp_world_size: int = 1,
    seed: int = 55,
) -> LoRAAdapter:
    adapter = LoRAAdapter(
        cfg,
        rank=rank,
        alpha=alpha,
        vp_rank=vp_rank,
        vp_world_size=vp_world_size,
        seed=seed,
    )
    gb = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for ckpt_key, pair in adapter.pairs.items():
            if ckpt_key == "head.weight":
                full_b = (torch.randn((cfg.vocab_size, rank), generator=gb) * 0.05).to(torch.bfloat16)
                v_shard = cfg.vocab_size // vp_world_size
                pair.lora_b.copy_(full_b[vp_rank * v_shard : (vp_rank + 1) * v_shard])
            else:
                pair.lora_b.copy_((torch.randn(pair.lora_b.shape, generator=gb) * 0.05).to(torch.bfloat16))
    return adapter


def test_quant_rmsnorm_swiglu_and_linear_lora_backward_match_autograd() -> None:
    torch.manual_seed(1)
    # 1. RMSNorm backward
    x = torch.randn((7, 64), dtype=torch.float32, requires_grad=True)
    w = torch.randn((64,), dtype=torch.float32)
    g = torch.randn((7, 64), dtype=torch.float32)
    y = rmsnorm(x, w, 1e-6)
    y.backward(g)

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = x_ref * torch.rsqrt(x_ref.square().mean(-1, keepdim=True) + 1e-6) * w
    y_ref.backward(g)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-4)

    # 2. Clamped SwiGLU backward (explicitly hitting clamp boundaries > 10 and < -10)
    gate = torch.tensor([[12.0, -3.0, 2.5, 10.5], [1.0, -15.0, 4.0, 0.5]], requires_grad=True)
    up = torch.tensor([[11.0, -12.0, 3.0, -2.0], [9.5, 2.0, -10.5, 1.5]], requires_grad=True)
    rw = torch.tensor([0.8, 0.7], requires_grad=True)
    g_out = torch.randn_like(gate)
    y_sw = swiglu_clamped(gate, up, clamp_value=10.0, row_weights=rw)
    y_sw.backward(g_out)

    gate_r = gate.detach().clone().requires_grad_(True)
    up_r = up.detach().clone().requires_grad_(True)
    rw_r = rw.detach().clone().requires_grad_(True)
    y_sw_r = F.silu(torch.clamp(gate_r, max=10.0)) * torch.clamp(up_r, min=-10.0, max=10.0) * rw_r.unsqueeze(-1)
    y_sw_r.backward(g_out)
    assert torch.allclose(gate.grad, gate_r.grad, atol=1e-5)
    assert torch.allclose(up.grad, up_r.grad, atol=1e-5)
    assert torch.allclose(rw.grad, rw_r.grad, atol=1e-5)

    # 3. MXFP8 linear + LoRA backward
    gen = torch.Generator().manual_seed(9)
    w_fp8, w_sc = _make_mxfp8(64, 96, gen)
    w_f32 = dequant_mxfp8_block32(w_fp8, w_sc)
    lx = torch.randn((5, 96), dtype=torch.float32, requires_grad=True)
    la = torch.randn((4, 96), dtype=torch.float32, requires_grad=True)
    lb = torch.randn((64, 4), dtype=torch.float32, requires_grad=True)
    lg = torch.randn((5, 64), dtype=torch.bfloat16)

    ly = linear_quant_or_bf16(lx, w_fp8, w_sc, lora_a=la, lora_b=lb, lora_scaling=2.0)
    ly.backward(lg)

    lx_r = lx.detach().clone().requires_grad_(True)
    la_r = la.detach().clone().requires_grad_(True)
    lb_r = lb.detach().clone().requires_grad_(True)
    ly_r = F.linear(lx_r, w_f32) + F.linear(F.linear(lx_r, la_r), lb_r) * 2.0
    ly_r.backward(lg.float())
    assert torch.allclose(lx.grad, lx_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(la.grad, la_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(lb.grad, lb_r.grad, atol=1e-4, rtol=1e-3)


def test_mhc_sinkhorn_and_engram_backward_match_autograd() -> None:
    torch.manual_seed(3)
    # 1. Sinkhorn + mhc_compute_mixes + mhc_collapse + mhc_post
    res = torch.randn((6, 4, 32), dtype=torch.float32, requires_grad=True)
    pre = torch.softmax(torch.randn((6, 4), dtype=torch.float32), dim=-1).requires_grad_(True)
    sub = torch.randn((6, 32), dtype=torch.float32, requires_grad=True)
    hc_fn = torch.randn((24, 128), dtype=torch.float32) * 0.05
    hc_scale = torch.tensor([0.1, 0.15, 0.12], dtype=torch.float32)
    hc_base = torch.randn((24,), dtype=torch.float32) * 0.05

    next_pre, post, comb = mhc_compute_mixes(res, hc_fn, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=10)
    col = mhc_collapse(res, pre)
    res2 = mhc_post(sub, res, post, comb)
    loss = (res2 * torch.randn_like(res2)).sum()
    g_res2 = torch.randn_like(res2)
    g_next_pre = torch.randn_like(next_pre)
    g_col = torch.randn_like(col)
    torch.autograd.backward([res2, next_pre, col], [g_res2, g_next_pre, g_col])

    # Pure PyTorch autograd reference
    res_r = res.detach().clone().requires_grad_(True)
    pre_r = pre.detach().clone().requires_grad_(True)
    sub_r = sub.detach().clone().requires_grad_(True)
    flat = res_r.reshape(6, 128)
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
    mixes = (flat * rstd) @ hc_fn.t()
    svec = torch.cat([hc_scale[0].expand(4), hc_scale[1].expand(4), hc_scale[2].expand(16)])
    sc = mixes * svec + hc_base
    np_r = torch.sigmoid(sc[:, :4]) + 1e-6
    po_r = torch.sigmoid(sc[:, 4:8]) * 2.0
    m = torch.softmax(sc[:, 8:].view(6, 4, 4), dim=-1) + 1e-6
    m = m / (m.sum(dim=-2, keepdim=True) + 1e-6)
    for _ in range(9):
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-6)
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-6)
    col_r = (res_r * pre_r.unsqueeze(-1)).sum(dim=-2)
    res2_r = torch.einsum("tmn,tmh->tnh", m, res_r) + sub_r.unsqueeze(-2) * po_r.unsqueeze(-1)
    torch.autograd.backward([res2_r, np_r, col_r], [g_res2, g_next_pre, g_col])

    assert torch.allclose(res.grad, res_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(pre.grad, pre_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(sub.grad, sub_r.grad, atol=1e-4, rtol=1e-3)

    # 2. EngramGate backward (with masked image token!)
    eh = torch.randn((5, 4, 32), dtype=torch.float32, requires_grad=True)
    kv = torch.randn((5, 5 * 32), dtype=torch.float32)
    qw = torch.randn((4, 32), dtype=torch.float32)
    kw = torch.randn((4, 32), dtype=torch.float32)
    mask = torch.tensor([True, False, True, True, False])
    eg = torch.randn_like(eh)
    eo = engram_gate_ref(eh, kv, qw, kw, eps=1e-6, clamp_value=1e-6, token_mask=mask)
    eo.backward(eg)

    eh_r = eh.detach().clone().requires_grad_(True)
    kv_v = kv.view(5, 5, 32)
    qn = eh_r * torch.rsqrt(eh_r.square().mean(-1, keepdim=True) + 1e-6) * qw.unsqueeze(0)
    kn = kv_v[:, :4] * torch.rsqrt(kv_v[:, :4].square().mean(-1, keepdim=True) + 1e-6) * kw.unsqueeze(0)
    dot = (qn * kn).sum(-1, keepdim=True) / math.sqrt(32.0)
    gate_r = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp(min=1e-6)))
    eo_r = torch.where(mask.view(5, 1, 1), eh_r + gate_r * kv_v[:, 4:5], eh_r)
    eo_r.backward(eg)
    assert torch.allclose(eh.grad, eh_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.equal(eh.grad[1], eg[1])  # masked token passes gradient unchanged


def test_sparse_mla_and_moe_mxfp4_backward_match_autograd() -> None:
    torch.manual_seed(5)
    # 1. CSA2 Sparse MLA backward (SWA + indexed + attention sinks!)
    t, h, d, w, k_idx = 8, 4, 32, 3, 2
    q = torch.randn((t, h, d), dtype=torch.float32, requires_grad=True)
    kv_swa = torch.randn((t + 2, d), dtype=torch.float32, requires_grad=True)  # halo_len=2
    kv_idx = torch.randn((5, d), dtype=torch.float32, requires_grad=True)
    sink = torch.tensor([0.3, -0.4, 0.1, 0.7], dtype=torch.float32)
    topk = torch.tensor(
        [[-1, -1], [0, -1], [0, 1], [1, 2], [0, 3], [2, 4], [1, 4], [3, 4]], dtype=torch.int64
    )
    go = torch.randn((t, h, d), dtype=torch.float32)

    out, _lse = sparse_mla_forward_ref(
        q, kv_swa, halo_len=2, attn_sink=sink, sliding_window=w, kv_indexed=kv_idx, topk_indices=topk, query_chunk=3
    )
    out.backward(go)

    # Pure PyTorch autograd reference
    q_r = q.detach().clone().requires_grad_(True)
    swa_r = kv_swa.detach().clone().requires_grad_(True)
    idx_r = kv_idx.detach().clone().requires_grad_(True)
    sm_scale = 1.0 / math.sqrt(float(d))
    outs = []
    for i in range(t):
        q_pos = i + 2
        swa_rows = swa_r[max(0, q_pos - w + 1) : q_pos + 1]
        valid_i = topk[i][topk[i] >= 0]
        if valid_i.numel() > 0:
            all_kv = torch.cat((swa_rows, idx_r[valid_i]), dim=0)
        else:
            all_kv = swa_rows
        s = (q_r[i] @ all_kv.t()) * sm_scale
        m = torch.maximum(s.amax(-1, keepdim=True), sink.unsqueeze(-1))
        e = torch.exp(s - m)
        denom = e.sum(-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m)
        outs.append((e / denom) @ all_kv)
    torch.stack(outs, dim=0).backward(go)

    assert torch.allclose(q.grad, q_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(kv_swa.grad, swa_r.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(kv_idx.grad, idx_r.grad, atol=1e-4, rtol=1e-3)

    # 2. Router sqrtsoftplus + MXFP4 routed experts backward
    cfg = _tiny_cfg()
    weights = _make_tiny_weights(cfg, seed=17)
    mx = torch.randn((7, cfg.hidden_size), dtype=torch.float32, requires_grad=True)
    mg = torch.randn((7, cfg.hidden_size), dtype=torch.float32)
    gw = weights["layers.0.ffn.gate.weight"]
    gb = weights["layers.0.ffn.gate.bias"]

    tidx, tw = route_tokens_sqrtsoftplus(
        mx, gw, gb, num_experts_per_tok=cfg.num_experts_per_tok, routed_scaling_factor=cfg.routed_scaling_factor
    )
    my = ep_routed_experts_forward(mx, tidx, tw, layer_id=0, weights=weights, cfg=cfg, rank=0, world_size=1, chunk_tokens=3)
    my.backward(mg)

    # Pure PyTorch autograd reference using dequantized MXFP4 weights
    mx_r = mx.detach().clone().requires_grad_(True)
    logits = F.linear(mx_r, gw.float())
    u = torch.sqrt(F.softplus(logits))
    u_topk = u.gather(1, tidx)
    tw_r = (u_topk / (u_topk.sum(-1, keepdim=True) + 1e-20)) * cfg.routed_scaling_factor
    acc = torch.zeros_like(mx_r)
    for tok in range(7):
        for slot in range(cfg.num_experts_per_tok):
            e = int(tidx[tok, slot].item())
            w1 = dequant_mxfp4_packed(weights[f"layers.0.ffn.experts.{e}.w1.weight"], weights[f"layers.0.ffn.experts.{e}.w1.scale"])
            w3 = dequant_mxfp4_packed(weights[f"layers.0.ffn.experts.{e}.w3.weight"], weights[f"layers.0.ffn.experts.{e}.w3.scale"])
            w2 = dequant_mxfp4_packed(weights[f"layers.0.ffn.experts.{e}.w2.weight"], weights[f"layers.0.ffn.experts.{e}.w2.scale"])
            g_e = torch.clamp(F.linear(mx_r[tok : tok + 1], w1), max=cfg.swiglu_limit)
            u_e = torch.clamp(F.linear(mx_r[tok : tok + 1], w3), min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
            a_e = F.silu(g_e) * u_e * tw_r[tok, slot]
            acc[tok : tok + 1] = acc[tok : tok + 1] + F.linear(a_e, w2)
    acc.backward(mg)
    assert torch.allclose(mx.grad, mx_r.grad, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("cfg_fn", [_tiny_cfg, _cross_segment_cfg])
def test_segment_checkpointing_matches_uncheckpointed_backward(cfg_fn) -> None:
    """2-layer segment checkpointing must match uncheckpointed backward across ALL 26 LoRA tensors,
    including cross-segment KV source sharing (layer 1 in seg 0 -> layers 2 & 3 in seg 1).
    """
    cfg = cfg_fn()
    weights = _make_tiny_weights(cfg, seed=29)
    gen = torch.Generator().manual_seed(77)
    ids = torch.randint(0, cfg.vocab_size, (13,), generator=gen, dtype=torch.int64)
    lw = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])

    # Uncheckpointed reference
    lora_ref = _init_nonzero_lora(cfg, seed=55)
    m_ref = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=lora_ref, ce_chunk_tokens=4)
    nll_ref, _, _ = m_ref.forward_loss(ids, lw)
    nll_ref.backward()

    # 2-layer segment checkpointed
    lora_ckpt = _init_nonzero_lora(cfg, seed=55)
    m_ckpt = DeepSeekV41Model(cfg, weights, rank=0, world_size=1, lora=lora_ckpt, ce_chunk_tokens=4)
    nll_ckpt, _, _ = m_ckpt.forward_backward_loss(ids, lw, checkpoint_segment_layers=2)

    assert abs(float(nll_ckpt.item()) - float(nll_ref.detach().item())) < 1e-5
    for k in lora_ref.target_map:
        for suf, g_ckpt, g_ref in (
            ("A", lora_ckpt.pairs[k].lora_a.grad, lora_ref.pairs[k].lora_a.grad),
            ("B", lora_ckpt.pairs[k].lora_b.grad, lora_ref.pairs[k].lora_b.grad),
        ):
            assert g_ckpt is not None and g_ref is not None
            cos, max_d = _grad_metrics(g_ckpt, g_ref)
            assert cos > 0.9999 and max_d < 3e-3, f"{k}.{suf}: cos={cos}, max_d={max_d}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_bwd_worker(rank: int, world_size: int, port: int, seed: int, seq_len: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cfg = _cross_segment_cfg()
        full_w = _make_tiny_weights(cfg, seed=seed)
        shard_w = _shard_weights_for_rank(full_w, cfg, rank, world_size)
        gen = torch.Generator().manual_seed(123)
        ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64)
        # Exercise prompt-only prefix + mixed loss weights across rank boundary.
        lw = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])

        lora = _init_nonzero_lora(cfg, rank=4, alpha=8.0, vp_rank=rank, vp_world_size=world_size, seed=55)
        model = DeepSeekV41Model(cfg, shard_w, rank=rank, world_size=world_size, lora=lora, ce_chunk_tokens=4)
        nll, _, _ = model.forward_backward_loss(ids, lw, checkpoint_segment_layers=2)
        lora.sync_grads(world_size)

        # Also test VP-aware global grad clipping + AdamW step consistency across ranks.
        master = [p.detach().float().clone().requires_grad_(True) for p in lora.parameters()]
        global_norm, missing, non_finite = lora.copy_and_clip_grads_to_master(
            master, world_size=world_size, max_grad_norm=0.05
        )
        assert missing == 0 and non_finite == 0

        payload = {"nll": float(nll.item()), "global_norm": global_norm, "clipped_a0": master[0].grad.detach().cpu(), "grads": {}}
        for k, pair in lora.pairs.items():
            payload["grads"][f"{k}.A"] = pair.lora_a.grad.detach().float().cpu()
            payload["grads"][f"{k}.B"] = pair.lora_b.grad.detach().float().cpu()
        torch.save(payload, Path(out_dir) / f"rank_{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_2rank_distributed_checkpointed_backward_matches_single_rank(tmp_path: Path) -> None:
    """Real 2-rank Gloo SP=2/EP=2/VP=2 backward with 2-layer segment checkpointing + cross-segment
    KV sharing + SWA halo backward + EP MoE backward + `sync_grads` matches single-rank on all 26 LoRA tensors!
    """
    cfg = _cross_segment_cfg()
    seed = 41
    seq_len = 13
    full_w = _make_tiny_weights(cfg, seed=seed)
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64)
    lw = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])

    lora_single = _init_nonzero_lora(cfg, rank=4, alpha=8.0, vp_rank=0, vp_world_size=1, seed=55)
    single = DeepSeekV41Model(cfg, full_w, rank=0, world_size=1, lora=lora_single, ce_chunk_tokens=4)
    want_nll, _, _ = single.forward_loss(ids, lw)
    want_nll.backward()

    port = _free_port()
    mp.spawn(_gloo_bwd_worker, args=(2, port, seed, seq_len, str(tmp_path)), nprocs=2, join=True)

    by_rank = {
        r: torch.load(tmp_path / f"rank_{r}.pt", weights_only=True)
        for r in (0, 1)
    }

    for rank in (0, 1):
        assert abs(by_rank[rank]["nll"] - float(want_nll.detach().item())) < 1e-4
    # Global VP-aware grad norm and clipped replicated grad must be identical across ranks!
    assert by_rank[0]["global_norm"] == pytest.approx(by_rank[1]["global_norm"], rel=1e-6)
    assert torch.allclose(by_rank[0]["clipped_a0"], by_rank[1]["clipped_a0"], atol=1e-6)

    # Check every attention LoRA (replicated, synced) and head.weight LoRA (A synced, B VP-sharded).
    for ckpt_key in lora_single.target_map:
        want_a = lora_single.pairs[ckpt_key].lora_a.grad.detach().float()
        want_b = lora_single.pairs[ckpt_key].lora_b.grad.detach().float()

        got_a0 = by_rank[0]["grads"][f"{ckpt_key}.A"]
        got_a1 = by_rank[1]["grads"][f"{ckpt_key}.A"]
        cos_a, md_a = _grad_metrics(got_a0, want_a)
        assert cos_a > 0.999 and md_a < 3e-3, f"{ckpt_key}.A: cos={cos_a}, md={md_a}"
        assert torch.allclose(got_a0, got_a1, atol=1e-5), f"{ckpt_key}.A diverged across ranks"

        if ckpt_key == "head.weight":
            got_b = torch.cat(
                (by_rank[0]["grads"]["head.weight.B"], by_rank[1]["grads"]["head.weight.B"]),
                dim=0,
            )
            cos_b, md_b = _grad_metrics(got_b, want_b)
            assert cos_b > 0.999 and md_b < 3e-3, f"head.weight.B: cos={cos_b}, md={md_b}"
        else:
            got_b0 = by_rank[0]["grads"][f"{ckpt_key}.B"]
            got_b1 = by_rank[1]["grads"][f"{ckpt_key}.B"]
            cos_b, md_b = _grad_metrics(got_b0, want_b)
            assert cos_b > 0.999 and md_b < 3e-3, f"{ckpt_key}.B: cos={cos_b}, md={md_b}"
            assert torch.allclose(got_b0, got_b1, atol=1e-5), f"{ckpt_key}.B diverged across ranks"


def _write_synthetic_checkpoint(tmp_path: Path, cfg: DeepSeekV41Config, seed: int = 31) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    full_w = _make_tiny_weights(cfg, seed=seed)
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


def test_gate2_and_gate3_end_to_end_on_synthetic_checkpoint(tmp_path: Path) -> None:
    cfg = _cross_segment_cfg()
    _write_synthetic_checkpoint(tmp_path, cfg, seed=37)
    ctx = DistContext(rank=0, local_rank=0, world_size=1, backend="gloo", device="cpu")

    g2 = run_gate2(
        ctx,
        model_dir=tmp_path,
        seq_len=14,
        checkpoint_segment_layers=2,
        backend="torch_ref",
        lora_rank=4,
        lora_alpha=8.0,
        min_cosine=0.999,
    )
    assert g2["verdict"] == "pass", g2
    assert g2["checked_lora_tensors"] == 26
    assert g2["min_cosine"] > 0.999

    g3 = run_gate3(
        ctx,
        model_dir=tmp_path,
        seq_len=16,
        checkpoint_segment_layers=2,
        backend="torch_ref",
        lora_rank=4,
        lora_alpha=8.0,
        max_mem_gib=110.0,
    )
    assert g3["verdict"] == "pass", g3
    assert g3["loss_tokens"] > 0
    assert g3["grad_norm"] > 0.0
    assert g3["stepped"] is True
