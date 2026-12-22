"""Full 40-layer DeepSeek-V4.1-Flash forward model, LoRA adapter container, and differentiable VP chunked CE."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import DeepSeekV41Config
from .ops.attention import (
    AttentionSharedState,
    active_source_layer,
    attention_layer_forward,
    compute_compressed_kv_for_source,
)
from .ops.engram import (
    IMAGE_TOKEN_ID,
    compute_engram_hashes_1017,
    compute_engram_hashes_synthetic,
    engram_forward,
)
from .ops.mhc import initial_mhc_state, mhc_collapse, mhc_post, mhc_pre_lagged
from .ops.moe import moe_layer_forward
from .ops.rope import compute_inv_freq
from .quant import rmsnorm
from .sharding import lora_target_map


@dataclass
class LoRAPair:
    lora_a: Any  # [rank, in_features]
    lora_b: Any  # [out_features, rank]


class LoRAAdapter:
    """Exact 121-target attention + unembed LoRA adapter matching merge_ds1017_v3.py."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        *,
        rank: int = 32,
        alpha: float = 64.0,
        train_attn: bool = True,
        train_unembed: bool = True,
        vp_rank: int = 0,
        vp_world_size: int = 1,
        device: Any = "cpu",
        seed: int = 0,
    ):
        import torch

        if vp_world_size < 1:
            raise ValueError(f"vp_world_size must be >= 1, got {vp_world_size}")
        if not (0 <= vp_rank < vp_world_size):
            raise ValueError(f"vp_rank={vp_rank} out of range for vp_world_size={vp_world_size}")
        if train_unembed and cfg.vocab_size % vp_world_size != 0:
            raise ValueError(
                f"vocab_size={cfg.vocab_size} must be divisible by vp_world_size={vp_world_size}"
            )

        self.cfg = cfg
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.vp_rank = vp_rank
        self.vp_world_size = vp_world_size
        self.target_map = lora_target_map(cfg, train_attn=train_attn, train_unembed=train_unembed)
        self.pairs: dict[str, LoRAPair] = {}
        self._last_sync_missing: int = 0

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)

        wo_b_in = cfg.o_groups * cfg.o_lora_rank
        for ckpt_key in self.target_map:
            if ckpt_key.endswith(".wq_a.weight"):
                out_dim, in_dim = cfg.q_lora_rank, cfg.hidden_size
            elif ckpt_key.endswith(".wkv.weight"):
                out_dim, in_dim = cfg.head_dim, cfg.hidden_size
            elif ckpt_key.endswith(".wo_b.weight"):
                out_dim, in_dim = cfg.hidden_size, wo_b_in
            elif ckpt_key == "head.weight":
                out_dim = cfg.vocab_size // vp_world_size
                in_dim = cfg.hidden_size
            else:
                raise ValueError(f"unexpected LoRA target key: {ckpt_key}")

            # Kaiming uniform init for A, exact zeros for B (guarantees step-0 == base model).
            a_cpu = torch.empty((rank, in_dim), dtype=torch.float32)
            bound = 1.0 / math.sqrt(in_dim)
            a_cpu.uniform_(-bound, bound, generator=gen)
            b_cpu = torch.zeros((out_dim, rank), dtype=torch.float32)

            # Keep LoRA params in FP32 (only 147 MB total for 36.74M params): preserves full
            # 24-bit mantissa across grad_accum microbatches and avoids BF16 ULP truncation at lr=1e-4.
            self.pairs[ckpt_key] = LoRAPair(
                lora_a=a_cpu.to(device=device, dtype=torch.float32).requires_grad_(True),
                lora_b=b_cpu.to(device=device, dtype=torch.float32).requires_grad_(True),
            )

    def as_layer_dict(self) -> dict[str, tuple[Any, Any, float]]:
        return {
            k: (p.lora_a, p.lora_b, self.scaling)
            for k, p in self.pairs.items()
        }

    def parameters(self) -> list[Any]:
        """Return deterministic list of all trainable LoRA tensors `(lora_a, lora_b)` in target order."""
        params: list[Any] = []
        for k in self.target_map:
            pair = self.pairs[k]
            params.append(pair.lora_a)
            params.append(pair.lora_b)
        return params

    def zero_grad(self) -> None:
        self._last_sync_missing = 0
        for pair in self.pairs.values():
            pair.lora_a.grad = None
            pair.lora_b.grad = None

    def sync_grads(self, world_size: int) -> None:
        """All-reduce replicated attention LoRA grads across SP ranks in one coalesced buffer.

        `head.weight` is excluded because `_SPVocabParallelCEFn.backward` already reduces
        `head.weight.lora_a.grad` across VP ranks and keeps `head.weight.lora_b.grad` VP-sharded.
        Tracks missing grads BEFORE zero-filling so `copy_and_clip_grads_to_master` never masks bugs.
        """
        import torch
        import torch.distributed as dist

        self._last_sync_missing = 0
        if world_size <= 1 or not dist.is_initialized():
            return

        attn_params: list[Any] = []
        for ckpt_key in self.target_map:
            if ckpt_key == "head.weight":
                continue
            pair = self.pairs[ckpt_key]
            attn_params.append(pair.lora_a)
            attn_params.append(pair.lora_b)
        if not attn_params:
            return

        total_elems = sum(p.numel() for p in attn_params)
        device = attn_params[0].device
        flat = torch.empty((total_elems,), dtype=torch.float32, device=device)
        offset = 0
        local_missing = 0
        for p in attn_params:
            n = p.numel()
            if p.grad is not None:
                flat[offset : offset + n].copy_(p.grad.detach().reshape(-1).float())
            else:
                local_missing += 1
                flat[offset : offset + n].zero_()
            offset += n

        self._last_sync_missing = local_missing
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)

        offset = 0
        for p in attn_params:
            n = p.numel()
            synced = flat[offset : offset + n].view_as(p).to(p.dtype)
            if p.grad is None:
                p.grad = synced.clone()
            else:
                p.grad.copy_(synced)
            offset += n

    def copy_and_clip_grads_to_master(
        self,
        master_params: list[Any],
        *,
        world_size: int,
        max_grad_norm: float = 1.0,
    ) -> tuple[float, int, int]:
        """Copy synced LoRA grads to FP32 `master_params` and apply exact global VP-aware grad clipping.

        Computes `global_norm = sqrt(||g_replicated||^2 + sum_r ||g_{head_B, r}||^2)` across all
        VP ranks so replicated LoRA tensors receive identical clip scaling on every rank.
        Returns `(global_norm, global_missing_grads, global_non_finite_grads)`.
        """
        import torch
        import torch.distributed as dist

        lora_params = self.parameters()
        if len(master_params) != len(lora_params):
            raise ValueError(
                f"master_params len {len(master_params)} != lora parameters len {len(lora_params)}"
            )

        replicated_sq = 0.0
        sharded_sq = 0.0
        missing = self._last_sync_missing
        non_finite = 0
        device = lora_params[0].device if lora_params else "cpu"

        idx = 0
        for ckpt_key in self.target_map:
            for is_b in (False, True):
                lp = lora_params[idx]
                mp = master_params[idx]
                idx += 1
                if lp.grad is None:
                    missing += 1
                    mp.grad = None
                    continue
                gf = lp.grad.detach().float().clone()
                if not bool(torch.isfinite(gf).all().item()):
                    non_finite += 1
                    mp.grad = None
                    continue
                mp.grad = gf
                # Accumulate squared norm in FP64 so large finite FP32 grads (>1.84e19) never overflow.
                sq = float(gf.double().square().sum().item())
                if not math.isfinite(sq):
                    non_finite += 1
                    mp.grad = None
                    continue
                if ckpt_key == "head.weight" and is_b and self.vp_world_size > 1:
                    sharded_sq += sq
                else:
                    replicated_sq += sq

        if world_size > 1 and dist.is_initialized():
            stats = torch.tensor(
                [sharded_sq, float(missing), float(non_finite)],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            sharded_sq = float(stats[0].item())
            missing = int(round(float(stats[1].item())))
            non_finite = int(round(float(stats[2].item())))

        global_norm = math.sqrt(replicated_sq + sharded_sq) if math.isfinite(replicated_sq + sharded_sq) else float("inf")
        if world_size > 1 and dist.is_initialized():
            # Broadcast rank 0's global_norm so all ranks apply bit-identical clip_coef.
            gn_t = torch.tensor([global_norm], dtype=torch.float64, device=device)
            dist.broadcast(gn_t, src=0)
            global_norm = float(gn_t.item())
        if not math.isfinite(global_norm):
            non_finite += 1
        if missing == 0 and non_finite == 0 and max_grad_norm > 0.0:
            clip_coef = min(1.0, max_grad_norm / (global_norm + 1e-6))
            if clip_coef < 1.0:
                for mp in master_params:
                    if mp.grad is not None:
                        mp.grad.mul_(clip_coef)

        return global_norm, missing, non_finite

    def export_peft_state_dict(self) -> dict[str, Any]:
        """Export flat PEFT keys `<peft_mod>.lora_A.weight` and `.lora_B.weight` (no `.default.`).

        Collective call when `vp_world_size > 1` and `head.weight` is enabled: all VP ranks must
        call together so `head.weight` `lora_B` shards are gathered in rank order.
        """
        import torch
        import torch.distributed as dist

        out: dict[str, Any] = {}
        for ckpt_key, peft_mod in self.target_map.items():
            pair = self.pairs[ckpt_key]
            a_f32 = pair.lora_a.detach().to(dtype=torch.float32, device="cpu")
            b_local = pair.lora_b.detach().to(dtype=torch.float32)
            if ckpt_key == "head.weight" and self.vp_world_size > 1:
                if not dist.is_initialized():
                    raise RuntimeError(
                        "export_peft_state_dict with vp_world_size > 1 requires an initialized process group "
                        "to gather sharded head.weight lora_B"
                    )
                gathered = [torch.empty_like(b_local) for _ in range(self.vp_world_size)]
                dist.all_gather(gathered, b_local.contiguous())
                b_f32 = torch.cat(gathered, dim=0).to(device="cpu")
            else:
                b_f32 = b_local.to(device="cpu")
            out[f"{peft_mod}.lora_A.weight"] = a_f32
            out[f"{peft_mod}.lora_B.weight"] = b_f32
        return out


@lru_cache(maxsize=1)
def _get_sp_vp_ce_fn():
    """Cached differentiable SP+VP chunked CE autograd Function (O(chunk) memory, zero subclass leak).

    Saves ONLY `hidden_local` (`[T_local, H]`, already owned by this rank) - NEVER retains
    gathered `[T_full, H]` or `[M, V_local]` logits across chunks. Streams 4K-token chunks
    in both forward and backward, ensuring every rank's `hidden_local` stays attached to the
    autograd graph even when a rank owns 0 active loss tokens (prompt-only ranks in SFT).
    """
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    class _SPVocabParallelCEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            hidden_local,
            lora_a,
            lora_b,
            tgt_all,
            w_all,
            head_weight_shard,
            lora_scaling: float,
            full_pred_len: int,
            rank: int,
            world_size: int,
            vocab_size: int,
            chunk_tokens: int,
            total_w: float,
            replicated_hidden: bool = False,
        ):
            device = hidden_local.device
            t_local, h_dim = hidden_local.shape
            distributed = world_size > 1 and dist.is_initialized()
            sp_distributed = distributed and not replicated_hidden
            shard_rows = vocab_size // world_size
            v_start = rank * shard_rows
            v_end = v_start + shard_rows
            has_lora = lora_a is not None and lora_b is not None and lora_scaling != 0.0

            w_f32 = head_weight_shard.detach().float()
            la_f32 = lora_a.detach().float() if has_lora else None
            lb_f32 = lora_b.detach().float() if has_lora else None

            total_nll = torch.zeros((), dtype=torch.float32, device=device)
            if total_w > 0.0:
                num_src = world_size if sp_distributed else 1
                for src in range(num_src):
                    sp_start = src * t_local if sp_distributed else 0
                    sp_end = min(full_pred_len, sp_start + t_local)
                    n_valid = max(0, sp_end - sp_start)
                    if n_valid == 0:
                        continue
                    for c_start in range(0, n_valid, chunk_tokens):
                        c_end = min(n_valid, c_start + chunk_tokens)
                        g_start = sp_start + c_start
                        g_end = sp_start + c_end
                        w_c = w_all[g_start:g_end]
                        active = w_c > 0
                        if not active.any():
                            continue
                        pos = active.nonzero(as_tuple=False).squeeze(-1)
                        m = int(pos.numel())
                        tgt_c = tgt_all[g_start:g_end][pos]
                        wt_c = w_c[pos]

                        if sp_distributed:
                            if rank == src:
                                h_c = hidden_local.detach()[c_start:c_end][pos].contiguous()
                            else:
                                h_c = torch.empty((m, h_dim), dtype=hidden_local.dtype, device=device)
                            dist.broadcast(h_c, src=src)
                        else:
                            h_c = hidden_local.detach()[c_start:c_end][pos]

                        h_f32 = h_c.float()
                        logits = F.linear(h_f32, w_f32)
                        if has_lora:
                            assert la_f32 is not None and lb_f32 is not None
                            logits = logits + F.linear(F.linear(h_f32, la_f32), lb_f32) * lora_scaling

                        global_max = logits.amax(dim=-1)
                        if distributed:
                            dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
                        exp_l = torch.exp(logits - global_max.unsqueeze(-1))
                        global_sum_exp = exp_l.sum(dim=-1)
                        if distributed:
                            dist.all_reduce(global_sum_exp, op=dist.ReduceOp.SUM)

                        in_shard = (tgt_c >= v_start) & (tgt_c < v_end)
                        local_tgt = (tgt_c - v_start).clamp(min=0, max=shard_rows - 1)
                        gathered = logits.gather(1, local_tgt.unsqueeze(1)).squeeze(1)
                        target_logit = torch.where(in_shard, gathered, torch.zeros_like(gathered))
                        if distributed:
                            dist.all_reduce(target_logit, op=dist.ReduceOp.SUM)

                        lse = global_max + torch.log(global_sum_exp)
                        total_nll = total_nll + ((lse - target_logit) * wt_c).sum()

            mean_nll = total_nll / total_w if total_w > 0.0 else total_nll
            # Save ONLY compact per-rank inputs (hidden_local is already owned by this rank).
            ctx.save_for_backward(hidden_local, tgt_all, w_all, head_weight_shard, lora_a, lora_b)
            ctx.lora_scaling = lora_scaling
            ctx.full_pred_len = full_pred_len
            ctx.rank = rank
            ctx.world_size = world_size
            ctx.vocab_size = vocab_size
            ctx.chunk_tokens = chunk_tokens
            ctx.total_w = total_w
            ctx.replicated_hidden = replicated_hidden
            return mean_nll

        @staticmethod
        def backward(ctx, grad_out):
            hidden_local, tgt_all, w_all, head_weight_shard, lora_a, lora_b = ctx.saved_tensors
            device = hidden_local.device
            t_local, h_dim = hidden_local.shape
            distributed = ctx.world_size > 1 and dist.is_initialized()
            sp_distributed = distributed and not ctx.replicated_hidden
            shard_rows = ctx.vocab_size // ctx.world_size
            v_start = ctx.rank * shard_rows
            v_end = v_start + shard_rows
            has_lora = lora_a is not None and lora_b is not None and ctx.lora_scaling != 0.0

            need_h = ctx.needs_input_grad[0]
            need_la = has_lora and ctx.needs_input_grad[1]
            need_lb = has_lora and ctx.needs_input_grad[2]

            dh_local_acc = torch.zeros_like(hidden_local, dtype=torch.float32) if need_h else None
            da_acc = torch.zeros_like(lora_a, dtype=torch.float32) if need_la else None
            db_acc = torch.zeros_like(lora_b, dtype=torch.float32) if need_lb else None

            if ctx.total_w > 0.0 and (need_h or need_la or need_lb):
                w_f32 = head_weight_shard.detach().float()
                la_f32 = lora_a.detach().float() if has_lora else None
                lb_f32 = lora_b.detach().float() if has_lora else None
                g_scale = grad_out.float() / ctx.total_w

                num_src = ctx.world_size if sp_distributed else 1
                for src in range(num_src):
                    sp_start = src * t_local if sp_distributed else 0
                    sp_end = min(ctx.full_pred_len, sp_start + t_local)
                    n_valid = max(0, sp_end - sp_start)
                    if n_valid == 0:
                        continue
                    for c_start in range(0, n_valid, ctx.chunk_tokens):
                        c_end = min(n_valid, c_start + ctx.chunk_tokens)
                        g_start = sp_start + c_start
                        g_end = sp_start + c_end
                        w_c = w_all[g_start:g_end]
                        active = w_c > 0
                        if not active.any():
                            continue
                        pos = active.nonzero(as_tuple=False).squeeze(-1)
                        m = int(pos.numel())
                        tgt_c = tgt_all[g_start:g_end][pos]
                        wt_c = w_c[pos]

                        if sp_distributed:
                            if ctx.rank == src:
                                h_c = hidden_local.detach()[c_start:c_end][pos].contiguous()
                            else:
                                h_c = torch.empty((m, h_dim), dtype=hidden_local.dtype, device=device)
                            dist.broadcast(h_c, src=src)
                        else:
                            h_c = hidden_local.detach()[c_start:c_end][pos]

                        h_f32 = h_c.float()
                        logits = F.linear(h_f32, w_f32)
                        mid = None
                        if has_lora:
                            assert la_f32 is not None and lb_f32 is not None
                            mid = F.linear(h_f32, la_f32)
                            logits = logits + F.linear(mid, lb_f32) * ctx.lora_scaling

                        global_max = logits.amax(dim=-1)
                        if distributed:
                            dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
                        exp_l = torch.exp(logits - global_max.unsqueeze(-1))
                        global_sum_exp = exp_l.sum(dim=-1)
                        if distributed:
                            dist.all_reduce(global_sum_exp, op=dist.ReduceOp.SUM)

                        # In-place probs -> dlogits to minimize transient memory.
                        dlogits = exp_l.div_(global_sum_exp.unsqueeze(-1))
                        in_shard = (tgt_c >= v_start) & (tgt_c < v_end)
                        if in_shard.any():
                            rows_in = in_shard.nonzero(as_tuple=False).squeeze(-1)
                            dlogits[rows_in, tgt_c[rows_in] - v_start] -= 1.0
                        dlogits.mul_((g_scale * wt_c.float()).unsqueeze(-1))

                        if need_lb:
                            assert db_acc is not None and mid is not None
                            db_acc.add_(dlogits.t() @ mid, alpha=ctx.lora_scaling)

                        dmid = None
                        if has_lora and (need_la or need_h):
                            assert lb_f32 is not None
                            dmid = (dlogits @ lb_f32) * ctx.lora_scaling
                            if need_la:
                                assert da_acc is not None
                                da_acc.add_(dmid.t() @ h_f32)

                        if need_h:
                            dh_chunk = dlogits @ w_f32
                            if dmid is not None:
                                assert la_f32 is not None
                                dh_chunk.add_(dmid @ la_f32)
                            if sp_distributed:
                                dist.reduce(dh_chunk, dst=src, op=dist.ReduceOp.SUM)
                                if ctx.rank == src:
                                    assert dh_local_acc is not None
                                    dh_local_acc[c_start:c_end].index_add_(0, pos, dh_chunk)
                            else:
                                if distributed:
                                    dist.all_reduce(dh_chunk, op=dist.ReduceOp.SUM)
                                assert dh_local_acc is not None
                                dh_local_acc[c_start:c_end].index_add_(0, pos, dh_chunk)

                # Single all-reduce for replicated lora_a.grad across all chunks (instead of per-chunk!).
                if need_la and distributed:
                    assert da_acc is not None
                    dist.all_reduce(da_acc, op=dist.ReduceOp.SUM)

            grad_h = dh_local_acc.to(hidden_local.dtype) if dh_local_acc is not None else None
            grad_la = da_acc.to(lora_a.dtype) if da_acc is not None else None
            grad_lb = db_acc.to(lora_b.dtype) if db_acc is not None else None
            return (
                grad_h,
                grad_la,
                grad_lb,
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
                None,
            )

    return _SPVocabParallelCEFn


def _validate_ce_targets_and_weights(tgt: Any, w: Any, vocab_size: int) -> float:
    """Validate finite, nonnegative loss weights and in-range active target IDs."""
    import torch

    if tgt.shape != w.shape:
        raise ValueError(f"target_ids shape {tuple(tgt.shape)} != loss_weights shape {tuple(w.shape)}")
    if not bool(torch.isfinite(w).all().item()):
        raise ValueError("loss_weights contain non-finite (NaN/Inf) values")
    if bool((w < 0.0).any().item()):
        raise ValueError("loss_weights contain negative values")
    active = w > 0.0
    if bool(active.any().item()):
        active_tgt = tgt[active]
        if bool(((active_tgt < 0) | (active_tgt >= vocab_size)).any().item()):
            bad_min = int(active_tgt.min().item())
            bad_max = int(active_tgt.max().item())
            raise ValueError(
                f"active target token IDs out of range [0, {vocab_size - 1}]: "
                f"min={bad_min}, max={bad_max} (zero loss_weight for ignored positions)"
            )
    total_w = float(w.double().sum().item())
    if not math.isfinite(total_w):
        raise ValueError(f"sum of loss_weights overflowed to non-finite value: {total_w!r}")
    return total_w


def chunked_vocab_parallel_ce_loss(
    hidden_full: Any,
    target_ids: Any,
    loss_weights: Any,
    head_weight_shard: Any,
    *,
    vp_rank: int,
    vp_world_size: int,
    vocab_size: int,
    lora_head: tuple[Any, Any, float] | None = None,
    chunk_tokens: int = 4_096,
) -> tuple[Any, float, float]:
    """Differentiable token-weighted cross-entropy over vocab-sharded `head.weight` in bounded chunks.

    Supports replicated `hidden_full` across `vp_world_size >= 1` ranks (returns full `dH` on every rank).
    """
    import torch

    t = hidden_full.shape[0]
    device = hidden_full.device
    tgt = target_ids.to(device=device, dtype=torch.int64)
    w = loss_weights.to(device=device, dtype=torch.float32)
    if tgt.shape != (t,):
        raise ValueError(f"target_ids shape {tuple(tgt.shape)} != expected ({t},)")
    total_w = _validate_ce_targets_and_weights(tgt, w, vocab_size)
    la, lb, lscale = lora_head if lora_head is not None else (None, None, 0.0)

    fn = _get_sp_vp_ce_fn()
    mean_nll = fn.apply(
        hidden_full, la, lb, tgt, w, head_weight_shard,
        float(lscale), t, vp_rank, vp_world_size, vocab_size, chunk_tokens, total_w, True,
    )
    return mean_nll, float(mean_nll.detach().item()) * total_w, total_w


def sp_chunked_vocab_parallel_ce_loss(
    hidden_local: Any,
    input_ids_full: Any,
    loss_weights_full: Any,
    head_weight_shard: Any,
    *,
    rank: int,
    world_size: int,
    vocab_size: int,
    lora_head: tuple[Any, Any, float] | None = None,
    chunk_tokens: int = 4_096,
) -> tuple[Any, float, float]:
    """Differentiable SP+VP chunked CE with O(chunk) memory and guaranteed collective lockstep.

    Saves only `hidden_local` (`[T_local, H]`, zero extra full-sequence buffer) and guarantees
    every rank participates in backward even when an SP rank has 0 active loss tokens.
    """
    import torch

    full_len = input_ids_full.shape[0]
    device = hidden_local.device
    tgt_all = input_ids_full[1:].to(device=device, dtype=torch.int64)
    w_all = loss_weights_full[1:].to(device=device, dtype=torch.float32)
    total_w = _validate_ce_targets_and_weights(tgt_all, w_all, vocab_size)
    la, lb, lscale = lora_head if lora_head is not None else (None, None, 0.0)

    fn = _get_sp_vp_ce_fn()
    mean_nll = fn.apply(
        hidden_local,
        la,
        lb,
        tgt_all,
        w_all,
        head_weight_shard,
        float(lscale),
        full_len - 1,
        rank,
        world_size,
        vocab_size,
        chunk_tokens,
        total_w,
    )
    return mean_nll, float(mean_nll.detach().item()) * total_w, total_w


class DeepSeekV41Model:
    """Stateless-weight 40-layer DeepSeek-V4.1-Flash forward runner under EP=W, SP=W, VP=W."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        weights: dict[str, Any],
        *,
        rank: int = 0,
        world_size: int = 1,
        lora: LoRAAdapter | None = None,
        backend: str = "torch_ref",
        model_dir: str | Path | None = None,
        allow_synthetic_engram: bool = False,
        moe_chunk_tokens: int = 8_192,
        ce_chunk_tokens: int = 4_096,
        available_gib: float = 112.0,
    ):
        cfg.validate_ep_alignment(world_size)
        if lora is not None and (lora.vp_world_size != world_size or lora.vp_rank != rank):
            raise ValueError(
                f"LoRAAdapter VP sharding (rank={lora.vp_rank}, world_size={lora.vp_world_size}) "
                f"does not match model (rank={rank}, world_size={world_size})"
            )
        self.cfg = cfg
        self.weights = weights
        self.rank = rank
        self.world_size = world_size
        self.lora = lora
        self.backend = backend
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.allow_synthetic_engram = allow_synthetic_engram
        self.moe_chunk_tokens = moe_chunk_tokens
        self.ce_chunk_tokens = ce_chunk_tokens
        self.available_gib = float(available_gib)

        device = weights["embed.weight"].device
        if backend == "sm121" and device.type == "cuda":
            from .kernels.moe_mxfp4_grouped import pack_local_experts_in_place

            experts_per_rank = cfg.n_routed_experts // world_size
            pack_local_experts_in_place(
                weights,
                num_hidden_layers=cfg.num_hidden_layers,
                expert_start=rank * experts_per_rank,
                experts_per_rank=experts_per_rank,
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.moe_intermediate_size,
            )
        self._inv_freq_plain = compute_inv_freq(
            rope_dim=cfg.qk_rope_head_dim, compress_ratio=0, device=device
        )
        self._inv_freq_yarn = compute_inv_freq(
            rope_dim=cfg.qk_rope_head_dim, compress_ratio=1, device=device
        )
        from .engram_disk import DiskRows

        self._has_disk_engram = any(
            isinstance(self.weights.get(f"layers.{lid}.engram.embed.weight"), DiskRows)
            for lid in cfg.engram_layer_ids
        )

    def _shard_sequence(self, x: Any, *, pad_value: Any = 0) -> tuple[Any, int, int]:
        """Pad dim 0 to a multiple of world_size and return `(local_slice, start_idx, full_len)`."""
        import torch

        full_len = x.shape[0]
        if self.world_size <= 1:
            return x, 0, full_len
        t_local = math.ceil(full_len / self.world_size)
        padded_len = t_local * self.world_size
        if padded_len > full_len:
            pad_shape = (padded_len - full_len, *x.shape[1:])
            pad = torch.full(pad_shape, pad_value, dtype=x.dtype, device=x.device)
            x = torch.cat((x, pad), dim=0)
        start = self.rank * t_local
        return x[start : start + t_local].contiguous(), start, full_len

    def _resolve_engram_hashes(
        self,
        input_ids: Any,
        engram_hashes_by_layer: dict[int, Any] | None,
    ) -> tuple[dict[int, Any], Any | None]:
        """Resolve per-layer full-sequence Engram hashes and optional token mask."""
        device = input_ids.device
        cfg = self.cfg
        if not cfg.engram_layer_ids:
            return {}, None

        if engram_hashes_by_layer is not None:
            missing = [lid for lid in cfg.engram_layer_ids if lid not in engram_hashes_by_layer]
            if missing:
                raise ValueError(f"engram_hashes_by_layer missing layer(s): {missing}")
            hashes = {
                lid: engram_hashes_by_layer[lid].to(device=device)
                for lid in cfg.engram_layer_ids
            }
            token_mask = input_ids != IMAGE_TOKEN_ID
            return hashes, token_mask

        if self.model_dir is not None:
            try:
                return compute_engram_hashes_1017(input_ids, self.model_dir, cfg)
            except ImportError as exc:
                if self.backend == "sm121" and not self.allow_synthetic_engram:
                    raise RuntimeError(
                        "sm121 backend requires native vllm tilelang.engram_hash (or b12x) + transformers "
                        "to compute real 1017 Engram hashes (pass engram_hashes_by_layer or set "
                        "allow_synthetic_engram=True for synthetic runs)"
                    ) from exc

        if self.backend == "sm121" and not self.allow_synthetic_engram:
            raise RuntimeError(
                "sm121 backend refuses silent synthetic Engram hashes; pass model_dir inside spark-ds41f, "
                "explicit engram_hashes_by_layer, or allow_synthetic_engram=True"
            )

        synthetic = {
            lid: compute_engram_hashes_synthetic(
                input_ids,
                layer_id=lid,
                table_rows=cfg.engram_num_embeddings[idx_i],
                num_heads=cfg.engram_n_heads,
                max_ngram_size=cfg.engram_max_ngram_size,
            )
            for idx_i, lid in enumerate(cfg.engram_layer_ids)
        }
        return synthetic, None

    def _run_layer(
        self,
        layer_id: int,
        residual: Any,
        pre_mix: Any,
        *,
        pos_local_clamped: Any,
        positions_full: Any,
        full_len: int,
        engram_hashes_full: dict[int, Any],
        token_mask_local: Any | None,
        lora_dict: dict[str, tuple[Any, Any, float]],
        shared: AttentionSharedState,
        skip_kv_compress: bool = False,
        return_routed: bool = False,
    ) -> Any:
        """Run one transformer block (optional Engram -> lagged mHC + CSA2 attn -> lagged mHC + MoE)."""
        cfg = self.cfg

        # 1. Engram conditional memory (layers 1 and 14, mutating 4-stream residual before attn mHC).
        if layer_id in cfg.engram_layer_ids:
            idx_i = cfg.engram_layer_ids.index(layer_id)
            table_rows = cfg.engram_num_embeddings[idx_i]
            shard_rows = math.ceil(table_rows / self.world_size)
            e_start = min(table_rows, self.rank * shard_rows)
            e_end = min(table_rows, e_start + shard_rows)
            residual = engram_forward(
                residual,
                engram_hashes_full[layer_id],
                embed_weight_fp8=self.weights[f"layers.{layer_id}.engram.embed.weight"],
                embed_scale_u8=self.weights[f"layers.{layer_id}.engram.embed.scale"],
                wkv_weight=self.weights[f"layers.{layer_id}.engram.wkv.weight"],
                wkv_scale=self.weights.get(f"layers.{layer_id}.engram.wkv.scale"),
                q_weight=self.weights[f"layers.{layer_id}.engram.q_weight"],
                k_weight=self.weights[f"layers.{layer_id}.engram.k_weight"],
                shard_start=e_start,
                shard_end=e_end,
                rank=self.rank,
                world_size=self.world_size,
                eps=cfg.rms_norm_eps,
                token_mask_local=token_mask_local,
                backend=self.backend,
            )

        # 2. Lagged mHC pre-attention -> CSA2 attention -> mHC post-attention.
        x_attn, post_mix, comb_mix, pre_mix = mhc_pre_lagged(
            residual,
            pre_mix,
            self.weights[f"layers.{layer_id}.hc_attn_fn"],
            self.weights[f"layers.{layer_id}.hc_attn_scale"],
            self.weights[f"layers.{layer_id}.hc_attn_base"],
            self.weights[f"layers.{layer_id}.attn_norm.weight"],
            rms_eps=cfg.rms_norm_eps,
            hc_eps=cfg.hc_eps,
            sinkhorn_iters=cfg.hc_sinkhorn_iters,
            backend=self.backend,
        )
        inv_freq = self._inv_freq_yarn if cfg.compress_ratios[layer_id] > 0 else self._inv_freq_plain
        attn_out, _lse = attention_layer_forward(
            layer_id,
            x_attn,
            pos_local_clamped,
            positions_full,
            self.weights,
            cfg,
            shared,
            inv_freq=inv_freq,
            full_seq_len=full_len,
            rank=self.rank,
            world_size=self.world_size,
            lora_tensors=lora_dict,
            backend=self.backend,
            skip_kv_compress=skip_kv_compress,
            monotonic_positions=True,
        )
        residual = mhc_post(attn_out, residual, post_mix, comb_mix)

        # 3. Lagged mHC pre-FFN -> EP MoE -> mHC post-FFN.
        x_ffn, post_mix, comb_mix, pre_mix = mhc_pre_lagged(
            residual,
            pre_mix,
            self.weights[f"layers.{layer_id}.hc_ffn_fn"],
            self.weights[f"layers.{layer_id}.hc_ffn_scale"],
            self.weights[f"layers.{layer_id}.hc_ffn_base"],
            self.weights[f"layers.{layer_id}.ffn_norm.weight"],
            rms_eps=cfg.rms_norm_eps,
            hc_eps=cfg.hc_eps,
            sinkhorn_iters=cfg.hc_sinkhorn_iters,
            backend=self.backend,
        )
        ffn_out = moe_layer_forward(
            layer_id,
            x_ffn,
            self.weights,
            cfg,
            rank=self.rank,
            world_size=self.world_size,
            chunk_tokens=self.moe_chunk_tokens,
            backend=self.backend,
            return_routed=return_routed,
        )
        if return_routed:
            ffn_out, y_routed = ffn_out
            residual = mhc_post(ffn_out, residual, post_mix, comb_mix)
            return residual, pre_mix, y_routed
        residual = mhc_post(ffn_out, residual, post_mix, comb_mix)
        return residual, pre_mix

    def forward_hidden(
        self,
        input_ids: Any,
        *,
        engram_hashes_by_layer: dict[int, Any] | None = None,
    ) -> Any:
        """Run 40-layer forward pass on `[T]` token IDs and return `[T_local, H]` normalized hidden states."""
        import torch

        cfg = self.cfg
        device = self.weights["embed.weight"].device
        input_ids = input_ids.to(device=device, dtype=torch.int64)
        full_len = input_ids.shape[0]
        positions_full = torch.arange(full_len, dtype=torch.int64, device=device)

        # Compute full-sequence Engram hashes before SP sharding so 2/3/4-grams cross rank boundaries.
        engram_hashes_full, token_mask_full = self._resolve_engram_hashes(
            input_ids, engram_hashes_by_layer
        )

        # Shard input_ids, positions, and optional token_mask along sequence dimension (SP=world_size).
        ids_local, sp_start, _ = self._shard_sequence(input_ids, pad_value=0)
        t_local = ids_local.shape[0]
        pos_local = torch.arange(sp_start, sp_start + t_local, dtype=torch.int64, device=device)
        pos_local_clamped = pos_local.clamp(max=max(0, full_len - 1))
        token_mask_local = (
            self._shard_sequence(token_mask_full, pad_value=False)[0]
            if token_mask_full is not None
            else None
        )

        hidden_local = self.weights["embed.weight"][ids_local]  # [T_local, H]
        residual, pre_mix = initial_mhc_state(hidden_local, cfg.hc_mult)

        lora_dict = self.lora.as_layer_dict() if self.lora is not None else {}
        shared = AttentionSharedState()

        for layer_id in range(cfg.num_hidden_layers):
            residual, pre_mix = self._run_layer(
                layer_id,
                residual,
                pre_mix,
                pos_local_clamped=pos_local_clamped,
                positions_full=positions_full,
                full_len=full_len,
                engram_hashes_full=engram_hashes_full,
                token_mask_local=token_mask_local,
                lora_dict=lora_dict,
                shared=shared,
            )

        # Final V4.1 collapse using layer 39's FFN pre_mix (no learned hc_head) + final RMSNorm.
        collapsed = mhc_collapse(residual, pre_mix)
        return rmsnorm(collapsed, self.weights["norm.weight"], cfg.rms_norm_eps, backend=self.backend)

    @staticmethod
    def _trim_trailing_exact_zero_loss(
        input_ids: Any,
        loss_weights: Any,
        engram_hashes_by_layer: dict[int, Any] | None,
    ) -> tuple[Any, Any, dict[int, Any] | None]:
        """Trim strictly causal trailing positions whose `loss_weight == 0.0` exactly.

        Preserves any negative or non-finite (`NaN`/`Inf`) entries so `_validate_ce_targets_and_weights`
        still rejects malformed inputs identically.
        """
        if getattr(input_ids, "ndim", 0) != 1 or getattr(loss_weights, "ndim", 0) != 1:
            raise ValueError(
                f"expected 1D input_ids and loss_weights, got shapes {tuple(input_ids.shape)} and {tuple(loss_weights.shape)}"
            )
        full_len = int(input_ids.shape[0])
        if int(loss_weights.shape[0]) != full_len:
            raise ValueError(
                f"input_ids length {full_len} != loss_weights length {int(loss_weights.shape[0])}"
            )
        if full_len <= 2:
            return input_ids, loss_weights, engram_hashes_by_layer
        nz = (loss_weights[1:] != 0.0).nonzero(as_tuple=False)
        trim_len = 2 if nz.numel() == 0 else int(nz[-1, 0].item()) + 2
        if trim_len >= full_len:
            return input_ids, loss_weights, engram_hashes_by_layer
        trimmed_hashes = (
            {lid: h[:trim_len] for lid, h in engram_hashes_by_layer.items()}
            if engram_hashes_by_layer is not None
            else None
        )
        return input_ids[:trim_len], loss_weights[:trim_len], trimmed_hashes

    def _select_adaptive_cache_mode(
        self,
        *,
        full_len: int,
        t_local: int,
        checkpoint_segment_layers: int,
        adaptive_checkpointing: bool,
        full_cache_max_t_local: int,
        routed_cache_max_t_local: int,
    ) -> tuple[bool, bool, bool]:
        """Choose `(full_layer_cache, cache_all_y_routed, cache_top_y_routed)` within `self.available_gib`.

        Every optional cache tier requires `>= 8.0 GiB` headroom on 40-layer runs, automatically
        downgrading when `--available-gib`, `--checkpoint-segment-layers`, or `--moe-chunk-tokens`
        leaves insufficient unified-memory margin.
        """
        cfg = self.cfg
        gib = float(1 << 30)
        num_segments = cfg.num_hidden_layers // checkpoint_segment_layers

        if cfg.num_hidden_layers == 40:
            from .config import TrainConfig, estimate_memory_gib

            lora_r = self.lora.rank if self.lora is not None else 32
            has_unembed = self.lora is not None and ("head.weight" in self.lora.target_map)
            has_attn = self.lora is not None and any(
                k != "head.weight" for k in self.lora.target_map
            )
            base_tcfg = TrainConfig(
                world_size=self.world_size,
                max_seq_len=max(2, full_len),
                lora_rank=lora_r,
                train_attn=has_attn or (not has_unembed),
                train_unembed=has_unembed,
                checkpoint_segment_layers=checkpoint_segment_layers,
                adaptive_checkpointing=False,
                moe_chunk_tokens=self.moe_chunk_tokens,
                ce_chunk_tokens=self.ce_chunk_tokens,
                available_gib_per_node=self.available_gib,
                engram_on_disk=self._has_disk_engram,
                spill_boundaries="0",
            )
            base_est = estimate_memory_gib(cfg, base_tcfg, seq_len=full_len)
            spare_gib = base_est.headroom_gib - 8.0
        else:
            # Tiny synthetic unit-test configs (< 40 layers, <= a few MiB).
            spare_gib = self.available_gib

        one_res_gib = (t_local * cfg.hc_mult * cfg.hidden_size * 2.0) / gib
        one_routed_gib = (t_local * cfg.hidden_size * 2.0) / gib
        one_eng_kv_gib = (t_local * (cfg.hc_mult + 1) * cfg.hidden_size * 2.0) / gib
        base_seg_gib = (num_segments + (2 * checkpoint_segment_layers - 1)) * one_res_gib

        if adaptive_checkpointing and t_local <= full_cache_max_t_local:
            full_cache_gib = (
                (2 * cfg.num_hidden_layers + len(cfg.engram_layer_ids)) * one_res_gib
                + cfg.num_hidden_layers * one_routed_gib
                + len(cfg.engram_layer_ids) * one_eng_kv_gib
            )
            if full_cache_gib - base_seg_gib <= spare_gib:
                return True, False, False

        if (
            adaptive_checkpointing
            and checkpoint_segment_layers <= 4
            and t_local <= routed_cache_max_t_local
        ):
            all_routed_gib = cfg.num_hidden_layers * one_routed_gib
            if all_routed_gib <= spare_gib:
                return False, True, False

        top_routed_gib = num_segments * one_routed_gib
        cache_top = top_routed_gib <= spare_gib
        return False, False, cache_top

    def forward_backward_loss(
        self,
        input_ids: Any,
        loss_weights: Any,
        *,
        checkpoint_segment_layers: int = 4,
        adaptive_checkpointing: bool = True,
        loss_scale: float = 1.0,
        engram_hashes_by_layer: dict[int, Any] | None = None,
        full_cache_max_t_local: int = 8_192,
        routed_cache_max_t_local: int = 20_480,
        spill_boundaries: str | None = None,
        spill_dir: str | None = None,
        allow_ram_spill_fs: bool = False,
    ) -> tuple[Any, float, float]:
        """Memory-bounded adaptive/segment-checkpointed forward + backward pass for 256K LoRA training."""
        from .engram_disk import clear_disk_engram_caches

        saved_moe_chunk = self.moe_chunk_tokens
        saved_ce_chunk = self.ce_chunk_tokens
        self._active_seg_store = None
        try:
            return self._forward_backward_loss_impl(
                input_ids,
                loss_weights,
                checkpoint_segment_layers=checkpoint_segment_layers,
                adaptive_checkpointing=adaptive_checkpointing,
                loss_scale=loss_scale,
                engram_hashes_by_layer=engram_hashes_by_layer,
                full_cache_max_t_local=full_cache_max_t_local,
                routed_cache_max_t_local=routed_cache_max_t_local,
                spill_boundaries=spill_boundaries,
                spill_dir=spill_dir,
                allow_ram_spill_fs=allow_ram_spill_fs,
            )
        finally:
            store = getattr(self, "_active_seg_store", None)
            self._active_seg_store = None
            if store is not None:
                store.close()
            self.moe_chunk_tokens = saved_moe_chunk
            self.ce_chunk_tokens = saved_ce_chunk
            if self._has_disk_engram:
                clear_disk_engram_caches(self.weights)

    def _forward_backward_loss_impl(
        self,
        input_ids: Any,
        loss_weights: Any,
        *,
        checkpoint_segment_layers: int = 4,
        adaptive_checkpointing: bool = True,
        loss_scale: float = 1.0,
        engram_hashes_by_layer: dict[int, Any] | None = None,
        full_cache_max_t_local: int = 8_192,
        routed_cache_max_t_local: int = 20_480,
        spill_boundaries: str | None = None,
        spill_dir: str | None = None,
        allow_ram_spill_fs: bool = False,
    ) -> tuple[Any, float, float]:
        """Memory-bounded adaptive/segment-checkpointed forward + backward pass for 256K LoRA training.

        Adaptive tiers (dynamically gated on `>= 8.0 GiB` headroom under `self.available_gib`):
        - Tier 1 (`t_local <= 8,192`, `seq_len <= 65,536` at `W=8`): caches all 40 layers' sublayer
          states + routed MoE outputs in Phase 1 (`0` Attention/Engram/MoE forward recomputations).
        - Tier 2 (`8,192 < t_local <= 20,480`, `65,536 < seq_len <= 163,840` at `W=8`): 4-layer segment
          boundaries + all 40 layers' routed MoE outputs cached (`0` MoE routed recomputations).
        - Tier 3 (`t_local > 20,480`, e.g. `204K..262K` & Gate 3): 4-layer segment boundaries
          + segment-top & segment-replay routed MoE outputs cached (`0` Step-B MoE routed recomputations).
        Propagates exact cross-segment gradients through `residual`, `pre_mix`, and shared `kv_comp`
        from KV source layers `[2, 8, 14, 20]`. Accumulates gradients directly into `self.lora`.
        """
        import torch

        cfg = self.cfg
        if getattr(input_ids, "ndim", 0) != 1:
            raise ValueError(f"expected 1D input_ids, got shape {tuple(input_ids.shape)}")
        raw_len = int(input_ids.shape[0])
        if raw_len < 2:
            raise ValueError(f"sequence must have >= 2 tokens for next-token loss, got {raw_len}")
        if checkpoint_segment_layers < 1 or cfg.num_hidden_layers % checkpoint_segment_layers != 0:
            raise ValueError(
                f"checkpoint_segment_layers={checkpoint_segment_layers} must divide "
                f"num_hidden_layers={cfg.num_hidden_layers}"
            )

        input_ids, loss_weights, engram_hashes_by_layer = self._trim_trailing_exact_zero_loss(
            input_ids, loss_weights, engram_hashes_by_layer
        )
        full_len = int(input_ids.shape[0])

        device = self.weights["embed.weight"].device
        input_ids = input_ids.to(device=device, dtype=torch.int64)
        loss_weights = loss_weights.to(device=device, dtype=torch.float32)
        # Fail-fast before Phase 1 40-layer forward if targets or loss_weights are malformed.
        _validate_ce_targets_and_weights(input_ids[1:], loss_weights[1:], cfg.vocab_size)
        positions_full = torch.arange(full_len, dtype=torch.int64, device=device)

        engram_hashes_full, token_mask_full = self._resolve_engram_hashes(
            input_ids, engram_hashes_by_layer
        )
        ids_local, sp_start, _ = self._shard_sequence(input_ids, pad_value=0)
        t_local = ids_local.shape[0]
        pos_local = torch.arange(sp_start, sp_start + t_local, dtype=torch.int64, device=device)
        pos_local_clamped = pos_local.clamp(max=max(0, full_len - 1))
        token_mask_local = (
            self._shard_sequence(token_mask_full, pad_value=False)[0]
            if token_mask_full is not None
            else None
        )
        lora_dict = self.lora.as_layer_dict() if self.lora is not None else {}
        has_layer_lora = any(k != "head.weight" for k in lora_dict)

        from .checkpoint_spill import SpilledBoundaryStore
        from .config import (
            _VALID_SPILL_MODES,
            TrainConfig,
            resolve_execution_plan,
            spill_boundaries_default,
        )
        from .engram_disk import DiskRows

        spill_policy = spill_boundaries_default() if spill_boundaries is None else spill_boundaries
        if spill_policy not in _VALID_SPILL_MODES:
            raise ValueError(
                f"spill_boundaries must be one of {_VALID_SPILL_MODES}, got {spill_policy!r}"
            )
        if cfg.num_hidden_layers == 40 and has_layer_lora:
            lora_r = self.lora.rank if self.lora is not None else 32
            exec_tcfg = TrainConfig(
                world_size=self.world_size,
                max_seq_len=max(2, full_len),
                lora_rank=lora_r,
                train_attn=has_layer_lora,
                train_unembed=("head.weight" in lora_dict),
                checkpoint_segment_layers=checkpoint_segment_layers,
                adaptive_checkpointing=adaptive_checkpointing,
                moe_chunk_tokens=self.moe_chunk_tokens,
                ce_chunk_tokens=self.ce_chunk_tokens,
                available_gib_per_node=self.available_gib,
                engram_on_disk=self._has_disk_engram,
                spill_boundaries=spill_policy,
            )
            use_spill, eff_seg_layers, eff_moe_chunk, eff_ce_chunk = resolve_execution_plan(
                cfg, exec_tcfg, seq_len=full_len
            )
        else:
            use_spill = bool(has_layer_lora and spill_policy == "1")
            eff_seg_layers = 1 if use_spill else checkpoint_segment_layers
            eff_moe_chunk = min(self.moe_chunk_tokens, 4_096) if use_spill else self.moe_chunk_tokens
            eff_ce_chunk = min(self.ce_chunk_tokens, 2_048) if use_spill else self.ce_chunk_tokens

        num_segments = cfg.num_hidden_layers // eff_seg_layers

        if has_layer_lora and not use_spill:
            full_layer_cache, cache_all_y_routed, cache_top_y_routed = self._select_adaptive_cache_mode(
                full_len=full_len,
                t_local=t_local,
                checkpoint_segment_layers=eff_seg_layers,
                adaptive_checkpointing=adaptive_checkpointing,
                full_cache_max_t_local=full_cache_max_t_local,
                routed_cache_max_t_local=routed_cache_max_t_local,
            )
        else:
            full_layer_cache = cache_all_y_routed = cache_top_y_routed = False

        self.moe_chunk_tokens = eff_moe_chunk
        self.ce_chunk_tokens = eff_ce_chunk

        seg_store = SpilledBoundaryStore(
            num_segments if (has_layer_lora and not full_layer_cache) else 0,
            enabled=use_spill,
            spill_dir=spill_dir,
            allow_ram_fs=allow_ram_spill_fs,
        ).__enter__()
        self._active_seg_store = seg_store

        # Phase 1: Full forward pass under no_grad.
        phase1_y_routed: list[Any | None] = [None] * cfg.num_hidden_layers if has_layer_lora else []
        full_cache_entries: list[list[Any] | None] = (
            [None] * cfg.num_hidden_layers if full_layer_cache else []
        )
        saved_topk_by_layer: dict[int, Any] | None = {} if has_layer_lora else None
        fwd_shared = AttentionSharedState(saved_topk_by_layer=saved_topk_by_layer)

        def _run_engram_and_attn_with_shared(
            layer_idx: int,
            r_in: Any,
            p_in: Any,
            shared_state: AttentionSharedState,
            *,
            skip_kv_comp: bool,
        ) -> tuple[Any, Any, Any, Any]:
            r_after_eng = r_in
            eng_kv = None
            if layer_idx in cfg.engram_layer_ids:
                from .ops.engram import compute_engram_kv_sp, engram_gate_apply

                idx_i = cfg.engram_layer_ids.index(layer_idx)
                table_rows = cfg.engram_num_embeddings[idx_i]
                shard_rows = math.ceil(table_rows / self.world_size)
                e_start = min(table_rows, self.rank * shard_rows)
                e_end = min(table_rows, e_start + shard_rows)
                eng_kv = compute_engram_kv_sp(
                    engram_hashes_full[layer_idx],
                    t_local=r_after_eng.shape[0],
                    embed_weight_fp8=self.weights[f"layers.{layer_idx}.engram.embed.weight"],
                    embed_scale_u8=self.weights[f"layers.{layer_idx}.engram.embed.scale"],
                    wkv_weight=self.weights[f"layers.{layer_idx}.engram.wkv.weight"],
                    wkv_scale=self.weights.get(f"layers.{layer_idx}.engram.wkv.scale"),
                    shard_start=e_start,
                    shard_end=e_end,
                    rank=self.rank,
                    world_size=self.world_size,
                    backend=self.backend,
                )
                r_after_eng = engram_gate_apply(
                    r_after_eng,
                    eng_kv,
                    self.weights[f"layers.{layer_idx}.engram.q_weight"],
                    self.weights[f"layers.{layer_idx}.engram.k_weight"],
                    eps=cfg.rms_norm_eps,
                    token_mask=token_mask_local,
                    backend=self.backend,
                )
            x_a_ng, post_a_ng, comb_a_ng, p_mid_ng = mhc_pre_lagged(
                r_after_eng,
                p_in,
                self.weights[f"layers.{layer_idx}.hc_attn_fn"],
                self.weights[f"layers.{layer_idx}.hc_attn_scale"],
                self.weights[f"layers.{layer_idx}.hc_attn_base"],
                self.weights[f"layers.{layer_idx}.attn_norm.weight"],
                rms_eps=cfg.rms_norm_eps,
                hc_eps=cfg.hc_eps,
                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                backend=self.backend,
            )
            inv_f = self._inv_freq_yarn if cfg.compress_ratios[layer_idx] > 0 else self._inv_freq_plain
            attn_o_ng, _ = attention_layer_forward(
                layer_idx,
                x_a_ng,
                pos_local_clamped,
                positions_full,
                self.weights,
                cfg,
                shared_state,
                inv_freq=inv_f,
                full_seq_len=full_len,
                rank=self.rank,
                world_size=self.world_size,
                lora_tensors=lora_dict,
                backend=self.backend,
                skip_kv_compress=skip_kv_comp,
                monotonic_positions=True,
            )
            r_mid_ng = mhc_post(attn_o_ng, r_after_eng, post_a_ng, comb_a_ng)
            del x_a_ng, post_a_ng, comb_a_ng, attn_o_ng
            return r_after_eng, eng_kv, r_mid_ng, p_mid_ng

        with torch.no_grad():
            hidden_local = self.weights["embed.weight"][ids_local]
            residual, pre_mix = initial_mhc_state(hidden_local, cfg.hc_mult)
            for layer_id in range(cfg.num_hidden_layers):
                if full_layer_cache:
                    r_in_keep = residual if (layer_id in cfg.engram_layer_ids) else None
                    p_in_keep = pre_mix
                    r_e_p1, eng_kv_p1, r_mid_p1, p_mid_p1 = _run_engram_and_attn_with_shared(
                        layer_id, residual, pre_mix, fwd_shared, skip_kv_comp=False
                    )
                    x_f_p1, post_f_p1, comb_f_p1, next_pre = mhc_pre_lagged(
                        r_mid_p1,
                        p_mid_p1,
                        self.weights[f"layers.{layer_id}.hc_ffn_fn"],
                        self.weights[f"layers.{layer_id}.hc_ffn_scale"],
                        self.weights[f"layers.{layer_id}.hc_ffn_base"],
                        self.weights[f"layers.{layer_id}.ffn_norm.weight"],
                        rms_eps=cfg.rms_norm_eps,
                        hc_eps=cfg.hc_eps,
                        sinkhorn_iters=cfg.hc_sinkhorn_iters,
                        backend=self.backend,
                    )
                    ffn_o_p1, y_routed_p1 = moe_layer_forward(
                        layer_id,
                        x_f_p1,
                        self.weights,
                        cfg,
                        rank=self.rank,
                        world_size=self.world_size,
                        chunk_tokens=self.moe_chunk_tokens,
                        backend=self.backend,
                        return_routed=True,
                    )
                    next_res = mhc_post(ffn_o_p1, r_mid_p1, post_f_p1, comb_f_p1)
                    full_cache_entries[layer_id] = [
                        r_in_keep,
                        p_in_keep,
                        r_e_p1,
                        eng_kv_p1,
                        r_mid_p1,
                        p_mid_p1,
                        y_routed_p1,
                    ]
                    residual, pre_mix = next_res, next_pre
                    del r_in_keep, p_in_keep, r_e_p1, eng_kv_p1, r_mid_p1, p_mid_p1
                    del x_f_p1, post_f_p1, comb_f_p1, ffn_o_p1, y_routed_p1, next_res, next_pre
                else:
                    if has_layer_lora and layer_id % eff_seg_layers == 0:
                        seg_idx = layer_id // eff_seg_layers
                        seg_store.put(seg_idx, residual, pre_mix)
                    need_p1_routed = has_layer_lora and (
                        cache_all_y_routed
                        or (cache_top_y_routed and ((layer_id + 1) % eff_seg_layers == 0))
                    )
                    if need_p1_routed:
                        residual, pre_mix, y_r_p1 = self._run_layer(
                            layer_id,
                            residual,
                            pre_mix,
                            pos_local_clamped=pos_local_clamped,
                            positions_full=positions_full,
                            full_len=full_len,
                            engram_hashes_full=engram_hashes_full,
                            token_mask_local=token_mask_local,
                            lora_dict=lora_dict,
                            shared=fwd_shared,
                            return_routed=True,
                        )
                        phase1_y_routed[layer_id] = y_r_p1
                        del y_r_p1
                    else:
                        residual, pre_mix = self._run_layer(
                            layer_id,
                            residual,
                            pre_mix,
                            pos_local_clamped=pos_local_clamped,
                            positions_full=positions_full,
                            full_len=full_len,
                            engram_hashes_full=engram_hashes_full,
                            token_mask_local=token_mask_local,
                            lora_dict=lora_dict,
                            shared=fwd_shared,
                        )
            final_residual = residual.detach().clone() if has_layer_lora else None
            final_pre_mix = pre_mix.detach().clone() if has_layer_lora else None
            saved_kv_caches = (
                {k: v.detach().clone() for k, v in fwd_shared.kv_cache_by_source.items()}
                if has_layer_lora
                else {}
            )
            # Drop forward intermediates immediately so ~1.6 GiB does not leak into Phases 2-3.
            fwd_shared.idx_k_by_source.clear()
            fwd_shared.kv_cache_by_source.clear()
            fwd_shared.active_topk_indices = None
            fwd_shared.candidate_blocks = None

            hidden_final = rmsnorm(
                mhc_collapse(residual, pre_mix),
                self.weights["norm.weight"],
                cfg.rms_norm_eps,
                backend=self.backend,
            )
            del residual, pre_mix, hidden_local, fwd_shared
            if self._has_disk_engram:
                from .engram_disk import clear_disk_engram_caches

                clear_disk_engram_caches(self.weights)
            if use_spill and device.type == "cuda":
                torch.cuda.empty_cache()

        # Phase 2: Chunked SP+VP CE forward + backward.
        # For head-only training (`not has_layer_lora`), skip `d_hidden` completely.
        hidden_leaf = hidden_final.detach().requires_grad_(has_layer_lora)
        lora_head = lora_dict.get("head.weight")
        mean_nll, nll_sum, w_sum = sp_chunked_vocab_parallel_ce_loss(
            hidden_leaf,
            input_ids,
            loss_weights,
            self.weights["head.weight"],
            rank=self.rank,
            world_size=self.world_size,
            vocab_size=cfg.vocab_size,
            lora_head=lora_head,
            chunk_tokens=self.ce_chunk_tokens,
        )
        scaled_loss = mean_nll * float(loss_scale)
        if scaled_loss.requires_grad:
            scaled_loss.backward()
        if not has_layer_lora:
            del hidden_final, hidden_leaf, scaled_loss
            return mean_nll.detach(), nll_sum, w_sum

        assert hidden_leaf.grad is not None
        assert final_residual is not None and final_pre_mix is not None
        d_hidden = hidden_leaf.grad.detach()
        del hidden_final, hidden_leaf, scaled_loss

        # Backprop d_hidden through final RMSNorm + mhc_collapse to enter last segment.
        f_res_leaf = final_residual.detach().requires_grad_(True)
        f_pre_leaf = final_pre_mix.detach().requires_grad_(True)
        f_out = rmsnorm(
            mhc_collapse(f_res_leaf, f_pre_leaf),
            self.weights["norm.weight"],
            cfg.rms_norm_eps,
            backend=self.backend,
        )
        torch.autograd.backward([f_out], [d_hidden])
        assert f_res_leaf.grad is not None and f_pre_leaf.grad is not None
        d_residual = f_res_leaf.grad.detach()
        d_pre_mix = f_pre_leaf.grad.detach()
        del final_residual, final_pre_mix, f_res_leaf, f_pre_leaf, f_out, d_hidden
        if use_spill and device.type == "cuda":
            torch.cuda.empty_cache()

        # Phase 3: Reverse sublayer-serialized backward.
        # Every collective executes in deterministic total order on every rank:
        #   FFN (EP all_to_all) -> Attn (SWA halo P2P) -> KV compressor (single all_reduce)
        # keeping at most 1 sublayer's autograd graph live at any instant.
        dkv_source_acc: dict[int, Any] = {}
        grad_box: list[Any] = [d_residual, d_pre_mix]
        del d_residual, d_pre_mix

        def _backward_one_layer(lid: int, entry_box: list[Any], g_box: list[Any]) -> None:
            """Backprop one layer while clearing `entry_box` and `g_box` slots before Step C / Step F."""
            inv_freq = self._inv_freq_yarn if cfg.compress_ratios[lid] > 0 else self._inv_freq_plain

            # Pop Step B inputs from entry_box and g_box so refcounts hit 0 BEFORE Step C allocates!
            res_mid_ng, pre_mid_ng, y_routed_cached = entry_box[4], entry_box[5], entry_box[6]
            entry_box[4] = entry_box[5] = entry_box[6] = None
            d_res_in, d_pre_in = g_box[0], g_box[1]
            g_box[0] = g_box[1] = None

            # Step B: FFN sublayer backward (0 forward EP collectives when y_routed_cached is present!).
            res_mid_leaf = res_mid_ng.detach().requires_grad_(True)
            pre_mid_leaf = pre_mid_ng.detach().requires_grad_(True)
            x_ffn, post_f, comb_f, pre_out = mhc_pre_lagged(
                res_mid_leaf,
                pre_mid_leaf,
                self.weights[f"layers.{lid}.hc_ffn_fn"],
                self.weights[f"layers.{lid}.hc_ffn_scale"],
                self.weights[f"layers.{lid}.hc_ffn_base"],
                self.weights[f"layers.{lid}.ffn_norm.weight"],
                rms_eps=cfg.rms_norm_eps,
                hc_eps=cfg.hc_eps,
                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                backend=self.backend,
            )
            ffn_out = moe_layer_forward(
                lid,
                x_ffn,
                self.weights,
                cfg,
                rank=self.rank,
                world_size=self.world_size,
                chunk_tokens=self.moe_chunk_tokens,
                backend=self.backend,
                cached_routed_out=y_routed_cached,
            )
            res_out = mhc_post(ffn_out, res_mid_leaf, post_f, comb_f)
            del ffn_out, post_f, comb_f
            bwd_ffn_roots = [res_out, pre_out]
            bwd_ffn_grads = [d_res_in, d_pre_in]
            del res_out, pre_out, d_res_in, d_pre_in
            torch.autograd.backward(bwd_ffn_roots, bwd_ffn_grads)
            del bwd_ffn_roots, bwd_ffn_grads
            assert res_mid_leaf.grad is not None and pre_mid_leaf.grad is not None
            d_res_mid = res_mid_leaf.grad.detach()
            d_pre_mid = pre_mid_leaf.grad.detach()
            del y_routed_cached
            del res_mid_ng, pre_mid_ng, res_mid_leaf, pre_mid_leaf, x_ffn
            if use_spill and device.type == "cuda":
                torch.cuda.empty_cache()

            # Pop Step C inputs from entry_box so they free immediately after Step E.
            pre_layer_in, r_e = entry_box[1], entry_box[2]
            entry_box[1] = entry_box[2] = None
            if r_e is None:
                from .ops.engram import compute_engram_kv_sp, engram_gate_apply

                assert entry_box[0] is not None and lid in cfg.engram_layer_ids
                idx_i = cfg.engram_layer_ids.index(lid)
                table_rows = cfg.engram_num_embeddings[idx_i]
                shard_rows = math.ceil(table_rows / self.world_size)
                e_start = min(table_rows, self.rank * shard_rows)
                e_end = min(table_rows, e_start + shard_rows)
                with torch.no_grad():
                    eng_kv_re = (
                        entry_box[3]
                        if entry_box[3] is not None
                        else compute_engram_kv_sp(
                            engram_hashes_full[lid],
                            t_local=entry_box[0].shape[0],
                            embed_weight_fp8=self.weights[f"layers.{lid}.engram.embed.weight"],
                            embed_scale_u8=self.weights[f"layers.{lid}.engram.embed.scale"],
                            wkv_weight=self.weights[f"layers.{lid}.engram.wkv.weight"],
                            wkv_scale=self.weights.get(f"layers.{lid}.engram.wkv.scale"),
                            shard_start=e_start,
                            shard_end=e_end,
                            rank=self.rank,
                            world_size=self.world_size,
                            backend=self.backend,
                        )
                    )
                    r_e = engram_gate_apply(
                        entry_box[0],
                        eng_kv_re,
                        self.weights[f"layers.{lid}.engram.q_weight"],
                        self.weights[f"layers.{lid}.engram.k_weight"],
                        eps=cfg.rms_norm_eps,
                        token_mask=token_mask_local,
                        backend=self.backend,
                    )
                    del eng_kv_re

            # Step C: Attention sublayer backward (ONLY collective: SWA halo P2P).
            r_e_leaf = r_e.detach().requires_grad_(True)
            pre_in_leaf = pre_layer_in.detach().requires_grad_(True)
            x_attn_live, post_a, comb_a, pre_mid_live = mhc_pre_lagged(
                r_e_leaf,
                pre_in_leaf,
                self.weights[f"layers.{lid}.hc_attn_fn"],
                self.weights[f"layers.{lid}.hc_attn_scale"],
                self.weights[f"layers.{lid}.hc_attn_base"],
                self.weights[f"layers.{lid}.attn_norm.weight"],
                rms_eps=cfg.rms_norm_eps,
                hc_eps=cfg.hc_eps,
                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                backend=self.backend,
            )
            x_attn_leaf = x_attn_live.detach().requires_grad_(True)
            kv_src = active_source_layer(lid, cfg.kv_source_layer_ids) if cfg.compress_ratios[lid] > 0 else None
            kv_leaf = (
                saved_kv_caches[kv_src].detach().requires_grad_(True)
                if kv_src is not None
                else None
            )
            attn_bwd_shared = AttentionSharedState(
                kv_cache_by_source=({kv_src: kv_leaf} if (kv_src is not None and kv_leaf is not None) else {}),
                precomputed_topk_by_layer=saved_topk_by_layer,
            )
            attn_out, _ = attention_layer_forward(
                lid,
                x_attn_leaf,
                pos_local_clamped,
                positions_full,
                self.weights,
                cfg,
                attn_bwd_shared,
                inv_freq=inv_freq,
                full_seq_len=full_len,
                rank=self.rank,
                world_size=self.world_size,
                lora_tensors=lora_dict,
                backend=self.backend,
                skip_kv_compress=True,
                monotonic_positions=True,
            )
            res_mid_live = mhc_post(attn_out, r_e_leaf, post_a, comb_a)
            del attn_out, post_a, comb_a
            bwd_attn_roots = [res_mid_live, pre_mid_live]
            bwd_attn_grads = [d_res_mid, d_pre_mid]
            del res_mid_live, pre_mid_live, d_res_mid, d_pre_mid
            torch.autograd.backward(bwd_attn_roots, bwd_attn_grads)
            del bwd_attn_roots, bwd_attn_grads
            assert x_attn_leaf.grad is not None and r_e_leaf.grad is not None
            dx_attn = x_attn_leaf.grad.detach()

            if kv_src is not None and kv_leaf is not None and kv_leaf.grad is not None:
                g_kv = kv_leaf.grad.detach().float()
                if kv_src in dkv_source_acc:
                    dkv_source_acc[kv_src].add_(g_kv)
                else:
                    dkv_source_acc[kv_src] = g_kv
            del attn_bwd_shared, kv_leaf
            if saved_topk_by_layer is not None and lid in cfg.index_source_layer_ids:
                saved_topk_by_layer.pop(lid, None)

            # Step D: KV compressor backward (ONLY on KV source layers; single all_reduce).
            if lid in cfg.kv_source_layer_ids:
                if lid in dkv_source_acc:
                    x_comp_leaf = x_attn_live.detach().requires_grad_(True)
                    kv_comp_live, _, _ = compute_compressed_kv_for_source(
                        lid,
                        x_comp_leaf,
                        positions_full,
                        self.weights,
                        cfg,
                        inv_freq=inv_freq,
                        full_seq_len=full_len,
                        rank=self.rank,
                        world_size=self.world_size,
                    )
                    dkv_total = dkv_source_acc.pop(lid).to(kv_comp_live.dtype)
                    torch.autograd.backward([kv_comp_live], [dkv_total])
                    assert x_comp_leaf.grad is not None
                    dx_attn = (dx_attn.float() + x_comp_leaf.grad.detach().float()).to(dx_attn.dtype)
                    del x_comp_leaf, kv_comp_live, dkv_total
                saved_kv_caches.pop(lid, None)

            # Step E: Backprop dx_attn through mhc_pre_lagged (pure local, 0 collectives).
            torch.autograd.backward([x_attn_live], [dx_attn])
            assert r_e_leaf.grad is not None and pre_in_leaf.grad is not None
            d_r_e_total = r_e_leaf.grad.detach()
            next_d_pre_mix = pre_in_leaf.grad.detach()
            del x_attn_live, x_attn_leaf, dx_attn, r_e_leaf, pre_in_leaf, r_e, pre_layer_in

            # Step F: EngramGate backward reusing `engram_kv_cached` (or recomputing locally from warm DiskRows; 0 collectives!).
            res_layer_in, engram_kv_cached = entry_box[0], entry_box[3]
            entry_box[0] = entry_box[3] = None
            if lid in cfg.engram_layer_ids:
                from .ops.engram import compute_engram_kv_sp, engram_gate_apply

                assert res_layer_in is not None
                if engram_kv_cached is None:
                    idx_i = cfg.engram_layer_ids.index(lid)
                    table_rows = cfg.engram_num_embeddings[idx_i]
                    shard_rows = math.ceil(table_rows / self.world_size)
                    e_start = min(table_rows, self.rank * shard_rows)
                    e_end = min(table_rows, e_start + shard_rows)
                    with torch.no_grad():
                        engram_kv_cached = compute_engram_kv_sp(
                            engram_hashes_full[lid],
                            t_local=res_layer_in.shape[0],
                            embed_weight_fp8=self.weights[f"layers.{lid}.engram.embed.weight"],
                            embed_scale_u8=self.weights[f"layers.{lid}.engram.embed.scale"],
                            wkv_weight=self.weights[f"layers.{lid}.engram.wkv.weight"],
                            wkv_scale=self.weights.get(f"layers.{lid}.engram.wkv.scale"),
                            shard_start=e_start,
                            shard_end=e_end,
                            rank=self.rank,
                            world_size=self.world_size,
                            backend=self.backend,
                        )
                res_eng_leaf = res_layer_in.detach().requires_grad_(True)
                r_eng_out = engram_gate_apply(
                    res_eng_leaf,
                    engram_kv_cached,
                    self.weights[f"layers.{lid}.engram.q_weight"],
                    self.weights[f"layers.{lid}.engram.k_weight"],
                    eps=cfg.rms_norm_eps,
                    token_mask=token_mask_local,
                    backend=self.backend,
                )
                torch.autograd.backward([r_eng_out], [d_r_e_total])
                assert res_eng_leaf.grad is not None
                next_d_residual = res_eng_leaf.grad.detach()
                del res_eng_leaf, r_eng_out, d_r_e_total, engram_kv_cached
                for suffix in ("weight", "scale"):
                    w_obj = self.weights.get(f"layers.{lid}.engram.embed.{suffix}")
                    if isinstance(w_obj, DiskRows):
                        w_obj.clear()
            else:
                next_d_residual = d_r_e_total
                del d_r_e_total, engram_kv_cached
            del res_layer_in
            g_box[0] = next_d_residual
            g_box[1] = next_d_pre_mix

        if full_layer_cache:
            for lid in range(cfg.num_hidden_layers - 1, -1, -1):
                entry_box = full_cache_entries[lid]
                assert entry_box is not None
                full_cache_entries[lid] = None
                _backward_one_layer(lid, entry_box, grad_box)
                del entry_box
        else:
            seg_store.start_backward_prefetch()
            for seg in range(num_segments - 1, -1, -1):
                l_start = seg * eff_seg_layers
                l_end = l_start + eff_seg_layers
                boundary = seg_store.pop(seg, device=device)

                # Entry list: [res_in_if_engram, pre_in, r_e, engram_kv, res_mid, pre_mid, y_routed].
                layer_entries: list[list[Any] | None] = []
                seg_fwd_shared: AttentionSharedState | None = AttentionSharedState(
                    kv_cache_by_source=saved_kv_caches,
                    precomputed_topk_by_layer=saved_topk_by_layer,
                )

                with torch.no_grad():
                    r_tmp, p_tmp = boundary[0], boundary[1]
                    del boundary
                    r_in_saved = p_in_saved = r_e_s = eng_kv_s = r_mid_s = p_mid_s = y_r_s = None
                    for lid in range(l_start, l_end):
                        r_in_saved = r_tmp.detach()
                        p_in_saved = p_tmp.detach()
                        if lid < l_end - 1:
                            assert seg_fwd_shared is not None
                            r_e_s, eng_kv_s, r_mid_s, p_mid_s = _run_engram_and_attn_with_shared(
                                lid, r_in_saved, p_in_saved, seg_fwd_shared, skip_kv_comp=True
                            )
                            x_f_ng, post_f_ng, comb_f_ng, p_tmp = mhc_pre_lagged(
                                r_mid_s,
                                p_mid_s,
                                self.weights[f"layers.{lid}.hc_ffn_fn"],
                                self.weights[f"layers.{lid}.hc_ffn_scale"],
                                self.weights[f"layers.{lid}.hc_ffn_base"],
                                self.weights[f"layers.{lid}.ffn_norm.weight"],
                                rms_eps=cfg.rms_norm_eps,
                                hc_eps=cfg.hc_eps,
                                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                                backend=self.backend,
                            )
                            p1_yr = phase1_y_routed[lid]
                            phase1_y_routed[lid] = None
                            if p1_yr is not None:
                                ffn_o_ng = moe_layer_forward(
                                    lid,
                                    x_f_ng,
                                    self.weights,
                                    cfg,
                                    rank=self.rank,
                                    world_size=self.world_size,
                                    chunk_tokens=self.moe_chunk_tokens,
                                    backend=self.backend,
                                    cached_routed_out=p1_yr,
                                )
                                y_r_s = p1_yr
                            else:
                                ffn_o_ng, y_r_s = moe_layer_forward(
                                    lid,
                                    x_f_ng,
                                    self.weights,
                                    cfg,
                                    rank=self.rank,
                                    world_size=self.world_size,
                                    chunk_tokens=self.moe_chunk_tokens,
                                    backend=self.backend,
                                    return_routed=True,
                                )
                            r_keep = r_in_saved if (lid in cfg.engram_layer_ids) else None
                            eng_keep = None if self._has_disk_engram else eng_kv_s
                            layer_entries.append([r_keep, p_in_saved, r_e_s, eng_keep, r_mid_s, p_mid_s, y_r_s])
                            r_tmp = mhc_post(ffn_o_ng, r_mid_s, post_f_ng, comb_f_ng)
                            del x_f_ng, post_f_ng, comb_f_ng, ffn_o_ng, p1_yr, r_keep, eng_keep
                        else:
                            top_yr = phase1_y_routed[lid]
                            phase1_y_routed[lid] = None
                            layer_entries.append([r_in_saved, p_in_saved, None, None, None, None, top_yr])
                            del top_yr
                    del r_tmp, p_tmp, r_in_saved, p_in_saved, r_e_s, eng_kv_s, r_mid_s, p_mid_s, y_r_s

                for idx_in_seg in range(l_end - l_start - 1, -1, -1):
                    lid = l_start + idx_in_seg
                    entry_box = layer_entries[idx_in_seg]
                    assert entry_box is not None
                    layer_entries[idx_in_seg] = None

                    if entry_box[4] is None:
                        assert seg_fwd_shared is not None and entry_box[0] is not None
                        with torch.no_grad():
                            r_e_top, eng_kv_top, res_mid_top, pre_mid_top = _run_engram_and_attn_with_shared(
                                lid, entry_box[0], entry_box[1], seg_fwd_shared, skip_kv_comp=True
                            )
                        entry_box[2] = None if (use_spill and lid in cfg.engram_layer_ids) else r_e_top
                        entry_box[3] = None if (self._has_disk_engram or use_spill) else eng_kv_top
                        entry_box[4] = res_mid_top
                        entry_box[5] = pre_mid_top
                        del r_e_top, eng_kv_top, res_mid_top, pre_mid_top
                        if lid not in cfg.engram_layer_ids:
                            entry_box[0] = None
                        seg_fwd_shared = None

                    _backward_one_layer(lid, entry_box, grad_box)
                    del entry_box
                layer_entries.clear()
                if use_spill and device.type == "cuda":
                    torch.cuda.empty_cache()
        grad_box.clear()

        return mean_nll.detach(), nll_sum, w_sum

    def forward_loss(
        self,
        input_ids: Any,
        loss_weights: Any,
        *,
        engram_hashes_by_layer: dict[int, Any] | None = None,
    ) -> tuple[Any, float, float]:
        """Compute exact next-token masked NLL loss for a sequence `(input_ids [T], loss_weights [T])`.

        Follows tinker-ai-skill shifting: position `t` predicts `input_ids[t + 1]` weighted by
        `loss_weights[t + 1]` for `t in 0 .. T - 2`.
        """
        full_len = int(input_ids.shape[0])
        if full_len < 2:
            raise ValueError(f"sequence must have >= 2 tokens for next-token loss, got {full_len}")

        input_ids, loss_weights, engram_hashes_by_layer = self._trim_trailing_exact_zero_loss(
            input_ids, loss_weights, engram_hashes_by_layer
        )

        try:
            hidden_local = self.forward_hidden(
                input_ids, engram_hashes_by_layer=engram_hashes_by_layer
            )
            lora_head = (
                self.lora.as_layer_dict().get("head.weight") if self.lora is not None else None
            )
            return sp_chunked_vocab_parallel_ce_loss(
                hidden_local,
                input_ids,
                loss_weights,
                self.weights["head.weight"],
                rank=self.rank,
                world_size=self.world_size,
                vocab_size=self.cfg.vocab_size,
                lora_head=lora_head,
                chunk_tokens=self.ce_chunk_tokens,
            )
        finally:
            if self._has_disk_engram:
                from .engram_disk import clear_disk_engram_caches

                clear_disk_engram_caches(self.weights)
