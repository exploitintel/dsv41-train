"""Distributed LoRA SFT trainer for DeepSeek-V4.1-Flash up to 256K context."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DeepSeekV41Config, TrainConfig, estimate_memory_gib
from .dataset import (
    LazyJsonlSplit,
    load_report,
    make_tinker_render_fn,
    verify_dataset_integrity,
)
from .fabric import DistContext, barrier
from .loader import (
    load_rank_weights,
    read_cgroup_swap_bytes,
    read_meminfo_gib,
    read_pswpin,
    read_pswpout,
)
from .model import DeepSeekV41Model, LoRAAdapter
from .peft_io import (
    export_peft_adapter,
    infer_base_model_name,
    load_training_checkpoint,
    save_training_checkpoint,
)


@dataclass(frozen=True)
class TokenRow:
    ids: list[int]
    loss_weights: list[float]
    group: str | None = None


@dataclass(frozen=True)
class ValEvalResult:
    primary_nll: float
    val_nll_example: float
    val_nll_token: float
    val_tokens: int
    val_loss_tokens: float
    val_nll_by_group: dict[str, float]
    val_rows_by_group: dict[str, int]


def linear_lr_for_step(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_steps: int = 0,
    schedule: str = "linear",
) -> float:
    """Compute learning rate for 0-indexed optimizer `step` (`linear`, `cosine`, or `constant`)."""
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return base_lr
    if schedule == "cosine":
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    # Default: linear decay (`lr * (1 - step / total_steps)`).
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return base_lr * max(0.0, 1.0 - progress)


def _validate_token_row(
    ids: list[int],
    weights: list[float],
    *,
    vocab_size: int | None,
    label: str,
    group: Any = None,
) -> TokenRow:
    if len(ids) < 2:
        raise ValueError(f"{label}: sequence length {len(ids)} < 2")
    if len(weights) != len(ids):
        raise ValueError(f"{label}: ids len {len(ids)} != loss_weights len {len(weights)}")
    for pos, w in enumerate(weights):
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"{label}: invalid loss_weight {w!r} at pos {pos} (must be finite and >= 0)")
    if vocab_size is not None:
        for pos, tid in enumerate(ids):
            if tid < 0 or tid >= vocab_size:
                raise ValueError(
                    f"{label}: token id {tid} at pos {pos} out of range [0, {vocab_size - 1}]"
                )
    clean_group = str(group).strip() if (group is not None and str(group).strip()) else None
    return TokenRow(ids=ids, loss_weights=weights, group=clean_group)


def _read_pretokenized_jsonl(
    path: Path,
    max_seq_len: int,
    *,
    vocab_size: int | None = None,
) -> list[TokenRow]:
    rows: list[TokenRow] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or "ids" not in obj:
                raise ValueError(f"{path}:{line_no}: expected JSON object with 'ids'")
            ids = [int(x) for x in obj["ids"][:max_seq_len]]
            if len(ids) < 2:
                continue
            raw_w = obj.get("loss_weights")
            if raw_w is None:
                weights = [0.0] + [1.0] * (len(ids) - 1)
            else:
                weights = [float(x) for x in raw_w[:max_seq_len]]
            rows.append(
                _validate_token_row(
                    ids,
                    weights,
                    vocab_size=vocab_size,
                    label=f"{path}:{line_no}",
                    group=obj.get("group"),
                )
            )
    return rows


def _compute_model_fingerprint(model_dir: Path, cfg: DeepSeekV41Config) -> str:
    h = hashlib.sha256()
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        h.update(index_path.read_bytes())
    else:
        h.update(
            json.dumps(
                {
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "n_routed_experts": cfg.n_routed_experts,
                },
                sort_keys=True,
            ).encode("utf-8")
        )
    return h.hexdigest()


class _Rank0RowSource:
    """Rank-0-only dataset source supporting both Tinker JSONL bundles and pre-tokenized JSONL."""

    def __init__(
        self,
        *,
        data_dir: Path | None,
        dataset_name: str | None,
        train_tokens_jsonl: Path | None,
        val_tokens_jsonl: Path | None,
        max_seq_len: int,
        vocab_size: int | None = None,
    ):
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self._render_fn = None
        self._train_lazy: LazyJsonlSplit | None = None
        self._val_lazy: LazyJsonlSplit | None = None
        self._train_mem: list[TokenRow] | None = None
        self._val_mem: list[TokenRow] | None = None

        if train_tokens_jsonl is not None:
            self._train_mem = _read_pretokenized_jsonl(
                train_tokens_jsonl, max_seq_len, vocab_size=vocab_size
            )
            self._val_mem = (
                _read_pretokenized_jsonl(val_tokens_jsonl, max_seq_len, vocab_size=vocab_size)
                if val_tokens_jsonl is not None
                else []
            )
            self.dataset_label = train_tokens_jsonl.name
            h = hashlib.sha256()
            h.update(f"pretok:max_seq_len={max_seq_len}:n={len(self._train_mem)}\n".encode("utf-8"))
            for r in self._train_mem:
                h.update(json.dumps([r.ids, r.loss_weights], separators=(",", ":")).encode("utf-8"))
                h.update(b"\n")
            self.dataset_fingerprint = h.hexdigest()
            all_lens = [len(r.ids) for r in self._train_mem] + [len(r.ids) for r in self._val_mem]
            self.max_admitted_seq_len = max(all_lens) if all_lens else max_seq_len
        elif data_dir is not None and dataset_name is not None:
            report = load_report(data_dir, dataset_name)
            self._render_fn, expected_rendering = make_tinker_render_fn(
                report.model, preserve_thinking=True
            )
            paths = verify_dataset_integrity(
                report, dataset_name, expected_rendering=expected_rendering
            )
            self._train_lazy = LazyJsonlSplit(paths["train"], shuffle=False)
            self._val_lazy = LazyJsonlSplit(paths["val"], shuffle=False)
            self.dataset_label = dataset_name
            h = hashlib.sha256()
            h.update(
                json.dumps(
                    {
                        "kind": "tinker_bundle",
                        "dataset_name": dataset_name,
                        "max_seq_len": max_seq_len,
                        "files_sha256": report.files_sha256,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            )
            self.dataset_fingerprint = h.hexdigest()
            self.max_admitted_seq_len = max_seq_len
        else:
            raise ValueError("provide either (data_dir + dataset_name) or train_tokens_jsonl")

    @property
    def num_train_rows(self) -> int:
        if self._train_mem is not None:
            return len(self._train_mem)
        assert self._train_lazy is not None
        return len(self._train_lazy)

    @property
    def num_val_rows(self) -> int:
        if self._val_mem is not None:
            return len(self._val_mem)
        return len(self._val_lazy) if self._val_lazy is not None else 0

    def train_order(self, epoch: int, seed: int) -> list[int]:
        import random

        order = list(range(self.num_train_rows))
        rng = random.Random(seed + epoch)
        rng.shuffle(order)
        return order

    def get_train_row(self, idx: int) -> TokenRow:
        if self._train_mem is not None:
            return self._train_mem[idx]
        assert self._train_lazy is not None and self._render_fn is not None
        obj = self._train_lazy.get_row(idx)
        ids, weights = self._render_fn(obj["messages"], obj.get("tools") or [])
        ids = [int(x) for x in ids[: self.max_seq_len]]
        weights = [float(x) for x in weights[: self.max_seq_len]]
        return _validate_token_row(
            ids,
            weights,
            vocab_size=self.vocab_size,
            label=f"train row {idx}",
            group=obj.get("group"),
        )

    def get_val_row(self, idx: int) -> TokenRow:
        if self._val_mem is not None:
            return self._val_mem[idx]
        assert self._val_lazy is not None and self._render_fn is not None
        obj = self._val_lazy.get_row(idx)
        ids, weights = self._render_fn(obj["messages"], obj.get("tools") or [])
        ids = [int(x) for x in ids[: self.max_seq_len]]
        weights = [float(x) for x in weights[: self.max_seq_len]]
        return _validate_token_row(
            ids,
            weights,
            vocab_size=self.vocab_size,
            label=f"val row {idx}",
            group=obj.get("group"),
        )


def _sync_all_ok(ctx: DistContext, ok: bool) -> bool:
    import torch
    import torch.distributed as dist

    if ctx.world_size <= 1 or not dist.is_initialized():
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=ctx.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() == 1)


def _broadcast_obj(ctx: DistContext, obj: Any) -> Any:
    import torch.distributed as dist

    if ctx.world_size <= 1 or not dist.is_initialized():
        return obj
    box = [obj] if ctx.rank == 0 else [None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write live rank-0 training progress for the monitoring UI."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except OSError:
        # Telemetry must never abort an active training run.
        pass


def _evaluate_val_details(
    ctx: DistContext,
    model: DeepSeekV41Model,
    source: _Rank0RowSource | None,
    num_val_rows: int,
    *,
    loss_weighting: str = "example",
    on_row: Callable[[int, int, int], None] | None = None,
) -> ValEvalResult | None:
    """Compute primary, example-weighted, token-weighted, and per-group validation NLL."""
    import torch

    if num_val_rows <= 0:
        return None
    total_nll = 0.0
    total_w = 0.0
    row_nll_sum = 0.0
    row_count = 0
    val_tokens = 0
    grp_nll_sum: dict[str, float] = {}
    grp_row_cnt: dict[str, int] = {}
    grp_tok_nll_sum: dict[str, float] = {}
    grp_tok_w_sum: dict[str, float] = {}

    with torch.no_grad():
        for i in range(num_val_rows):
            row: TokenRow | None = None
            row_err: str | None = None
            if ctx.rank == 0 and source is not None:
                try:
                    row = source.get_val_row(i)
                except Exception as exc:
                    row_err = f"{type(exc).__name__}: {exc}"
            row, row_err = _broadcast_obj(ctx, (row, row_err))
            if row_err is not None:
                raise RuntimeError(f"validation row read failed: {row_err}")
            assert row is not None
            if on_row is not None and ctx.rank == 0:
                try:
                    on_row(i, num_val_rows, len(row.ids))
                except Exception as exc:
                    print(f"warn: eval progress callback failed: {exc}", flush=True)
            val_tokens += len(row.ids)
            ids_t = torch.tensor(row.ids, dtype=torch.int64, device=ctx.device)
            w_t = torch.tensor(row.loss_weights, dtype=torch.float32, device=ctx.device)
            mean_nll, nll_sum, w_sum = model.forward_loss(ids_t, w_t)
            if w_sum > 0.0:
                r_nll = float(mean_nll.item())
                total_nll += nll_sum
                total_w += w_sum
                row_nll_sum += r_nll
                row_count += 1
                if row.group:
                    grp_nll_sum[row.group] = grp_nll_sum.get(row.group, 0.0) + r_nll
                    grp_row_cnt[row.group] = grp_row_cnt.get(row.group, 0) + 1
                    grp_tok_nll_sum[row.group] = grp_tok_nll_sum.get(row.group, 0.0) + nll_sum
                    grp_tok_w_sum[row.group] = grp_tok_w_sum.get(row.group, 0.0) + w_sum

    if row_count <= 0 or total_w <= 0.0:
        return None
    val_ex = row_nll_sum / float(row_count)
    val_tok = total_nll / total_w
    primary = val_ex if loss_weighting == "example" else val_tok
    if loss_weighting == "example":
        by_group = {g: round(grp_nll_sum[g] / float(grp_row_cnt[g]), 6) for g in sorted(grp_nll_sum)}
    else:
        by_group = {
            g: round(grp_tok_nll_sum[g] / grp_tok_w_sum[g], 6)
            for g in sorted(grp_tok_nll_sum)
            if grp_tok_w_sum[g] > 0.0
        }
    rows_by_group = {g: grp_row_cnt[g] for g in sorted(grp_row_cnt)}
    return ValEvalResult(
        primary_nll=primary,
        val_nll_example=val_ex,
        val_nll_token=val_tok,
        val_tokens=val_tokens,
        val_loss_tokens=total_w,
        val_nll_by_group=by_group,
        val_rows_by_group=rows_by_group,
    )


def _evaluate_val_nll(
    ctx: DistContext,
    model: DeepSeekV41Model,
    source: _Rank0RowSource | None,
    num_val_rows: int,
    *,
    loss_weighting: str = "example",
    on_row: Callable[[int, int, int], None] | None = None,
) -> float | None:
    """Compute validation NLL across all validation rows (per-example or token-weighted)."""
    res = _evaluate_val_details(
        ctx,
        model,
        source,
        num_val_rows,
        loss_weighting=loss_weighting,
        on_row=on_row,
    )
    return res.primary_nll if res is not None else None


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_sanitize_json_value(record), allow_nan=False) + "\n")
            f.flush()
    except OSError as exc:
        # Telemetry must never desynchronize rank 0 from peers mid-collective.
        print(f"warn: failed to append telemetry to {path}: {exc}", flush=True)


def run_training(
    ctx: DistContext,
    *,
    model_dir: str | Path,
    output_dir: str | Path,
    train_cfg: TrainConfig,
    data_dir: str | Path | None = None,
    dataset_name: str | None = None,
    train_tokens_jsonl: str | Path | None = None,
    val_tokens_jsonl: str | Path | None = None,
    resume_from: str | Path | None = None,
    backend: str = "sm121",
    warmup_steps: int = 0,
    eval_every: int = 20,
    save_every: int = 20,
    max_steps: int | None = None,
    allow_synthetic_engram: bool = False,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    check_memory_plan: bool = True,
) -> dict[str, Any]:
    """Run full distributed LoRA SFT training loop on `DeepSeek-V4.1-Flash`."""
    import torch

    cfg = DeepSeekV41Config.from_model_dir(model_dir)
    train_cfg.validate(cfg)
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be >= 1 when specified, got {max_steps}")

    # Rank 0 opens/verifies dataset BEFORE loading ~70 GiB of weights (fail-fast).
    source: _Rank0RowSource | None = None
    init_err: str | None = None
    num_train_rows = 0
    num_val_rows = 0
    dataset_label = ""
    dataset_fingerprint = ""
    model_fingerprint = _compute_model_fingerprint(Path(model_dir), cfg)
    if ctx.rank == 0:
        try:
            source = _Rank0RowSource(
                data_dir=Path(data_dir) if data_dir is not None else None,
                dataset_name=dataset_name,
                train_tokens_jsonl=Path(train_tokens_jsonl) if train_tokens_jsonl is not None else None,
                val_tokens_jsonl=Path(val_tokens_jsonl) if val_tokens_jsonl is not None else None,
                max_seq_len=train_cfg.max_seq_len,
                vocab_size=cfg.vocab_size,
            )
            num_train_rows = source.num_train_rows
            num_val_rows = source.num_val_rows
            dataset_label = source.dataset_label
            dataset_fingerprint = source.dataset_fingerprint
            if num_train_rows < 1:
                init_err = "train split has 0 valid rows"
            if init_err is None and check_memory_plan and cfg.num_hidden_layers == 40:
                plan_seq_len = min(train_cfg.max_seq_len, max(1, source.max_admitted_seq_len))
                est = estimate_memory_gib(cfg, train_cfg, seq_len=plan_seq_len)
                if not est.fits:
                    init_err = (
                        f"memory plan refused at seq_len={plan_seq_len}: total={est.total_gib:.2f} GiB, "
                        f"available={est.available_gib:.2f} GiB, headroom={est.headroom_gib:.2f} GiB (min 8.0 GiB)"
                    )
        except Exception as exc:
            init_err = f"{type(exc).__name__}: {exc}"

    init_info = _broadcast_obj(
        ctx, (num_train_rows, num_val_rows, dataset_label, dataset_fingerprint, init_err)
    )
    num_train_rows, num_val_rows, dataset_label, dataset_fingerprint, init_err = init_info
    if init_err is not None:
        raise RuntimeError(f"trainer initialization failed: {init_err}")

    # Ceiling division matches dataset.py:run_smoke_test and Tinker (includes partial final batch).
    steps_per_epoch = (num_train_rows + train_cfg.batch_size - 1) // train_cfg.batch_size
    schedule_total_steps = steps_per_epoch * train_cfg.epochs
    total_steps = min(schedule_total_steps, max_steps) if max_steps is not None else schedule_total_steps

    out_dir = Path(output_dir)
    if ctx.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    progress_path = out_dir / "progress.json"
    run_started_wall = time.time()
    recent_rows: list[dict[str, Any]] = []
    progress_state: dict[str, Any] = {
        "phase": "loading_weights",
        "dataset": dataset_label,
        "world_size": ctx.world_size,
        "backend": backend,
        "epochs": train_cfg.epochs,
        "batch_size": train_cfg.batch_size,
        "lora_rank": train_cfg.lora_rank,
        "lora_alpha": train_cfg.lora_alpha,
        "learning_rate_init": train_cfg.learning_rate,
        "lr_schedule": train_cfg.lr_schedule,
        "loss_weighting": train_cfg.loss_weighting,
        "num_train_rows": num_train_rows,
        "num_val_rows": num_val_rows,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "step": 0,
        "epoch": 0,
        "microbatch": 0,
        "microbatch_total": train_cfg.batch_size,
        "current_seq_len": 0,
        "current_loss_tokens": 0.0,
        "eval_row": 0,
        "eval_total_rows": num_val_rows,
        "cumulative_tokens": 0,
        "total_tokens_planned": None,
        "cumulative_loss_tokens": 0.0,
        "cumulative_rows_done": 0,
        "total_rows_planned": (
            (total_steps // steps_per_epoch) * num_train_rows
            + min(num_train_rows, (total_steps % steps_per_epoch) * train_cfg.batch_size)
        ),
        "tokens_per_s": 0.0,
        "train_eta_s": None,
        "eta_s": None,
        "started_at": run_started_wall,
        "updated_at": run_started_wall,
        "recent_rows": recent_rows,
    }

    def _publish_progress(**updates: Any) -> None:
        if ctx.rank != 0:
            return
        progress_state.update(updates)
        progress_state["updated_at"] = time.time()
        _write_progress(progress_path, progress_state)

    _publish_progress(phase="loading_weights")
    loaded = load_rank_weights(
        model_dir,
        ctx.rank,
        ctx.world_size,
        cfg,
        device=ctx.device,
        engram_on_disk=train_cfg.engram_on_disk,
    )
    barrier(ctx)
    _publish_progress(
        phase="initializing",
        load_elapsed_s=round(loaded.elapsed_s, 2),
        weights_gib_per_rank=round(loaded.total_gib, 3),
    )

    lora = LoRAAdapter(
        cfg,
        rank=train_cfg.lora_rank,
        alpha=train_cfg.lora_alpha,
        train_attn=train_cfg.train_attn,
        train_unembed=train_cfg.train_unembed,
        vp_rank=ctx.rank,
        vp_world_size=ctx.world_size,
        device=ctx.device,
        seed=train_cfg.seed,
    )
    master_params = [p.detach().float().clone().requires_grad_(True) for p in lora.parameters()]
    optim = torch.optim.AdamW(
        master_params,
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
        eps=train_cfg.adam_eps,
        weight_decay=train_cfg.weight_decay,
    )

    start_step = 0
    start_applied_updates = 0
    if resume_from is not None:
        load_err: Exception | None = None
        meta: dict[str, Any] = {}
        try:
            meta = load_training_checkpoint(
                resume_from,
                lora=lora,
                master_params=master_params,
                optim=optim,
                rank=ctx.rank,
                world_size=ctx.world_size,
                device=ctx.device,
                train_cfg=train_cfg,
                warmup_steps=warmup_steps,
                dataset_fingerprint=dataset_fingerprint,
                model_fingerprint=model_fingerprint,
            )
        except Exception as exc:
            load_err = exc

        if not _sync_all_ok(ctx, load_err is None):
            if load_err is not None:
                raise load_err
            raise RuntimeError(f"resume failed on rank {ctx.rank}: another rank failed to load {resume_from}")

        start_step = int(meta["step"])
        start_applied_updates = int(meta.get("applied_updates", start_step))
        local_gen = meta.get("generation")
        ref_step, ref_gen = _broadcast_obj(ctx, (start_step, local_gen))
        match_ok = (start_step == ref_step) and (local_gen == ref_gen)
        if not _sync_all_ok(ctx, match_ok):
            raise RuntimeError(
                f"cross-rank resume mismatch on rank {ctx.rank}: "
                f"local=(step={start_step}, gen={local_gen!r}) vs rank0=(step={ref_step}, gen={ref_gen!r})"
            )
        if start_step > total_steps:
            raise ValueError(
                f"resume checkpoint step={start_step} exceeds target total_steps={total_steps}; "
                "refusing to overwrite checkpoints/final"
            )
        barrier(ctx)

    model = DeepSeekV41Model(
        cfg,
        loaded.tensors,
        rank=ctx.rank,
        world_size=ctx.world_size,
        lora=lora,
        backend=backend,
        model_dir=model_dir,
        allow_synthetic_engram=allow_synthetic_engram,
        moe_chunk_tokens=train_cfg.moe_chunk_tokens,
        ce_chunk_tokens=train_cfg.ce_chunk_tokens,
        available_gib=train_cfg.available_gib_per_node,
    )

    # Optional W&B logging on rank 0 only.
    wb_run = None
    if ctx.rank == 0 and wandb_project:
        try:
            import wandb

            wb_run = wandb.init(
                project=wandb_project,
                name=wandb_run_name or out_dir.name,
                config={
                    "dataset": dataset_label,
                    "world_size": ctx.world_size,
                    "total_steps": total_steps,
                    "lora_rank": train_cfg.lora_rank,
                    "lora_alpha": train_cfg.lora_alpha,
                    "batch_size": train_cfg.batch_size,
                    "epochs": train_cfg.epochs,
                    "learning_rate": train_cfg.learning_rate,
                    "lr_schedule": train_cfg.lr_schedule,
                    "loss_weighting": train_cfg.loss_weighting,
                    "backend": backend,
                },
            )
        except Exception as exc:
            print(f"warn: W&B init disabled after error: {exc}", flush=True)
            wb_run = None

    # Build deterministic flat step schedule `(epoch, [row_indices])` on rank 0.
    schedule_batches: list[tuple[int, list[int]]] = []
    total_tokens_planned: int | None = None
    prior_tokens_done = 0
    prior_loss_tokens_done = 0.0
    val_tokens_total: int | None = None
    if ctx.rank == 0 and source is not None:
        for ep in range(train_cfg.epochs):
            order = source.train_order(epoch=ep, seed=train_cfg.seed)
            for s in range(steps_per_epoch):
                batch_idxs = order[s * train_cfg.batch_size : (s + 1) * train_cfg.batch_size]
                schedule_batches.append((ep, batch_idxs))
        schedule_batches = schedule_batches[:total_steps]
        if source._train_mem is not None:
            tmem = source._train_mem
            step_toks = [
                sum(
                    len(tmem[i].ids)
                    for i in b_idxs
                    if any(w > 0.0 for w in tmem[i].loss_weights[1:])
                )
                for _, b_idxs in schedule_batches
            ]
            step_loss_toks = [
                sum(
                    sum(float(w) for w in tmem[i].loss_weights[1:] if w > 0.0)
                    for i in b_idxs
                )
                for _, b_idxs in schedule_batches
            ]
            total_tokens_planned = sum(step_toks)
            prior_tokens_done = sum(step_toks[:start_step])
            prior_loss_tokens_done = sum(step_loss_toks[:start_step])
        if source._val_mem is not None and source._val_mem:
            val_tokens_total = sum(len(r.ids) for r in source._val_mem)

    def _count_remaining_evals(first_step_num: int) -> int:
        if num_val_rows <= 0 or first_step_num > total_steps:
            return 0
        return sum(
            1
            for s in range(first_step_num, total_steps + 1)
            if (eval_every > 0 and s % eval_every == 0) or s == total_steps
        )

    # Step-0 validation baseline (only on fresh runs).
    step0_val_nll: float | None = None
    step0_val_res: ValEvalResult | None = None
    last_eval_s: float | None = None
    last_val_by_group: dict[str, float] | None = None
    if start_step == 0 and num_val_rows > 0:
        t_eval0 = time.monotonic()
        _publish_progress(
            phase="eval_step0",
            step=0,
            eval_row=0,
            eval_total_rows=num_val_rows,
            total_tokens_planned=total_tokens_planned,
        )
        step0_val_res = _evaluate_val_details(
            ctx,
            model,
            source,
            num_val_rows,
            loss_weighting=train_cfg.loss_weighting,
            on_row=lambda i, n, sl: _publish_progress(
                phase="eval_step0", step=0, eval_row=i + 1, eval_total_rows=n, current_seq_len=sl
            ),
        )
        last_eval_s = time.monotonic() - t_eval0
        if step0_val_res is not None:
            step0_val_nll = step0_val_res.primary_nll
            val_tokens_total = step0_val_res.val_tokens
            if step0_val_res.val_nll_by_group:
                last_val_by_group = step0_val_res.val_nll_by_group
        if ctx.rank == 0 and step0_val_res is not None and step0_val_nll is not None:
            rec0: dict[str, Any] = {
                "step": 0,
                "epoch": 0,
                "test/nll": round(step0_val_nll, 6),
                "val_nll_example": round(step0_val_res.val_nll_example, 6),
                "val_nll_token": round(step0_val_res.val_nll_token, 6),
                "eval_s": round(last_eval_s, 3),
            }
            if step0_val_res.val_nll_by_group:
                rec0["val_nll_by_group"] = step0_val_res.val_nll_by_group
                rec0["val_rows_by_group"] = step0_val_res.val_rows_by_group
            _append_jsonl(metrics_path, rec0)
            print(f"[step 0/{total_steps}] val_nll={step0_val_nll:.6f}", flush=True)
            if wb_run is not None:
                try:
                    wb_run.log(rec0, step=0)
                except Exception as exc:
                    print(f"warn: W&B log failed at step 0: {exc}", flush=True)

    last_train_nll = 0.0
    last_val_nll = step0_val_nll
    skipped_steps = 0
    applied_updates = start_applied_updates
    cumulative_tokens = prior_tokens_done
    session_tokens_done = 0
    cumulative_loss_tokens = prior_loss_tokens_done
    total_rows_planned = (
        sum(len(b_idxs) for _, b_idxs in schedule_batches[:total_steps])
        if (ctx.rank == 0 and schedule_batches)
        else (
            (total_steps // steps_per_epoch) * num_train_rows
            + min(num_train_rows, (total_steps % steps_per_epoch) * train_cfg.batch_size)
        )
    )
    cumulative_rows_done = (
        sum(len(b_idxs) for _, b_idxs in schedule_batches[:start_step])
        if (ctx.rank == 0 and schedule_batches)
        else min(total_rows_planned, start_step * train_cfg.batch_size)
    )
    session_rows_done = 0
    cumulative_train_s = 0.0

    def _compute_eta_pair(first_eval_step: int) -> tuple[float | None, float | None]:
        if session_tokens_done <= 0:
            return None, None
        tps = session_tokens_done / max(cumulative_train_s, 1e-6)
        if tps <= 0.0:
            return None, None
        t_eta: float | None = None
        if total_tokens_planned is not None:
            t_eta = max(0, total_tokens_planned - cumulative_tokens) / tps
        elif session_rows_done > 0:
            t_eta = (cumulative_train_s / session_rows_done) * max(
                0, total_rows_planned - cumulative_rows_done
            )
        if t_eta is None:
            return None, None
        rem_ev = _count_remaining_evals(first_eval_step)
        pev_s = (
            last_eval_s
            if last_eval_s is not None
            else ((val_tokens_total / (2.5 * tps)) if val_tokens_total is not None else 0.0)
        )
        return t_eta, t_eta + rem_ev * pev_s

    _publish_progress(
        phase="training",
        step=start_step,
        epoch=start_step // steps_per_epoch,
        cumulative_tokens=cumulative_tokens,
        cumulative_loss_tokens=round(cumulative_loss_tokens, 1),
        total_tokens_planned=total_tokens_planned,
        cumulative_rows_done=cumulative_rows_done,
        total_rows_planned=total_rows_planned,
        last_val_nll=round(step0_val_nll, 6) if step0_val_nll is not None else None,
        last_val_by_group=last_val_by_group,
    )
    t_train_start = time.monotonic()

    for step_idx in range(start_step, total_steps):
        t_step = time.monotonic()
        pswpin_before = read_pswpin()
        pswpout_before = read_pswpout()
        if ctx.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        lr = linear_lr_for_step(
            step_idx,
            schedule_total_steps,
            train_cfg.learning_rate,
            warmup_steps=warmup_steps,
            schedule=train_cfg.lr_schedule,
        )
        for pg in optim.param_groups:
            pg["lr"] = lr

        # Rank 0 materializes the microbatch rows and broadcasts to all ranks (coordinating I/O errors).
        epoch_num = step_idx // steps_per_epoch
        batch_rows: list[TokenRow] | None = None
        batch_err: str | None = None
        if ctx.rank == 0 and source is not None:
            try:
                epoch_num, row_idxs = schedule_batches[step_idx]
                batch_rows = [source.get_train_row(i) for i in row_idxs]
            except Exception as exc:
                batch_err = f"{type(exc).__name__}: {exc}"
        batch_rows, batch_err = _broadcast_obj(ctx, (batch_rows, batch_err))
        if batch_err is not None:
            raise RuntimeError(f"train batch read failed at step {step_idx + 1}: {batch_err}")
        assert batch_rows is not None

        # Loss weighting across microbatches in this step:
        # - "example" (default): each active row has equal weight 1 / active_rows.
        # - "token": exact token-weighted NLL across the batch (loss_scale = rw_sum / total_w_step).
        row_weights = [sum(float(w) for w in r.loss_weights[1:] if w > 0.0) for r in batch_rows]
        total_w_step = sum(row_weights)
        active_rows = sum(1 for w in row_weights if w > 0.0)
        total_tokens_step = sum(len(r.ids) for r, rw in zip(batch_rows, row_weights) if rw > 0.0)

        lora.zero_grad()
        step_nll_sum = 0.0
        step_w_sum = 0.0
        step_row_nll_sum = 0.0
        step_active_rows = 0
        step_loss_finite = True

        if total_w_step <= 0.0 or active_rows <= 0:
            # Skip full 40-layer forward+backward when every row in the step has zero loss weight.
            global_norm = 0.0
            skipped = True
            skipped_steps += 1
            if ctx.rank == 0:
                cumulative_rows_done += len(batch_rows)
                session_rows_done += len(batch_rows)
                _publish_progress(
                    phase="training",
                    step=step_idx + 1,
                    epoch=epoch_num,
                    cumulative_rows_done=cumulative_rows_done,
                )
        else:
            for mb_idx, (r, rw_sum) in enumerate(zip(batch_rows, row_weights)):
                if rw_sum <= 0.0:
                    if ctx.rank == 0:
                        cumulative_rows_done += 1
                        session_rows_done += 1
                        _publish_progress(
                            phase="training",
                            step=step_idx + 1,
                            epoch=epoch_num,
                            cumulative_rows_done=cumulative_rows_done,
                        )
                    continue
                t_row = time.monotonic()
                _publish_progress(
                    phase="training",
                    step=step_idx + 1,
                    epoch=epoch_num,
                    learning_rate=lr,
                    microbatch=mb_idx + 1,
                    microbatch_total=len(batch_rows),
                    current_seq_len=len(r.ids),
                    current_loss_tokens=rw_sum,
                )
                loss_scale = (1.0 / float(active_rows)) if train_cfg.loss_weighting == "example" else (rw_sum / total_w_step)
                ids_t = torch.tensor(r.ids, dtype=torch.int64, device=ctx.device)
                w_t = torch.tensor(r.loss_weights, dtype=torch.float32, device=ctx.device)
                mean_nll, nll_sum, w_sum = model.forward_backward_loss(
                    ids_t,
                    w_t,
                    checkpoint_segment_layers=train_cfg.checkpoint_segment_layers,
                    adaptive_checkpointing=train_cfg.adaptive_checkpointing,
                    loss_scale=loss_scale,
                    spill_boundaries=train_cfg.spill_boundaries,
                )
                row_s = time.monotonic() - t_row
                row_nll_val = float(mean_nll.item())
                if not bool(torch.isfinite(mean_nll).item()):
                    step_loss_finite = False
                step_nll_sum += nll_sum
                step_w_sum += w_sum
                step_row_nll_sum += row_nll_val
                step_active_rows += 1
                if ctx.rank == 0:
                    cumulative_tokens += len(r.ids)
                    session_tokens_done += len(r.ids)
                    cumulative_loss_tokens += w_sum
                    cumulative_rows_done += 1
                    session_rows_done += 1
                    cumulative_train_s += row_s
                    tok_per_s = session_tokens_done / max(cumulative_train_s, 1e-6)
                    train_eta_s, eta_s = _compute_eta_pair(step_idx + 1)
                    recent_rows.append(
                        {
                            "step": step_idx + 1,
                            "epoch": epoch_num,
                            "mb": mb_idx + 1,
                            "mb_total": len(batch_rows),
                            "seq_len": len(r.ids),
                            "loss_tokens": round(w_sum, 1),
                            "row_nll": round(row_nll_val, 5) if math.isfinite(row_nll_val) else None,
                            "row_s": round(row_s, 2),
                            "tok_s": round(len(r.ids) / max(row_s, 1e-6), 1),
                            "ts": time.time(),
                        }
                    )
                    if len(recent_rows) > 30:
                        del recent_rows[:-30]
                    _publish_progress(
                        cumulative_tokens=cumulative_tokens,
                        cumulative_loss_tokens=round(cumulative_loss_tokens, 1),
                        cumulative_rows_done=cumulative_rows_done,
                        tokens_per_s=round(tok_per_s, 1),
                        train_eta_s=round(train_eta_s, 1) if train_eta_s is not None else None,
                        eta_s=round(eta_s, 1) if eta_s is not None else None,
                    )

            lora.sync_grads(ctx.world_size)
            global_norm, missing_grads, non_finite_grads = lora.copy_and_clip_grads_to_master(
                master_params,
                world_size=ctx.world_size,
                max_grad_norm=train_cfg.max_grad_norm,
            )

            # Synchronize step_loss_finite across ALL ranks (not just rank 0) via MIN all_reduce.
            import torch.distributed as dist

            if ctx.world_size > 1 and dist.is_initialized():
                loss_flag = torch.tensor(
                    [1 if step_loss_finite else 0], dtype=torch.int32, device=ctx.device
                )
                dist.all_reduce(loss_flag, op=dist.ReduceOp.MIN)
                loss_ok_all = bool(loss_flag.item() == 1)
            else:
                loss_ok_all = step_loss_finite
            skipped = not (loss_ok_all and missing_grads == 0 and non_finite_grads == 0)
            if not skipped:
                optim.step()
                applied_updates += 1
                with torch.no_grad():
                    for mp, lp in zip(master_params, lora.parameters()):
                        lp.copy_(mp.to(lp.dtype))
            else:
                skipped_steps += 1

        step_num = step_idx + 1
        if train_cfg.loss_weighting == "example":
            train_mean_nll = (step_row_nll_sum / float(step_active_rows)) if step_active_rows > 0 else 0.0
        else:
            train_mean_nll = (step_nll_sum / step_w_sum) if step_w_sum > 0.0 else 0.0
        last_train_nll = train_mean_nll

        train_step_s = time.monotonic() - t_step
        eval_s: float | None = None
        val_nll: float | None = None
        val_res: ValEvalResult | None = None
        should_eval = num_val_rows > 0 and (
            (eval_every > 0 and step_num % eval_every == 0) or step_num == total_steps
        )
        if should_eval:
            t_eval = time.monotonic()
            _publish_progress(phase="eval", step=step_num, eval_row=0, eval_total_rows=num_val_rows)
            val_res = _evaluate_val_details(
                ctx,
                model,
                source,
                num_val_rows,
                loss_weighting=train_cfg.loss_weighting,
                on_row=lambda i, n, sl: _publish_progress(
                    phase="eval", step=step_num, eval_row=i + 1, eval_total_rows=n, current_seq_len=sl
                ),
            )
            eval_s = time.monotonic() - t_eval
            last_eval_s = eval_s
            if val_res is not None:
                val_nll = val_res.primary_nll
                val_tokens_total = val_res.val_tokens
                if val_res.val_nll_by_group:
                    last_val_by_group = val_res.val_nll_by_group
            last_val_nll = val_nll

        barrier(ctx)
        step_s = time.monotonic() - t_step
        pswpin_after = read_pswpin()
        pswpout_after = read_pswpout()
        pswpin_delta = (
            None if (pswpin_before is None or pswpin_after is None) else pswpin_after - pswpin_before
        )
        pswpout_delta = (
            None if (pswpout_before is None or pswpout_after is None) else pswpout_after - pswpout_before
        )
        cgroup_swap_bytes = read_cgroup_swap_bytes()
        peak_mem_gib = 0.0
        if ctx.device.startswith("cuda") and torch.cuda.is_available():
            peak_mem_gib = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
        else:
            mem = read_meminfo_gib()
            peak_mem_gib = mem.get("MemTotal", 0.0) - mem.get("MemAvailable", 0.0)
        import torch.distributed as dist

        if ctx.world_size > 1 and dist.is_initialized():
            pm_t = torch.tensor([peak_mem_gib], dtype=torch.float64, device=ctx.device)
            dist.all_reduce(pm_t, op=dist.ReduceOp.MAX)
            peak_mem_gib = float(pm_t.item())

        if ctx.rank == 0:
            rec: dict[str, Any] = {
                "step": step_num,
                "epoch": epoch_num,
                "train_mean_nll": round(train_mean_nll, 6),
                "learning_rate": lr,
                "grad_norm": round(global_norm, 6),
                "tokens": total_tokens_step,
                "loss_tokens": step_w_sum,
                "train_step_s": round(train_step_s, 3),
                "step_s": round(step_s, 3),
                "peak_mem_gib": round(peak_mem_gib, 3),
                "peak_mem_is_cluster_max": True,
                "pswpin_delta": pswpin_delta,
                "pswpout_delta": pswpout_delta,
                "cgroup_swap_bytes": cgroup_swap_bytes,
                "skipped_step": skipped,
            }
            if eval_s is not None:
                rec["eval_s"] = round(eval_s, 3)
            if val_nll is not None:
                rec["test/nll"] = round(val_nll, 6)
            if val_res is not None:
                rec["val_nll_example"] = round(val_res.val_nll_example, 6)
                rec["val_nll_token"] = round(val_res.val_nll_token, 6)
                if val_res.val_nll_by_group:
                    rec["val_nll_by_group"] = val_res.val_nll_by_group
                    rec["val_rows_by_group"] = val_res.val_rows_by_group
            _append_jsonl(metrics_path, rec)
            val_str = f" val_nll={val_nll:.6f}" if val_nll is not None else ""
            print(
                f"[step {step_num}/{total_steps} ep={epoch_num}] train_nll={train_mean_nll:.6f}{val_str} "
                f"lr={lr:.2e} gnorm={global_norm:.4f} tok={total_tokens_step} "
                f"step_s={step_s:.1f} peak_gib={peak_mem_gib:.2f}",
                flush=True,
            )
            post_step_train_eta, post_step_eta = _compute_eta_pair(step_num + 1)
            _publish_progress(
                phase="training",
                step=step_num,
                epoch=epoch_num,
                last_train_nll=round(train_mean_nll, 6),
                last_val_nll=round(last_val_nll, 6) if last_val_nll is not None else None,
                last_val_by_group=last_val_by_group,
                last_grad_norm=round(global_norm, 6),
                last_peak_mem_gib=round(peak_mem_gib, 3),
                last_step_s=round(step_s, 2),
                learning_rate=lr,
                train_eta_s=round(post_step_train_eta, 1) if post_step_train_eta is not None else None,
                eta_s=round(post_step_eta, 1) if post_step_eta is not None else None,
            )
            if wb_run is not None:
                try:
                    wb_run.log(rec, step=step_num)
                except Exception as exc:
                    print(f"warn: W&B log failed at step {step_num}: {exc}", flush=True)

        should_save = save_every > 0 and step_num % save_every == 0 and step_num < total_steps
        if should_save:
            _publish_progress(phase="checkpointing", step=step_num)
            ckpt_gen = _broadcast_obj(ctx, uuid.uuid4().hex)
            save_training_checkpoint(
                out_dir / "checkpoints" / f"step-{step_num:06d}",
                step=step_num,
                epoch=epoch_num,
                row_cursor=(step_num % steps_per_epoch) * train_cfg.batch_size,
                total_steps=schedule_total_steps,
                lora=lora,
                master_params=master_params,
                optim=optim,
                train_cfg=train_cfg,
                rank=ctx.rank,
                world_size=ctx.world_size,
                base_model_name=infer_base_model_name(model_dir),
                generation=ckpt_gen,
                applied_updates=applied_updates,
                warmup_steps=warmup_steps,
                dataset_fingerprint=dataset_fingerprint,
                model_fingerprint=model_fingerprint,
                sync_before_publish=lambda ok: _sync_all_ok(ctx, ok),
            )
            barrier(ctx)

    # Refuse to declare success when training ran steps but zero valid optimizer updates were applied.
    if total_steps > start_step and applied_updates <= start_applied_updates:
        raise RuntimeError(
            f"training executed {total_steps - start_step} step(s) with 0 valid optimizer updates "
            f"(skipped_steps={skipped_steps})"
        )

    # Export final PEFT adapter + resumable final checkpoint (or publish to new destination on
    # already-complete resume). Compute `need_final_save` collectively so node-local `/runs`
    # never causes rank 0 and non-zero ranks to take divergent collective branches.
    final_dir = out_dir / "checkpoints" / "final"
    same_as_resume = (
        resume_from is not None and Path(resume_from).resolve() == final_dir.resolve()
    )
    local_final_ready = same_as_resume or (
        (final_dir / "step.json").is_file()
        and (final_dir / f"trainer_state_rank{ctx.rank}.pt").is_file()
        and (ctx.rank != 0 or (final_dir / "adapter_model.safetensors").is_file())
    )
    all_final_ready = _sync_all_ok(ctx, local_final_ready)
    need_final_save = (start_step < total_steps) or (not all_final_ready)
    if need_final_save:
        final_epoch = total_steps // steps_per_epoch
        final_cursor = (total_steps % steps_per_epoch) * train_cfg.batch_size
        final_gen = _broadcast_obj(ctx, uuid.uuid4().hex)
        save_training_checkpoint(
            final_dir,
            step=total_steps,
            epoch=final_epoch,
            row_cursor=final_cursor,
            total_steps=schedule_total_steps,
            lora=lora,
            master_params=master_params,
            optim=optim,
            train_cfg=train_cfg,
            rank=ctx.rank,
            world_size=ctx.world_size,
            base_model_name=infer_base_model_name(model_dir),
            generation=final_gen,
            applied_updates=applied_updates,
            warmup_steps=warmup_steps,
            dataset_fingerprint=dataset_fingerprint,
            model_fingerprint=model_fingerprint,
            sync_before_publish=lambda ok: _sync_all_ok(ctx, ok),
        )
        barrier(ctx)

    if wb_run is not None:
        try:
            wb_run.finish()
        except Exception as exc:
            print(f"warn: W&B finish failed: {exc}", flush=True)

    total_elapsed = time.monotonic() - t_train_start
    wall_elapsed = max(0.0, time.time() - run_started_wall)
    _publish_progress(
        phase="done",
        step=total_steps,
        train_eta_s=0.0,
        eta_s=0.0,
        elapsed_s=round(total_elapsed, 2),
        total_elapsed_s=round(wall_elapsed, 2),
        final_adapter_dir=str(final_dir),
    )
    del model, lora, optim, master_params, loaded
    return {
        "status": "completed",
        "rank": ctx.rank,
        "world_size": ctx.world_size,
        "dataset": dataset_label,
        "start_step": start_step,
        "total_steps": total_steps,
        "applied_updates": applied_updates,
        "skipped_steps": skipped_steps,
        "final_train_mean_nll": round(last_train_nll, 6),
        "step0_val_nll": round(step0_val_nll, 6) if step0_val_nll is not None else None,
        "final_val_nll": round(last_val_nll, 6) if last_val_nll is not None else None,
        "final_val_by_group": last_val_by_group,
        "final_adapter_dir": str(final_dir),
        "metrics_jsonl": str(metrics_path),
        "elapsed_s": round(total_elapsed, 2),
    }
