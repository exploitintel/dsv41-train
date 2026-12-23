"""CLI entry point for dsv41-train: plan, prepare-dataset, check-dataset, tokenize, smoke-test, Gates 0-3, train, and merge."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import DeepSeekV41Config, TrainConfig, estimate_memory_gib
from .dataset import (
    load_report,
    make_deepseek_v41_row_encoder,
    make_tinker_render_fn,
    run_smoke_test,
    tokenize_chat_jsonl,
)
from .dataset_tools import (
    DEFAULT_PREPARE_MODEL,
    check_dataset,
    inspect_dataset_row,
    prepare_dataset,
    render_row_mask_preview,
)
from .fabric import barrier, destroy_distributed, init_distributed, run_fabric_gate
from .gate1 import run_gate1
from .gate2 import run_gate2
from .gate3 import run_gate3
from .loader import build_load_plan, load_rank_weights
from .peft_io import infer_base_model_name
from .sharding import lora_target_map
from .trainer import run_training


def _cmd_plan(args: argparse.Namespace) -> int:
    model_cfg = (
        DeepSeekV41Config.from_model_dir(args.model_dir)
        if args.model_dir
        else DeepSeekV41Config()
    )
    train_cfg = TrainConfig(
        world_size=args.world_size,
        max_seq_len=args.max_seq_len,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        batch_size=args.batch_size,
        epochs=args.epochs,
        checkpoint_segment_layers=args.checkpoint_segment_layers,
        available_gib_per_node=args.available_gib,
    )
    est = estimate_memory_gib(model_cfg, train_cfg, seq_len=args.seq_len)
    targets = lora_target_map(
        model_cfg, train_attn=train_cfg.train_attn, train_unembed=train_cfg.train_unembed
    )
    out = {
        "model": infer_base_model_name(args.model_dir),
        "lora_target_tensors": len(targets),
        "lora_adapter_tensors": 2 * len(targets),
        "memory_plan": est.to_dict(),
    }
    if args.model_dir and (Path(args.model_dir) / "model.safetensors.index.json").is_file():
        lp = build_load_plan(args.model_dir, rank=0, world_size=args.world_size, cfg=model_cfg)
        out["rank0_load_plan"] = {
            "total_index_keys": lp.total_index_keys,
            "loaded_keys": lp.loaded_keys,
            "shards_touched": len(lp.by_shard),
            "policy_counts": lp.policy_counts,
        }
    print(json.dumps(out, indent=2))
    return 0 if est.fits else 2


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    report = load_report(args.data_dir, args.name)
    render_fn = None
    expected_rendering = None
    if args.render:
        if report.rendering.get("renderer_class") == "DeepseekV41Tokenizer":
            if args.model_dir is None:
                print(
                    "error: smoke-test --render on a DeepseekV41Tokenizer bundle requires --model-dir",
                    file=sys.stderr,
                )
                return 2
            enc_row = make_deepseek_v41_row_encoder(
                args.model_dir,
                thinking_mode=str(report.rendering.get("thinking_mode") or "thinking"),
                train_on=str(report.rendering.get("train_on") or "all-assistant"),
            )
            render_fn = lambda messages, tools: enc_row({"messages": messages, "tools": tools})
        else:
            render_fn, expected_rendering = make_tinker_render_fn(
                report.model, preserve_thinking=True
            )
    summary = run_smoke_test(
        args.data_dir,
        args.name,
        batch_size=args.batch_size,
        epochs=args.epochs,
        render_fn=render_fn,
        expected_rendering=expected_rendering,
    )
    # Include memory plan sized to max observed row length (or report.max_len when unrendered).
    peak_seq = report.max_len
    if args.render:
        peak_seq = max(
            summary["splits"]["train"]["length_percentiles"]["max"],
            summary["splits"]["val"]["length_percentiles"]["max"],
        )
    est = estimate_memory_gib(
        DeepSeekV41Config(),
        TrainConfig(world_size=args.world_size, max_seq_len=report.max_len),
        seq_len=max(1, peak_seq),
    )
    summary["memory_plan"] = est.to_dict()
    print(json.dumps(summary, indent=2))
    if not est.fits:
        print("SMOKE TEST MEMORY PLAN REFUSED", file=sys.stderr)
        return 2
    print("SMOKE TEST OK")
    return 0


def _parse_csv_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {part.strip() for part in raw.split(",") if part.strip()}


def _cmd_check_dataset(args: argparse.Namespace) -> int:
    if args.inspect_row is not None and args.inspect_split == "val" and args.val_jsonl is None:
        print("error: --inspect-split val requires --val-jsonl", file=sys.stderr)
        return 2
    try:
        summary = check_dataset(
            args.train_jsonl,
            args.val_jsonl,
            max_seq_len=args.max_seq_len,
            model_dir=args.model_dir,
            thinking_mode=args.thinking_mode,
            train_on=args.train_on,
            holdout_groups=_parse_csv_set(args.holdout_groups),
            allow_private_ips=args.allow_private_ips,
            allow_secrets=args.allow_secrets,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    if args.inspect_row is not None:
        target_path = args.val_jsonl if args.inspect_split == "val" else args.train_jsonl
        assert target_path is not None
        try:
            row_info = inspect_dataset_row(
                target_path,
                args.inspect_row,
                split=args.inspect_split,
                model_dir=args.model_dir,
                thinking_mode=args.thinking_mode,
                train_on=args.train_on,
                max_seq_len=args.max_seq_len,
                allow_private_ips=args.allow_private_ips,
                allow_secrets=args.allow_secrets,
            )
        except (IndexError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        use_color = (not args.no_color) and ("NO_COLOR" not in os.environ) and sys.stdout.isatty()
        print()
        print(
            render_row_mask_preview(
                row_info, color=use_color, max_chars=args.max_inspect_chars
            )
        )
    return 0 if summary["status"] == "PASS" else 2


def _cmd_prepare_dataset(args: argparse.Namespace) -> int:
    summary = prepare_dataset(
        args.input_jsonl,
        output_dir=args.output_dir,
        name=args.name,
        anchors_jsonl=args.anchors_jsonl,
        max_seq_len=args.max_seq_len,
        chunk_tokens=args.chunk_tokens,
        val_ratio=args.val_ratio,
        seed=args.seed,
        holdout_groups=_parse_csv_set(args.holdout_groups),
        model_dir=args.model_dir,
        model_name=args.model_name,
        thinking_mode=args.thinking_mode,
        train_on=args.train_on,
        overlong=args.overlong,
        allow_private_ips=args.allow_private_ips,
        allow_secrets=args.allow_secrets,
        tokenize=args.tokenize,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_tokenize(args: argparse.Namespace) -> int:
    summary = tokenize_chat_jsonl(
        args.input_jsonl,
        args.output_jsonl,
        model_dir=args.model_dir,
        thinking_mode=args.thinking_mode,
        drop_thinking=args.drop_prior_thinking,
        reasoning_effort=args.reasoning_effort,
        train_on=args.train_on,
        max_seq_len=args.max_seq_len,
        overlong=args.overlong,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_gate0(args: argparse.Namespace) -> int:
    ctx = init_distributed(device=args.device, timeout_s=args.timeout_s)
    try:
        model_cfg = DeepSeekV41Config.from_model_dir(args.model_dir)
        model_cfg.validate_ep_alignment(ctx.world_size)
        fabric_res = run_fabric_gate(
            ctx,
            allreduce_mb=args.allreduce_mb,
            alltoall_tokens=args.alltoall_tokens,
            hidden_size=model_cfg.hidden_size,
            iters=args.iters,
        )
        load_res = None
        verdict = "pass"
        failures: list[str] = []
        if not args.skip_load:
            loaded = load_rank_weights(
                args.model_dir,
                ctx.rank,
                ctx.world_size,
                model_cfg,
                device=ctx.device,
            )
            load_res = loaded.summary()
            if loaded.total_gib > args.max_load_gib:
                verdict = "fail"
                failures.append(
                    f"loaded {loaded.total_gib:.2f} GiB > max_load_gib {args.max_load_gib:.2f}"
                )
            if ctx.device.startswith("cuda") and loaded.cuda_reserved_gib > args.max_load_gib:
                verdict = "fail"
                failures.append(
                    f"cuda_reserved {loaded.cuda_reserved_gib:.2f} GiB > max_load_gib {args.max_load_gib:.2f}"
                )
            avail_after = loaded.mem_after_gib.get("MemAvailable")
            if avail_after is not None and avail_after < args.min_avail_after_gib:
                verdict = "fail"
                failures.append(
                    f"MemAvailable after load {avail_after:.2f} GiB < min_avail_after_gib {args.min_avail_after_gib:.2f}"
                )
            if loaded.cgroup_swap_bytes is not None and loaded.cgroup_swap_bytes > 0:
                verdict = "fail"
                failures.append(f"cgroup_swap_bytes={loaded.cgroup_swap_bytes} > 0")
            if loaded.pswpout_delta is not None and loaded.pswpout_delta > 256:
                verdict = "fail"
                failures.append(f"pswpout_delta={loaded.pswpout_delta} > 256")
            if loaded.pswpin_delta is not None and loaded.pswpin_delta > 1024:
                verdict = "fail"
                failures.append(f"pswpin_delta={loaded.pswpin_delta} > 1024")
            del loaded

        # Synchronize before teardown so rank 0 does not close TCPStore while slower ranks still load.
        barrier(ctx)

        record = {
            "gate": "gate0",
            "rank": ctx.rank,
            "world_size": ctx.world_size,
            "fabric": fabric_res,
            "load": load_res,
            "failures": failures,
            "verdict": verdict,
        }
        print(json.dumps(record), flush=True)
        return 0 if verdict == "pass" else 3
    finally:
        destroy_distributed()


def _cmd_gate1(args: argparse.Namespace) -> int:
    ctx = init_distributed(device=args.device, timeout_s=args.timeout_s)
    try:
        record = run_gate1(
            ctx,
            model_dir=args.model_dir,
            tokens_jsonl=args.tokens_jsonl,
            max_rows=args.max_rows,
            max_seq_len=args.max_seq_len,
            backend=args.backend,
            expected_mean_nll=args.expected_nll,
            tolerance_nats=args.tolerance_nats,
            check_zero_lora=not args.no_zero_lora_check,
            allow_synthetic_engram=args.allow_synthetic_engram,
        )
        print(json.dumps(record), flush=True)
        return 0 if record["verdict"] == "pass" else 3
    finally:
        destroy_distributed()


def _cmd_gate2(args: argparse.Namespace) -> int:
    ctx = init_distributed(device=args.device, timeout_s=args.timeout_s)
    try:
        record = run_gate2(
            ctx,
            model_dir=args.model_dir,
            seq_len=args.seq_len,
            checkpoint_segment_layers=args.checkpoint_segment_layers,
            adaptive_checkpointing=not args.no_adaptive_checkpointing,
            backend=args.backend,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            min_cosine=args.min_cosine,
            allow_synthetic_engram=args.allow_synthetic_engram,
        )
        print(json.dumps(record), flush=True)
        return 0 if record["verdict"] == "pass" else 3
    finally:
        destroy_distributed()


def _cmd_gate3(args: argparse.Namespace) -> int:
    ctx = init_distributed(device=args.device, timeout_s=args.timeout_s)
    try:
        record = run_gate3(
            ctx,
            model_dir=args.model_dir,
            seq_len=args.seq_len,
            checkpoint_segment_layers=args.checkpoint_segment_layers,
            adaptive_checkpointing=not args.no_adaptive_checkpointing,
            backend=args.backend,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            max_mem_gib=args.max_mem_gib,
            allow_synthetic_engram=args.allow_synthetic_engram,
        )
        print(json.dumps(record), flush=True)
        return 0 if record["verdict"] == "pass" else 3
    finally:
        destroy_distributed()


def _cmd_train(args: argparse.Namespace) -> int:
    ctx = init_distributed(device=args.device, timeout_s=args.timeout_s)
    try:
        train_cfg = TrainConfig(
            world_size=ctx.world_size,
            max_seq_len=args.max_seq_len,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            train_attn=not args.no_train_attn,
            train_unembed=not args.no_train_unembed,
            train_mlp=False,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            lr_schedule=args.lr_schedule,
            loss_weighting=args.loss_weighting,
            max_grad_norm=args.max_grad_norm,
            checkpoint_segment_layers=args.checkpoint_segment_layers,
            adaptive_checkpointing=not args.no_adaptive_checkpointing,
            moe_chunk_tokens=args.moe_chunk_tokens,
            ce_chunk_tokens=args.ce_chunk_tokens,
            seed=args.seed,
            available_gib_per_node=args.available_gib,
        )
        record = run_training(
            ctx,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            train_cfg=train_cfg,
            data_dir=args.data_dir,
            dataset_name=args.name,
            train_tokens_jsonl=args.train_tokens_jsonl,
            val_tokens_jsonl=args.val_tokens_jsonl,
            resume_from=args.resume_from,
            backend=args.backend,
            warmup_steps=args.warmup_steps,
            eval_every=args.eval_every,
            save_every=args.save_every,
            max_steps=args.max_steps,
            allow_synthetic_engram=args.allow_synthetic_engram,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
        )
        if ctx.rank == 0:
            print(json.dumps(record, indent=2), flush=True)
        return 0
    finally:
        destroy_distributed()


def _cmd_merge(args: argparse.Namespace) -> int:
    from .peft_io import merge_peft_adapter

    report = merge_peft_adapter(
        base_dir=args.base_dir,
        adapter_dir=args.adapter_dir,
        out_dir=args.output_dir,
        only_shard=args.only_shard,
    )
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dsv41-train", description="DeepSeek-V4.1-Flash local LoRA trainer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Check EP/VP alignment and 256K unified-memory plan (no GPU)")
    p_plan.add_argument("--model-dir", type=Path, help="Optional checkpoint dir containing config.json + index")
    p_plan.add_argument("--world-size", type=int, default=8)
    p_plan.add_argument("--max-seq-len", type=int, default=262_144)
    p_plan.add_argument("--seq-len", type=int, default=243_042)
    p_plan.add_argument("--lora-rank", type=int, default=32)
    p_plan.add_argument("--lora-alpha", type=float, default=64.0)
    p_plan.add_argument("--batch-size", type=int, default=4)
    p_plan.add_argument("--epochs", type=int, default=2)
    p_plan.add_argument("--checkpoint-segment-layers", type=int, default=4)
    p_plan.add_argument("--available-gib", type=float, default=112.0)
    p_plan.set_defaults(func=_cmd_plan)

    p_prep = sub.add_parser(
        "prepare-dataset",
        help="Chunk >240K traces at closed tool boundaries, split train/val by group with 0 leakage, and emit report",
    )
    p_prep.add_argument(
        "--input-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="One or more input chat JSONL files (messages + optional tools + optional group)",
    )
    p_prep.add_argument("--anchors-jsonl", type=Path, default=None, help="Optional general chat/tool anchor JSONL to mix in")
    p_prep.add_argument("--output-dir", type=Path, required=True, help="Output directory for <name>.{train,val}.jsonl + report")
    p_prep.add_argument("--name", required=True, help="Dataset bundle name prefix")
    p_prep.add_argument("--max-seq-len", type=int, default=262_144)
    p_prep.add_argument("--chunk-tokens", type=int, default=240_000, help="Target token budget per closed-tool window")
    p_prep.add_argument("--val-ratio", type=float, default=0.10, help="Target validation token fraction in [0.0, 1.0)")
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--holdout-groups", default=None, help="Comma-separated holdout group IDs to exclude")
    p_prep.add_argument("--model-dir", type=Path, default=None, help="Optional model/tokenizer dir for exact token counts")
    p_prep.add_argument("--model-name", default=DEFAULT_PREPARE_MODEL)
    p_prep.add_argument("--thinking-mode", choices=["thinking", "chat"], default="thinking")
    p_prep.add_argument("--train-on", choices=["all-assistant", "last-assistant"], default="all-assistant")
    p_prep.add_argument("--overlong", choices=["error", "skip"], default="error")
    p_prep.add_argument("--allow-private-ips", action="store_true")
    p_prep.add_argument("--allow-secrets", action="store_true")
    p_prep.add_argument(
        "--tokenize",
        action="store_true",
        help="Also emit <name>.{train,val}.tokens.jsonl (run inside spark-ds41f:1214 with --model-dir)",
    )
    p_prep.set_defaults(func=_cmd_prepare_dataset)

    p_chk = sub.add_parser(
        "check-dataset",
        help="Audit chat or pre-tokenized JSONL for tool/role bugs, group leakage, secrets/IPs, and inspect loss masks",
    )
    p_chk.add_argument("--train-jsonl", type=Path, required=True, help="Train chat JSONL or pre-tokenized .tokens.jsonl")
    p_chk.add_argument("--val-jsonl", type=Path, default=None, help="Optional validation JSONL")
    p_chk.add_argument("--max-seq-len", type=int, default=262_144)
    p_chk.add_argument("--model-dir", type=Path, default=None, help="Optional model/tokenizer dir containing tokenizer.json")
    p_chk.add_argument("--thinking-mode", choices=["thinking", "chat"], default="thinking")
    p_chk.add_argument("--train-on", choices=["all-assistant", "last-assistant"], default="all-assistant")
    p_chk.add_argument("--holdout-groups", default=None, help="Comma-separated holdout group IDs that must not appear")
    p_chk.add_argument("--allow-private-ips", action="store_true", help="Allow RFC1918 private IPv4 addresses (e.g. isolated lab nets)")
    p_chk.add_argument("--allow-secrets", action="store_true", help="Suppress secret/token pattern errors")
    p_chk.add_argument("--batch-size", type=int, default=4)
    p_chk.add_argument("--epochs", type=int, default=2)
    p_chk.add_argument("--inspect-row", type=int, default=None, help="0-indexed row to render supervised vs masked spans")
    p_chk.add_argument("--inspect-split", choices=["train", "val"], default="train")
    p_chk.add_argument("--max-inspect-chars", type=int, default=8_000)
    p_chk.add_argument("--no-color", action="store_true")
    p_chk.set_defaults(func=_cmd_check_dataset)

    p_tok = sub.add_parser(
        "tokenize",
        help="Convert chat messages JSONL into pre-tokenized {ids, loss_weights} JSONL inside spark-ds41f:1214",
    )
    p_tok.add_argument("--model-dir", type=Path, required=True, help="DeepSeek-V4.1-Flash checkpoint/tokenizer dir")
    p_tok.add_argument("--input-jsonl", type=Path, required=True, help="Input chat JSONL (messages + optional tools)")
    p_tok.add_argument("--output-jsonl", type=Path, required=True, help="Output pre-tokenized JSONL")
    p_tok.add_argument("--thinking-mode", choices=["thinking", "chat"], default="thinking")
    p_tok.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional V4.1 reasoning effort (minimal|low|medium|high|xhigh|max|ultra|none or 1..100)",
    )
    p_tok.add_argument(
        "--drop-prior-thinking",
        action="store_true",
        help="Drop reasoning_content before the final user turn on non-tool conversations",
    )
    p_tok.add_argument(
        "--train-on",
        choices=["all-assistant", "last-assistant"],
        default="all-assistant",
        help="Supervise every assistant turn (default) or only assistant turns after the last user message",
    )
    p_tok.add_argument("--max-seq-len", type=int, default=262_144)
    p_tok.add_argument(
        "--overlong",
        choices=["error", "skip", "truncate"],
        default="error",
        help="How to handle sequences exceeding --max-seq-len (default: error)",
    )
    p_tok.set_defaults(func=_cmd_tokenize)

    p_smoke = sub.add_parser("smoke-test", help="Verify dataset report SHA-256 hashes, provenance, and memory plan")
    p_smoke.add_argument("--data-dir", type=Path, required=True)
    p_smoke.add_argument("--name", required=True)
    p_smoke.add_argument("--model-dir", type=Path, default=None, help="Optional checkpoint/tokenizer dir when --render is used")
    p_smoke.add_argument("--world-size", type=int, default=8)
    p_smoke.add_argument("--batch-size", type=int, default=4)
    p_smoke.add_argument("--epochs", type=int, default=2)
    p_smoke.add_argument("--render", action="store_true", help="Render every row via DeepseekV41Tokenizer or tinker-cookbook")
    p_smoke.set_defaults(func=_cmd_smoke_test)

    p_g0 = sub.add_parser("gate0", help="Run Gate 0: NCCL fabric check + sharded checkpoint load")
    p_g0.add_argument("--model-dir", type=Path, required=True)
    p_g0.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p_g0.add_argument("--skip-load", action="store_true", help="Run NCCL fabric check only")
    p_g0.add_argument("--allreduce-mb", type=int, default=74)
    p_g0.add_argument("--alltoall-tokens", type=int, default=8_192)
    p_g0.add_argument("--iters", type=int, default=5)
    p_g0.add_argument("--max-load-gib", type=float, default=78.0)
    p_g0.add_argument("--min-avail-after-gib", type=float, default=20.0)
    p_g0.add_argument("--timeout-s", type=int, default=300)
    p_g0.set_defaults(func=_cmd_gate0)

    p_g1 = sub.add_parser("gate1", help="Run Gate 1: 40-layer forward NLL + zero-init LoRA parity")
    p_g1.add_argument("--model-dir", type=Path, required=True)
    p_g1.add_argument("--tokens-jsonl", type=Path, required=True)
    p_g1.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p_g1.add_argument("--backend", choices=["torch_ref", "sm121"], default="sm121")
    p_g1.add_argument("--max-rows", type=int, default=4)
    p_g1.add_argument("--max-seq-len", type=int, default=4_096)
    p_g1.add_argument("--expected-nll", type=float, default=None)
    p_g1.add_argument("--tolerance-nats", type=float, default=5e-3)
    p_g1.add_argument("--no-zero-lora-check", action="store_true")
    p_g1.add_argument("--allow-synthetic-engram", action="store_true")
    p_g1.add_argument("--timeout-s", type=int, default=600)
    p_g1.set_defaults(func=_cmd_gate1)

    p_g2 = sub.add_parser("gate2", help="Run Gate 2: segment, spilled, and adaptive checkpointed vs uncheckpointed gradient parity")
    p_g2.add_argument("--model-dir", type=Path, required=True)
    p_g2.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p_g2.add_argument("--backend", choices=["torch_ref", "sm121"], default="sm121")
    p_g2.add_argument("--seq-len", type=int, default=1_024)
    p_g2.add_argument("--checkpoint-segment-layers", type=int, default=4)
    p_g2.add_argument("--no-adaptive-checkpointing", action="store_true")
    p_g2.add_argument("--lora-rank", type=int, default=32)
    p_g2.add_argument("--lora-alpha", type=float, default=64.0)
    p_g2.add_argument("--min-cosine", type=float, default=0.995)
    p_g2.add_argument("--allow-synthetic-engram", action="store_true")
    p_g2.add_argument("--timeout-s", type=int, default=600)
    p_g2.set_defaults(func=_cmd_gate2)

    p_g3 = sub.add_parser("gate3", help="Run Gate 3: 256K-context forward+backward+AdamW memory stress")
    p_g3.add_argument("--model-dir", type=Path, required=True)
    p_g3.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p_g3.add_argument("--backend", choices=["torch_ref", "sm121"], default="sm121")
    p_g3.add_argument("--seq-len", type=int, default=243_042)
    p_g3.add_argument("--checkpoint-segment-layers", type=int, default=4)
    p_g3.add_argument("--no-adaptive-checkpointing", action="store_true")
    p_g3.add_argument("--lora-rank", type=int, default=32)
    p_g3.add_argument("--lora-alpha", type=float, default=64.0)
    p_g3.add_argument("--max-mem-gib", type=float, default=110.0)
    p_g3.add_argument("--allow-synthetic-engram", action="store_true")
    p_g3.add_argument("--timeout-s", type=int, default=3600)
    p_g3.set_defaults(func=_cmd_gate3)

    p_tr = sub.add_parser("train", help="Run distributed LoRA SFT training and export flat PEFT adapter")
    p_tr.add_argument("--model-dir", type=Path, required=True)
    p_tr.add_argument("--output-dir", type=Path, required=True)
    p_tr.add_argument("--data-dir", type=Path, default=None, help="Optional bundle dir containing <name>.{train,val}.jsonl + <name>.report.json")
    p_tr.add_argument("--name", default=None, help="Dataset name prefix when using --data-dir")
    p_tr.add_argument("--train-tokens-jsonl", type=Path, default=None, help="Pre-tokenized train JSONL (ids + loss_weights)")
    p_tr.add_argument("--val-tokens-jsonl", type=Path, default=None, help="Optional pre-tokenized val JSONL")
    p_tr.add_argument("--resume-from", type=Path, default=None, help="Checkpoint dir to resume from")
    p_tr.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p_tr.add_argument("--backend", choices=["torch_ref", "sm121"], default="sm121")
    p_tr.add_argument("--max-seq-len", type=int, default=262_144)
    p_tr.add_argument("--lora-rank", type=int, default=32)
    p_tr.add_argument("--lora-alpha", type=float, default=64.0)
    p_tr.add_argument("--no-train-attn", action="store_true")
    p_tr.add_argument("--no-train-unembed", action="store_true")
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--epochs", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--lr-schedule", choices=["linear", "cosine", "constant"], default="linear")
    p_tr.add_argument(
        "--loss-weighting",
        choices=["example", "token"],
        default="example",
        help="Per-example equal weighting (1 / active_rows per batch, default) or raw token-weighted NLL",
    )
    p_tr.add_argument("--warmup-steps", type=int, default=0)
    p_tr.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tr.add_argument("--eval-every", type=int, default=20)
    p_tr.add_argument("--save-every", type=int, default=20)
    p_tr.add_argument("--max-steps", type=int, default=None)
    p_tr.add_argument("--checkpoint-segment-layers", type=int, default=4)
    p_tr.add_argument("--no-adaptive-checkpointing", action="store_true")
    p_tr.add_argument("--moe-chunk-tokens", type=int, default=8_192)
    p_tr.add_argument("--ce-chunk-tokens", type=int, default=4_096)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--available-gib", type=float, default=112.0)
    p_tr.add_argument("--allow-synthetic-engram", action="store_true")
    p_tr.add_argument("--wandb-project", default=None)
    p_tr.add_argument("--wandb-run-name", default=None)
    p_tr.add_argument("--timeout-s", type=int, default=3600)
    p_tr.set_defaults(func=_cmd_train)

    p_mg = sub.add_parser("merge", help="Merge a flat PEFT adapter onto a base checkpoint with MXFP8 requantization")
    p_mg.add_argument("--base-dir", type=Path, required=True)
    p_mg.add_argument("--adapter-dir", type=Path, required=True)
    p_mg.add_argument("--output-dir", type=Path, required=True)
    p_mg.add_argument("--only-shard", default=None)
    p_mg.set_defaults(func=_cmd_merge)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
