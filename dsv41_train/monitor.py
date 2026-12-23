"""Live web telemetry monitor and Dataset/Loss-Mask Studio for DeepSeek-V4.1-Flash LoRA training.

Serves a zero-dependency dark telemetry dashboard supporting 4-Spark and 8-Spark clusters:
- Live training progress (phase, epoch, step, microbatch, current row length, token-exact ETA, tok/s)
- Multi-run switcher (`--runs-root`) and dynamic reference run overlay (local runs or cloud reference)
- Interactive Train/Val NLL chart, grad norm, learning rate, step duration, and peak CUDA memory
- Stratified per-group validation NLL table (`val_nll_by_group`) and Best-Val checkpoint explorer
- Live DGX Spark hardware grid (GPU util, temp, power, unified RAM vs 112 GiB cap, 0 B swap)
- Dataset & Loss-Mask Studio tab (`--dataset-dir` / `--train-jsonl`, `--model-dir`) with audit badges,
  length histogram, group filter, and color-highlighted supervised vs masked token span viewer

Run on rank 0 (head node):
    python3 -m dsv41_train.monitor \\
        --run-dir ~/dsv41-train-runs/my-run \\
        --nodes-file ~/dsv41-train/nodes.json \\
        --dataset-dir ~/dsv41-train-runs/data \\
        --model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214 \\
        --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from .dataset_tools import _companion_chat_path, check_dataset, inspect_dataset_row

# Default 8-Spark placeholder topology (RFC 5737 TEST-NET-1); override via --nodes-file or DSV41_NODES_JSON.
SPARK_NODES: tuple[dict[str, Any], ...] = (
    {"rank": 0, "name": "spark-node-1", "ip": "192.0.2.1", "fabric": "10.30.0.1"},
    {"rank": 1, "name": "spark-node-2", "ip": "192.0.2.2", "fabric": "10.30.0.2"},
    {"rank": 2, "name": "spark-node-3", "ip": "192.0.2.3", "fabric": "10.30.0.3"},
    {"rank": 3, "name": "spark-node-4", "ip": "192.0.2.4", "fabric": "10.30.0.4"},
    {"rank": 4, "name": "spark-node-5", "ip": "192.0.2.5", "fabric": "10.30.0.5"},
    {"rank": 5, "name": "spark-node-6", "ip": "192.0.2.6", "fabric": "10.30.0.6"},
    {"rank": 6, "name": "spark-node-7", "ip": "192.0.2.7", "fabric": "10.30.0.7"},
    {"rank": 7, "name": "spark-node-8", "ip": "192.0.2.8", "fabric": "10.30.0.8"},
)

_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_INDEXED_ROWS = 5_000


def _load_nodes_config(nodes_file: Path | None) -> tuple[dict[str, Any], ...]:
    path = nodes_file
    if path is None:
        env_path = os.environ.get("DSV41_NODES_JSON")
        if env_path:
            path = Path(env_path)
    if path is None:
        return SPARK_NODES
    if not path.is_file():
        raise FileNotFoundError(f"nodes file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"nodes file {path} must contain a non-empty JSON list")
    nodes: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or "ip" not in item:
            raise ValueError(f"nodes file {path}: entry {i} must be an object with 'ip'")
        nodes.append(
            {
                "rank": int(item.get("rank", i)),
                "name": str(item.get("name", f"node-{i}")),
                "ip": str(item["ip"]),
                "fabric": str(item.get("fabric", "")),
            }
        )
    return tuple(nodes)


def _build_node_probe_cmd(container_name: str = "dsv41-train") -> str:
    quoted = shlex.quote(container_name)
    quoted_filter = shlex.quote(f"name=^{container_name}$")
    return (
        "gpu=$(nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw "
        "--format=csv,noheader,nounits 2>/dev/null | head -n1); "
        "mem=$(awk '/^MemTotal:/{t=$2}/^MemAvailable:/{a=$2}END{printf \"%.2f,%.2f\", t/1048576, a/1048576}' /proc/meminfo); "
        f"ctr=$(docker ps -a --filter {quoted_filter} --format '{{{{.State}}}}|{{{{.Status}}}}' 2>/dev/null | head -n1); "
        f"cid=$(docker inspect -f '{{{{.Id}}}}' {quoted} 2>/dev/null || true); "
        "cg=''; "
        "if [ -n \"$cid\" ]; then "
        "cgdir=''; "
        "if [ -d \"/sys/fs/cgroup/system.slice/docker-${cid}.scope\" ]; then "
        "cgdir=\"/sys/fs/cgroup/system.slice/docker-${cid}.scope\"; "
        "elif [ -d \"/sys/fs/cgroup/docker/${cid}\" ]; then "
        "cgdir=\"/sys/fs/cgroup/docker/${cid}\"; fi; "
        "if [ -n \"$cgdir\" ]; then "
        "cg=$(for f in memory.current memory.peak memory.swap.current; do "
        "cat \"$cgdir/$f\" 2>/dev/null || echo ''; "
        "done | tr '\\n' ','); fi; fi; "
        "printf '%s\\t%s\\t%s\\t%s\\n' \"$gpu\" \"$mem\" \"$ctr\" \"$cg\""
    )


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _safe_float(val: str) -> float | None:
    try:
        v = val.strip()
        if not v or v.upper() == "N/A":
            return None
        out = float(v)
        return out if math.isfinite(out) else None
    except ValueError:
        return None


def _safe_int(val: str) -> int | None:
    try:
        v = val.strip()
        if not v:
            return None
        return int(v)
    except ValueError:
        return None


def parse_node_probe(node: dict[str, Any], raw: str) -> dict[str, Any]:
    """Parse tab-separated probe output from one DGX Spark into structured telemetry."""
    parts = (raw.rstrip("\r\n") + "\t\t\t").split("\t")
    gpu_p = [x.strip() for x in parts[0].split(",")] if parts[0].strip() else []
    mem_p = [x.strip() for x in parts[1].split(",")] if parts[1].strip() else []
    ctr_p = parts[2].split("|", 1) if parts[2].strip() else []
    cg_p = [x.strip() for x in parts[3].split(",")] if parts[3].strip() else []

    mem_total = _safe_float(mem_p[0]) if len(mem_p) >= 1 else None
    mem_avail = _safe_float(mem_p[1]) if len(mem_p) >= 2 else None
    mem_used = round(mem_total - mem_avail, 2) if (mem_total is not None and mem_avail is not None) else None

    cg_cur = _safe_int(cg_p[0]) if len(cg_p) >= 1 else None
    cg_peak = _safe_int(cg_p[1]) if len(cg_p) >= 2 else None
    cg_swap = _safe_int(cg_p[2]) if len(cg_p) >= 3 else None

    return {
        "rank": node["rank"],
        "name": node["name"],
        "ip": node["ip"],
        "fabric": node["fabric"],
        "reachable": True,
        "gpu_util_pct": _safe_float(gpu_p[0]) if len(gpu_p) >= 1 else None,
        "gpu_temp_c": _safe_float(gpu_p[1]) if len(gpu_p) >= 2 else None,
        "gpu_power_w": _safe_float(gpu_p[2]) if len(gpu_p) >= 3 else None,
        "mem_total_gib": mem_total,
        "mem_avail_gib": mem_avail,
        "mem_used_gib": mem_used,
        "container_state": ctr_p[0] if len(ctr_p) >= 1 else "none",
        "container_status": ctr_p[1] if len(ctr_p) >= 2 else "stopped",
        "cgroup_mem_gib": round(cg_cur / float(1 << 30), 2) if cg_cur is not None else None,
        "cgroup_peak_gib": round(cg_peak / float(1 << 30), 2) if cg_peak is not None else None,
        "cgroup_swap_bytes": cg_swap,
    }


def _read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, dict):
                        out.append(parsed)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return out


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _is_confined_file(cand: Path, allowed_parent: Path) -> bool:
    try:
        return cand.is_file() and cand.resolve().parent == allowed_parent.resolve()
    except OSError:
        return False


def _tail_logs(
    run_dir: Path,
    *,
    container_name: str = "dsv41-train",
    use_docker_logs: bool = True,
    max_lines: int = 45,
) -> list[str]:
    """Read recent Rank 0 container logs in chronological order, falling back to launcher.log."""
    if use_docker_logs:
        try:
            res = subprocess.run(
                ["docker", "logs", "--tail", str(max_lines), container_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=2.5,
                check=False,
            )
            if res.returncode == 0:
                lines = [ln for ln in (res.stdout or "").splitlines() if ln.strip()]
                if lines:
                    return lines[-max_lines:]
        except (OSError, subprocess.SubprocessError):
            pass

    log_candidates = [run_dir / "launcher.log", run_dir / "train.log"]
    if _SAFE_RUN_NAME_RE.match(run_dir.name):
        sib_log = run_dir.parent / f"{run_dir.name}.launcher.log"
        if _is_confined_file(sib_log, run_dir.parent):
            log_candidates.append(sib_log)

    for launcher_log in log_candidates:
        if launcher_log.is_file():
            try:
                with launcher_log.open("rb") as f:
                    f.seek(0, 2)
                    size = f.tell()
                    read_bytes = min(size, 65_536)
                    f.seek(size - read_bytes)
                    chunk = f.read(read_bytes).decode("utf-8", errors="replace")
                lines = chunk.splitlines()
                if read_bytes < size and lines:
                    lines = lines[1:]
                return [ln for ln in lines if ln.strip()][-max_lines:]
            except OSError:
                pass
    return []


def _has_train_metric(rec: dict[str, Any]) -> bool:
    return rec.get("train_mean_nll") is not None or rec.get("train/nll") is not None


def _dedupe_metrics_by_step(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the active run's trajectory per step, truncating stale tail steps on resume rewinds."""
    by_step: dict[int, dict[str, Any]] = {}
    order_other: list[dict[str, Any]] = []
    last_step: int | None = None
    for r in rows:
        if not isinstance(r, dict):
            continue
        step = r.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            if last_step is not None and step < last_step:
                for k in [k for k in by_step if k >= step]:
                    del by_step[k]
                by_step[step] = dict(r)
            elif step in by_step and (_has_train_metric(by_step[step]) != _has_train_metric(r)):
                by_step[step] = {**by_step[step], **r}
            else:
                if last_step is not None and step == last_step:
                    for k in [k for k in by_step if k > step]:
                        del by_step[k]
                by_step[step] = dict(r)
            last_step = step
        else:
            order_other.append(r)
    return [by_step[s] for s in sorted(by_step)] + order_other


def parse_reference_metrics(rows: list[dict[str, Any]], *, label: str = "Reference") -> dict[str, Any] | None:
    """Normalize local `dsv41-train` or external reference `metrics.jsonl` into 1-indexed step points."""
    if not rows:
        return None
    # Detect legacy 0-indexed train metrics (where step=0 carries train_mean_nll and completed_steps is absent).
    has_completed_steps = any(
        isinstance(r.get("completed_steps"), int) and not isinstance(r.get("completed_steps"), bool)
        for r in rows
    )
    if not has_completed_steps:
        rows = _dedupe_metrics_by_step(rows)
    zero_indexed_train = (not has_completed_steps) and any(
        r.get("step") == 0 and (r.get("train_mean_nll") is not None or r.get("train/nll") is not None)
        for r in rows
    )

    by_step: dict[int, dict[str, Any]] = {}
    total_cost = 0.0
    max_cum_tokens = 0
    summed_step_tokens = 0

    for r in rows:
        if r.get("cost/cumulative_usd") is not None:
            try:
                c_val = float(r["cost/cumulative_usd"])
                if math.isfinite(c_val):
                    total_cost = max(total_cost, c_val)
            except (TypeError, ValueError):
                pass
        if r.get("tokens/cumulative/trained") is not None:
            try:
                max_cum_tokens = max(max_cum_tokens, int(r["tokens/cumulative/trained"]))
            except (TypeError, ValueError):
                pass
        elif isinstance(r.get("tokens"), int) and not isinstance(r.get("tokens"), bool):
            summed_step_tokens += int(r["tokens"])

        cs = r.get("completed_steps")
        raw_step = r.get("step")
        if isinstance(cs, int) and not isinstance(cs, bool):
            eval_step = cs
            train_step = cs
        elif isinstance(raw_step, int) and not isinstance(raw_step, bool):
            eval_step = raw_step
            train_step = raw_step + 1 if zero_indexed_train else raw_step
        else:
            continue

        val_raw = (
            r.get("test/nll")
            if r.get("test/nll") is not None
            else (
                r.get("val/nll_example")
                if r.get("val/nll_example") is not None
                else r.get("val_nll_example")
            )
        )
        if val_raw is not None:
            try:
                vf = float(val_raw)
                if math.isfinite(vf):
                    entry = by_step.setdefault(eval_step, {"step": eval_step})
                    entry["test/nll"] = round(vf, 6)
            except (TypeError, ValueError):
                pass

        raw_grp = r.get("val_nll_by_group") or r.get("val/nll_by_group")
        if isinstance(raw_grp, dict) and raw_grp:
            clean_grp: dict[str, float] = {}
            for gk, gv in raw_grp.items():
                if isinstance(gv, (int, float)) and not isinstance(gv, bool) and math.isfinite(float(gv)):
                    clean_grp[str(gk)] = round(float(gv), 6)
            if clean_grp:
                entry = by_step.setdefault(eval_step, {"step": eval_step})
                entry["val_nll_by_group"] = clean_grp

        tr_raw = r.get("train_mean_nll") if r.get("train_mean_nll") is not None else r.get("train/nll")
        if tr_raw is not None and train_step > 0:
            try:
                tf = float(tr_raw)
                if math.isfinite(tf):
                    entry = by_step.setdefault(train_step, {"step": train_step})
                    entry["train_mean_nll"] = round(tf, 6)
                    if r.get("cost/cumulative_usd") is not None:
                        c_step = float(r["cost/cumulative_usd"])
                        if math.isfinite(c_step):
                            entry["cost_usd"] = round(c_step, 2)
            except (TypeError, ValueError):
                pass

    if not by_step:
        return None
    points = [by_step[s] for s in sorted(by_step)]
    total_tokens = max_cum_tokens if max_cum_tokens > 0 else summed_step_tokens
    return {
        "label": label,
        "total_steps": max((int(p["step"]) for p in points if p.get("step") is not None), default=0),
        "total_cost_usd": round(total_cost, 2),
        "total_tokens": total_tokens,
        "points": points,
    }


def _list_checkpoints(run_dir: Path, metrics: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    val_by_step: dict[int, float] = {}
    for m in metrics or []:
        s = m.get("step")
        v = m.get("test/nll")
        if isinstance(s, int) and not isinstance(s, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
            val_by_step[s] = round(float(v), 6)

    items: list[dict[str, Any]] = []
    try:
        entries = sorted(ckpt_root.iterdir())
    except OSError:
        return []
    for p in entries:
        try:
            if not p.is_dir() or not _SAFE_RUN_NAME_RE.match(p.name) or ".." in p.name:
                continue
            meta = _read_json(p / "step.json") or {}
            raw_step = meta.get("step")
            step: int | None = (
                raw_step if (isinstance(raw_step, int) and not isinstance(raw_step, bool)) else None
            )
            if step is None and p.name.startswith("step-"):
                tail = p.name[5:]
                if tail.isdigit():
                    step = int(tail)
            adapter = p / "adapter_model.safetensors"
            adapter_mb = round(adapter.stat().st_size / (1024.0 * 1024.0), 1) if adapter.is_file() else None
            val_nll = val_by_step.get(step) if step is not None else None
            items.append(
                {
                    "name": p.name,
                    "step": step,
                    "epoch": meta.get("epoch"),
                    "adapter_mb": adapter_mb,
                    "val_nll": val_nll,
                    "is_best_val": False,
                    "runs_rel_path": f"/runs/{run_dir.name}/checkpoints/{p.name}",
                }
            )
        except OSError:
            continue

    items.sort(
        key=lambda it: (
            it["step"] if isinstance(it["step"], int) else 10**12,
            0 if it["name"].startswith("step-") else 1,
            it["name"],
        )
    )
    scored = [it for it in items if it.get("val_nll") is not None]
    if scored:
        best_val = min(float(it["val_nll"]) for it in scored)
        for it in items:
            if it.get("val_nll") is not None and abs(float(it["val_nll"]) - best_val) <= 1e-9:
                it["is_best_val"] = True
                break
    return items


def _discover_dataset_files(
    *,
    dataset_dir: Path | None,
    train_jsonl: Path | None,
    val_jsonl: Path | None,
    run_dir: Path,
    runs_root: Path | None,
    progress: dict[str, Any] | None,
) -> tuple[Path | None, Path | None]:
    """Locate `(train_jsonl, val_jsonl)` confined strictly to configured dataset/run directories."""
    if train_jsonl is not None and train_jsonl.is_file():
        vp = val_jsonl if (val_jsonl is not None and val_jsonl.is_file()) else None
        return train_jsonl.resolve(), (vp.resolve() if vp is not None else None)

    search_dirs: list[Path] = []
    explicit_dir_resolved: Path | None = None
    if dataset_dir is not None:
        if dataset_dir.is_file():
            vp = val_jsonl if (val_jsonl is not None and val_jsonl.is_file()) else None
            return dataset_dir.resolve(), (vp.resolve() if vp is not None else None)
        if dataset_dir.is_dir():
            explicit_dir_resolved = dataset_dir.resolve()
            search_dirs.append(explicit_dir_resolved)

    root_resolved = runs_root.resolve() if (runs_root is not None and runs_root.is_dir()) else None
    for cand_dir in (run_dir / "data", run_dir.parent / "data", run_dir.parent / "datasets"):
        try:
            if not cand_dir.is_dir():
                continue
            cr = cand_dir.resolve()
        except OSError:
            continue
        if root_resolved is not None and root_resolved not in cr.parents and cr != root_resolved:
            continue
        if cr not in search_dirs:
            search_dirs.append(cr)

    raw_hint = str((progress or {}).get("dataset") or "").strip()
    ds_hint = (
        raw_hint
        if (raw_hint and _SAFE_RUN_NAME_RE.match(raw_hint) and ".." not in raw_hint)
        else ""
    )

    for d in search_dirs:
        if ds_hint:
            exact = d / ds_hint
            if _is_confined_file(exact, d):
                val_cand: Path | None = None
                if ".train." in ds_hint:
                    vc = d / ds_hint.replace(".train.", ".val.", 1)
                    if _is_confined_file(vc, d):
                        val_cand = vc.resolve()
                elif ds_hint.startswith("train"):
                    vc = d / ("val" + ds_hint[5:])
                    if _is_confined_file(vc, d):
                        val_cand = vc.resolve()
                return exact.resolve(), val_cand
            for ext in (".tokens.jsonl", ".jsonl"):
                tr_c = d / f"{ds_hint}.train{ext}"
                va_c = d / f"{ds_hint}.val{ext}"
                if _is_confined_file(tr_c, d):
                    return tr_c.resolve(), (va_c.resolve() if _is_confined_file(va_c, d) else None)

        if explicit_dir_resolved is not None and d == explicit_dir_resolved:
            for pattern_tr, pattern_va in (
                ("*.train.tokens.jsonl", ".val.tokens.jsonl"),
                ("train.tokens.jsonl", "val.tokens.jsonl"),
                ("*.train.jsonl", ".val.jsonl"),
                ("train.jsonl", "val.jsonl"),
            ):
                matches = [m for m in sorted(d.glob(pattern_tr)) if _is_confined_file(m, d)]
                if len(matches) == 1:
                    tr_p = matches[0]
                    if "*" in pattern_tr:
                        suffix_len = len(".train.tokens.jsonl" if "tokens" in pattern_tr else ".train.jsonl")
                        prefix = tr_p.name[:-suffix_len]
                        va_p = d / f"{prefix}{pattern_va}"
                    else:
                        va_p = d / pattern_va
                    return tr_p.resolve(), (va_p.resolve() if _is_confined_file(va_p, d) else None)
    return None, None


class ClusterMonitorState:
    """Background-polled DGX Spark hardware telemetry, multi-run reader, and Dataset Studio backend."""

    def __init__(
        self,
        run_dir: Path,
        *,
        runs_root: Path | None = None,
        reference_metrics: Path | None = None,
        dataset_dir: Path | None = None,
        train_jsonl: Path | None = None,
        val_jsonl: Path | None = None,
        model_dir: Path | None = None,
        allow_private_ips: bool = False,
        container_name: str = "dsv41-train",
        poll_interval_s: float = 10.0,
        enable_cluster_probe: bool = True,
        nodes_file: Path | None = None,
        ssh_user: str = "admin",
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.runs_root = runs_root.resolve() if runs_root is not None else self.run_dir.parent
        self.reference_metrics = reference_metrics
        self.dataset_dir = dataset_dir
        self.train_jsonl = train_jsonl
        self.val_jsonl = val_jsonl
        self.model_dir = model_dir
        self.allow_private_ips = allow_private_ips
        self.container_name = container_name
        self.ssh_user = ssh_user
        self._node_specs = _load_nodes_config(nodes_file)
        self._probe_cmd = _build_node_probe_cmd(container_name)
        self.poll_interval_s = poll_interval_s
        self.enable_cluster_probe = enable_cluster_probe
        self._lock = threading.Lock()
        self._dataset_lock = threading.Lock()
        self._dataset_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._nodes: list[dict[str, Any]] = [
            {
                "rank": n["rank"],
                "name": n["name"],
                "ip": n["ip"],
                "fabric": n["fabric"],
                "reachable": False,
                "gpu_util_pct": None,
                "gpu_temp_c": None,
                "gpu_power_w": None,
                "mem_total_gib": None,
                "mem_avail_gib": None,
                "mem_used_gib": None,
                "container_state": "unknown",
                "container_status": "polling...",
                "cgroup_mem_gib": None,
                "cgroup_peak_gib": None,
                "cgroup_swap_bytes": None,
            }
            for n in self._node_specs
        ]
        self._nodes_updated_at: float = 0.0
        self._logs: list[str] = []
        self._stop = threading.Event()
        self._ref_cache = self._load_reference_summary()
        self._thread: threading.Thread | None = None

    def _load_reference_summary(self) -> dict[str, Any] | None:
        rows = _read_jsonl(self.reference_metrics)
        if not rows:
            return None
        label = "Reference"
        if self.reference_metrics is not None:
            stem = self.reference_metrics.stem
            if stem.endswith(".metrics"):
                stem = stem[: -len(".metrics")]
            if stem and stem not in ("metrics", "reference"):
                label = stem[:28]
        return parse_reference_metrics(rows, label=label)

    def resolve_run_dir(self, run_name: str | None) -> Path:
        """Resolve `run_name` strictly inside `runs_root` (rejecting path traversal)."""
        if not run_name or run_name == self.run_dir.name:
            return self.run_dir
        if not _SAFE_RUN_NAME_RE.match(run_name) or ".." in run_name:
            raise KeyError(f"invalid run name: {run_name!r}")
        if self.runs_root is None or not self.runs_root.is_dir():
            raise KeyError(f"unknown run: {run_name!r}")
        root_resolved = self.runs_root.resolve()
        cand = (root_resolved / run_name).resolve()
        if cand.parent != root_resolved or not cand.is_dir():
            raise KeyError(f"unknown run: {run_name!r}")
        has_run_artifacts = (
            (cand / "progress.json").is_file()
            or (cand / "metrics.jsonl").is_file()
            or (cand / "checkpoints").is_dir()
        )
        if not has_run_artifacts:
            raise KeyError(f"directory is not a training run: {run_name!r}")
        return cand

    def list_runs(self) -> list[dict[str, Any]]:
        """List discoverable training runs under `runs_root` (primary run always included)."""
        candidates: list[Path] = []
        seen: set[Path] = set()
        primary_resolved = self.run_dir.resolve()
        if self.run_dir.exists():
            candidates.append(self.run_dir)
            seen.add(primary_resolved)

        if self.runs_root is not None and self.runs_root.is_dir():
            root_resolved = self.runs_root.resolve()
            try:
                for entry in sorted(self.runs_root.iterdir()):
                    if not entry.is_dir() or entry.name.startswith("."):
                        continue
                    if not _SAFE_RUN_NAME_RE.match(entry.name):
                        continue
                    er = entry.resolve()
                    if er in seen or er.parent != root_resolved:
                        continue
                    if (
                        (entry / "progress.json").is_file()
                        or (entry / "metrics.jsonl").is_file()
                        or (entry / "checkpoints").is_dir()
                    ):
                        candidates.append(entry)
                        seen.add(er)
            except OSError:
                pass

        out: list[dict[str, Any]] = []
        for d in candidates:
            prog = _read_json(d / "progress.json") or {}
            metrics = _dedupe_metrics_by_step(_read_jsonl(d / "metrics.jsonl"))
            train_m = [m for m in metrics if m.get("train_mean_nll") is not None and (m.get("step") or 0) > 0]
            val_m = [m for m in metrics if m.get("test/nll") is not None]
            upd = prog.get("updated_at")
            if upd is None and (d / "metrics.jsonl").is_file():
                try:
                    upd = (d / "metrics.jsonl").stat().st_mtime
                except OSError:
                    upd = None
            out.append(
                {
                    "name": d.name,
                    "is_primary": d.resolve() == primary_resolved,
                    "phase": prog.get("phase") or ("metrics_only" if metrics else "initializing"),
                    "world_size": prog.get("world_size"),
                    "step": prog.get("step") if prog.get("step") is not None else (train_m[-1]["step"] if train_m else 0),
                    "total_steps": prog.get("total_steps"),
                    "last_train_nll": train_m[-1]["train_mean_nll"] if train_m else prog.get("last_train_nll"),
                    "last_val_nll": val_m[-1]["test/nll"] if val_m else prog.get("last_val_nll"),
                    "updated_at": upd,
                }
            )
        out.sort(key=lambda r: (0 if r["is_primary"] else 1, -(float(r["updated_at"] or 0.0)), r["name"]))
        return out

    def _probe_one(self, node: dict[str, Any]) -> dict[str, Any]:
        try:
            if node["rank"] == 0:
                cmd = ["bash", "-c", self._probe_cmd]
            else:
                cmd = [
                    "ssh",
                    "-n",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=3",
                    "-o",
                    "ServerAliveInterval=3",
                    "-o",
                    "ServerAliveCountMax=2",
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    "ControlPersist=120",
                    "-o",
                    "ControlPath=/tmp/dsv41-mon-%r@%h:%p",
                    f"{self.ssh_user}@{node['ip']}",
                    self._probe_cmd,
                ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=6.0, check=False)
            if res.returncode == 0 and res.stdout.strip():
                return parse_node_probe(node, res.stdout)
        except (OSError, subprocess.SubprocessError):
            pass
        return {
            "rank": node["rank"],
            "name": node["name"],
            "ip": node["ip"],
            "fabric": node["fabric"],
            "reachable": False,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
            "mem_total_gib": None,
            "mem_avail_gib": None,
            "mem_used_gib": None,
            "container_state": "unreachable",
            "container_status": "unreachable",
            "cgroup_mem_gib": None,
            "cgroup_peak_gib": None,
            "cgroup_swap_bytes": None,
        }

    def _poll_loop(self) -> None:
        with ThreadPoolExecutor(max_workers=max(1, len(self._node_specs))) as pool:
            while not self._stop.is_set():
                results = list(pool.map(self._probe_one, self._node_specs))
                logs = _tail_logs(self.run_dir, container_name=self.container_name)
                with self._lock:
                    self._nodes = results
                    self._logs = logs
                    self._nodes_updated_at = time.time()
                self._stop.wait(self.poll_interval_s)

    def start(self) -> None:
        if self.enable_cluster_probe and self._thread is None:
            self._thread = threading.Thread(target=self._poll_loop, name="spark-cluster-poller", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _resolve_reference(self, ref_spec: str | None) -> dict[str, Any] | None:
        if not ref_spec or ref_spec == "default":
            return self._ref_cache
        if ref_spec == "none":
            return None
        if ref_spec.startswith("run:"):
            ref_run_dir = self.resolve_run_dir(ref_spec[4:])
            rows = _read_jsonl(ref_run_dir / "metrics.jsonl")
            return parse_reference_metrics(rows, label=ref_run_dir.name)
        raise KeyError(f"invalid reference selector: {ref_spec!r}")

    def snapshot(
        self,
        *,
        run_name: str | None = None,
        ref_spec: str | None = None,
    ) -> dict[str, Any]:
        target_dir = self.resolve_run_dir(run_name)
        is_primary = target_dir.resolve() == self.run_dir.resolve()
        progress = _read_json(target_dir / "progress.json")
        metrics = _dedupe_metrics_by_step(_read_jsonl(target_dir / "metrics.jsonl"))
        checkpoints = _list_checkpoints(target_dir, metrics)
        reference = self._resolve_reference(ref_spec)

        with self._lock:
            nodes = list(self._nodes)
            primary_logs = list(self._logs)
            nodes_ts = self._nodes_updated_at

        logs = (
            primary_logs
            if is_primary
            else _tail_logs(target_dir, container_name=self.container_name, use_docker_logs=False)
        )
        tr_ds, _ = _discover_dataset_files(
            dataset_dir=self.dataset_dir,
            train_jsonl=self.train_jsonl,
            val_jsonl=self.val_jsonl,
            run_dir=target_dir,
            runs_root=self.runs_root,
            progress=progress,
        )
        # Backfill `total_tokens_planned` and token-exact ETA for active pre-v0.3.0 `progress.json` runs
        # when a companion `<name>.report.json` or matching-epoch reference total_tokens is available.
        if isinstance(progress, dict) and progress.get("total_tokens_planned") is None:
            inferred_planned: int | None = None
            raw_ep = progress.get("epochs")
            epochs_int = raw_ep if (isinstance(raw_ep, int) and not isinstance(raw_ep, bool) and raw_ep >= 1) else 2
            spe_cfg = progress.get("steps_per_epoch")
            tot_cfg = progress.get("total_steps")
            is_truncated_max_steps = (
                isinstance(spe_cfg, int)
                and not isinstance(spe_cfg, bool)
                and spe_cfg > 0
                and isinstance(tot_cfg, int)
                and not isinstance(tot_cfg, bool)
                and tot_cfg > 0
                and tot_cfg != spe_cfg * epochs_int
            )
            if tr_ds is not None and not is_truncated_max_steps:
                ds_parent = tr_ds.parent
                stem_prefix = tr_ds.name
                for suf in (".train.tokens.jsonl", ".train.jsonl"):
                    if stem_prefix.endswith(suf):
                        rep_cand = ds_parent / f"{stem_prefix[:-len(suf)]}.report.json"
                        if _is_confined_file(rep_cand, ds_parent):
                            rep_obj = _read_json(rep_cand) or {}
                            tr_tok_rep = (rep_obj.get("tokens_by_split") or {}).get("train")
                            if (
                                isinstance(tr_tok_rep, int)
                                and not isinstance(tr_tok_rep, bool)
                                and tr_tok_rep > 0
                            ):
                                inferred_planned = tr_tok_rep * epochs_int
                        break
            if inferred_planned is None and reference and isinstance(reference.get("total_tokens"), int):
                ref_steps = reference.get("total_steps") or 0
                cur_steps = progress.get("total_steps") or 0
                if ref_steps > 0 and ref_steps == cur_steps and reference["total_tokens"] > 0:
                    inferred_planned = int(reference["total_tokens"])
            if inferred_planned is not None and inferred_planned > 0:
                progress = dict(progress)
                progress["total_tokens_planned"] = inferred_planned
                if progress.get("phase") == "training":
                    tps_raw = progress.get("tokens_per_s")
                    cum_raw = progress.get("cumulative_tokens")
                    done_train_steps = [
                        int(m["step"])
                        for m in metrics
                        if isinstance(m.get("step"), int)
                        and not isinstance(m.get("step"), bool)
                        and int(m["step"]) > 0
                        and _has_train_metric(m)
                    ]
                    last_done_step = max(done_train_steps, default=0)
                    metrics_tok = sum(
                        int(m["tokens"])
                        for m in metrics
                        if isinstance(m.get("step"), int)
                        and not isinstance(m.get("step"), bool)
                        and int(m["step"]) > 0
                        and isinstance(m.get("tokens"), int)
                        and not isinstance(m.get("tokens"), bool)
                    )
                    recent_rows = progress.get("recent_rows")
                    in_step_tok = (
                        sum(
                            int(r.get("seq_len") or 0)
                            for r in recent_rows
                            if isinstance(r, dict)
                            and isinstance(r.get("step"), int)
                            and int(r["step"]) > last_done_step
                        )
                        if isinstance(recent_rows, list)
                        else 0
                    )
                    raw_cum_f = (
                        float(cum_raw)
                        if (isinstance(cum_raw, (int, float)) and not isinstance(cum_raw, bool))
                        else 0.0
                    )
                    eff_cum = max(raw_cum_f, float(metrics_tok + in_step_tok))
                    if (
                        isinstance(tps_raw, (int, float))
                        and not isinstance(tps_raw, bool)
                        and tps_raw > 0
                        and eff_cum > 0
                    ):
                        rem_tok = max(0.0, float(inferred_planned) - eff_cum)
                        t_eta = rem_tok / float(tps_raw)
                        progress["train_eta_s"] = round(t_eta, 1)
                        # Add remaining periodic/final validation duration if observed in metrics.
                        eval_times = [
                            float(m["eval_s"])
                            for m in metrics
                            if isinstance(m.get("eval_s"), (int, float))
                            and not isinstance(m.get("eval_s"), bool)
                            and float(m["eval_s"]) > 0
                        ]
                        per_ev = eval_times[-1] if eval_times else 0.0
                        eval_steps = sorted(
                            int(m["step"])
                            for m in metrics
                            if isinstance(m.get("step"), int)
                            and not isinstance(m.get("step"), bool)
                            and m.get("test/nll") is not None
                        )
                        cur_s = int(progress.get("step") or 0)
                        tot_s = int(progress.get("total_steps") or 0)
                        first_eval_s = max(1, cur_s, last_done_step + 1)
                        has_val = bool((progress.get("num_val_rows") or 0) > 0 or eval_steps)
                        rem_ev = 0
                        if has_val and tot_s > 0 and first_eval_s <= tot_s:
                            ev_every = progress.get("eval_every")
                            if not (isinstance(ev_every, int) and not isinstance(ev_every, bool) and ev_every > 0) and len(eval_steps) >= 2:
                                diffs = [b - a for a, b in zip(eval_steps, eval_steps[1:]) if b > a]
                                if diffs:
                                    ev_every = diffs[-1]
                            if isinstance(ev_every, int) and not isinstance(ev_every, bool) and ev_every > 0:
                                rem_ev = sum(
                                    1
                                    for s_i in range(first_eval_s, tot_s + 1)
                                    if (s_i % ev_every == 0) or (s_i == tot_s)
                                )
                            else:
                                rem_ev = 1
                        progress["eta_s"] = round(t_eta + rem_ev * per_ev, 1)
        return {
            "server_time": time.time(),
            "run_name": target_dir.name,
            "run_dir": str(target_dir),
            "is_primary_run": is_primary,
            "has_default_reference": self._ref_cache is not None,
            "has_dataset": tr_ds is not None,
            "progress": progress,
            "metrics": metrics,
            "reference": reference,
            "checkpoints": checkpoints,
            "nodes": nodes,
            "nodes_updated_at": nodes_ts,
            "logs": logs,
        }

    def dataset_overview(self, *, run_name: str | None = None) -> dict[str, Any]:
        target_dir = self.resolve_run_dir(run_name)
        progress = _read_json(target_dir / "progress.json")
        tr_path, va_path = _discover_dataset_files(
            dataset_dir=self.dataset_dir,
            train_jsonl=self.train_jsonl,
            val_jsonl=self.val_jsonl,
            run_dir=target_dir,
            runs_root=self.runs_root,
            progress=progress,
        )
        if tr_path is None:
            return {
                "available": False,
                "run_name": target_dir.name,
                "hint": (
                    "Pass --dataset-dir <dir> (or --train-jsonl / --val-jsonl) and optional "
                    "--model-dir <checkpoint-dir> to dsv41_train.monitor to enable Dataset & Loss-Mask Studio."
                ),
            }

        raw_bs = (progress or {}).get("batch_size")
        raw_ep = (progress or {}).get("epochs")
        eff_bs = raw_bs if (isinstance(raw_bs, int) and not isinstance(raw_bs, bool) and raw_bs >= 1) else 4
        eff_ep = raw_ep if (isinstance(raw_ep, int) and not isinstance(raw_ep, bool) and raw_ep >= 1) else 2

        tr_st = tr_path.stat()
        va_st = va_path.stat() if (va_path is not None and va_path.is_file()) else None
        tr_comp = _companion_chat_path(tr_path)
        va_comp = _companion_chat_path(va_path) if va_path is not None else None
        tr_comp_st = tr_comp.stat() if tr_comp is not None else None
        va_comp_st = va_comp.stat() if va_comp is not None else None
        key = (
            str(tr_path.resolve()),
            tr_st.st_mtime_ns,
            tr_st.st_size,
            tr_comp_st.st_mtime_ns if tr_comp_st is not None else None,
            tr_comp_st.st_size if tr_comp_st is not None else None,
            str(va_path.resolve()) if va_st is not None and va_path is not None else None,
            va_st.st_mtime_ns if va_st is not None else None,
            va_st.st_size if va_st is not None else None,
            va_comp_st.st_mtime_ns if va_comp_st is not None else None,
            va_comp_st.st_size if va_comp_st is not None else None,
            str(self.model_dir) if self.model_dir is not None else None,
            self.allow_private_ips,
            eff_bs,
            eff_ep,
        )
        with self._dataset_lock:
            cached = self._dataset_cache.get(key)
            if cached is not None:
                return {**cached, "run_name": target_dir.name}

            audit_full = check_dataset(
                tr_path,
                va_path,
                model_dir=self.model_dir,
                allow_private_ips=self.allow_private_ips,
                batch_size=eff_bs,
                epochs=eff_ep,
                include_rows_index=True,
                max_indexed_rows=_MAX_INDEXED_ROWS,
            )
            rows_index = audit_full.get("rows_index") or {}
            audit = {k: v for k, v in audit_full.items() if k != "rows_index"}
            payload = {
                "available": True,
                "has_tokenizer_decoder": bool(
                    self.model_dir is not None
                    and ((self.model_dir / "tokenizer.json").is_file() or self.model_dir.is_file())
                ),
                "audit": audit,
                "rows_index": rows_index,
            }
            if len(self._dataset_cache) >= 8:
                self._dataset_cache.pop(next(iter(self._dataset_cache)))
            self._dataset_cache[key] = payload
            return {**payload, "run_name": target_dir.name}

    def dataset_row(
        self,
        *,
        split: str = "train",
        index: int = 0,
        max_chars: int = 160_000,
        run_name: str | None = None,
    ) -> dict[str, Any]:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        target_dir = self.resolve_run_dir(run_name)
        progress = _read_json(target_dir / "progress.json")
        tr_path, va_path = _discover_dataset_files(
            dataset_dir=self.dataset_dir,
            train_jsonl=self.train_jsonl,
            val_jsonl=self.val_jsonl,
            run_dir=target_dir,
            runs_root=self.runs_root,
            progress=progress,
        )
        chosen = tr_path if split == "train" else va_path
        if chosen is None or not chosen.is_file():
            raise FileNotFoundError(f"{split} dataset JSONL is not configured or not found")
        clamped_chars = max(2_000, min(2_000_000, int(max_chars)))
        return inspect_dataset_row(
            chosen,
            int(index),
            split=split,
            model_dir=self.model_dir,
            allow_private_ips=self.allow_private_ips,
            max_chars=clamped_chars,
        )


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DeepSeek-V4.1-Flash - DGX Spark Training Monitor</title>
<style>
  :root {
    --bg: #080b12;
    --bg-elev: #0f1420;
    --bg-card: #131927;
    --bg-subtle: #192235;
    --border: #232e45;
    --border-bright: #334366;
    --text: #eef2ff;
    --text-dim: #94a3b8;
    --text-muted: #64748b;
    --cyan: #38bdf8;
    --cyan-glow: rgba(56, 189, 248, 0.25);
    --amber: #f59e0b;
    --violet: #a78bfa;
    --green: #22c55e;
    --red: #ef4444;
    --mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(1200px 600px at 15% -10%, rgba(56,189,248,0.08), transparent 60%),
                radial-gradient(900px 500px at 85% 0%, rgba(167,139,250,0.07), transparent 55%),
                var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
    min-height: 100vh;
    padding: 18px 24px 36px;
  }
  .wrap { max-width: 1520px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .header {
    display: flex; flex-direction: column; gap: 11px;
    padding: 14px 18px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
  }
  .header-top {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  }
  .header-toolbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding-top: 10px; border-top: 1px solid rgba(35, 46, 69, 0.78);
  }
  .toolbar-left, .toolbar-right, .status-strip {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .title-block { display: flex; align-items: center; gap: 14px; min-width: 280px; }
  .logo {
    width: 38px; height: 38px; border-radius: 10px; flex-shrink: 0;
    background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(167,139,250,0.22));
    border: 1px solid var(--border-bright);
    display: grid; place-items: center; font-family: var(--mono); font-weight: 700; color: var(--cyan); font-size: 13px;
  }
  h1 { font-size: 16px; font-weight: 650; letter-spacing: -0.01em; }
  .sub { font-size: 12px; color: var(--text-dim); font-family: var(--mono); margin-top: 2px; }
  .tab-bar {
    display: inline-flex; background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: 8px; padding: 3px; gap: 3px;
  }
  .tab-btn {
    display: inline-flex; align-items: center; gap: 6px;
    background: transparent; color: var(--text-dim); border: none; border-radius: 6px;
    padding: 5px 12px; font-size: 12px; font-weight: 600; font-family: var(--mono); cursor: pointer;
    transition: color 0.15s ease, background 0.15s ease;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { background: var(--bg-subtle); color: var(--cyan); box-shadow: inset 0 0 0 1px var(--border-bright); }
  .tab-badge {
    padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700;
    background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.35);
  }
  .tab-badge.bad {
    background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(239,68,68,0.4);
  }
  .ctrl-select, .ctrl-input {
    background-color: var(--bg-subtle); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font-size: 12px; font-family: var(--mono);
    outline: none; transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .ctrl-select {
    cursor: pointer; appearance: none; -webkit-appearance: none; padding-right: 26px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath fill='%2394a3b8' d='M1 1l4 4 4-4' stroke='%2394a3b8' stroke-width='1.4' fill='none' stroke-linecap='round'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 9px center;
  }
  .ctrl-select:hover, .ctrl-input:hover { border-color: var(--border-bright); }
  .ctrl-select:focus-visible, .ctrl-input:focus {
    border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
  }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600; font-family: var(--mono); border: 1px solid var(--border);
    background: var(--bg-subtle); color: var(--text); font-variant-numeric: tabular-nums;
  }
  .pill.live { border-color: rgba(34,197,94,0.45); background: rgba(34,197,94,0.12); color: #86efac; }
  .pill.eval { border-color: rgba(167,139,250,0.45); background: rgba(167,139,250,0.14); color: #ddd6fe; }
  .pill.load { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); color: #fde68a; }
  .pill.done { border-color: rgba(56,189,248,0.5); background: rgba(56,189,248,0.14); color: #bae6fd; }
  .pill.stale { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); color: #fde68a; }
  .pill.err { border-color: rgba(239,68,68,0.5); background: rgba(239,68,68,0.14); color: #fca5a5; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .dot.pulse { animation: pulse 1.8s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.85); } }

  .tab-view { display: flex; flex-direction: column; gap: 14px; }
  .hidden { display: none !important; }

  .progress-card {
    padding: 15px 18px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .progress-top { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
  .progress-label { font-size: 13px; font-weight: 600; color: var(--text); font-variant-numeric: tabular-nums; }
  .progress-meta { font-family: var(--mono); font-size: 12px; color: var(--text-dim); display: flex; gap: 16px; flex-wrap: wrap; font-variant-numeric: tabular-nums; }
  .bar-track { height: 10px; background: var(--bg-subtle); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill {
    height: 100%; width: 0%; border-radius: 999px; transition: width 0.5s ease;
    background: linear-gradient(90deg, #0284c7, #38bdf8, #a78bfa);
    box-shadow: 0 0 14px var(--cyan-glow);
  }
  .bar-fill.eval {
    background: linear-gradient(90deg, #7c3aed, #a78bfa);
    box-shadow: 0 0 14px rgba(167, 139, 250, 0.35);
  }
  tr.inflight td { background: rgba(56, 189, 248, 0.06); color: var(--text); }
  tr.inflight.eval td { background: rgba(167, 139, 250, 0.08); }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 1180px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi {
    min-width: 0; overflow: hidden;
    padding: 14px 16px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .kpi-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); font-weight: 650;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .kpi-val {
    font-family: var(--mono); font-size: 22px; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .kpi-sub {
    font-family: var(--mono); font-size: 11.5px; color: var(--text-dim); font-variant-numeric: tabular-nums;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .good { color: #4ade80; } .warn { color: #fbbf24; } .bad { color: #f87171; } .accent { color: var(--cyan); }

  .charts-grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; }
  @media (max-width: 1100px) { .charts-grid { grid-template-columns: 1fr; } }
  .panel {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px 18px; display: flex; flex-direction: column; gap: 12px;
  }
  .panel-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .panel-title { font-size: 13px; font-weight: 650; letter-spacing: -0.01em; }
  .legend { display: flex; align-items: center; gap: 9px; font-size: 11px; font-family: var(--mono); color: var(--text-dim); flex-wrap: wrap; }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
  .swatch.dash { border-top: 2px dashed var(--amber); height: 0; background: none; }
  .swatch.dot { width: 7px; height: 7px; border-radius: 50%; }
  .toggle-btn {
    background: var(--bg-subtle); color: var(--text-dim); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 9px; font-size: 11px; font-family: var(--mono); cursor: pointer;
  }
  .toggle-btn:hover { border-color: var(--border-bright); color: var(--text); }
  .chart-box { position: relative; width: 100%; height: 270px; }
  .chart-box.small { height: 125px; }
  svg.chart { width: 100%; height: 100%; display: block; overflow: visible; }
  .tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 20;
    background: rgba(8,11,18,0.95); border: 1px solid var(--border-bright); border-radius: 8px;
    padding: 8px 10px; font-family: var(--mono); font-size: 11px; color: var(--text);
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); white-space: nowrap;
  }

  .nodes-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 1150px) { .nodes-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 600px) { .nodes-grid { grid-template-columns: 1fr; } }
  .node-card {
    padding: 13px 14px; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 10px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .node-top { display: flex; justify-content: space-between; align-items: center; }
  .node-id { display: flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: 12px; font-weight: 650; }
  .rank-tag {
    padding: 1px 6px; border-radius: 5px; background: var(--bg-subtle); border: 1px solid var(--border-bright);
    color: var(--cyan); font-size: 11px;
  }
  .meter-row { display: flex; flex-direction: column; gap: 3px; }
  .meter-lbl { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--text-dim); font-variant-numeric: tabular-nums; }
  .mini-track { height: 6px; background: var(--bg-subtle); border-radius: 999px; overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 999px; transition: width 0.4s ease; }
  .node-foot { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--text-dim); padding-top: 2px; border-top: 1px solid rgba(35,46,69,0.6); font-variant-numeric: tabular-nums; }

  .bottom-grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; align-items: stretch; }
  @media (max-width: 1100px) { .bottom-grid { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; font-variant-numeric: tabular-nums; }
  th { text-align: left; color: var(--text-muted); font-weight: 600; font-size: 11px; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  td { padding: 6px 8px; border-bottom: 1px solid rgba(35,46,69,0.5); color: var(--text-dim); }
  td.num, th.num { text-align: right; }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover td { background: rgba(56, 189, 248, 0.06); color: var(--text); }
  tr.selected-row td { background: rgba(56, 189, 248, 0.13); color: var(--text); }
  .console {
    background: #070a10; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font-family: var(--mono); font-size: 11px; line-height: 1.5; color: #cbd5e1;
    height: 220px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }
  .ckpt-list { display: flex; flex-direction: column; gap: 6px; max-height: 195px; overflow-y: auto; }
  .ckpt-item {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 6px 10px; border-radius: 7px; background: var(--bg-elev); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px;
  }
  .ckpt-item.best { border-color: rgba(34,197,94,0.45); background: rgba(34,197,94,0.06); }
  .badge-best {
    padding: 1px 6px; border-radius: 4px; background: rgba(34,197,94,0.18); color: #86efac;
    border: 1px solid rgba(34,197,94,0.4); font-size: 10px; font-weight: 700;
  }
  .mini-btn {
    background: var(--bg-subtle); color: var(--text-dim); border: 1px solid var(--border);
    border-radius: 5px; padding: 2px 7px; font-size: 10px; font-family: var(--mono); cursor: pointer;
  }
  .mini-btn:hover { border-color: var(--border-bright); color: var(--text); }

  /* Dataset & Loss-Mask Studio */
  .studio-grid { display: grid; grid-template-columns: 460px minmax(0, 1fr); gap: 14px; align-items: start; }
  @media (max-width: 1140px) { .studio-grid { grid-template-columns: minmax(0, 1fr); } }
  .explorer-controls { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
  .explorer-controls > * { min-width: 0; width: 100%; }
  .hist-bars { display: flex; flex-direction: column; gap: 5px; padding: 8px 10px; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px; }
  .hist-row { display: grid; grid-template-columns: 74px minmax(0, 1fr) 44px; align-items: center; gap: 8px; font-family: var(--mono); font-size: 11px; }
  .row-table-box { max-height: 410px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; background: var(--bg-elev); }
  .row-table-box thead th { position: sticky; top: 0; background: var(--bg-elev); z-index: 2; }
  .mask-viewer {
    background: #070a10; border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    max-height: 640px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px;
  }
  .mask-span {
    display: flex; flex-direction: column; gap: 6px;
    border-radius: 7px; padding: 9px 12px; font-family: var(--mono); font-size: 12px;
    white-space: normal; border: 1px solid var(--border);
  }
  .mask-span.train {
    background: rgba(34, 197, 94, 0.075); border-color: rgba(34, 197, 94, 0.36); color: #ecfdf5;
  }
  .mask-span.masked {
    background: rgba(15, 20, 32, 0.88); border-color: rgba(35, 46, 69, 0.72); color: #94a3b8;
  }
  .span-head {
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 5px; border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 10.5px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
  }
  .span-tag {
    display: inline-flex; align-items: center; gap: 6px; padding: 1px 7px; border-radius: 4px;
  }
  .mask-span.train .span-tag { background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.35); }
  .mask-span.masked .span-tag { background: rgba(100, 116, 139, 0.16); color: #94a3b8; border: 1px solid rgba(100, 116, 139, 0.3); }
  .mask-span.train .span-head { color: #86efac; }
  .mask-span.masked .span-head { color: #64748b; }
  .span-body {
    white-space: pre-wrap; word-break: break-word; line-height: 1.55; font-size: 12px;
  }
  .tok-special {
    display: inline-block; padding: 0 5px; margin: 0 1px; border-radius: 4px;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.32);
    color: #7dd3fc; font-size: 11px; font-weight: 600;
  }
  .tok-think-tag {
    display: inline-block; padding: 0 5px; border-radius: 4px;
    background: rgba(167, 139, 250, 0.18); border: 1px solid rgba(167, 139, 250, 0.38);
    color: #ddd6fe; font-size: 11px; font-weight: 600;
  }
  .tok-think-body {
    color: #c4b5fd;
  }
  .tok-dsml {
    color: #fcd34d;
  }
  .toggle-btn.active-filter {
    border-color: rgba(34, 197, 94, 0.5); color: #86efac; background: rgba(34, 197, 94, 0.12);
  }
  .alert-box {
    padding: 10px 14px; border-radius: 8px; font-family: var(--mono); font-size: 12px;
    border: 1px solid rgba(239,68,68,0.45); background: rgba(239,68,68,0.1); color: #fecaca;
  }
  .alert-box.warn-box {
    border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.1); color: #fde68a;
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="header">
    <div class="header-top">
      <div class="title-block">
        <div class="logo">V4.1</div>
        <div>
          <h1 id="run-title">DeepSeek-V4.1-Flash - DGX Spark LoRA SFT</h1>
          <div class="sub" id="run-sub">Loading telemetry...</div>
        </div>
      </div>
      <div class="status-strip">
        <span class="pill" id="phase-pill"><span class="dot pulse"></span><span id="phase-text">CONNECTING</span></span>
        <span class="pill" id="elapsed-pill" title="Wall-clock elapsed since run start">Elapsed --</span>
        <span class="pill" id="eta-pill" title="Token-exact remaining wall-clock estimate">ETA --</span>
        <span class="pill" id="fresh-pill" title="Time since last progress.json update">Sync --</span>
      </div>
    </div>
    <div class="header-toolbar">
      <div class="toolbar-left">
        <div class="tab-bar" role="tablist">
          <button class="tab-btn active" id="tab-btn-train" type="button">Training &amp; Cluster</button>
          <button class="tab-btn" id="tab-btn-dataset" type="button">
            <span>Dataset &amp; Loss-Mask</span>
            <span class="tab-badge hidden" id="tab-ds-badge">PASS</span>
          </button>
        </div>
        <span class="pill hidden" id="h2h-pill" title="Head-to-head comparison against active reference run"></span>
      </div>
      <div class="toolbar-right">
        <select class="ctrl-select" id="run-select" title="Switch active or historical run"></select>
        <select class="ctrl-select" id="ref-select" title="Select reference overlay run">
          <option value="default">Ref: Default</option>
          <option value="none">Ref: None</option>
        </select>
      </div>
    </div>
  </header>

  <main id="view-train" class="tab-view">
    <section class="progress-card">
      <div class="progress-top">
        <div class="progress-label" id="prog-label">Waiting for rank 0 progress.json...</div>
        <div class="progress-meta">
          <span id="prog-rows">Rows: --</span>
          <span id="prog-tokens">Tokens: --</span>
          <span id="prog-current">Active row: --</span>
          <span id="prog-savings">Reference cost: none</span>
        </div>
      </div>
      <div class="bar-track"><div class="bar-fill" id="prog-bar"></div></div>
    </section>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-title">Train NLL</div>
        <div class="kpi-val accent" id="kpi-train-nll">--</div>
        <div class="kpi-sub" id="kpi-train-sub">Reference: --</div>
      </div>
      <div class="kpi">
        <div class="kpi-title">Validation NLL</div>
        <div class="kpi-val" style="color:var(--violet)" id="kpi-val-nll">--</div>
        <div class="kpi-sub" id="kpi-val-sub">Step-0 baseline: --</div>
      </div>
      <div class="kpi">
        <div class="kpi-title">Throughput</div>
        <div class="kpi-val" id="kpi-tps">--</div>
        <div class="kpi-sub" id="kpi-opt-sub">LR -- - gnorm --</div>
      </div>
      <div class="kpi">
        <div class="kpi-title">Peak CUDA &amp; Power</div>
        <div class="kpi-val" id="kpi-mem">--</div>
        <div class="kpi-sub" id="kpi-cluster-sub">Swap: -- - Power: --</div>
      </div>
    </section>

    <section class="charts-grid">
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">Loss Curve</div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:var(--cyan)"></span><span id="leg-live-train">Live Train (EMA)</span></span>
            <span class="legend-item"><span class="swatch dot" style="background:var(--violet)"></span><span id="leg-live-val">Live Val</span></span>
            <span class="legend-item" id="leg-ref-train-wrap"><span class="swatch dash"></span><span id="leg-ref-train">Reference Train (EMA)</span></span>
            <span class="legend-item" id="leg-ref-val-wrap"><span class="swatch dot" style="background:var(--amber)"></span><span id="leg-ref-val">Reference Val</span></span>
            <button class="toggle-btn" id="smooth-btn" type="button">Smooth: ON</button>
            <button class="toggle-btn" id="zoom-btn" type="button">View: Full</button>
          </div>
        </div>
        <div class="chart-box" id="loss-box">
          <svg class="chart" id="loss-svg"></svg>
          <div class="tooltip" id="loss-tip"></div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">Gradient Norm &amp; Learning Rate</div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:var(--green)"></span>grad_norm</span>
            <span class="legend-item"><span class="swatch dash"></span>LR</span>
          </div>
        </div>
        <div class="chart-box small" id="gnorm-box">
          <svg class="chart" id="gnorm-svg"></svg>
          <div class="tooltip" id="gnorm-tip"></div>
        </div>
        <div class="panel-head" style="margin-top:4px">
          <div class="panel-title" id="mem-chart-title">Max-Rank Peak CUDA (GiB) &amp; Step Duration</div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:var(--cyan)"></span>Peak GiB (112 cap)</span>
            <span class="legend-item"><span class="swatch dash"></span>Step s</span>
          </div>
        </div>
        <div class="chart-box small" id="mem-box">
          <svg class="chart" id="mem-svg"></svg>
          <div class="tooltip" id="mem-tip"></div>
        </div>
      </div>
    </section>

    <section class="panel hidden" id="group-val-panel">
      <div class="panel-head">
        <div class="panel-title">Stratified Per-Group Validation NLL</div>
        <div class="legend" id="group-val-sub">Tracks domain improvement and general-anchor retention across eval steps</div>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th>Group</th>
              <th class="num">Val Rows</th>
              <th class="num">Step-0 NLL</th>
              <th class="num" id="group-latest-th">Latest NLL</th>
              <th class="num">Delta vs Step-0</th>
              <th class="num" id="group-ref-th">Ref Group NLL</th>
            </tr>
          </thead>
          <tbody id="group-val-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div class="panel-title" id="cluster-panel-title">DGX Spark Cluster Telemetry (200GbE Fabric)</div>
        <div class="legend" id="cluster-summary">Polling nodes...</div>
      </div>
      <div class="nodes-grid" id="nodes-grid"></div>
    </section>

    <section class="bottom-grid">
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">Recent Microbatch Rows (Live Row Ticker)</div>
          <div class="legend" id="ticker-sub">Updates on every completed sequence</div>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Step</th><th>MB</th><th class="num">Total Tok</th><th class="num">Loss Tok</th>
                <th class="num">Row NLL</th><th class="num">Time</th><th class="num" id="th-cluster-tps">Cluster Tok/s</th>
              </tr>
            </thead>
            <tbody id="rows-tbody">
              <tr><td colspan="7" style="text-align:center;padding:18px;color:var(--text-muted)">Waiting for first completed row...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">Checkpoints &amp; Rank 0 Live Console</div>
          <div class="legend" id="ckpt-summary">0 checkpoints</div>
        </div>
        <div class="ckpt-list" id="ckpt-list"></div>
        <div class="console" id="console-box">Waiting for logs...</div>
      </div>
    </section>
  </main>

  <main id="view-dataset" class="tab-view hidden">
    <section class="panel" id="ds-empty-panel">
      <div class="panel-head">
        <div class="panel-title">Dataset &amp; Loss-Mask Studio</div>
      </div>
      <div id="ds-empty-msg" style="font-family:var(--mono);font-size:12px;color:var(--text-dim)">Loading dataset audit...</div>
    </section>

    <div id="ds-loaded-wrap" class="tab-view hidden">
      <section class="kpi-grid">
        <div class="kpi">
          <div class="kpi-title">Audit Status</div>
          <div class="kpi-val" id="ds-kpi-status">--</div>
          <div class="kpi-sub" id="ds-kpi-mode">Mode: --</div>
        </div>
        <div class="kpi">
          <div class="kpi-title">Train Split</div>
          <div class="kpi-val accent" id="ds-kpi-train">--</div>
          <div class="kpi-sub" id="ds-kpi-train-sub">--</div>
        </div>
        <div class="kpi">
          <div class="kpi-title">Val &amp; Leakage</div>
          <div class="kpi-val" style="color:var(--violet)" id="ds-kpi-val">--</div>
          <div class="kpi-sub" id="ds-kpi-leak">--</div>
        </div>
        <div class="kpi">
          <div class="kpi-title">Est. Runtime</div>
          <div class="kpi-val" id="ds-kpi-est8">--</div>
          <div class="kpi-sub" id="ds-kpi-est4">--</div>
        </div>
      </section>

      <div id="ds-alerts" class="tab-view"></div>

      <section class="studio-grid">
        <div class="panel">
          <div class="panel-head">
            <div class="panel-title">Split Explorer &amp; Length Histogram</div>
            <span class="sub" id="ds-rows-count-lbl" style="margin:0">-- rows</span>
          </div>
          <div class="explorer-controls">
            <select class="ctrl-select" id="ds-split-select">
              <option value="train">Split: Train</option>
              <option value="val">Split: Val</option>
            </select>
            <select class="ctrl-select" id="ds-group-filter">
              <option value="">All groups</option>
            </select>
            <select class="ctrl-select" id="ds-sort-select">
              <option value="index">Sort: Row #</option>
              <option value="len_desc">Sort: Longest first</option>
              <option value="len_asc">Sort: Shortest first</option>
              <option value="sup_desc">Sort: Highest Sup %</option>
              <option value="sup_asc">Sort: Lowest Sup %</option>
            </select>
            <input class="ctrl-input" id="ds-search-input" type="text" placeholder="Filter group / id / #..." />
          </div>
          <div class="hist-bars" id="ds-hist-bars"></div>
          <div class="row-table-box">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Group</th>
                  <th class="num">Tokens</th>
                  <th class="num">Loss Tok</th>
                  <th class="num">Sup %</th>
                </tr>
              </thead>
              <tbody id="ds-rows-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <div class="panel-title" id="ds-row-title">Loss-Mask Span Inspector</div>
            <div class="legend">
              <span class="legend-item"><span class="swatch" style="background:var(--green)"></span>Supervised (w &gt; 0)</span>
              <span class="legend-item"><span class="swatch" style="background:#64748b"></span>Masked (w = 0)</span>
              <button class="toggle-btn" id="ds-sup-only-btn" type="button">Spans: All</button>
              <button class="toggle-btn" id="ds-prev-btn" type="button">Prev</button>
              <button class="toggle-btn" id="ds-next-btn" type="button">Next</button>
              <button class="toggle-btn hidden" id="ds-full-btn" type="button">Load Full Row</button>
            </div>
          </div>
          <div class="sub" id="ds-row-meta">Select a row to inspect supervised vs masked spans.</div>
          <div class="mask-viewer" id="ds-mask-viewer"></div>
        </div>
      </section>
    </div>
  </main>
</div>

<script>
let activeTab = 'train';
let selectedRun = '';
let selectedRef = 'default';
let zoomLive = false;
let smoothRef = true;
let lastState = null;
let runsCatalog = [];

let dsOverview = null;
let dsSplit = 'train';
let dsGroupFilter = '';
let dsSortMode = 'index';
let dsSearchQuery = '';
let dsSupOnly = false;
let dsLastRowPayload = null;
let dsRowIndex = 0;
let pollSeq = 0;
let dsOverviewSeq = 0;
let dsRowSeq = 0;

function escHtml(v) {
  return String(v ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function fmtHours(h) {
  if (h == null || !isFinite(h) || h < 0) return '--';
  if (h === 0 || h < (1 / 60)) return '< 1m';
  if (h < 1.0) return `~${Math.max(1, Math.round(h * 60))}m`;
  return `~${h.toFixed(1)}h`;
}

function formatSpanHtml(rawText) {
  let clean = String(rawText ?? '').replace(/^\\n+|\\n+$/g, '');
  const escaped = escHtml(clean);
  // In V4.1 templates, `<think>` sits at the tail of the masked prompt span while the supervised span
  // opens directly with reasoning text followed by `</think>`. Highlight leading pre-`</think>` reasoning,
  // self-contained `<think>...</think>` blocks, and trailing `<think>` tags in a single non-overlapping pass.
  const firstOpen = escaped.indexOf('&lt;think&gt;');
  const firstClose = escaped.indexOf('&lt;/think&gt;');
  let head = '';
  let rest = escaped;
  if (firstClose !== -1 && (firstOpen === -1 || firstClose < firstOpen)) {
    const pre = escaped.slice(0, firstClose);
    rest = escaped.slice(firstClose + '&lt;/think&gt;'.length);
    head = (pre ? `<span class="tok-think-body">${pre}</span>` : '') +
      '<span class="tok-think-tag">&lt;/think&gt;</span>';
  }
  rest = rest.replace(/(&lt;think&gt;)([\\s\\S]*?)(?:(&lt;\\/think&gt;)|$)/g, (_m, openT, body, closeT) => {
    const bodyHtml = body ? `<span class="tok-think-body">${body}</span>` : '';
    const closeHtml = closeT ? `<span class="tok-think-tag">${closeT}</span>` : '';
    return `<span class="tok-think-tag">${openT}</span>${bodyHtml}${closeHtml}`;
  });
  let html = head + rest;
  // Highlight DSML tool invocations (including quoted attributes escaped as `&quot;`) and chat tool markers.
  html = html.replace(/(&lt;\\/?(?:\\uff5c\\s*DSML\\s*\\uff5c(?:(?!&lt;|&gt;|<|>)[^\\n])*?|tool_call(?:(?!&lt;|&gt;|<|>)[^\\n])*?|tool_result)&gt;)/g,
    m => `<span class="tok-dsml">${m}</span>`
  );
  // Highlight V4.1 sentence / role special tokens (<｜...｜>, <BOS>, <EOS>), excluding <｜DSML｜>.
  html = html.replace(/(&lt;(?:\\uff5c(?!\\s*DSML\\s*\\uff5c)(?:(?!&lt;|&gt;|<|>|\\uff5c)[^\\n])+?\\uff5c|BOS|EOS)&gt;)/g,
    m => `<span class="tok-special">${m}</span>`
  );
  return html;
}

function fmtDur(sec) {
  if (sec == null || !isFinite(sec) || sec < 0) return '--';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2,'0')}m`;
  if (m > 0) return `${m}m ${String(s).padStart(2,'0')}s`;
  return `${s}s`;
}
function fmtInt(n) { return n == null ? '--' : Math.round(n).toLocaleString(); }
function fmtTok(n) {
  if (n == null) return '--';
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return String(Math.round(n));
}

function emaSeries(pts, alpha) {
  const out = [];
  let acc = null;
  for (const p of pts) {
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
    acc = acc == null ? p[1] : alpha * p[1] + (1 - alpha) * acc;
    out.push([p[0], acc]);
  }
  return out;
}

function inferWorldSize(st) {
  const p = (st && st.progress) || {};
  if (Number.isInteger(p.world_size) && p.world_size > 0) return p.world_size;
  if (st && Array.isArray(st.nodes) && st.nodes.length > 0) return st.nodes.length;
  return 8;
}

function inferTotalSteps(st) {
  const p = (st && st.progress) || {};
  if (Number.isInteger(p.total_steps) && p.total_steps > 0) return p.total_steps;
  if (st && st.reference && st.reference.total_steps > 0) return st.reference.total_steps;
  const ms = (st && st.metrics) || [];
  return Math.max(1, ...ms.map(m => m.step || 0));
}

function updateZoomBtnText(st) {
  const tot = inferTotalSteps(st);
  document.getElementById('zoom-btn').textContent = zoomLive ? 'View: Zoom Live' : `View: Full 0-${tot}`;
}

document.getElementById('tab-btn-train').addEventListener('click', () => switchTab('train'));
document.getElementById('tab-btn-dataset').addEventListener('click', () => switchTab('dataset'));

function switchTab(tab) {
  activeTab = tab;
  document.getElementById('tab-btn-train').classList.toggle('active', tab === 'train');
  document.getElementById('tab-btn-dataset').classList.toggle('active', tab === 'dataset');
  document.getElementById('view-train').classList.toggle('hidden', tab !== 'train');
  document.getElementById('view-dataset').classList.toggle('hidden', tab !== 'dataset');
  if (tab === 'dataset') {
    loadDatasetOverview();
  } else if (lastState) {
    updateUI(lastState);
  }
}

function syncRefSelectOptions() {
  const refSel = document.getElementById('ref-select');
  const activeRunName = selectedRun || (runsCatalog[0] && runsCatalog[0].name) || '';
  if (selectedRef === `run:${activeRunName}`) {
    selectedRef = 'default';
  }
  const prevRef = selectedRef;
  let refOpts = '<option value="default">Ref: Default</option><option value="none">Ref: None</option>';
  for (const r of runsCatalog) {
    if (r.name !== activeRunName) {
      refOpts += `<option value="run:${escHtml(r.name)}">Ref: ${escHtml(r.name)}</option>`;
    }
  }
  refSel.innerHTML = refOpts;
  if ([...refSel.options].some(o => o.value === prevRef)) {
    refSel.value = prevRef;
  } else {
    selectedRef = 'default';
    refSel.value = 'default';
  }
}

document.getElementById('run-select').addEventListener('change', (ev) => {
  selectedRun = ev.target.value;
  syncRefSelectOptions();
  dsOverview = null;
  dsGroupFilter = '';
  dsRowIndex = 0;
  poll();
  if (activeTab === 'dataset') loadDatasetOverview();
});

document.getElementById('ref-select').addEventListener('change', (ev) => {
  selectedRef = ev.target.value;
  poll();
});

document.getElementById('smooth-btn').addEventListener('click', () => {
  smoothRef = !smoothRef;
  document.getElementById('smooth-btn').textContent = smoothRef ? 'Smooth: ON' : 'Smooth: OFF';
  if (lastState) renderLossChart(lastState);
});
document.getElementById('zoom-btn').addEventListener('click', () => {
  zoomLive = !zoomLive;
  if (lastState) {
    updateZoomBtnText(lastState);
    renderLossChart(lastState);
  }
});

async function copyTextWithFeedback(btn, text) {
  const orig = btn.textContent;
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = 'Copied';
  } catch (_) {
    window.prompt('Copy command:', text);
  }
  setTimeout(() => { btn.textContent = orig; }, 1400);
}

function renderLossChart(st) {
  const svg = document.getElementById('loss-svg');
  const box = document.getElementById('loss-box');
  const tip = document.getElementById('loss-tip');
  const W = Math.max(360, box.clientWidth || 720);
  const H = box.clientHeight || 270;
  const pad = { l: 46, r: 16, t: 12, b: 28 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const worldSize = inferWorldSize(st);
  const liveTag = `${worldSize}-Spark`;
  const refLabel = (st.reference && st.reference.label) ? st.reference.label : 'Reference';
  const hasRef = Boolean(st.reference && Array.isArray(st.reference.points) && st.reference.points.length);

  document.getElementById('leg-ref-train-wrap').classList.toggle('hidden', !hasRef);
  document.getElementById('leg-ref-val-wrap').classList.toggle('hidden', !hasRef);

  const liveMetrics = st.metrics || [];
  const liveTrain = liveMetrics.filter(m => m.train_mean_nll != null && m.step > 0);
  const liveVal = liveMetrics.filter(m => m['test/nll'] != null);
  const refPts = hasRef ? st.reference.points : [];
  const refTrain = refPts.filter(p => p.train_mean_nll != null);
  const refVal = refPts.filter(p => p['test/nll'] != null);

  const maxLiveStep = Math.max(
    1,
    ...liveMetrics.map(m => m.step || 0),
    st.progress ? (st.progress.step || 0) : 0
  );
  const totalSteps = inferTotalSteps(st);
  const xMax = zoomLive ? Math.max(5, Math.ceil(maxLiveStep * 1.15)) : Math.max(totalSteps, maxLiveStep);

  const allY = [
    ...liveTrain.map(d => d.train_mean_nll),
    ...liveVal.map(d => d['test/nll']),
    ...(zoomLive ? refTrain.filter(d => d.step <= xMax) : refTrain).map(d => d.train_mean_nll),
    ...(zoomLive ? refVal.filter(d => d.step <= xMax) : refVal).map(d => d['test/nll']),
  ].filter(v => isFinite(v));

  let yMin = allY.length ? Math.min(...allY) : 0.0;
  let yMax = allY.length ? Math.max(...allY) : 2.0;
  const ySpan = Math.max(0.08, yMax - yMin);
  yMin = Math.max(0, yMin - ySpan * 0.08);
  yMax = yMax + ySpan * 0.08;

  const sx = x => pad.l + (Math.min(x, xMax) / Math.max(1, xMax)) * iw;
  const sy = y => pad.t + ih - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * ih;
  const toPath = pts => pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yp = sy(yv).toFixed(1);
    grid += `<line x1="${pad.l}" y1="${yp}" x2="${W-pad.r}" y2="${yp}" stroke="#1d273b" stroke-width="1"/>`;
    grid += `<text x="${pad.l-8}" y="${Number(yp)+4}" fill="#64748b" font-size="10" font-family="var(--mono)" text-anchor="end">${yv.toFixed(2)}</text>`;
  }
  const stepsPerEpoch = (st.progress && st.progress.steps_per_epoch) || Math.max(1, Math.round(totalSteps / ((st.progress && st.progress.epochs) || 2)));
  let xTicks = [];
  if (!zoomLive && stepsPerEpoch > 0 && xMax >= stepsPerEpoch) {
    let tickStep = Math.max(1, Math.round(stepsPerEpoch / 2));
    while (xMax / tickStep > 8) tickStep *= 2;
    for (let xv = 0; xv <= xMax; xv += tickStep) xTicks.push(xv);
    if (xTicks[xTicks.length - 1] !== xMax) {
      if (xTicks.length > 1 && (xMax - xTicks[xTicks.length - 1]) < xMax * 0.08) {
        xTicks[xTicks.length - 1] = xMax;
      } else {
        xTicks.push(xMax);
      }
    }
  } else {
    for (let i = 0; i <= 5; i++) xTicks.push(Math.round((i / 5) * xMax));
  }
  xTicks = [...new Set(xTicks)];
  for (const xv of xTicks) {
    const xp = sx(xv).toFixed(1);
    grid += `<line x1="${xp}" y1="${pad.t}" x2="${xp}" y2="${H-pad.b}" stroke="#172033" stroke-width="1"/>`;
    grid += `<text x="${xp}" y="${H-8}" fill="#64748b" font-size="10" font-family="var(--mono)" text-anchor="middle">${xv}</text>`;
  }
  if (stepsPerEpoch > 0 && xMax / stepsPerEpoch <= 20) {
    for (let ep = 1; ep * stepsPerEpoch < xMax; ep++) {
      const ex = sx(ep * stepsPerEpoch).toFixed(1);
      grid += `<line x1="${ex}" y1="${pad.t}" x2="${ex}" y2="${H-pad.b}" stroke="rgba(148,163,184,0.28)" stroke-dasharray="3 3" stroke-width="1"/>`;
      grid += `<text x="${Number(ex)+4}" y="${pad.t+10}" fill="#94a3b8" font-size="9" font-family="var(--mono)">Ep ${ep+1}</text>`;
    }
  }

  const refTrainVis = refTrain.filter(d => d.step <= xMax);
  const refValVis = refVal.filter(d => d.step <= xMax);
  const refEmaPts = emaSeries(refTrain.map(d => [d.step, d.train_mean_nll]), 0.22);
  const liveEmaPts = emaSeries(liveTrain.map(d => [d.step, d.train_mean_nll]), 0.28);
  const refEmaByStep = new Map(refEmaPts.map(p => [p[0], p[1]]));
  const liveEmaByStep = new Map(liveEmaPts.map(p => [p[0], p[1]]));

  document.getElementById('leg-live-train').textContent = (smoothRef && liveTrain.length >= 4) ? `${liveTag} Train (EMA)` : `${liveTag} Train (raw)`;
  document.getElementById('leg-live-val').textContent = `${liveTag} Val`;
  document.getElementById('leg-ref-train').textContent = smoothRef ? `${refLabel} Train (EMA)` : `${refLabel} Train (raw)`;
  document.getElementById('leg-ref-val').textContent = `${refLabel} Val`;

  let paths = '';
  if (refTrainVis.length > 1) {
    const rawRefPts = refTrainVis.map(d => [d.step, d.train_mean_nll]);
    const visRefEma = refEmaPts.filter(p => p[0] <= xMax);
    if (smoothRef) {
      paths += `<path d="${toPath(rawRefPts)}" fill="none" stroke="rgba(245,158,11,0.20)" stroke-width="1.1"/>`;
      paths += `<path d="${toPath(visRefEma)}" fill="none" stroke="rgba(245,158,11,0.85)" stroke-width="1.8" stroke-dasharray="5 3"/>`;
    } else {
      paths += `<path d="${toPath(rawRefPts)}" fill="none" stroke="rgba(245,158,11,0.62)" stroke-width="1.6" stroke-dasharray="4 3"/>`;
    }
  }
  for (const d of refValVis) {
    paths += `<circle cx="${sx(d.step).toFixed(1)}" cy="${sy(d['test/nll']).toFixed(1)}" r="3.4" fill="#f59e0b" opacity="0.9"/>`;
  }
  if (liveTrain.length > 1) {
    const rawLivePts = liveTrain.map(d => [d.step, d.train_mean_nll]);
    if (smoothRef && rawLivePts.length >= 4) {
      paths += `<path d="${toPath(rawLivePts)}" fill="none" stroke="rgba(56,189,248,0.32)" stroke-width="1.2"/>`;
      paths += `<path d="${toPath(liveEmaPts)}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>`;
    } else {
      paths += `<path d="${toPath(rawLivePts)}" fill="none" stroke="#38bdf8" stroke-width="2.4"/>`;
    }
  }
  for (const d of liveTrain) {
    paths += `<circle cx="${sx(d.step).toFixed(1)}" cy="${sy(d.train_mean_nll).toFixed(1)}" r="2.6" fill="#38bdf8" opacity="${smoothRef && liveTrain.length >= 4 ? '0.65' : '1'}"/>`;
  }
  if (liveVal.length > 1) {
    paths += `<path d="${toPath(liveVal.map(d => [d.step, d['test/nll']]))}" fill="none" stroke="#a78bfa" stroke-width="2" stroke-dasharray="2 2"/>`;
  }
  for (const d of liveVal) {
    const cx = sx(d.step).toFixed(1), cy = sy(d['test/nll']).toFixed(1);
    paths += `<rect x="${Number(cx)-4}" y="${Number(cy)-4}" width="8" height="8" transform="rotate(45 ${cx} ${cy})" fill="#a78bfa" stroke="#080b12" stroke-width="1"/>`;
  }

  svg.innerHTML = `${grid}${paths}<line id="xhair" x1="0" y1="${pad.t}" x2="0" y2="${H-pad.b}" stroke="#334366" stroke-dasharray="3 3" visibility="hidden"/>`;

  const byStepLive = new Map(liveMetrics.map(m => [m.step, m]));
  const byStepRef = new Map(refPts.map(p => [p.step, p]));
  svg.onmousemove = (ev) => {
    const rect = svg.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    if (mx < pad.l || mx > W - pad.r) {
      tip.style.display = 'none';
      const xhHide = svg.querySelector('#xhair');
      if (xhHide) xhHide.setAttribute('visibility', 'hidden');
      return;
    }
    const step = Math.max(0, Math.min(xMax, Math.round(((mx - pad.l) / iw) * xMax)));
    const xh = svg.querySelector('#xhair');
    if (xh) { xh.setAttribute('x1', sx(step)); xh.setAttribute('x2', sx(step)); xh.setAttribute('visibility', 'visible'); }
    const lm = byStepLive.get(step);
    const rm = byStepRef.get(step);
    const lEma = liveEmaByStep.get(step);
    const rEma = refEmaByStep.get(step);
    let html = `<div style="color:#eef2ff;font-weight:700;margin-bottom:3px">Step ${step}</div>`;
    if (lm && lm.train_mean_nll != null) {
      const emaTag = (smoothRef && lEma != null && liveTrain.length >= 4) ? ` (EMA ${lEma.toFixed(4)})` : '';
      html += `<div style="color:#38bdf8">${escHtml(liveTag)} Train: ${lm.train_mean_nll.toFixed(4)}${emaTag}</div>`;
    }
    if (lm && lm['test/nll'] != null) html += `<div style="color:#a78bfa">${escHtml(liveTag)} Val: ${lm['test/nll'].toFixed(4)}</div>`;
    if (rm && rm.train_mean_nll != null) {
      const emaTag = (smoothRef && rEma != null) ? ` (EMA ${rEma.toFixed(4)})` : '';
      html += `<div style="color:#f59e0b">${escHtml(refLabel)} Train: ${rm.train_mean_nll.toFixed(4)}${emaTag}</div>`;
    }
    if (rm && rm['test/nll'] != null) html += `<div style="color:#fbbf24">${escHtml(refLabel)} Val: ${rm['test/nll'].toFixed(4)}</div>`;
    if (lm && lm.grad_norm != null) {
      const dur = lm.train_step_s != null ? `${fmtDur(lm.train_step_s)} train` : `${fmtDur(lm.step_s)}${lm['test/nll'] != null ? ' incl. eval' : ''}`;
      html += `<div style="color:#94a3b8">grad_norm: ${Number(lm.grad_norm).toFixed(4)} - ${escHtml(dur)}</div>`;
    }
    tip.innerHTML = html;
    tip.style.display = 'block';
    const left = mx + 14 + tip.offsetWidth > W ? mx - tip.offsetWidth - 14 : mx + 14;
    tip.style.left = Math.max(6, left) + 'px';
    tip.style.top = '14px';
  };
  svg.onmouseleave = () => {
    tip.style.display = 'none';
    const xh = svg.querySelector('#xhair');
    if (xh) xh.setAttribute('visibility', 'hidden');
  };
}

function renderMiniLine(svgId, series, opts) {
  const svg = document.getElementById(svgId);
  const tip = opts.tipId ? document.getElementById(opts.tipId) : null;
  const W = Math.max(260, svg.parentElement.clientWidth || 420);
  const H = svg.parentElement.clientHeight || 125;
  const clean = (series || []).filter(p => p && typeof p[0] === 'number' && isFinite(p[0]) && typeof p[1] === 'number' && isFinite(p[1]));
  const sec = (opts.secondary || []).filter(p => p && typeof p[0] === 'number' && isFinite(p[0]) && typeof p[1] === 'number' && isFinite(p[1]));
  const pad = { l: 42, r: sec.length ? 48 : 12, t: 10, b: 22 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  if (!clean.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#64748b" font-size="11" font-family="var(--mono)" text-anchor="middle">Waiting for step 1...</text>`;
    svg.onmousemove = null;
    svg.onmouseleave = null;
    if (tip) tip.style.display = 'none';
    return;
  }
  const xs = clean.map(p => p[0]);
  const ys = clean.map(p => p[1]);
  const xMin = Math.min(...xs), xMax = Math.max(xMin + 1, ...xs);
  let yMin = opts.yMin != null ? Math.min(opts.yMin, ...ys) : Math.min(...ys);
  let yMax = opts.yMax != null ? Math.max(opts.yMax, ...ys) : Math.max(...ys);
  if (yMax <= yMin) yMax = yMin + 1;

  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * iw;
  const sy = y => pad.t + ih - ((y - yMin) / (yMax - yMin)) * ih;

  let out = '';
  for (let i = 0; i <= 2; i++) {
    const yv = yMin + (i / 2) * (yMax - yMin);
    const yp = sy(yv).toFixed(1);
    out += `<line x1="${pad.l}" y1="${yp}" x2="${W-pad.r}" y2="${yp}" stroke="#1d273b" stroke-width="1"/>`;
    out += `<text x="${pad.l-6}" y="${Number(yp)+3}" fill="#64748b" font-size="10" font-family="var(--mono)" text-anchor="end">${yv.toFixed(opts.dec ?? 2)}</text>`;
  }
  const xTicks = clean.length === 1 ? [xMin] : [...new Set([xMin, Math.round((xMin + xMax) / 2), xMax])];
  for (const xv of xTicks) {
    const xp = sx(xv).toFixed(1);
    out += `<text x="${xp}" y="${H-5}" fill="#64748b" font-size="9" font-family="var(--mono)" text-anchor="middle">${xv}</text>`;
  }
  if (opts.cap != null && opts.cap >= yMin && opts.cap <= yMax) {
    const yc = sy(opts.cap).toFixed(1);
    out += `<line x1="${pad.l}" y1="${yc}" x2="${W-pad.r}" y2="${yc}" stroke="rgba(239,68,68,0.65)" stroke-dasharray="4 3" stroke-width="1.2"/>`;
  }
  if (clean.length > 1) {
    const d = clean.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
    out += `<path d="${d}" fill="none" stroke="${opts.color}" stroke-width="2"/>`;
  }
  for (const p of clean) {
    out += `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="2.6" fill="${opts.color}"/>`;
  }
  if (sec.length > 0) {
    const sY = sec.map(p => p[1]);
    const sMax = Math.max(1e-9, ...sY);
    const fmtRight = opts.fmt2Axis || opts.fmt2 || (v => String(v));
    for (let i = 0; i <= 2; i++) {
      const sv = (i / 2) * sMax;
      const yp = (pad.t + ih - (i / 2) * ih).toFixed(1);
      out += `<text x="${W-pad.r+5}" y="${Number(yp)+3}" fill="rgba(245,158,11,0.75)" font-size="9" font-family="var(--mono)" text-anchor="start">${escHtml(fmtRight(sv))}</text>`;
    }
    if (sec.length > 1) {
      const d2 = sec.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${(pad.t + ih - (p[1]/sMax)*ih).toFixed(1)}`).join(' ');
      out += `<path d="${d2}" fill="none" stroke="rgba(245,158,11,0.75)" stroke-width="1.5" stroke-dasharray="3 2"/>`;
    } else {
      out += `<circle cx="${sx(sec[0][0]).toFixed(1)}" cy="${(pad.t + ih - (sec[0][1]/sMax)*ih).toFixed(1)}" r="2.4" fill="#f59e0b"/>`;
    }
  }
  out += `<line class="mini-xhair" x1="0" y1="${pad.t}" x2="0" y2="${H-pad.b}" stroke="#334366" stroke-dasharray="3 3" visibility="hidden"/>`;
  svg.innerHTML = out;

  if (tip) {
    const byX = new Map(clean.map(p => [p[0], p[1]]));
    const secByX = new Map(sec.map(p => [p[0], p[1]]));
    const secNoteByX = opts.secNotes ? new Map(opts.secNotes) : null;
    svg.onmousemove = (ev) => {
      const rect = svg.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      if (mx < pad.l || mx > W - pad.r) {
        tip.style.display = 'none';
        const xhHide = svg.querySelector('.mini-xhair');
        if (xhHide) xhHide.setAttribute('visibility', 'hidden');
        return;
      }
      const target = xMin + ((mx - pad.l) / iw) * (xMax - xMin);
      let bestX = clean[0][0], bestD = Infinity;
      for (const p of clean) {
        const dd = Math.abs(p[0] - target);
        if (dd < bestD) { bestD = dd; bestX = p[0]; }
      }
      const xh = svg.querySelector('.mini-xhair');
      if (xh) { xh.setAttribute('x1', sx(bestX)); xh.setAttribute('x2', sx(bestX)); xh.setAttribute('visibility', 'visible'); }
      const v1 = byX.get(bestX);
      const v2 = secByX.get(bestX);
      const note = secNoteByX ? secNoteByX.get(bestX) : '';
      let html = `<div style="color:#eef2ff;font-weight:700;margin-bottom:2px">Step ${escHtml(bestX)}</div>`;
      if (v1 != null) html += `<div style="color:${opts.color}">${escHtml(opts.label || 'Value')}: ${escHtml(opts.fmt1 ? opts.fmt1(v1) : v1.toFixed(opts.dec ?? 2))}</div>`;
      if (v2 != null) html += `<div style="color:#f59e0b">${escHtml(opts.secLabel || 'Secondary')}: ${escHtml(opts.fmt2 ? opts.fmt2(v2) : String(v2))}${note ? ' ' + escHtml(note) : ''}</div>`;
      tip.innerHTML = html;
      tip.style.display = 'block';
      const left = mx + 12 + tip.offsetWidth > W ? mx - tip.offsetWidth - 12 : mx + 12;
      tip.style.left = Math.max(6, left) + 'px';
      tip.style.top = '8px';
    };
    svg.onmouseleave = () => {
      tip.style.display = 'none';
      const xh = svg.querySelector('.mini-xhair');
      if (xh) xh.setAttribute('visibility', 'hidden');
    };
  }
}

function renderGroupValidation(st) {
  const panel = document.getElementById('group-val-panel');
  const tbody = document.getElementById('group-val-tbody');
  const metrics = st.metrics || [];
  const grpMetrics = metrics.filter(m => m.val_nll_by_group && Object.keys(m.val_nll_by_group).length > 0);
  const progGrp = (st.progress && st.progress.last_val_by_group) ? st.progress.last_val_by_group : null;

  if (!grpMetrics.length && (!progGrp || !Object.keys(progGrp).length)) {
    panel.classList.add('hidden');
    return;
  }
  panel.classList.remove('hidden');

  const step0Rec = grpMetrics.find(m => m.step === 0) || null;
  const latestRec = grpMetrics.length ? grpMetrics[grpMetrics.length - 1] : null;
  const latestStep = latestRec ? latestRec.step : ((st.progress && st.progress.step) || 0);
  const latestMap = latestRec ? latestRec.val_nll_by_group : (progGrp || {});
  const step0Map = step0Rec ? step0Rec.val_nll_by_group : {};
  const rowsCountMap = (latestRec && latestRec.val_rows_by_group) || (step0Rec && step0Rec.val_rows_by_group) || {};

  const refPts = (st.reference && st.reference.points) || [];
  const refLabel = (st.reference && st.reference.label) || 'Ref';
  const refMatch = refPts.find(p => p.step === latestStep && p.val_nll_by_group) || [...refPts].reverse().find(p => p.val_nll_by_group) || null;
  const refGrpMap = refMatch ? refMatch.val_nll_by_group : {};

  document.getElementById('group-latest-th').textContent = `Eval @step ${latestStep}`;
  document.getElementById('group-ref-th').textContent = refMatch ? `${refLabel} @step ${refMatch.step}` : `${refLabel} Group NLL`;

  const allGroups = [...new Set([...Object.keys(step0Map), ...Object.keys(latestMap), ...Object.keys(refGrpMap)])].sort();
  tbody.innerHTML = allGroups.map(g => {
    const cnt = rowsCountMap[g] != null ? rowsCountMap[g] : '--';
    const v0 = step0Map[g];
    const vL = latestMap[g];
    const vR = refGrpMap[g];
    let deltaHtml = '--';
    if (v0 != null && vL != null && latestStep > 0) {
      const d = vL - v0;
      const cls = d < -1e-5 ? 'good' : (d > 1e-5 ? 'bad' : '');
      deltaHtml = `<span class="${cls}">${d >= 0 ? '+' : ''}${d.toFixed(4)}</span>`;
    }
    let refHtml = '--';
    if (vR != null) {
      if (vL != null) {
        const dr = vL - vR;
        const rCls = dr <= 0 ? 'good' : 'warn';
        refHtml = `${Number(vR).toFixed(4)} (<span class="${rCls}">${dr >= 0 ? '+' : ''}${dr.toFixed(4)}</span>)`;
      } else {
        refHtml = Number(vR).toFixed(4);
      }
    }
    return `
      <tr>
        <td style="color:var(--text)">${escHtml(g)}</td>
        <td class="num">${escHtml(cnt)}</td>
        <td class="num">${v0 != null ? Number(v0).toFixed(4) : '--'}</td>
        <td class="num" style="color:var(--violet)">${vL != null ? Number(vL).toFixed(4) : '--'}</td>
        <td class="num">${deltaHtml}</td>
        <td class="num">${refHtml}</td>
      </tr>`;
  }).join('');
}

function renderNodes(nodes, worldSize, isPrimaryRun) {
  const grid = document.getElementById('nodes-grid');
  const limit = isPrimaryRun ? Math.max(1, worldSize || nodes.length || 8) : Math.max(1, nodes.length || 8);
  const activeNodes = (nodes || []).slice(0, limit);
  const nCount = activeNodes.length;
  const hostPrefix = (!isPrimaryRun && worldSize && worldSize !== nCount)
    ? `Live ${nCount}-Spark Host Telemetry`
    : `${nCount}-Spark Cluster Telemetry`;
  document.getElementById('cluster-panel-title').textContent =
    `${hostPrefix} (Rank Order R0-R${Math.max(0, nCount - 1)} - 200GbE Fabric)`;

  let totPwr = 0, gpuSum = 0, gpuCnt = 0, maxMem = 0, maxTotal = 0, sumMem = 0, sumTotal = 0, maxCgPeak = null, maxSwap = null, running = 0;
  let html = '';
  for (const n of activeNodes) {
    const isRun = n.container_state === 'running';
    if (isRun) running++;
    if (n.gpu_power_w != null) totPwr += n.gpu_power_w;
    if (n.gpu_util_pct != null) { gpuSum += n.gpu_util_pct; gpuCnt++; }
    const used = n.mem_used_gib != null ? n.mem_used_gib : 0;
    if (used > maxMem) maxMem = used;
    if (n.mem_used_gib != null) sumMem += n.mem_used_gib;
    if (n.mem_total_gib != null) {
      sumTotal += n.mem_total_gib;
      if (n.mem_total_gib > maxTotal) maxTotal = n.mem_total_gib;
    }
    if (n.cgroup_peak_gib != null) {
      maxCgPeak = maxCgPeak == null ? n.cgroup_peak_gib : Math.max(maxCgPeak, n.cgroup_peak_gib);
    }
    if (n.cgroup_swap_bytes != null) {
      maxSwap = maxSwap == null ? n.cgroup_swap_bytes : Math.max(maxSwap, n.cgroup_swap_bytes);
    }

    const gpuPct = n.gpu_util_pct != null ? Math.min(100, Math.max(0, n.gpu_util_pct)) : 0;
    const memPct = n.mem_total_gib ? Math.min(100, (used / n.mem_total_gib) * 100) : 0;
    const memColor = memPct > 86 ? '#f59e0b' : '#38bdf8';
    const dotCol = !n.reachable ? '#ef4444' : (isRun ? '#22c55e' : '#64748b');
    const swapStr = n.cgroup_swap_bytes == null ? '--' : (n.cgroup_swap_bytes === 0 ? '0 B' : `${n.cgroup_swap_bytes} B`);
    const swapCls = n.cgroup_swap_bytes === 0 ? 'good' : (n.cgroup_swap_bytes > 0 ? 'bad' : '');
    const cgTitle = n.cgroup_mem_gib != null
      ? `IP ${n.ip} | Fabric ${n.fabric} | CPU cgroup ${n.cgroup_mem_gib.toFixed(1)} GiB (peak ${n.cgroup_peak_gib != null ? n.cgroup_peak_gib.toFixed(1) : '--'} GiB; excludes CUDA unified RAM)`
      : `IP ${n.ip} | Fabric ${n.fabric}`;

    html += `
      <div class="node-card" title="${escHtml(cgTitle)}">
        <div class="node-top">
          <div class="node-id"><span class="rank-tag">R${escHtml(n.rank)}</span><span>${escHtml(n.name)}</span></div>
          <span style="display:inline-flex;align-items:center;gap:5px;font-family:var(--mono);font-size:11px;color:${dotCol}">
            <span class="dot" style="background:${dotCol}"></span>${escHtml(n.container_state)}
          </span>
        </div>
        <div class="meter-row">
          <div class="meter-lbl"><span>GPU Util</span><span>${n.gpu_util_pct != null ? n.gpu_util_pct.toFixed(0)+'%' : '--'}</span></div>
          <div class="mini-track"><div class="mini-fill" style="width:${gpuPct}%;background:var(--green)"></div></div>
        </div>
        <div class="meter-row">
          <div class="meter-lbl"><span>Unified RAM</span><span>${n.mem_used_gib != null ? n.mem_used_gib.toFixed(1) : '--'} / ${n.mem_total_gib != null ? n.mem_total_gib.toFixed(0) : '123'} GiB</span></div>
          <div class="mini-track"><div class="mini-fill" style="width:${memPct}%;background:${memColor}"></div></div>
        </div>
        <div class="node-foot">
          <span>${n.gpu_temp_c != null ? n.gpu_temp_c.toFixed(0)+' C' : '--'} - ${n.gpu_power_w != null ? n.gpu_power_w.toFixed(1)+' W' : '--'}</span>
          <span>Avail ${n.mem_avail_gib != null ? n.mem_avail_gib.toFixed(1)+' GiB' : '--'}</span>
          <span class="${swapCls}">CgSwap ${swapStr}</span>
        </div>
      </div>`;
  }
  grid.innerHTML = html;
  const avgGpu = gpuCnt ? (gpuSum / gpuCnt).toFixed(0) + '%' : '--';
  const ramPart = sumTotal > 0 ? ` - Cluster RAM ${sumMem.toFixed(0)}/${sumTotal.toFixed(0)} GiB` : '';
  const cgPart = maxCgPeak != null ? ` - CPU cgroup ${maxCgPeak.toFixed(1)} GiB` : '';
  document.getElementById('cluster-summary').textContent =
    `${running}/${nCount} running${ramPart} - avg GPU ${avgGpu}${cgPart} - ${nCount}-GPU ${totPwr.toFixed(0)} W`;
  return { totPwr, avgGpu, maxMem, maxTotal: maxTotal || 123, sumMem, sumTotal, maxCgPeak, maxSwap, running, nCount };
}

function renderCheckpoints(st) {
  const ckpts = st.checkpoints || [];
  const box = document.getElementById('ckpt-list');
  document.getElementById('ckpt-summary').textContent = `${ckpts.length} checkpoint${ckpts.length === 1 ? '' : 's'}`;
  if (!ckpts.length) {
    box.innerHTML = '<div class="ckpt-item"><span style="color:var(--text-muted)">No checkpoints saved yet</span></div>';
    return;
  }
  // Show Best-Val checkpoint pinned first (if any), followed by remaining checkpoints newest-first.
  const indexed = ckpts.map((c, idx) => ({ c, idx }));
  const ordered = [
    ...indexed.filter(x => x.c.is_best_val),
    ...indexed.filter(x => !x.c.is_best_val).reverse(),
  ];
  box.innerHTML = ordered.map(({ c, idx }) => {
    const valPart = c.val_nll != null ? ` - val ${Number(c.val_nll).toFixed(4)}` : '';
    const sizePart = c.adapter_mb != null ? ` (${c.adapter_mb} MiB)` : '';
    const bestBadge = c.is_best_val ? ' <span class="badge-best">BEST VAL</span>' : '';
    return `
      <div class="ckpt-item${c.is_best_val ? ' best' : ''}">
        <div>
          <span style="color:var(--text);font-weight:600">${escHtml(c.name)}</span>${bestBadge}
          <span style="color:var(--text-dim)">${escHtml(sizePart)}${escHtml(valPart)}</span>
        </div>
        <div style="display:flex;gap:6px">
          <button class="mini-btn" type="button" data-ckpt-merge="${idx}">Copy Merge</button>
          <button class="mini-btn" type="button" data-ckpt-resume="${idx}">Copy Resume</button>
        </div>
      </div>`;
  }).join('');

  box.querySelectorAll('[data-ckpt-merge]').forEach(btn => {
    btn.addEventListener('click', () => {
      const c = ckpts[Number(btn.getAttribute('data-ckpt-merge'))];
      const rel = c.runs_rel_path || `/runs/${st.run_name}/checkpoints/${c.name}`;
      const cmd = `docker run --rm --entrypoint python3 -v /var/tmp/models:/models:rw -v "$HOME/dsv41-train:/opt/dsv41-train:ro" -v "$HOME/dsv41-train-runs:/runs:ro" -e PYTHONPATH=/opt/dsv41-train spark-ds41f:1214 -m dsv41_train.cli merge --base-dir /models/DeepSeek-V4.1-Flash-1214 --adapter-dir ${rel} --output-dir /models/DeepSeek-V4.1-Flash-1214-${st.run_name}-${c.name}`;
      copyTextWithFeedback(btn, cmd);
    });
  });
  box.querySelectorAll('[data-ckpt-resume]').forEach(btn => {
    btn.addEventListener('click', () => {
      const c = ckpts[Number(btn.getAttribute('data-ckpt-resume'))];
      const rel = c.runs_rel_path || `/runs/${st.run_name}/checkpoints/${c.name}`;
      const cmd = `--resume-from ${rel}`;
      copyTextWithFeedback(btn, cmd);
    });
  });
}

function updateHeaderUI(st) {
  const p = st.progress || {};
  const metrics = st.metrics || [];
  const worldSize = inferWorldSize(st);
  const totalSteps = inferTotalSteps(st);
  const refLabel = (st.reference && st.reference.label) ? st.reference.label : 'Reference';

  const trainM = metrics.filter(m => m.train_mean_nll != null && m.step > 0);
  const valM = metrics.filter(m => m['test/nll'] != null);
  const latestVal = valM.length ? valM[valM.length - 1] : null;

  document.getElementById('run-title').textContent = `DeepSeek-V4.1-Flash - ${st.run_name}`;
  const lw = p.loss_weighting || 'example';
  document.getElementById('run-sub').textContent =
    `${p.dataset || 'dataset'} - ${worldSize}x Spark (SP=${worldSize} EP=${worldSize} VP=${worldSize}) - LoRA r=${p.lora_rank || 32} alpha=${p.lora_alpha || 64} - bs=${p.batch_size || 4} - ${p.epochs || 2} epochs (${totalSteps} steps) - loss=${lw}`;

  const phase = (p.phase || (metrics.length ? 'historical' : 'starting')).toUpperCase().replace(/_/g, ' ');
  const pill = document.getElementById('phase-pill');
  pill.className = 'pill ' + (p.phase === 'training' ? 'live' : p.phase === 'done' ? 'done' : (p.phase || '').startsWith('eval') ? 'eval' : 'load');
  document.getElementById('phase-text').textContent = phase;

  const elapsed = p.phase === 'done'
    ? (p.total_elapsed_s != null ? p.total_elapsed_s : (p.updated_at && p.started_at ? Math.max(0, p.updated_at - p.started_at) : p.elapsed_s))
    : (p.started_at ? (st.server_time - p.started_at) : null);
  document.getElementById('elapsed-pill').textContent = 'Elapsed ' + fmtDur(elapsed);

  const etaPill = document.getElementById('eta-pill');
  etaPill.textContent = 'ETA ' + fmtDur(p.eta_s);
  etaPill.title = (p.train_eta_s != null && p.eta_s != null)
    ? `Total ETA (incl. evals): ${fmtDur(p.eta_s)} | Train-only ETA: ${fmtDur(p.train_eta_s)}`
    : 'Token-exact remaining wall-clock estimate';

  const recent = (p.recent_rows || []).slice().reverse();
  const isEvalPhase = p.phase === 'eval_step0' || p.phase === 'eval';
  const evalRow = p.eval_row || 0;
  const newestRow = recent[0];
  const trainRowInFlight = p.phase === 'training' && p.step > 0 && p.microbatch > 0 && p.current_seq_len
    && !(newestRow && newestRow.step === p.step && newestRow.mb === p.microbatch);
  const evalRowInFlight = isEvalPhase && evalRow > 0 && p.current_seq_len;

  const freshPill = document.getElementById('fresh-pill');
  const progAge = p.updated_at ? Math.max(0, st.server_time - p.updated_at) : null;
  if (p.phase === 'done') {
    freshPill.className = 'pill done';
    freshPill.textContent = 'Complete';
  } else if (!st.is_primary_run && p.phase !== 'training') {
    freshPill.className = 'pill done';
    freshPill.textContent = 'Archived';
  } else if (progAge != null && progAge > 900) {
    freshPill.className = 'pill stale';
    freshPill.textContent = 'Stale ' + fmtDur(progAge);
  } else {
    freshPill.className = 'pill live';
    const prefix = (trainRowInFlight || evalRowInFlight) ? 'Row ' : 'Updated ';
    freshPill.textContent = progAge != null ? prefix + fmtDur(progAge) : 'Live';
  }

  // Head-to-head scorecard pill in toolbar when a reference run is active
  const h2hEl = document.getElementById('h2h-pill');
  if (st.reference && st.reference.points && st.reference.points.length && (trainM.length || valM.length)) {
    const refByS = new Map(st.reference.points.map(x => [x.step, x]));
    let wins = 0, compared = 0;
    for (const tm of trainM) {
      const rm = refByS.get(tm.step);
      if (rm && rm.train_mean_nll != null) {
        compared++;
        if (tm.train_mean_nll <= rm.train_mean_nll) wins++;
      }
    }
    const parts = [];
    if (latestVal) {
      const rv = refByS.get(latestVal.step);
      if (rv && rv['test/nll'] != null) {
        const vd = latestVal['test/nll'] - rv['test/nll'];
        parts.push(`Val @${latestVal.step}: ${vd >= 0 ? '+' : ''}${vd.toFixed(4)} vs ${refLabel}`);
      }
    }
    if (compared > 0) {
      parts.push(`Steps <= ref: ${wins}/${compared} (${Math.round((wins / compared) * 100)}%)`);
    }
    if (parts.length) {
      h2hEl.textContent = parts.join(' | ');
      h2hEl.className = 'pill live';
    } else {
      h2hEl.className = 'pill hidden';
    }
  } else {
    h2hEl.className = 'pill hidden';
  }

  const badge = document.getElementById('tab-ds-badge');
  if (!st.has_dataset) {
    badge.className = 'tab-badge hidden';
  } else if (!dsOverview) {
    badge.textContent = 'READY';
    badge.className = 'tab-badge';
  }
}

function updateUI(st) {
  lastState = st;
  updateHeaderUI(st);
  const p = st.progress || {};
  const metrics = st.metrics || [];
  const worldSize = inferWorldSize(st);
  const totalSteps = inferTotalSteps(st);
  const refLabel = (st.reference && st.reference.label) ? st.reference.label : 'Reference';
  updateZoomBtnText(st);

  const trainM = metrics.filter(m => m.train_mean_nll != null && m.step > 0);
  const valM = metrics.filter(m => m['test/nll'] != null);
  const latestTrain = trainM.length ? trainM[trainM.length - 1] : null;
  const latestVal = valM.length ? valM[valM.length - 1] : null;
  const step0Val = valM.find(m => m.step === 0);

  document.getElementById('th-cluster-tps').textContent = `All-${worldSize} Tok/s`;

  const recent = (p.recent_rows || []).slice().reverse();
  const isEvalPhase = p.phase === 'eval_step0' || p.phase === 'eval';
  const evalTot = p.eval_total_rows || p.num_val_rows || 0;
  const evalRow = p.eval_row || 0;
  const newestRow = recent[0];
  const trainRowInFlight = p.phase === 'training' && p.step > 0 && p.microbatch > 0 && p.current_seq_len
    && !(newestRow && newestRow.step === p.step && newestRow.mb === p.microbatch);
  const evalRowInFlight = isEvalPhase && evalRow > 0 && p.current_seq_len;

  const lastCompletedStep = latestTrain ? latestTrain.step : 0;
  const metricsTok = trainM.reduce((acc, m) => acc + (m.tokens || 0), 0);
  const metricsLossTok = trainM.reduce((acc, m) => acc + (m.loss_tokens || 0), 0);
  const inStepTok = recent.filter(r => r.step > lastCompletedStep).reduce((acc, r) => acc + (r.seq_len || 0), 0);
  const inStepLossTok = recent.filter(r => r.step > lastCompletedStep).reduce((acc, r) => acc + (r.loss_tokens || 0), 0);
  const totalTrainedTok = Math.max(p.cumulative_tokens || 0, metricsTok + inStepTok);
  const totalLossTok = Math.max(p.cumulative_loss_tokens || 0, metricsLossTok + inStepLossTok);
  const plannedTok = p.total_tokens_planned || null;

  const totalRows = p.total_rows_planned || (totalSteps * (p.batch_size || 4));
  const doneRows = p.cumulative_rows_done != null ? p.cumulative_rows_done : (lastCompletedStep * (p.batch_size || 4));
  const trainPct = p.phase === 'done'
    ? 100
    : (plannedTok && plannedTok > 0
      ? Math.min(100, (totalTrainedTok / plannedTok) * 100)
      : (totalRows > 0 ? Math.min(100, (doneRows / totalRows) * 100) : 0));
  const evalDone = Math.max(0, evalRow - 1);
  const evalPct = evalTot > 0 ? Math.min(100, (evalDone / evalTot) * 100) : 0;
  const barEl = document.getElementById('prog-bar');
  barEl.className = isEvalPhase ? 'bar-fill eval' : 'bar-fill';
  barEl.style.width = (isEvalPhase ? evalPct : trainPct).toFixed(2) + '%';

  let lbl = `Step ${p.step != null ? p.step : lastCompletedStep} / ${totalSteps} - Epoch ${(p.epoch || 0) + 1} / ${p.epochs || 2}`;
  if (p.phase === 'loading_weights') lbl = `Loading sharded weights onto ${worldSize} Sparks...`;
  else if (p.phase === 'eval_step0') lbl = evalRow > 0 ? `Step-0 validation - running row ${evalRow}/${evalTot} (${evalDone} done, ${evalPct.toFixed(0)}%)` : `Step-0 validation - starting (${evalTot} rows)...`;
  else if (p.phase === 'eval') lbl = evalRow > 0 ? `Validation @step ${p.step || 0} - running row ${evalRow}/${evalTot} (${evalDone} done, ${evalPct.toFixed(0)}%)` : `Validation @step ${p.step || 0} - starting (${evalTot} rows)...`;
  else if (p.phase === 'training') lbl += ` - Microbatch ${p.microbatch || 0}/${p.microbatch_total || 4} (${trainPct.toFixed(1)}%)`;
  else if (p.phase === 'done') lbl = `Completed all ${totalSteps} steps - Final PEFT adapter exported`;
  document.getElementById('prog-label').textContent = lbl;

  document.getElementById('prog-rows').textContent = `Rows: ${doneRows} / ${totalRows}`;
  const plannedTokPart = plannedTok ? ` / ${fmtTok(plannedTok)}` : '';
  document.getElementById('prog-tokens').textContent =
    `Train tokens: ${fmtTok(totalTrainedTok)}${plannedTokPart} (${fmtTok(totalLossTok)} loss)`;
  document.getElementById('prog-current').textContent = `Active row: ${p.current_seq_len ? fmtInt(p.current_seq_len) + ' tok' : '--'}`;

  const refCost = st.reference && st.reference.total_cost_usd ? st.reference.total_cost_usd : 0;
  const refTok = st.reference && st.reference.total_tokens ? st.reference.total_tokens : 0;
  const tokFrac = p.phase === 'done' ? 1.0 : (refTok > 0 ? Math.min(1.0, totalTrainedTok / refTok) : (trainPct / 100));
  const basisTag = refTok > 0 ? ' (tok)' : '';
  document.getElementById('prog-savings').textContent = refCost > 0
    ? `Saved vs ${refLabel}${basisTag}: $${(refCost * tokFrac).toFixed(2)} / $${refCost.toFixed(2)}`
    : (st.reference ? `Overlay: ${refLabel}` : 'Reference: none');

  // KPI cards
  document.getElementById('kpi-train-nll').textContent = latestTrain ? latestTrain.train_mean_nll.toFixed(4) : '--';
  let refMatch = latestTrain ? `Step ${latestTrain.step} completed` : 'Waiting for step 1...';
  const kpiTrainSubEl = document.getElementById('kpi-train-sub');
  kpiTrainSubEl.title = '';
  if (latestTrain && st.reference && st.reference.points) {
    const refTrainPts = st.reference.points.filter(x => x.train_mean_nll != null).map(x => [x.step, x.train_mean_nll]);
    const refEmaMap = new Map(emaSeries(refTrainPts, 0.22).map(x => [x[0], x[1]]));
    const rEma = refEmaMap.get(latestTrain.step);
    const rp = st.reference.points.find(x => x.step === latestTrain.step && x.train_mean_nll != null);
    if (rEma != null) {
      const diff = latestTrain.train_mean_nll - rEma;
      refMatch = `Ref EMA @${latestTrain.step}: ${rEma.toFixed(4)} (${diff >= 0 ? '+' : ''}${diff.toFixed(4)})`;
      kpiTrainSubEl.title = `${refLabel} EMA @${latestTrain.step}: ${rEma.toFixed(4)}` +
        (rp ? ` | Raw step ${latestTrain.step}: ${rp.train_mean_nll.toFixed(4)}` : '');
    }
  }
  kpiTrainSubEl.textContent = refMatch;

  document.getElementById('kpi-val-nll').textContent = latestVal ? latestVal['test/nll'].toFixed(4) : '--';
  let valSub = 'Waiting for step-0 eval...';
  const kpiValSubEl = document.getElementById('kpi-val-sub');
  kpiValSubEl.title = '';
  if (latestVal) {
    const refV = (st.reference && st.reference.points) ? st.reference.points.find(x => x.step === latestVal.step && x['test/nll'] != null) : null;
    if (refV) {
      const vDiff = latestVal['test/nll'] - refV['test/nll'];
      valSub = `Ref @${latestVal.step}: ${refV['test/nll'].toFixed(4)} (${vDiff >= 0 ? '+' : ''}${vDiff.toFixed(4)})`;
      kpiValSubEl.title = `${refLabel} @step ${latestVal.step}: ${refV['test/nll'].toFixed(4)}`;
    } else if (step0Val && latestVal.step > 0) {
      const d0 = latestVal['test/nll'] - step0Val['test/nll'];
      valSub = `Step-0: ${step0Val['test/nll'].toFixed(4)} (${d0 >= 0 ? '+' : ''}${d0.toFixed(4)} @${latestVal.step})`;
      kpiValSubEl.title = valSub;
    } else {
      valSub = `Latest eval @step ${latestVal.step}`;
      kpiValSubEl.title = valSub;
    }
  }
  kpiValSubEl.textContent = valSub;

  document.getElementById('kpi-tps').textContent = p.tokens_per_s ? `${fmtInt(p.tokens_per_s)} tok/s` : '--';
  const lrVal = latestTrain ? latestTrain.learning_rate : (p.learning_rate ?? p.learning_rate_init);
  const gnVal = latestTrain ? latestTrain.grad_norm : p.last_grad_norm;
  const optSubTxt = `LR ${lrVal != null ? Number(lrVal).toExponential(2) : '--'} - gnorm ${gnVal != null ? Number(gnVal).toFixed(3) : '--'}`;
  const kpiOptEl = document.getElementById('kpi-opt-sub');
  kpiOptEl.textContent = optSubTxt;
  kpiOptEl.title = `All-${worldSize} cluster throughput - ${optSubTxt}`;

  const cs = renderNodes(st.nodes || [], worldSize, Boolean(st.is_primary_run));
  const swapBadge = cs.maxSwap == null
    ? '<span>--</span>'
    : `<span class="${cs.maxSwap === 0 ? 'good' : 'bad'}">${escHtml(cs.maxSwap)} B</span>`;
  const hasClusterMaxCuda = latestTrain && latestTrain.peak_mem_is_cluster_max === true;
  document.getElementById('mem-chart-title').textContent = hasClusterMaxCuda
    ? 'Max-Rank Peak CUDA (GiB) & Step Duration'
    : 'Rank-0 Peak CUDA (GiB) & Step Duration';
  const kpiClusterEl = document.getElementById('kpi-cluster-sub');
  if (latestTrain && latestTrain.peak_mem_gib != null) {
    document.getElementById('kpi-mem').textContent = `${latestTrain.peak_mem_gib.toFixed(1)} / 112 GiB`;
    const hostStr = cs.maxMem > 0 ? `${cs.maxMem.toFixed(1)}/${cs.maxTotal.toFixed(0)}G` : '--';
    const scopeTag = hasClusterMaxCuda ? 'Max CUDA' : 'R0 CUDA';
    const swapPart = cs.maxSwap != null && cs.maxSwap > 0 ? ` - Swap ${swapBadge}` : '';
    kpiClusterEl.innerHTML = `${scopeTag} - Host ${hostStr}${swapPart} - ${cs.totPwr.toFixed(0)} W`;
    kpiClusterEl.title = `${scopeTag} | Max host RAM ${hostStr} | ${cs.nCount}-GPU total power ${cs.totPwr.toFixed(0)} W`;
  } else {
    document.getElementById('kpi-mem').textContent = cs.maxMem ? `${cs.maxMem.toFixed(1)} / ${cs.maxTotal.toFixed(0)} GiB` : '--';
    kpiClusterEl.innerHTML = `Host RAM - Swap ${swapBadge} - ${cs.totPwr.toFixed(0)} W`;
    kpiClusterEl.title = `Max node RAM | ${cs.nCount}-GPU total power ${cs.totPwr.toFixed(0)} W`;
  }

  renderLossChart(st);
  renderMiniLine('gnorm-svg', trainM.map(m => [m.step, m.grad_norm]), {
    color: '#22c55e', yMin: 0, dec: 2, tipId: 'gnorm-tip',
    label: 'grad_norm', secLabel: 'LR',
    fmt1: v => v.toFixed(4), fmt2: v => v.toExponential(2), fmt2Axis: v => v.toExponential(0),
    secondary: trainM.map(m => [m.step, m.learning_rate]),
  });
  renderMiniLine('mem-svg', trainM.map(m => [m.step, m.peak_mem_gib]), {
    color: '#38bdf8', yMin: 60, yMax: 116, cap: 112, dec: 0, tipId: 'mem-tip',
    label: hasClusterMaxCuda ? 'Max CUDA' : 'R0 CUDA', secLabel: 'Step time',
    fmt1: v => v.toFixed(2) + ' GiB', fmt2: v => fmtDur(v), fmt2Axis: v => fmtDur(v),
    secondary: trainM.map(m => [m.step, m.train_step_s != null ? m.train_step_s : m.step_s]),
    secNotes: trainM.map(m => [m.step, (m.train_step_s == null && m['test/nll'] != null) ? '(incl. eval)' : '']),
  });
  renderGroupValidation(st);

  // Recent microbatch rows + live in-flight row
  const tbody = document.getElementById('rows-tbody');
  let rowHtml = '';
  const rowAge = p.updated_at ? Math.max(0, st.server_time - p.updated_at) : null;
  if (evalRowInFlight) {
    rowHtml += `
      <tr class="inflight eval">
        <td>eval</td>
        <td>${escHtml(evalRow)}/${escHtml(evalTot)}</td>
        <td class="num">${fmtInt(p.current_seq_len)}</td>
        <td class="num">--</td>
        <td class="num" style="color:var(--violet)">evaluating...</td>
        <td class="num">${fmtDur(rowAge)}</td>
        <td class="num">--</td>
      </tr>`;
  } else if (trainRowInFlight) {
    rowHtml += `
      <tr class="inflight">
        <td>${escHtml(p.step)}</td>
        <td>${escHtml(p.microbatch)}/${escHtml(p.microbatch_total || 4)}</td>
        <td class="num">${fmtInt(p.current_seq_len)}</td>
        <td class="num">${fmtInt(p.current_loss_tokens)}</td>
        <td class="num" style="color:var(--cyan)">running...</td>
        <td class="num">${fmtDur(rowAge)}</td>
        <td class="num">--</td>
      </tr>`;
  }
  if (recent.length) {
    rowHtml += recent.slice(0, 14).map(r => `
      <tr>
        <td>${escHtml(r.step)}</td>
        <td>${escHtml(r.mb)}/${escHtml(r.mb_total)}</td>
        <td class="num">${fmtInt(r.seq_len)}</td>
        <td class="num">${fmtInt(r.loss_tokens)}</td>
        <td class="num" style="color:var(--cyan)">${r.row_nll != null && isFinite(r.row_nll) ? Number(r.row_nll).toFixed(4) : 'NaN'}</td>
        <td class="num">${fmtDur(r.row_s)}</td>
        <td class="num">${fmtInt(r.tok_s)}</td>
      </tr>`).join('');
  }
  tbody.innerHTML = rowHtml || '<tr><td colspan="7" style="text-align:center;padding:18px;color:var(--text-muted)">Waiting for first sequence...</td></tr>';

  renderCheckpoints(st);

  // Console tail
  const con = document.getElementById('console-box');
  const atBottom = Math.abs(con.scrollHeight - con.scrollTop - con.clientHeight) < 30;
  con.textContent = (st.logs && st.logs.length) ? st.logs.join('\\n') : 'Waiting for container stdout...';
  if (atBottom) con.scrollTop = con.scrollHeight;
}

/* Dataset & Loss-Mask Studio */
document.getElementById('ds-split-select').addEventListener('change', (ev) => {
  dsSplit = ev.target.value;
  dsGroupFilter = '';
  dsRowIndex = 0;
  renderDatasetSplit();
});
document.getElementById('ds-group-filter').addEventListener('change', (ev) => {
  dsGroupFilter = ev.target.value;
  const filtered = getFilteredDatasetRows();
  if (filtered.length) {
    dsRowIndex = filtered[0].index;
    renderDatasetRowsTable();
    loadDatasetRow(dsRowIndex, false);
  } else {
    renderDatasetRowsTable();
  }
});
document.getElementById('ds-sort-select').addEventListener('change', (ev) => {
  dsSortMode = ev.target.value;
  const filtered = getFilteredDatasetRows();
  if (filtered.length) {
    dsRowIndex = filtered[0].index;
    renderDatasetRowsTable();
    loadDatasetRow(dsRowIndex, false);
  } else {
    renderDatasetRowsTable();
  }
});
document.getElementById('ds-search-input').addEventListener('input', (ev) => {
  dsSearchQuery = (ev.target.value || '').trim().toLowerCase();
  const filtered = getFilteredDatasetRows();
  renderDatasetRowsTable();
  if (filtered.length && !filtered.some(r => r.index === dsRowIndex)) {
    dsRowIndex = filtered[0].index;
    renderDatasetRowsTable();
    loadDatasetRow(dsRowIndex, false);
  }
});
document.getElementById('ds-sup-only-btn').addEventListener('click', () => {
  dsSupOnly = !dsSupOnly;
  const btn = document.getElementById('ds-sup-only-btn');
  btn.textContent = dsSupOnly ? 'Spans: Supervised Only' : 'Spans: All';
  btn.classList.toggle('active-filter', dsSupOnly);
  if (dsLastRowPayload) renderMaskSpans(dsLastRowPayload);
});
document.getElementById('ds-prev-btn').addEventListener('click', () => stepDatasetRow(-1));
document.getElementById('ds-next-btn').addEventListener('click', () => stepDatasetRow(1));
document.getElementById('ds-full-btn').addEventListener('click', () => loadDatasetRow(dsRowIndex, true));

function getFilteredDatasetRows() {
  if (!dsOverview || !dsOverview.rows_index) return [];
  let rows = (dsOverview.rows_index[dsSplit] || []).slice();
  if (dsGroupFilter) {
    rows = rows.filter(r => (r.group || '') === dsGroupFilter);
  }
  if (dsSearchQuery) {
    rows = rows.filter(r =>
      String(r.index).includes(dsSearchQuery) ||
      String(r.group || '').toLowerCase().includes(dsSearchQuery) ||
      String(r.id || '').toLowerCase().includes(dsSearchQuery)
    );
  }
  if (dsSortMode === 'len_desc') rows.sort((a, b) => (b.seq_len || 0) - (a.seq_len || 0) || a.index - b.index);
  else if (dsSortMode === 'len_asc') rows.sort((a, b) => (a.seq_len || 0) - (b.seq_len || 0) || a.index - b.index);
  else if (dsSortMode === 'sup_desc') rows.sort((a, b) => (b.supervision_ratio || 0) - (a.supervision_ratio || 0) || a.index - b.index);
  else if (dsSortMode === 'sup_asc') rows.sort((a, b) => (a.supervision_ratio || 0) - (b.supervision_ratio || 0) || a.index - b.index);
  else rows.sort((a, b) => a.index - b.index);
  return rows;
}

function stepDatasetRow(delta) {
  const filtered = getFilteredDatasetRows();
  if (!filtered.length) return;
  const pos = filtered.findIndex(r => r.index === dsRowIndex);
  const nextPos = pos < 0 ? 0 : Math.max(0, Math.min(filtered.length - 1, pos + delta));
  dsRowIndex = filtered[nextPos].index;
  renderDatasetRowsTable();
  loadDatasetRow(dsRowIndex, false);
}

async function loadDatasetOverview() {
  const mySeq = ++dsOverviewSeq;
  const emptyPanel = document.getElementById('ds-empty-panel');
  const emptyMsg = document.getElementById('ds-empty-msg');
  const wrap = document.getElementById('ds-loaded-wrap');
  try {
    const q = selectedRun ? `?run=${encodeURIComponent(selectedRun)}` : '';
    const res = await fetch(`/api/dataset${q}`, { cache: 'no-store' });
    const data = await res.json();
    if (mySeq !== dsOverviewSeq) return;
    if (!res.ok || !data.available) {
      document.getElementById('tab-ds-badge').className = 'tab-badge hidden';
      emptyPanel.classList.remove('hidden');
      wrap.classList.add('hidden');
      emptyMsg.textContent = data.hint || data.error || 'No dataset configured.';
      return;
    }
    dsOverview = data;
    emptyPanel.classList.add('hidden');
    wrap.classList.remove('hidden');
    renderDatasetOverview();
  } catch (err) {
    if (mySeq !== dsOverviewSeq) return;
    emptyPanel.classList.remove('hidden');
    wrap.classList.add('hidden');
    emptyMsg.textContent = 'Failed to load /api/dataset: ' + err;
  }
}

function renderDatasetOverview() {
  const audit = dsOverview.audit;
  const tr = audit.splits.train || {};
  const va = audit.splits.val || null;
  const est = audit.estimated_runtime || {};

  const stEl = document.getElementById('ds-kpi-status');
  stEl.textContent = audit.status;
  stEl.className = 'kpi-val ' + (audit.status === 'PASS' ? 'good' : 'bad');
  const dsBadge = document.getElementById('tab-ds-badge');
  dsBadge.textContent = `${audit.status} (${fmtInt(tr.rows + (va ? va.rows : 0))})`;
  dsBadge.className = 'tab-badge' + (audit.status === 'PASS' ? '' : ' bad');
  const modeTxt = `${audit.token_count_mode} - ${audit.error_count} err, ${audit.warning_count} warn`;
  const modeEl = document.getElementById('ds-kpi-mode');
  modeEl.textContent = modeTxt;
  modeEl.title = modeTxt;

  document.getElementById('ds-kpi-train').textContent = `${fmtInt(tr.rows)} rows / ${fmtTok(tr.total_tokens)}`;
  const trSubTxt = `${fmtTok(tr.loss_tokens)} loss (${((tr.supervision_ratio || 0) * 100).toFixed(1)}%) - p50 ${fmtTok((tr.length_percentiles || {}).p50)} / max ${fmtTok((tr.length_percentiles || {}).max)}`;
  const trSubEl = document.getElementById('ds-kpi-train-sub');
  trSubEl.textContent = trSubTxt;
  trSubEl.title = trSubTxt;

  const leakEl = document.getElementById('ds-kpi-leak');
  if (va) {
    document.getElementById('ds-kpi-val').textContent = `${fmtInt(va.rows)} rows / ${va.groups || 0} grp`;
    const ov = (audit.group_overlap || []).length;
    leakEl.innerHTML = ov === 0
      ? `<span class="good">0 group overlap</span> - ${audit.cross_split_duplicates || 0} dups`
      : `<span class="bad">${ov} leaked groups</span>`;
    leakEl.title = ov === 0 ? 'Zero group or duplicate leakage across train and val' : `${ov} shared groups`;
  } else {
    document.getElementById('ds-kpi-val').textContent = 'No val split';
    leakEl.textContent = `${tr.groups || 0} train groups`;
  }

  const is4Spark = lastState && inferWorldSize(lastState) === 4;
  const est4El = document.getElementById('ds-kpi-est4');
  if (is4Spark) {
    document.getElementById('ds-kpi-est8').textContent = `${fmtHours(est.est_4_spark_hours)} (4x Spark)`;
    const s4 = `${fmtHours(est.est_8_spark_hours)} (8x) - ${est.total_steps ?? '--'} steps (${est.epochs ?? 2}x${est.batch_size ?? 4})`;
    est4El.textContent = s4;
    est4El.title = s4;
  } else {
    document.getElementById('ds-kpi-est8').textContent = `${fmtHours(est.est_8_spark_hours)} (8x Spark)`;
    const s8 = `${fmtHours(est.est_4_spark_hours)} (4x) - ${est.total_steps ?? '--'} steps (${est.epochs ?? 2}x${est.batch_size ?? 4})`;
    est4El.textContent = s8;
    est4El.title = s8;
  }

  const alertsEl = document.getElementById('ds-alerts');
  let alertsHtml = '';
  if (audit.errors && audit.errors.length) {
    alertsHtml += `<div class="alert-box"><strong>Errors (${audit.error_count}):</strong><br/>${audit.errors.slice(0, 8).map(escHtml).join('<br/>')}</div>`;
  }
  if (audit.warnings && audit.warnings.length) {
    alertsHtml += `<div class="alert-box warn-box"><strong>Warnings (${audit.warning_count}):</strong><br/>${audit.warnings.slice(0, 6).map(escHtml).join('<br/>')}</div>`;
  }
  alertsEl.innerHTML = alertsHtml;

  const splitSel = document.getElementById('ds-split-select');
  splitSel.querySelector('option[value="val"]').disabled = !va;
  if (dsSplit === 'val' && !va) dsSplit = 'train';
  splitSel.value = dsSplit;

  renderDatasetSplit();
}

function renderDatasetSplit() {
  if (!dsOverview) return;
  const spInfo = (dsOverview.audit.splits || {})[dsSplit] || {};
  const hist = spInfo.length_histogram || [];
  const maxCnt = Math.max(1, ...hist.map(b => b.count || 0));
  document.getElementById('ds-hist-bars').innerHTML = hist.map(b => {
    const pct = ((b.count || 0) / maxCnt) * 100;
    return `
      <div class="hist-row">
        <span style="color:var(--text-dim)">${escHtml(b.bucket)}</span>
        <div class="mini-track"><div class="mini-fill" style="width:${pct.toFixed(1)}%;background:var(--cyan)"></div></div>
        <span style="text-align:right;color:var(--text)">${fmtInt(b.count)}</span>
      </div>`;
  }).join('');

  const allRows = (dsOverview.rows_index && dsOverview.rows_index[dsSplit]) || [];
  const groups = [...new Set(allRows.map(r => r.group).filter(Boolean))].sort();
  if (dsGroupFilter && !groups.includes(dsGroupFilter)) {
    dsGroupFilter = '';
  }
  const grpSel = document.getElementById('ds-group-filter');
  grpSel.innerHTML = '<option value="">All groups (' + groups.length + ')</option>' +
    groups.map(g => `<option value="${escHtml(g)}">${escHtml(g)}</option>`).join('');
  grpSel.value = dsGroupFilter;

  const filtered = getFilteredDatasetRows();
  if (filtered.length && !filtered.some(r => r.index === dsRowIndex)) {
    dsRowIndex = filtered[0].index;
  }
  renderDatasetRowsTable();
  if (filtered.length) {
    loadDatasetRow(dsRowIndex, false);
  } else {
    document.getElementById('ds-mask-viewer').innerHTML = '';
  }
}

function renderDatasetRowsTable() {
  const tbody = document.getElementById('ds-rows-tbody');
  const allSplitRows = (dsOverview && dsOverview.rows_index && dsOverview.rows_index[dsSplit]) || [];
  const filtered = getFilteredDatasetRows();
  document.getElementById('ds-rows-count-lbl').textContent =
    filtered.length === allSplitRows.length ? `${fmtInt(filtered.length)} rows` : `${fmtInt(filtered.length)} / ${fmtInt(allSplitRows.length)} rows`;
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;padding:14px;color:var(--text-muted)">No rows match filter</td></tr>';
    return;
  }
  tbody.innerHTML = filtered.slice(0, 500).map(r => `
    <tr class="clickable${r.index === dsRowIndex ? ' selected-row' : ''}" data-row-idx="${r.index}" title="${escHtml(r.id ? 'id=' + r.id : '')}">
      <td>${r.index}</td>
      <td>${escHtml(r.group || '-')}</td>
      <td class="num">${fmtInt(r.seq_len)}</td>
      <td class="num">${fmtInt(r.loss_tokens)}</td>
      <td class="num">${((r.supervision_ratio || 0) * 100).toFixed(1)}%</td>
    </tr>`).join('');
  tbody.querySelectorAll('[data-row-idx]').forEach(tr => {
    tr.addEventListener('click', () => {
      dsRowIndex = Number(tr.getAttribute('data-row-idx'));
      renderDatasetRowsTable();
      loadDatasetRow(dsRowIndex, false);
    });
  });
}

function renderMaskSpans(row) {
  const viewer = document.getElementById('ds-mask-viewer');
  const allSpans = row.spans || [];
  const shown = dsSupOnly ? allSpans.filter(sp => sp.trainable) : allSpans;
  if (!shown.length) {
    viewer.innerHTML = '<div style="padding:16px;color:var(--text-muted);font-family:var(--mono);font-size:12px">No spans match current filter.</div>';
    return;
  }
  viewer.innerHTML = shown.map(sp => {
    const isTrain = sp.trainable;
    const rolePart = sp.role ? ` - ${sp.role}` : '';
    const label = isTrain ? `TRAIN w=${sp.weight}${rolePart}` : `MASK w=0${rolePart}`;
    return `<div class="mask-span ${isTrain ? 'train' : 'masked'}"><div class="span-head"><span class="span-tag">${escHtml(label)}</span><span>span #${sp.index + 1} - ${fmtInt(sp.token_count)} tok</span></div><div class="span-body">${formatSpanHtml(sp.text)}</div></div>`;
  }).join('');
}

async function loadDatasetRow(idx, full) {
  const mySeq = ++dsRowSeq;
  const viewer = document.getElementById('ds-mask-viewer');
  const meta = document.getElementById('ds-row-meta');
  const fullBtn = document.getElementById('ds-full-btn');
  const maxChars = full ? 2000000 : 120000;
  const params = new URLSearchParams({
    split: dsSplit,
    index: String(idx),
    max_chars: String(maxChars),
  });
  if (selectedRun) params.set('run', selectedRun);

  try {
    const res = await fetch('/api/dataset/row?' + params.toString(), { cache: 'no-store' });
    const row = await res.json();
    if (mySeq !== dsRowSeq) return;
    if (!res.ok) {
      meta.textContent = row.error || 'Failed to inspect row';
      viewer.innerHTML = '';
      return;
    }
    dsLastRowPayload = row;
    document.getElementById('ds-row-title').textContent =
      `Loss-Mask Span Inspector - ${row.split}[${row.index}] / ${row.total_rows}`;
    const grpTag = row.group ? ` - group=${row.group}` : '';
    const idTag = row.id ? ` - id=${row.id}` : '';
    const decTag = row.format === 'tokens'
      ? (row.decoded_with_tokenizer ? ' - decoded via tokenizer.json' : ' - raw token IDs (pass --model-dir to decode)')
      : ' - chat turns';
    meta.textContent =
      `${fmtInt(row.seq_len)} tokens - ${fmtInt(row.loss_tokens)} supervised (${((row.supervision_ratio || 0) * 100).toFixed(1)}%) - ${(row.spans || []).length} spans${grpTag}${idTag}${decTag}`;
    fullBtn.classList.toggle('hidden', !row.truncated);
    renderMaskSpans(row);
  } catch (err) {
    if (mySeq !== dsRowSeq) return;
    meta.textContent = 'Error loading row: ' + err;
  }
}

async function refreshRunsCatalog() {
  try {
    const res = await fetch('/api/runs', { cache: 'no-store' });
    if (!res.ok) return;
    const payload = await res.json();
    runsCatalog = payload.runs || [];
    const runSel = document.getElementById('run-select');
    const curRun = selectedRun || (runsCatalog[0] && runsCatalog[0].name) || '';
    runSel.innerHTML = runsCatalog.map(r => {
      const stepTag = r.total_steps ? ` (${r.step || 0}/${r.total_steps})` : '';
      return `<option value="${escHtml(r.name)}">Run: ${escHtml(r.name)}${escHtml(stepTag)}</option>`;
    }).join('');
    if (curRun) runSel.value = curRun;
    syncRefSelectOptions();
  } catch (_) {}
}

async function poll() {
  const mySeq = ++pollSeq;
  const params = new URLSearchParams();
  if (selectedRun) params.set('run', selectedRun);
  if (selectedRef && selectedRef !== 'default') params.set('ref', selectedRef);
  const qs = params.toString() ? `?${params.toString()}` : '';

  let data = null;
  try {
    const res = await fetch(`/api/state${qs}`, { cache: 'no-store' });
    if (mySeq !== pollSeq) return;
    if (!res.ok) {
      const fp = document.getElementById('fresh-pill');
      fp.className = 'pill err';
      fp.textContent = 'HTTP ' + res.status;
      return;
    }
    data = await res.json();
    if (mySeq !== pollSeq) return;
  } catch (_) {
    if (mySeq !== pollSeq) return;
    const fp = document.getElementById('fresh-pill');
    fp.className = 'pill err';
    fp.textContent = 'Offline';
    return;
  }
  try {
    if (activeTab === 'train') {
      updateUI(data);
    } else {
      lastState = data;
      updateHeaderUI(data);
    }
  } catch (err) {
    console.error('monitor render error:', err);
  }
}

refreshRunsCatalog().then(() => poll());
setInterval(poll, 3000);
setInterval(refreshRunsCatalog, 15000);
window.addEventListener('resize', () => { if (lastState && activeTab === 'train') updateUI(lastState); });
</script>
</body>
</html>
"""


def make_handler(state: ClusterMonitorState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(_sanitize_json_value(payload), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            run_q = qs["run"][0] if "run" in qs and qs["run"] else None
            ref_q = qs["ref"][0] if "ref" in qs and qs["ref"] else None

            if path in ("/", "/index.html"):
                body = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/runs":
                self._send_json(200, {"runs": state.list_runs()})
                return

            if path == "/api/state":
                try:
                    snap = state.snapshot(run_name=run_q, ref_spec=ref_q)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, snap)
                return

            if path == "/api/dataset":
                try:
                    overview = state.dataset_overview(run_name=run_q)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, overview)
                return

            if path == "/api/dataset/row":
                split = qs["split"][0] if "split" in qs and qs["split"] else "train"
                try:
                    idx = int(qs["index"][0]) if "index" in qs and qs["index"] else 0
                    max_chars = int(qs["max_chars"][0]) if "max_chars" in qs and qs["max_chars"] else 160_000
                except ValueError:
                    self._send_json(400, {"error": "index and max_chars must be integers"})
                    return
                try:
                    row_info = state.dataset_row(
                        split=split, index=idx, max_chars=max_chars, run_name=run_q
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except (ValueError, IndexError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, row_info)
                return

            self.send_response(404)
            self.end_headers()

    return _Handler


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Live DGX Spark DeepSeek-V4.1-Flash training monitor & Dataset Studio")
    ap.add_argument("--run-dir", type=Path, required=True, help="Training output dir with progress.json and metrics.jsonl")
    ap.add_argument("--runs-root", type=Path, default=None, help="Optional parent directory of multiple runs for run switching")
    ap.add_argument("--reference-metrics", type=Path, default=None, help="Optional reference metrics.jsonl overlay")
    ap.add_argument("--dataset-dir", type=Path, default=None, help="Optional dataset directory or JSONL path for Loss-Mask Studio")
    ap.add_argument("--train-jsonl", type=Path, default=None, help="Explicit train chat or .tokens.jsonl for Loss-Mask Studio")
    ap.add_argument("--val-jsonl", type=Path, default=None, help="Explicit val chat or .tokens.jsonl for Loss-Mask Studio")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model/tokenizer dir containing tokenizer.json for decoding")
    ap.add_argument("--allow-private-ips", action="store_true", help="Allow RFC1918 private IPs in Dataset Studio hygiene audit")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--poll-interval", type=float, default=10.0)
    ap.add_argument("--nodes-file", type=Path, default=None, help="JSON list of {rank,name,ip,fabric} nodes (or set DSV41_NODES_JSON)")
    ap.add_argument("--ssh-user", default=os.environ.get("SSH_USER", "admin"), help="SSH username for worker node probes")
    ap.add_argument("--no-cluster-probe", action="store_true", help="Disable SSH/docker node polling (offline test mode)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    state = ClusterMonitorState(
        args.run_dir,
        runs_root=args.runs_root,
        reference_metrics=args.reference_metrics,
        dataset_dir=args.dataset_dir,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        model_dir=args.model_dir,
        allow_private_ips=args.allow_private_ips,
        poll_interval_s=args.poll_interval,
        enable_cluster_probe=not args.no_cluster_probe,
        nodes_file=args.nodes_file,
        ssh_user=args.ssh_user,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    state.start()
    print(f"dsv41-train monitor listening on http://{args.host}:{args.port}/ (run_dir={args.run_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
