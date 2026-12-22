"""Live web telemetry monitor for 8-Spark DeepSeek-V4.1-Flash LoRA training.

Serves a zero-dependency dark telemetry dashboard showing:
- Live training progress (phase, epoch, step, microbatch, current row length, ETA, tok/s)
- Interactive Train/Val NLL chart with optional Tinker reference curve overlay
- Grad norm, learning rate, step duration, and peak unified memory diagnostics
- Live 8-Spark hardware grid (GPU util, temp, power, unified RAM vs 112 GiB cap, 0 B swap)
- Live per-row microbatch ticker, checkpoint list, and Rank 0 console tail

Run on rank 0 (head node):
    python3 -m dsv41_train.monitor \\
        --run-dir ~/dsv41-train-runs/my-run \\
        --nodes-file ~/dsv41-train/nodes.json \\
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
import shlex
import signal
import subprocess
import threading
import time
from typing import Any
from urllib.parse import urlparse

# Default 8-Spark placeholder topology; override via --nodes-file or DSV41_NODES_JSON.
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


def _tail_logs(run_dir: Path, container_name: str = "dsv41-train", max_lines: int = 45) -> list[str]:
    """Read recent Rank 0 container logs in chronological order, falling back to launcher.log."""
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

    launcher_log = run_dir / "launcher.log"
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
            if last_step is not None and step <= last_step:
                # Resumed run rewound to an earlier checkpoint; drop stale post-checkpoint tail.
                for k in [k for k in by_step if k >= step]:
                    del by_step[k]
            by_step[step] = r
            last_step = step
        else:
            order_other.append(r)
    return [by_step[s] for s in sorted(by_step)] + order_other


def _list_checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    try:
        entries = sorted(ckpt_root.iterdir())
    except OSError:
        return []
    for p in entries:
        try:
            if not p.is_dir():
                continue
            meta = _read_json(p / "step.json") or {}
            adapter = p / "adapter_model.safetensors"
            adapter_mb = round(adapter.stat().st_size / (1024.0 * 1024.0), 1) if adapter.is_file() else None
            items.append(
                {
                    "name": p.name,
                    "step": meta.get("step"),
                    "epoch": meta.get("epoch"),
                    "adapter_mb": adapter_mb,
                }
            )
        except OSError:
            continue
    return items


class ClusterMonitorState:
    """Background-polled 8-Spark hardware telemetry + live training run reader."""

    def __init__(
        self,
        run_dir: Path,
        *,
        reference_metrics: Path | None = None,
        container_name: str = "dsv41-train",
        poll_interval_s: float = 10.0,
        enable_cluster_probe: bool = True,
        nodes_file: Path | None = None,
        ssh_user: str = "admin",
    ) -> None:
        self.run_dir = run_dir
        self.reference_metrics = reference_metrics
        self.container_name = container_name
        self.ssh_user = ssh_user
        self._node_specs = _load_nodes_config(nodes_file)
        self._probe_cmd = _build_node_probe_cmd(container_name)
        self.poll_interval_s = poll_interval_s
        self.enable_cluster_probe = enable_cluster_probe
        self._lock = threading.Lock()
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
        # Tinker metrics.jsonl is 0-indexed for train_mean_nll (step 0..139) while test/nll at
        # step k is evaluated BEFORE step k training (aligning directly with our 1-indexed step k).
        zero_indexed_train = any(r.get("step") == 0 and r.get("train_mean_nll") is not None for r in rows)
        by_step: dict[int, dict[str, Any]] = {}
        total_cost = 0.0
        total_tokens = 0
        for r in rows:
            if "cost/cumulative_usd" in r and r["cost/cumulative_usd"] is not None:
                total_cost = max(total_cost, float(r["cost/cumulative_usd"]))
            if "tokens/cumulative/trained" in r and r["tokens/cumulative/trained"] is not None:
                total_tokens = max(total_tokens, int(r["tokens/cumulative/trained"]))
            raw_step = r.get("step")
            if not isinstance(raw_step, int) or isinstance(raw_step, bool):
                continue
            if r.get("test/nll") is not None:
                entry = by_step.setdefault(raw_step, {"step": raw_step})
                entry["test/nll"] = round(float(r["test/nll"]), 6)
            if r.get("train_mean_nll") is not None:
                t_step = raw_step + 1 if zero_indexed_train else raw_step
                entry = by_step.setdefault(t_step, {"step": t_step})
                entry["train_mean_nll"] = round(float(r["train_mean_nll"]), 6)
                if r.get("cost/cumulative_usd") is not None:
                    entry["cost_usd"] = round(float(r["cost/cumulative_usd"]), 2)
        points = [by_step[s] for s in sorted(by_step)]
        return {
            "label": "Reference",
            "total_steps": max((int(p["step"]) for p in points if p.get("step") is not None), default=0),
            "total_cost_usd": round(total_cost, 2),
            "total_tokens": total_tokens,
            "points": points,
        }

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

    def snapshot(self) -> dict[str, Any]:
        progress = _read_json(self.run_dir / "progress.json")
        metrics = _dedupe_metrics_by_step(_read_jsonl(self.run_dir / "metrics.jsonl"))
        checkpoints = _list_checkpoints(self.run_dir)
        with self._lock:
            nodes = list(self._nodes)
            logs = list(self._logs)
            nodes_ts = self._nodes_updated_at
        return {
            "server_time": time.time(),
            "run_name": self.run_dir.name,
            "run_dir": str(self.run_dir),
            "progress": progress,
            "metrics": metrics,
            "reference": self._ref_cache,
            "checkpoints": checkpoints,
            "nodes": nodes,
            "nodes_updated_at": nodes_ts,
            "logs": logs,
        }


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DeepSeek-V4.1-Flash · 8x DGX Spark Training Monitor</title>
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
    padding: 20px 24px 36px;
  }
  .wrap { max-width: 1520px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
  .header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    padding: 16px 20px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
  }
  .title-block { display: flex; align-items: center; gap: 14px; }
  .logo {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(167,139,250,0.22));
    border: 1px solid var(--border-bright);
    display: grid; place-items: center; font-family: var(--mono); font-weight: 700; color: var(--cyan); font-size: 13px;
  }
  h1 { font-size: 17px; font-weight: 650; letter-spacing: -0.01em; }
  .sub { font-size: 12px; color: var(--text-dim); font-family: var(--mono); margin-top: 2px; }
  .header-right { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600; font-family: var(--mono); border: 1px solid var(--border);
    background: var(--bg-subtle); color: var(--text);
  }
  .pill.live { border-color: rgba(34,197,94,0.45); background: rgba(34,197,94,0.12); color: #86efac; }
  .pill.eval { border-color: rgba(167,139,250,0.45); background: rgba(167,139,250,0.14); color: #ddd6fe; }
  .pill.load { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); color: #fde68a; }
  .pill.done { border-color: rgba(56,189,248,0.5); background: rgba(56,189,248,0.14); color: #bae6fd; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .dot.pulse { animation: pulse 1.8s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.85); } }

  .progress-card {
    padding: 16px 20px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .progress-top { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
  .progress-label { font-size: 13px; font-weight: 600; color: var(--text); }
  .progress-meta { font-family: var(--mono); font-size: 12px; color: var(--text-dim); display: flex; gap: 16px; flex-wrap: wrap; }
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
  .pill.stale { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); color: #fde68a; }
  .pill.err { border-color: rgba(239,68,68,0.5); background: rgba(239,68,68,0.14); color: #fca5a5; }
  tr.inflight td { background: rgba(56, 189, 248, 0.06); color: var(--text); }
  tr.inflight.eval td { background: rgba(167, 139, 250, 0.08); }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 1020px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi {
    padding: 15px 18px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .kpi-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); font-weight: 650; }
  .kpi-val { font-family: var(--mono); font-size: 24px; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-family: var(--mono); font-size: 12px; color: var(--text-dim); }
  .good { color: #4ade80; } .warn { color: #fbbf24; } .bad { color: #f87171; } .accent { color: var(--cyan); }

  .charts-grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; }
  @media (max-width: 1100px) { .charts-grid { grid-template-columns: 1fr; } }
  .panel {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; display: flex; flex-direction: column; gap: 12px;
  }
  .panel-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .panel-title { font-size: 13px; font-weight: 650; letter-spacing: -0.01em; }
  .legend { display: flex; align-items: center; gap: 14px; font-size: 11px; font-family: var(--mono); color: var(--text-dim); flex-wrap: wrap; }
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
  .node-ip { font-family: var(--mono); font-size: 11px; color: var(--text-muted); }
  .meter-row { display: flex; flex-direction: column; gap: 3px; }
  .meter-lbl { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--text-dim); }
  .mini-track { height: 6px; background: var(--bg-subtle); border-radius: 999px; overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 999px; transition: width 0.4s ease; }
  .node-foot { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--text-dim); padding-top: 2px; border-top: 1px solid rgba(35,46,69,0.6); }

  .bottom-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1100px) { .bottom-grid { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; font-variant-numeric: tabular-nums; }
  th { text-align: left; color: var(--text-muted); font-weight: 600; font-size: 11px; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  td { padding: 6px 8px; border-bottom: 1px solid rgba(35,46,69,0.5); color: var(--text-dim); }
  td.num, th.num { text-align: right; }
  tr:first-child td { color: var(--text); }
  .console {
    background: #070a10; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font-family: var(--mono); font-size: 11px; line-height: 1.5; color: #cbd5e1;
    height: 290px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }
  .ckpt-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .ckpt-chip {
    padding: 3px 8px; border-radius: 6px; background: var(--bg-subtle); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px; color: var(--text-dim);
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="header">
    <div class="title-block">
      <div class="logo">V4.1</div>
      <div>
        <h1 id="run-title">DeepSeek-V4.1-Flash · 8x DGX Spark LoRA SFT</h1>
        <div class="sub" id="run-sub">Loading telemetry...</div>
      </div>
    </div>
    <div class="header-right">
      <span class="pill" id="phase-pill"><span class="dot pulse"></span><span id="phase-text">CONNECTING</span></span>
      <span class="pill" id="elapsed-pill" title="Wall-clock elapsed since run start">Elapsed --</span>
      <span class="pill" id="eta-pill" title="Estimated remaining training-row time (excludes periodic validation passes)">Train ETA --</span>
      <span class="pill" id="fresh-pill" title="Time since last progress.json update">Sync --</span>
    </div>
  </header>

  <section class="progress-card">
    <div class="progress-top">
      <div class="progress-label" id="prog-label">Waiting for rank 0 progress.json...</div>
      <div class="progress-meta">
        <span id="prog-rows">Rows: --</span>
        <span id="prog-tokens">Tokens: --</span>
        <span id="prog-current">Active row: --</span>
        <span id="prog-savings">Local savings vs Tinker: --</span>
      </div>
    </div>
    <div class="bar-track"><div class="bar-fill" id="prog-bar"></div></div>
  </section>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-title">Train NLL</div>
      <div class="kpi-val accent" id="kpi-train-nll">--</div>
      <div class="kpi-sub" id="kpi-train-sub">Tinker ref: --</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Validation NLL</div>
      <div class="kpi-val" style="color:var(--violet)" id="kpi-val-nll">--</div>
      <div class="kpi-sub" id="kpi-val-sub">Step-0 baseline: --</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Throughput &amp; Optimization</div>
      <div class="kpi-val" id="kpi-tps">--</div>
      <div class="kpi-sub" id="kpi-opt-sub">LR -- · grad_norm --</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Peak Node Memory &amp; GPU Power</div>
      <div class="kpi-val" id="kpi-mem">--</div>
      <div class="kpi-sub" id="kpi-cluster-sub">CgSwap: -- · 8-GPU: --</div>
    </div>
  </section>

  <section class="charts-grid">
    <div class="panel">
      <div class="panel-head">
        <div class="panel-title">Loss Curve · Live Cluster vs Reference</div>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:var(--cyan)"></span><span id="leg-live-train">8-Spark Train (EMA)</span></span>
          <span class="legend-item"><span class="swatch dot" style="background:var(--violet)"></span>8-Spark Val</span>
          <span class="legend-item"><span class="swatch dash"></span><span id="leg-ref-train">Tinker Train (EMA)</span></span>
          <span class="legend-item"><span class="swatch dot" style="background:var(--amber)"></span>Tinker Val Ref</span>
          <button class="toggle-btn" id="smooth-btn">Smooth: ON</button>
          <button class="toggle-btn" id="zoom-btn">View: Full 0-140</button>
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
        <div class="panel-title" id="mem-chart-title">Rank-0 Peak CUDA (GiB) &amp; Step Duration</div>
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

  <section class="panel">
    <div class="panel-head">
      <div class="panel-title">8-Spark Cluster Telemetry (Rank Order R0-R7 · RoCE v2 200GbE)</div>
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
              <th class="num">Row NLL</th><th class="num">Time</th><th class="num">All-8 Tok/s</th>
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
        <div class="panel-title">Rank 0 Live Console &amp; Local Checkpoints</div>
        <div class="ckpt-row" id="ckpt-row"></div>
      </div>
      <div class="console" id="console-box">Waiting for logs...</div>
    </div>
  </section>
</div>

<script>
let zoomLive = false;
let smoothRef = true;
let lastState = null;

document.getElementById('smooth-btn').addEventListener('click', () => {
  smoothRef = !smoothRef;
  document.getElementById('smooth-btn').textContent = smoothRef ? 'Smooth: ON' : 'Smooth: OFF';
  if (lastState) renderLossChart(lastState);
});
document.getElementById('zoom-btn').addEventListener('click', () => {
  zoomLive = !zoomLive;
  document.getElementById('zoom-btn').textContent = zoomLive ? 'View: Zoom Live' : 'View: Full 0-140';
  if (lastState) renderLossChart(lastState);
});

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

function escHtml(v) {
  return String(v ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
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

function renderLossChart(st) {
  const svg = document.getElementById('loss-svg');
  const box = document.getElementById('loss-box');
  const tip = document.getElementById('loss-tip');
  const W = Math.max(360, box.clientWidth || 720);
  const H = box.clientHeight || 270;
  const pad = { l: 46, r: 16, t: 12, b: 28 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const liveMetrics = st.metrics || [];
  const liveTrain = liveMetrics.filter(m => m.train_mean_nll != null && m.step > 0);
  const liveVal = liveMetrics.filter(m => m['test/nll'] != null);
  const refPts = (st.reference && st.reference.points) ? st.reference.points : [];
  const refTrain = refPts.filter(p => p.train_mean_nll != null);
  const refVal = refPts.filter(p => p['test/nll'] != null);

  const maxLiveStep = Math.max(
    1,
    ...liveMetrics.map(m => m.step || 0),
    st.progress ? (st.progress.step || 0) : 0
  );
  const totalSteps = (st.progress && st.progress.total_steps) || (st.reference && st.reference.total_steps) || 140;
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
  const stepsPerEpoch = (st.progress && st.progress.steps_per_epoch) || 70;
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
  // Subtle vertical epoch boundary markers (e.g. Epoch 2 at step 70).
  if (stepsPerEpoch > 0) {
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

  document.getElementById('leg-live-train').textContent = (smoothRef && liveTrain.length >= 4) ? '8-Spark Train (EMA)' : '8-Spark Train (raw)';
  document.getElementById('leg-ref-train').textContent = smoothRef ? 'Tinker Train (EMA)' : 'Tinker Train (raw)';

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
      html += `<div style="color:#38bdf8">8-Spark Train: ${lm.train_mean_nll.toFixed(4)}${emaTag}</div>`;
    }
    if (lm && lm['test/nll'] != null) html += `<div style="color:#a78bfa">8-Spark Val:   ${lm['test/nll'].toFixed(4)}</div>`;
    if (rm && rm.train_mean_nll != null) {
      const emaTag = (smoothRef && rEma != null) ? ` (EMA ${rEma.toFixed(4)})` : '';
      html += `<div style="color:#f59e0b">Tinker Train:  ${rm.train_mean_nll.toFixed(4)}${emaTag}</div>`;
    }
    if (rm && rm['test/nll'] != null) html += `<div style="color:#fbbf24">Tinker Val:    ${rm['test/nll'].toFixed(4)}</div>`;
    if (lm && lm.grad_norm != null) {
      const dur = lm.train_step_s != null ? `${fmtDur(lm.train_step_s)} train` : `${fmtDur(lm.step_s)}${lm['test/nll'] != null ? ' incl. eval' : ''}`;
      html += `<div style="color:#94a3b8">grad_norm: ${Number(lm.grad_norm).toFixed(4)} · ${escHtml(dur)}</div>`;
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

function renderNodes(nodes) {
  const grid = document.getElementById('nodes-grid');
  let totPwr = 0, gpuSum = 0, gpuCnt = 0, maxMem = 0, maxTotal = 0, sumMem = 0, sumTotal = 0, maxCgPeak = null, maxSwap = null, running = 0;
  let html = '';
  for (const n of nodes) {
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
          <span>${n.gpu_temp_c != null ? n.gpu_temp_c.toFixed(0)+'°C' : '--'} · ${n.gpu_power_w != null ? n.gpu_power_w.toFixed(1)+'W' : '--'}</span>
          <span>Avail ${n.mem_avail_gib != null ? n.mem_avail_gib.toFixed(1)+' GiB' : '--'}</span>
          <span class="${swapCls}">CgSwap ${swapStr}</span>
        </div>
      </div>`;
  }
  grid.innerHTML = html;
  const avgGpu = gpuCnt ? (gpuSum / gpuCnt).toFixed(0) + '%' : '--';
  const ramPart = sumTotal > 0 ? ` · Cluster RAM ${sumMem.toFixed(0)}/${sumTotal.toFixed(0)} GiB` : '';
  const cgPart = maxCgPeak != null ? ` · CPU cgroup ${maxCgPeak.toFixed(1)} GiB` : '';
  document.getElementById('cluster-summary').textContent = `${running}/${nodes.length} running${ramPart} · avg GPU ${avgGpu}${cgPart} · ${nodes.length}-GPU ${totPwr.toFixed(0)} W`;
  return { totPwr, avgGpu, maxMem, maxTotal: maxTotal || 123, sumMem, sumTotal, maxCgPeak, maxSwap, running };
}

function updateUI(st) {
  lastState = st;
  const p = st.progress || {};
  const metrics = st.metrics || [];
  const trainM = metrics.filter(m => m.train_mean_nll != null && m.step > 0);
  const valM = metrics.filter(m => m['test/nll'] != null);
  const latestTrain = trainM.length ? trainM[trainM.length - 1] : null;
  const latestVal = valM.length ? valM[valM.length - 1] : null;
  const step0Val = valM.find(m => m.step === 0);

  document.getElementById('run-title').textContent = `DeepSeek-V4.1-Flash · ${st.run_name}`;
  const lw = p.loss_weighting || 'example';
  document.getElementById('run-sub').textContent =
    `${p.dataset || 'dataset'} · SP=8 EP=8 VP=8 · LoRA r=${p.lora_rank || 32} α=${p.lora_alpha || 64} · bs=${p.batch_size || 4} · ${p.epochs || 2} epochs (${p.total_steps || 140} steps) · loss=${lw}`;

  const phase = (p.phase || 'starting').toUpperCase().replace(/_/g, ' ');
  const pill = document.getElementById('phase-pill');
  pill.className = 'pill ' + (p.phase === 'training' ? 'live' : p.phase === 'done' ? 'done' : (p.phase || '').startsWith('eval') ? 'eval' : 'load');
  document.getElementById('phase-text').textContent = phase;

  const elapsed = p.phase === 'done'
    ? (p.total_elapsed_s != null ? p.total_elapsed_s : (p.updated_at && p.started_at ? Math.max(0, p.updated_at - p.started_at) : p.elapsed_s))
    : (p.started_at ? (st.server_time - p.started_at) : null);
  document.getElementById('elapsed-pill').textContent = 'Elapsed ' + fmtDur(elapsed);
  document.getElementById('eta-pill').textContent = 'Train ETA ' + fmtDur(p.eta_s);

  const recent = (p.recent_rows || []).slice().reverse();
  const isEvalPhase = p.phase === 'eval_step0' || p.phase === 'eval';
  const evalTot = p.eval_total_rows || 31;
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
  } else if (progAge != null && progAge > 900) {
    freshPill.className = 'pill stale';
    freshPill.textContent = 'Stale ' + fmtDur(progAge);
  } else {
    freshPill.className = 'pill live';
    const prefix = (trainRowInFlight || evalRowInFlight) ? 'Row ' : 'Updated ';
    freshPill.textContent = progAge != null ? prefix + fmtDur(progAge) : 'Live';
  }

  const totalRows = p.total_rows_planned || ((p.total_steps || 140) * (p.batch_size || 4));
  const doneRows = p.cumulative_rows_done || 0;
  const trainPct = p.phase === 'done' ? 100 : (totalRows > 0 ? Math.min(100, (doneRows / totalRows) * 100) : 0);
  const evalDone = Math.max(0, evalRow - 1);
  const evalPct = evalTot > 0 ? Math.min(100, (evalDone / evalTot) * 100) : 0;
  const barEl = document.getElementById('prog-bar');
  barEl.className = isEvalPhase ? 'bar-fill eval' : 'bar-fill';
  barEl.style.width = (isEvalPhase ? evalPct : trainPct).toFixed(2) + '%';

  let lbl = `Step ${p.step || 0} / ${p.total_steps || 140} · Epoch ${(p.epoch || 0) + 1} / ${p.epochs || 2}`;
  if (p.phase === 'loading_weights') lbl = 'Loading 476 GiB sharded weights onto 8 Sparks (65.3 GiB/rank)...';
  else if (p.phase === 'eval_step0') lbl = evalRow > 0 ? `Step-0 validation · running row ${evalRow}/${evalTot} (${evalDone} done, ${evalPct.toFixed(0)}%)` : `Step-0 validation · starting (${evalTot} rows)...`;
  else if (p.phase === 'eval') lbl = evalRow > 0 ? `Validation @step ${p.step || 0} · running row ${evalRow}/${evalTot} (${evalDone} done, ${evalPct.toFixed(0)}%)` : `Validation @step ${p.step || 0} · starting (${evalTot} rows)...`;
  else if (p.phase === 'training') lbl += ` · Microbatch ${p.microbatch || 0}/${p.microbatch_total || 4} (${trainPct.toFixed(1)}%)`;
  else if (p.phase === 'done') lbl = `Completed all ${p.total_steps || 140} steps · Final PEFT adapter exported`;
  document.getElementById('prog-label').textContent = lbl;

  const lastCompletedStep = latestTrain ? latestTrain.step : 0;
  const metricsTok = trainM.reduce((acc, m) => acc + (m.tokens || 0), 0);
  const inStepTok = recent.filter(r => r.step > lastCompletedStep).reduce((acc, r) => acc + (r.seq_len || 0), 0);
  const totalTrainedTok = Math.max(p.cumulative_tokens || 0, metricsTok + inStepTok);

  document.getElementById('prog-rows').textContent = `Rows: ${doneRows} / ${totalRows}`;
  document.getElementById('prog-tokens').textContent = `Train tokens: ${fmtTok(totalTrainedTok)} (${fmtTok(p.cumulative_loss_tokens || 0)} loss)`;
  document.getElementById('prog-current').textContent = `Active row: ${p.current_seq_len ? fmtInt(p.current_seq_len) + ' tok' : '--'}`;
  const refCost = st.reference && st.reference.total_cost_usd ? st.reference.total_cost_usd : 0;
  const refTok = st.reference && st.reference.total_tokens ? st.reference.total_tokens : 0;
  const tokFrac = p.phase === 'done' ? 1.0 : (refTok > 0 ? Math.min(1.0, totalTrainedTok / refTok) : (trainPct / 100));
  const basisTag = refTok > 0 ? ' (tok)' : '';
  document.getElementById('prog-savings').textContent = refCost > 0
    ? `Saved vs Reference${basisTag}: $${(refCost * tokFrac).toFixed(2)} / $${refCost.toFixed(2)}`
    : 'Reference cost: none';

  // KPI cards
  document.getElementById('kpi-train-nll').textContent = latestTrain ? latestTrain.train_mean_nll.toFixed(4) : '--';
  let refMatch = latestTrain ? `Step ${latestTrain.step} completed` : 'Waiting for step 1...';
  const kpiTrainSubEl = document.getElementById('kpi-train-sub');
  kpiTrainSubEl.title = '';
  if (latestTrain && st.reference) {
    const refTrainPts = st.reference.points.filter(x => x.train_mean_nll != null).map(x => [x.step, x.train_mean_nll]);
    const refEmaMap = new Map(emaSeries(refTrainPts, 0.22).map(x => [x[0], x[1]]));
    const rEma = refEmaMap.get(latestTrain.step);
    const rp = st.reference.points.find(x => x.step === latestTrain.step && x.train_mean_nll != null);
    if (rEma != null) {
      const diff = latestTrain.train_mean_nll - rEma;
      refMatch = `Tinker EMA @${latestTrain.step}: ${rEma.toFixed(4)} (${diff >= 0 ? '+' : ''}${diff.toFixed(4)})`;
      kpiTrainSubEl.title = rp
        ? `Raw Tinker step ${latestTrain.step}: ${rp.train_mean_nll.toFixed(4)} (different 4-row random shuffle order)`
        : '';
    }
  }
  kpiTrainSubEl.textContent = refMatch;

  document.getElementById('kpi-val-nll').textContent = latestVal ? latestVal['test/nll'].toFixed(4) : '--';
  let valSub = 'Waiting for step-0 eval...';
  if (latestVal) {
    const refV = st.reference ? st.reference.points.find(x => x.step === latestVal.step && x['test/nll'] != null) : null;
    if (refV) {
      const vDiff = latestVal['test/nll'] - refV['test/nll'];
      valSub = `Tinker @${latestVal.step}: ${refV['test/nll'].toFixed(4)} (${vDiff >= 0 ? '+' : ''}${vDiff.toFixed(4)})`;
    } else if (step0Val) {
      valSub = `Step-0: ${step0Val['test/nll'].toFixed(4)} · eval @step ${latestVal.step}`;
    } else {
      valSub = `Latest eval @step ${latestVal.step}`;
    }
  }
  document.getElementById('kpi-val-sub').textContent = valSub;

  document.getElementById('kpi-tps').textContent = p.tokens_per_s ? `${fmtInt(p.tokens_per_s)} tok/s` : '--';
  const lrVal = latestTrain ? latestTrain.learning_rate : (p.learning_rate ?? p.learning_rate_init);
  const gnVal = latestTrain ? latestTrain.grad_norm : p.last_grad_norm;
  document.getElementById('kpi-opt-sub').textContent =
    `All-8 avg · LR ${lrVal != null ? Number(lrVal).toExponential(2) : '--'} · gnorm ${gnVal != null ? Number(gnVal).toFixed(3) : '--'}`;

  const cs = renderNodes(st.nodes || []);
  const swapBadge = cs.maxSwap == null
    ? '<span>--</span>'
    : `<span class="${cs.maxSwap === 0 ? 'good' : 'bad'}">${escHtml(cs.maxSwap)} B</span>`;
  const hasClusterMaxCuda = latestTrain && latestTrain.peak_mem_is_cluster_max === true;
  document.getElementById('mem-chart-title').textContent = hasClusterMaxCuda
    ? 'Max-Rank Peak CUDA (GiB) & Step Duration'
    : 'Rank-0 Peak CUDA (GiB) & Step Duration';
  if (latestTrain && latestTrain.peak_mem_gib != null) {
    document.getElementById('kpi-mem').textContent = `${latestTrain.peak_mem_gib.toFixed(1)} / 112 GiB`;
    const hostStr = cs.maxMem > 0 ? `${cs.maxMem.toFixed(1)}/${cs.maxTotal.toFixed(0)}G` : '--';
    const scopeTag = hasClusterMaxCuda ? 'Max CUDA' : 'R0 CUDA';
    const swapPart = cs.maxSwap != null && cs.maxSwap > 0 ? ` · CgSwap ${swapBadge}` : '';
    document.getElementById('kpi-cluster-sub').innerHTML =
      `${scopeTag} · Host ${hostStr}${swapPart} · 8-GPU ${cs.totPwr.toFixed(0)} W`;
  } else {
    document.getElementById('kpi-mem').textContent = cs.maxMem ? `${cs.maxMem.toFixed(1)} / ${cs.maxTotal.toFixed(0)} GiB` : '--';
    document.getElementById('kpi-cluster-sub').innerHTML =
      `Max node RAM · CgSwap ${swapBadge} · 8-GPU ${cs.totPwr.toFixed(0)} W`;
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
  if (rowHtml) {
    tbody.innerHTML = rowHtml;
  } else {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;padding:18px;color:var(--text-muted)">Waiting for first sequence...</td></tr>';
  }

  // Checkpoints
  const ckpts = st.checkpoints || [];
  document.getElementById('ckpt-row').innerHTML = ckpts.length
    ? ckpts.map(c => `<span class="ckpt-chip">${escHtml(c.name)}${c.adapter_mb ? ` (${escHtml(c.adapter_mb)} MiB)` : ''}</span>`).join('')
    : '<span class="ckpt-chip">No checkpoints yet</span>';

  // Console tail
  const con = document.getElementById('console-box');
  const atBottom = Math.abs(con.scrollHeight - con.scrollTop - con.clientHeight) < 30;
  con.textContent = (st.logs && st.logs.length) ? st.logs.join('\\n') : 'Waiting for container stdout...';
  if (atBottom) con.scrollTop = con.scrollHeight;
}

async function poll() {
  let data = null;
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (!res.ok) {
      const fp = document.getElementById('fresh-pill');
      fp.className = 'pill err';
      fp.textContent = 'HTTP ' + res.status;
      return;
    }
    data = await res.json();
  } catch (_) {
    const fp = document.getElementById('fresh-pill');
    fp.className = 'pill err';
    fp.textContent = 'Offline';
    return;
  }
  try {
    updateUI(data);
  } catch (err) {
    console.error('monitor render error:', err);
  }
}
poll();
setInterval(poll, 3000);
window.addEventListener('resize', () => { if (lastState) updateUI(lastState); });
</script>
</body>
</html>
"""


def make_handler(state: ClusterMonitorState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                body = json.dumps(_sanitize_json_value(state.snapshot()), allow_nan=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    return _Handler


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Live 8-Spark DeepSeek-V4.1-Flash training monitor UI")
    ap.add_argument("--run-dir", type=Path, required=True, help="Training output dir with progress.json and metrics.jsonl")
    ap.add_argument("--reference-metrics", type=Path, default=None, help="Optional Tinker reference metrics.jsonl")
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
        reference_metrics=args.reference_metrics,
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
