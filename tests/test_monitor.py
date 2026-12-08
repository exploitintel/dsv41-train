"""Tests for the live 8-Spark training monitor UI backend and HTTP endpoints."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from dsv41_train.monitor import (
    SPARK_NODES,
    ClusterMonitorState,
    make_handler,
    parse_node_probe,
)


def test_parse_node_probe_extracts_gpu_mem_container_and_cgroup() -> None:
    raw = "94, 59, 25.40\t128.00,26.50\trunning|Up 12 minutes\t5368709120,6442450944,0,\n"
    parsed = parse_node_probe(SPARK_NODES[0], raw)
    assert parsed["rank"] == 0
    assert parsed["name"] == SPARK_NODES[0]["name"]
    assert parsed["reachable"] is True
    assert parsed["gpu_util_pct"] == 94.0
    assert parsed["gpu_temp_c"] == 59.0
    assert parsed["gpu_power_w"] == 25.4
    assert parsed["mem_total_gib"] == 128.0
    assert parsed["mem_avail_gib"] == 26.5
    assert parsed["mem_used_gib"] == 101.5
    assert parsed["container_state"] == "running"
    assert parsed["cgroup_mem_gib"] == 5.0
    assert parsed["cgroup_peak_gib"] == 6.0
    assert parsed["cgroup_swap_bytes"] == 0

    # Handles empty / N/A fields cleanly without crashing.
    empty = parse_node_probe(SPARK_NODES[7], "N/A, N/A, N/A\t128.0,118.0\t\t\n")
    assert empty["gpu_util_pct"] is None
    assert empty["container_state"] == "none"
    assert empty["cgroup_swap_bytes"] is None

    # Leading tab (empty nvidia-smi output) must NOT shift remaining columns.
    missing_gpu = parse_node_probe(SPARK_NODES[1], "\t128.00,26.50\trunning|Up 5m\t5368709120,,0,\n")
    assert missing_gpu["gpu_util_pct"] is None
    assert missing_gpu["gpu_temp_c"] is None
    assert missing_gpu["mem_total_gib"] == 128.0
    assert missing_gpu["mem_avail_gib"] == 26.5
    assert missing_gpu["container_state"] == "running"
    assert missing_gpu["cgroup_mem_gib"] == 5.0
    assert missing_gpu["cgroup_peak_gib"] is None
    assert missing_gpu["cgroup_swap_bytes"] == 0

    # Non-finite float strings must map to None.
    nan_gpu = parse_node_probe(SPARK_NODES[2], "nan, inf, -inf\t128.0,26.5\trunning|Up 1m\t\n")
    assert nan_gpu["gpu_util_pct"] is None
    assert nan_gpu["gpu_temp_c"] is None
    assert nan_gpu["gpu_power_w"] is None


def test_monitor_http_serves_dashboard_and_live_state_with_tinker_reference(tmp_path: Path) -> None:
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "progress.json").write_text(
        json.dumps({"phase": "training", "step": 2, "total_steps": 140, "cumulative_tokens": 120000}),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 0, "epoch": 0, "test/nll": 0.91}) + "\n"
        + json.dumps({"step": 1, "epoch": 0, "train_mean_nll": 0.85, "grad_norm": 0.42, "peak_mem_gib": 98.5}) + "\n",
        encoding="utf-8",
    )
    ckpt = run_dir / "checkpoints" / "step-000001"
    ckpt.mkdir(parents=True)
    (ckpt / "step.json").write_text(json.dumps({"step": 1, "epoch": 0}), encoding="utf-8")
    (ckpt / "adapter_model.safetensors").write_bytes(b"0" * 1024 * 1024)

    ref_path = tmp_path / "tinker_ref.jsonl"
    ref_path.write_text(
        json.dumps({"step": 0, "test/nll": 0.90, "cost/cumulative_usd": 1.2}) + "\n"
        + json.dumps({"step": 1, "train_mean_nll": 0.84, "cost/cumulative_usd": 2.4}) + "\n",
        encoding="utf-8",
    )

    state = ClusterMonitorState(run_dir, reference_metrics=ref_path, enable_cluster_probe=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "DeepSeek-V4.1-Flash" in html
            assert "/api/state" in html

        with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as r:
            assert r.status == 200
            raw_body = r.read().decode("utf-8")
            assert "NaN" not in raw_body
            assert "Infinity" not in raw_body
            data = json.loads(raw_body)
            assert data["progress"]["step"] == 2
            assert len(data["metrics"]) == 2
            assert data["reference"]["total_cost_usd"] == 2.4
            assert len(data["checkpoints"]) == 1
            assert data["checkpoints"][0]["adapter_mb"] == 1.0
            assert len(data["nodes"]) == 8

        # Inject non-finite floats into progress.json and metrics.jsonl to verify strict JSON sanitization.
        (run_dir / "progress.json").write_text('{"phase": "training", "last_train_nll": NaN, "eta_s": Infinity}\n', encoding="utf-8")
        with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as r:
            assert r.status == 200
            sanitized_raw = r.read().decode("utf-8")
            assert "NaN" not in sanitized_raw
            assert "Infinity" not in sanitized_raw
            sanitized = json.loads(sanitized_raw)
            assert sanitized["progress"]["last_train_nll"] is None
            assert sanitized["progress"]["eta_s"] is None
    finally:
        server.shutdown()
        server.server_close()


def test_monitor_dedupes_resumed_metrics_and_aligns_zero_indexed_tinker_ref(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_resumed"
    run_dir.mkdir()
    # Simulate crash at step 4 -> resume from step 1 appending step 2 (must drop stale steps 3 and 4).
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "train_mean_nll": 0.9}) + "\n"
        + json.dumps({"step": 2, "train_mean_nll": 0.85}) + "\n"
        + json.dumps({"step": 3, "train_mean_nll": 0.84}) + "\n"
        + json.dumps({"step": 4, "train_mean_nll": 0.83}) + "\n"
        + json.dumps({"step": 2, "train_mean_nll": 0.82}) + "\n",
        encoding="utf-8",
    )
    # Simulate 0-indexed Tinker metrics.jsonl (step 0 has both test/nll and first train_mean_nll).
    ref_path = tmp_path / "tinker_0idx.jsonl"
    ref_path.write_text(
        json.dumps({"step": 0, "test/nll": 0.6954, "train_mean_nll": 0.7669, "cost/cumulative_usd": 1.0}) + "\n"
        + json.dumps({"step": 139, "train_mean_nll": 0.7039, "cost/cumulative_usd": 171.14}) + "\n",
        encoding="utf-8",
    )
    state = ClusterMonitorState(run_dir, reference_metrics=ref_path, enable_cluster_probe=False)
    snap = state.snapshot()
    assert [m["step"] for m in snap["metrics"]] == [1, 2]
    assert snap["metrics"][1]["train_mean_nll"] == 0.82

    ref_by_step = {p["step"]: p for p in snap["reference"]["points"]}
    assert ref_by_step[0]["test/nll"] == 0.6954
    assert "train_mean_nll" not in ref_by_step[0]
    assert ref_by_step[1]["train_mean_nll"] == 0.7669
    assert ref_by_step[140]["train_mean_nll"] == 0.7039
    assert snap["reference"]["total_steps"] == 140


def test_monitor_nodes_file_loading_and_missing_error(tmp_path: Path) -> None:
    import pytest

    run_dir = tmp_path / "run_nodes"
    run_dir.mkdir()
    nodes_path = tmp_path / "nodes.json"
    nodes_path.write_text(
        json.dumps([
            {"rank": 0, "name": "node-a", "ip": "192.0.2.10", "fabric": "10.30.0.10"},
            {"rank": 1, "name": "node-b", "ip": "192.0.2.11", "fabric": "10.30.0.11"},
        ]),
        encoding="utf-8",
    )
    state = ClusterMonitorState(run_dir, enable_cluster_probe=False, nodes_file=nodes_path)
    snap = state.snapshot()
    assert len(snap["nodes"]) == 2
    assert [n["name"] for n in snap["nodes"]] == ["node-a", "node-b"]

    with pytest.raises(FileNotFoundError, match="nodes file not found"):
        ClusterMonitorState(run_dir, enable_cluster_probe=False, nodes_file=tmp_path / "missing.json")
