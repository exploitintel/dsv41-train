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


def test_monitor_v2_multirun_security_group_val_best_ckpt_and_dataset_studio(tmp_path: Path) -> None:
    import urllib.error
    from dsv41_train.dataset_tools import _UNICODE_TO_BYTE
    from dsv41_train.monitor import _DASHBOARD_HTML, parse_reference_metrics

    # Enforce plain-hyphen style invariants across entire dashboard HTML/JS.
    assert "\u00b7" not in _DASHBOARD_HTML
    assert "\u2014" not in _DASHBOARD_HTML
    assert "\u2013" not in _DASHBOARD_HTML

    # Verify event-based reference metrics (`completed_steps`, `val/nll_example`, `val/nll_by_group`).
    ev_ref = parse_reference_metrics(
        [
            {"event": "eval", "completed_steps": 0, "val/nll_example": 0.62, "val/nll_by_group": {"domain": 0.65, "anchor": 0.55}},
            {"event": "train_step", "completed_steps": 1, "train_mean_nll": 0.59, "cost/cumulative_usd": 1.5, "tokens/cumulative/trained": 50000},
            {"event": "eval", "completed_steps": 65, "val/nll_example": 0.54, "val/nll_by_group": {"domain": 0.56, "anchor": 0.50}},
        ],
        label="cloud-ref",
    )
    assert ev_ref is not None
    assert ev_ref["label"] == "cloud-ref"
    pts_by_step = {p["step"]: p for p in ev_ref["points"]}
    assert pts_by_step[0]["test/nll"] == 0.62
    assert pts_by_step[0]["val_nll_by_group"] == {"domain": 0.65, "anchor": 0.55}
    assert pts_by_step[1]["train_mean_nll"] == 0.59
    assert pts_by_step[65]["test/nll"] == 0.54

    # Set up multi-run directory (`run_a` active 4-Spark run, `run_b` sibling historical run, `secret_dir` outside).
    runs_root = tmp_path / "runs"
    run_a = runs_root / "run_a"
    run_b = runs_root / "run_b"
    data_dir = runs_root / "data"
    tok_dir = tmp_path / "tok"
    for d in (run_a, run_b, data_dir, tok_dir):
        d.mkdir(parents=True)
    outside = tmp_path / "outside_run"
    outside.mkdir()
    (outside / "progress.json").write_text('{"phase": "secret"}', encoding="utf-8")

    (run_a / "progress.json").write_text(
        json.dumps(
            {
                "phase": "training",
                "dataset": "demo.train.tokens.jsonl",
                "world_size": 4,
                "step": 20,
                "total_steps": 40,
                "cumulative_tokens": 200_000,
                "total_tokens_planned": 400_000,
                "train_eta_s": 500.0,
                "eta_s": 540.0,
            }
        ),
        encoding="utf-8",
    )
    (run_a / "metrics.jsonl").write_text(
        json.dumps({"step": 0, "test/nll": 0.80, "val_nll_by_group": {"domain": 0.85, "anchor": 0.70}, "val_rows_by_group": {"domain": 2, "anchor": 1}}) + "\n"
        + json.dumps({"step": 10, "train_mean_nll": 0.71, "test/nll": 0.62, "tokens": 100_000}) + "\n"
        + json.dumps({"step": 20, "train_mean_nll": 0.68, "test/nll": 0.66, "val_nll_by_group": {"domain": 0.69, "anchor": 0.60}, "tokens": 100_000}) + "\n",
        encoding="utf-8",
    )
    for s_num in (10, 20):
        ck = run_a / "checkpoints" / f"step-{s_num:06d}"
        ck.mkdir(parents=True)
        (ck / "step.json").write_text(json.dumps({"step": s_num, "epoch": 0}), encoding="utf-8")
    # Also create `final` checkpoint at step 10 to verify `step-000010` sorts BEFORE `final` and wins tie-breaking!
    ck_final = run_a / "checkpoints" / "final"
    ck_final.mkdir(parents=True)
    (ck_final / "step.json").write_text(json.dumps({"step": 10, "epoch": 0}), encoding="utf-8")

    (run_b / "progress.json").write_text(
        json.dumps({"phase": "done", "world_size": 8, "step": 20, "total_steps": 20}),
        encoding="utf-8",
    )
    (run_b / "metrics.jsonl").write_text(
        json.dumps({"step": 0, "test/nll": 0.81}) + "\n"
        + json.dumps({"step": 20, "train_mean_nll": 0.70, "test/nll": 0.64, "tokens": 190_000}) + "\n",
        encoding="utf-8",
    )

    # Build mini ByteLevel tokenizer + pre-tokenized train/val splits for Dataset Studio.
    b2u = {b: ch for ch, b in _UNICODE_TO_BYTE.items()}
    (tok_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "decoder": {"type": "ByteLevel"},
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "".join(b2u[b] for b in b"user "): 1,
                        "".join(b2u[b] for b in b"answer"): 2,
                        "".join(b2u[b] for b in b"val "): 3,
                    },
                },
                "added_tokens": [{"id": 0, "content": "<BOS>", "special": True}],
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "demo.train.tokens.jsonl").write_text(
        json.dumps({"ids": [0, 1, 2], "loss_weights": [0.0, 0.0, 1.0], "group": "g-tr"}) + "\n",
        encoding="utf-8",
    )
    (data_dir / "demo.val.tokens.jsonl").write_text(
        json.dumps({"ids": [0, 3, 2], "loss_weights": [0.0, 0.0, 1.0], "group": "g-va"}) + "\n",
        encoding="utf-8",
    )

    state = ClusterMonitorState(
        run_a,
        runs_root=runs_root,
        dataset_dir=data_dir,
        model_dir=tok_dir,
        enable_cluster_probe=False,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. `/api/runs` lists both `run_a` (primary) and `run_b`, never `data` (no run artifacts).
        with urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=3) as r:
            runs = json.loads(r.read().decode("utf-8"))["runs"]
            assert [x["name"] for x in runs] == ["run_a", "run_b"]
            assert runs[0]["is_primary"] is True

        # 2. `/api/state?run=run_a&ref=run:run_b` overlays sibling `run_b` as reference and marks `step-000010` Best Val!
        with urlopen(f"http://127.0.0.1:{port}/api/state?run=run_a&ref=run:run_b", timeout=3) as r:
            snap_a = json.loads(r.read().decode("utf-8"))
            assert snap_a["progress"]["world_size"] == 4
            assert snap_a["reference"]["label"] == "run_b"
            assert snap_a["reference"]["total_tokens"] == 190_000
            ck_by_name = {c["name"]: c for c in snap_a["checkpoints"]}
            assert ck_by_name["step-000010"]["val_nll"] == 0.62
            assert ck_by_name["step-000010"]["is_best_val"] is True
            assert ck_by_name["step-000020"]["is_best_val"] is False

        # 3. Path traversal attempts on `?run=` and `?ref=` must return 404.
        for bad_qs in (
            "?run=../outside_run",
            "?run=..%2Foutside_run",
            "?run=data",
            "?ref=run:../outside_run",
            "?ref=invalid_scheme",
        ):
            try:
                urlopen(f"http://127.0.0.1:{port}/api/state{bad_qs}", timeout=3)
                raise AssertionError(f"expected HTTP 404 for {bad_qs}")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404

        # 4. `/api/dataset` and `/api/dataset/row` serve zero-leakage audit and decoded loss-mask spans.
        with urlopen(f"http://127.0.0.1:{port}/api/dataset", timeout=3) as r:
            ds_ov = json.loads(r.read().decode("utf-8"))
            assert ds_ov["available"] is True
            assert ds_ov["has_tokenizer_decoder"] is True
            assert ds_ov["audit"]["status"] == "PASS"
            assert ds_ov["audit"]["group_overlap"] == []

        with urlopen(f"http://127.0.0.1:{port}/api/dataset/row?split=train&index=0", timeout=3) as r:
            row0 = json.loads(r.read().decode("utf-8"))
            assert row0["decoded_with_tokenizer"] is True
            assert [sp["text"] for sp in row0["spans"]] == ["<BOS>user ", "answer"]
            assert [sp["trainable"] for sp in row0["spans"]] == [False, True]

        # Out-of-bounds row index returns HTTP 400.
        try:
            urlopen(f"http://127.0.0.1:{port}/api/dataset/row?split=train&index=99", timeout=3)
            raise AssertionError("expected HTTP 400 for out-of-range row index")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # 5. Path-traversal `progress.json["dataset"]` hints (`../outside.jsonl`, `/etc/hosts`) must NEVER escape!
        secret_jsonl = tmp_path / "outside.jsonl"
        secret_jsonl.write_text('{"ids": [0, 1], "loss_weights": [0.0, 1.0]}\n', encoding="utf-8")
        run_c = runs_root / "run_c"
        run_c.mkdir()
        for bad_hint in ("../outside.jsonl", "../../outside.jsonl", str(secret_jsonl)):
            (run_c / "progress.json").write_text(json.dumps({"phase": "done", "dataset": bad_hint}), encoding="utf-8")
            state_no_explicit = ClusterMonitorState(run_c, runs_root=runs_root, enable_cluster_probe=False)
            assert state_no_explicit.dataset_overview()["available"] is False
            try:
                state_no_explicit.dataset_row(split="train", index=0)
                raise AssertionError(f"expected FileNotFoundError for traversal hint {bad_hint!r}")
            except FileNotFoundError:
                pass
    finally:
        server.shutdown()
        server.server_close()


def test_monitor_polish_backfill_eta_stem_strip_launcher_log_and_js_syntax(tmp_path: Path) -> None:
    import re
    import shutil
    import subprocess
    from dsv41_train.monitor import _DASHBOARD_HTML

    runs_root = tmp_path / "runs"
    run_dir = runs_root / "active_v1"
    data_dir = runs_root / "data"
    run_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # Sibling `<run_name>.launcher.log` fallback when `run_dir/launcher.log` is absent.
    (runs_root / "active_v1.launcher.log").write_text("rank0: step 6 started\nrank0: mb 2/4 ok\n", encoding="utf-8")

    # Reference file ending in `.metrics.jsonl` must strip `.metrics` suffix cleanly.
    ref_file = runs_root / "cloud-baseline.metrics.jsonl"
    ref_file.write_text(
        json.dumps({"step": 0, "test/nll": 0.75}) + "\n"
        + json.dumps({"step": 10, "train_mean_nll": 0.61, "cost/cumulative_usd": 12.5}) + "\n",
        encoding="utf-8",
    )

    # Pre-v0.3.0 `progress.json` without `total_tokens_planned` or `num_val_rows`, paired with `<prefix>.report.json`.
    (data_dir / "bundle.train.tokens.jsonl").write_text(
        json.dumps({"ids": [1, 2, 3], "loss_weights": [0.0, 1.0, 1.0]}) + "\n",
        encoding="utf-8",
    )
    (data_dir / "bundle.report.json").write_text(
        json.dumps({"tokens_by_split": {"train": 50_000, "val": 10_000}}),
        encoding="utf-8",
    )
    (run_dir / "progress.json").write_text(
        json.dumps(
            {
                "phase": "training",
                "dataset": "bundle.train.tokens.jsonl",
                "epochs": 2,
                "step": 6,
                "total_steps": 10,
                "cumulative_tokens": 60_000,
                "tokens_per_s": 200.0,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 0, "test/nll": 0.76, "eval_s": 30.0}) + "\n"
        + json.dumps({"step": 5, "train_mean_nll": 0.64, "test/nll": 0.62, "eval_s": 32.0}) + "\n",
        encoding="utf-8",
    )

    # Check non-primary run log reading + primary snapshot backfill.
    other_run = runs_root / "primary_idle"
    other_run.mkdir()
    (other_run / "progress.json").write_text(json.dumps({"phase": "done"}), encoding="utf-8")

    st = ClusterMonitorState(
        other_run,
        runs_root=runs_root,
        reference_metrics=ref_file,
        dataset_dir=data_dir,
        enable_cluster_probe=False,
    )
    snap = st.snapshot(run_name="active_v1")
    assert snap["reference"]["label"] == "cloud-baseline"
    assert snap["logs"] == ["rank0: step 6 started", "rank0: mb 2/4 ok"]
    assert snap["progress"]["total_tokens_planned"] == 100_000
    # Remaining train tokens = 40,000 @ 200 tok/s => 200.0s; 1 remaining eval at step 10 @ 32.0s => 232.0s.
    assert snap["progress"]["train_eta_s"] == 200.0
    assert snap["progress"]["eta_s"] == 232.0

    # Verify in-flight final step (`step == 10` before step 10 finishes) AND resumed `cumulative_tokens == 0`
    # still include pre-resume tokens from `metrics.jsonl` and count step 10's pending eval (`rem_ev == 1`).
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 0, "test/nll": 0.76, "eval_s": 30.0}) + "\n"
        + json.dumps({"step": 5, "train_mean_nll": 0.64, "test/nll": 0.62, "eval_s": 32.0, "tokens": 50_000}) + "\n"
        + json.dumps({"step": 9, "train_mean_nll": 0.60, "tokens": 35_000}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "progress.json").write_text(
        json.dumps(
            {
                "phase": "training",
                "dataset": "bundle.train.tokens.jsonl",
                "epochs": 2,
                "step": 10,
                "total_steps": 10,
                "cumulative_tokens": 0,
                "tokens_per_s": 100.0,
                "recent_rows": [{"step": 10, "mb": 1, "seq_len": 5_000}],
            }
        ),
        encoding="utf-8",
    )
    snap_final = st.snapshot(run_name="active_v1")
    # eff_cum = 50_000 + 35_000 + 5_000 = 90_000 -> rem 10_000 @ 100 tok/s => 100.0s + 32.0s pending step-10 eval.
    assert snap_final["progress"]["train_eta_s"] == 100.0
    assert snap_final["progress"]["eta_s"] == 132.0

    # `--max-steps` truncated runs (`total_steps != steps_per_epoch * epochs`) must NOT backfill full multi-epoch tokens.
    (run_dir / "progress.json").write_text(
        json.dumps(
            {
                "phase": "training",
                "dataset": "bundle.train.tokens.jsonl",
                "epochs": 2,
                "steps_per_epoch": 20,
                "step": 2,
                "total_steps": 3,
                "cumulative_tokens": 4_000,
                "tokens_per_s": 100.0,
            }
        ),
        encoding="utf-8",
    )
    assert st.snapshot(run_name="active_v1")["progress"].get("total_tokens_planned") is None

    # Symlinked `<run_name>.launcher.log -> ../outside.log` must be rejected by `_is_confined_file`.
    outside_log = tmp_path / "outside.log"
    outside_log.write_text("SECRET_LOG_LINE\n", encoding="utf-8")
    sib_log = runs_root / "active_v1.launcher.log"
    sib_log.unlink()
    sib_log.symlink_to(outside_log)
    assert st.snapshot(run_name="active_v1")["logs"] == []

    # Companion `.jsonl` edits must invalidate `dataset_overview()` cache automatically.
    ov1 = st.dataset_overview(run_name="active_v1")
    assert ov1["audit"]["splits"]["train"]["groups"] == 0
    (data_dir / "bundle.train.jsonl").write_text(
        json.dumps({"id": "b-0", "group": "grp-live", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n",
        encoding="utf-8",
    )
    ov2 = st.dataset_overview(run_name="active_v1")
    assert ov2["audit"]["splits"]["train"]["groups"] == 1
    assert ov2["rows_index"]["train"][0]["group"] == "grp-live"

    # Validate embedded dashboard JavaScript syntax and `formatSpanHtml` behavior via Node when installed.
    node_bin = shutil.which("node")
    if node_bin is not None:
        m = re.search(r"<script>([\s\S]*)</script>", _DASHBOARD_HTML)
        assert m is not None
        js_src = m.group(1)
        js_file = tmp_path / "dashboard.js"
        js_file.write_text(js_src, encoding="utf-8")
        chk = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr

        # Extract escHtml + formatSpanHtml and test V4.1 pre-</think>, quoted/bare DSML tags, no double-wrap, and XSS safety.
        fn_test = (
            js_src.split("function fmtDur")[0].split("function escHtml")[1]
        )
        harness = (
            "function escHtml" + fn_test + "\n"
            "const a = formatSpanHtml('Plan first.</think>\\n<\\uff5cDSML\\uff5c><\\uff5cDSML\\uff5c invoke name=\"read\"><\\uff5cend_of_sentence\\uff5c>');\n"
            "const b = formatSpanHtml('<think>inner</think> ok <script>alert(1)</script>');\n"
            "const c = formatSpanHtml('<think>unclosed &lt;think&gt; literal');\n"
            "console.log(JSON.stringify({a, b, c}));\n"
        )
        res = subprocess.run([node_bin, "-e", harness], capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        assert '<span class="tok-think-body">Plan first.</span><span class="tok-think-tag">&lt;/think&gt;</span>' in out["a"]
        assert '<span class="tok-dsml">&lt;\uff5cDSML\uff5c&gt;</span>' in out["a"]
        assert 'tok-special">&lt;\uff5cDSML\uff5c&gt;' not in out["a"]
        assert '<span class="tok-dsml">&lt;\uff5cDSML\uff5c invoke name=&quot;read&quot;&gt;</span>' in out["a"]
        assert '<span class="tok-special">&lt;\uff5cend_of_sentence\uff5c&gt;</span>' in out["a"]
        assert '<span class="tok-think-tag"><span class="tok-think-tag">' not in out["b"]
        assert "<script>" not in out["b"]
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out["b"]
        assert '<span class="tok-think-body">unclosed &amp;lt;think&amp;gt; literal</span>' in out["c"]

