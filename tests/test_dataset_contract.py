"""Tests for tinker-ai-skill dataset report verification, lazy JSONL reading, and smoke-test."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from dsv41_train.cli import main as cli_main
from dsv41_train.dataset import (
    LazyJsonlSplit,
    load_report,
    make_tinker_render_fn,
    run_smoke_test,
    sha256_file,
    verify_dataset_integrity,
)


def _make_dataset(
    tmp_path: Path,
    name: str = "cyber-test",
    *,
    model: str = "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144",
    renderer: str = "deepseekv4_1",
    preserve_thinking: bool = True,
    has_extension_property: bool = True,
    tokens_by_split: dict[str, int] | None = None,
    loss_tokens: dict[str, int] | None = None,
) -> tuple[Path, dict]:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir(parents=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "mcp__research__search",
                "description": "Search docs",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]
    train_rows = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"task {i} payload \x00 unicode \u2603"},
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "plan"}, {"type": "text", "text": "calling"}],
                    "tool_calls": [
                        {"id": f"call_{i}", "function": {"name": "mcp__research__search", "arguments": '{"q":"cve"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": f"call_{i}", "content": "ok"},
                {"role": "assistant", "content": None},
            ],
            "tools": tools,
            "group": f"g{i}",
        }
        for i in range(6)
    ]
    val_rows = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "val task"},
                {"role": "assistant", "content": "val answer"},
            ],
            "tools": tools,
            "group": "gv",
        }
    ]
    train_p = ds_dir / f"{name}.train.jsonl"
    val_p = ds_dir / f"{name}.val.jsonl"
    train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    rendering = {
        "model": model,
        "renderer": renderer,
        "renderer_class": "DeepSeekV4_1Renderer",
        "tokenizer": "TokenizersBackend",
        "preserve_thinking": preserve_thinking,
        "accepts_effort": False,
        "has_extension_property": has_extension_property,
        "tinker_cookbook": "0.7.1",
    }
    report: dict = {
        "model": model,
        "renderer": renderer,
        "max_len": 262144,
        "seed": "cyber-test",
        "rendering": rendering,
        "files_sha256": {
            "train": sha256_file(train_p),
            "val": sha256_file(val_p),
        },
        "rows": {"train": len(train_rows), "val": len(val_rows)},
    }
    if tokens_by_split is not None:
        report["tokens_by_split"] = tokens_by_split
    if loss_tokens is not None:
        report["loss_tokens"] = loss_tokens
    (ds_dir / f"{name}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return tmp_path, rendering


def test_smoke_test_and_cli_enforce_count_parity_and_memory_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir, rendering = _make_dataset(
        tmp_path,
        tokens_by_split={"train": 30, "val": 5},
        loss_tokens={"train": 18, "val": 3},
    )

    def fake_render(messages, tools):
        return [1, 2, 3, 4, 5], [0.0, 0.0, 1.0, 1.0, 1.0]

    summary = run_smoke_test(
        data_dir, "cyber-test", batch_size=4, epochs=2,
        render_fn=fake_render, expected_rendering=rendering,
    )
    assert summary["steps_per_epoch"] == 2
    assert summary["total_steps"] == 4
    assert summary["splits"]["train"]["tokens"] == 30
    assert summary["splits"]["train"]["loss_tokens"] == 18
    assert summary["splits"]["train"]["length_percentiles"] == {"min": 5, "p50": 5, "p95": 5, "max": 5}

    # Wrong token count vs report must fail fast.
    with pytest.raises(ValueError, match="token count mismatch"):
        run_smoke_test(
            data_dir, "cyber-test",
            render_fn=lambda m, t: ([1, 2, 3, 4], [0.0, 1.0, 1.0, 1.0]),
        )
    # Zero supervised tokens must fail fast.
    with pytest.raises(ValueError, match="zero supervised"):
        run_smoke_test(
            data_dir, "cyber-test",
            render_fn=lambda m, t: ([1, 2, 3], [0.0, 0.0, 0.0]),
        )

    assert cli_main(["smoke-test", "--data-dir", str(data_dir), "--name", "cyber-test"]) == 0
    out = capsys.readouterr().out
    assert '"memory_plan"' in out
    assert "SMOKE TEST OK" in out


def test_provenance_enforced_even_without_render_flag(tmp_path: Path) -> None:
    d_bad_model, _ = _make_dataset(tmp_path / "m", model="Qwen/Qwen3-30B-A3B")
    with pytest.raises(ValueError, match="target prefix"):
        run_smoke_test(d_bad_model, "cyber-test")

    d_bad_think, _ = _make_dataset(tmp_path / "t", preserve_thinking=False)
    with pytest.raises(ValueError, match="preserve_thinking"):
        run_smoke_test(d_bad_think, "cyber-test")

    d_bad_ext, _ = _make_dataset(tmp_path / "e", has_extension_property=False)
    with pytest.raises(ValueError, match="has_extension_property"):
        run_smoke_test(d_bad_ext, "cyber-test")


def test_tampered_split_refused(tmp_path: Path) -> None:
    data_dir, _ = _make_dataset(tmp_path)
    report = load_report(data_dir, "cyber-test")
    val_p = data_dir / "datasets" / "cyber-test.val.jsonl"
    val_p.write_text(val_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val split changed"):
        verify_dataset_integrity(report, "cyber-test")


def test_make_tinker_render_fn_handles_tools_and_none_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test make_tinker_render_fn with a minimal stubbed tinker_cookbook."""
    seen_convs: list = []

    class _ToolSpec:
        def __init__(self, name, description, parameters):
            self.name, self.description, self.parameters = name, description, parameters

    class _ToolCall:
        class FunctionBody:
            def __init__(self, name, arguments):
                self.name, self.arguments = name, arguments

        def __init__(self, id, function):
            self.id, self.function = id, function

    class _ModelInput:
        def __init__(self, ids):
            self._ids = ids

        def to_ints(self):
            return self._ids

    class _Weights:
        def __init__(self, vals):
            self._vals = vals

        def tolist(self):
            return self._vals

    class _Renderer:
        strip_thinking_from_history = True
        has_extension_property = True

        def __init__(self, tokenizer, strip_thinking_from_history=True):
            self.tokenizer = tokenizer
            self.strip_thinking_from_history = strip_thinking_from_history

        def create_conversation_prefix_with_tools(self, specs, system_prompt=""):
            assert isinstance(system_prompt, str)
            return [{"role": "system", "content": system_prompt, "tools": [s.name for s in specs]}]

        def build_supervised_example(self, conv, train_on):
            for msg in conv:
                assert "content" in msg and msg["content"] is not None
            seen_convs.append(conv)
            return _ModelInput([10, 11, 12]), _Weights([0.0, 1.0, 1.0])

    pkg = types.ModuleType("tinker_cookbook")
    mod_info = types.ModuleType("tinker_cookbook.model_info")
    mod_info.get_recommended_renderer_name = lambda m: "deepseekv4_1"
    mod_tok = types.ModuleType("tinker_cookbook.tokenizer_utils")
    mod_tok.get_tokenizer = lambda m: object()
    mod_ren = types.ModuleType("tinker_cookbook.renderers")
    mod_ren.TrainOnWhat = types.SimpleNamespace(ALL_ASSISTANT_MESSAGES="all")
    mod_ren.get_renderer = lambda name, tok: _Renderer(tok)
    mod_base = types.ModuleType("tinker_cookbook.renderers.base")
    mod_base.ToolCall = _ToolCall
    mod_base.ToolSpec = _ToolSpec

    for name, mod in [
        ("tinker_cookbook", pkg),
        ("tinker_cookbook.model_info", mod_info),
        ("tinker_cookbook.tokenizer_utils", mod_tok),
        ("tinker_cookbook.renderers", mod_ren),
        ("tinker_cookbook.renderers.base", mod_base),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr("importlib.metadata.version", lambda pkg_name: "0.7.1")

    render_fn, prov = make_tinker_render_fn("deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144")
    assert prov["note"] == "rebuilt with strip_thinking_from_history=False"
    assert prov["has_extension_property"] is True

    ids, weights = render_fn(
        [
            {"role": "system", "content": None},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "fn", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "res"},
        ],
        [{"type": "function", "function": {"name": "fn"}}],
    )
    assert ids == [10, 11, 12]
    assert weights == [0.0, 1.0, 1.0]
    assert len(seen_convs) == 1
    assert seen_convs[0][2]["content"] == ""


def test_lazy_jsonl_shuffle_is_nontrivial_and_deterministic(tmp_path: Path) -> None:
    data_dir, _ = _make_dataset(tmp_path)
    ds = LazyJsonlSplit(data_dir / "datasets" / "cyber-test.train.jsonl", shuffle=True)
    orig = [r["group"] for r in ds.iter_rows()]

    ds.set_epoch(seed=42)
    order1 = [ds.get_row(i)["group"] for i in range(len(ds))]
    iter1 = [r["group"] for r in ds.iter_rows()]
    assert order1 == iter1

    ds.set_epoch(seed=42)
    order2 = [ds.get_row(i)["group"] for i in range(len(ds))]
    assert order1 == order2

    ds.set_epoch(seed=99)
    order3 = [ds.get_row(i)["group"] for i in range(len(ds))]
    assert order1 != order3
    assert order1 != orig or order3 != orig
    assert sorted(order1) == sorted(orig)


def test_real_cyber_v3_report_schema_loads() -> None:
    env_dir = os.environ.get("DSV41_REAL_REPORT_DIR")
    if not env_dir:
        pytest.skip("DSV41_REAL_REPORT_DIR not set")
    real_dir = Path(env_dir)
    if not (real_dir / "cyber-v3-ds.report.json").is_file():
        pytest.skip("dataset report artifacts not present")
    report = load_report(real_dir, "cyber-v3-ds")
    assert report.model.startswith("deepseek-ai/DeepSeek-V4.1-Flash-1017")
    assert report.max_len == 262144
    assert report.renderer == "deepseekv4_1"
    assert report.rendering["preserve_thinking"] is True
    assert report.rendering["has_extension_property"] is True
    assert report.raw["rows"] == {"train": 278, "val": 31}
    assert report.raw["tokens_by_split"] == {"train": 17183313, "val": 1493549}
    assert report.raw["loss_tokens"] == {"train": 5097249, "val": 439948}
