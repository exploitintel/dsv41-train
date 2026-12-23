"""Tests for dataset report verification, lazy JSONL reading, chat tokenization, and smoke-test."""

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
    canonicalize_chat_messages,
    load_report,
    make_deepseek_v41_row_encoder,
    make_tinker_render_fn,
    run_smoke_test,
    sha256_file,
    tokenize_chat_jsonl,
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


def test_canonicalize_chat_messages_extracts_thinking_blocks_and_turn_weights() -> None:
    msgs, weights = canonicalize_chat_messages(
        [
            {"role": "system", "content": None},
            {"role": "user", "content": "analyze"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "step 1"},
                    {"type": "text", "text": "calling tool"},
                ],
                "trainable": False,
            },
            {"role": "tool", "tool_call_id": "c1", "content": None},
            {
                "role": "assistant",
                "reasoning_content": "prefix",
                "content": [
                    {"type": "thinking", "thinking": None, "text": "step 2a"},
                    {"type": "reasoning", "text": "step 2b"},
                    {"type": "output_text", "text": "final answer"},
                ],
                "weight": 0.5,
            },
            {
                "role": "assistant",
                "content": "null schema defaults",
                "trainable": None,
                "weight": None,
                "loss_weight": None,
            },
        ]
    )
    assert weights == [0.0, 0.5, 1.0]
    assert msgs[0]["content"] == ""
    assert msgs[2]["reasoning_content"] == "step 1"
    assert msgs[2]["content"] == "calling tool"
    assert "trainable" not in msgs[2]
    assert msgs[3]["content"] == ""
    assert msgs[4]["reasoning_content"] == "prefix\n\nstep 2a\n\nstep 2b"
    assert msgs[4]["content"] == "final answer"
    assert "weight" not in msgs[4]
    assert msgs[5]["content"] == "null schema defaults"

    with pytest.raises(ValueError, match="'trainable' must be a boolean"):
        canonicalize_chat_messages(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "trainable": 0}]
        )

    with pytest.raises(ValueError, match="no assistant messages"):
        canonicalize_chat_messages([{"role": "user", "content": "hello"}])


def test_tokenize_chat_jsonl_and_cli_overlong_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    in_p = tmp_path / "chat.jsonl"
    out_p = tmp_path / "chat.tokens.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "short"}, {"role": "assistant", "content": "ok"}]},
        {"messages": [{"role": "user", "content": "long"}, {"role": "assistant", "content": "very long"}]},
    ]
    in_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def stub_encoder(row: dict) -> tuple[list[int], list[float]]:
        is_long = row["messages"][0]["content"] == "long"
        n = 12 if is_long else 6
        return list(range(1, n + 1)), [0.0, 0.0] + [1.0] * (n - 2)

    # Default overlong="error" fails fast without leaving partial output files.
    with pytest.raises(ValueError, match="exceeds max_seq_len=8"):
        tokenize_chat_jsonl(in_p, out_p, max_seq_len=8, overlong="error", encode_row_fn=stub_encoder)
    assert not out_p.exists()

    # Refuses identical input and output paths.
    with pytest.raises(ValueError, match="distinct paths"):
        tokenize_chat_jsonl(in_p, in_p, encode_row_fn=stub_encoder)

    # overlong="skip" keeps valid rows and reports skipped count.
    summary_skip = tokenize_chat_jsonl(
        in_p, out_p, max_seq_len=8, overlong="skip", encode_row_fn=stub_encoder
    )
    assert summary_skip["rows_in"] == 2
    assert summary_skip["rows_written"] == 1
    assert summary_skip["rows_skipped_overlong"] == 1
    assert summary_skip["total_tokens"] == 6
    assert summary_skip["loss_tokens"] == 4.0

    # Exercise CLI `tokenize` subcommand with monkeypatched row encoder factory.
    monkeypatch.setattr(
        "dsv41_train.dataset.make_deepseek_v41_row_encoder",
        lambda *a, **kw: stub_encoder,
    )
    rc = cli_main(
        [
            "tokenize",
            "--model-dir",
            str(tmp_path),
            "--input-jsonl",
            str(in_p),
            "--output-jsonl",
            str(out_p),
            "--max-seq-len",
            "8",
            "--overlong",
            "truncate",
        ]
    )
    assert rc == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["rows_written"] == 2
    assert cli_summary["rows_truncated"] == 1
    written = [json.loads(line) for line in out_p.read_text(encoding="utf-8").splitlines()]
    assert [len(r["ids"]) for r in written] == [6, 8]


def test_make_deepseek_v41_row_encoder_modes_and_control_escaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re

    # Without vllm installed, raises clear ImportError mentioning spark-ds41f:1214.
    monkeypatch.setitem(sys.modules, "vllm", None)
    with pytest.raises(ImportError, match="spark-ds41f:1214"):
        make_deepseek_v41_row_encoder("/tmp/fake-model")

    # Stub minimal vllm.tokenizers.deepseek_v41 and deepseek_v41_encoding modules.
    added = {"<BOS>": 900, "<U>": 901, "<A>": 902, "<think>": 903, "</think>": 904, "<EOS>": 905}

    class _FakeTok:
        def get_added_vocab(self):
            return dict(added)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            pat = re.compile("|".join(re.escape(k) for k in sorted(added, key=len, reverse=True)))
            out: list[int] = []
            pos = 0
            for m in pat.finditer(text):
                if m.start() > pos:
                    out.extend(ord(c) for c in text[pos : m.start()])
                out.append(added[m.group(0)])
                pos = m.end()
            if pos < len(text):
                out.extend(ord(c) for c in text[pos:])
            return out

    class _FakeControlSpellings:
        @staticmethod
        def compile(spellings):
            if not spellings:
                return None
            return re.compile("|".join(re.escape(s) for s in sorted(spellings, key=len, reverse=True)))

        def __init__(self, pattern, assistant_pattern=None):
            self.pattern = pattern
            self.assistant_pattern = assistant_pattern or pattern
            self.active = False
            self._map: dict[str, str] = {}

        def _sub_obj(self, obj):
            if isinstance(obj, str) and self.pattern and self.pattern.search(obj):
                self.active = True

                def repl(m):
                    tok = f"\ue000{len(self._map)}\ue001"
                    self._map[tok] = m.group(0)
                    return tok

                return self.pattern.sub(repl, obj)
            if isinstance(obj, list):
                return [self._sub_obj(x) for x in obj]
            if isinstance(obj, dict):
                return {k: (v if k == "role" else self._sub_obj(v)) for k, v in obj.items()}
            return obj

        def protect(self, msgs, tools, rf):
            return [self._sub_obj(msgs), self._sub_obj(tools), self._sub_obj(rf)]

        def restore(self, s: str) -> str:
            for k, v in self._map.items():
                s = s.replace(k, v)
            return s

    vllm_pkg = types.ModuleType("vllm")
    tok_pkg = types.ModuleType("vllm.tokenizers")
    d41_mod = types.ModuleType("vllm.tokenizers.deepseek_v41")
    enc_mod = types.ModuleType("vllm.tokenizers.deepseek_v41_encoding")

    d41_mod.DeepseekV41Tokenizer = types.SimpleNamespace(from_pretrained=lambda _: _FakeTok())
    d41_mod._compile_trie_regex = _FakeControlSpellings.compile
    d41_mod._ControlSpellings = _FakeControlSpellings
    d41_mod._ASSISTANT_SPECIAL_TOKENS = frozenset()
    d41_mod._plain_text_encoder = lambda _tok: (lambda pieces: [[ord(c) for c in p] for p in pieces])
    d41_mod._normalize_messages = lambda msgs: [dict(m) for m in msgs]

    enc_mod.IMAGE_PLACEHOLDER = "<IMG>"
    enc_mod.bos_token = "<BOS>"
    enc_mod.insert_system_prompt_fields = lambda conv, tools, _rf: (
        conv[0].update({"tools": tools}) if (tools and conv and conv[0]["role"] == "system") else None
    )
    enc_mod.merge_tool_messages = lambda conv: [m for m in conv if m["role"] != "tool"]
    enc_mod.sort_tool_results_by_call_order = lambda conv: conv
    enc_mod.find_last_user_index = lambda conv: max(
        (i for i, m in enumerate(conv) if m["role"] == "user"), default=-1
    )

    def _drop_prior(conv, last_user_idx=None):
        lu = enc_mod.find_last_user_index(conv) if last_user_idx is None else last_user_idx
        out = []
        for i, m in enumerate(conv):
            mc = dict(m)
            if mc["role"] == "assistant" and i < lu:
                mc.pop("reasoning_content", None)
            out.append(mc)
        return out

    enc_mod._drop_thinking_messages = _drop_prior
    seen_calls: list[tuple[str, Any, bool]] = []

    def _render_message(
        i, merged, *, thinking_mode, drop_thinking, reasoning_effort, last_user_idx, tool_catalog
    ):
        seen_calls.append((thinking_mode, reasoning_effort, drop_thinking))
        m = merged[i]
        if m["role"] == "user":
            return f"<U>{m['content']}<A><think>"
        if m["role"] == "assistant":
            rc = m.get("reasoning_content") or ""
            think_seg = f"{rc}</think>" if thinking_mode == "thinking" else ""
            return f"{think_seg}{m['content']}<EOS>"
        return m.get("content") or ""

    enc_mod.render_message = _render_message

    for mod_name, mod_obj in [
        ("vllm", vllm_pkg),
        ("vllm.tokenizers", tok_pkg),
        ("vllm.tokenizers.deepseek_v41", d41_mod),
        ("vllm.tokenizers.deepseek_v41_encoding", enc_mod),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    enc_last = make_deepseek_v41_row_encoder(
        "/tmp/fake",
        thinking_mode="thinking",
        drop_thinking=True,
        reasoning_effort="75",
        train_on="last-assistant",
    )
    row = {
        "reasoning_effort": None,  # null row field must fall back to CLI reasoning_effort="75" -> 75
        "messages": [
            {"role": "user", "content": "literal <think> in user"},
            {"role": "assistant", "reasoning_content": "old_r", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "reasoning_content": "new_r", "content": "a2"},
        ],
    }
    ids, lw = enc_last(row)
    assert len(ids) == len(lw)
    # Literal `<think>` inside user content must be encoded as plain ASCII chars, not token 903!
    # Template `<think>` occurs twice (after u1 and after u2), so token 903 appears exactly twice.
    assert ids.count(903) == 2
    assert seen_calls[-1] == ("thinking", 75, True)
    # Only the final assistant segment (`new_r</think>a2<EOS>`) receives weight 1.0 under last-assistant.
    first_eos_pos = ids.index(905)
    assert all(w == 0.0 for w in lw[: first_eos_pos + 1])
    assert lw[-1] == 1.0

    # reasoning_effort="none" switches the row cleanly to chat mode.
    seen_calls.clear()
    ids_chat, _ = enc_last(
        {
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        }
    )
    assert seen_calls[-1][0] == "chat" and seen_calls[-1][1] is None
    assert 904 not in ids_chat
