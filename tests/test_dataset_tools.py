"""Behavioral and adversarial tests for dataset preparation, hygiene auditing, and loss-mask decoding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dsv41_train.cli import main as cli_main
from dsv41_train.dataset import run_smoke_test, tokenize_chat_jsonl
from dsv41_train.dataset_tools import (
    TokenizerJsonDecoder,
    _UNICODE_TO_BYTE,
    check_dataset,
    chunk_conversation_at_tool_boundaries,
    inspect_dataset_row,
    prepare_dataset,
    render_row_mask_preview,
)


def _sample_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "exec_cmd",
                "description": "Execute command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_log",
                "description": "Read service log",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
    ]


def _make_parallel_tool_session(group: str, rounds: int = 5, payload_len: int = 360) -> dict:
    msgs: list[dict] = [
        {"role": "system", "content": "You are a systems diagnostic agent."},
        {"role": "user", "content": f"Diagnose issue in {group}: check listeners and logs."},
    ]
    filler = "x" * payload_len
    for r in range(rounds):
        c1 = f"{group}_call_{r}_a"
        c2 = f"{group}_call_{r}_b"
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": f"Step {r}: run parallel checks ({filler[:90]}).",
                "content": "",
                "tool_calls": [
                    {"id": c1, "type": "function", "function": {"name": "exec_cmd", "arguments": '{"cmd":"ss -lntp"}'}},
                    {"id": c2, "type": "function", "function": {"name": "read_log", "arguments": '{"path":"/var/log/app.log"}'}},
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": c1, "content": f"listen output {r}: {filler}"})
        msgs.append({"role": "tool", "tool_call_id": c2, "content": f"log output {r}: {filler}"})
    msgs.append(
        {
            "role": "assistant",
            "reasoning_content": "Root cause confirmed.",
            "content": f"Resolved diagnosis for {group}.",
        }
    )
    return {"id": f"sess-{group}", "group": group, "category": "agent", "tools": _sample_tools(), "messages": msgs}


def test_closed_tool_boundary_chunking_never_splits_parallel_tool_calls(tmp_path: Path) -> None:
    session = _make_parallel_tool_session("grp-alpha", rounds=5, payload_len=480)
    windows = chunk_conversation_at_tool_boundaries(session, chunk_tokens=750)
    assert len(windows) >= 3

    for idx, w in enumerate(windows):
        assert w["group"] == "grp-alpha"
        assert w["chunk_index"] == idx
        assert w["chunk_total"] == len(windows)
        assert w["id"] == f"sess-grp-alpha__chunk{idx + 1}of{len(windows)}"
        assert w["messages"][0]["role"] == "system"
        assert w["messages"][1]["role"] == "user"
        if idx > 0:
            assert "Continuation of session" in w["messages"][1]["content"]
            assert "Diagnose issue in grp-alpha" in w["messages"][1]["content"]

    # Every chunked window must pass strict check_dataset with 0 orphan/unanswered tool calls.
    win_path = tmp_path / "windows.jsonl"
    win_path.write_text("\n".join(json.dumps(w) for w in windows) + "\n", encoding="utf-8")
    audit = check_dataset(win_path, max_seq_len=10_000)
    assert audit["status"] == "PASS", audit["errors"]
    assert audit["error_count"] == 0

    # A single atomic unit exceeding chunk_tokens on its own must raise a clear error instead of corrupting JSON.
    with pytest.raises(ValueError, match="single atomic turn/tool unit exceeds chunk_tokens"):
        chunk_conversation_at_tool_boundaries(session, chunk_tokens=180)


def test_prepare_dataset_zero_group_leakage_anchors_and_smoke_test_compat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_path = tmp_path / "domain.jsonl"
    anchors_path = tmp_path / "anchors.jsonl"
    out_dir = tmp_path / "prepared"

    domain_rows = [
        _make_parallel_tool_session(f"task-{i}", rounds=(4 if i % 3 == 0 else 1), payload_len=360)
        for i in range(10)
    ]
    # Add two holdout rows that must be completely excluded.
    domain_rows.append(_make_parallel_tool_session("holdout-bench-1", rounds=1, payload_len=120))
    raw_path.write_text("\n".join(json.dumps(r) for r in domain_rows) + "\n", encoding="utf-8")

    anchor_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Explain systems concept {i} concisely."},
                {"role": "assistant", "reasoning_content": "Think briefly.", "content": f"Answer {i}."},
            ]
        }
        for i in range(8)
    ]
    anchors_path.write_text("\n".join(json.dumps(r) for r in anchor_rows) + "\n", encoding="utf-8")

    rc = cli_main(
        [
            "prepare-dataset",
            "--input-jsonl",
            str(raw_path),
            "--anchors-jsonl",
            str(anchors_path),
            "--output-dir",
            str(out_dir),
            "--name",
            "agent-bundle",
            "--chunk-tokens",
            "850",
            "--max-seq-len",
            "4096",
            "--val-ratio",
            "0.20",
            "--holdout-groups",
            "holdout-bench-1",
            "--seed",
            "17",
        ]
    )
    assert rc == 0
    prep_out = json.loads(capsys.readouterr().out)
    assert prep_out["status"] == "OK"
    assert prep_out["groups"]["overlap"] == 0
    assert prep_out["groups"]["excluded_holdout_rows"] == 1
    assert prep_out["chunking"]["chunked_source_rows"] >= 3

    tr_rows = [json.loads(ln) for ln in (out_dir / "agent-bundle.train.jsonl").read_text(encoding="utf-8").splitlines()]
    va_rows = [json.loads(ln) for ln in (out_dir / "agent-bundle.val.jsonl").read_text(encoding="utf-8").splitlines()]
    tr_groups = {r["group"] for r in tr_rows}
    va_groups = {r["group"] for r in va_rows}

    assert tr_groups and va_groups
    assert tr_groups.isdisjoint(va_groups)
    assert "holdout-bench-1" not in tr_groups and "holdout-bench-1" not in va_groups
    # Both agent and anchor strata must be represented in both train and val.
    assert any(r.get("category") == "anchor" for r in tr_rows)
    assert any(r.get("category") == "anchor" for r in va_rows)
    assert any(r.get("category") == "agent" for r in tr_rows)
    assert any(r.get("category") == "agent" for r in va_rows)

    # Emitted report + splits must pass `run_smoke_test` provenance and SHA-256 verification directly!
    smoke = run_smoke_test(out_dir, "agent-bundle", batch_size=4, epochs=2)
    assert smoke["splits"]["train"]["rows"] == len(tr_rows)
    assert smoke["splits"]["val"]["rows"] == len(va_rows)


def test_check_dataset_catches_tool_hygiene_leakage_and_loop_defects(tmp_path: Path) -> None:
    # 1. Valid conversation ending on an assistant tool_call (plus RFC 5737 192.0.2.10 doc IP) MUST PASS!
    valid_ending_tc = {
        "group": "g-clean",
        "tools": _sample_tools(),
        "messages": [
            {"role": "user", "content": "Probe 192.0.2.10 and localhost 127.0.0.1."},
            {
                "role": "assistant",
                "reasoning_content": "Run ss check.",
                "content": "",
                "tool_calls": [
                    {"id": "c_end", "type": "function", "function": {"name": "exec_cmd", "arguments": '{"cmd":"ss"}'}}
                ],
            },
        ],
    }
    clean_p = tmp_path / "clean.jsonl"
    clean_p.write_text(json.dumps(valid_ending_tc) + "\n", encoding="utf-8")
    res_clean = check_dataset(clean_p)
    assert res_clean["status"] == "PASS", res_clean["errors"]

    # Repeated 12-gram inside a `tool` output (e.g. log table) must NOT trigger assistant repetition error.
    rep_phrase = " ".join(f"col{i}" for i in range(12))
    tool_repeat_row = {
        "group": "g-tool-rep",
        "tools": _sample_tools(),
        "messages": [
            {"role": "user", "content": "Read table"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_log", "arguments": '{"path":"a"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": " ".join([rep_phrase] * 12)},
            {"role": "assistant", "content": "Table parsed cleanly."},
        ],
    }
    clean_p.write_text(json.dumps(tool_repeat_row) + "\n", encoding="utf-8")
    assert check_dataset(clean_p)["status"] == "PASS"

    # 2. Defective rows: orphan tool_call_id, unanswered mid-session tool_call, undeclared tool,
    # invalid JSON args, API key secret, RFC1918 private IP, and 12-gram assistant loop.
    rfc1918_ip = ".".join(["10", "42", "88", "7"])
    fake_secret = "sk-proj-" + ("A9b8C7d6" * 4)
    bad_rows = [
        # Orphan tool result
        {
            "group": "g-shared",
            "tools": _sample_tools(),
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "missing_id", "content": "out"},
                {"role": "assistant", "content": "ok"},
            ],
        },
        # Unanswered tool_call before next assistant turn + undeclared tool + invalid JSON args
        {
            "group": "g-bad-tc",
            "tools": _sample_tools(),
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "unanswered_1", "type": "function", "function": {"name": "undeclared_fn", "arguments": "{bad json"}}
                    ],
                },
                {"role": "assistant", "content": "continuing without tool output"},
            ],
        },
        # Secret + RFC1918 IP + 12-gram assistant repetition loop
        {
            "group": "g-hygiene",
            "messages": [
                {"role": "user", "content": f"connect to {rfc1918_ip} with {fake_secret}"},
                {"role": "assistant", "content": " ".join([rep_phrase] * 10)},
            ],
        },
    ]
    bad_tr = tmp_path / "bad_train.jsonl"
    bad_va = tmp_path / "bad_val.jsonl"
    bad_tr.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    # Put `g-shared` + identical row in val to trigger BOTH group overlap and cross-split duplicate errors!
    bad_va.write_text(json.dumps(bad_rows[0]) + "\n", encoding="utf-8")

    audit_bad = check_dataset(bad_tr, bad_va, holdout_groups={"g-hygiene"})
    assert audit_bad["status"] == "FAIL"
    joined_errs = "\n".join(audit_bad["errors"])
    assert "orphan or duplicate tool_call_id" in joined_errs
    assert "unanswered tool_call_id" in joined_errs
    assert "not declared in 'tools'" in joined_errs
    assert "invalid JSON in arguments" in joined_errs
    assert "potential secret leak" in joined_errs
    assert "RFC1918 private IPv4" in joined_errs
    assert "12-gram repetition loop" in joined_errs
    assert "holdout group 'g-hygiene' leaked" in joined_errs
    assert "train/val group leakage" in joined_errs
    assert "train/val exact duplicate rows" in joined_errs

    # CLI exit code must be 2 on FAIL.
    assert cli_main(["check-dataset", "--train-jsonl", str(bad_tr), "--val-jsonl", str(bad_va)]) == 2

    # Verify `--allow-private-ips` permits isolated lab RFC1918 targets when no other error exists.
    lab_p = tmp_path / "lab.jsonl"
    lab_p.write_text(
        json.dumps(
            {
                "group": "lab-1",
                "messages": [
                    {"role": "user", "content": f"Check container {rfc1918_ip}"},
                    {"role": "assistant", "content": "Container healthy."},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert check_dataset(lab_p, allow_private_ips=False)["status"] == "FAIL"
    assert check_dataset(lab_p, allow_private_ips=True)["status"] == "PASS"


def test_tokenizer_json_bytelevel_utf8_cross_token_and_mask_spans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    byte_to_uni = {b: ch for ch, b in _UNICODE_TO_BYTE.items()}

    def _to_bpe_str(raw: bytes) -> str:
        return "".join(byte_to_uni[b] for b in raw)

    # Split 3-byte UTF-8 snowman `\xe2\x98\x83` across two BPE tokens (id 3 and id 4)!
    snowman = "\u2603".encode("utf-8")
    assert len(snowman) == 3
    tok_json = {
        "version": "1.0",
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {
                _to_bpe_str(b"Prompt: "): 1,
                _to_bpe_str(b"solve "): 2,
                _to_bpe_str(snowman[:2]): 3,
                _to_bpe_str(snowman[2:]): 4,
                _to_bpe_str(b" done"): 5,
            },
        },
        "added_tokens": [
            {"id": 0, "content": "<BOS>", "special": True},
            {"id": 10, "content": "<think>", "special": False},
            {"id": 11, "content": "</think>", "special": False},
        ],
    }
    model_dir = tmp_path / "tok_model"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (model_dir / "config.json").write_text(json.dumps({"vocab_size": 32}), encoding="utf-8")

    dec = TokenizerJsonDecoder.from_path(model_dir)
    assert dec.vocab_size == 32
    assert dec.decode_ids([0, 1, 10, 2, 3, 4, 11, 5]) == "<BOS>Prompt: <think>solve \u2603</think> done"

    # Verify tokenize_chat_jsonl preserves `group` and `id` into `.tokens.jsonl`.
    chat_in = tmp_path / "in.jsonl"
    tok_out = tmp_path / "out.tokens.jsonl"
    chat_in.write_text(
        json.dumps(
            {
                "id": "ex-7",
                "group": "grp-snow",
                "messages": [{"role": "user", "content": "Prompt"}, {"role": "assistant", "content": "done"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Intentionally pass weight 1.0 at index 0 (BOS) to verify position 0 is causally masked (`eff_w[0] == 0.0`)!
    tokenize_chat_jsonl(
        chat_in,
        tok_out,
        encode_row_fn=lambda _r: ([0, 1, 10, 2, 3, 4, 11, 5], [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    saved_tok_row = json.loads(tok_out.read_text(encoding="utf-8").strip())
    assert saved_tok_row["group"] == "grp-snow"
    assert saved_tok_row["id"] == "ex-7"

    info = inspect_dataset_row(tok_out, 0, model_dir=model_dir)
    assert info["decoded_with_tokenizer"] is True
    assert info["group"] == "grp-snow"
    assert info["id"] == "ex-7"
    assert len(info["spans"]) == 2
    assert info["spans"][0]["trainable"] is False
    assert info["spans"][0]["token_count"] == 2
    assert info["spans"][0]["text"] == "<BOS>Prompt: "
    assert info["spans"][1]["trainable"] is True
    assert info["spans"][1]["token_count"] == 6
    assert info["spans"][1]["text"] == "<think>solve \u2603</think> done"

    rendered = render_row_mask_preview(info, color=False)
    assert "[MASK w=0 (2 tok)]" in rendered
    assert "[TRAIN w=1 (6 tok)]" in rendered
    assert "\u2603" in rendered

    rc = cli_main(
        [
            "check-dataset",
            "--train-jsonl",
            str(tok_out),
            "--model-dir",
            str(model_dir),
            "--inspect-row",
            "0",
            "--no-color",
        ]
    )
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert '"status": "PASS"' in cli_out
    assert "<think>solve \u2603</think> done" in cli_out


def test_round1_review_regressions_multiline_escapes_multiuser_last_assistant_and_val_budget(
    tmp_path: Path,
) -> None:
    # 1. Line-initial `\n10.x.x.x` and `\nsk-proj-...` inside JSON strings MUST be caught,
    # while ordinary kebab-case slugs like `sk-learn-classification-pipeline` MUST NOT false-positive!
    rfc1918_ip = ".".join(["10", "42", "88", "7"])
    secret_key = "sk-proj-" + ("Z9y8X7w6" * 4)
    newline_leak_p = tmp_path / "newline_leak.jsonl"
    newline_leak_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": f"127.0.0.1 localhost\n{rfc1918_ip} db\t{secret_key}"},
                    {"role": "assistant", "content": "Using sk-learn-classification-pipeline."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_nl = check_dataset(newline_leak_p)
    assert res_nl["status"] == "FAIL"
    assert any("RFC1918 private IPv4" in e for e in res_nl["errors"])
    assert any("openai_or_anthropic_key" in e for e in res_nl["errors"])

    slug_ok_p = tmp_path / "slug_ok.jsonl"
    slug_ok_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Run sk-learn-classification-pipeline-v2"}]},
                    {"role": "assistant", "content": "Done."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert check_dataset(slug_ok_p)["status"] == "PASS"

    # 2. Multi-user chunking must NOT strand a trailing `user_2` at the end of Window 0 without its answer,
    # AND `train_on="last-assistant"` must only supervise turns after the final user turn!
    multi_user_row = {
        "id": "mu-1",
        "group": "g-mu",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "First task " + ("a" * 500)},
            {"role": "assistant", "content": "First reply " + ("b" * 500)},
            {"role": "user", "content": "Follow-up question: check specific port 9090"},
            {"role": "assistant", "content": "Final answer " + ("c" * 900)},
        ],
    }
    wins_all = chunk_conversation_at_tool_boundaries(multi_user_row, chunk_tokens=500, train_on="all-assistant")
    assert len(wins_all) == 2
    assert wins_all[0]["messages"][-1]["role"] == "assistant"
    assert any("Follow-up question: check specific port 9090" in m.get("content", "") for m in wins_all[1]["messages"])

    wins_last = chunk_conversation_at_tool_boundaries(multi_user_row, chunk_tokens=500, train_on="last-assistant")
    assert len(wins_last) == 1
    assert "Final answer" in wins_last[0]["messages"][-1]["content"]

    # 3. `prepare_dataset` with `--overlong skip` must NOT swallow schema ValueErrors, must respect greedy
    # val budget when one group is huge, must deduplicate cross-file ungrouped rows, and must pass smoke-test in chat mode.
    in_a = tmp_path / "a.jsonl"
    in_b = tmp_path / "b.jsonl"
    dup_msg = [{"role": "user", "content": "shared ungrouped question"}, {"role": "assistant", "content": "shared answer"}]
    big_group_rows = [
        {"group": "huge-grp", "messages": [{"role": "user", "content": f"q{i} " + ("x" * 600)}, {"role": "assistant", "content": "y" * 600}]}
        for i in range(8)
    ]
    small_group_rows = [
        {"group": f"small-{i}", "messages": [{"role": "user", "content": f"sq{i}"}, {"role": "assistant", "content": f"sa{i}"}]}
        for i in range(9)
    ]
    in_a.write_text(
        "\n".join(json.dumps(r) for r in ([*big_group_rows, *small_group_rows, {"messages": dup_msg}])) + "\n",
        encoding="utf-8",
    )
    in_b.write_text(json.dumps({"id": "diff-meta-same-content", "messages": dup_msg}) + "\n", encoding="utf-8")

    out_chat = tmp_path / "out_chat"
    prep = prepare_dataset(
        [in_a],
        anchors_jsonl=in_b,
        output_dir=out_chat,
        name="chat-ds",
        val_ratio=0.10,
        thinking_mode="chat",
        seed=0,
    )
    # Huge group (~85% of tokens) must stay in `train`, never dumped into `val` at val_ratio=0.10!
    assert prep["tokens_by_split"]["val"] < prep["tokens_by_split"]["train"]
    assert run_smoke_test(out_chat, "chat-ds")["splits"]["train"]["rows"] == prep["rows"]["train"]

    bad_schema_p = tmp_path / "bad_schema.jsonl"
    bad_schema_p.write_text(json.dumps({"messages": [{"role": "user", "content": "no assistant"}]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no assistant messages"):
        prepare_dataset([bad_schema_p], output_dir=tmp_path / "bad_out", name="bad", overlong="skip")

    # 4. ByteLevel BPE must decode literal `<0x00>` string in vocab as `"<0x00>"`, NOT a NUL byte!
    b2u = {b: ch for ch, b in _UNICODE_TO_BYTE.items()}
    bl_tok = tmp_path / "bl_tok.json"
    bl_tok.write_text(
        json.dumps(
            {
                "decoder": {"type": "ByteLevel"},
                "model": {"type": "BPE", "vocab": {"".join(b2u[b] for b in b"<0x00>"): 1}},
                "added_tokens": [],
            }
        ),
        encoding="utf-8",
    )
    assert TokenizerJsonDecoder.from_path(bl_tok).decode_ids([1]) == "<0x00>"

    # 5. Round 2 regressions:
    # (a) Single-turn `[user(300 tok), assistant(300 tok)] > 500` MUST raise OverlongWindowError (never strip prompt!).
    from dsv41_train.dataset_tools import OverlongWindowError

    with pytest.raises(OverlongWindowError):
        chunk_conversation_at_tool_boundaries(
            {
                "messages": [
                    {"role": "user", "content": "u " * 450},
                    {"role": "assistant", "content": "a " * 450},
                ]
            },
            chunk_tokens=500,
        )
    # (b) Oversized single `user` prompt `[system, user(800 tok), assistant(200 tok)] > 500` MUST raise OverlongWindowError!
    with pytest.raises(OverlongWindowError):
        chunk_conversation_at_tool_boundaries(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u " * 1200},
                    {"role": "assistant", "content": "short"},
                ]
            },
            chunk_tokens=500,
        )
    # (c) Trimming an earlier `user_1` before `asst_1(trainable=False)` on `win_idx == 0` MUST inject a continuation `user` header!
    trimmed_w0 = chunk_conversation_at_tool_boundaries(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1 " * 350},
                {"role": "assistant", "content": "a1 history", "trainable": False},
                {"role": "user", "content": "u2 final question"},
                {"role": "assistant", "content": "a2 " * 250},
            ]
        },
        chunk_tokens=500,
    )
    assert len(trimmed_w0) == 1
    assert trimmed_w0[0]["messages"][0]["role"] == "system"
    assert trimmed_w0[0]["messages"][1]["role"] == "user"

    # (d) `run_smoke_test(..., render_fn=...)` on an offline-estimated bundle succeeds when rendered rows fit `max_len`.
    smoke_rendered = run_smoke_test(
        out_chat,
        "chat-ds",
        render_fn=lambda _m, _t: ([1, 2, 3, 4], [0.0, 0.0, 0.5, 1.5]),
    )
    assert smoke_rendered["rendered"] is True
    assert smoke_rendered["splits"]["train"]["loss_tokens"] == 2 * prep["rows"]["train"]


def test_companion_chat_enrichment_for_pre_v030_tokens_jsonl(tmp_path: Path) -> None:
    tr_tok = tmp_path / "legacy.train.tokens.jsonl"
    va_tok = tmp_path / "legacy.val.tokens.jsonl"
    tr_chat = tmp_path / "legacy.train.jsonl"
    va_chat = tmp_path / "legacy.val.jsonl"

    tr_tok.write_text(
        json.dumps({"ids": [1, 2, 3], "loss_weights": [0.0, 1.0, 1.0]}) + "\n"
        + json.dumps({"ids": [1, 4, 5, 6], "loss_weights": [0.0, 0.0, 1.0, 1.0]}) + "\n",
        encoding="utf-8",
    )
    va_tok.write_text(
        json.dumps({"ids": [1, 7, 8], "loss_weights": [0.0, 1.0, 1.0]}) + "\n",
        encoding="utf-8",
    )
    tr_chat.write_text(
        json.dumps({"id": "tr-0", "group": "grp-alpha", "messages": [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}]}) + "\n"
        + json.dumps({"id": "tr-1", "group": "grp-beta", "messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}) + "\n",
        encoding="utf-8",
    )
    va_chat.write_text(
        json.dumps({"id": "va-0", "group": "grp-gamma", "messages": [{"role": "user", "content": "vq"}, {"role": "assistant", "content": "va"}]}) + "\n",
        encoding="utf-8",
    )

    audit = check_dataset(tr_tok, va_tok, include_rows_index=True)
    assert audit["status"] == "PASS"
    assert audit["splits"]["train"]["groups"] == 2
    assert set(audit["splits"]["train"]["by_group"]) == {"grp-alpha", "grp-beta"}
    assert audit["splits"]["val"]["groups"] == 1
    assert audit["rows_index"]["train"][1]["group"] == "grp-beta"
    assert audit["rows_index"]["train"][1]["id"] == "tr-1"

    row1 = inspect_dataset_row(tr_tok, 1)
    assert row1["group"] == "grp-beta"
    assert row1["id"] == "tr-1"

    # Cross-split group leakage on companion `.jsonl` must be caught even on legacy `.tokens.jsonl`.
    va_chat.write_text(
        json.dumps({"id": "va-leak", "group": "grp-beta", "messages": [{"role": "user", "content": "vq"}, {"role": "assistant", "content": "va"}]}) + "\n",
        encoding="utf-8",
    )
    leaked = check_dataset(tr_tok, va_tok)
    assert leaked["status"] == "FAIL"
    assert leaked["group_overlap"] == ["grp-beta"]

    # Mismatched row count in companion file must skip enrichment safely without crashing.
    va_chat.write_text(
        json.dumps({"group": "g1", "messages": []}) + "\n"
        + json.dumps({"group": "g2", "messages": []}) + "\n",
        encoding="utf-8",
    )
    mismatched = check_dataset(tr_tok, va_tok)
    assert mismatched["status"] == "PASS"
    assert mismatched["splits"]["val"]["groups"] == 0

    # Non-UTF-8 companion `.jsonl` and symlink escaping directory confinement must be ignored safely.
    va_chat.write_bytes(b"\xff\xfe\x00\x01invalid-utf8\n")
    corrupt_comp = check_dataset(tr_tok, va_tok)
    assert corrupt_comp["status"] == "PASS"
    assert corrupt_comp["splits"]["val"]["groups"] == 0

    outside_dir = tmp_path / "outside_sec"
    outside_dir.mkdir()
    outside_chat = outside_dir / "legacy.val.jsonl"
    outside_chat.write_text(
        json.dumps({"id": "esc", "group": "grp-beta", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n",
        encoding="utf-8",
    )
    va_chat.unlink()
    va_chat.symlink_to(outside_chat)
    escaped_comp = check_dataset(tr_tok, va_tok)
    assert escaped_comp["status"] == "PASS"
    assert escaped_comp["splits"]["val"]["groups"] == 0
    assert inspect_dataset_row(va_tok, 0)["group"] is None


