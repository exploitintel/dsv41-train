"""Dataset readers, native DeepSeek-V4.1 chat JSONL tokenizer, and offline provenance smoke-test."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL_PREFIX = "deepseek-ai/DeepSeek-V4.1-Flash-"
DEFAULT_RENDERER = "deepseekv4_1"

STABLE_PROVENANCE_KEYS = (
    "model",
    "renderer",
    "renderer_class",
    "tokenizer",
    "preserve_thinking",
    "accepts_effort",
    "has_extension_property",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class DatasetReport:
    """Parsed `<name>.report.json` dataset provenance manifest."""

    path: Path
    raw: dict[str, Any]

    @property
    def model(self) -> str:
        return str(self.raw["model"])

    @property
    def renderer(self) -> str:
        return str(self.raw.get("renderer") or self.raw["rendering"]["renderer"])

    @property
    def max_len(self) -> int:
        return int(self.raw["max_len"])

    @property
    def rendering(self) -> dict[str, Any]:
        return dict(self.raw["rendering"])

    @property
    def files_sha256(self) -> dict[str, str]:
        return dict(self.raw["files_sha256"])


def load_report(data_dir: str | Path, name: str) -> DatasetReport:
    data_dir = Path(data_dir)
    candidates = [
        data_dir / "datasets" / f"{name}.report.json",
        data_dir / f"{name}.report.json",
    ]
    for path in candidates:
        if path.is_file():
            return DatasetReport(path=path, raw=json.loads(path.read_text(encoding="utf-8")))
    raise FileNotFoundError(f"report not found for dataset {name!r} under {data_dir}")


def split_path(report: DatasetReport, name: str, split: str) -> Path:
    return report.path.parent / f"{name}.{split}.jsonl"


def verify_dataset_integrity(
    report: DatasetReport,
    name: str,
    *,
    expected_model_prefix: str = DEFAULT_MODEL_PREFIX,
    expected_renderer: str = DEFAULT_RENDERER,
    require_preserve_thinking: bool = True,
    expected_rendering: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Verify target model/renderer provenance, internal consistency, and split SHA-256 hashes."""
    built = report.rendering

    # Top-level fields must agree with nested rendering block.
    if built.get("model") != report.model:
        raise ValueError(
            f"report internal model mismatch: top-level {report.model!r} vs rendering {built.get('model')!r}"
        )
    if built.get("renderer") != report.renderer:
        raise ValueError(
            f"report internal renderer mismatch: top-level {report.renderer!r} vs rendering {built.get('renderer')!r}"
        )

    # Always enforce target model family, renderer, and thinking preservation (even without --render).
    if expected_model_prefix and not report.model.startswith(expected_model_prefix):
        raise ValueError(
            f"dataset model {report.model!r} does not match target prefix {expected_model_prefix!r}"
        )
    if expected_renderer and report.renderer != expected_renderer:
        raise ValueError(
            f"dataset renderer {report.renderer!r} does not match expected {expected_renderer!r}"
        )
    if require_preserve_thinking:
        if built.get("thinking_mode") != "chat" and built.get("preserve_thinking") is not True:
            raise ValueError(
                f"dataset built with preserve_thinking={built.get('preserve_thinking')!r}; True required"
            )
        if built.get("has_extension_property") is not True:
            raise ValueError(
                f"dataset built with has_extension_property={built.get('has_extension_property')!r}; True required"
            )

    if expected_rendering is not None:
        for key in STABLE_PROVENANCE_KEYS:
            if built.get(key) != expected_rendering.get(key):
                raise ValueError(
                    f"rendering mismatch on {key!r}: dataset built with "
                    f"{built.get(key)!r}, got {expected_rendering.get(key)!r}"
                )

    paths: dict[str, Path] = {}
    for split in ("train", "val"):
        path = split_path(report, name, split)
        if not path.is_file():
            raise FileNotFoundError(f"missing {split} split: {path}")
        expected_hash = report.files_sha256.get(split)
        if not expected_hash:
            raise ValueError(f"report {report.path} lacks files_sha256[{split!r}]")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"{split} split changed since build ({path}): "
                f"expected {expected_hash}, got {actual_hash}"
            )
        paths[split] = path
    return paths


class LazyJsonlSplit:
    """Randomly addressable JSONL split backed by byte offsets (zero full-file RAM copy)."""

    def __init__(self, path: str | Path, *, shuffle: bool = False):
        self.path = Path(path)
        self.shuffle = shuffle
        self.offsets: list[int] = []
        with self.path.open("rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(pos)
        self.order = list(range(len(self.offsets)))

    def __len__(self) -> int:
        return len(self.offsets)

    def set_epoch(self, seed: int) -> None:
        self.order = list(range(len(self.offsets)))
        if self.shuffle:
            random.Random(seed).shuffle(self.order)

    def get_row(self, index: int) -> dict[str, Any]:
        row_idx = self.order[index]
        with self.path.open("rb") as f:
            f.seek(self.offsets[row_idx])
            return json.loads(f.readline().decode("utf-8"))

    def iter_rows(self) -> Iterator[dict[str, Any]]:
        with self.path.open("rb") as f:
            for row_idx in self.order:
                f.seek(self.offsets[row_idx])
                yield json.loads(f.readline().decode("utf-8"))


RenderFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[list[int], list[float]]]


def make_tinker_render_fn(model: str, *, preserve_thinking: bool = True) -> tuple[RenderFn, dict[str, Any]]:
    """Use tinker-cookbook's exact renderer when installed (bit-identical to Tinker)."""
    import importlib.metadata
    import inspect

    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.renderers.base import ToolCall, ToolSpec
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    name = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(name, tokenizer)
    note = None
    if preserve_thinking and getattr(renderer, "strip_thinking_from_history", False):
        params = inspect.signature(type(renderer).__init__).parameters
        if "strip_thinking_from_history" in params:
            renderer = type(renderer)(tokenizer, strip_thinking_from_history=False)
            note = "rebuilt with strip_thinking_from_history=False"
    accepts_effort = "effort" in inspect.signature(renderer.build_supervised_example).parameters
    tml = getattr(tokenizer, "tml_tokenizer", None)
    provenance = {
        "model": model,
        "renderer": name,
        "renderer_class": type(renderer).__name__,
        "tokenizer": type(tml).__name__ if tml is not None else type(tokenizer).__name__,
        "preserve_thinking": bool(preserve_thinking),
        "accepts_effort": accepts_effort,
        "has_extension_property": bool(renderer.has_extension_property),
        "note": note,
        "tinker_cookbook": importlib.metadata.version("tinker-cookbook"),
    }

    def render(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[list[int], list[float]]:
        specs = []
        for t in tools or []:
            fn = t["function"] if t.get("type") == "function" else t
            specs.append(
                ToolSpec(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters=fn.get("parameters") or {"type": "object", "properties": {}},
                )
            )
        has_system = bool(messages) and messages[0]["role"] == "system"
        sys_prompt = (messages[0].get("content") or "") if has_system else ""
        prefix = renderer.create_conversation_prefix_with_tools(specs, system_prompt=sys_prompt)
        rest = messages[1:] if has_system else messages
        conv = list(prefix)
        for m in rest:
            item: dict[str, Any] = {
                "role": m["role"],
                "content": "" if m.get("content") is None else m["content"],
            }
            if m["role"] == "tool" and m.get("tool_call_id"):
                item["tool_call_id"] = m["tool_call_id"]
            if m.get("tool_calls"):
                item["tool_calls"] = [
                    ToolCall(
                        id=tc.get("id"),
                        function=ToolCall.FunctionBody(
                            name=tc["function"]["name"],
                            arguments=tc["function"]["arguments"],
                        ),
                    )
                    for tc in m["tool_calls"]
                ]
            conv.append(item)
        model_input, weights = renderer.build_supervised_example(conv, TrainOnWhat.ALL_ASSISTANT_MESSAGES)
        return list(model_input.to_ints()), [float(w) for w in weights.tolist()]

    return render, provenance


def _length_percentiles(lengths: list[int]) -> dict[str, int]:
    if not lengths:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0}
    s = sorted(lengths)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[n // 2],
        "p95": s[min(n - 1, round(0.95 * (n - 1)))],
        "max": s[-1],
    }


def run_smoke_test(
    data_dir: str | Path,
    name: str,
    *,
    batch_size: int = 4,
    epochs: int = 2,
    render_fn: RenderFn | None = None,
    expected_rendering: dict[str, Any] | None = None,
    expected_model_prefix: str = DEFAULT_MODEL_PREFIX,
    expected_renderer: str = DEFAULT_RENDERER,
) -> dict[str, Any]:
    """Offline smoke test: verifies report, provenance, SHA-256s, structure, and count parity."""
    report = load_report(data_dir, name)
    paths = verify_dataset_integrity(
        report,
        name,
        expected_model_prefix=expected_model_prefix,
        expected_renderer=expected_renderer,
        expected_rendering=expected_rendering,
    )
    reported_rows = report.raw.get("rows") or {}
    reported_tokens = report.raw.get("tokens_by_split") or {}
    reported_loss = report.raw.get("loss_tokens") or {}

    split_stats: dict[str, dict[str, Any]] = {}
    for split, path in paths.items():
        ds = LazyJsonlSplit(path, shuffle=False)
        rows = len(ds)
        if split in reported_rows and rows != int(reported_rows[split]):
            raise ValueError(
                f"{split} row count mismatch: file has {rows}, report claims {reported_rows[split]}"
            )
        lengths: list[int] = []
        total_tokens = 0
        loss_tokens = 0.0
        for idx, row in enumerate(ds.iter_rows()):
            if "messages" not in row or not isinstance(row["messages"], list) or not row["messages"]:
                raise ValueError(f"{split} row {idx}: missing or empty 'messages'")
            if render_fn is not None:
                ids, weights = render_fn(row["messages"], row.get("tools") or [])
                if len(ids) != len(weights):
                    raise ValueError(f"{split} row {idx}: ids/weights length mismatch")
                if len(ids) > report.max_len:
                    raise ValueError(f"{split} row {idx}: {len(ids)} tokens > max_len {report.max_len}")
                row_loss = sum(float(w) for w in weights[1:] if w > 0.0)
                if row_loss <= 0.0:
                    raise ValueError(f"{split} row {idx}: zero supervised target tokens")
                lengths.append(len(ids))
                total_tokens += len(ids)
                loss_tokens += row_loss

        info: dict[str, Any] = {
            "rows": rows,
            "batches": (rows + batch_size - 1) // batch_size if rows else 0,
        }
        if render_fn is not None:
            approx_counts = report.rendering.get("token_count_mode") in (
                "utf8_byte_estimate",
                "hf_tokenizer_approx_template",
            )
            if not approx_counts:
                if split in reported_tokens and total_tokens != int(reported_tokens[split]):
                    raise ValueError(
                        f"{split} token count mismatch: rendered {total_tokens}, "
                        f"report claims {reported_tokens[split]}"
                    )
                if split in reported_loss and round(loss_tokens) != int(reported_loss[split]):
                    raise ValueError(
                        f"{split} loss_tokens mismatch: rendered {round(loss_tokens)}, "
                        f"report claims {reported_loss[split]}"
                    )
            info.update(
                {
                    "tokens": total_tokens,
                    "loss_tokens": round(loss_tokens),
                    "length_percentiles": _length_percentiles(lengths),
                }
            )
        split_stats[split] = info

    steps_per_epoch = split_stats["train"]["batches"]
    return {
        "dataset": name,
        "model": report.model,
        "renderer": report.renderer,
        "max_len": report.max_len,
        "batch_size": batch_size,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": steps_per_epoch * epochs,
        "rendered": render_fn is not None,
        "splits": split_stats,
    }


_TRAINING_ONLY_MSG_KEYS = frozenset({"trainable", "weight", "loss_weight"})
_VALID_THINKING_MODES = ("thinking", "chat")
_VALID_TRAIN_ON = ("all-assistant", "last-assistant")
_VALID_OVERLONG_MODES = ("error", "skip", "truncate")


def canonicalize_chat_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Normalize OpenAI / Anthropic / structured-block chat messages for V4.1 encoding.

    Supports both string `content` + `reasoning_content`/`reasoning` and structured assistant
    content blocks (`[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]`),
    plus optional per-assistant-turn supervision controls (`trainable: bool`, `weight: float`).
    Returns `(normalized_messages, assistant_weights)`.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("row must contain a non-empty 'messages' list")

    normalized: list[dict[str, Any]] = []
    assistant_weights: list[float] = []

    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise ValueError(f"message {idx}: expected object, got {type(msg).__name__}")
        role = msg.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError(f"message {idx}: missing or invalid 'role'")

        clean = {k: copy.deepcopy(v) for k, v in msg.items() if k not in _TRAINING_ONLY_MSG_KEYS}
        if role == "assistant":
            raw_trainable = msg.get("trainable")
            if raw_trainable is not None and not isinstance(raw_trainable, bool):
                raise ValueError(
                    f"message {idx}: 'trainable' must be a boolean when provided, got {raw_trainable!r}"
                )
            if raw_trainable is False:
                w = 0.0
            elif msg.get("weight") is not None:
                w = float(msg["weight"])
            elif msg.get("loss_weight") is not None:
                w = float(msg["loss_weight"])
            else:
                w = 1.0
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"message {idx}: assistant weight must be finite and >= 0, got {w}")

            raw_content = clean.get("content")
            if isinstance(raw_content, list):
                think_parts: list[str] = []
                text_parts: list[str] = []
                for b_idx, block in enumerate(raw_content):
                    if not isinstance(block, Mapping):
                        raise ValueError(
                            f"message {idx} block {b_idx}: expected object, got {type(block).__name__}"
                        )
                    b_type = block.get("type")
                    if b_type in ("thinking", "reasoning"):
                        val = (
                            block.get("thinking")
                            if block.get("thinking") is not None
                            else block.get("text")
                        )
                        if val:
                            think_parts.append(str(val))
                    elif b_type in ("text", "output_text"):
                        val = block.get("text")
                        if val:
                            text_parts.append(str(val))
                    else:
                        raise ValueError(
                            f"message {idx} block {b_idx}: unsupported assistant block type {b_type!r}"
                        )
                think_joined = "\n\n".join(think_parts)
                clean["content"] = "\n\n".join(text_parts)
                if think_joined:
                    existing_rc = clean.get("reasoning_content")
                    existing_r = clean.get("reasoning")
                    if existing_rc:
                        clean["reasoning_content"] = f"{existing_rc}\n\n{think_joined}"
                    elif existing_r:
                        clean["reasoning"] = f"{existing_r}\n\n{think_joined}"
                    else:
                        clean["reasoning_content"] = think_joined
            elif raw_content is None:
                clean["content"] = ""
            elif not isinstance(raw_content, str):
                raise ValueError(
                    f"message {idx}: assistant 'content' must be a string, list of blocks, or null, "
                    f"got {type(raw_content).__name__}"
                )
            for rk in ("reasoning_content", "reasoning"):
                rv = clean.get(rk)
                if rv is not None and not isinstance(rv, str):
                    raise ValueError(
                        f"message {idx}: assistant {rk!r} must be a string or null, got {type(rv).__name__}"
                    )
            assistant_weights.append(w)
        else:
            raw_other = clean.get("content")
            if raw_other is None:
                clean["content"] = ""
            elif isinstance(raw_other, list):
                text_parts = []
                for b_idx, block in enumerate(raw_other):
                    if not isinstance(block, Mapping):
                        raise ValueError(
                            f"message {idx} block {b_idx}: expected object, got {type(block).__name__}"
                        )
                    b_type = block.get("type")
                    if b_type in ("text", "input_text", "output_text"):
                        val = block.get("text")
                        if val is not None:
                            if not isinstance(val, str):
                                raise ValueError(
                                    f"message {idx} block {b_idx}: 'text' must be a string"
                                )
                            if val:
                                text_parts.append(val)
                    else:
                        raise ValueError(
                            f"message {idx} ({role}) block {b_idx}: unsupported block type {b_type!r}"
                        )
                clean["content"] = "\n\n".join(text_parts)
            elif not isinstance(raw_other, str):
                raise ValueError(
                    f"message {idx} ({role}): 'content' must be a string, list of text blocks, or null, "
                    f"got {type(raw_other).__name__}"
                )

        normalized.append(clean)

    if not assistant_weights:
        raise ValueError("conversation contains no assistant messages to supervise")
    return normalized, assistant_weights


RowEncodeFn = Callable[[dict[str, Any]], tuple[list[int], list[float]]]


def make_deepseek_v41_row_encoder(
    model_dir: str | Path,
    *,
    thinking_mode: str = "thinking",
    drop_thinking: bool = False,
    reasoning_effort: str | int | None = None,
    train_on: str = "all-assistant",
) -> RowEncodeFn:
    """Build a serving-identical DeepSeek-V4.1 row tokenizer inside `spark-ds41f:1214`.

    Uses `vllm.tokenizers.deepseek_v41.DeepseekV41Tokenizer` and `deepseek_v41_encoding`
    (including `_ControlSpellings` protection so literal `<think>` / `<|DSML|>` strings in user
    or tool outputs encode as plain text identically to live vLLM serving).
    """
    if thinking_mode not in _VALID_THINKING_MODES:
        raise ValueError(f"thinking_mode must be one of {_VALID_THINKING_MODES}, got {thinking_mode!r}")
    if train_on not in _VALID_TRAIN_ON:
        raise ValueError(f"train_on must be one of {_VALID_TRAIN_ON}, got {train_on!r}")

    try:
        import vllm.tokenizers.deepseek_v41 as d41
        import vllm.tokenizers.deepseek_v41_encoding as enc
    except ImportError as exc:
        raise ImportError(
            "Native DeepSeek-V4.1 tokenization requires vllm.tokenizers.deepseek_v41 "
            "(run `python3 -m dsv41_train.cli tokenize` inside the `spark-ds41f:1214` container)."
        ) from exc

    tok = d41.DeepseekV41Tokenizer.from_pretrained(str(model_dir))
    added_vocab = tok.get_added_vocab()
    template_controls = d41._compile_trie_regex(list(added_vocab))
    text_spellings = d41._ControlSpellings.compile(
        [s for s in added_vocab if s != enc.IMAGE_PLACEHOLDER]
    )
    asst_spellings = d41._ControlSpellings.compile(
        [
            s
            for s in added_vocab
            if s != enc.IMAGE_PLACEHOLDER and s not in d41._ASSISTANT_SPECIAL_TOKENS
        ]
    )
    plain_enc_holder: list[Any] = []

    def _encode_piece(piece: str, controls: Any) -> list[int]:
        if not piece:
            return []
        if not controls.active:
            return list(tok.encode(piece, add_special_tokens=False))
        assert template_controls is not None
        if not plain_enc_holder:
            plain_enc_holder.append(d41._plain_text_encoder(tok))
        plain_enc = plain_enc_holder[0]
        pieces: list[int | str] = []
        pos = 0
        for match in template_controls.finditer(piece):
            if match.start() > pos:
                pieces.append(controls.restore(piece[pos : match.start()]))
            pieces.append(added_vocab[match.group(0)])
            pos = match.end()
        if pos < len(piece):
            pieces.append(controls.restore(piece[pos:]))
        text_list = [p for p in pieces if isinstance(p, str)]
        encoded_texts = iter(plain_enc(text_list)) if text_list else iter(())
        out_ids: list[int] = []
        for item in pieces:
            if isinstance(item, str):
                out_ids.extend(next(encoded_texts))
            else:
                out_ids.append(item)
        return out_ids

    def encode_row(row: dict[str, Any]) -> tuple[list[int], list[float]]:
        if not isinstance(row, Mapping):
            raise ValueError(f"JSONL row must be an object, got {type(row).__name__}")
        norm_msgs, asst_weights = canonicalize_chat_messages(row.get("messages"))  # type: ignore[arg-type]
        tools = row.get("tools")
        response_format = row.get("response_format")

        row_mode = row.get("thinking_mode") or thinking_mode
        if row_mode not in _VALID_THINKING_MODES:
            raise ValueError(f"invalid row thinking_mode={row_mode!r}")
        is_thinking = row_mode == "thinking"

        raw_effort = (
            row.get("reasoning_effort")
            if row.get("reasoning_effort") is not None
            else reasoning_effort
        )
        if raw_effort == "none":
            is_thinking = False
            eff_val: str | int | None = None
        elif raw_effort is None:
            eff_val = "high" if is_thinking else None
        elif isinstance(raw_effort, str) and raw_effort.isdigit():
            eff_val = int(raw_effort)
        else:
            eff_val = raw_effort

        controls = d41._ControlSpellings(text_spellings, asst_spellings)
        p_msgs, p_tools, p_rf = controls.protect(norm_msgs, copy.deepcopy(tools), copy.deepcopy(response_format))
        conv = d41._normalize_messages(p_msgs)
        enc.insert_system_prompt_fields(conv, p_tools, p_rf)
        merged = enc.sort_tool_results_by_call_order(enc.merge_tool_messages(conv))

        eff_drop = bool(drop_thinking) and not any(m.get("tools") for m in merged)
        last_u = enc.find_last_user_index(merged)
        if is_thinking and eff_drop:
            merged = enc._drop_thinking_messages(merged, last_user_idx=last_u)
            last_u = enc.find_last_user_index(merged)

        tool_cat: dict[str, dict[str, Any]] = {}
        collect_fn = getattr(enc, "_collect_tools", None)
        if callable(collect_fn):
            for m in merged:
                if m.get("tools"):
                    _, mc = collect_fn(m["tools"])
                    tool_cat.update(mc)

        ids = _encode_piece(enc.bos_token, controls)
        lw = [0.0] * len(ids)
        asst_cursor = 0
        eff_mode_str = "thinking" if is_thinking else "chat"

        for i, m in enumerate(merged):
            seg = enc.render_message(
                i,
                merged,
                thinking_mode=eff_mode_str,
                drop_thinking=eff_drop,
                reasoning_effort=eff_val,
                last_user_idx=last_u,
                tool_catalog=tool_cat,
            )
            seg_ids = _encode_piece(seg, controls)
            if m.get("role") == "assistant":
                if asst_cursor >= len(asst_weights):
                    raise RuntimeError("assistant message count mismatch after tool merge")
                base_w = asst_weights[asst_cursor]
                asst_cursor += 1
                w = base_w if (train_on == "all-assistant" or i > last_u) else 0.0
            else:
                w = 0.0
            ids.extend(seg_ids)
            lw.extend([float(w)] * len(seg_ids))

        if asst_cursor != len(asst_weights):
            raise RuntimeError(
                f"expected {len(asst_weights)} assistant turns after merge, rendered {asst_cursor}"
            )
        return ids, lw

    return encode_row


def tokenize_chat_jsonl(
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    model_dir: str | Path | None = None,
    thinking_mode: str = "thinking",
    drop_thinking: bool = False,
    reasoning_effort: str | int | None = None,
    train_on: str = "all-assistant",
    max_seq_len: int = 262_144,
    overlong: str = "error",
    encode_row_fn: RowEncodeFn | None = None,
) -> dict[str, Any]:
    """Convert chat JSONL (`messages` + optional `tools`) into pre-tokenized `{ids, loss_weights}` JSONL."""
    if overlong not in _VALID_OVERLONG_MODES:
        raise ValueError(f"overlong must be one of {_VALID_OVERLONG_MODES}, got {overlong!r}")
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if thinking_mode not in _VALID_THINKING_MODES:
        raise ValueError(f"thinking_mode must be one of {_VALID_THINKING_MODES}, got {thinking_mode!r}")
    if train_on not in _VALID_TRAIN_ON:
        raise ValueError(f"train_on must be one of {_VALID_TRAIN_ON}, got {train_on!r}")

    in_path = Path(input_jsonl)
    out_path = Path(output_jsonl)
    if not in_path.is_file():
        raise FileNotFoundError(f"input chat JSONL not found: {in_path}")
    if in_path.resolve() == out_path.resolve():
        raise ValueError(f"input_jsonl and output_jsonl must be distinct paths (got {in_path})")

    if encode_row_fn is None:
        if model_dir is None:
            raise ValueError("model_dir is required when encode_row_fn is not provided")
        encode_row_fn = make_deepseek_v41_row_encoder(
            model_dir,
            thinking_mode=thinking_mode,
            drop_thinking=drop_thinking,
            reasoning_effort=reasoning_effort,
            train_on=train_on,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")

    rows_in = 0
    rows_written = 0
    rows_skipped_overlong = 0
    rows_truncated = 0
    total_tokens = 0
    total_loss_tokens = 0.0
    lengths: list[int] = []

    try:
        with in_path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
            for line_no, raw_line in enumerate(fin, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                rows_in += 1
                try:
                    row = json.loads(stripped)
                    ids, lw = encode_row_fn(row)
                except Exception as exc:
                    raise ValueError(f"{in_path}:{line_no}: {exc}") from exc

                if len(ids) != len(lw):
                    raise ValueError(
                        f"{in_path}:{line_no}: ids/loss_weights length mismatch ({len(ids)} != {len(lw)})"
                    )
                if len(ids) < 2:
                    raise ValueError(f"{in_path}:{line_no}: sequence must have >= 2 tokens, got {len(ids)}")

                if len(ids) > max_seq_len:
                    if overlong == "error":
                        raise ValueError(
                            f"{in_path}:{line_no}: sequence length {len(ids)} exceeds max_seq_len={max_seq_len} "
                            "(pass --overlong skip or --overlong truncate to handle overlong rows)"
                        )
                    if overlong == "skip":
                        rows_skipped_overlong += 1
                        continue
                    ids = ids[:max_seq_len]
                    lw = lw[:max_seq_len]
                    rows_truncated += 1

                row_loss = sum(float(w) for w in lw[1:] if w > 0.0)
                if row_loss <= 0.0:
                    raise ValueError(
                        f"{in_path}:{line_no}: zero supervised target tokens after masking "
                        f"(length={len(ids)}, train_on={train_on!r})"
                    )

                out_rec: dict[str, Any] = {"ids": ids, "loss_weights": lw}
                raw_grp = row.get("group") if isinstance(row, Mapping) else None
                if raw_grp is not None and str(raw_grp).strip():
                    out_rec["group"] = str(raw_grp).strip()
                raw_id = row.get("id") if isinstance(row, Mapping) else None
                if raw_id is not None and str(raw_id).strip():
                    out_rec["id"] = str(raw_id).strip()
                fout.write(json.dumps(out_rec, separators=(",", ":")) + "\n")
                rows_written += 1
                total_tokens += len(ids)
                total_loss_tokens += row_loss
                lengths.append(len(ids))

            fout.flush()
            os.fsync(fout.fileno())

        if rows_written == 0:
            raise ValueError(f"no valid rows written from {in_path} (rows_in={rows_in})")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return {
        "input_jsonl": str(in_path),
        "output_jsonl": str(out_path),
        "rows_in": rows_in,
        "rows_written": rows_written,
        "rows_skipped_overlong": rows_skipped_overlong,
        "rows_truncated": rows_truncated,
        "total_tokens": total_tokens,
        "loss_tokens": round(total_loss_tokens, 3),
        "max_seq_len": max_seq_len,
        "thinking_mode": thinking_mode,
        "drop_prior_thinking": bool(drop_thinking),
        "train_on": train_on,
        "length_percentiles": _length_percentiles(lengths),
    }
