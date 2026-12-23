"""Dataset preparation, structural/hygiene auditing, and loss-mask inspection tools.

Provides zero-dependency offline dataset tooling for `dsv41-train`:
- `TokenizerJsonDecoder`: pure-Python `tokenizer.json` ByteLevel / SentencePiece BPE token-ID
  decoder for human-readable loss-mask inspection without requiring GPU or `vllm`.
- `check_dataset`: structural, tool-call, group-leakage, secret/IP hygiene, and repetition-loop
  auditor for raw chat JSONL (`messages`) and pre-tokenized JSONL (`ids` + `loss_weights`).
- `inspect_dataset_row` + `render_row_mask_preview`: contiguous supervised vs masked span
  extractor and ANSI/plain terminal visualizer (shared with WebUI v2).
- `chunk_conversation_at_tool_boundaries` + `prepare_dataset`: safe closed-tool-boundary window
  chunking for `> 240K` multi-turn agent trajectories plus deterministic zero-leakage
  group-stratified train/val splitting and `<name>.report.json` manifest emission.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
import copy
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import threading
from typing import Any

from .dataset import (
    DEFAULT_RENDERER,
    LazyJsonlSplit,
    _VALID_THINKING_MODES,
    _VALID_TRAIN_ON,
    _length_percentiles,
    canonicalize_chat_messages,
    make_deepseek_v41_row_encoder,
    sha256_file,
    tokenize_chat_jsonl,
)

DEFAULT_PREPARE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEFAULT_VOCAB_SIZE = 129_280
_ALLOWED_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool"})

_LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("0-4K", 0, 4_096),
    ("4K-16K", 4_096, 16_384),
    ("16K-64K", 16_384, 65_536),
    ("64K-128K", 65_536, 131_072),
    ("128K-256K", 131_072, 262_144),
    (">256K", 262_144, None),
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "openai_or_anthropic_key",
        re.compile(
            r"\bsk-(?:(?:proj|svcacct|ant-[a-z0-9-]+)-[A-Za-z0-9_-]{20,}|"
            r"(?=[A-Za-z0-9]{32,}\b)(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{32,})\b"
        ),
    ),
    ("github_pat", re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{28,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{20,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PRIVATE )?PRIVATE KEY-----")),
)

_IPV4_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?:10|172|192)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![0-9A-Za-z.])"
)
_BYTE_FALLBACK_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

_DECODER_CACHE_LOCK = threading.Lock()
_DECODER_CACHE: dict[tuple[str, int, int], "TokenizerJsonDecoder"] = {}
_LAZY_SPLIT_CACHE_LOCK = threading.Lock()
_LAZY_SPLIT_CACHE: dict[tuple[str, int, int], LazyJsonlSplit] = {}


class OverlongWindowError(ValueError):
    """Raised when a single atomic turn/tool unit exceeds the target token budget."""


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_UNICODE_TO_BYTE = _gpt2_unicode_to_byte()


def _decoder_uses_byte_level(decoder_cfg: Any) -> bool:
    if not isinstance(decoder_cfg, Mapping):
        return False
    if decoder_cfg.get("type") == "ByteLevel":
        return True
    for sub in decoder_cfg.get("decoders") or []:
        if _decoder_uses_byte_level(sub):
            return True
    return False


class TokenizerJsonDecoder:
    """Pure-Python decoder for HuggingFace `tokenizer.json` (ByteLevel or SentencePiece BPE)."""

    def __init__(
        self,
        *,
        vocab_bytes_by_id: dict[int, bytes],
        added_by_id: dict[int, str],
        special_ids: frozenset[int],
        vocab_size: int,
        source_path: Path,
    ) -> None:
        self._vocab_bytes = vocab_bytes_by_id
        self._added = added_by_id
        self.special_ids = special_ids
        self.vocab_size = vocab_size
        self.source_path = source_path

    @classmethod
    def from_path(cls, model_or_tokenizer_path: str | Path) -> TokenizerJsonDecoder:
        p = Path(model_or_tokenizer_path)
        tok_path = (p / "tokenizer.json") if p.is_dir() else p
        if not tok_path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found at {tok_path}")

        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        is_byte_level = _decoder_uses_byte_level(raw.get("decoder"))

        added_by_id: dict[int, str] = {}
        special_ids: set[int] = set()
        for item in raw.get("added_tokens") or []:
            if not isinstance(item, Mapping) or "id" not in item or "content" not in item:
                continue
            tid = int(item["id"])
            added_by_id[tid] = str(item["content"])
            if item.get("special"):
                special_ids.add(tid)

        vocab_map = (raw.get("model") or {}).get("vocab") or {}
        vocab_bytes_by_id: dict[int, bytes] = {}
        for tok_str, tid_raw in vocab_map.items():
            tid = int(tid_raw)
            if tid in added_by_id:
                continue
            s = str(tok_str)
            if is_byte_level:
                buf = bytearray()
                for ch in s:
                    b = _UNICODE_TO_BYTE.get(ch)
                    if b is not None:
                        buf.append(b)
                    else:
                        buf.extend(ch.encode("utf-8"))
                vocab_bytes_by_id[tid] = bytes(buf)
            else:
                m_hex = _BYTE_FALLBACK_TOKEN_RE.match(s)
                if m_hex is not None:
                    vocab_bytes_by_id[tid] = bytes([int(m_hex.group(1), 16)])
                else:
                    vocab_bytes_by_id[tid] = s.replace("\u2581", " ").encode("utf-8")

        max_id = max(
            max(vocab_bytes_by_id.keys(), default=-1),
            max(added_by_id.keys(), default=-1),
        )
        cfg_vocab = 0
        cfg_path = tok_path.parent / "config.json"
        if cfg_path.is_file():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                tcfg = cfg_data.get("text_config") or cfg_data
                cfg_vocab = int(tcfg.get("vocab_size") or 0)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                cfg_vocab = 0
        vocab_size = max(cfg_vocab, max_id + 1, 1)
        return cls(
            vocab_bytes_by_id=vocab_bytes_by_id,
            added_by_id=added_by_id,
            special_ids=frozenset(special_ids),
            vocab_size=vocab_size,
            source_path=tok_path,
        )

    def decode_ids(self, ids: list[int]) -> str:
        """Decode a contiguous sequence of token IDs, preserving cross-token UTF-8 sequences."""
        parts: list[str] = []
        buf = bytearray()
        for tid in ids:
            added = self._added.get(tid)
            if added is not None:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(added)
                continue
            raw_b = self._vocab_bytes.get(tid)
            if raw_b is not None:
                buf.extend(raw_b)
            else:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(f"<id:{tid}>")
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)


def load_optional_decoder(model_dir: str | Path | None) -> TokenizerJsonDecoder | None:
    if model_dir is None:
        return None
    p = Path(model_dir)
    cand = (p / "tokenizer.json") if p.is_dir() else p
    if not cand.is_file():
        return None
    st = cand.stat()
    key = (str(cand.resolve()), st.st_mtime_ns, st.st_size)
    with _DECODER_CACHE_LOCK:
        cached = _DECODER_CACHE.get(key)
        if cached is not None:
            return cached
    loaded = TokenizerJsonDecoder.from_path(cand)
    with _DECODER_CACHE_LOCK:
        if len(_DECODER_CACHE) >= 4:
            _DECODER_CACHE.pop(next(iter(_DECODER_CACHE)))
        _DECODER_CACHE[key] = loaded
    return loaded


def _get_cached_lazy_split(path: Path) -> LazyJsonlSplit:
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _LAZY_SPLIT_CACHE_LOCK:
        cached = _LAZY_SPLIT_CACHE.get(key)
        if cached is not None:
            return cached
    built = LazyJsonlSplit(path, shuffle=False)
    with _LAZY_SPLIT_CACHE_LOCK:
        if len(_LAZY_SPLIT_CACHE) >= 8:
            _LAZY_SPLIT_CACHE.pop(next(iter(_LAZY_SPLIT_CACHE)))
        _LAZY_SPLIT_CACHE[key] = built
    return built


def _companion_chat_path(tokens_path: Path) -> Path | None:
    """Return same-directory `<prefix>.jsonl` for `<prefix>.tokens.jsonl` when confined."""
    if not tokens_path.name.endswith(".tokens.jsonl"):
        return None
    base_name = tokens_path.name[: -len(".tokens.jsonl")] + ".jsonl"
    cand = tokens_path.with_name(base_name)
    try:
        if cand.is_file() and cand.resolve().parent == tokens_path.resolve().parent:
            return cand.resolve()
    except OSError:
        return None
    return None


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text.encode("utf-8")) / 3.2))


def _extract_decoded_strings(obj: Any, out: list[str]) -> None:
    r"""Collect decoded string values from parsed JSON so `\n`/`\t`/`\uXXXX` escapes cannot hide leaks."""
    if isinstance(obj, str):
        if obj:
            out.append(obj)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and k:
                out.append(k)
            _extract_decoded_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _extract_decoded_strings(item, out)


def _format_chat_turn_text(msg: Mapping[str, Any], *, tools_on_system: list[Any] | None = None) -> str:
    role = str(msg.get("role") or "")
    lines: list[str] = []
    header = f"[{role}]"
    if role == "tool" and msg.get("tool_call_id"):
        header = f"[tool call_id={msg['tool_call_id']}]"
    lines.append(header)
    if tools_on_system:
        names = []
        for t in tools_on_system:
            if isinstance(t, Mapping):
                fn = t.get("function") if t.get("type") == "function" else t
                if isinstance(fn, Mapping) and fn.get("name"):
                    names.append(str(fn["name"]))
        lines.append(f"<tools declared={len(tools_on_system)}: {', '.join(names)}>")
    rc = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(rc, str) and rc:
        lines.append(f"<think>\n{rc}\n</think>")
    content = msg.get("content")
    if isinstance(content, str) and content:
        lines.append(content)
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        for tc in tcs:
            if isinstance(tc, Mapping):
                fn = tc.get("function") or {}
                name = fn.get("name") if isinstance(fn, Mapping) else ""
                args = fn.get("arguments") if isinstance(fn, Mapping) else ""
                tc_id = tc.get("id") or ""
                lines.append(f"<tool_call id={tc_id} name={name}>({args})</tool_call>")
    return "\n".join(lines) + "\n"


def _build_chat_token_counter(
    model_dir: str | Path | None,
    *,
    thinking_mode: str = "thinking",
    train_on: str = "all-assistant",
) -> tuple[Callable[[dict[str, Any]], tuple[int, float]], str]:
    """Return `(counter_fn(row) -> (total_tokens, loss_tokens), mode_name)`."""
    if model_dir is not None:
        try:
            enc_fn = make_deepseek_v41_row_encoder(
                model_dir, thinking_mode=thinking_mode, train_on=train_on
            )

            def _exact_v41(row: dict[str, Any]) -> tuple[int, float]:
                ids, lw = enc_fn(row)
                loss_t = sum(float(w) for w in lw[1:] if w > 0.0)
                return len(ids), loss_t

            return _exact_v41, "deepseek_v41_exact"
        except ImportError:
            pass

        p = Path(model_dir)
        tok_json = (p / "tokenizer.json") if p.is_dir() else p
        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore[import-not-found]

                hf_tok = Tokenizer.from_file(str(tok_json))

                def _hf_count(row: dict[str, Any]) -> tuple[int, float]:
                    norm_msgs, asst_weights = canonicalize_chat_messages(row["messages"])
                    tools = row.get("tools") or []
                    last_u = max(
                        (i for i, m in enumerate(norm_msgs) if m.get("role") == "user"),
                        default=-1,
                    )
                    tot = 1
                    loss = 0.0
                    if tools:
                        tot += len(hf_tok.encode(json.dumps(tools, ensure_ascii=False)).ids) + 16
                    asst_idx = 0
                    for i, m in enumerate(norm_msgs):
                        seg_txt = _format_chat_turn_text(m)
                        n_tok = len(hf_tok.encode(seg_txt).ids) + 4
                        tot += n_tok
                        if m.get("role") == "assistant":
                            w = asst_weights[asst_idx]
                            asst_idx += 1
                            if train_on == "all-assistant" or i > last_u:
                                loss += float(w) * n_tok
                    return tot, loss

                return _hf_count, "hf_tokenizer_approx_template"
            except ImportError:
                pass

    def _byte_est(row: dict[str, Any]) -> tuple[int, float]:
        norm_msgs, asst_weights = canonicalize_chat_messages(row["messages"])
        tools = row.get("tools") or []
        last_u = max((i for i, m in enumerate(norm_msgs) if m.get("role") == "user"), default=-1)
        tot = 2
        loss = 0.0
        if tools:
            tot += _estimate_text_tokens(json.dumps(tools, ensure_ascii=False)) + 16 * len(tools)
        asst_idx = 0
        for i, m in enumerate(norm_msgs):
            body_parts: list[str] = []
            for k in ("reasoning_content", "reasoning", "content"):
                v = m.get(k)
                if isinstance(v, str) and v:
                    body_parts.append(v)
            if m.get("tool_calls"):
                body_parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
            n_tok = _estimate_text_tokens("\n".join(body_parts)) + 10
            tot += n_tok
            if m.get("role") == "assistant":
                w = asst_weights[asst_idx]
                asst_idx += 1
                if train_on == "all-assistant" or i > last_u:
                    loss += float(w) * n_tok
        return tot, loss

    return _byte_est, "utf8_byte_estimate"


def _scan_secrets_and_private_ips(
    decoded_text: str,
    *,
    allow_private_ips: bool,
    allow_secrets: bool,
) -> tuple[list[str], list[str]]:
    """Return `(errors, warnings)` for credential or RFC1918 private IPv4 leaks."""
    errors: list[str] = []
    warnings: list[str] = []
    if not allow_secrets:
        for name, pat in _SECRET_PATTERNS:
            m = pat.search(decoded_text)
            if m is not None:
                snippet = m.group(0)
                redacted = snippet[:6] + "..." + snippet[-3:] if len(snippet) > 12 else snippet[:4] + "..."
                errors.append(f"potential secret leak ({name}: {redacted!r})")

    if not allow_private_ips:
        leaked_ips: set[str] = set()
        for m in _IPV4_CANDIDATE_RE.finditer(decoded_text):
            cand = m.group(0)
            try:
                ip = ipaddress.IPv4Address(cand)
            except ipaddress.AddressValueError:
                continue
            if ip in ipaddress.IPv4Network("192.0.2.0/24"):
                continue
            if (
                ip in ipaddress.IPv4Network("10.0.0.0/8")
                or ip in ipaddress.IPv4Network("172.16.0.0/12")
                or ip in ipaddress.IPv4Network("192.168.0.0/16")
            ):
                leaked_ips.add(cand)
        if leaked_ips:
            sample = ", ".join(sorted(leaked_ips)[:4])
            suffix = f" (+{len(leaked_ips) - 4} more)" if len(leaked_ips) > 4 else ""
            errors.append(
                f"RFC1918 private IPv4 address in dataset ({sample}{suffix}); "
                "scrub host IPs or pass --allow-private-ips for isolated lab targets"
            )
    return errors, warnings


def _detect_12gram_repetition(text: str) -> int:
    words = text.split()
    if len(words) < 72:
        return 0
    counts = Counter(tuple(words[i : i + 12]) for i in range(len(words) - 11))
    return max(counts.values(), default=0)


def _canonical_chat_sha(norm_msgs: list[dict[str, Any]], raw_tools: Any) -> str:
    tools_list = raw_tools if isinstance(raw_tools, list) else []
    return hashlib.sha256(
        json.dumps({"messages": norm_msgs, "tools": tools_list}, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _audit_chat_row(
    row: Mapping[str, Any],
    *,
    raw_line: str,
    max_seq_len: int,
    train_on: str,
    token_counter: Callable[[dict[str, Any]], tuple[int, float]],
    allow_private_ips: bool,
    allow_secrets: bool,
) -> tuple[int, float, list[str], list[str], str]:
    """Validate one chat JSONL row; return `(seq_len, loss_tokens, errors, warnings, content_sha)`."""
    errors: list[str] = []
    warnings: list[str] = []

    decoded_pieces: list[str] = []
    _extract_decoded_strings(row, decoded_pieces)
    decoded_text = "\n".join(decoded_pieces)
    sec_errs, sec_warns = _scan_secrets_and_private_ips(
        decoded_text, allow_private_ips=allow_private_ips, allow_secrets=allow_secrets
    )

    raw_msgs = row.get("messages")
    try:
        norm_msgs, asst_weights = canonicalize_chat_messages(raw_msgs)  # type: ignore[arg-type]
    except Exception as exc:
        return (
            0,
            0.0,
            [str(exc), *sec_errs],
            [*warnings, *sec_warns],
            hashlib.sha256(raw_line.encode("utf-8")).hexdigest(),
        )

    declared_tools: set[str] = set()
    has_tools_field = "tools" in row and row.get("tools") is not None
    raw_tools = row.get("tools")
    if has_tools_field:
        if not isinstance(raw_tools, list):
            errors.append(f"'tools' must be a list when present, got {type(raw_tools).__name__}")
        else:
            for t_idx, t in enumerate(raw_tools):
                if not isinstance(t, Mapping):
                    errors.append(f"tools[{t_idx}]: expected object")
                    continue
                fn = t.get("function") if t.get("type") == "function" else t
                if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                    errors.append(f"tools[{t_idx}]: missing non-empty function 'name'")
                else:
                    declared_tools.add(fn["name"])

    open_call_ids: set[str] = set()
    seen_call_ids: set[str] = set()
    asst_cursor = 0
    last_user_idx = max((i for i, m in enumerate(norm_msgs) if m.get("role") == "user"), default=-1)
    supervised_turns = 0

    for m_idx, msg in enumerate(norm_msgs):
        role = msg.get("role")
        if role not in _ALLOWED_CHAT_ROLES:
            errors.append(
                f"message {m_idx}: unsupported role {role!r} (expected one of {sorted(_ALLOWED_CHAT_ROLES)})"
            )
            continue

        if role == "system" and m_idx > 0:
            warnings.append(f"message {m_idx}: 'system' message appears after turn 0")

        if role in ("user", "assistant", "system") and open_call_ids:
            errors.append(
                f"message {m_idx} ({role}): unanswered tool_call_id(s) {sorted(open_call_ids)} before turn"
            )
            open_call_ids.clear()

        if role == "assistant":
            base_w = asst_weights[asst_cursor]
            asst_cursor += 1
            eff_w = base_w if (train_on == "all-assistant" or m_idx > last_user_idx) else 0.0
            if eff_w > 0.0:
                supervised_turns += 1

            content_str = msg.get("content") if isinstance(msg.get("content"), str) else ""
            rc_str = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcs = msg.get("tool_calls")
            has_tcs = isinstance(tcs, list) and len(tcs) > 0

            if eff_w > 0.0 and not content_str.strip() and not rc_str.strip() and not has_tcs:
                warnings.append(f"message {m_idx}: supervised assistant turn has empty content and no tool_calls")

            max_rep = _detect_12gram_repetition(f"{rc_str}\n{content_str}")
            if max_rep >= 8:
                errors.append(f"message {m_idx}: degenerate 12-gram repetition loop ({max_rep}x)")
            elif max_rep >= 5:
                warnings.append(f"message {m_idx}: repeated 12-gram ({max_rep}x)")

            if tcs is not None:
                if not isinstance(tcs, list):
                    errors.append(f"message {m_idx}: 'tool_calls' must be a list")
                else:
                    for tc_idx, tc in enumerate(tcs):
                        if not isinstance(tc, Mapping):
                            errors.append(f"message {m_idx} tool_calls[{tc_idx}]: expected object")
                            continue
                        tc_id = tc.get("id")
                        if not isinstance(tc_id, str) or not tc_id.strip():
                            errors.append(f"message {m_idx} tool_calls[{tc_idx}]: missing non-empty string 'id'")
                        elif tc_id in seen_call_ids:
                            errors.append(f"message {m_idx} tool_calls[{tc_idx}]: duplicate tool_call id {tc_id!r}")
                        else:
                            seen_call_ids.add(tc_id)
                            open_call_ids.add(tc_id)

                        fn = tc.get("function")
                        if not isinstance(fn, Mapping):
                            errors.append(f"message {m_idx} tool_calls[{tc_idx}]: missing 'function' object")
                            continue
                        fn_name = fn.get("name")
                        if not isinstance(fn_name, str) or not fn_name.strip():
                            errors.append(f"message {m_idx} tool_calls[{tc_idx}]: missing function 'name'")
                        elif has_tools_field and fn_name not in declared_tools:
                            errors.append(
                                f"message {m_idx} tool_calls[{tc_idx}]: tool {fn_name!r} not declared in 'tools'"
                            )

                        fn_args = fn.get("arguments")
                        if isinstance(fn_args, str):
                            try:
                                json.loads(fn_args)
                            except json.JSONDecodeError as exc:
                                errors.append(
                                    f"message {m_idx} tool_calls[{tc_idx}] ({fn_name}): invalid JSON in arguments ({exc.msg})"
                                )
                        elif not isinstance(fn_args, Mapping):
                            errors.append(
                                f"message {m_idx} tool_calls[{tc_idx}] ({fn_name}): arguments must be JSON string or object"
                            )

        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id.strip():
                errors.append(f"message {m_idx} (tool): missing 'tool_call_id'")
            elif tc_id not in open_call_ids:
                errors.append(
                    f"message {m_idx} (tool): orphan or duplicate tool_call_id {tc_id!r} "
                    "(no matching open assistant tool_call)"
                )
            else:
                open_call_ids.remove(tc_id)

    if supervised_turns == 0:
        errors.append(f"zero supervised assistant turns under train_on={train_on!r}")

    errors.extend(sec_errs)
    warnings.extend(sec_warns)

    seq_len = 0
    loss_toks = 0.0
    if not errors:
        try:
            seq_len, loss_toks = token_counter(dict(row))
        except Exception as exc:
            errors.append(f"token counting failed: {exc}")
    else:
        try:
            seq_len, loss_toks = token_counter(dict(row))
        except Exception:
            seq_len, loss_toks = 0, 0.0

    if seq_len > max_seq_len:
        errors.append(f"sequence length {seq_len} exceeds max_seq_len={max_seq_len}")
    if seq_len > 0 and loss_toks <= 0.0 and supervised_turns > 0:
        errors.append("zero supervised target tokens after masking")

    return seq_len, loss_toks, errors, warnings, _canonical_chat_sha(norm_msgs, raw_tools)


def _audit_tokens_row(
    row: Mapping[str, Any],
    *,
    max_seq_len: int,
    vocab_size: int,
) -> tuple[int, float, list[str], list[str], str]:
    errors: list[str] = []
    warnings: list[str] = []
    raw_ids = row.get("ids")
    raw_lw = row.get("loss_weights")
    if not isinstance(raw_ids, list) or len(raw_ids) < 2:
        return (
            len(raw_ids) if isinstance(raw_ids, list) else 0,
            0.0,
            ["'ids' must be a list of >= 2 integers"],
            warnings,
            "",
        )
    bad_id = None
    for idx, x in enumerate(raw_ids):
        if not isinstance(x, int) or isinstance(x, bool):
            errors.append(f"ids[{idx}]: expected integer, got {type(x).__name__}")
            break
        if x < 0 or x >= vocab_size:
            bad_id = (idx, x)
            break
    if bad_id is not None:
        errors.append(f"ids[{bad_id[0]}]={bad_id[1]} out of range [0, {vocab_size - 1}]")

    seq_len = len(raw_ids)
    if seq_len > max_seq_len:
        errors.append(f"sequence length {seq_len} exceeds max_seq_len={max_seq_len}")

    loss_toks = 0.0
    if raw_lw is None:
        warnings.append("missing 'loss_weights'; trainer will supervise all non-BOS tokens equally")
        loss_toks = float(max(0, seq_len - 1))
    elif not isinstance(raw_lw, list) or len(raw_lw) != seq_len:
        errors.append(
            f"'loss_weights' length ({len(raw_lw) if isinstance(raw_lw, list) else 'invalid'}) "
            f"!= 'ids' length ({seq_len})"
        )
    else:
        for idx, w in enumerate(raw_lw):
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)) or float(w) < 0.0:
                errors.append(f"loss_weights[{idx}]={w!r} must be finite and >= 0")
                break
            if idx >= 1 and float(w) > 0.0:
                loss_toks += float(w)
        if not errors and loss_toks <= 0.0:
            errors.append("zero supervised target tokens (sum(loss_weights[1:]) == 0)")

    h = hashlib.sha256(
        json.dumps([raw_ids, raw_lw], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return seq_len, loss_toks, errors, warnings, h


def _build_length_histogram(lengths: list[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for label, lo, hi in _LENGTH_BUCKETS:
        if hi is None:
            cnt = sum(1 for x in lengths if x > lo)
        elif lo == 0:
            cnt = sum(1 for x in lengths if 0 <= x <= hi)
        else:
            cnt = sum(1 for x in lengths if lo < x <= hi)
        out.append({"bucket": label, "count": cnt})
    return out


def _estimate_cluster_hours(
    train_lengths: list[int],
    val_lengths: list[int],
    *,
    batch_size: int,
    epochs: int,
    eval_every: int = 20,
) -> dict[str, Any]:
    steps_per_epoch = (len(train_lengths) + batch_size - 1) // batch_size if train_lengths else 0
    total_steps = steps_per_epoch * epochs
    num_evals = (
        1 + (total_steps // eval_every) + (1 if total_steps % eval_every else 0)
        if (val_lengths and eval_every > 0 and total_steps > 0)
        else (2 if val_lengths and total_steps > 0 else 0)
    )

    t8_train_s = sum((L / 505.0 if L <= 65_536 else L / 380.0) for L in train_lengths) * epochs
    t8_eval_s = sum(L / 1150.0 for L in val_lengths) * num_evals
    t4_train_s = sum((L / 230.0 if L <= 131_072 else L / 96.0) for L in train_lengths) * epochs
    t4_eval_s = sum(L / 520.0 for L in val_lengths) * num_evals

    return {
        "batch_size": batch_size,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "est_8_spark_hours": round((t8_train_s + t8_eval_s) / 3600.0, 2),
        "est_4_spark_hours": round((t4_train_s + t4_eval_s) / 3600.0, 2),
    }


def check_dataset(
    train_jsonl: str | Path,
    val_jsonl: str | Path | None = None,
    *,
    max_seq_len: int = 262_144,
    model_dir: str | Path | None = None,
    thinking_mode: str = "thinking",
    train_on: str = "all-assistant",
    holdout_groups: set[str] | list[str] | None = None,
    allow_private_ips: bool = False,
    allow_secrets: bool = False,
    batch_size: int = 4,
    epochs: int = 2,
    include_rows_index: bool = False,
    max_indexed_rows: int = 5_000,
) -> dict[str, Any]:
    """Run structural, tool-call, group-leakage, and hygiene audit on train (+ optional val) JSONL."""
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if thinking_mode not in _VALID_THINKING_MODES:
        raise ValueError(f"thinking_mode must be one of {_VALID_THINKING_MODES}, got {thinking_mode!r}")
    if train_on not in _VALID_TRAIN_ON:
        raise ValueError(f"train_on must be one of {_VALID_TRAIN_ON}, got {train_on!r}")

    train_path = Path(train_jsonl)
    if not train_path.is_file():
        raise FileNotFoundError(f"train JSONL not found: {train_path}")
    val_path = Path(val_jsonl) if val_jsonl is not None else None
    if val_path is not None and not val_path.is_file():
        raise FileNotFoundError(f"val JSONL not found: {val_path}")

    decoder = load_optional_decoder(model_dir)
    vocab_size = decoder.vocab_size if decoder is not None else DEFAULT_VOCAB_SIZE
    chat_counter, count_mode = _build_chat_token_counter(
        model_dir, thinking_mode=thinking_mode, train_on=train_on
    )
    holdouts = {str(g).strip() for g in (holdout_groups or ()) if str(g).strip()}

    errors: list[str] = []
    warnings: list[str] = []
    splits_summary: dict[str, Any] = {}
    rows_index_by_split: dict[str, list[dict[str, Any]]] = {}
    groups_by_split: dict[str, set[str]] = {}
    hashes_by_split: dict[str, set[str]] = {}
    lengths_by_split: dict[str, list[int]] = {}
    observed_modes: set[str] = set()

    split_inputs: list[tuple[str, Path]] = [("train", train_path)]
    if val_path is not None:
        split_inputs.append(("val", val_path))

    for split_name, sp_path in split_inputs:
        split_fmt: str | None = None
        row_count = 0
        lengths: list[int] = []
        total_tok = 0
        total_loss = 0.0
        split_groups: set[str] = set()
        split_hashes: set[str] = set()
        dup_within = 0
        by_group: dict[str, dict[str, Any]] = {}
        indexed_rows: list[dict[str, Any]] = []
        row_tok_loss: list[tuple[int, float]] = []
        row_valid: list[bool] = []
        row_had_group: list[bool] = []
        row_line_no: list[int] = []

        with sp_path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                cur_idx = row_count
                row_count += 1
                row_line_no.append(line_no)
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    errors.append(f"{split_name}:{line_no}: invalid JSON ({exc.msg})")
                    row_tok_loss.append((0, 0.0))
                    row_valid.append(False)
                    row_had_group.append(False)
                    continue
                if not isinstance(row, dict):
                    errors.append(f"{split_name}:{line_no}: expected JSON object, got {type(row).__name__}")
                    row_tok_loss.append((0, 0.0))
                    row_valid.append(False)
                    row_had_group.append(False)
                    continue

                row_fmt = "tokens" if "ids" in row else ("chat" if "messages" in row else None)
                if row_fmt is None:
                    errors.append(f"{split_name}:{line_no}: row must contain either 'messages' or 'ids'")
                    row_tok_loss.append((0, 0.0))
                    row_valid.append(False)
                    row_had_group.append(False)
                    continue
                if split_fmt is None:
                    split_fmt = row_fmt
                elif split_fmt != row_fmt:
                    errors.append(
                        f"{split_name}:{line_no}: mixed row formats in one file ({split_fmt!r} vs {row_fmt!r})"
                    )
                    row_tok_loss.append((0, 0.0))
                    row_valid.append(False)
                    row_had_group.append(False)
                    continue

                if row_fmt == "tokens":
                    observed_modes.add("pretokenized_exact")
                    s_len, l_tok, r_errs, r_warns, r_sha = _audit_tokens_row(
                        row, max_seq_len=max_seq_len, vocab_size=vocab_size
                    )
                else:
                    observed_modes.add(count_mode)
                    s_len, l_tok, r_errs, r_warns, r_sha = _audit_chat_row(
                        row,
                        raw_line=stripped,
                        max_seq_len=max_seq_len,
                        train_on=train_on,
                        token_counter=chat_counter,
                        allow_private_ips=allow_private_ips,
                        allow_secrets=allow_secrets,
                    )

                for e in r_errs:
                    errors.append(f"{split_name}:{line_no}: {e}")
                for w in r_warns:
                    warnings.append(f"{split_name}:{line_no}: {w}")

                if r_sha:
                    if r_sha in split_hashes:
                        dup_within += 1
                    split_hashes.add(r_sha)

                raw_grp = row.get("group")
                grp = str(raw_grp).strip() if (raw_grp is not None and str(raw_grp).strip()) else None
                raw_id = row.get("id")
                rid = str(raw_id).strip() if (raw_id is not None and str(raw_id).strip()) else None

                if grp is not None:
                    split_groups.add(grp)
                    if grp in holdouts:
                        errors.append(f"{split_name}:{line_no}: holdout group {grp!r} leaked into {split_name}")
                    g_rec = by_group.setdefault(grp, {"rows": 0, "tokens": 0, "loss_tokens": 0.0})
                    g_rec["rows"] += 1
                    g_rec["tokens"] += s_len
                    g_rec["loss_tokens"] = round(g_rec["loss_tokens"] + l_tok, 3)

                if include_rows_index and len(indexed_rows) < max_indexed_rows:
                    indexed_rows.append(
                        {
                            "index": cur_idx,
                            "id": rid,
                            "group": grp,
                            "seq_len": s_len,
                            "loss_tokens": round(l_tok, 1),
                            "supervision_ratio": round(l_tok / max(1, s_len), 4),
                        }
                    )

                row_tok_loss.append((s_len, l_tok))
                row_valid.append(True)
                row_had_group.append(grp is not None)
                lengths.append(s_len)
                total_tok += s_len
                total_loss += l_tok

        # Enrich pre-v0.3.0 `.tokens.jsonl` splits from 1:1 row-aligned companion `.jsonl` if present.
        needs_comp_meta = (
            split_fmt == "tokens"
            and row_count > 0
            and (not all(row_had_group) or any(it["id"] is None for it in indexed_rows))
        )
        if needs_comp_meta:
            comp_path = _companion_chat_path(sp_path)
            if comp_path is not None:
                comp_meta: list[tuple[str | None, str | None]] = []
                try:
                    with comp_path.open("r", encoding="utf-8") as cf:
                        for c_line in cf:
                            cs = c_line.strip()
                            if not cs:
                                continue
                            c_obj = json.loads(cs)
                            if not isinstance(c_obj, dict):
                                comp_meta = []
                                break
                            cg = c_obj.get("group")
                            ci = c_obj.get("id")
                            comp_meta.append(
                                (
                                    str(cg).strip() if (cg is not None and str(cg).strip()) else None,
                                    str(ci).strip() if (ci is not None and str(ci).strip()) else None,
                                )
                            )
                except (OSError, ValueError, json.JSONDecodeError):
                    comp_meta = []
                if len(comp_meta) == row_count:
                    idx_map = {item["index"]: item for item in indexed_rows}
                    for r_i, ((cg_s, ci_s), (s_len_i, l_tok_i)) in enumerate(zip(comp_meta, row_tok_loss)):
                        if not row_valid[r_i]:
                            continue
                        if not row_had_group[r_i] and cg_s is not None:
                            split_groups.add(cg_s)
                            if cg_s in holdouts:
                                errors.append(
                                    f"{split_name}:{row_line_no[r_i]}: holdout group {cg_s!r} leaked into {split_name}"
                                )
                            g_rec = by_group.setdefault(cg_s, {"rows": 0, "tokens": 0, "loss_tokens": 0.0})
                            g_rec["rows"] += 1
                            g_rec["tokens"] += s_len_i
                            g_rec["loss_tokens"] = round(g_rec["loss_tokens"] + l_tok_i, 3)
                        if r_i in idx_map:
                            if idx_map[r_i]["group"] is None and cg_s is not None:
                                idx_map[r_i]["group"] = cg_s
                            if idx_map[r_i]["id"] is None and ci_s is not None:
                                idx_map[r_i]["id"] = ci_s

        if split_name == "train" and row_count == 0:
            errors.append(f"train split {sp_path} contains 0 rows")
        if dup_within > 0:
            warnings.append(f"{split_name}: {dup_within} exact duplicate row(s) within split")

        groups_by_split[split_name] = split_groups
        hashes_by_split[split_name] = split_hashes
        lengths_by_split[split_name] = lengths
        if include_rows_index:
            rows_index_by_split[split_name] = indexed_rows
        splits_summary[split_name] = {
            "path": str(sp_path),
            "sha256": sha256_file(sp_path),
            "format": split_fmt or "empty",
            "rows": row_count,
            "groups": len(split_groups),
            "total_tokens": total_tok,
            "loss_tokens": round(total_loss, 3),
            "supervision_ratio": round(total_loss / max(1, total_tok), 4),
            "length_percentiles": _length_percentiles(lengths),
            "length_histogram": _build_length_histogram(lengths),
            "by_group": dict(sorted(by_group.items())),
        }

    group_overlap: list[str] = []
    cross_split_duplicates = 0
    if "train" in groups_by_split and "val" in groups_by_split:
        group_overlap = sorted(groups_by_split["train"] & groups_by_split["val"])
        if group_overlap:
            sample = ", ".join(group_overlap[:8])
            errors.append(
                f"train/val group leakage: {len(group_overlap)} shared group(s) ({sample})"
            )
        cross_dups = hashes_by_split["train"] & hashes_by_split["val"]
        cross_split_duplicates = len(cross_dups)
        if cross_split_duplicates > 0:
            errors.append(
                f"train/val exact duplicate rows: {cross_split_duplicates} identical row(s) appear in both splits"
            )

    eff_mode = (
        next(iter(observed_modes))
        if len(observed_modes) == 1
        else ("+".join(sorted(observed_modes)) if observed_modes else count_mode)
    )
    out: dict[str, Any] = {
        "status": "PASS" if not errors else "FAIL",
        "max_seq_len": max_seq_len,
        "token_count_mode": eff_mode,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:100],
        "warnings": warnings[:100],
        "group_overlap": group_overlap,
        "cross_split_duplicates": cross_split_duplicates,
        "splits": splits_summary,
        "estimated_runtime": _estimate_cluster_hours(
            lengths_by_split.get("train", []),
            lengths_by_split.get("val", []),
            batch_size=batch_size,
            epochs=epochs,
        ),
    }
    if include_rows_index:
        out["rows_index"] = rows_index_by_split
    return out


def inspect_dataset_row(
    jsonl_path: str | Path,
    row_index: int,
    *,
    split: str = "train",
    model_dir: str | Path | None = None,
    thinking_mode: str = "thinking",
    train_on: str = "all-assistant",
    max_seq_len: int = 262_144,
    allow_private_ips: bool = False,
    allow_secrets: bool = False,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Extract contiguous supervised vs masked spans for 0-indexed `row_index`."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset JSONL not found: {path}")
    lazy = _get_cached_lazy_split(path)
    total_rows = len(lazy)
    if total_rows == 0:
        raise ValueError(f"dataset {path} is empty")
    if row_index < 0 or row_index >= total_rows:
        raise IndexError(f"row_index {row_index} out of range [0, {total_rows - 1}]")

    row = lazy.get_row(row_index)
    if not isinstance(row, dict):
        raise ValueError(f"{path} row {row_index}: expected JSON object")
    decoder = load_optional_decoder(model_dir)
    vocab_size = decoder.vocab_size if decoder is not None else DEFAULT_VOCAB_SIZE

    raw_grp = row.get("group")
    group = str(raw_grp).strip() if (raw_grp is not None and str(raw_grp).strip()) else None
    raw_id = row.get("id")
    row_id = str(raw_id).strip() if (raw_id is not None and str(raw_id).strip()) else None
    if "ids" in row and (group is None or row_id is None):
        comp_path = _companion_chat_path(path)
        if comp_path is not None:
            try:
                comp_lazy = _get_cached_lazy_split(comp_path)
                if len(comp_lazy) == total_rows:
                    comp_row = comp_lazy.get_row(row_index)
                    if isinstance(comp_row, dict):
                        if group is None and comp_row.get("group") is not None and str(comp_row["group"]).strip():
                            group = str(comp_row["group"]).strip()
                        if row_id is None and comp_row.get("id") is not None and str(comp_row["id"]).strip():
                            row_id = str(comp_row["id"]).strip()
            except (OSError, ValueError, json.JSONDecodeError):
                pass

    spans: list[dict[str, Any]] = []
    truncated = False
    chars_emitted = 0

    def _push_span(text: str, weight: float, tok_cnt: int, role: str | None = None) -> None:
        nonlocal chars_emitted, truncated
        if max_chars is not None and chars_emitted >= max_chars:
            truncated = True
            return
        emit_txt = text
        if max_chars is not None and chars_emitted + len(emit_txt) > max_chars:
            emit_txt = emit_txt[: max(0, max_chars - chars_emitted)]
            truncated = True
        chars_emitted += len(emit_txt)
        spans.append(
            {
                "index": len(spans),
                "role": role,
                "weight": round(float(weight), 6),
                "trainable": float(weight) > 0.0,
                "token_count": int(tok_cnt),
                "text": emit_txt,
            }
        )

    if "ids" in row:
        fmt = "tokens"
        seq_len, loss_toks, r_errs, r_warns, _ = _audit_tokens_row(
            row, max_seq_len=max_seq_len, vocab_size=vocab_size
        )
        decoded_with_tok = decoder is not None
        try:
            raw_ids_list = row["ids"]
            if isinstance(raw_ids_list, list) and raw_ids_list:
                ids = [int(x) for x in raw_ids_list]
                raw_lw = row.get("loss_weights")
                if isinstance(raw_lw, list) and len(raw_lw) == len(ids):
                    lw = [float(x) for x in raw_lw]
                else:
                    lw = [0.0] + [1.0] * max(0, len(ids) - 1)
                eff_lw = [
                    0.0 if (i == 0 or not math.isfinite(lw[i]) or lw[i] < 0.0) else round(float(lw[i]), 6)
                    for i in range(len(ids))
                ]
                run_start = 0
                for pos in range(1, len(ids) + 1):
                    if pos == len(ids) or eff_lw[pos] != eff_lw[run_start]:
                        seg_ids = ids[run_start:pos]
                        w = eff_lw[run_start]
                        if decoder is not None:
                            txt = decoder.decode_ids(seg_ids)
                        else:
                            preview = ", ".join(str(t) for t in seg_ids[:24])
                            if len(seg_ids) > 24:
                                preview += f", ... (+{len(seg_ids) - 24} ids)"
                            txt = f"[{preview}]\n"
                        _push_span(txt, w, len(seg_ids), role=None)
                        run_start = pos
        except (TypeError, ValueError, IndexError):
            pass
    elif "messages" in row:
        fmt = "chat"
        chat_counter, count_mode = _build_chat_token_counter(
            model_dir, thinking_mode=thinking_mode, train_on=train_on
        )
        seq_len, loss_toks, r_errs, r_warns, _ = _audit_chat_row(
            row,
            raw_line=json.dumps(row, ensure_ascii=False),
            max_seq_len=max_seq_len,
            train_on=train_on,
            token_counter=chat_counter,
            allow_private_ips=allow_private_ips,
            allow_secrets=allow_secrets,
        )
        rendered_exact = False
        if not r_errs and model_dir is not None and decoder is not None and count_mode == "deepseek_v41_exact":
            try:
                enc_fn = make_deepseek_v41_row_encoder(
                    model_dir, thinking_mode=thinking_mode, train_on=train_on
                )
                ids, lw = enc_fn(row)
                eff_lw = [0.0 if i == 0 else round(float(lw[i]), 6) for i in range(len(ids))]
                run_start = 0
                for pos in range(1, len(ids) + 1):
                    if pos == len(ids) or eff_lw[pos] != eff_lw[run_start]:
                        seg_ids = ids[run_start:pos]
                        _push_span(decoder.decode_ids(seg_ids), eff_lw[run_start], len(seg_ids), role=None)
                        run_start = pos
                rendered_exact = True
            except Exception:
                rendered_exact = False

        if not rendered_exact:
            try:
                norm_msgs, asst_weights = canonicalize_chat_messages(row["messages"])
                tools = row.get("tools") or []
                last_u = max((i for i, m in enumerate(norm_msgs) if m.get("role") == "user"), default=-1)
                if isinstance(tools, list) and tools and norm_msgs[0].get("role") != "system":
                    t_txt = _format_chat_turn_text({"role": "system", "content": ""}, tools_on_system=tools)
                    _push_span(t_txt, 0.0, _estimate_text_tokens(t_txt), role="system")
                asst_idx = 0
                for i, m in enumerate(norm_msgs):
                    role = str(m.get("role") or "")
                    t_txt = _format_chat_turn_text(
                        m,
                        tools_on_system=(
                            tools if (i == 0 and role == "system" and isinstance(tools, list) and tools) else None
                        ),
                    )
                    if role == "assistant":
                        bw = asst_weights[asst_idx]
                        asst_idx += 1
                        w = bw if (train_on == "all-assistant" or i > last_u) else 0.0
                    else:
                        w = 0.0
                    _push_span(t_txt, w, _estimate_text_tokens(t_txt), role=role)
            except Exception:
                pass
        decoded_with_tok = rendered_exact
    else:
        raise ValueError(f"{path} row {row_index}: expected 'messages' or 'ids'")

    return {
        "split": split,
        "index": row_index,
        "total_rows": total_rows,
        "format": fmt,
        "decoded_with_tokenizer": decoded_with_tok,
        "id": row_id,
        "group": group,
        "seq_len": seq_len,
        "loss_tokens": round(loss_toks, 3),
        "supervision_ratio": round(loss_toks / max(1, seq_len), 4),
        "truncated": truncated,
        "errors": r_errs,
        "warnings": r_warns,
        "spans": spans,
    }


def render_row_mask_preview(
    row_info: Mapping[str, Any],
    *,
    color: bool = True,
    max_chars: int = 8_000,
) -> str:
    """Format an inspected dataset row as a readable terminal loss-mask preview."""
    c_green = "\033[32m" if color else ""
    c_dim = "\033[2m" if color else ""
    c_bold = "\033[1m" if color else ""
    c_reset = "\033[0m" if color else ""

    grp = f" group={row_info['group']}" if row_info.get("group") else ""
    rid = f" id={row_info['id']}" if row_info.get("id") else ""
    pct = 100.0 * float(row_info.get("supervision_ratio") or 0.0)
    lines = [
        f"{c_bold}=== Loss-Mask Preview: {row_info['split']}[{row_info['index']}] / "
        f"{row_info['total_rows']} ({row_info['format']}){rid}{grp} ==={c_reset}",
        f"Tokens: {row_info['seq_len']} | Supervised: {row_info['loss_tokens']} ({pct:.1f}%) | "
        f"Spans: {len(row_info.get('spans') or [])}",
        "-" * 78,
    ]
    used = 0
    for sp in row_info.get("spans") or []:
        w = float(sp["weight"])
        tok_n = sp["token_count"]
        role_part = f" {sp['role']}" if sp.get("role") else ""
        tag = f"[TRAIN w={w:g}{role_part} ({tok_n} tok)]" if w > 0.0 else f"[MASK w=0{role_part} ({tok_n} tok)]"
        txt = str(sp.get("text") or "")
        rem = max_chars - used
        if rem <= 0:
            lines.append(f"... (truncated at {max_chars} chars)")
            break
        clipped = txt[:rem]
        used += len(clipped)
        style = c_green if w > 0.0 else c_dim
        lines.append(f"{style}{tag}\n{clipped}{c_reset}")
        if len(clipped) < len(txt):
            lines.append(f"... (truncated at {max_chars} chars)")
            break
    return "\n".join(lines)


def _partition_closed_tool_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group non-system messages into atomic units that never split an open tool_call."""
    units: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    open_ids: set[str] = set()

    for m in messages:
        role = m.get("role")
        if role in ("user", "assistant", "system") and open_ids:
            # Flush broken mid-session tool call unit so check_dataset surfaces the exact turn defect.
            if cur:
                units.append(cur)
                cur = []
            open_ids.clear()

        if role == "assistant":
            if cur and not open_ids:
                units.append(cur)
                cur = []
            cur.append(m)
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, Mapping) and isinstance(tc.get("id"), str) and tc["id"]:
                    open_ids.add(tc["id"])
            if not open_ids:
                units.append(cur)
                cur = []
        elif role == "tool":
            cur.append(m)
            tc_id = m.get("tool_call_id")
            if isinstance(tc_id, str):
                open_ids.discard(tc_id)
            if not open_ids:
                units.append(cur)
                cur = []
        else:
            if cur and not open_ids:
                units.append(cur)
                cur = []
            cur.append(m)
            if not open_ids:
                units.append(cur)
                cur = []
    if cur:
        units.append(cur)
    return units


def _unit_has_supervised_assistant(unit: list[dict[str, Any]]) -> bool:
    for m in unit:
        if m.get("role") != "assistant":
            continue
        if m.get("trainable") is False:
            continue
        w = m.get("weight", m.get("loss_weight", 1.0))
        if w is None or float(w) > 0.0:
            return True
    return False


def _unit_latest_user_text(unit: list[dict[str, Any]]) -> str | None:
    txt: str | None = None
    for m in unit:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                txt = c
    return txt


def chunk_conversation_at_tool_boundaries(
    row: Mapping[str, Any],
    *,
    chunk_tokens: int = 240_000,
    train_on: str = "all-assistant",
    token_counter: Callable[[dict[str, Any]], tuple[int, float]] | None = None,
    row_label: str = "row",
) -> list[dict[str, Any]]:
    """Split an overlong multi-turn trajectory into closed-tool-boundary windows `<= chunk_tokens`."""
    if chunk_tokens < 64:
        raise ValueError(f"chunk_tokens must be >= 64, got {chunk_tokens}")
    if train_on not in _VALID_TRAIN_ON:
        raise ValueError(f"train_on must be one of {_VALID_TRAIN_ON}, got {train_on!r}")
    if token_counter is None:
        token_counter, _ = _build_chat_token_counter(None, train_on=train_on)

    base_row = copy.deepcopy(dict(row))
    norm_msgs, _ = canonicalize_chat_messages(base_row["messages"])
    tot_tok, _ = token_counter(base_row)
    if tot_tok <= chunk_tokens:
        return [base_row]

    raw_msgs = list(base_row["messages"])
    if train_on == "last-assistant":
        # Explicitly freeze assistant turns prior to the final user message so chunked early windows
        # never supervise history turns that `last-assistant` masks.
        orig_last_user = max((i for i, m in enumerate(norm_msgs) if m.get("role") == "user"), default=-1)
        for i in range(max(0, orig_last_user)):
            if raw_msgs[i].get("role") == "assistant":
                raw_msgs[i] = {**raw_msgs[i], "trainable": False}

    has_sys = raw_msgs[0].get("role") == "system"
    sys_msg = copy.deepcopy(raw_msgs[0]) if has_sys else None
    body_msgs = raw_msgs[1:] if has_sys else raw_msgs
    body_norm = norm_msgs[1:] if has_sys else norm_msgs

    max_task_chars = min(4_000, max(300, (chunk_tokens // 16) * 3))

    def _clip_ctx(s: str) -> str:
        return (s[:max_task_chars] + "\n...[truncated context]") if len(s) > max_task_chars else s

    first_user_txt = ""
    for nm in body_norm:
        if nm.get("role") == "user" and nm.get("content"):
            first_user_txt = _clip_ctx(str(nm["content"]))
            break

    # Sync normalized string content into body_msgs for clean user-text extraction while keeping tool_calls/trainable.
    for bm, nm in zip(body_msgs, body_norm):
        if bm.get("role") != "assistant" and isinstance(nm.get("content"), str):
            bm["content"] = nm["content"]

    units = _partition_closed_tool_units(body_msgs)

    def _make_window_prefix(
        is_continuation: bool,
        first_unit: list[dict[str, Any]],
        active_user_txt: str,
    ) -> list[dict[str, Any]]:
        prefix: list[dict[str, Any]] = []
        if sys_msg is not None:
            prefix.append(copy.deepcopy(sys_msg))
        starts_with_user = bool(first_unit) and first_unit[0].get("role") == "user"
        if is_continuation and not starts_with_user:
            hdr = f"[Continuation of session - window {len(windows_msgs) + 1}]"
            if first_user_txt:
                hdr += f"\nInitial task:\n{first_user_txt}"
            if active_user_txt and active_user_txt != first_user_txt:
                hdr += f"\nLatest user prompt:\n{active_user_txt}"
            prefix.append({"role": "user", "content": hdr})
        return prefix

    def _candidate_row(msgs: list[dict[str, Any]]) -> dict[str, Any]:
        cand = {k: copy.deepcopy(v) for k, v in base_row.items() if k != "messages"}
        cand["messages"] = msgs
        return cand

    def _measure_msgs(msgs: list[dict[str, Any]], has_sup_asst: bool) -> int:
        if has_sup_asst:
            t, _ = token_counter(_candidate_row(msgs))
            return t
        if any(m.get("role") == "assistant" for m in msgs):
            # Temporarily mark last assistant turn trainable=True just to measure template tokens.
            probe = copy.deepcopy(msgs)
            for pm in reversed(probe):
                if pm.get("role") == "assistant":
                    pm["trainable"] = True
                    pm.pop("weight", None)
                    pm.pop("loss_weight", None)
                    break
            t, _ = token_counter(_candidate_row(probe))
            return t
        probe = list(msgs) + [{"role": "assistant", "content": "ok"}]
        t, _ = token_counter(_candidate_row(probe))
        return t

    windows_msgs: list[list[dict[str, Any]]] = []
    idx = 0
    n_units = len(units)
    active_user_txt = first_user_txt
    dropped_any_prior = False

    while idx < n_units:
        is_cont = (len(windows_msgs) > 0) or dropped_any_prior
        prefix_msgs = _make_window_prefix(is_cont, units[idx], active_user_txt)
        prefix_units: list[list[dict[str, Any]]] = []
        cur_msgs = list(prefix_msgs)
        has_asst = False
        last_sup_msgs: list[dict[str, Any]] | None = None
        last_sup_idx: int | None = None
        last_sup_user_txt = active_user_txt

        while idx < n_units:
            unit = units[idx]
            unit_asst = _unit_has_supervised_assistant(unit)
            trial_msgs = cur_msgs + copy.deepcopy(unit)
            trial_tok = _measure_msgs(trial_msgs, has_asst or unit_asst)

            if trial_tok <= chunk_tokens:
                cur_msgs = trial_msgs
                if not has_asst and not unit_asst:
                    prefix_units.append(copy.deepcopy(unit))
                u_txt = _unit_latest_user_text(unit)
                if u_txt:
                    active_user_txt = _clip_ctx(u_txt)
                has_asst = has_asst or unit_asst
                idx += 1
                if unit_asst:
                    last_sup_msgs = list(cur_msgs)
                    last_sup_idx = idx
                    last_sup_user_txt = active_user_txt
                continue

            # Current unit does not fit alongside accumulated units in this window.
            if has_asst:
                assert last_sup_msgs is not None and last_sup_idx is not None
                cur_msgs = last_sup_msgs
                idx = last_sup_idx
                active_user_txt = last_sup_user_txt
                break

            # No supervised turn in window yet (`has_asst == False`): drop oldest unsupervised history
            # units, but NEVER strip the direct `user` prompt of an immediate supervised `assistant` turn!
            while prefix_units:
                if (
                    unit_asst
                    and len(prefix_units) == 1
                    and prefix_units[0]
                    and prefix_units[0][0].get("role") == "user"
                ):
                    break
                prefix_units.pop(0)
                dropped_any_prior = True
                rebuilt_prefix = _make_window_prefix(
                    True, prefix_units[0] if prefix_units else unit, active_user_txt
                )
                cur_msgs = rebuilt_prefix + [m for pu in prefix_units for m in copy.deepcopy(pu)]
                trial_msgs = cur_msgs + copy.deepcopy(unit)
                trial_tok = _measure_msgs(trial_msgs, unit_asst)
                if trial_tok <= chunk_tokens:
                    break

            if trial_tok <= chunk_tokens:
                cur_msgs = trial_msgs
                if not unit_asst:
                    prefix_units.append(copy.deepcopy(unit))
                u_txt = _unit_latest_user_text(unit)
                if u_txt:
                    active_user_txt = _clip_ctx(u_txt)
                has_asst = unit_asst
                idx += 1
                if unit_asst:
                    last_sup_msgs = list(cur_msgs)
                    last_sup_idx = idx
                    last_sup_user_txt = active_user_txt
                continue

            # Single unit alone (`prefix + unit`) exceeds `chunk_tokens`.
            # Only skip an unsupervised unit if a later `user` turn appears before any supervised
            # `assistant` turn (so we never amputate the active prompt of a supervised turn).
            if not unit_asst:
                has_later_user_before_sup = False
                for rem_u in units[idx + 1 :]:
                    if rem_u and rem_u[0].get("role") == "user":
                        has_later_user_before_sup = True
                        break
                    if _unit_has_supervised_assistant(rem_u):
                        break
                if has_later_user_before_sup:
                    u_txt = _unit_latest_user_text(unit)
                    if u_txt:
                        active_user_txt = _clip_ctx(u_txt)
                    idx += 1
                    dropped_any_prior = True
                    cur_msgs = _make_window_prefix(
                        True, units[idx] if idx < n_units else [], active_user_txt
                    )
                    continue

            raise OverlongWindowError(
                f"{row_label}: single atomic turn/tool unit exceeds chunk_tokens={chunk_tokens} "
                f"(measured {trial_tok} tokens; trim oversized single tool output before chunking)"
            )

        if not has_asst:
            if windows_msgs and prefix_units:
                tail_msgs = [m for pu in prefix_units for m in pu]
                merged_tail = windows_msgs[-1] + tail_msgs
                tail_tok, _ = token_counter(_candidate_row(merged_tail))
                if tail_tok <= chunk_tokens:
                    windows_msgs[-1] = merged_tail
            break

        windows_msgs.append(cur_msgs)

    if not windows_msgs:
        raise ValueError(f"{row_label}: zero supervised assistant windows under train_on={train_on!r}")

    out_rows: list[dict[str, Any]] = []
    base_id = str(base_row.get("id") or "").strip()
    total_w = len(windows_msgs)
    for w_i, msgs in enumerate(windows_msgs):
        r_out = _candidate_row(msgs)
        if total_w > 1:
            r_out["chunk_index"] = w_i
            r_out["chunk_total"] = total_w
            if base_id:
                r_out["id"] = f"{base_id}__chunk{w_i + 1}of{total_w}"
        out_rows.append(r_out)
    return out_rows


def _write_lines_atomic(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def prepare_dataset(
    input_jsonls: list[str | Path],
    *,
    output_dir: str | Path,
    name: str,
    anchors_jsonl: str | Path | None = None,
    max_seq_len: int = 262_144,
    chunk_tokens: int = 240_000,
    val_ratio: float = 0.10,
    seed: int = 42,
    holdout_groups: set[str] | list[str] | None = None,
    model_dir: str | Path | None = None,
    model_name: str = DEFAULT_PREPARE_MODEL,
    thinking_mode: str = "thinking",
    train_on: str = "all-assistant",
    overlong: str = "error",
    allow_private_ips: bool = False,
    allow_secrets: bool = False,
    tokenize: bool = False,
) -> dict[str, Any]:
    """Chunk overlong trajectories at closed tool boundaries, split by group, audit, and write bundle."""
    if not input_jsonls:
        raise ValueError("at least one input_jsonl path is required")
    if not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"invalid dataset name {name!r}")
    if max_seq_len < 64:
        raise ValueError(f"max_seq_len must be >= 64, got {max_seq_len}")
    if chunk_tokens < 64:
        raise ValueError(f"chunk_tokens must be >= 64, got {chunk_tokens}")
    if chunk_tokens > max_seq_len:
        raise ValueError(f"chunk_tokens ({chunk_tokens}) must be <= max_seq_len ({max_seq_len})")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if overlong not in ("error", "skip"):
        raise ValueError(f"overlong must be 'error' or 'skip', got {overlong!r}")

    chat_counter, _ = _build_chat_token_counter(
        model_dir, thinking_mode=thinking_mode, train_on=train_on
    )
    holdouts = {str(g).strip() for g in (holdout_groups or ()) if str(g).strip()}

    sources: list[tuple[Path, bool]] = [(Path(p), False) for p in input_jsonls]
    if anchors_jsonl is not None:
        sources.append((Path(anchors_jsonl), True))
    for sp, _ in sources:
        if not sp.is_file():
            raise FileNotFoundError(f"input JSONL not found: {sp}")

    raw_rows_read = 0
    excluded_holdout_rows = 0
    skipped_overlong_rows = 0
    chunked_source_rows = 0
    chunks_added = 0

    # Store compact serialized JSON lines (instead of nested Python dict trees) and unify canonical
    # content hashes across files so ungrouped cross-file duplicates always share one group.
    grouped: dict[str, dict[str, Any]] = {}
    canonical_sha_to_group: dict[str, str] = {}

    for src_path, is_anchor in sources:
        with src_path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                raw_rows_read += 1
                label = f"{src_path.name}:{line_no}"
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{label}: invalid JSON ({exc.msg})") from exc
                if not isinstance(row, dict) or "messages" not in row:
                    raise ValueError(f"{label}: expected chat JSONL object with 'messages'")

                norm_msgs, _ = canonicalize_chat_messages(row["messages"])
                c_sha = _canonical_chat_sha(norm_msgs, row.get("tools"))

                raw_grp = row.get("group")
                if raw_grp is not None and str(raw_grp).strip():
                    grp = str(raw_grp).strip()
                    canonical_sha_to_group.setdefault(c_sha, grp)
                elif c_sha in canonical_sha_to_group:
                    grp = canonical_sha_to_group[c_sha]
                else:
                    prefix = "anchor" if is_anchor else "row"
                    grp = f"{prefix}_{c_sha[:12]}"
                    canonical_sha_to_group[c_sha] = grp

                if grp in holdouts:
                    excluded_holdout_rows += 1
                    continue

                row_copy = dict(row)
                row_copy["group"] = grp
                if is_anchor and "category" not in row_copy:
                    row_copy["category"] = "anchor"

                try:
                    windows = chunk_conversation_at_tool_boundaries(
                        row_copy,
                        chunk_tokens=chunk_tokens,
                        train_on=train_on,
                        token_counter=chat_counter,
                        row_label=label,
                    )
                except OverlongWindowError:
                    if overlong == "skip":
                        skipped_overlong_rows += 1
                        continue
                    raise

                if len(windows) > 1:
                    chunked_source_rows += 1
                    chunks_added += len(windows) - 1

                stratum = str(
                    row_copy.get("category")
                    or row_copy.get("track")
                    or ("anchor" if is_anchor else "default")
                )
                bucket = grouped.setdefault(grp, {"stratum": stratum, "tokens": 0, "lines": []})
                for w_row in windows:
                    w_tok, _ = chat_counter(w_row)
                    if w_tok > max_seq_len:
                        if overlong == "skip":
                            skipped_overlong_rows += 1
                            continue
                        raise OverlongWindowError(
                            f"{label}: window length {w_tok} exceeds max_seq_len={max_seq_len}"
                        )
                    bucket["tokens"] += w_tok
                    bucket["lines"].append(json.dumps(w_row, ensure_ascii=False))

    grouped = {g: b for g, b in grouped.items() if b["lines"]}
    if not grouped:
        raise ValueError("no rows remaining after holdout filtering and chunking")

    by_stratum: dict[str, list[str]] = {}
    for grp, info in sorted(grouped.items()):
        by_stratum.setdefault(info["stratum"], []).append(grp)

    train_groups: list[str] = []
    val_groups: list[str] = []

    for stratum, g_list in sorted(by_stratum.items()):
        ordered = list(g_list)
        rng = random.Random(f"{seed}:{stratum}")
        rng.shuffle(ordered)
        if val_ratio <= 0.0 or len(ordered) < 2:
            train_groups.extend(ordered)
            continue

        stratum_tokens = sum(grouped[g]["tokens"] for g in ordered)
        target_val_tok = val_ratio * stratum_tokens
        picked_val: list[str] = []
        picked_tok = 0
        for g in ordered:
            if len(picked_val) >= len(ordered) - 1:
                break
            g_tok = grouped[g]["tokens"]
            if picked_tok + g_tok <= target_val_tok * 1.25 and picked_tok < target_val_tok:
                picked_val.append(g)
                picked_tok += g_tok
        if not picked_val:
            # Every group alone exceeded `1.25 * target_val_tok`; pick the single group closest
            # to `target_val_tok` (breaking ties toward smaller token count so train keeps majority).
            best_g = min(
                ordered,
                key=lambda g: (abs(grouped[g]["tokens"] - target_val_tok), grouped[g]["tokens"]),
            )
            picked_val = [best_g]
        picked_set = set(picked_val)
        val_groups.extend(picked_val)
        train_groups.extend(g for g in ordered if g not in picked_set)

    assert set(train_groups).isdisjoint(set(val_groups)), "internal error: group overlap"

    train_lines = [ln for g in sorted(train_groups) for ln in grouped[g]["lines"]]
    random.Random(seed).shuffle(train_lines)
    val_lines = [ln for g in sorted(val_groups) for ln in grouped[g]["lines"]]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"{name}.train.jsonl"
    val_path = out_dir / f"{name}.val.jsonl"
    report_path = out_dir / f"{name}.report.json"

    _write_lines_atomic(train_path, train_lines)
    _write_lines_atomic(val_path, val_lines)

    audit = check_dataset(
        train_path,
        val_path if val_lines else None,
        max_seq_len=max_seq_len,
        model_dir=model_dir,
        thinking_mode=thinking_mode,
        train_on=train_on,
        holdout_groups=holdouts,
        allow_private_ips=allow_private_ips,
        allow_secrets=allow_secrets,
    )
    if audit["status"] != "PASS":
        first_errs = "; ".join(audit["errors"][:5])
        raise ValueError(f"prepared dataset failed check-dataset audit: {first_errs}")

    train_sp = audit["splits"]["train"]
    val_sp = audit["splits"].get("val") or {
        "rows": 0,
        "groups": 0,
        "total_tokens": 0,
        "loss_tokens": 0.0,
        "sha256": sha256_file(val_path),
    }

    tokenized_info: dict[str, Any] | None = None
    if tokenize:
        if model_dir is None:
            raise ValueError("--model-dir is required when --tokenize is set")
        tr_tok_path = out_dir / f"{name}.train.tokens.jsonl"
        va_tok_path = out_dir / f"{name}.val.tokens.jsonl"
        tr_tok_sum = tokenize_chat_jsonl(
            train_path,
            tr_tok_path,
            model_dir=model_dir,
            thinking_mode=thinking_mode,
            train_on=train_on,
            max_seq_len=max_seq_len,
            overlong="error",
        )
        tokenized_info = {"train": {**tr_tok_sum, "sha256": sha256_file(tr_tok_path)}}
        if val_lines:
            va_tok_sum = tokenize_chat_jsonl(
                val_path,
                va_tok_path,
                model_dir=model_dir,
                thinking_mode=thinking_mode,
                train_on=train_on,
                max_seq_len=max_seq_len,
                overlong="error",
            )
            tokenized_info["val"] = {**va_tok_sum, "sha256": sha256_file(va_tok_path)}
        elif va_tok_path.exists():
            va_tok_path.unlink()

    rendering_block = {
        "model": model_name,
        "renderer": DEFAULT_RENDERER,
        "renderer_class": "DeepseekV41Tokenizer",
        "tokenizer": "DeepseekV41Tokenizer",
        "thinking_mode": thinking_mode,
        "preserve_thinking": thinking_mode == "thinking",
        "accepts_effort": True,
        "has_extension_property": True,
        "train_on": train_on,
        "token_count_mode": audit["token_count_mode"],
    }
    report_payload: dict[str, Any] = {
        "dataset": name,
        "model": model_name,
        "renderer": DEFAULT_RENDERER,
        "max_len": max_seq_len,
        "chunk_tokens": chunk_tokens,
        "val_ratio": val_ratio,
        "seed": seed,
        "rendering": rendering_block,
        "files_sha256": {
            "train": train_sp["sha256"],
            "val": val_sp["sha256"],
        },
        "rows": {
            "train": len(train_lines),
            "val": len(val_lines),
        },
        "groups": {
            "train": len(train_groups),
            "val": len(val_groups),
            "overlap": 0,
            "excluded_holdout_rows": excluded_holdout_rows,
        },
        "chunking": {
            "raw_rows_read": raw_rows_read,
            "chunked_source_rows": chunked_source_rows,
            "chunks_added": chunks_added,
            "skipped_overlong_rows": skipped_overlong_rows,
        },
        "tokens_by_split": {
            "train": (
                tokenized_info["train"]["total_tokens"]
                if tokenized_info is not None
                else train_sp["total_tokens"]
            ),
            "val": (
                tokenized_info["val"]["total_tokens"]
                if (tokenized_info is not None and "val" in tokenized_info)
                else val_sp["total_tokens"]
            ),
        },
        "loss_tokens": {
            "train": (
                round(tokenized_info["train"]["loss_tokens"])
                if tokenized_info is not None
                else round(train_sp["loss_tokens"])
            ),
            "val": (
                round(tokenized_info["val"]["loss_tokens"])
                if (tokenized_info is not None and "val" in tokenized_info)
                else round(val_sp["loss_tokens"])
            ),
        },
        "estimated_runtime": audit["estimated_runtime"],
    }
    if tokenized_info is not None:
        report_payload["tokenized_files"] = tokenized_info

    tmp_rep = report_path.with_name(f".{report_path.name}.tmp.{os.getpid()}")
    tmp_rep.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_rep, report_path)
    return {
        "status": "OK",
        "report_path": str(report_path),
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        **report_payload,
    }
