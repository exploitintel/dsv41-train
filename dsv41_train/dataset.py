"""Drop-in dataset reader and offline smoke-test matching tinker-ai-skill's dataset contract."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

DEFAULT_MODEL_PREFIX = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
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
    """Parsed `<name>.report.json` produced by tinker-ai-skill / prepare_candidate.py."""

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
        if built.get("preserve_thinking") is not True:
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
        "p95": s[min(n - 1, int(0.95 * (n - 1)))],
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
        loss_tokens = 0
        for idx, row in enumerate(ds.iter_rows()):
            if "messages" not in row or not isinstance(row["messages"], list) or not row["messages"]:
                raise ValueError(f"{split} row {idx}: missing or empty 'messages'")
            if render_fn is not None:
                ids, weights = render_fn(row["messages"], row.get("tools") or [])
                if len(ids) != len(weights):
                    raise ValueError(f"{split} row {idx}: ids/weights length mismatch")
                if len(ids) > report.max_len:
                    raise ValueError(f"{split} row {idx}: {len(ids)} tokens > max_len {report.max_len}")
                row_loss = sum(1 for w in weights[1:] if w > 0)
                if row_loss == 0:
                    raise ValueError(f"{split} row {idx}: zero supervised target tokens")
                lengths.append(len(ids))
                total_tokens += len(ids)
                loss_tokens += row_loss

        info: dict[str, Any] = {
            "rows": rows,
            "batches": (rows + batch_size - 1) // batch_size if rows else 0,
        }
        if render_fn is not None:
            if split in reported_tokens and total_tokens != int(reported_tokens[split]):
                raise ValueError(
                    f"{split} token count mismatch: rendered {total_tokens}, "
                    f"report claims {reported_tokens[split]}"
                )
            if split in reported_loss and loss_tokens != int(reported_loss[split]):
                raise ValueError(
                    f"{split} loss_tokens mismatch: rendered {loss_tokens}, "
                    f"report claims {reported_loss[split]}"
                )
            info.update(
                {
                    "tokens": total_tokens,
                    "loss_tokens": loss_tokens,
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
