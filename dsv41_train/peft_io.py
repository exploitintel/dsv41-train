"""Flat PEFT safetensors export/import, verified MXFP8 LoRA merge, and resumable training checkpoints."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .config import DeepSeekV41Config, TrainConfig
from .model import LoRAAdapter
from .quant import dequant_mxfp8_block32, ue8m0_to_float32


_TORCH_TO_SAFETENSORS_DTYPE = {
    "torch.bool": "BOOL",
    "torch.float64": "F64",
    "torch.float32": "F32",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.float8_e5m2": "F8_E5M2",
    "torch.float8_e8m0fnu": "F8_E8M0",
    "torch.int64": "I64",
    "torch.int32": "I32",
    "torch.int16": "I16",
    "torch.int8": "I8",
    "torch.uint8": "U8",
}

_FP8_E4M3_MAX = 448.0
_MXFP8_BLOCK_SIZE = 32


def _safetensors_tag_to_torch_dtype(tag: str) -> Any:
    import torch

    e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    mapping = {
        "BOOL": torch.bool,
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "F8_E8M0": e8m0,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
    }
    if tag not in mapping:
        raise ValueError(f"unsupported safetensors dtype tag: {tag!r}")
    return mapping[tag]


def save_safetensors_file(
    tensors: dict[str, Any],
    path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
    dtype_tags: dict[str, str] | None = None,
) -> None:
    """Write a standard `.safetensors` file atomically without requiring the optional `safetensors` package."""
    import torch

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    raw_chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        t = tensors[key].detach().cpu().contiguous()
        dtype_key = str(t.dtype)
        tag = (dtype_tags or {}).get(key) or _TORCH_TO_SAFETENSORS_DTYPE.get(dtype_key)
        if tag is None:
            raise ValueError(f"unsupported tensor dtype for safetensors export: {t.dtype} ({key})")
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[key] = {
            "dtype": tag,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        raw_chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in raw_chunks:
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def load_safetensors_file(path: str | Path) -> dict[str, Any]:
    """Read a `.safetensors` file into CPU PyTorch tensors without requiring `safetensors` package."""
    import torch

    p = Path(path)
    with open(p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        out: dict[str, Any] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = _safetensors_tag_to_torch_dtype(meta["dtype"])
            shape = tuple(int(x) for x in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            f.seek(data_start + start)
            nbytes = end - start
            if nbytes == 0:
                out[k] = torch.empty(shape, dtype=dt)
            else:
                buf = bytearray(f.read(nbytes))
                raw = torch.frombuffer(buf, dtype=torch.uint8)
                out[k] = raw.view(dt).reshape(shape).clone()
        return out


def _read_safetensors_raw_entries(
    path: str | Path,
) -> tuple[dict[str, str] | None, dict[str, tuple[str, tuple[int, ...], bytes]]]:
    """Read a `.safetensors` file preserving exact dtype tags and raw payload bytes per tensor."""
    p = Path(path)
    with open(p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        metadata = hdr.get("__metadata__")
        entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            tag = str(meta["dtype"])
            shape = tuple(int(x) for x in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            f.seek(data_start + start)
            entries[k] = (tag, shape, f.read(end - start))
        return metadata, entries


def _write_safetensors_raw_entries(
    entries: dict[str, tuple[str, tuple[int, ...], bytes]],
    path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    raw_chunks: list[bytes] = []
    offset = 0
    for key in sorted(entries.keys()):
        tag, shape, raw = entries[key]
        header[key] = {
            "dtype": tag,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        raw_chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in raw_chunks:
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def _tensor_from_raw(tag: str, shape: tuple[int, ...], raw: bytes) -> Any:
    import torch

    dt = _safetensors_tag_to_torch_dtype(tag)
    if len(raw) == 0:
        return torch.empty(shape, dtype=dt)
    buf = bytearray(raw)
    return torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape).clone()


def _raw_from_tensor(t: Any) -> bytes:
    import torch

    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def encode_ue8m0_scale(block_amax: Any) -> tuple[Any, Any]:
    """Encode per-block `amax` to ceiling UE8M0 uint8 exponents and exact decoded float32 scales."""
    import torch

    amax = block_amax.to(torch.float32)
    if not torch.isfinite(amax).all():
        raise ValueError("non-finite weight values encountered during MXFP8 requantization")
    raw = amax / _FP8_E4M3_MAX
    pos = raw > 0.0
    safe_raw = torch.where(pos, raw.clamp(min=2.0**-127, max=2.0**127), torch.ones_like(raw))
    exp_int = torch.ceil(torch.log2(safe_raw)).to(torch.int32)
    e = torch.where(pos, (exp_int + 127).clamp(0, 254), torch.zeros_like(exp_int)).to(torch.uint8)
    decoded = ue8m0_to_float32(e)
    overflow = (amax > decoded * _FP8_E4M3_MAX) & (e < 254)
    if bool(overflow.any().item()):
        e = torch.where(overflow, (e.to(torch.int32) + 1).to(torch.uint8), e)
        decoded = ue8m0_to_float32(e)
    return e, decoded


def requantize_mxfp8_block32(merged32: Any, *, scale_tag: str = "F8_E8M0") -> tuple[Any, Any, float]:
    """Requantize 2D FP32 weights to `float8_e4m3fn` + encoded UE8M0 (or float) 32x32 block scales."""
    import torch

    if merged32.ndim != 2:
        raise ValueError(f"expected 2D tensor for MXFP8 requantization, got {tuple(merged32.shape)}")
    rows, cols = merged32.shape
    sr = math.ceil(rows / _MXFP8_BLOCK_SIZE)
    sc = math.ceil(cols / _MXFP8_BLOCK_SIZE)
    pad_r = sr * _MXFP8_BLOCK_SIZE - rows
    pad_c = sc * _MXFP8_BLOCK_SIZE - cols
    if pad_r or pad_c:
        padded = torch.nn.functional.pad(merged32, (0, pad_c, 0, pad_r), value=0.0)
    else:
        padded = merged32
    block_amax = padded.abs().reshape(sr, _MXFP8_BLOCK_SIZE, sc, _MXFP8_BLOCK_SIZE).amax(dim=(1, 3))
    if not torch.isfinite(block_amax).all():
        raise ValueError("non-finite weight values encountered during MXFP8 requantization")

    if scale_tag in ("F8_E8M0", "U8"):
        scale_u8, final_scale_f32 = encode_ue8m0_scale(block_amax)
        out_scale = scale_u8
    else:
        dt = _safetensors_tag_to_torch_dtype(scale_tag)
        min_scale = max(1e-12, float(torch.finfo(dt).tiny))
        out_scale = (block_amax / _FP8_E4M3_MAX).clamp(min=min_scale).to(dt)
        final_scale_f32 = out_scale.to(torch.float32)

    expanded = (
        final_scale_f32.repeat_interleave(_MXFP8_BLOCK_SIZE, dim=0)[:rows]
        .repeat_interleave(_MXFP8_BLOCK_SIZE, dim=1)[:, :cols]
    )
    merged_fp8 = (merged32 / expanded).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return merged_fp8, out_scale, float(final_scale_f32.mean().item())


def map_peft_adapter_keys(adapter_keys: list[str]) -> dict[str, str]:
    """Map flat PEFT adapter keys (`*.lora_{A,B}.weight`) to 1017 base weight keys."""
    seen: dict[str, set[str]] = {}
    for k in adapter_keys:
        if k.endswith(".lora_A.weight"):
            mod, side = k[: -len(".lora_A.weight")], "A"
        elif k.endswith(".lora_B.weight"):
            mod, side = k[: -len(".lora_B.weight")], "B"
        else:
            raise ValueError(f"unexpected adapter tensor key: {k!r}")
        seen.setdefault(mod, set()).add(side)

    targets: dict[str, str] = {}
    for mod, sides in sorted(seen.items()):
        if sides != {"A", "B"}:
            raise ValueError(f"incomplete LoRA pair for {mod!r}: found sides {sorted(sides)}")
        if mod.endswith(".self_attn.wq_a") or mod.endswith(".self_attn.wkv") or mod.endswith(".self_attn.wo_b"):
            layer = mod.split(".layers.")[1].split(".")[0]
            proj = mod.rsplit(".", 1)[1]
            targets[f"layers.{layer}.attn.{proj}.weight"] = mod
        elif mod == "base_model.model.model.lm_head":
            targets["head.weight"] = mod
        else:
            raise ValueError(f"unmapped adapter module: {mod!r}")
    return targets


def resolve_mxfp8_scale_key(weight_key: str, weight_map: dict[str, str]) -> str | None:
    """Resolve the companion MXFP8 scale key for `weight_key` through the model manifest."""
    candidates: list[str] = []
    if weight_key.endswith(".weight"):
        stem_scale = weight_key[: -len(".weight")] + ".scale"
        if stem_scale in weight_map:
            candidates.append(stem_scale)
    dot_scale = weight_key + ".scale"
    if dot_scale in weight_map and dot_scale not in candidates:
        candidates.append(dot_scale)
    if len(candidates) > 1:
        raise ValueError(f"ambiguous companion scale keys for {weight_key!r}: {candidates}")
    return candidates[0] if candidates else None


def merge_peft_adapter(
    base_dir: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    only_shard: str | None = None,
) -> dict[str, Any]:
    """Merge a flat PEFT adapter onto a DeepSeek-V4.1-Flash-1017 checkpoint with verified MXFP8 math."""
    import torch

    base = Path(base_dir)
    adir = Path(adapter_dir)
    dst_root = Path(out_dir)
    if base.resolve() == dst_root.resolve():
        raise ValueError(f"refusing to merge in-place: output_dir {dst_root} equals base_dir {base}")

    cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if rank <= 0 or not math.isfinite(alpha):
        raise ValueError(f"invalid adapter_config.json: r={rank}, lora_alpha={alpha}")
    scaling = alpha / float(rank)

    adapter_tensors = load_safetensors_file(adir / "adapter_model.safetensors")
    targets = map_peft_adapter_keys(list(adapter_tensors.keys()))

    index_path = base / "model.safetensors.index.json"
    wm: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[tuple[str, str, str | None]]] = {}
    scale_owners: dict[str, str] = {}
    for w_key, mod in targets.items():
        if w_key not in wm:
            raise KeyError(f"target weight {w_key!r} missing from {index_path}")
        s_key = resolve_mxfp8_scale_key(w_key, wm)
        by_shard.setdefault(wm[w_key], []).append((w_key, mod, s_key))
        if s_key is not None:
            scale_owners[s_key] = wm[s_key]
            by_shard.setdefault(wm[s_key], [])

    shards_to_patch = [only_shard] if only_shard else sorted(by_shard.keys())
    pending_cross_scales: dict[str, dict[str, tuple[str, tuple[int, ...], bytes]]] = {}
    report: dict[str, Any] = {
        "base_dir": str(base),
        "adapter_dir": str(adir),
        "output_dir": str(dst_root),
        "r": rank,
        "lora_alpha": alpha,
        "scaling": scaling,
        "shards": {},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for shard in shards_to_patch:
        items = by_shard.get(shard, [])
        item_map = {w_key: (mod, s_key) for w_key, mod, s_key in items}
        meta, raw_entries = _read_safetensors_raw_entries(base / shard)
        out_entries: dict[str, tuple[str, tuple[int, ...], bytes]] = dict(raw_entries)
        cross_in = pending_cross_scales.pop(shard, {})
        for sk, sval in cross_in.items():
            out_entries[sk] = sval

        shard_report: list[dict[str, Any]] = []
        for w_key, (mod, s_key) in item_map.items():
            w_tag, w_shape, w_raw = raw_entries[w_key]
            w = _tensor_from_raw(w_tag, w_shape, w_raw)
            a_t = adapter_tensors[f"{mod}.lora_A.weight"].to(torch.float32)
            b_t = adapter_tensors[f"{mod}.lora_B.weight"].to(torch.float32)
            delta = scaling * (b_t @ a_t)
            if tuple(delta.shape) != tuple(w.shape):
                raise ValueError(f"{w_key}: delta {tuple(delta.shape)} vs weight {tuple(w.shape)}")

            if s_key is not None:
                s_shard = scale_owners[s_key]
                if s_shard == shard:
                    s_tag, s_shape, s_raw = raw_entries[s_key]
                else:
                    if only_shard:
                        raise RuntimeError(
                            f"cross-shard scale {s_key!r} lives in {s_shard!r}; cannot use only_shard"
                        )
                    _, other_entries = _read_safetensors_raw_entries(base / s_shard)
                    s_tag, s_shape, s_raw = other_entries[s_key]
                if s_tag in ("F8_E8M0", "U8"):
                    s_u8 = _tensor_from_raw("U8", s_shape, s_raw)
                    if bool((s_u8 == 255).any().item()):
                        raise ValueError(f"{s_key}: encountered NaN UE8M0 scale byte (0xFF)")
                    old_scale_mean = float(ue8m0_to_float32(s_u8).mean().item())
                    w32 = dequant_mxfp8_block32(w, s_u8)
                else:
                    s_f = _tensor_from_raw(s_tag, s_shape, s_raw).to(torch.float32)
                    if not torch.isfinite(s_f).all():
                        raise ValueError(f"{s_key}: encountered non-finite float scale")
                    old_scale_mean = float(s_f.mean().item())
                    rows, cols = w.shape
                    exp_sr = math.ceil(rows / _MXFP8_BLOCK_SIZE)
                    exp_sc = math.ceil(cols / _MXFP8_BLOCK_SIZE)
                    if tuple(s_f.shape) != (exp_sr, exp_sc):
                        raise ValueError(f"{w_key}: incompatible float scale shape {tuple(s_f.shape)}")
                    expanded = (
                        s_f.repeat_interleave(_MXFP8_BLOCK_SIZE, dim=0)[:rows]
                        .repeat_interleave(_MXFP8_BLOCK_SIZE, dim=1)[:, :cols]
                    )
                    w32 = w.to(torch.float32) * expanded

                merged32 = w32 + delta
                merged_fp8, new_scale, new_scale_mean = requantize_mxfp8_block32(merged32, scale_tag=s_tag)
                out_entries[w_key] = ("F8_E4M3", tuple(merged_fp8.shape), _raw_from_tensor(merged_fp8))
                scale_entry = (s_tag, tuple(new_scale.shape), _raw_from_tensor(new_scale))
                if s_shard == shard:
                    out_entries[s_key] = scale_entry
                else:
                    pending_cross_scales.setdefault(s_shard, {})[s_key] = scale_entry
                shard_report.append(
                    {
                        "tensor": w_key,
                        "scale_tensor": s_key,
                        "shape": list(w.shape),
                        "rel_delta": float(delta.norm().item()) / max(float(w32.norm().item()), 1e-12),
                        "old_scale_mean": old_scale_mean,
                        "new_scale_mean": new_scale_mean,
                    }
                )
            else:
                if w_tag == "F8_E4M3":
                    raise ValueError(f"FP8 tensor {w_key!r} has no companion scale in {index_path}")
                w32 = w.to(torch.float32)
                merged_out = (w32 + delta).to(w.dtype)
                out_entries[w_key] = (w_tag, tuple(merged_out.shape), _raw_from_tensor(merged_out))
                shard_report.append(
                    {
                        "tensor": w_key,
                        "scale_tensor": None,
                        "shape": list(w.shape),
                        "rel_delta": float(delta.norm().item()) / max(float(w32.norm().item()), 1e-12),
                    }
                )

        _write_safetensors_raw_entries(out_entries, dst_root / shard, metadata=meta)
        report["shards"][shard] = shard_report

    # Apply any remaining cross-shard scale updates whose shard sorted earlier.
    extra_patched: set[str] = set()
    for s_shard, updates in sorted(pending_cross_scales.items()):
        src_path = dst_root / s_shard if (dst_root / s_shard).is_file() else base / s_shard
        meta, raw_entries = _read_safetensors_raw_entries(src_path)
        raw_entries.update(updates)
        _write_safetensors_raw_entries(raw_entries, dst_root / s_shard, metadata=meta)
        extra_patched.add(s_shard)

    patched_shards = set(shards_to_patch) | extra_patched
    if not only_shard:
        for src in sorted(base.rglob("*")):
            if src.is_dir():
                continue
            rel = src.relative_to(base)
            if str(rel) in patched_shards:
                continue
            dst = dst_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report_path = dst_root / "MERGE_REPORT.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = report_path.with_name(f".{report_path.name}.tmp.{os.getpid()}")
    tmp_r.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_r, report_path)
    return report


def infer_base_model_name(
    model_dir: str | Path | None,
    default: str = "DeepSeek-V4.1-Flash-1214",
) -> str:
    """Resolve human-readable base checkpoint name, handling container `/model` bind mounts."""
    env_name = os.environ.get("DSV41_MODEL_NAME", "").strip()
    if env_name:
        return env_name
    if model_dir is not None:
        name = Path(model_dir).resolve().name
        if name and name not in {"model", "models", "checkpoint"}:
            return name
    return default


def build_peft_adapter_config(
    lora: LoRAAdapter,
    *,
    base_model_name: str = "DeepSeek-V4.1-Flash-1214",
) -> dict[str, Any]:
    """Build PEFT `adapter_config.json` matching `merge_ds1017_v3.py` and Tinker export."""
    target_modules: list[str] = []
    if any(k.endswith(".wq_a.weight") for k in lora.target_map):
        target_modules.extend(["wq_a", "wkv", "wo_b"])
    if "head.weight" in lora.target_map:
        target_modules.append("lm_head")
    return {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": lora.alpha,
        "lora_dropout": 0.0,
        "r": lora.rank,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }


def export_peft_adapter(
    lora: LoRAAdapter,
    out_dir: str | Path,
    *,
    rank: int = 0,
    base_model_name: str = "DeepSeek-V4.1-Flash-1214",
    metadata: dict[str, str] | None = None,
) -> Path:
    """Export flat PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`).

    Collective call when `lora.vp_world_size > 1`: all ranks must call so `head.weight.lora_B`
    is gathered across VP ranks; only rank 0 writes files atomically to `out_dir`.
    """
    state = lora.export_peft_state_dict()
    dst = Path(out_dir)
    if rank == 0:
        dst.mkdir(parents=True, exist_ok=True)
        cfg = build_peft_adapter_config(lora, base_model_name=base_model_name)
        cfg_tmp = dst / f".adapter_config.json.tmp.{os.getpid()}"
        with open(cfg_tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(cfg, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(cfg_tmp, dst / "adapter_config.json")
        save_safetensors_file(
            state,
            dst / "adapter_model.safetensors",
            metadata={"format": "pt", **(metadata or {})},
        )
    return dst


def save_training_checkpoint(
    ckpt_dir: str | Path,
    *,
    step: int,
    epoch: int,
    row_cursor: int,
    total_steps: int,
    lora: LoRAAdapter,
    master_params: list[Any],
    optim: Any,
    train_cfg: TrainConfig,
    rank: int,
    world_size: int,
    base_model_name: str = "DeepSeek-V4.1-Flash-1214",
    generation: str | None = None,
    applied_updates: int | None = None,
    warmup_steps: int | None = None,
    dataset_fingerprint: str | None = None,
    model_fingerprint: str | None = None,
    sync_before_publish: Callable[[bool], bool] | None = None,
) -> Path:
    """Save PEFT adapter + per-rank resumable FP32 master/AdamW state atomically.

    If `sync_before_publish` is provided, all ranks synchronize after writing their local
    `trainer_state_rank{rank}.pt` and PEFT adapter; `step.json` is only published if every
    rank succeeded, preventing mixed old/new checkpoint generations on partial failures.
    """
    import torch

    dst = Path(ckpt_dir)
    gen = generation or uuid.uuid4().hex
    write_ok = False
    write_exc: BaseException | None = None
    try:
        export_peft_adapter(
            lora,
            dst,
            rank=rank,
            base_model_name=base_model_name,
            metadata={"step": str(step), "epoch": str(epoch), "generation": gen},
        )

        dst.mkdir(parents=True, exist_ok=True)
        rank_state = {
            "rank": rank,
            "world_size": world_size,
            "step": step,
            "epoch": epoch,
            "row_cursor": row_cursor,
            "generation": gen,
            "master_params": [p.detach().cpu() for p in master_params],
            "optimizer_state_dict": optim.state_dict(),
        }
        state_path = dst / f"trainer_state_rank{rank}.pt"
        tmp_path = dst / f".trainer_state_rank{rank}.pt.tmp.r{rank}.{os.getpid()}"
        with open(tmp_path, "wb") as f:
            torch.save(rank_state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, state_path)
        write_ok = True
    except BaseException as exc:
        write_exc = exc

    if sync_before_publish is not None:
        all_ok = sync_before_publish(write_ok)
        if not all_ok:
            if write_exc is not None:
                raise write_exc
            raise RuntimeError(f"checkpoint save aborted on rank {rank}: another rank failed to write state")
    elif write_exc is not None:
        raise write_exc

    meta: dict[str, Any] = {
        "step": step,
        "epoch": epoch,
        "row_cursor": row_cursor,
        "total_steps": total_steps,
        "world_size": world_size,
        "generation": gen,
        "lora_rank": lora.rank,
        "lora_alpha": lora.alpha,
        "train_attn": train_cfg.train_attn,
        "train_unembed": train_cfg.train_unembed,
        "train_mlp": train_cfg.train_mlp,
        "batch_size": train_cfg.batch_size,
        "epochs": train_cfg.epochs,
        "max_seq_len": train_cfg.max_seq_len,
        "learning_rate": train_cfg.learning_rate,
        "lr_schedule": train_cfg.lr_schedule,
        "weight_decay": train_cfg.weight_decay,
        "beta1": train_cfg.beta1,
        "beta2": train_cfg.beta2,
        "adam_eps": train_cfg.adam_eps,
        "max_grad_norm": train_cfg.max_grad_norm,
        "loss_weighting": train_cfg.loss_weighting,
        "seed": train_cfg.seed,
    }
    if warmup_steps is not None:
        meta["warmup_steps"] = int(warmup_steps)
    if applied_updates is not None:
        meta["applied_updates"] = int(applied_updates)
    if dataset_fingerprint is not None:
        meta["dataset_fingerprint"] = dataset_fingerprint
    if model_fingerprint is not None:
        meta["model_fingerprint"] = model_fingerprint

    meta_tmp = dst / f".step.json.tmp.r{rank}.{os.getpid()}"
    with open(meta_tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(meta_tmp, dst / "step.json")

    return dst


def load_training_checkpoint(
    ckpt_dir: str | Path,
    *,
    lora: LoRAAdapter,
    master_params: list[Any],
    optim: Any,
    rank: int,
    world_size: int,
    device: Any,
    train_cfg: TrainConfig | None = None,
    warmup_steps: int | None = None,
    dataset_fingerprint: str | None = None,
    model_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Restore per-rank FP32 master weights, FP32 LoRA copies, and AdamW state from checkpoint."""
    import torch

    src = Path(ckpt_dir)
    meta_path = src / "step.json"
    state_path = src / f"trainer_state_rank{rank}.pt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"checkpoint metadata missing: {meta_path}")
    if not state_path.is_file():
        raise FileNotFoundError(
            f"per-rank trainer state missing: {state_path} (resume requires matching world_size={world_size})"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if int(meta["world_size"]) != world_size:
        raise ValueError(
            f"checkpoint world_size={meta['world_size']} != current world_size={world_size}"
        )
    if train_cfg is not None:
        mismatches: list[str] = []
        checks: list[tuple[str, Any, Any]] = [
            ("lora_rank", int(meta.get("lora_rank", train_cfg.lora_rank)), train_cfg.lora_rank),
            ("lora_alpha", float(meta.get("lora_alpha", train_cfg.lora_alpha)), float(train_cfg.lora_alpha)),
            ("train_attn", bool(meta.get("train_attn", train_cfg.train_attn)), train_cfg.train_attn),
            ("train_unembed", bool(meta.get("train_unembed", train_cfg.train_unembed)), train_cfg.train_unembed),
            ("train_mlp", bool(meta.get("train_mlp", train_cfg.train_mlp)), train_cfg.train_mlp),
            ("batch_size", int(meta.get("batch_size", train_cfg.batch_size)), train_cfg.batch_size),
            ("epochs", int(meta.get("epochs", train_cfg.epochs)), train_cfg.epochs),
            ("max_seq_len", int(meta.get("max_seq_len", train_cfg.max_seq_len)), train_cfg.max_seq_len),
            ("learning_rate", float(meta.get("learning_rate", train_cfg.learning_rate)), float(train_cfg.learning_rate)),
            ("lr_schedule", str(meta.get("lr_schedule", train_cfg.lr_schedule)), train_cfg.lr_schedule),
            ("weight_decay", float(meta.get("weight_decay", train_cfg.weight_decay)), float(train_cfg.weight_decay)),
            ("beta1", float(meta.get("beta1", train_cfg.beta1)), float(train_cfg.beta1)),
            ("beta2", float(meta.get("beta2", train_cfg.beta2)), float(train_cfg.beta2)),
            ("adam_eps", float(meta.get("adam_eps", train_cfg.adam_eps)), float(train_cfg.adam_eps)),
            ("max_grad_norm", float(meta.get("max_grad_norm", train_cfg.max_grad_norm)), float(train_cfg.max_grad_norm)),
            ("seed", int(meta.get("seed", train_cfg.seed)), train_cfg.seed),
            ("loss_weighting", str(meta.get("loss_weighting", "token")), train_cfg.loss_weighting),
        ]
        if warmup_steps is not None and "warmup_steps" in meta:
            checks.append(("warmup_steps", int(meta["warmup_steps"]), int(warmup_steps)))
        for k, saved_v, cur_v in checks:
            if isinstance(cur_v, float):
                if not math.isclose(float(saved_v), cur_v, rel_tol=1e-9, abs_tol=1e-12):
                    mismatches.append(f"{k}: ckpt={saved_v!r} != current={cur_v!r}")
            elif saved_v != cur_v:
                mismatches.append(f"{k}: ckpt={saved_v!r} != current={cur_v!r}")
        if mismatches:
            raise ValueError("resume hyperparameter mismatch: " + ", ".join(mismatches))

    if dataset_fingerprint is not None and "dataset_fingerprint" in meta:
        if str(meta["dataset_fingerprint"]) != str(dataset_fingerprint):
            raise ValueError(
                f"resume dataset fingerprint mismatch: ckpt={meta['dataset_fingerprint']!r} != current={dataset_fingerprint!r}"
            )
    if model_fingerprint is not None and "model_fingerprint" in meta:
        if str(meta["model_fingerprint"]) != str(model_fingerprint):
            raise ValueError(
                f"resume model fingerprint mismatch: ckpt={meta['model_fingerprint']!r} != current={model_fingerprint!r}"
            )

    rank_state = torch.load(state_path, map_location="cpu", weights_only=False)
    if int(rank_state.get("rank", -1)) != rank:
        raise ValueError(
            f"checkpoint state rank mismatch: {state_path} holds rank={rank_state.get('rank')}, expected rank={rank}"
        )
    if int(rank_state.get("world_size", -1)) != world_size:
        raise ValueError(
            f"checkpoint state world_size={rank_state.get('world_size')} != current world_size={world_size}"
        )
    if int(rank_state.get("step", -1)) != int(meta["step"]):
        raise ValueError(
            f"rank {rank} trainer_state step={rank_state.get('step')} != step.json step={meta['step']}"
        )
    meta_gen = meta.get("generation")
    state_gen = rank_state.get("generation")
    if (meta_gen is not None or state_gen is not None) and meta_gen != state_gen:
        raise ValueError(
            f"rank {rank} checkpoint generation mismatch: trainer_state={state_gen!r} != step.json={meta_gen!r}"
        )

    saved_masters = rank_state["master_params"]
    if len(saved_masters) != len(master_params):
        raise ValueError(
            f"checkpoint master_params len {len(saved_masters)} != current {len(master_params)}"
        )
    for idx, (mp, saved_p) in enumerate(zip(master_params, saved_masters)):
        if tuple(saved_p.shape) != tuple(mp.shape):
            raise ValueError(
                f"checkpoint master_params[{idx}] shape {tuple(saved_p.shape)} != expected {tuple(mp.shape)}"
            )

    with torch.no_grad():
        for mp, saved_p, lp in zip(master_params, saved_masters, lora.parameters()):
            mp.copy_(saved_p.to(device=device, dtype=mp.dtype))
            lp.copy_(mp.to(dtype=lp.dtype))

    # PyTorch AdamW.load_state_dict moves exp_avg/exp_avg_sq to param.device while keeping
    # scalar `step` on CPU (capturable=False) to avoid GPU->CPU .item() syncs every step.
    optim.load_state_dict(rank_state["optimizer_state_dict"])

    return meta
