"""Streaming, rank-sharded safetensors loader for DeepSeek-V4.1-Flash-1017.

Streams only the tensors (and exact row slices for Engram and vocab-parallel head.weight)
owned by this rank into the destination device through a single reusable 64 MiB CPU
staging buffer, evicting each read chunk from Linux page cache immediately via
posix_fadvise(POSIX_FADV_DONTNEED). On GB10 unified memory this avoids the +22.9 GiB
transient host-copy + page-cache spike on the 11.45 GiB Engram shards.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DeepSeekV41Config, engram_on_disk_default
from .engram_disk import DiskRows
from .sharding import ShardPolicy, TensorPlacement, classify_tensor

# Byte width per logical element for supported safetensors dtype tags.
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "F64": 8,
}

_READ_CHUNK_BYTES = 8 << 20    # 8 MiB per unbuffered readinto syscall
_STREAM_STAGE_BYTES = 64 << 20  # 64 MiB reusable CPU staging buffer for CUDA streaming


@dataclass(frozen=True)
class SafetensorsEntry:
    dtype: str
    shape: tuple[int, ...]
    data_start: int  # relative to end of header
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start


def read_safetensors_header(path: str | Path) -> tuple[int, dict[str, SafetensorsEntry]]:
    """Parse a .safetensors header without mapping or reading any tensor payload."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"truncated safetensors JSON header in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    data_offset = 8 + header_len
    entries: dict[str, SafetensorsEntry] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        if start < 0 or end < start:
            raise ValueError(f"invalid data_offsets [{start}, {end}] for {key!r} in {path}")
        entries[key] = SafetensorsEntry(
            dtype=str(meta["dtype"]),
            shape=tuple(int(d) for d in meta["shape"]),
            data_start=start,
            data_end=end,
        )
    return data_offset, entries


def _torch_dtype_for(safetensors_dtype: str) -> Any:
    import torch

    mapping = {
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        # UE8M0 scales stay as raw uint8 bytes for TileLang/TileKernels compatibility.
        "F8_E8M0": torch.uint8,
        "I16": torch.int16,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I32": torch.int32,
        "F32": torch.float32,
        "I64": torch.int64,
        "F64": torch.float64,
        "BOOL": torch.bool,
    }
    if safetensors_dtype not in mapping:
        raise ValueError(f"unsupported safetensors dtype: {safetensors_dtype!r}")
    return mapping[safetensors_dtype]


def _fadvise(fd: int, offset: int, length: int, advice_name: str) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, advice_name):
        try:
            os.posix_fadvise(fd, offset, length, getattr(os, advice_name))
        except OSError:
            pass


def _read_exact_into(f: Any, file_offset: int, buf: memoryview) -> None:
    """Read len(buf) bytes from file_offset into buf in bounded unbuffered chunks."""
    f.seek(file_offset)
    pos = 0
    total = len(buf)
    while pos < total:
        chunk = buf[pos : min(total, pos + _READ_CHUNK_BYTES)]
        n = f.readinto(chunk)
        if not n:
            raise OSError(f"unexpected EOF at offset {file_offset + pos} (read {pos}/{total} bytes)")
        pos += n


def resolve_slice_layout(
    entry: SafetensorsEntry,
    *,
    row_start: int | None = None,
    row_end: int | None = None,
    pad_to_rows: int | None = None,
) -> tuple[tuple[int, ...], int, int, int]:
    """Validate entry byte bounds and return (out_shape, rel_byte_offset, live_bytes, live_rows).

    Pure-Python helper so slice math and header bounds are verifiable without PyTorch.
    """
    elem_bytes = _SAFETENSORS_DTYPE_BYTES.get(entry.dtype)
    if elem_bytes is None:
        raise ValueError(f"unknown byte width for dtype {entry.dtype!r}")

    total_elems = math.prod(entry.shape) if entry.shape else 1
    expected_total_bytes = total_elems * elem_bytes
    if expected_total_bytes != entry.nbytes:
        raise ValueError(
            f"entry byte-size mismatch: shape {entry.shape} x {entry.dtype} = "
            f"{expected_total_bytes} B, header says {entry.nbytes} B"
        )

    if row_start is None:
        if row_end is not None or pad_to_rows is not None:
            raise ValueError("row_end and pad_to_rows require row_start to be set")
        live_rows = entry.shape[0] if entry.shape else 1
        return entry.shape, 0, entry.nbytes, live_rows

    if not entry.shape:
        raise ValueError("cannot row-slice scalar tensor")
    global_rows = entry.shape[0]
    tail_shape = entry.shape[1:]
    row_elems = math.prod(tail_shape) if tail_shape else 1
    row_bytes = row_elems * elem_bytes
    if global_rows * row_bytes != entry.nbytes:
        raise ValueError(
            f"row-slice byte mismatch: {global_rows} x {row_bytes} != {entry.nbytes}"
        )

    if row_end is None:
        row_end = global_rows
    if not (0 <= row_start <= row_end <= global_rows):
        raise ValueError(f"invalid slice [{row_start}:{row_end}] for global_rows={global_rows}")
    actual_rows = row_end - row_start
    alloc_rows = actual_rows if pad_to_rows is None else pad_to_rows
    if alloc_rows < actual_rows:
        raise ValueError(f"pad_to_rows={alloc_rows} < actual_rows={actual_rows}")
    return (alloc_rows, *tail_shape), row_start * row_bytes, actual_rows * row_bytes, actual_rows


def read_tensor_slice_from_file(
    path: str | Path,
    data_offset: int,
    entry: SafetensorsEntry,
    *,
    row_start: int | None = None,
    row_end: int | None = None,
    pad_to_rows: int | None = None,
    device: str | Any = "cpu",
    file_obj: Any | None = None,
    stage_buf: Any | None = None,
) -> Any:
    """Stream a full tensor or contiguous dim-0 row slice into `device` with bounded staging."""
    import torch

    out_shape, rel_offset, live_bytes, actual_rows = resolve_slice_layout(
        entry, row_start=row_start, row_end=row_end, pad_to_rows=pad_to_rows
    )
    dtype = _torch_dtype_for(entry.dtype)
    target_device = torch.device(device)
    out = torch.empty(out_shape, dtype=dtype, device=target_device)

    # Zero trailing padded rows when pad_to_rows > actual_rows (last Engram rank).
    if row_start is not None and actual_rows < out_shape[0]:
        out[actual_rows:].zero_()

    if live_bytes == 0:
        return out

    file_start = data_offset + entry.data_start + rel_offset

    def _stream(fh: Any) -> None:
        fd = fh.fileno()
        if target_device.type == "cpu":
            dst_u8 = (
                out[:actual_rows].reshape(-1).view(torch.uint8)
                if row_start is not None
                else out.reshape(-1).view(torch.uint8)
            )
            raw = memoryview(dst_u8.numpy()).cast("B")
            if len(raw) != live_bytes:
                raise ValueError(f"allocated byte mismatch: {len(raw)} != {live_bytes}")
            pos = 0
            while pos < live_bytes:
                n = min(_STREAM_STAGE_BYTES, live_bytes - pos)
                _read_exact_into(fh, file_start + pos, raw[pos : pos + n])
                _fadvise(fd, file_start + pos, n, "POSIX_FADV_DONTNEED")
                pos += n
            return

        # Stream into GPU destination via bounded CPU staging buffer (never allocates 2x Engram).
        dst_u8 = (
            out[:actual_rows].reshape(-1).view(torch.uint8)
            if row_start is not None
            else out.reshape(-1).view(torch.uint8)
        )
        buf = stage_buf
        if buf is None:
            buf = torch.empty((min(live_bytes, _STREAM_STAGE_BYTES),), dtype=torch.uint8, device="cpu")
        cap = buf.numel()
        pos = 0
        while pos < live_bytes:
            n = min(cap, live_bytes - pos)
            chunk_cpu = buf[:n]
            raw = memoryview(chunk_cpu.numpy()).cast("B")
            _read_exact_into(fh, file_start + pos, raw)
            dst_u8[pos : pos + n].copy_(chunk_cpu, non_blocking=False)
            _fadvise(fd, file_start + pos, n, "POSIX_FADV_DONTNEED")
            pos += n

    if file_obj is not None:
        _stream(file_obj)
    else:
        with open(path, "rb", buffering=0) as fh:
            _fadvise(fh.fileno(), 0, 0, "POSIX_FADV_RANDOM")
            _stream(fh)
    return out


def read_meminfo_gib() -> dict[str, float]:
    """Read Linux /proc/meminfo MemTotal and MemAvailable in GiB (empty on non-Linux)."""
    p = Path("/proc/meminfo")
    if not p.is_file():
        return {}
    out: dict[str, float] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:", "SwapTotal:")):
            parts = line.split()
            key = parts[0].rstrip(":")
            out[key] = int(parts[1]) / (1024.0 * 1024.0)
    return out


def read_pswpin() -> int | None:
    """Read cumulative host swap-in page count from Linux /proc/vmstat (None on non-Linux)."""
    p = Path("/proc/vmstat")
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("pswpin "):
            return int(line.split()[1])
    return None


def read_pswpout() -> int | None:
    """Read cumulative host swap-out page count from Linux /proc/vmstat (None on non-Linux)."""
    p = Path("/proc/vmstat")
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("pswpout "):
            return int(line.split()[1])
    return None


def read_cgroup_swap_bytes() -> int | None:
    """Read this container's cgroup v2 current swap usage in bytes (None if unavailable)."""
    p = Path("/sys/fs/cgroup/memory.swap.current")
    if not p.is_file():
        return None
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class LoadPlan:
    rank: int
    world_size: int
    by_shard: dict[str, list[TensorPlacement]]
    policy_counts: dict[str, int]
    total_index_keys: int

    @property
    def loaded_keys(self) -> int:
        return sum(len(items) for items in self.by_shard.values())


def build_load_plan(
    model_dir: str | Path,
    rank: int,
    world_size: int,
    cfg: DeepSeekV41Config,
) -> LoadPlan:
    """Build the exact per-shard load plan for one rank from model.safetensors.index.json."""
    cfg.validate_ep_alignment(world_size)
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    by_shard: dict[str, list[TensorPlacement]] = {}
    counts: Counter[str] = Counter()
    for key, shard in weight_map.items():
        placement = classify_tensor(key, rank, world_size, cfg)
        counts[placement.policy.value] += 1
        if placement.policy is not ShardPolicy.SKIP:
            by_shard.setdefault(shard, []).append(placement)
    for shard in by_shard:
        by_shard[shard].sort(key=lambda p: p.key)
    return LoadPlan(
        rank=rank,
        world_size=world_size,
        by_shard=dict(sorted(by_shard.items())),
        policy_counts=dict(sorted(counts.items())),
        total_index_keys=len(weight_map),
    )


@dataclass
class LoadedShardState:
    """Container holding all tensors owned by one rank plus load telemetry."""

    tensors: dict[str, Any]
    bytes_by_policy: dict[str, int]
    elapsed_s: float
    mem_before_gib: dict[str, float]
    mem_after_gib: dict[str, float]
    pswpin_delta: int | None
    cuda_allocated_gib: float
    cuda_reserved_gib: float
    pswpout_delta: int | None = None
    cgroup_swap_bytes: int | None = None

    @property
    def total_bytes(self) -> int:
        return sum(self.bytes_by_policy.values())

    @property
    def total_gib(self) -> float:
        return self.total_bytes / float(1 << 30)

    def summary(self) -> dict[str, Any]:
        return {
            "tensors_loaded": len(self.tensors),
            "total_gib": round(self.total_gib, 3),
            "gib_by_policy": {k: round(v / float(1 << 30), 3) for k, v in sorted(self.bytes_by_policy.items())},
            "elapsed_s": round(self.elapsed_s, 2),
            "mem_avail_before_gib": round(self.mem_before_gib.get("MemAvailable", -1.0), 2),
            "mem_avail_after_gib": round(self.mem_after_gib.get("MemAvailable", -1.0), 2),
            "pswpin_delta": self.pswpin_delta,
            "pswpout_delta": self.pswpout_delta,
            "cgroup_swap_bytes": self.cgroup_swap_bytes,
            "cuda_allocated_gib": round(self.cuda_allocated_gib, 3),
            "cuda_reserved_gib": round(self.cuda_reserved_gib, 3),
        }


def load_rank_weights(
    model_dir: str | Path,
    rank: int,
    world_size: int,
    cfg: DeepSeekV41Config,
    *,
    device: str = "cuda",
    engram_device: str | None = None,
    engram_on_disk: bool | None = None,
) -> LoadedShardState:
    """Stream-load all tensors owned by `rank` directly into `device` without BF16 upcasting."""
    import torch

    model_dir = Path(model_dir)
    plan = build_load_plan(model_dir, rank, world_size, cfg)
    target_device = torch.device(device)
    engram_dev = torch.device(engram_device or device)
    if engram_on_disk is None:
        engram_on_disk = engram_on_disk_default()

    mem_before = read_meminfo_gib()
    pswpin_before = read_pswpin()
    pswpout_before = read_pswpout()
    t0 = time.monotonic()

    tensors: dict[str, Any] = {}
    bytes_by_policy: Counter[str] = Counter()
    needs_stage = target_device.type != "cpu" or engram_dev.type != "cpu"
    stage_buf = (
        torch.empty((_STREAM_STAGE_BYTES,), dtype=torch.uint8, device="cpu")
        if needs_stage
        else None
    )

    for shard_name, placements in plan.by_shard.items():
        shard_path = model_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing shard file: {shard_path}")
        data_offset, entries = read_safetensors_header(shard_path)
        # Sort by file offset for sequential NVMe reads inside each shard.
        ordered = sorted(placements, key=lambda p: entries[p.key].data_start)
        with open(shard_path, "rb", buffering=0) as fh:
            _fadvise(fh.fileno(), 0, 0, "POSIX_FADV_RANDOM")
            file_size = os.fstat(fh.fileno()).st_size
            for p in ordered:
                entry = entries[p.key]
                if engram_on_disk and p.policy is ShardPolicy.ENGRAM_ROW_SHARD:
                    resolve_slice_layout(
                        entry, row_start=p.row_start, row_end=p.row_end, pad_to_rows=p.pad_to_rows
                    )
                    if len(entry.shape) != 2:
                        raise ValueError(
                            f"DiskRows expects 2D Engram tensor for {p.key}, got shape {entry.shape}"
                        )
                    want_dtypes = ("F8_E4M3",) if p.key.endswith(".weight") else ("F8_E8M0", "U8")
                    if entry.dtype not in want_dtypes:
                        raise ValueError(
                            f"unexpected Engram dtype {entry.dtype!r} for {p.key} (expected {want_dtypes})"
                        )
                    if file_size < data_offset + entry.data_end:
                        raise OSError(
                            f"truncated Engram shard {shard_path}: size {file_size} < {data_offset + entry.data_end}"
                        )
                    tensors[p.key] = DiskRows(
                        shard_path, data_offset + entry.data_start, entry.shape, engram_dev
                    )
                    continue
                dst_dev = engram_dev if p.policy is ShardPolicy.ENGRAM_ROW_SHARD else target_device
                tensor = read_tensor_slice_from_file(
                    shard_path,
                    data_offset,
                    entry,
                    row_start=p.row_start,
                    row_end=p.row_end,
                    pad_to_rows=p.pad_to_rows,
                    device=dst_dev,
                    file_obj=fh,
                    stage_buf=stage_buf,
                )
                tensors[p.key] = tensor
                bytes_by_policy[p.policy.value] += tensor.numel() * tensor.element_size()
            _fadvise(fh.fileno(), 0, 0, "POSIX_FADV_DONTNEED")

    del stage_buf

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        cuda_alloc = torch.cuda.memory_allocated(target_device) / float(1 << 30)
        cuda_res = torch.cuda.memory_reserved(target_device) / float(1 << 30)
    else:
        cuda_alloc = 0.0
        cuda_res = 0.0

    elapsed = time.monotonic() - t0
    mem_after = read_meminfo_gib()
    pswpin_after = read_pswpin()
    pswpout_after = read_pswpout()
    pswpin_delta = None if (pswpin_before is None or pswpin_after is None) else (pswpin_after - pswpin_before)
    pswpout_delta = None if (pswpout_before is None or pswpout_after is None) else (pswpout_after - pswpout_before)
    cgroup_swap = read_cgroup_swap_bytes()

    return LoadedShardState(
        tensors=tensors,
        bytes_by_policy=dict(bytes_by_policy),
        elapsed_s=elapsed,
        mem_before_gib=mem_before,
        mem_after_gib=mem_after,
        pswpin_delta=pswpin_delta,
        pswpout_delta=pswpout_delta,
        cgroup_swap_bytes=cgroup_swap,
        cuda_allocated_gib=cuda_alloc,
        cuda_reserved_gib=cuda_res,
    )
