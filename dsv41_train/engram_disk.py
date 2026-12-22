"""Engram table rows read on demand from local NVMe instead of held in unified memory.

The two Engram tables take ~47.2 GiB/rank on 4 Sparks (~23.6 GiB/rank on 8 Sparks). Every node
already holds the full local checkpoint on NVMe, and a step only reads the unique rows touched by
this rank's local SP tokens. With `DSV41_ENGRAM_ON_DISK=1`, each rank reads its own local tokens'
Engram rows directly via `os.preadv` with `POSIX_FADV_RANDOM` + `POSIX_FADV_DONTNEED` (preventing
Linux page-cache bloat in unified memory), skipping both the sharded table allocation and the
cross-rank Engram `reduce_scatter` collective.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Any

READ_THREADS = 32
_ROWS_PER_TASK = 2_048
_NEUTRAL_SCALE = 127  # UE8M0 code for 1.0


def _advise(fd: int, advice: str) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, advice):
        try:
            os.posix_fadvise(fd, 0, 0, getattr(os, advice))
        except OSError:
            pass


def read_rows(
    path: str | Path,
    offset: int,
    row_bytes: int,
    rows: Sequence[int],
    out: memoryview,
    *,
    threads: int = READ_THREADS,
) -> None:
    """Read `rows` (each `row_bytes` wide, starting from byte `offset`) into `out` in order."""
    if offset < 0 or row_bytes <= 0:
        raise ValueError(f"offset >= 0 and row_bytes > 0 required (got offset={offset}, row_bytes={row_bytes})")
    if len(out) != len(rows) * row_bytes:
        raise ValueError(f"{len(out)} bytes do not hold {len(rows)} rows of {row_bytes}")
    if not rows:
        return
    if any(r < 0 for r in rows):
        raise ValueError("read_rows requires non-negative row indices")
    fd = os.open(path, os.O_RDONLY)
    try:
        # Scattered hash rows: disable kernel read-ahead so unused pages do not fill unified RAM.
        _advise(fd, "POSIX_FADV_RANDOM")

        def read(start: int) -> None:
            for index in range(start, min(len(rows), start + _ROWS_PER_TASK)):
                at, done = offset + rows[index] * row_bytes, 0
                while done < row_bytes:
                    into = out[index * row_bytes + done : (index + 1) * row_bytes]
                    got = os.preadv(fd, [into], at + done)
                    if got <= 0:
                        raise OSError(f"unexpected end of {path} at byte {at + done}")
                    done += got

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(read, range(0, len(rows), _ROWS_PER_TASK)))
        # Evict touched page-cache pages immediately so unified memory stays free for CUDA.
        _advise(fd, "POSIX_FADV_DONTNEED")
    finally:
        os.close(fd)


class DiskRows:
    """Lazy NVMe-backed checkpoint tensor replacing an in-memory Engram shard."""

    def __init__(self, path: str | Path, offset: int, shape: tuple[int, int], device: Any):
        self.path = Path(path)
        self.offset = int(offset)
        self.shape = (int(shape[0]), int(shape[1]))
        self.device = device
        self._ids: Any = None
        self._raw: Any = None
        self._fill: int | None = None

    def clear(self) -> None:
        """Release cached unique rows for the completed example."""
        self._ids = None
        self._raw = None
        self._fill = None

    def read(self, ids: Any, *, fill: int = 0) -> Any:
        """Read stored bytes of sorted unique row `ids`; negative IDs yield rows of `fill`."""
        import torch

        if getattr(ids, "ndim", 0) != 1:
            raise ValueError(f"DiskRows.read expects 1D row ids, got shape {tuple(getattr(ids, 'shape', ())) }")
        if ids.numel() > 1 and not bool((ids[1:] >= ids[:-1]).all().item()):
            raise ValueError("DiskRows.read expects ascending-sorted row ids")
        if self._ids is not None and self._fill == fill and torch.equal(ids, self._ids):
            return self._raw
        total, width = self.shape
        if ids.numel() and int(ids[-1]) >= total:
            raise IndexError(f"row {int(ids[-1])} is outside the {total} rows of {self.path.name}")
        self.clear()  # free previous example's buffer before allocating the next
        raw = torch.full((ids.numel(), width), fill, dtype=torch.uint8)
        padding = int((ids < 0).sum())
        view = (
            memoryview(raw[padding:].contiguous().numpy()).cast("B")
            if ids.numel() > padding
            else None
        )
        if view is not None:
            read_rows(self.path, self.offset, width, ids[padding:].tolist(), view)
        self._ids = ids.detach().clone()
        self._raw = raw
        self._fill = fill
        return raw


def clear_disk_engram_caches(weights: dict[str, Any]) -> None:
    """Clear per-example cached buffers across any `DiskRows` entries in `weights`."""
    for val in weights.values():
        if isinstance(val, DiskRows):
            val.clear()


def lookup_disk_engram_rows(
    hash_ids_full: Any,
    weight: DiskRows,
    scale: DiskRows,
    *,
    t_local: int,
    rank: int,
    chunk_local: int = 1_024,
) -> Any:
    """Return this rank's exact `[t_local, slots * dim]` BF16 Engram rows directly from NVMe."""
    import torch

    from .quant import ue8m0_to_float32

    slots, dim = hash_ids_full.shape[1], weight.shape[1]
    local = hash_ids_full[rank * t_local : (rank + 1) * t_local].to(
        device="cpu", dtype=torch.int64
    )
    if local.shape[0] < t_local:
        pad = torch.full((t_local - local.shape[0], slots), -1, dtype=torch.int64)
        local = torch.cat((local, pad), dim=0)
    ids, place = torch.unique(local, sorted=True, return_inverse=True)
    weight_rows = weight.read(ids)
    scale_rows = scale.read(ids, fill=_NEUTRAL_SCALE)

    out = torch.empty((t_local, slots * dim), dtype=torch.bfloat16, device=weight.device)
    for start in range(0, t_local, chunk_local):
        end = min(t_local, start + chunk_local)
        pick = place[start:end].reshape(-1)
        values = weight_rows[pick].to(weight.device).view(torch.float8_e4m3fn).to(torch.float32)
        scales = ue8m0_to_float32(scale_rows[pick].to(weight.device)).repeat_interleave(32, dim=-1)
        out[start:end] = (values * scales).to(torch.bfloat16).reshape(end - start, slots * dim)
    return out
