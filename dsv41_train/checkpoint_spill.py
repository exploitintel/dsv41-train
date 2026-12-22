"""Lossless NVMe spilling for segment checkpoint boundaries on unified-memory nodes.

At `243K - 256K` sequence length on 4 Sparks (`SP=4`, `T_local = 60,761..65,536`), keeping 10-40
segment boundary states (`[T_local, 4, 5120]` BF16 = `2.32 - 2.50 GiB` each) resident in unified
RAM consumes `23 - 100 GiB` for tensors that sit completely idle until their segment is popped in
reverse order during Phase 3 backward.

`SpilledBoundaryStore` streams inactive boundaries sequentially to an unlinked anonymous file on
real disk (never RAM-backed `tmpfs`) using a 1-worker background thread during forward (`os.pwrite`
+ `POSIX_FADV_DONTNEED`) and zero-overlap on-demand reads (`os.preadv` + `POSIX_FADV_DONTNEED` +
`os.ftruncate`) between backward layers so `0` host staging bytes compete with GPU sublayer peaks.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import uuid
from typing import Any

SPILL_DIR_ENV = "DSV41_SPILL_DIR"
_RAM_FS_TYPES = frozenset({"tmpfs", "ramfs", "devtmpfs"})


def _advise_range(fd: int, offset: int, length: int, advice: str) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, advice):
        try:
            os.posix_fadvise(fd, offset, length, getattr(os, advice))
        except OSError:
            pass


def _mount_fstype(path: Path, mounts_text: str | None = None) -> str | None:
    """Return Linux filesystem type for `path` from `/proc/mounts`, or `None` when unavailable."""
    if mounts_text is None:
        mounts_path = Path("/proc/mounts")
        if not mounts_path.is_file():
            return None
        try:
            mounts_text = mounts_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    target = str(path.resolve())
    best_mp = ""
    best_fs: str | None = None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = parts[1].replace("\\040", " ")
        fs = parts[2]
        if target == mp or mp == "/" or target.startswith(mp.rstrip("/") + "/"):
            if len(mp) >= len(best_mp):
                best_mp = mp
                best_fs = fs
    return best_fs


def is_ram_backed_dir(path: str | Path, mounts_text: str | None = None) -> bool:
    """True when `path` resolves onto a RAM-backed Linux mount (`tmpfs` / `ramfs`)."""
    fs = _mount_fstype(Path(path), mounts_text=mounts_text)
    return fs in _RAM_FS_TYPES if fs is not None else False


def resolve_spill_dir(
    explicit_dir: str | Path | None = None,
    *,
    allow_ram_fs: bool = False,
) -> Path:
    """Choose a writable non-tmpfs directory on NVMe/disk for boundary spilling."""
    env_dir = os.environ.get(SPILL_DIR_ENV, "").strip()
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))
    elif env_dir:
        candidates.append(Path(env_dir))
    else:
        candidates.extend(
            [
                Path("/runs"),
                Path("/cache"),
                Path("/var/tmp"),
                Path(tempfile.gettempdir()),
            ]
        )

    for base in candidates:
        try:
            if not base.exists():
                if explicit_dir is not None or env_dir:
                    base.mkdir(parents=True, exist_ok=True)
                else:
                    continue
            if not base.is_dir() or not os.access(base, os.W_OK | os.X_OK):
                continue
            if not allow_ram_fs and is_ram_backed_dir(base):
                if explicit_dir is not None or env_dir:
                    raise ValueError(
                        f"spill directory {base} is on RAM-backed tmpfs/ramfs; "
                        "point DSV41_SPILL_DIR to a real NVMe/disk directory"
                    )
                continue
            return base
        except OSError:
            if explicit_dir is not None or env_dir:
                raise
            continue

    raise RuntimeError(
        "unable to find a writable non-tmpfs spill directory; set DSV41_SPILL_DIR to a local NVMe path"
    )


def _pwrite_all(fd: int, data: memoryview, offset: int) -> None:
    total = len(data)
    done = 0
    while done < total:
        written = os.pwrite(fd, data[done:], offset + done)
        if written <= 0:
            raise OSError(f"short pwrite at offset {offset + done}")
        done += written


def _pread_all(fd: int, out: memoryview, offset: int) -> None:
    total = len(out)
    done = 0
    while done < total:
        got = os.preadv(fd, [out[done:]], offset + done)
        if got <= 0:
            raise OSError(f"unexpected EOF during pread at offset {offset + done}")
        done += got


class SpilledBoundaryStore:
    """Bit-exact segment-boundary store with 1-worker async forward write and zero-overlap backward pop."""

    def __init__(
        self,
        num_segments: int,
        *,
        enabled: bool,
        spill_dir: str | Path | None = None,
        allow_ram_fs: bool = False,
    ) -> None:
        if num_segments < 0:
            raise ValueError(f"num_segments must be >= 0, got {num_segments}")
        self.num_segments = int(num_segments)
        self.enabled = bool(enabled and num_segments > 1)
        self._explicit_dir = spill_dir
        self._allow_ram_fs = bool(allow_ram_fs)
        self._ram_slots: list[tuple[Any, Any] | None] = [None] * self.num_segments
        # Metadata per spilled slot: (offset, total_bytes, res_bytes, res_shape, res_dtype, pre_shape, pre_dtype)
        self._meta: list[tuple[int, int, int, tuple[int, ...], Any, tuple[int, ...], Any] | None] = [
            None
        ] * self.num_segments
        self._fd: int | None = None
        self._write_cursor = 0
        self._live_file_end = 0
        self._last_put_seg = -1
        self._pool: ThreadPoolExecutor | None = None
        self._write_fut: Future[None] | None = None

    def __enter__(self) -> SpilledBoundaryStore:
        if self.enabled:
            base = resolve_spill_dir(self._explicit_dir, allow_ram_fs=self._allow_ram_fs)
            tmp_name = base / f".dsv41-boundary-spill-{os.getpid()}-{uuid.uuid4().hex}.bin"
            fd = os.open(tmp_name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.unlink(tmp_name)
            except OSError:
                os.close(fd)
                raise
            self._fd = fd
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dsv41-spill")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Wait for any in-flight I/O, drop buffers, and close the unlinked file descriptor."""
        try:
            if self._write_fut is not None:
                try:
                    self._write_fut.result()
                except Exception:
                    pass
                self._write_fut = None
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
        finally:
            for i in range(len(self._ram_slots)):
                self._ram_slots[i] = None
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None

    def put(self, seg_idx: int, residual: Any, pre_mix: Any) -> None:
        """Record boundary `(residual, pre_mix)` for `seg_idx` during Phase 1 forward."""
        if seg_idx < 0 or seg_idx >= self.num_segments:
            raise IndexError(f"seg_idx={seg_idx} out of range [0, {self.num_segments})")
        if self._ram_slots[seg_idx] is not None or self._meta[seg_idx] is not None:
            raise ValueError(f"duplicate boundary put for seg_idx={seg_idx}")
        if seg_idx <= self._last_put_seg:
            raise ValueError(
                f"SpilledBoundaryStore requires ascending seg_idx puts (got {seg_idx} after {self._last_put_seg})"
            )
        self._last_put_seg = seg_idx

        # Keep top segment in RAM: Phase 3 pops `num_segments - 1` immediately after CE backward.
        if (not self.enabled) or seg_idx == self.num_segments - 1:
            self._ram_slots[seg_idx] = (residual.detach().clone(), pre_mix.detach().clone())
            return

        assert self._fd is not None and self._pool is not None
        # Bound host staging memory to at most 1 boundary at a time.
        if self._write_fut is not None:
            self._write_fut.result()
            self._write_fut = None

        import torch

        res_c = residual.detach().contiguous()
        pre_c = pre_mix.detach().contiguous()
        res_u8 = res_c.reshape(-1).view(torch.uint8).to(device="cpu", non_blocking=False, copy=True)
        pre_u8 = pre_c.reshape(-1).view(torch.uint8).to(device="cpu", non_blocking=False, copy=True)
        res_bytes = int(res_u8.numel())
        pre_bytes = int(pre_u8.numel())
        total_bytes = res_bytes + pre_bytes
        offset = self._write_cursor
        self._write_cursor += total_bytes
        self._live_file_end = self._write_cursor
        self._meta[seg_idx] = (
            offset,
            total_bytes,
            res_bytes,
            tuple(res_c.shape),
            res_c.dtype,
            tuple(pre_c.shape),
            pre_c.dtype,
        )
        fd = self._fd

        def _write_slot(r_buf: Any, p_buf: Any, off: int, r_len: int, tot_len: int) -> None:
            if r_len > 0:
                _pwrite_all(fd, memoryview(r_buf.numpy()).cast("B"), off)
            if tot_len > r_len:
                _pwrite_all(fd, memoryview(p_buf.numpy()).cast("B"), off + r_len)
            _advise_range(fd, off, tot_len, "POSIX_FADV_DONTNEED")

        self._write_fut = self._pool.submit(
            _write_slot, res_u8, pre_u8, offset, res_bytes, total_bytes
        )

    def start_backward_prefetch(self) -> None:
        """Flush final forward write and retire the writer thread before Phase 3 backward."""
        if not self.enabled:
            return
        if self._write_fut is not None:
            self._write_fut.result()
            self._write_fut = None
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def pop(self, seg_idx: int, *, device: Any) -> tuple[Any, Any]:
        """Pop boundary `(residual, pre_mix)` on `device` with zero persistent host buffer."""
        if seg_idx < 0 or seg_idx >= self.num_segments:
            raise IndexError(f"seg_idx={seg_idx} out of range [0, {self.num_segments})")

        if self._write_fut is not None:
            self._write_fut.result()
            self._write_fut = None

        ram_entry = self._ram_slots[seg_idx]
        if ram_entry is not None:
            self._ram_slots[seg_idx] = None
            return ram_entry

        meta = self._meta[seg_idx]
        if not self.enabled or meta is None or self._fd is None:
            raise RuntimeError(f"missing segment boundary for seg_idx={seg_idx}")

        import torch

        offset, total_bytes, res_bytes, res_shape, res_dtype, pre_shape, pre_dtype = meta
        pre_bytes = total_bytes - res_bytes
        fd = self._fd
        self._meta[seg_idx] = None

        r_raw = torch.empty((res_bytes,), dtype=torch.uint8)
        if res_bytes > 0:
            _pread_all(fd, memoryview(r_raw.numpy()).cast("B"), offset)
        r_dev = r_raw.view(res_dtype).reshape(res_shape).to(device=device, non_blocking=False)
        del r_raw

        p_raw = torch.empty((pre_bytes,), dtype=torch.uint8)
        if pre_bytes > 0:
            _pread_all(fd, memoryview(p_raw.numpy()).cast("B"), offset + res_bytes)
        p_dev = p_raw.view(pre_dtype).reshape(pre_shape).to(device=device, non_blocking=False)
        del p_raw

        if total_bytes > 0:
            _advise_range(fd, offset, total_bytes, "POSIX_FADV_DONTNEED")
            if offset + total_bytes == self._live_file_end:
                try:
                    os.ftruncate(fd, offset)
                    self._live_file_end = offset
                except OSError:
                    pass
        return r_dev, p_dev
