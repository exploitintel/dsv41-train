"""Engram rows read from NVMe equal rows gathered from in-memory sharded tables."""

from __future__ import annotations

from pathlib import Path
import random

import pytest

from dsv41_train.config import DeepSeekV41Config, TrainConfig, estimate_memory_gib
from dsv41_train.engram_disk import read_rows


def test_read_rows_returns_requested_rows_and_bounds_check(tmp_path: Path) -> None:
    path = tmp_path / "table"
    table = random.Random(0).randbytes(5_000 * 8)
    path.write_bytes(b"header" + table)
    rows = sorted(random.Random(1).sample(range(5_000), 4_500))
    out = bytearray(len(rows) * 8)
    read_rows(path, 6, 8, rows, memoryview(out), threads=4)
    assert bytes(out) == b"".join(table[r * 8 : (r + 1) * 8] for r in rows)
    with pytest.raises(OSError, match="unexpected end"):
        read_rows(path, 6, 8, [5_000], memoryview(bytearray(8)))


def test_disk_rows_match_in_memory_table_sp_and_non_sp(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from dsv41_train.engram_disk import DiskRows
    from dsv41_train.ops.engram import lookup_sharded_engram_rows, lookup_sharded_engram_rows_sp

    total, dim = 700, 256
    gen = torch.Generator().manual_seed(0)
    weight = torch.randint(0, 256, (total, dim), dtype=torch.uint8, generator=gen)
    weight[(weight & 0x7F) == 0x7F] = 0  # avoid E4M3 NaN bit pattern
    scale = torch.randint(120, 134, (total, dim // 32), dtype=torch.uint8, generator=gen)
    path = tmp_path / "tables"
    path.write_bytes(weight.numpy().tobytes() + scale.numpy().tobytes())
    on_disk = (
        DiskRows(path, 0, (total, dim), torch.device("cpu")),
        DiskRows(path, total * dim, (total, dim // 32), torch.device("cpu")),
    )
    hashes = torch.randint(0, total, (37, 24), dtype=torch.int64, generator=gen)
    for t_local, rank in ((37, 0), (10, 1), (10, 3)):
        kwargs = dict(
            t_local=t_local, shard_start=0, shard_end=total, rank=rank, world_size=4, chunk_local=8
        )
        want = lookup_sharded_engram_rows_sp(
            hashes, weight.view(torch.float8_e4m3fn), scale, **kwargs
        )
        for _ in range(2):
            assert torch.equal(lookup_sharded_engram_rows_sp(hashes, *on_disk, **kwargs), want)

    want_full = lookup_sharded_engram_rows(
        hashes, weight.view(torch.float8_e4m3fn), scale, shard_start=0, shard_end=total, world_size=1
    )
    assert torch.equal(
        lookup_sharded_engram_rows(
            hashes, *on_disk, shard_start=0, shard_end=total, world_size=1
        ),
        want_full,
    )
    on_disk[0].clear()
    on_disk[1].clear()
    # Verify post-clear() re-read from NVMe succeeds identically, and negative row IDs in read_rows fail.
    assert torch.equal(
        lookup_sharded_engram_rows(
            hashes, *on_disk, shard_start=0, shard_end=total, world_size=1
        ),
        want_full,
    )
    with pytest.raises(ValueError, match="non-negative"):
        read_rows(path, 0, 8, [-1], memoryview(bytearray(8)))


def test_memory_plan_with_engram_on_disk_at_64k_and_243k(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = DeepSeekV41Config()
    held = estimate_memory_gib(cfg, TrainConfig(world_size=4, engram_on_disk=False), seq_len=65_536)
    read = estimate_memory_gib(cfg, TrainConfig(world_size=4, engram_on_disk=True), seq_len=65_536)
    assert read.engram_gib == pytest.approx(2 * 16_384 * 24 * 264 / 2**30)
    assert held.total_gib - read.total_gib == pytest.approx(held.engram_gib - read.engram_gib)

    # At 243,042 and 262,144 tokens on 4 Sparks, auto NVMe boundary spilling + 1-layer segments
    # bring peak unified memory well under 112 GiB with >= 8 GiB headroom.
    est_243k = estimate_memory_gib(
        cfg, TrainConfig(world_size=4, engram_on_disk=True), seq_len=243_042
    )
    assert est_243k.fits is True
    assert est_243k.total_gib < 100.0
    assert est_243k.headroom_gib >= 12.0

    est_256k = estimate_memory_gib(
        cfg, TrainConfig(world_size=4, engram_on_disk=True), seq_len=262_144
    )
    assert est_256k.fits is True
    assert est_256k.headroom_gib >= 12.0

    monkeypatch.setenv("DSV41_ENGRAM_ON_DISK", "1")
    assert TrainConfig().engram_on_disk is True
