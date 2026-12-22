"""Four-node ring exchange delivers identical rows to `all_to_all_single`."""

from __future__ import annotations

import os
from pathlib import Path
import random

import pytest

from dsv41_train.ops.exchange import RING_ENV, RING_SIZE, ring_schedule, split_relay

RANKS = range(RING_SIZE)


def _counts(seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.choice((0, 0, 1, 2, 3, rng.randrange(40))) for _ in RANKS] for _ in RANKS]


def _simulate(counts: list[list[int]]) -> list[list[tuple[int, int, int]]]:
    held_left = [split_relay(counts[(r - 1) % RING_SIZE][(r + 1) % RING_SIZE])[0] for r in RANKS]
    held_right = [split_relay(counts[(r + 1) % RING_SIZE][(r - 1) % RING_SIZE])[1] for r in RANKS]
    buffers = [
        {
            "send": [(r, d, i) for d in RANKS for i in range(counts[r][d])],
            "recv": [None] * sum(counts[s][r] for s in RANKS),
            "held_from_left": [None] * held_left[r],
            "held_from_right": [None] * held_right[r],
        }
        for r in RANKS
    ]
    schedules = [
        ring_schedule(r, counts[r], [counts[s][r] for s in RANKS], held_left[r], held_right[r])
        for r in RANKS
    ]
    for round_index in range(2):
        wire = {}
        for r in RANKS:
            for leg in schedules[r][round_index]:
                assert leg.peer in ((r + 1) % RING_SIZE, (r - 1) % RING_SIZE)
                wire[r, leg.peer] = [
                    row for s in leg.sends for row in buffers[r][s.buffer][s.start : s.end]
                ]
        for r in RANKS:
            for leg in schedules[r][round_index]:
                message = wire[leg.peer, r]
                assert len(message) == sum(s.end - s.start for s in leg.receives)
                at = 0
                for s in leg.receives:
                    buffers[r][s.buffer][s.start : s.end] = message[at : at + s.end - s.start]
                    at += s.end - s.start
    for r in RANKS:
        at = sum(counts[s][r] for s in range(r))
        buffers[r]["recv"][at : at + counts[r][r]] = [(r, r, i) for i in range(counts[r][r])]
    return [b["recv"] for b in buffers]


@pytest.mark.parametrize("seed", range(30))
def test_ring_schedule_delivers_every_row_in_place(seed: int) -> None:
    counts = _counts(seed)
    got = _simulate(counts)
    for r in RANKS:
        assert got[r] == [(s, r, i) for s in RANKS for i in range(counts[s][r])]


def test_split_relay_and_invalid_size() -> None:
    assert [split_relay(n) for n in (0, 1, 6, 7)] == [(0, 0), (1, 0), (3, 3), (4, 3)]
    with pytest.raises(ValueError, match="needs 4 ranks"):
        ring_schedule(0, [1] * 8, [1] * 8, 0, 0)


def _worker(rank: int, init_file: str, seed: int) -> None:
    import torch
    import torch.distributed as dist

    from dsv41_train.ops.exchange import exchange_rows

    os.environ[RING_ENV] = "1"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=RING_SIZE
    )
    try:
        counts = _counts(seed)
        out = [counts[s][rank] for s in RANKS]
        rows = [
            [1000.0 * rank + 100.0 * d + i] * 3
            for d in RANKS
            for i in range(counts[rank][d])
        ]
        send = torch.tensor(rows, dtype=torch.float32).reshape(-1, 3)
        recv = torch.full((sum(out), 3), -1.0)
        exchange_rows(recv, send, output_split_sizes=out, input_split_sizes=counts[rank])
        want = [
            [1000.0 * s + 100.0 * rank + i] * 3
            for s in RANKS
            for i in range(counts[s][rank])
        ]
        assert torch.equal(recv, torch.tensor(want, dtype=torch.float32).reshape(-1, 3))

        # 1-D vector exchange (matching MoE dw_send_back)
        send_1d = send[:, 0].contiguous()
        recv_1d = torch.full((sum(out),), -1.0)
        exchange_rows(recv_1d, send_1d, output_split_sizes=out, input_split_sizes=counts[rank])
        assert torch.equal(recv_1d, torch.tensor(want, dtype=torch.float32).reshape(-1, 3)[:, 0])

        # Equal-split None sizes (matching Gate 0 fabric check)
        eq_send = torch.tensor(
            [[10.0 * rank + d] * 2 for d in RANKS for _ in range(3)], dtype=torch.float32
        )
        eq_recv = torch.full_like(eq_send, -1.0)
        exchange_rows(eq_recv, eq_send)
        eq_want = torch.tensor(
            [[10.0 * s + rank] * 2 for s in RANKS for _ in range(3)], dtype=torch.float32
        )
        assert torch.equal(eq_recv, eq_want)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("seed", (0, 1))
def test_four_gloo_processes_exchange_rows(seed: int, tmp_path: Path) -> None:
    mp = pytest.importorskip("torch.multiprocessing")
    mp.spawn(_worker, args=(str(tmp_path / "init"), seed), nprocs=RING_SIZE)
