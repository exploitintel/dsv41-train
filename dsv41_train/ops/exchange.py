"""Row exchange between ranks: `all_to_all_single`, or neighbor sends on a four-node ring.

Four nodes cabled as a ring have direct links between neighbors only, and NCCL cannot send
point-to-point between opposite ranks without a direct link, so `all_to_all_single` cannot run
there. `DSV41_RING_EXCHANGE=1` replaces it with two rounds of neighbor sends that deliver the
same rows to the same places:

1. each rank sends each neighbor its own rows, plus half of the rows for the opposite rank;
2. each rank passes the half it holds for its other neighbor on to it.

Half of the opposite rank's rows go each way round so both links carry equal load. Unset, every
call dispatches directly to `dist.all_to_all_single`.
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple

RING_ENV = "DSV41_RING_EXCHANGE"
RING_SIZE = 4


class Span(NamedTuple):
    """Rows `[start, end)` of a buffer: `send`, `recv`, or rows held for a neighbor."""

    buffer: str
    start: int
    end: int


class Leg(NamedTuple):
    """One round's traffic with one neighbor, each side in wire order."""

    peer: int
    sends: tuple[Span, ...]
    receives: tuple[Span, ...]


def ring_exchange_enabled() -> bool:
    return os.environ.get(RING_ENV, "0") == "1"


def split_relay(rows: int) -> tuple[int, int]:
    """How many of the opposite rank's rows go through the right and left neighbor."""
    right = (rows + 1) // 2
    return right, rows - right


def _offsets(splits: list[int]) -> list[int]:
    offsets, total = [], 0
    for rows in splits:
        offsets.append(total)
        total += rows
    return offsets


def _spans(*spans: Span) -> tuple[Span, ...]:
    return tuple(span for span in spans if span.end > span.start)


def ring_schedule(
    rank: int,
    input_splits: list[int],
    output_splits: list[int],
    held_from_left: int,
    held_from_right: int,
) -> tuple[tuple[Leg, Leg], tuple[Leg, Leg]]:
    """The two rounds of `(right, left)` legs for one rank of a four-node ring."""
    if len(input_splits) != RING_SIZE or len(output_splits) != RING_SIZE:
        raise ValueError(f"the ring exchange needs {RING_SIZE} ranks, got {len(input_splits)}")
    right, left, far = (rank + 1) % RING_SIZE, (rank - 1) % RING_SIZE, (rank + 2) % RING_SIZE
    send_at, recv_at = _offsets(input_splits), _offsets(output_splits)
    out_right, _ = split_relay(input_splits[far])
    in_left, _ = split_relay(output_splits[far])

    def own(buffer: str, at: list[int], splits: list[int], peer: int) -> Span:
        return Span(buffer, at[peer], at[peer] + splits[peer])

    first = (
        Leg(
            right,
            _spans(
                own("send", send_at, input_splits, right),
                Span("send", send_at[far], send_at[far] + out_right),
            ),
            _spans(
                own("recv", recv_at, output_splits, right),
                Span("held_from_right", 0, held_from_right),
            ),
        ),
        Leg(
            left,
            _spans(
                own("send", send_at, input_splits, left),
                Span("send", send_at[far] + out_right, send_at[far] + input_splits[far]),
            ),
            _spans(
                own("recv", recv_at, output_splits, left),
                Span("held_from_left", 0, held_from_left),
            ),
        ),
    )
    second = (
        Leg(
            right,
            _spans(Span("held_from_left", 0, held_from_left)),
            _spans(Span("recv", recv_at[far] + in_left, recv_at[far] + output_splits[far])),
        ),
        Leg(
            left,
            _spans(Span("held_from_right", 0, held_from_right)),
            _spans(Span("recv", recv_at[far], recv_at[far] + in_left)),
        ),
    )
    return first, second


def _run_leg_round(legs: tuple[Leg, Leg], buffers: dict[str, Any]) -> None:
    """Post both neighbors' sends and receives together and wait for them."""
    import torch
    import torch.distributed as dist

    ops, landings = [], []
    for leg in legs:
        if leg.sends:
            pieces = [buffers[s.buffer][s.start : s.end] for s in leg.sends]
            message = pieces[0].contiguous() if len(pieces) == 1 else torch.cat(pieces, dim=0)
            ops.append(dist.P2POp(dist.isend, message, leg.peer))
        if leg.receives:
            if len(leg.receives) == 1:
                span = leg.receives[0]
                landing = buffers[span.buffer][span.start : span.end]
            else:
                like = buffers["recv"]
                rows = sum(s.end - s.start for s in leg.receives)
                landing = torch.empty((rows, *like.shape[1:]), dtype=like.dtype, device=like.device)
                landings.append((landing, leg.receives))
            ops.append(dist.P2POp(dist.irecv, landing, leg.peer))
    if ops:
        for request in dist.batch_isend_irecv(ops):
            request.wait()
    for landing, spans in landings:
        at = 0
        for span in spans:
            rows = span.end - span.start
            buffers[span.buffer][span.start : span.end] = landing[at : at + rows]
            at += rows


def _held_rows(rank: int, far_rows: int, device: Any) -> tuple[int, int]:
    """Tell each neighbor how many rows it will hold, and learn the same from both."""
    import torch
    import torch.distributed as dist

    right, left = (rank + 1) % RING_SIZE, (rank - 1) % RING_SIZE
    r_cnt, l_cnt = split_relay(far_rows)
    to_right = torch.tensor([r_cnt], dtype=torch.int64, device=device)
    to_left = torch.tensor([l_cnt], dtype=torch.int64, device=device)
    from_right = torch.empty_like(to_right)
    from_left = torch.empty_like(to_left)
    requests = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, to_right, right),
            dist.P2POp(dist.irecv, from_right, right),
            dist.P2POp(dist.isend, to_left, left),
            dist.P2POp(dist.irecv, from_left, left),
        ]
    )
    for request in requests:
        request.wait()
    return int(from_left.item()), int(from_right.item())


def _ring_exchange(recv: Any, send: Any, output_splits: list[int], input_splits: list[int]) -> None:
    import torch
    import torch.distributed as dist

    rank, world_size = dist.get_rank(), dist.get_world_size()
    if world_size != RING_SIZE:
        raise RuntimeError(f"{RING_ENV}=1 needs {RING_SIZE} ranks, got {world_size}")
    if recv.shape[1:] != send.shape[1:]:
        raise ValueError(
            f"rank {rank}: trailing shape mismatch recv={tuple(recv.shape)} vs send={tuple(send.shape)}"
        )
    if recv.dtype != send.dtype or recv.device != send.device:
        raise ValueError(
            f"rank {rank}: dtype/device mismatch recv=({recv.dtype}, {recv.device}) vs send=({send.dtype}, {send.device})"
        )
    if not recv.is_contiguous():
        raise ValueError(f"rank {rank}: recv tensor must be contiguous for ring P2P irecv")
    if any(n < 0 for n in input_splits) or any(n < 0 for n in output_splits):
        raise ValueError(f"rank {rank}: split sizes must be non-negative")
    if sum(input_splits) != send.shape[0] or sum(output_splits) != recv.shape[0]:
        raise ValueError(
            f"rank {rank}: splits {input_splits} / {output_splits} do not cover "
            f"{send.shape[0]} sent and {recv.shape[0]} received rows"
        )

    held_from_left, held_from_right = _held_rows(
        rank, input_splits[(rank + 2) % RING_SIZE], send.device
    )

    def held(rows: int) -> Any:
        return torch.empty((rows, *send.shape[1:]), dtype=send.dtype, device=send.device)

    buffers = {
        "send": send,
        "recv": recv,
        "held_from_left": held(held_from_left),
        "held_from_right": held(held_from_right),
    }
    mine_in, mine_out = _offsets(input_splits)[rank], _offsets(output_splits)[rank]
    recv[mine_out : mine_out + output_splits[rank]] = send[mine_in : mine_in + input_splits[rank]]
    for legs in ring_schedule(rank, input_splits, output_splits, held_from_left, held_from_right):
        _run_leg_round(legs, buffers)


def exchange_rows(
    recv: Any,
    send: Any,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
) -> None:
    """`dist.all_to_all_single`, routed around the 4-node ring when `DSV41_RING_EXCHANGE=1`."""
    import torch.distributed as dist

    if not ring_exchange_enabled():
        dist.all_to_all_single(
            recv, send, output_split_sizes=output_split_sizes, input_split_sizes=input_split_sizes
        )
        return

    def splits(given: list[int] | None, tensor: Any) -> list[int]:
        if given is not None:
            return [int(rows) for rows in given]
        rows, rest = divmod(tensor.shape[0], RING_SIZE)
        if rest:
            raise ValueError(f"{tensor.shape[0]} rows do not split evenly over {RING_SIZE} ranks")
        return [rows] * RING_SIZE

    _ring_exchange(recv, send, splits(output_split_sizes, recv), splits(input_split_sizes, send))
