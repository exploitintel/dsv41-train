"""Tests for lossless NVMe segment-boundary spilling (`SpilledBoundaryStore`) and 4-Spark 256K parity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dsv41_train.checkpoint_spill import SpilledBoundaryStore, is_ram_backed_dir
from dsv41_train.model import DeepSeekV41Model
from tests.test_lossless_speedups import _cross_segment_cfg, _init_nonzero_lora, _make_tiny_weights


def test_tmpfs_detection_from_mounts_table() -> None:
    mounts = "\n".join(
        [
            "overlay / overlay rw 0 0",
            "tmpfs /dev/shm tmpfs rw,nosuid,nodev 0 0",
            "tmpfs /tmp tmpfs rw 0 0",
            "/dev/nvme0n1p2 /runs ext4 rw,relatime 0 0",
        ]
    )
    assert is_ram_backed_dir(Path("/dev/shm"), mounts_text=mounts) is True
    assert is_ram_backed_dir(Path("/runs"), mounts_text=mounts) is False


def test_spilled_boundary_store_roundtrip_is_bit_exact_and_leaves_no_files(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(123)
    num_seg = 6
    # Use odd BF16 element count (19 * 3 = 57 elements = 114 bytes, 114 % 4 == 2) paired with FP32
    # pre_mix to exercise non-4-byte-aligned res_bytes storage independence.
    originals = [
        (
            torch.randn((19, 3, 1), generator=gen, dtype=torch.bfloat16),
            torch.randn((19, 4), generator=gen, dtype=torch.float32),
        )
        for _ in range(num_seg)
    ]

    with SpilledBoundaryStore(
        num_seg, enabled=True, spill_dir=tmp_path, allow_ram_fs=True
    ) as store:
        assert list(tmp_path.iterdir()) == []
        for idx, (r, p) in enumerate(originals):
            r_work = r.clone()
            p_work = p.clone()
            store.put(idx, r_work, p_work)
            # Mutating caller tensors in place after put() must never corrupt background spill bytes.
            r_work.zero_()
            p_work.zero_()
        store.start_backward_prefetch()
        for idx in range(num_seg - 1, -1, -1):
            r_got, p_got = store.pop(idx, device=torch.device("cpu"))
            assert torch.equal(r_got, originals[idx][0])
            assert torch.equal(p_got, originals[idx][1])

    assert list(tmp_path.iterdir()) == []


def test_forward_backward_with_spilled_boundaries_matches_uncheckpointed_autograd(
    tmp_path: Path,
) -> None:
    cfg = _cross_segment_cfg()
    weights = _make_tiny_weights(cfg, seed=303)
    torch.manual_seed(404)
    ids = torch.randint(0, cfg.vocab_size, (14,), dtype=torch.int64)
    lw = torch.ones((14,), dtype=torch.float32)
    lw[0] = 0.0

    lora_ref = _init_nonzero_lora(cfg, seed=505)
    model_ref = DeepSeekV41Model(cfg, weights, lora=lora_ref, allow_synthetic_engram=True)
    nll_ref, sum_ref, w_ref = model_ref.forward_loss(ids, lw)
    nll_ref.backward()

    lora_sp = _init_nonzero_lora(cfg, seed=505)
    model_sp = DeepSeekV41Model(cfg, weights, lora=lora_sp, allow_synthetic_engram=True)
    nll_sp, sum_sp, w_sp = model_sp.forward_backward_loss(
        ids,
        lw,
        checkpoint_segment_layers=4,
        adaptive_checkpointing=False,
        spill_boundaries="1",
        spill_dir=str(tmp_path),
        allow_ram_spill_fs=True,
    )

    assert list(tmp_path.iterdir()) == []
    assert abs(float(nll_sp.item()) - float(nll_ref.item())) < 1e-5
    assert abs(sum_sp - sum_ref) < 1e-4
    assert w_sp == w_ref
    for key in lora_ref.pairs:
        pr = lora_ref.pairs[key]
        ps = lora_sp.pairs[key]
        assert pr.lora_a.grad is not None and ps.lora_a.grad is not None
        assert pr.lora_b.grad is not None and ps.lora_b.grad is not None
        assert torch.allclose(ps.lora_a.grad, pr.lora_a.grad, atol=2e-3, rtol=2e-2), key
        assert torch.allclose(ps.lora_b.grad, pr.lora_b.grad, atol=2e-3, rtol=2e-2), key
