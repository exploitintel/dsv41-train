"""Tests for 1017 tensor sharding, 121 LoRA targets, and direct byte-offset safetensors loading."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from dsv41_train.config import DeepSeekV41Config
from dsv41_train.loader import (
    _read_exact_into,
    build_load_plan,
    load_rank_weights,
    read_safetensors_header,
    read_tensor_slice_from_file,
    resolve_slice_layout,
)
from dsv41_train.sharding import ShardPolicy, classify_tensor, lora_target_map


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    """Write a valid .safetensors file with arbitrary dtype tags (including F8_E4M3 / F8_E8M0)."""
    header: dict[str, object] = {}
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        end = offset + len(payload)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(payload)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def test_lora_target_map_matches_merge_ds1017_v3_exactly() -> None:
    cfg = DeepSeekV41Config()
    targets = lora_target_map(cfg, train_attn=True, train_unembed=True)
    assert len(targets) == 121
    assert targets["head.weight"] == "base_model.model.model.lm_head"

    # Verify exact prefix and flat .lora_A.weight / .lora_B.weight roundtrip as in merge_ds1017_v3.py
    akeys = []
    for mod in targets.values():
        akeys.append(f"{mod}.lora_A.weight")
        akeys.append(f"{mod}.lora_B.weight")
    assert len(akeys) == 242

    reconstructed: dict[str, str] = {}
    for k in akeys:
        mod = k.rsplit(".lora_", 1)[0]
        if mod.endswith(".self_attn.wq_a") or mod.endswith(".self_attn.wkv") or mod.endswith(".self_attn.wo_b"):
            assert mod.startswith("base_model.model.model.layers.")
            layer = mod.split(".layers.")[1].split(".")[0]
            proj = mod.rsplit(".", 1)[1]
            reconstructed[f"layers.{layer}.attn.{proj}.weight"] = mod
        elif mod == "base_model.model.model.lm_head":
            reconstructed["head.weight"] = mod
        else:
            pytest.fail(f"unmapped module: {mod}")
    assert reconstructed == targets

    assert len(lora_target_map(cfg, train_attn=True, train_unembed=False)) == 120
    assert lora_target_map(cfg, train_attn=False, train_unembed=True) == {
        "head.weight": "base_model.model.model.lm_head"
    }


def test_ep8_experts_engram_and_vocab_partition_cleanly() -> None:
    cfg = DeepSeekV41Config()
    w = 8

    for e in range(cfg.n_routed_experts):
        key = f"layers.17.ffn.experts.{e}.w1.weight"
        owners = [
            r for r in range(w)
            if classify_tensor(key, r, w, cfg).policy is ShardPolicy.EP_EXPERT
        ]
        assert len(owners) == 1
        p = classify_tensor(key, owners[0], w, cfg)
        assert p.local_expert_id == e % 48

    for layer_id, total_rows in zip(cfg.engram_layer_ids, cfg.engram_num_embeddings):
        key = f"layers.{layer_id}.engram.embed.weight"
        covered = 0
        prev_end = 0
        for r in range(w):
            p = classify_tensor(key, r, w, cfg)
            assert p.policy is ShardPolicy.ENGRAM_ROW_SHARD
            assert p.row_start == prev_end
            assert p.row_end is not None and p.row_start is not None and p.pad_to_rows is not None
            covered += p.row_end - p.row_start
            prev_end = p.row_end
        assert covered == total_rows

    prev_end = 0
    for r in range(w):
        p = classify_tensor("head.weight", r, w, cfg)
        assert p.policy is ShardPolicy.VOCAB_ROW_SHARD
        assert p.row_start == prev_end
        assert (p.row_end - p.row_start) == 16160
        prev_end = p.row_end
    assert prev_end == cfg.vocab_size

    for skipped in (
        "vision.blocks.0.attn.wo.weight",
        "aligner.w1.weight",
        "image_start",
        "mtp.0.ffn.experts.0.w1.weight",
    ):
        assert classify_tensor(skipped, 0, w, cfg).policy is ShardPolicy.SKIP


def test_sharding_refuses_bad_keys_overflow_experts_and_non_divisible_world_size() -> None:
    cfg = DeepSeekV41Config()
    with pytest.raises(ValueError, match="unrecognized"):
        classify_tensor("mystery.tensor.weight", 0, 8, cfg)
    with pytest.raises(ValueError, match="expert_id=384"):
        classify_tensor("layers.0.ffn.experts.384.w1.weight", 0, 8, cfg)
    with pytest.raises(ValueError, match="vocab_size"):
        classify_tensor("head.weight", 0, 6, cfg)
    with pytest.raises(ValueError, match="n_routed_experts"):
        classify_tensor("layers.0.ffn.experts.0.w1.weight", 0, 5, cfg)

    # Small synthetic Engram table where high ranks start past table_rows must clamp start == end == table_rows.
    tiny = DeepSeekV41Config(engram_layer_ids=(1,), engram_num_embeddings=(9,))
    p = classify_tensor("layers.1.engram.embed.weight", rank=6, world_size=8, cfg=tiny)
    assert (p.row_start, p.row_end, p.pad_to_rows) == (9, 9, 2)


def test_safetensors_header_slice_layout_and_raw_read_without_torch(tmp_path: Path) -> None:
    """Verify safetensors parsing, byte-bounds checks, raw byte-offset reads, and load plan without torch."""
    cfg = DeepSeekV41Config(
        vocab_size=16,
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        o_groups=4,
        index_n_heads=4,
        n_routed_experts=8,
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1,),
        compress_ratios=(0, 1),
        engram_layer_ids=(1,),
        engram_num_embeddings=(19,),
        engram_n_heads=4,
        engram_head_dim=8,
    )
    engram_w = bytes(range(19 * 8))
    shard_tensors = {
        "embed.weight": ("BF16", (4, 4), b"\x01\x02" * 16),
        "head.weight": ("BF16", (16, 4), b"\x03\x04" * 64),
        "layers.0.attn.attn_sink": ("F32", (4,), b"\x00" * 16),
        "layers.0.ffn.experts.0.w1.weight": ("I8", (4, 4), bytes(range(16))),
        "layers.0.ffn.experts.0.w1.scale": ("F8_E8M0", (4, 1), bytes([127, 128, 129, 130])),
        "layers.0.ffn.experts.7.w1.weight": ("I8", (4, 4), bytes(range(16))),
        "layers.1.engram.embed.weight": ("F8_E4M3", (19, 8), engram_w),
        "layers.1.engram.embed.scale": ("F8_E8M0", (19, 2), bytes(range(19 * 2))),
        "vision.norm.weight": ("BF16", (4,), b"\x00" * 8),
        "mtp.0.norm.weight": ("BF16", (4,), b"\x00" * 8),
    }
    shard_name = "model-00001-of-00001.safetensors"
    shard_path = tmp_path / shard_name
    _write_raw_safetensors(shard_path, shard_tensors)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in shard_tensors}}),
        encoding="utf-8",
    )

    data_offset, entries = read_safetensors_header(shard_path)
    ew_entry = entries["layers.1.engram.embed.weight"]
    out_shape, rel_off, live_bytes, live_rows = resolve_slice_layout(
        ew_entry, row_start=15, row_end=19, pad_to_rows=5
    )
    assert (out_shape, rel_off, live_bytes, live_rows) == ((5, 8), 15 * 8, 4 * 8, 4)

    buf = bytearray(live_bytes)
    with open(shard_path, "rb", buffering=0) as fh:
        _read_exact_into(fh, data_offset + ew_entry.data_start + rel_off, memoryview(buf))
    assert bytes(buf) == engram_w[15 * 8 : 19 * 8]

    # Reject row_end/pad_to_rows when row_start is None, and reject corrupt byte counts.
    with pytest.raises(ValueError, match="require row_start"):
        resolve_slice_layout(ew_entry, row_end=5)
    corrupt = type(ew_entry)(dtype="F8_E4M3", shape=(19, 8), data_start=0, data_end=10)
    with pytest.raises(ValueError, match="byte-size mismatch"):
        resolve_slice_layout(corrupt, row_start=0, row_end=5)

    plan0 = build_load_plan(tmp_path, rank=0, world_size=4, cfg=cfg)
    assert plan0.policy_counts == {
        "engram_row_shard": 2,
        "ep_expert": 2,
        "replicate": 2,
        "skip": 3,
        "vocab_row_shard": 1,
    }
    with pytest.raises(ValueError, match="not divisible"):
        build_load_plan(tmp_path, rank=0, world_size=3, cfg=cfg)


def test_direct_byte_offset_sharded_loader_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    cfg = DeepSeekV41Config(
        vocab_size=16,
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        o_groups=4,
        index_n_heads=4,
        n_routed_experts=8,
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1,),
        compress_ratios=(0, 1),
        engram_layer_ids=(1,),
        engram_num_embeddings=(19,),
        engram_n_heads=4,
        engram_head_dim=8,
    )

    head_data = torch.arange(16 * 4, dtype=torch.bfloat16).reshape(16, 4)
    engram_w = bytes(range(19 * 8))
    engram_s = bytes((i * 7) % 256 for i in range(19 * 2))
    expert_payloads = {
        e: bytes([(e * 13 + j) % 256 for j in range(16)])
        for e in range(8)
    }

    shard_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "embed.weight": ("BF16", (4, 4), torch.ones((4, 4), dtype=torch.bfloat16).reshape(-1).view(torch.uint8).numpy().tobytes()),
        "head.weight": ("BF16", (16, 4), head_data.reshape(-1).view(torch.uint8).numpy().tobytes()),
        "layers.1.engram.embed.weight": ("F8_E4M3", (19, 8), engram_w),
        "layers.1.engram.embed.scale": ("F8_E8M0", (19, 2), engram_s),
        "vision.norm.weight": ("BF16", (4,), b"\x00" * 8),
        "mtp.0.norm.weight": ("BF16", (4,), b"\x00" * 8),
    }
    for e, payload in expert_payloads.items():
        shard_tensors[f"layers.0.ffn.experts.{e}.w1.weight"] = ("I8", (4, 4), payload)

    shard_name = "model-00001-of-00001.safetensors"
    _write_raw_safetensors(tmp_path / shard_name, shard_tensors)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in shard_tensors}}),
        encoding="utf-8",
    )

    data_offset, entries = read_safetensors_header(tmp_path / shard_name)
    s = read_tensor_slice_from_file(
        tmp_path / shard_name, data_offset, entries["layers.1.engram.embed.weight"],
        row_start=15, row_end=19, pad_to_rows=5,
    )
    assert s.shape == (5, 8)
    assert s[:4].reshape(-1).view(torch.uint8).tolist() == list(engram_w[15 * 8 : 19 * 8])
    assert s[4].reshape(-1).view(torch.uint8).tolist() == [0] * 8

    for rank in range(4):
        loaded = load_rank_weights(tmp_path, rank, 4, cfg, device="cpu")
        assert "vision.norm.weight" not in loaded.tensors
        assert "mtp.0.norm.weight" not in loaded.tensors
        assert torch.equal(loaded.tensors["head.weight"], head_data[rank * 4 : (rank + 1) * 4])
        owned = [k for k in loaded.tensors if ".experts." in k]
        assert sorted(owned) == [
            f"layers.0.ffn.experts.{rank * 2}.w1.weight",
            f"layers.0.ffn.experts.{rank * 2 + 1}.w1.weight",
        ]
