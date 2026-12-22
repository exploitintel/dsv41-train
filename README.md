# dsv41-train

Local **8-node or 4-node** NVIDIA DGX Spark LoRA SFT training suite for
`DeepSeek-V4.1-Flash-1214` (backward-compatible with `1017`; GB10 `sm_121a`,
dual-rail ConnectX-7 200GbE RoCE v2 switched or switchless 4-node ring),
designed as a drop-in local backend for long-context agent trace fine-tuning up
to **256K context (`243,042`+ tokens per example)** on both 8 Sparks and 4 Sparks.

## Architecture

- **Parallelism (`WORLD_SIZE=8` or `WORLD_SIZE=4`):** `EP=W` (`48` or `96` of
  `384` MXFP4 routed experts/rank) + `SP=W` (sequence-parallel activations and
  127-token SWA left-neighbor halo) + `VP=W` (vocab-sharded `head.weight` and
  `head.weight.lora_B`) + frozen Engram tables (`23.6 GiB/rank` row-sharded in
  RAM on 8 Sparks, or on-demand local NVMe `os.preadv` via
  `DSV41_ENGRAM_ON_DISK=1` at `75.48 GiB/rank` total static weights on 4 Sparks).
- **LoRA target contract (121 targets, 242 FP32 tensors, 36.74M params at r=32):**
  `layers.{0..39}.attn.{wq_a,wkv,wo_b}.weight` + `head.weight`. Exports flat
  PEFT `adapter_model.safetensors` + `adapter_config.json` (no `.default.`
  infix, double-model `base_model.model.model.lm_head`), plus a built-in
  verified MXFP8/BF16 merger (`python -m dsv41_train.cli merge`).
- **Loss weighting (`--loss-weighting {example,token}`, default `example`):**
  `example` gives every active sequence in a batch equal weight `1 / active_rows`
  (preventing short conversational rows from being starved by 200K-token traces).
  `token` computes raw token-weighted NLL across the batch. Trailing exact-zero
  `loss_weights` positions are causally trimmed before the forward pass.
- **SM121 lossless kernels & 3-tier adaptive checkpointing (`<= 110 GiB` ceiling):**
  - **Hybrid SM121 MXFP4 MoE & zero-copy slab packing (`65.314 GiB/rank` on 8 Sparks,
    `75.482 GiB/rank` on 4 Sparks):**
    packs `48` (`W=8`) or `96` (`W=4`) local experts per layer into contiguous `w13` + `w2` MXFP4 slabs in
    place (`0.0 GiB` net reserved overhead), uses GPU-only `expert_offsets` +
    coalesced 512-byte count/metadata collectives (`0` `.tolist()` host syncs),
    dispatches `R <= 6,144` (`M_e <= 128`) through fused grouped Triton MXFP4
    Tensor Core GEMMs (`2.22x - 3.24x` faster fwd, `1.59x - 2.44x` faster bwd),
    and dispatches `R > 6,144` through single stacked-`w13` MXFP4 dequant +
    cuBLAS Tensor Core GEMMs + NaN-preserving fused Triton SwiGLU (`1.31x` fwd,
    `1.88x` bwd at `R = 49,152`).
  - **Bit-exact Triton MXFP8 dequant (`6.19x`), 1-pass Triton RMSNorm `dx`, &
    chunked 8-way grouped `wo_a` (`2.54x`):** replaces 8 serial per-head `wo_a`
    calls with chunked `groups=8` `mxfp8_gemm` forward (`8,192`-row chunks,
    bit-exact) + batched `bmm_f32` backward (`4,096`-row chunks, bounding `243K`
    FP32 scratch to `0.50 GiB`).
  - **Sync-free CSA2 Sparse MLA:** sparse candidate-block BF16 indexer +
    contiguous-SWA Sparse MLA (`query_chunk=256`, `sparse_q_chunk=128` on SM121)
    with cuBLAS BF16-in/FP32-out (`out_dtype=torch.float32`) score/dp
    accumulation, exact FP32 `D = sum(p * dp)` backward, and zero inner-loop
    CUDA `.any().item()` host syncs.
  - **3-tier headroom-gated adaptive checkpointing (enabled by default; pass
    `--no-adaptive-checkpointing` for fixed 4-layer segments):** enforces
    `>= 8.0 GiB` safety headroom under `--available-gib` (default `112.0` GiB;
    Gate 3 asserts post-step `peak_cuda_reserved_gib <= --max-mem-gib 110.0`):
    - **Tier 1 (`T_local <= 8,192`, `seq_len <= 65,536`):** caches all 40 layers'
      sublayer states + EP8 `y_routed` outputs (`1` routed-MoE forward/layer, zero
      segment replay).
    - **Tier 2 (`8,192 < T_local <= 20,480`, `seq_len <= 163,840`):** 4-layer
      segment boundaries + all 40 `y_routed` tensors (`1` routed-MoE forward/layer).
    - **Tier 3 (`T_local > 20,480`, up to `256K` on 8 Sparks):** 4-layer segment
      boundaries + `y_routed` caching on the top 10 layers and active 4-layer
      replay window, verified at `243,042` tokens (`104.67 - 105.20 GiB` peak
      CUDA reserved, `0` swap) under `--memory=112g --memory-swap=112g`.
    - **4-Spark 256K NVMe boundary-spill tier (`DSV41_ENGRAM_ON_DISK=1`,
      `DSV41_SPILL_BOUNDARIES=auto|1`):** overcomes the unspilled `~130K`
      4-Spark unified-memory ceiling by streaming inactive `[T_local, 4, 5120]`
      segment boundaries sequentially to an unlinked anonymous file on local NVMe
      (rejecting RAM-backed `tmpfs`/`ramfs`) with single-layer (`eff_seg=1`)
      replay, zero-overlap backward pops, warm-`DiskRows` Engram recompute,
      chunked `[4096..8192]` sublayer operators (`mhc_collapse`, interleaved
      RoPE, grouped `wo_a`, `_LinearQuantOrBF16Fn`, `shared_expert_forward`),
      and sublayer-boundary `torch.cuda.empty_cache()`. Optional
      `DSV41_RING_EXCHANGE=1` replaces full `all_to_all_single` with a 2-round
      neighbor-only row exchange for switchless 4-Spark DAC rings.
- **Runtime image (`spark-ds41f:1214`, verified Gates 0-3 + paired SFT & serving):**
  Canonical vLLM + `spark_ds41.tilelang.{engram_hash,gemm,norm,pdl}` (with
  automatic fallback to legacy `vllm.models.deepseek_v4_1.tilelang` for
  `spark-ds41f:1120`), Python 3.14, PyTorch 2.16, CUDA 13.5, TileLang 0.1.16+,
  Triton 3.9.0, NCCL 2.32.3+cuda13.5. Merged adapters serve directly on
  `spark-ds41f:1214` with zero retraining.
- **Empirical performance & quality parity:**
  - **8-Spark `1214` speedup & parity proof:** `1.43x - 2.23x` faster training
    (`> 505 - 520 tok/s` vs `~355 tok/s` baseline) on `1.4K - 65K` traces,
    `1.15x - 1.22x` faster on `89K - 243K` traces (`693.3s` vs `824.1s` on the
    `243,042`-token Gate 3 stress step at `105.20 GiB` peak reserved and `0`
    swap), `2.98x` faster Gate 1 validation (`14.87s` vs `44.38s`), dual-mode
    Gate 2 gradient cosine `>= 0.99930` across all 242 LoRA tensors (`nll_diff = 0.0`),
    and `0.013%` training NLL agreement (`0.840813` vs `0.840921`) on paired
    8-Spark `cyber-v4` SFT runs.
  - **4-Spark `1214` 256K qualification (`WORLD_SIZE=4`, `DSV41_ENGRAM_ON_DISK=1`):**
    Gate 0 loads `96` experts/layer at `75.48 GiB/rank` (`22.94 - 23.05 GB/s`
    AllReduce, `18.54 - 19.78 GB/s` AllToAll, `0` swap); Gate 1 matches 8-Spark
    forward NLL (`0.422482` vs `0.421135`, `zero_lora_max_diff = 0.0`); 3-mode
    Gate 2 (`segment` + `spilled` + `adaptive`) verifies `nll_diff = 0.0` and
    `min_cosine = 0.998200 - 0.999391` across all 242 LoRA tensors; and Gate 3
    at **`243,042` tokens (`T_local = 60,761`/GPU)** passes on 4/4 ranks with
    `peak_cuda_alloc_gib = 103.444`, `peak_cuda_reserved_gib = 108.30 - 108.61 GiB`
    (`<= 110.0 GiB`), `mem_avail_after_gib = 33.0 GiB`, and **`0` swap pages**
    (`pswpin_delta = 0`, `pswpout_delta = 0`, `cgroup_swap_bytes = 0`).
  - **Full 2-epoch Gate 4 end-to-end reproduction (`34.37M` tokens):** `140/140`
    steps (`0` non-finite/skipped steps) beat the hosted Tinker reference at
    every matched validation checkpoint (`0.6940 -> 0.5795` best at step 130 vs
    Tinker `0.5880`), merged cleanly via `dsv41_train.cli merge` (`41` patched
    shards, `121` tensors), and passed live `tp4` serving verification.

## Offline commands (no GPUs required)

```bash
# Check EP/VP alignment and 256K unified-memory plan (8-Spark or 4-Spark)
python -m dsv41_train.cli plan --world-size 8 --seq-len 243042
DSV41_ENGRAM_ON_DISK=1 python -m dsv41_train.cli plan --world-size 4 --seq-len 243042

# Verify Tinker-format dataset SHA-256 provenance, counts, and memory plan
python -m dsv41_train.cli smoke-test --data-dir /path/to/data --name my-dataset

# Merge a flat PEFT adapter onto a base 1214 checkpoint (verified MXFP8 + BF16)
python -m dsv41_train.cli merge \
  --base-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214 \
  --adapter-dir /runs/my-run/checkpoints/final \
  --output-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214-merged

# Run full unit + 2-rank distributed Gloo test suite (104 tests)
pytest -v
```

## 8-Spark or 4-Spark cluster setup & commands (run from rank 0, serving stopped first)

Copy `cluster.env.example` to `cluster.env` (gitignored) and set `WORLD_SIZE`
(`8` or `4`), your node LAN IPs (`ALL`), fabric node numbers (`NODE_NUM`),
`MASTER_ADDR`, `SSH_USER`, `IMAGE`, and `MODEL_DIR`. For `WORLD_SIZE=4`, enable `DSV41_ENGRAM_ON_DISK="1"` (plus
`DSV41_RING_EXCHANGE="1"`, `SKIP_ROCE_GID_CHECK="1"`, `NCCL_CROSS_NIC="1"`, and
`NCCL_IB_SUBNET_PREFIX_LEN="30"` from `cluster.env.example` if running on a
switchless 4-Spark DAC ring); `DSV41_SPILL_BOUNDARIES="auto"` automatically
enables lossless NVMe boundary spilling whenever long-context sequences require
it. Always verify serving containers and bare-metal GPU processes are stopped
and `MemAvailable >= 108 GiB` on all participating nodes first.

```bash
# Cluster status
scripts/train_8x.sh status

# Gate 0: NCCL fabric health + direct byte-offset sharded 1214 load
scripts/train_8x.sh gate0

# Gate 1: 40-layer forward NLL + zero-init LoRA bit-identity
scripts/train_8x.sh gate1 --tokens-jsonl /runs/val.tokens.jsonl

# Gate 2: segment + spilled + adaptive checkpointed vs uncheckpointed gradient parity
scripts/train_8x.sh gate2 --seq-len 1024

# Gate 3: 243K-token full forward + backward + AdamW memory & fabric stress
scripts/train_8x.sh gate3 --seq-len 243042

# Production LoRA SFT run using pre-tokenized splits (adaptive checkpointing default)
scripts/train_8x.sh train \
  --output-dir /runs/my-run \
  --train-tokens-jsonl /runs/data/train.tokens.jsonl \
  --val-tokens-jsonl /runs/data/val.tokens.jsonl \
  --lora-rank 32 --lora-alpha 64 \
  --batch-size 4 --epochs 2 --lr 1e-4 --lr-schedule linear \
  --loss-weighting example \
  --eval-every 10 --save-every 10 --backend sm121
```

### Pre-tokenizing datasets inside `spark-ds41f:1214`

`spark-ds41f:1214` does not bundle `tinker_cookbook`. To convert chat JSONL into
`--train-tokens-jsonl` / `--val-tokens-jsonl` with exact loss-token parity,
render each row using
`vllm.tokenizers.deepseek_v41_encoding.render_message(..., thinking_mode="thinking", drop_thinking=False)`
inside `spark-ds41f:1214` (passing `--entrypoint python3`). Each output line is
`{"ids": [...], "loss_weights": [...]}`.

### Resuming from a checkpoint

`/runs` mounts each Spark's local NVMe (`$HOME/dsv41-train-runs`).
- Rank 0's `checkpoints/<step>/adapter_model.safetensors` and `adapter_config.json`
  are **complete and self-contained** (all-gathered VP `head.weight.lora_B`) for
  merging with `python -m dsv41_train.cli merge`.
- Resuming with `--resume-from /runs/<run>/checkpoints/step-XXXXXX` requires each
  rank's local `trainer_state_rank{0..W-1}.pt` and `step.json` on all `W`
  participating Sparks (`4` or `8`) and validates matching `world_size`, `rank`,
  `step`, shared `generation` UUID, hyperparameters (`lora_rank`, `lora_alpha`,
  `batch_size`, `epochs`, `learning_rate`, `lr_schedule`, `loss_weighting`,
  `seed`), and `dataset_fingerprint` / `model_fingerprint`.

## Live Training Monitor UI

Zero-dependency web dashboard running on rank 0 host Python 3 (zero GPU usage,
zero `docker exec` into training containers; reads host cgroup swap and polls
all 8 Sparks via multiplexed SSH with `ServerAliveInterval=3`). Copy
`nodes.json.example` to `nodes.json` (gitignored) with your node IPs:

```bash
PYTHONPATH=$HOME/dsv41-train python3 -m dsv41_train.monitor \
  --run-dir $HOME/dsv41-train-runs/my-run \
  --nodes-file $HOME/dsv41-train/nodes.json \
  --ssh-user admin \
  --reference-metrics $HOME/dsv41-train-runs/ref/metrics.jsonl \
  --host 0.0.0.0 --port 8765 --poll-interval 10
```

(`DSV41_NODES_JSON` and `SSH_USER` env vars can also be used instead of `--nodes-file` and `--ssh-user`.)

- **Dashboard:** `http://<head-ip>:8765/`
- **Live JSON state:** `http://<head-ip>:8765/api/state`
- Shows live phase/progress/ETA, Train/Val NLL overlaid against an optional
  reference `metrics.jsonl` (raw + EMA toggle), dual-axis Grad Norm/LR and Peak
  CUDA/Step Duration charts, 8-Spark cluster RAM/GPU/temp/power/cgroup-swap grid,
  live microbatch row ticker with in-flight row, local checkpoints, and
  chronological Rank 0 console tail.

## Repository layout

- `dsv41_train/config.py`, `sharding.py`, `loader.py`, `engram_disk.py`,
  `checkpoint_spill.py`, `fabric.py`: model & adaptive/spilled checkpoint config,
  EP/VP/Engram sharding contracts, direct byte-offset streaming safetensors
  loader, 32-thread `os.preadv` on-demand NVMe `DiskRows` Engram reader,
  unlinked-fd NVMe `SpilledBoundaryStore`, and NCCL/Gloo process-group setup +
  Gate 0 fabric check.
- `dsv41_train/dataset.py`: Pre-tokenized JSONL loader and Tinker bundle
  provenance/SHA-256 validator.
- `dsv41_train/quant.py`: `spark-ds41f:1214` TileLang bridge, `mm_f32`/`bmm_f32`,
  lossless Triton MXFP4->BF16 and bit-exact Triton MXFP8->BF16 dequant, 1-pass
  Triton RMSNorm backward `dx`, `mxfp8_gemm` with GC-safe packed-scale cache,
  chunked `_LinearQuantOrBF16Fn`, and chunked 8-way `_LinearGroupedQuantOrBF16Fn`.
- `dsv41_train/ops/`: `attention.py` (CSA2 Sparse MLA + SWA halo + sync-free
  sparse indexer + chunked grouped `wo_a`), `moe.py` (EP `sqrtsoftplus` router +
  coalesced metadata collectives + hybrid Triton/cuBLAS MXFP4 MoE + chunked
  shared expert + `y_routed` reuse), `exchange.py` (2-round neighbor-only ring
  row exchange for switchless 4-Spark rings), `mhc.py` (4-stream lagged mHC +
  chunked `_MHCCollapseFn` + 20-iter Sinkhorn), `engram.py` (native `1214`/`1120`
  hash + sharded or NVMe `DiskRows` lookup + gate), `rope.py` (YaRN/plain RoPE
  with single-allocation chunked `_ApplyRoPETailInterleavedFn`).
- `dsv41_train/kernels/`: `moe_mxfp4_grouped.py` (zero-copy expert slab packer,
  GPU `expert_offsets`, fused grouped Triton MXFP4 GEMMs, fused Triton SwiGLU),
  `moe_mxfp4_bwd.py`, `sparse_mla_bwd.py`.
- `dsv41_train/model.py`: 40-layer `DeepSeekV41Model`, `LoRAAdapter` (FP32 params,
  FP64 global grad norm, rank-0 broadcast), SP+VP chunked CE, and 3-tier
  headroom-gated adaptive / 4-layer segment checkpointing.
- `dsv41_train/trainer.py`, `peft_io.py`, `gate1.py`, `gate2.py`, `gate3.py`,
  `cli.py`: SFT loop (with causal trailing zero-loss trimming), atomic
  `progress.json` and `metrics.jsonl` telemetry, flat PEFT export, verified
  MXFP8/BF16 merge (`cli merge`), resumable checkpoints, and Gates 0-3
  verification runners.
- `dsv41_train/monitor.py`: Live web telemetry server and dashboard UI.
- `scripts/train_8x.sh`, `scripts/launch-rank.sh`: 8-Spark and 4-Spark
  orchestrator (SSH ControlMaster, bounded probe timeouts, retryable unreachable
  polls, parallel `stop_all`, `108 GiB` preflight, `--memory=112g --memory-swap=112g`,
  switchless-ring and NVMe-Engram/spill environment forwarding).

## Docs

- `docs/handoff.md`: Current verified `1214` state, empirical speedup/parity
  summary, operational training/merge/serve recipe, and remaining optional
  workstreams.
- `docs/architecture-spec.md`: End-to-end distributed layout, 3-tier memory
  plan, checkpoint/telemetry contracts, and Gates 0-4 verification spec.
- `docs/audit-spark-ds41f.md`: Initial hardware and runtime audit reference.
