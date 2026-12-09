# dsv41-train

Local 8-node NVIDIA DGX Spark LoRA SFT training suite for `DeepSeek-V4.1-Flash-1017`
(GB10 `sm_121a`, dual-rail ConnectX-7 200GbE RoCE v2), designed as a drop-in local
backend for long-context agent trace fine-tuning up to 256K context (`243,042`+
tokens per example).

## Architecture

- **Parallelism:** `EP=8` (48 of 384 MXFP4 routed experts/rank) + `SP=8`
  (sequence-parallel activations and 127-token SWA left-neighbor halo) + `VP=8`
  (vocab-sharded `head.weight` and `head.weight.lora_B`) + global row-sharded
  frozen Engram tables (`23.6 GiB/rank`).
- **LoRA target contract (121 targets, 242 FP32 tensors, 36.74M params at r=32):**
  `layers.{0..39}.attn.{wq_a,wkv,wo_b}.weight` + `head.weight`. Exports flat
  PEFT `adapter_model.safetensors` + `adapter_config.json` (no `.default.`
  infix, double-model `base_model.model.model.lm_head`), plus a built-in
  verified MXFP8/BF16 merger (`python -m dsv41_train.cli merge`).
- **Loss weighting (`--loss-weighting {example,token}`, default `example`):**
  `example` gives every active sequence in a batch equal weight `1 / active_rows`
  (preventing short conversational rows from being starved by 200K-token traces).
  `token` computes raw token-weighted NLL across the batch.
- **SM121 kernels & 256K memory budget:**
  - Lossless Triton `MXFP4 -> BF16` expert dequantization + single-sort
    contiguous BF16 Tensor Core MoE (`w1`/`w3` reused in backward) with
    synchronized receive-side skew subwaves,
  - Sparse candidate-block BF16 indexer + contiguous-SWA Sparse MLA with cuBLAS
    BF16-in/FP32-out (`out_dtype=torch.float32`) score/dp accumulation and exact
    FP32 `D = sum(p * dp)` backward (avoiding BF16 `out` cancellation and
    dropping `out` from `save_for_backward`),
  - MXFP8 forward (`mxfp8_gemm` with GC-safe packed UE8M0 scale cache) +
    BF16-in/FP32-out backward `dX`,
  - 4-layer segment activation checkpointing with mid-layer residual reuse
    (eliminating 30 redundant Attention forwards and 2 Engram `reduce_scatter`s
    per microbatch), estimated peak `95.16 GiB/rank` under the `112 GiB` container
    cap (`--memory=112g --memory-swap=112g`).
- **Runtime images:**
  - **Training (`spark-ds41f:1120`, verified Gates 0-4):** CUDA 13.5, PyTorch 2.16,
    SM121 NCCL 2.30.7, SM121 TileLang 0.1.15, `deepseek-ai/TileKernels` v2.0.0,
    native `vllm.models.deepseek_v4_1.tilelang.{engram_hash,gemm}`.
  - **Serving (`spark-ds41f:1209`, verified live):** Canonical vLLM `main` +
    `packages/spark_ds41`, Python 3.14.10, PyTorch 2.16, CUDA 13.5.37, TileLang
    0.1.16, Triton 3.9.0, NCCL 2.32.3+cuda13.5. Merged adapters from `dsv41-train`
    serve directly on `spark-ds41f:1209` with zero retraining. Training inside
    `1209` passed 8-rank Gate 0 (`21.95 GB/s` AllReduce), and requires adding
    dual-path fallback imports from `vllm.models.deepseek_v4_1.tilelang.{engram_hash,gemm}`
    to `spark_ds41.tilelang.{engram_hash,gemm}` before running Gates 1-3 on `1209`.
- **Verified Gate 4 reproduction:** Full 2-epoch / 140-step (`34.37M` tokens,
  `33.97h`, `337.4 tok/s`, peak CUDA `106.70 GiB`, `0` non-finite/skipped steps)
  8-Spark SFT run beat the hosted Tinker reference at every matched validation
  checkpoint (`0.6940 -> 0.5795` best at step 130, `0.5809` final vs Tinker
  `0.5880` at step 120), merged cleanly via `dsv41_train.cli merge` (`41` patched
  shards, `121` tensors, `rel_delta 0.0023-0.0071`), and passed live `tp4-switched`
  serving verification on `spark-ds41f:1209`.

## Offline commands (no GPUs required)

```bash
# Check EP=8/VP=8 alignment and 256K unified-memory plan
python -m dsv41_train.cli plan --world-size 8 --seq-len 243042

# Verify Tinker-format dataset SHA-256 provenance, counts, and memory plan
python -m dsv41_train.cli smoke-test --data-dir /path/to/data --name my-dataset

# Merge a flat PEFT adapter onto a base 1017 checkpoint (verified MXFP8 + BF16)
python -m dsv41_train.cli merge \
  --base-dir /var/tmp/models/DeepSeek-V4.1-Flash-1017 \
  --adapter-dir /runs/my-run/checkpoints/final \
  --output-dir /var/tmp/models/DeepSeek-V4.1-Flash-1017-merged

# Run full unit + 2-rank distributed Gloo test suite (59 tests)
pytest -v
```

## 8-Spark cluster setup & commands (run from rank 0, serving stopped first)

Copy `cluster.env.example` to `cluster.env` (gitignored) and set your 8 node LAN
IPs, fabric node numbers (`NODE_NUM`), `MASTER_ADDR`, and `SSH_USER`. Always
verify serving containers and bare-metal GPU processes are stopped and
`MemAvailable >= 108 GiB` + dual-rail RoCE GID 3 on all 8 nodes first.

```bash
# Cluster status
scripts/train_8x.sh status

# Gate 0: NCCL fabric health + direct byte-offset sharded 1017 load
scripts/train_8x.sh gate0

# Gate 1: 40-layer forward NLL + zero-init LoRA bit-identity
scripts/train_8x.sh gate1 --tokens-jsonl /runs/val.tokens.jsonl

# Gate 2: segment-checkpointed vs uncheckpointed gradient parity
scripts/train_8x.sh gate2 --seq-len 1024

# Gate 3: 243K-token full forward + backward + AdamW memory & fabric stress
scripts/train_8x.sh gate3 --seq-len 243042

# Production LoRA SFT run using pre-tokenized splits
scripts/train_8x.sh train \
  --output-dir /runs/my-run \
  --train-tokens-jsonl /runs/data/train.tokens.jsonl \
  --val-tokens-jsonl /runs/data/val.tokens.jsonl \
  --lora-rank 32 --lora-alpha 64 \
  --batch-size 4 --epochs 2 --lr 1e-4 --lr-schedule linear \
  --loss-weighting example \
  --eval-every 10 --save-every 10 --backend sm121
```

### Pre-tokenizing datasets inside `spark-ds41f:1120`

`spark-ds41f:1120` does not bundle `tinker_cookbook`. To convert chat JSONL into
`--train-tokens-jsonl` / `--val-tokens-jsonl` with exact loss-token parity,
render each row using
`vllm.tokenizers.deepseek_v41_encoding.render_message(..., thinking_mode="thinking", drop_thinking=False)`
inside `spark-ds41f:1120`. Each output line is `{"ids": [...], "loss_weights": [...]}`.

### Resuming from a checkpoint

`/runs` mounts each Spark's local NVMe (`$HOME/dsv41-train-runs`).
- Rank 0's `checkpoints/<step>/adapter_model.safetensors` and `adapter_config.json`
  are **complete and self-contained** (all-gathered VP `head.weight.lora_B`) for
  merging with `python -m dsv41_train.cli merge`.
- Resuming with `--resume-from /runs/<run>/checkpoints/step-XXXXXX` requires each
  rank's local `trainer_state_rank{0..7}.pt` and `step.json` on all 8 Sparks and
  validates matching `world_size`, `rank`, `step`, shared `generation` UUID,
  hyperparameters (`lora_rank`, `lora_alpha`, `batch_size`, `epochs`,
  `learning_rate`, `lr_schedule`, `loss_weighting`, `seed`), and
  `dataset_fingerprint` / `model_fingerprint`.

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

- `dsv41_train/config.py`, `sharding.py`, `loader.py`, `fabric.py`: 1017 config,
  EP/VP/Engram sharding contracts, direct byte-offset streaming safetensors
  loader, and NCCL/Gloo process-group setup + Gate 0 fabric check.
- `dsv41_train/dataset.py`: Pre-tokenized JSONL loader and Tinker bundle
  provenance/SHA-256 validator.
- `dsv41_train/quant.py`: `mm_f32`/`bmm_f32`, lossless Triton MXFP4->BF16 dequant,
  `mxfp8_gemm` with GC-safe packed-scale cache, and `_LinearQuantOrBF16Fn`.
- `dsv41_train/ops/`: `attention.py` (CSA2 Sparse MLA + SWA halo + sparse indexer),
  `moe.py` (EP=8 `sqrtsoftplus` router + single-sort BF16 TC MoE + skew subwaves),
  `mhc.py` (4-stream lagged mHC + 20-iter Sinkhorn), `engram.py` (native 1017
  hash + sharded lookup + gate), `rope.py` (YaRN/plain RoPE).
- `dsv41_train/kernels/`: `sparse_mla_bwd.py`, `moe_mxfp4_bwd.py`.
- `dsv41_train/model.py`: 40-layer `DeepSeekV41Model`, `LoRAAdapter` (FP32 params,
  FP64 global grad norm, rank-0 broadcast), SP+VP chunked CE, and 4-layer segment
  checkpointing.
- `dsv41_train/trainer.py`, `peft_io.py`, `gate1.py`, `gate2.py`, `gate3.py`,
  `cli.py`: SFT loop, atomic `progress.json` and `metrics.jsonl` telemetry, flat
  PEFT export, verified MXFP8/BF16 merge (`cli merge`), resumable checkpoints,
  and Gates 0-3 verification runners.
- `dsv41_train/monitor.py`: Live web telemetry server and dashboard UI.
- `scripts/train_8x.sh`, `scripts/launch-rank.sh`: 8-Spark orchestrator (SSH
  ControlMaster, bounded probe timeouts, retryable unreachable polls, parallel
  `stop_all`, `108 GiB` preflight, `--memory=112g --memory-swap=112g`).

## Docs

- `docs/handoff.md`: Current verified state, next workstreams, `spark-ds41f:1209`
  migration notes, and operational recipes for picking up the project.
- `docs/architecture-spec.md`: End-to-end distributed layout, memory plan,
  checkpoint/telemetry contracts, and Gates 0-4 verification spec.
- `docs/audit-spark-ds41f.md`: Verified audit of `spark-ds41f`, `TileKernels`
  v2.0.0, and `DeepSeek-V4.1-Flash-1017`.
