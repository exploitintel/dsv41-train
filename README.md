# dsv41-train

Distributed **8-node or 4-node NVIDIA DGX Spark** LoRA SFT training suite for
`DeepSeek-V4.1-Flash` (`1214`, backward-compatible with `1017`) on GB10
(`sm_121a`) unified memory, supporting **full 256K context (`243,042` -
`262,144` tokens per example)** over switched 200GbE RoCE v2 or a switchless
4-node DAC ring.

## Highlights

- **Same container for tokenizing, training, merging, and serving:** runs
  directly inside [`spark-ds41f:1214`](https://github.com/christopherowen/spark-ds41f)
  with zero custom image build.
- **Full 256K context on 8 Sparks or 4 Sparks (`0` swap under `112 GiB` cap):**
  keeps routed experts in native MXFP4 and dense/attention linears in native
  MXFP8 (`0` BF16 weight inflation), combines 3-tier headroom-gated adaptive
  checkpointing on 8 Sparks with on-demand NVMe Engram lookup
  (`DSV41_ENGRAM_ON_DISK=1`) and lossless NVMe segment-boundary spilling
  (`DSV41_SPILL_BOUNDARIES=auto`) on 4 Sparks.
- **End-to-end dataset prep, linter, and V4.1 chat tokenizer:**
  `prepare-dataset` chunks `> 240K` multi-turn sessions at closed tool-call
  boundaries and performs zero-leakage group-stratified splitting;
  `check-dataset` audits tool calls, group overlap, secrets/private IPs,
  repetition loops, and decodes colorized loss-mask previews; `tokenize`
  encodes `<think>` reasoning, DSML tool calls, and control-token escaping
  identically to live vLLM serving; and `merge` exports standalone MXFP8
  checkpoints ready for `tp4` or `tp8` serving.
- **Zero-dependency live web monitor & Loss-Mask Studio (`:8765`):** host-only
  Python dashboard (`4-Spark` or `8-Spark`) with multi-run and reference
  switching, token-exact ETA, Train/Val NLL curves, stratified per-group
  validation (`val_nll_by_group`), Best-Val checkpoint commands, per-Spark
  hardware health, and an interactive Dataset & Loss-Mask Studio tab.

## Prerequisites

1. **Cluster hardware:** 8x or 4x NVIDIA DGX Spark (`128 GB` unified LPDDR5x,
   dual-rail ConnectX-7 200GbE RoCE v2 via a switch or a direct 4-node DAC ring),
   with passwordless SSH from Rank 0 (head node) to all participating nodes.
2. **Runtime container (`spark-ds41f:1214`) on every node:** built from
   [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)
   (bundles Python 3.14, PyTorch 2.16+cu135, CUDA 13.5, TileLang 0.1.16+,
   Triton 3.9, NCCL 2.32.3, and `vllm.tokenizers.deepseek_v41`).
3. **Base checkpoint on every node's local NVMe:** `DeepSeek-V4.1-Flash-1214`
   staged at `/var/tmp/models/DeepSeek-V4.1-Flash-1214` (48 safetensors shards +
   `model.safetensors.index.json` + tokenizer files).
4. **Idle GPUs before training:** stop any serving containers or bare-metal GPU
   processes on the participating Sparks first (`scripts/train_8x.sh` enforces
   `0` active GPU workloads and `MemAvailable >= 108 GiB` during preflight).

## Quickstart (End-to-End)

### 1. Configure `cluster.env` on Rank 0

Clone this repository to `$HOME/dsv41-train` on Rank 0 (`scripts/train_8x.sh`
automatically syncs the code tree to worker ranks on launch), then copy
`cluster.env.example` to `cluster.env` (gitignored):

```bash
cp cluster.env.example cluster.env
cp nodes.json.example nodes.json   # optional: used by the web monitor UI
```

Set `SSH_USER`, `WORLD_SIZE` (`8` or `4`), `ALL` (node LAN/fabric IPs), and
`NODE_NUM`. For **4 Sparks**, uncomment `DSV41_ENGRAM_ON_DISK="1"` (and the
switchless ring block if cabled as a direct 4-node DAC ring without a switch).

### 2. Prepare, Audit, and Tokenize Chat JSONL (`messages` + optional `tools`)

Each input JSONL line is an OpenAI-compatible conversation object
`{"messages": [...], "tools": [...], "group": "..."}`. Assistant turns support
`reasoning_content` (or `reasoning`), structured
`[{"type": "thinking", ...}, {"type": "text", ...}]` blocks, `tool_calls`, and
optional per-turn `"trainable": false` or `"weight"` overrides. See
[`docs/dataset-guide.md`](docs/dataset-guide.md) for the full curation, 240K
closed-tool chunking, anchor-mixing, and loss-mask inspection guide.

To chunk `> 240K` traces at closed tool boundaries, split `train`/`val` by
`group` with zero leakage, audit structure/hygiene, and emit V4.1
`.tokens.jsonl` in one step inside `spark-ds41f:1214`:

```bash
docker run --rm --entrypoint python3 \
  -v /var/tmp/models/DeepSeek-V4.1-Flash-1214:/model:ro \
  -v "$HOME/dsv41-train:/opt/dsv41-train:ro" \
  -v "$HOME/dsv41-train-runs:/runs:rw" \
  -e PYTHONPATH=/opt/dsv41-train:/opt/spark-ds41f/candidate/vllm \
  spark-ds41f:1214 -m dsv41_train.cli prepare-dataset \
    --model-dir /model \
    --input-jsonl /runs/raw/traces.jsonl \
    --output-dir /runs/data \
    --name my-sft \
    --chunk-tokens 240000 --max-seq-len 262144 --val-ratio 0.10 \
    --tokenize
```

Or audit and visually inspect supervised vs masked token spans on any existing
dataset (works on host Python 3 without GPU or `vllm`):

```bash
python3 -m dsv41_train.cli check-dataset \
  --train-jsonl $HOME/dsv41-train-runs/data/my-sft.train.tokens.jsonl \
  --val-jsonl $HOME/dsv41-train-runs/data/my-sft.val.tokens.jsonl \
  --model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214 \
  --inspect-row 0
```

*(If your `train.jsonl` and `val.jsonl` are already split and `<= 262,144`
tokens, you can also invoke `dsv41_train.cli tokenize` directly on each file.)*

### 3. Qualify Cluster Fabric & Sharded Weight Loading

```bash
# Confirm all ranks are reachable, idle, and have >= 108 GiB MemAvailable
scripts/train_8x.sh status

# Gate 0: verify 200GbE RoCE AllReduce/AllToAll bandwidth + rank-sharded 1214 load
scripts/train_8x.sh gate0
```

*(Optional full qualification gates: `gate1` forward parity, `gate2` 3-mode
checkpointed vs uncheckpointed gradient parity, and `gate3 --seq-len 243042`
full 256K forward + backward + AdamW stress step.)*

### 4. Launch LoRA SFT Training (+ Optional Web Monitor)

```bash
scripts/train_8x.sh train \
  --output-dir /runs/my-sft-run \
  --train-tokens-jsonl /runs/data/my-sft.train.tokens.jsonl \
  --val-tokens-jsonl /runs/data/my-sft.val.tokens.jsonl \
  --lora-rank 32 --lora-alpha 64 \
  --batch-size 4 --epochs 2 --lr 1e-4 --lr-schedule linear \
  --loss-weighting example \
  --eval-every 20 --save-every 20 --backend sm121
```

To watch the run and browse the Dataset & Loss-Mask Studio in a browser
(`http://<rank0-ip>:8765/`), start the zero-GPU host monitor on Rank 0:

```bash
PYTHONPATH=$HOME/dsv41-train python3 -m dsv41_train.monitor \
  --run-dir $HOME/dsv41-train-runs/my-sft-run \
  --runs-root $HOME/dsv41-train-runs \
  --dataset-dir $HOME/dsv41-train-runs/data \
  --model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214 \
  --nodes-file $HOME/dsv41-train/nodes.json \
  --host 0.0.0.0 --port 8765
```

### 5. Merge Adapter & Serve on `spark-ds41f:1214`

Rank 0 writes a complete, self-contained flat PEFT adapter (`adapter_config.json`
+ `adapter_model.safetensors`, ~147 MB at `r=32`) under
`$HOME/dsv41-train-runs/<run>/checkpoints/<step-XXXXXX|final>/`. Merge it onto
the base checkpoint with verified block-32 MXFP8 requantization:

```bash
docker run --rm --entrypoint python3 \
  -v /var/tmp/models:/models:rw \
  -v "$HOME/dsv41-train:/opt/dsv41-train:ro" \
  -v "$HOME/dsv41-train-runs:/runs:ro" \
  -e PYTHONPATH=/opt/dsv41-train \
  spark-ds41f:1214 -m dsv41_train.cli merge \
    --base-dir /models/DeepSeek-V4.1-Flash-1214 \
    --adapter-dir /runs/my-sft-run/checkpoints/final \
    --output-dir /models/DeepSeek-V4.1-Flash-1214-merged
```

Only 41 of the 48 shards are modified (`121` target tensors); the 7 untouched
Engram/MTP shards (`model-00001..00002` and `model-00044..00048`, `~199 GiB`)
can be hardlinked (`ln -f`) locally from the base checkpoint on each serving
node instead of copying over the network.

## 8-Spark vs 4-Spark Modes

Both cluster sizes train the **exact same 121-target / 242-tensor LoRA adapter**
with identical numerical precision and exported PEFT format:

| Property | 8 Sparks (`WORLD_SIZE=8`) | 4 Sparks (`WORLD_SIZE=4`) |
| --- | --- | --- |
| **Parallelism** | `EP=8`, `SP=8`, `VP=8` (`48` experts/rank) | `EP=4`, `SP=4`, `VP=4` (`96` experts/rank) |
| **Engram tables (`189 GiB`)** | Row-sharded in unified RAM (`23.6 GiB/rank`) | On-demand local NVMe `preadv` (`DSV41_ENGRAM_ON_DISK=1`) |
| **Static weights / rank** | `65.31 GiB` | `75.48 GiB` |
| **Fabric topologies** | Switched dual-rail 200GbE RoCE v2 | Switched 200GbE RoCE v2 **or** switchless 4-node DAC ring (`DSV41_RING_EXCHANGE=1`) |
| **Long-context (`256K`) strategy** | 3-tier adaptive RAM checkpointing | Auto NVMe boundary spilling (`DSV41_SPILL_BOUNDARIES=auto`, `eff_seg=1`) |
| **Verified `243,042`-tok peak CUDA** | `104.67 - 105.20 GiB` reserved (`0` swap) | `108.30 - 108.61 GiB` reserved (`0` swap) |
| **Relative step wall-clock** | `1.0x` (`~505 tok/s` `<= 65K`, `~401 tok/s` mixed long traces) | `~2.0x - 2.3x` (`<= 128K` rows), `3.65x` (`243K` spilled step) |

## Verified Hardware Benchmarks (`DeepSeek-V4.1-Flash-1214` / `spark-ds41f:1214`)

- **Gate 0 (200GbE fabric & streaming loader):** `~23.0 - 23.2 GB/s` RoCE v2
  AllReduce, `~18.5 - 19.8 GB/s` AllToAll; `65.314 GiB/rank` (8 Sparks) and
  `75.482 GiB/rank` (4 Sparks, `DSV41_ENGRAM_ON_DISK=1`) after in-place MXFP4
  expert slab packing (`0.0 GiB` net reserved overhead, `0` swap).
- **Gate 1 (40-layer forward parity):** `zero_lora_max_diff = 0.0` bit-exact
  across all ranks; 8-Spark `mean_nll = 0.421135` (`2.98x` faster than uncached
  reference) and 4-Spark `mean_nll = 0.422482` (`|Delta| = 0.0013` nats).
- **Gate 2 (checkpointed vs uncheckpointed gradient parity across all 242 LoRA
  tensors, `seq_len = 1,024`):** `nll_diff = 0.0`, `min_cosine = 0.999304 - 0.999465`
  on 8 Sparks (`segment` + `adaptive`) and `0.998200 - 0.999391` on 4 Sparks
  (`segment` + `spilled` + `adaptive`).
- **Gate 3 (`seq_len = 243,042` full forward + backward + AdamW stress step):**
  passes across all ranks under `--memory=112g --memory-swap=112g` with `0` swap
  pages (`pswpin_delta = 0`, `pswpout_delta = 0`, `cgroup_swap_bytes = 0`):
  `693.3s` (`350.5 tok/s`, `105.20 GiB` peak reserved) on 8 Sparks and
  `2,529.4s` (`108.61 GiB` peak reserved, `33.0 GiB` `MemAvailable` after step)
  on 4 Sparks.
- **Multi-epoch 256K long-context agent SFT:** sustains `502 - 516 tok/s` on
  `1.4K - 65K` sequences and `~401 tok/s` across mixed `1.4K - 243K` multi-turn
  tool-use traces over 20+ hour continuous runs (`0` skipped/non-finite steps,
  `0` swap), outperforming matched cloud reference runs on held-out validation
  NLL and serving cleanly at `1M` context after MXFP8 merge.

## Architecture Summary

- **LoRA target contract (`121` targets, `242` FP32 tensors, `36.74M` params at
  `r=32`):** `layers.{0..39}.attn.{wq_a,wkv,wo_b}.weight` + vocab-parallel
  `head.weight`, trained with FP32 master weights, FP32 AdamW (`beta1=0.9`,
  `beta2=0.95`, `eps=1e-8`), and FP64 global VP-aware gradient clipping (`1.0`).
- **Loss weighting (`--loss-weighting {example,token}`, default `example`):**
  `example` weights every active sequence in a batch equally (`1 / active_rows`)
  so short turns are not drowned out by 200K-token traces; `token` weights by
  raw target-token count. Trailing zero-loss positions are causally trimmed
  before Phase 1 forward.
- **SM121 lossless kernels:**
  - **Hybrid MXFP4 MoE:** zero-copy in-place `w13`/`w2` slab packing, GPU-only
    `expert_offsets`, coalesced 512-byte EP metadata collectives (`0` host
    `.tolist()` syncs), fused grouped Triton MXFP4 Tensor Core GEMMs for
    `R <= 6,144`, and stacked-`w13` MXFP4 dequant + cuBLAS GEMMs + NaN-safe
    fused Triton SwiGLU for `R > 6,144`.
  - **MXFP8 linears & grouped `wo_a`:** TileLang `mxfp8_gemm` forward (with
    GC-safe packed UE8M0 scale cache), bit-exact fused Triton block-32 MXFP8
    dequant (`6.19x`) + cuBLAS BF16-in/FP32-out backward `dX`, 1-pass Triton
    RMSNorm `dx`, and chunked 8-way grouped `wo_a` (`2.54x`).
  - **CSA2 Sparse MLA:** sparse candidate-block BF16 indexer + contiguous-SWA
    Sparse MLA (`128` SWA + `512` indexed KV entries per query) with FP32
    score/LSE/`D = sum(p * dp)` accumulation and 127-token SP left-neighbor
    halo exchange.

## Offline Commands & Tests (No GPUs Required)

```bash
# Inspect EP/VP sharding and 256K unified-memory plan (8-Spark or 4-Spark)
python -m dsv41_train.cli plan --world-size 8 --seq-len 243042
DSV41_ENGRAM_ON_DISK=1 python -m dsv41_train.cli plan --world-size 4 --seq-len 243042

# Audit & inspect decoded loss-mask spans on chat or .tokens.jsonl
python -m dsv41_train.cli check-dataset --train-jsonl path/to/train.jsonl --inspect-row 0

# Run full unit + 2-rank distributed Gloo test suite
pytest -v
```

## Repository Layout & Docs

- `dsv41_train/config.py`, `sharding.py`, `loader.py`, `engram_disk.py`,
  `checkpoint_spill.py`, `fabric.py`: model & memory-plan config, EP/VP/Engram
  sharding rules, streaming byte-offset safetensors loader, 32-thread NVMe
  `DiskRows` Engram reader, unlinked-fd NVMe `SpilledBoundaryStore`, and
  NCCL/Gloo fabric setup + Gate 0.
- `dsv41_train/dataset.py`, `dataset_tools.py`: serving-identical V4.1 chat
  JSONL tokenizer (`cli tokenize`), closed-tool-boundary 240K chunker &
  zero-leakage group splitter (`cli prepare-dataset`), structural/hygiene
  auditor & `tokenizer.json` loss-mask visualizer (`cli check-dataset`), lazy
  byte-offset JSONL reader, and bundle provenance validator.
- `dsv41_train/quant.py`, `ops/`, `kernels/`: TileLang/Triton/cuBLAS MXFP8 &
  MXFP4 kernels, CSA2 Sparse MLA (`attention.py`, `sparse_mla_bwd.py`), EP MoE
  (`moe.py`, `moe_mxfp4_grouped.py`, `moe_mxfp4_bwd.py`), switchless ring
  exchange (`exchange.py`), 4-stream lagged mHC (`mhc.py`), Engram (`engram.py`),
  and YaRN/plain RoPE (`rope.py`).
- `dsv41_train/model.py`, `trainer.py`, `peft_io.py`, `gate{1,2,3}.py`,
  `monitor.py`, `cli.py`: 40-layer model, 3-tier adaptive & spilled-boundary
  backward engine, SFT loop, flat PEFT export & MXFP8 merger, Gates 1-3, live
  web dashboard, and CLI.
- `scripts/train_8x.sh`, `scripts/launch-rank.sh`: multi-node SSH/Docker
  orchestrator and RoCE v2 container launcher.
- [`docs/dataset-guide.md`](docs/dataset-guide.md): chat/tool/reasoning JSONL
  schema, anchor mixing, safe 240K closed-tool chunking (`prepare-dataset`),
  hygiene/leakage auditing & loss-mask visualization (`check-dataset`), and
  stratified per-group validation (`val_nll_by_group`).
- [`docs/operations.md`](docs/operations.md): cluster setup (8-Spark, 4-Spark,
  switchless DAC ring), tokenization options, checkpoint resume, web monitor &
  Loss-Mask Studio, and fast 41-shard merge + hardlink deployment guide.
- [`docs/architecture-spec.md`](docs/architecture-spec.md): DeepSeek-V4.1-Flash
  model contract, distributed `EP+SP+VP` dataflow, 8-Spark & 4-Spark 256K
  memory budgets, and verification gate specifications.

## License

MIT - see [`LICENSE`](LICENSE).
