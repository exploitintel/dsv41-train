# Operations, Checkpointing, Merge & Serving Guide

Practical operational guide for running `dsv41-train` on an 8-node or 4-node
NVIDIA DGX Spark cluster with `spark-ds41f:1214` and `DeepSeek-V4.1-Flash-1214`.
All site-specific IPs and SSH usernames belong strictly in gitignored
`cluster.env` and `nodes.json`.

## 1. Cluster Topologies (`cluster.env`)

Copy `cluster.env.example` to `cluster.env` on Rank 0 (the head node where you
run `scripts/train_8x.sh`). Three cluster topologies are supported out of the
box:

### A. 8-Spark Switched 200GbE RoCE v2 (Default, Fastest)
- `WORLD_SIZE=8`, `ALL=(...)` with 8 node IPs, `NODE_NUM=(1 2 3 4 5 6 7 8)`.
- Engram tables (`189 GiB`) are row-sharded in unified RAM (`23.6 GiB/rank`);
  static weight footprint is `65.31 GiB/rank`.

### B. 4-Spark Switched 200GbE RoCE v2 (`256K` Context)
- `WORLD_SIZE=4`, `ALL=(...)` with 4 node IPs, `NODE_NUM=(1 2 3 4)`.
- Set `DSV41_ENGRAM_ON_DISK="1"` and `DSV41_SPILL_BOUNDARIES="auto"`.
- Static weight footprint is `75.48 GiB/rank` (`96` MXFP4 experts/layer/rank);
  sequences up to `~128K` run in RAM and sequences up to `256K` (`243,042`+
  tokens) automatically stream inactive segment boundaries to an unlinked file
  on local NVMe (`/runs`) with `0` swap.

### C. 4-Spark Switchless Direct-Attach (DAC) Ring (`256K` Context)
When 4 Sparks are cabled directly in a 4-node ring without a 200GbE switch
(each node connected to two neighbors over `/30` point-to-point links), add:

```bash
WORLD_SIZE=4
DSV41_ENGRAM_ON_DISK="1"
DSV41_SPILL_BOUNDARIES="auto"
DSV41_RING_EXCHANGE="1"
SKIP_ROCE_GID_CHECK="1"
NCCL_CROSS_NIC="1"
NCCL_IB_SUBNET_PREFIX_LEN="30"
```

`DSV41_RING_EXCHANGE="1"` replaces full-mesh `all_to_all_single` in MoE token
dispatch/combine with a 2-round neighbor-only `batch_isend_irecv` exchange
(`dsv41_train/ops/exchange.py`) where opposite-rank traffic relays through an
adjacent neighbor.

## 2. Dataset Prep, Auditing & Tokenization (`prepare-dataset`, `check-dataset`, `tokenize`)

See [`docs/dataset-guide.md`](dataset-guide.md) for the complete schema,
anchor-mixing, 240K closed-tool-boundary chunking, and loss-mask inspection
cookbook.

- **Prepare & split raw multi-turn traces (`prepare-dataset`):** chunks `> 240K`
  trajectories at closed tool-call boundaries, performs a zero-leakage
  group-stratified train/val split, runs `check-dataset`, writes
  `<name>.{train,val}.jsonl` + `<name>.report.json`, and (with `--tokenize`
  inside `spark-ds41f:1214`) emits `<name>.{train,val}.tokens.jsonl`.
- **Audit & inspect loss masks (`check-dataset`):** validates roles, tool
  declarations/arguments/IDs, `0` train/val `"group"` overlap, secrets/private
  IPs, and 12-gram loops, and decodes colorized supervised vs masked token spans
  via `--inspect-row N` (works on host Python 3 using `tokenizer.json`).

To tokenize pre-split chat JSONL directly inside `spark-ds41f:1214` (CPU-only;
no `--gpus` flag required, so you can pre-tokenize even while GPUs are busy):

```bash
docker run --rm --entrypoint python3 \
  -v /var/tmp/models/DeepSeek-V4.1-Flash-1214:/model:ro \
  -v "$HOME/dsv41-train:/opt/dsv41-train:ro" \
  -v "$HOME/dsv41-train-runs:/runs:rw" \
  -e PYTHONPATH=/opt/dsv41-train:/opt/spark-ds41f/candidate/vllm \
  spark-ds41f:1214 -m dsv41_train.cli tokenize \
    --model-dir /model \
    --input-jsonl /runs/data/train.jsonl \
    --output-jsonl /runs/data/train.tokens.jsonl \
    --thinking-mode thinking \
    --train-on all-assistant \
    --max-seq-len 262144 \
    --overlong error
```

### Input Chat JSONL Format
Each line is a JSON object with `"messages"` (required) and optional `"tools"`,
`"response_format"`, `"thinking_mode"`, and `"reasoning_effort"`:
- **Assistant reasoning:** pass either `"reasoning_content": "..."` (or
  `"reasoning": "..."`) alongside string `"content"`, **or** pass structured
  content blocks `"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]`.
- **Tool use:** pass OpenAI-format `"tools"` at top level and `"tool_calls"` on
  assistant turns with corresponding `"role": "tool", "tool_call_id": "..."`
  result messages. `tokenize` merges and orders tool results identically to
  vLLM serving and escapes any literal `<think>` / `<|DSML|>` control spellings
  appearing inside user or tool text.
- **Per-turn loss masking:** `--train-on all-assistant` (default) supervises
  every assistant turn (`weight = 1.0`); `--train-on last-assistant` supervises
  only assistant turns after the final user message. Individual assistant
  messages may also set `"trainable": false` (skip supervision on that turn) or
  `"weight": 0.5` (custom turn weight).
- **Overlong handling (`--overlong {error,skip,truncate}`):** defaults to
  `error` so sequences exceeding `--max-seq-len` are caught immediately rather
  than silently truncated mid-tool-call.

## 3. Qualification Gates (`Gates 0 - 3`)

Before a first production run on a new cluster or image release, run the four
hardware gates from Rank 0:

1. **`scripts/train_8x.sh gate0`** (~1 min): verifies 200GbE RoCE `all_reduce`
   (`~23 GB/s`) and `all_to_all` (`~19 GB/s`) bandwidth, streams all rank-owned
   tensors (`65.31 GiB` on 8 Sparks, `75.48 GiB` on 4 Sparks), and asserts `0`
   cgroup/host swap.
2. **`scripts/train_8x.sh gate1 --tokens-jsonl /runs/data/val.tokens.jsonl`**
   (~15 - 30s): runs 40-layer SM121 forward NLL and verifies `zero_lora_max_diff == 0.0`
   bit-identity when LoRA `B` is zero-initialized.
3. **`scripts/train_8x.sh gate2 --seq-len 1024`** (~1 min): verifies gradient
   cosine similarity (`>= 0.995`, typically `0.9982 - 0.9995`) and `nll_diff == 0.0`
   across all 242 LoRA tensors for `segment`, `spilled`, and `adaptive`
   checkpointing against uncheckpointed autograd.
4. **`scripts/train_8x.sh gate3 --seq-len 243042`** (~12 min on 8 Sparks, ~42
   min on 4 Sparks): executes one full `243,042`-token forward + backward +
   AdamW optimizer step under `--memory=112g --memory-swap=112g` and enforces
   `peak_cuda_reserved_gib <= 110.0`, `cgroup_swap_bytes == 0`,
   `pswpout_delta <= 256`, and `pswpin_delta <= 1024`.

## 4. Checkpoints, Resuming & Live Monitor

`/runs` inside each container bind-mounts `$HOME/dsv41-train-runs` on each
Spark's local NVMe (not shared NFS):

- **Portable PEFT adapter on Rank 0:** every `--save-every` steps and at
  `final/`, Rank 0 all-gathers the vocab-parallel `head.weight.lora_B` slices
  and writes a complete, standalone `adapter_config.json` +
  `adapter_model.safetensors` (`242` FP32 tensors, ~147 MB at `r=32`) under
  `$HOME/dsv41-train-runs/<run>/checkpoints/<step-XXXXXX|final>/`.
- **Resuming an interrupted run (`--resume-from`):** every rank also saves its
  local FP32 master weights and AdamW `m`/`v` state to
  `trainer_state_rank{0..W-1}.pt` (~397 MB/rank) + `step.json` with a shared
  cross-rank `generation` UUID committed only after all ranks flush cleanly.
  Pass `--resume-from /runs/<run>/checkpoints/step-XXXXXX` to `scripts/train_8x.sh train`;
  resume verifies matching `world_size`, `rank`, `step`, `generation`,
  hyperparameters, dataset SHA-256 fingerprint, and base model fingerprint
  across all `W` Sparks before continuing.
- **Live web monitor & Dataset Studio (`dsv41_train.monitor`):** runs on Rank 0
  host Python 3, auto-adapts to `4-Spark` or `8-Spark` clusters, reads container
  cgroup swap directly from `/sys/fs/cgroup/system.slice/` (never calling
  `docker exec` into training containers), supports switching across sibling
  runs under `--runs-root` and comparing against `--reference-metrics` or any
  sibling run, highlights the **Best Val** checkpoint with one-click copyable
  `merge` / `--resume-from` commands, and serves the interactive **Dataset &
  Loss-Mask Studio** tab when `--dataset-dir` (or `--train-jsonl` /
  `--val-jsonl`) and optional `--model-dir` are supplied:
  ```bash
  PYTHONPATH=$HOME/dsv41-train python3 -m dsv41_train.monitor \
    --run-dir $HOME/dsv41-train-runs/my-sft-run \
    --runs-root $HOME/dsv41-train-runs \
    --dataset-dir $HOME/dsv41-train-runs/data \
    --model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214 \
    --nodes-file $HOME/dsv41-train/nodes.json \
    --ssh-user admin \
    --host 0.0.0.0 --port 8765 --poll-interval 10
  ```

## 5. Merging & Fast Multi-Node Serving Deployment

1. **Merge on one Spark** (~9 minutes, CPU/RAM-only `docker run`):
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
   `merge` patches the `121` target tensors across `41` safetensors shards
   (dequantizing block-32 MXFP8 -> FP32, adding `scaling * (B @ A)`, and
   requantizing to block-32 UE8M0 + E4M3; `head.weight` merges in exact FP32 ->
   BF16), copies non-target files, and writes `MERGE_REPORT.json`.
2. **Distribute over 200GbE to serving nodes without copying `199 GiB` of
   untouched Engram/MTP shards:**
   - `rsync` the `41` modified shards (`model-00003-of-00048.safetensors`
     through `model-00043-of-00048.safetensors`), config/tokenizer JSON files,
     and `MERGE_REPORT.json` to each target serving node.
   - On each target serving node, hardlink the `7` unmodified shards locally
     from `/var/tmp/models/DeepSeek-V4.1-Flash-1214`:
     ```bash
     for s in 00001 00002 00044 00045 00046 00047 00048; do
       ln -f "/var/tmp/models/DeepSeek-V4.1-Flash-1214/model-${s}-of-00048.safetensors" \
             "/var/tmp/models/DeepSeek-V4.1-Flash-1214-merged/model-${s}-of-00048.safetensors"
     done
     ```
3. **Serve on `spark-ds41f:1214`:** point your `tp4` or `tp8` vLLM serving
   container at `/var/tmp/models/DeepSeek-V4.1-Flash-1214-merged`.

## 6. Operational Safety Rules

- Never run training or qualification gates alongside active serving containers
  on the same Sparks.
- Never `rsync --delete` or edit files in Rank 0's `$HOME/dsv41-train/` while
  `dsv41-train` containers are running (it is bind-mounted live at
  `/opt/dsv41-train:ro`; only host-side `dsv41_train/monitor.py` runs outside
  the containers).
- Never commit real cluster IPs, hostnames, SSH usernames, datasets,
  checkpoints, or merged weights.
