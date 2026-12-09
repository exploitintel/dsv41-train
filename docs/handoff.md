# Agent Handoff: `dsv41-train`

Start here when picking up `dsv41-train` on an 8-node NVIDIA DGX Spark cluster.
All local cluster IPs and SSH usernames live strictly in gitignored `cluster.env`
and `nodes.json` (never committed to Git). For site-specific paths on the head
node, check `$HOME/dsv41-train-runs/HANDOFF.md` on rank 0.

## 1. Current Verified State

All five gates (**Gates 0-4**) are **VERIFIED PASS**:

- **Local unit + 2-rank Gloo suite:** `59` tests collected (`58 passed, 1 skipped`
  when `DSV41_REAL_REPORT_DIR` is unset).
- **Production 2-epoch SFT proof (Gate 4):**
  - `140/140` steps (`556/556` rows, `34,366,778` total tokens / `10,194,498`
    loss tokens), `33.97h` wall clock (`337.4 tok/s` avg), `0` non-finite or
    skipped steps, peak CUDA memory `106.70 GiB` max (`106.65 GiB` median).
  - Beat the hosted Tinker reference at every matched validation checkpoint:
    - Step 0: `0.694041` vs `0.695422` (`-0.001381`)
    - Step 20: `0.618157` vs `0.629138` (`-0.010981`)
    - Step 60: `0.591196` vs `0.599305` (`-0.008109`)
    - Step 100: `0.583961` vs `0.591164` (`-0.007203`)
    - Step 120: `0.580850` vs `0.588046` (`-0.007196`)
    - Best val NLL: **`0.579532`** (Step 130); Final val NLL: **`0.580877`** (Step 140).
  - Both `step-000130` and `final` PEFT exports (`242` FP32 tensors, `147 MB`)
    passed full finite/norm verification (`0` NaNs, `0` Infs, `0/121` zero `lora_B`).
- **MXFP8 + BF16 merge (`dsv41_train.cli merge`):**
  - Merged `final` onto unmodified `DeepSeek-V4.1-Flash-1017` in `9m 25s`
    (`41` patched shards / `276.6 GiB`, `121` tensors, `scaling = 2.0`,
    `rel_delta 0.00230..0.00709`, ceiling `UE8M0` scales preserved).
  - The `7` untouched Engram/MTP shards (`model-00001..00002`,
    `model-00044..00048`, `198.7 GiB`) are byte-identical to base `1017` and can
    be hardlinked (`ln -f`) on every serving node to save `~199 GiB` per node.
- **Serving (`spark-ds41f:1209`):**
  - Built and distributed `spark-ds41f:1209` across all 8 cluster nodes while
    preserving `spark-ds41f:1120` side by side.
  - Verified live `tp4-switched` serving on the merged checkpoint (`1M` context,
    `16.5 GiB` KV/rank): direct chat, thinking mode (`87.4 tok/s`, clean
    `reasoning` + `content`), and `weightless` (`GLP-27-L11-37-a3.5`, `106.5 tok/s`).
  - Note: canonical vLLM in `spark-ds41f:1209` emits thinking text in the
    `reasoning` response field (not `reasoning_content`).

## 2. Runtime Split: `spark-ds41f:1120` vs `spark-ds41f:1209`

- **Today's verified training image:** `spark-ds41f:1120` (default `IMAGE` in
  `scripts/train_8x.sh`, all Gates 0-4 passed).
- **Today's verified serving image:** `spark-ds41f:1209` (canonical vLLM `main` +
  `packages/spark_ds41`, Python `3.14.10`, PyTorch `2.16`, TileLang `0.1.16`,
  Triton `3.9.0`, NCCL `2.32.3+cuda13.5`).
- **What is needed to also run training inside `spark-ds41f:1209`:**
  - 8-rank Gate 0 (`--skip-load`) already passes on `spark-ds41f:1209` (`21.95 GB/s`
    AllReduce, `16.5-20.4 GB/s` AllToAll) and `Triton 3.9.0` is installed.
  - However, `1209` moved two runtime modules that `dsv41-train` imports lazily:
    - `vllm.models.deepseek_v4_1.tilelang.engram_hash` -> `spark_ds41.tilelang.engram_hash`
      (imported in `dsv41_train/ops/engram.py`)
    - `vllm.models.deepseek_v4_1.tilelang.gemm` -> `spark_ds41.tilelang.gemm`
      (imported in `dsv41_train/quant.py`)
    - (`vllm.tokenizers.deepseek_v41_encoding` did not move.)
  - Add a try/fallback import shim for both modules, use a separate `CACHE_DIR`
    for `1209` (Python `3.14` + TileLang `0.1.16`), and re-run Gates 1, 2, and 3
    before switching the `IMAGE` default (in both `scripts/train_8x.sh` and
    `scripts/launch-rank.sh`, also reviewing `launch-rank.sh`'s `PYTHONPATH`
    entry `/opt/spark-ds41f/candidate/vllm`) from `spark-ds41f:1120` to
    `spark-ds41f:1209`.

## 3. Standard Workflow for the Next Training Cycle

1. **Stop serving on all participating ranks** before launching any training or
   GPU gate (`scripts/train_8x.sh` refuses to start if any GPU process or
   container is live).
2. **Pre-tokenize new chat JSONL** inside `spark-ds41f:1120` or `1209` using
   `vllm.tokenizers.deepseek_v41_encoding.render_message(..., thinking_mode="thinking", drop_thinking=False)`
   to produce `--train-tokens-jsonl` and `--val-tokens-jsonl` (`{"ids": [...], "loss_weights": [...]}`).
3. **Train on 8 Sparks** from rank 0 (`scripts/train_8x.sh train ...`) and
   monitor via `python3 -m dsv41_train.monitor --run-dir ... --nodes-file nodes.json`.
   (Remember `dsv41-train` also supports `--resume-from` across local NVMe checkpoints.)
4. **Merge the chosen checkpoint** (`final` or lowest-val `step-XXXXXX`) onto
   unmodified `DeepSeek-V4.1-Flash-1017` using `docker run --rm --entrypoint "" ... python3 -m dsv41_train.cli merge`
   (must pass `--entrypoint ""` because `spark-ds41f` sets `ENTRYPOINT ["vllm"]`).
5. **Distribute merged shards over 200GbE** to serving ranks: rsync the merged
   directory excluding the `7` untouched shards (syncing all `41` patched shards
   plus all non-shard metadata/tokenizer files and `MERGE_REPORT.json`), then
   hardlink (`ln -f`) those `7` untouched shards (`model-00001..00002`,
   `model-00044..00048`) locally from base `1017`.
6. **Restore serving** on `spark-ds41f:1209` and verify direct + thinking +
   `weightless` replies.

## 4. Open Next Workstreams

1. **Head-to-head behavioral eval:** Evaluate the Spark-trained merged model
   against the hosted Tinker merged baseline on real downstream tasks (and
   optionally compare `final` vs `step-000130`, which hit `0.5795` val NLL).
2. **`spark-ds41f:1209` training shim:** Add `spark_ds41.tilelang.{engram_hash,gemm}`
   fallback imports in `dsv41_train/ops/engram.py` and `dsv41_train/quant.py` and
   verify Gates 1-3 on `spark-ds41f:1209` so `1120` is no longer needed for training.
3. **Next dataset SFT run:** Run the next domain dataset locally on 8 Sparks
   using the validated pipeline above.
4. **Optional `tp6-switched` / `tp8-switched` serving:** All 8 nodes already have
   `spark-ds41f:1209` loaded; scaling serving from 4 to 6 or 8 nodes only requires
   syncing the 41 patched shards (`277 GiB`) to the remaining nodes (8 nodes puts
   Engram fully in RAM and reaches `~137 tok/s` prose / `161 tok/s` code `c1`).
5. **Optional recurrent/anchor adapter experiments (AC7.1):** Once
   `spark-ds41f#1357` rebases onto `spark-ds41f:1209`, 1-Pass Anchor-Only
   (`VLLM_DS41_LOOP_ANCHOR_ONLY=1`, `VLLM_DS41_LOOP_ANCHOR_1PASS=1`) can be A/B
   tested directly on top of a merged `dsv41-train` checkpoint, or integrated
   frozen into `dsv41-train` (`L23->24` mHC mixer + `L24-37` LoRAs).

## 5. Non-Negotiable Safety Rules

- Never touch nodes outside your configured `cluster.env` / `nodes.json`.
- Never run training beside live serving containers.
- Never `rsync --delete` into the head node's `~/dsv41-train/` while training
  containers are running (bind-mounted read-only at `/opt/dsv41-train:ro`).
- Never commit real LAN IPs, SSH usernames, datasets, checkpoints, adapters, or
  personal author metadata (commit strictly as `Exploit Intel <dev@exploit-intel.com>`).
