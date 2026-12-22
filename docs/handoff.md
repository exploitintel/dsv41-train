# Agent Handoff: `dsv41-train`

Start here when picking up `dsv41-train` on an 8-node or 4-node NVIDIA DGX Spark
cluster. All local cluster IPs and SSH usernames live strictly in gitignored
`cluster.env` and `nodes.json` (never committed to Git). For site-specific paths
on the head node, check `$HOME/dsv41-train-runs/HANDOFF.md` on rank 0.

## 1. Current Verified State (`DeepSeek-V4.1-Flash-1214` / `spark-ds41f:1214`)

All verification gates (**Gates 0-4** on 8 Sparks and **Gates 0-3 up to `243,042`
tokens** on 4 Sparks) and the lossless `1214` SM121 speedup suite are **VERIFIED PASS**:

- **Local unit + 2-rank Gloo suite:** `104` tests collected (`103 passed, 1 skipped`
  when `DSV41_REAL_REPORT_DIR` is unset), covering MXFP8 Triton dequant exactness,
  grouped `wo_a` chunked forward/backward, hybrid MXFP4 MoE + fused Triton SwiGLU,
  3-tier adaptive checkpointing, 2-round switchless ring row exchange, 32-thread
  NVMe `DiskRows` Engram lookup, unlinked-fd NVMe `SpilledBoundaryStore` bit-exact
  roundtrips, and 2-rank EP/SP gradient parity.
- **Unified `spark-ds41f:1214` runtime (training + merge + serving):**
  - `scripts/train_8x.sh` and `scripts/launch-rank.sh` default directly to
    `IMAGE=spark-ds41f:1214`, `MODEL_DIR=/var/tmp/models/DeepSeek-V4.1-Flash-1214`,
    and `CACHE_DIR=$HOME/dsv41-train-cache-1214`.
  - `dsv41_train/quant.py` and `dsv41_train/ops/engram.py` resolve
    `spark_ds41.tilelang.{engram_hash,gemm,norm,pdl}` first and fall back
    transparently to legacy `vllm.models.deepseek_v4_1.tilelang` images.
- **8-Spark `1214` Gates 0-3 & paired `cyber-v4` empirical benchmark:**
  - **Gate 0:** `~23.2 GB/s` RoCE v2 AllReduce, `~19.6 GB/s` AllToAll, `65.314 GiB`
    flat `memory_reserved()` after in-place MXFP4 expert slab packing (`0.0 GiB`
    net reserved overhead), `0` swap.
  - **Gate 1 (`val_bench_8`):** `zero_lora_max_diff = 0.0`, `mean_nll = 0.421135`
    vs `0.420017` baseline (`|Delta| = 0.001118 < 0.005`), **`14.87s` vs `44.38s`
    (`2.98x` faster)**.
  - **Gate 2 (`seq_len = 1,024`, dual-mode `segment` + `adaptive` vs uncheckpointed
    autograd across all 242 LoRA tensors):** `nll_diff = 0.0`,
    `min_cosine = 0.999304 - 0.999465`, `max_rel_l2 = 0.023991`.
  - **Gate 3 (`seq_len = 243,042` 256K stress step):** `verdict: "pass"` on 8/8
    ranks, `peak_cuda_alloc_gib = 101.482`, `peak_cuda_reserved_gib = 104.674 - 105.201`
    (`<= 110.0 GiB` cap), `cgroup_swap_bytes = 0`, `pswpin_delta = 0`,
    `pswpout_delta = 0`, **`693.3s` vs `824.1s` baseline (`350.5 tok/s`, `1.19x` faster)**.
  - **Paired 2-step real `cyber-v4` run (`8` rows / `438,085` train tokens +
    `2 x 207,239` val tokens):**
    - `1.4K - 61K` rows (Tier 1): **`1.43x - 2.23x` faster** (`> 505 - 520 tok/s`
      sustained on `11K - 61K` rows vs `~355 tok/s` baseline; Step 1 `334.60s -> 231.83s`,
      `1.44x` faster).
    - `89K` row (Tier 2): **`1.22x` faster** (`254.16s -> 209.12s`, `425.6 tok/s`).
    - `204K` row (Tier 3): **`1.15x` faster** (`625.93s -> 542.39s`, `376.7 tok/s`).
    - Quality parity: Step 0 `test/nll` `0.750720` vs `0.750842` (`|Delta| = 0.000122`),
      Step 1 `train_mean_nll` `0.847741` vs `0.847845`, Step 2 `train_mean_nll`
      `0.840813` vs `0.840921` (`0.013%`), Step 2 `test/nll` `0.747591` vs
      `0.745229`, cluster peak `98.953 GiB`, `0` swap, `242/242` exported PEFT
      tensors finite and non-zero (`lora_A` `min_cosine = 0.999991`).
- **4-Spark `1214` 256K Gates 0-3 (`WORLD_SIZE=4`, `DSV41_ENGRAM_ON_DISK=1`,
  `DSV41_SPILL_BOUNDARIES=auto`):**
  - **Gate 0:** `22.94 - 23.05 GB/s` RoCE v2 AllReduce, `18.54 - 19.78 GB/s`
    AllToAll, `24,298` tensors (`96` routed experts/layer/rank), `75.482 GiB`
    static weights (`75.49 GiB` CUDA reserved), `0` swap.
  - **Gate 1 (`val_bench_8`):** `zero_lora_max_diff = 0.0`, `mean_nll = 0.422482`
    (`|Delta| = 0.001347 < 0.005` vs 8-Spark `0.421135`).
  - **Gate 2 (`seq_len = 1,024`, 3-mode `segment` + `spilled` + `adaptive` vs
    uncheckpointed autograd across all 242 LoRA tensors):** `nll_diff = 0.0`,
    `min_cosine = 0.998200 - 0.999391`, `max_rel_l2 = 0.028188`, `failures = []`.
  - **Gate 3 (`seq_len = 243,042`, `T_local = 60,761`/GPU 256K stress step):**
    `verdict: "pass"` on 4/4 ranks, `mean_nll = 12.354322`, `grad_norm = 0.351010`,
    `peak_cuda_alloc_gib = 103.444`, `peak_cuda_reserved_gib = 108.299 - 108.611`
    (`<= 110.0 GiB` cap), `mem_avail_after_gib = 32.98 - 33.03 GiB`,
    `cgroup_swap_bytes = 0`, `pswpin_delta = 0`, `pswpout_delta = 0`,
    `elapsed_s = 2,529.4s`.
- **Full 2-epoch SFT & merge/serve proof (Gate 4):**
  - `140/140` steps (`556/556` rows, `34,366,778` total tokens / `10,194,498`
    loss tokens, `0` non-finite or skipped steps) beat hosted Tinker at every
    matched validation checkpoint (`0.6940 -> 0.5795` best at Step 130 vs Tinker
    `0.5880`), merged cleanly via `dsv41_train.cli merge` (`41` patched shards,
    `121` tensors, `7` untouched Engram/MTP shards `model-00001..00002` and
    `model-00044..00048` byte-identical and hardlinkable), and served live on
    `tp4` (`1M` context, thinking mode `reasoning` + `content` and `weightless`).

## 2. Standard Workflow for a Training Cycle on `spark-ds41f:1214`

1. **Configure `cluster.env` and `nodes.json` on rank 0** from
   `cluster.env.example` / `nodes.json.example` (gitignored; set `WORLD_SIZE=8`
   or `WORLD_SIZE=4`, and set `DSV41_ENGRAM_ON_DISK="1"` when `WORLD_SIZE=4`,
   plus `DSV41_RING_EXCHANGE="1"`, `SKIP_ROCE_GID_CHECK="1"`,
   `NCCL_CROSS_NIC="1"`, and `NCCL_IB_SUBNET_PREFIX_LEN="30"` on switchless
   4-node DAC rings) and stop any live serving containers on the participating
   Sparks (`scripts/train_8x.sh` refuses to start if any GPU process or
   container is running).
2. **Pre-tokenize chat JSONL** inside `spark-ds41f:1214` (`--entrypoint python3`)
   using `vllm.tokenizers.deepseek_v41_encoding.render_message(..., thinking_mode="thinking", drop_thinking=False)`
   to emit `--train-tokens-jsonl` and `--val-tokens-jsonl`
   (`{"ids": [...], "loss_weights": [...]}`).
3. **Launch training from rank 0** (`scripts/train_8x.sh train ...`, adaptive
   checkpointing enabled by default; pass `--no-adaptive-checkpointing` to force
   fixed segments) and optionally run the host web monitor:
   `PYTHONPATH=$HOME/dsv41-train python3 -m dsv41_train.monitor --run-dir $HOME/dsv41-train-runs/<run> --nodes-file $HOME/dsv41-train/nodes.json`.
4. **Merge the chosen checkpoint** (`final` or lowest-val `step-XXXXXX`) onto
   unmodified `/var/tmp/models/DeepSeek-V4.1-Flash-1214`:
   ```bash
   docker run --rm --entrypoint python3 \
     -v /var/tmp/models:/models:rw \
     -v "$HOME/dsv41-train:/opt/dsv41-train:ro" \
     -v "$HOME/dsv41-train-runs:/runs:ro" \
     -e PYTHONPATH=/opt/dsv41-train \
     spark-ds41f:1214 -m dsv41_train.cli merge \
       --base-dir /models/DeepSeek-V4.1-Flash-1214 \
       --adapter-dir /runs/<run>/checkpoints/final \
       --output-dir /models/DeepSeek-V4.1-Flash-1214-merged
   ```
5. **Distribute merged shards over 200GbE** to target serving nodes: `rsync`
   the `41` patched shards plus metadata/tokenizer files and `MERGE_REPORT.json`,
   then hardlink (`ln -f`) the `7` untouched Engram/MTP shards
   (`model-00001..00002`, `model-00044..00048`, `~199 GiB`) locally from base
   `DeepSeek-V4.1-Flash-1214`.
6. **Start serving** on `spark-ds41f:1214` and verify direct chat, thinking
   (`reasoning` + `content`), and `weightless`.

## 3. Where Performance Stands & Optional Future Work

- **At hardware roofline (diminishing returns):** MXFP8 Triton dequant (`6.19x`),
  grouped `wo_a` (`2.54x`), hybrid MXFP4 MoE (`1.88x - 3.24x`), and `1`
  routed-MoE forward pass per layer (`<= 163K` tokens) are already near GB10's
  `273 GB/s` LPDDR5x bandwidth and SM121 Tensor Core ceilings.
- **Only remaining meaningful kernel opportunity (`~20% - 35%` on `32K - 256K`
  long-context rows, optional):** `dsv41_train/ops/attention.py` and
  `dsv41_train/kernels/sparse_mla_bwd.py` currently gather `[128, 512, 576]`
  (`75 MiB`) indexed KV blocks into DRAM per `128`-query chunk and run
  `compress_kv_latent_sp` projections in FP32. If long-context local training
  volume ever justifies higher kernel complexity, a split-`576` (`512 + 64`)
  fused Triton Flash-Sparse-MLA forward/backward kernel + BF16 `mm_f32` KV
  compressor on a dedicated topic branch is the single remaining lever.

## 4. Non-Negotiable Safety Rules

- Never touch nodes outside your configured `cluster.env` / `nodes.json`.
- Never run training beside live serving containers on the same Sparks.
- Never `rsync --delete` into the head node's `~/dsv41-train/` while training
  containers are running (bind-mounted read-only at `/opt/dsv41-train:ro`).
- Never commit real LAN IPs, SSH usernames, datasets, checkpoints, adapters, or
  personal author metadata (commit strictly as `Exploit Intel <dev@exploit-intel.com>`).
