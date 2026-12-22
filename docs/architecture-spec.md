# Architecture spec: `dsv41-train`

## 1. Goal and non-goals

**Goal:** Provide a stable, auditable local LoRA SFT training suite for `DeepSeek-V4.1-Flash-1214`
(backward-compatible with `1017`) on **8x or 4x NVIDIA DGX Spark** (GB10 `sm_121a`, 200GbE RoCE v2
switched fabric or switchless 4-node DAC ring) up to **256K context (`243,042`+ tokens)** that
replaces hosted Tinker (`train_tinker.py`) workflows locally.

**Non-goals (v1):**
- No RL / GRPO / live rollout engine (pure masked next-token LoRA SFT).
- No routed-expert or Engram weight updates (`train_mlp=False` matches `cyber-v3-ds`).
- No DSpark MTP draft head training (layers `40..42` are skipped).
- No multimodal vision-tower training (text traces only).

## 2. Input and output contract (drop-in for `tinker-ai-skill`)

### Inputs
- `--model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214` (staged on all `WORLD_SIZE` configured
  cluster nodes, verified 83/83 files).
- **Pre-tokenized JSONL (production path inside `spark-ds41f:1214`):**
  `--train-tokens-jsonl` and `--val-tokens-jsonl` (`{"ids": [...], "loss_weights": [...]}` per
  line), rendered with `spark-ds41f:1214`'s native `vllm.tokenizers.deepseek_v41_encoding.render_message`
  (`thinking_mode="thinking"`, `drop_thinking=False`) and verified against `<name>.report.json`
  loss-token counts. Trailing exact-zero `loss_weights` positions are causally trimmed before the
  forward pass.
- **Tinker bundle path (when `tinker_cookbook` is installed):**
  `--data-dir` + `--name` reading `<name>.train.jsonl`, `<name>.val.jsonl`, and
  `<name>.report.json`, verifying `files_sha256` and rendering provenance before loading weights.

### Training hyperparameters (defaulting to `cyber-v3-ds`)
- LoRA targets: `layers.{0..39}.attn.{wq_a,wkv,wo_b}.weight` + `head.weight` (121 targets, 242
  tensors), `rank=32`, `alpha=64` (configurable via `--lora-rank`, `--lora-alpha`), FP32 LoRA
  weights + FP32 master weights + FP32 AdamW optimizer states (`beta1=0.9`, `beta2=0.95`,
  `eps=1e-8`, `weight_decay=0.0`).
- Schedule: `--batch-size 4` (`microbatch=1` row x `grad_accum=4`, ceiling division includes
  partial final batch), `--epochs 2`, `--lr 1e-4`, `--lr-schedule linear`, FP64 global VP-aware
  gradient clipping `1.0` (broadcast from rank 0).
- Loss (`--loss-weighting {example,token}`, default `example`):
  - `example`: each active sequence in a batch contributes equal gradient weight `1 / active_rows`
    and `_evaluate_val_nll` averages per-row NLL (matching Tinker `cyber-v3-ds`'s
    `num_loss_tokens == num_sequences`).
  - `token`: exact token-weighted NLL across the batch (`loss_scale = rw_sum / total_w_step`).
  - Cross-entropy runs in 4,096-token chunks over vocab-parallel `head.weight` (never
    materializing `[T, 129280]` logits).

### Outputs & live telemetry
All paths below live under `--output-dir` (`/runs/<run>/` inside the container,
`$HOME/dsv41-train-runs/<run>/` on each Spark's local NVMe):
- `<output-dir>/metrics.jsonl` (strict JSON with non-finite floats sanitized to `null`): `step`,
  `epoch`, `train_mean_nll`, `test/nll`, `learning_rate`, `grad_norm`, `tokens`, `loss_tokens`,
  `train_step_s`, `step_s`, `eval_s`, `peak_mem_gib` (`MAX`-reduced across all ranks when
  `peak_mem_is_cluster_max=true`), `pswpin_delta`, `pswpout_delta`, `cgroup_swap_bytes`,
  `skipped_step`, plus optional W&B logging.
- `<output-dir>/progress.json`: atomic Rank-0 live state (`phase`, `step`, `epoch`, `microbatch`,
  `eval_row`, `current_seq_len`, `cumulative_tokens`, `cumulative_rows_done`,
  `total_rows_planned`, `tokens_per_s`, `eta_s`, `recent_rows` ring buffer) consumed by
  `dsv41_train/monitor.py`.
- `<output-dir>/checkpoints/step-XXXXXX/` (6-digit zero-padded step) and `final/`:
  - **Self-contained flat PEFT export on Rank 0:** `adapter_config.json` (`r`, `lora_alpha`) and
    `adapter_model.safetensors` (~147 MB FP32 / 36.74M params, all-gathered VP `head.weight.lora_B`)
    using flat `<mod>.lora_A.weight` and `<mod>.lora_B.weight` keys (no `.default.` infix) with
    `base_model.model.model.layers.<L>.self_attn.{wq_a,wkv,wo_b}` and double-model
    `base_model.model.model.lm_head`, directly mergeable via `python -m dsv41_train.cli merge`.
  - **Per-rank resumable state on local NVMe (`/runs` is per-Spark, not shared NFS):**
    `trainer_state_rank{0..W-1}.pt` (~397 MB/rank: FP32 master params including each rank's `1/W`
    VP slice of `head.weight.lora_B` + AdamW `m`/`v`) + `step.json`, written atomically via
    `fsync` + `os.replace` with a shared cross-rank `generation` UUID published only after all
    ranks succeed. `--resume-from` validates cross-rank `(step, generation)` equality, exact
    hyperparameter parity (`world_size`, `rank`, `lora_rank`, `lora_alpha`, `batch_size`, `epochs`,
    `learning_rate`, `seed`, `lr_schedule`, `loss_weighting`), and dataset/model fingerprints.

## 3. Distributed layout, kernels, and 256K memory plan (8 Sparks and 4 Sparks)

### Parallelism: `EP=W` + `SP=W` + `VP=W` (`WORLD_SIZE` in `{8, 4}`, 1 rank per Spark)
- **Expert Parallelism (`EP=8` or `EP=4`):** Each Spark loads `48` (`W=8`) or `96` (`W=4`) of `384`
  routed MXFP4 experts per layer (full `I=2304`, `H=5120`, zero tail tiles). Token dispatch/combine
  uses staggered `NCCL all_to_all_single` over switched dual-rail ConnectX-7 200GbE RoCE (GID 3,
  MTU 9000, `NCCL_ALGO=Ring`), or a 2-round neighbor-only row exchange (`ops/exchange.py`,
  `DSV41_RING_EXCHANGE=1`) on switchless 4-Spark DAC rings.
- **Sequence Parallelism (`SP=8` or `SP=4`):** For a worst-case row of `T = 243,042` tokens (up to
  `262,144`), each Spark owns `T_local = ceil(T / W)` (`30,381` on 8 Sparks, `60,761` on 4 Sparks)
  of the 4-stream mHC residual `[T_local, 4, 5120]`, RMSNorms, Engram mixing, and pre-dispatch MoE
  activations. Trailing pad tokens are isolated in forward and receive exact zero gradients in
  backward.
- **Query-Parallel CSA2 Sparse MLA (`SP=W` through attention):**
  - The 4 KV source layers (`[2, 8, 14, 20]`) all-gather compressed KV latents (`~0.64 GiB` total
    across all 4 sources). Every layer `0..39` runs a 127-token left-neighbor SWA halo exchange
    so all 40 `attn.wkv` LoRAs receive exact SWA `dKV`.
  - On `sm121` CUDA, Sparse MLA forward and backward (`ops/attention.py`, `kernels/sparse_mla_bwd.py`)
    use contiguous SWA slices (`query_chunk=256`, `sparse_q_chunk=128`), cuBLAS BF16-in/FP32-out
    (`mm_f32`/`bmm_f32`, `out_dtype=torch.float32`), zero inner-loop CUDA `.any().item()` host
    syncs, and chunked 8-way grouped `wo_a` (`mxfp8_gemm` `groups=8` forward + `4,096`-row chunked
    `bmm_f32` backward) so `Q @ K^T`, `dO @ V^T`, and `dp - D` keep full FP32 Tensor Core
    accumulation with bounded `0.50 GiB` scratch at `243K`.
  - Indexer uses sparse candidate-block BF16 scoring with monotonic host `max_k_end` bounds and
    vectorized `_deterministic_topk`.
- **MoE & MXFP8 Linear Kernels (`quant.py`, `ops/moe.py`, `kernels/moe_mxfp4_grouped.py`, `kernels/moe_mxfp4_bwd.py`):**
  - The `48` (`W=8`) or `96` (`W=4`) local routed experts per layer are packed in place into
    contiguous `w13` + `w2` MXFP4 slabs with per-layer `torch.cuda.empty_cache()` (`65.314 GiB` flat
    `memory_reserved()` on 8 Sparks; `75.482 GiB` on 4 Sparks with `DSV41_ENGRAM_ON_DISK=1`).
    `R <= 6,144` (`M_e <= 128`) dispatches through fused grouped Triton MXFP4 Tensor Core GEMMs
    with GPU-only `expert_offsets`; `R > 6,144` dispatches through single stacked-`w13` MXFP4
    dequant + cuBLAS Tensor Core GEMMs + NaN-preserving fused Triton SwiGLU.
  - MXFP8 dense/attention linears run `mxfp8_gemm` forward (with GC-safe packed UE8M0 scale cache)
    and bit-exact fused Triton `dequant_mxfp8_block32_bf16` + BF16-in/FP32-out GEMM backward `dX`
    (plus 1-pass Triton RMSNorm `dx`).
- **3-Tier Headroom-Gated Adaptive Checkpointing & 4-Spark NVMe Boundary Spilling (`model.py`, `checkpoint_spill.py`):**
  - Enforces `>= 8.0 GiB` headroom below `--available-gib` (`112.0` GiB default; Gate 3 asserts
    post-step `peak_cuda_reserved_gib <= --max-mem-gib 110.0`): Tier 1 (`T_local <= 8,192` when
    headroom permits) caches all 40 layers' sublayer states + `y_routed`; Tier 2
    (`8,192 < T_local <= 20,480`) caches 4-layer boundaries + all 40 `y_routed`; Tier 3 caches
    4-layer boundaries + top-10 and active 4-layer replay `y_routed` with mutable
    `entry_box`/`grad_box` lifetime clearing.
  - When `DSV41_SPILL_BOUNDARIES=1` or (`auto` + `DSV41_ENGRAM_ON_DISK=1` + unspilled headroom
    `< 8.0 GiB`, e.g., `> ~130K` tokens on 4 Sparks), `resolve_execution_plan` activates
    `SpilledBoundaryStore` (`eff_seg=1`, `eff_moe <= 4,096`, `eff_ce <= 2,048`), streaming inactive
    `[T_local, 4, 5120]` boundaries sequentially to an unlinked anonymous file on local NVMe
    (rejecting `tmpfs`/`ramfs` via `/proc/mounts`) with zero-overlap backward pops, warm-`DiskRows`
    Engram recompute, chunked sublayer operators (`_MHCCollapseFn`, `_ApplyRoPETailInterleavedFn`,
    grouped `wo_a`, `_LinearQuantOrBF16Fn`, `shared_expert_forward`), and sublayer-boundary
    `torch.cuda.empty_cache()`.
- **Engram (`EP=8` global row-sharded in RAM, or `DSV41_ENGRAM_ON_DISK=1` local NVMe `os.preadv`):**
  On 8 Sparks, `ceil(table_rows / 8)` rows per Spark (`23.6 GiB/rank` across layers 1 and 14) are
  loaded via direct byte-offset slices with `POSIX_FADV_DONTNEED`. With `DSV41_ENGRAM_ON_DISK=1`
  (standard on 4 Sparks, saving `47.2 GiB/rank`), `DiskRows` (`engram_disk.py`) reads only the
  unique rows touched by each rank's local SP tokens directly from local NVMe via a 32-thread
  `os.preadv` pool (`POSIX_FADV_RANDOM` + `POSIX_FADV_DONTNEED`, `0` cross-rank Engram collectives).
- **Vocab Parallel (`VP=8` or `VP=4`) `head.weight`:** `16,160` (`W=8`) or `32,320` (`W=4`) vocab
  rows per Spark (`0.15 GiB` or `0.31 GiB`), chunked CE (`4,096` or `2,048` tokens) with
  `all_reduce` of `(max, sum_exp, target_logit)` per chunk.

### Memory budget per Spark at `T = 243,042` (`T_local = 30,381`)

From `python -m dsv41_train.cli plan --world-size 8 --seq-len 243042`:

| Item | Per-Spark memory (GiB) | Notes |
| --- | ---: | --- |
| Dense + attention MXFP8 weights (+ embed + VP head) | 12.09 | Replicated dense/attn (~10.7 GiB) + embed (1.23 GiB) + VP head (0.15 GiB) |
| Routed MXFP4 experts (`48 / 384`) | 33.62 | Loaded directly per rank from local `/var/tmp/models/...` |
| Engram tables (`1 / 8`, layers 1 & 14) | 23.60 | Global row-sharded, frozen, forward-only |
| LoRA weights (121 targets, r=32, 36.74M params) + FP32 AdamW | 0.55 | 147 MB FP32 LoRA + 147 MB FP32 master + 294 MB AdamW (`m`, `v`) |
| 10 segment checkpoint boundaries (`[30381, 4, 5120]` BF16) | 11.59 | 4-layer segments (`40 / 4 = 10`) |
| 4 compressed KV source caches (`[2, 8, 14, 20]`) + saved top-k indices | 1.10 | Replicated KV caches (~0.64 GiB) + local top-512 int32 indices (~0.46 GiB) |
| Active segment recompute (4 entry + 3 mid residuals) + MoE/CE/NCCL | 12.61 | Reuses mid-layer states from segment pass (saves 30 Attention fwds/row) |
| **Total estimated peak** | **95.16** | **16.84 GiB headroom** under the `112 GiB` container cap (`123.18 GiB` Linux `MemTotal`) |

### Memory budget per Spark on 4 Sparks at `T = 243,042` (`T_local = 60,761`, `DSV41_ENGRAM_ON_DISK=1`)

From `DSV41_ENGRAM_ON_DISK=1 python -m dsv41_train.cli plan --world-size 4 --seq-len 243042`:

| Item | Per-Spark memory (GiB) | Notes |
| --- | ---: | --- |
| Dense + attention MXFP8 weights (+ embed + VP=4 head) | 12.24 | Replicated dense/attn (~10.7 GiB budget; ~8.25 GiB packed in Gate 0) + embed + `1/4` VP head (`0.31 GiB`) |
| Routed MXFP4 experts (`96 / 384`) | 67.24 | `96` experts/layer packed in place (`75.48 GiB` total static weights in Gate 0) |
| Engram tables (`DSV41_ENGRAM_ON_DISK=1` transient rows) | 0.72 | Per-sequence local unique rows read on demand via `DiskRows` `os.preadv` + `POSIX_FADV_DONTNEED` |
| LoRA weights (121 targets, r=32) + FP32 AdamW | 0.55 | 147 MB FP32 LoRA + 147 MB FP32 master + 294 MB AdamW (`m`, `v`) |
| Active boundary residency (`SpilledBoundaryStore`, `eff_seg=1`) | 4.64 | Inactive boundaries streamed to unlinked NVMe file (`0` host overlap in bwd) |
| 4 compressed KV source caches + saved top-k indices | 1.57 | Replicated KV caches (`~0.64 GiB`) + progressive top-512 indices (`<= 0.93 GiB`) |
| Active single-layer replay + chunked MoE/Attn/CE/NCCL | 5.88 | `eff_seg=1`, `eff_moe=4096`, `eff_ce=2048` (empirical Gate 3 peak: `103.44 GiB` alloc / `108.30 - 108.61 GiB` reserved, `0` swap) |
| **Total estimated steady peak** | **92.83** | **19.17 GiB plan headroom**; verified `108.61 GiB <= 110.0 GiB` reserved ceiling |

Note on DGX Spark unified memory accounting: CUDA/GPU allocations (`nvmap`) live outside Linux
cgroup v2 `memory.current` (which tracks only ~5-7 GiB of container CPU/Python heap). Monitor
peak CUDA via `torch.cuda.max_memory_reserved()` and host headroom via `/proc/meminfo`
`MemAvailable` (`108 GiB` preflight floor in `scripts/train_8x.sh`).

## 4. Cluster operations & launcher contract

- `scripts/train_8x.sh` runs on rank 0 and manages the `WORLD_SIZE` (`8` or `4`) configured cluster
  nodes (`cluster.env`):
  - Enforces clean preflight: no competing GPU containers or bare-metal GPU processes, dual-rail
    RoCE v2 GID 3 on both NICs (unless `SKIP_ROCE_GID_CHECK=1` or `DSV41_RING_EXCHANGE=1` for
    switchless 4-node DAC rings), `MemAvailable >= 108 GiB` after cache drop, and unified `CACHE_DIR`
    (`$HOME/dsv41-train-cache-1214`).
  - Uses SSH `ControlMaster=auto` with `ServerAliveInterval=5` / `ServerAliveCountMax=2` and
    bounded `timeout -k 5` deadlines on probes and post-run log fetches, retries up to 5
    consecutive transient `unreachable` polls before aborting (while aborting immediately on real
    non-zero container exits), and runs parallel `stop_all` before releasing its exit trap.
- `dsv41_train/monitor.py` runs outside the containers on rank 0 host Python 3 (`:8765`),
  configured via `--nodes-file` / `DSV41_NODES_JSON`, reading container cgroup swap directly from
  host `/sys/fs/cgroup/system.slice/docker-<cid>.scope` (zero `docker exec` into training
  containers) and tailing Rank 0 logs chronologically in its background poll thread.

## 5. Verification gates (status)

1. **Gate 0 - Fabric & loader (VERIFIED PASS):**
   - 8-Spark (`spark-ds41f:1214`): NCCL `2.32.3+cuda13.5` RoCE v2 `all_reduce` `~23.2 GB/s`,
     `all_to_all` `~19.6 GB/s`; 96,085 tensors sharded and packed in place at `65.314 GiB/rank`
     flat `memory_reserved()`, `cgroup_swap_bytes = 0`.
   - 4-Spark (`WORLD_SIZE=4`, `DSV41_ENGRAM_ON_DISK=1`): `all_reduce` `22.94 - 23.05 GB/s`,
     `all_to_all` `18.54 - 19.78 GB/s`; 24,298 tensors (`96` experts/layer/rank) at
     `75.482 GiB/rank` (`75.49 GiB` reserved), `cgroup_swap_bytes = 0`.
2. **Gate 1 - Forward parity (VERIFIED PASS):** 40-layer SM121 forward on real tokenized sequences
   with `zero_lora_max_diff = 0.0` bit-exact across all ranks; on `spark-ds41f:1214` (`val_bench_8`),
   8-Spark `mean_nll = 0.421135` (`14.87s`, `2.98x` faster than `44.38s` baseline) and 4-Spark
   `mean_nll = 0.422482` (`|Delta| = 0.001347 < 0.005`).
3. **Gate 2 - Gradient parity (VERIFIED PASS):** Across all 242 LoRA tensors at `seq_len=1024`,
   `sm121`: 8-Spark dual-mode (`min_cosine = 0.999304 - 0.999465`, `nll_diff = 0.0`) and 4-Spark
   3-mode (`segment` + `spilled` + `adaptive`, `min_cosine = 0.998200 - 0.999391`,
   `max_rel_l2 = 0.028188`, `nll_diff = 0.0`, `failures = []`).
4. **Gate 3 - 256K memory & fabric stress (VERIFIED PASS):**
   - 8-Spark at `seq_len=243,042`, `sm121`: `peak_cuda_alloc_gib = 101.482`,
     `peak_cuda_reserved_gib = 104.674 - 105.201` (`<= 110.0 GiB`), `cgroup_swap_bytes = 0`,
     `pswpin_delta = 0`, `pswpout_delta = 0`, `693.3s` (`350.5 tok/s`, `1.19x` faster than the
     `824.1s` baseline). Paired 2-step `cyber-v4` 8-Spark benchmark verified `1.43x - 2.23x`
     speedup (`> 505 - 520 tok/s`) on `1.4K - 61K` rows and `0.013%` training NLL parity
     (`0.840813` vs `0.840921`).
   - 4-Spark (`WORLD_SIZE=4`, `DSV41_ENGRAM_ON_DISK=1`, `DSV41_SPILL_BOUNDARIES=auto`) at
     `seq_len=243,042` (`T_local = 60,761`/GPU), `sm121`: 4/4 ranks `verdict: "pass"`,
     `mean_nll = 12.354322`, `grad_norm = 0.351010`, `peak_cuda_alloc_gib = 103.444`,
     `peak_cuda_reserved_gib = 108.299 - 108.611` (`<= 110.0 GiB`),
     `mem_avail_after_gib = 32.98 - 33.03 GiB`, `cgroup_swap_bytes = 0`, `pswpin_delta = 0`,
     `pswpout_delta = 0`, `elapsed_s = 2,529.4s`.
5. **Gate 4 - End-to-end reproduction (VERIFIED PASS):** Full 2-epoch / 140-step long-context SFT
   run (`556/556` rows, `34,366,778` total tokens / `10,194,498` loss tokens, `33.97h` wall clock,
   `337.4 tok/s` avg, `0` non-finite/skipped steps, peak CUDA `106.70 GiB` max / `106.65 GiB`
   median):
   - Beat the hosted Tinker reference at every matched validation checkpoint: Step 0 `0.6940` vs
     `0.6954`, Step 20 `0.6182` vs `0.6291`, Step 60 `0.5912` vs `0.5993`, Step 100 `0.5840` vs
     `0.5912`, Step 120 `0.5809` vs `0.5880`, best val **`0.579532`** at Step 130, final
     **`0.580877`** at Step 140.
   - All 242 FP32 adapter tensors (`146,996,587` bytes) verified finite and non-zero (`0` NaNs,
     `0` Infs, `0/121` zero `lora_B`).
   - Merged cleanly onto unmodified `DeepSeek-V4.1-Flash-1017` via `python -m dsv41_train.cli merge`
     (`9m 25s`, `41` patched shards / `121` tensors, `scaling = 2.0`, `rel_delta 0.00230..0.00709`),
     then synced across serving nodes with the `7` untouched Engram/MTP shards hardlinked from
     base `1017`.
   - Served live on `spark-ds41f:1209` (`tp4-switched`, `1M` context, `16.5 GiB` KV/rank): verified
     direct chat, thinking mode (`87.4 tok/s`, clean `reasoning` + `content`), and `weightless`
     (`GLP-27-L11-37-a3.5`, `106.5 tok/s`).
