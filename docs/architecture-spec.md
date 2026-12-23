# Architecture Specification: `dsv41-train`

## 1. Goal and Non-Goals

**Goal:** Provide a lossless, auditable distributed LoRA SFT training suite for
`DeepSeek-V4.1-Flash` (`1214`, backward-compatible with `1017`) on **8x or 4x
NVIDIA DGX Spark** (GB10 `sm_121a`, `128 GB` unified LPDDR5x, 200GbE RoCE v2
switched fabric or switchless 4-node DAC ring) up to **256K context
(`243,042` - `262,144` tokens)**.

**Non-goals:**
- No online RL / GRPO rollout engine (pure masked next-token LoRA SFT).
- No routed-expert, shared-expert, indexer, compressor, or Engram weight updates.
- No DSpark MTP draft head training (layers `40..42` are skipped at load time).
- No multimodal vision-tower training (text and tool-use traces only).

## 2. `DeepSeek-V4.1-Flash` Model & LoRA Target Contract

| Parameter | Value | Training handling |
| --- | --- | --- |
| Architecture | `DeepseekV41ForCausalLM` | 40 text layers (`0..39`); MTP layers `40..42` skipped |
| `vocab_size` | `129,280` | `head.weight` BF16 `[129280, 5120]`, vocab-parallel (`16,160` rows/rank at `W=8`, `32,320` at `W=4`) |
| `hidden_size` | `5,120` | `5120 = 40 * 128` |
| `hc_mult` | `4` | 4-stream lagged mHC residual `[T_local, 4, 5120]`, `hc_sinkhorn_iters = 20` |
| Attention | `64` Q heads, `1` KV head | `head_dim = 512`, `qk_rope_head_dim = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`, `o_groups = 8` |
| CSA2 topology | `sliding_window = 128`, `index_topk = 512` | At most `640` KV entries per query (`O(T * 640)` linear scaling) |
| `compress_ratios` | `0` (`L0..1`), `2` (`L2..19`), `1` (`L20..39`) | 20-layer compressed encoder + 20-layer full-resolution decoder |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | 4 layers project compressed KV latents; downstream layers reuse them |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | `32` indexer heads x `128` dim; candidate block filter emitted at layer `20` |
| MoE | `384` routed, `1` shared, `top-6` | `moe_intermediate_size = 2304`, `swiglu_limit = 10.0`, `sqrtsoftplus` router, `routed_scaling_factor = 1.5` |
| Engram | `engram_layer_ids = [1, 14]` | `189 GiB` total (`8` heads x `256` dim, 2/3/4-gram hashes -> `24` table lookups/token) |
| Dense/attention quant | MXFP8 (`float8_e4m3fn`, `32x32` UE8M0) | Frozen base weights kept in native MXFP8 |
| Routed expert quant | MXFP4 (`E2M1`, `K=32` UE8M0) | Frozen routed experts kept in native MXFP4 (`48`/rank at `W=8`, `96`/rank at `W=4`) |

### LoRA Target Set (`121` targets, `242` FP32 tensors, `36.74M` params at `r=32`)
- `layers.{0..39}.attn.wq_a.weight` (40 tensors)
- `layers.{0..39}.attn.wkv.weight` (40 tensors)
- `layers.{0..39}.attn.wo_b.weight` (40 tensors)
- `head.weight` (1 tensor, vocab-parallel `lora_B` sharded `1/W` per rank)

## 3. Input, Optimization, and Output Contracts

### Inputs
- `--model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214` (staged on local NVMe
  on all `WORLD_SIZE` nodes).
- **Pre-tokenized JSONL (primary workflow):** `--train-tokens-jsonl` and
  optional `--val-tokens-jsonl` (`{"ids": [...], "loss_weights": [...], "group": "..."}` per
  line), generated inside `spark-ds41f:1214` via `python -m dsv41_train.cli prepare-dataset --tokenize`
  or `python -m dsv41_train.cli tokenize` using
  `vllm.tokenizers.deepseek_v41.DeepseekV41Tokenizer` (preserving `<think>`
  reasoning, DSML tool calls, control-spelling escaping, and optional `"group"` /
  `"id"` provenance without altering checkpoint dataset fingerprints). Trailing
  exact-zero `loss_weights` positions are causally trimmed before Phase 1 forward.
- **Provenance bundle path (optional):** `--data-dir` + `--name` reading
  `<name>.train.jsonl`, `<name>.val.jsonl`, and `<name>.report.json` with
  SHA-256 split verification when `tinker_cookbook` is installed.

### Optimization & Loss Weighting
- FP32 LoRA parameters + FP32 master copy + FP32 AdamW states (`beta1=0.9`,
  `beta2=0.95`, `eps=1e-8`, `weight_decay=0.0`).
- Schedule: `--batch-size 4` (`microbatch = 1` sequence x `grad_accum = 4`,
  ceiling division includes partial final batch), `--epochs 2`, `--lr 1e-4`,
  `--lr-schedule {linear,cosine,constant}` (default `linear`), `--warmup-steps`,
  and FP64 global VP-aware gradient norm clipping (`--max-grad-norm 1.0`,
  broadcast from Rank 0 so replicated LoRA weights stay bit-identical).
- Loss (`--loss-weighting {example,token}`, default `example`):
  - `example`: each active sequence in a batch contributes equal gradient weight
    `1 / active_rows` and validation averages per-sequence NLL.
  - `token`: token-weighted NLL across the batch (`loss_scale = row_w / step_w`).
  - Cross-entropy runs in bounded `4,096`-token (`2,048` in spill mode) chunks
    over vocab-parallel `head.weight` without materializing `[T, 129280]` logits.

### Outputs & Live Telemetry (`--output-dir`, `/runs/<run>/`)
- `metrics.jsonl` (strict JSON, non-finite floats sanitized to `null`): `step`,
  `epoch`, `train_mean_nll`, `test/nll`, `val_nll_example`, `val_nll_token`,
  optional `val_nll_by_group` + `val_rows_by_group` (when validation rows carry
  `"group"`), `learning_rate`, `grad_norm`, `tokens`, `loss_tokens`,
  `train_step_s`, `step_s`, `eval_s`, `peak_mem_gib` (cluster-wide `MAX` across
  ranks), `pswpin_delta`, `pswpout_delta`, `cgroup_swap_bytes`, `skipped_step`,
  plus optional Weights & Biases logging.
- `progress.json`: atomic Rank-0 live state (`phase`, `step`, `epoch`,
  `microbatch`, `eval_row`, `current_seq_len`, `cumulative_tokens`,
  `total_tokens_planned`, `cumulative_rows_done`, `total_rows_planned`,
  `tokens_per_s`, token-exact `train_eta_s` and total `eta_s` including
  remaining scheduled validation passes, `last_val_by_group`, and `recent_rows`
  ring buffer) consumed by `dsv41_train/monitor.py`.
- `checkpoints/step-XXXXXX/` and `checkpoints/final/`:
  - **Rank 0 portable flat PEFT export:** `adapter_config.json` and
    `adapter_model.safetensors` (~147 MB FP32, all-gathered VP
    `head.weight.lora_B`) using flat `<target>.lora_{A,B}.weight` keys
    (`base_model.model.model.layers.<L>.self_attn.{wq_a,wkv,wo_b}` and
    `base_model.model.model.lm_head`), directly mergeable via
    `python -m dsv41_train.cli merge`.
  - **Per-rank resumable state on local NVMe:** `trainer_state_rank{0..W-1}.pt`
    (~397 MB/rank) + `step.json`, written atomically via `fsync` + `os.replace`
    with a shared cross-rank `generation` UUID published only after all ranks
    succeed. `--resume-from` validates cross-rank `(step, generation)` equality,
    exact hyperparameter parity (`world_size`, `rank`, `lora_rank`, `lora_alpha`,
    `batch_size`, `epochs`, `learning_rate`, `seed`, `lr_schedule`,
    `loss_weighting`), and dataset/model fingerprints.

## 4. Distributed Layout, Kernels, and 256K Memory Budgets

### Parallelism: `EP=W` + `SP=W` + `VP=W` (`WORLD_SIZE` in `{8, 4}`, 1 rank per Spark)
- **Expert Parallelism (`EP=8` or `EP=4`):** Each Spark loads `48` (`W=8`) or
  `96` (`W=4`) of `384` routed MXFP4 experts per layer (`I=2304`, `H=5120`, zero
  tail tiles). Token dispatch/combine uses staggered `NCCL all_to_all_single`
  over switched dual-rail ConnectX-7 200GbE RoCE (GID 3, MTU 9000,
  `NCCL_ALGO=Ring`), or a 2-round neighbor-only row exchange (`ops/exchange.py`,
  `DSV41_RING_EXCHANGE=1`) on switchless 4-Spark DAC rings.
- **Sequence Parallelism (`SP=8` or `SP=4`):** For `T = 243,042` tokens (up to
  `262,144`), each Spark owns `T_local = ceil(T / W)` (`30,381` on 8 Sparks,
  `60,761` on 4 Sparks) of the 4-stream mHC residual `[T_local, 4, 5120]`,
  RMSNorms, Engram mixing, and pre-dispatch MoE activations. Trailing pad tokens
  are isolated in forward and receive exact zero gradients in backward.
- **Query-Parallel CSA2 Sparse MLA (`SP=W` through attention):**
  - The 4 KV source layers (`[2, 8, 14, 20]`) project `[T_local, 512]` locally
    before all-gathering compressed KV latents (`~0.64 GiB` total across all 4
    sources). Every layer `0..39` runs a 127-token left-neighbor SWA halo
    exchange so all 40 `attn.wkv` LoRAs receive exact SWA `dKV`.
  - On `sm121` CUDA, Sparse MLA forward and backward (`ops/attention.py`,
    `kernels/sparse_mla_bwd.py`) use contiguous SWA slices (`query_chunk=256`),
    cuBLAS BF16-in/FP32-out (`mm_f32`/`bmm_f32`, `out_dtype=torch.float32`),
    zero inner-loop host syncs, and chunked 8-way grouped `wo_a` (`mxfp8_gemm`
    `groups=8` forward + `4,096`-row chunked `bmm_f32` backward) so `Q @ K^T`,
    `dO @ V^T`, and `D = sum(p * dp)` keep full FP32 Tensor Core accumulation
    within `0.50 GiB` scratch at `243K`.
- **MoE & MXFP8 Linear Kernels (`quant.py`, `ops/moe.py`, `kernels/moe_mxfp4_grouped.py`, `kernels/moe_mxfp4_bwd.py`):**
  - The `48` (`W=8`) or `96` (`W=4`) local routed experts per layer are packed
    in place into contiguous `w13` + `w2` MXFP4 slabs (`65.314 GiB` flat
    `memory_reserved()` on 8 Sparks; `75.482 GiB` on 4 Sparks with
    `DSV41_ENGRAM_ON_DISK=1`). `R <= 6,144` dispatches through fused grouped
    Triton MXFP4 Tensor Core GEMMs with GPU-only `expert_offsets`; `R > 6,144`
    dispatches through stacked-`w13` MXFP4 dequant + cuBLAS Tensor Core GEMMs +
    NaN-preserving fused Triton SwiGLU.
  - MXFP8 dense/attention linears run `mxfp8_gemm` forward (with GC-safe packed
    UE8M0 scale cache) and bit-exact fused Triton `dequant_mxfp8_block32_bf16` +
    BF16-in/FP32-out GEMM backward `dX` (plus 1-pass Triton RMSNorm `dx`).
- **3-Tier Adaptive Checkpointing & 4-Spark NVMe Boundary Spilling (`model.py`, `checkpoint_spill.py`):**
  - Enforces `>= 8.0 GiB` headroom below `--available-gib` (`112.0` GiB default;
    Gate 3 asserts post-step `peak_cuda_reserved_gib <= --max-mem-gib 110.0`):
    Tier 1 (`T_local <= 8,192` when headroom permits) caches all 40 layers'
    sublayer states + `y_routed`; Tier 2 (`8,192 < T_local <= 20,480`) caches
    4-layer boundaries + all 40 `y_routed`; Tier 3 caches 4-layer boundaries +
    top-10 and active 4-layer replay `y_routed` with mutable
    `entry_box`/`grad_box` lifetime clearing.
  - When `DSV41_SPILL_BOUNDARIES=1` or (`auto` + `DSV41_ENGRAM_ON_DISK=1` +
    unspilled headroom `< 8.0 GiB`, e.g., `> ~130K` tokens on 4 Sparks),
    `resolve_execution_plan` activates `SpilledBoundaryStore` (`eff_seg=1`,
    `eff_moe <= 4,096`, `eff_ce <= 2,048`), streaming inactive `[T_local, 4, 5120]`
    boundaries sequentially to an unlinked anonymous file on local NVMe
    (rejecting `tmpfs`/`ramfs` via `/proc/mounts`) with zero-overlap backward
    pops, warm-`DiskRows` Engram recompute, chunked sublayer operators
    (`_MHCCollapseFn`, `_ApplyRoPETailInterleavedFn`, grouped `wo_a`,
    `_LinearQuantOrBF16Fn`, `shared_expert_forward`), and sublayer-boundary
    `torch.cuda.empty_cache()`.
- **Engram (`EP=8` global row-sharded in RAM, or `DSV41_ENGRAM_ON_DISK=1` local NVMe `os.preadv`):**
  On 8 Sparks, `ceil(table_rows / 8)` rows per Spark (`23.6 GiB/rank` across
  layers 1 and 14) are loaded via direct byte-offset slices with
  `POSIX_FADV_DONTNEED`. With `DSV41_ENGRAM_ON_DISK=1` (standard on 4 Sparks,
  saving `47.2 GiB/rank`), `DiskRows` (`engram_disk.py`) reads only the unique
  rows touched by each rank's local SP tokens directly from local NVMe via a
  32-thread `os.preadv` pool (`POSIX_FADV_RANDOM` + `POSIX_FADV_DONTNEED`, `0`
  cross-rank Engram collectives).

### 8-Spark Memory Budget per Node at `T = 243,042` (`T_local = 30,381`)

From `python -m dsv41_train.cli plan --world-size 8 --seq-len 243042`:

| Item | Per-Spark memory (GiB) | Notes |
| --- | ---: | --- |
| Dense + attention MXFP8 weights (+ embed + VP=8 head) | 12.09 | Replicated dense/attn (~10.7 GiB) + embed (1.23 GiB) + VP head (0.15 GiB) |
| Routed MXFP4 experts (`48 / 384`) | 33.62 | Packed in place from local `/var/tmp/models/...` |
| Engram tables (`1 / 8`, layers 1 & 14) | 23.60 | Global row-sharded, frozen, forward-only |
| LoRA weights (121 targets, r=32) + FP32 AdamW | 0.55 | 147 MB FP32 LoRA + 147 MB FP32 master + 294 MB AdamW (`m`, `v`) |
| 10 segment checkpoint boundaries (`[30381, 4, 5120]` BF16) | 11.59 | 4-layer segments (`40 / 4 = 10`) |
| 4 compressed KV source caches + saved top-k indices | 1.10 | Replicated KV caches (~0.64 GiB) + local top-512 int32 indices (~0.46 GiB) |
| Active segment recompute (4 entry + 3 mid residuals) + MoE/CE/NCCL | 12.61 | Reuses mid-layer states from segment pass (saves 30 Attention fwds/row) |
| **Total estimated peak** | **95.16** | **16.84 GiB plan headroom**; verified `104.67 - 105.20 GiB <= 110.0 GiB` reserved (`0` swap) |

### 4-Spark Memory Budget per Node at `T = 243,042` (`T_local = 60,761`, `DSV41_ENGRAM_ON_DISK=1`)

From `DSV41_ENGRAM_ON_DISK=1 python -m dsv41_train.cli plan --world-size 4 --seq-len 243042`:

| Item | Per-Spark memory (GiB) | Notes |
| --- | ---: | --- |
| Dense + attention MXFP8 weights (+ embed + VP=4 head) | 12.24 | Replicated dense/attn (~10.7 GiB budget; ~8.25 GiB packed in Gate 0) + embed + `1/4` VP head (`0.31 GiB`) |
| Routed MXFP4 experts (`96 / 384`) | 67.24 | `96` experts/layer packed in place (`75.48 GiB` total static weights in Gate 0) |
| Engram tables (`DSV41_ENGRAM_ON_DISK=1` transient rows) | 0.72 | Per-sequence local unique rows read on demand via `DiskRows` `os.preadv` + `POSIX_FADV_DONTNEED` |
| LoRA weights (121 targets, r=32) + FP32 AdamW | 0.55 | 147 MB FP32 LoRA + 147 MB FP32 master + 294 MB AdamW (`m`, `v`) |
| Active boundary residency (`SpilledBoundaryStore`, `eff_seg=1`) | 4.64 | Inactive boundaries streamed to unlinked NVMe file (`0` host overlap in bwd) |
| 4 compressed KV source caches + saved top-k indices | 1.57 | Replicated KV caches (~0.64 GiB) + progressive top-512 indices (`<= 0.93 GiB`) |
| Active single-layer replay + chunked MoE/Attn/CE/NCCL | 5.88 | `eff_seg=1`, `eff_moe=4096`, `eff_ce=2048` (empirical Gate 3 peak: `103.44 GiB` alloc / `108.30 - 108.61 GiB` reserved, `0` swap) |
| **Total estimated steady peak** | **92.83** | **19.17 GiB plan headroom**; verified `108.61 GiB <= 110.0 GiB` reserved ceiling |

Note on DGX Spark unified memory accounting: CUDA/GPU allocations (`nvmap`) live
outside Linux cgroup v2 `memory.current` (which tracks only ~5-7 GiB of
container CPU/Python heap). Monitor peak CUDA via
`torch.cuda.max_memory_reserved()` and host headroom via `/proc/meminfo`
`MemAvailable` (`108 GiB` preflight floor in `scripts/train_8x.sh`).

## 5. Verification Gates (`DeepSeek-V4.1-Flash-1214` / `spark-ds41f:1214`)

1. **Gate 0 - Fabric & loader (VERIFIED PASS):**
   - 8-Spark: NCCL `2.32.3+cuda13.5` RoCE v2 `all_reduce` `~23.2 GB/s`,
     `all_to_all` `~19.6 GB/s`; 96,085 tensors packed in place at
     `65.314 GiB/rank` flat `memory_reserved()`, `cgroup_swap_bytes = 0`.
   - 4-Spark (`WORLD_SIZE=4`, `DSV41_ENGRAM_ON_DISK=1`): `all_reduce`
     `22.94 - 23.05 GB/s`, `all_to_all` `18.54 - 19.78 GB/s`; 24,298 tensors
     (`96` experts/layer/rank) at `75.482 GiB/rank` (`75.49 GiB` reserved),
     `cgroup_swap_bytes = 0`.
2. **Gate 1 - Forward parity (VERIFIED PASS):** 40-layer SM121 forward on
   tokenized validation sequences with `zero_lora_max_diff = 0.0` bit-exact
   across all ranks; 8-Spark `mean_nll = 0.421135` (`14.87s`, `2.98x` faster
   than `44.38s` uncached baseline) and 4-Spark `mean_nll = 0.422482`
   (`|Delta| = 0.001347 < 0.005`).
3. **Gate 2 - Gradient parity (VERIFIED PASS):** Across all 242 LoRA tensors at
   `seq_len = 1,024`, `sm121`: 8-Spark dual-mode (`min_cosine = 0.999304 - 0.999465`,
   `nll_diff = 0.0`) and 4-Spark 3-mode (`segment` + `spilled` + `adaptive`,
   `min_cosine = 0.998200 - 0.999391`, `max_rel_l2 = 0.028188`, `nll_diff = 0.0`,
   `failures = []`).
4. **Gate 3 - 256K memory & fabric stress (VERIFIED PASS):**
   - 8-Spark at `seq_len = 243,042`, `sm121`: `peak_cuda_alloc_gib = 101.482`,
     `peak_cuda_reserved_gib = 104.674 - 105.201` (`<= 110.0 GiB`),
     `cgroup_swap_bytes = 0`, `pswpin_delta = 0`, `pswpout_delta = 0`, `693.3s`
     (`350.5 tok/s`).
   - 4-Spark (`WORLD_SIZE=4`, `DSV41_ENGRAM_ON_DISK=1`,
     `DSV41_SPILL_BOUNDARIES=auto`) at `seq_len = 243,042`
     (`T_local = 60,761`/GPU), `sm121`: 4/4 ranks `verdict: "pass"`,
     `mean_nll = 12.354322`, `grad_norm = 0.351010`,
     `peak_cuda_alloc_gib = 103.444`, `peak_cuda_reserved_gib = 108.299 - 108.611`
     (`<= 110.0 GiB`), `mem_avail_after_gib = 32.98 - 33.03 GiB`,
     `cgroup_swap_bytes = 0`, `pswpin_delta = 0`, `pswpout_delta = 0`,
     `elapsed_s = 2,529.4s`.
5. **End-to-end multi-epoch long-context SFT, merge & serving (VERIFIED PASS):**
   Multi-epoch 256K agent trace SFT runs (`30M - 40M` tokens, mixed `1.4K - 243K`
   sequences) sustain `502 - 516 tok/s` on `<= 65K` sequences and `~401 tok/s`
   overall (`0` non-finite/skipped steps, `0` swap), export 242 finite non-zero
   FP32 PEFT tensors, merge cleanly via `dsv41_train.cli merge` (`41` patched
   shards, `7` untouched Engram/MTP shards byte-identical and hardlinkable), and
   serve live at `1M` context (`tp4` / `tp8`, thinking `reasoning` + `content`).
