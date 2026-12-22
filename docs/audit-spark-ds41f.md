# Read-only audit: `spark-ds41f` (`d3d40d94`) and `TileKernels` (`v2.0.0`)

Date: 2026-12-07
Pinned sources inspected:
- `spark-ds41f:1120` runtime image (`releases/spark-ds41f-1120/upstreams.lock.json`,
  `docker/Dockerfile`, `patches/vllm/0029-deepseek-v41-tilelang-kernels.patch`,
  `docs/serving-audit-2026-10-01/`)
- `deepseek-ai/TileKernels` at `66258df6175d2f630ffecb04c5ab66bff8a2ae6a` (v2.0.0)
- `DeepSeek-V4.1-Flash-1017` checkpoint headers (`config.json`, `model.safetensors.index.json`)

## 1. Runtime substrate (`spark-ds41f:1120`)

The serving container image `spark-ds41f:1120` already bundles every hard `sm_121a` dependency:

- **CUDA:** 13.5.37 (`nvcc`/`ptxas` 13.5.37, `libcublasLt` 13.10.0.20)
- **PyTorch:** `2.16.0.dev20261113+cu135` (aarch64)
- **NCCL:** `2.30.7` rebuilt for `sm_121` with the IB send-path fence fix
- **TileLang:** `0.1.15` (commit `2123e412` + `sm_120`/`sm_121` patches, cache keyed by CUDA compiler)
- **TileKernels:** `deepseek-ai/TileKernels` v2.0.0 (pure Python TileLang kernels)
- **CUTLASS / CuTe DSL:** `4.7.1` (`nvidia-cutlass-dsl 4.7.1`)
- **Collectives:** `sparknet` 0.5.0 (`dgx-spark-networking`, one-shot RoCE collectives for small
  transfers; PyNCCL for large SP prefill chunks)
- **B12X:** native `sm_121a` kernels for mHC, rotary, WO projection, compressor, Engram, vocab head

**Implication:** `dsv41-train` does not need a custom base container build. It can run directly on
top of `spark-ds41f:1120` (mounting the repo and launching `python3 -m dsv41_train.cli` with
`RANK`, `WORLD_SIZE`, `MASTER_ADDR`, and the existing dual-rail ConnectX-7 RoCE v2 GID 3
settings).

## 2. Exact `DeepSeek-V4.1-Flash-1017` model contract

From `docs/serving-audit-2026-10-01/model-config.json` and `MODELS.md`:

| Parameter | Value | Notes |
| --- | --- | --- |
| Architecture | `DeepseekV41ForCausalLM` | 40 text layers (`0..39`); DSpark MTP layers `40..42` ignored in SFT |
| `vocab_size` | `129,280` | `head.weight` is BF16 `[129280, 5120]`, `129280 / 8 = 16160` |
| `hidden_size` | `5,120` | `5120 = 40 * 128` |
| `hc_mult` | `4` | Single-pass mHC, 4 residual streams (`[T, 4, 5120]`), `hc_sinkhorn_iters = 20` |
| Attention heads | `64` Q heads, `1` KV head | `head_dim = 512`, `qk_rope_head_dim = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`, `o_groups = 8` |
| CSA2 topology | `sliding_window = 128`, `index_topk = 512` | Max `640` KV entries per query at any context length (up to 1M) |
| `compress_ratios` | `0` (layers 0-1), `2` (layers 2-19), `1` (layers 20-39) | 20-layer compressed encoder + 20-layer full-resolution decoder (CED) |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | Only 4 layers project compressed KV; remaining layers reuse them |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | `index_n_heads = 32`, `index_head_dim = 128`; candidate source layer `20` (`2048` blocks x `8`) |
| MoE | `384` routed, `1` shared, `top-6` | `moe_intermediate_size = 2304`, `swiglu_limit = 10.0`, `scoring_func = sqrtsoftplus`, `routed_scaling_factor = 1.5` |
| Engram | `engram_layer_ids = [1, 14]` | `189 GiB` total across 2 layers, `8` heads x `256` dim, n-grams up to 4 |
| Dense/attn quant | MXFP8 (`float8_e4m3fn`, `32x32` block UE8M0) | `quant_method = "fp8"`, `weight_block_size = [32, 32]`, `scale_fmt = "ue8m0"` |
| Routed expert quant | MXFP4 (`E2M1`, K=32 UE8M0) | `expert_dtype = "fp4"`, ~296 GB across 40 layers |

### Exact LoRA target set

Verified against `DeepSeek-V4.1-Flash-1017` checkpoint keys:
- `layers.{0..39}.attn.wq_a.weight` (40 tensors)
- `layers.{0..39}.attn.wkv.weight` (40 tensors)
- `layers.{0..39}.attn.wo_b.weight` (40 tensors)
- `head.weight` (1 tensor, BF16)

Total: **121 target tensors** (242 LoRA A/B tensors at rank 32, ~147 MB). Zero routed-expert,
shared-expert, indexer, compressor, or Engram weights are trained (`train_mlp=False`).

## 3. Critical parallelism finding: why `EP=8` beats `TP=8` on 8 Sparks

`spark-ds41f` shards routed experts by tensor parallelism (`intermediate_size / TP`). For
`moe_intermediate_size = 2304`:
- At `TP=3`: `2304 / 3 = 768` (multiple of 128)
- At `TP=4`: `2304 / 4 = 576` (multiple of 64, needs 64-col tail path)
- At `TP=6`: `2304 / 6 = 384` (multiple of 128)
- At `TP=8`: `2304 / 8 = 288` (**not a multiple of 64** - breaks `mxfp8_gemm` and TMA FP4 128-wide
  tiles)

With **Expert Parallelism `EP=8`** across an 8-node Spark cluster:
- Every rank holds **48 of 384 experts** with full `I = 2304 = 18 * 128` and full `H = 5120 = 40 * 128`
  (zero tail tiles, full TMA FP4 alignment).
- Every other model dimension divides evenly by 8:
  - Attention heads: `64 / 8 = 8` heads/rank (`o_groups = 8` -> `1` group/rank)
  - Indexer heads: `32 / 8 = 4` heads/rank
  - Engram tables: global row-sharded along dim 0 (`ceil(table_rows / 8)` rows/rank, `[shard_rows, 256]` E4M3 + `[shard_rows, 8]` E8M0 = `23.6 GiB/rank` in unified RAM, loaded via direct byte-offset slices so the other 7/8ths never pollute page cache)
  - LM head vocab: `129,280 / 8 = 16,160` rows/rank (BF16)

## 4. Kernel inventory: reused vs. new backward work

### Already present in `TileKernels` v2.0.0 (forward + backward, pure Python TileLang)

| Component | Existing `TileKernels` modules | Training role |
| --- | --- | --- |
| RMSNorm | `quant/norm_forward`, `quant/norm_backward` | Reused directly (fwd + bwd) |
| SwiGLU + route weight | `quant/swiglu_forward`, `quant/swiglu_backward` | Reused directly (fwd + bwd, `swiglu_limit = 10.0`) |
| MoE top-k router | `moe/moe_topk_gate_forward`, `moe/moe_topk_gate_backward` | Reused directly (fwd + bwd) |
| Engram gate & hash | `engram/engram_hash`, `engram_gate_fwd`, `engram_gate_bwd` | Reused directly (tables frozen, grad flows through gate/residual only) |
| RoPE | `transform/rope_cuda`, `torch/rope` | Reused directly (fwd + inverse RoPE for bwd) |
| Quant / cast helpers | `quant/per_token_cast`, `per_block_cast`, `batched_transpose_weight_sf` | Reused directly for MXFP8 activation/grad quantization |
| mHC reference + recompute | `mhc/*`, `mhc/multilayer_recompute`, `torch/mhc.py` | Reference math + forward kernels directly reusable |

### Already present in `spark-ds41f:1120` (`vllm/models/deepseek_v4_1/tilelang/`)

| Component | Existing file | Reuse for training |
| --- | --- | --- |
| MXFP8 block-32 linear | `tilelang/gemm.py` (`mxfp8_gemm`) | **Both forward AND backward `dX`!** Because `weight_block_size = [32, 32]` is square, `W^T` has the exact same 32x32 UE8M0 block layout (`scale.T`), so `dX = dY_mxfp8 @ W_T_mxfp8` uses `mxfp8_gemm` directly with zero new GEMM kernel. |
| MoE dispatch / combine | `tilelang/moe.py` (`moe_dispatch_v41`, `moe_combine_v41`) | Forward dispatch/combine and backward gather/scatter of `dY`/`dX` reuse the same route layout (`order`, `route_pos`). |
| MoE grouped FP8 x FP4 fwd | `tilelang/moe.py` | Reused directly for frozen expert forward pass (`48` local experts, `I = 2304`). |
| MXFP4 sparse indexer | `tilelang/indexer.py` (`indexer_score_v41`, `IndexerTopK`) | Reused directly for forward pass. Top-k index selection is discrete (no backward through top-k indices). |
| CSA2 sparse MLA fwd | `tilelang/sparse_mla.py` (`sparse_mla_fwd_v41`) | Reused for forward with a minor addition to store per-query `(M, L)` LSE statistics for backward. |

### Only 3 new backward components to build

1. **Transposed grouped `MXFP8 x MXFP4` GEMM (TileLang, `sm_121a`):**
   Computes `dH = dY_grouped @ W2_mxfp4` and `dX_grouped = dGateUp @ W13_mxfp4` across the 48 local
   experts by unpacking MXFP4 weight tiles on-the-fly in shared memory (never materializing BF16
   expert weights).
2. **CSA2 sparse MLA backward + `wo_projection` backward (TileLang, `sm_121a`):**
   Computes `dQ` and scatter-adds `dKV` over each query's fixed `128 SWA + 512 indexed = 640` KV
   entries using saved forward LSE `(M, L)`. Cost is linear `O(T * 640)` even at 256K context (not
   quadratic). Every layer `0..39` receives sliding-window `dKV` into its own `layers.<L>.attn.wkv`
   LoRA (with a 127-token left-neighbor SWA halo exchange across `SP=8` ranks), while the 4 KV
   source layers (`[2, 8, 14, 20]`) also receive accumulated compressed indexed `dKV` from the
   reusing layers.
3. **Single-pass mHC backward (TileLang or Triton, `sm_121a`):**
   Backward through the 4-stream Sinkhorn (`hc_sinkhorn_iters = 20`) and residual pre/post mixing
   (`tile_kernels/torch/mhc.py` provides the exact PyTorch reference math).
