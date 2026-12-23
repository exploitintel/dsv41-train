# Dataset Preparation, Auditing & Loss-Mask Guide

End-to-end guide for curating, chunking, auditing, tokenizing, and visually
inspecting multi-turn `<think>` reasoning and tool-use SFT datasets for
`DeepSeek-V4.1-Flash` up to **256K context (`262,144` tokens)**.

## 1. Raw Chat JSONL Schema

Each line in an input `.jsonl` file is a self-contained conversation object:

```json
{
  "id": "task-0042",
  "group": "repo-alpha",
  "category": "agent",
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "run_shell",
        "description": "Execute a shell command in the sandbox",
        "parameters": {
          "type": "object",
          "properties": {"cmd": {"type": "string"}},
          "required": ["cmd"]
        }
      }
    }
  ],
  "messages": [
    {"role": "system", "content": "You are a careful systems engineer."},
    {"role": "user", "content": "Find why the service fails to bind port 8080."},
    {
      "role": "assistant",
      "reasoning_content": "Let us inspect active listeners and unit logs first.",
      "content": "",
      "tool_calls": [
        {
          "id": "call_1",
          "type": "function",
          "function": {"name": "run_shell", "arguments": "{\"cmd\":\"ss -tulpn\"}"}
        }
      ]
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "tcp LISTEN 0 128 *:8080 ..."},
    {
      "role": "assistant",
      "reasoning_content": "An old worker still holds port 8080.",
      "content": "Port 8080 is already held by an orphaned worker process."
    }
  ]
}
```

### Supported Fields & Supervision Controls

- **`messages` (required):** non-empty list of `"system"`, `"user"`,
  `"assistant"`, and `"tool"` turns.
  - **Reasoning traces (`<think>`):** pass `"reasoning_content": "..."` (or
    `"reasoning": "..."`) on assistant messages, **or** pass structured blocks
    `"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]`.
  - **Direct non-thinking rows:** set `"thinking_mode": "chat"` or
    `"reasoning_effort": "none"` on individual rows that should answer without a
    `<think>` block.
  - **Tool calls & results:** every assistant `tool_calls[i].id` must match a
    subsequent `"role": "tool", "tool_call_id": "..."` turn before the next user
    or assistant message (unless the conversation intentionally terminates on an
    assistant tool call). When `"tools"` is present on the row, every called
    `function.name` must be declared in `"tools"`, and `function.arguments` must
    be valid JSON.
  - **Per-turn loss weights:** `--train-on all-assistant` (default) supervises
    every assistant turn (`weight = 1.0`); `--train-on last-assistant` masks
    assistant turns prior to the final user turn. Any assistant message can
    override its supervision via `"trainable": false` (`weight = 0.0`) or
    `"weight": 0.5`.
- **`group` (recommended):** logical task, repository, or session identifier.
  `prepare-dataset` keeps all rows (and all chunked windows) sharing a `group`
  in the same split (`train` or `val`), `tokenize` preserves `"group"` in
  `.tokens.jsonl`, and `trainer` reports per-group validation loss
  (`val_nll_by_group`) at every evaluation step.
- **`category` / `track` (optional):** stratum label used by `prepare-dataset`
  so domain traces and general anchors are balanced proportionally across
  `train` and `val`.

## 2. Curation Practices for Long-Context Agent SFT

1. **Mix ~15% - 20% general anchors (`--anchors-jsonl`):** when fine-tuning
   heavily on long multi-turn agent trajectories, include a small anchor set of
   general chat, concise Q&A, and standard coding/tool turns via
   `--anchors-jsonl`. Track anchor retention separately during training via
   `val_nll_by_group` (`anchor_*` vs domain groups).
2. **Use `--loss-weighting example` (default) on mixed sequence lengths:** when
   rows span `1K` to `243K` tokens, token-weighted loss lets one `240K`-token
   session outweigh fifty `2K`-token turns. Example weighting (`1 / active_rows`
   per batch) gives short and long examples equal optimizer voice.
3. **Never slice overlong sessions mid-tool-call or mid-`<think>`:** naive
   token truncation cuts open `tool_calls` away from their `tool` responses or
   leaves unclosed `<think>` blocks, teaching malformed DSML output. Use
   `prepare-dataset` (`--chunk-tokens 240000`) to split long trajectories only
   at closed tool-call boundaries.

## 3. Preparing & Splitting Datasets (`prepare-dataset`)

`prepare-dataset` ingests one or more raw chat JSONL files (plus optional
`--anchors-jsonl`), splits trajectories exceeding `--chunk-tokens` (`240,000`
default, leaving safety margin below `262,144`) at **closed tool-call
boundaries**, performs a deterministic **zero-leakage group-stratified
train/val split**, runs `check-dataset` automatically, and writes
`<name>.train.jsonl`, `<name>.val.jsonl`, and `<name>.report.json`.

### How Closed-Tool-Boundary Chunking Works
- Each assistant turn with `tool_calls` and all of its matching `role: "tool"`
  responses are grouped into an indivisible atomic unit (`open_call_ids` is
  empty at every unit boundary).
- Windows pack consecutive atomic units up to `--chunk-tokens`.
- Continuation windows (`window >= 2`) automatically carry forward the original
  `system` prompt (and `tools` schema) plus a bounded continuation `user` header
  referencing the initial user task, and inherit the parent trajectory's
  `"group"` so sibling chunks never split across `train` and `val`.

### Offline Preparation (Any Host, No GPU Required)

```bash
python3 -m dsv41_train.cli prepare-dataset \
  --input-jsonl raw/domain_traces.jsonl \
  --anchors-jsonl raw/general_anchors.jsonl \
  --output-dir ./data \
  --name my-agent-sft \
  --chunk-tokens 240000 \
  --max-seq-len 262144 \
  --val-ratio 0.10 \
  --holdout-groups eval-benchmark-1,eval-benchmark-2 \
  --seed 42
```

### One-Step Exact Prep + V4.1 Tokenization Inside `spark-ds41f:1214`

Running `prepare-dataset --tokenize` inside `spark-ds41f:1214` (CPU-only; no
`--gpus` flag required) measures exact `DeepseekV41Tokenizer` token counts
during 240K window packing **and** emits `<name>.{train,val}.tokens.jsonl` in
one pass:

```bash
docker run --rm --entrypoint python3 \
  -v /var/tmp/models/DeepSeek-V4.1-Flash-1214:/model:ro \
  -v "$HOME/dsv41-train:/opt/dsv41-train:ro" \
  -v "$HOME/dsv41-train-runs:/runs:rw" \
  -e PYTHONPATH=/opt/dsv41-train:/opt/spark-ds41f/candidate/vllm \
  spark-ds41f:1214 -m dsv41_train.cli prepare-dataset \
    --model-dir /model \
    --input-jsonl /runs/raw/domain_traces.jsonl \
    --anchors-jsonl /runs/raw/general_anchors.jsonl \
    --output-dir /runs/data \
    --name my-agent-sft \
    --chunk-tokens 240000 \
    --max-seq-len 262144 \
    --val-ratio 0.10 \
    --tokenize
```

## 4. Auditing & Visualizing Loss Masks (`check-dataset`)

Run `check-dataset` on either raw chat JSONL or pre-tokenized `.tokens.jsonl`
before launching a multi-hour cluster run. It exits with code `0` on `PASS` and
code `2` on `FAIL`:

```bash
python3 -m dsv41_train.cli check-dataset \
  --train-jsonl ./data/my-agent-sft.train.tokens.jsonl \
  --val-jsonl ./data/my-agent-sft.val.tokens.jsonl \
  --model-dir /var/tmp/models/DeepSeek-V4.1-Flash-1214 \
  --max-seq-len 262144 \
  --inspect-row 0 --inspect-split train
```

### What `check-dataset` Verifies
1. **Schema & supervision:** non-empty valid roles, finite non-negative loss
   weights, `len(ids) == len(loss_weights)`, token IDs in `[0, vocab_size)`,
   `seq_len <= max_seq_len`, and `> 0` supervised target tokens on every row.
2. **Tool-call integrity:** unique `tool_call.id`s, every called tool declared
   in `tools` (when `tools` is provided), valid JSON in `function.arguments`,
   no orphan/duplicate `tool_call_id` results, and no unanswered mid-session
   tool calls.
3. **Zero split leakage:** exact `0` `"group"` overlap between `train` and
   `val`, `0` cross-split duplicate rows, and `0` leaked `--holdout-groups`.
4. **Hygiene & loop detection:** scans for accidental API keys/private keys
   (`sk-*`, `ghp_*`, `hf_*`, `AKIA*`, PEM keys), RFC1918 private IPv4 addresses
   (pass `--allow-private-ips` when traces legitimately target isolated
   `10.x`/`172.16.x` lab containers), and degenerate 12-gram repetition loops
   in assistant turns.
5. **Length histogram & runtime estimate:** reports `min / p50 / p95 / max`
   sequence lengths, bucketed token distribution, supervision ratio, and
   empirical wall-clock estimates for both **8-Spark** and **4-Spark** clusters.

### Terminal & Browser Loss-Mask Inspection
- **Terminal (`--inspect-row N`):** decodes `.tokens.jsonl` token IDs directly
  from `tokenizer.json` using a pure-Python ByteLevel BPE decoder (no GPU or
  `vllm` package needed on the host) and prints contiguous `[TRAIN w=1 ...]`
  (green) vs `[MASK w=0 ...]` (dim) spans so you can confirm `<think>`, DSML
  tool calls, and final answers are supervised while system prompts, user turns,
  and tool outputs have `weight = 0`.
- **Browser (`Dataset & Loss-Mask Studio` in WebUI v2):** pass `--dataset-dir`
  (or `--train-jsonl` / `--val-jsonl`) and `--model-dir` to
  `dsv41_train.monitor` and open the **Dataset & Loss-Mask** tab at
  `http://<rank0-ip>:8765/` to browse histograms, filter rows by `group`, and
  inspect color-highlighted token spans interactively.
