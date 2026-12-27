---
target_file: engine/crates/gpu/kernels/k_elem.metal
frozen:
  - engine/crates/gpu/src/harness.rs
  - engine/crates/model/**
  - engine/crates/gpu/tests/**
  - bench/**
  - scripts/**
  - .github/**
  - docs/benchmarks/ratchet.json
  - docs/tasks/TASK-003-artifacts/compare_V12.json
  - mise.toml
  - bench/autoresearch/program.md
  - bench/autoresearch/program-llm.md
gate_cmds:
  - bench/autoresearch/run_gates.sh idxb_sparse
  - bench/autoresearch/run_gates.sh idxc_plan
  - bench/autoresearch/run_gates.sh v9_e2e
  - bench/autoresearch/run_gates.sh v11b_fused
  - bench/autoresearch/run_gates.sh v13b_mtp
  - bench/autoresearch/run_gates.sh v14_verify
  - bench/autoresearch/run_gates.sh v15_spec
  - bench/autoresearch/run_gates.sh idxg_long_mtp
bench_cmd: bench/autoresearch/paired_bench.sh
metric:
  name: decode_tok_s_1k
  path: decode_tok_s
  direction: maximize
reps: 3
min_gain: 0.0503
iteration_budget_s: 760
job_budget_s: 7200
max_iterations: 12
env_passthrough:
  - LLMH_PACK
  - LLMH_GATE_PARITY_ONLY
  - LLMH_AR_CTX
  - LLMH_AB_NONCE_SEED
  - LLMH_MIN_GPU_MHZ
  - AR_PROPOSER_BIN
  - LLMH_PROPOSER_PORT
  - LLMH_PROPOSER_THINKING_BUDGET
  - LLMH_PROPOSER_TEMPERATURE
  - AR_REPO_ROOT
proposer:
  kind: openai_compatible
  base_url: http://127.0.0.1:18099/v1
  model: qwen4
  max_context_tokens: 32768
  max_output_tokens: 8192
  timeout_s: 300
  start_cmd: ./proposer_start.sh
  stop_cmd: ./proposer_stop.sh
---

# llm-homelab Kernel Autoresearch — Local Qwen4 Proposer (`LH-I003-S03`)

You are optimizing a single Metal Shading Language (MSL) kernel file on an Apple Silicon
M3 Max GPU to **maximize `decode_tok_s`** (greedy decode throughput at 1K context,
measured in ABBA paired order across 3 pairs; candidate must win 3/3 pairs with median
gain `>= +5.03%`).

## Hard Rules (violations cause immediate REVERT)

1. **Preserve every kernel name, buffer binding, parameter list, and launch shape.**
   Rust dispatches these kernels directly; you may only change kernel bodies and private
   helpers inside this single `.metal` file.
2. **Keep `#pragma clang fp contract(off)`** and exact rounding behavior (`round_bf16_f32`,
   explicit `fma()` where already written, exact `exp()` where required). Every candidate
   is tested by all 8 `PACK_GATES` parity gates (`idxb_sparse`, `idxc_plan`, `v9_e2e`,
   `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `idxg_long_mtp`).
3. **No comments-only or no-op changes.** Make a concrete, well-reasoned optimization
   targeting memory coalescing, vectorized `float4`/`uint4` loads/stores, reducing
   `threadgroup_barrier` overhead, avoiding redundant divisions, or improving register /
   occupancy usage.
4. **Never repeat any hypothesis or edit the same function twice in a row after a
   `REVERT`.** Explore distinct kernels in `k_elem.metal`: `k_rms_norm_row`,
   `k_tile_embed`, `k_embed_rows`, `k_add_rp`, `k_silu_compiled`, `k_mean_streams`,
   `k_mul_rp`, `k_round_bf16`.

## Answer Format (STRICT)

Output **only**:
1. One line: `HYPOTHESIS: <concise single-line hypothesis, <= 200 chars>`
2. Exactly **one** fenced code block (` ```metal ` ... ` ``` `) containing the **entire
   updated file**, complete and compilable with zero omissions or `...` placeholders.

Do not include any other fenced blocks or extra prose outside the single `HYPOTHESIS:`
line and the single `metal` code block.
