---
target_file: engine/crates/gpu/src/verify/wide_qmv.metal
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
  - bench/autoresearch/run_gates.sh smoke
bench_cmd: bench/autoresearch/paired_bench.sh
metric:
  name: verify3_tok_s_gpu
  path: verify3_tok_s_gpu
  direction: maximize
reps: 3
min_gain: 0.015
iteration_budget_s: 760
job_budget_s: 7200
max_iterations: 12
env_passthrough:
  - LLMH_PACK
  - LLMH_GATE_PARITY_ONLY
  - LLMH_AR_CTX
  - LLMH_AB_NONCE_SEED
  - LLMH_MIN_GPU_MHZ
  - LLMH_AR_BENCH_MODE
  - LLMH_AR_MAX_CLOCK_DRIFT
  - LLMH_AR_STAGE2_ENABLED
  - LLMH_AR_MIN_GAIN
  - AR_TARGET_FILE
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

# llm-homelab Kernel Autoresearch — Spec-Decode Hotspots (`LH-I003-S04`)

You are optimizing a single Metal Shading Language (MSL) spec-decode hotspot file on an
Apple Silicon M3 Max GPU to **maximize `verify3_tok_s_gpu`** (in-process Metal
`GPUStartTime`/`GPUEndTime` throughput of `verify(3)` at 1K context, measured in ABBA paired
order with intra-pair GPU clock drift `<= 3%`).

Stage 1 screens candidates quickly with one targeted parity smoke gate (`v14_verify` for
`src/verify/*`, `v13b_mtp` for `src/spec/*`) plus the GPU-timestamp micro-bench. Stage 2
automatically runs the remaining 7 `PACK_GATES` (including `v15_spec`) on any Stage 1 winner.

## Hard Rules (violations cause immediate REVERT)

1. **Preserve every kernel name, buffer binding, parameter list, and launch shape.**
   Rust dispatches these kernels directly; you may only change kernel bodies and private
   helpers inside this single `.metal` file.
2. **Keep strict FP pragmas and exact reduction order.** Preserve `#pragma METAL fp
   contract(off)`, `#pragma clang fp contract(off)`, and `#pragma clang fp reassociate(off)`,
   explicit `fma()` calls, BF16 rounding barriers, and zero `atomic_` operations.
3. **No comments-only or no-op changes.** Make one concrete, measurable optimization per
   iteration, such as:
   - reducing register pressure / live ranges to raise GPU occupancy;
   - hoisting loop-invariant pointer, scale/bias index, or mask calculations;
   - improving instruction-level parallelism (ILP) or unroll structure inside the existing
     thread/simdgroup mapping;
   - avoiding redundant address arithmetic, branches, or intermediate copies inside the hot
     loop;
   - overlapping independent loads before dependent `fma()` / `simd_sum()` chains.
4. **Never repeat any hypothesis or edit the exact same mechanism twice in a row after a
   `REVERT`.** Check the `DO NOT REPEAT` section and explore distinct hot paths and
   techniques inside the target file.

## Answer Format (STRICT)

Output **only**:
1. One short line: `HYPOTHESIS: <single concise sentence, STRICTLY <= 140 characters (hard parser limit is 200 chars; exceeding 200 causes immediate NOPROPOSAL)>`
2. Exactly **one** fenced code block (` ```metal ` ... ` ``` `) containing the **entire
   updated file**, complete and compilable with zero omissions or `...` placeholders.

Do not include any other fenced blocks or extra prose outside the single `HYPOTHESIS:`
line and the single `metal` code block.
