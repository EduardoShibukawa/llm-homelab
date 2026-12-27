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
job_budget_s: 3600
max_iterations: 4
env_passthrough:
  - LLMH_PACK
  - LLMH_GATE_PARITY_ONLY
  - LLMH_AR_CTX
  - LLMH_AB_NONCE_SEED
  - LLMH_MIN_GPU_MHZ
  - AR_REPO_ROOT
proposer:
  kind: patches
---

# llm-homelab Kernel Autoresearch Contract (`LH-I003-S02`)

Calibrated from `LH-I003-S01` (`docs/benchmarks/2026-12-26-autoresearch-calibration.md`):
- `reps: 3` (smallest 0-FP count was 2; +1 for median stability across 36 A/A pairs).
- `min_gain: 0.0503` (primary 2-run steady-clock ceiling; override to `0.0996` when running without clock guard).
- `iteration_budget_s: 760` (`rebuild_s=22s`, `gates_s=511..549s`, `paired_bench~60s`, with margin).
- `job_budget_s: 3600`, `max_iterations: 4`.
- All 8 `PACK_GATES` run under `lockf -k /tmp/llmh-pack.lock` with `LLMH_GATE_PARITY_ONLY=1` so only absolute tok/s floors in `v11b_fused` and `v15_spec` are skipped; every parity, determinism, chi-square, thinking-budget, and acceptance check stays hard-blocking.
- `paired_bench.sh` records GPU active clock via `bench/tools/gpufreq.py` and emits one JSON line matching `metric.path` (`decode_tok_s`).
