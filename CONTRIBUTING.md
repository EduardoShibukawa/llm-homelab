# Contributing to llm-homelab

Short, indexable checklist for the `engine/` (Rust + Metal) work. The full theory and architecture live in
[`docs/architecture/llm-homelab-engine-guide.md`](docs/architecture/llm-homelab-engine-guide.md); read it and
[`docs/reference/rust-perf-conventions.md`](docs/reference/rust-perf-conventions.md) before touching code.

This project uses the **Orca worker** model: workers implement slices in a shared directory and **do not commit**
the coordinator integrates. The repo-root [`AGENTS.md`](AGENTS.md) has the short rules and map; orchestration details are in
[`.claude/skills/llmh-orchestrate/SKILL.md`](.claude/skills/llmh-orchestrate/SKILL.md), and crate rules in
`engine/crates/gpu/AGENTS.md` and `engine/crates/server/AGENTS.md`.

---

## 1. Read first

| Document | Purpose |
|---|---|
| `docs/architecture/llm-homelab-engine-guide.md` | Architecture + every verified/rejected optimization, config profiles. |
| `engine/ARCHITECTURE.md` + `docs/ADRs/006-engine-layered-runtime.md` | Layered runtime, code map, invariants (determinism, MSL arithmetic). |
| `docs/reference/kernel-conventions.md` | Kernel family → parity test → artifact map. |
| `docs/reference/numeric-conventions.md` | Parity tiers T0/T1/T2, f32 vs BF16, thresholds. |
| `docs/reference/rust-perf-conventions.md` | Where the time goes; how to A/B. |

---

## 2. PR verification checklist

Run these before reporting a slice done. GPU commands require **AC power** and the **GPU lock**.

### 2.1 Parity (never negotiable)

Parity tiers are defined in `engine/crates/gpu/src/harness.rs`: **T0** = bit-identical at BF16 granularity; **T1** = ≤1 ULP BF16; **T2** = recurrent f32 state (`rel_l2`). Do not relax thresholds, do not `#[ignore]` a failing test.

```bash
# Whole workspace, release, serial (the ratchet target)
cd engine && cargo test --workspace --release

# Pack gates (need the pack + GPU lock; use the Makefile recipes)
make test            # workspace release, serial
make gates-pack      # full G-pack list from docs/tasks/_worker_specs/ARQ-COMMON.md
make gate TEST=<test>  # one gate, e.g. v14_verify / idxc_plan / v9_e2e
```

Mandatory identity/parity gates when the change touches those paths: `v11b_fused`, `v13b_mtp`, `v14_verify`,
`v15_spec`, `idxg_long_mtp`, `idxc_plan`, `idxj_verify_identity`, `idxk_spec_identity` — always under
`lockf -k /tmp/llmh-pack.lock`, `--release`, `--ignored`, `--test-threads=1`.

### 2.2 Real-workload before/after

`scripts/bench_coding_agent.py` (Scenario A warm `pi` session, B multi-agent, C tool-call quality) is the
primary promotion gate — cold `ab_ttft.py` on random words is **not** representative of agent load.

```bash
# Same session, GPU lock held, AC power
lockf -k /tmp/llmh-pack.lock python3 scripts/bench_coding_agent.py ...   # before
# ... apply change ...
lockf -k /tmp/llmh-pack.lock python3 scripts/bench_coding_agent.py ...   # after
```

Record TTFT (cold T1 + incremental med/p95), decode tok/s, `cached_tokens` hit rate, RSS/swap delta. A change is
promoted to default **only** if it beats baseline with numerical/quality parity preserved.

### 2.3 Quality gate (lossy changes only)

Any quantization/layout/numeric shortcut must pass the KL/top1 gate:

```bash
python3 scripts/quality_gate.py capture --out ref.jsonl --port 8011 --prompts prompts.txt
python3 scripts/quality_gate.py compare --ref ref.jsonl --cand cand.jsonl --max-kl 0.005 --min-top1 0.99
```

### 2.4 GPU lock & AC power

- Every GPU-touching command is prefixed with `lockf -k /tmp/llmh-pack.lock`; hold it only for the command's duration.
- Machine must be on AC: `pmset -g batt` shows `AC Power`. Timing tests abort on battery (`bench_guard()`);
  `LLMH_ALLOW_BATTERY=1` is debug-only and its JSON is marked `valid: false`.
- Prefill tests are serial: `--test-threads=1`. No other GPU process of yours running.

### 2.5 Ratchet rule

```bash
make ratchet   # == python3 docs/tasks/_runner/ratchet.py check
```

- **Never edit `docs/benchmarks/ratchet.json`** — thresholds change only by owner decision.
- Any *new* regression = failed gate. New metrics go to `docs/tasks/TASK-003-artifacts/ratchet_pending/<SLICE>.json`.
- For differences under ~3%, run alternated A/B (`make ab REF_BASE=<ref> REF_NEW=<ref> CTX='1k 8k'`) instead of
  comparing across sessions (~10% clock drift between sessions).

### 2.6 Benchmark JSONs are artifacts, not source

Benchmark/parity JSONs are **not committed to the tree**. Write temporary run output to `/tmp/bench_coding_agent_<label>.json`
and parity artifacts to `docs/tasks/TASK-003-artifacts/compare_<SLICE>.json` (one JSON line per tensor, consumed by
the judge/ratchet). The A/B result goes on the PR as the **`Bench A-B` PR artifact** (static HTML rendered from the
runner's `summary.json` and machine state by `scripts/bench_report.py`, both read from the run's `LLMH_BENCH_SUMMARY` and `LLMH_MACHINE_STATE` annotations, pinned to side B's SHA), and the raw JSONs stay in the workflow run's artifacts, so reviewers
can check the numbers without re-running on GPU. Names, pinning and what must stay out are in
[SPEC-H80 §4](https://github.com/EduardoShibukawa/agent-harness/blob/main/docs/apps/hkit/specs/SPEC-H80-pr-intent-result-and-artifacts.md).

---

### 2.7 Formatting

Run `cd engine && cargo fmt --all` before every commit. CI (`engine-linux`) runs `cargo fmt --check` with the
rustfmt from `engine/rust-toolchain.toml` and fails on any unformatted file; `mise run fmt:check` (also the first
step of `mise run verify`) runs the same check locally.

## 3. Commit & report conventions

- Everything in git and on GitHub is English: code, docs, commits, PR titles and bodies, reviews, PR artifacts.
- PR bodies follow `.github/pull_request_template.md` (Intent, Result, Verification, Risk and rollback, Review focus).
- Workers do **not** commit/reset/checkout/rebase/stash/clean; the coordinator integrates. Never `cargo clean`.
- No push/deploy. No edits to `docs/benchmarks/ratchet.json` or `docs/tasks/TASK-003-artifacts/compare_V12.json`.
- Deliver a report at `docs/tasks/_worker_reports/<SLICE>.md`: files changed, exact commands + output excerpts,
  before/after numbers, deviations, and what remains. If you measured decode, update/create a doc in `docs/benchmarks/`.
