---
kind: spec
id: LH-I003-S02
intent: LH-I003
milestone: K1
title: "Autoresearch Mac runner workflow: two-binary paired bench, parity-only gates, keep-or-revert, deterministic 4-candidate replay"
state: running
exec: antigravity
priority: 4
depends_on: [LH-I003-S01, AH-I011-S01]
needs_mac: true
draft: S02-autoresearch-loop.draft.md
source: null
approval:
  by: owner
  at: 2026-12-26T20:46:27Z
  spec_hash: 62c6d18fd80ea6005b9698b4b8fb1806db6179a50d27300ebf728afdb713d7dd
  quote: "vamos"
judge: null
owner_only: true   # its jobs run on the owner's Mac GPU runner
pr: null
updated: 2026-12-26
---

# LH-I003-S02 — Autoresearch runner job and deterministic replay

## Why

Covers Done criteria #3 (`Runner job`) and #4 (`Replay passes`) of `LH-I003`: wiring the tested
`hkit autoresearch run` supervisor (`AH-I011-S01`) onto the self-hosted Mac GPU runner with
two-binary paired `make ab` benchmarking, full `PACK_GATES` parity enforcement, and a fixed
4-candidate replay suite (no model proposer yet). Directly addresses the calibration finding
from `LH-I003-S01` ([2026-12-26 report](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md)):
across 4 runner jobs (32/32 gate executions), parity was 100% clean, while `v15_spec`'s
absolute `>= 96 tok/s` floor tripped on 3/4 runs under laptop GPU clock settling even when the
spec/AR ratio remained pinned at `1.53x–1.62x`, and `pmset -g therm` recorded zero warnings.

## Scope

In:

1. **Opt-in parity-only gate mode (`LLMH_GATE_PARITY_ONLY=1`).** In
   `engine/crates/gpu/tests/v11b_fused.rs` and `engine/crates/gpu/tests/v15_spec.rs`, when
   `LLMH_GATE_PARITY_ONLY=1` is set, skip **only** the absolute throughput assertions
   (`decode >= 60 tok/s` / `B_eff >= 185 GB/s` in `v11b_fused`; Criterion `(e)` `>= 96 tok/s`
   in `v15_spec`). Every parity tier (`T0`/`T1`/`T2`), determinism check, chi-square check,
   thinking-budget check, and 6-prompt acceptance check stays hard-blocking. When the env var is
   unset (the default for `make gates-pack`), behavior is completely unchanged.
2. **Contract and paired-bench wrapper (`bench/autoresearch/`).**
   - `bench/autoresearch/program.md`: valid `AH-I011-S01` contract
     (`schemas/autoresearch_program.schema.json`), parameterized from `LH-I003-S01`:
     `reps: 3`, `min_gain: 0.0503` (conservative override input `0.0996` supported when running
     without clock settling), `iteration_budget_s: 760`, `job_budget_s: 3600`,
     `max_iterations: 4`, `target_file` set to one 4–15 KB decode-path `.metal` kernel,
     `frozen` covering `engine/crates/gpu/src/harness.rs`, `engine/crates/model/**`,
     `engine/crates/gpu/tests/**`, `bench/**`, `scripts/**`, `.github/**`,
     `docs/benchmarks/ratchet.json`, `docs/tasks/TASK-003-artifacts/compare_V12.json`, and
     `bench/autoresearch/program.md`, `env_passthrough: ["LLMH_PACK", "LLMH_GATE_PARITY_ONLY"]`,
     and `gate_cmds` running the full `PACK_GATES` list with `LLMH_GATE_PARITY_ONLY=1` under
     `lockf -k /tmp/llmh-pack.lock`.
   - `bench/autoresearch/paired_bench.sh`: runs `make ab` (best binary vs candidate binary in
     ABBA order, `ctx=1k`, paired nonces) with `bench/tools/gpufreq.py` active clock telemetry
     (enforcing a configurable minimum active clock floor before sampling), printing one
     last-line JSON object matching `metric.path` for `hkit autoresearch run`.
3. **Workflow `.github/workflows/autoresearch.yml`.** `workflow_dispatch` only, on
   `[self-hosted, macOS, ARM64, llmh-gpu]`, `permissions: { contents: read }`,
   `persist-credentials: false`, `$HOME` masked in step 1, strict validation of `ref`,
   `target_file` (`engine/crates/gpu/kernels/[a-z0-9_]+\.metal`), and `candidates_dir`,
   calling `.github/scripts/machine_state.sh pre` before work and `post` with `if: always()`.
   Builds best and candidate `serve` binaries under `/tmp/llmh-pack.lock`, runs
   `hkit autoresearch check` then `hkit autoresearch run`, prints one `LLMH_AUTORESEARCH {json}`
   summary line, and uploads `results.tsv`, `kept/*.patch`, and sanitized logs (`$HOME -> ~`).
   Holds no write token and never pushes branches or opens PRs.
4. **Deterministic 4-candidate replay fixture and 2 runner dispatches.** Under
   `bench/autoresearch/replay/`: four patches against a single 4–15 KB decode-path kernel file
   pinned to a known parent commit:
   - `01-gain.patch`: a known past decode win re-applied on its parent (expected: `KEEP`);
   - `02-neutral.patch`: a comment-only edit (expected: `REVERT`);
   - `03-broken.patch`: a controlled edit breaking a `PACK_GATES` parity check (expected: `REVERT`);
   - `04-scope.patch`: an edit touching a frozen file outside `target_file` (expected: `SCOPE`).
   Run `.github/workflows/autoresearch.yml` twice on the self-hosted Mac GPU runner and confirm
   both runs produce identical verdicts (`KEEP`, `REVERT`, `REVERT`, `SCOPE`) in `results.tsv`.

Out:

- Local LLM proposer (`LH-I003-S03`), sandboxed untrusted code execution (`AH-I011-S04`).
- Pushing `autoresearch/*` branches or opening draft PRs from the runner.
- Narrowing `PACK_GATES` per kernel file (requires a later evidence-backed SPEC).
- Editing `model/`, `harness.rs` parity tiers, `docs/benchmarks/ratchet.json`, or `compare_V12.json`.

## Done when

- [ ] **AC-1** `LLMH_GATE_PARITY_ONLY=1` skips only absolute tok/s floors in `v11b_fused` and
      `v15_spec`; parity, determinism, chi-square, thinking budget, and acceptance checks stay
      blocking, and default (unset) behavior is unchanged.
- [ ] **AC-2** `bench/autoresearch/program.md` passes `hkit autoresearch check`, matches
      `AH-I011-S01`'s schema, freezes all protected paths (`harness.rs`, `model/**`, tests,
      `bench/**`, `scripts/**`, `.github/**`, `ratchet.json`, `compare_V12.json`, itself), and
      `paired_bench.sh` records `gpufreq.py` active clock and outputs valid last-line JSON.
- [ ] **AC-3** `.github/workflows/autoresearch.yml` runs only on `workflow_dispatch` and
      `[self-hosted, macOS, ARM64, llmh-gpu]`, has `contents: read` and
      `persist-credentials: false`, masks `$HOME` in step 1, validates inputs strictly, calls
      `machine_state.sh pre` and `post` (`if: always()`), runs `hkit autoresearch run`, prints
      `LLMH_AUTORESEARCH`, and uploads `results.tsv` and `kept/*.patch` with `$HOME` replaced by `~`.
- [ ] **AC-4** Two consecutive Mac runner dispatches over the 4-candidate replay suite succeed
      and return the exact same verdicts (`KEEP`, `REVERT`, `REVERT`, `SCOPE`) in `results.tsv`.
- [ ] **AC-5** `engine (Mac GPU)` / `engine-linux` / `Secret Scan` pass green, with zero
      `#[allow]`, zero `/Users/` or `/home/[a-z]` leaks, and zero committed bench JSON/logs.
- [ ] **BC-1** Boundary check: both replay verdicts come from GitHub Actions runs on the Mac
      runner (linked in the PR `Verification` artifact), not from a local-only mock.

## Verifier

Run from the repo root in bash once implemented. Every command must exit 0.

```sh
W=.github/workflows/autoresearch.yml
# AC-3
python3 - "$W" <<'PY' || exit 1
import sys, yaml
w = yaml.safe_load(open(sys.argv[1]))
on = w.get(True) or w.get("on")
assert list(on) == ["workflow_dispatch"], on
assert w["permissions"] == {"contents": "read"}, w["permissions"]
job = next(iter(w["jobs"].values()))
assert job["runs-on"] == ["self-hosted", "macOS", "ARM64", "llmh-gpu"], job["runs-on"]
steps = job["steps"]
assert "add-mask" in steps[0]["run"], steps[0]
text = yaml.safe_dump(w)
assert "persist-credentials: false" in text
assert "machine_state.sh pre" in text and "machine_state.sh post" in text
assert any(s.get("if") == "always()" and "machine_state.sh post" in s.get("run", "") for s in steps)
assert "engine/crates/gpu/kernels/[a-z0-9_]+" in text and "ls-remote" in text
assert "hkit autoresearch run" in text
PY
# AC-1 & AC-2
grep -q 'LLMH_GATE_PARITY_ONLY' engine/crates/gpu/tests/v11b_fused.rs || exit 1
grep -q 'LLMH_GATE_PARITY_ONLY' engine/crates/gpu/tests/v15_spec.rs || exit 1
test -f bench/autoresearch/program.md && test -x bench/autoresearch/paired_bench.sh || exit 1
grep -q 'gpufreq.py' bench/autoresearch/paired_bench.sh || exit 1
command -v hkit >/dev/null && hkit autoresearch check bench/autoresearch/program.md || exit 1
# AC-4 fixture files
for p in 01-gain.patch 02-neutral.patch 03-broken.patch 04-scope.patch; do
  test -f "bench/autoresearch/replay/$p" || exit 1
done
# AC-5 hygiene
! grep -rnEq '/Users/|/home/[a-z]' "$W" bench/autoresearch/ || exit 1
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud / mac | every command exits 0 |
| Secret scan | `Secret Scan (gitleaks)` on the PR | cloud | pass |
| Engine build & tests | `engine (Mac GPU)` and `engine-linux` | mac / cloud | pass, 0 warnings |
| Replay run 1 & run 2 | `autoresearch (Mac GPU)` on the replay suite, twice | mac | both emit `KEEP`, `REVERT`, `REVERT`, `SCOPE` (AC-4, BC-1) |

## Dependencies and order

- Depends on: `LH-I003-S01` (calibration parameters; report published in
  [2026-12-26-autoresearch-calibration.md](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md))
  and `AH-I011-S01` (`done` in `agent-harness` PR #117).
- Yields to every `LH-I001` and `LH-I002` job on the Mac runner.
- Requires owner approval before execution (`owner_only: true`).
