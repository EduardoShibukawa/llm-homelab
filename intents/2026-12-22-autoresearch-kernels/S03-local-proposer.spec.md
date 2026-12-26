---
kind: spec
id: LH-I003-S03
intent: LH-I003
milestone: K2
title: "Local Qwen4 proposer in the autoresearch loop: loopback serve hooks, bounded run (>= 10 rows), confirmation run, owner-only draft PR"
state: running
exec: antigravity
priority: 4
depends_on: [LH-I003-S02, AH-I011-S02, AH-I011-S04, AH-I008]
needs_mac: true
draft: S03-local-proposer.draft.md
source: null
approval:
  by: owner
  at: 2026-12-26T22:55:18Z
  spec_hash: a628dd5f90768e780d3dd4498c172080cf644bacaa85ccbb9d2e25e8521b3868
  quote: "sim"
  notes: "owner waived AH-I008 entry gate for bounded Seatbelt-isolated S03 run"
judge: null
owner_only: true   # runs on the owner's Mac GPU runner and opens an autoresearch/* draft PR
pr: null
updated: 2026-12-26
---

# LH-I003-S03 — Local Qwen4 proposer in the autoresearch loop

## Why

Covers Done criterion #5 (`Local proposer`) of `LH-I003`: with `LH-I003-S01` (calibration) and
`LH-I003-S02` (Mac runner workflow, Seatbelt isolation, parity-only gates, two identical replay
runs) complete on `main`, and `AH-I011-S02`/`AH-I011-S04` already built into the installed `hkit`
CLI, this SPEC wires the local Qwen4 `serve` binary as an `openai_compatible` loopback proposer
under the E1 alternation rule (proposer and bench/gates never hold the GPU at the same time).

## Scope

In:

1. **Loopback proposer hooks (`bench/autoresearch/proposer_start.sh` and `proposer_stop.sh`).**
   - `proposer_start.sh`: starts the pre-warmed release `serve` binary on `http://127.0.0.1:18099`
     under `lockf -k /tmp/llmh-pack.lock` (`LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`,
     `LLMH_KV_CAP=32768`, `LLMH_PACK`), writes its PID to `$AR_OUT_DIR/proposer.pid`, and waits
     until `GET /v1/models` answers (or fails cleanly with process cleanup).
   - `proposer_stop.sh`: terminates the proposer PID and its child processes (`TERM`, then
     `KILL`), removes `proposer.pid`, and verifies both that `127.0.0.1:18099` no longer answers
     and that `/tmp/llmh-pack.lock` is free before returning 0 (enforcing E1 / AH-I011 Q2).
   - Both scripts reject non-loopback bindings and never read or pass secrets.
2. **Model-proposer contract (`bench/autoresearch/program-llm.md`).**
   - Valid `AH-I011-S02` YAML front matter (`hkit autoresearch check` exits 0):
     - `target_file`: `engine/crates/gpu/kernels/k_elem.metal` (12.9 KB, active on the default
       `serve` spec-decode path; overridable via workflow input for any 4–15 KB decode kernel).
     - `frozen`: same protected list as `bench/autoresearch/program.md`, plus
       `bench/autoresearch/program-llm.md`.
     - `gate_cmds`: all 8 `PACK_GATES` via `bench/autoresearch/run_gates.sh <gate>` with
       `LLMH_GATE_PARITY_ONLY=1`.
     - `bench_cmd`: `bench/autoresearch/paired_bench.sh` (`--warmup 1`, `gpufreq.py`,
       `LLMH_MIN_GPU_MHZ=900`).
     - `metric`: `{ name: decode_tok_s_1k, path: decode_tok_s, direction: maximize }`,
       `reps: 3`, `min_gain: 0.0503`, `iteration_budget_s: 760`, `job_budget_s: 7200`,
       `max_iterations: 12`.
     - `proposer`:
       - `kind: openai_compatible`
       - `base_url: http://127.0.0.1:18099/v1`
       - `model: qwen4`
       - `max_context_tokens: 32768`
       - `max_output_tokens: 6144`
       - `timeout_s: 300`
       - `start_cmd: bench/autoresearch/proposer_start.sh`
       - `stop_cmd: bench/autoresearch/proposer_stop.sh`
   - Prose body gives exact MSL / parity / strict-FMA / launch-shape constraints and the
     `HYPOTHESIS:` + single-fenced-block answer contract.
3. **Workflow extension (`.github/workflows/autoresearch.yml`).**
   - Add `mode` choice input (`patches` default, `local_proposer` opt-in) and `max_iterations`
     input (empty = contract default, or integer `1..20`).
   - Keep `workflow_dispatch` only, `[self-hosted, macOS, ARM64, llmh-gpu]`,
     `permissions: { contents: read }`, `persist-credentials: false`, `$HOME` mask in step 1,
     `machine_state.sh pre`/`post` (`if: always()`), `--require-isolation`, and zero write token.
   - Upload sanitized `results.tsv`, `kept/*.patch`, `prompts/*.json` (when present),
     `stdout.log`, `runner_stdout.log`, and `summary.json` (`$HOME -> ~`).
4. **One bounded real run, confirmation, and owner-only draft PR.**
   - Run one bounded `local_proposer` dispatch on the self-hosted Mac GPU runner with
     `max_iterations: 12` producing at least 10 ledger rows in `results.tsv`.
   - Record a sanitized summary report under `docs/benchmarks/`.
   - For any kept patch series: run a fresh confirmation run (`main` vs branch head, paired
     `bench/autoresearch/paired_bench.sh` and full `PACK_GATES`; add `scripts/quality_gate.py
     compare --max-kl 0.005 --min-top1 0.99` if the edit is lossy), write
     `docs/tasks/TASK-003-artifacts/ratchet_pending/<slug>.json`, and open a draft PR on
     `autoresearch/<slug>-<date>` for owner-only merge (`docs/INTENT.md`, Merge / Q1). If zero
     edits are kept, record the ledger analysis and close `S03` with zero engine PR needed.

Out:

- Changing `model/`, `harness.rs` parity tiers, `docs/benchmarks/ratchet.json`, or
  `compare_V12.json`.
- Auto-merging any `autoresearch/*` PR (owner merges only, `LH-I003` Q1).
- Hosted or paid LLM APIs (`hkit` rejects non-loopback `base_url`).
- Multi-file edits or launch-shape changes.

## Done when

- [ ] **AC-1** `bench/autoresearch/proposer_start.sh` and `proposer_stop.sh` are executable,
      bind loopback only (`127.0.0.1`), enforce `/tmp/llmh-pack.lock`, and confirm the port
      is closed and lock is free on stop (E1: proposer and bench never overlap on the GPU).
- [ ] **AC-2** `bench/autoresearch/program-llm.md` passes `hkit autoresearch check`, targets
      a <= 15 KB decode-path kernel, freezes all protected paths including itself, uses
      loopback `base_url`, and keeps S01-calibrated `reps`/`min_gain`/`iteration_budget_s`.
- [ ] **AC-3** `.github/workflows/autoresearch.yml` accepts `mode` (`patches` |
      `local_proposer`) and bounded `max_iterations` (`1..20`), retains read-only permissions,
      `persist-credentials: false`, `$HOME` mask, `machine_state.sh pre/post`, and
      `--require-isolation`, and uploads sanitized `prompts/` alongside `results.tsv` and
      `kept/`.
- [ ] **AC-4** One bounded `local_proposer` GitHub Actions run on the Mac GPU runner succeeds
      with **>= 10 rows** in `results.tsv`, zero proposer/bench GPU overlap, and zero `/Users/`
      or `/home/[a-z]` leaks.
- [ ] **AC-5** If any edit is `KEEP`, a fresh confirmation run (`main` vs branch head, paired
      + full `PACK_GATES`, plus `quality_gate.py` if lossy) passes, `ratchet_pending/<slug>.json`
      is written, and a draft PR `autoresearch/<slug>-<date>` is opened for owner-only merge.
      If zero edits are `KEEP`, a sanitized report summarizes the verdicts (`REVERT`,
      `NOPROPOSAL`, `SCOPE`, `TIMEOUT`, `CRASH`).
- [ ] **AC-6** `Secret Scan (gitleaks)` passes green, zero committed bench JSON/logs, and
      `pgrep -x serve` is empty after completion.
- [ ] **BC-1** Boundary check: the >= 10 ledger rows come from a real local Qwen4
      `local_proposer` dispatch on the self-hosted Mac GPU runner (linked in the report / PR),
      not from a scripted or mocked server.

## Verifier

Run from the repo root in bash once implemented. Every command must exit 0.

```sh
W=.github/workflows/autoresearch.yml
# AC-1
test -x bench/autoresearch/proposer_start.sh && test -x bench/autoresearch/proposer_stop.sh || exit 1
bash -n bench/autoresearch/proposer_start.sh bench/autoresearch/proposer_stop.sh || exit 1
grep -q '127\.0\.0\.1' bench/autoresearch/proposer_start.sh || exit 1
grep -q 'llmh-pack\.lock' bench/autoresearch/proposer_start.sh || exit 1
# AC-2
test -f bench/autoresearch/program-llm.md || exit 1
grep -q 'openai_compatible' bench/autoresearch/program-llm.md || exit 1
grep -q 'http://127\.0\.0\.1:18099/v1' bench/autoresearch/program-llm.md || exit 1
command -v hkit >/dev/null && hkit autoresearch check bench/autoresearch/program-llm.md || exit 1
# AC-3
python3 - "$W" <<'PY' || exit 1
import sys, yaml
w = yaml.safe_load(open(sys.argv[1]))
on = w.get(True) or w.get("on")
assert list(on) == ["workflow_dispatch"], on
assert "mode" in on["workflow_dispatch"]["inputs"]
assert "max_iterations" in on["workflow_dispatch"]["inputs"]
assert w["permissions"] == {"contents": "read"}, w["permissions"]
job = next(iter(w["jobs"].values()))
assert job["runs-on"] == ["self-hosted", "macOS", "ARM64", "llmh-gpu"], job["runs-on"]
text = yaml.safe_dump(w)
assert "persist-credentials: false" in text
assert "--require-isolation" in text
assert "prompts" in text
PY
# Hygiene
! grep -rnEq '/Users/|/home/[a-z]' "$W" bench/autoresearch/ || exit 1
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud / mac | every command exits 0 |
| Secret scan | `Secret Scan (gitleaks)` | cloud | pass |
| Local proposer run | `autoresearch (Mac GPU)` (`mode=local_proposer`) | mac | >= 10 ledger rows, Seatbelt, `NO_LEAKS` (AC-4, BC-1) |
| Confirmation run (if `KEEP`) | fresh `main` vs branch paired + `PACK_GATES` (+ `quality_gate.py` if lossy) | mac | pass, draft PR opened (AC-5) |

## Dependencies and order

- `LH-I003-S02`: `done` (2026-12-26; Run 1 `52013516400` and Run 2 `52016134844` identical).
- `AH-I011-S02` (model proposer) and `AH-I011-S04` (Seatbelt sandbox): already built into the
  installed `hkit` CLI (`~/.local/bin/hkit`).
- `AH-I008` (local-model-in-flow entry gate in `agent-harness`): currently `open`; closing
  `LH-I001` as `done` unblocks it. Because `S03` runs read-only, Seatbelt-isolated, and with
  owner-only draft PR merge (`docs/INTENT.md`, Merge / Q1), the owner may optionally waive
  `AH-I008` when approving `S03` to execute immediately.
- Requires owner approval before execution (`owner_only: true`).
