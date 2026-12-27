---
kind: spec
id: LH-I003-S04
intent: LH-I003
milestone: K2
title: "Autoresearch hotspots and 2-stage funnel: spec-decode target surface, GPU-timestamp micro-bench screening, intra-pair clock guard, and bounded campaign"
state: active
exec: antigravity
priority: 4
depends_on: [LH-I003-S03]
needs_mac: true
draft: S04-hotspots-and-funnel.draft.md
source: null
approval:
  by: owner
  at: 2026-12-27T01:51:48Z
  spec_hash: aa14d8936f15e7226071b435f04a4f83c46c3f33a0dc2d2dfdb7f77a7a09e2da
  quote: "sim"
judge: null
owner_only: true   # runs on the owner's Mac GPU runner and opens an autoresearch/* draft PR
pr: null
updated: 2026-12-27
---

# LH-I003-S04 — Spec-decode hotspots, 2-stage funnel, and proposer hygiene

## Why

The independent audit of `LH-I003-S03` ([run 52028116513](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52028116513),
12/12 rows, 0 `KEEP`, [report](../../docs/benchmarks/2026-12-26-autoresearch-s03-report.md))
identified four structural bottlenecks preventing the loop from finding real decode wins:

1. **Amdahl's Law on `k_elem.metal`.** On the default `serve` 1K spec-decode path, ~92% of
   step time sits inside `VerifyState` (`engine/crates/gpu/src/verify/verify.metal` 70 KB,
   `wide_qmv.metal` 11 KB, `k_attn.metal`) and ~8% inside `FastMtp`
   (`engine/crates/gpu/src/spec/frspec.metal` 6.4 KB). `k_elem.metal` runs only 8 dispatches
   per step (6 on PLE layer 2 — 1 of 40 layers), capping realistic end-to-end gain at
   ~1.0–1.5%, well below `min_gain = 0.0503`. The workflow regex currently blocks all real
   spec-decode files outside `engine/crates/gpu/kernels/`.
2. **Inverted funnel.** Running all 8 `PACK_GATES` (~525 s, with `v15_spec` alone ~290 s)
   before measuring speed spends ~8.5 min on every neutral edit (`634–655 s/iter`). Screening
   with compile + one fast smoke gate + an in-process Metal GPU-timestamp micro-bench first
   cuts neutral-edit cost sharply and allows full `PACK_GATES` only on winners.
3. **Measurement noise.** 64-token HTTP SSE decode with 6 cold `serve` restarts carries ~3–5%
   noise; intra-pair clock drift matters more than an absolute `>= 900 MHz` floor (in `S01`
   Run 2a an A/A pair reached `+9.96%` with all samples `> 1062 MHz`).
4. **Proposer contract and audit trail.** Rewriting a 13 KB file whole with
   `thinking_budget=0` burns ~4,200 output tokens copying unchanged code without a reasoning
   scratchpad; `program-llm.md` hints at `float4`/`uint4` vectorization on fixed 1-thread/elem
   grids; and `hkit` persists `prompts/*.json` before proxy mutation rather than the exact
   forwarded payload.

Operational gaps raised by the same audit (`if: always()` `proposer_stop.sh`, `proposer*.log`
upload, generic `TASK-003-artifacts/` restore, dynamic kernel extraction, and retry `min_mhz`
check) are already resolved on `main` in commit `54e9273` (`bun 1.5.0` + `mise` +
`bench/autoresearch/ar.ts`).

## Scope

In:

1. **Real spec-decode target surface.**
   - Split `engine/crates/gpu/src/verify/verify.metal` (70 KB) into cohesive modules of at most
     15 KB for the hottest sections (e.g., `verify_moe.metal`, `verify_hc.metal`,
     `verify_gdn.metal`) while preserving exact MSL source concatenation order and verifying
     bit-identical `v14_verify` (0-bit diff) on the Mac GPU runner.
   - Widen `.github/workflows/autoresearch.yml` `target_file` validation regex to allow single
     `.metal` files under `engine/crates/gpu/kernels/`, `engine/crates/gpu/src/verify/`, and
     `engine/crates/gpu/src/spec/` (no `..`, no wildcards).
   - Keep `wide_qmv.metal` (11 KB) and `frspec.metal` (6.4 KB) directly selectable as targets.
2. **2-stage evaluation funnel (`bench/autoresearch/ar.ts` + `program-llm.md`).**
   - Stage 1 (fast screen): release compile + one targeted parity smoke gate (`v14_verify` for
     `src/verify/*` or `v13b_mtp` for `src/spec/*`) + paired in-process Metal GPU-timestamp
     micro-bench (`GPUStartTime`/`GPUEndTime`, targeting ~0.5–1.0% noise floor, calibrating
     and lowering `min_gain` to `0.015` when justified by A/A measurements).
   - Stage 2 (full confirmation): run the remaining `PACK_GATES` (including `v15_spec`) and
     end-to-end paired `serve` decode check only on candidates that pass Stage 1.
   - Add unit tests in `bench/autoresearch/ar.test.ts` covering stage routing and clock-drift
     rejection (`mise run autoresearch:test`).
3. **Measurement hygiene and proposer contract.**
   - Enforce intra-pair GPU clock drift guard `|mhz_A - mhz_B| / mhz_A <= 0.03` in
     `bench/autoresearch/ar.ts` (retrying/rejecting drifted pairs cleanly).
   - Remove misleading `float4`/`uint4` vectorization hints for fixed 1-thread/elem grids
     from `bench/autoresearch/program-llm.md`.
   - Persist exact forwarded proxy requests (after proxy mutation, sanitized of `$HOME`) to
     `$AR_OUT_DIR/prompts_sent/*.json` in `bench/autoresearch/ar.ts` and upload them in
     `.github/workflows/autoresearch.yml`.
   - Support bounded reasoning (`thinking_budget`) and evaluate patch/function-scoped
     proposal formatting to cut boilerplate token copy overhead.
4. **One bounded hotspot campaign and confirmation.**
   - Execute one bounded `local_proposer` GitHub Actions run (`max_iterations >= 10`) on the
     Mac GPU runner targeting `engine/crates/gpu/src/verify/wide_qmv.metal` (or
     `verify_moe.metal`).
   - Record a sanitized report under `docs/benchmarks/`.
   - For any `KEEP`: run fresh `main` vs branch confirmation (full `PACK_GATES` + paired
     end-to-end bench, plus `scripts/quality_gate.py compare --max-kl 0.005 --min-top1 0.99`
     if lossy), write `docs/tasks/TASK-003-artifacts/ratchet_pending/<slug>.json`, and open an
     owner-only draft PR on `autoresearch/<slug>-<date>` (`docs/INTENT.md`, Merge / Q1).

Out:

- Changing `model/`, `harness.rs` parity tiers, `docs/benchmarks/ratchet.json`, or
  `compare_V12.json`.
- Auto-merging any `autoresearch/*` PR (owner merges only, `LH-I003` Q1).
- Hosted or paid LLM APIs (loopback `127.0.0.1` only).
- Changing kernel launch shapes, buffer layouts, or multi-file edits inside a single
  autoresearch iteration.
- Altering already closed `S01`/`S02`/`S03` spec files or their `spec_hash`.

## Done when

- [ ] **AC-1** `engine/crates/gpu/src/verify/` contains modular <= 15 KB hotspot files
      (`verify_moe.metal`, `verify_hc.metal`, `verify_gdn.metal`) passing `v14_verify` with
      0-bit diff parity, and `.github/workflows/autoresearch.yml` accepts safe single-file
      targets under `engine/crates/gpu/(kernels|src/verify|src/spec)/`.
- [ ] **AC-2** `bench/autoresearch/ar.ts` implements a 2-stage funnel (Stage 1: compile +
      smoke parity + paired GPU-timestamp micro-bench; Stage 2: remaining `PACK_GATES` only
      for Stage 1 winners), records the measured Stage 1 noise floor justifying the lowered
      `min_gain`, and passes `mise run autoresearch:test`.
- [ ] **AC-3** `bench/autoresearch/ar.ts` enforces intra-pair GPU clock drift
      (`|mhz_A - mhz_B| / mhz_A <= 0.03`) and writes sanitized `prompts_sent/*.json`
      uploaded by `.github/workflows/autoresearch.yml`; `bench/autoresearch/program-llm.md`
      removes misleading `float4`/`uint4` fixed-grid advice and passes
      `hkit autoresearch check`.
- [ ] **AC-4** One bounded `local_proposer` GitHub Actions run on the Mac GPU runner targeting
      `wide_qmv.metal` (or `verify_moe.metal`) succeeds with **>= 10 rows** in `results.tsv`,
      Seatbelt isolation, `prompts_sent/` uploaded, and zero `/Users/` or `/home/[a-z]` leaks.
- [ ] **AC-5** If any edit is `KEEP`, fresh `main` vs branch confirmation (full `PACK_GATES`,
      paired end-to-end bench, `quality_gate.py` if lossy) passes,
      `ratchet_pending/<slug>.json` is written, and a draft PR `autoresearch/<slug>-<date>`
      is opened for owner-only merge. If zero edits are `KEEP`, a sanitized report summarizes
      verdicts, Stage 1 screening speed, and clock-drift rejections.
- [ ] **AC-6** `Secret Scan (gitleaks)` passes green, `cargo check --release --workspace
      --tests` has 0 warnings, zero committed bench JSON/logs, and `pgrep -x serve` is empty
      after completion.
- [ ] **BC-1** Boundary check: the >= 10 ledger rows come from a real local Qwen4
      `local_proposer` dispatch on the self-hosted Mac GPU runner targeting a real spec-decode
      hotspot file (`src/verify/` or `src/spec/`), not `k_elem.metal` or a mock server.

## Verifier

Run from the repo root in bash once implemented. Every command must exit 0.

```sh
W=.github/workflows/autoresearch.yml
# AC-1: modular verify slices (<= 15 KB) & widened workflow target regex
for f in verify_moe.metal verify_hc.metal verify_gdn.metal; do
  p="engine/crates/gpu/src/verify/$f"
  test -f "$p" || exit 1
  sz=$(wc -c < "$p")
  test "$sz" -le 15360 || { echo "$p too large: $sz"; exit 1; }
done
grep -q 'src/verify' "$W" && grep -q 'src/spec' "$W" || exit 1
# AC-2: 2-stage funnel & unit tests
mise run autoresearch:test || exit 1
grep -Eq 'GPUStartTime|GPUEndTime|gpu_ts' bench/autoresearch/ar.ts engine/crates/gpu/tests/*.rs engine/crates/gpu/src/verify/*.rs || exit 1
# AC-3: intra-pair clock drift guard, prompts_sent upload, contract check
grep -q '0\.03' bench/autoresearch/ar.ts || exit 1
grep -q 'prompts_sent' bench/autoresearch/ar.ts && grep -q 'prompts_sent' "$W" || exit 1
! grep -q 'float4`/`uint4' bench/autoresearch/program-llm.md || exit 1
command -v hkit >/dev/null && hkit autoresearch check bench/autoresearch/program-llm.md || exit 1
# Hygiene
! grep -rnEq '/Users/|/home/[a-z]' "$W" bench/autoresearch/ || exit 1
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud / mac | every command exits 0 |
| Split parity | `make gate TEST=v14_verify` (under GPU lock) | mac | exit 0, 0-bit diff after `verify.metal` split (AC-1) |
| Build warnings | `cargo check --release --workspace --tests` | mac | 0 warnings (AC-6) |
| Secret scan | `Secret Scan (gitleaks)` | cloud | pass |
| Hotspot campaign | `autoresearch (Mac GPU)` (`mode=local_proposer`) | mac | >= 10 rows on `src/verify/*` or `src/spec/*`, Seatbelt, `NO_LEAKS` (AC-4, BC-1) |
| Confirmation run (if `KEEP`) | fresh `main` vs branch paired + `PACK_GATES` (+ `quality_gate.py` if lossy) | mac | pass, draft PR opened (AC-5) |

## Dependencies and order

- `LH-I003-S03`: `done` (2026-12-26; run `52028116513`, 12/12 rows, 0 `KEEP`).
- Post-`S03` harness refactor: `54e9273` (`bun 1.5.0` + `mise` + `bench/autoresearch/ar.ts`).
- Requires owner approval before execution (`owner_only: true`).
