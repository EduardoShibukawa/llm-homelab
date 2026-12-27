---
kind: intent
id: LH-I003
title: "Autoresearch on one kernel file at a time, on the Mac runner, keep or revert"
state: active          # open | aligning | active | done | dropped
priority: 4            # uses the Mac runner, so it always yields to M2b (LH-I001) and LH-I002
requested_at: 2026-12-22
source: "owner draft INTENT pasted in the chat on 2026-12-22 (cmsg_01UxSukBWj4nVfUtqr2oC2zEFYxD84Jm3H7vuGmf9wuuTw), with 'nao assuma como verdade e sim intents e se fazem sentido' (cmsg_01UxSukBWj4nVfUtqr2oC2zELJfWD4Q1M45ypgFX1iYTMa) and 'ambos intents sao para os 2 repos' (cmsg_01UxSukBWj4nVfUtqr2oC2zECqTLgPoosAxiN28Aesi5LL); checked against the repo and narrowed by Claude for the owner to confirm"
milestones:            # only group SPECs, for progress summaries
  - id: K1
    title: "Calibration: noise floor, iteration time, replay of known patches (no model)"
    specs: [LH-I003-S01, LH-I003-S02]
  - id: K2
    title: "Local model proposes edits to small kernel files"
    specs: [LH-I003-S03, LH-I003-S04]
updated: 2026-12-26
---

# LH-I003 — Autoresearch on kernels, keep or revert

> Read with [`docs/INTENT.md`](../../docs/INTENT.md) (direction, merge, `pause`, secrets) and
> [`intents/README.md`](../README.md) (format, approval, executor). The shared part (contract
> schema, supervisor, decision rule, what the owner's draft got wrong) is
> [AH-I011](https://github.com/EduardoShibukawa/agent-harness/blob/main/intents/2026-12-22-autoresearch-loop/INTENT.md)
> in agent-harness. **Draft.** Every SPEC below is a sketch; only the owner approves a SPEC.

## Goal

From the owner's draft (2026-12-22): let the Mac run bounded experiments on one kernel file at
a time, each with a fixed time budget, a hard parity gate and a measured gain, keeping only
the winners and logging everything else, so speed work continues cheaply without anyone
watching. Correct first, then fast.

## For whom

The owner: small decode gains found and measured without his time, arriving as a draft PR
with the ledger, under the same parity and ratchet rules as any kernel change.

## Context

- **Surfaces.** The engine loads its kernels from `engine/crates/gpu/kernels/*.metal` with
  `include_str!` and compiles the combined MSL at startup
  (`engine/crates/gpu/src/kernel_source.rs`), so an edit to one `.metal` file rebuilds `gpu`
  and relinks `serve`, nothing else. 17 files are between 4 and 15 KB (for example
  `fused_moe.metal`, `k_dense.metal`, `blk_top.metal`, `k_qmm.metal`); the attention and indexer
  files are 25–100 KB. Grid and threadgroup sizes are set in the Rust dispatch code, so a
  one-file edit can change a kernel's body but not its launch shape.
- **Gates.** `make gate TEST=<target>` runs one pack gate under the lock, with `--ignored`; the
  mandatory gate list per area is in `.claude/skills/llmh-kernel-parity`. Pack gates do not
  run on the runner today (`docs/INTENT.md`, Merge): the runner runs the lib tests only.
- **Benches.** `llmh bench (Mac GPU)` (`scripts/bench_ab.py`) compares two env presets on
  **one** binary, alternating A and B; it cannot compare two builds. Locally, `make ab
  REF_BASE=<ref> REF_NEW=<ref> CTX=<ctx>` does: it builds both refs into separate target dirs
  and runs `bench/decode_bench/run_decode.py` in ABBA order with paired nonces (greedy, 64
  tokens). Noise on decode:
  ±8% per request, clocks between 948 and 1276 MHz across servers; only paired A/B separated
  effects of 1.5–2% ([idxo](../../docs/benchmarks/2026-12-17-idxo-decode.md),
  [idxp](../../docs/benchmarks/2026-12-17-idxp-decode-ttft.md)).
- **Machine checks.** `.github/scripts/machine_state.sh pre` already waits for AC power, a free
  lock, no `serve`, memory pressure below critical and swap below 90%. No job checks thermal
  state, but readers without `sudo` exist: `bench/tools/gpufreq.py` samples GPU clock and power,
  and `bench/tools/ab_v14d.py` records `pmset -g therm`.
- **Overlap with M2b.** LH-I001 is changing the engine now; it has priority on the runner and
  on any file it touches.

## Done when

- [x] **Noise floor known:** A/A runs of the chosen decode scenario give, per metric, the
      spread of the paired ratio, and from it `min_gain` and `reps` for the contract; the
      thermal or clock reading that works without `sudo` is named, or "none". (S01 —
      closed `done` 2026-12-26 with owner AC-3 throughput-only waiver;
      [2026-12-26 report](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md))
- [x] **Iteration time known:** measured time of one iteration (release rebuild after a
      `.metal` edit, the mapped pack gates, the paired bench) sets `iteration_budget_s`. (S01 —
      closed `done` 2026-12-26 with owner AC-3 throughput-only waiver;
      [2026-12-26 report](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md))
- [x] **Runner job:** an `autoresearch (Mac GPU)` workflow builds the best and the candidate
      binaries, runs the target's mandatory pack gates with `--ignored` under the lock, runs
      the paired bench of the two binaries, applies AH-I011's decision rule, and stops at its
      job budget; it holds no token and prints the ledger and the kept patches. (S02 —
      [Run 1](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52013516400),
      [Run 2](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52016134844))
- [x] **Replay passes:** fed a fixed list (a known past gain re-applied on its parent, a
      neutral edit, an edit that breaks parity, an edit outside the target), the job returns
      `KEEP`, `REVERT`, `REVERT` and `SCOPE`, the same on two runs. (S02 —
      [Run 1](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52013516400),
      [Run 2](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52016134844))
- [x] **Local proposer (after the AH-I008 entry gate and AH-I011 Q2):** one bounded run on a
      kernel file of at most 15 KB produced at least 10 ledger rows; every kept edit passed a
      fresh confirmation run (paired against `main`, all mandatory gates) before the draft PR
      was marked as a candidate. (S03 — [Run 52028116513](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52028116513),
      12/12 rows, 0 `KEEP`, [report](../../docs/benchmarks/2026-12-26-autoresearch-s03-report.md);
      `AH-I008` waived by owner for bounded Seatbelt run)

## Gates

| Gate | Command or job | Where | Limit |
|---|---|---|---|
| Parity | the target's mandatory pack gates, `--ignored`, release, `--test-threads=1`, under the lock | mac | exit 0, tiers unchanged |
| Warnings | `cargo check --release --workspace --tests` | mac | 0 warnings |
| Quality (lossy edits only) | `scripts/quality_gate.py compare --max-kl 0.005 --min-top1 0.99` | mac | as in `CONTRIBUTING.md` §2.3 |
| Gain | paired bench, best vs candidate, `reps` from S01 | mac | `min_gain` from S01 |
| Lib tests | `engine (Mac GPU)` on the draft PR | mac | pass |

## Constraints

- `AGENTS.md` GPU rules: one GPU process, under `/tmp/llmh-pack.lock`, release, AC power, no
  second LLM server, no `cargo clean`.
- Never edited by the loop: `engine/crates/gpu/src/harness.rs` (parity tiers), the `model`
  crate, tests, `bench/`, `scripts/`, `.github/`, `docs/benchmarks/ratchet.json`,
  `docs/tasks/TASK-003-artifacts/compare_V12.json` and the contract.
- A gain is recorded in `docs/tasks/TASK-003-artifacts/ratchet_pending/<slug>.json` after the
  confirmation run; only the owner moves it into the ratchet.
- One job at a time on the runner; the job yields to every other Mac workflow and never
  starts while an LH-I001 job is queued. A file touched by an open LH-I001 PR is not a target.
- Ledgers, bench JSON and logs are artifacts, not committed (`CONTRIBUTING.md` §2.6).
- Public repo: no machine names, addresses, ports of real machines or home paths in contracts,
  ledgers, artifacts or logs (the runner's `Machine name` line is the owner's exception).

## Non-goals

- Changing a kernel's launch shape, buffer layout or anything that needs a second file.
- Editing the oracle or loosening any tier (`AGENTS.md` rule 4).
- Prefill, batching policy or env presets: M2b (LH-I001-S04) owns the production preset.
- An overnight standing session on the Mac.

## Assumptions

- The pack and model files the gates need stay on the runner machine where the bench job
  already finds them.
- Two release builds of `serve` fit the runner's disk next to the existing target dir.

## Decisions taken by default

The owner asked on 2026-12-22 to go with Claude's recommendations except for real blockers and
architecture decisions. These are those recommendations; the owner can change any of them here.

| # | Topic | Decision |
|---|---|---|
| D1 | First metric | `decode_tok_s` of `bench/decode_bench` at 1K context through `make ab` (paired nonces, greedy, fixed length), because decode is the firm V1 target (`docs/INTENT.md`, How we measure) and `session8k` decode moved 49 / 49 / 40 tok/s across three runner runs of the same `main` ([M2b S01 baseline](../../docs/benchmarks/2026-12-22-m2b-s01-baseline.md)); S01 confirms it with an A/A |
| D2 | First targets | decode-path files of at most 15 KB not touched by an open LH-I001 PR; S01 lists them with their mandatory gates |
| D3 | Branch and PR | `autoresearch/<slug>-<date>`, committed by a cloud session from the job's patch series, opened as a draft with the ledger as an artifact |
| D4 | Confirmation | a fresh run of the S02 job, `main` vs the branch head, before anything goes to `ratchet_pending` |
| D5 | Gates per target | the full `make gates-pack` list for every target until S01 shows which gates exercise which kernel file; a narrower map needs its evidence in the S01 report |
| D6 | `min_gain` and `reps` | from [autoresearch-calibration](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md) (4 runs / 36 pairs): steady-clock 2-run `min_gain = 0.0361`, primary 2-run `min_gain = 0.0503` (recommended with clock guard), conservative 4-run envelope `min_gain = 0.0996`; `reps = 3` (smallest 0-FP count is `2`; `+1` for median stability) |
| D7 | `iteration_budget_s` | from [autoresearch-calibration](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md): `rebuild_s = 22 s` (`fused_moe.metal`), `gates_s = 510.7–548.5 s` (mean R1+R2c `525.0 s`), `seconds_per_sample = 5.64 s` -> `iteration_budget_s = 726.0 s` (12.10 m; conservative max `757.7 s`), fitting **4–5 iterations per 60 m job** |
| D8 | Clock/thermal telemetry & target list | `bench/tools/gpufreq.py` (no `sudo`) is the primary clock reader; `pmset -g therm` reported no warnings even while GPU clock dropped `1175 -> 894 MHz` and cannot detect laptop clock settling alone. Target list (17 files, 4–15 KB, all `PACK_GATES`, zero open LH-I001 PRs): [autoresearch-calibration](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md) |

## Open questions

| # | Question | Blocking | Recommendation | Answer |
|---|---|---|---|---|
| Q1 | Merge of `autoresearch/*` PRs. Today a non-draft Claude PR merges by itself after review, and kernel PRs merge without the pack gates in CI (`docs/INTENT.md`, Merge). Should these PRs merge only by the owner, after the confirmation run? | yes, for S03 | Yes: a line in `docs/INTENT.md`, Merge, saying `autoresearch/*` PRs are merged by the owner only | Yes (owner, 2026-12-22, chat:cmsg_01UxSukBWj4nVfUtqr2oC2zETBxKxRyn8hxXKNTScMdx2c, "4. Sim"); the line is drafted in `docs/INTENT.md` in this PR for the owner to read |

AH-I011 Q2 (proposer and bench on the same GPU) and Q3 (job scheduling) were answered yes in
the same message.

## SPECs

| SPEC | Title | State | Depends on |
|---|---|---|---|
| [LH-I003-S01](S01-calibrate.spec.md) | A/A noise floor, clock and thermal reading per rep, iteration time, target list with mandatory gates | done (2026-12-26; owner AC-3 throughput-only waiver; 4 runs in [autoresearch-calibration](../../docs/benchmarks/2026-12-26-autoresearch-calibration.md)) | — |
| [LH-I003-S02](S02-autoresearch-loop.spec.md) | `autoresearch (Mac GPU)` workflow: two-binary paired bench, parity-only gates, decision rule, 4-candidate replay check | done (2026-12-26; Run 1 [52013516400](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52013516400) & Run 2 [52016134844](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52016134844) identical `KEEP`/`REVERT`/`REVERT`/`SCOPE`) | S01, AH-I011-S01 |
| [LH-I003-S03](S03-local-proposer.spec.md) | First run with the local model as proposer, confirmation run, draft PR | done (2026-12-26; run [52028116513](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52028116513), 12/12 rows, 0 `KEEP`, [report](../../docs/benchmarks/2026-12-26-autoresearch-s03-report.md)) | S02, AH-I011-S02, AH-I011-S04, AH-I008 (waived), Q1 |
| [LH-I003-S04](S04-hotspots-and-funnel.spec.md) | Spec-decode hotspots (`src/verify/`, `src/spec/`), 2-stage GPU-timestamp funnel, intra-pair clock guard, proposer contract hygiene | done (2026-12-27; run [52042259906](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52042259906), 12/12 rows in 25m33s, 1 `KEEP` confirmed `+1.27%` micro-bench / not promoted e2e, [report](../../docs/benchmarks/2026-12-27-autoresearch-s04-report.md)) | S03 |
