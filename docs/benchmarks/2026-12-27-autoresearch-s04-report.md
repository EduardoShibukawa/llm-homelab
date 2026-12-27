# Autoresearch Hotspot Targeting & 2-Stage Funnel (`LH-I003-S04`)

Status: **`LH-I003-S04` closed `done` (2026-12-27).** Campaign run
[`52042259906`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52042259906)
completed 12/12 rows on `engine/crates/gpu/src/verify/wide_qmv.metal` in **25m33s**
(vs **1h40m54s** in `LH-I003-S03`), under Seatbelt isolation (`isolation: seatbelt`),
`NO_LEAKS`, and clean `machine_state`. One candidate (`model:7`) reached `KEEP` in Stage 1+2
(`+1.64%`, 3/3 pairs, all 8 `PACK_GATES` green) and confirmed **5/5 (`+1.269%`)** on the
in-process `v14_gpu_ts_probe` micro-bench, but did **not** clear end-to-end `serve` 1K
non-regression (`won 1/3`, median `-1.450%`). Per D4 / AC-5, `model:7` was **not** promoted
and no `autoresearch/*` PR was opened.

---

## 1. `verify.metal` Byte-Exact Split (`AC-1`)

`engine/crates/gpu/src/verify/verify.metal` (72,156 B, 1,743 lines,
`SHA-256: 4f0b581e5f8cf2743dd698dfa3960a0d09582162de440670d795ca888ebc6f92`) was split along
exact line boundaries into 8 files `<= 15,360 B` concatenated via `concat!(include_str!(...))`
in `engine/crates/gpu/src/verify/kernels.rs`:

| File | Lines | Size (B) |
|---|---|---:|
| `verify.metal` | L1–L152 | 5,471 |
| `verify_hc.metal` | L153–L431 | 11,410 |
| `verify_gdn_pre.metal` | L432–L628 | 7,535 |
| `verify_gdn.metal` | L629–L885 | 11,403 |
| `verify_ple_router.metal` | L886–L1100 | 8,426 |
| `verify_moe.metal` | L1101–L1330 | 10,739 |
| `verify_moe_down.metal` | L1331–L1490 | 6,856 |
| `verify_moe_shared.metal` | L1491–L1743 | 10,316 |

- Re-concatenation `SHA-256` matched `4f0b581e...` byte-for-byte.
- Full `make gate TEST=v14_verify` passed in **67 s** with **0 bit diffs** on `P3_1pass`
  (`r=2,3,4`, all `j`), `MTP rollback`, `Determinism verify(3)`, and `decode_1k_2pass`.
- `.github/workflows/autoresearch.yml` now accepts safe single-file targets matching
  `^engine/crates/gpu/(kernels|src/verify|src/spec)/[a-z0-9_]+\.metal$`.

---

## 2. 2-Stage Funnel & Stage 1 A/A Noise Calibration (`AC-2`)

- Parity-only `v14_verify` (`LLMH_GATE_PARITY_ONLY=1`, skipping timing-only passes and
  standalone timing probes when no output env var is set) runs in **22 s**
  (`v14_verify_gate` itself: **12.56 s**, 0 bit diffs) — ~24× faster than full 8-gate
  `PACK_GATES` (~525 s).
- `v14_gpu_ts_probe` measures 24 back-to-back `verify(3)` windows at 1K context using Metal
  `GPUStartTime`/`GPUEndTime`, paired with `bench/tools/gpufreq.py`.

### 5-Pair A/A Calibration (`mean 3.45 s/sample`, AC power)

| Pair | Sample A (`tok/s`) | Sample B (`tok/s`) | `rel_diff` | `clock_drift` | Status vs `<= 3%` guard |
|---:|---:|---:|---:|---:|---|
| 0 | 164.451 | 164.727 | +0.168% | 0.04% | accepted |
| 1 | 163.518 | 163.344 | −0.106% | 0.26% | accepted |
| 2 | 163.535 | 164.210 | +0.413% | 1.51% | accepted |
| 3 | 163.693 | 157.397 | −3.846% | 5.50% | **rejected (drift > 3%)** |
| 4 | 164.714 | 164.065 | −0.394% | 0.33% | accepted |

Across all clock-matched pairs (`drift <= 3%`), `max |rel_diff| = 0.413%`, giving **>3.6×
headroom** below `min_gain = 0.015` (1.5%). Pair 3 demonstrates why the 3% intra-pair clock
drift guard is essential.

---

## 3. Bun `1.5.0` + `mise` Refactor (`d292048`)

- Synced `.github/workflows/ui.yml`, `bench-scripts.yml`, and `spec-judge.yml` from Bun
  `1.4.4` to `1.5.0`.
- Migrated `.github/scripts/machine_state.sh` to `.github/scripts/machine_state.ts` +
  `machine_state.test.ts` (6/6 tests pass on Bun `1.5.0`), keeping a thin executable `mise`
  shim (`mise run ci:machine-state`). Validated on the real self-hosted Mac GPU runner by
  `engine` ([`52041619794`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52041619794),
  20 s).
- Migrated `scripts/verify_slice.sh` to `scripts/verify_slice.ts` (`mise run verify:slice`).
- All 4 push CI workflows on `d292048` passed green:
  `secret-scan` ([`52041619835`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52041619835)),
  `ui` ([`52041619762`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52041619762)),
  `engine` ([`52041619794`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52041619794)),
  and `engine-linux` ([`52041619736`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52041619736)).

---

## 4. `wide_qmv.metal` Campaign Ledger (Run `52042259906`)

- **Duration:** `25m33s` (vs `1h40m54s` in `LH-I003-S03`; neutral/reverted compiled iterations
  took `116–134 s` vs `634–655 s` in `S03`, **~5.1× faster**).
- **Verdicts:** `NOPROPOSAL: 7`, `REVERT: 3`, `CRASH: 1`, `KEEP: 1`.
- **Isolation / hygiene:** `isolation: seatbelt`, `machine_state`: `free` -> `clean`, `NO_LEAKS`.
- **Proposer telemetry (`proposer.log`, `mtp_depth=2`):** startup `1.29–1.44 s`, prefill
  `5.28–6.56 s` (`5,319–5,739 tok`), decode `83.36–92.92 tok/s` (`89.0–89.9%` MTP accept,
  `1.996–2.062 tok/step`, `0` AR fallback).

| Iter | Candidate | Verdict | Reason / Gain | Pairs | Sec | Hypothesis |
|---:|---|---|---|---:|---:|---|
| 1 | `model:1` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 49.6 | — |
| 2 | `model:2` | `CRASH` | `intra_pair_clock_drift:16.39%>3.0% (1086.1vs908.1)` | 0 | 114.9 | Direct bitfield shifts in `v14_qmv_qdot_q8` |
| 3 | `model:3` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 78.9 | — |
| 4 | `model:4` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 73.3 | — |
| 5 | `model:5` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 61.8 | — |
| 6 | `model:6` | `REVERT` | `−1.08% < +1.5%` (`137.001 -> 134.669`) | 1 | 119.5 | Hoist `out_vec_size` bounds check above k-loop |
| 7 | `model:7` | **`KEEP`** | **`+1.64% >= +1.5%` (`150.259 -> 153.494`), Stage 2 8/8 pass** | 3 | 550.2 | Merge inner row bounds check into store-time check |
| 8 | `model:8` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 51.4 | — |
| 9 | `model:9` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 49.8 | — |
| 10 | `model:10` | `REVERT` | `+0.84% < +1.5%` (`121.858 -> 124.569`) | 2 | 133.9 | Prefetch q8 scale/bias BF16 loads before weight load |
| 11 | `model:11` | `REVERT` | `+2.67%`, lost 1 of 3 pairs (`138.795 -> 142.624`) | 2 | 116.4 | Hoist q4 scale/bias loads before VECS inner loop |
| 12 | `model:12` | `NOPROPOSAL` | `HYPOTHESIS over 200 characters` | 0 | 53.4 | — |

---

## 5. Fresh Confirmation of `model:7` (`AC-5`)

Patch `kept/0001-autoresearch-keep-model-7.patch` removed the per-iteration
`if (row_n < out_vec_size)` guard inside the k-loop of `v14_qmv_wide_q4_impl` and
`v14_qmv_wide_q8_impl`, keeping the post-loop store guard.

### Test A — In-Process `v14_gpu_ts_probe` (5 ABBA pairs, clock drift `<= 0.25%`)

| Pair | Base (`tok/s`) | Cand (`tok/s`) | Gain | Base MHz | Cand MHz | Drift |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 164.163 | 166.453 | +1.395% | 1376.1 | 1379.5 | 0.25% |
| 1 | 163.180 | 166.336 | +1.934% | 1378.5 | 1378.6 | 0.01% |
| 2 | 163.689 | 165.766 | +1.269% | 1377.1 | 1378.3 | 0.09% |
| 3 | 164.302 | 165.579 | +0.777% | 1378.7 | 1378.0 | 0.05% |
| 4 | 164.738 | 166.325 | +0.963% | 1378.4 | 1375.9 | 0.18% |

- **Result:** **`won = 5/5`, median `+1.269%`** (confirmed genuine kernel-level gain).
- **`v14_verify` parity-only on candidate:** PASS (`13.76 s`, **0 bit diffs**).

### Test B — End-to-End `serve` 1K Decode (3 ABBA pairs, clock drift `<= 0.01%`)

| Pair | Base (`tok/s`) | Cand (`tok/s`) | Gain | Base MHz | Cand MHz | Drift |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 104.31 | 102.26 | −1.969% | 1378.7 | 1378.9 | 0.01% |
| 1 | 105.23 | 103.71 | −1.450% | 1378.3 | 1378.3 | 0.00% |
| 2 | 99.54 | 103.82 | +4.302% | 1378.2 | 1378.0 | 0.01% |

- **Result:** `won = 1/3`, median **`−1.450%`**, `non_regression = false`.
- **Decision:** **Do not promote / do not open draft PR.** In addition to failing end-to-end
  non-regression within 64-tok SSE variance (`99.54–105.23 tok/s`), removing the inner bounds
  check relies implicitly on `out_vec_size % ROWS_PER_SG == 0`.

---

## 6. Post-Run Harness Fixes Applied on `main`

1. **`prompts_sent/` sequence persistence (`bench/autoresearch/ar.ts`):** Because the proxy
   restarts between iterations, `reqSeq` reset to `0` and overwrote `req-0001.json` (only 1
   forwarded payload survived in `52042259906`). Added `nextForwardedPromptSeq()` so each
   restart appends `req-0001.json`, `req-0002.json`, ... with unit test coverage.
2. **`HYPOTHESIS:` length guidance (`bench/autoresearch/program-llm.md`):** 7/12 rows in
   `52042259906` failed with `NOPROPOSAL: parse: HYPOTHESIS over 200 characters`. Tightened
   the prompt to `STRICTLY <= 140 characters (hard parser limit is 200 chars)`.

---

## 7. Next Ideas for `LH-I003`

- Re-run `wide_qmv.metal` or `verify_moe.metal` with the `<= 140 chars` prompt rule (eliminating
  the 7/12 `NOPROPOSAL` waste) and persistent `prompts_sent/`.
- Raise `Test B` confirmation sample length/reps (e.g., 256 tokens or >= 5 pairs) to separate
  ~1% kernel wins from 64-token HTTP SSE variance.
- Consider an optional `hkit` parser cap/retry instead of hard-failing slightly >200-char
  `HYPOTHESIS:` lines.
