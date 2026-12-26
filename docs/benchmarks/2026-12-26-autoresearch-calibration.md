# Autoresearch Kernel Loop Calibration (`LH-I003-S01`)

Date: 2026-12-26  
Commit: `6769254` (`67692540d776aca562a15cdade9beb2337ddfe27`)  
Workflow: `.github/workflows/autoresearch-calibrate.yml` (`ctx=1k`, `ab_runs=9`, `ref=main`)  
Status: **Partial AC-3 — Run 1 passed 8/8 `PACK_GATES`; Run 2a and Run 2b passed 100% of parity checks and produced full 9-pair A/A, clock, thermal, and gate timings, but tripped absolute tok/s floors under sustained GPU clock settling.** `LH-I003-S01` remains `running` pending one cool-machine run at a different time of day (or owner waiver of AC-3's throughput-only failure).

## Runs

| Label | Run | `rebuild_probe` | Result | `PACK_GATES` | `build_s` | `rebuild_s` | `gates_s` | A/A step | GPU clock range |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| Run 1 | [51997495006](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51997495006) | `engine/crates/gpu/kernels/fused_moe.metal` | `success` | **8/8 passed** | 35 s | 22 s | 510.7 s | 107 s | 894–1175 MHz (mean 1021 MHz) |
| Run 2a (hot, 12 s after Run 1) | [51998921017](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51998921017) | none | `failure` (throughput only) | 6/8 passed (`v11b_fused`, `v15_spec` parity clean) | 47 s | n/a | 577.5 s | 73 s | 1062–1208 MHz (mean 1166 MHz) |
| Run 2b (after 90 s cooldown) | [52000627180](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52000627180) | none | `failure` (throughput only) | 7/8 passed (`v15_spec` parity clean) | 35 s | n/a | 548.5 s | 76 s | 961–1018 MHz (mean 1059 MHz) |

AC-2 check: in Run 1, `git status --porcelain` ran immediately after `git checkout -- engine/crates/gpu/kernels/fused_moe.metal` and returned empty output (exit 0).

All calibration numbers come from GitHub Actions runs on the self-hosted Mac GPU runner pinned to `6769254` (BC-1).

## Per-pair A/A gain distribution (9 pairs per run)

Each run executes `make ab REF_BASE=HEAD REF_NEW=HEAD CTX=1k` with `AB_RUNS=9` (ABBA order, 18 samples, 9 pairs per run).

### Run 1 (`51997495006`)

| Pair | Slot A (`decode_tok_s`, `gpu_mhz`) | Slot B (`decode_tok_s`, `gpu_mhz`) | Pair gain |
|---:|---|---|---:|
| 1 | base: 75.75 (1175 MHz) | new: 79.14 (1131 MHz) | +4.47% |
| 2 | new: 75.65 (1111 MHz) | base: 74.96 (1055 MHz) | +0.92% |
| 3 | base: 74.68 (1084 MHz) | new: 75.74 (996 MHz) | +1.42% |
| 4 | new: 71.91 (1014 MHz) | base: 71.17 (994 MHz) | +1.03% |
| 5 | base: 69.29 (1015 MHz) | new: 68.90 (900 MHz) | -0.56% |
| 6 | new: 67.38 (946 MHz) | base: 64.15 (1012 MHz) | +5.03% |
| 7 | base: 66.07 (907 MHz) | new: 63.77 (994 MHz) | -3.49% |
| 8 | new: 60.63 (957 MHz) | base: 62.82 (906 MHz) | -3.49% |
| 9 | base: 62.28 (944 MHz) | new: 60.59 (894 MHz) | -2.70% |

Run 1 summary: `decode_tok_s` 60.59–79.14 (median 69.10), per-pair gain min `-3.49%`, median `+0.92%`, max `+5.03%`, `max(|pair_gain|) = 0.0503`.

### Run 2b (`52000627180`, 90 s cooldown)

| Pair | Slot A (`decode_tok_s`, `gpu_mhz`) | Slot B (`decode_tok_s`, `gpu_mhz`) | Pair gain |
|---:|---|---|---:|
| 1 | base: 71.51 (1001 MHz) | new: 71.75 (1014 MHz) | +0.34% |
| 2 | new: 72.40 (1018 MHz) | base: 74.37 (1017 MHz) | -2.64% |
| 3 | base: 74.22 (1014 MHz) | new: 71.94 (1012 MHz) | -3.06% |
| 4 | new: 69.84 (1017 MHz) | base: 72.45 (1010 MHz) | -3.61% |
| 5 | base: 72.19 (961 MHz) | new: 72.15 (1008 MHz) | -0.06% |
| 6 | new: 70.14 (1009 MHz) | base: 71.73 (1006 MHz) | -2.22% |
| 7 | base: 71.03 (999 MHz) | new: 72.21 (988 MHz) | +1.65% |
| 8 | new: 73.76 (1002 MHz) | base: 74.36 (994 MHz) | -0.81% |
| 9 | base: 71.70 (1007 MHz) | new: 70.94 (997 MHz) | -1.07% |

Run 2b summary: `decode_tok_s` 69.84–74.37 (median 72.05), per-pair gain min `-3.61%`, median `-1.07%`, max `+1.65%`, `max(|pair_gain|) = 0.0361`.

### Run 2a (`51998921017`, hot back-to-back)

| Pair | Slot A (`decode_tok_s`, `gpu_mhz`) | Slot B (`decode_tok_s`, `gpu_mhz`) | Pair gain |
|---:|---|---|---:|
| 1 | base: 83.26 (1208 MHz) | new: 88.44 (1147 MHz) | +6.22% |
| 2 | new: 78.43 (1207 MHz) | base: 84.39 (1092 MHz) | -7.06% |
| 3 | base: 84.32 (1194 MHz) | new: 80.60 (1062 MHz) | -4.40% |
| 4 | new: 83.68 (1136 MHz) | base: 77.90 (1193 MHz) | +7.41% |
| 5 | base: 77.58 (1186 MHz) | new: 85.31 (1135 MHz) | +9.96% |
| 6 | new: 78.15 (1175 MHz) | base: 78.56 (1175 MHz) | -0.52% |
| 7 | base: 74.77 (1152 MHz) | new: 78.21 (1161 MHz) | +4.59% |
| 8 | new: 77.09 (1148 MHz) | base: 74.80 (1089 MHz) | +3.06% |
| 9 | base: 77.20 (1131 MHz) | new: 78.03 (1114 MHz) | +1.07% |

Run 2a summary: `decode_tok_s` 74.77–88.44 (median 78.32), per-pair gain min `-7.06%`, median `+3.06%`, max `+9.96%`, `max(|pair_gain|) = 0.0996`.

### Combined noise floor (`min_gain` and `reps`)

Per `S01-calibrate.spec.md` Scope 3:
- `min_gain = max(0.02, max(|pair_gain|))`
- `reps` = smallest integer whose contiguous-window rule `(median(window) >= min_gain && every pair > 0)` admits zero A/A windows.

| Subset | Pairs | Min | Median | p95 `\|gain\|` | Max | `min_gain` | False positives (`reps=1`) | Smallest `reps` (0 FP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary (Run 1 + Run 2b) | 18 | -3.61% | -0.69% | 5.03% | +5.03% | **0.0503 (5.03%)** | 1 (`Run 1 pair 6: +5.03%`) | **2** |
| Conservative 3-run envelope (incl. hot Run 2a) | 27 | -7.06% | -0.06% | 7.41% | +9.96% | **0.0996 (9.96%)** | 1 (`Run 2a pair 5: +9.96%`) | **2** |

Recommendation for `LH-I003-S02`: use `min_gain = 0.0996` (or `0.0503` only after enforcing a GPU clock floor + cooldown between iterations) and `reps = 3` (adding 1 pair beyond the bare `reps = 2` minimum for median stability at only ~10 s extra per iteration).

## GPU clock and thermal readings

- Clock reader (no `sudo` required): `bench/tools/gpufreq.py` succeeded in every run, sampling active GPU frequency per slot and for the full A/A step.
  - Run 1 (`51997495006`): `894.3–1174.6 MHz` (median `995.2 MHz`, step active mean `1021 MHz`). Monotonic decay over the 18 samples coincided with `decode_tok_s` dropping from `79.14` to `60.59 tok/s`.
  - Run 2a (`51998921017`): `1062.4–1208.3 MHz` (median `1150.3 MHz`, step active mean `1166 MHz`). Rapid oscillation between 1062 and 1208 MHz drove pair gains up to `+9.96%`.
  - Run 2b (`52000627180`): `961.2–1018.1 MHz` (median `1007.9 MHz`, step active mean `1059 MHz`). Settled clock cut `max(|pair_gain|)` down to `3.61%`.
- Thermal reader (`pmset -g therm`): recorded **"No thermal warning level has been recorded / No performance warning level has been recorded / No CPU power status has been recorded"** both `before` and `after` the A/A step in all three runs — even while GPU frequency dropped by 24% (`1175 -> 894 MHz`) and `v15_spec` dropped from `104.36` (local idle) to `75.35 tok/s` (`AR=47.44 tok/s`, ratio `1.59x`). Thus `pmset -g therm` alone is **insufficient** to detect laptop GPU clock settling; `bench/tools/gpufreq.py` must be the primary clock telemetry gate in `LH-I003-S02`.

## Gate timings, rebuild time, and `iteration_budget_s`

All 8 gates in `PACK_GATES` (`docs/tasks/_runner/arq0c.py`):

| Gate | Run 1 (`51997495006`) | Run 2a (`51998921017`) | Run 2b (`52000627180`) | Failure detail (where failed) |
|---|---:|---:|---:|---|
| `idxb_sparse` | 18.1 s (passed) | 17.3 s (passed) | 16.3 s (passed) | — |
| `idxc_plan` | 32.5 s (passed) | 44.5 s (passed) | 31.9 s (passed) | — |
| `v9_e2e` | 27.8 s (passed) | 32.9 s (passed) | 26.8 s (passed) | — |
| `v11b_fused` | 31.4 s (passed) | 34.9 s (failed) | 29.7 s (passed) | Run 2a: parity 100% pass; throughput `52.62 tok/s` (<60), `B_eff=161.54 GB/s` (<185) |
| `v13b_mtp` | 24.3 s (passed) | 25.3 s (passed) | 21.0 s (passed) | — |
| `v14_verify` | 56.9 s (passed) | 67.8 s (passed) | 55.4 s (passed) | — |
| `v15_spec` | 260.7 s (passed) | 292.0 s (failed) | 297.0 s (failed) | Run 2a: (a)–(d) pass, (e) `90.33 tok/s` (<96, `AR=58.96`, `1.53x`); Run 2b: (a)–(d) pass, (e) `75.35 tok/s` (<96, `AR=47.44`, `1.59x`) |
| `idxg_long_mtp` | 59.0 s (passed) | 62.8 s (passed) | 70.4 s (passed) | — |
| **Total `gates_s`** | **510.7 s** | 577.5 s | **548.5 s** | — |

Build and sample times:
- Release build of `serve`: `build_s = 35 s` (Run 1, Run 2b), `47 s` (Run 2a).
- Single-`.metal` rebuild probe (`engine/crates/gpu/kernels/fused_moe.metal`, Run 1): **`rebuild_s = 22 s`** (recompiles `gpu` and relinks `serve`, checkout clean afterward).
- `seconds_per_sample` (actual A/A step wall time including server startup/teardown):
  - Run 1: `107 s / 18 = 5.94 s/sample` (pure request duration mean `2.11 s`; `ab_summary` span `75.9 s` = `4.22 s/sample`).
  - Run 2b: `76 s / 18 = 4.22 s/sample` (pure request duration mean `2.09 s`; `ab_summary` span `72.7 s` = `4.04 s/sample`).
  - Mean (Run 1 + Run 2b): **`5.08 s/sample`**.

Formula from `S01-calibrate.spec.md` Scope 3:
`iteration_budget_s = 1.25 × (rebuild_s + gates_s + 2 × reps × seconds_per_sample)`

| Basis | `rebuild_s` | `gates_s` | `seconds_per_sample` | `reps` | `iteration_budget_s` | `floor(3600 / iteration_budget_s)` |
|---|---:|---:|---:|---:|---:|---:|
| Run 1 (8/8 green) | 22 s | 510.7 s | 5.94 s | 2 | 695.6 s (11.59 m) | **5 iterations / 60 m** |
| Run 1 (8/8 green) | 22 s | 510.7 s | 5.94 s | 3 | 710.5 s (11.84 m) | **5 iterations / 60 m** |
| Mean (Run 1 + Run 2b) | 22 s | 529.6 s | 5.08 s | 2 | 714.9 s (11.92 m) | **5 iterations / 60 m** |
| **Mean (Run 1 + Run 2b)** | **22 s** | **529.6 s** | **5.08 s** | **3** | **727.6 s (12.13 m)** | **4 iterations / 60 m** |
| Conservative max | 22 s | 548.5 s | 5.94 s | 3 | 757.7 s (12.63 m) | **4 iterations / 60 m** |

All configurations fit **4–5 iterations per 60-minute job** (above the 3-iteration floor in Scope 5). `v15_spec` alone dominates `gates_s` (~51–54% of total gate time).

## Operational notes

1. **Pre-fix calibration run and gate fixes (`aa2f954 -> 6769254`).** Pre-fix run [51987005624](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51987005624) on `aa2f954` failed 3/8 `PACK_GATES` (`v11b_fused`, `v14_verify`, `v15_spec`). Commit `6769254` fixed all three:
   - `v11b_fused` (and sibling `v11a_bench`, `v1_qmv`, `v8a_qmv_wide`): filter U32 4-bit 2048-in tensors before `Qmat::open` so dense BF16 `hyper_connection_mixer` weights are never routed to the dense fallback.
   - `v14_verify`: restored the sequential `v14_qmv_qdot_q8` dot loop, split batch-only kernels (`M=5..16`, AMX SGM `M=8`, Opt 9C shared, `lowreg8` MoE) into `verify_batch.metal` and `wide_qmv_batch.metal`, aligned strict FP contraction pragmas (`fp contract(off)`, `reassociate(off)`) across `k_qmv.metal`, `wide_qmv.metal`, `fused_moe_shared.metal`, and `verify.metal`, and added explicit `fma()` on exact BF16 × u4/u8 products (0 bit diffs on `P3_1pass` and `decode_1k_2pass`; local idle `v15_spec` reached `104.36 tok/s`, up from `95.98 tok/s`).
   - `v15_spec`: validated the embedded canonical 65,536-ID FRSpec list (comparing an external copy only when present) and versioned `bench/agent/tasks/t{1_pager,2_slugify,3_dates,4_wc_top}/issue.txt`.
2. **Design implications for `LH-I003-S02`.**
   - Enforce a cooldown / GPU clock floor using `bench/tools/gpufreq.py` before and between iterations rather than relying on `pmset -g therm`.
   - Separate hard **parity** gates from **absolute tok/s floors** (`v11b_fused >= 60`, `v15_spec >= 96`) during sustained autoresearch iterations: Run 2b kept a `1.59x` `v15_spec` spec/AR ratio (identical to `1.60x` when idle) while running ~28% slower in absolute tok/s. Paired A/B handles speed under matched clocks.
   - Because `v15_spec` consumes >50% of `gates_s`, narrowing `PACK_GATES` per kernel file (only with evidence, in a later SPEC) would roughly double iterations per 60-minute job.

## Target list (4–15 KB `.metal` files in `engine/crates/gpu/kernels/`)

Per `LH-I003` D5, every target runs the full `PACK_GATES` list (`idxb_sparse`, `idxc_plan`, `v9_e2e`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `idxg_long_mtp`). Open LH-I001 PR check on 2026-12-26: **none** (only PR #26 for LH-I002 Colab T4 is open, touching zero `.metal` files).

| Kernel file | Bytes | Role | `PACK_GATES` | Open LH-I001 PR |
|---|---:|---|---|---|
| `engine/crates/gpu/kernels/blk_moe.metal` | 4,653 | Decode MoE block (`M=1`) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/v0_infra.metal` | 5,766 | Infra / smoke kernels (non-hot decode) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/blk_hc.metal` | 6,080 | Hyper-Connection read/write & top mixer | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/k_ple.metal` | 6,291 | PLE stream gate and dilated depthwise conv | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/fused_moe_shared.metal` | 7,926 | Fused MoE shared expert (`gate`/`up` + SwiGLU + switch + sigmoid) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/k_gdn_pre.metal` | 8,148 | GDN causal conv1d, split + L2 norm, scalar gates | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/paged_kv.metal` | 8,922 | Paged KV cache BF16 (batch path) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/paged_kv_i8.metal` | 9,586 | Paged KV cache int8 group-32 (batch path) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/fused_hc.metal` | 10,246 | Fused Hyper-Connection read (`down` + `up`) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/k_gdn_rec.metal` | 10,751 | GDN delta-rule recurrence, checkpoints, output gate | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/fused_moe.metal` | 11,353 | Fused MoE router select + gate/up (rebuild probe target) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/k_dense.metal` | 12,190 | Dense BF16 GEMV/GEMM (HC, PLE, MTP `fc`) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/blk_top.metal` | 12,377 | Deterministic top-head argmax | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/k_elem.metal` | 12,999 | Elementwise, RMSNorm, embed | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/k_qmm.metal` | 13,825 | Quantized `qmm` / `qmm_splitk` / `gather_qmm_rhs` | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/fused_e3_qmv_wide.metal` | 14,141 | Native BF16-activation `qmv_wide` / `qmv_fast` (E3) | full `PACK_GATES` | none |
| `engine/crates/gpu/kernels/fused_gdn.metal` | 14,649 | Fused GDN pre (`conv`+`silu`+`l2norm`+`gates`) & gated norm+`out_proj` | full `PACK_GATES` | none |
