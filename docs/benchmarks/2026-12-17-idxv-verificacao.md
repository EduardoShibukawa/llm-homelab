# IDXv — verification slice (2026-12-17)

Worker: Claude Opus 5.5 (Orca, task_aa0492168bc3). Base `08b9ffe` (HEAD `a124550`). Every measurement on AC power (`pmset -g batt` before each command), under `lockf -k /tmp/llmh-pack.lock`, release, `--test-threads=1`. Clock: `bench/tools/gpufreq.py` at 250 ms, mean of active MHz weighted by the active fraction (samples with activity > 30%). Raw data in `/tmp/idxv/`. Report: `docs/tasks/_worker_reports/IDXv.md`.

## 1. V9 `startup_s`

`v9_bench` protocol (new processes, `MetalEngine::open` timed in the child), with `LLMH_V9_REPETITIONS=7`, in a 1369 MHz window (`/tmp/idxv/items2/v9_startup_n7.log`):

| run | 0 | 1 | 2 | 3 | 4 | 5 | 6 | median |
|---|---|---|---|---|---|---|---|---|
| startup (s) | 0.049 | 0.088 | 0.089 | 0.085 | 0.091 | 0.084 | 0.086 | **0.086** |

**Result: 0.086 s > 0.081 s.** `bench_V9.json` was not rewritten. The gate batteries repeat the pattern with N=3: 0.048/0.110/0.086 and 0.049/0.085/0.085.

**`open` profile** (`tests/idxv_startup.rs`, new processes, `/tmp/idxv/startup.log`):

| Condition | `open` (s) |
|---|---|
| empty processes in sequence, no pause | 0.065, 0.056, then 0.043–0.045 |
| with a 5 s pause between processes | 0.050–0.088 |

With the stages separated, `MetalContext::new()` alone (`MTLCreateSystemDefaultDevice` + `newCommandQueue`) already takes **0.038–0.056 s**; `GpuPack::open` 0.004–0.008 s; `Pack::open` 0.0025 s.

**Probable cause:** the time is dominated by the creation of the Metal device (system/driver code), and the value depends on the GPU's state:
- the 1st child of `v9_bench` always comes out at ~0.049 s;
- the following ones, which open right after a process that did prefill+decode and released GBs of Metal buffers, come out at ~0.085 s;
- a GPU idle for a few seconds also makes it slower.

The best of 0.0514 s corresponds to the "fast" state. There is no sign of regression in the `open` code: the engine's stages add up to ~0.01 s outside the device.

## 2. `V15.spec.tokens_per_step_thinking` — bisection

The probe `idxv_tps_thinking_probe` (in `tests/v15_spec.rs`) reproduces only the metric's path, in the same sequence as `run_bench_child`: warmup, AR, fixed sweep k=1..3, thinking-low at k=2. The value is deterministic (greedy) and is printed with the hash of the 256 tokens.

| Code | tokens_per_step_thinking | token hash |
|---|---|---|
| `e919e59` (best's commit, V16a) | 2.1982758621 | `270b045517642d72` |
| `a2d07ad` (V17: prefill chunk 512 → 1024) | 2.1610169492 | `9ab7d051a839be4c` |
| HEAD | 2.1610169492 | `9ab7d051a839be4c` |
| HEAD with `LLMH_PREFILL_CHUNK=512` | **2.1982758621** | **`270b045517642d72`** |

- `a2d07ad` is the only `engine/` commit between the best and the first change: the bisection ends in one step.
- HEAD with chunk 512 reproduces the best bit for bit (same hash).
- **Conclusion:** the metric changed because of V17's chunk change, an accepted numerical change (V17 approved by the judge in `828d569`, with parity remeasured). Under decision 4, a re-baseline to 2.1610 is due. I did not edit `ratchet.json`.

## 3. Decode 1K, E1(b) (formerly "4 ULP")

`idxg_long_mtp` with `LLMH_IDXG_PROMPT=decode_1k` at HEAD (`/tmp/idxv/items2/idxg_1k.log`, 1295 MHz):
- first divergence at position 27 (AR 11, spec 318);
- AR margin 0.125 = **1 bf16 ULP** (2 ULP = 0.25);
- `e1b_near_tie=true`, `e1b_pass=true`.

IDXg's 4 ULP no longer show up at HEAD; strict E1(b) passes and there is no guard entry to create.

## 4. `idxb_sparse`

Measured `rel_l2 = 3,633e-3` (the same in all three passes). Threshold in the code tightened from `< 1e-2` to `<= 4e-3`; it passes.

## 5. `k_index`: timing asserts

The two cost asserts (`score_bf16_us <= 1,05 × score_f32_us` and `sparse2_opt_us < 0,25 × sparse1_us`) moved to `bench_indexer_and_sparse_at_8192_blocks_timing` (`#[ignore = "GPU timing; lockf, AC"]`, calls `bench_guard`). The thresholds did not change.

In the first pass, the non-ignored test measured `score_bf16 = 29,3 us` against `score_f32 = 27,4 us` (0.94×). That would have failed the old assert; the ignored test, right after, measured 1.16×.

The non-ignored test still holds one timing assert (`pg_us < p1_us`, prefill `sparse_gqa` against `sparse`) that the spec did not list. It stayed where it was.

## 6. V14 criterion (d) paired

`run_paired_ratio`: in the same process, right after the P3 perf sample:
- 8 pairs; each pair is a block of 4 decode(1) and a block of 4 verify(3)+commit(3);
- the order within the pair alternates (ABBA);
- there is one warm-up block of each before the pairs.

The ratio is the median of the per-pair ratios; (d) uses the median across the 3 processes, with a ceiling of 1.35. The old unpaired ratio stays as informational. The JSON records `V14.verify3_over_decode1_paired`, the pairs per process, `criterion_d_metric`, `criterion_d_paired_n` and `criterion_d_paired_block`.

| Window | MHz | Medians per process (paired) | (d) paired | Unpaired |
|---|---|---|---|---|
| items (`items2`) | 1088 | 1.269 / 1.294 / 1.400 | **1.2935** PASS | 1.4291 |
| gates, PIPE off | 1155 | 1.240 / 1.302 / 1.316 | **1.3020** PASS | 1.4416 |
| gates, PIPE on | 1014 | 1.387 / 1.327 / 1.376 | **1.3755** FAIL | — |
| A/B v14 PIPE=0/1 | see §8.3 | | | |

In throttled windows the paired ratio stays below the unpaired one (the unpaired one measures decode before and verify after, with the clock falling in between). Even so, it rises when the clock falls a lot: 1.24–1.30 at ~1150 MHz, 1.33–1.39 at ~1010 MHz. See §8.3.

## 7. Memory per chunk (V16a protocol)

`/usr/bin/footprint -p <pid>` (`phys_footprint_peak`) on the release server after each request. A new server per launch, sequence warmup 1K → 8K → 32K, 20 s pause, PIPE off (the default at the time). Two launches per chunk, in the order 1024, 2048, 4096, 4096, 2048, 1024. The peak is that of the whole process up to that point (32K includes 8K). Δswap was 0 in all of them, except for one system reading of +1.8 GB at `c4096_a` 32K, which did not repeat. Data: `/tmp/idxv/mem/`.

| chunk | peak after 1K | peak after 8K (GB) | peak after 32K (GB) | TTFT 8K / 32K (s, clock) |
|---|---|---|---|---|
| 1024 | 2.58 | 5.83 / 5.83 | **17.41 / 17.41** | 9.29 @1159, 8.24 @1275 / 34.56 @1229, 34.44 @1233 |
| 2048 | 2.58 | 4.87 / 4.87 | **7.13 / 7.13** | 9.10 @1113, 7.59 @1356 / 32.68 @1213, 31.31 @1262 |
| 4096 | 2.58 | 6.64 / 6.70 | **9.74 / 9.80** | 8.72 @1257, 7.98 @1311 / 34.30 @1187, 32.52 @1257 |

- IDXq's pattern is confirmed with `footprint`: chunk 1024 has the highest peak at 32K (17.4 GB), 2048 the lowest (7.1 GB).
- 1024 at 32K sits ~10 GB above 2048. This is not explained by a workspace proportional to the chunk and deserves investigation in IDXr; the suspicion is the scratch or indexer-cache allocation in the 1024-row range.
- With PIPE on and chunk 1024 (§8): 8K 4.59 GB, 32K 16.38 GB.

## 8. `LLMH_IDXP_PREFILL_PIPE` — server A/B

Release server on port 8122 with one process per arm; a 1K warmup request and a cool-down pause before each measured request.

Arms:
- A: PIPE=0;
- B: PIPE=1;
- A′ (A/A control): PIPE=0.

The order rotates per round (A B A′ / B A′ A / A′ A B…), N=5 per arm. TTFT comes from `run_decode.one_request`; the clock is that of each request's TTFT window. The per-request CSV to redo the math is at `/tmp/idxv/pipe_ttft_clock_per_request.csv`.

### 8.1 Window 1 (8K and 32K, 30 s pause; `/tmp/idxv/pipe/`)

| | A (s) | B (s) | A′ (s) | B/A wall | A′/A wall | B/A cycles | A′/A cycles |
|---|---|---|---|---|---|---|---|
| 8K (~1375 MHz) | 7.734 | 7.564 | 7.748 | **0.978** | **1.002** | 0.976 | 1.001 |
| 32K (1218–1363 MHz) | 32.93 | 31.44 | 32.13 | 0.955 | 0.976 ✗ | **0.958** | **1.003** |

Per-round ratios at 8K, B/A: 0.974, 0.991, 0.979, 0.971, 0.973.

### 8.2 Window 2 (32K only, 45 s pause; `/tmp/idxv/pipe32/`)

| | A (s) | B (s) | A′ (s) | B/A wall | A′/A wall | B/A cycles | A′/A cycles |
|---|---|---|---|---|---|---|---|
| 32K (960–1363 MHz) | 33.42 | 31.39 | 31.89 | 0.939 | 0.954 ✗ | **0.958** | **1.004** |

**Wall A/A at 32K:** failed in both windows (2.4% and 4.6%). The clock varied from 960 to 1363 MHz between requests in the same window (one A request at 960 MHz took 41.9 s).

**Normalization by cycles (TTFT × the request's active MHz):** closes A/A to 0.3–0.4% and gives the same B/A (0.958) in both windows. PIPE did not lose in any reading: B against the set A∪A′ gives 0.976 and 0.947.

**Decision** (coordinator, msg_5565f76785cc): 8K by wall time and 32K by cycles, consistent with the owner's decision 4 (clock-dependent wall time is informational). **Default switched to on**; `LLMH_IDXP_PREFILL_PIPE=0` turns it off.

The `idxp_prefill_pipe_ab` gate itself (in-process, bit-exact) measured wall ratios of 0.960, 0.931 and 0.989 at 32K.

### 8.3 Gates with both defaults

| | PIPE off (old default) | PIPE on (new default) |
|---|---|---|
| Directory | `/tmp/idxv/gates/` | `/tmp/idxv/gates_pipe1/` |
| Mean clock | 1063 MHz | 1038 MHz |
| Result | 27/27 PASS | 26/27 PASS |
| Failure | — | `v14_verify` (d) paired 1.3755 > 1.35 at 1014 MHz; (a)/(b)/MTP/det PASS |

Identical hashes in both (table in the report).

**`v14_verify` A/B PIPE=0/1 in the same window** (`/tmp/idxv/v14ab/`, order 0 1 0 1):

| Round | PIPE | MHz | (d) paired (medians per process) | Result |
|---|---|---|---|---|
| r1 | 0 | 1131 | **1.3612** (1.361 / 1.337 / 1.399) | FAIL |
| r2 | 1 | 1042 | 1.3150 (1.404 / 1.280 / 1.315) | PASS |
| r3 | 0 | 1084 | 1.3214 (1.321 / 1.300 / 1.342) | PASS |
| r4 | 1 | 1079 | 1.3076 (1.394 / 1.308 / 1.288) | PASS |

- PIPE does not affect (d): the prefill is not in the timed region, and PIPE=0 also failed once.
- The paired criterion (d) oscillates between 1.24 and 1.40 in 1000–1160 MHz windows. The 1.35 ceiling sits inside that noise band, with both defaults.
- This goes to the owner (see the report).
