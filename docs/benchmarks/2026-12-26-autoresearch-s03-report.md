# Autoresearch Local Qwen4 Proposer Run (`LH-I003-S03`)

Date: 2026-12-26  
Commit: `576ba2d` (`576ba2da1df1aff362a8fcbb3f3df3fc154c33a2`)  
Workflow: [`.github/workflows/autoresearch.yml`](../../.github/workflows/autoresearch.yml) (`mode=local_proposer`, `target_file=engine/crates/gpu/kernels/k_elem.metal`, `max_iterations=12`)  
Primary Run: [`52028116513`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52028116513) (`success`, 1 h 41 m 26 s, `isolation: seatbelt`, `NO_LEAKS`, `machine_state: clean`)  
Status: **`LH-I003-S03` closed `done` (12/12 ledger rows, 0 `KEEP`, zero engine PR needed).**

## 1. Run Summary

- **Verdict counts:** `REVERT: 10` (9 full 8-gate + 3-pair ABBA evaluations, 1 fast `idxb_sparse` failure in 71.5 s), `NOPROPOSAL: 2` (`parse: HYPOTHESIS over 200 characters`), `KEEP: 0`, `SCOPE: 0`, `TIMEOUT: 0`, `CRASH: 0`.
- **Parity:** 9/9 compiled proposals that cleared `idxb_sparse` passed **all 8 `PACK_GATES`** under `LLMH_GATE_PARITY_ONLY=1` with strict parity tiers unchanged.
- **Best 3/3-pair candidate:** `model:9` (`k_rms_norm_row` single-pass threadgroup cache), `+3.27%` (`101.54 -> 104.86 tok/s`, won 3/3 pairs), reverted because it stayed below `min_gain = 0.0503`.
- **Earlier diagnostic runs (superseded):**
  - [`52021594256`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52021594256): revealed `engine_thread.rs:797` enforces `LLMH_BATCH_CAP` (default `2048`) even with `LLMH_BATCH_DECODE=0`, returning HTTP 400 on the 4,705-token prompt (`fixed in 14fe44c`).
  - [`52022728017`](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52022728017): cancelled after 3 iterations because greedy `temperature: 0` (sent by `hkit`) caused Qwen4 to repeat the exact same reverted hypothesis on `k_embed_rows` (`fixed in 576ba2d` with `temperature: 0.7`, `top_p: 0.9`, and `DO NOT REPEAT` kernel rotation).

## 2. Full Ledger (`results.tsv`, Run `52028116513`)

| Iter | Candidate | Verdict | Reason | Best (tok/s) | Cand (tok/s) | Gain | Pairs | Time (s) | Hypothesis |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `model:1` | `REVERT` | `median gain 0.0178 < min_gain 0.0503` | 102.19 | 103.32 | +1.78% | 2/3 | 634.2 | Vectorize `k_embed_rows` with `float4` stores and precomputed per-group scale/bias |
| 2 | `model:2` | `REVERT` | `median gain 0.0156 < min_gain 0.0503` | 104.82 | 106.06 | +1.56% | 2/3 | 638.0 | Vectorize `k_tile_embed` with `float4` loads/stores and precomputed source/target bases |
| 3 | `model:3` | `NOPROPOSAL` | `parse: HYPOTHESIS over 200 characters` | — | — | — | 0 | 56.3 | *(over 200-char parser cap)* |
| 4 | `model:4` | `REVERT` | `gate failed: idxb_sparse` | — | — | — | 0 | 71.5 | Vectorize `k_add_rp` with `float4` loads/stores (4 elem/thread) |
| 5 | `model:5` | `REVERT` | `median gain -0.0046 < min_gain 0.0503` | 104.66 | 104.43 | -0.46% | 1/3 | 644.8 | Single `x[tid]` read in `k_silu_compiled` |
| 6 | `model:6` | `REVERT` | `median gain -0.0120 < min_gain 0.0503` | 105.34 | 104.07 | -1.20% | 1/3 | 654.9 | Vectorize `k_mean_streams` with `float4` loads/stores |
| 7 | `model:7` | `REVERT` | `median gain 0.0102 < min_gain 0.0503` | 103.28 | 105.47 | +1.02% | 2/3 | 641.2 | Fuse `k_mul_rp` to 4 elem/thread via `float4` |
| 8 | `model:8` | `REVERT` | `median gain 0.0215 < min_gain 0.0503` | 104.27 | 105.68 | +2.15% | 2/3 | 638.0 | Vectorize `k_round_bf16` to 4 elem/thread via `float4` |
| 9 | `model:9` | `REVERT` | `median gain 0.0327 < min_gain 0.0503` | 101.54 | 104.86 | +3.27% | 3/3 | 637.9 | Fuse two read passes in `k_rms_norm_row` via threadgroup cache |
| 10 | `model:10` | `NOPROPOSAL` | `parse: HYPOTHESIS over 200 characters` | — | — | — | 0 | 54.8 | *(over 200-char parser cap)* |
| 11 | `model:11` | `REVERT` | `median gain 0.0120 < min_gain 0.0503` | 102.38 | 105.28 | +1.20% | 3/3 | 644.1 | Group-by-group `k_embed_rows` eliminating per-element division/modulo |
| 12 | `model:12` | `REVERT` | `median gain 0.0210 < min_gain 0.0503` | 92.77 | 94.72 | +2.10% | 3/3 | 655.1 | Branchless integer rounding in `round_bf16_f32` (removing `isnan` branch) |

## 3. Local Qwen4 Proposer Telemetry

Measured directly from the runner's `proposer.log` (iteration 6 sample, local Rust + Metal `serve`, `mtp_depth=2`, strict E1 alternation — never overlapping with gates or bench):

| Metric | Value |
|---|---|
| Startup + warmup | `1.28 s` (`warmup: 1.17 s`) |
| Prefill (`5,537` tokens) | `5.58 s` (**~993 tok/s**) |
| Decode (`4,229` tokens, full `.metal` rewrite) | `47.97 s` (**`88.17 tok/s`**) |
| Speculative MTP acceptance | `82.7%` (`1.933 tok/step`, `0` AR fallback) |
| Total proposal time | `~55 s` (~9% of a valid iteration; ~85% spent in `PACK_GATES`) |

## 4. Independent Audit Findings (Why Zero `KEEP`, and Next Steps for `LH-I003-S04`)

An independent read-only audit conducted during this run identified five structural limits explaining why 9 valid parity-clean proposals landed between `-1.20%` and `+3.27%`:

1. **Amdahl's Law on `k_elem.metal`:** On `serve` 1K spec-decode, ~92% of step time is in `VerifyState` (`engine/crates/gpu/src/verify/verify.metal`, `wide_qmv.metal`, `k_attn.metal`) and ~8% in `FastMtp` (`frspec.metal`). `k_elem.metal` executes only 8 dispatches per step (6 of them only on PLE layer 2), and 6 of its 11 kernels (`k_mean_streams`, `k_mul_rp`, `k_round_bf16`, `k_sigmoid_*`, `k_silu_eager`) are never called in spec-decode. Its end-to-end ceiling is ~1.0–1.5%, far below `min_gain = 5.03%`.
2. **Inverted gate order:** Running all 8 `PACK_GATES` (~525 s, with `v15_spec` taking >50%) *before* checking speed wastes ~8.5 min on every neutral candidate. A 2-stage funnel (compile + 1 fast smoke gate + GPU-timestamp micro-bench first, full `PACK_GATES` only for winners) enables ~7× more experiments per hour.
3. **Measurement noise vs signal:** 64-token HTTP SSE with 6 cold `serve` restarts has a ~3–5% noise floor, and `paired_bench.sh`'s single retry dropped the `min_mhz` check. Intra-pair clock drift (`|mhz_A - mhz_B| / mhz_A`) and in-process GPU timestamps resolve 0.5–1.0% effects cleanly.
4. **Proposer contract & audit trail:** Rewriting a full 13 KB `.metal` file with `thinking_budget=0` burns ~4,200 decode tokens without reasoning scratchpad, and `proposer_proxy.py` mutated requests after `hkit` saved `prompts/*.json`. `KELEM_KERNELS` was also hardcoded in both prompt and proxy.
5. **Orphan cleanup on cancel:** Cancelling run `52022728017` left `serve` and `proposer_proxy.py` orphaned holding `/tmp/llmh-pack.lock`. Adding an `if: always()` `proposer_stop.sh` step and generic `TASK-003-artifacts` restore (preserving `compare_V12.json`) closes this gap.

These items feed directly into the Bun `1.5.0` + `mise` refactor and the follow-up `LH-I003-S04` optimization loop.
