# M2b cycle 3 — A/B 4x8192 + real session (2026-12-21)

## Context
- Binary: rebuilt with the cycle 2b fixes (safe spill watermark, default-off) + SSE parser.
- Serve: 1 process :8011, AC, lockf, qwen4, `LLMH_BATCH_DECODE=1`, queue drained.
- Guard: `scripts/bench_real_batch.py` (lockf, refuses a dirty queue/swap>90%).

## A) Baseline (default flags, max_slots=8, admit_swap=0)
- cmd: `python3 scripts/bench_real_batch.py --base-url http://127.0.0.1:8011 --model qwen4 --concurrency 4 --sizes 8192 --max-tokens 64 --timeout 600 --out docs/benchmarks/2026-12-21-m2b-c3-4x8192-default.json`
- Result: **ok=4/4**, wall=41.90s, TTFT avg/max=25.47/41.17s (staircase 9.9/20.3/30.5/41.2s), decode avg=92.76 tok/s/req, swap_after=2792MB (delta -16MB), **zero_tok_delta=2**, last_zero_tok_wave_wall_ms=20884ms.
- Followup: ok, ttft=6.58s, cached_tokens=1536.

## B) A/B `LLMH_MAX_BATCH_SLOTS=2` (admit swap=0)
- cmd: same, `--out docs/benchmarks/2026-12-21-m2b-c4-4x8192-maxslots2.json`
- Result: **ok=4/4**, wall=39.80s (-5.0%), TTFT avg/max=24.51/39.17s (9.4/20.0/29.5/39.2s), decode avg=102.49 tok/s/req (+10.5%), swap_after=2536MB, **zero_tok_delta=2**, last_zero_tok_wave_wall_ms=19169ms.
- Followup: ok, ttft=6.24s, cached_tokens=1536.

## Delta (B vs A)
- wall: 41.90s -> 39.80s (**-5.0%**, better)
- TTFT max: 41.17s -> 39.17s (**-4.9%**)
- decode avg: 92.76 -> 102.49 tok/s (**+10.5%**)
- zero-tok waves: 2 -> 2 (**no improvement**)
- swap: 2792MB -> 2536MB (better)
- functional: 4/4 in both, no OOM, no stuck queue.

## Real session (default flags)
- cmd: `python3 scripts/bench_coding_agent.py --label c2-default --mode session --mixed --base-tokens 8192`
- Result: 8 turns, 1 cold + 7 warm. turn1 TTFT=19.97s decode=86.2 tok/s out=151. warm TTFT 1.41-1.95s, decode 76.4-87.3 tok/s, cache hit 0.918-0.940, cached_tokens 9990..15673. No errors.
- `/metrics` after the session: queue_depth=0 active=0, swap 2862/4096MB, waves 0/0, cache ram_hits=7 disk_hits=0 spill=0 cache_mb=3376/6144 (55%).

## Decision
- **DO NOT promote `LLMH_MAX_BATCH_SLOTS=2`**: small improvement (wall -5%, decode +10%) but it **does not eliminate 0-tok waves** (2->2) or the TTFT staircase (serial prefill dominates). It does not meet the "no 0-tok" criterion.
- **Keep the default (max_slots=8)**. The flags remain available for a future A/B.
- **Probable remaining cause (hypothesis):** 0-tok waves come from the batch prefill/admission path (a wave counts as 0-tok when no token is generated during a long prefill window) + serial prefill per request produces the staircase; a slot cap does not solve it. It needs an inspection of the batch_rt wave accounting / prefill chunking vs metric emission.
- **Risks:** swap probe None fail-open in the backpressure; no hysteresis; 32k session not tested in this cycle (swap already ~70%).

## Next steps
1. Test `LLMH_ADMIT_MAX_SWAP_MB=3000` under a load that raises swap (8k/16k) to validate the backpressure.
2. Instrument/confirm whether a "0-tok wave" is a prefill-only wave (accounting) vs a real stall (look at `last_wave_steps`/batch_toks per phase).
3. Real 32k session with swap/pressure monitoring.
4. If 0-tok is prefill accounting: separate a "prefill_wave" metric from "decode_zero_tok_wave".

## C) 3 paired runs 4x8192 (default, instrumented binary) — 2026-12-21
- cmd (x3): `python3 scripts/bench_real_batch.py --base-url http://127.0.0.1:8011 --model qwen4 --concurrency 4 --sizes 8192 --max-tokens 64 --timeout 600 --out docs/benchmarks/2026-12-21-m2b-c5-4x8192-r{1,2,3}.json`
- Results:
  - r1 cold: ok=4/4 wall=52.79s TTFT max=51.94s decode=82.23 tok/s swap=4923MB zero_tok_delta=1 wave{prefill_ms=38777 admitted=0 steps=0 toks=0 prefill_only=1}
  - r2 warm: ok=4/4 wall=3.81s  TTFT max=3.05s  decode=77.87 tok/s swap=4883MB zero_tok_delta=1 wave{prefill_ms=2382 admitted=0 steps=0 toks=0 prefill_only=1}
  - r3 warm: ok=4/4 wall=3.69s  TTFT max=2.94s  decode=77.51 tok/s swap=4875MB zero_tok_delta=1 wave{prefill_ms=2259 admitted=0 steps=0 toks=0 prefill_only=1}
- Interpretation: 0-tok is prefill-only/accounting (confirms the judge). r1 shows a staircase from serial prefill (~12.6/11.7/11.9s per request in the log). r2/r3 warm excellent (cache). Anomaly: `admitted=0` and `steps=0` even with decode/spec_prof having happened -> the accounting does not cover the real path (slice in progress).

## D) Real root cause (cycle 3b) — cap mismatch
- With the accounting fixed (worker `ctx_0344ba72658e`): r1 4x8192 default showed `last_wave_legacy_toks=192 admitted=0 batch_toks=0 steps=0 prefill_only_total=0` (`docs/benchmarks/2026-12-21-m2b-c6-4x8192-acctfix.json`).
- Root cause: `prompt+max_tokens` 8k (8256) > `LLMH_BATCH_CAP` default 2048 (`batch_rt.rs`), so `admit_batch_slot` fell into the `run_job` fallback (legacy seq) and returned `RanLegacy`; the wave did not admit into the batch (0 batch steps). This explains the TTFT staircase (serial) and the earlier "0-tok waves".
- Attempt H1b (raise the cap to 9216, max_slots=2): `BatchSlotPool` rejects `cap_tokens > 2048` ("cap_tokens 9216 must be 1..=2048") — a structural limit of the pool (not only of the env). Serve went back to default.
- Fix applied: ceiling of the `LLMH_BATCH_CAP` env raised to 32768 (default stays 2048) in `batch_rt.rs` (safe flag), but useless until the pool accepts it.
- Decision: **do not promote**. Current good result = warm 4x8192 (3.7s, 4/4) and 4x2048 (7.99s, 4/4, 0-tok). The cold 8k staircase is a consequence of the serial fallback due to the pool limit. Real next step: increase the `BatchSlotPool` cap with a memory budget (cap*slots) behind a flag, then a real batch A/B 4x8192.

## E) Slice 2a (tiled kernel) — EXPERIMENT FAILED (do not promote)
- Change: `k_batch_sdpa_vector` (batch_slots.metal) rewritten as 3-pass recompute without `scores[2048]`; `QSA_MAX_KEYS` 2048->16384; serve with `LLMH_BATCH_CAP=11000 LLMH_MAX_BATCH_SLOTS=2`.
- Result 4x8192 cold: **ok=4/4 RanLegacy=0 batch_toks=126 steps=63 admitted=2** (REAL BATCH ENGAGED, cliff removed) BUT wall=92.88s (worse than 52.8s), TTFT 9.6/19.5/56.1/66.7, **decode=2.09 tok/s** (vs 82 tok/s baseline) — catastrophic regression. swap +616MB.
- Cause: 3-pass recomputes K/V per token (3x bandwidth) at 8k context = very slow.
- Decision: **REVERT kernel/host** (reverted). Keep only the safe host flags (batch_decode_cap ceiling 32768, `LLMH_BATCH_REJECT_OVER_CAP`). 
- Lesson: to support >2048 without regression it needs a 1-pass online-softmax kernel (rescale accumulator) or the original fast-path <=2048 + a tiled path >2048. The fast-path preserves the default.

## F) Slice 2a v2 (tiled online-softmax 1-pass) — removes the cliff, but regresses warm/decode (do not promote)
- Kernel: tiled online-softmax (tile=256, running m/l/acc, without `scores[2048]`) in `k_batch_sdpa_vector` + `QSA_MAX_KEYS=16384` + cap=11000 max_slots=2.
- 3 runs 4x8192:
  - r1 cold: ok=4/4 wall=44.40s TTFT max=43.72s decode=56.68 tok/s legacy_toks=0 batch_toks=126 steps=63 (REAL BATCH, cliff removed)
  - r2 warm: ok=4/4 wall=5.66s TTFT max=4.99s decode=46.61 tok/s legacy_toks=0
  - r3 warm: ok=4/4 wall=5.11s TTFT max=4.44s decode=47.65 tok/s legacy_toks=0
- vs legacy baseline (cap=2048): cold wall -15.9% (44.4 vs 52.8) TTFT max -15.8% — below the >=20% target. Warm regresses (5.1-5.7s vs 3.7-3.8s, decode 46-48 vs 77-82 tok/s, ~-40%). 
- Decision: **DO NOT PROMOTE** (warm/decode regression). Removable cliff confirmed.
- Next: dual kernel/fast-path (original for <=2048, tiled for >2048) or per-cap specialization in the pipeline; keep the default intact. Reverted to preserve the default.
