# M2b real baseline (batch) — 2026-12-21

## Hypothesis
`/metrics.runtime` (M2b) exposes enough signals to diagnose the batch incident: queue/slots, RAM/disk cache, recent prefill, decode/accept/rollbacks and above all `batch_toks==0` waves (`waves_zero_tok_total` / `last_zero_tok_wave_wall_ms`) correlated with memory/swap pressure.

## Workload
- Command: `python3 scripts/bench_real_batch.py --base-url http://127.0.0.1:8011 --model qwen4 --concurrency 1,2,4 --sizes 2048,8192,16384,32768 --max-tokens 64 --timeout 600 --out docs/benchmarks/2026-12-21-m2b-baseline-real-batch.json`
- Environment: AC power (`pmset`), `serve_process_count=1`, clean queue before the start (`queue_depth=0 active_slots=0`), lockf via script (`/tmp/llmh-bench.lock`), no concurrent GPU benchmark.
- Note: partial run (7/12 cases) — the bench process was killed (`process daemon stopped`) after 2x16384; partial JSON saved as final. The script did not capture TTFT/decode_tok_s per request (`null` fields) although `total_s`/ok were recorded; the SSE/usage parser needs a fix.

## Baseline (observed result)
Source: `docs/benchmarks/2026-12-21-m2b-baseline-real-batch.json` (partial).

| n | prompt | ok | wall_s | req totals (s) | followup (s) | swap_used_mb (after) | ram_hits delta | zero_tok_waves delta | last_zero_tok_wave_wall_ms |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 2048 | 1/1 | 3.25 | 3.25 | 2.26 | 2319 | 0 | 0 | - |
| 1 | 8192 | 1/1 | 9.27 | 9.27 | 31.28 | 2319 | 1 | 0 | - |
| 1 | 16384 | 1/1 | 22.93 | 22.93 | 16.77 | 2929 | 1 | 0 | - |
| 1 | 32768 | 1/1 | 47.17 | 47.16 | 30.57 | 5953 | 1 | 0 | - |
| 2 | 2048 | 2/2 | 2.04 | 1.02, 2.03 | 0.88 | 6225 | 2 | 0 | - |
| 2 | 8192 | 2/2 | 21.16 | 9.94, 21.16 | 1.51 | 5915 | 2 | 1 | 21148.55 |
| 2 | 16384 | 2/2 | 58.61 | 26.53, 58.61 | 3.25 | 7971 | 2 | 0 (cumul. 1) | 21148.55 |

## Delta / signals
- **0-tok wave observed** at 2x8192: `waves_total` went 0→1, `waves_zero_tok_total` 0→1, `last_zero_tok_wave_wall_ms=21148.55ms`, `last_wave_batch_toks=0`, `last_wave_steps=0` (captured by M2b). This confirms the target symptom.
- **Swap escalated sharply**: 2319MB → 5953MB (1x32768) → 7971MB (2x16384), with `memory_pressure_level` still reporting 1 but swap >85% of the reported total. Serve RSS reached ~2.5GB.
- **Imbalance at concurrency 2**: at 2x8192 the second request took 21.16s vs 9.94s (paired with the ~21.15s 0-tok wave). At 2x16384 58.61s vs 26.53s.
- **RAM cache hits** appear in the follow-ups/subsequent requests (`ram_hits` delta >0), with no disk hits/spill (disk tier not configured/triggered in this slice).
- **Incomplete measurement**: TTFT/decode_tok_s per request were `null` in the JSON (SSE/usage parsing bug in the script) — the latency baseline needs to be completed.

## Theory
The ~21s wave with `batch_toks==0` at 2x8192 indicates wall time spent without decode progress (likely prefill/admission/internal contention during the wave, consistent with the incident). The aggressive swap growth under large+sustained prompts suggests memory pressure from the resident KV/cache that amplifies stalls; the fact that `memory_pressure_level` stays at 1 while swap exceeds 85% indicates that the admission gate should not rely on that signal alone.

## Decision
- **Keep** the M2b instrumentation (`/metrics.runtime`) — it captured the 0-tok wave and the memory/swap context.
- **Adjust next (without promoting a runtime change yet)**: (1) fix `bench_real_batch.py` to capture TTFT/decode/usage from the real SSE; (2) run a full baseline in a controlled window (less swap pressure, or a sequence with cooldown) to get TTFT/p50/p95 and confirm the 0-tok↔swap/queue correlation; (3) investigate the root cause of the 0-tok wave on the batch path (admission/prefill chunk vs decode) before changing policy.
- **No regression/promotion**: no runtime behavior change made in this step; no additional benchmark.

## Risks / next steps
- Swap is already high on the host; repeating a large load may degrade the machine. The next bench must monitor `swap_used_mb`/pressure and abort before critical.
- Real per-request TTFT is missing (parser). Fix the script before the next cycle.
- Also validate `/metrics`/`/metrics/sessions` after the load to confirm the accumulated counters.
