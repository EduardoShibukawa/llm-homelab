# Proposal — 8x8k stalls (0-tok wave 181s, queue=10 active=0)

## Diagnosis (reading of `batch_rt.rs` + `engine_thread.rs`)

1. `engine_thread.rs:596-612` drains the queue in a *coalescing burst* and builds `initial_jobs`
   with up to `max_slots` (8) requests. With 8 agents arriving together, **all 8 become `initial_jobs`**.
2. `batch_rt.rs:509-526`: the `initial_jobs` loop **ignores interleaved mode** — it calls
   `admit_batch_slot` (full, blocking prefill on the trunk) for each job, in series.
   The chunked path (`pending` / `AdmissionScheduler`) is only used for jobs that arrive via
   `receiver.try_recv()` (`batch_rt.rs:573`). In other words: the burst of 8 is never interleaved.
3. `batch_rt.rs:289-291`: if `prompt + max_tokens > batch_cap` (default `LLMH_BATCH_CAP=2048`),
   `admit_batch_slot` falls into `run_job` — prefill+decode **serial, one at a time**, still blocking.
   With an 8k prompt this always triggers.
4. Result: 8 prefills of 8k **sequential on the trunk before the first decode token** →
   `total_batch_toks=0` → 0-tok wave. 4x8k = 4 prefills (~9.5s each → 39.3s, survives);
   8x8k = 8 prefills + snapshot/KV churn → swap 6.1GB → prefill p95 135s → wave 181s,
   `active=0`, and the remaining 10 stuck in the queue (`queue=10`).

## Proposed fix (1 flag, ~15 lines, no default change)

**Flag:** `LLMH_BATCH_INITIAL_INTERLEAVED` (default `0` = current behavior).

**Location:** `engine/crates/server/src/batch_rt.rs:509-526` (loop `for job in initial_jobs`).

**Logic:**
- Read the flag once at the top of `run_batch_wave` (next to `PrefillBudget::from_env()`).
- In the `initial_jobs` loop: if the flag is on **and** `budget.is_interleaved()`, admit
  only the **first** successful job as blocking (the wave always starts with a populated batch) and
  push the others to `pending.push_back(PendingAdmission::new(slot_id, job))`, reserving the
  slot and letting the prefill advance chunk by chunk via the existing `AdmissionScheduler`.
- Jobs outside `batch_cap` (`prompt+max_tokens > batch_cap`) stay on the legacy path
  `run_job` — the flag does not reach them (closed scope).
- Telemetry: extend the `wave_start` `eprintln` (`batch_rt.rs:529`) with
  `initial_blocking=1 initial_chunked=N` so the A/B is verifiable in the `serve` log.

**Why it solves the problem:** turns 8 blocking, sequential 8k prefills into 1 blocking +
7 chunked ones interleaved with decode. The first token comes out after ~1 prefill instead of 8, the wave
stops being 0-tok, and the simultaneous KV/swap peak drops (chunks of 256 tokens instead of 8k).

**Risk / validation:** default off → no regression in 4x2k and 8x2k. Mandatory A/B:
`LLMH_BATCH_INITIAL_INTERLEAVED=1` vs `0` on 8x8k with `lockf`, measuring
`waves_zero_tok_total`, `last_zero_tok_wave_wall_ms`, `prefill_p95_ms`, `swap_used_mb` and
`ttft_admit_ms` (mode=interleaved). Promote only with a measured delta and `gpu_oom_errors == 0`.
