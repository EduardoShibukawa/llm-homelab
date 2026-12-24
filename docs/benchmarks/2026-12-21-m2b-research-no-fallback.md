# M2b — Research: remove the 8k+ cliff/fallback (2026-12-21)

Problem (measured): 4x8k cold => staircase 13.3–51.9s (wall 52.8s) because 8256 > cap 2048 => `admit_batch_slot` falls into the serial legacy `run_job` (`RanLegacy`). Warm 3.7s (prefix cache). Real batch does not run for 8k. Structural ceiling: `QSA_MAX_KEYS=2048` (pool/kernels).

## Where it originates
- `engine/crates/server/src/batch_rt.rs:305-315` fork `over cap => run_job` (silent degradation).
- `engine/crates/gpu/src/batch_engine/pool.rs:164-171` rejects `cap_tokens > QSA_MAX_KEYS`.
- `engine/crates/gpu/src/batch_slots.rs:36` + `engine/crates/gpu/kernels/batch_slots.metal:37,247` + `engine/crates/gpu/kernels/k_attn.metal:56-61,374,850` 2048 ceiling (`scores[2048]`).
- `batch_decode_cap()` already accepts up to 32768 (`batch_rt.rs:261-271`) — inconsistent.
- Chunked prefill exists only in the batch path (`PrefillBudget`/`LLMH_BATCH_PREFILL_CHUNK`).

## Options (elegant, remove the cliff)

1. **End-to-end cap budgeted by memory (not a fixed constant)** — choose the cap via a flag and validate `slots*bytes_per_token_per_slot <= budget_mb`; default 2048. Over-budget => backpressure/queue/429, NEVER serial `run_job` for text. (removes the behavioral cliff)
2. **QSA kernel without the fixed 2048 ceiling** — (a) pragmatic: specialized pipelines per supported cap (2048/4096/8192) selected at startup; (b) definitive: tiled/online-softmax attention (buffer=tile, KV loop). Requires a parity gate.
3. **Decouple "prompt size" from "fixed KV cap"** — comes for free when (1/2) allow 8k in the pool (the existing chunked prefill starts to act). Do not fake decoupling while keeping a physical cap of 2048.
4. **Eliminate legacy for normal text** — `admit_batch_slot` does not call `run_job`; it returns OverBudget/queue. Legacy only for vision/explicit. Combine with (1).
5. **Airbag (temporary):** chunked/yield on the legacy path behind a flag — mitigates the staircase, does not remove the cliff.

## Refs (condition)
- vLLM PagedAttention (Kwon+ 2023, arXiv:2309.06180) + chunked prefill/Sarathi (Agrawal+ 2024, arXiv:2403.02310): paged KV = admission by free blocks; chunked prefill interleaved with decode (stall-free); over-budget => queue/preemption, not a serial path.
- SGLang RadixAttention (Zheng+ 2023, arXiv:2312.07104): prefix reuse (warm) — already analogous; does not solve long cold.

## Recommendation / order
(1)+(4) together (real budgeted cap + no serial fork for text) -> (2a) specialized caps in the kernel (parity gate) -> validate (3) with 4x8k interleaved `RanLegacy==0` -> (5) only as an airbag. Full paged KV when the bottleneck becomes fragmentation.

## Criterion
A/B 4x8k cold 3x (lockf, AC): `RanLegacy==0`, 4/4 ok, wall/TTFT p95 better by >=20% vs 52.8s/51.9s, without regressing warm/4x2048, `gpu_oom_errors==0`, stable swap. 0 warnings.
