---
kind: draft
spec: LH-I001-S05
updated: 2026-12-22
---

# DRAFT of LH-I001-S05

| # | Task | Acceptance | Where | Depends on |
|---|---|---|---|---|
| 1 | Config sweep: `LLMH_BATCH_PREFILL_CHUNK` 0/256/1024/2048 and `LLMH_BATCH_ADMISSION_STRIDE` 1/4 on batch8x8k, batch4x8k, session8k (cap 65536), 3 reps | table and decision in the S01 report follow-up | mac | — |
| 2 | Prefill metrics: tok/s per mode, decode steps lost, first decoded token per slot | fields present; unit tests on the wave summary | cloud | — |
| 3 | Adaptive chunk while no slot decodes (`LLMH_PREFILL_ADAPTIVE_CHUNK=1`) | identity test; lib tests | cloud, mac | 1, Q2 |
| 4 | Batched multi-prompt prefill (`LLMH_PREFILL_MULTI=1`), only if 1 and 3 fall short | identity test; lib tests | mac | 3 |
| 5 | Fair first-token order among pending prompts; until Q3 is answered, the default is a bounded wait for the first token of each prompt, then shortest-first | `server` unit test with a fake engine | cloud | — |
| 6 | A/B 3x per scenario and decision | rules of "Done when"; table in the PR | mac | 1–5 |
