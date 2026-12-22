---
kind: spec
id: LH-I001-S05
intent: LH-I001
milestone: M2b
title: "Prefill throughput when several sessions start at once"
state: aligned         # draft | aligned | approved | running | blocked | done | dropped
priority: 1
depends_on: [LH-I001-S01]
needs_mac: true
draft: S05-concurrent-prefill.draft.md
approval:
  by: null
  at: null
  spec_hash: null
  evidence: null
  quote: null
pr: null
updated: 2026-12-22
---

# LH-I001-S05 — Prefill throughput when several sessions start at once

## Why

S01 found that 98.5% of an 8x8k wave is prefill (170.9 of 173.4 s, job 51106486871).
Two requests are admitted with a blocking prefill at the wave start; the other six are
prefilled one at a time, one 256-token chunk every 4 decode steps
(`server/src/batch_rt.rs`, `AdmissionScheduler`, `advance_pending_admission`). That
interleaved prefill runs at about 450 tok/s, while a blocking prefill of the same prompt
runs at about 850 to 900 tok/s and the MTPLX reference reaches about 1,150 tok/s at 8K.
Admitted slots barely decode meanwhile (0.2 to 2 tok/s), so clients see their first token
near the end of the wave, and the wall varies 3x between runs (100 to 293 s).

The target table from S01, confirmed by the owner on 2026-12-22, sets 8x8k at <= 80 s (80K prompt tokens at the reference
rate is about 70 s, the hardware floor) and cold prefill at >= 1,150 tok/s at 8K. Sarathi-
Serve ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310)) is the reference for chunked
prefill mixed with decode: chunks large enough to keep the GPU busy, scheduled so that
decode does not stall.

Not in the INTENT's original SPEC list; added from the S01 numbers (Q1).

## Scope

In:
1. **Config sweep first, no code change:** A/B on the runner of `LLMH_BATCH_PREFILL_CHUNK`
   (0 = blocking, 256, 1024, 2048) and `LLMH_BATCH_ADMISSION_STRIDE` (1, 4) on batch8x8k,
   batch4x8k and session8k at cap 65536, 3 reps each. If a setting meets the targets with
   no regression, it becomes the preset and the code items below shrink.
2. **Prefill metrics:** tokens per second per mode (blocking, interleaved), decode steps
   lost to prefill, and the first decoded token per slot in the wave summary (S01 gaps 3, 4).
3. **Larger chunks when nobody decodes** (behind `LLMH_PREFILL_ADAPTIVE_CHUNK=1`): while no
   slot is decoding, pending prompts prefill in chunks of up to the full prompt; once a slot
   decodes, chunks drop back to the size that keeps its step time under a target (Q2).
4. **Batched prefill of several pending prompts** (behind `LLMH_PREFILL_MULTI=1`): one step
   prefills chunks of up to N pending prompts together, so the MoE experts see more tokens
   per weight read; needs a multi-sequence prefill entry in the engine (today the trunk
   prefills one sequence at a time).
5. **Fair first token:** with several pending prompts, the order gives each its first token
   within a bounded wait instead of shortest-first only (Q3).

Out: KV memory (S02, S03); decode speed per slot; changes to the prefill kernels themselves.

## Done when

- [ ] Item 1 done and its table in the S01 report's follow-up, with the decision.
- [ ] Engine lib tests green on the Mac runner; 0 warnings; outputs of a prefilled prompt
      byte-identical to the single-stream prefill (greedy) for each new path.
- [ ] A/B 3x, same commit, flags off against on, on the runner:
      - batch8x8k: wall median <= 80 s and spread <= 20%, or the gap to it explained with
        the measured prefill rate; 8/8 ok;
      - session8k at cap 65536: cold TTFT for 10K <= 8.5 s; warm TTFT and decode no worse
        than noise;
      - batch4x8k, batch8x2k, quality: no regression.

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Config sweep | `llmh bench (Mac GPU)` with `--env-a`/`--env-b` per setting | mac | table recorded |
| Prefill identity | pack test: greedy tokens of a prefilled prompt equal the single-stream ones | mac | byte-identical |
| Lib tests | `engine (Mac GPU)` | mac | all pass |
| A/B | `llmh bench (Mac GPU)`, 3 reps per scenario | mac | rules above |

## Decision (A/B)

Take the simplest change that meets the targets: a preset change from item 1 if it is
enough; otherwise the adaptive chunk; the batched multi-prompt prefill only if the others
fall short.

## Risks and rollback

- Larger chunks raise the step time of decoding slots (worse time between tokens). The
  adaptive chunk bounds it; Q2 sets the bound.
- Multi-prompt prefill touches the trunk engine's prefill plan, which the CUDA work may also
  touch; it stays behind its flag and in `engine/crates/gpu`.
- Rollback: the flags and the preset.

## Questions for the owner

| # | Question | Blocking | Answer |
|---|---|---|---|
| Q1 | Should this SPEC go before S02 (it is what makes 8x8k and cold starts slow), or after it? | yes | Yes: S05 runs before S02 (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; the order this SPEC recommends) |
| Q2 | How much may an already running session slow down while others prefill: time between tokens up to 100 ms, or another bound? | yes | Yes: time between tokens of a running session up to 100 ms while others prefill (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; the bound proposed in the question) |
| Q3 | With several sessions starting together, is it more important that each gets its first token soon, or that the whole batch finishes first? | no | — |
