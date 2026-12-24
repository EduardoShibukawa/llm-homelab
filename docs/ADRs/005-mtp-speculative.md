---
id: ADR-005
title: "ADR 005: MTP speculative decoding with verify and rollback"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-14
---

# ADR 005: MTP speculative decoding with verify and rollback

## Status

Accepted for the decode V1 gate (`V-M3`/`V-M4`). The continuous draft head is optional and is not part of this decision.

## Context

The Qwen4 trunk has an MTP head with 58 tensors. The pack contract is:

- q4 quantization with group size 32;
- `mtp_position_mode = cache`;
- `mtp_depth_max = 3`;
- `post_norm` on the final hidden.

A speculative draft is only safe when the trunk verifies all positions at width `r` and when a rollback restores the recurrent states exactly. The model has GDN, PLE, QSA and a KV cache; mutating any of them before the acceptance decision would contaminate the following tokens.

The implementation must also preserve the server's sampler and thinking processor, including penalties and the per-position budget.

## Decision

### 1. Draft wiring

The MTP head runs on the GPU and shares the Metal context, the no-copy pack and the activation buffers with the trunk. The depth is configurable via `LLMH_MTP_DEPTH`:

- `0`: turns the draft off;
- `1..=3`: number of drafts per step;
- default: `2`;
- maximum: `3`, according to `mtp_depth_max`.

The pre-mixer hidden is propagated recursively between drafts. The MTP head uses the same q8 `lm_head` as the trunk; there is no second 508 MB copy.

### 2. Canonical FRSpec

The deterministic draft uses MTPLX's canonical FRSpec list, with 65,536 IDs (`qwen38_code_ranked_64k.npy`), embedded as a bitset with a checksum. The target keeps using the full vocabulary (248,320 tokens).

This split does not change the target distribution:

- greedy mode: the target argmax decides acceptance;
- stochastic mode: the draft has a distribution `q` on the FRSpec support and the residual defines the mass outside the support;
- the verifier receives the full vocabulary when the policy needs the full logits.

The implementation fails closed if the embedded list is truncated or if an external FRSpec identifier is unknown.

### 3. Width-`r` verify and rollback

Each speculative step:

1. produces `k` drafts;
2. verifies `r = k + 1` trunk positions in parallel;
3. decides acceptance per position;
4. commits only the accepted prefix;
5. updates the MTP history.

The verify keeps per-row checkpoints for:

- GDN state and conv;
- PLE history and conv;
- QSA KV cache;
- MTP pre-mixer hidden and history.

The rollback restores the exact checkpoint when the accepted count is less than `r`. The V14 tests measured zero differing bits in logits and in the 40-layer states for rollback and commit.

### 4. Acceptance rule

#### Greedy

A draft is accepted while `argmax(target) == draft`. At the first divergence, the target token replaces the draft and the sequence continues from the already verified state.

The E1(b) rule allows considering near-ties between AR and GPU logits for the parity test, but never for accepting a token in the product: the server compares the chosen tokens.

#### Sampling

Stochastic acceptance follows MTPLX's probability-ratio + residual protocol:

- computes the ratio between the target probability and the draft probability;
- samples the acceptance;
- when it rejects, samples from the residual;
- applies penalties to the accepted history before the next position.

The V15 gate checks the marginal with χ² over 10,000 samples and requires `p ≥ 0,01`, in addition to a real stochastic rollout on the pack.

### 5. Thinking and server

Thinking is still processed per position. The `ThinkingLogitProcessor` can bring forward the closing of the budget before an accepted position, and the stochastic sampler keeps using the accepted history.

The server uses the speculative path when the engine implements `SpecLmEngine`; the OpenAI-compatible API, SSE, usage and tool-calls do not change. Behavior with spec on/off must have the same thinking budget and the same penalties.

### 6. Context and operation

The width-`r` verify and the rollback can only operate within the current QSA KV/GDN state. The V1 engine keeps the server cap of 2,048 tokens; context beyond that limit depends on the T-IDX track.

MTP is enabled only on the Metal backend. The CPU backend keeps using autoregressive decoding.

## Consequences

### Positive

- Decode throughput improves from approximately 66.6 tok/s in AR to approximately 99 tok/s with depth 2.
- The acceptance rate is approximately 0.62 in `off` mode and approximately 0.60 in thinking `low`, both above 95% of MTPLX measured on the same gate.
- Greedy parity, the stochastic marginal and the thinking budget have independent tests on the real pack.
- Checkpoints and rollback avoid state contamination after a rejected draft.

### Negative and risks

- Depth 3 does not improve throughput in the measured sweep: acceptance drops and the verify cost dominates.
- The speculative path is more complex than AR and requires exact state snapshots.
- A future change in the MTP contract (group size, `post_norm`, position mode) invalidates the head wiring and the parity gates.
- The 2,048-token cap remains the context limit of this V1 delivery.

## Alternatives considered

- **Accept drafts by approximate logit distance**: rejected; it can change the output distribution and does not replace verification by the target.
- **Ignore the thinking processor at verified positions**: rejected; it breaks the budget and token-by-token equivalence.
- **Turn off penalties in the speculative path**: rejected; it changes the accepted distribution.
- **Use a separate, cheap draft lm_head**: deferred to V16b; only useful if V15 stays below the throughput target.
- **Depth 3 as the default**: rejected; the measured throughput was lower than with depth 2.

## References

- `docs/reviews/2026-12-12-plano-v1-fatias.md` — V13a, V13b, V14 and V15.
- `docs/tasks/_worker_reports/V13a.md` — CPU oracle and MTPLX capture.
- `docs/tasks/_worker_reports/V13b.md` — MTP head on the GPU.
- `docs/tasks/_worker_reports/V14.md` — verify and rollback.
- `docs/tasks/_worker_reports/V15.md` — speculative loop, sampler and server integration.
- `docs/benchmarks/2026-12-xx-gate-v1.md` — official V1 gate.
