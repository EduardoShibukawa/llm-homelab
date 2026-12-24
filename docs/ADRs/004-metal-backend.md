---
id: ADR-004
title: "ADR 004: Direct Metal backend in Rust with a realigned, no-copy pack"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-14
---

# ADR 004: Direct Metal backend in Rust with a realigned, no-copy pack

## Status

Accepted for the decode V1 gate (`V-M4`). T-IDX and support for context larger than 2,048 tokens remain outside this delivery.

## Context

Qwen4-35B-A3B is hybrid: it combines MoE, GDN, QSA, PLE, hyper-connections and an MTP head. The CPU backend `Bf16Emu` is the numerical reference, but it does not reach the decode throughput required by the V1 gate.

Directly porting the MTPLX kernels is not enough: the engine uses Metal/MSL directly, must preserve the order of operations of quantized MLX, and cannot copy the whole pack into RAM. The frozen MTPLX launch is not a memory contract either: `phys_footprint`, mapped file pages, Metal buffers and the n-gram sidecar are not equivalent between the two implementations.

## Decision

### 1. Direct Metal in Rust

The production backend is Rust + Metal (`objc2-metal`) with MSL kernels compiled in-process. Python/MLX remains only as an oracle and capture tool, never in the serving path.

The backend is selected by `LLMH_BACKEND=metal`; the server exposes the OpenAI-compatible API, SSE, thinking and tool-calls. `QWEN4_PACK`/`LLMH_PACK` must point to the same realigned pack used in the tests.

### 2. Realigned, no-copy pack

The operational pack is `$HOME/.cache/llm-homelab/pack-aligned`:

- each safetensors file is rewritten with a valid header padded with spaces;
- the data area starts at a multiple of 16 KiB;
- each tensor starts at an absolute offset that is a multiple of 256 B;
- the files end at a multiple of 16 KiB;
- the content hashes are preserved;
- `ngram-table.safetensors` is CPU-only and may remain a symlink.

Quantized weights are mapped into Metal buffers without a full copy. Activations and states belong to the engine. Materializing the lm_head or any shard in `f32` is forbidden.

### 3. Dispatch and precision contract

The authoritative recipe is `docs/reference/mlx-0.32.2-quantized-dispatch.md`. The engine preserves:

- `qmv_fast`/`qmv`/`qmv_wide`/`qmm` selection by the real geometry;
- U32 layout + BF16 scales/biases;
- MLX BF16 summation order;
- `#pragma METAL fp contract(off)` and `precise::` functions where FMA or `fast::exp` would change the result.

Validation uses three tiers:

- **T0**: bit-identical to the `Bf16Emu` CPU oracle;
- **T1**: at most 1 BF16 ULP, `mismatch_frac` and `rel_l2` according to the plan;
- **T2**: recurrent state in `f32`, with drift bounded per step and over 156 steps.

The E2E requires P1, P2 on all 40 layers and P3 at the E1 floors, greedy E1(b) and two bit-identical runs. Reductions do not use atomics.

### 4. GPU pipeline and blocks

The Metal engine covers:

- `qmv` q4/q8, `qmv_wide` and `qmm`/split-k;
- MoE router, expert gather and the decode MoE block;
- elementwise, norms and embedding;
- GDN (conv, recurrence, gates and norm);
- PLE;
- QSA (projections, partial RoPE, KV and SDPA);
- hyper-connection, top mixer and lm_head;
- decode fusions and batched prefill;
- width-`r` verify and checkpoint rollback;
- MTP head and speculative loop (ADR-005).

### 5. Operational protocol

All concurrent access to the pack/GPU/MLX uses `lockf -k /tmp/llmh-pack.lock`. Rust tests are run in release. Performance measurements are taken on AC power, with an idle machine, cooldown and same-day comparison.

The ratchet is per machine. New numbers from each slice go to `docs/tasks/TASK-003-artifacts/ratchet_pending/`; the coordinator merges them after the judge's PASS.

### 6. V1 delivery context

The current delivery is **V1-decode**: the server rejects prompt + generation above 2,048 tokens. 8K/32K TTFT and the 65,536 window depend on the T-IDX track. The cap is documented here and in the gate report; structured exposure of the cap in the `/health` payload is an interface gap to be fixed by the server owner, outside the V16a editable list.

## Consequences

### Positive

- The engine reaches the throughput gate without using Python/MLX in serving.
- Weights are not copied into RAM and startup is fast.
- Parity is verifiable against an independent CPU oracle.
- The server keeps SSE, thinking and tool-calls over the same API.

### Negative and risks

- Metal/MSL requires explicit attention to summation order, FMA and reduction contracts.
- The 2,048-token cap prevents declaring long/65K context.
- The `phys_footprint` comparison between no-copy and MTPLX is informative only: mapped pages, Metal buffers and the n-gram sidecar are accounted differently (risk R4 of the plan).
- Changes to the pack layout invalidate offsets and require revalidating the manifest.

## Alternatives considered

- **MLX via `mlx-c`**: rejected for the hot path; the `mlx-c` spike ended in `SIGSEGV` and direct Metal in Rust had already reached 314.5 GB/s on chained GEMV.
- **Serve through MTPLX/MLX**: does not meet the own-engine requirement and increases coupling/operational cost.
- **Copy weights into RAM**: simple, but violates the memory/startup goal and is not necessary with the realigned pack.
- **CPU backend as the V1 default**: kept only as an explicit fallback; it does not pass the throughput gate.

## References

- `docs/reviews/2026-12-12-plano-v1-fatias.md` — V conventions and V16a.
- `docs/reference/mlx-0.32.2-quantized-dispatch.md` — dispatch and arithmetic.
- `docs/tasks/_worker_reports/V0a.md` — pack realignment.
- `docs/tasks/_worker_reports/V9.md` — Metal E2E.
- `docs/tasks/_worker_reports/V11b.md` — fusions and efficiency.
- `docs/tasks/_worker_reports/V12.md` — batched prefill.
- `docs/tasks/_worker_reports/V14.md` — verify/rollback.
- `docs/tasks/_worker_reports/V15.md` — integrated MTP.
- `docs/benchmarks/2026-12-xx-gate-v1.md` — V1 gate evidence.
