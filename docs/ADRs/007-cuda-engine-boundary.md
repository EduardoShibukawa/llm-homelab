---
id: ADR-007
title: "ADR 007: Where the CUDA engine plugs in"
type: adr
status: proposed
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-23
---

# ADR 007: Where the CUDA engine plugs in

## Status

Proposed on 2026-12-23 by [LH-I002-S01](../../intents/2026-12-22-qwen4-colab-t4/S01-measure-and-set-the-bar.spec.md)
(scope item 7). The owner decides between A, B and C when reviewing the S01 PR.

## Context

[LH-I002](../../intents/2026-12-22-qwen4-colab-t4/INTENT.md) runs Qwen4-35B-A3B on the free
Colab T4. The T4 is a different machine from the M3 Max the engine was built for
([baseline](../benchmarks/2026-12-23-colab-t4-baseline.md)):

| | M3 Max (Metal) | Free T4 (CUDA) |
|---|---|---|
| Memory | 48 GB unified, the whole q4 pack resident | 14.9 GiB VRAM, 11.6 GiB host RAM, 12.3 GB/s PCIe between them |
| Weights | q4/g64 trunk, q8 parts, 21.6 GB pack | experts at 2.5–3 bits to fit (F1), or a GPU expert cache (F2/F3) |
| Engram | mmap on the CPU | disk, 56K random 4 KiB reads/s |
| Arithmetic | bf16 emulated, simdgroup matrices | no bf16, FP16/INT8 tensor cores, `sm_75` |

The engine today ([ADR 006](006-engine-layered-runtime.md)) is layered as kernels → blocks →
plans → runtime, all inside `engine/crates/gpu` on Metal. 27 files of `gpu/src` touch
`objc2` directly (2026-12-23). The `cuda` crate exists (CUDA spec C2: context, NVRTC, the
V0b kernel, tiers) and validates kernels against the CPU oracle on the T4. The server talks
to an engine through `model::engine_api::LmEngine` (prefill, decode, prefix snapshots,
batch pool), which is already a port with two adapters (the CPU oracle and Metal).

The owner's constraints: the layering of ADR 006 stays; refactor when a SPEC needs it,
with the reason and the pattern written down; no abstraction for one user; Metal is not
slowed down; LH-I002 moves in parallel with M2b (LH-I001), and when the code prevents
that, it is refactored without losing performance.

## Options

**A. Shared blocks, plans and strategies over a device port.** The CUDA spec's C1: a
`BackendContext`/`BufferRegion`/`CompiledPlan` boundary, the 27 `objc2` files moved behind
it, blocks and plans written once. Validated by Metal identity hashes on the Mac.
- For: one implementation of each block and plan; a third backend is cheaper.
- Against: the two machines differ where blocks and plans make their choices (residency,
  offload, expert bits, tensor-core shapes), so the shared layer grows options for both;
  it rewrites the crate that M2b edits now (`gpu/src/plan/mod.rs`, `batch_engine/pool.rs`,
  `paged_kv.rs`), so it serializes the two fronts; it is done before CUDA has a second
  proven block to share.

**B. A separate CUDA engine behind `LmEngine`.** The `cuda` crate becomes an engine that
implements `LmEngine`, shares `loader`, `model` (config, oracle), `tokenizer` and
`harness_io`, and keeps its own kernels, blocks, plans and residency. Backend-neutral pure
logic (speculative acceptance, depth control, sampling, PLE gather) moves to a neutral crate
only when the CUDA engine needs it (LH-I002-S06 for `gpu/src/spec/{policy,depth,math,lookup}`).
- For: no file shared with M2b until S06; each engine is shaped by its own memory model;
  the server and the gates see one port.
- Against: blocks are written twice; orchestration that both engines turn out to need
  identically is duplicated until someone extracts it.

**C. B now, A later where the engines repeat the same orchestration.** Start with B; when a
CUDA SPEC finds itself copying a Metal plan or strategy line by line, extract that piece
then, with both engines as its users and the Metal identity hashes as the gate.
- For: B's parallelism now; A's sharing only where it has proven two users.
- Against: needs discipline to notice duplication; extraction happens in later SPECs.

## Patterns, each with the problem it solves and its second user

| Pattern | Problem it solves | Users |
|---|---|---|
| Ports and Adapters at the engine boundary (`LmEngine`) | The server, the gates and the bench must not care which machine runs the model | CPU oracle, Metal, CUDA (exists; CUDA becomes the third adapter) |
| Strategy for expert residency | F1 (all in VRAM), F2 (GPU expert cache over pinned host RAM), F3 (mixed precision) are measured against each other behind an `LLMH_*` flag | CUDA F1, F2 and F3 (three users inside one engine); Metal keeps its one residency and does not implement it |
| Strategy for the weight source | The official checkpoint converted in the session (owner's answer, 24–34 min) versus a cached T4 pack if S02 measures that faster | `hf2pack` in the session and a prebuilt pack; only if S02 adds the second |
| Recorded plan replayed as a CUDA Graph, mirroring `DecodePlan` | Batch-1 decode is launch-bound on small GPUs; llama.cpp's CUDA Graphs gave up to 1.2x | Metal `DecodePlan` (exists) and the CUDA plan; the shape is mirrored, the code is not shared (C) |
| Neutral crate for speculative logic | MTP on the T4 needs `policy`, `depth`, `math`, `lookup` (~1,900 lines, no Metal calls) that only compile on macOS today | Metal and CUDA speculative decode (LH-I002-S06/S07) |

## Contention map with M2b

Files each front edits, from the SPECs (2026-12-23). M2b S02–S05 are in judging; LH-I002
S02–S08 are sketches with the paths the INTENT allows.

| LH-I002 SPEC | Edits | Overlap with M2b | What removes it |
|---|---|---|---|
| S01 (this) | `.github/workflows/cuda-colab.yml`, `.github/workflows/bench-scripts.yml`, `scripts/colab/`, `scripts/byte_budget.py`, docs, intents | `bench-scripts.yml` also runs M2b's bench script tests: one trivial merge conflict already (2026-12-23) | none needed; each front adds its own test line |
| S02 T4 pack | `engine/crates/server/src/bin/hf2pack.rs` (or a `cuda` loader), `loader` read-only | same crate as M2b's `batch_rt.rs`, `metrics.rs`, `prefix_cache.rs`, `radix_cache.rs`; different files | none; if `hf2pack` grows a T4 mode past one file, move it to its own binary |
| S03, S04 kernels and real-layer parity | `engine/crates/cuda` | none (M2b SPECs say they never edit `cuda`) | — |
| S05 first tokens | `engine/crates/cuda`, `LmEngine` impl in `cuda`, server backend switch | the server's engine factory, if M2b S05 changes how `batch_rt.rs` builds the engine | land the factory switch as a one-line slice after M2b S05's PR, or before it in its own PR |
| S06 neutral speculative crate | moves `gpu/src/spec/{policy,depth,math,lookup}` | M2b S02–S05 do not list `gpu/src/spec/`; `gpu/src/plan/mod.rs` and `batch_engine/pool.rs` are M2b's and S06 does not touch them | run S06 when no open M2b PR touches `gpu/src/spec/`; gates: identity hashes and decode/TTFT within 2% |
| S07 decode speed loop | `engine/crates/cuda` (CUDA Graph plan, residency strategies, prefetch) | reads `gpu/src/plan/` as the shape to mirror; no edit | — |
| S08 prefill speed loop | `engine/crates/cuda` | none | — |

The runner is the other shared resource: Colab jobs run through the Mac runner and occupy
its single job slot while the runtime works (llama.cpp reference: 1 h 51 min). M2b wins a
conflict for the slot (owner's priority); LH-I002 dispatches only when the runner is idle.

## Recommendation

**C.** The T4's memory model (offload, low-bit experts, disk engram) differs from unified
memory exactly where A would share code, so A pays now for sharing that may not hold; and A
rewrites the crate M2b is changing. B gives both fronts their own files today; C adds the
rule for when sharing is earned: a second user that repeats the same orchestration, with the
Metal identity hashes and a decode/TTFT A/B within 2% as the gate.

## Consequences

- The `cuda` crate grows into an engine with its own blocks and plans; reviewers check
  each new CUDA module against the Metal one for a third copy before accepting it.
- S06 is the first planned extraction; any other comes from a SPEC that names the two users.
- The CUDA spec's C1 (shared boundary before C5) is replaced by C for the full model.
