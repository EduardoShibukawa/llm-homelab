---
id: ADR-006
title: "ADR 006: Structuring the engine as a layered inference runtime"
type: adr
status: proposed
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-15
---

# ADR 006: Structuring the engine as a layered inference runtime

## Status

Proposed on 2026-12-15. Execution **after** closing the T-IDX track metrics. It structures what already exists: no change of algorithm, kernel or number.

## Context

The engine (`engine/crates/`) is already, in practice, an inference runtime: Metal kernels, blocks that compose them, plans captured once and re-executed per step, and a stateful runtime (KV, GDN, PLE). The layers are not written down anywhere, and the code breaks that order in several places. Survey by `use crate::` on 2026-12-15:

| Violation | Effect |
|---|---|
| `k_index.rs` → `metal_engine`, `blk_qsa`; `k_attn.rs` → `blk_qsa` | Kernel depends on runtime and on block. |
| `blk_hc.rs` ↔ `blk_top.rs` | Cycle between blocks. |
| `metal_engine.rs` ↔ `verify`, `prefill`, `mtp`, `spec` | Runtime ↔ strategies cycle: almost every slice needs to touch `metal_engine.rs`. |
| `plan.rs` → `metal_engine` | The plan queries the runtime instead of receiving what it needs. |

Files that are too large: `verify.rs` (3,740 lines, of which ~2,000 are MSL source) and `spec.rs` (3,146). Together, they and the cycles forced slices to be serialized in T-IDX: IDXg×IDXh contaminated measurements, IDXi coordinated every change in `spec.rs`, and IDXj/IDXk had to own almost the whole `gpu` crate.

Evaluated and discarded: Vertical Slice Architecture as the engine architecture, because the core is shared and parity requires one source of truth per kernel (`docs/reference/architecture-vertical-slices.md`).

## Decision

### Layers (each one depends only on the ones below)

```
server        HTTP/SSE, thinking, toolcalls, detok          input edge (depends only on LmEngine/SpecLmEngine)
runtime       metal_engine: KV/GDN/PLE state, lifecycle, commit/rollback
strategies    decode · prefill · verify · spec (MTP, DepthController, FRSpec)  — one module per strategy
plans         capture once, replay per step
blocks        blk_gdn · blk_qsa · blk_moe · blk_hc · blk_ple · blk_top
kernels       k_* (one source of truth per kernel; MSL source in its own file)
backend       Metal: recorder, no-copy, arena                hardware edge
loader/pack   weights, mmap, PLE sidecar
model (CPU f64) = reference oracle, only for parity tests
```

### Architectural invariants (the ones worth checking)

1. A kernel does not import a block, plan, strategy or runtime.
2. A strategy does not call back into the runtime: it receives a context (buffers, pipelines, borrowed state) from the runtime.
3. A plan is built once; the per-step replay does not allocate, does not read environment variables and does not clone.
4. One command buffer per verify (an `ensure!` already exists).
5. A structural change is bit-identical: `idxj_verify_identity` hash and greedy output equal before/after.
6. `server` knows no `gpu` types beyond the engine traits.

### Design patterns in Rust (use where the code already calls for them)

Rust uses patterns, but expressed with types and traits, not with class hierarchies. The ones that apply here, anchored in the current code:

| Pattern | Where it already exists / where to apply it |
|---|---|
| **Strategy** (trait or enum) | `TokenPolicy`, `DepthController`. Layout choice (`qmv_wide_rows_per_sg`) can become an enum. Prefer `enum` + `match` when the set is closed (no `dyn`, no cost). |
| **Command / Interpreter** | `Recorder` records dispatches; `DecodePlan`/`VerifyPlan` are re-executed programs. Keep it explicit: "build" and "execute" are different types. |
| **Typestate** | `PendingVerify` → `commit`/`rollback`. Today skipping the slot 0 checkpoint is a one-shot flag (`skip_slot0_checkpoint_once`) and `commit(0)` is refused at runtime; with typestate (`Verified<SkipSlot0>`) the compiler would refuse it. Apply where there is a protocol of ordered calls. |
| **Newtype** | Positions, slot indices, token ids, row counts (`rows`) as distinct types instead of loose `usize`/`u32`: avoids swapping `pos` for `slot`. |
| **RAII guard** | Pack lock, bench servers and temporary buffers released in `Drop`. |
| **Builder** | Plan and engine configuration (`FusionConfig`, verify options) instead of several positional `bool`s. |
| **Enum instead of `bool`** (Google guide) | `keep_slot0`, `copy_logits` and the like in public signatures. |

Do not use a pattern as ornament: a trait only for generic programming or a boundary (Google guide: "don't use traits merely to organize code").

### Readability for humans and agents

1. **`engine/ARCHITECTURE.md`** in matklad's format (rust-analyzer):
   - overview;
   - **codemap**: where each behavior lives ("sparse verify: `verify/state.rs` + `k_index`");
   - **invariants**, including absence ones ("kernel does not import runtime");
   - cross-cutting concerns (parity, ratchet, GPU lock).

   It is the first file an agent reads.
2. **`//!` module doc** at the top of each file:
   - what it is;
   - which layer it sits in;
   - who may depend on it;
   - which test proves parity.
3. **Files per abstraction**, named after the main item, with a size that fits in an agent's context: ~800 lines as the target, MSL source outside the Rust.
4. **Tests as specification:** each strategy points to its gate (`v14_verify`, `v15_spec`, `idxg_long_mtp`) in the `//!`.
5. **Lints that encode the rules:**
   - `[workspace.lints]` with `undocumented_unsafe_blocks`, `clippy::perf` and `redundant_clone`;
   - optional: an architecture test that fails if `k_*.rs` imports an upper layer (grep on `use crate::`).
6. **Slice specs with ownership per module**, not per giant file.

## Execution plan (next steps, after T-IDX)

Prioritized backlog, specs and order: `docs/tasks/TASK-004-estruturacao.md` (slices ARQ0a…ARQ8). Mapping: S1→ARQ1, S2→ARQ2, S3→ARQ3, S4→ARQ4, S5→ARQ5, S6→ARQ8; hygiene (toolchain, bench guards, justfile, single config, tracing, proptest) comes in as ARQ0a–d, ARQ6 and ARQ7.

Each step is a mechanical slice, in a window with no other open slices, with two gates:
- **output**: `cargo test --workspace`, pack gates and `idxj_verify_identity` hash equal;
- **speed**: alternating server A/B at 1K/8K within noise.

| # | Step | Performance risk |
|---|---|---|
| S1 | `engine/ARCHITECTURE.md` + `//!` per module (documentation only) | none |
| S2 | Split `verify.rs` into `verify/{kernels, weights, state, result}` and `spec.rs` into `spec/{math, policy, depth, frspec, fast_mtp, engine}` | none (same crate, free inlining) |
| S3 | Cut cycles: types used by `k_index`/`k_attn` move down to the kernels layer; strategies receive a context instead of calling `metal_engine` | negligible (one more parameter, at plan build time) |
| S4 | `[workspace.lints]`, missing `SAFETY:`, `unwrap` → `expect` in production, enums instead of public `bool`s | none |
| S5 | Release profile (LTO, `codegen-units = 1`) in A/B; `panic = "abort"` only with an owner decision | may improve; measure |
| S6 | (Optional, only if layer discipline does not hold) split `gpu` into `gpu-kernels`/`gpu-runtime` crates | small without LTO (cross-crate inlining); mitigate with `#[inline]`/LTO |

Typestate and newtypes come in opportunistically, when a slice touches the corresponding API, not as a mass refactor.

## Consequences

- More slices in parallel with ownership per module; less measurement contamination.
- Agents find the right place through the codemap instead of reading 3,700 lines.
- Cost: some work windows with no tok/s gain and a risk of merge conflicts, mitigated by an exclusive window and small steps.
- Performance: no expected effect in S1–S4. S5 is measured. S6 is deferred.

## References

- [ARCHITECTURE.md (matklad) — summary and examples](https://skalt.github.io/notes/culture/architecture_md/); canonical example: rust-analyzer's `docs/dev/architecture.md`
- [Rust Design Patterns (rust-unofficial)](https://rust-unofficial.github.io/patterns/toc.html): Newtype, RAII Guards, Builder, Strategy
- [Newtype and typestate (Microsoft Rust Training)](https://microsoft.github.io/RustTraining/rust-patterns-book/ch03-the-newtype-and-type-state-patterns.html)
- [Rust API Guidelines — checklist](https://rust-lang.github.io/api-guidelines/checklist.html)
- [Google Rust Style Guide](https://google.github.io/styleguide/rustguide.html)
- `docs/reference/rust-perf-conventions.md`, `docs/reference/architecture-vertical-slices.md`
