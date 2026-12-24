# Rust in the engine: performance conventions

Research from 2026-12-15, checked against the code in `engine/` (commit `8a32120`). It applies to anyone writing engine host code: workers, judges and coordination. For kernels, see `metal-msl-apple-silicon-perf.md`; for the objc2/Metal architecture, `rust-objc2-metal-architecture.md`.

## 1. Where the time goes (what decides whether an optimization is worth it)

In decode with MTP, each step takes ~18.5 ms: ~16 ms of verify on the GPU, ~1.3 ms of draft on the GPU, and the rest is host plus the ~200–250 µs latency of each command buffer (submission to return). Therefore:

- **CPU optimization in Rust yields little in decode.** 10% less host CPU gives ~0.1–0.2 ms per step, less than 1% of tok/s.
- **What pays off:** less GPU work, fewer CPU↔GPU round trips per step and more tokens accepted per step.
- **Where the CPU really matters:** startup (pack load, mmap), PLE sidecar prefill (page cache, `madvise`), tokenizer and the non-greedy sampler.

## 2. General rules (Rust Performance Book, Microsoft guide)

1. **Measure before and after.** Use the real load (the server protocol in `TIDX-COMMON.md`). For differences below 3%, run an alternating A/B with identical code (`docs/tasks/_runner/ab_identical_code.sh`).
2. **Algorithm and data structure before micro-optimization.**
3. **Avoid allocating in the hot path.**
   - Reuse buffers (`clear()` instead of a new `Vec`).
   - Use `with_capacity` when the size is known.
   - Borrow (`&[T]`, `&str`) instead of `clone()` or `to_vec()`.
4. **Maps.**
   - Use `entry()` instead of `get` followed by `insert`.
   - Replace the default SipHash with `FxHashMap` (`rustc_hash`) when there is no adversarial input; the tokenizer already does this.
5. **Order that doesn't matter:** `swap_remove` instead of `remove`.
6. **Parallelism (Rayon)** only pays off when each task takes several µs and does not compete for the host with the thread feeding the GPU. In the engine today: do not use it in decode.
7. **Configuration read once.**
   - `std::env::var` allocates a `String` and locks the environment on every call.
   - In the hot path use `OnceLock`, as `LLMH_MTP_ADAPTIVE`, `LLMH_SPEC_OVERLAP` and `LLMH_HOST_PROF` already do.
   - Reads inside a plan's `build()` are acceptable (they run once).
8. **Readability first** outside the hot path.

## 3. Engine conventions (already in use, keep them)

- **Plan built once, re-executed every step.** `DecodePlan` and `VerifyPlan::build` capture the dispatches and the step only replays. Clones and `vec!` belong in `build`, never in replay. Before touching anything, check which of the two the code runs in.
- **One command buffer per verify.** There is an `ensure!` in `verify.rs`. Each extra CB costs ~0.2 ms of latency.
- **Minimal readback.**
  - Greedy does not copy the whole logits (`copy_logits`).
  - Only argmax, max values and the needed hidden come back.
  - Read from shared memory without a copy when the data is consumed immediately.
- **Greedy without materializing the distribution** (`Sampler::greedy_token`, IDXi). The semantics must be identical to the reference path, including ties broken by the lowest index and penalties.
- **A cost change must be bit-identical** (identity hash, e.g. `tests/idxj_verify_identity.rs`). A numeric change goes through the parity gates.

## 4. Build

Current situation: `engine/Cargo.toml` **has no `[profile.release]`** (Cargo defaults: no LTO, 16 codegen units, `panic = "unwind"`).

| Option | Expected effect here | Recommendation |
|---|---|---|
| `lto = "fat"` + `codegen-units = 1` | Small in decode (host); may help startup and CPU prefill. Slower build. | Test in a server A/B and in `v9_bench` (startup). Adopt only with a measured gain. |
| `panic = "abort"` | Negligible runtime gain. Changes the semantics: a panic in the engine thread takes down the whole server. | Do not adopt without an owner decision. |
| `-C target-cpu=native` | Heavy loops are on the GPU; the binary becomes tied to the machine. | Do not adopt. |
| `debug = "line-tables-only"` in release | CPU profiles with code lines, no runtime cost. | Useful for profiling sessions. |
| PGO | Advanced technique, expensive setup; the host is not the bottleneck. | Not now. |

## 5. Tools

- **Performance lints:** `cargo clippy --workspace --release -- -W clippy::perf -W clippy::redundant_clone`. It compiles: run it only with the GPU free, because the build competes for CPU with the measurements.
- **CPU profile:** `samply`, Instruments (Time Profiler) or `LLMH_HOST_PROF=1`.
- **GPU profile:** the engine's own, `LLMH_PROFILE_BY_SHAPE=1` and `ablation_profile`.
- **Allocations:** DHAT (`dhat-rs`) or Instruments Allocations, when the host is suspected.

## 6. Google's Rust style guide, checked against the engine

The [Google guide](https://google.github.io/styleguide/rustguide.html) targets readability, automation and consistency; performance only comes up in passing. Relevant items and their status in `engine/` (grep survey on 2026-12-15):

| Google rule | Status here | Suggested action |
|---|---|---|
| `// SAFETY:` comment above every `unsafe` block; `unsafe` isolated behind a safe abstraction, preferably in a small crate | 62 `unsafe {` blocks, 24 `SAFETY` comments. The `unsafe` is already concentrated in `backend` (`recorder.rs`, `nocopy.rs`) and `gpu` (`arena.rs`, `plan.rs`, `pack.rs`). | Complete the missing `SAFETY:` comments; turn on `clippy::undocumented_unsafe_blocks`. |
| `expect("context")` instead of `unwrap()`; prove invariants with pattern matching | 174 `unwrap()` and 158 `expect(` in `src/` (includes inline tests). | Replace `unwrap` in production code with `expect` or `?`; it's not performance, it's diagnostics. |
| No glob imports (except `use super::*` in an inline module) | 5 files in `model/` with `use …::*;`. | Low priority. |
| Panic only for bugs/invariants; `catch_unwind` forbidden in our own code | No `catch_unwind`. | Keep. It weighs against `panic = "abort"` only if the server comes to depend on per-thread isolation. |
| Parameters: `&[T]`, `&str`, `Option<&T>` instead of `&Vec<T>`, `&String`, `&Option<T>`; return an iterator when possible | Check with clippy (`ptr_arg`, `borrowed_box`). | Covered by the clippy pass. |
| Enum instead of a `bool` without obvious meaning | There are `bool` flags in plan and verify APIs (e.g. `keep_slot0`, `copy_logits`). | When touching those APIs, consider an enum. |
| Generics instead of `dyn Trait` in libraries (inlining) | `spec_step(…, policy: &mut dyn TokenPolicy)`: one call per step, irrelevant cost. | Nothing. |
| `rustfmt` mandatory; suggests `max_width = 100`, `imports_granularity = Module` | No `rustfmt.toml`, `clippy.toml` or `[workspace.lints]`. | Add `[workspace.lints]` with the lints above. Reformatting everything at once creates a large diff and conflicts with parallel workers: do it in a window with no open slices. |
| File named after the main item; one file per abstraction | `verify.rs` (3,740 lines) and `spec.rs` (3,146) bundle several abstractions. | See `architecture-vertical-slices.md`. |

## 7. Identified open items

1. A/B of the release profile (LTO + `codegen-units = 1`) on the server and on V9 startup.
2. A `clippy::perf` and `redundant_clone` pass on the hot-path files (`spec.rs`, `verify.rs`, `metal_engine.rs`, `plan.rs` in replay, `engine_thread.rs`, `sampler.rs`).
3. Owner decision on `panic = "abort"`.
4. `[workspace.lints]` with `clippy::undocumented_unsafe_blocks`, `clippy::perf`, `clippy::redundant_clone`, `clippy::ptr_arg`; complete `SAFETY:`; `unwrap` → `expect` in production.

## Sources

- [The Rust Performance Book](https://nnethercote.github.io/perf-book/print.html)
  - [Heap Allocations](https://nnethercote.github.io/perf-book/heap-allocations.html)
  - [Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- [Microsoft Rust Guidelines: Performance](https://microsoft.github.io/rust-guidelines/guidelines/performance/index.html)
- [Google Rust Style Guide](https://google.github.io/styleguide/rustguide.html) (style and build structure; almost nothing on performance)
- [Cargo: Profiles](https://doc.rust-lang.org/cargo/reference/profiles.html)
- [Rust performance optimization guide 2026 (Reintech)](https://reintech.io/blog/rust-performance-optimization-complete-guide-2026) (Rayon and minimum task size)

## Control flow / design patterns (2026-12-18)
- Prefer guard clauses + early return over nested `if`; extract helpers with clear names.
- Prefer Strategy/Policy/enum dispatch over chains of ifs by type.
- Nested loops: accept only when justified by performance/locality (hot path) and document the reason + tradeoff.
- A performance exception must be explicit in the code/comment and in the doc (`tradeoff: readability vs X ms/tok`).
