---
id: SPEC-EXTENSIBLE-ENGINE-REFACTOR
title: "Extensible Engine Refactor — Modularization, Multi-Hardware OCP & Design Patterns"
type: spec
status: completed
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Extensible Engine Refactor (`llm-homelab`)

Basis: [`docs/ADRs/006-engine-layered-runtime.md`](../ADRs/006-engine-layered-runtime.md), [`docs/reference/architecture-vertical-slices.md`](../reference/architecture-vertical-slices.md), [`engine/ARCHITECTURE.md`](../../engine/ARCHITECTURE.md).

## 1. Goal

Prepare `engine/` for external contributors and **multiple hardware architectures** (Apple **M3 Max**, **M4/M5** with tensor units, **NVIDIA CUDA**, and a **CPU** fallback) without duplicating the runtime or sacrificing performance or bit-for-bit parity.

---

## 2. Open-Closed Principle (OCP) for Multi-Hardware

The engine **today** couples the runtime (`engine/crates/gpu/`) directly to `backend::MetalContext` and MSL kernels optimized for the M3 Max (`qmv_wide`, `simdgroup_matrix` 8×8×8, `260 GB/s` memory-bound). To extend to M4/M5/CUDA without touching the core of the system:

### Closed for modification (shared core)
- **`server/`**: HTTP/SSE, `thinking`, `toolcalls`, `detok`, `response_format`, `PrefixCache`, `BatchScheduler` (knows only `LmEngine` / `SpecLmEngine`).
- **Strategy layer**: `spec/policy`, `spec/depth`, `spec/frspec`, `spec/lookup`, commit/rollback contracts and `PREFIX_CACHE=exact` semantics.
- **Parity contracts**: tiers **T0 / T1 / T2** (`harness.rs`), `f64` CPU oracle (`model/`), and determinism invariants (no non-deterministic atomics; tie-break → lowest index).

### Open for extension (per-hardware plugin points)
1. **`DeviceCaps` (`backend/src/caps.rs`)** — detected **once** when the engine opens (zero env/branching in the hot path):
   - `family`: closed enum (`AppleM3`, `AppleM4`, `AppleM5`, `Cuda`, `Cpu`) — extensible by Cargo feature (`metal`, `cuda`, `cpu`).
   - `has_tensor_units: bool` (M4/M5 matrix/tensor ops; CUDA Tensor Cores).
   - `page_size_bytes: usize` (16 KiB macOS, 4 KiB Linux).
   - `max_shared_mem_bytes`, `simd_width`, `preferred_kv_dtype`.
2. **Per-family kernel dispatch (compiled when the `Plan` opens):**
   - `DecodePlan` / `VerifyPlan` already compile the dispatches **once** at open (`plan.rs`).
   - Select the kernel variant (`qmv`, `gemm`, `attention`, `gdn_recurrence`, `topk`) through a table/`KernelRegistry` indexed by `DeviceCaps` — **zero `dyn` in the hot path** of decode/verify.
   - A new backend (e.g. `metal_m4`, `cuda`) only adds:
     - a backend implementation in `engine/crates/backend/src/<target>.rs` (behind `#[cfg(feature = "...")]`)
     - its own kernel folder (`kernels/metal_m3/`, `kernels/metal_m4/`, `kernels/cuda/`)
     - registration in the `KernelRegistry` — **without rewriting `server/`, `spec/`, `PrefixCache` or `BatchEngine`.**
3. **`backend` boundary (`engine/crates/backend/src/lib.rs`):**
   - Today it directly exports `MetalContext`, `Pipeline`, `Recorder`, `NoCopyRegion`.
   - Evolve opportunistically to boundary aliases/traits (`BackendContext`, `CompiledPlan`, `BufferRegion`) as the second real backend comes in — **without creating speculative traits before a second backend exists** (ADR-006 rule / Google Rust Style Guide).

---

## 3. Position on Vertical Slice Architecture (VSA)

Per [`docs/reference/architecture-vertical-slices.md`](../reference/architecture-vertical-slices.md):
- **Inside `engine/crates/gpu/`:** keep a **layered architecture** (a single source of truth per kernel; zero duplication).
- **Delivery:** always **vertical** (one slice = minimal change + end-to-end test/gate + 0 warnings).
- **Inside `engine/crates/server/`:** modules per feature/capability (`thinking.rs`, `toolcalls.rs`, `detok.rs`, `prefix_cache.rs`, `batch_rt.rs`).
- **Ownership per file (~800 lines target):** lets humans and agents work in parallel without conflict.

---

## 4. Design Patterns (ADR-006) — Status & Where to Apply

| Pattern | Status | Rule / Next use |
|---|---|---|
| **Strategy** (`TokenPolicy`, `DepthController`) | ✅ Applied | Use `enum` + `match` for closed sets; trait only at a real boundary |
| **Command / Interpreter** (`Recorder`, `DecodePlan`) | ✅ Applied | Keep "build" and "execute" as distinct types |
| **Enum > `bool`** (`CopyLogits`, `KeepSlot0`) | ✅ Applied | Forbid new ambiguous positional `bool`s in public APIs |
| **Builder / Config** (`FusionConfig`) | ✅ Applied | Use for plan/verify configurations with many fields |
| **Typestate** | ⏳ Opportunistic | Apply to `PendingVerify` (`verify/result.rs:44`) to prevent `commit(0)` at compile time when the API is touched |
| **Newtype** | ⏳ Opportunistic | Introduce `Pos`, `SlotId`, `TokenId`, `Rows` when the corresponding API is touched |
| **RAII guard** | ⚠️ Partial | Keep `Drop` for temporary resources, buffers and locks |

---

## 5. Refactor Roadmap in Slices

> **Golden rule:** structural slices (**R1, R3, R4, R5**) are **mechanical moves**, with no change of algorithm, kernel or number. Any behavior change (e.g. `thinking_budget` reserve) goes in its own slice.

### `R1` — Modularize `engine/crates/server/src/engine_thread.rs` (`2,096` lines) — ✅ `d7fa2a3`
- Extract `engine/crates/server/src/prefix_cache.rs`:
  - `PrefixCache`, `PrefixCacheSlot`, `PrefixCacheConfig`, `capture_lm_snapshot`, `capture_spec_snapshot`, `align_prefix_checkpoint`, `choose_checkpoint_len`, `prefill_with_cache`, `try_spec_prefix_cache_hit` and their unit tests.
- Extract `engine/crates/server/src/batch_rt.rs`:
  - `MAX_BATCH_SLOTS`, `batch_decode_enabled`, `batch_decode_cap`, `ActiveBatchSlot`, `admit_batch_slot`, `finish_batch_slot`, `run_batch_wave`.
- Clean up obsolete `"até a IDXb"` references in `engine_thread.rs` (lines 21, 107, 562 — IDXb already exists in `k_index.rs`).
- Add a `//!` module doc at the top of `prefix_cache.rs` and `batch_rt.rs` (layer, allowed dependencies, tests).
- **Acceptance:** `engine_thread.rs` significantly smaller (~900–1,100 lines), `cargo check --release --workspace --tests` with **0 warnings / 0 errors**, `cargo test --release -p server --lib -- --skip ignored` **100% PASS**, no change of behavior or of the `server` crate's public API.

### `R2` — `DeviceCaps` & `KernelRegistry` (OCP base, no kernel change) — ✅ `347ce0f` (`DeviceCaps` + `MetalContext::caps()`), `MetalEngine::caps()` in `4c3290c`
- Add `engine/crates/backend/src/caps.rs` (`DeviceCaps`, `DeviceFamily::AppleM3`, single detection at open).
- Expose `caps(&self) -> &DeviceCaps` on `MetalContext` / `MetalEngine`.
- No behavior change; prepares the ground for `AppleM4`/`AppleM5`/`Cuda` variants.

### `R3` — Modularize `engine/crates/gpu/src/metal_engine.rs` (`3,704` lines) — ✅ `4c3290c`
- Split mechanically into `metal_engine/{mod,snapshot,prefill_api,forward}.rs` keeping the public API intact.
- Audit `legacy_indexer_prefill` and `EncodeMode::LegacySerial` (document what is still used by vision/tests).
- **Gate:** bit-exact `idxj_verify_identity` + A/B 1K/8K.

### `R4` — Modularize `engine/crates/gpu/src/prefill.rs` (`3,454` lines) — ✅ `22b661c`
- Split into `prefill/{mod,weights,pipeline,vision}.rs`.
- **Gate:** `v11b_fused`, `idxc_plan`, `idxj_verify_identity`.

### `R5` — Modularize `plan.rs` (`2,785`), `k_attn.rs` (`2,262`), `batch_engine.rs` (`2,093`) — ✅ `plan.rs` (`d8ef575`), `batch_engine.rs` (`eb3caad`), `blk_top.rs:19` typo (`d8ef575`) *(split of `k_attn.rs` optional)*
- Same criterion: ~800 lines per file, `//!` at the top, bit-identity guaranteed.
- Fix the typo `依赖` → `dependência` in `engine/crates/gpu/src/blk_top.rs:19`.

### `R6` — Architecture lints + opportunistic Typestate/Newtype — ✅ `arq3_arch_layers` **4/4 PASS** (updated to `src/plan/` in `d8ef575`; `PendingVerify` typestate and `Newtype`s kept opportunistic per ADR-006)
- Lightweight architecture test checking the layering rule (e.g. no `k_*.rs` imports `metal_engine`/`blk_*`/`verify`/`prefill`/`spec`/`plan`).
- `PendingVerify` typestate and `Newtype`s where new changes come up.

---

## 6. How to Add a New Backend (e.g. M4 / M5 / CUDA)

1. Add the variant to `DeviceFamily` (`backend/src/caps.rs`) and the corresponding Cargo feature.
2. Implement the backend context in `backend/src/<target>.rs` (dispatches, zero-copy/arena memory, command recording).
3. Add specialized kernels in `gpu/kernels/<target>/` and register them in the plan selection by `DeviceCaps`.
4. Prove **T0 / T1 / T2** parity against the `f64` CPU oracle (`model/`).
5. Validate with `scripts/bench_coding_agent.py` (8K/32K mixed) and `scripts/bench_greenfield_suite.py` (5 domains).
