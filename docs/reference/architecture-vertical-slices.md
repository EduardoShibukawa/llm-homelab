# Vertical Slice Architecture: does it make sense in llm-homelab?

Assessment of `engine/` on 2026-12-15 (commit `8a32120`).

## What it is

Vertical Slice Architecture (VSA), popularized by Jimmy Bogard, organizes code **by feature (use case)**, not by technical layer. Each slice brings together everything it needs: input, rules, validation, data access and tests. Each slice chooses its own approach.

The accepted cost is duplication: shared code is extracted only when the duplication hurts. The sources agree on when it does **not** fit:
- when the core of rules is heavily shared across features (then a domain model is worth it);
- when the features overlap a lot.

It shines with independent features and with teams developing in parallel without merge conflicts.

## The engine today

- **Crates by technical layer:** `loader` → `model` (CPU/f64 reference) → `backend` (Metal, recorder) → `gpu` (kernels `k_*`, blocks `blk_*`, plans, `spec`, `verify`) → `server`. Alongside sit `tokenizer` and `harness_io`.
- **A single feature:** generating tokens fast and correctly. Decode, prefill, MTP, verify and long context are stages of one and the same pipeline. They all share weights, KV cache, GDN state, kernels and plans.

## Verdict

**For the engine architecture: no.** It is the classic "shared core" case. No gain is independent:
- a verify improvement touches kernels, plan, state and MTP at the same time;
- bit-for-bit parity requires a single source of truth for each kernel.

Slicing by feature would duplicate kernels and state. That would be exactly the duplication that VSA accepts and that our parity gates forbid.

**The underlying idea, however, applies in two places:**

1. **Delivery is already vertical, and should stay that way.** The T-IDX slices (IDXg…IDXk) are delivery verticals: each one carries a metric end to end, from the kernel to the server, with its own gate. This already works; keep it.

2. **Files that are too large get in the way of parallel work.** The real pain VSA solves, "teams in parallel without conflict", shows up here as **file ownership**. Since Orca does not create worktrees in this project, workers share the directory. `verify.rs` (3,740 lines) and `spec.rs` (3,146) concentrate so many abstractions that two slices almost always need the same file and have to be serialized. Splitting them into cohesive modules (Google: "one file per abstraction, named after the main item") allows ownership per module:

   | Today | Proposed modules |
   |---|---|
   | `verify.rs` | `verify/kernels.rs` (MSL source, lines 1–2033), `verify/weights.rs` (`Verify*Weights`), `verify/state.rs` (`VerifyState`, build/execute), `verify/result.rs` |
   | `spec.rs` | `spec/math.rs` (acceptance, residual, sampling), `spec/policy.rs` (`TokenPolicy`, `SamplerTokenPolicy`), `spec/depth.rs` (`DepthController`), `spec/frspec.rs`, `spec/fast_mtp.rs` (`FastMtp`, `PlanPair`), `spec/engine.rs` (`SpecMetalEngine`, `spec_step`) |

   The split must be a mechanical move, with no logic change. Proof: `cargo test --workspace` plus the `idxj_verify_identity` hash being the same before and after. Do it in a window with no open slices, because it touches everyone's files.

3. **In `server` (optional, low value today).** The OpenAI routes, `thinking`, `toolcalls` and `detok` are already almost slices. If the server grows in endpoints, organizing by endpoint is natural.

## Recommendation

- Do not adopt VSA as the engine architecture.
- Adopt the modularization lesson: break `verify.rs` and `spec.rs` into cohesive modules in a dedicated mechanical slice, after IDXk, and start specifying ownership per module in the specs.

## Sources

- [Vertical Slice Architecture: concept and trade-offs (wiki)](https://aleburrascano.github.io/software-architecture-design/wiki/concepts/Vertical-Slice-Architecture)
- [Vertical Slice Architecture: a balanced evaluation (DEV)](https://dev.to/arthus15/vertical-slice-architecture-a-balanced-evaluation-1i3f)
- [When to choose VSA over layered architecture (Milan Jovanović)](https://milanjovanovic.tech/blog/when-to-choose-vertical-slice-architecture.md)
- [VSA folder structure from 5 to 50+ features (Milan Jovanović)](https://milanjovanovic.tech/blog/vertical-slice-project-structure-dotnet)
- [Structuring a Rust backend: feature-based architecture (Rust forum)](https://users.rust-lang.org/t/structuring-a-rust-backend-feature-based-architecture-that-scales/137452)
- [Google Rust Style Guide (crate and module structure)](https://google.github.io/styleguide/rustguide.html)
