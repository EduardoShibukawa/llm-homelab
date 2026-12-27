---
id: OKF-INDEX
title: "Knowledge Base & Architecture Documentation (OKF)"
type: index
status: active
layer: "Catalog by OKF Layers"
updated: 2026-12-22
---

# Knowledge Base & Architecture Documentation (OKF)

This repository follows the **Open Knowledge Framework (OKF)** for structured, traceable, and evidence-backed engineering documentation. Knowledge flows downstream from intent to execution and validates upstream via empirical gates:

```mermaid
flowchart TD
    V[1. Vision & Master Plan] --> ADR[2. ADRs - Architecture Decisions]
    V --> ASR[3. ASRs - Architectural Requirements]
    ADR --> PRD[4. PRDs - Product Capabilities]
    ASR --> PRD
    PRD --> SPEC[5. Technical Specs]
    SPEC --> TASK[6. Tasks & Execution]
    TASK --> BENCH[7. Benchmarks & Validation]
    BENCH --> REV[8. Reviews & Audits]
    BENCH --> LEARN[9. Learnings & Post-Mortems]
```

---

## Catalog by OKF Layers

### 1. Vision & Master Architecture
Defines the north star, evolutionary milestones, success criteria, and engineering roadmap.

| Document | Description | Target / Milestone |
|---|---|---|
| [INTENT.md](INTENT.md) | **Owner's intent** — direction, priority and non-goals; every routine and task reads it first | Current direction |
| [PLANO_ENGINE.md](PLANO_ENGINE.md) | **Master Plan: Our Own Inference Engine** — overall architecture, phases, trade-offs (Zig/Rust + Metal), risk mitigation | General roadmap |
| [vision/MVP.md](vision/MVP.md) | **MVP Vision** — basic Qwen4-35B-A3B inference on Apple Silicon with numerical correctness and a neutral baseline | ≥ 40 tok/s decode |
| [vision/V1.md](vision/V1.md) | **V1 Vision** — speculative decoding, optimized KV cache, tool support | ≥ MTPLX (ε = 5%) |
| [vision/FINAL.md](vision/FINAL.md) | **Final Vision** — maximum-performance open-source engine, reference documentation | ≥ 130 tok/s (stretch) |

---

### 2. Architectural Decision Records (ADRs)
Captures immutable architectural decisions, rationale, rejected options, and consequences.

| Document | Status | Scope |
|---|---|---|
| [ADRs/001-stack-choice.md](ADRs/001-stack-choice.md) | Proposed (Opus 5.5 validated) | Base stack analysis: MTPLX vs. oMLX vs. Strata |
| [ADRs/002-language-choice.md](ADRs/002-language-choice.md) | Accepted | Language choice: Rust (Zig dropped; mlx-c route as a hypothesis) |
| [ADRs/003-rota-gpu-mvp.md](ADRs/003-rota-gpu-mvp.md) | Accepted | Production CPU mode and GPU route for the MVP |
| [ADRs/004-metal-backend.md](ADRs/004-metal-backend.md) | Accepted | Direct Metal backend in Rust with a realigned, no-copy pack |
| [ADRs/005-mtp-speculative.md](ADRs/005-mtp-speculative.md) | Accepted | MTP speculative decoding with verify and rollback |
| [ADRs/006-engine-layered-runtime.md](ADRs/006-engine-layered-runtime.md) | Proposed | Engine as a layered inference runtime |
| [ADRs/007-cuda-engine-boundary.md](ADRs/007-cuda-engine-boundary.md) | Proposed | Where the CUDA engine plugs in (LH-I002) |

---

### 3. Architecturally Significant Requirements (ASRs)
Non-functional requirements, tolerances, SLAs, and numerical correctness standards.

| Document | Scope | Key Thresholds |
|---|---|---|
| [ASRs/ASR-001-performance.md](ASRs/ASR-001-performance.md) | Performance Requirements | MVP: ≥ 40 tok/s; V1: ≥ MTPLX (ε = 5% cold); Prefill: TTFT 0.88/7.07/35.6 s |
| [ASRs/ASR-002-numerical-correctness.md](ASRs/ASR-002-numerical-correctness.md) | Numerical Correctness | Parity with MTPLX (no fusions): $L_\infty \le 10^{-4}$ (GDN) / $10^{-3}$ (MoE) |

---

### 4. Product Requirements Documents (PRDs)
Functional feature specifications and model behavioral parameters.

| Document | Feature | Focus Area |
|---|---|---|
| [PRDs/PRD-001-sampling.md](PRDs/PRD-001-sampling.md) | Sampling Controls | Temperature, top-p, top-k, min-p, repetition penalty, deterministic seed |
| [PRDs/PRD-002-thinking-budget.md](PRDs/PRD-002-thinking-budget.md) | Thinking Budget | Dynamic reasoning: market convention as a ceiling (`thinking_budget`), behaviour on LiveBench |
| [PRDs/PRD-003-expert-routing.md](PRDs/PRD-003-expert-routing.md) | Expert Routing | Top-8 experts per token (out of 256), `norm_topk_prob=True` |
| [PRDs/PRD-004-context-attention.md](PRDs/PRD-004-context-attention.md) | Context Attention | QSA (Qwen Sparse Attention) with `indexer_budget=2048` and dense attention $\le 2048$ tokens |

---

### 5. Technical Specifications (Specs)
Detailed implementation designs, interface contracts, and topological models.

| Document | Domain | Key Details |
|---|---|---|
| [specs/SPEC-001-api.md](specs/SPEC-001-api.md) | API Compatibility | OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`, SSE stream) |
| [specs/SPEC-002-hybrid-state.md](specs/SPEC-002-hybrid-state.md) | Model Topology | Hybrid state structure: GDN (30 layers), QSA (10 layers), PLE and HC |
| [specs/SPEC-003-context-long-and-perf.md](specs/SPEC-003-context-long-and-perf.md) | Long Context & Perf | SPEC-003: Long Context (32K) and Performance to Reach MTPLX Speed |
| [specs/2026-12-22-cuda-backend-colab-validation-spec.md](specs/2026-12-22-cuda-backend-colab-validation-spec.md) | CUDA backend and validation on free Colab | status: accepted |
| [specs/2026-12-21-8x8k-admission-proposal.md](specs/2026-12-21-8x8k-admission-proposal.md) | Proposal — 8x8k hangs (0-tok wave 181s, queue=10 active=0) | status: no frontmatter |
| [specs/2026-12-21-choro-interleaved-prefill-spec.md](specs/2026-12-21-choro-interleaved-prefill-spec.md) | Interleaved Chunked-Prefill in BatchEngine | status: draft |
| [specs/2026-12-21-choro-observability-self-tuning-spec.md](specs/2026-12-21-choro-observability-self-tuning-spec.md) | Observability, Debug and Self-tuning — closed batch loop | status: draft |
| [specs/2026-12-21-choro-radix-prefix-cache-spec.md](specs/2026-12-21-choro-radix-prefix-cache-spec.md) | RadixAttention over PrefixCache + paged_kv | status: draft |
| [specs/2026-12-21-choro-reasoner-grammar-spec.md](specs/2026-12-21-choro-reasoner-grammar-spec.md) | <think>-aware Constrained Decoding (reasoner_grammar_backend) | status: draft |
| [specs/2026-12-21-choro-repo-split-and-readme-plan.md](specs/2026-12-21-choro-repo-split-and-readme-plan.md) | Plan — `choro` Repo Split & Educational Open-Source README | status: draft |
| [specs/2026-12-21-coding-agent-optimization-plan.md](specs/2026-12-21-coding-agent-optimization-plan.md) | Plan & Spec — Optimizations for a Real Coding Agent (`llm-homelab`) | status: no frontmatter |
| [specs/2026-12-21-extensible-engine-refactor-spec.md](specs/2026-12-21-extensible-engine-refactor-spec.md) | Extensible Engine Refactor — Modularization, Multi-Hardware OCP & Design Patterns | status: completed |
| [specs/2026-12-21-gpu-topk-sampling-spec.md](specs/2026-12-21-gpu-topk-sampling-spec.md) | Spec — S8: GPU Top-K Sampling for Non-Greedy Speculative Decode (`T > 0`) | status: no frontmatter |
| [specs/2026-12-21-llmh-dashboard-ui-spec.md](specs/2026-12-21-llmh-dashboard-ui-spec.md) | llm-homelab Dashboard UI — MVP, V1, V2 | status: approved |
| [specs/2026-12-21-palco-multistack-ab-spec.md](specs/2026-12-21-palco-multistack-ab-spec.md) | Spec/Intent — Palco Multi-stack A/B (reference TS + LiveView + Slint) | status: no frontmatter |
| [specs/2026-12-21-palco-ui-judge-rubric.md](specs/2026-12-21-palco-ui-judge-rubric.md) | Judge Rubric — Palco UI (per milestone) | status: no frontmatter |
| [specs/2026-12-21-palco-ui-v3-spec.md](specs/2026-12-21-palco-ui-v3-spec.md) | Palco UI V3 — educational, realtime, debug-oriented dashboard | status: draft |
| [specs/agentsview-improvement-specs.md](specs/agentsview-improvement-specs.md) | Subagent Work Specs | Modular implementation specs (SPEC-A9, SPEC-A10, SPEC-A11) |

---

### 6. Tasks & Execution Tracking
Actionable work breakdown, verification steps, and task prerequisites.

| Document | Task ID | Purpose & Pre-requisites |
|---|---|---|
| [tasks/TASK-000-harness.md](tasks/TASK-000-harness.md) | TASK-000 | Parity Harness — MTPLX instrumentation, determinism checks and per-layer hooks |
| [tasks/TASK-001-baseline.md](tasks/TASK-001-baseline.md) | TASK-001 | Baseline (Phase 0) — loading Qwen4-35B-A3B and the first verified inference |
| [agentsview-improvement-actions.md](agentsview-improvement-actions.md) | Planning Artifact | Prioritized AgentsView improvement action matrix (P0 to P3) |

---

### 6b. Work queue
- [../intents/README.md](../intents/README.md) — the repo's work queue: INTENT, SPEC and DRAFT aligned with the owner; only a SPEC the owner approved runs (format and executor in agent-harness).

---

### 7. Reviews, Audits & Model Validations
Rigorous validation gates, peer review cycles, and factual verification records.

#### PR Review Rubric
- [review/RUBRIC.md](review/RUBRIC.md) — Review rubric v3 for the daily audit and PR review, with a reference for each criterion; the full review goes to the PR artifacts, a short record per PR to `reviews/YYYY-MM-DD-pr-<n>.md`.

#### Engine Plan Validation Cycles (Opus & Validators)
Iterative audits validating consistency across PLANO_ENGINE, ADRs, ASRs, PRDs, and Specs:
- [audit/HISTORY.md](audit/HISTORY.md) — Daily repo audits: one report per round in `audit/YYYY-MM-DD.md`, the six scores of every round in the history; latest [audit/2026-12-25.md](audit/2026-12-25.md)
- [reviews/2026-12-22-repo-audit.md](reviews/2026-12-22-repo-audit.md) — Repository audit (0–10 scores per dimension, evidence and suggestions)
- [reviews/2026-12-09-validacao-plano-engine.md](reviews/2026-12-09-validacao-plano-engine.md) — Validation v1
- [reviews/2026-12-09-validacao-plano-engine-v2.md](reviews/2026-12-09-validacao-plano-engine-v2.md) — Validation v2
- [reviews/2026-12-09-validacao-plano-engine-v3.md](reviews/2026-12-09-validacao-plano-engine-v3.md) — Validation v3
- [reviews/2026-12-09-validacao-plano-engine-v4.md](reviews/2026-12-09-validacao-plano-engine-v4.md) — Validation v4
- [reviews/2026-12-10-validacao-plano-engine-v5.md](reviews/2026-12-10-validacao-plano-engine-v5.md) — Validation v5
- [reviews/2026-12-10-validacao-plano-engine-v5-conferencia.md](reviews/2026-12-10-validacao-plano-engine-v5-conferencia.md) — Validation v5 cross-check
- [reviews/2026-12-10-validacao-plano-engine-v6.md](reviews/2026-12-10-validacao-plano-engine-v6.md) — Validation v6
- [reviews/2026-12-10-validacao-plano-engine-v7.md](reviews/2026-12-10-validacao-plano-engine-v7.md) — Validation v7
- [reviews/2026-12-10-validacao-plano-engine-v8.md](reviews/2026-12-10-validacao-plano-engine-v8.md) — Validation v8
- [reviews/2026-12-10-validacao-plano-engine-v9.md](reviews/2026-12-10-validacao-plano-engine-v9.md) — Validation v9
- [reviews/2026-12-10-validacao-plano-engine-v10.md](reviews/2026-12-10-validacao-plano-engine-v10.md) — Validation v10
- [reviews/2026-12-10-validacao-plano-engine-v11.md](reviews/2026-12-10-validacao-plano-engine-v11.md) — Validation v11
- [reviews/2026-12-10-validacao-plano-engine-v12.md](reviews/2026-12-10-validacao-plano-engine-v12.md) — Validation v12

#### Historical Environment Audits
Audits of local service claims and agent reproducibility:
- [analise-thread-original.md](analise-thread-original.md) — Consolidated analysis produced by ornith-1.5:35b (2026-11-18, kept for audit)
- [auditoria-local.md](auditoria-local.md) — Empirical check of 8 claims against the host and local services
- [auditoria-qwen38.md](auditoria-qwen38.md) — Cross integrity audit of `analise-thread-original.md`
- [avaliacao-analise-local.md](avaliacao-analise-local.md) — Meta-evaluation of the auditor against real services

---

### 8. Benchmarks & Empirical Performance
Empirical measurement reports, benchmarking protocols, and raw telemetry datasets.

#### Protocols & Reports
- [benchmarks/CHECKLIST.md](benchmarks/CHECKLIST.md) — Strict measurement protocol (AC power, thermal cooldown, session-bank isolation)
- [benchmarks/2026-12-10-decode-referencia.md](benchmarks/2026-12-10-decode-referencia.md) — Cold MTPLX baseline report with tok/s and TTFT measurements
- [benchmarks/2026-12-10-decode-preliminar.md](benchmarks/2026-12-10-decode-preliminar.md) — Preliminary v2 measurement with a warm server
- [benchmarks/2026-12-10-effort-check.md](benchmarks/2026-12-10-effort-check.md) — Validation of `--thinking` effort propagation and mapping
- [benchmarks/2026-12-10-ninfer-revisao-viabilidade.md](benchmarks/2026-12-10-ninfer-revisao-viabilidade.md) — Feasibility analysis of `ninfer` as an alternative reference arm
- [benchmarks/2026-12-22-qwen4-t4-references-and-research.md](benchmarks/2026-12-22-qwen4-t4-references-and-research.md) — Qwen4 on a free Colab T4: published numbers, reference engines and research (input to LH-I002)
- [benchmarks/2026-12-26-autoresearch-calibration.md](benchmarks/2026-12-26-autoresearch-calibration.md) — Autoresearch kernel loop calibration (`LH-I003-S01`): A/A noise floor, GPU clock and thermal readings, rebuild/gate timings, `iteration_budget_s`, and 4–15 KB target list
- [benchmarks/2026-12-26-autoresearch-s03-report.md](benchmarks/2026-12-26-autoresearch-s03-report.md) — Autoresearch local Qwen4 proposer run (`LH-I003-S03`): 12-row ledger (`52028116513`), local proposer telemetry (`88.17 tok/s`), and independent audit findings motivating `LH-I003-S04`
- [benchmarks/2026-12-27-autoresearch-s04-report.md](benchmarks/2026-12-27-autoresearch-s04-report.md) — Autoresearch hotspots & 2-stage funnel (`LH-I003-S04`): `verify.metal` 8-file split, GPU-ts A/A calibration (`0.413%` max clock-matched diff), `wide_qmv.metal` campaign (`52042259906`, 25m33s, 1 `KEEP` confirmed `5/5 +1.269%` micro-bench / rejected `-1.45%` end-to-end)

#### Raw Execution Telemetry (JSON)
- [benchmarks/decode_bench_20261210T094156Z_referencia-mtplx.json](benchmarks/decode_bench_20261210T094156Z_referencia-mtplx.json)
- [benchmarks/decode_bench_20261210T095559Z_referencia-mtplx.json](benchmarks/decode_bench_20261210T095559Z_referencia-mtplx.json)
- [benchmarks/decode_bench_20261210T100933Z_referencia-mtplx-s3.json](benchmarks/decode_bench_20261210T100933Z_referencia-mtplx-s3.json)
- [benchmarks/decode_bench_20261210T102219Z_decode-pós-cooldown.json](benchmarks/decode_bench_20261210T102219Z_decode-pós-cooldown.json)
- [benchmarks/decode_bench_20261210T102554Z_decode-thinking-high.json](benchmarks/decode_bench_20261210T102554Z_decode-thinking-high.json)
- [benchmarks/decode_bench_20261210T045143Z_preliminar-v2-servidor-quente.json](benchmarks/decode_bench_20261210T045143Z_preliminar-v2-servidor-quente.json)
- [benchmarks/effort_check_20261210T101248Z_mtplx-v12.json](benchmarks/effort_check_20261210T101248Z_mtplx-v12.json)

---

### 9. Learnings & Post-Mortems
Directory: [`learnings/README.md`](learnings/README.md)

*Reserved for post-mortems, failure retrospectives, and engineering takeaways once TASK-000 forward passes and Phase −1 spikes are completed.*

---

### 10. Research, Explorations & Tooling References
Architecture explorations, literature reviews, telemetry analysis, and local host configurations.

#### Exploratory Research
- [inkling-2-mini.md](inkling-2-mini.md) — Local validation of the Inkling 2 Mini model (Ollama, thinking mechanism, prompt format)
- [ncm-modelos.md](ncm-modelos.md) — Feasibility research on Next-Concept Modeling (NCM) in the homelab
- [weight-space-programming.md](weight-space-programming.md) — Weight-Space Programming analysis and its link to the homelab
- [experimento-lora-pi.md](experimento-lora-pi.md) — LoRA fine-tuning experiment validated inside the Pi harness

#### Local Environment & Tooling Setups
- [local-smoke.md](local-smoke.md) — Readiness check and local smoke test status
- [ci-self-hosted-runner.md](ci-self-hosted-runner.md) — Self-hosted GitHub runner on the Mac for engine and GPU tests on PRs
- [model-matrix-by-archetype.md](model-matrix-by-archetype.md) — Model allocation matrix per agent archetype (SPEC-A11)
- [modelos-locais-t3-orca.md](modelos-locais-t3-orca.md) — Planning and runtime decisions for local models in T3 and Orca
- [orca-local-models.md](orca-local-models.md) — Validated run of local models with the Orca agent
- [t3-local-models.md](t3-local-models.md) — End-to-end validation of local models in the T3 Code interface

#### Telemetry & Observability
- [agentsview-metrics-analysis.md](agentsview-metrics-analysis.md) — Analytical overview of AgentsView metrics (90-day window)
- [agentsview-metrics-deep-analysis.md](agentsview-metrics-deep-analysis.md) — Actionable analysis of accumulated friction and usage patterns

#### Engineering References (Metal, Rust & Zig)
- [reference/anti-slop-and-architecture-references.md](reference/anti-slop-and-architecture-references.md) — Anti-slop guidelines, systems principles (TigerStyle, Ousterhout, Parse Don't Validate) and GPU/inference references (Horace He, llama.cpp, vLLM)
- [reference/metal-msl-apple-silicon-perf.md](reference/metal-msl-apple-silicon-perf.md) — Metal/MSL performance best practices on Apple Silicon (M3 Max, 4-bit GEMV, simdgroup, zero-copy)
- [reference/rust-objc2-metal-architecture.md](reference/rust-objc2-metal-architecture.md) — Rust + objc2-metal + tokio + memmap2 architecture (safe FFI, lifetimes, dedicated worker thread)
- [reference/zig-metal-spike-notes.md](reference/zig-metal-spike-notes.md) — Implementation notes from the Zig + zig-objc + xcrun metal spike (allocators, objc_msgSend, threads + kqueue)

---

## Documentation Conventions

When adding or updating documents in `docs/`:

1. **Traceability**: Every Task must trace back to a Spec or PRD; every Spec must trace back to an ASR or PRD; every ASR/PRD must trace back to Vision.
2. **Immutability of Audit Artifacts**: Documents designated as historical audit evidence (such as `analise-thread-original.md`) must not be edited.
3. **Link Preservation**: Do not relocate files that have existing references in benchmark scripts, harness tools, or active handoff documents.
4. **Benchmark Verification**: Any performance statement must be backed by a timestamped JSON dataset in `docs/benchmarks/` conforming to `docs/benchmarks/CHECKLIST.md`.
