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
| [INTENT.md](INTENT.md) | **Intent do owner** — direção, prioridade e não-objetivos; toda rotina e tarefa lê primeiro | Direção atual |
| [PLANO_ENGINE.md](PLANO_ENGINE.md) | **Master Plan: Inference Engine Próprio** — arquitetura global, phases, trade-offs (Zig/Rust + Metal), mitigação de riscos | Roadmap Geral |
| [vision/MVP.md](vision/MVP.md) | **Visão MVP** — inferência básica Qwen4-35B-A3B no Apple Silicon com correção numérica e baseline neutro | ≥ 40 tok/s decode |
| [vision/V1.md](vision/V1.md) | **Visão V1** — speculative decoding, KV cache otimizado, suporte a tools | ≥ MTPLX (ε = 5%) |
| [vision/FINAL.md](vision/FINAL.md) | **Visão Final** — engine open-source de máxima performance, documentação de referência | ≥ 130 tok/s (stretch) |

---

### 2. Architectural Decision Records (ADRs)
Captures immutable architectural decisions, rationale, rejected options, and consequences.

| Document | Status | Scope |
|---|---|---|
| [ADRs/001-stack-choice.md](ADRs/001-stack-choice.md) | Proposed (Opus 5.5 validated) | Análise de stack base: MTPLX vs. oMLX vs. Strata |
| [ADRs/002-language-choice.md](ADRs/002-language-choice.md) | Accepted | Escolha de linguagem: Rust (Zig descartado; rota mlx-c como hipótese) |
| [ADRs/003-rota-gpu-mvp.md](ADRs/003-rota-gpu-mvp.md) | Accepted | Modo CPU de produção e rota GPU para o MVP |
| [ADRs/004-metal-backend.md](ADRs/004-metal-backend.md) | Accepted | Backend Metal direto em Rust com pack realinhado e no-copy |
| [ADRs/005-mtp-speculative.md](ADRs/005-mtp-speculative.md) | Accepted | Decodificação especulativa MTP com verify e rollback |
| [ADRs/006-engine-layered-runtime.md](ADRs/006-engine-layered-runtime.md) | Proposed | Engine como runtime de inferência em camadas |

---

### 3. Architecturally Significant Requirements (ASRs)
Non-functional requirements, tolerances, SLAs, and numerical correctness standards.

| Document | Scope | Key Thresholds |
|---|---|---|
| [ASRs/ASR-001-performance.md](ASRs/ASR-001-performance.md) | Performance Requirements | MVP: ≥ 40 tok/s; V1: ≥ MTPLX (ε = 5% frio); Prefill: TTFT 0,88/7,07/35,6 s |
| [ASRs/ASR-002-numerical-correctness.md](ASRs/ASR-002-numerical-correctness.md) | Numerical Correctness | Paridade com MTPLX (sem fusões): $L_\infty \le 10^{-4}$ (GDN) / $10^{-3}$ (MoE) |

---

### 4. Product Requirements Documents (PRDs)
Functional feature specifications and model behavioral parameters.

| Document | Feature | Focus Area |
|---|---|---|
| [PRDs/PRD-001-sampling.md](PRDs/PRD-001-sampling.md) | Sampling Controls | Temperatura, top-p, top-k, min-p, repetition penalty, seed determinístico |
| [PRDs/PRD-002-thinking-budget.md](PRDs/PRD-002-thinking-budget.md) | Thinking Budget | Raciocínio dinâmico: convenção de mercado como teto (`thinking_budget`), comportamento no LiveBench |
| [PRDs/PRD-003-expert-routing.md](PRDs/PRD-003-expert-routing.md) | Expert Routing | Top-8 experts por token (de 256 totais), `norm_topk_prob=True` |
| [PRDs/PRD-004-context-attention.md](PRDs/PRD-004-context-attention.md) | Context Attention | QSA (Qwen Sparse Attention) com `indexer_budget=2048` e atenção densa $\le 2048$ tokens |

---

### 5. Technical Specifications (Specs)
Detailed implementation designs, interface contracts, and topological models.

| Document | Domain | Key Details |
|---|---|---|
| [specs/SPEC-001-api.md](specs/SPEC-001-api.md) | API Compatibility | Endpoints OpenAI-compatible (`/v1/chat/completions`, `/v1/models`, SSE stream) |
| [specs/SPEC-002-hybrid-state.md](specs/SPEC-002-hybrid-state.md) | Model Topology | Estrutura de estado híbrido: GDN (30 camadas), QSA (10 camadas), PLE e HC |
| [specs/SPEC-003-context-long-and-perf.md](specs/SPEC-003-context-long-and-perf.md) | Long Context & Perf | SPEC-003: Contexto Longo (32K) e Performance para Alcançar Velocidade do MTPLX |
| [specs/2026-12-22-cuda-backend-colab-validation-spec.md](specs/2026-12-22-cuda-backend-colab-validation-spec.md) | Backend CUDA e validação no Colab grátis | status: accepted |
| [specs/2026-12-21-8x8k-admission-proposal.md](specs/2026-12-21-8x8k-admission-proposal.md) | Proposta — 8x8k trava (0-tok wave 181s, queue=10 active=0) | status: sem frontmatter |
| [specs/2026-12-21-choro-interleaved-prefill-spec.md](specs/2026-12-21-choro-interleaved-prefill-spec.md) | Chunked-Prefill Interleaved no BatchEngine | status: draft |
| [specs/2026-12-21-choro-observability-self-tuning-spec.md](specs/2026-12-21-choro-observability-self-tuning-spec.md) | Observabilidade, Debug e Auto-ajuste — loop fechado de batch | status: draft |
| [specs/2026-12-21-choro-radix-prefix-cache-spec.md](specs/2026-12-21-choro-radix-prefix-cache-spec.md) | RadixAttention sobre PrefixCache + paged_kv | status: draft |
| [specs/2026-12-21-choro-reasoner-grammar-spec.md](specs/2026-12-21-choro-reasoner-grammar-spec.md) | Constrained Decoding Ciente de <think> (reasoner_grammar_backend) | status: draft |
| [specs/2026-12-21-choro-repo-split-and-readme-plan.md](specs/2026-12-21-choro-repo-split-and-readme-plan.md) | Plano — Split do Repo `choro` & README Open-Source Educacional | status: draft |
| [specs/2026-12-21-coding-agent-optimization-plan.md](specs/2026-12-21-coding-agent-optimization-plan.md) | Plano & Spec — Otimizações para Agente de Codificação Real (`llm-homelab`) | status: sem frontmatter |
| [specs/2026-12-21-extensible-engine-refactor-spec.md](specs/2026-12-21-extensible-engine-refactor-spec.md) | Refatoração Extensível do Engine — Modularização, OCP Multi-Hardware & Design Patterns | status: completed |
| [specs/2026-12-21-gpu-topk-sampling-spec.md](specs/2026-12-21-gpu-topk-sampling-spec.md) | Spec — S8: GPU Top-K Sampling para Decode Especulativo Não-Greedy (`T > 0`) | status: sem frontmatter |
| [specs/2026-12-21-llmh-dashboard-ui-spec.md](specs/2026-12-21-llmh-dashboard-ui-spec.md) | llm-homelab Dashboard UI — MVP, V1, V2 | status: approved |
| [specs/2026-12-21-palco-multistack-ab-spec.md](specs/2026-12-21-palco-multistack-ab-spec.md) | Spec/Intent — Palco Multi-stack A/B (TS referência + LiveView + Slint) | status: sem frontmatter |
| [specs/2026-12-21-palco-ui-judge-rubric.md](specs/2026-12-21-palco-ui-judge-rubric.md) | Rubrica de Judge — Palco UI (por milestone) | status: sem frontmatter |
| [specs/2026-12-21-palco-ui-v3-spec.md](specs/2026-12-21-palco-ui-v3-spec.md) | Palco UI V3 — dashboard educativa, realtime, orientada a debug | status: draft |
| [specs/agentsview-improvement-specs.md](specs/agentsview-improvement-specs.md) | Subagent Work Specs | Especificações de implementação modular (SPEC-A9, SPEC-A10, SPEC-A11) |

---

### 6. Tasks & Execution Tracking
Actionable work breakdown, verification steps, and task prerequisites.

| Document | Task ID | Purpose & Pre-requisites |
|---|---|---|
| [tasks/TASK-000-harness.md](tasks/TASK-000-harness.md) | TASK-000 | Harness de Paridade — instrumentação de MTPLX, verificação de determinismo e hooks por camada |
| [tasks/TASK-001-baseline.md](tasks/TASK-001-baseline.md) | TASK-001 | Baseline (Fase 0) — carga do Qwen4-35B-A3B e primeira inferência verificada |
| [agentsview-improvement-actions.md](agentsview-improvement-actions.md) | Planning Artifact | Matriz de ações de melhoria do AgentsView priorizadas (P0 a P3) |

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
- [audit/HISTORY.md](audit/HISTORY.md) — Daily repo audits: one report per round in `audit/YYYY-MM-DD.md`, the six scores of every round in the history; latest [audit/2026-12-22.md](audit/2026-12-22.md)
- [reviews/2026-12-22-repo-audit.md](reviews/2026-12-22-repo-audit.md) — Auditoria do repositório (notas 0–10 por dimensão, evidências e sugestões)
- [reviews/2026-12-09-validacao-plano-engine.md](reviews/2026-12-09-validacao-plano-engine.md) — Validação v1
- [reviews/2026-12-09-validacao-plano-engine-v2.md](reviews/2026-12-09-validacao-plano-engine-v2.md) — Validação v2
- [reviews/2026-12-09-validacao-plano-engine-v3.md](reviews/2026-12-09-validacao-plano-engine-v3.md) — Validação v3
- [reviews/2026-12-09-validacao-plano-engine-v4.md](reviews/2026-12-09-validacao-plano-engine-v4.md) — Validação v4
- [reviews/2026-12-10-validacao-plano-engine-v5.md](reviews/2026-12-10-validacao-plano-engine-v5.md) — Validação v5
- [reviews/2026-12-10-validacao-plano-engine-v5-conferencia.md](reviews/2026-12-10-validacao-plano-engine-v5-conferencia.md) — Conferência v5
- [reviews/2026-12-10-validacao-plano-engine-v6.md](reviews/2026-12-10-validacao-plano-engine-v6.md) — Validação v6
- [reviews/2026-12-10-validacao-plano-engine-v7.md](reviews/2026-12-10-validacao-plano-engine-v7.md) — Validação v7
- [reviews/2026-12-10-validacao-plano-engine-v8.md](reviews/2026-12-10-validacao-plano-engine-v8.md) — Validação v8
- [reviews/2026-12-10-validacao-plano-engine-v9.md](reviews/2026-12-10-validacao-plano-engine-v9.md) — Validação v9
- [reviews/2026-12-10-validacao-plano-engine-v10.md](reviews/2026-12-10-validacao-plano-engine-v10.md) — Validação v10
- [reviews/2026-12-10-validacao-plano-engine-v11.md](reviews/2026-12-10-validacao-plano-engine-v11.md) — Validação v11
- [reviews/2026-12-10-validacao-plano-engine-v12.md](reviews/2026-12-10-validacao-plano-engine-v12.md) — Validação v12

#### Historical Environment Audits
Audits of local service claims and agent reproducibility:
- [analise-thread-original.md](analise-thread-original.md) — Análise consolidada produzida pelo ornith-1.5:35b (2026-11-18, preservada para auditoria)
- [auditoria-local.md](auditoria-local.md) — Verificação empírica de 8 afirmações contra o host e serviços locais
- [auditoria-qwen38.md](auditoria-qwen38.md) — Auditoria cruzada de integridade sobre `analise-thread-original.md`
- [avaliacao-analise-local.md](avaliacao-analise-local.md) — Meta-avaliação do auditor contra serviços reais

---

### 8. Benchmarks & Empirical Performance
Empirical measurement reports, benchmarking protocols, and raw telemetry datasets.

#### Protocols & Reports
- [benchmarks/CHECKLIST.md](benchmarks/CHECKLIST.md) — Protocolo rigoroso de medição (alimentação na tomada, cooldown térmico, isolamento do session-bank)
- [benchmarks/2026-12-10-decode-referencia.md](benchmarks/2026-12-10-decode-referencia.md) — Relatório de baseline MTPLX frio com medições de tok/s e TTFT
- [benchmarks/2026-12-10-decode-preliminar.md](benchmarks/2026-12-10-decode-preliminar.md) — Medição preliminar v2 com servidor quente
- [benchmarks/2026-12-10-effort-check.md](benchmarks/2026-12-10-effort-check.md) — Validação de propagação e mapeamento de `--thinking` effort
- [benchmarks/2026-12-10-ninfer-revisao-viabilidade.md](benchmarks/2026-12-10-ninfer-revisao-viabilidade.md) — Análise de viabilidade do `ninfer` como braço de referência alternativo
- [benchmarks/2026-12-22-qwen4-t4-references-and-research.md](benchmarks/2026-12-22-qwen4-t4-references-and-research.md) — Qwen4 on a free Colab T4: published numbers, reference engines and research (input to LH-I002)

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
- [inkling-2-mini.md](inkling-2-mini.md) — Validação local do modelo Inkling 2 Mini (Ollama, thinking mechanism, prompt format)
- [ncm-modelos.md](ncm-modelos.md) — Pesquisa de viabilidade de Next-Concept Modeling (NCM) no homelab
- [weight-space-programming.md](weight-space-programming.md) — Análise de Weight-Space Programming e conexão com homelab
- [experimento-lora-pi.md](experimento-lora-pi.md) — Experimento de fine-tuning LoRA validado dentro do harness Pi

#### Local Environment & Tooling Setups
- [local-smoke.md](local-smoke.md) — Verificação de prontidão e status de smoke test local
- [ci-self-hosted-runner.md](ci-self-hosted-runner.md) — Runner self-hosted do GitHub no Mac para os testes de engine e GPU em PRs
- [model-matrix-by-archetype.md](model-matrix-by-archetype.md) — Matriz de alocação de modelos por archetype de agente (SPEC-A11)
- [modelos-locais-t3-orca.md](modelos-locais-t3-orca.md) — Planejamento e decisões de runtime de modelos locais para T3 e Orca
- [orca-local-models.md](orca-local-models.md) — Execução validada de modelos locais com o agente Orca
- [t3-local-models.md](t3-local-models.md) — Validação ponta a ponta de modelos locais na interface T3 Code

#### Telemetry & Observability
- [agentsview-metrics-analysis.md](agentsview-metrics-analysis.md) — Panorama analítico de métricas do AgentsView (janela de 90 dias)
- [agentsview-metrics-deep-analysis.md](agentsview-metrics-deep-analysis.md) — Análise acionável de fricção acumulada e padrões de uso

#### Engineering References (Metal, Rust & Zig)
- [reference/anti-slop-and-architecture-references.md](reference/anti-slop-and-architecture-references.md) — Diretrizes anti-slop, princípios de sistemas (TigerStyle, Ousterhout, Parse Don't Validate) e referências de GPU/inferência (Horace He, llama.cpp, vLLM)
- [reference/metal-msl-apple-silicon-perf.md](reference/metal-msl-apple-silicon-perf.md) — Metal/MSL performance best practices no Apple Silicon (M3 Max, GEMV 4-bit, simdgroup, zero-copy)
- [reference/rust-objc2-metal-architecture.md](reference/rust-objc2-metal-architecture.md) — Arquitetura Rust + objc2-metal + tokio + memmap2 (FFI seguro, lifetimes, worker thread dedicado)
- [reference/zig-metal-spike-notes.md](reference/zig-metal-spike-notes.md) — Notas de implementação do spike Zig + zig-objc + xcrun metal (alocadores, objc_msgSend, threads + kqueue)

---

## Documentation Conventions

When adding or updating documents in `docs/`:

1. **Traceability**: Every Task must trace back to a Spec or PRD; every Spec must trace back to an ASR or PRD; every ASR/PRD must trace back to Vision.
2. **Immutability of Audit Artifacts**: Documents designated as historical audit evidence (such as `analise-thread-original.md`) must not be edited.
3. **Link Preservation**: Do not relocate files that have existing references in benchmark scripts, harness tools, or active handoff documents.
4. **Benchmark Verification**: Any performance statement must be backed by a timestamped JSON dataset in `docs/benchmarks/` conforming to `docs/benchmarks/CHECKLIST.md`.
