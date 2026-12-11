---
id: PLANO-ENGINE
title: "Plano: Inference Engine Próprio (Rust + Metal)"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-10
---

# Plano: Inference Engine Próprio (Rust + Metal)

## Visão

Criar um inference engine open-source para Apple Silicon (M-series), otimizado para
modelos de linguagem grandes (MoE), aprendendo com MTPLX e oMLX, documentando
cada decisão e aprendizado.

**Objetivo final**: engine que roda Qwen4-35B-A3B no Mac com:
- ≥ 130 tok/s decode (superar MTPLX)
- Thinking on/off controlável
- Sampling controls nativos (temp, top_p, top_k, min_p, pp, rp, seed)
- Tool-calling 100%
- API OpenAI-compatible
- Documentação completa de cada otimização

## Critérios de Sucesso

| Métrica | Meta | Como medir |
|---|---|---|
| tok/s decode (warm, sem thinking) | ≥ 130 (stretch) / ≥ MTPLX no decode_bench (firme) | decode_bench |
| tok/s decode (warm, com thinking) | ≥ 100 (stretch) | decode_bench (variante `reasoning_effort=low`, 256 tokens totais; ASR-001) |
| Thinking off | 0 reasoning tokens | trace request_reasoning_mode |
| Grade (s2_kv_wal) | não inferioridade vs MTPLX (N ≥ 36, margem δ = 20 pp) | LiveBench matrix, mesmo grader |
| Grade (e1_etl_pipeline) | métrica informativa (não gate) | LiveBench matrix |
| Tool-calling parser | 100% em golden set | determinístico |
| Tool-calling end-to-end | não inferioridade vs MTPLX (N ≥ 36, margem δ = 20 pp) | LiveBench matrix |
| Paridade numérica (logits) | erro relativo < 1e-2 (bf16), KL < 1e-3, top-1 ≥ 99.5% | dump vs MTPLX (teacher-forced) |
| Greedy decode | idêntico até quase-empates (margem top1−top2 ≥ ε) | comparação token a token |
| Tempo de startup (cold) | < 30s | health check |
| Memória pico | MTPLX no mesmo protocolo −2 GB (V1) / −4 GB (final) | peak_phys_gb, contexto padrão (65.536, ASR-001) |

## Stack Escolhida (definida após Fase -1)

| Camada | Tecnologia | Justificativa |
|---|---|---|
| **Runtime** | **Rust** | Fase -1: medição real; async/await maduro, ecossistema ML, IA gera bem |
| **Compute** | Metal (MSL shaders) + Rust | ObjC interop via objc2-metal |
| **Kernels** | Metal shaders (MSL) | Portar do MTPLX/llama.cpp |
| **API** | OpenAI-compatible | Rust + Axum/tokio |
| **Model format** | Safetensors (mmap) | Padrão, zero-copy mmap |
| **Tokenizer** | tiktoken BPE + encoder chat | Portar do Python (1.165 linhas) |
| **Speculative decoding** | MTP head + GDN rollback | a medir (Fase 5) |
| **KV cache** | Paged + snapshot de GDN + PLE + QSA + cabeça MTP | Reuso entre turns |
| **Config** | JSON + env vars | Simples, versionável |
| **Testes** | Python (LiveBench, externo) | Reproduzível, não faz parte do engine |
| **Documentação** | Markdown (ADRs) | Versionável, legível |

### Nota sobre linguagem
- **Linguagem**: **Rust** (decidido na Fase -1; Zig descartado por std instável, async removido, IA gera mal)
- **Kernels**: Metal (MSL, via ObjC interop — objc2-metal)
- **Concorrência**: tokio (async server) + dedicated Metal worker thread
- **Ferramentas externas**: Python (LiveBench, benchmarks) — não fazem parte do engine
- **Sem GC**: zero pauses de garbage collection
- **Rota híbrida**: engine próprio sobre mlx-c (**selecionada como padrão**)

## Linguagem + Metal como Base de Compute

O engine será escrito em **Rust**, com kernels em **Metal shaders (MSL)**.

### Fatos corrigidos (validação Opus 5.5)
- **Zig não compila para Metal**: shaders são MSL compilados com `xcrun metal` ou em runtime. A API do Metal é Objective-C. Em Zig, chama via `objc_msgSend` (zig-objc). Em Rust, via `objc2-metal`. **Mesmo custo de FFI.**
- **async/await removido no Zig 0.11**: Não existe em 0.13/0.14/0.15. Usar threads + kqueue/libxev (Zig) ou tokio (Rust).
- **"Zero hidden allocations via comptime"**: Não tem relação com comptime. Alocações são explícitas (alocadores). Para o hot path, importa pouco: decode é limitado por banda de memória na GPU.
- **IA gera Zig com dificuldade**: Pouco Zig nos dados de treino, std muda a cada versão. Rust é melhor neste aspecto.
- **Zig descartado**: std instável, async removido, IA gera código pouco confiável — **não medido na Fase -1 por decisão de produtividade**.

### Rota híbrida (mlx-c) — **selecionada como padrão**
Engine próprio (scheduler, KV/GDN state, MTP, API, policy) sobre **mlx-c** (API C pura em `/private/tmp/mlx-c/mlx/c/*.h`). Permite MVP em semanas; usa `mlx_quantized_matmul`, `mlx_gather_qmm`, `mlx_fast_metal_kernel_new` diretamente via FFI.

### O que vamos implementar do zero
- **Forward pass**: attention, MoE, MLP, GatedDeltaNet (linear attention) (**Rust**)
- **Tokenizer**: tiktoken BPE + encoder de chat (1.165 linhas de Python → portar)
- **Sampling**: temp, top_p, top_k, min_p, pp, rp, seed
- **KV cache**: paged, quantized (int8, q4_0), com snapshot de GDN + PLE + QSA + cabeça MTP
- **MTP head**: speculative decoding com rollback de GDN + PLE + QSA + cabeça MTP
- **Kernels**: Metal shaders (MSL, portar do MTPLX/llama.cpp)
- **API**: HTTP server (OpenAI-compatible) — **Rust + Axum/tokio**
- **Concorrência**: tokio (async server) + dedicated Metal worker thread

### Modelo híbrido (GDN + QSA + PLE + HC)
Resumo (detalhes na SPEC-002):
- **GDN**: linear attention com estado recorrente (30 camadas (2 slots; 4 na camada da PLE): conv, recorrente, PLE conv, histórico de n-gramas)
- **QSA**: sparse attention com indexer (10 camadas, índices 3,7,...,39; cache: KV + raw_keys + pooled)
- **PLE**: módulo dentro da GDN 1 (conv dilatada, n-gram 10M, sidecar 12.8 GB)
- **HC**: 4 fluxos residuais (hc_lowrank 256)
- **MoE**: 256 experts, top-8, expert compartilhado (q8 vs q4)
- **Referência**: MTPLX `qwen4_exp.py` (7.647 linhas), SPEC-002

### Referências de código
- **MTPLX**: kernels Metal, MTP head, KV cache (referência de performance)
- **TensorFold**: Zig + Metal shaders (referência de arquitetura Zig — **apenas referência, não base**)
- **Strata**: KV quantization, expert cache, session files (referência de features)
- **Rapid-MLX**: MTP por padrão, tool-calling (referência de UX)
- **oMLX**: sampling controls, thinking on/off (referência de API)

## Arquitetura

```
┌─────────────────────────────────────────┐
│  API Layer (OpenAI-compatible)          │
│  /v1/chat/completions, /v1/models       │
├─────────────────────────────────────────┤
│  Request Policy                         │
│  thinking on/off, sampling, tools       │
├─────────────────────────────────────────┤
│  Scheduler (batching, admission)         │
│  memory guard, prefill chunking         │
├─────────────────────────────────────────┤
│  Generation Engine                      │
│  ├── AR lane (standard)                 │
│  ├── MTP lane (speculative)             │
│  └── Compiled lane (fused)              │
├─────────────────────────────────────────┤
│  KV Cache Manager                       │
│  paged, reusable, prefix cache          │
├─────────────────────────────────────────┤
│  Model (metal_kernel / mlx-c / próprio)                            │
│  Qwen4-35B-A3B (MoE)                    │
├─────────────────────────────────────────┤
│  Metal Kernels                          │
│  vk_k verify, compiled verify, etc.      │
└─────────────────────────────────────────┘
```

## Ideias Chave dos Engines (para incorporar)

### 1. Speculative Decoding (MTP)
- **Rapid-MLX**: MTP por padrão, 2 guessers (MTP + n-gram)
- **TensorFold**: tree search (4 children/node, 15 nodes), copy windows, n-gram prior
- **MTPLX**: MTP head depth d (padrão do backend 3, máximo 3 (`--depth`); serviço de referência 2, ASR-001), compiled verify
- **llama.cpp**: Metal speculative-decoding kernels (110 vs 32.1 tok/s)
- **Nossa abordagem**: MTP head (portar do MTPLX) + tree search (portar do TensorFold) + n-gram prior

### 2. Kernels Otimizados
- **MTPLX**: kernels Metal (184 metal_kernel, vk_k verify, compiled verify)
- **Magnitude**: kernels tuned por chip (compila na instalação)
- **TensorFold**: Zig + Metal shaders (zero MLX)
- **Nossa abordagem**: portar kernels do MTPLX + auto-tuning (Magnitude)

### 3. Quantização
- **TensorFold**: TFQ (3-bit, 3.5-bit mixed, 4-bit, 5-bit) com FWHT-128
- **Magnitude**: tiered quantization (diferentes bits por layer)
- **Nossa abordagem**: MLX affine (padrão) + explorar TFQ (futuro)

### 4. Memory Management
- **Magnitude**: tiered memory (GPU → RAM → SSD), expert streaming, prefetch
- **vllm-mlx**: paged KV cache, prefix sharing, SSD cache
- **oMLX**: memory guard (balanced/strict)
- **Nossa abordagem**: paged KV cache (portar do MTPLX) + memory guard (portar do oMLX) + expert streaming (futuro)

### 5. Tool-Calling
- **Rapid-MLX**: foco em tool-calling para coding agents
- **Nossa abordagem**: garantir 100% de sucesso em tool-calling

### 6. API & UX
- **Rapid-MLX**: OpenAI + Anthropic compatible
- **vllm-mlx**: OpenAI + Anthropic endpoints
- **Magnitude**: auto-configuração, one-click connect (Pi, OpenCode, etc.)
- **Nossa abordagem**: OpenAI compatible + Anthropic compatible (futuro)

### 7. Batching & Concurrency
- **vllm-mlx**: continuous batching
- **oMLX**: multi-request scaling (203 tok/s com 8 requests)
- **Nossa abordagem**: continuous batching (portar do vllm-mlx)

## Ideias Chave do Strata (para incorporar)

### 1. KV Cache Quantization
- **Strata**: int8, q4_0 (Hadamard rotation), k8v4 (23% menos memória)
- **Nossa abordagem**: portar q4_0 e k8v4 para MLX

### 2. KV Streaming
- **Strata**: KV em RAM, só parte em GPU (para contextos longos, inaplicável em UMA — Apple Silicon unificado)

### 3. Expert Cache Adaptativo
- **Strata**: perfil persistente em disco, adapta à conversa
- **Nossa abordagem**: portar expert profile persistente

### 4. Speculative Decoding (MTP + Prompt Lookup)
- **Strata**: MTP layer (até 3 tokens) + prompt lookup (até 5 tokens) + n-gram table
- **Nossa abordagem**: MTP head (portar do MTPLX) + prompt lookup (portar do Strata)

### 5. Session Files
- **Strata**: checkpoint + K/V em disco, restaura conversa
- **Nossa abordagem**: portar session files para cache de conversa

### 6. Tool-Call Recovery
- **Strata**: 98.3% de sucesso (vs 92.9% sem)
- **Nossa abordagem**: implementar tool-call recovery

### 7. Expert Streaming
- **Strata**: SSD → RAM → GPU, prefetch de experts upcoming
- **Nossa abordagem**: portar para modelos MoE grandes

### 8. n-gram Table
- **Strata**: tabela de n-grams para drafting de tokens repetidos
- **Nossa abordagem**: portar n-gram table

### 9. CPU Pool
- **Strata**: workers para computar experts não-GPU
- **Nossa abordagem**: removido (inaplicável em UMA)

### 10. Prefill Otimizado
- **Strata**: chunks quantizados, MMQ kernels
- **Nossa abordagem**: portar prefill otimizado

## Processo de Desenvolvimento

### Estrutura de documentação
```
docs/
├── vision/          # MVP.md, V1.md, FINAL.md
├── PRDs/            # Product Requirements Documents
├── specs/           # Technical Specifications
├── ADRs/            # Architecture Decision Records
├── ASRs/            # Architecture Specification Requirements
├── tasks/           # Task breakdowns
└── learnings/       # Learnings and notes
```

### Fluxo de desenvolvimento
1. **PRD** → descreve o que precisa ser feito
2. **Spec** → descreve como será feito
3. **ADR** → documenta decisões de arquitetura
4. **ASR** → define requisitos de performance/correctness
5. **Task** → quebra em tarefas executáveis
6. **Implementação** → IA gera código (Rust, decidido na Fase -1)
7. **Verificação** → harness mede antes/depois
8. **Documentação** → aprendizados registrados

### Harness de verificação
- **Baseline**: medir tok/s, grade, tool-calling antes de qualquer mudança
- **A cada mudança**: medir depois, comparar
- **Correção**: bit-exato MTP × AR no mesmo caminho (greedy); para sampling, preservação de distribuição (ASR-002)
- **Testes**: LiveBench (s2_kv_wal, e1_etl_pipeline)
- **Métricas**: tok/s, reasoning tokens, grade, tool-calling, memória, startup

## Fases do Projeto

### Fase -1: Spike de decisão (1-1.5 semanas) — CONCLUÍDA (2026-12-10)
- [x] Kernel de GEMV quantizado 4-bit em Zig/Obj-C/Rust (mesmo kernel Metal compartilhado, sha `257d4656…`).
- [x] Braço mlx-c: tentativa registrada como SIGSEGV em `mlx_matmul`/`mlx_quantized_matmul` (exit 139) — **sem benchmark válido**.
- [x] Medir GB/s efetivos no M3 Max — **feito** (roofline 354.24 GB/s).
- [x] Medir overhead de dispatch com N kernels encadeados — **feito** (p50).
- [x] Decidir linguagem: **Rust** (ADR-002; produtividade, já que performance foi equivalente).
- [x] Conferir API C do mlx-c: `mlx_fast_metal_kernel_new` (fast.h), `mlx_gather_qmm`/`mlx_quantized_matmul` (ops.h) — **C puro**, mas sem medição de overhead real ainda.
- [x] Decidir rota: **mlx-c híbrida como hipótese padrão** (a validar quando houver benchmark mlx-c válido); fallback Metal direto (comprovado pelo spike).
- [x] Registrar resultado no ADR-002 — **feito**.

**Resultados medidos (válidos, ADR-002):**
- Zig + Metal direto: 319.79 GB/s (90.3% roofline), p50 2364.9 µs (80 kernels encadeados).
- Obj-C + Metal direto: 319.75 GB/s (90.3% roofline), p50 2365.3 µs.
- Rust + Metal direto: 314.49 GB/s (88.8% roofline), p50 2404.8 µs.
- mlx-c: **sem benchmark válido** (SIGSEGV). Critério de fallback (overhead > 2× Metal direto) ainda sem dado.
- Diferença Zig/Rust/Obj-C <= 1.7% → decisão por produtividade = Rust.

### Experimentos (paralelo, não bloqueiam a Fase 0)
- [ ] Testar no MTPLX: top-k 8 vs 16 em matemática (N ≥ 3 seeds)
- [ ] Testar no MTPLX: indexer_budget padrão vs 4× vs denso (N ≥ 3 seeds)

### TASK-000: Harness de Referência (paralelo com Fase -1)
Ver `tasks/TASK-000-harness.md` (sub-tarefas e critérios de aceite).
- Estimativa: 2.5-3 semanas (cresceu de 9 para 22 sub-tarefas)

### Fase 0: Forward + Paridade + Tokenizer/Encoder + API (95 unidades trabalho; TASK-000 item 20 rejeitou semanas — usa unidades Fase 0: 91 ops + 4 integrações = 95; Fase 4: 24 kernels fundidos)
Paridade é o método da Fase 0, não uma fase posterior. Cada bloco (embed+PLE, GDN, QSA, MoE, HC, lm_head) só é dado por pronto quando passa no dump teacher-forced daquela camada.
- [ ] Setup do projeto (Rust, decidido na Fase -1)
- [ ] Carregar Safetensors (mmap, parse header) + PLE/n-gram sidecar
- [ ] Implementar forward pass (GDN, QSA, PLE, HC, MoE, attention) com kernels corretos e lentos
- [ ] Implementar tokenizer (tiktoken BPE, golden tests)
- [ ] Implementar encoder de chat (1.165 linhas, golden tests)
- [ ] Implementar sampling básico (temp, top_p)
- [ ] Implementar API HTTP (OpenAI-compatible)
- [ ] Implementar streaming (SSE)
- [ ] Paridade: erro relativo < 1e-2 (bf16) por camada, KL < 1e-3, top-1 ≥ 99.5%
- [ ] Greedy decode: idêntico até quase-empates
- [ ] Medir tok/s (baseline)
- [ ] Documentar resultados

### Fase 1: Sampling & Thinking (1 semana)
- [ ] Implementar sampling controls (temp, top_p, top_k, min_p, pp, rp, seed)
- [ ] Implementar thinking on/off (reasoning_effort: xhigh/high/low/off)
- [ ] Implementar thinking_budget (teto)
- [ ] Testar com LiveBench (s2_kv_wal)
- [ ] Documentar: ADR de sampling

### Fase 2: Tool-calling end-to-end (1-2 semanas)
- [ ] Testar tool-calling end-to-end com LiveBench (`s2_kv_wal`, `egd4_webhook_api`, `c1_cli_query`, `e1_etl_pipeline`)
- [ ] **Gate do MVP**
- [ ] Nota de rota: no caminho do zero, o gate do MVP pode exigir parte da Fase 4 antes; reavaliar com o inventário de ops (item 20)

### Pós-MVP-α: Hardening de verificação (1-2 dias) — ver `docs/PRDs/PRD-006-hardening-verificacao.md`
- [ ] Kani: hash n-gram da PLE (`wrapping_mul`/`rem_euclid`), unpack q4/q8, offsets de experts (equivalência com versão de referência, sem overflow/panic)
- [ ] Miri: `unsafe` do loader (mmap/safetensors/slices)
- [ ] cargo-fuzz + proptest: parsers (tool-call, pyjson, SSE, detok UTF-8) e invariantes do sampler
- [ ] Decisão registrada: Lean/Aeneas **não** adotado (risco é numérico/empírico vs MLX; paridade diferencial continua sendo o oráculo)

### Fase 3: KV Cache & Estado (2-3 semanas)
- [ ] Implementar paged KV cache (QSA layers)
- [ ] Implementar cache do indexer (QSA: KV + raw_keys + pooled)
- [ ] Implementar snapshot/restore de GDN + PLE + QSA + cabeça MTP (SPEC-002) — interface + teste com cache vazio da cabeça MTP; teste real na Fase 5
- [ ] Implementar prefix cache (com snapshot de GDN + PLE + QSA)
- [ ] Testar reuso entre turns
- [ ] Documentar: ADR de KV cache
- [ ] Avaliar **speculative KV coding** (compressão do KV por predição + resíduo) vs. KV int8/fp8 por bloco — ver `docs/PRDs/PRD-005-speculative-kv-coding.md`. Só após MVP-α (paridade exata até S5b) e com contexto ≥ 32K (indexer S10)

### Fase 4: Kernels Metal (3-4 semanas)
Na rota mlx-c: substituir ops por kernels fundidos (mlx_fast_metal_kernel).
Na rota do zero: otimizar kernels.
- [ ] Portar GDN kernels (conv1d, gated norm, delta rule scan)
- [ ] Portar QSA kernels (indexer projection, scoring, gather)
- [ ] Portar MoE kernels (gather_qmm, fused)
- [ ] Portar attention kernels (steel, flash decoding)
- [ ] Implementar auto-tuning (Magnitude style)
- [ ] Testar correção (AR determinístico run a run + paridade ASR-002 por fusão; teste real MTP × AR na Fase 5)
- [ ] Medir ganho
- [ ] Documentar: ADR de cada kernel

### Fase 5: MTP Speculative Decoding (2-3 semanas)
- [ ] Estudar MTP head do MTPLX (depth d, padrão do backend 3, máximo 3 (`--depth`); serviço de referência usa 2, ASR-001; pesos q4/g32)
- [ ] Implementar MTP head (com rollback de GDN + PLE + QSA + cabeça MTP)
- [ ] Implementar compiled verify (fused ops)
- [ ] Testar correção (MTP × AR no mesmo caminho)
- [ ] Medir ganho de throughput
- [ ] **Gate do V1** (≥ MTPLX no mesmo benchmark)
- [ ] Documentar: ADR de MTP, aprendizados

### Fase 6: Polimento & Publicação (2 semanas)
- [ ] Limpar código
- [ ] Escrever documentação completa
- [ ] Criar README com benchmarks
- [ ] Criar guia de contribuição
- [ ] Publicar (GitHub, MIT license)

## Experimentos (paralelos, no MTPLX, fora da sequência)
- PRD-002: thinking_budget (teto) + min_thinking_tokens (mínimo, experimental)
- PRD-003: expert routing (top-k 8 vs 16)
- PRD-004: context attention (indexer_budget)
- PRD-005: speculative KV coding (spike de previsibilidade do KV com dumps P3; implementação na Fase 3)
- Cada experimento: hipótese + eval + N ≥ 3 seeds + medição de tok/s

## Cronograma por rota

| Rota | Gate MVP (critérios do MVP.md) | Gate V1 (MTP, ≥ MTPLX) | V1.md completo |
|---|---|---|---|
| **mlx-c (padrão)** | 12-18 sem | 22-32 sem | +8-12 sem |
| Do zero (fallback) | 20-30 sem | 40-56 sem | +8-12 sem |
| Qualquer rota | Meio período: ×2 | ×2 | ×2 |

**Derivação**: a tabela é a soma das fases, com o caminho crítico pela TASK-000 (2,5–3 semanas, já que a Fase −1 corre em paralelo) + ~15–25% de margem. O item 20 da TASK-000 rejeitou estimativas de semanas para a Fase 0 (semanas = `null`); a tabela reflete soma de fases com margem, não o item 20.

**Recomendação de rota**: mlx-c como padrão para chegar ao MVP. Do zero só se mlx-c inviável (falta `metal_kernel`/`gather_qmm` na API C, ou overhead de dispatch do braço mlx-c > 2× o do braço Metal direto).

**Nota**: 130 tok/s é stretch e não deve definir datas. A meta firme é ≥ MTPLX no mesmo decode_bench.

## Estrutura de Documentação

```
docs/
├── ADRs/
│   ├── 001-stack-choice.md
│   ├── 002-language-choice.md
│   ├── 003-sampling-controls.md
│   ├── 004-thinking-mode.md
│   ├── 005-mtp-speculative-decoding.md
│   ├── 006-compiled-verify.md
│   ├── 007-metal-kernels.md
│   └── 008-kv-cache.md
├── benchmarks/
│   ├── baseline.md
│   ├── after-mtp.md
│   ├── after-kernels.md
│   └── final.md
├── learnings/
│   ├── mlx-internals.md
│   ├── speculative-decoding.md
│   ├── metal-kernels.md
│   └── kv-cache.md
└── PLANO_ENGINE.md (este arquivo)
```

## Métricas de Acompanhamento

A cada fase, medir:
1. **tok/s** (warm, 256 tokens, thinking off)
2. **tok/s** (warm, 256 tokens, thinking on)
3. **Grade** (s2_kv_wal, e1_etl_pipeline)
4. **Tool-calling** (parser 100% golden + não inferioridade end-to-end, N ≥ 36, margem δ = 20 pp)
5. **Memória pico** (GB)
6. **Startup time** (cold)

## Otimizações do Qwen 4 (do vídeo) — reclassificadas como experimentos

O vídeo sobre otimização do Qwen 4 35B apresenta 3 estratégias. Após validação Opus 5.5, **todas são hipóteses não verificadas** e devem ser testadas no MTPLX antes de entrar no engine.

### 1. Thinking Budget (PRD-002)
- `thinking_budget` = **teto** (convenção de mercado). Implementar primeiro.
- `min_thinking_tokens` = mínimo (experimental, desligado por padrão)
- Custo: 25K tokens ≈ 4 min/turno (100 tok/s), ~10 min (40 tok/s MVP)
- Risco: loop/repetição quando se força raciocínio
- **Classificação**: experimento

### 2. Expert Routing (PRD-003)
- Modelo tem 256 experts (não 128), top-8 ativos
- Top-16 custa −20–25% tok/s em AR (a medir, Fase 5)
- Fora da distribuição (treinado com top-8)
- Se provar ganho: perfil de modelo ("math"), não campo de request
- **Classificação**: experimento

### 3. Context Attention (PRD-004)
- Modelo **não tem sliding window** — esparsa acima de 2048 tokens; densa abaixo
- O knob real é o `indexer_budget` do QSA (padrão 2048)
- Attention sink: no-op com KV completo, degrada se implementado como eviction
- "chunked": mudança de arquitetura, precisa de treino
- YaRN > 262K: viável (MTPLX já faz), mas memória do KV (~25,5 GiB em 1M)
- **Classificação**: experimento

### Trade-offs

| Otimização | Benefício (hipótese) | Custo (estimado) |
|---|---|---|
| thinking_budget (teto) | Evita overthinking | Limita raciocínio |
| min_thinking_tokens | Mais raciocínio | +latência (minutos/turno) |
| top-16 experts | +? pass@1 em math | −20–25% tok/s |
| indexer_budget 4× | −? alucinações | +? compute |

### Combinação recomendada
**Removida** até haver medição. A "combinação recomendada para código" (25K + 16 experts + full) é a pior configuração possível para agentes de código (minutos/turno, −25% tok/s, modelo fora da distribuição).

## Referências (ordem de prioridade)

1. **MTPLX** (referência nº 1 para o Qwen4): `qwen4_exp.py` (7.647 linhas), `gdn_capture.py` (3.276 linhas), 184 `metal_kernel`, GDN/QSA/PLE/HC, MTP head depth d (padrão do backend 3, máximo 3 (`--depth`); serviço de referência 2, ASR-001), KV cache, GDN state-capture (Apache 2.0)
2. **MLX / mlx-lm**: kernels (quantized.metal, steel attention, gather_qmm), implementação GatedDeltaNet (qwen3_5.py) e MoE (qwen3_next) — blocos reutilizados pelo MTPLX. mlx-c (API C oficial) para rota híbrida
3. **llama.cpp (ggml-metal)**: kernels Metal sem framework (referência de implementação Metal)
4. **Rust + Metal**: candle, mistral.rs, uzu (trymirai), objc2-metal
5. **Zig**: zig-objc (Metal via ObjC), libxev, ZML (framework de ML em Zig)
6. **Tokenizer**: tiktoken/tiktoken-rs (Qwen4 usa tiktoken BPE), xgrammar (constrained decoding para tool calls)
7. **Artigos**: Leviathan et al. (speculative sampling), DeepSeek-V3 (MTP), EAGLE-2/3 (tree drafting), Gated DeltaNet (Yang et al.), PagedAttention (vLLM), FlashDecoding
8. **Apple**: Metal Shading Language Spec, Metal Best Practices, Instruments Metal System Trace
9. **oMLX**: sampling controls, thinking on/off, memory guard (Apache 2.0)
10. **Strata**: KV quantization, expert cache, session files (MIT, multi-plataforma)
11. **Rapid-MLX**: MTP por padrão, tool-calling, prefill otimizado (Apache 2.0)
12. **TensorFold**: Zig + Metal shaders, quantização TFQ, tree search (MIT)
13. **Magnitude**: kernels tuned por chip, expert streaming (Apache 2.0)
14. **vllm-mlx**: continuous batching, paged KV cache (Apache 2.0)

## Engines Analisados (ideias para o nosso)

### Rapid-MLX (Apache 2.0)
- **URL**: https://github.com/raullenchai/Rapid-MLX
- **Ideias-chave**:
  - MTP por padrão (multi-token prediction)
  - 4x mais rápido que mlx-lm, 1.5x em tarefa típica
  - Foco em tool-calling para coding agents
  - OpenAI + Anthropic compatible
  - Speculative decoding com 2 guessers (MTP + n-gram)
  - Prefill otimizado (2K prompt → 0.55s TTFT)
- **O que aprender**: MTP por padrão, tool-calling robusto, prefill otimizado

### TensorFold (MIT)
- **URL**: https://github.com/ashhart/TensorFold
- **Ideias-chave**:
  - **Zero MLX**: Zig + Metal shaders + C ABI (sem dependência de MLX)
  - Quantização customizada (TFQ: 3-bit, 3.5-bit mixed, 4-bit, 5-bit)
  - Speculative decoding com tree search (4 children/node, até 15 nodes)
  - Copy windows (reutiliza spans de 8+ tokens)
  - Session n-gram prior
  - M5 tensor units para fast path
  - MTP head testado como chain (mais tokens/pass mas step cost alto)
- **O que aprender**: quantização customizada, tree search, zero-dependency

### Magnitude (Apache 2.0)
- **URL**: https://github.com/magnitudedev/magnitude
- **Ideias-chave**:
  - Kernels tuned por chip (compila na instalação)
  - Streaming de experts do SSD (para MoE grande)
  - Prefetch de experts upcoming
  - Tiered memory: GPU → RAM → SSD
  - Concurrent agents (shared prefix cache)
  - Auto-configuração (sem flags manuais)
- **O que aprender**: kernel auto-tuning, expert streaming, tiered memory

### vllm-mlx (Apache 2.0)
- **URL**: https://github.com/waybarrios/vllm-mlx
- **Ideias-chave**:
  - vLLM-style para Mac
  - Continuous batching
  - Paged KV cache com prefix sharing
  - SSD-tiered cache para prefixes
  - OpenAI + Anthropic endpoints
  - 1.3k+ stars
- **O que aprender**: continuous batching, paged KV cache, SSD cache

### MTPLX (fork local, Apache 2.0)
- **URL**: /Users/shibuka/Projetos/mtplx
- **Ideias-chave**:
  - kernels Metal (184 metal_kernel)
  - Compiled verify (fused ops)
  - MTP head depth d (padrão do backend 3, máximo 3 (`--depth`); serviço de referência 2, ASR-001)
  - KV cache management (paged, prefix)
  - Per-layer embedding cache
  - tok/s: a medir no decode_bench (Qwen4-35B-A3B)
- **O que aprender**: kernels Metal, compiled verify, MTP head, KV cache

### oMLX (Apache 2.0)
- **URL**: /Users/shibuka/Projetos/omlx
- **Ideias-chave**:
  - Sampling controls nativos
  - Thinking on/off nativo
  - Memory guard (balanced/strict)
  - 98 tok/s decode (oQ3e)
  - 25k+ stars
- **O que aprender**: sampling, thinking, memory guard

### ds4 (MIT)
- **Ideias-chave**:
  - Metal primário (Macs 96GB+)
  - Streaming de pesos do SSD
  - DeepSeek V4, GLM 5.2/5.3, Qwen 3.8
- **O que aprender**: SSD streaming para modelos grandes

### Strata (MIT)
- **URL**: https://github.com/Niko1221/Strata (número de commits não verificado)
- **Ideias-chave**:
  - **KV cache quantization**: int8, q4_0 (Hadamard rotation), k8v4 (23% menos memória)
  - **KV streaming**: KV em RAM, só parte em GPU (inaplicável em UMA — Apple Silicon unificado)
  - **KV grow**: GPU alocada dinamicamente (slots crescem conforme necessário)
  - **Expert cache adaptativo**: perfil persistente em disco, adapta à conversa
  - **Speculative decoding**: MTP layer (até 3 tokens) + prompt lookup (até 5 tokens)
  - **n-gram table**: para drafting de tokens repetidos
  - **Expert streaming**: SSD → RAM → GPU, prefetch de experts upcoming
  - **Session files**: cache de conversa em disco (checkpoint + K/V)
  - **CPU pool**: removido (inaplicável em Apple Silicon UMA)
  - **Prefill otimizado**: chunks quantizados, MMQ kernels
  - **Tool-call recovery**: 98.3% de sucesso — números não verificados (vs 92.9% sem)
  - **Conversation cache**: park cache em RAM + arquivo
  - **Expert profile persistente**: salva em disco, restaura no próximo start
  
  - **Rope scaling**: para contextos além de 262K (yarn)
  - **KV host registration**: removido (inaplicável em UMA)
  - **Expert profile save**: salva contagem de routing, restaura no próximo start
- **O que aprender**: KV quantization, KV streaming, expert cache, n-gram table, session files, tool-call recovery, expert profile persistente

### Strata (detalhes técnicos)
- **Arquitetura**: C++/CUDA/HIP/SYCL/Metal + servidor Python
- **Quantização**: GGUF (Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, Q4_0, etc.)
- **Speculative decoding**: MTP layer + prompt lookup (n-gram)
- **KV cache**: int8/q4_0/k8v4, streaming, grow
- **Expert cache**: adaptativo, persistente em disco

- **Session files**: checkpoint + K/V em disco
- **Tool-call recovery**: 98.3% de sucesso — números não verificados
- **Rope scaling**: yarn para contextos > 262K
- **n-gram table**: para drafting de tokens repetidos
- **Expert streaming**: SSD → RAM → GPU, prefetch

- **Prefill**: chunks quantizados, MMQ kernels
- **Conversation cache**: park cache em RAM + arquivo

### llama.cpp (MIT)
- **Ideias-chave**:
  - 137k stars, mais amplo suporte de hardware
  - MTP merged (Maio 2026)
  - Metal speculative-decoding kernels: 110 vs 32.1 tok/s
  - GGUF format
- **O que aprender**: MTP em llama.cpp, Metal kernels

## Referências

- **MLX**: https://github.com/ml-explore/mlx (compute base, MIT license, 2.6k+ commits)
- **MTPLX**: `/Users/shibuka/Projetos/mtplx` (fork com patches, referência de performance)
- **oMLX**: `/Users/shibuka/Projetos/omlx` (base open-source, Apache 2.0)
- **LiveBench**: `/Users/shibuka/Projetos/llm-homelab/bench/livebench`
- **Strata**: ver seção "Engines Analisados › Strata"
- **MLX docs**: https://ml-explore.github.io/mlx/
- **Qwen4 docs**: receita oficial de sampling

## Notas

- MTPLX como referência de "o que funciona" (tok/s a medir no decode_bench neutro) e de paridade numérica
- Rota híbrida (mlx-c) como alternativa (engine próprio sobre mlx-c)
- Para o Qwen4, a referência de paridade é o MTPLX (`qwen4_exp.py`), não o mlx-lm (que não tem Qwen4)
- Formato oQ3e/oQ4e: depois do V1 (checkpoint-alvo = pack MTPLX Bare-Speed)
- Memória medida com contexto definido (ASR-001)
- Documentar cada decisão com ADR (Architecture Decision Record)
- Medir antes e depois de cada mudança
- Manter bit-exato MTP × AR no mesmo caminho (greedy); para sampling, preservação de distribuição (ASR-002)
- Testar com LiveBench a cada fase
- Experimentos (PRDs 002-004) são paralelos no MTPLX, não ocupam fase do engine