---
id: VISION-FINAL
title: "Visão Final — Inference Engine Próprio"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-10
---

# Visão Final

## Objetivo
Engine de inferência de máxima performance, open-source, com documentação completa.

## Critérios de Sucesso

| Métrica | Meta | Como medir |
|---|---|---|
| tok/s decode (warm, sem thinking) | ≥ 130 (stretch) | decode_bench |
| tok/s decode (warm, com thinking) | ≥ 100 (stretch) | decode_bench (variante `reasoning_effort=low`; ASR-001) |
| Thinking off | 0 reasoning tokens | trace |
| Grade (s2_kv_wal) | não inferioridade (N ≥ 36, margem δ = 20 pp) | LiveBench matrix |
| Grade (e1_etl_pipeline) | métrica informativa | LiveBench matrix |
| Tool-calling | parser 100% golden + não inferioridade (N ≥ 36, margem δ = 20 pp) | LiveBench matrix |
| Startup (cold) | < 15s | health check |
| Memória pico | MTPLX −4 GB (ASR-001) | ASR-001 |
| Contexto máximo | ≥ 262K | teste |

## Funcionalidades Final (além da V1)

1. **Expert streaming**: SSD → memória unificada, prefetch (modelos grandes)
2. **n-gram drafting (prompt lookup)**: drafting especulativo, opcional (PLE é componente do modelo, Fase 0)
3. **Conversation cache**: park cache em RAM + arquivo
4. **Rope scaling**: yarn para contextos > 262K (memória do KV ~25,5 GiB em 1M, requer KV q4)
5. **Expert profile persistente**: salva contagem de routing, restaura no próximo start

Nota: Multi-GPU, KV host registration e KV streaming removidos (inaplicáveis em UMA/Apple Silicon).

## Stack Final

- **Linguagem**: Zig ou Rust (a decidir na Fase -1)
- **Compute**: Metal (shaders) + linguagem escolhida
- **Model format**: Safetensors (mmap)
- **API**: linguagem escolhida (biblioteca HTTP neutra)
- **Concorrência**: threads + kqueue (Zig) ou tokio (Rust)

## Publicação

- GitHub (open-source, MIT license)
- README com benchmarks
- Guia de contribuição
- Documentação completa (ADRs, PRDs, specs, learnings)