---
id: PRD-001
title: "PRD-001: Sampling Controls"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-001: Sampling Controls

## Objetivo
Implementar controles de sampling (temp, top_p, top_k, min_p, pp, rp, seed) no engine.

## Requisitos

1. **Temperatura** (0.0-2.0): controla aleatoriedade
2. **Top-p** (0.0-1.0): nucleus sampling
3. **Top-k** (1-100): top-k sampling
4. **Min-p** (0.0-1.0): min-p sampling
5. **Presence penalty** (-2.0-2.0): penaliza tokens presentes
6. **Repetition penalty** (0.0-2.0): penaliza tokens repetidos
7. **Seed**: determinismo para testes

## Comportamento esperado

- Sampling aplicado a cada token gerado
- Seed fixo → output determinístico
- Parâmetros via request (OpenAI-compatible)
- Defaults: temp=1.0, top_p=0.95, top_k=20, min_p=0.0, pp=0.0

## Critérios de aceite

- [ ] Temp 0.3 → output mais determinístico que temp 1.0
- [ ] Seed fixo → output idêntico em 2 runs
- [ ] Top-k 1 → output determinístico (greedy)
- [ ] Min_p 0.1 → tokens com prob < 0.1 × p_max filtrados (relativo, não absoluto)
- [ ] pp 1.5 → tokens presentes penalizados

## Referências

- Receita oficial Qwen4: temp=1.0, top_p=0.95, top_k=20
- Config de teste do gate: ver ASR-001 › Comparabilidade (temp 0.3, seeds distintas por run, a mesma lista nos dois braços)