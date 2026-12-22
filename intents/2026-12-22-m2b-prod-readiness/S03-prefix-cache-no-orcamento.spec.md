---
kind: spec
id: LH-I001-S03
intent: LH-I001
milestone: M2b
title: "Prefix cache no mesmo orçamento"
state: draft
priority: 1
depends_on: [LH-I001-S02]
needs_mac: true
draft: null            # o DRAFT vem quando a S01 trouxer os números
approval:
  by: null
  at: null
  spec_commit: null
  evidence: null
  quote: null
pr: null
updated: 2026-12-22
---

# LH-I001-S03 — Prefix cache no mesmo orçamento

> **Esboço.** Fica em `draft` até a S01 trazer a quebra da memória e a tabela de metas.
> Aí ganha critérios com número, gates, A/B e DRAFT, e vai para o owner aprovar.

## Ideia

- O prefix cache (hoje até 6144 MB pelo `serve.ts`) passa a disputar o mesmo orçamento
  global do KV: entra quando há sobra, sai primeiro sob pressão.
- Mantém o hit de cache das sessões quentes (o session8k mostrou 0,92–0,94).

## Gates previstos

A/B session8k/session32k e cenário de sessão real: TTFT quente não piora além do limite da
S01; swap e preempt no 8x8k melhoram.
