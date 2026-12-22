---
kind: spec
id: LH-I001-S04
intent: LH-I001
milestone: M2b
title: "Sessões reais do pi: A/B final, gates do AGENTS.md e decisão"
state: draft
priority: 1
depends_on: [LH-I001-S02, LH-I001-S03]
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

# LH-I001-S04 — Sessões reais do pi: A/B final, gates do AGENTS.md e decisão

> **Esboço.** Fica em `draft` até a S01 trazer a quebra da memória e a tabela de metas.
> Aí ganha critérios com número, gates, A/B e DRAFT, e vai para o owner aprovar.

## Ideia

- O alvo é o cenário de sessão real do pi com agentes locais (contexto bem maior que 8k),
  definido na S01. O 8x8k e o 44k ficam como benches de regressão.
- Rodar os gates do AGENTS.md: session 8192 e 32768, quality, 20-task (`bench/run_llmh.py`),
  greenfield (`scripts/greenfield_visual.py`), `scripts/ab_ttft.py` e telemetria do
  `/metrics`.
- Decidir com evidência: promover as flags das S02/S03 para padrão, ou documentar o limite
  aplicado pelo orçamento e o motivo de hardware.
