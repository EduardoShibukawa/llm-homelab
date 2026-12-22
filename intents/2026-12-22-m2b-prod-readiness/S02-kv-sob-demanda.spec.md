---
kind: spec
id: LH-I001-S02
intent: LH-I001
milestone: M2b
title: "KV sob demanda com orçamento global e preempt que devolve à fila"
state: draft
priority: 1
depends_on: [LH-I001-S01]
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

# LH-I001-S02 — KV sob demanda com orçamento global e preempt que devolve à fila

> **Esboço.** Fica em `draft` até a S01 trazer a quebra da memória e a tabela de metas.
> Aí ganha critérios com número, gates, A/B e DRAFT, e vai para o owner aprovar.

## Ideia

- Com a leitura paginada ligada, deixar de reservar o cache contíguo de slots × cap.
- Páginas dimensionadas por um orçamento global de KV (não por slot).
- Quando faltar página, o preempt/retract devolve o pedido à fila (com prioridade) em vez de
  responder 429, e antes de o swap subir.
- Tudo atrás de uma flag `LLMH_*`, desligada por padrão até o A/B.

## O que já se sabe (achados de 2026-12-22, a confirmar)

- Hoje `LLMH_PAGED_KV=1` grava nas páginas e no contíguo; sem a flag, nada usa as páginas.
- A leitura paginada (`LLMH_PAGED_KV_READ`) não tem gate de paridade com o pack: esse gate
  vem antes de tirar o contíguo.

## Gates previstos

Paridade da leitura paginada com o pack; testes de lib no runner; A/B do cenário de sessão
real e do 8x8k contra o `main`, 3x, pela regra que a S01 definir.
