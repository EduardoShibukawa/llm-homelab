---
kind: spec
id: LH-I000-S01
intent: LH-I000
milestone: M1
title: ""
state: draft           # draft | aligned | approved | running | blocked | done | dropped
priority: 2            # 1 (mais alta) a 4
depends_on: []         # ids de SPEC que precisam estar done
needs_mac: false       # true se algum gate roda no runner do Mac
draft: S01-<slug>.draft.md
approval:              # só o owner preenche, ou uma sessão copia a mensagem dele
  by: null
  at: null
  spec_hash: null      # sha256 do texto da SPEC e do DRAFT (comando no README)
  evidence: null       # chat:<id da mensagem> | commit:<sha>
  quote: null
pr: null               # link do PR quando running
updated: AAAA-MM-DD
---

# <id> — <título>

## Por que
<!-- qual critério de pronto do INTENT esta SPEC cobre. -->

## Escopo
<!-- o que entra; o que fica de fora (com a SPEC que cobre). -->

## Critérios de pronto
<!-- verificáveis; cada um aponta o gate que prova. -->
- [ ] 

## Gates
| Gate | Comando ou job | Onde | Passa quando |
|---|---|---|---|

## Decisão (A/B)
<!-- quando há medida: o que é A, o que é B, quantas repetições, qual métrica decide,
qual regressão bloqueia. A decisão final vai no PR, com os números e o link dos runs. -->

## Riscos e rollback
<!-- o que pode dar errado; flag LLMH_* ou revert. -->

## Perguntas para o owner
| # | Pergunta | Bloqueante | Resposta |
|---|---|---|---|
