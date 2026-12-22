---
kind: intent
id: LH-I000            # LH-I<nnn>
title: ""
state: open            # open | aligning | active | done | dropped
priority: 2            # 1 (mais alta) a 4
requested_at: AAAA-MM-DD
source: ""             # de onde veio: "chat do owner, AAAA-MM-DD" ou "handoff <nome>"
milestones:            # só agrupa SPECs, para o resumo de progresso
  - id: M1
    title: ""
    specs: []          # ids de SPEC
updated: AAAA-MM-DD
---

# <título>

> Leia junto o intent geral do repo, a chave `pause` e a regra de segredos
> ([intents/README.md](../README.md#leia-junto)).

## Objetivo
<!-- goal: uma ou duas frases, nas palavras do owner. -->

## Para quem
<!-- users: quem usa o resultado. -->

## Contexto
<!-- context: onde estamos hoje, com links para código, docs e evidência. -->

## Critérios de pronto
<!-- success: verificáveis, com número quando der. Cada um diz qual SPEC o cobre. -->
- [ ] 

## Gates
<!-- comandos ou jobs que provam o pronto; onde roda (cloud | mac). -->
| Gate | Comando ou job | Onde | Limite |
|---|---|---|---|

## Restrições
<!-- constraints: regras do repo, flags, orçamento, o que não pode quebrar. -->

## Não-objetivos
<!-- non_goals -->

## Suposições
<!-- assumptions: o que estamos supondo sem ter checado. -->

## Perguntas abertas
<!-- open_questions: bloqueante (sim/não), resposta do owner com data. Nenhuma SPEC é
aprovada com pergunta bloqueante sem resposta. -->
| # | Pergunta | Bloqueante | Resposta |
|---|---|---|---|

## SPECs
| SPEC | Título | Estado | Depende de |
|---|---|---|---|
