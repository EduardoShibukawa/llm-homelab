---
kind: spec
id: LH-I001-S01
intent: LH-I001
milestone: M2b
title: "Medir antes de mexer: bench no runner, erros e picos, baseline e metas"
state: running        # draft | aligned | approved | running | blocked | done | dropped
priority: 1
depends_on: []
needs_mac: true
draft: S01-medir-antes.draft.md
approval:
  by: owner
  at: 2026-12-22T15:13:15Z
  spec_hash: d42c716d8b06bc71c6f5c6337832115ce362270ea9e99fe468e79b7413291c7c
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEDqRvjWzSprzNRPRu3BHxFy
  quote: "4. Sim"   # resposta a "SPEC S01 do M2b: você confirma o texto com os itens 7 e 8, que entraram depois da sua aprovação?" (cmsg_01UxSukBWj4nVfUtqr2oC2zE3jW5yhBQGtHbkJEkTZggfZ); confirma a aprovação anterior ("3. Sim pode ser", cmsg_01UxSukBWj4nVfUtqr2oC2zEJ8nDYLzVjcaXpczF3CKQCb) com o texto atual
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/14
updated: 2026-12-22
---

# LH-I001-S01 — Medir antes de mexer

## Por que

Antes de mudar o KV (S02), o M2b precisa de números do runner que expliquem o swap do
8x8k, da causa do turno 8 vazio e de metas tiradas dos relatórios do repo. Hoje a conta do
KV (~2,6 GB em 8 × 16384) não explica os 8 GB de swap, e o bench não registra erros que
chegam no meio do stream. Cobre o critério "turno 8" do INTENT e prepara os demais.

## Escopo

Entra:
1. **Bench que não esconde erro:** `scripts/bench_coding_agent.py` grava, por turno, o erro
   que o servidor manda no meio do stream (status e código), e lê o `/metrics` durante a
   rodada para guardar os picos de memória, swap, pressão e preempt.
2. **A/B alternado:** `scripts/bench_ab.py` roda A e B alternados por repetição nos
   cenários session8k, session32k, quality, batch4x8k, batch8x8k, batch8x2k, long44k e
   long44kx2; cada rodada sobe o próprio `serve` sob o lock e derruba só o que subiu;
   resumo com mediana de cada lado e a diferença.
3. **Job no runner:** workflow `llmh bench (Mac GPU)` (`llmh-bench.yml`), só
   `workflow_dispatch`, com `machine_state.sh` antes e depois, artefato com os JSONs e os
   logs com a home trocada por `~`, e o resumo numa linha `LLMH_BENCH_SUMMARY {json}` no log
   e como aviso (annotation) do job, que a sessão na nuvem consegue ler.
4. **Baseline do `main`** no runner, depois que o item 3 estiver no `main`: batch8x8k 3x,
   session8k 3x, long44k 1x e quality 1x, com o estado inicial da máquina (swap, pressão)
   registrado em cada rodada.
5. **Quebra da memória** do 8x8k com o que o `/metrics` e a configuração mostram: pesos, KV
   contíguo, páginas do `paged_kv`, prefix cache, workspace de prefill. O que não for visível
   vira lista de lacunas para a S02 (sem mudar o engine aqui).
6. **Turno 8:** rodar o session8k com o bench novo e registrar a causa (erro do servidor,
   corte por orçamento ou outra), com o trecho do log.
7. **Tabela de metas** (resposta do owner, 2026-12-22): para cada cenário, a meta mais perto
   possível dos benchmarks de referência que já estão no repo (MTPLX em
   `docs/benchmarks/2026-12-10-decode-referencia.md` e `2026-12-20-llmh-vs-mtplx-full.md`;
   vLLM/PagedAttention, Sarathi-Serve, SGLang e llama.cpp em
   `2026-12-21-m2b-research-hypotheses.md`), e cada limite causado pelo hardware (M3 Max,
   48 GB) escrito com o motivo e a conta.
8. **Cenário de sessão real:** descrever o tamanho das sessões reais do pi com agentes locais
   (contexto por turno, número de sessões ao mesmo tempo) a partir dos relatórios de uso que
   já estão no repo (`docs/agentsview-metrics-analysis.md` e
   `docs/agentsview-metrics-deep-analysis.md`), para virar o cenário-alvo das SPECs
   seguintes. O 8x8k é só o bench inicial.

Fica de fora: qualquer mudança no engine (S02, S03), o A/B de uma mudança (S02–S04).

## Critérios de pronto

- [ ] Itens 1–3 no `main`, com teste do `bench_ab.py` contra um servidor falso no CI.
- [ ] Um run verde do `llmh bench (Mac GPU)` por cenário do item 4, com artefato e linha de
      resumo; nenhum caminho de home, IP, hostname ou porta do homelab nos artefatos.
- [ ] Relatório `docs/benchmarks/2026-12-2x-m2b-s01-baseline.md` com: mediana e dispersão de
      cada cenário, estado inicial de cada rodada, quebra da memória do 8x8k, causa do turno
      8, tabela de metas com fonte e limites de hardware com motivo, e o cenário de sessão
      real.
- [ ] INTENT LH-I001 atualizado com a tabela de metas (vira o "aceitável" das S02–S04) e
      com o cenário de sessão real.

## Gates

| Gate | Comando ou job | Onde | Passa quando |
|---|---|---|---|
| Teste do A/B | `python3 scripts/bench_ab.py` contra servidor falso (no CI do PR) | cloud | passa |
| Workflow válido | o próprio PR (sintaxe) e um dispatch depois do merge | cloud, mac | run completa |
| Baseline | `llmh bench (Mac GPU)`, cenários do item 4 | mac | runs verdes, 3 repetições onde pedido |
| Segredos e infra | secret-scan do repo e revisão dos artefatos | cloud | nada de home, IP, hostname ou porta do homelab |

## Decisão (A/B)

Não há decisão de promoção: a S01 só mede. O relatório diz o que os números indicam para a
S02 (onde está a memória, quanto o KV sob demanda pode tirar).

## Riscos e rollback

- O runner começou com 72% de swap depois do último job: cada rodada registra o estado
  inicial; se o swap inicial variar muito entre rodadas, o relatório diz e a meta usa só as
  rodadas comparáveis.
- O workflow só pode ser disparado depois de estar no `main`.
- Rollback: reverter o PR; nada muda no engine.

## Perguntas para o owner

| # | Pergunta | Bloqueante | Resposta |
|---|---|---|---|
| 1 | O processo de análise é o do `llmh-perf-loop` (instrumentar → analisar → hipóteses com condição e teste → priorizar → spec → judge → executar → A/B 3x → judge → decidir). A skill não está versionada no repo; quer que ela entre no repo? | não | — |
