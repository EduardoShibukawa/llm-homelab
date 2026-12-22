---
kind: draft
spec: LH-I001-S01
updated: 2026-12-22
---

# DRAFT de LH-I001-S01

| # | Tarefa | Critério de aceite | Onde roda | Depende de |
|---|---|---|---|---|
| 1 | Bench grava erros no meio do stream e picos do `/metrics` (`bench_coding_agent.py`) | erro de stream aparece no JSON do turno; picos de swap, RSS, pressão e preempt no resultado; teste contra servidor falso | cloud | — |
| 2 | `scripts/bench_ab.py`: A e B alternados, cenários do escopo, mediana e diferença, home trocada por `~` | teste contra servidor falso passa; `--list` mostra os cenários | cloud | 1 |
| 3 | Workflow `llmh-bench.yml` (só dispatch, `machine_state.sh` antes e depois, artefato, linha `LLMH_BENCH_SUMMARY` também como `::notice`) | PR verde; depois do merge, um dispatch de `session8k` termina | cloud, mac | 2 |
| 4 | Baseline do `main`: batch8x8k 3x, session8k 3x, long44k 1x, quality 1x | runs verdes; estado inicial registrado em cada um | mac | 3 no `main` |
| 5 | Quebra da memória do 8x8k e lacunas de métrica | tabela no relatório; lacunas listadas para a S02 | cloud (análise) | 4 |
| 6 | Causa do turno 8 vazio | causa com o trecho do log no relatório | mac, cloud | 4 |
| 7 | Tabela de metas a partir dos relatórios do repo, com limites de hardware e motivo | cada meta cita o relatório de origem | cloud | 4 |
| 8 | Cenário de sessão real do pi a partir dos relatórios de uso | cenário descrito (contexto por turno, sessões simultâneas) e proposto para as S02–S04 | cloud | — |
| 9 | Relatório `docs/benchmarks/2026-12-2x-m2b-s01-baseline.md` e INTENT atualizado | critérios de pronto da SPEC marcados | cloud | 4–8 |
