# IDXm — prefill em lote com indexer QSA (2026-12-16)

Máquina: M3 Max (05f31e0b530b), em AC, sem outro processo de GPU, GPU sob `lockf -k /tmp/llmh-pack.lock`.

Servidor `serve` na porta 8116, com `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768` e spec MTP depth 2 (adaptativo). Cliente `bench/decode_bench/run_decode.py` (protocolo T-IDX v1), 64 tokens, N=3 + 1 warmup por contexto e servidor.

- **Base:** `pre-IDXm` = 254a562, compilado de `git archive`.
- **Novo:** árvore de trabalho da IDXm.
- **Clock:** IOReport (`/tmp/idxl/gpufreq.py`), porque `sudo`/powermetrics não estão disponíveis.
- **Pico de memória:** `/usr/bin/time -l` (peak memory footprint).

Dados brutos em `docs/tasks/TASK-003-artifacts/bench_IDXm.json`, por requisição e com as linhas `spec:` (drafted/steps/ms por passo).

## A/B 1 — 1K/8K/32K

Ordem base_a, new_a, new_b, base_b, new_c (32K). Semeadura MTP pelo plano por linha.

| Contexto | TTFT base | TTFT novo | novo/base | decode base | decode novo |
|---|---|---|---|---|---|
| 1K | 10,03 s | 1,613 s | 0,161 | 92,45 tok/s | 94,82 tok/s |
| 8K | 75,33 s | 11,69 s | 0,155 | 88,20 | 88,12 |
| 32K | 299,3 s | 47,24 s | 0,158 | 94,45 | 90,82 |

- **Clock** (MHz médio com GPU ocupada): base_a 1120, new_a 1260, new_b 1123, base_b 1154, new_c 1128.
- **Pico de memória:** base 19,08 GB; novo 18,48–18,50 GB.
- **32K:** 12 requisições em 3 servidores novos, 0 erros, 0 SIGKILL.

## A/B 2 — 1K/8K, depois da semeadura MTP em lote

Ordem base_a, new_a, new_b, base_b.

| Contexto | TTFT base | TTFT novo | novo/base | decode base | decode novo |
|---|---|---|---|---|---|
| 1K | 9,262 s | 1,378 s | 0,149 | 93,14 tok/s | 94,90 tok/s |
| 8K | 69,40 s | 11,20 s | 0,161 | 98,41 | 89,12 |

- **Clock:** base_a 1292, new_a 1284, new_b 1167, base_b 1075 MHz.
- **Novo por servidor:** new_a fez 1K 1,30–1,32 s e 8K 10,3–10,9 s; new_b fez 1K 1,44–1,45 s e 8K 11,2–11,9 s.
- **Erro no base:** o base_b teve 1 erro de UTF-8 incompleto no corte de 64 tokens, do binário base.
- **Pico de memória:** base 6,68 GB; novo 6,11 GB.

## Decode: ms por passo, mediana somando os dois A/Bs

| Contexto | base | novo | steps (mediana) base / novo |
|---|---|---|---|
| 1K | 18,56 | 18,41 | 36 / 36 |
| 8K | 18,31 | 18,85 | 37 / 38 |
| 32K | 18,52 | 19,14 | 35,5 / 34 |

O efeito em 8K/32K é misto por servidor. Está em aberto no relatório (`docs/tasks/_worker_reports/IDXm.md` §7.3).

## Decomposição do TTFT do novo (trace, antes da semeadura em lote)

| Prompt | tronco | semeadura MTP |
|---|---|---|
| 1K | 1,47 s | 0,17 s |
| 8K | 11,45 s | 0,25 s |

Com a semeadura em lote, a semeadura de 1024 linhas cai de 143 para 35 ms de GPU (parede ~166 → ~54 ms) e o cache MTP fica bit-idêntico.

## Observações

- As metas absolutas da spec (1K ≤ 1,5 s, 8K ≤ 10 s, 32K ≤ 45 s) dependem do clock. O número principal é a razão novo/base, ~0,15–0,16.
- Numa medição anterior, com clock mais alto, o novo fez 1,34 / 9,6 / 41,6 s, e o base também estava ~20% mais rápido.
