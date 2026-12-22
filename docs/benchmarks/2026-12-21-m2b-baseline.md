# M2b baseline real (batch) — 2026-12-21

## Hipótese
O `/metrics.runtime` (M2b) expõe sinais suficientes para diagnosticar o incidente de batch: fila/slots, cache RAM/disk, prefill recente, decode/accept/rollbacks e principalmente ondas `batch_toks==0` (`waves_zero_tok_total` / `last_zero_tok_wave_wall_ms`) correlacionadas com pressão de memória/swap.

## Workload
- Comando: `python3 scripts/bench_real_batch.py --base-url http://127.0.0.1:8011 --model qwen4 --concurrency 1,2,4 --sizes 2048,8192,16384,32768 --max-tokens 64 --timeout 600 --out docs/benchmarks/2026-12-21-m2b-baseline-real-batch.json`
- Ambiente: AC power (`pmset`), `serve_process_count=1`, fila limpa antes do início (`queue_depth=0 active_slots=0`), lockf via script (`/tmp/llmh-bench.lock`), sem benchmark GPU concorrente.
- Nota: execução parcial (7/12 casos) — processo do bench foi morto (`process daemon stopped`) após 2x16384; JSON parcial salvo como final. O script não capturou TTFT/decode_tok_s por request (campos `null`) embora `total_s`/ok tenham sido registrados; precisa ajuste do parser SSE/usage.

## Baseline (resultado observado)
Fonte: `docs/benchmarks/2026-12-21-m2b-baseline-real-batch.json` (parcial).

| n | prompt | ok | wall_s | req totals (s) | followup (s) | swap_used_mb (after) | ram_hits delta | zero_tok_waves delta | last_zero_tok_wave_wall_ms |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 2048 | 1/1 | 3.25 | 3.25 | 2.26 | 2319 | 0 | 0 | - |
| 1 | 8192 | 1/1 | 9.27 | 9.27 | 31.28 | 2319 | 1 | 0 | - |
| 1 | 16384 | 1/1 | 22.93 | 22.93 | 16.77 | 2929 | 1 | 0 | - |
| 1 | 32768 | 1/1 | 47.17 | 47.16 | 30.57 | 5953 | 1 | 0 | - |
| 2 | 2048 | 2/2 | 2.04 | 1.02, 2.03 | 0.88 | 6225 | 2 | 0 | - |
| 2 | 8192 | 2/2 | 21.16 | 9.94, 21.16 | 1.51 | 5915 | 2 | 1 | 21148.55 |
| 2 | 16384 | 2/2 | 58.61 | 26.53, 58.61 | 3.25 | 7971 | 2 | 0 (cumul. 1) | 21148.55 |

## Delta / sinais
- **0-tok wave observado** em 2x8192: `waves_total` foi 0→1, `waves_zero_tok_total` 0→1, `last_zero_tok_wave_wall_ms=21148.55ms`, `last_wave_batch_toks=0`, `last_wave_steps=0` (capturado pelo M2b). Isso confirma o sintoma alvo.
- **Swap escalou fortemente**: 2319MB → 5953MB (1x32768) → 7971MB (2x16384), com `memory_pressure_level` ainda reportando 1 mas swap >85% do total reportado. RSS do serve chegou ~2.5GB.
- **Imbalance em concorrência 2**: em 2x8192 o segundo request levou 21.16s vs 9.94s (pareado com a onda 0-tok de ~21.15s). Em 2x16384 58.61s vs 26.53s.
- **Cache RAM hits** aparecem nos follow-ups/requests seguintes (`ram_hits` delta >0), sem disk hits/spill (disk tier não configurado/acionado neste recorte).
- **Medição incompleta**: TTFT/decode_tok_s por request ficaram `null` no JSON (bug de parsing SSE/usage no script) — baseline de latência precisa ser complementado.

## Teoria
A onda de ~21s com `batch_toks==0` em 2x8192 indica tempo de parede gasto sem progresso de decode (provável prefill/admissão/contensão interna durante a onda, coerente com o incidente). O crescimento agressivo de swap sob prompts grandes+sustentados sugere pressão de memória do KV/cache residente que amplifica stalls; o fato de `memory_pressure_level` permanecer 1 enquanto swap ultrapassa 85% indica que o gate de admissão não deve confiar só nesse sinal.

## Decisão
- **Manter** instrumentação M2b (`/metrics.runtime`) — ela capturou o 0-tok wave e o contexto de memória/swap.
- **Ajustar próximo (sem promover mudança de runtime ainda)**: (1) corrigir `bench_real_batch.py` para capturar TTFT/decode/usage do SSE real; (2) rodar baseline completo em janela controlada (menor pressão de swap, ou sequência com cooldown) para obter TTFT/p50/p95 e confirmar correlação 0-tok↔swap/queue; (3) investigar causa raiz da onda 0-tok no caminho batch (admissão/prefill chunk vs decode) antes de alterar política.
- **Sem regressão/promover**: nenhuma mudança de comportamento de runtime feita neste passo; sem benchmark adicional.

## Riscos / próximos passos
- Swap já alto no host; repetir carga grande pode degradar a máquina. Próximo bench deve monitorar `swap_used_mb`/pressure e abortar antes de critical.
- Falta TTFT real por request (parser). Corrigir script antes do próximo ciclo.
- Validar também `/metrics`/`/metrics/sessions` pós-carga para confirmar contadores acumulados.
