---
id: TASK-000
title: "TASK-000: Harness de Referência"
type: task
status: active
layer: "6. Tasks & Execution Tracking"
updated: 2026-12-10
---

# TASK-000: Harness de Referência

## Objetivo
Construir o harness de paridade antes de qualquer forward pass. Sem isso, não há como verificar correção.

## Sub-tarefas

1. [ ] Instrumentar `qwen4_exp.py` com hooks na saída de cada bloco e nas entradas/saídas do HC
2. [ ] Listar flags exatas que desligam fusões (ex.: `MTPLX_FUSED_QSA_QKV`, `MTPLX_QWEN4_VERIFY_GLUE`, `MTPLX_QWEN4EXP_COMPILE`) e verificar determinismo run a run com elas
3. [ ] Verificar `exactness_baseline` do pack (MTP × AR) e anexar resultado
4. [ ] Calibrar tolerâncias: comparar MTPLX com fusões ligadas vs desligadas no mesmo pack (se KL > 1e-3, subir tolerância)
5. [ ] Dump teacher-forced por camada a partir do MTPLX (fusões desligadas)
6. [ ] Orçamento de disco dos dumps: 16 prompts × 512 tokens (~11 GB), guardar resto só como logits
7. [ ] Golden tests do tokenizer (centenas de conversas, encode/decode byte a byte)
8. [ ] Golden tests do encoder de chat (centenas de conversas, com tool calls e os 4 níveis de reasoning)
9. [ ] Golden tests de snapshot/rollback de GDN (2 slots; 4 na camada da PLE: conv, recorrente, PLE conv, histórico de n-gramas)
10. [ ] Golden tests de snapshot/rollback de QSA (raw_keys + pooled, incluindo meio de bloco) — nomear os dois casos históricos do QSA: append-only fora de sincronia e restore de sub-prefixo herdando pooled
11. [ ] Golden tests de snapshot/rollback de PLE (conv dilatada + histórico de n-gramas)
12. [ ] Golden tests de snapshot/rollback da cabeça MTP (QSACache próprio)
13. [ ] Script de comparação de logits/ativações (KL, top-1, erro relativo por bloco)
14. [ ] Script de comparação de greedy decode (com quase-empates)
15. [x] `decode_bench.py` neutro de engine (cliente OpenAI com SSE, tempo medido no cliente, 1 descarte + 5 medidas, servidor recém-iniciado, na tomada; prompt de `bench/decode_bench/prompts/decode_1k.txt`, 256 gerados, `temperature 0`, thinking off e variante `reasoning_effort=low`, `max_tokens` fixo; prefill 1K/8K/32K para TTFT) — `bench/decode_bench.py`, prompts + `SHA256SUMS`; prefill usa nonce por run para não medir cache de prefixo
16. [x] Medir MTPLX no decode_bench com o lançamento do item 22 e `--context-window 65536` (número de referência substitui "110 tok/s"): 101,1 tok/s off / 88,9 thinking low / 84,9 thinking high; TTFT 0,88 / 7,07 / 35,6 s; peak_phys 10,4 GB, Δswap 0; **ε = 5%**. Medido frio e com o session-bank isolado (ASR-001 seção "Cache de sessão em SSD"); a referência não vale se medida emendada a outra bateria. `docs/benchmarks/2026-12-10-decode-referencia.md`
17. [ ] Medir MTPLX no s2/e1 com N piloto = 36 e grader atual — aplicar o gate do ASR-001 (N calculado pelo p medido, timeout escalado, `graded`), `run_one.py --context-window 65536`, isolar o session-bank pelo procedimento do ASR-001 (seção "Cache de sessão em SSD") (PID via `kill -0`/`lsof`, sha256 do plist), ordem fixa das tarefas e `timeout_ref` 600 s (s2)/900 s (e1); só depois do item 22
18. [ ] Experimento de reuso de prefixo (metade 1: os dados vêm do request log do MTPLX (default ON, já parte da referência), copiado ao fim de cada braço e recortado pela janela de tempo de cada run (ou `session_id`). Alternativa offline: reconstrução a partir do `pi` `session.jsonl` com `encoding_qwen4.py`. É proibido instrumentar o servidor, o plist ou as env vars. Metade 2: **estimativa analítica**, sem depender de knob do SessionBank em RAM: por run, `wall_step_sem_reuso(run) = elapsed_s/steps + média_turnos(cached_tokens_i / prefill_tok_s(cached_tokens_i))` — usar `cached_tokens`, não o prefixo teórico, para não contar duas vezes o re-prefill de um miss; comparar a mediana sobre as runs do item 17 com a mediana de `wall_step_ref`; o prefill tok/s vem do decode_bench em 1K/8K/32K, interpolado em log(L), e acima de 32K usa a taxa de 32K (conservador contra "reuso entra"), com a fração de turnos > 32K registrada; abaixo de 1K usa a taxa de 1K. Regra: se a estimativa piorar > +20%, o reuso entra no MVP: +1 sem append-only, +2–3 sem com snapshot). A variante `--ssd-session-cache off` é chamada "SSD off", não "sem reuso", e serve só de diagnóstico. Não decidir por tok/s
19. [ ] Inventário de ops a partir de `qwen4_exp.py` (tabela op → forma → dtype → kernel MTPLX)
20. [ ] Re-estimativa da Fase 0 por rota (a partir do inventário de ops)
21. [x] Checklist de medição (contexto fixo, na tomada, nenhum outro servidor) — `docs/benchmarks/CHECKLIST.md`
22. [x] Congelar o lançamento do MTPLX de referência (conferido nas v9, v10 e v11): plist em `bench/mtplx/local.mtplx.qwen4.plist` (sha256 `4cb1ee07…`), `--depth 2`, commit `3e6782b` + diff `9191a744…`, `_engine*.so` (`ce972b42…`, module 0.6.4), fingerprint do venv (`bdf481cb…`), mlx/mlx-metal 0.32.2/mlx-lm 0.31.3, hashes do pack (`config.json`, `mtplx_runtime.json`, `model.safetensors.index.json`, `.mtplx-source.json`, `tokenizer_config.json`, `generation_config.json`, `encoding_qwen4.py`, `tokenization_qwen4.py`, `tiktoken.model`) + `tokenizer_template_hash`, e bloco do ASR-001 conferido com `launchctl print`
23. [x] Confirmar em tempo de execução que `--thinking high` chega como `high` no caminho `qwen4_moe` (teto 6144 com tools, novelty-close ativo) e que `medium` vira `low`; o `/health` anuncia o codec do backend, não o do request — confirmado: high→high 6144, medium→low 1536, minimal→thinking off, low→low 1536, xhigh→xhigh 12288; `/health` lista xhigh/medium/low e não lista `high`. `bench/effort_check.py` + `docs/benchmarks/2026-12-10-effort-check.md`
24. [x] Wrapper do gate (`bench/gate/run_gate.py`, testes a–e em `bench/gate/test_run_gate.py`; por run): passar `--context-window 65536 --thinking high --temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.1 --presence-penalty 0 --seed <s_i> --timeout 1800`, usar diretório de saída por run (sem pular cache `{harness}_{task}.json`), não aplicar `TASK_TIMEOUTS` do `run_batch.py` (usar `timeout_ref` 600 s em s2/egd4 e 900 s em e1/c1), aplicar o `timeout_engine` post hoc (`passed` e `elapsed_s ≤ timeout_engine`), excluir runs com `steps = 0` da mediana de wall_step (por tarefa e por braço), manter o session-bank como parte da referência e gravar os Δ de `restore_hits`/`restore_misses`/`ram_hits`/`ssd_hits` por run, `wall_step = elapsed_s / steps` e os campos do ASR-001. Testes do wrapper: (a) `wall_step_engine = 2 × wall_step_ref` e decode igual → `timeout_engine = 2 × timeout_ref` (s2/egd4 1.200 s; e1/c1 1.800 s); (b) decode 2× mais lento e wall igual → o mesmo; (c) as duas razões 4× → teto de 1.800 s; (d) engine mais rápido → piso = `timeout_ref`; (e) run com `steps = 0` excluída da mediana e listada
25. [x] Classificador de tool-calling (`protocol_failures()` + `summarize` em `bench/gate/run_gate.py`): parse da sessão do `pi` para JSON inválido, tool desconhecida e argumento fora do schema; contar runs com ≥1 ocorrência nas 4 tarefas (`s2_kv_wal`, `egd4_webhook_api`, `c1_cli_query`, `e1_etl_pipeline`) e reportar taxa agregada com N/4 por tarefa

## Critérios de aceite

- [ ] Flags de fusão listadas e determinismo verificado run a run
- [ ] exactness_baseline do pack verificado (MTP × AR)
- [ ] Tolerâncias calibradas (MTPLX com fusões ligadas vs desligadas)
- [ ] Dump de ativações por bloco + logits finais disponível (MTPLX, teacher-forced)
- [ ] Golden tests do tokenizer: ≥ 100 conversas, encode/decode byte a byte
- [ ] Golden tests do encoder: ≥ 100 conversas, com tool calls e reasoning levels
- [ ] Golden tests GDN: snapshot/restore/rollback verificados (2 slots; 4 na camada da PLE)
- [ ] Golden tests QSA: snapshot/restore/rollback verificados (incluindo meio de bloco)
- [ ] Golden tests PLE: snapshot/restore/rollback verificados (conv dilatada + histórico de n-gramas)
- [ ] Golden tests cabeça MTP: snapshot/restore/rollback verificados
- [ ] Script de comparação de logits/ativações funciona (KL, top-1, erro relativo por bloco)
- [ ] Script de comparação de greedy decode funciona (com quase-empates)
- [ ] `decode_bench.py` funciona, com prompt versionado (sha256) e mede MTPLX (número de referência)
- [ ] MTPLX medido no s2/e1 com N piloto = 36, N do gate pela regra do ASR-001, `graded` e grader atual
- [ ] Comando de lançamento congelado (plist copiado no repo, sha256, commit + diff, `_engine*.so`, venv e pack) e idêntico ao ASR-001
- [ ] Decisão de reuso de prefixo registrada (estimativa analítica de wall por step, limiar +20%)
- [ ] Wrapper do gate grava os campos do ASR-001, seeds distintas, `--context-window 65536` e Δswap; mediana de `wall_step` por tarefa; testes (a)–(e) documentados
- [ ] Classificador de tool-calling implementado e taxa agregada reportada
- [ ] Cache de sessão parte da referência, isolado antes de cada braço (0 entradas), com Δ`restore_hits`/`restore_misses`/`ram_hits`/`ssd_hits` por run; variante "SSD off" só como diagnóstico
- [ ] Inventário de ops concluído (tabela op → forma → dtype → kernel MTPLX)
- [ ] Re-estimativa da Fase 0 por rota concluída
- [ ] Effort/teto do MTPLX confirmado (item 23) e registrado no ASR-001
- [ ] Checklist de medição documentado

## Dependências

- MTPLX disponível (referência) — NÃO depende da Fase -1 (harness é Python sobre MTPLX, gera artefatos neutros)
- Pode rodar em paralelo com a Fase -1
- Checkpoint-alvo: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`

## Referências

- MTPLX: `qwen4_exp.py` (implementação de referência)
- MTPLX: `gdn_capture.py` (GDN state-capture verify)
- MTPLX: `scripts/deepseek_v4_op_census.py` (modelo de inventário de ops)
- MTPLX: `qwen4_m4_geometry.py` (geometria do modelo)
- LiveBench: `run_one.py` (medição de tok/s — mas é tarefa de agente, não microbench)
- LiveBench: `REPORT_BY_EFFORT.md` (evidência de tok/s e memória em agente)
- Referência secundária: HF `qwen4_moe` camada a camada (pesos desquantizados, entrada capturada do dump)
- Estimativa: 2.5-3 semanas