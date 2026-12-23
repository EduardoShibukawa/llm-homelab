# HANDOFF — Plano Engine Qwen4-35B-A3B

> **Atualização 2026-12-22 (auditoria):** este arquivo é um snapshot de 2026-12-10 a 2026-12-14 (V1, T-IDX até IDXf).
> O trabalho seguinte (refatoração ARQ, batching M2, UI `palco`, plano `choro`) está em [`docs/handoff/`](docs/handoff/)
> (o mais novo: `2026-12-21-choro-master-execution-plan.md`) e em `docs/specs/2026-12-21-*`.

**Data:** 2026-12-10
**Projeto:** llm-homelab (`/Users/shibuka/Projetos/llm-homelab`)
**Status:** **V1-decode CONCLUÍDA em 2026-12-14** (gate V16a PASS; tag `v1`), ver seção "V1" abaixo; Fase −1 **DECISÃO DE LINGUAGEM FECHADA; ROTA MLX-C COMO HIPÓTESE PADRÃO** (2026-12-10), TASK-000 itens 15–16, 21–25 concluídos (1–14, 17–20 pendentes); Fase 0 bloqueada até execução dos itens pendentes da TASK-000 E validação da rota mlx-c no início da Fase 0.

## V1 (2026-12-14) — decode Metal+MTP contra MTPLX, gate V16a PASS

- **Resultado:** decode `off` **98,98 tok/s** (0,986× MTPLX, piso 95,375) e thinking `high` **96,92 tok/s** (1,149× MTPLX, piso 80,149). `Δswap = 0 MB`; E2E rígido e paridade MTP × AR repetidos no mesmo commit. Gate completo em `docs/benchmarks/2026-12-xx-gate-v1.md`; tag `v1` em `e919e59`.
- **Emendas revisadas pelo owner (2026-12-14):** E5, E6 e E8/E8.1 **aprovadas**; a regra da E8 foi aplicada às seis métricas perf criadas depois (eps de 1,25% do best). Ver `docs/tasks/_runner/DECISIONS.md`.
- **V17 fechada (juiz PASS):** chunk do prefill 512 → 1024. TTFT 1K **1,1880 s** (juiz: 1,1967 s) contra meta de 1,25 s; prefill **861,9 tok/s** de 785,3. Servidor MTP depth 2: TTFT 1,614 s, decode 100,54 tok/s, `Δswap = 0`. `ratchet.json` promovido (eps = 1,25%).
- **V18 fechada (memória):** `QsaWorkspace::new_prefill` (o scratch de 2-pass do prefill caiu de 2048 para 64 MiB), capacidade `min(rows, chunk)` e pool da arena em 1,5×. Pico de `phys_footprint` do servidor no mesmo pedido: **2637 → 2313 MB** (−324 MB). Gate `v12_prefill` 5/5, workspace 74 suítes ok, 1K mediana **1,1807 s**. Ver `docs/tasks/_worker_reports/V18.md`.
- **V16a re-rodada:** decode `off` **99,99 tok/s** (V16a 98,98), `thinking high` 95,75, TTFT 1K 1,737 s. `peak_phys_gb` **2,282** aceito pelo owner como novo best (troca: −8,9% de TTFT, +1% de decode off, +2,8% de pico; workspace do chunk 1024 usa 700 MiB). Ver `DECISIONS.md` e `bench_V18_mem.json`.
- **Lacunas que ficam:** o aliasing foi medido e rejeitado (números idênticos, pico 42 MB pior); chunk 2048 não rende; sobrepor CPU/GPU tem teto medido de 3% (36 ms); cap de 2.048 tokens e TTFT 8K/32K/65K n/d → trilha **T-IDX** (IDXa indexer QSA + cap configurável).
- **IDXb (indexer QSA na GPU, em andamento, commits `ec5f317`/`c1de5ea`):** pooling, pontuação, top-k paralelo, preparação das consultas e pesos do pack, todos com paridade contra o `qwen4_exp.py`. Top-k em 16.384 blocos: **5,821 → 0,508 ms** (11,5×), e 111,697 → 0,220 ms no caso com empate. Cadeia completa na camada 11 do pack: consulta preparada 3,5e-7, blocos pooled exatos, seleção igual ao oráculo em 64/64 linhas. Falta ligar no passo de decode e a atenção esparsa. Ver `docs/tasks/_worker_reports/IDXb.md`.
- **Caminho rápido:** `cargo test --workspace` no `engine/` e `python3 docs/tasks/_runner/ratchet.py check`.

## Objetivo do projeto
Criar um inference engine próprio (Rust + Metal/MSL) para Apple Silicon (M3 Max), otimizado para Qwen4-35B-A3B, com tok/s ≥ 130 (stretch), thinking on/off, sampling controls nativos, tool-calling, API OpenAI-compatible, documentação completa e harness de verificação.

## Estado atual (docs corrigidos até v12; TASK-000 em execução)

### Correções aplicadas (v6 … v11)
- V6-1..V6-7 aplicados; a v7 achou três problemas altos no gate e eles foram corrigidos
- **V7-1:** plist real congelado no ASR-001 (ProgramArguments + EnvironmentVariables literais), `--depth 2`, commit `3e6782b` + sha256 do diff, plist com sha256
- **V7-2:** gate fixa harness `pi` (sem hkit), `--thinking high`, sampling, tarefas e lista de seeds distintas nos dois braços
- **V7-3:** decisão = timeout escalado (`timeout_ref × (tok_s_ref / tok_s_engine)`, piso 600 s, teto 1.800 s), campo `graded`; orçamento em tokens fica como melhoria futura
- **V7-4/V7-5:** IC de Newcombe bilateral de 90%; poder corrigido (p=0,89 → 83,4%; p=0,81 → 69,7%, N mínimo 47)
- **V7-6:** tool-calling com métrica e regra de p_ref < 0,3 (informativo)
- **V7-7:** memória por Δswap = 0 na janela, não swap absoluto; `run_one.py --context-window 65536`
- **V7-8..V7-17:** item 16 depois do 22, casos históricos no item 10, critérios de 18/22/23, reuso por TTFT/wall, prompt versionado, rota com passo de verificação, cronograma do zero, δ unificado, SPEC-001, fases 3/4
- **V8-x:** hashes do binário nativo (`_engine*.so`), venv e pack; item 24 (wrapper do gate) e 25 (classificador de tool-calling); decisão do session-bank; novelty-close corrigido; taxa do gate = `passed`
- **V9-x:** session-bank como parte da referência (Δ`restore_hits` por run, sem descarte); `minimal` desliga o thinking; N dividido igualmente entre as 4 tarefas; `e1` e `c1` sem `TASK_TIMEOUTS`; hashes do tokenizer e `.mtplx-source.json`
- **V11-x:** razão de wall corrigida (`wall_step_engine / wall_step_ref`), `steps = 0` excluído, item 18 por run com log(L), isolamento com PID e sha256 do plist, Δ de `cold_tier`
- **V10-x:** metade 2 do item 18 por estimativa analítica (sem knob de RAM); comparador primário = MTPLX com cache e variante "SSD off" só diagnóstica; session-bank isolado antes de cada braço; `timeout_ref` 600 s (s2/egd4) e 900 s (e1/c1); wall_step e timeout post hoc; hashes do encoder
- Greps da v6, v7, v8, v9, v10 e v11 rodam vazios

### Implementação iniciada (2026-12-10)
- **Item 15:** `bench/decode_bench.py` (SSE, timing no cliente, 1 descarte + 5 medidas, `temperature 0`, 256 tokens, thinking off/`reasoning_effort=low`, prefill 1K/8K/32K com nonce por run para furar o cache de prefixo, `/health` e sha256 no JSON) e prompts versionados `bench/decode_bench/prompts/{decode_1k,prefill_8k,prefill_32k}.txt` + `SHA256SUMS`.
- **Item 21:** `docs/benchmarks/CHECKLIST.md`.
- **Item 24:** `bench/gate/run_gate.py run` (saída por run, `--context-window 65536`, sampling fixo, `timeout_ref`, `timeout_engine` post hoc, Δswap, Δ`restore_hits`/`restore_misses`/`ram_hits`/`ssd_hits`, mediana de `wall_step` excluindo `steps=0`). Testes (a)–(e) em `bench/gate/test_run_gate.py`, 5/5 passando.
- **Item 25:** `protocol_failures()` no `run_gate.py` e `summarize` com taxa agregada N/4 por tarefa.
- **Item 16 (preliminar):** `docs/benchmarks/decode_bench_20261210T045143Z_preliminar-v2-servidor-quente.json` — decode 92,3 tok/s (off) e 100,6 tok/s (thinking); TTFT 0,90/6,98/35,35 s (off) e 0,94/7,12/41,46 s (thinking) em 1K/8K/32K. **Não é a referência:** servidor não foi reiniciado; falta o run limpo do item 16.

### Decisões de método (v7 + v8 + v9 + v10 + v11)
- **Gate:** harness `pi` + `--thinking high`; N piloto 36 e N final pela regra do ASR-001; seeds distintas por run, iguais nos dois braços.
- **Orçamento:** timeout escalado por `max(tok/s, wall por step)`; MTPLX 600 s (s2/egd4) e 900 s (e1/c1), engine até 1.800 s; `graded` diagnóstico; timeout aplicado post hoc.
- **Lançamento:** serviço `local.mtplx.qwen4` com o plist congelado (`--depth 2`, `--profile turbo`, `--allow-swap`, env vars); commit + diff registrados.
- **Memória:** 65.536; Δswap = 0 na janela; 86.016 só sem swap e abaixo do guard.
- **Session-bank:** parte da referência, isolado antes de cada braço; Δ`restore_hits`/`restore_misses` por run; variante "SSD off" só diagnóstica.
- **Tool-calling:** 4 tarefas nomeadas, classificador de protocolo, taxa agregada com N/4 por tarefa.
- **Velocidade:** taxa do gate conta `passed`; `graded` é diagnóstico; V1 usa margem ε calibrada no item 16.

### Pendências de texto (V6-1, V6-2, V6-3) — FECHADAS NA v7
- V6-1: timeout escalado decidido e `graded` corrigido.
- V6-2: o comando antigo (profundidade errada, só flags) foi substituído pelo plist literal.
- V6-3: protocolo 65.536 e cliente alinhado; critério de swap corrigido.

### Decisões-chave
- MTPLX é Apache 2.0 (não proprietário); portar código é permitido mantendo aviso e NOTICE.
- Qwen4-35B-A3B é híbrido: GDN (30 camadas) + QSA (10 camadas) + PLE (1 camada) + HC (4 fluxos) + MoE (256 experts, top-8).
- Zig não compila para Metal; shaders são MSL; API Metal é Objective-C; Rust chama via objc2-metal.
- async/await removido no Zig 0.11; usar tokio (Rust).
- **Linguagem decidida na Fase -1: Rust** (async/await maduro, ecossistema ML, IA gera bem). Zig descartado por std instável, async removido, IA gera mal — **medido com Zig 0.17.1**; performance virtualmente idêntica ao Rust (diff ≤ 1.3%).
- **Rota híbrida (mlx-c) selecionada como padrão** (API C pura em `/private/tmp/mlx-c/mlx/c/*.h` expõe `mlx_quantized_matmul`, `mlx_gather_qmm`, `mlx_fast_metal_kernel_new`); do zero só se FFI inviável.
- Fases reordenadas: −1 ∥ TASK-000 → 0 (forward + paridade + tokenizer/encoder + API) → 1 sampling/thinking → 2 tool-calling → gate MVP → 3 KV/estado/prefix → 4 kernels → 5 MTP → gate V1 → 6 polimento.
- Paridade é método da Fase 0, não fase posterior. Bit-exato só MTP × AR no mesmo caminho; para sampling, preservação de distribuição.
- thinking_budget = teto (convenção de mercado); min_thinking_tokens = mínimo (experimental, desligado por padrão).
- PRDs 002-004 reclassificados como experimentos paralelos no MTPLX.
- Checkpoint-alvo: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (pack MTPLX, q4/g64 com q8 misto).
- Referência de paridade: MTPLX (`qwen4_exp.py`), não mlx-lm (que não tem Qwen4).

### Config de teste
- temp 0.3, top_k 64, top_p 0.95, min_p 0.1, pp 0.0; seeds distintas por run (mesma lista nos dois braços), não uma seed única.
- Protocolo OFAT: peneira em s2_kv_wal, confirmação em e1_etl_pipeline; diferença só conta se superar dispersão entre 2 reps da baseline e repetir na segunda task.

### Próximo passo na nova sessão
1. Reiniciar o MTPLX com o plist congelado e rodar o decode_bench limpo (item 16); a medição preliminar já existe e serve só para calibrar o fluxo.
2. Item 17: rodar `bench/gate/run_gate.py run --arm mtplx --tasks s2_kv_wal,e1_etl_pipeline --n 36` com o session-bank isolado pelo procedimento do ASR-001 L96 (com checagem de PID via `kill -0`/`lsof` e sha256 do plist); N final pela regra do ASR-001.
3. Item 23: confirmar `high` → 6144 com tools e `medium` → `low`; `minimal` desliga.
4. **Fase −1: DECISÃO DE LINGUAGEM FECHADA (Rust); ROTA MLX-C COMO HIPÓTESE PADRÃO** (2026-12-10): Spike v2 com 80 kernels encadeados (encadeamento real, 80 matrizes distintas > SLC):
   - Rust + objc2-metal: 12.6 GB/s CPU, 16.2 µs marginal cost/kernel (trivial 64x64), p10/p90/mediana
   - Zig 0.17.1 + objc_msgSend: 12.7 GB/s CPU, 14.5 µs marginal cost/kernel (trivial 64x64), p10/p90/mediana
   - MLX (mlx-c path): 278 GB/s (cache SLC), 8.1 µs marginal cost/kernel (trivial 64x64), p10/p90/mediana
   - Decisão no ADR-002: **Linguagem = Rust**, **Rota = mlx-c hipótese padrão (a validar no início da Fase 0 com FFI real)**. Zig medido: diff ≤ 1.3% vs Rust; descartado por produtividade, não toolchain.
   - mlx-c não compilado (requer Xcode completo); clonado em `/private/tmp/mlx-c` commit `3a68346`.
5. No início da Fase 0: compilar mlx-c, gerar bindings Rust (`bindgen`), medir FFI overhead vs MLX Python. Se overhead < 10%, confirmar rota mlx-c.
6. Liberar a Fase 0 quando TASK-000 passar nos critérios (itens 1–14, 17–20 pendentes) E rota mlx-c validada.

### Arquivos-chave
- `docs/ASRs/ASR-001-performance.md` (gate, lançamento congelado, memória)
- `docs/tasks/TASK-000-harness.md` (itens 16/17 bloqueados até o 22)
- `docs/reviews/2026-12-10-validacao-fase-menos-1-r2.md` (revalidação Fase −1 do Opus — G1–G11)
- `docs/reviews/2026-12-10-validacao-fase-menos-1.md` (validação Fase −1 do Opus — F1–F7)
- `docs/reviews/2026-12-10-validacao-plano-engine-v12.md` (validação v12 do Opus — V12-1..V12-6)
- `docs/reviews/2026-12-10-validacao-plano-engine-v11.md` (validação v11 do Opus)
- `docs/reviews/2026-12-10-validacao-plano-engine-v10.md` (validação v10 do Opus)
- `docs/reviews/2026-12-10-validacao-plano-engine-v9.md` (validação v9 do Opus)
- `docs/reviews/2026-12-10-validacao-plano-engine-v8.md` (validação v8 do Opus)
- `docs/reviews/2026-12-10-validacao-plano-engine-v7.md` (validação v7 do Opus)
- `docs/reviews/2026-12-10-validacao-plano-engine-v6.md` (validação v6 do Opus)
- `docs/reviews/2026-12-10-validacao-plano-engine-v5-conferencia.md` (conferência independente da v5)
- `docs/PLANO_ENGINE.md` (plano principal)
- `docs/ADRs/001-stack-choice.md` (stack choice)
- `docs/ADRs/002-language-choice.md` (linguagem choice)
- `docs/specs/SPEC-001-api.md` (API OpenAI-compatible)
- `docs/specs/SPEC-002-hybrid-state.md` (estado e topologia do Qwen4)

### Contexto importante
- MTPLX: porta 8010, modelo `mtplx/mtplx-qwen4-35b-a3b-bare-speed`, patch ativo, ~69-73 tok/s (thinking off/on), Apache 2.0.
- oMLX: modelo `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (31 GB), porta 8011 quando pronto, 97.9 tok/s (warm), parado.
- MTPLX tok/s: ~110 (thinking off, microbench sem protocolo). Em agente: 68-80 tok/s.
- Qwen4-35B-A3B: híbrido (GDN 30 + QSA 10 + PLE 1 + HC 4 + MoE 256/top-8), ~3B params ativos, 4-bit ~1.7-2 GB/token.
- Teto teórico AR no M3 Max: ~140 tok/s (400 GB/s × 70% eficiência). Realista: 90-110 tok/s. 130 tok/s é stretch (requer MTP).
- Tokenizer Qwen4: tiktoken BPE + encoder de chat em Python (814 + 351 = 1.165 linhas, com parser de tool calls).
- LiveBench: `s2_kv_wal` (peneira), `e1_etl_pipeline` (confirmação). Hidden tests.
- Metal cap: 37.4 GB. Aumentar para 46694 dá ~46 GB.
- Zig 0.17.1 instalado via Homebrew (`/opt/homebrew/bin/zig`); spike Zig + Metal executado com sucesso (resultados em `spike/phase_minus_1/results/zig_metal_chained_v2.json`).
- Pack MTPLX: 5 shards (21.1 GB) + mtp.safetensors (0.57 GB) + ngram-table.safetensors (12.8 GB) + model-vision.safetensors (0.89 GB).
- QSA cache: KV + raw_keys (comprimento total, 1×128/token) + pooled (÷4). Seleção: top budget/ratio blocos completos + cauda incompleta.
- PLE: 4 slots de cache (GDN conv, GDN recorrente, PLE conv dilatada com 9 posições, histórico de n-gramas) — só na camada da PLE (índice 1).
- Quantização mista: routed q4/g64, shared q8/g64, MTP q4/g32, n-gram q4/g32.
- Memória: ~25.5 KB/token de KV (20 + 2.5 + 0.6 + cabeça MTP). Em 262K: ~6.6 GB. Em 1M: ~26 GB.
- MTPLX em agente: 68-80 tok/s, pico de memória 40-44 GB, e1 passa 2/36 (grader mudou depois), s2 passa 32/36.
- Exactness baseline do pack: `pending_full_load`.
- Grader do e1 mudou (timestamp aceita Z ou +00:00); 10 das falhas eram desse formato.
- MTPLX teto de raciocínio por effort vem desligado por padrão (só vale com --agent-thinking-budget auto ou MTPLX_THINKING_BUDGET, e só em requests com tools).
- MTPLX das rodadas de base rodou com --context-window 65536 --ssd-session-cache on --clear-cache-every 1024 --agent-thinking-budget auto --depth 2 (plist de 2026-12-08; a suíte low é anterior e não foi verificada).
- run_one.py corta cada run em 600 s de relógio; no s2 as falhas de base são timeout, e o gate passa a usar timeout escalado + `graded`.
- V6-1: resolvido na v7; timeout escalado decidido. O poder depende do p_ref medido, não de 85% fixo.
- V6-2: resolvido na v7; plist literal + commit `3e6782b` + sha256 do diff no ASR-001.
- V6-3: resolvido; protocolo = janela do servidor (65.536), memória por Δswap.
- V6-4: decisão de rota saiu da Fase −1; devolvida.
- V6-5/6/7: resolvidos (SPEC-001 com uma cadeia, Fase 4 sem MTP × AR, números/ponteiros).
- C_conv = 8192 (qwen4_exp.py:763-769).
- Pack kl_vs_bf16: KL médio 0,045, p95 0,21, top-1 94,5%.
- grep da v5 e conferência voltam vazios (limpeza mecânica completa).

### Validações Opus 5.5
- v1: APROVADO COM RESSALVAS (bloqueantes)
- v2: APROVADO COM RESSALVAS para Fase -1, NÃO APROVADO para Fase 0
- v3: Fase -1 aprovada, TASK-000 com ressalvas, Fase 0 ainda não
- v4: Fase -1 e TASK-000 aprovadas; Fase 0 libera com TASK-000 após B1-B5
- v5: Fase −1/TASK-000 aprovadas; Fase 0 ainda bloqueada (B1 quase fechado, B2/B3/B5 parciais, B4 com erro novo: só a camada da PLE tem 4 slots)
- v6: Fase 0 ainda bloqueada; 2 novos problemas de alta severidade no gate (V6-1 timeout de 600 s, V6-2 config de lançamento do MTPLX não fixada)
- v7: Fase −1 aprovada; TASK-000 aprovada só para 1–15/19–21; 3 bloqueantes altos (lançamento, harness/seeds, orçamento); corrigidos
- v8: sem bloqueante alto; 5 médias de execução (binário nativo/venv/pack, wrapper do gate, classificador de tool-calling, cache SSD, novelty-close); Fase 0 ainda não
- v9: Fase −1 APROVADA; TASK-000 aprovada para 1–16, 18 (metade 1), 19–23 e 25; 1 média (regra do session-bank) + 7 baixas, corrigidas
- v10: Fase −1 APROVADA; TASK-000 aprovada para 1–17, 18 (metade 1), 19–25; 2 médias + 5 baixas, corrigidas
- v11: Fase −1 APROVADA; TASK-000 aprovada para 1–23 e 25, item 24 com ressalva; 1 média (razão de wall invertida) + 3 baixas, corrigidas
- v12: Fase −1 APROVADA; TASK-000 APROVADA (1–25), sem ressalva alta ou média; 6 baixas, corrigidas. Fase 0 depende de execução

### Nota
- Validação com Opus 5.5 (não 4.5, considerado fraco para judge).
- presence_penalty recomendado = 0.0.
- Comparar oMLX e MTPLX em todos os efforts.
- Cronograma por rota (mlx-c vs do zero) e por dedicação (full-time vs meio período).
- Usuário fala português; responder em português.
- Não editar tasks/ nem run_one.py com a suíte rodando; não reiniciar MTPLX enquanto a suíte roda; sem push/deploy.
- Item 17 só depois das correções V12-3/4/5 (pedem o que é gravado nas runs do piloto); item 24 só depois de V12-1/2 (testes do wrapper e mediana por tarefa).

### T-IDX — estado em 14/12/2026 (IDXc)

- `BlkQsa` ganhou `attach_indexer`/`indexer_enabled`; com o indexer ligado
  (`LLMH_QSA_INDEXER=1`) a camada escolhe blocos por consulta e a atenção lê
  só os escolhidos mais a cauda incompleta (`k_attn_sparse`).
- Cache KV e do indexer sobem para 8192 tokens com o indexer ligado
  (`LONG_CONTEXT`, `MAX_KV_CAP` 8192); sem ele o teto denso (2048) fica.
- Prefill também usa a atenção esparsa quando o indexer está ligado.
- `/health` reporta `context_limit=8192`, `kv_cap_requested`, `indexer=true`,
  `indexer_block_topk=512`.
- Juiz IDXc: VERDICT FAIL (3 bugs criticos: BufView::rebind offset absoluto
  corrompia Arena; RoPE=0 no pooling incremental; stride mismatch em
  block_ids/valid). Corrigidos em IDXc-fix (commit cc825e6).
- Plano fundido reativado com indexer ligado (PlanConcurrent): 2112->956
  dispatches, 0 unknown_kernels, 70 pos_patches exatos, bit-exato vs
  LegacySerial (rel_l2=0 em 40 tokens).
- Medição real: prefill 8K caiu de ~408 s para 302,9 s (-25,8%); 1K 21,8 s
  (vs 28,4 s). Texto coerente, sem NaN.
- Testes: `idxb_sparse.rs` rel_l2 3,633e-3; `idxc_plan.rs` (novo) valida
  plano fundido vs serial. `cargo test --workspace` = 79 suites ok; ratchet OK.

### Estratégia de modelos (orquestração, 14/12/2026)

- Tarefas simples (docs, testes, small edits): pi com modelos gratuitos (MiniMax, Nemotron, GLM). Barato e rápido.
- Tarefas complexas (kernels, fusão, bugs de memória): OpenCode Go com DeepSeek. Melhor raciocínio.
- Juiz: sempre família diferente do worker. Pool: MiniMax, Nemotron, DeepSeek. Se worker for DeepSeek, juiz usa MiniMax/Nemotron.
- Orquestrador: Freebuff (esta sessão). Claude só valida no fim.
- Runners: worker.sh (default DeepSeek), judge.sh (pool com DeepSeek), runoc.sh, autopilot.sh (default DeepSeek).

### IDXe (14/12/2026) — PASS

- Contexto longo: 8K → 32K (LONG_CONTEXT = MAX_KV_CAP = 32768).
- phys_footprint_peak: 1887 MB (1,84 GiB), abaixo de 2,5 GiB.
- Decode 32K: 58,2 tok/s (juiz), 42,97 tok/s (worker). Prefill 32K: 541 s.
- 79 suites ok, ratchet OK, idxb_sparse 3,632e-3, idxc_plan bit-exato.
- Juiz: nvidia/minimaxai/minimax-m3.1-flash, VERDICT PASS.
- Commit: 3a73f78.

### IDXf (14/12/2026) — FAIL (juiz)

- Rodada de correção (worker Codex, Orca) concluída e documentada em `docs/tasks/_worker_reports/IDXf.md` ("Rodada de correção").
- Dispatches: 946 (meta <500). Tentativas de fusão profunda (486) quebram paridade (rel_l2 6,081e-2). Piso validado = 946.
- Decode: 1K 95,94 tok/s (meta 100), 8K 47,52 tok/s (meta 95/100), 32K 49,94 tok/s. MTP ativo só em 1K; fallback AR em 8K/32K.
- k_index otimizado: score BF16 bit-exato, sparse 2-pass rel_l2 ~1,2e-6, topk REG_CAP 8→32 (8192 blocos). GQA sem ganho em decode.
- Gates: idxb_sparse PASS (3,633e-3), idxc_plan PASS (946, bit-exato), cargo test --workspace PASS (79 suítes), V9 E2E PASS (66,72 tok/s).
- Ratchet FAIL: V9.metal.peak_rss_gb (0,282 vs 0,265 GB) e V9.metal.startup_s (0,058 vs 0,051 s). ratchet.json não alterado.
- Juiz: nvidia/minimaxai/minimax-m3.1-flash, VERDICT: FAIL (`docs/tasks/_judge_reports/IDXf.md`).
- Trabalho não commitado: 6 arquivos de código + benchmark + relatório. Escalação em `docs/tasks/_runner/DECISIONS.md` (opções: aceitar piso, dividir em fatias menores, ou reverter).
- Checkpoint antes da rodada: dd5c278 (tag pre-IDXf-ag).
