# llmh vs MTPLX — findings e melhorias (long-horizon)

Objetivo: llmh melhor que MTPLX em todos os sentidos. Atualizar a cada ciclo.

## Benchmarks (mesmo modelo Qwen4-35B-A3B-MTPLX-Bare-Speed, run_decode.py)

| config | llmh decode tok/s | llmh TTFT | MTPLX decode tok/s | MTPLX TTFT |
|---|---:|---:|---:|---:|
| 1k, no warmup (1 run) | 95.41 | 7.39s | 70.77 | 0.995s |
| 1k, warmup+3 runs (median) | 110.65 | 0.97s | 61.85 | 0.92s |
| 8k, warmup+2 runs (median) | 97.38 | 7.55s | 66.97 | 7.24s |
| 8k, chunk=2048 | 94.23 | 8.46s | - | - |

Tasks reais (20, temp 0.2): llmh 20/20 pass, 41.06 tok/s.

Leitura: steady-state decode llmh já > MTPLX (1k). TTFT warm ~igual (1k). TTFT cold e 8k TTFT piores. Precisa confirmar 8k/32k lado a lado.

| 32k, warmup+2 runs (median) | 88.29 | 34.81s | OOM (memória host) | OOM |

## Gargalo medido (HOST_PROF, 8k)
- `vf_commit_wait` ~36ms/step, `vf_gpu` ~36ms/step, `vf_encode` 0.8ms/step. Host não é gargalo; GPU é.

## Achados subagent MTPLX (código /Users/shibuka/Projetos/MTPLX)
1. Prefill chunk adaptativo por memória (2k/4k/8k), escolhido por admissão (`settle_wide_prefill_chunk`, `_wide_prefill_pressure_fraction` 0.97 do limite Metal). Nosso chunk é fixo.
2. Prefix/session KV cache block-aligned + restore maior prefixo comum (session_bank). Reduz TTFT em agente/chat repetido.
3. Cache de encode chat + memo por segmento (SHA256, LRU) evita retokenizar histórico.
4. KV denso/contíguo no caminho quente até teto seguro; paged só acima (cliff de performance).
5. MTP/decode especulativo caminho de primeira classe (generate_mtp*, batched decode). Nosso tem MTP mas comparar eficácia.
6. MoE A3B rota especializada/fundida + pesos packed + self-checks numéricos.
7. Verify compilado/fixo para shapes fixas; block verification no host (NumPy) sem custo GPU extra.
8. Draft head evita scatter full-vocab 248k (opera em 65k e mapeia ids).
9. Scheduler cooperativo: separa prefill/decode/postcommit, coalesce decode, admissão por memória.
10. Warmup de caminhos compilados/caches no startup; métricas TTFT por fase.

## Achados subagent engines GitHub
- Prefix caching por blocos/hash (mistral.rs/vllm-metal/oMLX). 
- Prompt cache persistente em disco (oMLX SSD tier; MLX-LM cache_prompt).
- Paged KV + budget de memória (mistral.rs --gpu-memory-utilization).
- Chunked prefill (`--prefill-step-size`) para pico/TTFT.
- Spec decode (MTP embutido, draft model, n-gram) — ganho maior em baixa concorrência.
- Kernel fusion atenção paginada/varlen (vllm-metal), dequant+matmul/MoE combine.
- KV quant/compressão (FP8, Affine4) para capacidade.

## Correções já feitas no llmh (esta sessão)
- Serve default QSA indexer on (32k) em vez de 2048.
- Clamp dinâmico de max_tokens por (context_limit - prompt_tokens); default sem teto 256 artificial (quebrava reasoning xhigh/agent loop).
- min 4096 para tool-calls.
- Serve --model/profile (ARQ9a) para aceitar packs não-MTPLX.
- hf2pack esqueleto + merge/rename + classificador + quant q4 (WIP).

## Próximas melhorias (prioridade)
1. Confirmar benchmark 8k/32k justo vs MTPLX (warmup).
2. Instrumentar TTFT por fase (encode, prefill, 1º decode token) no llmh.
3. Prefill chunk adaptativo por memória (MTPLX-style).
4. Prefix KV cache (maior ganho em agente).
5. Otimizar prefill GPU (kernel quente / fusão MoE) — guiado por perfil.
6. Avaliar MTP acceptance/ganho real no llmh.

## Plano de execução (autônomo)

### P0 feito (parcial)
- [x] Warmup startup (PSO/page-in) — feito, TTFT cold request 1.38s. Pendente: evitar rebuild pós-warmup (reset estado).

### P0 próximo
- [ ] Prefix KV cache LCP 1 slot (engine_thread + snapshot/restore em metal_engine). Ganho: TTFT ~0 em prefixo repetido.
- [ ] Instrumentar TTFT por fase (encode, prefill, 1º decode) com HOST_PROF/trace.

### P1
- [ ] Prefill chunk adaptativo por memória/prompt_len (substituir OnceLock estático).
- [ ] Overlap CPU/GPU completo no prefill simples (generalizar IDXp) + reutilizar arena/workspace.

### P2
- [ ] Prime/travar lane kernels prefill (bf16/gather/scan) no warmup + telemetria de lane.

### Regra
- Medir antes/depois (run_decode.py 1k/8k, 3 runs warmup). Não regredir decode. GPU em lock. Registrar em learnings.

### Próximo (após TTFT)
- [ ] Verificar compactação/gestão de contexto ponta-a-ponta (server + pi/agent): sem erro "acabou contexto"; estudar MTPLX/llama.cpp/mlx-lm.
- [ ] Usar llmh como executor das specs do projeto (goal operacional).

## Achados subagent engines (código GitHub)
- llama.cpp server-context.cpp: prompt_save/load, update_prompt_cache, get_reuse (SWA-aware), KV checkpoints RAM+disk. Reuso de prefixo reduz tokens prefillados.
- mlx-lm generate.py: prefill_step_size (chunked), mx.eval por chunk, cache_prompt. Overlap/materialização controlada.
- vLLM kv_cache_manager.py + scheduler.py: prefix cache block-level, chunked prefill, batching.
- llama.cpp ggml-metal-ops.cpp: flash_attn_ext caminho batched para prefill (ne1>1) reduz dispatch.
- Conclusão para nosso gap: bench usa nonce (sem prefix hit), então ganho vem de prefill kernel/overlap/dispatch, não de cache. Cache ajuda agente real.

## 2026-12-18 — PrefillConfig injetado no engine (sem from_env no hot path) + Strategy por estágio

### Código
- `engine/crates/gpu/src/prefill.rs`
  - `PrefillConfig` agora inclui `moe: MoeLaneStrategy` (além de chunk/pipe/gdn_scan).
  - `MoeLaneStrategy::{Bf16,F32}` com toggle explícito `LLMH_PREFILL_MOE_LANE=bf16|f32` (compat `LLMH_IDXR_MOE_BF16`).
  - `idxr::apply_config(&PrefillConfig)` aplica flags GDN/MOE uma vez (sem env no hot path).
  - `idxr::refresh_flags()` vira no-op quando config já foi aplicada (mantém compat env quando não injetado).
  - `GdnScanStrategy::as_str()` para observabilidade.
- `engine/crates/gpu/src/metal_engine.rs`
  - campo `prefill_cfg: PrefillConfig` no `MetalEngine`, inicializado em `open_with_context()`; `apply_config()` chamado na abertura.
  - `next_chunk_rows()` usa `self.prefill_cfg.chunk` (remove `from_env()` do hot path).
  - decisão de pipeline usa `self.prefill_cfg` (remove `from_env()` por request).
  - setters A/B: `set_prefill_pipeline()` sincroniza config; novo `set_prefill_config()`/`prefill_config()`.

### Provas (sem mudança numérica)
- `cargo check -p gpu --release` OK.
- `cargo test -p gpu --release --lib -- prefill::strategy_tests` OK (2 passed).
- G-ident (GPU, lockf, AC, `--test-threads=1`): `idxj_verify_identity` PASS.
  - `IDXj ident prompt=decode_1k total=f33bb1fa13d4e76b` (24 iters, post_decode hash=93b827a9b4209199).

### Bench antes/depois (mesmo host/modelo, 8k, warmup+2 runs, `run_decode.py --ctx 8k --runs 2 --warmup 1 --max-tokens 64`)
- Antes (baseline registrado): decode median 97.38 tok/s, TTFT median 7.55s.
- Depois (este refactor, config default bf16/pipe on/gdn l16/chunk 2048): decode median 96.14 tok/s, TTFT median 7.63s (runs: TTFT 7.63/7.62s, decode 90.67/101.60 tok/s). Dentro do ruído; sem regressão.

### Toggle A/B (seleção real por estágio)
- A (default): `PrefillConfig` default = chunk=Fixed(2048 env/default), pipe=On, gdn_scan=l16, moe=bf16.
- B (MOE lane f32): `LLMH_PREFILL_MOE_LANE=f32` (server reiniciado) -> 8k warmup+1 run: TTFT 7.51s, decode 101.85 tok/s (1 run, ruidoso; A/B histórico bf16 vs f32 já favorecia bf16: "IDXR_MOE_BF16=0 (8k): TTFT 7.95s, decode 92.06"). Toggle novo confirmado funcional.
- Toggles disponíveis: `LLMH_PREFILL_MOE_LANE=bf16|f32`, `LLMH_IDXP_PREFILL_PIPE=0/1`, `LLMH_IDXR_GDN_SCAN=0|l4|l8|l16`, `LLMH_PREFILL_CHUNK`.

### Nota operacional
- Ao reiniciar serve para bench, use `LLMH_BACKEND=metal` (default é `cpu`); reinício sem isso caiu no warmup CPU (Qwen4Model emu) e saturou CPU. Server restaurado em metal/default após o A/B.

## 2026-12-18 — Prefill path A/B (token vs batched) + idxn config sem env no hot path

### Código
- `engine/crates/gpu/src/prefill.rs`: `PrefillPathStrategy::{TokenByToken,Batched}` (`LLMH_PREFILL_PATH=token|batched`, default token para conservar paridade). `PrefillConfig.path` adicionado. `idxn::apply_config()` + `refresh_flags()` no-op quando configurado.
- `engine/crates/gpu/src/metal_engine.rs`: `prefill_impl()` roteia para `prefill_batched_with_hidden_from(ids, usize::MAX)` quando `path=batched` (reusa pipeline batched/pipelined). `idxn::apply_config()` chamado na abertura.

### Provas
- `cargo check -p gpu --release` OK. `prefill::strategy_tests` 2 passed.
- G-ident (default token path) PASS: `total=f33bb1fa13d4e76b`.

### A/B bench (server metal, QSA 32k, mesmo modelo)
- 8k token (pós-refactor, baseline desta rodada): median 96.14 tok/s / TTFT 7.63s.
- 8k batched (`LLMH_PREFILL_PATH=batched`, warmup+2): median 99.22 tok/s / TTFT 7.48s (melhora pequena TTFT ~0.15s; ainda > MTPLX 7.24s).
- 1k batched (warmup+3): median 103.10 tok/s / TTFT 0.94s (ok vs MTPLX 61.85/0.92; decode abaixo do baseline 110.65, ruído).
- 32k batched (warmup+1, 1 run ruidoso): 83.34 tok/s / TTFT 42.25s (pior que baseline 88.29/34.81s; precisa re-medida).
- Tasks reais temp=0 (1 sample, 20): 19/20 pass, 73.45 tok/s, avg_out 379, falhou `lru_cache` (regressão vs baseline 20/20 89.52 tok/s). Indica diferença numérica do path batched.

### Leitura
- Batched prefill melhora TTFT 8k modestamente (~0.15s) mas **não é bit-identical** ao token path (tasks 19/20) e 32k 1-run ficou pior. Default mantido `token`. Batched fica como toggle A/B para investigação.
- Meta ainda não atingida: TTFT 8k 7.48s (melhor A/B) > MTPLX 7.24s; 32k/tasks não confirmados como superiores em todos os cenários.

## 2026-12-18 — Prefix cache 1-slot (arquitetura + código, A/B) — wiring pendente

### Código (compila)
- `engine/crates/model/src/engine_api.rs`: trait `LmEngine` ganhou `take_prefix_snapshot()/restore_prefix_snapshot()/prefill_continue()` (defaults compat).
- `engine/crates/gpu/src/metal_engine.rs`: `PrefixSnapshot` (GDN conv/rec + QSA lens + PLE conv/history + history); `prefix_snapshot()/restore_prefix_snapshot()`; impl trait (snapshot/restore/continue).
- `engine/crates/gpu/src/spec/engine.rs` + `spec/engine/step.rs`: delegação snapshot/restore/continue para trunk no SpecMetalEngine; métodos `spec_*` no trait SpecLmEngine.
- `engine/crates/server/src/engine_thread.rs`: `PrefixCachePolicy` (`LLMH_PREFIX_CACHE=off|exact`, default off), slot 1-entry (prompt_ids+logits+snapshot), `prefill_with_cache()` + integração em generate/generate_spec (hit exato / extensão).

### Teste rápido (server metal, `LLMH_PREFIX_CACHE=exact`, mesmo prompt 3x)
- dt=0.94/0.56/0.59s mas log só mostrou `prefill_ms` (841->442->459ms), sem `prefix_cache=store/hit` e `has_slot=false` nas 2ª/3ª. Queda observada é consistente com warmup, **não prova cache hit**.
- Diagnóstico: snapshot não foi armazenado no caminho real (take_prefix_snapshot retornou None no path observado). Precisa debug do dispatch/wiring (provável: método trait default sendo chamado no path spec/dyn) — não concluído.

### Próximo passo
- Debugar por que `take_prefix_snapshot()` retorna None no engine real (adicionar teste unit/integration no gpu/spec path, ou usar snapshot via método concreto no engine_thread). Depois provar: log `prefix_cache=exact_hit` + TTFT ~0 no 2º request idêntico + G-ident.

## 2026-12-18 — Prefix cache 1-slot (A/B) — FUNCIONANDO (exact hit)

### Fix de wiring
- Causa do "snapshot não armazenado": engine real no path spec é `ThinkingSpecCore` (wrapper) contendo `SpecMetalEngine`; generate_spec usava downcast para `SpecMetalEngine` e falhava silenciosamente. Overrides de trait LmEngine também não eram observáveis no path.
- Fix: `ThinkingSpecCore` delega `spec_take_prefix_snapshot/spec_restore/spec_prefill_continue` ao inner; `generate_spec` usa métodos `spec_*` do trait (funciona para wrapper e engine). `as_any/as_any_mut` adicionados ao `SpecLmEngine` (para debug/downcast futuro).

### Prova (server metal, `LLMH_PREFIX_CACHE=exact`, mesmo prompt, 3 requests)
- req0: `prefill_ms=753.92 prompt_tokens=31` + `prefix_cache=store prefix_tokens=31` (dt ~0.92s)
- req1: `prefix_cache=exact_hit prefix_tokens=31` (sem prefill) dt ~0.135s
- req2: `prefix_cache=exact_hit prefix_tokens=31` dt ~0.150s
- Log: `engine_slot=spec`, `has_slot=false` -> store -> `has_slot=true` -> exact_hit.

### Notas
- Default permanece `LLMH_PREFIX_CACHE=off` (compat). Extensão (prefixo crescente) suportada no código (caminho `extend_hit`), mas não medida aqui.
- Debug prints de snapshot ainda presentes (ruído); limpar depois.
- Próximo: medir extensão real (chat multi-turno) + G-ident/bench sem regressão.

## 2026-12-18 — Prefix cache extend_hit (multi-turno) — comprovado

### Prova (server metal, `LLMH_PREFIX_CACHE=exact`, conversa crescente)
- req1 (pt=27): miss `prefill_ms=704.20 prompt_tokens=27` + `prefix_cache=store prefix_tokens=27`
- req2 (pt=77, prefixo=req1): `prefix_cache=extend_hit prefix_tokens=27 delta_tokens=50 prefill_ms=712.18` + store 77
- req3 (pt=126, prefixo=req2): `prefix_cache=extend_hit prefix_tokens=77 delta_tokens=49 prefill_ms=669.30` + store 126

### Leitura
- Extend_hit funciona (não refaz prefixo). `prefill_continue` atual é token-a-token (correto, mas delta grande pode ser lento) — otimização futura: prefill_continue batched.
- Exact hit (prompt idêntico) comprovado antes: 0.92s -> 0.135s. Default off.
