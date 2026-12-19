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
