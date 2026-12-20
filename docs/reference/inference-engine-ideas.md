# Ideias de otimização (inference engines) — llmh

Objetivo: reduzir TTFT/prefill (GPU-bound) e manter/ganhar decode, sem regredir qualidade.  
Regra: 1 hipótese por vez, atrás de toggle A/B, com G-ident + bench 1k/8k/32k + tasks temp=0 antes/depois. Sem push/deploy.

## Gargalo medido (nosso estado)
- 8k (warmup+2, Qwen4-35B-A3B-MTPLX-Bare-Speed, metal+QSA 32k): decode 97.38 tok/s, TTFT 7.55s, `prefill_ms ~7.38s` (GPU-bound). MTPLX 66.97 tok/s / TTFT 7.24s.
- 1k: 110.65 / 0.97s vs MTPLX 61.85 / 0.92s.
- 32k: 88.29 / 34.81s vs MTPLX OOM.
- Tasks temp=0 (40): 88.41 tok/s vs 87.58 (qualidade ok).
- HOST_PROF 8k: `vf_commit_wait ~36ms/step`, `vf_gpu ~36ms/step`, `vf_encode 0.8ms/step` (decode). Prefill domina TTFT.

## Já medido (não repetir sem hipótese nova)
- Chunk 512/1024/2048/4096/8192: 2048 default; outros iguais/piores. (`LLMH_PREFILL_CHUNK`)
- Prefill pipe ON ajuda; OFF pior. (`LLMH_IDXP_PREFILL_PIPE`)
- MoE bf16 lane ON melhor que f32. (`LLMH_IDXR_MOE_BF16` / `LLMH_PREFILL_MOE_LANE`)
- GDN scan l16 default; l4/l8/tg=2/8 sem ganho estável.
- Warmup 256 vs 1024 tokens: sem ganho.
- MTP depth 2 melhor que 1/3 (decode).
- Prefill path batched (`LLMH_PREFILL_PATH=batched`) vs token: TTFT 8k 7.48s vs 7.63s (pequena melhora), mas **diferença numérica** (tasks temp=0 19/20, lru_cache) e 32k 1-run pior (83.34/42.25s). Default mantido `token`.

## Infra de A/B já disponível (código)
- `engine/crates/gpu/src/prefill.rs`: `PrefillConfig { chunk, pipe, gdn_scan, moe, path }`, `idxr::apply_config`, `idxn::apply_config`.
- `engine/crates/gpu/src/metal_engine.rs`: `prefill_cfg` injetado no engine; `prefill_config()/set_prefill_config()`.
- Toggles: `LLMH_PREFILL_PATH`, `LLMH_PREFILL_MOE_LANE`, `LLMH_IDXR_MOE_BF16`, `LLMH_IDXP_PREFILL_PIPE`, `LLMH_IDXR_GDN_SCAN`, `LLMH_PREFILL_CHUNK`, `LLMH_IDXR_GDN_TG`.

## Candidatas (mapa para nosso gargalo)

| Técnica | Por que pode ajudar | Risco | Como testar | Ref/nota |
|---|---|---|---|---|
| Prefix/KV cache (LCP 1-slot / block hash) | TTFT ~0 quando prefixo repete (agente/chat) | estado/snapshot correctness | A/B com prompt repetido; G-ident; medir TTFT 2ª request | llama.cpp server prompt cache; vLLM prefix cache; MLX prompt cache |
| Reuso de buffers/arena entre chunks (menos alloc/sync) | reduzir overhead CPU+driver no prefill pipelined | baixo se bit-identical | profile antes/depois; G-ident | já temos reset(); medir |
| Fusão/menos dispatch no prefill MoE (gate+up+down / gather) | compute/launch overhead GPU-bound | numérico/perf | toggle kernel; G-ident + bench 8k | ver `k_prefill_*`, idxn/idxr kernels |
| FlashAttention/attention kernel melhor no prefill longo | atenção cresce com seq | numérico | A/B kernel; 8k/32k TTFT | Metal flash-attn kernels (llama.cpp/MLX) |
| Quant KV/cache (Q8/Q4) para prefill/decode | banda/memória, ajuda 32k+ | qualidade/numérico | tasks + G-ident equivalente | MLX kv quant, llama.cpp KV quant |
| Chunk adaptativo por memória/pressão (estilo MTPLX) | evita OOM e escolhe melhor chunk por caso | baixo | bench 1k/8k/32k | MTPLX `settle_wide_prefill_chunk` |
| Spec decode/MTP tuning (já existe) | decode tok/s | aceitação | bench decode | depth=2 melhor medido |
| Prompt cache persistente em disco | warm agent start | IO/consistência | agente real | MLX `cache_prompt` / oMLX |

## Achados externos (a preencher por pesquisa)
<!-- subagent/general research will append/summarize here -->

- mistral.rs (README, 2026): "paged attention is now the default on supported Metal models..." e "chunked prefill" na família LFM3; prefix caching (incl. multimodal). Relevante: chunked prefill + paged KV no Metal. https://github.com/EricLBuehler/mistral.rs
- llama.cpp: foco em ggml Metal, batch/ubatch, KV cache quant, prompt cache server, flash attn. https://github.com/ggml-org/llama.cpp
- mlx-lm: mudou para https://github.com/ml-explore/mlx-lm (README em mlx-examples aponta). Ver prompt cache / quantized KV / prefill step size.


## Achados externos (confirmados)

### MLX LM (Apple Silicon, ml-explore/mlx-lm)
- `--prefill-step-size` (default 2048) para controlar quantos tokens de prompt processa por passo (tradeoff pico de memória vs velocidade de prefill). Exposto em generate/chat/server/benchmark.  
  https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md ("Long Prompts and Generations")
- Prompt caching (`mlx_lm.cache_prompt` + `--prompt-cache-file`) para reuso de prefixo longo entre queries; cache tratado como prefixo.  
  https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md
- KV cache rotativo de tamanho fixo (`--max-kv-size`) para long context com RAM limitada.  
  https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md

**Mapeamento p/ llmh:** nosso `PrefillChunkStrategy`/`LLMH_PREFILL_CHUNK` já é o equivalente de prefill step size (default 2048). Falta: prompt/prefix cache (P0 para agente), KV cache rotativo/quantizado para contexto longo.

### mistral.rs (Rust, Metal/CUDA)
- Paged attention default em modelos Metal suportados (v0.9.5 notes) + automatic memory planning; chunked prefill para família LFM3; prefix caching (incluindo multimodal).  
  https://github.com/EricLBuehler/mistral.rs (README)
- Relevância: valida chunked prefill + prefix cache no Metal; nosso engine já tem chunked/pipelined prefill e QSA indexer, mas falta prefix cache.

### llama.cpp (ggml, Metal)
- Metal backend, batch/ubatch, flash attn, KV cache quantization, prompt cache no server, speculative decode.  
  https://github.com/ggml-org/llama.cpp (README/build docs)
- Relevância: prompt cache server-side e KV quant são caminhos claros para TTFT repetido e 32k.

### Observação
- `websearch_web_search` da sessão retornou resultados irrelevantes; pesquisa ancorada em webfetch de READMEs oficiais.

### Subagent research (ses_d74164050ffed7WvXyoMW3TDvM, webfetch em READMEs/docs oficiais)
1. **Prefill step/chunk maior** (mlx-lm `--prefill-step-size`, llama.cpp `-b/-ub`): pode reduzir dispatch/overhead. Risco: ordem numérica/memória. Testar A/B chunk 2048/4096/8192. https://github.com/ml-explore/mlx-lm#long-prompts-and-generations https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
2. **Prompt cache (prefixo exato)** (mlx-lm `cache_prompt`, llama.cpp `--cache-prompt` + disk/checkpoints): ganho grande quando prefixo repete. Risco: para híbrido MoE+GDN cache deve incluir estado GDN além de KV. A/B cache frio vs quente, saída token-a-token. https://github.com/ml-explore/mlx-lm#long-prompts-and-generations https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
3. **KV shifting / cache reuse parcial** (llama.cpp `--cache-reuse`): reuso quando só sufixo muda. Risco alto em híbrido GDN (posições/estado). https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
4. **Paged attention + compartilhamento de prefixo** (mistral.rs paged attn default Metal; vllm-metal paged varlen kernel): reduz overhead/memória prefill. Risco numérico/kernel; FP8 KV piora qualidade. https://docs.mistralrs.dev/guides/perf/paged-attention/ https://github.com/vllm-project/vllm-metal
5. **Flash/fused attention no prefill** (llama.cpp `--flash-attn`, princípio geral): menos tráfego/dispatch. Risco drift numérico. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

**Nota crítica (híbrido Qwen/GDN):** qualquer cache/reuse de prefixo precisa persistir/restaurar **estado GDN + KV atenção** de forma consistente; caso contrário resultado incorreto.

### Strata (Niko1221/Strata) — mesmo modelo Qwen4-35B-A3B
- "Reading long texts in big pieces (up to 8,192 tokens at a time)..." e "After the first message, Strata keeps the conversation and reads only what is new..." (prefix/incremental prefill).  
  https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- "experts of the next layer stream to the GPU over PCIe while the current layer's attention runs" (overlap transfer/compute; relevante quando há offload, menos direto em unified memory Apple).  
  https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- Changelog do site cita "prompts up to three times faster than 0.2.32" para Qwen4-35B-A3B no engine principal (AMD) — indica ganho grande veio de engenharia de prefill; detalhes no código/release notes.  
  https://www.stratat.com/en
- Relevância direta: confirma prefix cache incremental como alavanca #1 para agente; chunk 8192 já testado aqui sem ganho claro no 8k.

