# Optimization ideas (inference engines) — llmh

Goal: reduce TTFT/prefill (GPU-bound) and keep/gain decode, without regressing quality.  
Rule: 1 hypothesis at a time, behind an A/B toggle, with G-ident + bench 1k/8k/32k + tasks temp=0 before/after. No push/deploy.

## Measured bottleneck (our state)
- 8k (warmup+2, Qwen4-35B-A3B-MTPLX-Bare-Speed, metal+QSA 32k): decode 97.38 tok/s, TTFT 7.55s, `prefill_ms ~7.38s` (GPU-bound). MTPLX 66.97 tok/s / TTFT 7.24s.
- 1k: 110.65 / 0.97s vs MTPLX 61.85 / 0.92s.
- 32k: 88.29 / 34.81s vs MTPLX OOM.
- Tasks temp=0 (40): 88.41 tok/s vs 87.58 (quality ok).
- HOST_PROF 8k: `vf_commit_wait ~36ms/step`, `vf_gpu ~36ms/step`, `vf_encode 0.8ms/step` (decode). Prefill dominates TTFT.

## Already measured (do not repeat without a new hypothesis)
- Chunk 512/1024/2048/4096/8192: 2048 default; others equal/worse. (`LLMH_PREFILL_CHUNK`)
- Prefill pipe ON helps; OFF is worse. (`LLMH_IDXP_PREFILL_PIPE`)
- MoE bf16 lane ON better than f32. (`LLMH_IDXR_MOE_BF16` / `LLMH_PREFILL_MOE_LANE`)
- GDN scan l16 default; l4/l8/tg=2/8 with no stable gain.
- Warmup 256 vs 1024 tokens: no gain.
- MTP depth 2 better than 1/3 (decode).
- Batched prefill path (`LLMH_PREFILL_PATH=batched`) vs token: 8k TTFT 7.48s vs 7.63s (small improvement), but a **numeric difference** (tasks temp=0 19/20, lru_cache) and 32k 1-run worse (83.34/42.25s). Default kept at `token`.

## A/B infra already available (code)
- `engine/crates/gpu/src/prefill.rs`: `PrefillConfig { chunk, pipe, gdn_scan, moe, path }`, `idxr::apply_config`, `idxn::apply_config`.
- `engine/crates/gpu/src/metal_engine.rs`: `prefill_cfg` injected into the engine; `prefill_config()/set_prefill_config()`.
- Toggles: `LLMH_PREFILL_PATH`, `LLMH_PREFILL_MOE_LANE`, `LLMH_IDXR_MOE_BF16`, `LLMH_IDXP_PREFILL_PIPE`, `LLMH_IDXR_GDN_SCAN`, `LLMH_PREFILL_CHUNK`, `LLMH_IDXR_GDN_TG`.

## Candidates (mapped to our bottleneck)

| Technique | Why it may help | Risk | How to test | Ref/note |
|---|---|---|---|---|
| Prefix/KV cache (LCP 1-slot / block hash) | TTFT ~0 when the prefix repeats (agent/chat) | state/snapshot correctness | A/B with a repeated prompt; G-ident; measure TTFT of the 2nd request | llama.cpp server prompt cache; vLLM prefix cache; MLX prompt cache |
| Buffer/arena reuse across chunks (less alloc/sync) | reduce CPU+driver overhead in pipelined prefill | low if bit-identical | profile before/after; G-ident | we already have reset(); measure |
| Fusion/fewer dispatches in MoE prefill (gate+up+down / gather) | compute/launch overhead, GPU-bound | numeric/perf | kernel toggle; G-ident + bench 8k | see `k_prefill_*`, idxn/idxr kernels |
| FlashAttention/better attention kernel in long prefill | attention grows with seq | numeric | kernel A/B; 8k/32k TTFT | Metal flash-attn kernels (llama.cpp/MLX) |
| KV/cache quant (Q8/Q4) for prefill/decode | bandwidth/memory, helps 32k+ | quality/numeric | tasks + equivalent G-ident | MLX kv quant, llama.cpp KV quant |
| Adaptive chunk by memory/pressure (MTPLX style) | avoids OOM and picks the best chunk per case | low | bench 1k/8k/32k | MTPLX `settle_wide_prefill_chunk` |
| Spec decode/MTP tuning (already exists) | decode tok/s | acceptance | bench decode | depth=2 measured best |
| Persistent on-disk prompt cache | warm agent start | IO/consistency | real agent | MLX `cache_prompt` / oMLX |

## External findings (to be filled in by research)
<!-- subagent/general research will append/summarize here -->

- mistral.rs (README, 2026): "paged attention is now the default on supported Metal models..." and "chunked prefill" in the LFM3 family; prefix caching (incl. multimodal). Relevant: chunked prefill + paged KV on Metal. https://github.com/EricLBuehler/mistral.rs
- llama.cpp: focus on ggml Metal, batch/ubatch, KV cache quant, server prompt cache, flash attn. https://github.com/ggml-org/llama.cpp
- mlx-lm: moved to https://github.com/ml-explore/mlx-lm (the README in mlx-examples points there). See prompt cache / quantized KV / prefill step size.


## External findings (confirmed)

### MLX LM (Apple Silicon, ml-explore/mlx-lm)
- `--prefill-step-size` (default 2048) to control how many prompt tokens are processed per step (tradeoff between peak memory and prefill speed). Exposed in generate/chat/server/benchmark.  
  https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md ("Long Prompts and Generations")
- Prompt caching (`mlx_lm.cache_prompt` + `--prompt-cache-file`) to reuse a long prefix across queries; the cache is treated as a prefix.  
  https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md
- Fixed-size rotating KV cache (`--max-kv-size`) for long context with limited RAM.  
  https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md

**Mapping to llmh:** our `PrefillChunkStrategy`/`LLMH_PREFILL_CHUNK` is already the equivalent of prefill step size (default 2048). Missing: prompt/prefix cache (P0 for agents), rotating/quantized KV cache for long context.

### mistral.rs (Rust, Metal/CUDA)
- Paged attention by default on supported Metal models (v0.9.5 notes) + automatic memory planning; chunked prefill for the LFM3 family; prefix caching (including multimodal).  
  https://github.com/EricLBuehler/mistral.rs (README)
- Relevance: validates chunked prefill + prefix cache on Metal; our engine already has chunked/pipelined prefill and the QSA indexer, but lacks a prefix cache.

### llama.cpp (ggml, Metal)
- Metal backend, batch/ubatch, flash attn, KV cache quantization, server prompt cache, speculative decode.  
  https://github.com/ggml-org/llama.cpp (README/build docs)
- Relevance: server-side prompt cache and KV quant are clear paths for repeated TTFT and 32k.

### Note
- The session's `websearch_web_search` returned irrelevant results; research anchored on webfetch of official READMEs.

### Subagent research (ses_d74164050ffed7WvXyoMW3TDvM, webfetch on official READMEs/docs)
1. **Larger prefill step/chunk** (mlx-lm `--prefill-step-size`, llama.cpp `-b/-ub`): may reduce dispatch/overhead. Risk: numeric order/memory. Test A/B chunk 2048/4096/8192. https://github.com/ml-explore/mlx-lm#long-prompts-and-generations https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
2. **Prompt cache (exact prefix)** (mlx-lm `cache_prompt`, llama.cpp `--cache-prompt` + disk/checkpoints): large gain when the prefix repeats. Risk: for hybrid MoE+GDN the cache must include GDN state besides KV. A/B cold vs warm cache, token-by-token output. https://github.com/ml-explore/mlx-lm#long-prompts-and-generations https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
3. **KV shifting / partial cache reuse** (llama.cpp `--cache-reuse`): reuse when only the suffix changes. High risk in hybrid GDN (positions/state). https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
4. **Paged attention + prefix sharing** (mistral.rs paged attn default on Metal; vllm-metal paged varlen kernel): reduces prefill overhead/memory. Numeric/kernel risk; FP8 KV worsens quality. https://docs.mistralrs.dev/guides/perf/paged-attention/ https://github.com/vllm-project/vllm-metal
5. **Flash/fused attention in prefill** (llama.cpp `--flash-attn`, general principle): less traffic/dispatch. Risk of numeric drift. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

**Critical note (hybrid Qwen/GDN):** any prefix cache/reuse must persist/restore **GDN state + attention KV** consistently; otherwise the result is incorrect.

### Strata (Niko1221/Strata) — same model Qwen4-35B-A3B
- "Reading long texts in big pieces (up to 8,192 tokens at a time)..." and "After the first message, Strata keeps the conversation and reads only what is new..." (prefix/incremental prefill).  
  https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- "experts of the next layer stream to the GPU over PCIe while the current layer's attention runs" (transfer/compute overlap; relevant when there is offload, less direct on Apple unified memory).  
  https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- The site's changelog cites "prompts up to three times faster than 0.2.32" for Qwen4-35B-A3B on the main engine (AMD) — indicates the large gain came from prefill engineering; details in the code/release notes.  
  https://www.stratat.com/en
- Direct relevance: confirms incremental prefix cache as lever #1 for agents; chunk 8192 already tested here with no clear gain at 8k.

