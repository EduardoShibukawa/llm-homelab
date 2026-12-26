# IDXe — 32K context (QSA indexer) and MoE memory

Date: 2026-12-14. Metal backend (`LLMH_BACKEND=metal`, `LLMH_MTP_DEPTH=0`),
indexer on (`LLMH_QSA_INDEXER=1`), `LLMH_KV_CAP=32768`. AC Power, idle machine,
no MTPLX/Ollama/llama-server. Realigned pack `~/.cache/llm-homelab/pack-aligned`.

Protocol: `serve` server + raw prompt (`temperature 0`, `enable_thinking=false`),
TTFT measured at the first delta; decode tok/s = `(completion_tokens − 1) / (last delta − first delta)`.
Peak `phys_footprint` sampled with `/usr/bin/footprint -p <pid>` (every 2 s) during the request.

## Results

| prompt | tokens | TTFT (s) | prefill tok/s | decode tok/s | peak phys_footprint |
|---|---:|---:|---:|---:|---:|
| prefill_8k | 8,080 | 111.08 | ~72.7 | 51.25 | **1887 MB (1.84 GiB)** |
| prefill_32k | 32,253 | 544.84 | ~59.2 | 42.97 | — |

- `phys_footprint_peak` during the 8K/32K prefill: **1887 MB** (< 2.5 GiB). No NaN; coherent text.
- 32K decode (8192 blocks in the indexer, top_k=512) = **42.97 tok/s** vs 51.25 tok/s at 8K
  (2048 blocks): the difference comes from `k_index_score`/`k_index_topk_parallel` over 8192 blocks.
- Prefill is token-by-token (DecodePlan fused with the indexer), not the V12 batched path.

## Reading

- The dense cap is still 2048; with the indexer it rises to **32768** (`LONG_CONTEXT`, `MAX_KV_CAP`).
- MoE memory is not the bottleneck: the expert weights are no-copy (mmap of the realigned pack) and
  decode only touches the top-8 experts per token (`gather_qmv`). Residency is managed by the OS
  page cache; there is no materialization of whole experts nor any explicit cache/eviction to add.
