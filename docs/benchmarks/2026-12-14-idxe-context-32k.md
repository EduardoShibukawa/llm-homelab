# IDXe — contexto 32K (indexer QSA) e memória do MoE

Data: 2026-12-14. Backend Metal (`LLMH_BACKEND=metal`, `LLMH_MTP_DEPTH=0`),
indexer ligado (`LLMH_QSA_INDEXER=1`), `LLMH_KV_CAP=32768`. AC Power, máquina ociosa,
sem MTPLX/Ollama/llama-server. Pack realinhado `~/.cache/llm-homelab/pack-aligned`.

Protocolo: servidor `serve` + prompt cru (`temperature 0`, `enable_thinking=false`),
TTFT medido no primeiro delta; decode tok/s = `(completion_tokens − 1) / (último delta − primeiro delta)`.
Pico de `phys_footprint` amostrado com `/usr/bin/footprint -p <pid>` (a cada 2 s) durante a requisição.

## Resultados

| prompt | tokens | TTFT (s) | prefill tok/s | decode tok/s | pico phys_footprint |
|---|---:|---:|---:|---:|---:|
| prefill_8k | 8.080 | 111,08 | ~72,7 | 51,25 | **1887 MB (1,84 GiB)** |
| prefill_32k | 32.253 | 544,84 | ~59,2 | 42,97 | — |

- `phys_footprint_peak` durante o prefill 8K/32K: **1887 MB** (< 2.5 GiB). Sem NaN; texto coerente.
- Decode 32K (8192 blocos no indexer, top_k=512) = **42,97 tok/s** vs 51,25 tok/s em 8K
  (2048 blocos): a diferença vem do `k_index_score`/`k_index_topk_parallel` sobre 8192 blocos.
- Prefill é token-a-token (DecodePlan fundido com indexer), não o caminho em lote V12.

## Leitura

- O cap denso continua 2048; com indexer sobe para **32768** (`LONG_CONTEXT`, `MAX_KV_CAP`).
- A memória do MoE não é o gargalo: os pesos dos experts são no-copy (mmap do pack realinhado) e o
  decode só toca os top-8 experts por token (`gather_qmv`). A residência é gerenciada pelo page cache
  do SO; não há materialização de experts inteiros nem cache/evicção explícitos a adicionar.
