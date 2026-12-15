# IDXf — Decode com indexer + MTP (1K/8K/32K) e fusão/top-k do indexer

**Data:** 2026-12-14
**Fatia:** T-IDX parte 5 (fusão de kernels, MTP depth 2/3 e performance)
**Modelo worker:** opencode-go/deepseek-v4-pro

## Resumo

- **Dispatches/token (decode, indexer ligado):** 946 após as fusões V11b +
  `index_prep_pool` (de 2.122 sem fusão). Não chegou a < 500 (meta stretch);
  ver seção "Fusão".
- **MTP depth 2 é o padrão** (`LLMH_MTP_DEPTH` não definido) e dá ~1,9× de
  ganho de decode em contexto denso (1K: 87,4 vs 45,5 tok/s sem MTP).
- **MTP em contexto > 2.048** era **quebrado**: a cabeça MTP tem cache KV denso
  de 2.048 tokens e o `prefill`/decode tentava semear o prefixo inteiro,
  estourando com `FastMtp history update exceeds KV cache capacity`. Corrigido:
  a especulação desliga graciosamente acima do teto da cabeça e cai no AR
  esparso (mesmo caminho do `depth 0`).
- **Indexer em 32K:** `k_index_topk_parallel` passou a cobrir os 8.192 blocos
  de 32K no caminho em registradores (`REG_CAP` 8→32), eliminando o re-read de
  `scores` da memória global a cada passada do radix select. Resultado
  bit-idêntico.

## Protocolo de medição

Servidor release, pack realinhado, cliente SSE, tudo sob `lockf -k /tmp/llmh-pack.lock`,
máquina em AC:

```bash
cd engine && cargo build --release -p server --bin serve
lockf -k /tmp/llmh-pack.lock env \
  LLMH_BACKEND=metal LLMH_MTP_DEPTH=<d> \
  LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768 \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  LLMH_BIND=127.0.0.1:<port> ./engine/target/release/serve
```

Cliente (Python, `urllib`): `POST /v1/chat/completions`, `temperature=0`,
`enable_thinking=false`, `stream=true`, `stream_options.include_usage=true`,
`max_tokens=64`. Prompts versionados: `bench/decode_bench/prompts/{decode_1k,prefill_8k,prefill_32k}.txt`.
`decode_tok_s = (completion_tokens - 1) / (t_last_token - t_first_token)`.

## Decode tok/s medidos

| contexto | prompt_tokens | depth 0 | depth 2 (padrão) | depth 3 |
|---|---:|---:|---:|---:|
| 1K | 1.026 | 45,50 | **87,42** | 58,16 |
| 8K | 8.080 | — | **48,19** (fallback AR) | — |
| 32K | 32.253 | — | **40,77** (fallback AR) | — |

TTFT (depth 2): 1K = 8,11 s · 8K = 68,52 s · 32K = 348,57 s.

Todas as respostas: `finish_reason=length`, `error=null`, sem NaN e texto
coerente (a 8K/32K a resposta descreve o bloco repetido do prompt e o deduplica).

## Ganho do MTP (contexto 1K)

| depth | decode tok/s | ganho vs depth 0 |
|---|---:|---:|
| 0 (AR) | 45,50 | 1,00× |
| 2 | 87,42 | 1,92× |
| 3 | 58,16 | 1,28× |

Depth 2 é o ponto ótimo; depth 3 é mais lento que 2 porque cada passo verifica
`r = 4` tokens e a taxa de aceite não compensa o custo extra do `verify`.

## Custos por kernel (perfil `profile_decode_kernels`, pos0=8191, 8K)

Total ~12,4 ms/token de GPU somado (as ondas rodam em paralelo). Topo:

| kernel | count | total us | % |
|---|---:|---:|---:|
| k_qmv_fast_q8 | 160 | 2.252 | 18,1 |
| k_fused_hc_read_down | 81 | 1.707 | 13,8 |
| k_fused_lm_head_argmax | 1 | 1.568 | 12,6 |
| k_qmv_fast_q4 | 120 | 1.550 | 12,5 |
| k_fused_moe_gate_up_swiglu | 40 | 1.146 | 9,2 |
| k_fused_hc_read_up | 81 | 1.100 | 8,9 |
| k_gather_fast_q4 | 40 | 599 | 4,8 |
| k_fused_shared_gate_up_swiglu | 40 | 452 | 3,6 |
| k_gdn_recurrence | 30 | 427 | 3,4 |
| k_attn_sparse_2pass_1 | 10 | 302 | 2,4 |
| k_index_topk_parallel | 10 | 179 | 1,4 |
| k_index_score | 10 | 65 | 0,5 |
| k_index_prep_pool | 10 | 36 | 0,3 |

O indexer (score + topk + prep_pool + attn_sparse) é ~5–6% do tempo em 8K. Em
32K o `k_index_score` escala ×4 (256 TG) e o `k_index_topk_parallel` ×4 antes do
`REG_CAP`; o custo incremental do indexer em 32K é o que derruba o decode de
~51 (8K) para ~41 (32K) tok/s no caminho AR.
