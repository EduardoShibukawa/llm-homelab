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

## Rodada de correção — Antigravity (Orca)

### Fusões e paridade

As fusões profundas IDXf chegaram a **486 dispatches/token**, mas `idxc_plan`
reprovou com `rel_l2=6.081e-2` (teto `<2e-2`), apesar do top1 coincidir. Ao
manter a cauda `moe_down_combine_hc` nos kernels originais, o erro caiu a
`2.065e-2`, ainda fora do gate. A configuração de produção desativa
`idxf_deep`; o plano validado tem **946 dispatches/token**, unfused bit-exato
(`bit_diffs=0`) e fused `rel_l2=2.865e-7`, top1 `220` igual ao serial. Logo,
486 não é resultado aceitável; o piso atual com paridade provada é 946.

### Custo em 8.192 blocos

Teste `bench_indexer_and_sparse_at_8192_blocks`, Metal/release/AC, três
execuções externas; cada número abaixo é a mediana interna de 10 repetições:

| Caso | Baseline | Variante otimizada | Paridade / custo |
|---|---:|---:|---|
| Score rows=1 | f32 28,6 µs | BF16 29,7 µs | bit-exato; custo equivalente |
| Score rows=3 | f32 22,1 µs | BF16 20,9 µs | bit-exato; 1,06× |
| Sparse decode rows=1 | 1-pass 326,6 µs | 2-pass opt 31,6 µs | rel_l2 `1.21e-6`; 10,3× |
| Sparse decode rows=3 | 1-pass 348,0 µs | 2-pass opt 54,7 µs | rel_l2 `1.11e-6`; 6,4× |
| Sparse prefill rows=64 | 1-pass 1.034,3 µs | GQA 887,9 µs | rel_l2 `4.92e-7`; 1,16× |

GQA decode não acelerou: rows=1/3 mediram 366,5/408,0 µs contra 326,6/348,0
µs de 1-pass. A regressão de custo exige score BF16 `<=105%` do f32 e sparse
2-pass otimizado `<25%` do 1-pass; ambos passaram nas duas larguras.

### Decode real — N=3

AC, servidor Metal release, indexer ligado, KV cap 32.768, depth 2, SSE,
temperature 0, thinking off, 64 tokens gerados, um descarte e três medidas.
8K/32K usaram nonce curto por request para evitar cache de prefixo.

| Contexto | Prompt tokens | TTFT das 3 medidas (s) | Decode das 3 medidas (tok/s) | Medianas TTFT / tok/s | MTP |
|---|---:|---|---|---:|---|
| 1K | 1.026 | 7,738 / 7,740 / 7,763 | 95,936 / 96,274 / 95,455 | 7,740 / 95,936 | ativa |
| 8K | 8.107 | 67,462 / 63,626 / 74,644 | 47,523 / 43,847 / 59,172 | 67,462 / 47,523 | fallback AR |
| 32K | 32.280 | 303,696 / 309,564 / 311,871 | 49,940 / 47,632 / 50,521 | 309,564 / 49,940 | fallback AR |

Todas as amostras concluíram 64 tokens com `finish_reason=length` e
`error=null`. O decode ficou abaixo de 100 tok/s em 1K e 8K. MTP continua
desligada em contexto longo: não houve portação para indexer/verify. JSONs
brutos temporários: `/tmp/idxf-correction-runs.json` (1K) e
`/tmp/idxf-decode-long.json` (8K/32K). Não medi uma referência externa
MLX/MTPLX; estes valores documentam o fallback AR do engine, não um piso
externo.

### Gates

- `idxb_sparse`: PASS, rel_l2 `3.633e-3` (teto `<=3.633e-3`), pooling `3.987e-6`.
- `idxc_plan`: PASS com 946 dispatches e as métricas de paridade acima.
- V9 E2E: PASS, N=3, decode mediano 66,721 tok/s, prefill 67,121 tok/s,
  896 dispatches.
- `cargo test --release --workspace`: PASS, 79 suites, 280 passed, 0 failed,
  68 ignored.
- `ratchet.py check`: **FAIL** em `V9.metal.peak_rss_gb` e
  `V9.metal.startup_s`; `ratchet.json` não foi editado.
