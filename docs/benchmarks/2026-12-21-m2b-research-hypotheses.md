# M2b — Pesquisa / hipóteses (perf-loop) — 2026-12-21

## Gargalo medido (evidência local)
- 4x8192 cold (r1, default): ok=4/4 wall=52.79s TTFT staircase 13.3/26.6/39.1/51.9s; log mostra prefill serial ~12.6/11.7/11.9s por request; wave prefill_ms=38777ms, steps=0 toks=0 (contabilidade). (`docs/benchmarks/2026-12-21-m2b-c5-4x8192-r1.json`, `/tmp/llmh_serve.log`)
- 4x8192 warm (r2/r3): wall ~3.7s TTFT ~3.0s decode ~77-78 tok/s cache hit. Mesmo 0-tok prefill-only (contabilidade, não stall).
- Conclusão: gargalo cold = **prefill serial bloqueante** para burst concorrente; decode warm é saudável. 0-tok wave era ruído de métrica (confirmado).

## Refs (conhecidas) e mapeamento

| Ref | Alegação | Condição | Mapeamento aqui | Como testar |
|---|---|---|---|---|
| vLLM (Kwon et al., PagedAttention, SOSP 2023) | continuous batching + KV paging aumentam throughput sob concorrência | serving concorrente, KV fragmentação | já temos batch decode (B=8) + prefix cache; ajuda decode, não remove prefill serial | baseline já medido |
| Sarathi-Serve (Agrawal et al., OSDI 2024, "Taming Throughput-Latency Tradeoff...") | **chunked-prefills + stall-free scheduling**: quebrar prefill em chunks e intercalar com decode para limitar stall/TBT e melhorar TTFT sob mistura prefill+decode | prefill longo bloqueia decodes em andamento | bate direto no sintoma: prefill serial de 8k bloqueia demais; nosso código já tem `PrefillBudget`/`admission_stride`/interleaved (`batch_rt.rs:27-110`) mas runs mostraram `interleaved=false` | A/B: `LLMH_PREFILL_CHUNK_TOKENS` (>0) + stride default vs 0 (default) no mesmo 4x8192; medir TTFT max/avg, wall, decode tok/s, 0-tok, swap |
| SGLang (Zheng et al., RadixAttention) | radix/prefix reuse reduz recomputação de prefixo | prefixo compartilhado | já temos prefix cache exact+radix; warm prova (3.7s, cache hit 0.94) | já validado (r2/r3) |
| llama.cpp server continuous batching | `--cont-batching` interleva prompt processing com geração | CPU/GPU mista, slots paralelos | análogo ao chunked prefill; confirma direção | mesmo A/B |

## Hipóteses priorizadas (próximo ciclo)
1. **H1 (maior alavancagem): habilitar chunked prefill interleaved** (`LLMH_PREFILL_CHUNK_TOKENS` e stride já existem). Expectativa: reduz TTFT max/staircase no cold 4x8192, com possível pequeno custo em wall total; não deve regredir decode warm. Risco: overhead de troca/fragmentação.
2. **H2: corrigir contabilidade admitted/steps** (slice em andamento). Não muda perf, mas torna métrica confiável (pré-requisito para promover H1).
3. **H3: swap backpressure (`LLMH_ADMIT_MAX_SWAP_MB`)** só sob pressão real de swap (r1 teve 4923MB). Testar quando swap>limiar.
4. **H4 (produto): warmup/prefix prewarm** para eliminar cold staircase em cenários reais.

## Critério de promoção H1
- Mesmo workload: 4x8192, 3 runs, AC, lockf, fila limpa, mesmo binário.
- Promover só se: TTFT max mediana cai vs baseline E decode tok/s não piora >5% E sem OOM/fila presa E swap não piora materialmente.
- Sem regressão: se TTFT piorar, não promover.
