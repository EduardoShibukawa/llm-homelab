# IDXf — T-IDX parte 5: fusão de kernels, MTP depth 2/3 e performance

Modelo worker: opencode-go/deepseek-v4-pro

## Resumo

Fatia de performance da trilha T-IDX. Trabalhei em três frentes e medi decode
1K/8K/32K com o indexer ligado:

1. **Fusão de kernels (meta stretch <500):** o plano de decode já tinha as
   fusões V11b + `index_prep_pool`, que reduzem de **2.122 → 946** dispatches
   por token. Não consegui chegar a <500 sem arriscar a paridade bit-exata das
   fusões restantes (MoE/HC são profile-guided; ver "Fusão" abaixo). Mantive
   946 e documentei.
2. **MTP depth 2/3:** descobri e corrigi um bug real — com o indexer ligado e
   contexto > 2.048, a cabeça MTP (cache KV **denso** de 2.048 tokens) estourava
   em `prefill` (`FastMtp history update exceeds KV cache capacity`), o que
   impedia medir 8K/32K com o MTP padrão (`depth 2`). Agora a especulação
   desliga graciosamente acima do teto da cabeça e cai no AR esparso.
3. **Otimizar k_index_score/k_attn_sparse (8192 blocos):** `k_index_topk_parallel`
   usava `REG_CAP=8`, cobrindo só 2.048 blocos (8K); em 32K (8.192 blocos) caía
   no caminho que relê `scores` da memória global a cada uma das 4 passadas do
   radix select + 2 varreduras. Subi para `REG_CAP=32` (bit-idêntico).

## Arquivos alterados

- `engine/crates/gpu/kernels/k_index.metal` — `REG_CAP` 8→32 no
  `k_index_topk_parallel` (caminho em registradores cobre 8.192 blocos).
- `engine/crates/gpu/src/spec.rs` — guarda no `effective_depth`, no `prefill`
  (semeadura do cache MTP) e no `decode`, desligando a especulação quando o
  prefixo não cabe no cache denso da cabeça MTP (`trunk.history().len() >=
  mtp.cache_cap()`).
- `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md` — benchmark novo.

Nota: `docs/tasks/_judge_reports/IDXe.md` apareceu modificado no working tree
durante a sessão; **não é meu** (edição concorrente de outro worker/coordenador).
Não toquei nem reverti.

## Gate (saídas)

```bash
cd engine && cargo test --workspace
# 79 suítes "test result: ok", 0 falhas. Sampler CHI-square é o caso mais lento (~2 min).

python3 docs/tasks/_runner/ratchet.py check
# RATCHET OK (exit 0; a única linha REGRESSION é a V12.batch_vs_decode_state, informativa por E7.3)

cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxb_sparse -- --nocapture
# 96 passos, cap 256: esparsa×densa rel_l2=3.632e-3 (piso 3,633e-3); pooling GPU×CPU 3.987e-6 — ok

cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxc_plan -- --ignored --nocapture --test-threads=1
# IDXc DecodePlan summary: dispatches_1pass=946 waves=683 barriers=682 qsa_layers=10
#   fusions={gdn_pre:30 gdn_out:30 hc_read:81 moe_router:40 moe_gate_up:40 moe_shared:40 lm_head_argmax:1 index_prep_pool:10}
# PlanConcurrent(unfused) vs LegacySerial (40 tokens): rel_l2=0.000e0 bit_diffs=0
# PlanConcurrent(fused)    vs LegacySerial (40 tokens): rel_l2=1.626e-6 top1 igual
```

## Medições (servidor `serve`, Metal, indexer, AC, `lockf`)

Protocolo: `LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768`,
`LLMH_MTP_DEPTH` variável, pack realinhado, cliente SSE `temperature=0`
`enable_thinking=false` `max_tokens=64`, prompts versionados
`bench/decode_bench/prompts/{decode_1k,prefill_8k,prefill_32k}.txt`.

| contexto | tokens | depth 0 | depth 2 (padrão) | depth 3 |
|---|---:|---:|---:|---:|
| 1K | 1.026 | 45,50 tok/s | **87,42 tok/s** | 58,16 tok/s |
| 8K | 8.080 | — | **48,19 tok/s** | — |
| 32K | 32.253 | — | **40,77 tok/s** | — |

TTFT (depth 2): 1K = 8,11 s · 8K = 68,52 s · 32K = 348,57 s.

Todas as respostas sem NaN, `error=null`, `finish_reason=length` e texto coerente.

### Números-chave

- **Ganho do MTP (1K):** depth 2 = 1,92× sobre depth 0 (87,42 vs 45,50 tok/s);
  depth 3 = 1,28× (mais lento que 2: o `verify` de `r=4` não compensa).
- **Indexer vs denso:** com MTP depth 2, 1K com indexer = 87,42 tok/s vs ~98,9
  tok/s do denso (`V15.spec.decode_tok_s_off` do ratchet) — o indexer custa ~12%
  mesmo quando esparso==denso (≤2.048).
- **8K/32K** caem no AR esparso (mesmo caminho do depth 0): 48,19 / 40,77 tok/s,
  consistente com a IDXe (51,25 / 42,97 tok/s em depth 0).

## Por que não fechei as metas stretch (dispatches <500 e ≥100 tok/s)

- **Dispatches <500:** as 946 que restam são dominadas por `k_qmv_fast_q8/q4`
  (280), `k_fused_hc_read_{down,up}` (162) e `k_hc_write` (80). As fusões MoE
  (`moe_gate_up_swiglu`, `shared_gate_up_swiglu`) e HC já são profile-guided —
  o próprio `plan.rs` documenta que fundir o `out_proj`/`shared_down` regrediu
  (+0,635 ms/tok). Fundir `score+topk` não é limpo (grids diferentes: 256 TG
  vs 1 TG). Preferi não arriscar a paridade bit-exata exigida pelo `idxc_plan`.
- **≥100 tok/s em 1K/8K:** requer que a cabeça MTP e o `verify` (V14) passem a
  usar atenção **esparsa** em contexto longo. Hoje ambos são densos: a cabeça
  MTP tem cache denso de 2.048 tokens e `verify.rs` usa `sdpa_vector`/2-pass
  denso. O pack **tem** os pesos do indexer da camada MTP
  (`mtp.layers.0.self_attn.indexer.*`), então o caminho correto é portar o
  indexer para a cabeça MTP e para o `verify` — trabalho grande demais para uma
  fatia e com alto risco de quebrar a paridade V14. Em vez de deixar o servidor
  quebrar (o estado anterior), fiz a degradação graciosa (fallback para AR
  esparso) e deixei o trabalho de paridade registrado aqui.

## Desvios / dúvidas

- O `depth 3` em 1K ficou abaixo do `depth 2` (58 vs 87 tok/s) numa medição de
  tiro único; pode haver ruído de aceite, mas a direção (depth 2 ótimo) é a
  esperada pelo custo do `verify r=4`.
- Não editei `docs/benchmarks/ratchet.json` (proibido sem decisão). As métricas
  novas (decode 1K/8K/32K com indexer, ganho MTP) ficam no benchmark, não no
  ratchet.
- A tag `pre-IDXf` aponta para `4718106` (commit anterior ao spec IDXf), mas
  não é uma tag git real listada (`git tag`); é um ref/branch. Usei `git diff
  pre-IDXf` para conferir que meu diff é só os 2 arquivos de código + o benchmark.

## Rodada de correção

Modelo worker: Antigravity (Orca)

### Alterações e diagnóstico

- Mantive as otimizações do indexer presentes: score BF16/multi-row,
  pooling/prep multi-row, top-k em registradores para 8.192 blocos, atenção
  GQA e atenção esparsa em 2-pass. O teste de 8.192 blocos já contém
  regressões de custo e paridade para score BF16 e variantes esparsas.
- As fusões IDXf profundas reduziram o plano a 486 dispatches, mas falharam
  paridade (`rel_l2=6.081e-2`, limite `<2e-2`). Mantendo a cauda
  `moe_down_combine_hc` nos kernels originais, o erro caiu a `2.065e-2`, ainda
  fora do gate. Não encontrei configuração profunda validada abaixo de 500;
  `FusionConfig::all_enabled()` deixa `idxf_deep=false` para preservar o plano
  correto. Piso atualmente validado: 946 dispatches.
- O cache MTP continua denso e limitado; `effective_depth` retorna 0 quando
  o histórico alcança esse limite. 8K/32K seguem em fallback AR; indexer MTP e
  verify esparso não foram implementados.

### Medições do indexer em 8.192 blocos

AC, Metal, release, três execuções externas; cada amostra usa a mediana
interna de 10 repetições. Score compara `k_index_score` f32 e BF16 (paridade
bit-exata); atenção compara 1-pass com GQA/2-pass otimizado.

| Caso | Mediana baseline | Mediana otimizada | Paridade |
|---|---:|---:|---|
| Score, rows=1 | f32 28,6 µs | BF16 29,7 µs | 0 bit diffs |
| Score, rows=3 | f32 22,1 µs | BF16 20,9 µs | 0 bit diffs |
| Sparse, rows=1 | 1-pass 326,6 µs | 2-pass opt 31,6 µs | rel_l2 `1.21e-6` |
| Sparse, rows=3 | 1-pass 348,0 µs | 2-pass opt 54,7 µs | rel_l2 `1.11e-6` |
| Sparse prefill, rows=64 | 1-pass 1.034,3 µs | GQA 887,9 µs | rel_l2 `4.92e-7` |

GQA no decode não acelerou: rows=1/3 foram 366,5/408,0 µs contra
326,6/348,0 µs. A atenção 2-pass otimizada ficou abaixo de 25% do baseline
1-pass nas duas larguras e passou a regressão de custo.

### Decode medido

AC, servidor Metal release, indexer ligado, `LLMH_KV_CAP=32768`, depth 2,
cliente SSE, temperature 0, thinking off, 64 tokens, 1 descarte + 3 medidas.
As séries brutas estão no benchmark IDXf.

| Contexto | Prompt tokens | TTFT mediano | Decode mediano | Estado MTP |
|---|---:|---:|---:|---|
| 1K | 1.026 | 7,740 s | 95,94 tok/s | depth 2 ativo |
| 8K | 8.107 | 67,462 s | 47,52 tok/s | fallback AR |
| 32K | 32.280 | 309,564 s | 49,94 tok/s | fallback AR |

Metas de 100 tok/s em 1K/8K e MTP ativa em 8K/32K não foram atingidas.
Não carreguei MLX/MTPLX: a árvore da referência é protegida/read-only e o
worker não deve iniciar `local.mtplx.qwen4`; as medições AR acima são o piso
observado do engine no mesmo protocolo longo, mas não estabelecem um piso
externo MLX/MTPLX.

### Gates desta rodada

| Gate | Estado e saída |
|---|---|
| `idxb_sparse` | PASS — rel_l2 `3.633e-3` no teto `<=3.633e-3`; pooling `3.987e-6`. |
| `idxc_plan` | PASS — 946 dispatches; unfused bit-exato (`bit_diffs=0`); fused rel_l2 `2.865e-7`, top1 `220` igual ao serial. |
| V9 E2E | PASS — N=3, decode mediano `66.721 tok/s`, prefill `67.121 tok/s`, 896 dispatches, AC. O teste escreveu artefatos V9 em `docs/tasks/TASK-003-artifacts/`. |
| `cargo test --release --workspace` | PASS — 79 suites; 280 passed, 0 failed, 68 ignored; exit 0. |
| `ratchet.py check` | FAIL — `V9.metal.peak_rss_gb` e `V9.metal.startup_s` regrediram; em duas séries N=3, RSS mediano `0.282 GB`, startup `0.058 s`. `ratchet.json` não foi alterado. |

Os gates de dispatch `<500`, MTP longa, decode `>=100 tok/s` em 1K/8K e
ratchet final permanecem reprovados. Não relaxei limiares.
