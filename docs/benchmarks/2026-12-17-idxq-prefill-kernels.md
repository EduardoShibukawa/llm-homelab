# IDXq — kernels de prefill II, janela fria, chunk e perfil do MTPLX

Data: 2026-12-17, 10:30–14:30 (−03). Máquina: M3 Max 48 GB, AC em todas as medições (`pmset` gravado antes e depois de cada servidor e teste), `powermode 2`. Base: `a8b13f2` (código = `judge-IDXp`); binário do base `/tmp/idxq/serve_base` (`git archive a8b13f2`). Clock da GPU por IOReport (`/tmp/idxl/gpufreq.py`, média ponderada pela atividade, amostras com GPU > 30%). Dados brutos e scripts: `/tmp/idxq/`.

## 1. Resumo

| Pergunta | Resposta |
|---|---|
| Kernel bit a bit mais rápido para a atenção esparsa de prefill? | **Não.** 16 variantes bit a bit, todas entre 1,00× e 3,9× o tempo da original (§2). |
| Ainda há folga bit a bit nos GEMMs do prefill? | Pouca, ~2–4% do total. gate_up roda a 9,3 TFLOPS úteis, mais 10% de padding inerente ao MMA 8×8; `in_proj` a 10,8 TFLOPS (§3). |
| Decode 1K ≥ 100 numa janela fria? | **Sim:** base 100,2 / 108,3 / 100,8 tok/s, mediana 100,8, a 1380 MHz (§4). |
| TTFT 8K ≤ MTPLX na janela fria? | **Não.** Base 7,63 s, PIPE 7,46 s, MTPLX 6,15 s, todos a ~1370 MHz (§4). |
| `LLMH_IDXP_PREFILL_PIPE` no frio | Ganha parede: 8K 0,977, 32K 0,944; 1K neutro. Bit a bit igual. Proposta de padrão (§5). |
| Chunk 2048/4096 (`LLMH_PREFILL_CHUNK`) | **Não é bit a bit** (logits diferentes já no 1º token). 2048 ganha 3–6% em 8K e ~7% em 32K (mesmo processo e servidor); 4096 não ganha. A divergência greedy passa de 2 ULP em 3 de 4 casos. Só registro (§6). |
| De onde vêm os ~20% do MTPLX em 8K? | MoE ~57% da diferença, GDN ~35%, hc ~8%; a atenção QSA é igual ou melhor no nosso lado (§7). |

## 2. Atenção esparsa de prefill (`k_attn_sparse_gqa_shared`)

### 2.1 Micro-bench

Chunk de 1024 linhas, 16 cabeças, 2 KV, `head_dim` 256, top-k 512 blocos de 4, listas crescentes (16 blocos recentes + sorteio). A original mede **10,3 ms** em kv 8192 e **10,6 ms** em 32768, igual ao perfil real (10,23 ms por camada por chunk). Todas as variantes foram conferidas contra a original: `bit_diffs=0` em todas.

| Variante | Ideia | 8K | 32K |
|---|---|---|---|
| `p1_bb` | cópia estruturada da original | 1,065 | 1,065 |
| `p2_bb` / `p4_bb` | 2 / 4 pares por barreira (bf16) | 1,023 / 1,167 | 1,023 / 1,210 |
| `p1_ff` / `p2_ff` | K e V em f32 na memória do threadgroup (sem repetir o desempacotamento em 8 simdgroups) | 1,143 / 1,260 | 1,141 / 1,300 |
| `p2_fb` | só K em f32, 2 pares | 1,096 | 1,082 |
| `h2_s1` / `h2_s2` | 2 cabeças por simdgroup (K/V desempacotado uma vez, 2 cabeças) | 1,114 / 1,110 | 1,114 / 1,125 |
| `h4_s1` / `h4_s2` | 4 cabeças por simdgroup | 1,397 / 1,812 | 1,422 / 1,848 |
| `h2_d` / `h4_d` / `h8_d` | H cabeças por simdgroup, K/V direto do dispositivo, sem barreiras | 1,191 / 1,386 / 3,895 | 1,360 / 1,564 / 3,901 |
| `pf` | próximo par em registradores + buffer duplo, uma barreira por par | 1,026 | 1,000 |
| `t1` / `t2` | redução transposta dos 8 scores (9 shuffles em vez de 40), 1 / 2 pares | 1,166 / 1,134 | — |

### 2.2 Diagnóstico (ablações, não bit a bit)

Medidas sobre uma cópia da original, só para achar o gargalo:

| Ablação | Tempo / original |
|---|---|
| sem a carga cooperativa (K/V lidos da memória do threadgroup sem escrever) | 0,537 |
| sem barreiras | 0,932 |
| sem o acúmulo de V | 0,629 |
| sem os scores | 0,591 |
| sem scores e sem V | 0,143 |

- Com listas iguais em todas as linhas (tudo no cache) o tempo não muda (10,30 ms): não é banda de memória.
- Scores e V somam ~85% e são aditivos, então o kernel é limitado por emissão de instruções/latência por simdgroup.
- As variantes que cortam instruções (f32, H cabeças, transposta) perdem ocupação ou acrescentam seleções e ficam mais lentas.
- Prefetch (`pf`) não muda nada.

### 2.3 Achado: a ordem do `simd_sum`

`tests/idxq_sparse.rs::idxq_simd_sum_order_probe` (2.097.152 amostras com expoentes de −20 a +20):

| Árvore | Diferenças contra `simd_sum` |
|---|---|
| `x += shuffle_xor(x, d)`, d = 1, 2, 4, 8, 16 | **0** |
| `x += shuffle_xor(x, d)`, d = 16, 8, 4, 2, 1 | 1.243.840 (59%) |
| `shuffle_down` 16..1 + broadcast | 1.243.840 |

O `simd_sum` do M3 Max é bit a bit a borboleta xor 1→16. Por isso a redução transposta (`t1`/`t2`) deu `bit_diffs=0`. Uma reescrita de redução pode usar esse fato sem mudar um bit.

## 3. GEMMs do prefill: teto bit a bit

Micro-bench `idxn_moe_bench`, camada 0, 1024 linhas:

| Projeção | ms | TFLOPS |
|---|---|---|
| `moe.gate_up` (v1) | 4,456 | 7,7 em média; 9,3 úteis no MMA (ver abaixo) |
| `moe.down` (v1) | 2,250 | 7,6 |
| `in_proj_qkv` (N 8192, K 2048) | 3,18 | 10,8 |
| `in_proj_z` | 1,62 | 10,6 |
| `out_proj` | 1,74 | 9,9 |
| `shared gate` / `up` (N 512) | 0,28 cada | 7,6 |
| `shared_expert_gate` (N 1) | 0,082 | — |

- A paridade bit a bit fixa a sequência de MMAs 8×8×8 por elemento. Sobram só tile, distribuição e onde moram os operandos.
- No gate_up, a IDXn mediu 3,7 ms de MMA em 4,45 ms. O padding a múltiplos de 8 linhas por expert dá 1,098× (360.208 linhas calculadas para 328.000 reais nas 40 camadas do log), e é inerente ao MMA 8×8.
- Modelo de custo `D·tiles + linhas`:
  - tiles de 128/256 para experts pesados: 0,971 do gate_up (~0,7% do total);
  - shared expert com gate+up+SiLU fundidos: ~0,06 ms por camada e chunk (~0,3% do total).
- Teto realista bit a bit: ~2–4% do prefill, longe da diferença para o MTPLX.

## 4. Servidor na janela fria (base × PIPE × MTPLX)

**Protocolo:**
- Porta 8121, um servidor por vez, ordem rotativa, 3 lançamentos por lado.
- `cold_client.py`: mesma requisição do `run_decode.py` (importada), 64 tokens, 1 aquecimento de 1K, depois **60 s de pausa antes de cada requisição medida** (1K, 8K, 32K) e 20 s entre servidores.
- Clock por requisição: durante o prefill, para o TTFT; durante o decode, para o tok/s.
- MTPLX: `/tmp/mtplx-clean-v2`, mesma linha de comando da IDXo/IDXp.

| | 1K TTFT | 1K tok/s | 8K TTFT | 8K tok/s | 32K TTFT | 32K tok/s |
|---|---|---|---|---|---|---|
| base_1 | 1,198 @1379 | 100,2 @1380 | 7,658 @1374 | 93,7 | 32,33 @1308 | 85,1 |
| base_2 | 1,183 @1367 | 108,3 @1380 | 7,612 @1374 | 104,3 | 32,30 @1299 | 93,6 |
| base_3 | 1,177 @1366 | 100,8 @1380 | 7,631 @1373 | 93,6 | 31,86 @1319 | 97,8 |
| PIPE (`new_1`) | 1,203 @1367 | 101,7 | 7,459 @1373 | 101,1 | 30,51 @1315 | 92,4 |
| PIPE (`new_3`) | 1,185 @1367 | 104,4 | 7,454 @1373 | 101,0 | 30,50 @1315 | 100,7 |
| MTPLX_1 | 0,860 @1353 | 75,6 | 6,122 @1366 | 72,1 | 36,18 @1170 | 67,5 |
| MTPLX_2 | 1,169 @949 | 82,1 | 6,723 @1233 | 88,4 | 33,85 @1265 | 68,7 |
| MTPLX_3 | 0,874 @1354 | 75,8 | 6,151 @1372 | 87,5 | 34,77 @1225 | 79,4 |
| **mediana base** | 1,183 | **100,8** | 7,631 | 93,7 | 32,30 | 93,6 |
| **mediana PIPE** | 1,194 | 103,1 | **7,457** | 101,1 | **30,50** | 96,6 |
| **mediana MTPLX** | 0,874 | 75,8 | **6,151** | 87,5 | 34,77 | 68,7 |

- **`new_2` descartado:** nesse lançamento a GPU ficou presa em 338–955 MHz com 100% de atividade e 4–20 W, sem aviso térmico no `pmset -g therm`. O mesmo limite apareceu outras duas vezes na sessão (chunk §6). Não é efeito do código: é o mesmo binário de `new_1`/`new_3`.
- **Decode 1K ≥ 100 vale na janela fria:** base 100,8 de mediana a 1380 MHz, PIPE 103,1. Na janela estrangulada da IDXp (~1,21 GHz) eram 98,6.
- **TTFT 8K:** no frio o MTPLX fica 19–24% à frente (6,15 contra 7,63 / 7,46 s), uma diferença maior que a estimada na IDXp (8,51 contra 7,01 a 1,21 GHz).
- **TTFT 32K:** continuamos à frente (30,5 / 32,3 contra 34,8 s).

## 5. `LLMH_IDXP_PREFILL_PIPE` (proposta de padrão)

| Janela | Medida | serial | PIPE | razão |
|---|---|---|---|---|
| fria, servidor (§4) | TTFT 8K mediana | 7,631 | 7,457 | **0,977** |
| fria, servidor (§4) | TTFT 32K mediana | 32,30 | 30,50 | **0,944** |
| fria, servidor (§4) | TTFT 1K mediana | 1,183 | 1,194 | 1,009 (ruído; chunk único) |
| em aquecimento, mesmo processo (`idxp_prefill_pipe_ab`, 8K, 4 rodadas ABBA, 1373 → 1126 MHz) | parede mediana | 8,238 | 8,069 | 0,980 |
| estrangulada, IDXp (`/tmp/idxp/pipe_ab8k.log`, 6 rodadas) | parede 8K | — | — | 0,999 |

- **Bit a bit:** as impressões digitais são iguais em todas as rodadas (`a221e34db3cfaae9/e57ba0f9ecf670d9/af2f63d2aeb406d2` com `hidden_from` na janela do servidor); `idxp_prefill_pipe_ab` da IDXp cobre 1K/8K/32K × 3 `hidden_from`.
- **Proposta:** ligar por padrão. Ganha 2–6% de parede quando a GPU não está limitada por potência e fica neutro quando está. O padrão no código não foi mudado (decisão no merge).

## 6. Chunk do prefill (`LLMH_PREFILL_CHUNK`)

### 6.1 Identidade

Impressão digital completa (`idxq_prefill_ab`: logits, hidden final, estado GDN/KV, cache do indexer) por processo:

| Prompt | 1024 | 2048 | 4096 |
|---|---|---|---|
| decode_1k (1025 tokens, chunk único) | `0145d869…/008944df…` | igual | igual |
| prefill_8k | `a221e34d…/e57ba0f9…` | `7afa9e8a…/2c42c6f8…` | `7ebf10f0…/61eb7e8e…` |
| prefill_32k | `f820802b…/6f2a34d1…` | `d55d527b…/03c4d75d…` | `982543a1…/7455667f…` |

Não é bit a bit em 8K/32K. A seleção de kernels depende de M (split-k do qmm, tiles do MoE, atenção densa ou esparsa por chunk), e os logits já diferem no 1º token.

### 6.2 Divergência greedy (regra E1(b) como referência)

`idxq_chunk_greedy`: prefill em lote + 64 passos AR greedy por processo, comparando com o chunk 1024. A margem é top1 − top2 em ULP bf16 do top1.

| Prompt | chunk | 1ª divergência | margem no 1024 | margem no outro |
|---|---|---|---|---|
| 8K | 2048 | passo 7 | 7 ULP | 3 ULP |
| 8K | 4096 | passo 11 | 4 ULP | 1 ULP |
| 32K | 2048 | passo 23 | 1 ULP | 0 ULP |
| 32K | 4096 | passo 11 | 9 ULP | 2 ULP |

Em 3 dos 4 casos a divergência acontece com margem > 2 ULP no chunk 1024. Pela régua da E1(b) isso seria divergência nova. **Fica só registrado; o padrão continua 1024.**

### 6.3 Tempo (mesmo processo, pausa de 45–60 s antes de cada prefill)

| chunk | 8K parede (clock) | 32K parede (clock) |
|---|---|---|
| 1024 | 7,536 / 7,528 (1372–1374); 7,739 / 7,770 (1342–1360) | 32,88 (1267); 33,37 (1255) / 32,29 (1322); 33,84 (1253) / 33,12 (1302) |
| 2048 | 7,401 (1324) / 7,314 (1360); 7,305 (1366) / 7,296 (1343) | 30,86 (1268) / 30,61 (1282); 30,75 (1285) / 30,48 (1304); 30,89 (1277) / 31,09 (1273) |
| 4096 | 7,515 (1365) / 7,504 (1366) | 32,25 (1245) / 32,40 (1266) |

- 2048: ~0,97 em 8K e ~0,93 em 32K.
- 4096: ~1,00 em 8K e ~0,98 em 32K.
- Descartadas por clock < 1,2 GHz: 1024 32K B (711 MHz), 2048 1K/8K da primeira passada (815–1088 MHz) e 1024 8K da segunda (933/1120 MHz).

### 6.4 Servidor e pico de memória

Servidor (porta 8121, base, uma requisição de 8K e uma de 32K por lançamento com 60 s de pausa, ordem 1024, 2048, 4096, 2048, 1024; `/usr/bin/time -l` em volta do `serve`):

| chunk | TTFT 8K (clock) | TTFT 32K (clock) | decode 8K / 32K | pico de memória (`peak memory footprint`) |
|---|---|---|---|---|
| 1024 | 7,991 (1359) / 7,892 (1347) | 32,97 (1307) / 33,66 (1273) | 100,2 / 87,1; 93,1 / 89,0 | 18,47 GB nos dois |
| 2048 | 7,476 (1363) / 7,424 (1365) | 31,11 (1281) / 31,17 (1277) | 98,7 / 102,7; 97,9 / 96,8 | 7,48 GB nos dois |
| 4096 | 7,912 (1367) | 33,49 (1223) | 102,6 / 83,4 | 10,28 GB |

- 2048 contra 1024 no servidor: TTFT 8K 0,94, 32K 0,93.
- O pico de memória menor com chunk 2048 do que com 1024 é contraintuitivo. Foi reproduzido nos dois lançamentos de cada lado, mas não investiguei a causa; a contabilidade do `phys_footprint` com buffers no-copy do pack pode pesar. Precisa de conferência antes de usar como argumento.
- Neste bloco o 8K com chunk 1024 ficou em 7,9 s, contra 7,63 s na §4 com o mesmo binário e clock parecido. A diferença entre sessões é maior que a variação dentro de uma sessão, então as razões só valem dentro do mesmo bloco.

## 7. Perfil por estágio: nosso × MTPLX (prefill 8K)

**Método:**
- MTPLX com o instrumento do próprio repositório (`MTPLX_QWEN4_PREFILL_PROFILE=1`, `mtplx/qwen4_prefill_profile.py`, só leitura): barreira `mx.eval` antes e depois de cada componente, tempo de parede.
- Requisição 8K depois de 60 s de pausa: TTFT 6,84 s com as barreiras (6,15 sem), 1364 MHz.
- Diferença entre o relatório depois do aquecimento de 1K e o final: 4 chunks (2048, 2048, 2048, 1944).
- Nosso lado: `idxn_profile` com `LLMH_IDXM_PROFILE_QSA=1` (commit+wait por estágio, GPU por estágio), 1306 MHz. Sem perfil, nosso tempo de GPU do 8K é 7,09 s a 1372 MHz.
- Para comparar sem o custo das barreiras do MLX, os componentes do MTPLX foram escalados por 6,0/6,54. Hipótese: sem barreiras o trabalho cabe em ~6,0 s, o TTFT de 6,15 s menos ~0,15 s fora do tronco; esse resto do MTPLX não foi medido. O nosso perfil soma 7,08 s, igual ao tempo de GPU sem perfil.

| Componente | Nosso (GPU, s) | MTPLX perfil (s) | MTPLX escalado | Diferença (nosso − MTPLX) |
|---|---|---|---|---|
| MoE (router, sort, gate_up, down, shared, combine) | 2,627 | 2,183 | 2,00 | **+0,63** |
| GDN (in_proj, conv, scan, norm_gate, out_proj) | 2,219 | 1,989 | 1,83 | **+0,39** |
| QSA (qkv, indexer, atenção, gate+o_proj) | 1,254 | 1,394 | 1,28 | −0,03 |
| hc_read | 0,825 | 0,755 | 0,69 | +0,13 |
| hc_write | 0,097 | 0,155 | 0,14 | −0,05 |
| PLE | 0,060 | 0,065 | 0,06 | 0,00 |
| **total** | **7,08** | **6,54** | **6,00** | **+1,08** |

Dentro do nosso MoE: gate_up 1,454, down 0,723, shared 0,287, router 0,085, combine 0,065, sort 0,014. Dentro do GDN: in_proj 1,173, scan 0,431, out_proj 0,422, conv 0,139, norm_gate 0,054. No MTPLX, o shared expert sozinho mede 0,223 s (o nosso, 0,287) e o indexer 0,111 s.

**Leitura:**
- **MoE: ~57% da diferença.** O MTPLX roda o MoE de prefill com ativações bf16 e o `gather_qmm` do MLX sobre linhas ordenadas por expert (`sorted_experts`), em chunks de 2048 (o dobro de linhas por expert, menos padding e desquantização por linha). Nós guardamos ativações em f32 e arredondamos para bf16 dentro do kernel (paridade com a referência), com chunk 1024. O chunk 2048 mede só ~3% em 8K no nosso motor, então o resto vem do caminho de dados (bf16 contra f32) e da forma do kernel. Nada disso é bit a bit com o nosso motor.
- **GDN: ~35%.** O MTPLX usa o scan bloqueado sequencial (`mtplx/kernels/gdn_blocked_prefill.py`, porte do omlx: K/Q em blocos de 32 tokens na memória do threadgroup, estado em registradores, reduções por `simd_shuffle_down`), além de entradas em bf16 nas projeções. Ordem de redução diferente: não é bit a bit.
- **QSA:** empata ou ganhamos. Em 32K ganhamos de longe (§4).
- **Fora da GPU do tronco:** o nosso TTFT 8K tem ~0,5 s além da GPU do prefill (7,63 s no servidor contra 7,09 s de GPU no mesmo clock), incluindo a semeadura MTP (~85 ms) e as folgas entre chunks. O PIPE recupera ~0,17 s disso.

## 8. Propostas fora do bit a bit (não implementadas)

| Proposta | Ganho estimado em 8K | Risco de paridade |
|---|---|---|
| Chunk 2048 | 3–6% (8K), ~7% (32K) | Logits diferentes; greedy diverge com margem até 7 ULP no 2048 e 9 ULP no 4096 (§6.2): E1(b) reprovaria como está. |
| Ativações bf16 no MoE de prefill (x e hidden em bf16 na memória em vez de f32 arredondado) | parte dos 0,63 s do MoE; menos banda em gate_up/down | Muda a ordem do arredondamento de entrada; precisa de E1(b) e de reavaliar a paridade contra o MLX. |
| Scan GDN bloqueado no estilo omlx | parte dos 0,43 s do scan | Ordem de redução diferente (`shuffle_down` contra o nosso layout); E1(b). |
| Combinação das três | ~10–15% (estimativa grosseira pela tabela da §7) | Todas acima; precisa de autorização do owner e de uma bateria de paridade nova. |

## 9. Comandos

```sh
# simd_sum (achado) e A/B de prefill no mesmo processo com pausa
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_sparse -- --ignored --nocapture --test-threads=1
LLMH_IDXQ_A="PIPE=0" LLMH_IDXQ_B="PIPE=1" LLMH_IDXQ_PROMPTS=prefill_8k LLMH_IDXQ_ROUNDS=3 LLMH_IDXQ_COOL_S=45 \
  lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_prefill idxq_prefill_ab -- --ignored --nocapture --test-threads=1
# chunk: identidade/tempo e greedy por processo
LLMH_PREFILL_CHUNK=2048 LLMH_IDXQ_A="PIPE=0" LLMH_IDXQ_B="PIPE=0" ... idxq_prefill_ab ...
LLMH_PREFILL_CHUNK=2048 LLMH_IDXQ_PROMPTS=prefill_8k,prefill_32k LLMH_IDXQ_STEPS=64 LLMH_IDXQ_OUT=... idxq_prefill idxq_chunk_greedy
# servidor na janela fria (porta 8121): /tmp/idxq/coldab.sh <dir> 60 1 "1k 8k 32k" "label|bin|env" ...; agregação /tmp/idxq/coldagg.py
# perfil do MTPLX: /tmp/idxq/prof/mtplx_prof.sh; /tmp/idxq/prof/mtplx_diff.py; nosso: /tmp/idxq/prof/ours_agg.py
```
