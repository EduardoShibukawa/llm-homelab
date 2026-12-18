# IDXr — prefill experimental: bf16 no MoE, scan GDN, chunk 2048 (2026-12-18)

Worker: Claude Opus 5.5 (Orca, task_93da37a99737). Base `7353043` (tag `judge-IDXv2`), HEAD `8086b8a` (só spec). M3 Max, AC em todas as medições (`pmset` gravado em cada script), GPU sob `lockf -k /tmp/llmh-pack.lock`, clock por `bench/tools/gpufreq.py`. Brutos em `/tmp/idxr/`. Porta 8123.

## 1. Resumo

| Alavanca | Flag (padrão desligado) | Numérica | Ganho medido |
|---|---|---|---|
| 1. Ativações bf16 no MoE | `LLMH_IDXR_MOE_BF16=1` | **bit a bit igual** | 8K in-process 0,989 |
| 2. Scan GDN em blocos de lanes | `LLMH_IDXR_GDN_SCAN=1` (`l16`; `l8`/`l4` para comparação) | **bit a bit igual** | estágio do scan 0,75; 8K in-process 0,984 |
| 3. Chunk 2048 | `LLMH_IDXR_CHUNK=1` (`LLMH_PREFILL_CHUNK` tem precedência) | muda (kernels escolhidos por M) | servidor 8K 0,973, 32K 0,978; pico 32K 16,0 → 7,1 GB |
| 1+2+3 | as três | como a 3 | **servidor 8K 0,941 (7,04 s), 32K 0,943 (29,1 s), 1K 0,979** |

- Alvo TTFT 8K ≤ MTPLX: **não atingido**. Na mesma janela, MTPLX 6,16 s contra 7,04 s (0,875 do nosso; a diferença caiu de 21% para 14%).
- 32K continua à frente do MTPLX (29,1 s; o MTPLX mediu 34,8 s na janela fria da IDXq, não remedido aqui).
- Ganho combinado ≥ ~5%: **sim** (5,9% em 8K, 5,8% em 32K, A/A 1,000).
- Paridade: alavancas 1 e 2 bit a bit (impressão digital do motor inteiro e teacher-forced nas 40 camadas). Chunk 2048: E1(b) estrita em 1K e código, guarda de 8K melhor que a registrada (token 12, margem 0,125 contra 7/0,625) e 32K igual à registrada (token 11, margem 1,625); teacher-forced por camada **mais perto** do oráculo f64 nas 40 camadas (rel_l2 0,81–0,97×).

## 2. Alavanca 1: ativações bf16 no MoE

Os kernels IDXn do MoE já arredondavam `x` para bf16 na carga (`bfloat(float)`), e `hidden` (SiLU(gate)·up) e a saída dos experts já eram valores bf16 guardados em f32. Guardar em bf16 muda só o tráfego de memória, não um bit:

- `x` convertido uma vez por camada (`k_prefill_idxr_f32_to_bf16`, RNE, a mesma conversão da carga) num buffer sem uso no prefill (`x_pairs`);
- gate/up e down instanciados com `XT`/`OT` = `bfloat` (templates `idxn_gather_dual_v1` e `idxn_gather_v1`; as instâncias f32 continuam iguais);
- combine lendo a saída bf16 (`k_prefill_idxr_moe_combine_bf16`, mesma aritmética).

Identidade (`idxq_prefill_ab`, `LLMH_IDXR_MOE_BF16=0` × `1`): 1K `0145d869…/008944df…` e 8K `a221e34d…/e57ba0f9…` nos dois braços, os mesmos da IDXq.

## 3. Alavanca 2: scan GDN em blocos de lanes (bit a bit)

O scan da IDXn usa um simdgroup por coluna `(head, dv)` e duas `simd_sum` de 32 lanes por linha (10 shuffles). O kernel novo (`k_prefill_idxr_gdn_scan_l{4,8,16}`) põe `32 / LPC` colunas num simdgroup, `LPC` lanes por coluna e `128 / LPC` elementos do estado por lane. Cada lane soma os seus grupos de 4 numa árvore local e só `log2(LPC)` shuffles cruzam lanes.

A árvore reproduz a borboleta xor 1, 2, 4, 8, 16, que a IDXq mostrou ser o `simd_sum` do M3 Max: o grupo `j` da lane `l` é a antiga lane `l·NG + j`. Cada soma tem os mesmos operandos (a adição é comutativa), então a saída é bit a bit igual. Conferido no motor inteiro: as três variantes dão as mesmas impressões digitais em 1K e 8K, e o teacher-forced (§6) dá saída igual nas 40 camadas.

Não implementei o scan chunked/WY (algoritmo em blocos com MMA): a reestruturação bit a bit já tira 25% do scan sem risco de paridade, e o scan inteiro é ~6% do prefill 8K. O WY renderia no máximo ~3% a mais, com risco numérico alto (produtos de decaimento por bloco, inversa triangular).

Perfil por estágio (8K, `LLMH_IDXM_PROFILE_QSA=1`, soma de 30 camadas × 8 chunks, `/tmp/idxr/l2prof/`):

| Variante | scan (ms) |
|---|---|
| base (IDXn) | 451,8 / 459,7 / 450,6 |
| l16 (TG 4) | 343,8 / 343,1 (TG 1: 349,0; TG 2: 346,1; TG 8: 336,2) |
| l4 | 442,9 / 442,0 |
| l8 | 705,5 / 704,3 (TG 1: 659,3; TG 8: 739,5) |

O `l8` fica mais lento; não investiguei a causa (ocupação ou registradores). O padrão da flag é `l16`.

## 4. A/B no mesmo processo (alavancas 1 e 2)

`idxq_prefill_ab` (ABBA, 5 rodadas, 30 s de pausa antes de cada prefill, PIPE ligado, `/tmp/idxr/inproc/`). Todas as variantes bit a bit iguais ao base.

| Comparação | prompt | parede A (s) | parede B (s) | B/A parede | B/A GPU | clock (mediana) |
|---|---|---|---|---|---|---|
| A/A | 8K | 7,389 | 7,390 | **1,000** | 0,999 | 1372 |
| L1 (MoE bf16) | 8K | 7,371 | 7,294 | **0,989** | 0,989 | 1371 |
| L2 (scan l16) | 8K | 7,384 | 7,268 | **0,984** | 0,984 | 1373 |
| L1+L2 | 1K | 1,145 | 1,118 | 0,976 | 0,971 | 1278 (série inteira) |
| L1+L2 | 8K | 7,379 | 7,186 | **0,974** | 0,973 | |
| L1+L2 | 32K | 31,18 | 30,05 | **0,964** | 0,964 | |

O 32K de L1+L2 teve duas rodadas com clock baixo (36,2/36,3 s, nos dois braços na mesma rodada); a razão das medianas não muda com ou sem elas.

## 5. Servidor, mesma janela (as três alavancas, MTPLX)

Protocolo (`/tmp/idxr/srv_campaign.sh`, `seq.sh`, `srv1.sh`, `srv_mtplx.sh`, `client.py`):
- servidor release novo por lançamento, porta 8123, `LLMH_KV_CAP=32768`;
- sequência aquecimento 1K → 1K → 8K → 32K, 30 s de pausa antes de cada requisição medida;
- `footprint` do servidor depois de cada requisição (protocolo V16a, mesma fase em todos os braços);
- 5 ciclos com os braços base, A/A (cópia do base), L12 (alavancas 1+2), chunk (alavanca 3), all (1+2+3) e MTPLX (só 8K, servidor dele sozinho sob o mesmo `lockf`, `/tmp/mtplx-clean-v2` só leitura);
- ordem invertida nos ciclos pares.
- CSV por requisição com clock e Gciclos: `/tmp/idxr/srv/per_request.csv`.
- Agregação: `/tmp/idxr/srvagg.py` (razão por ciclo) e `/tmp/idxr/srvvalid.py` (base agrupado base+A/A).

**Janela inválida:** nos ciclos 2 e 3 a GPU caiu para 553–986 MHz em requisições do base (8K 17,6 e 11,1 s), e no ciclo 3 o braço all ficou em 1108–1150 MHz. Essas requisições saem da tabela abaixo (critério: clock ativo ≥ 1250 MHz em 1K/8K e ≥ 1200 MHz em 32K). As razões por ciclo normalizadas por Gciclos, que usam todas as requisições, dão o mesmo resultado (coluna "ciclos").

| Braço | 1K TTFT (razão) | 8K TTFT (razão; ciclos) | 32K TTFT (razão; ciclos) | pico após 32K |
|---|---|---|---|---|
| base+A/A agrupado (N=9/8/8) | 1,179 | 7,478 | 30,90 | 16,0 GB |
| A/A sozinho (N=5) | 1,000 | 1,001; 0,999 | 1,000; 1,000 | 16,0 GB |
| L12 (N=4/5/5) | 0,977 | 0,972; 0,973 | 0,977; 0,976 | 16,0 GB |
| chunk 2048 (N=5) | 1,003 | 0,973; 0,972 | 0,978; 0,964 | **7,1 GB** |
| **all** (N=4) | **0,979** (1,155 s) | **0,941** (7,04 s); 0,942 | **0,943** (29,1 s); 0,938 | **7,1 GB** |
| MTPLX (N=5) | | 0,824 (6,16 s); 0,819 | | |

Clock mediano das requisições válidas: 1366–1380 MHz (1K/8K) e 1276–1294 MHz (32K).

TTFT por requisição válida (s):
- all 8K: 7,034 / 7,056 / 7,030 / 7,040;
- all 32K: 29,08 / 28,61 / 29,17 / 29,46;
- MTPLX 8K: 6,407 / 6,138 / 6,160 / 6,127 / 6,426.

**Decode** (64 tokens, mediana; depth 2, MTP):

| Braço | 1K | 8K | 32K |
|---|---|---|---|
| base+A/A | 96,7 | 94,2 | 96,5 |
| L12 | 103,3 | 97,0 | 100,4 |
| chunk | 93,8 | 94,4 | 98,8 |
| all | 94,0 | 105,1 | 96,1 |

- Sem regressão. As alavancas 1 e 2 não tocam o decode, e o estado pós-prefill é bit a bit igual.
- O prompt de 1K (1025 tokens) é um chunk só em todos os braços, então o estado é igual nos cinco braços: a faixa de 1K (93,8–103,3) é ruído de requisição. A dispersão de um mesmo braço vai de 83 a 115 tok/s.
- O verify não mudou, então o `ab_v14d.py` não se aplica.

## 6. Paridade

### 6.1 E1(b) contra o prefill M=1 (`idxm_e1b_post_prefill`, chunk 2048)

`/tmp/idxr/e1b/chunk2048.{log,json}`; referência M=1 em cache (`/tmp/idxr/refcache`).

| Prompt | depth 0 / 2 | 1ª divergência | margem M=1 | regra | resultado |
|---|---|---|---|---|---|
| decode_1k | 0 e 2 | token 0 | 0,0 | E1(b) estrita (≤ 0,25) | PASS (igual ao 1024: o prompt é um chunk só) |
| code (5,4K) | 0 e 2 | nenhuma | — | E1(b) estrita | **exato** |
| prefill_8k | 0 e 2 | token 12 | 0,125 (1 ULP) | guarda: token ≥ 7, margem ≤ 0,625 | PASS, e passaria na E1(b) estrita |
| prefill_32k | 0 e 2 | token 11 | 1,625 | guarda: token ≥ 11, margem ≤ 1,625 | PASS (igual ao registrado) |

`E1B_ACCEPTED_DIVERGENCE` não foi alterada. A bateria de gates repete o `idxm_prefill` completo com as três flags ligadas (§7).

### 6.2 Teacher-forced por camada contra o oráculo f64

`idxr_layer_teacher_forced` (`tests/idxr_prefill.rs`, `/tmp/idxr/tf/tf_2048.{log,json}`):
- **Entradas:** os 2048 primeiros tokens do `prefill_8k`, sobre a trajetória do próprio oráculo (`model::oracle64`). A entrada da camada `l` é a saída f64 da camada `l − 1`, em f32.
- **GPU:** roda a camada inteira (PLE, hc, GDN ou QSA densa, hc, MoE com roteamento próprio, hc) em chunks de 1024 (2 × 1024, estado carregado) e de 2048 (1 × 2048), cada um com as flags 1+2 desligadas e ligadas (`prefill::idxr_layer_chunked`).
- **Resultado:**
  - nas 40 camadas, chunk 2048 com rel_l2 contra f64 menor que o chunk 1024: razão 0,808–0,965, mediana 0,914;
  - flags 1+2 com saída bit a bit igual nas 40 camadas, nos dois chunks.

Amostra (rel_l2 contra f64, chunk 1024 → 2048):

| camada | tipo | 1024 | 2048 |
|---|---|---|---|
| 0 | GDN | 1,743e-2 | 1,628e-2 |
| 3 | QSA | 1,555e-2 | 1,440e-2 |
| 13 | GDN | 3,787e-2 | 3,445e-2 |
| 22 | GDN | 5,516e-2 | 4,893e-2 |
| 36 | GDN | 2,751e-2 | 2,223e-2 |
| 39 | QSA | 2,179e-2 | 1,920e-2 |

O erro médio em ULP bf16 do valor f64 também cai na maioria das camadas, mas sobe em 8 (0, 12, 13, 17, 18, 30, 31, 33). Na camada 0 ele vai de 18,6 para 233,5 com rel_l2 menor. Essa média é dominada por elementos f64 perto de zero (ULP minúsculo); a mediana robusta não foi calculada. O critério dos gates existentes (V12/E7) é o rel_l2.

Causa provável: o split-k do qmm (`mlx_emu::qk::choose_split_k`) e o kernel denso (`k_dense::dense_kernel`) são escolhidos por M. Com 2048 linhas a ordem de soma muda em algumas projeções.

### 6.3 Logits do último token contra o f64 (fim a fim)

`idxr_oracle_compute` + `idxr_oracle_compare`, mesmos 2048 tokens, `/tmp/idxr/oracle/`. O oráculo levou 975 s na CPU.

| Braço | rel_l2 contra f64 | max_abs | top-1 |
|---|---|---|---|
| chunk 1024 (flags 1+2 desligadas ou ligadas: mesma impressão digital) | 0,535 | 9,45 | = f64 |
| chunk 2048 (idem) | 0,627 | 13,07 | = f64 |

Fim a fim, depois de 2048 passos de recorrência, os dois ficam longe do f64 (rel_l2 ≈ 0,5), e a ordem entre eles se inverte em relação ao teacher-forced. É uma única amostra dominada pela amplificação caótica do 1 ULP (o mesmo fenômeno da E1 e da IDXh), então não serve de régua. O critério da decisão é o teacher-forced por camada (§6.2), mas registro o número.

## 7. Memória (V16a, `footprint`)

Pico após 32K (fase 1K → 1K → 8K → 32K, servidor):

| Braço | após 1K | após 8K | após 32K |
|---|---|---|---|
| chunk 1024 (base, A/A, L12) | 2,94–3,0 | 4,48–4,54 | 16,0 GB |
| chunk 2048 (chunk, all) | 3,0 | 4,85 | **7,1 GB** |

Diagnóstico do pico do chunk 1024 (pendência da IDXv), `/tmp/idxr/mem/`:
- **Crescimento por chunk** (`LLMH_V17_TRACE=1`, linha com `footprint`/`peak` por chunk): no chunk 1024 o footprint cresce ~0,5 GiB por chunk a partir de ~6K tokens (2,6 → 15,4 GiB em 32K). No 2048 cresce ~0,1 GiB por 1K tokens (3,8 → 6,6 GiB).
- **Natureza** (`idxr_mem_probe` com `footprint` do próprio processo): a memória é toda `IOAccelerator (graphics)`, 15 GB sujos no meio do prefill. É transitória: terminado o prefill, o footprint volta a 2,55 GB nos dois chunks; só o pico fica.
- **O que não é:** o crescimento é igual com `LLMH_IDXN_KERNELS=none`, com `LLMH_IDXM_LEGACY_QSA=1` e com PIPE desligado. Não há alocação de buffer por chunk no código (arenas com `reset`).
- **Hipótese:** o teto (~15–17 GB) bate com os pesos dos experts no pack no-copy (~16 GB de 20 GB): páginas do pack tocadas pela GPU contadas como `IOAccelerator` enquanto o prefill está em voo.
- **Não explicado:** por que o chunk 2048 acumula menos. Não investiguei mais; com o chunk 2048 o pico fica em 7,1 GB.

## 8. Propostas de padrão

| Flag | Proposta | Motivo |
|---|---|---|
| `LLMH_IDXR_MOE_BF16` | ligar | bit a bit, −1,1% em 8K |
| `LLMH_IDXR_GDN_SCAN` (l16) | ligar | bit a bit, −1,6% em 8K (−25% do scan) |
| `LLMH_IDXR_CHUNK` | ligar, com decisão do owner | −2,7% em 8K, −2,2 a −3,6% em 32K e pico 32K de 16,0 para 7,1 GB; E1(b) e teacher-forced passam. Muda números: re-baseline de `V15.spec.tokens_per_step_thinking` (proposta em `ratchet_pending/IDXr.json`) e hashes novos onde o prompt passa de 1151 tokens |

Nenhum padrão foi mudado nesta fatia.

## 9. Gates

Bateria `/tmp/idxr/gates.sh` (cópia da IDXv2 + 7 execuções com as três flags ligadas), AC, `lockf`, `--release`, `--test-threads=1`, `/tmp/idxr/gates/status.txt`. Janela de 912–1014 MHz (média dos 180 s anteriores): só serve como gate, não como medida de tempo.

- **Flags desligadas: 27/27 PASS** (identidades, IDXp/IDXo, `workspace`, `idxb_sparse`, `idxc_plan`, `v12_prefill`, `idxm_prefill`, `idxn_prefill_ab`, `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `kindex_timing`, `idxg_long_mtp`).
- **Flags ligadas** (`LLMH_IDXR_MOE_BF16=1 LLMH_IDXR_GDN_SCAN=1 LLMH_IDXR_CHUNK=1`):
  - `idxk_spec_identity`, `idxj_verify_identity`: PASS, hashes iguais (os prompts cabem num chunk);
  - `v12_prefill`: PASS, 40/40 (worst_tf_cpu 1,064e-3 ≤ 2e-3);
  - `idxm_prefill`: PASS (E1(b) da §6.1);
  - `v15_spec`: PASS;
  - `idxg_long_mtp`: PASS (divergência na posição 16 com margem AR 0,25 = 2 ULP, inclusiva; no base, posição 32 com margem 0);
  - `idxk_spec_identity` legado: **FAIL esperado, hash novo** `78efbe36f8e3ef38`. Só o chunk muda o hash: com MOE_BF16+GDN_SCAN e chunk 1024 o hash continua `56e71f8c2d52a7a1`. `idxj_verify_identity` legado com as flags: `b95de5c0ea1713b7` (base `f04a2a63e7bba900`).

| Hash | Flags desligadas | Flags 1+2 | Flags 1+2+3 |
|---|---|---|---|
| `idxk_spec_identity` | `f3fdf74321a79fb7` | igual | `f3fdf74321a79fb7` |
| `idxk_spec_identity` legado | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` | `78efbe36f8e3ef38` |
| `idxj_verify_identity` | `f33bb1fa13d4e76b` | igual | `f33bb1fa13d4e76b` |
| `idxj_verify_identity` legado | `f04a2a63e7bba900` | — | `b95de5c0ea1713b7` |
| `V15` tps_thinking (probe) | 2,1610 `9ab7d051…` | — | **2,2768** `0521cc96…` |

**Ratchet:** os artefatos regravados pela bateria (janela < 1,2 GHz) foram copiados para `/tmp/idxr/gate_artifacts/` e restaurados do HEAD. `ratchet.py check` dá RATCHET OK; só aparecem as regressões informativas pré-existentes (`V14.rollback_ms`, `V12.batch_vs_decode_state_over_mlx_floor`, V9/V13b).

## 10. Comandos

```sh
# identidade + A/B no mesmo processo
/tmp/idxr/ab_inproc.sh <dir> <label> "LLMH_IDXR_MOE_BF16=0;LLMH_IDXR_GDN_SCAN=0" "LLMH_IDXR_MOE_BF16=1;LLMH_IDXR_GDN_SCAN=1" prefill_8k 5 30
# E1(b) contra M=1 com chunk 2048
/tmp/idxr/e1b_chunk.sh chunk2048 LLMH_PREFILL_CHUNK=2048 LLMH_IDXM_PROMPTS=decode_1k,code,prefill_8k,prefill_32k
# teacher-forced por camada contra f64 (CPU + GPU, ~15 min)
LLMH_IDXR_OUT=/tmp/idxr/tf/tf_2048.json lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxr_prefill idxr_layer_teacher_forced -- --ignored --nocapture --test-threads=1
# oráculo f64 dos logits (sem GPU) e comparação
cargo test --release -p gpu --test idxr_prefill idxr_oracle_compute -- --ignored --nocapture
LLMH_PREFILL_CHUNK=2048 lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxr_prefill idxr_oracle_compare -- --ignored --nocapture --test-threads=1
# memória
LLMH_PREFILL_CHUNK=1024 LLMH_IDXR_FP_AT=30 LLMH_KV_CAP=32768 lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxr_prefill idxr_mem_probe -- --ignored --nocapture --test-threads=1
# servidor (porta 8123) e agregação
/tmp/idxr/srv_campaign.sh; python3 /tmp/idxr/srvagg.py; python3 /tmp/idxr/srvvalid.py
```
