# IDXn — kernels de prefill (MoE, qmm, hc, atenção densa, scan GDN) (2026-12-16)

Máquina: M3 Max (05f31e0b530b), em AC (`pmset` antes e depois de cada bloco), GPU sob `lockf -k /tmp/llmh-pack.lock`, sem outro processo de GPU meu. Clock pelo IOReport (`/tmp/idxl/gpufreq.py`, 250 ms), porque `sudo`/powermetrics não funcionam no ambiente do agente.

- **Base:** tag `judge-IDXm2` (3afda90), compilado de `git archive` em `/tmp/idxn/base`.
- **Novo:** árvore de trabalho da IDXn. Todos os kernels novos ficam atrás de `LLMH_IDXN_KERNELS` (padrão `all`; `none` volta aos kernels V12/IDXm no mesmo binário).
- Dados brutos: `docs/tasks/TASK-003-artifacts/bench_IDXn.json` e `/tmp/idxn/`.

## 1. Identidade

Os kernels novos são bit a bit iguais aos que substituem. `idxn_prefill_ab` compara, no motor inteiro, logits, hidden final, estado GDN/KV de todas as camadas e cache do indexer (FNV-1a):

| Prompt | Tokens | Impressão digital (base = `none` = `all`) |
|---|---|---|
| decode_1k | 1025 | `0145d8699b265e07/008944dffec936d1` |
| prefill_8k | 8079 | `a221e34db3cfaae9/e57ba0f9ecf670d9` |
| prefill_32k | 32252 | igual entre `none` e `all` (gate `idxn_ab_32k`) |

As impressões de 1K e 8K são as mesmas medidas antes de qualquer kernel novo. `idxk_spec_identity` dá `f3fdf74321a79fb7` (padrão) e `56e71f8c2d52a7a1` (legado). `idxj_verify_identity` dá `f33bb1fa13d4e76b` (padrão) e `f04a2a63e7bba900` (legado). A E1(b) pós-prefill é idêntica à registrada: 8K 7/0,625 e 32K 11/1,625; 1K e código passam a estrita.

## 2. Prefill no mesmo processo (A/B alternado `none` × `all`, GPU por chunk)

| Prompt | GPU base | GPU novo | novo/base | parede base | parede novo |
|---|---|---|---|---|---|
| 1K (1025) | 1,169 s | 0,866 s | **0,740** | 1,223 s | 0,920 s |
| 8K (8079) | 9,66 s | 7,49 s | **0,776** | 10,18 s | 7,80 s |
| 32K (32252) | 41,24 s | 30,87 s | **0,749** | 43,04 s | 33,17 s |

1K e 8K: N=3, ordem ABBA, medianas. 32K: N=1, dentro do gate. Um chunk de 1024 linhas em contexto longo cai de ~1,2–1,3 s para ~0,95–1,0 s.

## 3. Tempo por estágio (chunk do 8K, `LLMH_IDXM_PROFILE_QSA=1`, ms/chunk, só proporções)

O perfil sincroniza a cada estágio, então serve só para proporções. A coluna "novo" é anterior à conv1d paralela.

| Estágio | base | novo | novo/base |
|---|---|---|---|
| moe.gate_up | 337 | 183 | 0,54 |
| gdn.in_proj | 156 | 147 | 0,94 |
| moe.down | 128 | 91 | 0,71 |
| sparse_attn (k_index, fora da fatia) | 79 | 76 | 0,97 |
| gdn.scan | 72 | 54 | 0,75 |
| hc.down | 66 | 47 | 0,72 |
| hc.up + hc.gate_mean | 70 | 36 | 0,51 |
| gdn.out_proj | 53 | 53 | 1,00 |
| qkv_proj (QSA) | 44 | 38 | 0,86 |
| moe.shared | 36 | 36 | 1,00 |
| dense_attn (≤ 2048 chaves) | 33 | 14 | 0,41 |
| total do perfil | 1198 | 895 | 0,75 |

## 4. Micro-bench por kernel (`idxn_moe_bench`, mínimo de 11, mesma entrada, bit a bit igual)

| Kernel | antigo | novo | novo/antigo |
|---|---|---|---|
| MoE gate_up, distribuição real de uma camada (1025 linhas) | 7,5–8,8 ms | 4,4–4,8 ms | 0,54–0,60 |
| MoE down | 3,0–3,3 ms | 2,2–2,4 ms | 0,71–0,75 |
| MoE gate_up, só tiles cheios (sintético) | 5,2 ms | 3,5 ms (~9,9 TFLOPS) | 0,67 |
| qmm in_proj_qkv (1024×8192×2048) | 3,40 ms | 3,18 ms (10,8 TFLOPS) | 0,94 |
| hc_read inteiro | 1,84 ms | 1,28 ms | 0,69 |
| atenção densa kv=1025 | 7,77 ms | 2,81 ms | 0,36 |
| atenção densa kv=2048 | 22,8 ms | 8,0 ms | 0,35 |

Diagnóstico do MoE: as contagens por expert num chunk real são muito desiguais (mediana 9 linhas, 51 experts vazios, máximo 846). O kernel antigo usava um threadgroup por expert e N-tile; o expert mais carregado serializava o fim do dispatch. Com tiles de 64 linhas, o custo segue `D·tiles + m·linhas` com D ≈ 14 linhas equivalentes. A parte fixa (desquantização) é ~30% do tempo na distribuição real.

## 5. Servidor (porta 8117/8118)

Protocolo: `run_decode.py` v1, 64 tokens, `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`, spec MTP depth 2 adaptativo, `LLMH_SPEC_LOG=1`.

### 5.1 A/B pareado (número principal)

Os dois servidores ficam no ar ao mesmo tempo (novo 8117, base 8118), com 1 requisição de aquecimento por lado. Depois vêm 4 rodadas por contexto, alternando uma requisição de cada lado em ordem ABBA, então os dois lados enfrentam o mesmo estado térmico.

| Contexto | TTFT base (mediana) | TTFT novo (mediana) | **novo/base (mediana dos pares)** | decode base | decode novo |
|---|---|---|---|---|---|
| 1K | 1,904 s | 1,648 s | **0,882** | 86,5 tok/s | 86,6 tok/s |
| 8K | 12,37 s | 9,82 s | **0,796** | 91,4 | 86,9 |
| 32K | 53,90 s | 40,92 s | **0,800** | 75,4 | 78,7 |

- **Clock:** médio com GPU ocupada 1034 MHz (338–1380). A máquina estava estrangulada nessa janela: o próprio base fez 8K em 12,4 s, contra 10,3–11,2 s na janela da IDXm.
- **Pico de memória:** base 18,51 GB, novo 18,52 GB. 0 erros.
- **Por que 1K fica em 0,88 e não em 0,74:** no servidor, o TTFT de 1K inclui partes fixas que não mudaram (semeadura MTP, tokenização, primeiro passo).

### 5.2 Sequencial (base_a, new_a, new_b, base_b): confundido pelo estrangulamento

Sob carga contínua, o clock cai de ~1290 para ~900 MHz depois de ~4 min. Quem roda primeiro leva vantagem.

| Servidor | MHz médio | 1K | 8K | 32K |
|---|---|---|---|---|
| base_a | 1290 | 1,43 s | 10,2 s | 42,5 s |
| new_a | 976 | 1,08 | 8,9 | 43,9 |
| new_b | 960 | 1,57 | 10,8 | 41,9 |
| base_b | 1038 | 1,72 | 11,5 | 54,6 |

Medianas: novo/base = 0,84 (1K), 0,85 (8K) e 0,94 (32K). Não uso este bloco como número principal.

### 5.3 Novo sozinho numa janela mais fria

Primeira tentativa do A/B. O base não abriu porque faltava o manifesto do tokenizer na árvore arquivada.

| Servidor | MHz médio | 1K | 8K | 32K |
|---|---|---|---|---|
| new_a | 1264 | 1,01–1,02 s | 7,74–7,82 s | 32,6–33,6 s |
| new_b | 1043 | 0,97 | 7,83–8,01 | 38,0–48,5 |

Na janela de clock alto, o novo atinge 8K ≈ 7,8 s e 32K ≈ 33 s, perto do MTPLX (7,07 / 35,6 s). Em 1K fica em ~1,0 s, contra 0,88 s do MTPLX.

## 6. Decode (A/B pareado passo a passo, `idxn_decode_paired`, método da IDXm2)

Dois motores no mesmo processo: A com prefill `all`, B com `none`. Passos pareados, ordem invertida a cada rodada.

| Caso | forced A/B | greedy A/B | verify A/B (drafted) | steps/drafted A, B | tokens e logits iguais |
|---|---|---|---|---|---|
| 1K depth 2 | 0,997 | 0,992 | 1,002 (2) | 112/216, 112/216 | sim |
| 1K depth 1 | 0,996 | 0,978 | 0,999 (1) | 148/144, 148/144 | sim |
| 1K A/A (controle) | 1,004 | 1,003 | 0,987 (2) | igual | sim |
| 8K depth 2 | 0,991 | 1,000 | 0,986 (2) | 96/189, 96/189 | sim |
| 8K depth 1 | 0,991 | 0,990 | 0,995 (1) | 111/108, 111/108 | sim |

Todas as razões ficam dentro da faixa do controle A/A. Como o estado depois do prefill é bit a bit igual e o caminho de decode/verify não mudou, o decode é o mesmo por construção.
