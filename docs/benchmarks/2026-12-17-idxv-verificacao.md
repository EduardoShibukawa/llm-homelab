# IDXv — fatia de verificação (2026-12-17)

Worker: Claude Opus 5.5 (Orca, task_aa0492168bc3). Base `08b9ffe` (HEAD `a124550`). Todas as medições em AC (`pmset -g batt` antes de cada comando), sob `lockf -k /tmp/llmh-pack.lock`, release, `--test-threads=1`. Clock: `bench/tools/gpufreq.py` a 250 ms, média de MHz ativo ponderada pela fração ativa (amostras com atividade > 30%). Brutos em `/tmp/idxv/`. Relatório: `docs/tasks/_worker_reports/IDXv.md`.

## 1. V9 `startup_s`

Protocolo do `v9_bench` (processos novos, `MetalEngine::open` cronometrado no filho), com `LLMH_V9_REPETITIONS=7`, numa janela de 1369 MHz (`/tmp/idxv/items2/v9_startup_n7.log`):

| run | 0 | 1 | 2 | 3 | 4 | 5 | 6 | mediana |
|---|---|---|---|---|---|---|---|---|
| startup (s) | 0,049 | 0,088 | 0,089 | 0,085 | 0,091 | 0,084 | 0,086 | **0,086** |

**Resultado: 0,086 s > 0,081 s.** `bench_V9.json` não foi regravado. As baterias de gates repetem o padrão com N=3: 0,048/0,110/0,086 e 0,049/0,085/0,085.

**Perfil de `open`** (`tests/idxv_startup.rs`, processos novos, `/tmp/idxv/startup.log`):

| Condição | `open` (s) |
|---|---|
| processos vazios em sequência, sem pausa | 0,065, 0,056, depois 0,043–0,045 |
| com 5 s de pausa entre processos | 0,050–0,088 |

Com estágios separados, só `MetalContext::new()` (`MTLCreateSystemDefaultDevice` + `newCommandQueue`) já leva **0,038–0,056 s**; `GpuPack::open` 0,004–0,008 s; `Pack::open` 0,0025 s.

**Causa provável:** o tempo é dominado pela criação do device Metal (código do sistema/driver), e o valor depende do estado da GPU:
- o 1º filho do `v9_bench` sai sempre em ~0,049 s;
- os seguintes, que abrem logo depois de um processo que fez prefill+decode e liberou GBs de buffers Metal, saem em ~0,085 s;
- a GPU ociosa por alguns segundos também deixa mais lento.

O best de 0,0514 s corresponde ao estado "rápido". Não há sinal de regressão no código de `open`: os estágios do engine somam ~0,01 s fora do device.

## 2. `V15.spec.tokens_per_step_thinking` — bisseção

A sonda `idxv_tps_thinking_probe` (em `tests/v15_spec.rs`) reproduz só o caminho da métrica, na mesma sequência do `run_bench_child`: warmup, AR, varredura k=1..3 fixa, thinking-low em k=2. O valor é determinístico (greedy) e é impresso com o hash dos 256 tokens.

| Código | tokens_per_step_thinking | hash dos tokens |
|---|---|---|
| `e919e59` (commit do best, V16a) | 2,1982758621 | `270b045517642d72` |
| `a2d07ad` (V17: chunk do prefill 512 → 1024) | 2,1610169492 | `9ab7d051a839be4c` |
| HEAD | 2,1610169492 | `9ab7d051a839be4c` |
| HEAD com `LLMH_PREFILL_CHUNK=512` | **2,1982758621** | **`270b045517642d72`** |

- `a2d07ad` é o único commit de `engine/` entre o best e a primeira mudança: a bisseção termina em um passo.
- HEAD com chunk 512 reproduz o best bit a bit (mesmo hash).
- **Conclusão:** a métrica mudou pela troca de chunk da V17, uma mudança numérica aceita (V17 aprovada pelo juiz em `828d569`, com paridade remedida). Pela decisão 4, cabe re-baseline para 2,1610. Não editei o `ratchet.json`.

## 3. Decode 1K, E1(b) (antes "4 ULP")

`idxg_long_mtp` com `LLMH_IDXG_PROMPT=decode_1k` no HEAD (`/tmp/idxv/items2/idxg_1k.log`, 1295 MHz):
- primeira divergência na posição 27 (AR 11, spec 318);
- margem AR 0,125 = **1 ULP bf16** (2 ULP = 0,25);
- `e1b_near_tie=true`, `e1b_pass=true`.

Os 4 ULP da IDXg não aparecem mais no HEAD; a E1(b) estrita passa e não há entrada de guarda a criar.

## 4. `idxb_sparse`

Medido `rel_l2 = 3,633e-3` (igual nas três passadas). Limiar do código apertado de `< 1e-2` para `<= 4e-3`; passa.

## 5. `k_index`: asserts de tempo

Os dois asserts de custo (`score_bf16_us <= 1,05 × score_f32_us` e `sparse2_opt_us < 0,25 × sparse1_us`) foram para `bench_indexer_and_sparse_at_8192_blocks_timing` (`#[ignore = "GPU timing; lockf, AC"]`, chama `bench_guard`). Os limiares não mudaram.

Na primeira passada, o teste não ignorado mediu `score_bf16 = 29,3 us` contra `score_f32 = 27,4 us` (0,94×). Isso teria reprovado o assert antigo; o teste ignorado, logo depois, mediu 1,16×.

Ainda resta no teste não ignorado um assert de tempo (`pg_us < p1_us`, prefill `sparse_gqa` contra `sparse`) que a spec não listou. Ficou onde estava.

## 6. V14 critério (d) pareado

`run_paired_ratio`: no mesmo processo, logo depois da amostra de perf do P3:
- 8 pares; cada par é um bloco de 4 decode(1) e um bloco de 4 verify(3)+commit(3);
- a ordem dentro do par alterna (ABBA);
- há um bloco de aquecimento de cada antes dos pares.

A razão é a mediana das razões por par; o (d) usa a mediana entre os 3 processos, com teto 1,35. A razão não pareada antiga fica como informativa. O JSON grava `V14.verify3_over_decode1_paired`, os pares por processo, `criterion_d_metric`, `criterion_d_paired_n` e `criterion_d_paired_block`.

| Janela | MHz | Medianas por processo (pareada) | (d) pareada | Não pareada |
|---|---|---|---|---|
| itens (`items2`) | 1088 | 1,269 / 1,294 / 1,400 | **1,2935** PASS | 1,4291 |
| gates, PIPE desligado | 1155 | 1,240 / 1,302 / 1,316 | **1,3020** PASS | 1,4416 |
| gates, PIPE ligado | 1014 | 1,387 / 1,327 / 1,376 | **1,3755** FAIL | — |
| A/B v14 PIPE=0/1 | ver §8.3 | | | |

Em janelas estranguladas a razão pareada fica abaixo da não pareada (a não pareada mede o decode antes e o verify depois, com o clock caindo no meio). Mesmo assim, ela sobe quando o clock cai muito: 1,24–1,30 a ~1150 MHz, 1,33–1,39 a ~1010 MHz. Ver §8.3.

## 7. Memória por chunk (protocolo V16a)

`/usr/bin/footprint -p <pid>` (`phys_footprint_peak`) no servidor release depois de cada requisição. Servidor novo por lançamento, sequência warmup 1K → 8K → 32K, pausa de 20 s, PIPE desligado (default da época). Dois lançamentos por chunk, na ordem 1024, 2048, 4096, 4096, 2048, 1024. O pico é o do processo inteiro até aquele ponto (o 32K inclui o 8K). Δswap foi 0 em todos, salvo uma leitura de +1,8 GB do sistema em `c4096_a` 32K, que não se repetiu. Dados: `/tmp/idxv/mem/`.

| chunk | pico após 1K | pico após 8K (GB) | pico após 32K (GB) | TTFT 8K / 32K (s, clock) |
|---|---|---|---|---|
| 1024 | 2,58 | 5,83 / 5,83 | **17,41 / 17,41** | 9,29 @1159, 8,24 @1275 / 34,56 @1229, 34,44 @1233 |
| 2048 | 2,58 | 4,87 / 4,87 | **7,13 / 7,13** | 9,10 @1113, 7,59 @1356 / 32,68 @1213, 31,31 @1262 |
| 4096 | 2,58 | 6,64 / 6,70 | **9,74 / 9,80** | 8,72 @1257, 7,98 @1311 / 34,30 @1187, 32,52 @1257 |

- O padrão da IDXq se confirma com o `footprint`: o chunk 1024 tem o maior pico em 32K (17,4 GB), o 2048 o menor (7,1 GB).
- O 1024 em 32K fica ~10 GB acima do 2048. Isso não se explica por workspace proporcional ao chunk e merece investigação na IDXr; a suspeita é a alocação de scratch ou de cache do indexer na faixa de 1024 linhas.
- Com PIPE ligado e chunk 1024 (§8): 8K 4,59 GB, 32K 16,38 GB.

## 8. `LLMH_IDXP_PREFILL_PIPE` — A/B no servidor

Servidor release na porta 8122 com um processo por braço; requisição de warmup 1K e pausa de resfriamento antes de cada requisição medida.

Braços:
- A: PIPE=0;
- B: PIPE=1;
- A′ (controle A/A): PIPE=0.

A ordem gira por rodada (A B A′ / B A′ A / A′ A B…), N=5 por braço. A TTFT vem do `run_decode.one_request`; o clock é o da janela da TTFT de cada requisição. O CSV por requisição para refazer a conta está em `/tmp/idxv/pipe_ttft_clock_per_request.csv`.

### 8.1 Janela 1 (8K e 32K, pausa de 30 s; `/tmp/idxv/pipe/`)

| | A (s) | B (s) | A′ (s) | B/A parede | A′/A parede | B/A ciclos | A′/A ciclos |
|---|---|---|---|---|---|---|---|
| 8K (~1375 MHz) | 7,734 | 7,564 | 7,748 | **0,978** | **1,002** | 0,976 | 1,001 |
| 32K (1218–1363 MHz) | 32,93 | 31,44 | 32,13 | 0,955 | 0,976 ✗ | **0,958** | **1,003** |

Razões por rodada em 8K, B/A: 0,974, 0,991, 0,979, 0,971, 0,973.

### 8.2 Janela 2 (só 32K, pausa de 45 s; `/tmp/idxv/pipe32/`)

| | A (s) | B (s) | A′ (s) | B/A parede | A′/A parede | B/A ciclos | A′/A ciclos |
|---|---|---|---|---|---|---|---|
| 32K (960–1363 MHz) | 33,42 | 31,39 | 31,89 | 0,939 | 0,954 ✗ | **0,958** | **1,004** |

**A/A de parede em 32K:** falhou nas duas janelas (2,4% e 4,6%). O clock variou de 960 a 1363 MHz entre requisições da mesma janela (uma requisição A a 960 MHz levou 41,9 s).

**Normalização por ciclos (TTFT × MHz ativo da requisição):** fecha o A/A em 0,3–0,4% e dá o mesmo B/A (0,958) nas duas janelas. O PIPE não perdeu em nenhuma leitura: B contra o conjunto A∪A′ dá 0,976 e 0,947.

**Decisão** (coordenador, msg_5565f76785cc): 8K pela parede e 32K por ciclos, coerente com a decisão 4 do owner (tempo de parede dependente de clock é informativo). **Default trocado para ligado**; `LLMH_IDXP_PREFILL_PIPE=0` desliga.

O próprio gate `idxp_prefill_pipe_ab` (in-process, bit a bit) mediu em 32K razões de parede de 0,960, 0,931 e 0,989.

### 8.3 Gates com os dois defaults

| | PIPE desligado (default antigo) | PIPE ligado (default novo) |
|---|---|---|
| Diretório | `/tmp/idxv/gates/` | `/tmp/idxv/gates_pipe1/` |
| Clock médio | 1063 MHz | 1038 MHz |
| Resultado | 27/27 PASS | 26/27 PASS |
| Falha | — | `v14_verify` (d) pareado 1,3755 > 1,35 a 1014 MHz; (a)/(b)/MTP/det PASS |

Hashes iguais nos dois (tabela no relatório).

**A/B do `v14_verify` PIPE=0/1 na mesma janela** (`/tmp/idxv/v14ab/`, ordem 0 1 0 1):

| Rodada | PIPE | MHz | (d) pareada (medianas por processo) | Resultado |
|---|---|---|---|---|
| r1 | 0 | 1131 | **1,3612** (1,361 / 1,337 / 1,399) | FAIL |
| r2 | 1 | 1042 | 1,3150 (1,404 / 1,280 / 1,315) | PASS |
| r3 | 0 | 1084 | 1,3214 (1,321 / 1,300 / 1,342) | PASS |
| r4 | 1 | 1079 | 1,3076 (1,394 / 1,308 / 1,288) | PASS |

- O PIPE não afeta o (d): o prefill não está na região cronometrada, e PIPE=0 também reprovou uma vez.
- O critério (d) pareado oscila entre 1,24 e 1,40 em janelas de 1000–1160 MHz. O teto de 1,35 fica dentro dessa faixa de ruído, nos dois defaults.
- Isso vai para o owner (ver o relatório).
