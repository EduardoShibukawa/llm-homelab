# IDXm2 — o prefill novo deixou o decode mais lento? (A/B no mesmo binário)

Worker: Claude Opus 5.5 (Orca, dispatch ctx_1db1c3e2d075, task_a439904eaad2). Base: HEAD `8fbc360` (código = `judge-IDXm`). Porta 8118. Sem commit, sem push, sem edição de `ratchet.json`.

## 1. Conclusão

**A regressão não foi demonstrada.** No mesmo binário, o decode e o verify depois do prefill novo (A) e do legado (B) ficam dentro de ±1,5%. Esse é o mesmo ruído que o controle A/A (código idêntico nos dois lados) mostra.

O que explica a queda do A/B do juiz (binários diferentes, 91 → 83 tok/s):
1. **Clock da GPU.** Nesta janela ele variou de 807 a 1261 MHz entre servidores. ms/passo acompanha o clock mais do que o modo (§3).
2. **Profundidade efetiva do controlador adaptativo** (achado da IDXl). Com `LLMH_MTP_DEPTH=1` fixo, a aceitação no servidor é idêntica entre A e B: accepted/steps 0,680 = 0,680 em 1K e 0,658 = 0,658 em 8K. Com profundidade adaptativa, o 8K do B ficou mais tempo em k=2 (drafted/steps 1,43 contra 1,11), pela sorte do controlador por processo.
3. **DVFS logo depois do prefill.** O prefill legado ocupa a GPU por 9 s (1K) a 70 s (8K) antes do decode; o novo, por 1,4 a 11 s. No A/B in-process sem pareamento (§4.1), o B decodificou com o clock 3 a 5% mais alto em 1K. Por ciclo (ms × MHz), A ≤ B. Por isso o método final é pareado por passo (§4.2), que anula o DVFS.
4. **Conteúdo gerado diferente.** Os prefills novo e legado têm numérica diferente (IDXm §5), e o texto greedy diverge. O custo do verify depende do conteúdo (roteamento MoE das linhas), e a aceitação de um prompt único também. Não é custo do estado pós-prefill: com tokens forçados idênticos, A = B.

Nenhuma correção foi necessária. As identidades não mudaram (§6).

## 2. Arquivos alterados

| Arquivo | O quê |
|---|---|
| `engine/crates/gpu/tests/idxm2_decode_ab.rs` (novo) | `decode_ab`: dois `SpecMetalEngine` no mesmo processo (A padrão, B `LLMH_IDXM_LEGACY_QSA=1`, lido na abertura), alternados por rodada. Mede decode M=1 por posição e verify/draft GPU por passo com profundidade fixa 1 e 2. `decode_paired`: A e B alternados **passo a passo**; decode com tokens forçados idênticos, decode greedy e laço especulativo intercalado; reporta a mediana da razão A/B por par. `LLMH_IDXM2_B_ENV` escolhe o ambiente do lado B (A/A, 1024 linhas etc.). Não muda matemática. |
| `engine/crates/gpu/src/metal_engine.rs` | `LLMH_IDXM2_INDEXER_STEP_ROWS=<n>`, só diagnóstico, lido na abertura: linhas do scratch do indexer por camada no caminho novo. Padrão 4, sem mudança de comportamento. Isola o efeito de layout da arena (o legado usa 1024). |

Scripts e dados brutos: `/tmp/idxm2/` (`ab.sh`, `server.sh`, `agg.py`, `inproc.sh`, `inagg.py`, `paired*.sh`, `pagg.py`, `main/`, `inproc_*`, `paired_*`, `gates/`).

## 3. A/B no servidor, mesmo binário (`/tmp/idxm2/serve`, cópia do release do HEAD)

**Protocolo.**
- Servidor do protocolo comum na porta 8118, com `LLMH_SPEC_LOG=1`.
- Cliente `run_decode.py --ctx 1k 8k --runs 4 --warmup 1`.
- Ordem alternada: A B B A A B B A, depois A1 B1 B1 A1 A1 B1 (`1` = `LLMH_MTP_DEPTH=1`).
- A = padrão; B = `LLMH_IDXM_LEGACY_QSA=1 LLMH_IDXM_MTP_SEED_PLAN=1`.
- Clock por `gpufreq.py … 250`; pmset "AC Power" no início e no fim de todos os servidores.
- Linhas `spec:` por requisição, sem o warmup.
- Um servidor A sobrou com n=3 em 8K: a linha `spec:` sai no reset da requisição seguinte, e o primeiro servidor não tinha a requisição final de flush.

**Clock** (MHz médio com GPU > 50% ativa, por servidor):

| | a | b | c | d |
|---|---|---|---|---|
| A | 1261 | 908 | 941 | 807 |
| B | 856 | 888 | 807 | 839 |
| A1 | 861 | 941 | 948 | — |
| B1 | 799 | 880 | 893 | — |

**Medianas por lado (n = requisições):**

| Ctx | Lado | n | tok/s | ms/passo | verify GPU ms | drafted/steps |
|---|---|---|---|---|---|---|
| 1K | A | 16 | 75,5 | 24,13 | 21,01 | 1,08 |
| 1K | B | 16 | 83,0 | 22,66 | 19,82 | 1,09 |
| 1K | A1 | 12 | 76,3 | 21,49 | 18,93 | 0,97 |
| 1K | B1 | 12 | 74,4 | 23,12 | 20,70 | 0,97 |
| 8K | A | 15 | 72,7 | 23,28 | 20,52 | 1,11 |
| 8K | B | 16 | 68,9 | 26,70 | 23,09 | 1,43 |
| 8K | A1 | 12 | 73,8 | 21,94 | 19,12 | 0,97 |
| 8K | B1 | 12 | 71,9 | 24,01 | 21,05 | 0,99 |

**Dentro da mesma profundidade efetiva** (verify GPU ms, mediana, n entre parênteses):

| Ctx | d/s | A | B |
|---|---|---|---|
| 1K | <1,05 (depth=1) | 18,93 (12) | 20,70 (12) |
| 1K | 1,05–1,2 | 19,16 (9) | 20,16 (13) |
| 8K | <1,05 (depth=1) | 19,12 (12) | 21,05 (12) |
| 8K | 1,05–1,2 | 20,52 (9) | 21,62 (7) |
| 8K | 1,7–2,1 | 16,82 (3) | 25,14 (6) |

**Leitura.**
- Nos buckets de mesma profundidade, A não é mais lento que B; em ms ele é até mais rápido.
- A variação entre servidores do mesmo lado é maior que a diferença entre lados. Exemplos: A_a fez 17 ms/passo a 1261 MHz e A_d fez 24–29 ms a 807 MHz em 1K; A1_a fez 28–31 ms e A1_b, 20,6–21,7 ms.
- A normalização pelo clock médio do servidor (Mciclos, em `/tmp/idxm2/main_agg.txt`) dá 8K depth=1 A 17,87 × B 17,82, igual, e 1K depth=1 A 17,83 × B 16,78. Ela é enviesada: no B, o clock médio do servidor é dominado pelo prefill longo, não pela janela de decode.
- O servidor não resolve diferenças < 5% nesta janela. Por isso medi in-process (§4).
- **C/D** (só `MTP_SEED_PLAN` / só `LEGACY_QSA`) não foram rodados: o A/B não mostrou diferença atribuível ao modo. A semeadura já é bit-idêntica (IDXm §7.2), e o isolamento in-process (§4) cobre o `LEGACY_QSA` sozinho, que é o D.

## 4. In-process, sem servidor (`tests/idxm2_decode_ab.rs`)

O B in-process é só `LLMH_IDXM_LEGACY_QSA=1` (= D). A semeadura é global por processo e bit-idêntica.

### 4.1 `decode_ab` (alternado por rodada, 4 rodadas + 1 de aquecimento, 64 tokens)

Mciclos = mediana de ms × MHz/1000, com o clock do `gpufreq` no instante do passo.

| Ctx | Medida | A ms | A MHz | A Mciclos | B ms | B MHz | B Mciclos |
|---|---|---|---|---|---|---|---|
| 1K | decode M=1 | 13,34 | 1231 | 16,59 | 13,21 | 1292 | 16,99 |
| 1K | verify k=1 | 15,06 | 1194 | 17,87 | 14,69 | 1237 | 18,16 |
| 1K | verify k=2 | 18,55 | 1153 | 21,22 | 17,92 | 1183 | 21,07 |
| 8K | decode M=1 | 16,72 | 854 | 14,60 | 16,55 | 805 | 14,56 |
| 8K | verify k=1 | 19,95 | 792 | 16,11 | 19,73 | 823 | 16,20 |
| 8K | verify k=2 | 26,33 | 752 | 19,94 | 24,96 | 832 | 19,53 |

- Por ciclo: decode e verify k=1 empatam ou favorecem A; verify k=2 fica entre +0,7% (1K) e +2% (8K).
- Em 1K, o B decodifica com o clock mais alto porque o prefill legado deixa a GPU num P-state mais alto.
- Um controle com 6 prefills extras no A (`LLMH_IDXM2_WARM_A=6`, `inproc_decode_1k_warm`) caiu numa janela de ~700 MHz e ficou inconclusivo: decode +4% em ms, +6,5% por ciclo; verify k=1 −1,4% por ciclo.
- Daí o desenho pareado.

### 4.2 `decode_paired` (A e B alternados passo a passo; a ordem dentro do par inverte a cada rodada)

| Ctx | Comparação | rodadas | decode **forçado** A/B | decode greedy A/B | verify k=2 A/B |
|---|---|---|---|---|---|
| 1K | **A/A (controle, código idêntico)** | 6 | **1,0145** | 0,9949 | 0,9885 |
| 1K | A × B (novo × legado) | 4 | 1,0155 | 0,9482 | 1,0160 |
| 1K | A × B (réplica) | 6 | 1,0137 | 0,9909 | 0,9957 |
| 1K | A × A com scratch de 1024 linhas | 6 | 1,0054 | 0,9988 | 1,0147 |
| 8K | A × B (novo × legado) | 4 | 0,9921 | 1,0061 | 0,9961 |

- "Forçado" = mesma sequência de 64 tokens nos dois motores, com trabalho de MoE idêntico; só o estado KV/indexer pós-prefill difere. É o teste direto da hipótese "o estado pós-prefill novo deixa o decode mais lento".
- As razões por rodada variam de 0,95 a 1,08 (`pagg.py`). O par tem um efeito de ordem: quem roda em segundo no par tende a ser mais lento, e a inversão a cada rodada o cancela só em média.
- **A × B forçado em 1K (1,014–1,016) é igual ao A/A (1,0145).** O desvio é do método (provavelmente o motor aberto primeiro), não do prefill.
- Em 8K, todas as razões ficam em 0,992–1,006.
- O scratch do indexer de 4 contra 1024 linhas (layout da arena) também não muda nada além do ruído.
- Hipóteses do enunciado descartadas por medição: workspace do indexer reduzido a 4 linhas, layout/residência de buffers e estado KV pós-prefill. O cache MTP semeado é bit-idêntico (IDXm §7.2), e a aceitação com profundidade fixa no servidor é igual. Não medi o PLE history separadamente: ele não afeta o custo por passo com tokens forçados idênticos.

## 5. Ambiente e ruído

- AC Power em todas as medições (`*.power`). `pmset -g therm` sem aviso.
- A GPU estava ~19% ativa com a máquina ociosa, por outros processos. Com autorização do usuário durante a tarefa, encerrei 3 `htop` esquecidos, e a atividade ociosa caiu para ~9%.
- Continuam ativos: 4 `VTDecoderXPCService` (vídeo em algum app) e várias sessões de agentes (claude/pi/opencode/freebuff), que não são minhas.
- Os clocks desta tarde (670–1260 MHz) ficaram bem abaixo do pico (1380) e variaram muito entre rodadas.
- Um `decode_paired` A/A falhou uma vez com `kIOGPUCommandBufferCallbackErrorOutOfMemory` (dois motores no processo, com pressão externa); passou ao repetir.

## 6. Gates

A mudança de código no motor é uma flag de diagnóstico, desligada por padrão. Rodei os gates que a cobrem (`/tmp/idxm2/gates/status.txt`, AC, `lockf`, `--test-threads=1`):

| Gate | Resultado |
|---|---|
| `cargo test --workspace` | PASS, 0 falhas |
| `idxk_spec_identity` padrão | PASS, `IDXk ident total=f3fdf74321a79fb7` |
| `idxk_spec_identity` com `LLMH_IDXM_LEGACY_QSA=1` | PASS, `total=56e71f8c2d52a7a1` |
| `idxj_verify_identity` padrão | PASS, `IDXj ident prompt=decode_1k total=f33bb1fa13d4e76b` |
| `idxj_verify_identity` com `LLMH_IDXM_LEGACY_QSA=1` | PASS, `total=f04a2a63e7bba900` |

O restante da bateria comum não foi rodado: nenhum caminho padrão mudou, e as identidades bit a bit (padrão e legado) comprovam isso.

## 7. Comandos

```sh
# servidor (A/B mesmo binário)
/tmp/idxm2/ab.sh /tmp/idxm2/main "A_a:" "B_a:LLMH_IDXM_LEGACY_QSA=1 LLMH_IDXM_MTP_SEED_PLAN=1" … ; python3 /tmp/idxm2/agg.py /tmp/idxm2/main
# in-process
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=32768 LLMH_IDXM2_PROMPT=decode_1k LLMH_IDXM2_REPS=4 \
  cargo test --release -p gpu --test idxm2_decode_ab decode_ab -- --ignored --nocapture --test-threads=1
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=32768 LLMH_IDXM2_PROMPT=prefill_8k LLMH_IDXM2_REPS=4 \
  cargo test --release -p gpu --test idxm2_decode_ab decode_paired -- --ignored --nocapture --test-threads=1
# controle A/A e scratch 1024: LLMH_IDXM2_B_ENV="LLMH_IDXM2_NOOP=1" / "LLMH_IDXM2_INDEXER_STEP_ROWS=1024"
```

## 8. Pendências

- O decode absoluto não ficou nas metas nesta janela (1K ≥ 100, 8K ≥ 95 tok/s), pelo clock baixo. Não é efeito da IDXm.
- O controlador de profundidade adaptativa continua dando profundidades efetivas diferentes por processo (IDXl). Para comparar decode entre binários no servidor, use `LLMH_MTP_DEPTH=1` ou o `decode_paired`.
- Não rodei 32K: o A/B do juiz tinha n=1, e 8K pareado já não mostra efeito.
