# IDXl — variância do tempo de GPU (verify 15,5–21 ms no mesmo binário)

Worker: Claude Opus 5.5 (Orca, `claude-opus-5-5`). Base: `5140c27` (tag `pre-IDXl`, código = `judge-IDXk`).
Benchmark: `docs/benchmarks/2026-12-16-idxl-gpu-variance.md`. Dados brutos: `/tmp/idxl/` (CSVs por passo, amostras de sistema e de P-state).

## Resultado em uma linha

**A causa principal das "fases lentas" não é a GPU, é o controlador de profundidade adaptativa.** Nos requests do servidor, a profundidade escolhida explica ~72% da variância do verify GPU por passo (r = 0,85, 44 requests da IDXk na tomada). O controlador travava em k=2 (ou em k=1) por um processo inteiro do servidor: ele nunca é resetado entre requests, e o probe periódico só re-media a profundidade máxima, então um custo de k=1 inflado por uma amostra ruidosa nunca era corrigido. A mitigação (probe da profundidade não escolhida há mais tempo) reduziu os requests travados em k≈2 de 6 para 3 em 22. A dispersão do verify GPU entre rodadas caiu para 1,7% (1K), 0,3% (8K) e 7,8% (32K), contra 1,4%, 3,4% e 12% com o probe antigo. A mediana no servidor foi de 96,8 / 89,9 / 92,2 para **99,3 / 94,7 / 94,7 tok/s** (1K / 8K / 32K, mediana das 6 medições de 2 rodadas alternadas). As metas (1K ≥ 100, 8K ≥ 95) ficaram a 0,7% e 0,3%, dentro do ruído, então **não as declaro atingidas**. A causa secundária é o DVFS da GPU (P-states), um efeito de ~10–15% no verify que não é controlável pelo engine. Pressão de memória e térmica foram medidas e descartadas.

## Correções pedidas pelo juiz da IDXk

| Achado | Correção |
|---|---|
| (1) `reset()` e `Drop` descartavam o erro de `settle_restore()` | Agora registram o erro com `eprintln!("MetalEngine::reset/drop: pending GDN rollback failed: …")` (`metal_engine.rs`). Sem mudança de comportamento. |
| (2) `idxk_spec_identity` só imprimia o hash | Compara com `EXPECTED_IDENTITY_TOTAL = 0x56e7_1f8c_2d52_a7a1` na configuração padrão. Com qualquer override `LLMH_IDXK_*` a comparação é pulada e o teste avisa. Um comentário no teste documenta como atualizar a constante: só após mudança intencional de saída; rodar no base e no novo; o base tem de continuar imprimindo a constante antiga; registrar os dois valores no relatório. Rodado: `IDXk ident total=56e71f8c2d52a7a1`, PASS (antes e depois da mudança do controlador, porque o teste usa profundidade fixa). |
| (3) `engine/ARCHITECTURE.md` | Não tocado. |

## Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/spec.rs` | `DepthController`: campos `step` e `last_run[k]`. O probe periódico (a cada 12 passos) passa a rodar a profundidade **não escolhida** que não roda há mais tempo, em vez de sempre `max_k`. Função `best()` extraída. `LLMH_MTP_PROBE_OTHER=0` restaura o probe da IDXj (A/B). Teste novo `depth_controller_reprobes_shallow_depth_after_settling_deep`: com o probe antigo o controlador escolhe k=1 em 0 de 200 passos; com o novo, em > 150. |
| `engine/crates/gpu/src/metal_engine.rs` | Log do erro de `settle_restore()` em `reset()` e `Drop` (achado 1). |
| `engine/crates/gpu/tests/idxk_spec_identity.rs` | Hash esperado (achado 2). |
| `engine/crates/gpu/tests/idxl_gpu_series.rs` (novo) | `decode_series` e `spec_series`: séries temporais por passo (relógio Unix em ms, GPU e parede, profundidade, tokens emitidos), em CSV, sem mudar matemática. `LLMH_IDXL_GAP_US` insere GPU ociosa entre passos. |
| `/tmp/idxl/sysmon.py`, `/tmp/idxl/gpufreq.py`, `/tmp/idxl/*.sh` | Amostradores (não versionados; descritos abaixo). |

A mudança do controlador **não é bit-idêntica** por natureza: a profundidade escolhida muda os tokens de rascunho e, pelas diferenças numéricas do verify, pode mudar os tokens emitidos. Foi validada pelo critério que vale para isso, o E1(b) do `v15_spec` (P3 e decode_1k `e1b=true`, det=true). Os testes de identidade com profundidade fixa (`idxk_spec_identity`, `idxj_verify_identity`) continuam bit-idênticos.

## Medição: o que foi instrumentado

- **Por passo (in-process):** `idxl_gpu_series` grava `unix_ms`, GPU e parede do decode M=1, ou verify GPU, draft GPU, profundidade e tokens emitidos do loop especulativo.
- **Servidor:** linhas `spec:` por request (`LLMH_SPEC_LOG=1`): profundidade efetiva (`drafted/steps`), verify GPU, tokens/passo, tok/s.
- **Sistema, a cada 1 s (`sysmon.py`, sem sudo):** energia (AC/bateria), `Device/Renderer Utilization %` da GPU (ioreg), nível de pressão de memória, swap usado, deltas de pageins/pageouts/swapins/swapouts/compressões, páginas livres/comprimidas/file-backed, aviso térmico do `pmset`.
- **GPU, a cada 250 ms (`gpufreq.py`, sem sudo):** residência por P-state (IOReport "GPU Stats" / "GPU Performance States", canal `GPUPH`) e potência da GPU ("Energy Model").

### powermetrics: não disponível

O coordenador autorizou o `pm-sudo.sh` (msg_9b8027702be7). O `sudo` falhou com "Operation not permitted" duas vezes, dentro e fora do sandbox da sessão: a política do ambiente do agente bloqueia `sudo`, e o diálogo de senha nem chegou a abrir. Não tentei contornar. Substituí o powermetrics pela leitura direta do IOReport, que não precisa de root (é o mesmo caminho do macmon). Limitação: a tabela de frequências do `pmgr` (`voltage-states9`, 13 frequências de 338 a 1380 MHz) não se alinha um a um com os 15 P-states do `GPUPH` da M3 Max. Sob carga só P5–P13 ímpares aparecem. Por isso reporto residência por estado e potência, não MHz absolutos. O número do estado é monotônico com o clock.

## Evidência 1 — profundidade explica a maior parte da variância no servidor

Regressão sobre os 44 requests do A/B da IDXk (`/tmp/idxk/srv/k1_*`, todos na tomada): **verify_gpu ≈ 11,57 + 4,72 × drafted/step (ms), r = 0,851**. O desvio-padrão do verify cai de 2,16 ms para um resíduo de 1,13 ms. Os requests são bimodais:

| Profundidade efetiva do request | n | verify GPU | tok/s típico |
|---|---|---|---|
| drafted/step < 1,2 (k≈1) | 23 | 15,2–18,2 ms (1 ponto em 21,5) | maioria 88–106 (o ponto de 21,5 ms: 71,7) |
| drafted/step 1,2–1,8 (misto) | 6 | 16,4–19,3 ms | 76–90 |
| drafted/step ≥ 1,8 (k≈2) | 15 | 19,3–22,7 ms | 76–98 (maioria 76–90) |

O modo persiste dentro de um processo do servidor. Exemplos: novo b 8K ficou em 1,94–2,00 nos 4 requests (79,7 tok/s); base a 32K em 1,91–2,00; base a 1K em 1,06–1,15 (94,6 tok/s). Daí a "fase lenta" de uma rodada inteira com o mesmo binário.

**Por que trava:** o controlador compara `E[tokens](k)/cost[k]`. `cost[k]` é uma EMA (α = 0,2) da parede do passo, e a aceitação da profundidade 2 parte de um prior de 0,6. Nos prompts do servidor o empate é estreito: k=2 compensa se cost[2]/cost[1] < ~1,25, e o valor real é ~1,24. Uma única amostra de custo afetada pelo DVFS (±10–20% num passo) decide o lado. Uma vez em `max_k` = 2, o probe antigo só re-rodava k=2, então `cost[1]` nunca era re-medido. O servidor não chama `set_depth`/`reset` por request, e o travamento dura o processo inteiro.

## Evidência 2 — in-process: profundidade × P-state

`spec_series`, `decode_1k`, 10 min cada, mesmo binário de teste:

| Série | Controlador | k=1 | k=2 | verify GPU k=1 / k=2 (p50) | tok/passo | tok/s |
|---|---|---|---|---|---|---|
| A3 | antigo | 7% | 92% | 16,73 / 21,38 ms | 2,386 | 99,9 |
| A5 | novo | 45% | 55% | 17,14 / 20,92 ms | 2,195 | 101,4 |

Neste prompt de aceitação alta as duas profundidades empatam em tok/s, e alternar entre elas não custa nada. Dentro de uma mesma profundidade o verify é estável no tempo: k=1 deu 16,7 ms em todas as janelas de 30 s do A3.

Verify GPU por P-state dominante (amostra de 250 ms mais próxima):

| P-state | A3 (antigo) n / p50 | A5 (novo) n / p50 |
|---|---|---|
| P13 (mais alto) | 643 / 18,58 | 863 / 18,45 |
| P11 | 424 / 18,97 | 470 / 18,73 |
| P9 | 1156 / 20,62 | 2509 / 17,44 |
| P7 | 4049 / 21,79 | 3476 / 20,64 |
| P5 | 439 / 23,68 | 182 / 21,17 |
| P3 | 140 / 25,10 | 53 / 21,81 |

Sob carga especulativa contínua a GPU fica sobretudo em P7/P9, não no estado máximo. Entre P13 e P7 o verify fica ~10–17% mais lento. Parte da diferença por estado também é a mistura de profundidades, porque k=2 consome mais potência.

## Evidência 3 — decode M=1 e GPU ociosa entre passos (hipótese DVFS/rampa)

`decode_series`, `decode_1k`, 5 min cada (≈5,4 mil passos):

| Série | Pausa entre passos | p10 | p50 | p90 | p99 | P-state dominante |
|---|---|---|---|---|---|---|
| d0a (antes) | 0 | 13,18 | 14,12 | 15,56 | 17,79 | — |
| A1 | 0 | 13,66 | 14,45 | 15,69 | 17,74 | P11 43%, P9 34%, P7 16% |
| A2 | 2 ms de GPU ociosa | 13,26 | 14,12 | **14,41** | **14,67** | **P13 87%** |
| A4 | 0 | 13,67 | 14,44 | 14,69 | 14,93 | P11 73%, P13 17% |

Ao contrário da hipótese "a GPU volta mais lenta depois de ociosa": com 2 ms ociosos por passo, o governador mantém a GPU no estado mais alto e a cauda some (p99 14,7 ms). Sob carga contínua ele desce para P9/P7. Isso parece um limite de potência média, não uma rampa: ~16 W com pausas contra 17–23 W sem. O decode é limitado por banda de memória, e o P-state pesa pouco na mediana (P13 14,1 ms, P7 15,8 ms). O verify, mais pesado em computação, sente mais (evidência 2). A cauda do decode contínuo variou entre rodadas do mesmo código (A1 contra A4: p99 17,7 contra 14,9), conforme o estado em que o governador estabiliza.

No servidor, a residência de P-state durante o processo inteiro (prefill + decode) foi idêntica nas 5 configs medidas: ~55% P7, ~34% P9, ~4–6% P11/P5, ~35 W. O prefill longo domina o tempo ativo e mantém a GPU em P7/P9. O DVFS não difere entre o controlador antigo e o novo, então não explica a diferença do A/B.

**Mitigação de DVFS pelo engine:** não encontrei uma alavanca segura. Inserir ociosidade de propósito deixa a GPU em P13, mas os 2 ms por passo custam mais que o ganho de clock (o p50 do decode não melhorou). Fixar a frequência exige root e mudança de sistema, fora do escopo e da autorização.

## Evidência 4 — hipóteses descartadas

| Hipótese | Medição | Conclusão |
|---|---|---|
| Pressão de memória / page cache | Nível de pressão = 1 (normal) em todas as séries e no servidor; 0 swapouts. Rajadas de pageins (até 40 mil/s, no início do processo e na carga do sidecar) não deixaram os passos mais lentos: com rajada > 200/s, p50 igual ou menor que sem rajada (A1 14,46 contra 14,45; A3 21,43 contra 21,23; A5 17,61 contra 18,92). | Descartada. |
| Térmica | `pmset -g therm` sem aviso térmico ou de desempenho em todas as amostras; sem `CPU_Speed_Limit`. | Sem throttling térmico registrado. O rebaixamento de P-state sob carga sustentada é do governador de potência (evidência 3). |
| Outros processos de GPU | Ollama residente sem modelo carregado (`ollama ps` vazio); utilização da GPU 0% fora dos meus testes. | Descartada nesta janela. |
| Ordem no processo / após prefill longo | verify k=1 por posição na sequência: 15,6 ms nos primeiros 40 passos após o prefill, depois 16,9–17,1 estável. Sem degradação com N requests. | Só um efeito pequeno de "GPU descansada" logo após o prefill. |
| Residência de buffers Metal | Não testada diretamente. Nenhum sinal: sem degradação ao longo de 10 min nem entre requests além do efeito da profundidade. | Sem evidência. |

## Mitigação: A/B no servidor

`/tmp/idxl/srv_ab.sh p1`: mesmo binário (`/tmp/idxl/serve`, árvore atual). old = `LLMH_MTP_PROBE_OTHER=0` (probe da IDXj); new = padrão. Alternados old a → new a → old b → new b, cada um com 1K → 8K → 32K, N=3 com aquecimento, de 22:37 a 00:27. Todas as rodadas em "AC Power" (pmset gravado antes de cada servidor), com `gpufreq.py` e `sysmon.py` ligados.

| Config | 1K | 8K | 32K |
|---|---|---|---|
| old a | 101,07 [103,36, 91,08, 101,07] | 90,23 [85,21, 90,23, 93,43] | 80,35 [80,35, 88,3, 78,08] |
| **new a** | 97,87 [96,03, 101,3, 97,87] | 94,03 [95,32, 94,03, 93,99] | 95,67 [93,71, 95,67, 103,06] |
| old b | 94,72 [91,87, 98,96, 94,72] | 89,55 [104,4, 85,97, 89,55] | 97,94 [102,54, 96,16, 97,94] |
| **new b** | 100,74 [103,22, 96,12, 100,74] | 98,42 [89,68, 98,42, 101,76] | 89,98 [101,12, 81,49, 89,98] |
| **mediana das 6, old** | 96,84 | 89,89 | 92,23 |
| **mediana das 6, new** | **99,30** | **94,67** | **94,69** |
| k=1 fixo (referência, `LLMH_MTP_DEPTH=1`) | 95,37 | 86,43 | — |

Profundidade efetiva por request (drafted/step) e verify GPU (p50 por config):

| Config | 1K | 8K | 32K |
|---|---|---|---|
| old a | 1,09–1,14 / 15,66 | **1,89**, 1,39, 1,08, 1,05 / 16,37 | **1,94–1,97** / 19,02 |
| new a | 1,08–1,24 / 15,96 | 1,05–1,09 / 15,64 | 1,11, 1,22, 1,87 / 16,27 |
| old b | 1,05–1,23 / 15,45 | 1,05–1,11 / 15,83 | 1,05, 1,69, 1,93 / 16,87 |
| new b | 1,06–1,37 / 15,69 | 1,05–1,11 / 15,69 | 1,08, 1,62, 1,83 / 17,54 |

- Requests com drafted/step > 1,5: old 6 de 22, new 3 de 22. O caso típico do travamento (old a 32K: os 3 requests em k≈2, 80,4 tok/s) não se repetiu com o novo.
- Dispersão do verify GPU p50 entre as rodadas a e b: new 1,7% / 0,3% / 7,8%; old 1,4% / 3,4% / 12,0%. O critério de < 5% vale para 1K e 8K com o novo. Em 32K ainda não: os prompts de 32K aceitam mais na profundidade 2 (1,6–1,9 rascunhos legítimos), e a escolha de profundidade é mais disputada ali.
- 8K: as duas rodadas do novo (94,0 e 98,4) superam as duas do old (90,2 e 89,6). Em 1K e 32K as rodadas se sobrepõem, e a melhora na mediana (+2,5% e +2,7%) fica abaixo do ruído entre requests.
- k=1 fixo não é melhor que o adaptativo. O ganho vem de deixar o controlador escolher com estimativas atualizadas, não de fixar a profundidade.

O tok/s de request a request ainda varia ±8% numa mesma config (ex.: new b 8K 89,7–101,8). Sobram três fontes: aceitação por request (o prompt do protocolo tem nonce), o P-state em que o governador está e o resíduo de host.

## Protocolo de medição recomendado

1. **Registrar a profundidade efetiva por request** (`drafted/steps` e tokens/passo, da linha `spec:`) junto com o tok/s, e comparar configs **dentro da mesma profundidade efetiva** ou normalizar por ela. Uma diferença de tok/s entre rodadas com drafted/step diferente não é diferença de código.
2. **Ler o verify GPU por passo, não só o tok/s do cliente**, e reportar a dispersão entre rodadas. Mais de 5% entre rodadas da mesma config indica um modo diferente do controlador ou do DVFS.
3. **Amostrar P-state e potência da GPU** (`/tmp/idxl/gpufreq.py <csv> 250`, IOReport, sem sudo) durante toda medição de tempo, e gravar no JSON da rodada a residência por estado (% em P13/P11/P9/P7) e a potência mediana. Comparar rodadas só com residências parecidas (±10 pontos em P7+P9).
4. **A/B alternado, ≥ 2 rodadas por lado, com a mediana das 6 medições**, como hoje. Para diferenças abaixo de ~5%, A/B no mesmo binário com interruptor por env, como `LLMH_MTP_PROBE_OTHER` aqui, para eliminar ruído de build e layout.
5. **Gravar pmset (AC), pressão de memória e swap** antes de cada rodada (`sysmon.py`). Nesta fatia nenhum deles variou, mas o incidente de bateria da IDXk mostra que é preciso.
6. **Não rodar `cargo test --workspace` fora do `lockf`**: o micro-bench `k_index::bench_indexer_and_sparse_at_8192_blocks` tem um assert de custo de 5% (`score_bf16 <= 1,05 × score_f32`) que falhou uma vez (27,3 contra 25,1 µs) com o workspace sem lock, e passou 5 de 5 isolado sob lock. Recomendo pôr o workspace sob `lockf` no `gates.sh` comum ou afrouxar esse assert de micro-bench, o que é decisão do owner. Não mexi.

## Gates

`/tmp/idxl/gates.log`, todos com o pmset "AC Power" gravado antes, sob `lockf`, `--release`, `--test-threads=1`:

| Gate | Resultado |
|---|---|
| `cargo test --workspace --release` | 1ª execução, sem lock: 1 falha de micro-bench de tempo (`k_index`, acima). Re-execução sob `lockf`: **ok (exit 0)**, 95/95 no `gpu --lib`, incluindo os 2 testes do controlador. |
| `idxb_sparse`, `idxc_plan` (DecodePlan 13,82 / 14,12 / 14,28 ms), `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp` | ok / PASS |
| `v14_verify` | **PASS**: Crit(a)/(b)/MTP/Det/(d) true; verify(3)/decode(1) = 1,2777 (limite 1,35); decode(1) GPU 14,40 ms |
| `v15_spec` | **PASS**: (a) E1(b) true (P3 26/256, decode_1k 41/256, det); (d) aceitação 0,965× / 0,968× do MTPLX; (e) **103,26 tok/s** (≥ 96) |
| `idxg_long_mtp` | ok |
| `idxk_spec_identity::spec_greedy_identity` | `56e71f8c2d52a7a1` = constante esperada, PASS |
| `idxj_verify_identity` | total `f04a2a63e7bba900`, igual ao registrado na IDXj e no juiz IDXij |

## Ratchet

`python3 docs/tasks/_runner/ratchet.py check` (`/tmp/idxl/ratchet_check.log`): `RATCHET FAIL: V9.metal.peak_rss_gb, V9.metal.startup_s, V14.rollback_ms, V15.spec.tokens_per_step_thinking`, mais `V12.batch_vs_decode_state_over_mlx_floor` como REGRESSION. **Todas já existiam e o juiz IDXij já as tinha registrado**:
- RSS 0,2822 (≤ 0,284, isenta);
- startup 0,108 (isenta);
- `rollback_ms` 0,611 (0,619 no juiz IDXij);
- `tokens_per_step_thinking` 2,16102 (idêntico ao base);
- V12 1,519 (arquivo de 13/12, não regravado).

Nenhuma regressão nova. Melhoraram: `V14.verify3_over_decode1` 1,278 (best 1,312), `V14.verify3_ms` 19,37 (best 19,78), `V15.spec.decode_tok_s_off` 103,26 (best 98,90), `V15.spec.tokens_per_step_off` 2,257. Não alterei `docs/benchmarks/ratchet.json`.

Métricas novas, todas informativas por causa do ruído, em `ratchet_pending/IDXl.json` (valores em `bench_IDXl.json`):
- `IDXl.server_{1k,8k,32k}_adaptive_tok_s_median6`: 99,30 / 94,67 / 94,69;
- `IDXl.server_verify_gpu_round_spread_pct_8k`: 0,3;
- `IDXl.server_lockin_requests_k2`: 3 de 22.

Os gates também regravaram `bench_V9/V11b/V13b/V14/V15.json`, os `compare_*.json` e os `ratchet_pending/V*.json` correspondentes com os números desta janela.

## Observado fora do escopo

- **Bug do servidor (UTF-8 cortado):** com `max_tokens` cortando no meio de um caractere multi-byte, o servidor devolve `server_error` "tokenizer stream ended with an incomplete UTF-8 sequence (2 byte(s))" em vez de descartar ou segurar os bytes incompletos. Visto 1 vez, na referência k=1 fixo, 1K, request 3: 62 tokens. Não corrigi (muda comportamento do servidor). Sugiro uma fatia própria.
- **TTFT:** 1K ≈ 10 s, 8K ≈ 75 s, 32K ≈ 330 s, coerente com a regressão de TTFT que a IDXm está tratando.
- **SIGKILL em 32K:** não ocorreu (4 servidores × 4 requests).
- **Interferência de CPU:** compilei os testes de unidade do controlador durante a série A4 (decode, 5 min). O A4 ainda deu a menor dispersão das séries contínuas, mas fica registrado.

## Desvios

- powermetrics indisponível (sudo bloqueado pela política do ambiente). Usei IOReport sem root, que dá residência por P-state e potência, mas não MHz absolutos.
- As metas de 100/95 tok/s não foram atingidas com margem: as medianas ficaram em 99,3 e 94,7, dentro do ruído.
- Dispersão de verify < 5% entre rodadas: atingida em 1K e 8K, não em 32K.
- Não há gráficos PNG: o ambiente não tem matplotlib, e uso tabelas (a spec aceita).
