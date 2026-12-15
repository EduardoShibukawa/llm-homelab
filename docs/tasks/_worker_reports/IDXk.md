# IDXk — custo fora do verify por passo (draft, host, sync)

Worker: Claude Opus 5.5 (Orca, `claude-opus-5-5`). Base: `641e117` (tag `judge-IDXij`; o checkpoint `8a32120`/`pre-IDXk` tem o mesmo código).
Benchmark: `docs/benchmarks/2026-12-15-idxk-host-step.md`.

## Resultado em uma linha

**Metas não atingidas.** No servidor (porta 8115, produção adaptativa, mediana N=3) o novo fez 1K 81,2 e 89,9, 8K 91,4 e 79,7, 32K 89,6 e 87,5 tok/s; o base `judge-IDXij`, alternado na mesma janela, fez 1K 94,6 e 79,9, 8K 92,3 e 88,6, 32K 90,6 e 92,5. A diferença entre os dois fica dentro do ruído da GPU: o verify GPU por passo variou de 15,5 a 21 ms entre rodadas do mesmo binário. O ganho entregue (C1, rollback GDN diferido) é bit-idêntico e mensurável na decomposição: o commit por passo caiu de 0,21–0,40 para 0,014–0,026 ms no servidor, e o tempo fora da GPU por passo no processo caiu ~0,2 ms (base 0,93–1,66, novo 0,75–1,19). Isso dá ~1–2 % de ms/token, pequeno demais para aparecer acima do ruído do servidor. As outras alavancas investigadas (gate CPU→GPU, busy-poll, FRSpec, PLE antecipado, pré-encode do draft) foram medidas e descartadas, com os números abaixo.

## Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/verify.rs` | `restore_gdn_and_ple(..., defer: bool) -> Result<Option<InFlightCommandBuffer>>`. Com `defer`, o CB de restauração GDN é comitado (`commit_in_flight`) e devolvido sem espera; sem `defer`, o comportamento antigo (`commit_and_wait`). A cópia de host do estado conv do PLE continua imediata. |
| `engine/crates/gpu/src/metal_engine.rs` | Campo `pending_restore: Mutex<Option<InFlightCommandBuffer>>` e `settle_restore()`. Todo ponto de entrada que lê ou escreve estado do tronco pelo host chama `settle_restore()` antes (prefill ×3, `forward_token`, teacher-forced ×2, `verify_rows_impl`, `swap_verify_state`, perfis/ablações, `v12_state_snapshot`, `reset`, `Drop`). `commit()` mantém o rollback síncrono; o novo `commit_deferred()` difere (`LLMH_IDXK_SYNC_ROLLBACK=1` volta à espera, para A/B). |
| `engine/crates/gpu/src/spec.rs` | `spec_step` usa `commit_deferred` (uma linha). |
| `engine/crates/gpu/tests/idxk_spec_identity.rs` (novo) | `spec_greedy_identity` (hash FNV dos tokens greedy e do snapshot de estado do tronco por prompt × depth, com o adaptativo desligado) e `spec_step_decomposition` (ms/passo por estágio em produção: draft, verify, GPU de cada um, accept, commit, hist, `non_gpu/step`). |
| `engine/crates/gpu/tests/idxk_gate_probe.rs` (novo) | Sondas de GPU sem pack: `gate_probe` (CB comitado esperando uma flag do host), `idle_gap_probe` (overhead por CB × pausa ociosa) e `wait_mode_probe` (bloqueio × spin em `status()`). |

Por que é correto: há uma única fila Metal, e os CBs executam na ordem de commit. O CB de restauração diferido, portanto, termina antes de qualquer CB posterior do tronco (o draft e o verify do passo seguinte). O único risco é leitura ou escrita **pelo host** de buffers do tronco, e todos esses caminhos passam por `settle_restore()`. A cópia de host do conv do PLE não usa os buffers da restauração GDN.

## Identidade (mudança só de custo)

`idxk_spec_identity::spec_greedy_identity`, 160 tokens, depth 1 e 2 fixos, prompts `decode_1k`, `idxj-p1k-nonce`, `idxj-code1k`:

| Binário | hash total |
|---|---|
| base `judge-IDXij` | `56e71f8c2d52a7a1` |
| novo (C1, diferido) | `56e71f8c2d52a7a1` |
| novo com `LLMH_IDXK_SYNC_ROLLBACK=1` | `56e71f8c2d52a7a1` |

Os hashes por prompt e depth batem um a um (ex.: `decode_1k` d1 tokens `c42f85df53496abf` e estado `3cddcd314d52bbf4`; `idxj-p1k-nonce` d2 tokens `0e7abf9420a507de` e estado `b825281155d7c041`; 13–50 rollbacks por caso). O `v14_verify` Crit(a)/(b) (bits de logits, estado e PLE após rollback) e o `v15_spec` (a) (E1(b), det) passam no novo.

## Decomposição em ms por token

### No processo (`spec_step_decomposition`, produção, 3 reps × 128 tokens, mediana; AC, 15:16–15:36)

Rodadas alternadas b1 → n1 → b2 → n2. Em b2/n2 a GPU ficou lenta (verify 22–27 ms) para os dois binários.

| Rodada | prompt | tok/passo | ms/passo | draft | verify | commit | **fora da GPU/passo** | ms/token |
|---|---|---|---|---|---|---|---|---|
| base b1 | decode_1k | 1,924 | 18,42 | 1,53 | 16,44 | 0,163 | 1,21 | 9,51 |
| novo n1 | decode_1k | 2,117 | 20,07 | 2,04 | 17,74 | 0,016 | 1,03 | 9,47 |
| base b1 | p1k-nonce | 1,740 | 17,67 | 1,32 | 16,11 | 0,226 | 0,98 | 10,15 |
| novo n1 | p1k-nonce | 1,740 | 17,76 | 1,42 | 16,33 | 0,012 | **0,75** | 10,21 |
| base b1 | code1k | 1,814 | 17,62 | 1,34 | 16,13 | 0,155 | 0,93 | 9,71 |
| novo n1 | code1k | 1,789 | 19,43 | 1,49 | 17,92 | 0,010 | 0,80 | 10,86 |
| base b2 | decode_1k | 2,048 | 24,68 | 1,92 | 22,12 | 0,219 | 1,39 | 11,86 |
| novo n2 | decode_1k | 2,309 | 25,81 | 2,52 | 22,93 | 0,018 | 1,19 | 11,43 |
| base b2 | p1k-nonce | 1,984 | 30,11 | 2,46 | 26,88 | 0,398 | 1,66 | 15,17 |
| novo n2 | p1k-nonce | 2,082 | 25,12 | 2,47 | 22,30 | 0,024 | 1,16 | 12,06 |
| base b2 | code1k | 1,984 | 28,03 | 2,35 | 25,28 | 0,388 | 1,27 | 14,12 |
| novo n2 | code1k | 2,117 | 24,26 | 2,48 | 21,75 | 0,023 | 0,84 | 11,46 |

"Fora da GPU" = ms/passo − draft GPU − verify GPU. Não depende da velocidade da GPU e é a métrica robusta para mudanças de host. Em todas as 6 comparações pareadas o novo fica 0,18–0,50 ms menor. O ms/token total oscila com o verify GPU e não serve para comparar.

### Servidor (logs `spec:`, mediana dos 4 requests de cada config, aquecimento incluído)

| Rodada | ctx | tok/passo | aceite | ms/passo | draft | verify GPU | commit | fora da GPU | ms/token |
|---|---|---|---|---|---|---|---|---|---|
| base a | 1K | 1,801 | 0,697 | 18,00 | 1,34 | 15,52 | 0,214 | 1,14 | 9,99 |
| novo a | 1K | 1,829 | 0,552 | 22,50 | 2,00 | 19,52 | 0,024 | 0,97 | 12,30 |
| base b | 1K | 1,756 | 0,605 | 21,57 | 1,52 | 18,76 | 0,294 | 1,29 | 12,29 |
| novo b | 1K | 2,136 | 0,593 | 24,10 | 2,36 | 20,55 | 0,023 | 1,19 | 11,29 |
| base a | 8K | 1,775 | 0,683 | 18,62 | 1,33 | 16,04 | 0,215 | 1,24 | 10,49 |
| novo a | 8K | 1,727 | 0,650 | 19,00 | 1,44 | 16,86 | 0,014 | 0,70 | 11,01 |
| base b | 8K | 1,703 | 0,650 | 19,30 | 1,32 | 16,78 | 0,241 | 1,20 | 11,33 |
| novo b | 8K | 2,001 | 0,508 | 24,73 | 2,41 | 20,99 | 0,026 | 1,33 | 12,36 |
| base a | 32K | 2,172 | 0,586 | 23,18 | 2,17 | 19,37 | 0,402 | 1,64 | 10,67 |
| novo a | 32K | 1,703 | 0,625 | 19,00 | 1,41 | 16,74 | 0,016 | 0,85 | 11,16 |
| base b | 32K | 1,750 | 0,692 | 18,92 | 1,31 | 16,52 | 0,216 | 1,09 | 10,81 |
| novo b | 32K | 1,615 | 0,585 | 18,99 | 1,37 | 16,33 | 0,019 | 1,29 | 11,76 |

O commit cai ~10× em todas as rodadas, e o "fora da GPU" cai em 4 de 6 pares. O ms/token é dominado pelo verify GPU (15,5–21 ms) e pela profundidade que o controlador escolhe; nenhum dos dois é afetado pela C1.

## Servidor, A/B alternado (protocolo comum, porta 8115, N=3, mediana do cliente)

`/tmp/idxk/srv_ab.sh k1`: base `judge-IDXij` → novo → base → novo, cada um com 1K/8K/32K e aquecimento, das 17:12:59 às 19:06:37. O pmset foi gravado antes de cada servidor: as 4 rodadas estavam em "AC Power".

| Config | 1K | 8K | 32K |
|---|---|---|---|
| base a | 94,61 [94,61, 105,9, 89,79] | 92,26 [96,09, 92,26, 71,71] | 90,60 [78,17, 93,7, 90,6] |
| **novo a** | 81,19 [81,19, 83,94, 79,8] | 91,35 [92,13, 91,35, 90,71] | 89,58 [89,58, 92,1, 79,73] |
| base b | 79,85 [79,85, 82,4, 76,95] | 88,56 [87,86, 89,28, 88,56] | 92,47 [98,47, 92,47, 68,41] ¹ |
| **novo b** | 89,92 [90,27, 89,92, 81,29] | 79,70 [79,7, 82,05, 76,07] | 87,45 [85,04, 92,23, 87,45] |

¹ `all_ok=False`: o 3º request terminou com `finish_reason=stop` após 9 tokens (o modelo emitiu EOS). Não foi erro nem queda do servidor.

Leitura: a dispersão do mesmo binário entre rodadas (base 1K: 94,6 → 79,9; novo 8K: 91,4 → 79,7) é muito maior que o efeito esperado da C1 (~0,2 ms em ~18–20 ms por passo, ~1 %). O A/B não detecta diferença, nem para melhor nem para pior, e não mostra regressão em 32K. As metas de 100/95 não foram atingidas por nenhum dos dois binários nesta janela.

### Observações fora de escopo (pedidas pelo briefing)

- **SIGKILL em 32K:** não ocorreu em 4 servidores × 4 requests de 32K (base e novo).
- **TTFT 32K:** confirmado, 321–344 s por request (prefill de ~32,3K tokens), igual no base e no novo. TTFT 8K ≈ 83 s; 1K ≈ 11 s.

## Alavancas investigadas e descartadas

| Alavanca | Medição | Decisão |
|---|---|---|
| Pré-submeter o verify com gate GPU (o CB espera uma flag que o host escreve quando os tokens do draft ficam prontos) | `idxk_gate_probe::gate_probe`: em 299 de 300 iterações o kernel em spin **nunca** vê a escrita do host num buffer shared enquanto o CB roda (timeout); a liberação levou 6,5 s de mediana. | Inviável no Metal/M3: sem coerência CPU→GPU durante o CB. |
| Busy-poll de `status()` em vez de `waitUntilCompleted` | `wait_mode_probe`, CB vazio: bloqueio 16,2/17,2 µs, spin 19,0/18,9 µs. | Sem ganho; o custo não está em acordar a thread. |
| Custo fixo por CB | `idle_gap_probe` (8 dispatches de 1M): overhead commit→fim menos GPU de 276/324/213/226/**721** µs para pausas de 0/100/300/800/2000 µs. | É do lado da GPU (rampa e encerramento); depois de ~2 ms ociosa a GPU volta mais lenta. Explica os ~0,2–0,3 ms por CB do passo. |
| FRSpec vocabulário inteiro (`LLMH_FRSPEC_N=0`) | Draft GPU 2,33–2,76 ms contra 1,21–1,32 ms com 64K, com o mesmo aceite (50–54 aceitos por rep nos dois casos). | Pior. 32K (`LLMH_FRSPEC_N=32768`) não é suportado: o bitmap embutido é só de 64K (erro "build shared-context FastMtp"). |
| Gather do PLE da linha 0 antes de esperar o draft | `rows(ids, previous)` é sequencial com histórico de 2 tokens, então seria bit-idêntico; mas a linha 0 já tem prefetch, e o custo (0,2–0,35 ms) vem das linhas do draft, frias no sidecar de 12,8 GB. | Ganho desprezível. |
| Pré-encode do CB do draft | ~0,05–0,1 ms. | Pequeno demais. |

## O que resta (próxima alavanca)

O orçamento de GPU ociosa por passo ainda é ~1 ms: duas latências de CB (draft e verify, ~0,2–0,25 ms cada, mais quando a GPU fica ociosa), o gather frio do PLE das linhas do draft e custos de host pequenos. A alavanca concreta é **fundir o draft no CB do verify**, o que economiza um CB (~0,2–0,25 ms) e a pausa ociosa da GPU entre eles. Isso exige que as linhas de histórico e o gather do PLE das linhas do draft sejam feitos na GPU, condicionados ao token desenhado (hoje o host lê os tokens do draft para montar a entrada do verify). É uma mudança maior, que não cabia nesta fatia com garantia de identidade.

## Gates

Todos os comandos rodaram com `lockf -k /tmp/llmh-pack.lock`, `--release` e `--test-threads=1`, com o pmset gravado antes de cada um (`/tmp/idxk/gates.log`, `/tmp/idxk/gates_ab.log`). Todos em "AC Power", e o Ollama ocioso, sem modelo carregado.

| Gate | Resultado |
|---|---|
| `cargo test --workspace --release` | ok (exit 0) |
| `idxb_sparse` | ok |
| `idxc_plan` | ok (DecodePlan 13,42 / 13,98 / 13,95 ms em pos 1023 / 4095 / 8191) |
| `v9_e2e` | PASS |
| `v9_bench` | PASS |
| `v11b_fused` | ok |
| `v13b_mtp` | PASS |
| `v14_verify` | Crit(a), (b), MTP, Det: **true**. Crit(d) **FAIL** no base e no novo (abaixo) |
| `v15_spec` | 1ª execução (19:16): FAIL em (e), 89,74 tok/s. A/B (19:38 e 19:53): **PASS**, 98,05 e 99,17 tok/s; (a)–(d) true |
| `idxg_long_mtp` | ok (4/4; depth 2 a 32K: 106,5 tok/s wall, aceite 0,88) |

### v14 Crit(d), A/B alternado base × novo (mediana N=3, limite ≤ 1,35)

| Ordem | Binário | decode(1) | verify(3) | razão |
|---|---|---|---|---|
| 19:10 | novo (gates.sh) | 17,02 | 27,19 | 1,4815 |
| 19:28 | **base** | 15,57 | 21,91 | 1,4242 |
| 19:33 | novo | 15,64 | 22,39 | 1,3900 |
| 19:43 | **base** | 15,73 | 22,07 | 1,4036 |
| 19:48 | novo | 15,83 | 21,72 | 1,3720 |

O base `judge-IDXij` falha o Crit(d) nesta janela tanto quanto o novo (o juiz mediu 1,31–1,48 no base em outra janela). O decode(1) está em 15,6–17 ms, contra ~14 ms nas janelas quietas anteriores. A C1 não toca nenhum kernel nem o caminho `commit()` síncrono que o v14 usa. Leio a falha como estado da máquina, não como regressão da fatia.

O v15 do base não roda no archive `/tmp/idxk-base` ("No such file or directory": falta um arquivo de referência que não está no git). Por isso o A/B do v15 tem só o lado novo. Mesmo assim, o novo passa (e) duas vezes, com 98,05 e 99,17 tok/s.

## Ratchet

`python3 docs/tasks/_runner/ratchet.py check`, após a última rodada do novo (`/tmp/idxk/ratchet_check.log`):

| Métrica | best | agora | Leitura |
|---|---|---|---|
| `V9.metal.peak_rss_gb` | 0,2650 | 0,2823 | pré-existente (≤ 0,284, isenta) |
| `V9.metal.startup_s` | 0,0514 | 0,1012 | pré-existente (isenta) |
| `V12.batch_vs_decode_state_over_mlx_floor` | 1,1996 | 1,5191 | pré-existente (o arquivo não foi regravado: `bench_V12.json` é de 13/12) |
| `V15.spec.tokens_per_step_thinking` | 2,1983 | 2,1610 | pré-existente, igual ao base no juiz IDXij |
| `V14.rollback_ms` | 0,597 | 0,697 | pré-existente no juiz IDXij (0,619). Mede o rollback **síncrono** do teste, que é igual no base (0,61–0,85 ms nas rodadas do base acima) |
| `V9.metal.decode_tok_s` | 65,72 | 63,84 | máquina: decode AR puro, código não tocado |
| `V11b.metal.beff_gbps` | 201,75 | 195,98 | máquina: largura de banda de um kernel isolado, código não tocado |
| `V14.verify3_over_decode1` | 1,312 | 1,372 | máquina: o base dá 1,40–1,42 na mesma janela |
| `V14.verify3_ms` | 19,78 | 21,72 | máquina: o base dá 21,9–22,1 na mesma janela |
| `V15.spec.decode_tok_s_off` | 98,90 | 99,17 | **improved** |
| `V15.spec.tokens_per_step_off` | 2,233 | 2,257 | improved |

Pela regra do briefing ("qualquer outra REGRESSION = gate falha"), o ratchet bruto **falha**. As 4 regressões de tempo não pré-existentes aparecem igualmente no base `judge-IDXij` medido na mesma janela (v14) ou vêm de código que a fatia não toca (v9 decode AR, v11b). Fica para o juiz e o owner decidir se re-medem numa janela quieta. Não alterei `docs/benchmarks/ratchet.json`.

Métricas novas em `docs/tasks/TASK-003-artifacts/ratchet_pending/IDXk.json` (valores em `bench_IDXk.json`):
- `IDXk.server_commit_ms_per_step_{1k,8k}` (min, 0,024 / 0,026, eps 0,05): a única métrica de ratchet efetiva;
- `IDXk.inproc_non_gpu_ms_per_step_nonce1k` (min, 0,75, informativa);
- `IDXk.server_{1k,8k,32k}_adaptive_tok_s` (max, 89,92 / 91,35 / 89,58, eps 10, informativas).

Os gates rodados também regravaram `bench_V9/V11b/V13b/V14/V15.json`, os `compare_*.json` e os `ratchet_pending/V*.json` correspondentes com os números desta janela (os testes fazem isso sozinhos).

## Incidente de energia

Às 15:56:22 o Mac passou para a bateria (`pmset -g log`), e voltou para a tomada às 16:48:27. Os runs entre 15:56 e 17:12 (A/B de servidor `c1` e os gates de tempo da primeira tentativa) são **inválidos** e foram descartados. Escalei ao coordenador (msg_46cb3855aa1a). Tudo o que está neste relatório foi medido antes das 15:56 (identidade, decomposição no processo, FRSpec) ou depois das 17:12 (sondas, A/B de servidor, gates).

## Desvios

- As metas de 100/95 tok/s no servidor não foram atingidas. Entrego a C1 (bit-idêntica, ~0,2 ms por passo de host) e o mapeamento medido do que resta.
- O v14 Crit(d) e quatro métricas de tempo do ratchet falham nesta janela, igualmente no base.
- O v15 do base não pôde rodar a partir do archive.
- Não mexi em FRSpec, checkpoints GDN nem q4 wide: o FRSpec foi medido e descartado; as outras duas alavancas atacam GPU do verify, enquanto a fatia mirou o custo fora do verify.
