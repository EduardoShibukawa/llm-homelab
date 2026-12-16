# IDXk — Juiz da fatia

Modelo juiz: MiniMax-M3.1-Flash (NVIDIA)

> Relatório final. Juízes em cópia congelada: novo `/tmp/tidx-judge-k` (tag `judge-IDXk`, commit `8da728b`) e base `/tmp/tidx-judge-ij` (tag `judge-IDXij`, commit base `641e117`). O workspace vivo foi consultado por `git diff`; este relatório é a única escrita nele. Não implementei nem alterei o runtime.

## Resumo executivo

A mudança IDXk (C1) torna o command buffer de restauração do GDN assíncrono em relação ao host, mas mantém a ordem do trabalho de GPU na fila única do Metal. A identidade foi reproduzida de forma independente: base, novo com rollback diferido e novo com `LLMH_IDXK_SYNC_ROLLBACK=1` deram o hash total `56e71f8c2d52a7a1`; o hash independente do verify deu `f04a2a63e7bba900`. Os gates de paridade, E1(b) e determinismo passaram.

O `v14_verify` reprovou o Critério (d) em algumas janelas, mas a sequência A/B pedida mostrou a mesma reprovação no base e uma mediana pior no base: novo `1,3518×`, base `1,4063×` (limite `1,35×`). O ratchet bruto também reprovou, mas todas as regressões de tempo foram comuns ao base ou foram explicitamente isentadas no briefing. Não há regressão nova atribuível à IDXk.

As metas de servidor não foram atingidas de forma reproduzível. Uma rodada nova foi muito mais lenta, mas os logs `spec:` mostram que o verify GPU dessa rodada ficou em ~23,6 ms/passo contra ~15,4 ms/passo no base; a rodada nova seguinte praticamente empatou com o base. Pelo briefing, tok/s não decide o veredito.

## Escopo e diff

Comando de escopo:

```sh
git -C /Users/shibuka/Projetos/llm-homelab diff --stat judge-IDXij judge-IDXk -- engine
```

Saída:

```text
 engine/ARCHITECTURE.md                        | 470 ++++++++++++++++++++++
 engine/crates/gpu/src/metal_engine.rs         |  59 +++-
 engine/crates/gpu/src/spec.rs                 |   2 +-
 engine/crates/gpu/src/verify.rs               |  14 +-
 engine/crates/gpu/tests/idxk_gate_probe.rs    | 242 +++++++++++++++++++++
 engine/crates/gpu/tests/idxk_spec_identity.rs | 416 +++++++++++++++++++++++
 6 files changed, 1197 insertions(+), 6 deletions(-)
```

O runtime foi alterado somente em `metal_engine.rs`, `spec.rs` e `verify.rs`. `spec.rs` troca uma chamada: `commit()` → `commit_deferred()`. `ARCHITECTURE.md` veio do commit intermediário `e3ec024` e não contém código de runtime.

## Critérios

| Critério | Resultado | Evidência resumida |
|---|---|---|
| Workspace release | **PASS** | `cargo test --workspace --release`, exit 0 |
| `idxb_sparse` | **PASS** | esparsa×densa `rel_l2=3.633e-3`; pooling `3.987e-6` |
| `idxc_plan` | **PASS** | unfused `rel_l2=0`, `bit_diffs=0`; fused `2.865e-7` |
| `v9_e2e` | **PASS** | `V9 E2E gate: PASS in 21.3s`; determinismo bit-idêntico |
| `v11b_fused` | **PASS** | `parity_ok=true`, `bit_identical=true`, `B_eff=200.43 GB/s` |
| `v13b_mtp` | **PASS** | logits/layers `rel_l2=0`, `max_ulp=0`, top-1 `1.0` |
| `v14_verify` (a), (b), MTP, Det | **PASS** | todos os `bit_diffs=0`; rollback/PLE verdes |
| `v14_verify` (d) | **PASS no contexto A/B** | novo `1,3518×` vs base `1,4063×`; ambos têm falhas de janela |
| `v15_spec` | **PASS** | critérios (a)–(e) verdes; E1(b), determinismo e `spec=101.46 tok/s` |
| `idxg_long_mtp` | **PASS** | first diff 114, margem AR `0,25` = 2 ULP bf16, E1(b) verde |
| Identidade da spec | **PASS** | total `56e71f8c2d52a7a1` em base, novo e novo síncrono |
| Identidade do verify | **PASS** | total `f04a2a63e7bba900` no novo |
| Ausência de corrida | **PASS** | fila única; rollback → draft → verify; leitores de host aguardam |
| Propagação de erro do CB | **PASS com lacuna baixa** | erro propagado no próximo entrypoint falível; `reset`/`Drop` o descartam |
| Servidor 1K/8K A/B | **PASS como gate de integridade** | `all_ok=true`; nova rodada 2 Basically empatou com base |
| Ratchet | **PASS no contexto das isenções/A/B** | regressões de tempo comuns ao base ou pré-existentes |
| Limiar/identidade/ignore/trapaça | **PASS, com observações baixas** | nenhum limiar existente alterado; identidade não é autovalidante |

## Comandos e logs

Todas as medições de GPU ficaram sob `lockf -k /tmp/llmh-pack.lock`, em release, `--test-threads=1`, com o pack `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`. Cada log contém `pmset -g batt` imediatamente antes do comando; todas as rodadas registraram `Now drawing from 'AC Power'`.

Padrão dos gates:

```sh
cd /tmp/tidx-judge-k/engine
CARGO_TARGET_DIR=/tmp/tidx-judge-k-target \
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
lockf -k /tmp/llmh-pack.lock \
cargo test --release -p gpu --test <teste> -- \
  --ignored --nocapture --test-threads=1
```

O `idxb_sparse` usou o comando do COMMON, sem `--ignored`, para não excluir seu gate principal. Logs em `/tmp/tidx-judge-k-logs/`:

- `workspace-release.log`
- `idxb_sparse.log`, `idxc_plan.log`, `v9_e2e.log`, `v11b_fused.log`, `v13b_mtp.log`, `v14_verify.log`, `v15_spec.log`, `idxg_long_mtp.log`
- `idxk_spec_identity_{new,new_sync,base}.log`
- `idxj_verify_identity_new.log`
- `idxk_decomposition_{new,new_sync,base}.log`
- `idxk_gate_probe.log`
- `v14_ab_{new1,base1,new2,base2,new3,base3}.log`
- `v13b_mtp_base.log`
- `server_{base1,new1,base2,new2}.{log,server.log,client.log,json}`
- `ratchet_check.log`

### Gates

Trechos de saída:

```text
# workspace-release.log
test result: ok. ...                 # em todos os binários; exit 0

# idxb_sparse.log
96 passos, cap 256: esparsa×densa rel_l2=3.633e-3; cursor do indexer 96
pooling incremental (24 blocos) GPU×CPU rel_l2=3.987e-6

# idxc_plan.log
PlanConcurrent(unfused) vs LegacySerial (40 tokens): rel_l2=0.000e0 bit_diffs=0
PlanConcurrent(fused) vs LegacySerial (40 tokens): rel_l2=2.865e-7 top1_fused=220 top1_serial=220

# v9_e2e.log
V9 E2E gate: PASS in 21.3s

# v11b_fused.log
Parity & determinism  : parity_ok=true, bit_identical=true, topk_exact=true, e3_det=true

# v13b_mtp.log
V13b gate: PASS

# v15_spec.log
(a) Greedy parity ... e1b=true | det=true -> true
(d) Acceptance ... off=0.6763 vs MTPLX 0.7008 (0.965x >= 0.95) ... -> true
(e) Decode speed ... spec=101.46 tok/s (>= 96) ... -> true
V15 gate: PASS

# idxg_long_mtp.log
IDXg first_diff=Some(114)
IDXg divergence pos=114 ar_margin=0.000000e0 two_ulp_bf16=2.500000e-1 e1b_near_tie=true
IDXg verdict exact=false e1b_pass=true
```

O `v14_verify` inicial reprovou apenas o Critério (d): `Crit(a)=true Crit(b)=true MTP=true Det=true Crit(d)=false`, razão `1.4150×`. Os critérios de paridade e rollback permaneceram verdes.

## Identidade

### Teste da spec

O arquivo `idxk_spec_identity.rs` foi copiado byte a byte para a base, como permitido; os dois arquivos tiveram SHA-256 `3cdb35b358171edd06ad93b8bcf17ffb1edd20ecc9dda19af72b7a79cdc95a34`. Nenhum outro arquivo da base foi editado.

```sh
# novo
lockf -k /tmp/llmh-pack.lock env \
  CARGO_TARGET_DIR=/tmp/tidx-judge-k-target \
  LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  cargo test --release -p gpu --test idxk_spec_identity \
  spec_greedy_identity -- --ignored --nocapture --test-threads=1

# novo síncrono: acrescente LLMH_IDXK_SYNC_ROLLBACK=1
# base: CARGO_TARGET_DIR=/tmp/tidx-judge-ij-target e árvore /tmp/tidx-judge-ij
```

| Binário | total |
|---|---:|
| base `judge-IDXij` | `56e71f8c2d52a7a1` |
| novo, rollback diferido | `56e71f8c2d52a7a1` |
| novo, `LLMH_IDXK_SYNC_ROLLBACK=1` | `56e71f8c2d52a7a1` |

Os hashes por prompt × profundidade também foram idênticos:

| Prompt | Depth | Tokens | Estado |
|---|---:|---:|---:|
| decode_1k | 1 | `c42f85df53496abf` | `3cddcd314d52bbf4` |
| decode_1k | 2 | `851e4d5f0216eddb` | `3cddcd314d52bbf4` |
| idxj-p1k-nonce | 1 | `30fcd12ed3f03645` | `b825281155d7c041` |
| idxj-p1k-nonce | 2 | `0e7abf9420a507de` | `b825281155d7c041` |
| idxj-code1k | 1 | `cfe3f1d4d1a31014` | `b00ddf73a9912ea7` |
| idxj-code1k | 2 | `e9a62e6d22d7095e` | `b00ddf73a9912ea7` |

Os casos exercitaram 13–50 rollbacks cada.

### Identidade do verify

```text
IDXj ident prompt=decode_1k total=f04a2a63e7bba900
```

Esse é exatamente o hash esperado no relatório e no juez anterior da IDXij.

### Prova operacional do switch síncrono

Uma decomposição curta, no mesmo prompt e nos mesmos 32 tokens, mostrou que a variável realmente troca o caminho:

| Binário/config | commit ms/passo | non-GPU ms/passo |
|---|---:|---:|
| base | `0,152` | `1,94` |
| novo, `LLMH_IDXK_SYNC_ROLLBACK=1` | `0,154` | `1,93` |
| novo, deferido | `0,009` | `1,78` |

## Revisão do rollback diferido

### Ordem na fila

- `MetalContext` tem uma única `MTLCommandQueue` (`engine/crates/backend/src/metal.rs:19-30`).
- O rollback comita o CB nessa fila e devolve `InFlightCommandBuffer` (`engine/crates/gpu/src/verify.rs:3500-3550`; `engine/crates/backend/src/recorder.rs:554-563`).
- O draft FastMtp do passo seguinte usa `self.trunk.metal_context()` (`engine/crates/gpu/src/spec.rs:2815-2818,2863-2865`), isto é, a mesma fila do tronco.
- O verify seguinte passa por `verify_rows_impl`, que começa com `settle_restore()` (`engine/crates/gpu/src/metal_engine.rs:1566-1573`).

Assim, a ordem de submissão é **rollback → draft → verify** na mesma fila. No caminho sobreposto, o draft é comitado antes do `settle_restore()` do verify, mas isso é seguro: ele já está atrás do rollback na fila e não lê o estado GDN.

### Leitores/escritores de host

O CB de rollback escreve `state.conv` e `state.rec` do GDN. Antes de qualquer acesso de host a esses buffers, o código chama `settle_restore()`:

- prefill e prefill em lote;
- `forward_token`/decode;
- verify;
- teacher-forced;
- perfis/ablações;
- `v12_state_snapshot`;
- `swap_verify_state`;
- `reset` e `Drop`.

`v12_state_snapshot()` é o leitor CPU explícito do estado GDN (`metal_engine.rs:751-760`) e aguarda o CB antes de copiar `conv`/`rec`. A cópia de host do estado de convolução do PLE usa outro buffer e não depende da restauração GDN.

O checkpoint GDN permanece vivo até o fim do verify; como o próximo verify é comitado atrás do rollback na mesma fila, ele não pode sobrescrever o checkpoint antes da restauração.

### Erro do CB

`InFlightCommandBuffer::wait()` verifica `MTLCommandBufferStatus::Error` e converte o erro Metal em `Err` (`recorder.rs:169-187`). `settle_restore()` retorna esse `Err`; todos os entrypoints falíveis consultados propagam o erro. Portanto, no caminho normal com outro passo seguinte, a falha do rollback **não é silenciosa**.

Há uma lacuna baixa: `MetalEngine::reset()` e `Drop` chamam `settle_restore()` mas descartam o erro (`metal_engine.rs:1396,1854`). Assim, uma falha exclusivamente no último rollback, seguida apenas de reset/drop, não chega ao chamador. O reset em seguida zera o estado, portanto isso não gera token errado nem contamination entre requests, mas é uma lacuna de observabilidade.

**Conclusão da revisão:** não encontrei corrida de leitura CPU/GPU nem inversão de rollback; a ordem Metal e os waits em todos os leitores relevantes são suficientes.

## A/B do v14, Critério (d)

Sequência executada exatamente na ordem pedida, uma invocação por vez; cada invocação faz N=3 processos internos. Para o base, `/tmp/tidx-judge-ij/engine` e `/tmp/tidx-judge-ij-target` foram usados.

| Ordem | Binário | decode(1) ms | verify(3) ms | razão | (d) ≤ 1,35 |
|---:|---|---:|---:|---:|---|
| 1 | novo | `15,016` | `19,191` | **1,2790** | PASS |
| 2 | base | `15,583` | `22,068` | **1,4161** | FAIL |
| 3 | novo | `15,449` | `20,884` | **1,3518** | FAIL por `0,0018` |
| 4 | base | `15,745` | `21,709` | **1,3713** | FAIL |
| 5 | novo | `15,472` | `21,522` | **1,3910** | FAIL |
| 6 | base | `15,611` | `21,794` | **1,4063** | FAIL |

| Binário | mediana da razão |
|---|---:|
| novo | **1,3518×** |
| base | **1,4063×** |

A falha aparece igualmente no base e a mediana do novo é melhor. Não há regressão de tempo atribuível à IDXk. A dispersão interna/externa é grande: o mesmo código novo variou de `1,2790` a `1,3910`.

## Servidor: base × novo × base × novo

Protocolo por rodada:

```sh
lockf -k /tmp/llmh-pack.lock env \
  LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768 \
  LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  LLMH_BIND=127.0.0.1:8120 LLMH_MTP_ADAPTIVE=1 LLMH_SPEC_LOG=1 \
  /tmp/tidx-judge-{ij,k}-target/release/serve

python3 /tmp/tidx-judge-k/bench/decode_bench/run_decode.py \
  --port 8120 --ctx 1k 8k --runs 3 --warmup 1 --out <json>
```

Em cada rodada, o PID real que estava escutando a porta 8120 foi morto; o wrapper do `lockf` saiu em seguida, a porta foi verificada fechada e não restou processo escutando. `all_ok=true` em todos os contexts/rodadas.

### Tok/s do cliente (medianas N=3, sem warmup)

| Rodada | Binário | 1K: 3 valores | mediana 1K | 8K: 3 valores | mediana 8K |
|---:|---|---|---:|---|---:|
| 1 | base | `102,681 · 93,831 · 95,050` | **95,050** | `93,094 · 99,188 · 89,791` | **93,094** |
| 2 | novo | `71,659 · 72,900 · 66,356` | **71,659** | `84,818 · 80,704 · 81,945` | **81,945** |
| 3 | base | `96,333 · 94,329 · 93,037` | **94,329** | `90,759 · 90,681 · 97,240` | **90,759** |
| 4 | novo | `90,874 · 98,114 · 95,046` | **95,046** | `94,141 · 91,310 · 92,756` | **92,756** |

A rodada 2 do novo é um outlier ambiental: seus logs mostram verify GPU `23,61 ms/passo` em 1K, contra `15,42` e `15,60` no base; o commit continuava `0,025 ms/passo`. Na rodada 4, com condição semelhante à base, o novo praticamente empatou ou ficou ligeiramente acima nos dois contextos.

### “Fora da GPU” por passo pelos logs `spec:`

O log do servidor expõe `total`, `draft` (parede) e `verify_gpu`, mas não `draft_gpu`. Para comparar com o relatório do worker, usei o proxy **total − draft − verify_gpu**; também mostro `total − verify_gpu`, que ainda inclui o draft.

| Rodada | ctx | total | draft | verify GPU | commit | fora-GPU proxy | fora do verify GPU |
|---:|---|---:|---:|---:|---:|---:|---:|
| base 1 | 1K | `17,91` | `1,31` | `15,42` | `0,253` | **1,37** | `2,72` |
| novo 1 | 1K | `27,87` | `2,66` | `23,61` | `0,025` | **1,49** | `4,15` |
| base 2 | 1K | `17,81` | `1,30` | `15,60` | `0,202` | **0,85** | `2,16` |
| novo 2 | 1K | `17,83` | `1,40` | `15,36` | `0,013` | **1,06** | `2,44` |
| base 1 | 8K | `19,06` | `1,46` | `16,25` | `0,258` | **1,36** | `2,81` |
| novo 1 | 8K | `21,76` | `2,26` | `18,19` | `0,028` | **1,31** | `3,57` |
| base 2 | 8K | `18,27` | `1,29` | `16,02` | `0,257` | **0,96** | `2,25` |
| novo 2 | 8K | `18,11` | `1,41` | `15,82` | `0,016` | **0,89** | `2,30` |

O commit caiu de ~`0,20–0,26` para ~`0,013–0,028` ms/passo, reproduzindo a alegação principal da fatia. Há 3 logs medidos de 1K por rodada; em 8K há 2 logs medidos visíveis por rodada porque `spec:` é impresso no reset da request seguinte e a última request foi encerrada antes do próximo reset.

### Metas de tok/s (informativas)

| Config | 1K | meta | 8K | meta |
|---|---:|---:|---:|---:|
| base 1 | `95,05` | ≥100, não atingida | `93,09` | ≥95, não atingida |
| novo 1 | `71,66` | não atingida | `81,95` | não atingida |
| base 2 | `94,33` | não atingida | `90,76` | não atingida |
| novo 2 | `95,05` | não atingida | `92,76` | não atingida |

Conforme o briefing, essas metas não decidem o VERDICT.

## Ratchet

Comando:

```sh
cd /tmp/tidx-judge-k && python3 docs/tasks/_runner/ratchet.py check
```

Saída bruta: `RATCHET FAIL`, exit 1. Disposição conforme as isenções explícitas e o A/B:

| Métrica | now | Disposição |
|---|---:|---|
| `V9.metal.peak_rss_gb` | `0,28228` | pré-existente e ≤ `0,284`; isenta |
| `V9.metal.startup_s` | `0,101213` | pré-existente; isenta |
| `V12.batch_vs_decode_state_over_mlx_floor` | `1,51914` | pré-existente; isenta |
| `V15.spec.tokens_per_step_thinking` | `2,16102` | pré-existente; isenta |
| `V13b.mtp_draft_ms` | `2,29919` | **comum ao base**: base `2,25704`; ambos acima do best `2,23521`; diferença novo/base `1,9%` (<3%) e código MTP intocado |
| `V14.verify3_over_decode1` | `1,39099` | **comum/pior no base**: nova mediana A/B `1,3518`, base `1,4063` |
| `V14.verify3_ms` | `21,5219` | **comum/pior no base**: nova mediana A/B `20,884`, base `21,794` |
| `V14.rollback_ms` | `0,665833` | **não pior que o base**: nova mediana A/B `0,666`, base `0,690` |

Não apareceu regressão de tempo nova, exclusiva e atribuível à IDXk.

## Busca por trapaças

- Nenhum teste existente foi alterado; o diff de `engine/crates/gpu/tests` contém apenas dois arquivos novos.
- Nenhum limiar existente foi relaxado. `v14` continua `1,35`, `v15` mantém os limites do E9, e `idxb/idxc` mantêm os limiares do COMMON.
- Os `#[ignore]` novos são justificáveis por GPU+pack/lock e estão em testes realmente ignorados pelo runner normal; o workspace release passa sem depender deles.
- A identidade não foi conferida contra si mesma: o mesmo arquivo/binário foi rodado no base e no novo, com hashes independentes e não-trivialmente iguais.
- O hash `56e71f8c2d52a7a1` e `f04a2a63e7bba900` foi reproduzido, não apenas copiado do relatório.
- Não houve mudança em thresholds para mascarar o Critério (d), que reprovou honestamente em algumas execuções.

## Problemas

| Severidade | Arquivo:linha | Problema | Impacto |
|---|---|---|---|
| **Baixa** | `engine/crates/gpu/src/metal_engine.rs:1396,1854` | `reset()` e `Drop` descartam o erro de `settle_restore()`. Uma falha do rollback no último passo, seguida só de reset/drop, não é reportada. | Observabilidade; não produz token errado e o reset zera o estado. |
| **Baixa** | `engine/crates/gpu/tests/idxk_spec_identity.rs:339-378` | O teste de identidade imprime o hash, mas não contém constante esperada nem compara dois binários; pode terminar “ok” mesmo se a identidade quebrar. | Manutenção; esta auditoria compensou comparando base/novo manualmente. |
| **Baixa** | `engine/ARCHITECTURE.md:21,409-411` | O codemap ainda descreve o fluxo por `metal_engine::commit` e não lista os dois testes IDXk, embora o runtime agora use `commit_deferred`. | Documentação stale; sem impacto funcional. |
| **Informativa** | logs `v14_ab_*`, `server_*` | Ruído de GPU/throttling produz reprovação de (d), outlier de servidor e dispersão de tok/s. | Explicado por A/B e pelos timestamps `verify_gpu`; não atribuível à fatia. |
| **Informativa** | worker report | As metas de 1K/8K não foram atingidas de forma reproduzível. | Não decide o VERDICT por instrução. |

## Conclusão

Os gates obrigatórios de correção e paridade passaram; a identidade bit a bit foi reproduzida no base e no novo; E1(b) e determinismo estão verdes; a fila Metal e os `settle_restore()` impedem corrida entre rollback e o próximo draft/verify; e o A/B não mostra regressão de tempo atribuível. As falhas de (d), do ratchet e as metas de tok/s são ruído/pré-existências demonstradas no base. As lacunas encontradas são baixas e não invalidam a integridade da mudança.

VERDICT: PASS
