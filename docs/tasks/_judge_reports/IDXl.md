# IDXl — Juiz da fatia

Modelo juiz: MiniMax-M3.1-Flash (NVIDIA)

> Relatório final. Juízes em cópia congelada: novo `/tmp/tidx-judge-l` (tag `judge-IDXl`, commit `4ae2c3e`) e base `/tmp/tidx-judge-k` (tag `judge-IDXk`, commit `8da728b`). O workspace vivo foi consultado por `git diff`; este relatório é a única escrita nele. Não implementei nem alterei o runtime.

## Resumo executivo

**A fatia IDXl é íntegra e a mudança está correta.** Os gates obrigatórios passaram, E1(b) e determinismo passaram, a identidade fixa foi reproduzida no base e no novo, e a regressão `verify_gpu × drafted/step` citada pelo worker (`r=0,8505`, n=44) foi recalculada diretamente dos arquivos brutos. A correlação também continua forte depois de controlar o contexto (`r parcial=0,859`; R² parcial=0,756), portanto a tese de que a profundidade efetiva explica a maior parte da variância por request está sustentada pelos dados.

O novo probe do `DepthController` é logicamente válido: ele escolhe somente uma profundidade válida, diferente da escolha atual, entre `1..=max_k`; depths 0/1 não quebram; o caminho não-adaptativo não chama o controlador; `set_depth` e a troca do modo adaptativo reiniciam o estado; e o `reset` do servidor não reinicia o controlador, como o mecanismo descrito pelo worker pressupõe. O teste novo realmente detecta a mudança: com `LLMH_MTP_PROBE_OTHER=0` ele falha com `k=1 picked 0/200`, e com o modo novo passa.

O primeiro `v14_verify` reprovou apenas o Critério (d) por tempo (`1,5153×`). A execução imediata do base passou (`1,2782×`) e uma repetição imediata do novo também passou (`1,2744×`), com a mesma máquina em AC. Isso caracteriza a anomalia transitória documentada da GPU, não regressão atribuível à IDXl.

O benefício de tok/s/dispersão da mitigação, porém, **não é robusto na minha janela**: a mediana combinada de 1K ficou pior no novo (96,95 contra 101,41 tok/s), a de 8K ficou melhor (95,12 contra 91,80), e a dispersão do verify em 8K foi 5,48% no novo contra 2,02% no old. Isso não decide o veredito — as metas de tok/s são informativas — e não contradiz os arquivos brutos do worker, nos quais os números publicados foram reproduzidos exatamente. A conclusão mais defensável é: **diagnóstico causal forte; ganho de desempenho estatisticamente frágil/ruído dominante**.

## Escopo e diff

Comando de escopo:

```sh
git -C /Users/shibuka/Projetos/llm-homelab diff --stat judge-IDXk judge-IDXl -- engine
```

Saída resumida:

```text
 engine/crates/gpu/src/metal_engine.rs         |   8 +-
 engine/crates/gpu/src/spec.rs                 |  58 ++-
 engine/crates/gpu/tests/idxk_spec_identity.rs |  23 ++
 engine/crates/gpu/tests/idxl_gpu_series.rs    | 442 ++++++++++++++++++++++
```

O diff também contém dois `AGENTS.md` novos, aparentemente da fatia documental concorrente citada na spec; não são runtime da IDXl. O runtime efetivo da fatia está restrito a:

- `engine/crates/gpu/src/spec.rs`: novo probe, relógio de última execução e teste unitário;
- `engine/crates/gpu/src/metal_engine.rs`: log do erro de `settle_restore()` em reset/Drop;
- `engine/crates/gpu/tests/idxk_spec_identity.rs`: constante esperada;
- `engine/crates/gpu/tests/idxl_gpu_series.rs`: instrumentação por passo.

## Critérios

| Critério | Resultado | Evidência resumida |
|---|---|---|
| Workspace release | **PASS** | exit 0; `gpu --lib`: 95 passed, 0 failed, 2 ignored |
| `idxb_sparse` | **PASS** | esparsa×densa `rel_l2=3.633e-3`; pooling `3.987e-6` |
| `idxc_plan` | **PASS** | unfused `rel_l2=0`, `bit_diffs=0`; fused `2.865e-7` |
| `v9_e2e` | **PASS** | `V9 E2E gate: PASS in 21.4s` |
| `v11b_fused` | **PASS** | `parity_ok=true`, `bit_identical=true`, `topk_exact=true`, `e3_det=true` |
| `v13b_mtp` | **PASS** | logits/layers `rel_l2=0`, `max_ulp=0`, top-1 `1.0` |
| `v14_verify` | **PASS após repetição/A-B** | primeiro novo `1.5153×` FAIL; base `1.2782×` PASS; novo repetido `1.2744×` PASS |
| `v15_spec` | **PASS** | E1(b) e det true; aceite E9 green; `101,26 tok/s` |
| `idxg_long_mtp` | **PASS** | first diff 114; margem AR 0 = 2 ULP bf16; `e1b_pass=true` |
| Identidade da spec | **PASS** | `56e71f8c2d52a7a1` no base e no novo; constante vem do juiz IDXk |
| Identidade do verify | **PASS** | `f04a2a63e7bba900` no novo, igual ao registro prévio (o teste IDXj é print-only) |
| Teste do novo probe | **PASS** | modo novo passa; modo antigo falha com `0/200` |
| Controlador adaptativo | **PASS** | k válido, probe justo, depth 0/1 seguro, integração de reset/set_depth conferida |
| A/B do servidor | **PASS como gate de integridade** | `all_ok=true`; nova reduziu requests >1,5; tok/s misto |
| Dados brutos / tese | **PASS** | regressão, P-states, seleção de k e percentis reproduzidos |
| Ratchet | **PASS no contexto das isenções/A-B** | só pré-existentes/isentas; nenhuma regressão de tempo nova |
| Limiar/identidade/ignore/trapaça | **PASS, com observações baixas** | nenhum gate existente relaxado; identidade não é autovalidante |

## Condições das medições

Todos os comandos de GPU foram executados em primeiro plano, sequencialmente, sob `lockf -k /tmp/llmh-pack.lock`, com `--release`, `--test-threads=1` e `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`. O `pmset -g batt` foi gravado imediatamente antes de cada medição; todas as rodadas registraram:

```text
Now drawing from 'AC Power'
```

`ollama ps` estava vazio antes das rodadas. Os logs estão em `/tmp/tidx-judge-l-logs/`.

## Gates

Padrão usado para os gates individuais:

```sh
cd /tmp/tidx-judge-l/engine
lockf -k /tmp/llmh-pack.lock env \
  CARGO_TARGET_DIR=/tmp/tidx-judge-l-target \
  LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  cargo test --release -p gpu --test <teste> -- \
  --ignored --nocapture --test-threads=1
```

O `idxb_sparse` também foi rodado sem `--ignored`, como pede o COMMON, para executar o gate principal.

### Workspace release

```sh
cd /tmp/tidx-judge-l/engine
lockf -k /tmp/llmh-pack.lock env \
  CARGO_TARGET_DIR=/tmp/tidx-judge-l-target \
  LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  cargo test --workspace --release
```

Trechos:

```text
test spec::tests::depth_controller_reprobes_shallow_depth_after_settling_deep ... ok
test result: ok. 95 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out
=== EXIT 0 ===
```

### Resultados dos gates

| Gate | Resultado do juiz | Trecho de saída |
|---|---|---|
| `idxb_sparse` | PASS | `96 passos, cap 256: esparsa×densa rel_l2=3.633e-3`; `pooling ... 3.987e-6` |
| `idxc_plan` | PASS | unfused `rel_l2=0.000e0 bit_diffs=0`; fused `rel_l2=2.865e-7` |
| `v9_e2e` | PASS | `V9 E2E gate: PASS in 21.4s` |
| `v11b_fused` | PASS | `parity_ok=true, bit_identical=true, topk_exact=true, e3_det=true`; `B_eff=200.39 GB/s` |
| `v13b_mtp` | PASS | `logits_max_ulp_bf16=0`, `top1_agreement=1.0`, `V13b gate: PASS` |
| `v14_verify` | PASS na repetição | `verify(3)/decode(1)=1.2744x`; `Crit(a)=true Crit(b)=true MTP=true Det=true Crit(d)=true` |
| `v15_spec` | PASS | `P3 ... e1b=true`; `decode_1k ... e1b=true`; `det=true`; `V15 gate: PASS` |
| `idxg_long_mtp` | PASS | `first_diff=Some(114)`; `two_ulp_bf16=2.500000e-1`; `e1b_pass=true` |

### A/B do `v14_verify`

A primeira execução do novo foi um outlier de fase lenta:

```text
[proc 1] decode(1)=18.635ms ... verify(3)=29.573ms ... ratio=1.5870x
[proc 2] decode(1)=20.151ms ... verify(3)=30.534ms ... ratio=1.5153x
Crit(a)=true Crit(b)=true MTP=true Det=true Crit(d)=false
```

Na sequência inmediata, base e novo passaram:

| Ordem | Árvore | Razão mediana | Critério (d) |
|---:|---|---:|---|
| 1 | novo | `1,5153×` | FAIL transitório |
| 2 | base `judge-IDXk` | `1,2782×` | PASS |
| 3 | novo, repetição | `1,2744×` | PASS |

Não há regressão de tempo atribuível: o novo repetido ficou melhor que o base e o ratchet do novo também registrou `V14.verify3_over_decode1=1.27444` como improved.

## Identidade

### Constante esperada

A constante nova é:

```rust
const EXPECTED_IDENTITY_TOTAL: u64 = 0x56e7_1f8c_2d52_a7a1;
```

Ela não foi auto-calibrada nesta fatia. O mesmo valor já estava registrado antes da IDXl em:

- `docs/tasks/_worker_reports/IDXk.md`;
- `docs/tasks/_judge_reports/IDXk.md`;
- `docs/benchmarks/2026-12-15-idxk-host-step.md`.

Além disso, rodei o teste sem a comparação nova na árvore base e obtive o mesmo total.

| Binário | Total reproduzido |
|---|---:|
| base `judge-IDXk` | `56e71f8c2d52a7a1` |
| novo `judge-IDXl` | `56e71f8c2d52a7a1` |
| valor registrado no juiz IDXk | `56e71f8c2d52a7a1` |

Os hashes por prompt × profundidade também foram idênticos, por exemplo `decode_1k` d1 `c42f85df53496abf` / estado `3cddcd314d52bbf4` e `idxj-p1k-nonce` d2 `0e7abf9420a507de` / estado `b825281155d7c041`.

### Identidade do verify

```text
IDXj ident prompt=decode_1k total=f04a2a63e7bba900
```

É o valor registrado na IDXj e no juiz IDXij. O `idxj_verify_identity` continua sendo uma instrumentação print-only herdada da IDXj (não foi nesta fatia transformado em assert); por isso comparei explicitamente a saída com o valor independente já registrado antes da IDXl, em vez de tratar o próprio teste como oráculo.

## Revisão do `DepthController`

### Algoritmo

`choose(max_k)` agora:

1. devolve imediatamente `max_k` se `max_k <= 1`;
2. durante warm-up, escolhe a maior profundidade ainda sem três observações;
3. calcula `best(max_k)`;
4. a cada 12 passos, se `LLMH_MTP_PROBE_OTHER != 0`, escolhe, entre `1..=max_k` excluindo `best`, a de menor `last_run[k]`;
5. fora do probe, escolhe `best`.

O modo `LLMH_MTP_PROBE_OTHER=0` retorna `max_k` no probe, reproduzindo a semântica antiga; a única diferença é o cálculo puro de `best` antes do retorno.

### Invariantes

| Pergunta | Resultado | Análise |
|---|---|---|
| O probe pode escolher `k` inválido? | **Não** | o iterador está em `1..=max_k`; `max_k` é limitado a 3 pelo runtime |
| O probe pode starvear uma profundidade? | **Não** | exclui apenas a escolha atual; a mais antiga é renovada e `last_run` ordena as demais |
| O probe pode ficar em loop? | **Não** | `steps_since_probe` é zerado no probe e só chega a 12 após observações |
| `best` pode deixar de rodar? | **Não** | o probe exclui `best`, mas `best` roda nos 11 passos normais entre probes |
| Depth 0 / max_k 0 quebra? | **Não** | `spec_step` desvia para AR antes de chamar o controlador |
| Depth 1 / max_k 1 quebra? | **Não** | `choose(1)` devolve 1; nenhum probe é necessário |
| `last_run`/`step` podem overflowar? | **Teoricamente sim, praticamente não** | `usize` acabaria após 2^64 passos observados; em debug isso causaria panic e em release o wrap quebraria a ordem. Também `steps_since_probe` cresce sem reset em max_k=1. Impacto sóastronômico |
| `LLMH_MTP_ADAPTIVE=0` é afetado? | **Não** | `spec_step` não chama `choose` nem `observe` no modo não-adaptativo |
| `set_depth` reinicia o estado? | **Sim, se a profundidade mudar** | `spec.rs:2584` recria `DepthController` |
| Toggle adaptativo reinicia o estado? | **Sim** | `spec.rs:2550` recria `DepthController` |
| `reset()` entre requests reinicia o controlador? | **Não** | `SpecMetalEngine::reset` não toca em `depth_ctl`; é o mecanismo que permite o lock por processo descrito pelo worker |

O servidor chama `engine.reset()` no início de cada request (`engine_thread.rs:504`), mas esse reset limpa tronco/MTP/stats, não `depth_ctl`. Logo, o estado do controlador persiste por processo, como o worker visa corrigir.

### Teste novo

O teste não é tautológico. Com a lógica antiga:

```text
LLMH_MTP_PROBE_OTHER=0 ... k=1 picked 0/200
test result: FAILED
```

Com a lógica nova:

```text
LLMH_MTP_PROBE_OTHER=1 ... test ... ok
test result: ok. 1 passed; 0 failed
```

### Instrumentação `idxl_gpu_series`

A série de 20 s / 64 tokens do juiz passou e mediu 67 passos:

```text
IDXl verify_gpu_ms n=67 p10=15.250 p50=15.517 p90=16.487 p99=18.625
IDXl draft_gpu_ms n=67 p10=0.977 p50=0.990 p90=1.573 p99=1.856
test result: ok
```

Observei uma fragilidade de uso: com `LLMH_IDXL_SECS=5`, o `prefill` consome todo o orçamento e o `spec_series` termina com exit 0 e CSV apenas com cabeçalho, sem amostras. Com 20 s, o mesmo teste coleta as 67 linhas. Isso não afeta os gates, mas permite uma execução verde sem medição quando o orçamento é curto demais.

A instrumentação grava CSV por passo e não modifica a matemática. O `#[ignore]` é justificável: os testes exigem GPU + pack real e são executados sob `lockf`/release/um thread.

## Servidor: A/B no mesmo binário

Protocolo executado exatamente na ordem old → new → old → new:

- mesmo binário `/tmp/tidx-judge-l-target/release/serve`;
- old: `LLMH_MTP_PROBE_OTHER=0`; new: sem override;
- `LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`, `LLMH_SPEC_LOG=1`;
- porta 8121;
- 1K e 8K, warmup 1 + N=3;
- o PID real do servidor foi morto ao fim de cada rodada; o `lockf` terminou por saída natural; a porta 8121 foi verificada livre depois.

A rodada 32K por lado foi omitida por ser opcional e consumir cerca de 40–45 minutos adicionais.

### Tok/s do cliente

| Rodada | 1K: 3 valores | Mediana 1K | 8K: 3 valores | Mediana 8K |
|---|---:|---:|---:|---:|
| old a | `100,86 · 101,96 · 105,45` | **101,96** | `100,14 · 87,47 · 95,67` | **95,67** |
| new a | `96,53 · 90,53 · 104,01` | **96,53** | `92,83 · 82,93 · 100,21` | **92,83** |
| old b | `103,18 · 94,91 · 92,37` | **94,91** | `86,41 · 89,85 · 93,75` | **89,85** |
| new b | `99,77 · 92,37 · 97,37` | **97,37** | `114,11 · 97,41 · 91,19` | **97,41** |
| old, mediana das 6 | — | **101,41** | — | **91,80** |
| new, mediana das 6 | — | **96,95** | — | **95,12** |

Todos os contexts/rodadas tiveram `all_ok=true`.

### Metas de tok/s (informativas)

| Config | Mediana 1K | Meta 1K | Mediana 8K | Meta 8K |
|---|---:|---:|---:|---:|
| old, seis medições | `101,41` | atingida | `91,80` | não atingida |
| new, seis medições | `96,95` | não atingida | `95,12` | atingida |
| worker old | `96,84` | não atingida | `89,89` | não atingida |
| worker new | `99,30` | não atingida | `94,67` | não atingida |

Como pedido, as metas não decidem o VERDICT.

### `drafted/step` e verify GPU por request

A linha `spec:` é emitida quando a request seguinte reseta o motor; por isso há quatro linhas para 1K, mas apenas três para 8K: a última request 8K de cada servidor não é seguida por outro reset antes do kill. Os valores abaixo são `drafted/steps`; o último 8K está explicitamente ausente.

| Rodada | 1K: depths (warm, m1, m2, m3) | Verify p50 1K | 8K: depths (warm, m1, m2, m3) | Verify p50 8K |
|---|---|---:|---|---:|
| old a | `1,438 · 1,086 · 1,086 · 1,029` | `15,46 ms` | `1,103 · 1,086 · 1,103 · —` | `16,01 ms` |
| new a | `1,171 · 1,083 · 1,132 · 1,152` | `15,84 ms` | `1,077 · 1,108 · 1,073 · —` | `15,79 ms` |
| old b | `1,250 · 1,759 · 1,167 · 1,429` | `16,41 ms` | `1,114 · 1,050 · 1,075 · —` | `15,69 ms` |
| new b | `1,143 · 1,057 · 1,079 · 1,056` | `15,68 ms` | `1,056 · 1,393 · 1,364 · —` | `16,68 ms` |

A correlação pooled nos meus 28 logs (14 old, 14 new) também é forte:

| Lado | n | r(`drafted/step`, `verify_gpu`) | 1K r | 8K r | requests >1,5 |
|---|---:|---:|---:|---:|---:|
| old | 14 | **0,919** | 0,968 | 0,771 | 1/14 |
| new | 14 | **0,929** | 0,809 | 0,944 | 0/14 |

A dispersão do verify p50 entre as rodadas a/b foi:

| Contexto | old | new |
|---|---:|---:|
| 1K | 5,99% | 0,98% |
| 8K | 2,02% | 5,48% |

Portanto, a correlação profundidade × verify se sustenta nos dados do juiz, e a mitigação reduziu o request de maior profundidade no meu A/B; já o critério de dispersão `<5%` não se estabilizou em 8K.

## Auditoria dos dados brutos do worker

### Regressão sobre os 44 requests da IDXk

Recalculei diretamente das quatro logs `/tmp/idxk/srv/k1_*.server.log` (11 linhas `spec:` em cada):

```text
n=44
verify_gpu = 11.5678 + 4.71668 × drafted/step
r = 0.8505465
R² = 0.7234294
std verify = 2.15574 ms
std residual = 1.13371 ms
```

Bins reproduzidos:

| `drafted/step` | n | verify GPU |
|---|---:|---|
| `<1,2` | 23 | `15,22–21,53 ms` |
| `1,2–1,8` | 6 | `16,35–19,32 ms` |
| `>=1,8` | 15 | `19,29–22,70 ms` |

A correlação não é apenas confundida pelo contexto: dentro de 1K/8K/32K ela foi `0,861`, `0,853`, `0,986`; controlando dummies de contexto, `r parcial=0,859` e R² parcial=`0,756`. O número publicado pelo worker existe e é reprodutível.

### Tabela de P-state

Executei o script do próprio worker (`/tmp/idxl/join.py`) sobre `A3_spec.csv`, `A5_spec.csv` e `A.gf.csv`:

| P-state | A3 antigo: n / verify p50 | A5 novo: n / verify p50 |
|---|---:|---:|
| P13 | `643 / 18,58 ms` | `863 / 18,45 ms` |
| P11 | `424 / 18,97 ms` | `470 / 18,73 ms` |
| P9 | `1156 / 20,62 ms` | `2509 / 17,44 ms` |
| P7 | `4049 / 21,79 ms` | `3476 / 20,64 ms` |
| P5 | `439 / 23,68 ms` | `182 / 21,17 ms` |
| P3 | `140 / 25,10 ms` | `53 / 21,81 ms` |

Os números do relatório são exatamente os dos arquivos. P7 contra P13 representa `+17,3%` em A3 e `+11,8%` em A5. A não-monotonicidade de P9 em A5 (`17,44 ms`) mostra o confundimento por mistura de profundidades, que o próprio worker reconhece; portanto o DVFS é evidência secundária, não um isolador causal.

A residência agregada de `/tmp/idxl/srv/p1.gf.csv` também reproduziu o texto: P7 `55,63%`, P9 `34,27%`, P11 `4,61%`, P5 `4,29%`, P13 `0,90%`.

### Séries A3/A5 e decode

| Série | k=1 | k=2 | verify p50 k1 / k2 | tok/s calculado |
|---|---:|---:|---:|---:|
| A3 antigo | `7,17%` | `92,25%` | `16,73 / 21,38 ms` | `99,89` |
| A5 novo | `45,15%` | `54,53%` | `17,14 / 20,92 ms` | `101,40` |

Os percentis citados também existem literalmente nos logs:

```text
d0a:     p10=13.178 p50=14.122 p90=15.556 p99=17.790
A1_d0:   p10=13.664 p50=14.446 p90=15.687 p99=17.736
A2_d2000:p10=13.260 p50=14.122 p90=14.410 p99=14.670
A4_d0:   p10=13.665 p50=14.444 p90=14.685 p99=14.928
```

### A/B bruto do worker

As medianas publicadas foram recalculadas de `/tmp/idxl/srv/p1_*.json` e batem:

| Config | 1K | 8K | 32K |
|---|---:|---:|---:|
| old a | `101,07` | `90,23` | `80,35` |
| new a | `97,87` | `94,03` | `95,67` |
| old b | `94,72` | `89,55` | `97,94` |
| new b | `100,74` | `98,42` | `89,98` |
| old, mediana 6 | `96,84` | `89,89` | `92,23` |
| new, mediana 6 | `99,30` | `94,67` | `94,69` |

As contagens de requests com `drafted/step>1,5` também reproduziram: old `6/22`, new `3/22`. Não encontrei número publicado sem suporte nos arquivos brutos.

## Ratchet

Comandos:

```sh
cd /tmp/tidx-judge-l && python3 docs/tasks/_runner/ratchet.py check
cd /tmp/tidx-judge-k && python3 docs/tasks/_runner/ratchet.py check
```

Ambos terminaram com `RATCHET FAIL`, mas por regressões já conhecidas/isentas. Disposição:

| Métrica | novo | base | Disposição |
|---|---:|---:|---|
| `V9.metal.peak_rss_gb` | `0,282214` | `0,282280` | pré-existente; novo ≤ `0,284`; isenta |
| `V9.metal.startup_s` | `0,108182` | `0,101213` | pré-existente; isenta; não tocada pela fatia |
| `V14.rollback_ms` | `0,600188` | `0,667687` | pré-existente; novo melhor que base |
| `V12.batch_vs_decode_state_over_mlx_floor` | `1,51914` | `1,51914` | pré-existente e informativa; idêntica |
| `V15.spec.tokens_per_step_thinking` | `2,16102` | `2,16102` | pré-existente; idêntica ao base |
| `V13b.mtp_draft_ms` | `2,28667` | `2,29919` | base pior; nova não é regressão |
| `V14.verify3_over_decode1` | `1,27444` | `1,27825` | improved nas duas árvores |
| `V14.verify3_ms` | `19,3355` | `19,2691` | ambas improved; diferença de janela |
| `V15.spec.decode_tok_s_off` | `101,258` | `101,463` | ambas improved |

Não apareceu regressão de tempo nova, exclusiva e atribuível à IDXl.

## Busca por trapaças

- **Limiar existentes:** nenhum alterado. O diff só acrescenta o assert `picked_one > 150` e a comparação de identidade; v14 continua `1,35`, v15 mantém E9 e idxb/idxc mantêm os limites do COMMON.
- **Teste que não testa:** o teste novo falhou exatamente com o interruptor da lógica antiga e passou com a nova; não é tautológico.
- **`#[ignore]` indevido:** apenas os dois testes novos de instrumentação, justificáveis por GPU+pack. Nenhum gate existente foi ocultado.
- **Identidade autovalidante:** a constante coincide com o valor previamente registrado no juiz IDXk e foi reproduzida no base independente; não foi “auto-calibrada” contra a própria saída do novo.
- **Número não reproduzível:** regressão, P-states, A3/A5, percentis, medianas do servidor e lock-in foram recalculados dos arquivos brutos e coincidiram.
- **Dado inexistente:** não encontrei citação central sem suporte nos arquivos. O powermetrics indisponível e o P-state sem frequência absoluta estão corretamente declarados como limitação.
- **Identidade adaptativa indevida:** o teste com profundidade fixa continua bit a bit; a mudança adaptativa foi coberta pelo E1(b) de v15/idxg.

## Problemas

| Severidade | Arquivo:linha | Problema | Impacto |
|---|---|---|---|
| **Baixa** | `engine/crates/gpu/src/spec.rs:374,410` | A documentação do `DepthController` ainda diz que o probe periódico re-mede a profundidade máxima; no modo padrão ele mede a não escolhida mais antiga. | Comentário stale; não afeta a implementação. |
| **Baixa** | `docs/tasks/_worker_reports/IDXl.md:53` | O texto diz que o servidor “não chama `set_depth`/`reset` por request”. O servidor chama `engine.reset()` em `engine_thread.rs:504`; o que persiste é `depth_ctl`, porque `SpecMetalEngine::reset` não o reinicia. | Wording impreciso; o mecanismo central descrito está correto no código. |
| **Baixa** | `engine/crates/gpu/src/spec.rs:362,3099` | O teste unitário do probe não é isolado do override global `LLMH_MTP_PROBE_OTHER=0`; rodar a suíte com esse override faz o teste falhar por desativação intencional do modo novo. | Robustez do teste; útil para provar o A/B, mas pouco amigável a um runner global com a variável de ambiente. |
| **Baixa** | `engine/crates/gpu/tests/idxl_gpu_series.rs:387` | `LLMH_IDXL_SECS=5` pode terminar com exit 0 e CSV sem amostras quando o `prefill` consome todo o orçamento. A execução de 20 s coletou 67 medições. | Instrumentação pode parecer verde sem ter medido; não participa dos gates. |
| **Informativa** | `engine/crates/gpu/src/spec.rs:487-488` | `step`/`last_run` usam `usize` sem wrapping; em debug, `2^64` passos causariam panic, e em release o wrap inverteria a ordem de staleness. `steps_since_probe` também não é resetado em max_k=1. | Astronomicamente inalcançável; nenhum impacto prático. |
| **Informativa** | `engine/crates/gpu/tests/idxl_gpu_series.rs:387` e logs do servidor | A última request de um processo não deixa linha `spec:` porque a linha é emitida no reset da request seguinte; por isso faltou a profundidade/verify da última request 8K em cada rodada. | Limitação de observabilidade; não invalida os 28 pontos correlacionados. |
| **Informativa** | logs `v14_verify.log`, `server_*` | A primeira janela do v14 foi lenta e o benefício de dispersão/tok/s não foi estável no A/B do juiz (1K pior, 8K com dispersão 5,48%). | Ruído/DVFS; metas não decidem o veredito e o diagnóstico causal permanece forte. |

## Conclusão

Os gates de correção e paridade passaram; a identidade fixa foi reproduzida contra o base; E1(b), determinismo e as identidades do verify estão verdes; o novo probe escolhe profundidades válidas, não deixa profundidades sem execução e degrada com segurança; o caminho não-adaptativo e as interações com `set_depth`/reset foram conferidos. O ratchet só mostrou pré-existências/isenções, sem regressão nova. A regressão publicada e a tabela de P-state foram recalculadas diretamente dos dados brutos e são sustentadas; o ganho de tok/s, apenas, permanece dentro do ruído.

Os problemas encontrados são baixos/informativos e não invalidam a integridade nem a correção da fatia.

VERDICT: PASS
