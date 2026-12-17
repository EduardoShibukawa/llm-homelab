# JUDGE-IDXp


## Etapa 1 — Identidade (NOVO)

| Verificação | Resultado | Esperado |
|---|---:|---:|
| `idxk_spec_identity spec_greedy_identity` | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| legado (`LLMH_IDXM_LEGACY_QSA=1`) | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| `idxk` com `LLMH_IDXP_DRAFT_CHAIN=0` | `f3fdf74321a79fb7` | igual ao padrão |
| `idxp_chain_identity` | `e8d314b71e2219d2`; on == off, inclusive hash do cache MTP | PASS |

Todos os comandos foram executados no NOVO, em AC, com `lockf`, `--release`, `--nocapture` e `--test-threads=1`. **Etapa 1: PASS.**

## Etapa 2 — Robustez

| Verificação | Resultado |
|---|---|
| `idxp_chain_discard_paths` | PASS: stop, verify-off, chain-off, policy e depth; sem divergência de tokens/trunk/cache MTP |
| `idxo_chain_abort_paths` (`LLMH_KV_CAP=4096`) | PASS: erro, row 0 errado e comprimento errado; recuperação com tokens idênticos |
| `idxp_prefill_pipe_ab` | PASS: `bit_identical=true` em todos os prompts/posições; fingerprints idênticos |
| `cargo test --workspace --release -- --test-threads=1` | PASS, 0 falhas |

Comandos no NOVO, em AC, com `lockf`, `--release` e `--test-threads=1`. **Etapa 2: PASS.**

## Etapa 3 — Ganho pareado (1K adaptativo)

| Modo | Razão por passo (A/B) | ms/token A/B | Tokens iguais |
|---|---:|---:|---|
| normal (draft on/off) | **0,9898** | 1,0097 | sim |
| A/A (`LLMH_IDXP_AA=1`), k=1 / k=2 / agregado | 1,0018 / 1,0061 / 1,0018 | 0,9892 | sim |

O resultado normal reproduz a direção e a magnitude do worker (0,987; diferença 0,0028) e o A/A permanece dentro de ruído (referência 0,995/1,007). Ambos os testes passaram. **Etapa 3: PASS.**

## Etapa 4 — Timing com controle (`v15_spec`)

Sequência e resultados (mediana de N=3 filhos por execução):

| Ordem | Árvore | Resultado | `spec_off(d2)` | Clock GPU ativo médio | Critério (e) |
|---:|---|---|---:|---:|---|
| 1 | BASE | PASS | 107,93 tok/s | 1365 MHz | ≥ 96 |
| 2 | NOVO | **FAIL** | 92,10 tok/s | 1195 MHz | falhou |
| 3 | NOVO | PASS | 100,59 tok/s | 1207 MHz | passou |
| 4 | BASE | PASS | 102,33 tok/s | 1234 MHz | passou |

A falha isolada do NOVO ocorreu na execução com o menor clock observado (1195 MHz); o NOVO seguinte passou a 1207 MHz e o BASE posterior a 1234 MHz. No NOVO que falhou, o próprio AR também caiu (64,13 tok/s, contra 67,04 e 65,98 no BASE), indicando lentidão geral da janela. Não há regressão atribuível ao código: a reprovação é compatível com ruído/DVFS, e os demais critérios foram idênticos e passaram. **Etapa 4: PASS (sem regressão atribuível).**

## Etapa 5 — Ratchet

NOVO e BASE produziram exatamente o mesmo conjunto de regressões: `V9.metal.peak_rss_gb`, `V9.metal.startup_s`, `V13b.mtp_draft_ms`, `V14.rollback_ms` e `V15.spec.tokens_per_step_thinking` (além de `V12.batch_vs_decode_state_over_mlx_floor` no detalhamento). Todas são pendências explícitas do owner e não há regressão exclusiva do NOVO. **Etapa 5: PASS.**


## Etapa 6 — Revisão do código (`judge-IDXo` → `judge-IDXp`)

Diff = 6 arquivos, 2.010 inserções e 34 remoções em `engine/crates`. Não encontrei defeito concreto no diff.

### (a) Draft enfileirado, descarte e estado

- O kernel resolve `h`/`last` na GPU e a asserção de igualdade está em `engine/crates/gpu/src/spec.rs:3094`. Uma rejeição greedy pura (`h=0..k`) não torna o candidato seguinte inválido: o próprio GPU seleciona a linha/candidato correspondente a `h`; o que é invalidado é um candidato cujas premissas mudaram (stop, budget, política, verify/cadeia ou profundidade).
- A validade exige simultaneamente `valid`, verify encadeado, política, `k`, `last`, histórico pendente e comprimento do cache (`engine/crates/gpu/src/spec.rs:3830`); stop/budget deixam o candidato inválido (`engine/crates/gpu/src/spec.rs:4124`).
- O descarte espera o CB e zera a escolha de profundidade em `engine/crates/gpu/src/spec.rs:3428`; `trunk_mut`, reset, prefill e `Drop` também impedem CB órfão. Em abort, o próximo draft é guardado em `self.next_draft` antes do `?`; no reset/drop ele é esperado, sem evento pendente.
- O teste `idxp_chain_discard_paths` confirmou tokens, trunk e hash do cache MTP iguais após stop, verify off/on, chain off/on, política, profundidade, drop e engine novo.

### (b) `h`, `last`, RoPE e posição na GPU

- `k_idxp_resolve` calcula o mesmo prefixo greedy e o mesmo `last` do host (`engine/crates/gpu/src/spec.rs:89`).
- `precommit_chained_draft` (`engine/crates/gpu/src/spec.rs:2895`) pré-computa RoPE e parâmetros de posição para todos os candidatos `h=0..k`; seleciona hidden/RoPE/posição por `h` na GPU. A passagem de um pass para dois pass é recusada, e todos os patches de posição suportados (`Pos0`/`Pos0Plus1`) são substituídos pelo valor do candidato.
- `finish_chained_draft` (`engine/crates/gpu/src/spec.rs:3094`) falha explicitamente se `sel`/`last` da GPU divergirem do host. `idxp_chain_identity` também comparou, por prompt/modo/script, tokens, aceites, trunk e **todos** os hashes intermediários do cache MTP.

### (c) Flags off

- `LLMH_IDXP_DRAFT_CHAIN=0` desabilita o precommit (`engine/crates/gpu/src/spec.rs:136`; guarda em `3865`) e o hash `idxk` continuou `f3fdf74321a79fb7`.
- `LLMH_IDXP_PREFILL_PIPE` é opt-in e default off (`engine/crates/gpu/src/metal_engine.rs:253`); o A/B on/off foi bit a bit igual.
- `LLMH_IDXO_CHAIN=0` também impede o precommit, pois a guarda exige o verify encadeado.

### (d) `settle_restore` e evento IDXo

- `settle_restore` (`engine/crates/gpu/src/metal_engine.rs:1815`) continua sendo chamado antes de tocar o estado do tronco; o pipeline de prefill também o espera antes de codificar.
- O valor do evento IDXo é monotônico, incrementado uma vez por verify (`engine/crates/gpu/src/metal_engine.rs:1979`). IDXp não cria nem sinaliza esse evento; apenas enfileira o draft no mesmo queue. O guard de sinalização em todos os exits continua em `engine/crates/gpu/src/verify.rs:3659`. Não há colisão de valor nem CB esperando evento não sinalizado.

**Etapa 6: PASS.**

## Etapa 7 — Números do servidor

Conferência direta de `/tmp/idxp/srv/r1/agg.txt` e dos JSON brutos:

| Medida | Valor anunciado | Bruto medido | Conferência |
|---|---:|---:|---|
| NOVO 1K | 98,6 tok/s | **98,60** | confere |
| NOVO 8K | 101,8 tok/s | **101,76** | confere |
| NOVO 32K | 92,4 tok/s | **92,41** | confere |
| BASE 1K | 93,0 tok/s | **92,95** | confere |
| BASE 8K | 91,6 tok/s | **91,60** | confere |
| BASE 32K | 93,1 tok/s | **93,13** | confere |
| Pareado 32K (worker) | 0,984 | **0,9840** (`k1_32k.log`) | confere |

O NOVO 32K ficou 0,72 tok/s abaixo do BASE (−0,77%), mas as seis amostras têm faixas fortemente sobrepostas (NOVO 84,3–101,0; BASE 76,8–103,9), N=6 por lado e clocks/ordem diferentes. O teste pareado 32K, que remove clock e ordem, mediu 0,9840 (1,6% a menos por passo) e `tokens_equal=true`. Portanto, a diferença do servidor é **ruído/amostragem**, não regressão atribuível.

## Tabela consolidada dos números conferidos

| Família | Verificação | Referência | Obtido |
|---|---|---:|---:|
| Identidade | IDXk padrão | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| Identidade | IDXk legado | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| Identidade | IDXj | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| Identidade | IDXk, chain off | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| Identidade | IDXp on/off | on == off | `e8d314b71e2219d2` |
| Pareado | 1K adaptativo | 0,987 | **0,9898** |
| Pareado | A/A k=1 / k=2 | 0,995 / 1,007 | **1,0018 / 1,0061** |
| Timing | `v15_spec` BASE/NOVO/NOVO/BASE | sem regressão atribuível | 107,93/**92,10 FAIL**/**100,59**/102,33 tok/s; falha no menor clock e AR também mais lento |
| Ratchet | regressões exclusivas NOVO | 0 | **0** |
| Servidor | NOVO 1K/8K/32K | 98,6/101,8/92,4 | **98,60/101,76/92,41** |
| Servidor | BASE 1K/8K/32K | 93,0/91,6/93,1 | **92,95/91,60/93,13** |
| Servidor/pareado | 32K | 0,984 | **0,9840** |

## Achados por severidade

- **Bloqueante / alto / médio / baixo:** nenhum defeito concreto ou regressão atribuível.
- **Informativo — timing:** `v15_spec` reprovou uma vez o critério (e) no NOVO (`/tmp/tidx-judge-p-logs/step4_new_1.log`), por 92,10 tok/s, na execução de menor clock; a repetição NOVO passou. Não atribuível ao código.
- **Informativo — servidor 32K:** NOVO 92,41 vs BASE 93,13, mas pareado 0,9840 e amostras sobrepostas; classificado como ruído.

## Conclusão

Identidade bit a bit, robustez, prefill on/off, pareado, ratchet, revisão do diff e números do servidor foram conferidos. Não há defeito concreto nem regressão atribuível que justifique reprovar.
VERDICT: PASS
