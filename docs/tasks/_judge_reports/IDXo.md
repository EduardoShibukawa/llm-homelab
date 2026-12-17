# Julgamento IDXo


Etapas concluídas serão acrescentadas abaixo.

## Etapa 1 — Identidade (CONCLUÍDA: PASS)

Todos os comandos no NOVO `/tmp/tidx-judge-o/engine`, em release, `--test-threads=1`, sob `lockf`, com `LLMH_PACK` e medição `gpufreq`; bateria AC em todas as execuções.

| Caso | Esperado | Obtido | Resultado |
|---|---|---|---|
| `idxk_spec_identity spec_greedy_identity` | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` | PASS |
| idem, `LLMH_IDXM_LEGACY_QSA=1` | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` | PASS |
| `idxj_verify_identity` | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` | PASS |
| `idxk_spec_identity spec_greedy_identity`, `LLMH_IDXO_CHAIN=0` | mesmo do padrão | `f3fdf74321a79fb7` | PASS |

Logs: `/tmp/tidx-judge-o-logs/identity-{default,legacy,verify,chain-off}.log`.

## Etapa 2 — Robustez (CONCLUÍDA: PASS)

Execuções no NOVO, em AC, sob `lockf`, release e `--test-threads=1`:

| Teste | Resultado | Evidência resumida |
|---|---|---|
| `LLMH_KV_CAP=4096 ... idxo_chain_abort_paths` | PASS | 1 passed; erros `error`, `wrong_row0`, `wrong_len` retornaram em 15,1–18,4 ms; recuperação após prefill com tokens idênticos |
| `idxo_event_probe` | PASS | 1 passed; `mismatched_reps=0/200`; evento de abort também liberou o CB |
| `cargo test --workspace` | PASS | exit 0; nenhum bloco `FAILED`/`failures:` no log |

Logs: `/tmp/tidx-judge-o-logs/robust-{abort,event-probe,workspace}.log`.

## Etapa 3 — Ganho pareado (CONCLUÍDA: PASS)

NOVO, release, AC, `lockf`, `LLMH_KV_CAP=10240`, adaptativo, depth 2, prompt `/tmp/idxo/p8k-nonce.txt`; 6 repetições, 64 tokens, outputs iguais.

| Controle | Razão de parede por passo (p50) | Faixa do worker | Resultado |
|---|---:|---:|---|
| normal: A=chain 1, B=chain 0 | **0,9819** (85 pares) | 0,976–0,987 | PASS |
| A/A: A=chain 1, B=chain 1 | **0,9975** (81 pares) | 0,995–1,006 | PASS |

No normal, por `drafted`: 0,9796 (76 pares, drafted=1) e 1,0228 (9 pares, drafted=2). O agregado por passo reproduz o ganho anunciado de ~1,8%. Logs: `/tmp/tidx-judge-o-logs/paired-{normal,aa}.log`.

## Etapa 4 — Timing com controle (CONCLUÍDA: PASS)

Ordem executada exatamente **BASE → NOVO → NOVO → BASE**, cada gate em sua cópia, com o mesmo comando release/ignored/`--test-threads=1`, `lockf`, AC e `gpufreq`. Clock = média de `avg_active_mhz` nas amostras com `active_pct > 50` (mesmo método dos judges anteriores).

| Rodada | Cópia | V15 | Decode off (critério e) | Clock médio |
|---:|---|---|---:|---:|
| 1 | BASE | PASS | 107,98 tok/s | 1374,2 MHz |
| 2 | NOVO | PASS | 110,48 tok/s | 1308,2 MHz |
| 3 | NOVO | PASS | 107,72 tok/s | 1330,4 MHz |
| 4 | BASE | PASS | 107,14 tok/s | 1377,8 MHz |

Todos os quatro V15 passaram. Não houve NOVO reprovando onde o BASE passou na mesma janela; logo, **não há regressão de timing atribuível à IDXo**. Logs: `/tmp/tidx-judge-o-logs/timing-r{1..4}-{base,new}-v15.log` (nomes concretos `timing-r1-base-v15.log`, `timing-r2-new-v15.log`, `timing-r3-new-v15.log`, `timing-r4-base-v15.log`); CSV de clock com o mesmo prefixo e sufixo `.gf.csv`.

## Etapa 5 — Ratchet (CONCLUÍDA: PASS quanto a regressão atribuível)

`python3 docs/tasks/_runner/ratchet.py check 2>&1 | tail -30` executado no NOVO e no BASE. Ambos retornaram exit 1 com o mesmo conjunto: `V9.metal.peak_rss_gb`, `V9.metal.startup_s`, `V13b.mtp_draft_ms`, `V14.rollback_ms`, `V15.spec.tokens_per_step_thinking`; o `V12.batch_vs_decode_state_over_mlx_floor` também aparece como regressão no detalhe. Esses nomes estão todos entre as pendências do owner expressamente isentas (incluindo a família `V12.batch_vs_decode_*`), e aparecem nos dois lados. `V15.spec.decode_tok_s_off` está `improved` nos dois (NOVO 107,717; BASE 107,143).

**Conclusão:** nenhuma regressão aparece no NOVO sem aparecer no BASE; nenhuma regressão atribuível à IDXo. Logs: `/tmp/tidx-judge-o-logs/ratchet-{new,base}.log`.

## Etapa 6 — Código/sem GPU (CONCLUÍDA: nenhum defeito concreto)

Diff reproduzido pelo comando mandated em `/tmp/tidx-judge-o-logs/diff.txt` (838 linhas; 7 arquivos; 560 adições/12 remoções). Revisão por hunks com `grep -n` e leitura em faixas de até 80 linhas:

- **Evento/ deadlock (`engine/crates/gpu/src/verify.rs:3652-3726`):** o guard `SignalOnDrop` sinaliza o evento no drop; ele é criado antes de `rec.commit()` (`:3686-3687`). Os erros de `inputs` e de dimensão PLE droparam o guard antes de esperar o CB (`:3698-3717`); o caminho normal sinaliza antes de `wait_committed` (`:3721-3726`). Erros antes do commit não deixam CB submetido. O teste de abortos cobre fonte de tokens com erro, row 0 errada e comprimento errado.
- **Monotonicidade (`engine/crates/gpu/src/metal_engine.rs:1747-1751`):** o mesmo `MTLSharedEvent` é retido no motor e `idxo_event_value` é incrementado antes de cada verify. `reset()` não zera nem recria o evento/contador (`metal_engine.rs:1545-1559`), logo o valor cresce entre passos e requisições no mesmo motor.
- **Fallback (`engine/crates/gpu/src/spec.rs:3362-3397`):** `LLMH_IDXO_CHAIN=0` impede a construção dos planos gated e seleciona `verify_tokens_greedy_with`, o caminho anterior; a identidade chain-off foi reconfirmada na Etapa 1.
- **Rollback GDN/ordem Metal (`engine/crates/gpu/src/metal_engine.rs:1603-1611,1720,1968-2023`):** o verify encadeado chama `settle_restore()` antes de tocar o estado; o rollback diferido é submetido na mesma fila (`commit_deferred`), e o próximo draft/verify é enfileirado depois. O rollback pendente é esperado antes de qualquer leitura de host. A ordem é rollback → draft → verify; o verify espera o evento, mas não forma ciclo com o draft.
- **Planejamento gated (`engine/crates/gpu/src/plan.rs:340-503`, `verify.rs:3325-3338`):** o leitor do PLE e seus dependentes transitivos são deslocados para o sufixo; a barreira no split e a propagação RAW/WAW/WAR preservam as dependências. A identidade bit a bit e os gates reforçam essa revisão.

**Achados por severidade:** nenhum achado bloqueante, alto, médio ou baixo reproduzível no diff. Não há base concreta para reprovar.

## Etapa 7 — Números do servidor (CONCLUÍDA: PASS)

Recalculo próprio dos JSON brutos em `/tmp/idxo/srv/r2/{new_c,new_d}.client.log`, excluindo warmup, N=6 por contexto; o mesmo resultado foi reproduzido por `/tmp/idxo/agg.py`.

| Contexto | Valor raw mediano | Worker | Arredondado | Resultado |
|---|---:|---:|---:|---|
| 1K | 98,366540 tok/s | 98,4 | 98,4 | PASS |
| 8K | 101,682112 tok/s | 101,7 | 101,7 | PASS |
| 32K | 96,081925 tok/s | 96,1 | 96,1 | PASS |

Log do recálculo: `/tmp/tidx-judge-o-logs/server-r2-recheck.log`.

## Resumo final

### Achados por severidade

| Severidade | Arquivo:linha | Resultado |
|---|---|---|
| Bloqueante | — | nenhum defeito concreto ou regressão atribuível |
| Alto | — | nenhum defeito concreto ou regressão atribuível |
| Médio | — | nenhum defeito concreto ou regressão atribuível |
| Baixo | — | nenhum defeito concreto ou regressão atribuível |

### Tabela consolidada dos números conferidos

| Verificação | Resultado do juiz | Critério |
|---|---|---|
| Identidade IDXk padrão | `f3fdf74321a79fb7` | esperado |
| Identidade IDXk legado | `56e71f8c2d52a7a1` | esperado |
| Identidade IDXj | `f33bb1fa13d4e76b` | esperado |
| Identidade IDXk com chain off | `f3fdf74321a79fb7` | igual ao padrão |
| Abort paths / event probe / workspace | PASS / PASS / PASS | obrigatório |
| Ganho pareado normal | 0,9819 | dentro de 0,976–0,987 |
| Controle A/A | 0,9975 | dentro de 0,995–1,006 |
| V15 BASE/NOVO/NOVO/BASE | PASS em 4/4 | sem regressão NOVO |
| Ratchet NOVO vs BASE | mesmas regressões isetas | nenhuma regressão exclusiva |
| Servidor 1K/8K/32K | 98,4 / 101,7 / 96,1 tok/s | batem com os brutos |

Todos os gates obrigatórios passaram, o ganho pareado foi reproduzido, os números do servidor conferem com os brutos e a revisão do diff não encontrou defeito concreto. Não há regressão atribuível à IDXo.

VERDICT: PASS
