# IDXv2: decisões do owner sobre a IDXv (relatório do worker)

Worker: Claude Opus 5.5 (Orca, task_36aa8e12a673, dispatch ctx_3d43ce25524a, `claude-opus-5-5`). Base `bab9b70` (HEAD `ce7e65a`, só spec).

Restrições cumpridas:
- sem commit, sem push;
- sem edição de `ratchet.json`, `docs/reference/`, `AGENTS.md` ou kernels.

Brutos em `/tmp/idxv2/`. Máquina em AC durante todas as medições.

## 1. Resumo

| # | Item | Resultado |
|---|---|---|
| 1 | V9 `open_excl_ctx_s` (bloqueante nova) | `MetalEngine::open_with_context(ctx, pack)` novo; `open` = `MetalContext::new` + `open_with_context`, sem outra mudança. O `v9_bench` cronometra as duas etapas e grava em `metrics`: `V9.metal.open_excl_ctx_s`, `V9.metal.ctx_new_s` e `V9.metal.startup_s` (soma, informativa). A/A de código idêntico com 4 execuções N=7 em janelas de 1242–1347 MHz: medianas **0,03865 / 0,03951 / 0,03903 / 0,03964 s**. Proposta em `ratchet_pending/IDXv2.json`: best 0,038652, eps 0,000984 (amplitude do A/A, ≈2,5%), direção min. `bench_V9.json` regravado com a execução 4 (N=7, 1347 MHz). |
| 2 | V14 (d) novo/base | `bench/tools/ab_v14d.py` + teste `v14_paired_probe` em `v14_verify.rs`. No gate, o teto 1,35 passa a ser informativo (`criterion_d_ceiling_pass`, sem `ensure!`). Uso documentado no `TIDX-COMMON.md` (regra 4). |
| 3 | Demonstração base `08b9ffe` × HEAD | **PASS**: novo/base **0,981** (mediana dos ciclos) e **1,005** (razão das medianas); A/A **1,003**; N=8 por braço. A janela teve média de 1140 MHz e caiu a ~900 MHz no meio da série. |
| extra | Ajustes do juiz da IDXv (msg_b942c75b7240) | `k_index.rs` (só `mod tests`): o assert `pg_us < p1_us` foi para baixo de `check_cost` e roda só no teste `#[ignore]` de timing. `v14_verify.rs`: a razão pareada é descrita como "pareada no mesmo processo, ainda sensível a clock" (a frase "clock-independent" saiu). |

## 2. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/metal_engine.rs` | `open` virou 2 linhas: `MetalContext::new` e depois `open_with_context`. O corpo antigo foi para `pub fn open_with_context(ctx: MetalContext, pack)`; a única mudança é a ordem: `idxm_legacy_qsa_prefill()` (leitura de env) agora vem depois da criação do contexto. |
| `engine/crates/gpu/tests/v9_bench.rs` | `RunMeasurement` ganha `ctx_new_s` e `open_excl_ctx_s`; `startup_s` é a soma das duas (mesma região de antes). Novas métricas em `metrics`; impressão por execução e mediana. A `ratchet_pending/V9.json` não muda (a proposta vai em `IDXv2.json`). |
| `engine/crates/gpu/tests/idxv_startup.rs` | Novo modo `LLMH_IDXV_STARTUP_MODE=split` (mesma divisão do `v9_bench`); o modo `stages` também mede `open_with_context`. |
| `engine/crates/gpu/tests/v14_verify.rs` | O teto 1,35 fica informativo (nota no stdout, sem reprovar). JSON novo: `criterion_d_limit_informative`, `criterion_d_ceiling_pass` (substitui `criterion_d_pass`, que não tinha leitores no repo) e `criterion_d_blocking`. Teste novo `v14_paired_probe` (`#[ignore]`): abre o engine com `MetalEngine::open`, roda `prepare_verify`, `run_perf_sample` e `run_paired_ratio` em P3, imprime `V14_PAIRED_PROBE {json}` e grava em `LLMH_V14_PROBE_OUT`. Não escreve artefatos do repo e compila também contra commits antigos. Comentário do juiz aplicado. |
| `engine/crates/gpu/src/k_index.rs` (só testes) | O assert `pg_us < p1_us` foi para baixo de `if check_cost`. |
| `bench/tools/ab_v14d.py` (novo) | Ver §4. |
| `docs/tasks/_worker_specs/TIDX-COMMON.md` | Regra 4: um sub-item sobre a medição do V14 (d). |
| `docs/tasks/TASK-003-artifacts/bench_V9.json` | Regravado (N=7, janela de 1347 MHz). |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/IDXv2.json` (novo) | Proposta da linha `V9.metal.open_excl_ctx_s`. |

## 3. V9: `open` sem `MetalContext::new`

Comando, repetido 4 vezes:

```sh
lockf -k /tmp/llmh-pack.lock env LLMH_V9_REPETITIONS=7 cargo test --release -p gpu --test v9_bench -- --ignored --nocapture --test-threads=1
```

O script é `/tmp/idxv2/v9_runs.sh`; o clock foi amostrado por `gpufreq.py` durante cada execução. Logs: `/tmp/idxv2/v9/v9_run{1..4}.log`; JSONs: `bench_V9_run{1..4}.json`.

| Execução | MHz (média ativa) | `open_excl_ctx_s` | `ctx_new_s` | `startup_s` | RSS GB | decode tok/s |
|---|---|---|---|---|---|---|
| 1 | 1242 | 0,038652 | 0,022028 | 0,060585 | 0,2844 | 65,11 |
| 2 | 1298 | 0,039511 | 0,021635 | 0,061146 | 0,2828 | 65,88 |
| 3 | 1317 | 0,039031 | 0,022278 | 0,060824 | 0,2827 | 65,62 |
| 4 (regravado) | 1347 | 0,039636 | 0,022449 | 0,061550 | 0,2828 | 66,12 |
| bateria de gates | 1260 | 0,038757 | 0,021718 | 0,060406 | 0,2825 | 63,95 |

Por processo (execução 1):

```text
run 0: startup=1.024s (ctx=0.0282s open_excl_ctx=0.9954s)   <- 1º processo depois do rebuild (cache frio)
run 1: startup=0.057s (ctx=0.0229s open_excl_ctx=0.0342s)
run 2..6: open_excl_ctx 0.0372-0.0393 s
```

Achados:
- Nesta sessão, `MetalContext::new` levou ~22 ms, não os 38–56 ms da IDXv. O `open` sem contexto (~39 ms) passou a ser a maior parte do startup.
- O 1º processo de cada série sai em ~0,024 s (execuções 2–4) e os seguintes em ~0,039 s. É o mesmo padrão bimodal que a IDXv viu no `startup_s`, agora dentro do `open` (provavelmente estado de cache/memória deixado pelo processo anterior). A mediana de N=7 absorve esse efeito e o outlier de cache frio.
- `idxv_startup`, rodado uma vez em cada modo:
  - `split`: `ctx=0.0504 open_excl_ctx=0.0300`;
  - `stages`: `ctx=0.0220 gpu_pack=0.0029 cpu_pack=0.0019 open_after=0.0231 open_excl_ctx_after=0.0181`.

Proposta (`ratchet_pending/IDXv2.json`):
- best = 0,038652 (menor mediana do A/A);
- eps = 0,000984 (máx − mín das 4 medianas);
- `scope: machine`, `kind_class: perf`, direção min.

`ratchet.json` não foi editado.

## 4. V14 (d): `bench/tools/ab_v14d.py`

Uso (da raiz, em AC):

```sh
python3 bench/tools/ab_v14d.py --base <rev> [--cycles 4] [--work /tmp/idxv2/ab_v14d]
```

1. Extrai o base com `git archive` em `<work>/base_src`, sem mexer no repositório nem nos worktrees. Sobrepõe o `tests/v14_verify.rs` atual para que os dois braços usem o mesmo harness, e compila com `CARGO_TARGET_DIR=<work>/target_base`. O novo é compilado da árvore de trabalho (`engine/target`). Os binários são copiados para `<work>/bin/`: `v14_new`, `v14_base` e `v14_aa`, este uma cópia idêntica do novo para o A/A.
2. Roda a série inteira sob `lockf -k /tmp/llmh-pack.lock`, para que nenhum outro job de GPU entre na janela. Ordem: 1 aquecimento descartado e depois `--cycles` ciclos palindrômicos novo, base, aa, aa, base, novo, com um processo novo por amostra. A deriva linear se cancela nos três pares.
3. Durante a série, registra o clock (`gpufreq.py`, 100 ms, média ativa por amostra e da janela) e o `pmset -g batt/therm` antes e depois. Aborta se não estiver em AC.
4. Calcula, como razão principal, a mediana por ciclo de média(novo)/média(base); a razão das medianas por braço também vai para o JSON. O A/A é a mediana por ciclo de aa/novo. **PASS** se novo/base ≤ 1,01, |A/A − 1| ≤ 0,01 e N ≥ 5. Saída 0 PASS, 1 FAIL, 2 INVALID.

### Demonstração (base `08b9ffe` × árvore atual)

`/tmp/idxv2/ab_v14d/ab_v14d.json`, `runs/*.log`, `gpufreq.csv`:

```text
[ab_v14d] new/base=0.9806 (medians 1.0047) A/A=1.0029 N=8/arm window=1140 MHz 504s
[ab_v14d] arm medians: new=1.3121 base=1.3060 aa=1.2998
[ab_v14d] PASS (criterion: new/base <= 1.01 with |A/A - 1| <= 0.01, N >= 5 per arm, same window)
```

Razões por ciclo:
- novo/base: 0,984 / 1,015 / 0,950 / 0,977;
- A/A: 1,008 / 0,979 / 1,012 / 0,998.

O clock por amostra caiu de ~1370 MHz (ciclo 0) para ~875–1040 MHz (ciclo 2) e voltou a ~1170 MHz. O outlier do base no ciclo 2 (1,466, a 959 MHz) é o que puxa a razão por ciclo para 0,950; a razão das medianas, 1,005, é a mais conservadora. Resultado ≈ 1,00, como esperado: a IDXv não mexeu no caminho de verify/decode.

Limitações:
- A dispersão por ciclo (±3%) e o A/A por ciclo (até 2,1%) mostram que o critério de 1% depende da mediana sobre ciclos. Com clock instável, `--cycles 6` ou mais dá margem.
- O `pmset` do macOS 27 não registrou nível térmico (`No thermal warning level has been recorded`).

## 5. Gates

Bateria `/tmp/idxv2/gates.sh` (cópia da IDXv com `LLMH_V9_REPETITIONS=7` no `v9_bench`). Condições: AC, `lockf`, `--release`, `--test-threads=1`, todos os ajustes já aplicados. Status em `/tmp/idxv2/gates/status.txt`. **27/27 PASS**:

- identidade: `idxk_identity` (PIPE=1, PIPE=0, default, `IDXO_CHAIN=0`, `IDXP_DRAFT_CHAIN=0`), `idxk_legacy`, `idxj_identity`, `idxj_legacy`;
- IDXp e IDXo: `idxp_ident`, `idxp_discard`, `idxp_pipe_ab`, `idxo_event_probe`, `idxo_abort`;
- `workspace` (`cargo test --workspace`, 0 falhas) e `idxb_sparse`;
- prefill: `idxc_plan`, `v12_prefill`, `idxm_prefill`, `idxn_prefill_ab`;
- pack: `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `kindex_timing`, `idxg_long_mtp`.

Hashes:

| Teste | Esperado | Obtido |
|---|---|---|
| `idxk_spec_identity` (default, PIPE=0/1, `IDXO_CHAIN=0`, `IDXP_DRAFT_CHAIN=0`) | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` (5/5) |
| `idxk_spec_identity` legado | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| `idxj_verify_identity` legado | `f04a2a63e7bba900` | `f04a2a63e7bba900` |

### `v14_verify` na bateria

Janela de 1294 MHz durante o teste. A linha do (d):

```text
Crit(a)=true Crit(b)=true MTP=true Det=true Crit(d) ceiling (informative)=true; blocking (d) = bench/tools/ab_v14d.py
```

| Métrica | Valor |
|---|---|
| pareada | 1,3052 |
| não pareada | 1,4485 |
| `verify3_ms` | 22,94 |
| `decode1_ms` | 15,83 |

**Não regravei `bench_V14.json`/`compare_V14.json`**, mesmo com a janela ≥ 1,2 GHz: com esses números o ratchet reprova `V14.verify3_ms` (22,94 contra best 19,78; métrica de tempo absoluto, dependente de clock). O A/B pareado contra `08b9ffe` mostra que não há regressão de código. A decisão sobre o arquivo fica com o coordenador; a cópia está em `/tmp/idxv2/gate_artifacts/`.

### Artefatos

Os demais artefatos regravados pela bateria voltaram ao HEAD por `git show HEAD:<arquivo>`: `bench_V11b/V13b/V15`, `compare_*`, `ratchet_pending/V9/V11b/V13b/V14/V15`. Por quê:
- `v15_spec` rodou em 1169 MHz;
- os demais estão fora da minha posse.

### Ratchet

`python3 docs/tasks/_runner/ratchet.py check`, com o estado final:

```text
V9.metal.startup_s  best=0.0514095  now=0.0615497  REGRESSION   (informativa, decisão do owner)
V13b.mtp_draft_ms / V14.rollback_ms / V12.batch_vs_decode_state_over_mlx_floor  REGRESSION (informativas; arquivos do HEAD)
RATCHET OK
```

## 6. Desvios e pendências

1. **Owner:** promover `V9.metal.open_excl_ctx_s` (proposta em `ratchet_pending/IDXv2.json`) para o `ratchet.json`.
2. **Coordenador:** `bench_V14.json` não foi regravado (motivo em §5). Pode ser útil tornar `V14.verify3_ms`/`V14.decode1_ms` informativas, como já foi feito com a razão não pareada, pois o bloqueio do (d) agora é o `ab_v14d.py`.
3. A demonstração do `ab_v14d.py` rodou numa janela média de 1140 MHz (< 1,2 GHz); o critério novo/base não exige janela mínima, e o JSON registra `window_ge_1200mhz=false`. Para ter margem com clock instável, use mais ciclos.
4. O `gpu_mhz` dos JSONs da bateria é a média dos 180 s anteriores (convenção do `gates.sh` da IDXv), não a do próprio teste. Os valores do próprio teste estão neste relatório (`windows.txt` + `gfmean.py`). O `bench_V9.json` regravado (execução 4) tem `gpu_mhz: null`; o clock medido foi 1347 MHz.
