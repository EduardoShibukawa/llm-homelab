# JUDGE — IDXv2

## Escopo e método

Auditoria somente leitura da cópia `/tmp/tidx-judge-v2` (tag `judge-IDXv2`), do diff pedido e dos brutos em `/tmp/idxv2/`. Usei `git diff`/`git show`, leituras pontuais e Python padrão sobre JSON/CSV. **Não usei GPU, Cargo, binários de benchmark ou qualquer medição nova.**

## 1. Código — CONFIRMADO

Comando verificado:

```text
git -C /Users/shibuka/Projetos/llm-homelab diff judge-IDXv judge-IDXv2 -- engine/crates/gpu/src
```

Esse diff toca somente dois arquivos:

- `engine/crates/gpu/src/metal_engine.rs`: `MetalEngine::open` está literalmente em `:330-333` como `MetalContext::new()` seguido de `Self::open_with_context(ctx, pack)`; o restante do corpo anterior está em `open_with_context` (`:339`). Não há outro ramo, cálculo ou_fast-path no `open`.
- A única diferença de ordem é a leitura de `LLMH_IDXM_LEGACY_QSA` (`idxm_legacy_qsa_prefill()`), que passou a ocorrer depois da criação do contexto. Ela está **declarada** em `docs/tasks/_worker_reports/IDXv2.md`, §2, e não altera o valor/branch sob uso normal; portanto não há mudança de comportamento não declarada.

`engine/crates/gpu/src/k_index.rs` também só muda dentro de `mod tests` (`:996`):

- o teste normal chama `run_bench_indexer_and_sparse_8192(false)` (`:1036`);
- o teste de timing `#[ignore]` chama `...(true)` (`:1047`);
- o assert `pg_us < p1_us` está agora dentro de `if check_cost` (`:1285-1292`).

Logo, o assert de custo só roda no timing ignorado, como exigido.

## 2. V9 — CONFIRMADO

Recalculei as medianas diretamente dos sete `runs` de cada JSON bruto em `/tmp/idxv2/v9/bench_V9_run{1..4}.json`:

| Execução | N | mediana `open_excl_ctx_s` | mediana `ctx_new_s` | mediana `startup_s` |
|---|---:|---:|---:|---:|
| run 1 | 7 | 0,038651875 s | 0,022027583 s | 0,060585 s |
| run 2 | 7 | 0,039511250 s | 0,021635042 s | 0,061146292 s |
| run 3 | 7 | 0,039030500 s | 0,022277792 s | 0,060824375 s |
| run 4 | 7 | 0,039635833 s | 0,022448541 s | 0,061549666 s |

Isso corresponde exatamente às medianas declaradas **0,03865 / 0,03951 / 0,03903 / 0,03964 s**. A diferença entre mínimo e máximo é `0,039635833 - 0,038651875 = 0,000983958 s`, arredondada corretamente para `0,000984`.

`docs/tasks/TASK-003-artifacts/ratchet_pending/IDXv2.json` contém:

```text
name = V9.metal.open_excl_ctx_s
direction = min
best = 0.038651875
eps = 0.000984
```

`docs/tasks/TASK-003-artifacts/bench_V9.json` é byte-a-byte/estruturalmente igual a `/tmp/idxv2/v9/bench_V9_run4.json` e contém em `metrics`:

```text
V9.metal.open_excl_ctx_s = 0.039635833
V9.metal.ctx_new_s      = 0.022448541
V9.metal.startup_s      = 0.061549666
```

O clock da run 4 é compatível com ~1347 MHz: recalculando de `/tmp/idxv2/v9/gf_1797561002.csv` na janela da run 4, a média ponderada por atividade (`active_pct > 30`) deu **1346,3 MHz**, e o `gfmean.py` fornecido deu **1346,8 MHz**. As quatro janelas recalculadas foram aproximadamente 1243,1 / 1299,2 / 1319,2 / 1346,3 MHz, coerentes com as 1242 / 1298 / 1317 / 1347 MHz do relatório.

Ressalva de rastreabilidade: o próprio `bench_V9.json` mantém `"gpu_mhz": null`; o ~1347 MHz está demonstrado pelo CSV/relatório, não gravado nesse campo do artefato.

## 3. `bench/tools/ab_v14d.py` e demo — CONFIRMADO

O script cumpre os requisitos estruturais:

- `prepare` (`:84-110`) extrai o base por `git archive` para `<work>/base_src` e sobrepõe apenas o harness `v14_verify.rs`; `build_test_exe` (`:60-67`) passa `CARGO_TARGET_DIR=<work>/target_base` ao braço base;
- `run_series` (`:151-191`) usa a ordem por ciclo `new, base, aa, aa, base, new` (`:167`), um processo novo por amostra, warmup descartado, `lockf`, `gpufreq.py` e `pmset -g batt/therm` antes/depois;
- `summarize` (`:194-234`) calcula por ciclo `média(new)/média(base)` e `média(aa)/média(new)`, depois a mediana dos ciclos; o gate é `new/base <= 1.01`, `abs(A/A-1) <= 0.01`, `N >= 5` (`:47-49`, `:208-214`);
- `main` recusa `2 * cycles < 5` (`:245-246`), portanto cada braço tem pelo menos N=5.

Nos brutos, `/tmp/idxv2/ab_v14d/manifest.json` identifica base `08b9ffe364072e2a4b6263de277de44633ccdaea`; `/tmp/idxv2/ab_v14d/base_src/.ab_v14d_rev` traz o mesmo commit. Os binários `v14_new` e `v14_aa` têm SHA-256 idêntico `404849a7fa4caf9e94fc1e4c9320dbbe74495d8cdd67e39483ec3ce6952e1857`, enquanto `v14_base` tem `f926a2182ef68eecef510c65b27a22cb1b0eb36dea8f56882558aa2d671214a6`, confirmando controle A/A idêntico.

`/tmp/idxv2/ab_v14d/ab_v14d.json` registra:

```text
new_over_base                 = 0.9806138917607061  (~0.981)
new_over_base_of_medians      = 1.0047043342522661  (~1.005)
aa_new_copy_over_new          = 1.0028517970042987  (~1.003)
aa_of_medians                 = 0.9906146640561386
n_per_arm                     = 8
cycles                        = 4
window_gpu_mhz_active_mean    = 1139.6981521535995  (~1140 MHz)
window_s                      = 504.10667724609374
pass                          = true
```

Refiz o cálculo do zero com Python sobre os 24 valores brutos: reproduzi exatamente as quatro razões por ciclo `0.984184609482 / 1.015346431064 / 0.950134170452 / 0.977043174039`, a mediana **0.9806138917607061**, a razão das medianas **1.0047043342522661**, e o A/A **1.0028517970042987**. Portanto **o cálculo do script está correto para o critério**: o estimador primário de razões por ciclo é uma redução válida e drift-cancelada do ABBA; a razão das medianas, reportada separadamente, também satisfaz 1,01. O A/A satisfaz 1% tanto pelo estimador primário quanto pelo estimador por medianas.

Cautela de proveniência, sem efeito numérico: o manifesto registra `head_rev=ce7e65a...` e `new_tree_dirty_engine=true`, pois o worker ainda não tinha commitado. O binário foi compilado da árvore com o patch; o `metal_engine.rs` já tinha mtime anterior ao binário. A edição final posterior em `v14_verify.rs` foi textual/comentário (“still clock-sensitive”), sem alterar o harness medido. Assim, a demo representa o patch, mas não há hash do source diff sujo vinculando binariamente o binário ao commit final `7353043`.

Também é factual que a janela da demo teve **1139,7 MHz**, abaixo de 1,2 GHz; o requisito do V14 (d) exige registrar clock, mas não impõe piso de clock, ao contrário do V9.

## 4. `v14_verify.rs` — CONFIRMADO

Em `engine/crates/gpu/tests/v14_verify.rs`:

- `VERIFY3_OVER_DECODE1_LIMIT = 1.35` (`:21`);
- o comentário do critério (d) diz **“still clock-sensitive”** (`:29`);
- `crit_d_ceiling_ok` apenas compara o valor ao teto (`:1123`);
- o JSON registra `criterion_d_limit_informative: true` e `criterion_d_ceiling_pass` (`:1212-1217`);
- os `ensure!` finais (`:1281-1284`) cobrem (a), (b), MTP e determinismo, **não** o teto 1,35; acima do teto o código apenas imprime uma nota informativa (`:1285-1289`).

Logo, 1,35 é informativo e não reprova, como pedido.

## 5. Hashes e bateria 27/27 — CONFIRMADO

`/tmp/idxv2/gates/status.txt` tem **27 entradas `PASS`, 0 `FAIL`** e termina em `ALL DONE`.

Os hashes pedidos estão nos logs da própria bateria:

- `f3fdf74321a79fb7`: `/tmp/idxv2/gates/idxk_identity.log:57` e também os logs `_pOff`, `_pipe1`, `_pipe0`, `_off` (5/5);
- `56e71f8c2d52a7a1`: `/tmp/idxv2/gates/idxk_legacy.log:57`;
- `f33bb1fa13d4e76b`: `/tmp/idxv2/gates/idxj_identity.log:63`.

## Achados por severidade

### Bloqueante

Nenhum.

### Maior

Nenhum.

### Baixo / rastreabilidade

1. `bench_V9.json` deixa `gpu_mhz: null`; o clock ~1347 MHz só é recuperável pelo CSV bruto e pelo relatório. O número central foi confirmado independentemente.
2. A demo V14 usou uma árvore engine suja sobre `ce7e65a`, como esperado no fluxo sem commit; não há hash explícito do diff que ligue o binário ao commit final. Isso não altera os resultados nem o cálculo e não configura número central divergente.

### Informativo

1. A leitura do env `LLMH_IDXM_LEGACY_QSA` foi deslocada para depois de `MetalContext::new`; a mudança está declarada e não muda o resultado normal de `open`.
2. A demo V14 rodou a ~1140 MHz. O gate V14 (d) não exige janela mínima; a variabilidade de clock está refletida no A/A e coberta pelo critério de 1%.

## Conclusão

Os números centrais conferem, não há mudança de comportamento não declarada em `MetalEngine::open`, e o cálculo do critério de `ab_v14d.py` foi reproduzido corretamente a partir dos brutos. Nenhuma condição de reprovação indicada foi acionada.

VERDICT: PASS
