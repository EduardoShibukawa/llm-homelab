# ARQ2 — Divisão de `verify.rs` e `spec.rs` em módulos

Worker: Claude (claude-opus-5-5), task `task_4f2c474475b4`. Base de código: `daeec5c` (HEAD `6ddc50a` só acrescenta a spec). Janela exclusiva, sempre em AC. Sem commit, reset, checkout nem stash. Os brutos estão em `/tmp/arq2/`.

## Resumo

- Movimento mecânico: `gpu/src/verify.rs` (4.021 linhas) e `gpu/src/spec.rs` (4.312 linhas) viraram dois diretórios de módulos. A API pública (`crate::verify::*`, `crate::spec::*`) foi reexportada com os mesmos nomes e **nenhum chamador foi editado**.
- A fonte MSL saiu do Rust para `.metal` e é lida com `include_str!`. O texto é byte a byte o mesmo: hash concatenado igual e `combined_kernel_source()` idêntico em tempo de execução.
- G-build: 288 passed, 0 failed, 113 ignored, igual à base nos 96 binários. G-ident: hashes e saída greedy do servidor iguais. G-pack: 8/8 no checkpoint. O V15 (e) só reprovou numa janela de clock baixo e depois passou em A/B pareado. G-perf: `ab-v14d` PASS (new/base 0,9939, A/A 1,0034). O A/B de servidor não alcança A/A ≤ 1% nesta máquina; detalhes abaixo. Ratchet: OK.

## Arquivos

Apagados: `engine/crates/gpu/src/verify.rs` e `engine/crates/gpu/src/spec.rs`. Criados (só nos diretórios novos, dentro da posse):

| arquivo | linhas | conteúdo |
|---|---:|---|
| `verify/mod.rs` | 69 | `//!` original + mapa de módulos; `mod`; `pub use` da API |
| `verify/kernels.rs` | 353 | `KERNEL_*`, consts de fonte (`include_str!`), `idxo_chain_enabled`, `combined_kernel_source`, `pipeline_cache`, wrappers de dispatch |
| `verify/wide_qmv.metal` | 300 | texto de `WIDE_QMV_KERNEL_SOURCE` |
| `verify/verify.metal` | 1617 | texto de `KERNEL_SOURCE` |
| `verify/idxo.metal` | 14 | texto de `IDXO_KERNEL_SOURCE` |
| `verify/weights.rs` | 163 | `Verify{Hc,Gdn,Qsa,Ple,Moe}Weights` |
| `verify/state.rs` | 977 | `LayerStateRef`, `VerifyState`, `build`/`build_opts`/`plan_stats`/`idxp_outputs` |
| `verify/state/execute.rs` | 561 | continuação do `impl VerifyState`: `execute*`, `execute_chained`, rollback, perfis |
| `verify/result.rs` | 94 | `MIN/MAX_VERIFY_ROWS`, `VerifyResult`, `PendingVerify`, `unique_experts_per_layer`, `ple_prefix_histories` |
| `spec/mod.rs` | 60 | `//!` original + mapa; `mod`; `pub use` da API |
| `spec/math.rs` | 187 | aceitação exata, residual, marginal |
| `spec/policy.rs` | 316 | `VerifyStepOutcome`, `TokenPolicy`, `SamplerTokenPolicy` |
| `spec/depth.rs` | 258 | `DEFAULT/MAX_MTP_DEPTH`, `parse_mtp_depth`, `mtp_depth_from_env`, chaves IDXj/IDXl, `DepthController` |
| `spec/frspec.rs` | 741 | FRSpec (consts, bitmap canônico, resolução) |
| `spec/frspec.metal` | 178 | texto de `FRSPEC_KERNEL_SOURCE` |
| `spec/fast_mtp.rs` | 900 | consts/chaves IDXm/IDXp, `SeedBatch`, `InFlightDraft`, `FrspecState`, `PlanPair`, `FastMtp`, `IdxpChainBufs`, `FastMtp::build` + acessores, `req_*` |
| `spec/fast_mtp/idxp.metal` | 39 | texto de `IDXP_KERNEL_SOURCE` |
| `spec/fast_mtp/idxm_seed.metal` | 50 | texto de `IDXM_SEED_KERNEL_SOURCE` |
| `spec/fast_mtp/seed.rs` | 280 | `seed_row`, `dispatch_shifted_rms_norm_rows`, `seed_history_rows/batched` |
| `spec/fast_mtp/draft.rs` | 478 | `update_history_batch`, `history_and_draft_*`, drafts encadeados, `draft_one_logits` |
| `spec/engine.rs` | 611 | `overlap_enabled`, `SpecLmEngine`, `MtpHistoryPolicy`, `SpecStats`, `SpecMetalEngine` (open, ajustes, `LmEngine`) |
| `spec/engine/step.rs` | 399 | `impl SpecLmEngine for SpecMetalEngine` (`spec_step`) |

Cada `.rs` novo abre com um `//!` dizendo a camada (ADR 006), a responsabilidade, quem pode depender dele e o teste de paridade.

### Arquivos acima de ~800 linhas

- `verify/state.rs` (977): `VerifyState::build_opts` é uma única função de 835 linhas. Ela só se divide mudando código, o que não é movimento mecânico.
- `spec/fast_mtp.rs` (900): `FastMtp::build` sozinho tem 528 linhas, e as definições de struct (`FastMtp`, `SeedBatch`, `IdxpChainBufs`, `FrspecState`) ficam junto da montagem para não abrir campos a mais.
- `verify/verify.metal` (1617): é MSL, não Rust. É uma única translation unit cuja ordem é semântica (AGENTS do crate, item 3), então não foi dividida.

### Desvios da lista da spec (estrutura)

1. Além dos arquivos listados, criei três submódulos filhos (`verify/state/execute.rs`, `spec/fast_mtp/{seed,draft}.rs`, `spec/engine/step.rs`). O motivo é o alvo de ~800 linhas. Como filhos, eles continuam o mesmo `impl` e enxergam os campos privados do pai sem precisar de `pub(super)`.
2. Os `.metal` ficam em `src/verify/` e `src/spec/`, e não em `engine/crates/gpu/kernels/`. O motivo é a posse: só tenho `verify.rs`, `spec.rs` e os diretórios novos. Os placeholders `kernels/verify.metal` e `kernels/spec.metal` (1 linha cada) não foram tocados. Movê-los para `kernels/` é um follow-up de posse do coordenador.
3. **Visibilidade (só ampliação, nunca comportamento).** Itens usados entre módulos irmãos ganharam `pub(super)`. Os métodos de `fast_mtp/draft.rs` chamados por `engine` ganharam `pub(in crate::spec)`. Nada virou `pub`; a API pública é exatamente a de antes. Lista completa:
   - `spec/depth.rs`: fn `adaptive_depth_enabled`
   - `spec/fast_mtp/draft.rs` (`pub(in crate::spec)`): `update_history_batch`, `history_and_draft_greedy_chained`, `history_and_draft_greedy_commit`, `finish_draft_greedy`, `precommit_chained_draft`, `finish_chained_draft`, `draft_one_logits`
   - `spec/fast_mtp/seed.rs`: `seed_history_rows`, `seed_history_batched`
   - `spec/fast_mtp.rs`: fn `idxp_draft_chain_enabled`, `idxm_mtp_seed_plan`; struct `InFlightDraft` (+ campos `buffer`, `new_len`, `k`); struct `FastMtp` (+ campos `cache`, `draft_tokens`); métodos `build`, `frspec_vocab`, `cache_len`, `reset`, `set_pos_offset`, `window_rows`, `make_room`, `truncate_history`
   - `spec/frspec.rs`: `KERNEL_FRSPEC_LM_HEAD_Q8`, `KERNEL_FRSPEC_ARGMAX_FINAL`, `FRSPEC_KERNEL_SOURCE`, fn `resolve_frspec_ids`
   - `verify/kernels.rs`: `dispatch_qmv_wide`, `dispatch_dense_gemv_bn1`, `dispatch_hc_read`
   - `verify/weights.rs`: as 5 structs `Verify*Weights`, todos os campos e os `open`
4. **Testes unitários:** cada um foi para o módulo que testa, com o corpo inalterado. Só o caminho mudou: `spec::tests::X` → `spec::{depth,math,policy,frspec}::tests::X` e `verify::tests::X` → `verify::{kernels,result}::tests::X`. A contagem é a mesma (diff de nomes em `/tmp/arq2/{base,new}-test.names`).
5. **`spec/mod.rs`** tem duas linhas `#[cfg(doc)] use …` (`MetalEngine`, `FastMtp`). Elas só existem para que os links intra-doc do `//!` original continuem resolvendo como na base. Não entram no build.
6. **Chamadores alterados:** nenhum. `lib.rs` continua com `pub mod verify; pub mod spec; pub use spec::{…}`.

## Prova de movimento mecânico

**Cobertura de linhas** (`/tmp/arq2/coverage.txt`). Comparei o multiconjunto das linhas não vazias do original com o dos arquivos novos. Ficaram de fora dos dois lados: `//!`, `use`/`mod` e os prefixos `pub(super) `/`pub(in …) `; os `include_str!` foram reexpandidos. Resultado: nenhuma linha original faltando. As únicas linhas a mais são os embrulhos inevitáveis:

```text
== verify: orig 3703 lines, new 3708 lines
  only in orig: {}
  only in new : {'}': 2, '#[cfg(test)]': 1, 'mod tests {': 1, 'impl VerifyState {': 1}
== spec: orig 4031 lines, new 4044 lines
  only in orig: {}
  only in new : {'}': 5, '#[cfg(test)]': 3, 'mod tests {': 3, 'impl FastMtp {': 2}
```

Os arquivos foram gerados por script (`/tmp/arq2/split.py`), que fatia o original por intervalos de linha contíguos e confere as âncoras com `assert`. Os `use` foram podados pelas sugestões do próprio `rustc` (`/tmp/arq2/prune.py`). Build final: zero warning nos arquivos novos.

**MSL byte a byte** (`/tmp/arq2/msl-hash.txt`, sha256):

```text
WIDE_QMV_KERNEL_SOURCE      11388B old=8271019eeb5c3514 new=8271019eeb5c3514 IGUAL
KERNEL_SOURCE               65836B old=ea47536cdd2d47e6 new=ea47536cdd2d47e6 IGUAL
IDXO_KERNEL_SOURCE            445B old=18f429c18aba747e new=18f429c18aba747e IGUAL
IDXP_KERNEL_SOURCE           1402B old=adbed02200f9419f new=adbed02200f9419f IGUAL
IDXM_SEED_KERNEL_SOURCE      1901B old=1516431082890353 new=1516431082890353 IGUAL
FRSPEC_KERNEL_SOURCE         6594B old=7c0ca5ec08b101bd new=7c0ca5ec08b101bd IGUAL
CONCATENADO                 87566B old=9dd4b01ee29cb60fa868c7fa931dcda1b7e68e526a1447e624b99b6545664d99 new=9dd4b01e…4d99 IGUAL
```

Em tempo de execução, um binário externo (`/tmp/arq2/srchash`) linkado contra cada árvore imprime `gpu::verify::combined_kernel_source()`:

```text
base: combined_kernel_source len=281055 fnv1a64=249855c6a542a60e
new : combined_kernel_source len=281055 fnv1a64=249855c6a542a60e
```

**`git diff --stat`** (`/tmp/arq2/git-diff-stat.txt`, com os arquivos novos marcados intent-to-add só para o stat; o índice foi restaurado em seguida). Saem 8.333 linhas, entram 8.645. O excedente é formado pelos `//!` novos (~10 linhas por arquivo), pelos blocos `use` repetidos em cada arquivo e pelos embrulhos acima.

## Gates

### G-build: `make test`

```text
base (git archive daeec5c, mesmo comando): binaries 96 passed 288 failed 0 ignored 113
new  (make test):                          binaries 96 passed 288 failed 0 ignored 113
```

O `pmset` gravado indica AC nas duas rodadas (`/tmp/arq2/{base,new}-test.pmset`).

### G-ident

`make gate TEST=idxj_verify_identity` e `make gate TEST=idxk_spec_identity`, nos modos padrão e legado (`LLMH_IDXM_LEGACY_QSA=1`), saída em `/tmp/arq2/ident.log`:

| teste | esperado | obtido |
|---|---|---|
| `idxj_verify_identity` padrão | `f33bb1fa13d4e76b` | `total=f33bb1fa13d4e76b` |
| `idxj_verify_identity` legado | `b95de5c0ea1713b7` | `total=b95de5c0ea1713b7` |
| `idxk_spec_identity` padrão | `f3fdf74321a79fb7` | PASS (o teste faz `ensure!` contra `EXPECTED_IDENTITY_TOTAL`) |
| `idxk_spec_identity` legado | `78efbe36f8e3ef38` | PASS (`ensure!` contra `EXPECTED_IDENTITY_TOTAL_PRE_IDXM`, chunk 2048) |

Saída greedy do servidor (`/tmp/arq2/greedy_ident.py`, que reusa `start_server`/`wait_health`/`stop_process_group` do runner). Servidor novo por braço, `decode_1k.txt`, temperatura 0, thinking off, 128 tokens. Saídas em `/tmp/arq2/gident/`.

```text
depth=0 tokens base=128 new=128 text_equal=True -> IGUAL
depth=2 tokens base=128 new=128 text_equal=True -> IGUAL
G-ident greedy: PASS
```

### G-pack: `make gates-pack` (uma vez), `/tmp/arq2/gates-pack.log`

| gate | resultado | evidência |
|---|---|---|
| `idxb_sparse` | PASS | `rel_l2=3.633e-3`; pooling `3.987e-6` (iguais ao checkpoint) |
| `idxc_plan` | PASS | unfused `rel_l2=0`, `bit_diffs=0`; fused `2.865e-7`; 946 dispatches (iguais) |
| `v9_e2e` | PASS | |
| `v11b_fused` | PASS | `B_eff=187.61 GB/s`; `parity_ok=true`, `bit_identical=true`, `topk_exact=true` |
| `v13b_mtp` | PASS | draft mediano `2.293 ms` |
| `v14_verify` | PASS | Crit(a)/(b) com `bit_diffs=0` em todos os casos; MTP/Det true; pareado `1.3837x` (teto informativo) |
| `v15_spec` | **FAIL na receita** | (a)–(d) true; (e) `85.25 tok/s < 96` com AR `57.28 tok/s` |
| `idxg_long_mtp` | PASS | 4/4, `e1b_pass=true` |

O V15 (e) repete o padrão já registrado na ARQ0c para a base: throughput dependente do clock nesta janela. O AR, que esta fatia não altera, também caiu (57 contra ~65 tok/s). Para separar código de janela, rodei o gate longo do V15 alternado base/novo/novo/base logo em seguida (`/tmp/arq2/v15pair.log`):

```text
V15 base (e) spec=106.36 tok/s vs AR=65.57 -> true   V15 gate: PASS
V15 new  (e) spec=105.80 tok/s vs AR=66.25 -> true   V15 gate: PASS
V15 new  (e) spec=103.67 tok/s vs AR=65.49 -> true   V15 gate: PASS
V15 base (e) spec=103.47 tok/s vs AR=65.47 -> true   V15 gate: PASS
```

A média do novo dividida pela média da base dá 0,998. O V15 passa nos dois braços, logo não há regressão de código.

Artefatos: `gates-pack` sobrescreveu 12 arquivos em `docs/tasks/TASK-003-artifacts/` e o par V15 sobrescreveu mais 3, todos fora da posse. Cópias em `/tmp/arq2/artifacts-gates-pack/` e `/tmp/arq2/artifacts-v15pair/`. Os rastreados foram restaurados byte a byte de HEAD (`git show HEAD:<f> > <f>`). Nenhum `bench_V*.json` foi regravado e o `git status` final mostra só a fatia.

### G-perf

**`make ab-v14d REF_BASE=daeec5c`** (verify r=3 / decode, palíndromo com A/A, `/tmp/arq2/ab_v14d/ab_v14d.json`):

```text
[ab_v14d] new/base=0.9939 (medians 0.9947) A/A=1.0034 N=8/arm window=1174 MHz 510s
[ab_v14d] PASS (criterion: new/base <= 1.01 with |A/A - 1| <= 0.01, N >= 5 per arm, same window)
```

**A/B de servidor 1K/8K, N=5 por braço, ABBA, servidores novos.** O braço "novo" não pode ser ref git, porque não há commit nesta fatia. O wrapper `/tmp/arq2/ab_worktree.py` chama `arq0c.recipe_ab` sem alteração e só troca a extração do braço novo: `git archive HEAD` mais a cópia de trabalho de `engine/crates/gpu/src`, com `diff -rq` conferido. O A/A usa a própria receita: `make ab REF_BASE=daeec5c REF_NEW=daeec5c`.

| rodada | clock (MHz) | A/A 1K | A/A 8K | A/B 1K | A/B 8K |
|---|---|---|---|---|---|
| 1 (`/tmp/arq2/{aa,ab}`) | 810–1030 | 0,9713 | 1,0274 | 0,8674 | 1,1219 |
| 2 (`/tmp/arq2/{aa2,ab2}`) | 1065–1239 | 1,0491 | 1,0157 | **1,0291** | **1,0340** |

**Achado:** o A/A de servidor não fica ≤ 1% nesta máquina hoje. Cada amostra de decode tem dispersão de cerca de ±8% (por exemplo, base 1K com 83,0 a 103,4 tok/s na rodada 2). Por isso o A/B de servidor é **inconclusivo pelo critério formal**. Mesmo assim:

- na rodada 2, com clock estável, o novo ficou ≥ base nos dois contextos;
- na rodada 1, as razões têm sinais opostos (ruído);
- o `ab-v14d`, que tem A/A válido, dá PASS;
- o V15 pareado dá 0,998.

Não há evidência de regressão. Pela natureza da mudança, não se espera diferença: o MSL é idêntico, os planos são os mesmos e as funções não mudaram, só o arquivo em que estão. Fica a critério do coordenador repetir o A/B de servidor numa janela ≥ 1,2 GHz estável.

### Ratchet: `make ratchet`

```text
V15.spec.decode_tok_s_off  best[05f31e0b530b]=98.901  now=112.443  improved
...
RATCHET OK
```

O ratchet roda sobre os artefatos de HEAD, já restaurados. `ratchet.json` não foi editado.

## Bugs ou achados de código

Nenhum bug encontrado. Ficam como referências desatualizadas, fora da posse, para o coordenador:

- `engine/crates/gpu/AGENTS.md` cita `verify.rs:3688`–`:3691` para "sem atômicas".
- `lib.rs:41` diz "Kernels Metal ficam em `engine/crates/gpu/kernels/<mesmo nome>.metal`", mas o MSL de verify/spec agora está em `src/verify/*.metal` e `src/spec/**/*.metal` (desvio 2).
- `ARCHITECTURE.md`/codemap, se citarem linhas de `verify.rs`/`spec.rs`, também ficaram desatualizados.

## Pendências

- Integração e commit pelo coordenador. Os arquivos novos estão como untracked: `engine/crates/gpu/src/{verify,spec}/`.
- Opcional: repetir o A/B de servidor numa janela com A/A ≤ 1%.
- Opcional, com posse: mover os `.metal` para `engine/crates/gpu/kernels/` e atualizar as referências de linha listadas acima.
