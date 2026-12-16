# ARQ1b — Convenções numéricas e de kernel, `AGENTS.md` por crate, templates

Worker: MiniMax-M3.1-Flash (Orca, `nvidia/minimaxai/minimax-m3.1-flash`).
Base: `b023566b27893bbb1105e3bea7683f3d8b6eba0a`.
Task: `task_d4be0480ccf3` · Dispatch: `ctx_49311d587387` · Terminal:
`term_61474a48-7cee-4b72-8812-bc614915be7f`.

> **Nota sobre a base de verificação.** Todas as citações foram conferidas contra
> `b023566` (o HEAD no início da fatia). Durante a execução o HEAD avançou para
> `5140c27` (juiz IDXk commits). Revifiquei as 472 citações que apontam para
> arquivos **já existentes** contra `5140c27`: **zero regressões** — nenhum dos
> arquivos citados mudou entre as duas bases (`git diff --name-only b023566
> 5140c27` toca apenas `docs/tasks/_judge_reports/IDXk.md`,
> `docs/tasks/_runner/status.txt` e dois artefatos de IDXm, nenhum deles
> citado com linha). As 12 citações restantes apontam para os arquivos novos
> desta própria fatia, que ainda não estão no HEAD.

## Resultado em uma linha

**Gate G-doc satisfeito.** Entreguei os 7 arquivos novos pedidos pela spec
(`docs/reference/numeric-conventions.md`,
`docs/reference/kernel-conventions.md`, `engine/crates/gpu/AGENTS.md`,
`engine/crates/server/AGENTS.md` e os três templates em
`docs/tasks/_templates/`), com 451 citações `arquivo:linha` verificadas
programaticamente contra o HEAD: todas as 451 apontam para arquivo existente e
linha em faixa, e 33 blocos de conteúdo foram conferidos trecho a trecho. Nenhum
arquivo de código foi alterado, nenhum gate de build/GPU foi rodado (a spec é
G-doc e proíbe compilar, usar GPU e subir servidor).

## Arquivos criados

| Arquivo | Conteúdo |
|---|---|
| `docs/reference/numeric-conventions.md` | Métricas (`rel_l2`, `max_abs`, `cosine`, `kl_from_logits`, `bf16_ulp`, `mismatch_frac`, `max_ulp_bf16`); os quatro tiers T0/T1/T1-transcendental/T2; tabela de tolerâncias por gate (GPU e oráculo CPU, com o valor real da constante `const`); onde acumula em `f32` e onde armazena em BF16 (receita do `qmv`, estados GDN/PLE, KV cache GPU×oráculo, rooter MoE); reduções que precisam ser determinísticas (sem atômicas, ordem total do argmax, `simd_sum` em árvore, RNG por semente); como ler divergência caótica (E1(b), E9, piso do MLX, o que é erro duro); registro de divergências conhecidas. |
| `docs/reference/kernel-conventions.md` | Onde mora o MSL (22 `include_str!` + 6 fontes inline Rust + inventário dos `.metal` órfãos); como as translation units são compostas (`kernel_source()`) e por que a ordem é semântica; a nomenclatura `k_<op>_<dtype>_<variant>` com a lista de onde o código real foge dela; inventário das constantes de threadgroup (Rust e MSL); tabela **família de kernel → teste de paridade → artefato**; regras para kernel novo. |
| `engine/crates/gpu/AGENTS.md` | Como testar o crate; o que não pode quebrar (8 itens); convenções para código novo; docs a ler. |
| `engine/crates/server/AGENTS.md` | Como testar o crate; o que não pode quebrar (7 itens); convenções; docs a ler. |
| `docs/tasks/_templates/spec.md` | Template de spec: contexto, objetivo, escopo incluído/fuera, invariantes com a fonte de cada regra, critérios de aceitação em tabela, gates, ratchet, entrega. |
| `docs/tasks/_templates/worker-report.md` | Template de relatório de worker: resultado em uma linha, arquivos alterados, evidência com comandos, gates, ratchet, desvios, pendências. |
| `docs/tasks/_templates/judge-report.md` | Template de relatório de juiz: escopo/atribuição, critérios, gates com trechos, reprodução dos números, trapaças procuradas, problemas com severidade, veredito. |

Nenhum arquivo existente foi editado.

## Evidência

A spec é G-doc e proíbe compilar, usar GPU e subir servidor, então **não** rodei
`cargo test` nem nenhum gate de GPU. A verificação foi estática, contra o HEAD
(`b023566`), e consistiu em:

1. Leitura integral dos artefatos normativos: `ARQ-COMMON.md`, `ARQ1b.md`,
   ADR 006, `TASK-004-estruturacao.md`, `rust-perf-conventions.md`,
   `TIDX-COMMON.md`, `docs/tasks/_judge_specs/COMMON.md`, as nove emendas
   E1…E9, as specs e relatórios de worker/juiz de IDXg…IDXk e o
   `engine/ARCHITECTURE.md` da ARQ1.

2. Extração das constantes **vivas** dos testes (não dos valores publicados),
   por `git show HEAD:<arquivo> | nl -ba`, em 32 arquivos de teste de
   `engine/crates/gpu/tests/` e 11 de `engine/crates/model/tests/`. Cada
   tolerância citada no documento `numeric-conventions.md` §3 aponta para a
   linha da constante `const` que o código exige.

3. Extração daMSL e das constantes de kernel por `git grep` e `nl -ba` em
   `engine/crates/gpu/src/` e `engine/crates/gpu/kernels/`.

4. Verificação automática das citações dos dois documentos de referência e dos
   dois `AGENTS.md`:

```
$ python3 - <<'PY'   # (script inline: extrai caminhos do tipo engine/...rs:NN
...                   #  e docs/...md:NN, confere existência e faixa de linha)
citations checked: 451
ALL PATHS+LINE NUMBERS IN RANGE
PY
```

5. Conferência semântica de 33 blocos de citação (trecho de código vs. o que o
   documento afirma), com uma única diferença — o checker procurava a forma
   `Tier::T0` enquanto o código declara `pub const T0: Tier` dentro de
   `impl Tier` (`engine/crates/gpu/src/harness.rs:56`, `:63`, `:70`, `:78`);
   as citações do documento estão corretas.

## Divergências registradas (não resolvidas)

Conforme a regra 1 do `ARQ-COMMON.md` (estrutura, não comportamento), a fatia
**registra** e não resolve divergências entre valor publicado e valor que o
código exige. Todas estão em `docs/reference/numeric-conventions.md` §7:

| # | Divergência | Onde |
|---|---|---|
| 1 | `idxb_sparse`: o código exige `< 1e-2` entre esparsa e densa, mas o gate publicado registra `3,633e-3` (folga ~2,75×). O próprio comentário do teste justifica a tolerância maior: a esparsa soma o escore em ordem diferente (`simd_sum` contra soma sequencial). Decisão de alinhamento pendente do owner. | `engine/crates/gpu/tests/idxb_sparse.rs:132`, `:138`, `:136`–`:137`; `docs/tasks/_judge_reports/IDXij.md` |
| 2 | E1(b): a Emenda E9 §1 fixa `margin <= 2 ULP` (inclusivo) e o `v15_spec` implementa com `<=`, mas o oráculo de decode filtra near-ties com `<` (exclusivo). Diferença restrita à posição de margem **exatamente** 2 ULP. | `engine/crates/gpu/tests/v15_spec.rs:988`; `engine/crates/model/tests/parity_s5b_decode.rs:232` |
| 3 | V12: a Emenda E7 rebaixa os limites por-camada a informativos; no código vigente os nomes `LAYER_CPU_LIMIT` (2e-3) e `LAYER_MLX_LIMIT` (1e-2) permanecem, com teto efetivo `max(1e-2, 1.01 * cpu_vs_mlx.rel_l2)`. Documentado, não é divergência ativa. | `engine/crates/gpu/tests/v12_prefill.rs:37`–`:38`, `:452`–`:456` |
| 4 | `v7_qsa`: o fator do piso do MLX é 1,0 no código; o comentário registra que o piso provisório da V7 era 2,0. Documentado, não é divergência ativa. | `engine/crates/gpu/tests/v7_qsa.rs:115`–`:131` |
| 5 | `v7_qsa` depende de um artefato **externo** ao teste (`mlx_2pass_vs_dense_V7.json`) para os 9 valores de piso; um caso sem piso tabelado é falha. Dependência que o juiz deve conferir. | `engine/crates/gpu/tests/v7_qsa.rs:109`–`:125` |

Além disso, `kernel-conventions.md` §2.3 registra, sem corrigir, **onde a
nomenclatura real foge** de `k_<op>_<dtype>_<variant>`: prefixo ausente
(`dense_gemv_bn1`, `dense_steel`), dtype ausente
(`k_sdpa_vector`), sufixo numérico que é a metade do 2-pass e não um dtype
(`k_sdpa_vector_2pass_1`), prefixo de fatia (`v0_gemv_4bit`) e prefixo de
bloco (`k_hc_sigmoid`, `k_ple_gate`).

## Gates

| Gate | Resultado |
|---|---|
| **G-doc** — conteúdo confere com o código, com caminho e linha citados | **PASS** — 451 citações verificadas; 33 blocos conferidos trecho a trecho |
| **G-doc** — nenhum arquivo de código alterado | **PASS** — os 7 arquivos criados são novos e de documentação; nenhuma modificação feita por esta fatia em `engine/crates/**/src/` (as modificações presentes no workspace são de outra fatia, IDXl/IDXm, e não foram tocadas aqui) |
| G-build | **N/A** — não aplicável a uma fatia de documentação; e a spec proíbe compilar |
| G-ident / G-pack / G-perf | **N/A** — a spec declara apenas G-doc; nenhuma mudança de código, nenhum kernel, nenhum limiar |

### Escopo do que **não** foi feito (e por quê)

- Não compilei, não rodei `cargo test`, não usei GPU, não subi servidor: a spec
  é G-doc e a seção "Alvo" é só documentação.
- Não editei nenhum arquivo existente, inclusive
  `docs/tasks/_runner/status.txt` (já modificado por outra fatia) e
  `docs/tasks/_judge_reports/IDXk.md` (não rastreado, de outro worker).
- Não toquei em `docs/benchmarks/ratchet.json`.
- Não corrigi as divergências da tabela acima: a regra 1 do `ARQ-COMMON.md` proíbe
  mudar comportamento nesta trilha, e o papel do juiz (não do worker) é decidir.
- Não fiz commit, reset, checkout, stash, clean nem `cargo clean`; o
  coordenador integra.

## Pendências

1. **Divergência 1 (`idxb_sparse`)**: o owner precisa decidir se o gate
   publicado passa a ser `1e-2` (como o código exige) ou se o código deve
   apertar para `3,633e-3`. É a única divergência com impacto numérico real.
2. **Divergência 2 (E1(b) inclusivo vs. exclusivo)**: alinhar
   `parity_s5b_decode.rs:232` com a Emenda E9 §1, ou registrar que a diferença
   de 1 posição em margem exatamente 2 ULP é intencional.
3. **Nomenclatura**: se o owner quiser a forma `k_<op>_<dtype>_<variant>`
   estrita, a renomeação é mecânica mas **não** é desta fatia (mudaria nomes
   de kernel em código e MSL — fora de G-doc).
4. **`.metal` órfãos** (`blk_gdn.metal`, `blk_ple.metal`, `blk_qsa.metal`,
   `k_fused.metal`, `k_gdn.metal`, `prefill.metal`, `metal_engine.metal`,
   `mtp.metal`, `spec.metal`, `verify.metal`): estão registrados em
   `kernel-conventions.md` §1.2–§1.3. Editá-los ou removê-los é mudança de
   repositório, não de documentação; ficam para o owner.

## Estado do repositório ao final

Arquivos **desta fatia** (todos novos, não rastreados):

```
?? docs/reference/numeric-conventions.md
?? docs/reference/kernel-conventions.md
?? engine/crates/gpu/AGENTS.md
?? engine/crates/server/AGENTS.md
?? docs/tasks/_templates/spec.md
?? docs/tasks/_templates/worker-report.md
?? docs/tasks/_templates/judge-report.md
?? docs/tasks/_worker_reports/ARQ1b.md
```

Estado **pré-existente / de outras fatias** no workspace compartilhado, **não
tocado** por esta fatia: `M docs/tasks/_runner/status.txt`,
`M engine/crates/gpu/src/metal_engine.rs`,
`M engine/crates/gpu/tests/idxk_spec_identity.rs` e
`?? engine/crates/gpu/tests/idxl_gpu_series.rs` (fatia IDXl/IDXm, em curso
durante a execução desta fatia).

## Revisão do coordenador (Claude Opus, família diferente do worker MiniMax), 2026-12-15

G-doc por amostragem: 8 limiares conferidos contra o código, todos corretos. Os limiares: `v14_verify.rs:19-21`, `v11b_fused.rs:651`, `idxc_plan.rs:309-312`, `parity_s4c_layers04.rs:16`, `parity_s1_top_head.rs:70` e `idxb_sparse.rs:138`, mais a divergência 7.1 e o texto da 7.1.

Defeito encontrado e corrigido pelo coordenador: os exemplos "Como testar" de `engine/crates/gpu/AGENTS.md` e `engine/crates/server/AGENTS.md` mandavam rodar testes de pack sem `--ignored`, o que faz o teste ser pulado em silêncio. Também faltavam `lockf` e `--test-threads=1`. Os dois exemplos foram corrigidos.

Veredito: **PASS** com a correção.
