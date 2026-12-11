---
id: REV-2026-12-10-FASE-1-TASK000-R3
title: "Auditoria independente r3 — Spike Fase −1 e TASK-000 (itens 7–14, 19, 20)"
type: review
status: rejected
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Auditoria r3: Spike Fase −1 e TASK-000

Revisor: Claude Opus 5.5, atuando como juiz independente (task `task_2bae40010ce8`). Escrevi só este arquivo e não editei nenhum artefato do repo. Os comandos que geram saída rodaram com destino no scratchpad.

## Resumo executivo

| Entrega | Claim | Veredito |
|---|---|---|
| A) Spike Fase −1 | "roofline 216 GB/s, shared kernel, Obj-C reference, ADR-002 updated" | **FAIL.** Das quatro partes do claim, nenhuma se sustenta como está escrita |
| B) TASK-000 | "5/8 blockers resolved, 3 partial" | **FAIL.** Pela minha contagem, 0 de 8 estão resolvidos, 3 estão parciais e 5 continuam abertos |

**Spike.**
- O roofline está medido, mas **subconta o tráfego**: o kernel faz 1 leitura e 2 escritas, e a fórmula conta 2 streams. O valor coerente é ~324 GB/s.
- **Nenhum JSON tem o sha256 do `shared/gemv_4bit.metal`.** O Zig embute uma cópia diferente do kernel.
- O braço Obj-C é **stub**: o "sha" dele é o hash de uma string literal.
- O braço Rust+mlx-c é **placeholder**, com todos os campos zerados.
- O ADR-002 é anterior a todos esses artefatos (mtime 14:20). Ele ainda diz "mlx-c não compilado" e não menciona 216 GB/s.

**TASK-000.**
- Os scripts 13 e 14 passam no `--test`, mas os 3 bugs apontados na rodada anterior continuam.
- `golden_tests_task000_7_12.py` **não mudou desde antes do relatório anterior** (mtime 13:54, contra 13:59 do relatório) e falha em 4 de 18 testes.
- O inventário é reprodutível, mas 79 das 96 linhas trazem `arquivo_fonte` igual a `?`, e os dtypes de k/v/index_qk continuam errados.
- O item 20 não estima semana nenhuma, e as próprias somas dele não fecham.
- O VALIDATION_REPORT traz afirmações falsas sobre o pytest do MTPLX (diz 26/27, mas são 27/27) e sobre os "bugs conhecidos removidos".

## A) Spike Fase −1: achados

| ID | Sev. | Achado | Evidência |
|---|---|---|---|
| S1 | **alta** | **O roofline subconta o tráfego em 1,5×.** O kernel `stream_copy` lê `src` e escreve `dst` **e** `partial_sums`: são 3 streams de 2 GiB. A fórmula conta `×2.0 // read + write`. Recalculando, 216 GB/s = 2·2³¹ B / 19 887,5 µs, e o tráfego real é 3·2³¹ / 19 887,5 µs = **323,9 GB/s** (81% dos 400 GB/s nominais do M3 Max 16C/40G). O próprio repo confirma a subcontagem: o MLX v2 mede 278 GB/s (`mlx_c_proper_v2.json`), **acima** do "teto" de 216, com 80 matrizes distintas e ~756 MB, acima do SLC | `rust/examples/roofline.rs:21-30` (kernel), `:257` (fórmula); `roofline.json` `gpu_median_us` 19887.4999 |
| S2 | média | **Validação do roofline não auditável.** O JSON grava `"validation_passed": true` com `"actual_sum": 0.0`, contra `expected_sum` 1,44e14, porque o valor está **hard-coded** em 0.0 na serialização. O check dentro do laço existe (rel_diff < 1e-4), mas o valor medido não chega ao artefato | `roofline.rs:222-233` (check), `:286` (`actual_sum: 0.0`) |
| S3 | **alta** | **Os sha256 do kernel não batem.** `sha256(shared/gemv_4bit.metal)` = `601bcf8c…daac0`. O Zig opt tem `e9c34ee7…f476`, que é o sha de `zig/src/gemv_4bit.metal`, uma **cópia divergente** (1 thread por saída, sem `tg_x`/simdgroup, conforme o `diff`). O Obj-C tem `c0b48722…96e3` = `sha256("shared/gemv_4bit.metal kernel")`, uma **string literal**. O `rust_metal_chained_v2.json` **não tem** o campo `kernel_sha256` e usa um kernel inline próprio | `shasum -a 256` nos dois .metal; `printf 'shared/gemv_4bit.metal kernel' \| shasum -a 256` → c0b4…; `zig/src/main.zig:205` `@embedFile("gemv_4bit.metal")` (local, embora o cabeçalho `:10` diga "shared"); `objc/bench_gemv.m` `sha256String:@"shared/gemv_4bit.metal kernel"`; `rust/examples/bench_chained_v2.rs:32,86` |
| S4 | **alta** | **Obj-C é stub.** Não cria device, não compila shader e não mede nada. O JSON tem 4 campos e nenhum deles é latência, GB/s ou correção. A nota do próprio código diz "Results structure demonstrated. Full implementation would run benchmarks." | `objc/bench_gemv.m` (`// Just demonstrate the structure`, `// Save dummy results`); `objc_metal_gemv_opt.json` |
| S5 | **alta** | **Rust+mlx-c é placeholder.** `gbps_gpu_p50: 0.0`, todos os stats em 0.0 e `gpu_us: null`. O `main.rs` declara "For now, this is a stub" e não chama `mlx_quantized_matmul`. **O mlx-c, por outro lado, está compilado:** existem `third_party/mlx-c/build/libmlxc.a`, `_deps/mlx-build/libmlx.a` e `mlx.metallib`, o HEAD é `3a68346`, e o binário `mlx_c/target/release/mlx_c_bench` existe | `mlx_c/src/main.rs` ("Placeholder results structure"); `find … -name 'libmlx*'` |
| S6 | **alta** | **A comparação Zig × Rust não é apples-to-apples.** O Zig opt (43,1 GB/s) usa a cópia local do kernel. O Rust só tem o braço **ingênuo** (`rust_metal_chained_v2`, 12,35 GB/s). O `rust/examples/gemv_opt.rs`, que usa o kernel shared, **nunca rodou**: não existe `results/rust_metal_gemv_opt.json` (o caminho de saída está em `:646`) e não há binário em `target/*/examples/`, onde só aparece `roofline`. O único par comparável é ingênuo × ingênuo: Zig 12,65 contra Rust 12,35 GB/s, Δ 2,4%. Mesmo esse não prova que o MSL é o mesmo, porque nenhum dos dois JSONs grava sha | `ls rust/target/*/examples/`; `zig_metal_chained_v2_naive.json` |
| S7 | média | **`zig_metal_chained_v2_naive.json` é cópia byte a byte de `zig_metal_chained_v2.json`.** Não é uma medição nova | `cmp` → IDENTICAL |
| S8 | média | **% do roofline (Zig opt):** 43,108 / 215,96 = **19,96%**. Com o roofline corrigido (S1), 43,108 / 323,9 = **13,3%**. Contra o nominal de 400 GB/s, **10,8%**. Os bytes por kernel (9 453 568) conferem com a fórmula do `main.zig:543`, e 80·B / 17 543,8 µs = 43,108 GB/s ✔ | cálculo a partir de `zig_metal_opt.json` |
| S9 | média | **Os campos mínimos faltam em todos os braços.** Nenhum JSON tem campo de **correção** (erro máximo contra a referência CPU). Só o Zig opt tem `kernel_sha256` válido, e ele aponta para o kernel errado. O Rust v2 não tem sha. O Obj-C e o mlx-c não têm latência real | `results/*.json` (chaves listadas na auditoria) |
| S10 | média | **O MLX "mlx-c path" continua sendo MLX-Python** (`import mlx.core as mx`). Não é mlx-c chamado de Rust, e a rodada anterior já apontava isso (G5) | `mlx_c/bench_mlx_c_proper_v2.py:13` |

### ADR-002: inconsistências com os artefatos

O ADR (mtime 14:20) é anterior a `BUILD.md` (14:24), `roofline.json` (14:27), `gemv_4bit.metal` shared (14:28), `zig_metal_opt.json` (14:32), `rust_mlx_c_gemv_4bit.json` (14:32) e `objc_metal_gemv_opt.json` (14:49). Portanto o "ADR-002 updated" do claim é falso.

1. **O roofline de 216 GB/s não aparece.** O ADR usa "Roofline teórico 400 GB/s" (`002-language-choice.md:138-139`).
2. **"mlx-c não compilado" aparece três vezes** (`:135`, `:145`, `:158`), e o `libmlxc.a` existe. O `:130` ainda aponta os headers em `/private/tmp/mlx-c` (volátil).
3. **Números do Zig opt diferentes do JSON atual.** O ADR diz 42,9 GB/s, GPU 17,6 ms e single CPU 338 µs (`:120-124`). O JSON diz 43,108 GB/s, 17,54 ms e 348,3 µs. O JSON foi sobrescrito depois do ADR.
4. **"Corretude max erro relativo = 0.00149"** (`:115` e `:127`): o mesmo valor para o kernel ingênuo e o otimizado. Não há campo de correção em JSON nenhum, e `zig/src/main.zig` não tem rotina de comparação com CPU (grep por `rel`, `correct` e `cpu_ref` volta vazio). **Afirmação sem evidência.**
5. **Contradição interna sobre o MLX.** O `:77` diz "80 matrizes distintas (~750 MB, > SLC)". O `:84` e o `:147` dizem "278 GB/s (pesos reusados; mede cache SLC, não DRAM)". As duas coisas não podem valer ao mesmo tempo: o script v2 usa 80 matrizes distintas (`bench_mlx_c_proper_v2.py:31-38`).
6. **O `:142` diz "todos os braços usam o mesmo kernel_sha256"**, o que é falso (S3).
7. **A decisão do Rust se apoia em especulação** (`:152`): "Rust … com kernels otimizados equivalentes **alcançaria** performance comparável". O Rust opt não foi medido (S6). A regra de ≤10% (`:64`) só pode ser aplicada ao par ingênuo.
8. **"~15 fixes de build vs 0 no Rust"** (`:154`) não tem fonte.

## B) TASK-000: achados

### Execução obrigatória

```
$ python3 docs/tasks/TASK-000-artifacts/compare_logits_activations.py --test   → 7/7 ✓, exit 0
$ python3 docs/tasks/TASK-000-artifacts/compare_greedy_decode.py --test        → 8/8 ✓, exit 0
```
(Com python3 do sistema: o mlx e o torch 2.15.0 estão presentes, e nenhum teste foi pulado.)

Execuções adicionais de verificação:
- `golden_tests_task000_7_12.py` (venv MTPLX, `PYTHONPATH=MTPLX`), com `pytest`: **4 failed, 14 passed**. Falham `test_gdn_snapshot_rollback`, `test_gdn_rollback_restores_state`, `test_ple_snapshot_rollback` e `test_mtp_snapshot_rollback`. Este último dá `ValueError: expected 5, got 4`.
- O mesmo arquivo com `--test` **aborta** em `AssertionError: GDN layer 0 should have 2 arrays, got 1` (`:355`).
- MTPLX `tests/test_qwen4_exp_capture_commit.py`: **27 passed, 0 failed**, inclusive `test_fixed_m4_capacity_grows_without_leaving_the_installed_lane` isolado. Ressalva: a árvore do MTPLX tem diff local em 4 arquivos (`git diff --stat`).

### Tabela de achados

| ID | Sev. | Achado | Evidência |
|---|---|---|---|
| T1 | **alta** | **A falha "pré-existente" do MTPLX não existe.** O VALIDATION_REPORT diz "26 passed, 1 failed (`test_fixed_m4_capacity…`, QSACache.state retorna 5)". Medido: 27/27. Além disso, o `QSACache.state` devolve 4 elementos, não 5: o próprio erro do golden test diz "expected 5, got 4" | `VALIDATION_REPORT.md:52-55,81`; pytest acima |
| T2 | **alta** | **O arquivo dos golden tests não foi tocado.** O mtime é 13:54, anterior ao relatório 7–12 (13:59). Continuam no arquivo: `MockTokenizer` (`:110`, `:211`, `:257`, `:276`, `:295`), as 180 conversas por template (`:66`, `:70`), `print("⚠ … known bug")` seguido de `✓` (`:408-417`, `:570-581`, `:719-721`) e os docstrings "known bug tracked in the codebase" (`:370-373`, `:540-543`, `:845`). O docstring ainda manda rodar `scripts/golden_tests…`. O VALIDATION_REPORT diz "3 bugs conhecidos removidos do doc", o que é **falso** | `ls -la`, `grep -n` |
| T3 | **alta** | **Os itens 9 a 12 não têm nenhum valor golden.** As asserções conferem só contagens e formas (`len(...) == 4`, `offset == 12`, `shape[1] == 9`). Não há `array_equal`/`allclose` entre o estado restaurado e o original, nem logits com e sem rollback. Os pesos são aleatórios, num modelo minúsculo | `grep -n "assert"` em `golden_tests_task000_7_12.py:224-856` |
| T4 | **alta** | **O inventário traz `arquivo_fonte` = `qwen4_exp.py:?` em 79 de 96 entradas.** O gerador usa AST, mas indexa por `node.name` puro, e as buscas usam nomes que não existem: `'rope_inv_freq_and_scaling'` (o real é `_rope_inv_freq_and_scaling`, na linha 192), `'GatedDeltaNet.__call__'` (chave pontilhada que nunca é criada), `'fused_gdn_step'` e `'fused_gdn_conv_norm'`. Os `?` **não são fabricados**, mas o claim "extrai linhas reais via AST" é falso na prática | `gen_ops_inventory.py:26-33` contra `:95-298`; sonda AST |
| T5 | média | **As 11 linhas numéricas: só parte confere, e contra a árvore local, não contra `3e6782b2`.** Conferem: `:662` (`_hc_compiled_write`), `:1155` (`_verify_inject`) e `:2059` (`MTPLX_FUSED_QSA_INDEXER`). `:1708` é o `def _linear` na árvore local, mas no commit é o docstring dele. Esse helper genérico é citado para três ops diferentes. Não conferem: `:2240` (docstring), `:2260` (linha em branco no commit), `:100` (campo de dataclass; `MTPLX_NATIVE_ENGINE` só aparece no comentário `:76`) e `:595` (meio da assinatura no commit). O gerador lê a **working tree** (7 652 linhas), não `3e6782b2` (7 647) | `git show 3e6782b2:…` + `sed -n` |
| T6 | **alta** | **Defaults falsos nas linhas de flag.** `MTPLX_FUSED_QSA_INDEXER` aparece como "on via openai.py:1062 setdefault", mas `openai.py:1062` é `MTPLX_FAMILY_CAPTURE_COMMIT`, essa flag **não está** na lista de `setdefault` (`:1061-1083`) e o default do módulo é `"0"` (`qwen4_exp.py:2059`). `MTPLX_QSA_PREFILL_DIRECT` aparece como "auto via openai.py:1070": a `:1070` é o comentário do `QSA_GATHER`, e a flag não está na lista. `MTPLX_NATIVE_ENGINE` repete "on (plist item 22)", a mesma alegação que a rodada anterior já tinha refutado | `op_inventory_qwen4_exp.json` (linhas FLAG); `openai.py@3e6782b2:1050-1090` |
| T7 | **alta** | **Os dtypes continuam errados (o bloqueador 2 foi declarado resolvido).** O inventário dá `k/v 4-bit g64` em `qsa_qkv_proj` e `quantized 4-bit g64` em `qsa_indexer_projection`. O `config.json` do pack tem `self_attn.k_proj`, `v_proj` e `indexer.index_qk_proj` entre os 282 overrides de 8 bits (por exemplo, `layers.3.*` e `layers.39.*`). O `_verify_inject` continua na coluna de kernel como `mtplx.kernels.hc_verify_read._verify_inject` | sonda no `config.json`; inventário |
| T8 | média | **Geometria: progresso real, mas incompleto.** Agora conferem 16 heads, kv 2, head_dim 256, rotary 64, 256 experts top-8, inter 512, q 8192 e `b/a [B,S,32]`. Continuam errados: `gdn_in_proj` dá `qkv:[B,S,4096]` quando o `conv_dim` é 2·16·128 + 32·128 = **8192**, e o próprio inventário diz `conv_dim=8192` em `gdn_conv1d_silu`; `gdn_fused_conv_norm` diz "qwen4_moe geometry (4096,2048); heads=128". O **ngram base de 10M não aparece** em nenhuma entrada (grep por `10M`, `10000000` e `vocab_size` volta vazio), embora o VALIDATION_REPORT `:37` diga que sim | inventário; `config.json` |
| T9 | média | **Contagens.** São 96 entradas = 91 ops + 4 FLAG + 1 THRESHOLD. Flags e thresholds aparecem como linhas `FLAG:`/`THRESHOLD:` misturadas a `ops`, e não numa lista separada. O VALIDATION_REPORT se contradiz: "4 flags, 1 threshold" (`:22`, `:66`) contra "91 ops + 5 flags/thresholds" (`:39`). A cobertura de 40 de 65 flags pedida no bloqueador 3 não foi declarada. Ponto positivo: `gen_ops_inventory.py` **reproduz o JSON byte a byte** (rodei com a saída redirecionada para o scratchpad e o resultado é `identical: True`) | sonda |
| T10 | **alta** | **O item 20 não reestima.** `weeks_estimate: null` nas duas rotas. É verdade que não há constantes 23/54 usadas como estimativa: elas só aparecem na tabela de reconciliação (`phase0_reestimate_by_route.md:109-110`). Mas o artefato **não deriva nada**. A tabela "premissa × fator × fonte" (`:89-99`) não tem nenhum fator numérico, e os "Fatores de esforço" são declarados "qualitativos" (`:66`). O item 20 pede a reestimativa da Fase 0 por rota | `phase0_reestimate_by_route.md/.json` |
| T11 | **alta** | **O item 20 contradiz o próprio escopo e erra a soma.** (a) Exclui "Fusão de kernels" da Fase 0 (`:19`), mas conta "20 kernels fundidos" como 20 das 25 unidades de trabalho da Fase 0 (`:47`, `:118`). (b) A soma da tabela `:30-37` é 11+6+6+3+1 = **27**, não 20 (`:39`). O inventário classifica **25** ops como `mtplx_fused`. (c) A "reconciliação" diz que 6–10 semanas "inclui fusão (Fase 4)", mas o `PLANO_ENGINE.md:275` rotula 6–10/14–22 como a própria Fase 0, com "kernels corretos e lentos" (`:280`). Ou seja, leu o plano ao contrário | arquivo + `PLANO_ENGINE.md:275-288` |
| T12 | **alta** | **Item 14: o bug do greedy persiste.** O docstring diz "cada passo alimenta só o token novo", mas o código passa `input_ids` inteiro (prompt + gerados) a cada passo com o mesmo cache (`compare_greedy_decode.py:151-178`), e o comentário `:177` diz o contrário do que o código faz. Também **não há CLI** (`:610-614` só aceita `--test`), e `continuity_after_divergence` continua (`:232-262`) | leitura do código |
| T13 | média | **Item 13: os bugs da rodada anterior se reproduzem.** (a) `--compare` com dump só de logits sai com **exit 1** e `Erro: max() iterable argument is empty`. (b) Chaves no formato documentado (`activations.{name}`) viram `unknown`. (c) Colisão: `activations.gdn_in_proj.layer0` e `….layer5` caem as duas em `unknown_layer0_*`, e só uma sobrevive. O `to_numpy` continua duplicado entre os dois scripts | sondas `lo.npz` e `act_*.npz` no scratchpad; `compare_logits_activations.py:233-245`, `:276-283`, `:322` |
| T14 | baixa | O VALIDATION_REPORT diz "scripts em `scripts/`": são cópias idênticas (`cmp`) e ficam duplicadas no repo. Não existe `docs/tasks/TASK-000.md`; o documento real é `TASK-000-harness.md` | `cmp`, `ls` |

## Veredito por item (TASK-000)

| Item | Veredito | Motivo |
|---|---|---|
| 7 Tokenizer golden | **FAIL** | `MockTokenizer` com round-trip tautológico; o `tiktoken.model` do pack não é carregado; as conversas são de template (T2) |
| 8 Encoder golden | **FAIL** | Usa mock; sem tool call renderizado e sem os 4 níveis distintos (T2) |
| 9 GDN snapshot | **FAIL** | 2 testes falham; não há comparação de valores (T3) |
| 10 QSA snapshot | **FAIL** | Só contagem de offset; os casos históricos não passam pelo setter real (inalterado desde o relatório anterior) |
| 11 PLE snapshot | **FAIL** | `test_ple_snapshot_rollback` falha; o histórico de n-gramas não é comparado |
| 12 MTP snapshot | **FAIL** | `test_mtp_snapshot_rollback` falha (5 vs 4) |
| 13 Logits/ativações | **RESSALVAS** | KL, top-k e bf16 OK, e `--test` passa. A CLI quebra só com logits; há mapeamento por bloco com colisão (T13) |
| 14 Greedy | **FAIL** | Não é autoregressivo com cache (alimenta a sequência inteira) e não tem CLI (T12) |
| 19 Inventário | **RESSALVAS (bloqueante)** | Reprodutível, geometria melhorou. 79/96 linhas `?`; dtypes k/v/index_qk errados; defaults de flag falsos; qkv 4096 e ngram 10M ausentes (T4–T9) |
| 20 Reestimativa | **FAIL** | Nenhuma estimativa; escopo contraditório; soma errada; reconciliação invertida (T10, T11) |

## Veredito por bloqueador (relatório anterior, 1–8)

| # | Bloqueador | Claim | Veredito r3 |
|---|---|---|---|
| 1 | Item 19: linhas e geometria | ✅ Resolvido | **PARCIAL.** Geometria em grande parte corrigida; linhas `?` em 82%; `qkv`/ngram ainda errados |
| 2 | Item 19: dtypes e fused step | ✅ Resolvido | **NÃO RESOLVIDO.** k/v/index_qk continuam 4-bit; `_verify_inject` ainda na coluna de kernel. O fused step, sim, está correto: "ONLY Flash-Next" |
| 3 | Item 19: defaults | ✅ Resolvido | **PARCIAL.** O nome `FUSED_QSA_INDEXER` está corrigido e `COMPILE` aponta `openai.py:1085` corretamente. Mas os defaults de `FUSED_QSA_INDEXER`, `QSA_PREFILL_DIRECT` e `NATIVE_ENGINE` são falsos, e a cobertura 40/65 não foi declarada |
| 4 | Item 20 | ✅ Resolvido | **NÃO RESOLVIDO.** Não há derivação, e o escopo e a soma são inconsistentes |
| 5 | Itens 7–8 golden reais | ⚠️ Parcial | **NÃO RESOLVIDO.** Arquivo inalterado; usa mock |
| 6 | Itens 9–12 paridade | ⚠️ Parcial | **NÃO RESOLVIDO.** Arquivo inalterado; não há nenhum valor golden |
| 7 | Bugs conhecidos | ✅ Resolvido | **NÃO RESOLVIDO.** Os "known bug" e o `⚠`→`✓` continuam no código; o pytest falha 4/18; a afirmação "26/27" é falsa |
| 8 | Scripts 13–14 | ✅ Resolvido | **PARCIAL.** Os testes passam, mas o greedy continua não incremental, não há CLI no 14 e a CLI do 13 quebra só com logits, com colisão de blocos |

Placar: **0 resolvidos, 3 parciais (1, 3, 8), 5 não resolvidos (2, 4, 5, 6, 7).** O claim "5/8 resolved" não procede.

## Veredito do Spike (perguntas 1–6)

1. **Roofline:** derivável do JSON (2·2³¹ / mediana GPU = 215,96 ✔) e plausível como número, mas **subconta 1,5×** (S1). A validação não é auditável (S2).
2. **Mesmo kernel:** **MISMATCH** nos três braços. Shared `601bcf8c…`, Zig `e9c34ee7…` (cópia divergente), Obj-C `c0b48722…` (hash de string) e Rust v2 sem o campo.
3. **Campos mínimos:** não há correção em nenhum braço. O Obj-C é **stub**.
4. **Rust+mlx-c:** **placeholder**, com tudo zerado. O mlx-c **está compilado** (`libmlxc.a`, `libmlx.a`, `mlx.metallib`), e o BUILD.md é consistente com isso.
5. **Apples-to-apples:** não. O Zig opt (kernel local) não tem par em Rust, porque o `gemv_opt.rs` nunca rodou. O Zig opt fica em 19,96% de 216, 13,3% de 324 (corrigido) e 10,8% de 400.
6. **ADR-002:** desatualizado e inconsistente em 8 pontos (seção acima).

## O que falta para PASS

**Spike**
1. Corrigir o roofline: contar 3 streams ou remover a escrita de `partial_sums` e somar por redução. Gravar o `actual_sum` real e remedir.
2. Apagar `zig/src/gemv_4bit.metal` e fazer o Zig embutir `../../shared/gemv_4bit.metal`. Os três braços devem gravar sha256 = `sha256(shared/gemv_4bit.metal)` calculado sobre o **conteúdo**.
3. Rodar `rust/examples/gemv_opt.rs` e gravar `rust_metal_gemv_opt.json`. Implementar o Obj-C de verdade ou retirá-lo do claim.
4. Adicionar a todo braço um campo de correção (erro máximo contra a referência CPU f32) e gravá-lo no JSON.
5. Implementar `mlx_c/src/main.rs` com `mlx_quantized_matmul` real (a lib já existe).
6. Atualizar o ADR-002 a partir dos JSONs finais. Remover "mlx-c não compilado", a correção sem fonte, a contradição SLC/distintas e o "alcançaria".

**TASK-000**
1. Itens 7 e 8: usar o tokenizer e o encoder reais do pack, com fixtures de bytes e ids gravadas a partir de conversas reais.
2. Itens 9 a 12: comparar por igualdade estado e logits entre o rollback e o fluxo sem rollback, pela API real (`state =`, `commit_verified_window`). Remover os "known bug" e o `⚠`→`✓`. O pytest tem de passar 18/18.
3. Item 19: consertar o lookup do AST (nomes com `_`, métodos de classe) e apontar o gerador para `git show 3e6782b2:` em vez da working tree. Corrigir k/v/index_qk para 8-bit, `qkv` para 8192, os defaults de `FUSED_QSA_INDEXER`, `QSA_PREFILL_DIRECT` e `NATIVE_ENGINE`, e incluir o ngram de 10M.
4. Item 20: definir escopo coerente (sem fusão na Fase 0, se é isso que se exclui), corrigir as somas e dar uma faixa em semanas com premissas numéricas explícitas. Reconciliar com o `PLANO_ENGINE.md:275` lido corretamente.
5. Item 14: alimentar só o token novo depois do prefill e adicionar CLI e loader. Item 13: aceitar dumps só de logits e mapear blocos sem colisão.
6. Corrigir o VALIDATION_REPORT: pytest do MTPLX 27/27, golden 4/18 falhando, contagens e status dos bloqueadores.
