# Worker V5b — GDN: delta-rule scan, gated norm, bloco completo

**Status: PASS (rodada de correção)**  
Modelo worker: nvidia/moonshotai/kimi-k3.1-pro  
Máquina: Apple M3 Max, na tomada (`pmset -g batt`: `Now drawing from 'AC Power'`); `ollama ps` sem modelos carregados.

## Rodada de correção

Corrigi todos os itens do veredito `docs/tasks/_judge_reports/V5b.md` (`VERDICT: FAIL`), sem alterar limiares ou relaxar testes:

- **P1 — gate do workspace:** a guarda passou a procurar `atomic_`, cobrindo operações Metal como `atomic_fetch_*`/`atomic_store`, em vez da substring genérica `atomic`. Reescrevi o comentário de `k_gdn_rec.metal` sem `atomics`; `cargo test --workspace` agora passa, inclusive `blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32`.
- **P2 — processo:** este relatório foi criado como rascunho antes das edições e atualizado após a execução integral dos gates. Os artefatos foram regenerados pelo teste real.
- **P3 — trabalho duplicado:** removi a sequência `split_l2norm` + `l2norm_precise`. O único kernel `k_gdn_l2norm_precise` agora calcula q/k com `precise::rsqrt` e copia as duas cabeças de valor associadas a cada cabeça q/k, preservando exatamente a fatia BF16 de `v`. O caminho de produção e o harness sintético fazem um só dispatch para essa etapa.
- **P4 — depuração:** removi `alt_exp`, `alt_pexp2`, `alt_exp2` e `alt_df` do kernel, da assinatura/validações Rust e dos bindings. `compute_g_precise` grava somente `g`; não restam símbolos `alt_*` nos arquivos da fatia.
- **P5 — nova medição:** rodei novamente N=3 processos, 3 warmups e 20 amostras por processo, em AC, e o teste regravou `ratchet_pending/V5b.json` com a mediana de **133,187510 µs/camada**.

A limpeza não piorou o critério 3: o pior bloco×CPU permaneceu **1,4553661818241697e-3**, na camada 29, contra o limite 2e-3. As demais métricas numéricas também foram reproduzidas.

## Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/blk_gdn.rs` | Um dispatch para split/L2/cópia de `v`; wrapper `compute_g_precise` sem saídas de depuração; guarda `atomic_`. |
| `engine/crates/gpu/kernels/k_gdn_rec.metal` | Cópia de `v` no kernel precise, bindings renumerados, remoção das quatro saídas `alt_*`, comentário da recorrência corrigido. |
| `engine/crates/gpu/tests/v5b_gdn_block.rs` | Chamadas atualizadas para as novas assinaturas e para o dispatch único; nenhum limiar alterado. |
| `docs/tasks/TASK-003-artifacts/bench_V5b.json` | Regenerado pelo gate N=3 com os novos tempos. |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V5b.json` | Regenerado pelo gate; best inicial de decode atualizado para 133,187510 µs. |
| `docs/tasks/_worker_reports/V5b.md` | Relatório da rodada de correção. |

`docs/tasks/TASK-003-artifacts/compare_V5b.json` também foi regenerado pelo gate e permaneceu byte-idêntico (14.101 linhas, todas aprovadas). Não editei `docs/benchmarks/ratchet.json`, arquivos do oráculo ou arquivos de outras fatias. Git foi usado somente para leitura; nenhum commit/reset/checkout/stash/clean.

## Comandos e resultados

### 1. Testes não ignorados da fatia, em release e sob lock

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
       LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v5b_gdn_block -- --nocapture
```

Saída final:

```text
test bad_shapes_fail_before_dispatch ... ok
test synthetic_widths_match_the_cpu_oracle ... ok
test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.26s
```

Os testes sintéticos cobriram larguras 1–4, estados, checkpoints, saídas e determinismo bit-idêntico.

### 2. Workspace completo, sem `--ignored`

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

Resultado: **exit 0**, 62 linhas `test result: ok`, nenhuma falha/erro de compilação. Trecho relevante e final:

```text
test blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32 ... ok
test result: ok. 67 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s
...
   Doc-tests tokenizer
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### 3. Gate real V5b — N=3, pack alinhado, dumps v2, release e lock

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
       LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v5b_gdn_block -- --ignored --nocapture
```

Saída final (últimas linhas):

```text
=== V5b gate (N=3 processos, mediana) ===
30 camadas × 156 passos; state156=1.462774e-7 (lim 1.0e-4)
bloco×CPU=1.455366e-3 (lim 2.0e-3); bloco×MLX=8.264695e-3 (lim 1.0e-2)
decode=133.188 µs/camada; AC=true; determinismo=true; comparações=14101
artefatos: .../compare_V5b.json .../bench_V5b.json .../ratchet_pending/V5b.json
V5b gate: PASS
test v5b_gdn_block_gate ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 128.38s
```

Tempos dos três processos: **133,187510 / 132,270798 / 347,041641 µs**; mediana **133,187510 µs**. O terceiro processo foi um outlier de latência, mas também passou em todas as comparações e no determinismo; a mediana exigida pelo protocolo isola esse outlier.

### 4. Ratchet

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Últimas linhas:

```text
V4b.argmax_matched_vs_cpu                best[05f31e0b530b]=156          now=156            ok
RATCHET OK
```

## Números medidos

| Métrica | Resultado | Critério |
|---|---:|---:|
| Camadas GDN × passos P3 | 30 × 156 | 30 × 156 |
| Comparações / elementos | 14.101 / 2.588.114.944 | todos `pass=true` |
| Pior estado por passo | 1,5501221483745837e-7 | ≤ 1e-5 |
| Pior estado após 156 passos | 1,4627744378291496e-7 | ≤ 1e-4 |
| Pior bloco GPU × CPU Bf16Emu | 1,4553661818241697e-3 (camada 29) | ≤ 2e-3 |
| Pior bloco/estado/saída GPU × MLX registrado | 8,264695045909529e-3 | ≤ 1e-2 |
| Pior recorrência isolada × MLX | 2,0054510343437435e-7 | ≤ 1e-4 |
| Determinismo | `bit_identical=true` nos 3 processos | bit-idêntico |
| Decode por camada, mediana N=3 | 133,18751007318497 µs | registrar tempo |
| `V5b.gdn_decode_layer_us` no pending | 133,18751007318497 (`min`) | remedição P5 |
| `V5b.gdn.state_rel_l2_156` no pending | 1,4627744378291496e-7 (`min`) | ratchet |

## Desvios e dúvidas

Nenhum desvio funcional ou de limiar. `cargo fmt --all -- --check` não foi usado como gate porque o workspace já contém extensas diferenças de formatação em arquivos fora da lista editável; não formatei esses arquivos alheios. `git diff --check` passou sem erros nos arquivos desta fatia. Não há dúvidas pendentes.
