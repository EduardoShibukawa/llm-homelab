# Juiz V5a — GDN: conv1d causal, split + L2 norm, gates

Modelo juiz: nvidia/stepfun-ai/step-5-preview

Data: 2026-12-12 · Escopo: fatia V5a do plano V1 (`docs/reviews/2026-12-12-plano-v1-fatias.md` §3 "V5a", correções JV1 aplicadas, emendas E1/E2 lidas). Sessão somente leitura no código: o único arquivo escrito por mim é este relatório. Git: somente leitura (`git diff pre-V5a`, `git log`, `git status`). Máquina: Apple M3 Max 48 GB, na tomada (`pmset -g batt` = AC), Ollama sem modelos carregados (`/api/ps` = `{"models":[]}`), lock `/tmp/llmh-pack.lock` livre antes de cada gate.

---

## 1. Estado encontrado

- Tag `pre-V5a` existe; `git diff pre-V5a --stat` + untracked mostram exatamente o escopo da fatia: `engine/crates/gpu/src/k_gdn.rs` (stub → implementação, +300 linhas, só as funções `conv1d`/`split_l2norm`/`gates` e helpers), `engine/crates/gpu/kernels/k_gdn_pre.metal` (novo), `engine/crates/gpu/tests/v5a_gdn_pre.rs` (novo), `docs/tasks/TASK-003-artifacts/{compare_V5a.json,bench_V5a.json}`, `docs/tasks/TASK-003-artifacts/ratchet_pending/V5a.json`. Também aparecem no diff arquivos de fatias em paralelo (`k_attn.*`, `k_gather.*`, `k_qmv_wide.*`, `blk_qsa.rs`, testes v2a/v7/v8a — lotes {V2a, V5a, V7, V8a}) e `docs/tasks/_runner/status.txt` (bookkeeping do driver). Nenhum arquivo de outra fatia foi tocado pela V5a.
- `engine/crates/gpu/kernels/k_gdn.metal` continua o stub intocado da V0b (a recorrencia fica para a V5b em `k_gdn_rec.metal`) — "NÃO fazer editar k_gdn_rec.metal" respeitado.
- `model/src` (oráculo) intocado pela fatia. `gpu/src/lib.rs` intocado (módulo `k_gdn` já estava reservado pela V0b).
- **Ausência (processo):** `docs/tasks/_worker_reports/V5a.md` ainda não existe no momento deste julgamento (só o relatório da V2a, 13:55, havia aparecido). Julguei pelos artefatos + código + gates reproduzidos por mim (ver §5, problema P-1).

## 2. Comandos rodados (todos pelo juiz) e saídas

```bash
# gate da fatia (template §2 do plano), na tomada, ociosa, sob lock
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v5a_gdn_pre -- --ignored --nocapture
```

Saída (trechos do final):

```
device: Apple M3 Max (maxBufferLength ...)
V5a P3 layer 0: 156 chained steps complete
V5a P3 layer 12: 156 chained steps complete
{"test":"V5a.synthetic.rows_1.determinism","values":51328,"bit_identical":true,"pass":true}
{"test":"V5a.synthetic.rows_2.determinism","values":78080,"bit_identical":true,"pass":true}
{"test":"V5a.synthetic.rows_3.determinism","values":104832,"bit_identical":true,"pass":true}
{"test":"V5a.synthetic.rows_4.determinism","values":131584,"bit_identical":true,"pass":true}
vereditos: 3476 comparações, 16380160 elementos, worst mismatch_frac=0.000e0, max_ulp_bf16=0, determinismo=true
V5a gate: PASS (3476 comparações, 312 passos P3 encadeados, determinismo=true)
test v5a_gdn_pre_gate ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out
```

Exemplos de linhas de paridade (compare_V5a.json, 3.476 linhas, `pass:true` em todas):

```
{"test":"V5a.p3.layer_00.step_155","tensor":"conv1d","tier":"T0","mismatch_frac":0.0,"max_ulp_bf16":0,...,"pass":true}
{"test":"V5a.p3.layer_00.step_155","tensor":"conv_state","tier":"T0","mismatch_frac":0.0,"max_ulp_bf16":0,...,"pass":true}
{"test":"V5a.p3.layer_12.step_155","tensor":"g","tier":"T1","mismatch_frac":0.0,"max_ulp_bf16":0,"rel_l2":4.53e-8,"max_abs":5.96e-8,"pass":true}
{"test":"V5a.synthetic.rows_4","tensor":"softplus","tier":"T1","mismatch_frac":0.0,"max_ulp_bf16":0,...,"pass":true}
```

Piores valores medidos por caso (bench_V5a.json regenerado pelo meu run, byte-idêntico ao do worker — `git diff HEAD` vazio para os três artefatos):

| caso | comparações | worst mismatch_frac | max_ulp_bf16 | worst rel_l2 | worst max_abs |
|---|---:|---:|---:|---:|---:|
| synthetic_widths_1_to_4 | 44 | 0 | 0 | 5,04e-8 | 5,96e-8 |
| p3_layer_00_156_steps | 1.716 | 0 | 0 | 5,50e-8 | 8,94e-8 |
| p3_layer_12_156_steps | 1.716 | 0 | 0 | 5,18e-8 | 5,96e-8 |

Métricas do bench: `V5a.comparisons=3476`, `V5a.elements_compared=16380160`, `V5a.real_chained_steps=312`, `V5a.worst_mismatch_frac=0`, `V5a.max_ulp_bf16=0`, `V5a.determinism_bit_identical=true`. `ratchet_pending/V5a.json` = `{"metrics": []}` — consistente com o plano ("Ratchet novas: nenhuma").

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace      # gate do plano
cd .. && python3 docs/tasks/_runner/ratchet.py check                        # gate do plano
```

`cargo test --workspace` completo **não compila por causa de fatia alheia em andamento** (atribuído, não reprovado — ver §4): `error: could not compile gpu (test "v8a_qmv_wide") ... cannot find macro ensure_eq` (arquivo da V8a). Rodei então o workspace excluindo o alheio, por crate e por teste:

- `cargo test -p {backend,loader,model,tokenizer,server}` → todos `exit=0` (model: 16 passed, 83,67 s; server: 9 passed).
- `cargo test -p harness-io` → 11 passed (`exit=0`).
- `cargo test -p gpu --lib` → 48 passed, **1 failed**: `k_attn::tests::kernel_source_has_every_kernel` (`crates/gpu/src/k_attn.rs:620`, guarda da própria V7, em edição). Os 3 testes de `k_gdn` passaram: `dimensions_match_the_gdn_contract`, `q_scale_is_the_bf16_scalar_from_the_oracle`, `source_preserves_the_oracle_arithmetic`.
- `cargo test -p gpu --test {v0_infra,v1_qmv,v2a_router_gather,v3_elem,v4a_dense,v5a_gdn_pre,v7_qsa}` → todos `exit=0`; em `v5a_gdn_pre`: **2 passed; 1 ignored** (os dois não-ignorados — `synthetic_widths_match_the_cpu_oracle`, que exerce a GPU sem pack, e `bad_shapes_fail_before_dispatch` — rodaram e passaram).

`python3 docs/tasks/_runner/ratchet.py check` → `RATCHET OK` (38 métricas `ok`, zero `REGRESSION`).

## 3. Critérios de aceite — tabela

| # | Critério (plano V1 §3 "V5a" + template §2) | Veredito | Evidência medida por mim |
|---|---|---|---|
| 1 | Gate: `cargo test --release -p gpu --test v5a_gdn_pre -- --ignored` sob `lockf`, `--release`, pack alinhado + dumps v2 | OK | gate PASS, 3.476 comparações / 16.381.760 elementos, `ensure!(pass)` do próprio teste não disparou |
| 2 | Gate: `cargo test --workspace` verde | OK (com atribuição) | falhas só em arquivos da V8a (`ensure_eq`) e da V7 (`k_attn.rs:620`); todo o resto verde, inclusive todos os testes da V5a |
| 3 | Gate: `ratchet.py check` OK | OK | `RATCHET OK` (38 métricas `ok`, zero `REGRESSION`) |
| 4 | **T0 no conv1d e no estado de conv** (ordem fixa de 4 taps) | OK | `conv1d` e `conv_state` em T0 com `mismatch_frac=0`, `max_ulp_bf16=0` nas 3.476 linhas (sintético + 312 passos P3) |
| 5 | **T1 nos gates e nas normas** | OK | T1 (limites do §2: ulp ≤ 1, mismatch ≤ 2e-2, rel_l2 ≤ 3e-3); medido ulp = 0, mismatch = 0, pior rel_l2 = 5,50e-8 em `g` |
| 6 | **156 passos encadeados do P3 na camada 0 e numa camada do meio** | OK | `p3_layer_00_156_steps` e `p3_layer_12_156_steps` (camada 12 = meio), 156 passos cada, estado de conv encadeado entre passos, entradas teacher-forced (`layer_XX_prefill_layer_in.npy` + `hc_read` aprovado + projeções `qk::forward` largura 156) |
| 7 | Kernels de decode (1 linha) **e largura r ≤ 4** | OK | `synthetic_widths_1_to_4`: rows ∈ {1,2,3,4} todos T0/T1 com mismatch 0; `MAX_ROWS = 4` e `rows_for` rejeita 5+ (`bad_shapes_fail_before_dispatch`) |
| 8 | Determinismo (duas execuções bit-idênticas) | OK | replay a partir do mesmo estado inicial: `bit_identical:true` nos 4 widths (51.328–131.584 valores comparados por run) |
| 9 | Artefatos `compare_V5a.json`/`bench_V5a.json`/`ratchet_pending/V5a.json` existem e batem com o medido | OK | meu run regenerou os três byte-idênticos aos do worker (`git diff HEAD` vazio); `ratchet_pending` vazio = plano ("nenhuma métrica nova") |
| 10 | Escopo de arquivos (só os editáveis) | OK | `git diff pre-V5a` + untracked: apenas `k_gdn.rs`, `k_gdn_pre.metal`, `v5a_gdn_pre.rs` e os 3 artefatos; resto do diff = outras fatias em paralelo |
| 11 | Proibições: sem buffer de peso por cópia, sem peso f32 materializado, sem atomics em redução, sem threshold relaxado, sem editar `k_gdn_rec.metal` | OK | pesos lidos no-copy como BF16 empacotado (`gdn_bf16_element` sobre `device const uint32_t*`); ativações f32 pequenas (máx. 4×8192×4 B = 128 KB); `simd_sum` (butterfly xor) nas reduções; tiers do harness = §2 do plano, sem relaxamento; `k_gdn.metal`/`k_gdn_rec.metal` intocados |
| 12 | Fidelidade ao oráculo (`gdn.rs:542-737` `emu_stages`) | OK | ver §5 — conferi linha a linha: acumulação f32 de 4 taps em ordem + um arredondamento BF16; atualização do estado = concat(estado, qkv); L2 com `simd_sum` xor e `rsqrt` f32; `gates` = `round_bf16(a+dt_bias)`, softplus com as mesmas fronteiras BF16 do oráculo, `g` f32 com `exp` preciso (variante B da E1: `metal::exp`, não `fast::exp`), `beta` = `sigmoid_bf16` |

## 4. Falhas de outras fatias (registradas, não reprovadas)

Conforme a regra de atribuição do COMMON (lotes paralelos {V2a, V5a, V7, V8a}):

- `error: could not compile gpu (test "v8a_qmv_wide") ... cannot find macro ensure_eq` — arquivo `engine/crates/gpu/tests/v8a_qmv_wide.rs` (V8a, worker#2 em curso). Nada a ver com V5a.
- `k_attn::tests::kernel_source_has_every_kernel` FAILED (`crates/gpu/src/k_attn.rs:620`, "helper de outra fatia (round_to_bf16() não pode aparecer aqui") — guarda da própria V7 sobre `k_attn.metal`, em edição. Não é regressão causada pela V5a: `k_gdn_pre.metal` e `k_gdn.rs` não contêm `round_to_bf16` (os testes da V5a, incluindo os 3 unitários de `k_gdn`, passaram).

## 5. Problemas encontrados

- **P-1 (Média, processo) — `docs/tasks/_worker_reports/V5a.md` ausente.** O worker não (ou ainda não) escreveu o relatório exigido pelo `COMMON.md` do worker. Correção exigida: escrever o relatório com 'Modelo worker: <modelo>' antes do commit `V5a PASS`. Não invalida o veredito: todos os gates e critérios foram reproduzidos pelo juiz, e os artefatos são byte-idênticos aos meus (prova de que foram gerados pelo gate real, não à mão).
- **P-2 (Informativo) — `log1p` por série de Taylor no MSL** (`k_gdn_pre.metal`, `gdn_log1p`): para x < 1/16 o kernel usa 4 termos de Taylor em vez do `ln_1p` do oráculo. Em tese pode divergir 1 ULP f32 antes do arredondamento BF16; na medição, `softplus` e os tensores dela derivados ficaram com `max_ulp_bf16 = 0` em 16,38M elementos. Nenhuma correção exigida; registrar se um dia aparecer 1 ULP em BF16 (continuaria dentro do T1).
- **P-3 (Informativo) — `1.0f / sqrt(...)` em f32** na norma L2 vs `rsqrt` via f64 do oráculo (`gdn.rs:596-598`): idem, absorvido pelo arredondamento BF16 (medido ulp 0, T1 permite ≤ 1).

## 6. Veredito

Gates da fatia reproduzidos pelo juiz: PASS (3.476/3.476 comparações com mismatch 0 e 0 ULP BF16, 312 passos P3 encadeados nas camadas 0 e 12, determinismo bit-idêntico, ratchet OK). Falhas do `cargo test --workspace` atribuídas a fatias em paralelo (V8a compile, V7 guarda) e excluídas da reprovação; tudo o que é da V5a está verde. Critérios numéricos do plano atingidos com folga (T0 exato em conv/estado; T1 com 0 ULP medido). Só um problema de processo (relatório do worker ausente), que não viola aceite.

VERDICT: PASS