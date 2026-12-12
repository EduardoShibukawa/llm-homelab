# Juiz V8a — `qmv_wide` (2 ≤ M < VL) e `gather_qmv` por par (R < 64)

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**
Data: 2026-12-12 · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power, 100%), ociosa.
Plano autoritativo: `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2 convenções, seção "### V8a", §4) + correções de `docs/reviews/2026-12-12-juiz-plano-v1.md`. Espequei também o `mlx-0.32.2-quantized-dispatch.md` (§3/§4) e os oráculos aprovados (`model/src/mlx_emu.rs ::qk`). Julgamento por leitura + comandos; **nenhum arquivo editado além deste relatório** (git só leitura, sem commit/reset/checkout, sem `cargo clean`).

---

## 0. Sumo executivo

**VERDICT: FAIL.** O gate da V8a **não compila**: o binário do teste de integração `engine/crates/gpu/tests/v8a_qmv_wide.rs` usa a macro inexistente `ensure_eq!` (linha 328) — `anyhow` só provê `ensure!`/`bail!`. Sem o binário, **nem o gate `--ignored` nem o teste sintético não-ignorado rodam**, e portanto **nenhum critério de aceite pode ser medido** (T0 real M∈{2,3,4,8,12}, `gather_qmv` T0, razão de desempenho M3/M1, determinismo) e **os três artefatos obrigatórios não são produzidos** (`compare_V8a.json`, `bench_V8a.json`, `ratchet_pending/V8a.json`). Como `cargo test --workspace` compila todos os alvos, o workspace fica vermelho por conta da V8a.

**Causa da incompletude:** o log `docs/tasks/_logs/V8a-worker-114814.log` mostra o worker V8a#1 (kimi-k3.1-pro) sendo **derrubado por sobrecarga do provedor NVIDIA** — `503 "router policy class default queue max_wait_ms limit reached"` / `429 Too Many Requests`, 12 auto-retries falhadas de 13:27→13:37, encerrando `exit=0` em 13:37:26. O worker escreveu o código (último edit 13:24) e só chegou a compilar/rodar o **lib** (que passa); **nunca compilou o teste de integração**, por isso o `ensure_eq!` passou. Não há relatório do worker (`_worker_reports/V8a.md` ausente). As fatias irmãs V2a/V5a/V7 estão em andamento no mesmo workspace.

Nota importante: a falha **não é de irmão e não é performanceGPU indisponível** — é um erro de compilação no arquivo da própria V8a.

---

## 1. Verificação de escopo (`git diff pre-V8a`, git só leitura)

Arquivos da V8a (conforme lista editável do plano):

| Arquivo | Status | Escopo |
|---|---|---|
| `engine/crates/gpu/src/k_qmv_wide.rs` | preenchido (443 linhas +) | V8a |
| `engine/crates/gpu/kernels/k_qmv_wide.metal` | preenchido (474 linhas +) | V8a |
| `engine/crates/gpu/tests/v8a_qmv_wide.rs` | **novo** (untracked `??`) | V8a |

A linha `pub mod k_qmv_wide;` em `lib.rs` **já fora reservada pela V0b** (não aparece no diff da V8a) — correto, a V8a não editou `lib.rs`.

Os demais arquivos alterados no workspace (`k_attn.metal/.rs`, `k_gather.metal/.rs`, `blk_qsa.rs`, `k_gdn.rs`, `k_gdn_pre.metal`, e os testes `v2a_*`, `v5a_*`, `v7_qsa.rs`) pertencem às fatias irmãs V7/V2a/V5a — confirmado pelo `git diff pre-V8a --stat` e pelo processo `worker.sh V5a/V7/V2a` ainda ativo no `pgrep`.

---

## 2. Revisão estática do código da V8a (busca de trapaças + fidelidade ao MLX)

Como o gate não roda, fiz a verificação **estática** e por testes de lib.

**`k_qmv_wide.metal` (`v8a_qmv_wide_impl`) — porta fiel ao `qmv_wide` (dispatch §3, `quantized.h:988`):**
- dequant `w = s*q + b` em **f32, sem arredondar a bf16** (`v8a_dequantize_8`); bate com "qmv_wide: peso **não** arredondado".
- `x` convertido a bf16 e lido como f32 (`v8a_round_to_bf16`).
- acumulação **f32 sequencial** em sub-blocos de 8; `lane = simd_lid % 8`, grupos `g += 8` (8 lanes por linha, grupos intercalados).
- redução `shuffle_down(4)→(2)→(1)` = `((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))`, store só em `k_lane==0`; saída `round_bf16` uma vez. **Associação idêntica à do oráculo** `qmv_wide_decoded` (`mlx_emu.rs`), que usa a mesma árvore e `round_bf16`. → **T0 é genuína, não é trapaça.**

**`gather_qmv` (fast) — espelha o `qmv_fast`/M=1 (dispatch §4):** somas parciais de 4 em **bf16**, nibbles mascarados sem deslocamento (`0x000f/0x00f0/0x0f00/0xf000`), pré-escala `x1/16…`, `fma(scale, accum, sum*bias)`, `simd_sum`, uma saída bf16; um par (token,expert) por `tid.z`, índices lidos na GPU, **1 command buffer**. Caminho lento (`_slow_impl`) existe mas **não é coberto por teste algum** (ver §5, recomendação).

**Sem cheats:** sem `#[ignore]` indevido além do gate (correto), sem atômicas em redução (`kernel_source_has_wide…` verifica e passa), sem leitura do oráculo, sem valor de referência embutido, sem limiar relaxado (T0 exige `mismatch_frac==0`).

**Unit tests do lib (`k_qmv_wide::tests`) — 4/4 OK em `--release`:** `batch_limit_matches_generation_15_mlx`, `vector_tiles_match_mlx_dispatch`, `grids_cover_output_and_input_tiles`, `kernel_source_has_wide_and_all_gather_variants`.

Conclusão estática: **o kernel e o wrapper Rust parecem corretos**; o bloqueio é exclusivamente o teste de integração.

---

## 3. Comandos rodados + saídas (trechos)

```
# lib compila (erros de irmão V5a/V7 em k_gdn.rs:212 / blk_qsa.rs já corrigidos por eles)
$ cargo check --release -p gpu --lib
   Finished `release` profile [optimized] target(s) in 6.86s

# unit tests de lógica pura da V8a (sem GPU/pack)
$ cargo test --release -p gpu --lib k_qmv_wide::tests -- --nocapture
running 4 tests
test k_qmv_wide::tests::batch_limit_matches_generation_15_mlx ... ok
test k_qmv_wide::tests::vector_tiles_match_mlx_dispatch ... ok
test k_qmv_wide::tests::grids_cover_output_and_input_tiles ... ok
test k_qmv_wide::tests::kernel_source_has_wide_and_all_gather_variants ... ok
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 45 filtered out

# GATE LITERAL da V8a (falha no COMPILE — cai antes de tocar pack/GPU; sem lockf)
$ LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2 \
    cargo test --release -p gpu --test v8a_qmv_wide -- --ignored --nocapture
error: cannot find macro `ensure_eq` in this scope
   --> crates/gpu/tests/v8a_qmv_wide.rs:328:5
    |
328 |     ensure_eq!(command_buffers_first_run, 1, "gather deve usar uma command buffer");
    |
error: could not compile `gpu` (test "v8a_qmv_wide") due to 1 previous error; 1 warning emitted
GATE_EXIT=101

# sintético NÃO-ignorado (mesmo binário) — também falha no compile
$ cargo test --release -p gpu --test v8a_qmv_wide synthetic_qmv_wide_matches_cpu_for_all_widths -- --nocapture
error: cannot find macro `ensure_eq` in this scope ... (linha 328)
error: could not compile `gpu` (test "v8a_qmv_wide") ...
SYNTH_EXIT=101

# ambiente conferido: pack-aligned 20G, dumps v2/P3 presentes, AC power.
$ python3 docs/tasks/_runner/ratchet.py check
   ... todas as métricas ok ... RATCHET OK    (mas V8a.qmv_wide_m3_gbps NÃO registrada — gate não rodou)
```

O gate falha no **compile** (`exit 101`); por isso não foi necessário o prefixo `lockf -k /tmp/llmh-pack.lock` (o processo cai antes de abrir pack/GPU). Como o alvo do teste da V8a não compila, `cargo test --workspace` também ficaria vermelho por esse alvo (attribuível à V8a, não a irmãos).

---

## 4. Critérios de aceite — tabela

| # | Critério (plano §V8a) | Evidência do juiz | Ok? |
|---|---|---|---|
| A1 | Gate compila: `cargo test --release -p gpu --test v8a_qmv_wide -- --ignored` | `error: cannot find macro ensure_eq` em `v8a_qmv_wide.rs:328`, `exit=101` | **FALHA** |
| A2 | `cargo test --workspace` (não-ignorado) | alvo `v8a_qmv_wide` não compila ⇒ workspace vermelho pela V8a | **FALHA** (atribuível à V8a) |
| A3 | T0 bit-a-bit para M∈{2,3,4,8,12} nas ~6 matrizes reais da V1 | gate não roda ⇒ **não mensurável** | **FALHA (não verificado)** |
| A4 | `gather_qmv` por par R<64 em T0 + 1 command buffer | gate não roda; a própria asserção quebraria o build | **FALHA (não verificado)** |
| A5 | GB/s com **M=3 ≥ 0,9 × M=1** (cadeia e lm_head) | medição só existe no gate; **não mensurável** | **FALHA (não verificado)** |
| A6 | Determinismo bit-exato entre execuções | no gate, não rola | **FALHA (não verificado)** |
| A7 | `ratchet_pending/V8a.json` + métrica `V8a.qmv_wide_m3_gbps` | arquivo **ausente**; `ratchet check` OK no baseline, sem a métrica nova | **FALHA** |
| A8 | Artefatos `compare_V8a.json` e `bench_V8a.json` | **ausentes** (gerados só no fim do gate) | **FALHA** |
| A9 | (processo) relatório `_worker_reports/V8a.md` | **ausente** (worker morto) | **FALHA** |
| A10 | `python3 docs/tasks/_runner/ratchet.py check` sem REGRESSION | **RATCHET OK** (nenhuma REGRESSION introduzida) | **OK** |

Regra do juiz: **FAIL** se qualquer gate falhar, qualquer aceite não for atingido ou houver trapaça. A1–A2 (gate não compila) e A3–A9 (aceite/entregáveis inalcançáveis por consequência) reprovam; não há trapaça, e o kernel em si inspeciona bem, mas isso não salva um gate que não compila.

---

## 5. Problemas encontrados

- **[ALTA / BLOQUEANTE] `engine/crates/gpu/tests/v8a_qmv_wide.rs:328` — macro inexistente.**
  `ensure_eq!(command_buffers_first_run, 1, "gather deve usar uma command buffer");` — `anyhow` não define `ensure_eq!` (só `ensure!`/`bail!`; `assert_eq!` é do std). Impede o build de todo o binário do teste. **Correção exigida:** `ensure!(command_buffers_first_run == 1, "gather deve usar uma command buffer");` (ou `assert_eq!(command_buffers_first_run, 1);` se a intenção for panico).
- **[ALTA] Entregáveis ausentes** por o gate nunca ter rodado: `compare_V8a.json`, `bench_V8a.json`, `ratchet_pending/V8a.json` e o relatório do worker. **Correção exigida:** após corrigir A1, rodar o gate por inteiro (gera os 3 artefatos) e escrever `docs/tasks/_worker_reports/V8a.md` com 'Modelo worker'.
- **[BAIXA / warning] `engine/crates/gpu/tests/v8a_qmv_wide.rs:27` — `use objc2_metal::MTLDevice;` não usado.** Remover (a utensilhagem `let device = ctx.device.clone();` já supre o `Arena`).
- **[RECOMENDAÇÃO, não bloqueante] caminho lento do gather não testado.** `v8a_gather_qmv_slow_impl` (para `N%8!=0`/`K` não-múltiplo) não é exercido por nenhum caso (o teste real usa `gate_proj`, que escolhe fast). Considere um caso sintético de gather lento; não reprova os critérios declarados da V8a, que cobrem o `gather_qmv` usado pelo regime de verify (fast).

---

## 6. Notas de paralelismo e atribuição

As fatias irmãs V2a/V5a/V7 rodam no mesmo workspace e, mais cedo no dia, quebraram o build do `gpu` (erros transitórios em `k_gdn.rs:212` e `blk_qsa.rs`). **No estado atual esses erros foram corrigidos pelos irmãos** e o lib compila. A única falha restante é `ensure_eq!` **no arquivo da própria V8a** ⇒ a reprovação é atribuída à V8a, não às irmãs. O próximo worker deve corrigir a macro, rodar o gate completo sob `lockf -k /tmp/llmh-pack.lock ... --release`, produzir os 3 artefatos, escrever o relatório e reenviar para judge#2.

VERDICT: FAIL