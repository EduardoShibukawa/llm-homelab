# AGENTS — crate `gpu`

Motor Qwen4 em Metal. Este arquivo é o guia curto para quem vai mexer neste
crate. Ele **não** substitui `engine/ARCHITECTURE.md`.

## Leia antes de mexer

| Documento | Para quê |
|---|---|
| [`engine/ARCHITECTURE.md`](../../../engine/ARCHITECTURE.md) | visão geral do runtime em camadas, codemap e invariantes |
| [`docs/ADRs/006-engine-layered-runtime.md`](../../../docs/ADRs/006-engine-layered-runtime.md) | autoridade do desenho (o porquê) |
| [`docs/reference/kernel-conventions.md`](../../../docs/reference/kernel-conventions.md) | onde vive o MSL, nomes de kernel, threadgroups, teste de paridade de cada família |
| [`docs/reference/numeric-conventions.md`](../../../docs/reference/numeric-conventions.md) | tolerâncias, `f32` vs BF16, E1(b), determinismo |
| [`docs/reference/rust-perf-conventions.md`](../../../docs/reference/rust-perf-conventions.md) | onde o tempo vai; como medir (A/B) |
| `engine/crates/gpu/src/lib.rs:12`–`:39` | mapa módulo → fatia dona |

## Como testar

```bash
# gate de pack (GPU + pack real; sem --ignored o teste é PULADO em silêncio)
# o artefato compare_*.json vai para docs/tasks/TASK-003-artifacts/
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" lockf -k /tmp/llmh-pack.lock \
  cargo test -p gpu --release --test v1_qmv -- --ignored --nocapture --test-threads=1

# suíte do crate
cargo test -p gpu --release

# suíte do workspace (alvo do ratchet)
cargo test --workspace --release
```

Regras do projeto (`AGENTS.md`):

- GPU sob `lockf -k /tmp/llmh-pack.lock`, **sem outro processo de GPU**.
- Prefill serial: `--test-threads=1`.
- Sinais no `status.txt` ancorados: `grep -qE "^[0-9-]+ [0-9:]+ <F> PASS$"`.
- Sem push/deploy. `docs/benchmarks/ratchet.json` só muda por decisão do owner.
- Não rode `cargo clean`.

Cada gate mede uma família de kernel; o mapa **família → teste → artefato** está
em [`docs/reference/kernel-conventions.md` §4](../../../docs/reference/kernel-conventions.md).

## O que não pode quebrar

1. **Determinismo.** Kernels não usam atômicas
   (`engine/crates/gpu/src/k_fused.rs:6`,
   `engine/crates/gpu/src/verify.rs:3688`–`:3691`). O argmax usa ordem total
   (empate → índice menor) para não depender do agendamento
   (`engine/crates/gpu/src/blk_top.rs:24`–`:29`).
2. **A aritmética do MSL.** `#pragma METAL fp contract(off)`, sem `fast::`, sem
   `rsqrt`, uma única `fma(`, e `simd_sum` (árvore xor) onde o MLX também usa
   árvore — testado em
   `engine/crates/gpu/src/k_elem.rs:540`–`:547`.
3. **A ordem de concatenação das translation units.** `kernel_source()` concatena
   várias fontes em uma ordem **semântica**
   (`engine/crates/gpu/src/metal_engine.rs:2092`–`:2113`,
   `engine/crates/gpu/src/k_fused.rs:194`–`:223`). Não reordene.
4. **As renomeações file-scope.** Helpers compartilhados entre fatias são
   renomeados por região (`engine/crates/gpu/src/blk_gdn.rs:587`–`:602`,
   `engine/crates/gpu/src/blk_moe.rs:785`–`:820`). Um helper novo precisa de
   nome único ou de entrada na lista.
5. **A fronteira de precisão.** Estado recorrente (GDN, PLE) é `f32`; KV cache
   na GPU é BF16; pesos vêm quantizados. Ver
   [`numeric-conventions.md` §4](../../../docs/reference/numeric-conventions.md).
6. **Os floors e limites published.** P3 é `KL ≤ 0,212894` e `top-1 ≥ 0,8926`;
   E1(b) avalia só a primeira divergência e passa com margem `≤ 2 ULP` BF16.
   Ver
   [`numeric-conventions.md` §3](../../../docs/reference/numeric-conventions.md).
7. **O `model` é o oráculo.** O crate `model` fica congelado como oráculo CPU:
   nenhuma fatia Metal edita `model/src` (exceção única e declarada: o oráculo
   CPU da MTP, na V13a) — `engine/crates/gpu/src/lib.rs:7`–`:10`.
8. **O ratchet.** Uma regressão acima do `best` da máquina bloqueia, mesmo que
   o limite absoluto do plano passe
   (`docs/tasks/_worker_specs/TIDX-COMMON.md`).

## Convenções para código novo

- MSL de um kernel fica em `engine/crates/gpu/kernels/*.metal` e é embutido com
  `include_str!` **no próprio módulo** (`engine/crates/gpu/src/lib.rs:41`,
  `:96`–`:99`). Não concatenar MSL "na mão" em outro crate.
- Tamanho de threadgroup é sempre uma `pub const` nomeada no módulo Rust
  (`THREADS_PER_THREADGROUP`, `ELEM_THREADS`, `ARGMAX_THREADS`, …). Nunca um
  literal no dispatch.
- Nome do kernel: `k_<op>_<dtype>_<variant>`; o nome literal aparece na MSL e é
  repetido como `pub const KERNEL_*` no módulo Rust.
- Cada kernel novo precisa de um gate de paridade, ou de uma entrada explícita
  na tabela "família → teste" de
  [`kernel-conventions.md` §4](../../../docs/reference/kernel-conventions.md).
- O harness de paridade imprime **uma linha JSON por tensor** e grava o
  artefato `compare_<FATIA>.json` (`engine/crates/gpu/src/harness.rs:3`–`:9`).
  É esse artefato que o juiz e o ratchet leem.
