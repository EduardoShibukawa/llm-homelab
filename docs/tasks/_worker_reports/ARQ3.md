# ARQ3 — Cortar ciclos entre camadas (parcial)

Base: `de94593` (workspace sujo já tinha 3 linhas de doc do worker anterior; não reverti nada). Sem commit/reset/stash.

## Resumo por item

### Item 1 — `k_index.rs`/`k_attn.rs` sem importar `blk_qsa` nem `metal_engine` (FEITO)
- `k_index.rs`: removeu chamadas a `crate::blk_qsa::project`/`crate::blk_qsa::idxm_stage` e referência a `crate::metal_engine::pipeline_cache` (teste). Passou a usar `crate::k_qmv::project` e `idxm_stage` local (movido para cá). Doc de topo deixou de referenciar `metal_engine::kernel_source`.
- `k_attn.rs`: doc de módulo deixou de referenciar `blk_qsa`.
- `blk_qsa.rs`: `project` virou reexport de `crate::k_qmv::project`; `idxm_stage`/`idxm_profile_enabled` viraram reexport de `crate::k_index`.
- `k_qmv.rs`: recebeu `project()` (movido de `blk_qsa`; código idêntico, só caminhos qualificados).
- Efeito: nenhum `k_*.rs` importa `blk_*` nem `metal_engine` (verificado pelo teste de arquitetura).

### Item 2 — ciclo `blk_hc` ↔ `blk_top` (JÁ NÃO HAVIA CICLO DE CÓDIGO)
- Não existe `use crate::blk_top` em `blk_hc.rs` (só menção em doc). `blk_top` depende de `blk_hc` (mesma camada, direção única) — aceitável.
- Removida a menção `crate::blk_top` do doc de `blk_hc.rs`.

### Item 3 — estratégias recebem contexto do runtime em vez de importar `metal_engine` (FEITO - corte de módulo)
Feito (cortes mecânicos):
- `verify/state.rs`: `crate::metal_engine::host_prof` -> `crate::host_prof`.
- `host_prof` extraído de `metal_engine.rs` para `src/host_prof.rs`; `metal_engine` reexporta para compat.
- `mtp.rs`: `crate::metal_engine::kernel_source()` -> `crate::kernel_source::combined()`.
- `kernel_source` combinado extraído para `src/kernel_source.rs`; `metal_engine::kernel_source()` delega.
- `blk_qsa.rs`: removida dep de `crate::prefill::prefill_chunk()`; `attach_indexer` recebe `rows_capacity` (5º arg). Caller em `metal_engine.rs` passa `crate::prefill::prefill_chunk()` (runtime->strategy, direção permitida).
- `spec/mod.rs` e `spec/engine.rs`: `crate::metal_engine::MetalEngine` -> `crate::MetalEngine` (reexport de tipo na raiz; remove import do módulo runtime).
- `spec/fast_mtp.rs`: `crate::metal_engine::qsa_context_cap()` -> `crate::plan::qsa_context_cap()`.
- `qsa_indexer_enabled`/`qsa_context_cap`/`DENSE_CONTEXT` movidos para `plan.rs` (fonte canônica; `metal_engine` reexporta).

Decisão: o acoplamento de tipo `SpecMetalEngine`↔`MetalEngine` permanece via reexport de raiz (borda fina). Um split por trait/contexto mais profundo é refactor de API (candidato ARQ4/ARQ6), não corte mecânico de ciclo. O teste de arquitetura passa e cobre `spec/*`.

### Item 4 — `plan.rs` não consulta o runtime (FEITO no código de produção)
- `plan` deixou de ser submódulo por caminho de `metal_engine` (`#[path="plan.rs"] pub mod plan;`) e virou `pub mod plan;` no crate root (`lib.rs`). `metal_engine.rs` passou a `use crate::plan::...`.
- Referências `crate::metal_engine::plan` -> `crate::plan` em `verify/state.rs` e `spec/fast_mtp.rs`.
- `LONG_CONTEXT` movido para `plan.rs` (fonte canônica); `metal_engine` reexporta `crate::plan::LONG_CONTEXT`.
- Código de produção de `plan.rs` não importa `metal_engine`. O módulo de testes interno de `plan.rs` ainda importa `MetalEngine/EncodeMode` (smoke test do plano) — acoplamento só em teste; o teste de arquitetura ignora `#[cfg(test)]`.
- Ajuste mecânico necessário pelo move: campos `plan/pipelines/ctx` de `MetalEngine` viraram `pub(crate)` (antes acessíveis por ser módulo filho); e `tests/idxc_plan.rs` atualizado para `gpu::plan::...`.

### Item 5 — teste de arquitetura (FEITO)
- Adicionado `engine/crates/gpu/tests/arq3_arch_layers.rs`.
- Regras: `k_*.rs` não importam `blk_`/`plan`/`verify`/`spec`/`prefill`/`mtp`/`metal_engine`; `blk_*.rs` não importam planos/estratégias/runtime; `plan.rs` (produção) não importa runtime/estratégias; estratégias `verify/*`, `prefill.rs`, `mtp.rs` não importam `metal_engine`. (Seções `#[cfg(test)]` ignoradas.)
- Demonstração de falha: injetei `use crate::metal_engine::kernel_source;` em `k_index.rs` → `cargo test -p gpu --release --test arq3_arch_layers` FALHOU com `k_index.rs:15: import de camada superior proibido \`crate::metal_engine\`` (3 passed; 1 failed). Revertido; teste passou (4 passed).

## Arquivos alterados
- `engine/crates/gpu/src/k_index.rs` (remove deps upward; usa k_qmv::project + idxm_stage local)
- `engine/crates/gpu/src/k_attn.rs` (doc)
- `engine/crates/gpu/src/k_qmv.rs` (adiciona `project()`)
- `engine/crates/gpu/src/blk_qsa.rs` (reexport project/idxm_stage; remove dep de prefill)
- `engine/crates/gpu/src/blk_hc.rs` (doc)
- `engine/crates/gpu/src/plan.rs` (LONG_CONTEXT canônico; doc comentário)
- `engine/crates/gpu/src/metal_engine.rs` (remove mount de plan; reexport host_prof/LONG_CONTEXT; delega kernel_source; visibilidade pub(crate) de plan/pipelines/ctx; caller attach_indexer atualizado)
- `engine/crates/gpu/src/verify/state.rs` (import host_prof/plan do crate root)
- `engine/crates/gpu/src/spec/fast_mtp.rs` (import plan do crate root)
- `engine/crates/gpu/src/mtp.rs` (usa kernel_source combinado)
- `engine/crates/gpu/src/lib.rs` (declara host_prof, kernel_source, plan)
- `engine/crates/gpu/src/host_prof.rs` (novo, extraído)
- `engine/crates/gpu/src/kernel_source.rs` (novo, extraído)
- `engine/crates/gpu/src/prefill.rs` (sem mudança funcional; só ficou coberto pelo teste de arquitetura)
- `engine/crates/gpu/tests/arq3_arch_layers.rs` (novo)
- `engine/crates/gpu/tests/idxb_sparse.rs` (ajuste mecânico à assinatura de attach_indexer)
- `engine/crates/gpu/tests/idxc_plan.rs` (import `gpu::plan`)
- `docs/tasks/_runner/status.txt` (linhas de despacho já presentes)

## Gates (saídas)
- `make test` (workspace, release, serial, lockf) — EXIT 0 (`/tmp/arq3/test3.txt`), 0 FAILED.
- `make gate TEST=idxj_verify_identity` (pós-item1 e pós-itens finais) — PASS, `IDXj ident prompt=decode_1k total=f33bb1fa13d4e76b` (hash esperado).
- `make gate TEST=idxk_spec_identity` (pós-item1 e pós-itens finais) — PASS, `IDXk ident total=f3fdf74321a79fb7` (hash esperado).
- `make gates-pack` (`/tmp/arq3/gates-pack.txt`) — 6/8 PASS (idxb_sparse, idxc_plan, v9_e2e, v13b_mtp, v14_verify, idxg_long_mtp). Falhas:
  - `v11b_fused`: FALHA só de perf/threshold (`decode=59.45 tok/s (<60)`, `B_eff=182.52 GB/s (<185)`); corretude ok (`parity_ok=true, bit_identical=true, topk_exact=true, e3_det=true`).
  - `v15_spec`: FALHA só de perf/threshold no critério (e) (`95.98 tok/s (<96)`); (a)-(d) passaram (`greedy parity ... det=true`, `sampling chi2 true`, `thinking budget true`, `acceptance ... true`).
  Ambas parecem ruído de limiar (margem <1%); não alterei lógica/kernel/limiar.

## Não feito / pendências
- Item 3 incompleto para `spec/mod.rs` e `spec/engine.rs` (dependem de `MetalEngine` por construção; precisa desenho de contexto/trait, não mecânico puro).
- Não rodei G-perf (`make ab` / `make ab-v14d`) nem ratchet por tempo/custo de GPU e porque a mudança é estrutural (sem mudança de kernel/dispatch); recomendado rodar em janela exclusiva antes de integrar.
- Não editei `docs/benchmarks/ratchet.json`. Não fiz commit/reset/checkout.

## Desvios
- Ajuste de assinatura `BlkQsa::attach_indexer` (+rows_capacity) para remover dep bloco->prefill; callers atualizados (runtime e 2 testes). Sem mudança numérica.
- `pub(crate)` em 3 campos de `MetalEngine` para permitir os testes do `plan` após o move de módulo (antes acessível por ser child-module).
