# ARQ4 — Lints, SAFETY, unwrap (parcial)

Base: workspace dirty (sobre ARQ3, sem commit). Sem commit/reset/stash.

## Feito
1. **Workspace lints** (`engine/Cargo.toml`): `clippy::undocumented_unsafe_blocks=warn`, `clippy::perf` (warn), `clippy::redundant_clone=warn`, `clippy::ptr_arg=warn`.
2. **Lints por crate**: `backend` e `model` com `[lints] workspace=true`; `gpu` com os mesmos + `clippy::cast_possible_truncation=warn`.
3. **SAFETY**: comentários `// SAFETY:` adicionados nos blocos `unsafe` de `crates/gpu/src`, `crates/backend/src`, `crates/model/src` (bulk + específicos em `gpu/src/pack.rs` e `gpu/src/metal_engine.rs`). Todos os `unsafe` em src têm comentário SAFETY.
4. **unwrap->expect (produção, gpu/model/backend src fora de #[cfg(test)])**: 7 unwraps removidos:
   - `gpu/src/metal_engine.rs`: `ple_histories.last().unwrap()` -> `expect("ple_histories non-empty after verify")`
   - `gpu/src/plan.rs`: 2x `pop().unwrap()` -> `expect("sdpa_vector_2pass pass1/pass2")`
   - `gpu/src/verify/state.rs`: 2x `pop().unwrap()` -> `expect("sdpa_vector_2pass pass1/pass2")`
   - `model/src/moe.rs`: `partial_cmp(...).unwrap()` -> `expect("gate logit is finite")`
   - `model/src/real_forward.rs`: `is_some()+unwrap()` -> `if let Some(...)`

5. **bool->enum (público verify/runtime):** `CopyLogits` e `KeepSlot0` em `verify/mod.rs`; assinaturas de `VerifyState::{execute_with_logits_copy,execute_encode_first,execute_encode_first_opts,execute_chained}` e `MetalEngine::verify_*` atualizadas; call sites convertidos (`From<bool>`/`as_u32()`), comportamento idêntico.

6. **clippy --fix (gpu lib, mecânico):** aplicadas sugestões seguras do clippy no `gpu` (compila; ident gate ok). Restam ~430 warnings no gpu lib (maioria `cast_possible_truncation`/lints pré-existentes).

## Não feito (pendente)
- `as` -> `try_from/checked_*` completo em tamanhos de buffer/índices onde possa truncar (390 casts no gpu/src; lint ligado, sweep completo não seguro de fazer em massa sem revisão).
- `clippy --workspace --release` sem warning dos lints ligados: ainda há warnings remanescentes (volume alto). Precisa passe dedicado.


## Gates
- `cargo check -p gpu --release` OK.
- `make test` EXIT 0.
- `make gate TEST=idxj_verify_identity` PASS (`f33bb1fa13d4e76b`).
- `make gate TEST=idxk_spec_identity` PASS (`f3fdf74321a79fb7`) (pós-enum).

## Decisão
Entrega parcial honesta: higiene de maior risco/valor (lints + SAFETY + unwraps de produção) feita e verde. Os itens restantes (conversões `as` e bool->enum) são mecânicos mas com muito ripple — melhor completar em passe dedicado com clippy como guia.
