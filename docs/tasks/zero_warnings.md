# Task ZERO-WARN — Zerar TODOS os warnings em `cargo check --release --workspace --tests`

**Objetivo:** Eliminar todos os warnings remanescentes (4 manifest + warnings em testes de `gpu` e `loader`) para deixar `main` 100% verde e com **0 warnings** em `cargo check --release --workspace --tests`.

## Arquivos permitidos
- `engine/crates/tokenizer/Cargo.toml`
- `engine/crates/loader/Cargo.toml`
- `engine/crates/harness_io/Cargo.toml`
- `engine/crates/server/Cargo.toml`
- `engine/crates/loader/src/lib.rs`
- `engine/crates/gpu/tests/v2a_router_gather.rs`
- `engine/crates/gpu/tests/idxn_prefill.rs`
- `engine/crates/gpu/tests/v4a_dense.rs`
- `engine/crates/gpu/tests/v1_qmv.rs`
- `engine/crates/gpu/tests/v3_elem.rs`
- `engine/crates/gpu/tests/idxm2_decode_ab.rs`
- `engine/crates/gpu/tests/idxj_verify_profile.rs`
- `engine/crates/gpu/tests/hf_load_smoke.rs`
- `engine/crates/gpu/tests/v2b_moe_block.rs`

*(Não alterar lógica de produção nem comportamento de testes; apenas silenciar/remover `mut` não usado, prefixar variáveis não usadas com `_`, remover ou anotar `#[allow(dead_code)]` em helpers/campos de teste não lidos, e adicionar `[lints]\nworkspace = true` nos 4 `Cargo.toml`.)*

## Lista exata de warnings
1. **Manifests (`missing [lints] to inherit [workspace.lints]`):** adicionar `[lints]` + `workspace = true` em `tokenizer`, `loader`, `harness_io`, `server`.
   *(Atenção: se `[lints] workspace = true` ativar algum lint novo em qualquer crate, verifique e corrija ou reporte.)*
2. **`crates/loader/src/lib.rs`:** `file` não usado (`:416`), campos não lidos em `ManifestEntry` (`:337`) e `Manifest` (`:354`).
3. **`crates/gpu/tests/v2a_router_gather.rs`:** `dumps` (`:877`), `mut` em `:1848`, `:1881`.
4. **`crates/gpu/tests/idxn_prefill.rs`:** `mut` em `:791`, `:815`, `:861`.
5. **`crates/gpu/tests/v4a_dense.rs`:** `mut` em `:338`, `:462`.
6. **`crates/gpu/tests/v1_qmv.rs`:** `mut` em `:364`, `:441`, `:442`.
7. **`crates/gpu/tests/v3_elem.rs`:** `fn fill_rows` não usado (`:317`).
8. **`crates/gpu/tests/idxm2_decode_ab.rs`:** `mut` em `:580`, `:627`.
9. **`crates/gpu/tests/idxj_verify_profile.rs`:** `mut` em `:562`.
10. **`crates/gpu/tests/hf_load_smoke.rs`:** variáveis `f`, `em`, `gm` não usadas.
11. **`crates/gpu/tests/v2b_moe_block.rs`:** método `public_order` não usado (`:536`).

## Verificação obrigatória (CPU-only)
1. `cd engine && cargo check --release --workspace --tests` — **exigido: 0 warnings, 0 erros!**
2. `cd engine && cargo test --release --workspace --lib -- --skip ignored` — **exigido: 0 failed!**

Reporte o `git diff --stat` e a contagem final de warnings (`0`).
