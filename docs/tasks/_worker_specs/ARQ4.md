# ARQ4 — Lints, `SAFETY`, `unwrap` e conversões

Leia `ARQ-COMMON.md`. Recurso: **janela exclusiva**. Depende de ARQ2.

## Alvo
1. **`[workspace.lints]`** em `engine/Cargo.toml`:
   - `clippy::undocumented_unsafe_blocks = "warn"`;
   - `clippy::perf`;
   - `clippy::redundant_clone`;
   - `clippy::ptr_arg`;
   - `clippy::cast_possible_truncation = "warn"` no crate `gpu`.
2. **`SAFETY:`** em todos os blocos `unsafe` de produção (hoje 62 blocos e 24 comentários). Explique o invariante real; nada de comentário genérico.
3. **`unwrap()` → `expect("contexto")` ou `?`** em código de produção (não em testes).
4. **Conversões:** `as` → `try_from`/`checked_*` em tamanhos de buffer e índices onde possa truncar. Onde o `as` é seguro por construção, deixe um comentário curto ou `debug_assert!`.
5. **Enums no lugar de `bool`** em assinaturas públicas (`keep_slot0`, `copy_logits`, …), sem mudar o comportamento.

## Posse
Ampla: crates `gpu`, `backend` e `model` (só as linhas tocadas).

## Gates
G-build, G-ident, G-pack, G-perf. `cargo clippy --workspace --release` sem warning novo dos lints ligados (ou lista justificada).
