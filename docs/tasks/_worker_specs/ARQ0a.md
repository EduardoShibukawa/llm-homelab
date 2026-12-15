# ARQ0a — Toolchain fixo e motivos nos `#[ignore]`

Leia `ARQ-COMMON.md`. Recurso: compila (CPU); não rode junto com medições de tempo de outra fatia.

## Alvo
1. `engine/rust-toolchain.toml` fixando a versão **atualmente instalada** (`rustc --version`; não atualize), com `components = ["rustfmt", "clippy"]`.
2. Os 33 `#[ignore]` sem motivo viram `#[ignore = "<motivo>"]` (ex.: `"pack + GPU: rodar com lockf, --release, --test-threads=1"`). Listagem: `grep -rn '#\[ignore\]' engine/crates --include='*.rs'`.

## Posse
`engine/rust-toolchain.toml` (novo); só a linha do atributo `#[ignore]` nos arquivos de teste listados.

## Gates
G-build. `cargo test -- --list --ignored` lista os mesmos testes antes e depois (anexe o diff das listas, vazio).
