//! Ponto de entrada do binário `serve`.
//!
//! O servidor depende do engine Metal, então só existe no macOS. Fora dele o
//! binário compila e sai com erro explicativo, para que `cargo build` e
//! `cargo test` do workspace funcionem no Linux (fase C0 de
//! `docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md`).

#[cfg(target_os = "macos")]
include!("serve.rs");

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("serve: este binário precisa do backend Metal e só roda no macOS");
    std::process::exit(2);
}
