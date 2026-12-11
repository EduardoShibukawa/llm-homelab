# Worker S6a — Sampler completo (Rust, puro)

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S6a** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "S6a", ≈ linhas 425-448). Leia também `engine/crates/model/src/sampler.rs` e `generate.rs` atuais (preserve a API pública que `generate.rs` usa, ou ajuste só se necessário — mas você só pode editar `sampler.rs` e `tests/sampler.rs`; `generate.rs` não é seu: mantenha-o compilando).

Observação: o worker S0 está editando `lib.rs`, `Cargo.toml` e criando `tests/` do crate model ao mesmo tempo; NÃO edite esses. Crie o arquivo `engine/crates/model/tests/sampler.rs`. Se precisar de uma dependência de RNG, implemente SplitMix64/xoshiro você mesmo (sem dependência nova). Para o χ² implemente o cálculo manualmente (p>0.01 com 7 graus de liberdade: valor crítico χ²=18.475).

Referências do MTPLX (read-only): `/tmp/mtplx-clean-v2/mtplx/generation.py` linhas ~8131-8190 e `/tmp/mtplx-clean-v2/mtplx/sampling.py` (linhas 58-70, 235-347).
