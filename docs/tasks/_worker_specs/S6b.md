# Worker S6b — Server: thread do motor, SSE, non-stream, stop (MockEngine)

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S6b** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "### S6b") por inteiro, mais a linha da fatia na tabela da seção 3 (detalhes arquiteturais, com caminhos em `/tmp/mtplx-clean-v2/mtplx`).

Fundação disponível (S0): `harness_io` (npy/métricas/ParityReport), `model::qlinear` (QLinear/DenseBf16, rayon), `model::precision`, `model::engine_api`. Reuse-os; não reinvente dequant. Stubs de módulos já existem em `engine/crates/model/src/` com `pub mod` em lib.rs — edite SÓ os seus arquivos listados na seção da fatia.

Outros workers editam outras fatias em paralelo no mesmo crate. Você é o único dono do crate `server`. Use `model::engine_api::{LmEngine, MockEngine}` e o encoder de `tokenizer`.

Gate: exatamente o da seção da fatia, mais `cd engine && cargo test --workspace` verde. Grave `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S6b.json` quando a fatia for de paridade.
