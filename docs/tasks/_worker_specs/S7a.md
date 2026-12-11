# Worker S7a — Parser de tool-call + goldens

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S7a** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "S7a", ≈ linhas 512-527).

Notas:
- `/tmp/mtplx-clean-v2` já existe (extração limpa de `3e6782b2`) e o gerador de goldens roda com `PYTHONPATH=/tmp/mtplx-clean-v2` usando `/Users/shibuka/Projetos/mtplx/.venv/bin/python`. O gerador NÃO carrega modelo; só usa `$PACK/encoding_qwen4.py` (importe por caminho) e/ou o tokenizer — sem MLX, e sem precisar do lock.
- Siga o padrão dos goldens/testes existentes em `engine/crates/tokenizer/tests/golden_tokenizer.rs` e `golden_encoder.rs` (mesma forma de localizar os goldens).
- Você só edita os arquivos listados na fatia (e a linha `pub mod toolcall;` em `engine/crates/tokenizer/src/lib.rs`).
- O gate usa `--ignored` mas não toca o pack; não precisa de lockf.
