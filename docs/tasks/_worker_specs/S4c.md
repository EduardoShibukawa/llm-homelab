# Worker S4c — Camadas 0–4

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (e siga) e depois implemente a fatia **S4c** do plano do juiz (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, seção "### S4c") por inteiro, mais a linha da fatia na tabela da seção 3 (detalhes arquiteturais, com caminhos em `/tmp/mtplx-clean-v2/mtplx`).

Fatias anteriores já aprovadas por juiz: leia os relatórios em `docs/tasks/_worker_reports/` e `docs/tasks/_judge_reports/` das fatias de que você depende, e REUSE as APIs que elas criaram (não reimplemente blocos; não edite arquivos de outras fatias exceto os listados na sua seção). Depende de S3d, S4a, S4b.

Gate: exatamente o da seção da fatia, mais `cd engine && cargo test --workspace` verde. Grave `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4c.json` quando a fatia for de paridade.
