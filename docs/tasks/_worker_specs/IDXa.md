# Worker IDXa — T-IDX parte 1: indexer QSA com oráculo CPU e cap configurável

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` (regras: lock `lockf -k /tmp/llmh-pack.lock`, release, AC, git só leitura, honestidade, relatório com "Modelo worker: <modelo>") e depois:

1. **Contexto do bloqueio:** o servidor do engine rejeita prompt + geração acima de **2.048 tokens** (`docs/ADRs/004-metal-backend.md` §6, `docs/benchmarks/2026-12-xx-gate-v1.md` §lacunas, `docs/tasks/_worker_reports/V16a.md`). Por isso TTFT 8K/32K e a janela de 65.536 estão **n/d**. A trilha T-IDX é `IDXa` (indexer QSA CPU-oráculo) → `IDXb` (indexer GPU para contexto > 2048), ver `docs/reviews/2026-12-12-plano-v1-fatias.md` l. 136 e §S10.
2. **Oráculo de referência:** `qwen4_exp.py` (fonte da verdade, `C_conv = 8192`, RoPE parcial de 64 dims com θ = 1e7) e `docs/reference/mlx-0.32.2-quantized-dispatch.md`.

## Escopo desta fatia (só IDXa; IDXb fica para depois)

- **Escrever a SPEC** `docs/tasks/IDXa-spec-indexer-qsa.md`: o que o indexer QSA faz no modelo de referência (`qwen4_exp.py`), entradas/saídas, precisão, custo por token, e a interface Rust proposta em `engine/crates/gpu/src/blk_qsa.rs` (tipos, buffers, assinatura), com caminho de fallback quando o contexto ≤ 2048 (comportamento de hoje preservado bit-exato).
- **Implementar o oráculo CPU** do indexer no crate de referência (`engine/crates/model`, ao lado de `mlx_emu.rs`), com teste de paridade contra `qwen4_exp.py` (dump/npy) nos tiers T0/T1: `rel_l2` e top-k.
- **Tornar o cap do KV configurável:** o cap de 2.048 hoje é fixo. Torne-o um parâmetro explícito (flag/env + campo estruturado em `/health`), validado por teste. **Não** libere o contexto longo ainda se a T-IDX não estiver pronta: o servidor pode aceitar o cap maior apenas quando a flag de indexer estiver ligada, e deve recusar com erro claro quando não estiver.
- **Não faça:** benchmark de GPU concorrente (outro worker pode estar medindo prefill); rodar `cargo test` de GPU sem o `lockf`; editar `docs/tasks/`, `run_one.py`, `docs/benchmarks/ratchet.json`.

## Gate

- `cargo test --workspace` verde; teste novo do oráculo do indexer passando com `ensure!`.
- Teste do cap: contexto > cap pedido → erro estruturado; cap configurado e indexer desligado → mesma recusa; contexto ≤ 2048 → bit-exato como hoje.
- `python3 docs/tasks/_runner/ratchet.py check` OK.

## Artefatos

- `docs/tasks/IDXa-spec-indexer-qsa.md` (spec), código no worktree, relatório `docs/tasks/_worker_reports/IDXa.md` (o que mediu, o que não mediu, riscos para a IDXb).
