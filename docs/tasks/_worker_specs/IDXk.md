# Worker IDXk — fechar 1K ≥ 100 / 8K ≥ 95 no servidor (custo por token emitido)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, depois `docs/tasks/_worker_reports/IDXj.md` e `docs/benchmarks/2026-12-15-idxj-verify-cost.md`. Base: commit `641e117` (tag `judge-IDXij`).

## Ponto de partida (servidor, máquina quieta, depth 2 adaptativo, IDXj)
- 1K 95,6 tok/s · 8K 91,9 · 32K 88,5. ~10,5 ms por token emitido; ~1,76 token/passo; 18,5 ms/passo de parede, dos quais ~16,1 ms de verify GPU (k=1 em ~90% dos passos).
- Faltam ~0,5 ms/token em 1K (alvo ≤ 10,0) e ~0,8 ms/token em 8K (alvo ≤ 10,5).

## Alvo
Servidor (protocolo comum, porta 8115) com 1K ≥ 100 e 8K ≥ 95 tok/s (mediana N=3), 32K sem regressão. Métrica de trabalho: ms de parede por token emitido, decomposto em verify GPU, draft GPU e host/sync.

## Alavancas candidatas (não prescritivas; meça antes de escolher)
1. **Os ~2,4 ms/passo fora do verify** (draft da cabeça MTP + host + sync CPU↔GPU). Ex.: encadear o draft do próximo passo no mesmo command buffer do verify (argmax/aceite na GPU, sem ida e volta à CPU) quando o caminho é greedy; ou sobrepor o que for independente.
2. **FRSpec no draft** (autorizado pela E9 (e)(i); o verify continua com vocabulário completo): lm_head da cabeça MTP sobre um subconjunto de vocabulário. Reduz custo do draft; meça o efeito no aceite em prompts não repetitivos.
3. **Checkpoints GDN** (~0,7 ms/verify): gravar só os slots que a profundidade do passo usa.
4. **qmv_wide q4 de saída grande** (~0,8 ms, limitado por ALU).
Mudanças de custo devem ser bit-idênticas (use `tests/idxj_verify_identity.rs` contra o base). FRSpec muda só o draft: a saída greedy continua sob E1(b) contra depth 0.

## Posse de arquivos
Você é o único worker editando. Seus: `verify.rs`, `spec.rs`, `mtp.rs`, `k_qmv_wide.rs`, `k_gather.rs`, `blk_moe.rs`, `k_attn.rs`, `k_index.rs`, `plan.rs`, `k_fused.rs`, `metal_engine.rs`, `engine/crates/server/**`, kernels correspondentes, testes novos `tests/idxk_*`.

## Gate próprio (além do comum)
- Decomposição ms/token (verify GPU, draft GPU, host/sync) antes/depois, no servidor e in-process.
- Servidor 1K/8K/32K na máquina quieta, A/B alternado base (`judge-IDXij`) × novo, N=3 cada, com taxa de aceite.
- Saída greedy idêntica ao base para mudanças de custo; E1(b) contra depth 0 para FRSpec (≥ 2 prompts por contexto, incluindo código).
- Relatório em `docs/tasks/_worker_reports/IDXk.md`; métricas novas em `ratchet_pending/IDXk.json`.
