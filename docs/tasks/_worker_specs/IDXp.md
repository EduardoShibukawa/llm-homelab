# Worker IDXp — fechar decode 1K ≥ 100 tok/s (encadear o draft) e TTFT 8K contra o MTPLX

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, `engine/ARCHITECTURE.md`, `docs/reference/kernel-conventions.md`, `docs/reference/numeric-conventions.md`, `docs/reference/rust-perf-conventions.md`, os relatórios `docs/tasks/_worker_reports/IDXo.md` (§8 o que falta), `IDXn.md`, `IDXm2.md` e o juiz `docs/tasks/_judge_reports/IDXo.md`. Base: commit `7f35a59` (código = tag `judge-IDXo`).

## Situação
- Servidor alternado a ~1,26 GHz (IDXo): decode 1K 98,4 / 8K 101,7 / 32K 96,1 tok/s; MTPLX 77,5 / 82,4 / 77,6. Falta ~0,2 ms por token em 1K.
- Restos medidos pela IDXo: ida e volta do host entre o fim do verify e o próximo draft (~0,3–0,4 ms/passo), porque a posição/linha do MTP (`select_mut(pos)`, linhas de histórico) depende do aceite; verify k=1 ≈ 1,13× decode M=1 (união de experts do MoE, router, checkpoint GDN).
- TTFT na mesma janela: nosso 8K 8,05 s / 32K 32,8 s; MTPLX 6,93 / 35,8 s. 8K ainda atrás.

## Alvo
1. Decode no servidor, produção adaptativa: 1K ≥ 100 tok/s com margem (mire ≥ 103 na janela de ~1,26 GHz), sem perder 8K/32K.
2. TTFT 8K ≤ MTPLX na mesma janela (alternado, clock gravado), sem piorar 1K/32K.
3. Número principal: A/B pareado no mesmo processo com A/A (método `idxo_decode_paired`), mais servidor alternado base × novo × MTPLX.

## Alavancas (meça antes)
1. **Encadear o draft seguinte:** resolver na GPU a escolha de linha/posição do MTP a partir do resultado do aceite (tokens aceitos em buffer GPU, índice calculado por kernel), para o draft do próximo passo ser comitado sem esperar o host. Mesmo padrão do `LLMH_IDXO_CHAIN` (evento compartilhado, `SignalOnDrop`, testes de abort). Flag `LLMH_IDXP_DRAFT_CHAIN`.
2. Verify k=1/k=2: custo da união de experts e do router; só bit a bit ou com E1(b).
3. **TTFT 8K:** perfil por estágio do prefill em 8K depois da IDXn (`LLMH_IDXM_PROFILE_QSA=1`); atenção esparsa do prefill (`k_attn_sparse_gqa_shared` em `k_index.metal`, escalar, ~76 ms/chunk acima de 2048 chaves), shared expert com gate+up+SiLU fundidos, semeadura MTP e partes fixas do TTFT fora do tronco.

## Paridade
- Hashes: `idxk_spec_identity` padrão `f3fdf74321a79fb7`, legado `56e71f8c2d52a7a1`; `idxj_verify_identity` `f33bb1fa13d4e76b`; `idxn_prefill_ab` bit a bit. Mudança numérica intencional: pare e pergunte via `ask` (E1(b) estrita em 1K/código; guarda `E1B_ACCEPTED_DIVERGENCE` em 8K/32K, sem atualizar a tabela).
- Cada mudança atrás de flag; testes de abort para qualquer novo evento/encadeamento (nenhum CB pendurado).

## Posse de arquivos
Único worker de GPU. Seus: `spec.rs`, `verify.rs`, `plan.rs`, `metal_engine.rs`, `prefill.rs`, `k_index.rs`, `blk_*`, kernels de decode/verify/draft/prefill (incluindo `k_index.metal`), `engine/crates/backend/src/recorder.rs` (só aditivo), testes novos `tests/idxp_*`. Não toque em `docs/reference/`, `AGENTS.md` nem `docs/benchmarks/ratchet.json`.

## Gate próprio (além do comum)
- A/B pareado com A/A; servidor alternado base × novo × MTPLX (MTPLX subido manualmente, um servidor por vez), 1K/8K/32K, N ≥ 3, porta 8120, `pmset` e clock gravados.
- Hashes e gates do TIDX-COMMON sob `lockf`; ratchet sem regressão nova contra o base na mesma janela.
- Não regrave `bench_V*`/`compare_V*` com janela < 1,2 GHz (guarde em `/tmp/idxp/gate_artifacts`).
- Relatório `docs/tasks/_worker_reports/IDXp.md`, doc `docs/benchmarks/2026-12-17-idxp-decode-ttft.md`, métricas `ratchet_pending/IDXp.json`; brutos em `/tmp/idxp/`.
- `sudo`/powermetrics não funcionam no ambiente do agente.
