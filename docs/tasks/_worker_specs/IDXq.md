# Worker IDXq — kernels de prefill II (TTFT 8K ≤ MTPLX) e confirmação do decode 1K numa janela fria

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, `engine/ARCHITECTURE.md`, `docs/reference/kernel-conventions.md`, `docs/reference/numeric-conventions.md`, `docs/reference/rust-perf-conventions.md`, os relatórios `docs/tasks/_worker_reports/IDXn.md` (kernels de prefill, métodos) e `IDXp.md` (§7) e o juiz `docs/tasks/_judge_reports/IDXp.md`. Base: commit `a8b13f2` (código = tag `judge-IDXp`).

## Situação
- TTFT 8K no servidor (~1,21 GHz, alternado): nosso 8,51 s contra MTPLX 7,01 s. 32K já está à frente (32,8 contra 35,8 s na IDXo).
- Perfil do tronco do prefill (IDXp): moe.gate_up 20,5%, gdn.in_proj 16,7%, moe.down 10,2%, sparse_attn 8,5% (`k_attn_sparse_gqa_shared`, escalar, ~10 ms por camada por chunk). É preciso ~15% a menos de GPU no tronco.
- Decode servidor 1K 98,6 tok/s a ~1,21 GHz; alvo ≥ 100 ainda não confirmado numa janela ≥ 1,26 GHz.

## Alvo
1. TTFT 8K ≤ MTPLX na mesma janela (alternado, clock gravado), sem piorar 1K/32K.
2. Medir decode 1K/8K/32K e TTFT numa janela fria (≥ 1,26 GHz; espere a máquina esfriar, AC, nada mais na GPU), base × novo × MTPLX alternados. Registre se 1K ≥ 100 vale nessa janela.
3. Número principal: GPU por chunk por estágio novo/base no mesmo processo (método `idxn_prefill_ab`) e TTFT pareado no servidor.

## Alavancas (meça antes)
1. Atenção esparsa de prefill (`k_attn_sparse_gqa_shared` em `k_index.metal`): versão com mais ILP e mais blocos por barreira, bit a bit igual.
2. MoE gate_up/down: desquantização mais barata (parte fixa ~30%), tiles por M, double-buffer de pesos; shared expert com gate+up+SiLU fundidos.
3. gdn.in_proj: qmm das projeções concatenadas se o micro-bench mostrar mais que os ~2% da IDXn.
4. `LLMH_IDXP_PREFILL_PIPE` numa janela fria (≥ 1,3 GHz): se ganhar parede, proponha ligar por padrão com o A/B.

## Paridade
- Novos kernels bit a bit iguais aos que substituem (impressão digital do motor inteiro em 1K/8K/32K, como `idxn_prefill_ab`). Se algum só puder ser E1(b), pare e pergunte via `ask`.
- Hashes: `idxk_spec_identity` `f3fdf74321a79fb7` / legado `56e71f8c2d52a7a1`; `idxj_verify_identity` `f33bb1fa13d4e76b`. Guarda `E1B_ACCEPTED_DIVERGENCE` intacta.
- Cada kernel atrás de flag (`LLMH_IDXQ_KERNELS`, com `none` voltando ao atual).

## Posse de arquivos
Único worker de GPU. Seus: `prefill.rs`, `k_index.rs`, `k_qmm.rs`, `k_gather.rs`, `blk_moe.rs`, `blk_gdn.rs`, `blk_hc.rs`, `blk_qsa.rs` (caminho em lote), `kernels/k_prefill_*.metal`, `kernels/k_index.metal` (só o kernel de atenção esparsa de prefill e novos), `metal_engine.rs` só no laço de prefill, testes novos `tests/idxq_*`. Não toque em decode/verify/spec, `docs/reference/`, `AGENTS.md`, `docs/benchmarks/ratchet.json`.

## Gate próprio (além do comum)
- A/B no mesmo processo e servidor alternado base × novo × MTPLX (um servidor por vez), N ≥ 3, porta 8121, `pmset` e clock gravados.
- Gates do TIDX-COMMON sob `lockf`; ratchet sem regressão nova contra o base na mesma janela.
- Não regrave `bench_V*`/`compare_V*` com janela < 1,2 GHz (guarde em `/tmp/idxq/gate_artifacts`).
- Relatório `docs/tasks/_worker_reports/IDXq.md`, doc `docs/benchmarks/2026-12-1x-idxq-prefill-kernels.md`, métricas `ratchet_pending/IDXq.json`; brutos em `/tmp/idxq/`.
- `sudo`/powermetrics não funcionam no ambiente do agente.
