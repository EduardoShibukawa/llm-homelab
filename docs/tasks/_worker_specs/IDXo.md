# Worker IDXo — decode: 1K ≥ 100 e 8K ≥ 95 tok/s no servidor, com A/B contra o MTPLX na mesma janela

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, `engine/ARCHITECTURE.md`, `docs/reference/kernel-conventions.md`, `docs/reference/numeric-conventions.md`, `docs/reference/rust-perf-conventions.md` e os relatórios `docs/tasks/_worker_reports/IDXj.md`, `IDXk.md`, `IDXl.md`, `IDXm2.md` (métodos de medição) e `IDXn.md`. Base: commit `666fb42` (tag `judge-IDXn`).

## Situação
- Melhor mediana no servidor até aqui (IDXj, máquina quieta, MTP adaptativo): 1K 95,6 / 8K 91,9 / 32K 88,5 tok/s. Alvo: 1K ≥ 100, 8K ≥ 95.
- No juiz da IDXn, com a GPU a ~1,37 GHz, o V15 `decode_tok_s_off` (sem MTP) deu 96–103 tok/s; o verify k=2 custa 1,26–1,30× um decode M=1 (V14 critério d).
- O ruído é grande: clock de 800 a 1380 MHz entre janelas e profundidade adaptativa por processo (IDXl). Toda alegação de ganho precisa de A/B pareado no mesmo processo (método `decode_paired` da IDXm2 / `idxn_decode_paired`) com controle A/A, mais o servidor alternado com clock gravado.
- Dispatches/token: 946 validado; a tentativa de 486 quebrou a paridade (decisão do owner pendente; não mude esse critério).

## Alvo
1. Decode no servidor, MTP adaptativo de produção: 1K ≥ 100 e 8K ≥ 95 tok/s (mediana N ≥ 3, clock registrado; declare o clock da janela).
2. Número principal: a razão novo/base no A/B pareado por passo (custo de GPU por token emitido) e o tok/s no servidor alternado base × novo.
3. **MTPLX na mesma janela:** decode 1K/8K e TTFT 8K/32K do MTPLX (`/tmp/mtplx-clean-v2`, só leitura; o LaunchAgent `local.mtplx.qwen4` está desligado: suba o servidor dele manualmente, um por vez, nunca junto com o nosso) alternado com o nosso, para comparação limpa. Registre clock e pmset.

## Alavancas (meça antes; não prescritivas)
1. Perfil do passo especulativo em produção (draft, verify, accept, commit, host) com `idxk_spec_identity::spec_step_decomposition` e `LLMH_PROFILE_BY_SHAPE=1`: onde vão os ms por token emitido em 1K e 8K.
2. Verify k=1/k=2: kernels mais largos (qmv/qmm M=2..3) e fusões que mantenham bit a bit ou E1(b); custo de verify perto de 1,0–1,1× do decode M=1.
3. Draft MTP: custo do passo de draft e aceitação; `V13b.mtp_draft_ms` está em 2,30 ms contra o melhor 2,24.
4. Controlador de profundidade: política (limiares, probe) só se o A/B pareado mostrar ganho em tokens emitidos por ms; mantenha `LLMH_MTP_PROBE_OTHER` e a flag de volta.
5. Host: overhead por CB e sincronizações remanescentes.

## Paridade
- Mudança só de custo: `idxk_spec_identity` padrão `f3fdf74321a79fb7` e legado (`LLMH_IDXM_LEGACY_QSA=1`) `56e71f8c2d52a7a1`; `idxj_verify_identity` `f33bb1fa13d4e76b`. Se algum hash mudar por mudança numérica intencional, pare e explique via `ask` antes de seguir (E1(b) estrita em 1K/código; guarda `E1B_ACCEPTED_DIVERGENCE` em 8K/32K).
- V13b/V14/V15/idxc_plan/v12/idxm_prefill/idxn_prefill sem regressão; cada mudança atrás de flag para A/B.

## Posse de arquivos
Você é o único worker de GPU. Seus: `spec.rs`, `verify.rs`, `plan.rs`, `blk_*` e kernels do caminho de decode/verify/draft, `metal_engine.rs` fora do laço de prefill, testes novos `tests/idxo_*`. Não toque em `prefill.rs`, kernels de prefill, `docs/reference/`, `AGENTS.md` nem `docs/benchmarks/ratchet.json`.

## Gate próprio (além do comum)
- A/B pareado no mesmo processo (com A/A) e servidor alternado base × novo, 1K/8K/32K, N ≥ 3, porta 8119, `pmset` e clock (`python3 /tmp/idxl/gpufreq.py <csv> 250`) gravados.
- Hashes acima, gates do TIDX-COMMON sob `lockf`, ratchet sem regressão nova (compare com o base na mesma janela antes de culpar a fatia).
- Não regrave os `bench_V*.json`/`compare_V*.json` com medições de janela estrangulada (< 1,2 GHz): guarde-os em `/tmp/idxo/gate_artifacts` e diga a janela no relatório.
- Relatório `docs/tasks/_worker_reports/IDXo.md`, doc `docs/benchmarks/2026-12-17-idxo-decode.md`, métricas `ratchet_pending/IDXo.json`. Dados brutos e scripts em `/tmp/idxo/`.
- `sudo`/powermetrics não funcionam no ambiente do agente.
