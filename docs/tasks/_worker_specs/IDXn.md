# Worker IDXn — kernels de prefill: MoE gate_up/down, gdn.in_proj e hc (TTFT 8K ≤ 10 s com folga)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, `engine/ARCHITECTURE.md`, `docs/reference/kernel-conventions.md`, `docs/reference/numeric-conventions.md` e o relatório `docs/tasks/_worker_reports/IDXm.md` (§3.2 perfil, §9 proposta). Base: tag `judge-IDXm2` (HEAD `3afda90`).

## Situação
Depois da IDXm, o prefill em lote custa ~1,16 s de GPU por chunk de 1024 linhas (perfil por estágio, `LLMH_IDXM_PROFILE_QSA=1`, só proporções):

| Estágio | ms/chunk | % |
|---|---|---|
| moe.gate_up | ~330 | 28 |
| gdn.in_proj | ~166 | 14 |
| moe.down | ~130 | 11 |
| hc.down+up | ~115 | ~10 |
| gdn.out_proj | ~58 | ~5 |

TTFT medido na janela da IDXm (GPU a ~1,1–1,28 GHz de 1,38): 1K 1,38 s, 8K 10,3–11,2 s, 32K 45,7–47,8 s. MTPLX: 0,88 / 7,07 / 35,6 s. Os GEMMs rodam a ~7–9 TFLOPS (~65–80% do pico no clock observado).

## Alvo
- **TTFT no servidor** (mesma janela, A/B alternado base × novo, clock registrado): 8K ≤ 10 s **com margem** mesmo no clock reduzido (≥ 15% a menos de tronco), 32K ≤ 45 s, 1K ≤ 1,2 s. Mire o MTPLX.
- **Número principal:** a razão novo/base do TTFT na mesma janela, mais o tempo de GPU por chunk por estágio.
- Sem regressão de decode: use o A/B pareado passo a passo da IDXm2 (`tests/idxm2_decode_ab.rs`, `decode_paired`, com `LLMH_IDXM2_B_ENV` para o lado base e o controle A/A). No servidor o ruído de clock (807–1261 MHz) e a profundidade adaptativa por processo dominam; registre drafted/steps e rode também com `LLMH_MTP_DEPTH=1`. Veja `docs/tasks/_worker_reports/IDXm2.md`.

## Alavancas (não prescritivas; meça antes)
1. **MoE gate_up/down:** medir a ocupação do qmm agrupado por expert (M variável; experts com poucas linhas subocupam). Depois: tiles maiores ou adaptativos por M, double-buffer dos pesos 4-bit em threadgroup memory, e fusão gate+up+SwiGLU num só kernel (não escrever/reler o intermediário). Veja como o MTPLX faz em `/tmp/mtplx-clean-v2` (só leitura).
2. **gdn.in_proj:** um qmm para as projeções concatenadas, com saída já no layout do conv/scan.
3. **hc.down/up:** fundir norma+down+silu+up+sigmoid por chunk.
4. **Chunk:** `LLMH_PREFILL_CHUNK` (128..4096) contra memória e ocupação; registrar o pico de memória em 32K.

## Paridade
- Por camada e por kernel nos **limiares da V12** (`v12_kernel_parity`, `v12_layer_parity`, `v12_batched_gate`), V17 e `idxm_prefill` (indexer). Não relaxe limiar.
- `idxm_e1b_post_prefill`: E1(b) estrita em 1K e código; guarda "não pior que o registrado" em 8K/32K (tabela `E1B_ACCEPTED_DIVERGENCE`). Se piorar, pare e pergunte via `ask`; não atualize a tabela sozinho.
- Decode/spec intocados: `idxk_spec_identity` com `LLMH_IDXM_LEGACY_QSA=1` continua `56e71f8c2d52a7a1`; `idxj_verify_identity` `f04a2a63e7bba900`. Se o hash padrão do idxk mudar por causa do prefill, explique e peça via `ask`.
- Cada kernel novo atrás de flag para voltar ao atual em A/B.

## Posse de arquivos
Você é o único worker de GPU. Seus: `prefill.rs`, `k_qmm.rs`, `k_gather.rs`, `blk_moe.rs`, `blk_gdn.rs`, `blk_hc.rs` (só o caminho em lote), `kernels/k_prefill_*.metal` e kernels novos, testes novos `tests/idxn_*`. `metal_engine.rs` só no laço de prefill. Não toque em decode/verify/spec, `docs/reference/` nem `AGENTS.md`.

## Gate próprio (além do comum)
- TTFT 1K/8K/32K e decode 1K/8K no servidor, A/B alternado base × novo, N=3, com `pmset` e clock (`python3 /tmp/idxl/gpufreq.py <csv> 250`) gravados. Porta 8117.
- Paridade acima, workspace sob `lockf`, ratchet sem regressão nova.
- Relatório `docs/tasks/_worker_reports/IDXn.md`, doc `docs/benchmarks/2026-12-1x-idxn-prefill-kernels.md`, métricas em `ratchet_pending/IDXn.json`.
- `sudo`/powermetrics não funcionam no ambiente do agente.
- Mantenha o owner informado só via `ask` quando houver decisão; trabalhe em etapas com checkpoint (commit local não, só arquivos) e grave `/tmp/idxn/` com scripts e dados brutos.
