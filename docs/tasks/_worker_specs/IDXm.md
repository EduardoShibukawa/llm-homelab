# Worker IDXm — prefill em lote em produção, inclusive com o indexer (TTFT ~10× menor)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, `engine/ARCHITECTURE.md` e o estudo prévio `docs/tasks/_worker_reports/IDXm-design.md` (se existir). Base: tag `pre-IDXm` (commit 254a562, inclui IDXl).

## Situação
O prefill do servidor fica em ~95–100 tok/s, a mesma velocidade do decode, embora já use o caminho em lote (ver causas abaixo):

| TTFT | MTPLX (referência) | Nosso hoje |
|---|---|---|
| 1K | 0,88 s | ~11 s |
| 8K | 7,07 s | ~83 s |
| 32K | 35,6 s | ~330 s |

Referências: `docs/benchmarks/2026-12-10-decode-referencia.md:42-45` (MTPLX, ~1.200/1.150/900 tok/s), `docs/benchmarks/2026-12-14-idxe-context-32k.md:21` e a coluna "TTFT" dos relatórios IDXj e IDXk.

Causas (corrigidas pelo estudo `docs/tasks/_worker_reports/IDXm-design.md`, conferido pelo coordenador):
- O servidor (`SpecMetalEngine`, depth > 0) **já usa o prefill em lote** (`gpu/src/spec.rs:2505` `use_batched_prefill: true`; `:2700-2701` → `prefill_batched_with_hidden_from`). O M=1 padrão de `LmEngine::prefill` (`metal_engine.rs:561-569`) só vale fora do servidor especulativo.
- Mesmo em lote, o TTFT ficou em ~11 s em 1K. O gate V1 registrou **1,77 s** em 1K com o lote V12 (`docs/benchmarks/2026-12-xx-gate-v1.md:49`). **É uma regressão de ~6× a explicar**, provavelmente entrou com o indexer (`LLMH_QSA_INDEXER=1`), a janela MTP ou o sidecar PLE.
- Suspeitas do estudo:
  - gather do sidecar PLE no host serializado com a GPU, porque há um command buffer por chunk (`metal_engine.rs:930-931`, `:1104`);
  - com o indexer, o lote desvia para `BlkQsa::forward_rows` (`metal_engine.rs:1012`), sem gate de paridade próprio;
  - o score do indexer materializa `[rows × n_blocks]` em f32 (~32 MiB por camada QSA em 32K).

**Primeiro passo obrigatório:** diagnóstico antes de otimizar. Decomponha o TTFT por chunk em host (gather PLE, encode) e GPU (por camada e por kernel), com e sem `LLMH_QSA_INDEXER=1`, em 1K, 8K e 32K. Ache onde a regressão de 1,77 s para 11 s entrou (`git bisect` nos checkpoints, se ajudar).

## Alvo
**TTFT no servidor**, pelo protocolo comum com o TTFT reportado pelo `run_decode.py`:
- **1K ≤ 1,5 s**;
- **8K ≤ 10 s**;
- **32K ≤ 45 s**;
- melhor ainda se der.

**Sem custo no decode:** decode 1K/8K/32K sem regressão (A/B) e pico de memória do servidor em 32K reportado. Investigue também o SIGKILL intermitente em 32K que o juiz IDXij viu.

## Paridade (o prefill em lote não é bit-idêntico ao M=1; a ordem de soma muda)
- **Prefill em lote:**
  - deve passar os gates de paridade existentes da V12 (`v12_kernel_parity`, `v12_layer_parity`, `v12_batched_gate`) e os da V17;
  - com o indexer, os testes novos têm de comparar o prefill em lote contra o oráculo de CPU e contra o M=1 com os **mesmos limiares** que a V12 usa para o caminho denso.
- **Saída greedy depois do prefill:**
  - comparar contra o prefill M=1, pela regra E1(b) da Emenda E9: igual, ou primeira divergência com margem AR ≤ 2 ULP bf16;
  - prompts de 1K, 8K e 32K, mais um de código;
  - ≥ 64 tokens, em depth 0 e depth 2.
- **Divergência maior que isso:** para e escala via `ask`. Não relaxe limiar.
- **Lote com o indexer** (`forward_rows`) hoje não tem gate de paridade próprio: crie um antes de otimizar. Mantenha uma flag para voltar ao caminho atual em A/B.

## Fatos úteis (não prescritivos)
- Em lote, os pesos são lidos uma vez por chunk de 1024, e não por token. É isso que leva o MTPLX a ~1.000 tok/s.
- O indexer QSA no prefill precisa:
  - popular o cache do indexer (pooling por bloco) para os tokens do chunk;
  - fazer atenção esparsa por linha com top-k de blocos, dentro do chunk e contra o histórico.

  Veja como o MTPLX faz em `/tmp/mtplx-clean-v2` (só leitura).
- **Estado que precisa sair igual ao do M=1 para o decode seguinte:** cache KV (denso e indexer), estado GDN, histórico PLE (`history`), cache da cabeça MTP (janela da IDXg) e `last_trunk_hidden` para o primeiro draft.
- **Memória:** o workspace em 1024 linhas usa ~700 MiB (V18). Com 32K, confira o pico e escolha um chunk que não estoure memória (SIGKILL).
- O sidecar PLE de 12,8 GB: o gather em lote do chunk pode se beneficiar do `madvise` por chunk.

## Posse de arquivos
Você é o único worker de GPU nesta janela. Seus:
- `prefill.rs`, `metal_engine.rs` (prefill e estado), `blk_qsa.rs`, `k_index.rs`, `k_attn.rs`, `k_qmm.rs`, `k_gather.rs`, `blk_moe.rs`, `blk_gdn.rs`, `blk_ple.rs`, `spec.rs` (só a parte do prefill e do estado MTP depois do prefill), `server/**`;
- kernels correspondentes e testes novos `tests/idxm_*`.

Não toque em `docs/reference/` nem nos `AGENTS.md` (fatias ARQ).

## Gate próprio (além do comum)
- TTFT 1K/8K/32K e decode 1K/8K/32K no servidor, A/B alternado base × novo, N=3, com `pmset` gravado.
- Paridade: gates V12/V17 verdes, testes novos com o indexer e E1(b) pós-prefill nos prompts acima.
- Pico de memória do servidor em 32K antes e depois, e nenhum SIGKILL em 3 servidores × 4 requests de 32K.
- Relatório `docs/tasks/_worker_reports/IDXm.md`, doc `docs/benchmarks/2026-12-1x-idxm-batched-prefill.md` e métricas novas (TTFT) em `ratchet_pending/IDXm.json`.

## Notas do coordenador (2026-12-16)
- A IDXl mudou o probe do `DepthController` (`LLMH_MTP_PROBE_OTHER`); no A/B de decode, registre `drafted/steps` por request (protocolo da IDXl, `docs/benchmarks/2026-12-16-idxl-gpu-variance.md`) e compare dentro da mesma profundidade efetiva.
- `sudo`/powermetrics não funciona no ambiente do agente; para P-state/potência use `/tmp/idxl/gpufreq.py <csv> 250` (IOReport, sem root).
- `cargo test --workspace` sempre sob `lockf` (o micro-bench `k_index` falha fora do lock).
- Maior alavanca esperada: mire o MTPLX (~1.000+ tok/s de prefill), não só o alvo mínimo.
- Porta do servidor de bench: 8116.
