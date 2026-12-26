# Architecture — engine Qwen4/Metal

> **Baseline deste documento:** `88cb74d1d7340349cadef75c2857e278ce200f00` (2026-12-15).
> Todas as referências `arquivo:linha` apontam para o **HEAD** desse commit.
> Arquivos que outras fatias estão editando em paralelo (`engine/crates/gpu/src/{metal_engine,spec,verify}.rs`)
> foram lidos com `git show HEAD:<arquivo>`; o texto abaixo descreve o HEAD, não a working copy.
>
> **Atualizações depois do baseline** (as linhas citadas destas entradas são do commit `4ae2c3e`, tag `judge-IDXl`):
> - **IDXk:** o rollback GDN passou a ser diferido. `MetalEngine::commit_deferred` (`engine/crates/gpu/src/metal_engine.rs:1690`) enfileira o CB de restauração sem esperar, e `settle_restore` (`:1452`) espera por ele antes do próximo leitor do estado, em `reset` e em `Drop`. `LLMH_IDXK_SYNC_ROLLBACK=1` volta ao `commit` síncrono (`:1682`). O gate de identidade é `gpu/tests/idxk_spec_identity.rs`, com hash esperado `56e71f8c2d52a7a1` na época; desde a IDXm o padrão é `f3fdf74321a79fb7`, e o legado (`LLMH_IDXM_LEGACY_QSA=1`) é `78efbe36f8e3ef38` com o chunk 2048 padrão da IDXr2 ou `56e71f8c2d52a7a1` com `LLMH_IDXR_CHUNK=0`.
> - **IDXl:** o probe periódico do `DepthController` (`engine/crates/gpu/src/spec.rs:378`, `choose` `:425`, `observe` `:471`) roda a profundidade não escolhida há mais tempo, em vez de sempre `max_k`. `LLMH_MTP_PROBE_OTHER=0` (`:362`) volta ao probe antigo. Séries por passo para diagnóstico de tempo: `gpu/tests/idxl_gpu_series.rs`.
>
> **Atualização 2026-12-22 (auditoria):** o commit `f0507cc` (ARQ2, 2026-12-18) dividiu arquivos citados abaixo em módulos.
> `gpu/src/spec.rs` → `gpu/src/spec/` (`mod.rs`, `engine.rs`, `depth.rs`, `fast_mtp.rs`, `math.rs`, `policy.rs`, `lookup.rs`, `frspec.rs`);
> `gpu/src/verify.rs` → `gpu/src/verify/`; `gpu/src/plan.rs` → `gpu/src/plan/` (`decode.rs`, `fuse.rs`, `schedule.rs`, `profile.rs`);
> `gpu/src/prefill.rs` → `gpu/src/prefill/`; `gpu/src/metal_engine.rs` → `gpu/src/metal_engine/` (`forward.rs`, `lm_impl.rs`, `prefill_api.rs`, `snapshot.rs`).
> As referências `arquivo:linha` desses cinco arquivos valem para o commit-base `88cb74d`, não para o HEAD.
>
> **Update 2026-12-22 (second audit):** the workspace now has eight crates. `cuda` (CUDA backend, PRs #4 and #10)
> compiles empty unless its `cuda` feature is on and depends only on `harness-io`. Since PR #8 the whole workspace builds on Linux:
> the Metal crates (`backend`, `gpu`) and `server` (`server/src/lib.rs:3`) compile empty there, and the CPU tests (`loader`, `model`, `tokenizer`, `harness-io`) run.
> The "sete crates" below is the count at the baseline.
>
> Autoridade: [ADR 006 — runtime em camadas](../docs/ADRs/006-engine-layered-runtime.md).
> Backlog de correção: [TASK-004](../docs/tasks/TASK-004-estruturacao.md).

---

## Visão geral

1. O workspace Rust 2024 (`engine/Cargo.toml:1-11`) tem sete crates: `backend`, `loader`, `model`, `gpu`, `harness_io`, `tokenizer` e `server`.
2. `loader` mapeia o pack de pesos em `safetensors` alinhado à página; `gpu/src/pack.rs:1-9` reusa o mesmo mmap como `MTLBuffer` — nenhum tensor é copiado para a GPU.
3. `backend` é a borda de hardware: `MetalContext`, `Recorder` (captura/replay de dispatches), `PipelineCache` e `NoCopyRegion` (`engine/crates/backend/src/{metal,recorder,pipeline,nocopy}.rs`).
4. `model` é o **oráculo CPU** (Bf16Emu/f64) e a fonte das constantes de shape; está congelado para as fatias Metal (`engine/crates/gpu/src/lib.rs:1-10`).
5. `gpu` implementa o motor Metal em camadas: kernels `k_*`, blocos `blk_*`, estratégias (`prefill`, `verify`, `mtp`, `spec`), planos (`plan`) e runtime (`metal_engine`).
6. O `DecodePlan` captura ~2.052 dispatches uma vez na abertura, agenda ondas concorrentes por hazards RAW/WAW/WAR e faz replay por token sem lookup de pipeline (`engine/crates/gpu/src/plan.rs:1-16`).
7. O caminho especulativo é `mtp` (draft) → `verify` (r ∈ {2,3,4} com checkpoints) → `spec` (aceitação/commit/rollback) → `metal_engine::commit` (`engine/crates/gpu/src/spec.rs:2464`).
8. `server` expõe `POST /v1/chat/completions` com SSE, thinking, tool calls e detok, falando com uma única thread do engine (`engine/crates/server/src/lib.rs:377`, `engine/crates/server/src/engine_thread.rs:299`).
9. Paridade é medida por **tiers** T0/T1/T2 (`engine/crates/gpu/src/harness.rs:34-94`); E1(b) vale só para o gate de paridade, nunca para aceitar token em produto (`docs/ADRs/005-mtp-speculative.md:79`).
10. O gate estrutural é a lista de testes de pack em `docs/tasks/_worker_specs/ARQ-COMMON.md:35-36`; toda mudança de estrutura precisa ser bit-idêntica (`docs/ADRs/006-engine-layered-runtime.md:53`).

---

## Camadas e direção das dependências

ADR 006 define a ordem (cada camada só depende das de baixo):

```text
server      HTTP/SSE, thinking, toolcalls, detok
  ↓
runtime     metal_engine: estado KV/GDN/PLE, ciclo de vida, commit/rollback
  ↓
strategies  decode · prefill · verify · spec (MTP, DepthController, FRSpec)
  ↓
plans       captura uma vez, reexecuta por passo
  ↓
blocks      blk_gdn · blk_qsa · blk_moe · blk_hc · blk_ple · blk_top
  ↓
kernels     k_* (uma fonte de verdade por kernel; fonte MSL em arquivo próprio)
  ↓
backend     Metal: recorder, no-copy, arena
  ↓
loader/pack pesos, mmap, sidecar PLE
```

`model` (CPU f64) fica **fora** da cadeia: é oráculo de referência, só para testes de paridade
(`docs/ADRs/006-engine-layered-runtime.md:44`).

### Estado atual das camadas

| Camada | Onde está hoje | Estado |
|---|---|---|
| server | `engine/crates/server/src/` | ⚠️ depende do crate `gpu` inteiro (`engine/crates/server/Cargo.toml:15`), não só de traits |
| runtime | `engine/crates/gpu/src/metal_engine.rs` | ⚠️ importa estratégias (`verify`, `prefill`) e é importado de volta por elas |
| strategies | `engine/crates/gpu/src/{prefill,verify,mtp,spec}.rs` | ⚠️ `verify`/`spec`/`mtp` chamam o runtime de volta |
| plans | `engine/crates/gpu/src/plan.rs` (módulo filho do runtime, `metal_engine.rs:15-16`) | ⚠️ importa `verify` (estratégia) |
| blocks | `engine/crates/gpu/src/blk_*.rs` | ⚠️ ciclo `blk_top ↔ blk_hc` |
| kernels | `engine/crates/gpu/src/k_*.rs` | ⚠️ `k_index` chama `blk_qsa` |
| backend | `engine/crates/backend/src/` | ✅ sem dependência para cima |
| loader/pack | `engine/crates/loader/src/`, `engine/crates/gpu/src/pack.rs` | ✅ |
| model (oráculo) | `engine/crates/model/src/` | ✅ congelado |

---

## Codemap

### Crates do workspace

| Crate | Camada ADR 006 | Responsabilidade (uma linha) | Tipos/entradas principais |
|---|---|---|---|
| `backend` | backend | Metal context, recorder, cache de pipelines, mmap no-copy | `MetalContext` (`engine/crates/backend/src/metal.rs:19`), `Recorder` (`engine/crates/backend/src/recorder.rs:194`), `PipelineCache` (`engine/crates/backend/src/pipeline.rs:94`), `NoCopyRegion` (`engine/crates/backend/src/nocopy.rs:130`) |
| `loader` | loader/pack | abre shards `safetensors`, alinha e lê manifestos | `Pack` (`engine/crates/loader/src/lib.rs:137`), `TensorMeta` (`engine/crates/loader/src/lib.rs:34`), `PackManifest` (`engine/crates/loader/src/align.rs:54`) |
| `model` | model (oráculo CPU) | referência numérica, sampler, config, sidecar PLE, oráculo f64 | `Qwen4Model` (`engine/crates/model/src/model40.rs:39`), `LmEngine` (`engine/crates/model/src/engine_api.rs:3`), `NGramSidecar` (`engine/crates/model/src/ple.rs:115`), `GdnState` (`engine/crates/model/src/gdn.rs:24`) |
| `gpu` | runtime→kernels | motor Metal end-to-end (kernels, blocos, estratégias, planos, runtime) | `MetalEngine` (`engine/crates/gpu/src/metal_engine.rs:218`), `DecodePlan` (`engine/crates/gpu/src/plan.rs:1612`), `VerifyState` (`engine/crates/gpu/src/verify.rs:2447`), `SpecMetalEngine` (`engine/crates/gpu/src/spec.rs:2464`), `MtpHead` (`engine/crates/gpu/src/mtp.rs:900`) |
| `harness_io` | infra | leitura `.npy` e escrita de relatórios JSON de paridade | `ParityReport` (`engine/crates/harness_io/src/metrics.rs:136`) |
| `tokenizer` | infra | BPE, pré-tokenização, chat template, tool calls | `Tokenizer` (`engine/crates/tokenizer/src/core.rs:10`), `BpeVocab` (`engine/crates/tokenizer/src/vocab.rs:9`), `ToolCallTokenizer` (`engine/crates/tokenizer/src/toolcall.rs:13`) |
| `server` | server | HTTP/SSE, thinking, tool calls, detok, thread do engine | `AppState` (`engine/crates/server/src/lib.rs:43`), `EngineHandle` (`engine/crates/server/src/engine_thread.rs:299`), `Qwen4ChatEncoder` (`engine/crates/server/src/lib.rs:88`), `IncrementalDetok` (`engine/crates/server/src/detok.rs:16`) |

### `engine/crates/gpu/src` — um arquivo por linha

| Arquivo | Camada ADR 006 | Responsabilidade (uma linha) | Tipos/entradas principais | Gate principal |
|---|---|---|---|---|
| `arena.rs` | backend/infra | bump allocator sobre buffers Metal compartilhados, sem alocação por passo | `Arena` (`engine/crates/gpu/src/arena.rs:175`), `BufView` (`engine/crates/gpu/src/arena.rs:39`), `ElementType` (`engine/crates/gpu/src/arena.rs:22`) | `gpu` unit tests |
| `harness.rs` | infra/test | tiers de paridade T0/T1/T2 e comparação de métricas | `Tier` (`engine/crates/gpu/src/harness.rs:47`), `TierKind` (`engine/crates/gpu/src/harness.rs:35`), `ParityMetrics` (`engine/crates/gpu/src/harness.rs:150`), `compare` (`engine/crates/gpu/src/harness.rs:182`) | `harness_io` metrics |
| `pack.rs` | loader/pack | abre o pack alinhado como `MTLBuffer` no-copy (tensor = buffer+offset) | `GpuPack` (`engine/crates/gpu/src/pack.rs:128`), `GpuTensor` (`engine/crates/gpu/src/pack.rs:37`) | `gpu/tests/idxb_pack.rs` |
| `v0_infra.rs` | kernels | kernels de smoke: noop, scale f32, gemv 4-bit | `KERNEL_SOURCE` (`engine/crates/gpu/src/v0_infra.rs:23`), `gemv_4bit` (`engine/crates/gpu/src/v0_infra.rs:96`) | `gpu/tests/v0_infra.rs` |
| `k_qmv.rs` | kernels | multiplicação matriz×vetor quantizada (q4/q8), M = 1 | `Qmat` (`engine/crates/gpu/src/k_qmv.rs:64`), `qmv` (`engine/crates/gpu/src/k_qmv.rs:199`) | `gpu/tests/v1_qmv.rs` |
| `k_qmv_wide.rs` | kernels | qmv multi-linha (2 ≤ M < vocab) e gather multi-linha | `GatherQmat` (`engine/crates/gpu/src/k_qmv_wide.rs:201`), `qmv_wide` (`engine/crates/gpu/src/k_qmv_wide.rs:174`) | `gpu/tests/v8a_qmv_wide.rs` |
| `k_gather.rs` | kernels | router MoE (softmax/top-k/normalização) e gather dos experts | `GatherMat` (`engine/crates/gpu/src/k_gather.rs:271`), `gather_qmv` (`engine/crates/gpu/src/k_gather.rs:397`) | `gpu/tests/v2a_router_gather.rs` |
| `k_elem.rs` | kernels | elementwise, sigmoids, SiLU, RMS-NORM, mean-streams, embed | `rms_norm_row` (`engine/crates/gpu/src/k_elem.rs:202`), `tile_embed` (`engine/crates/gpu/src/k_elem.rs:455`) | `gpu/tests/v3_elem.rs` |
| `k_dense.rs` | kernels | GEMV/GEMM denso BF16 | `DenseKernel` (`engine/crates/gpu/src/k_dense.rs:54`), `gemv` (`engine/crates/gpu/src/k_dense.rs:185`), `matmul` (`engine/crates/gpu/src/k_dense.rs:300`) | `gpu/tests/v4a_dense.rs` |
| `k_gdn.rs` | kernels | conv1d, split-L2 e gates da recorrência GDN | `conv1d` (`engine/crates/gpu/src/k_gdn.rs:55`), `gates` (`engine/crates/gpu/src/k_gdn.rs:147`) | `gpu/tests/v5a_gdn_pre.rs` |
| `k_attn.rs` | kernels | RoPE, cache KV, SDPA denso/esparso (1 e 2 passes) | `KvCacheGpu` (`engine/crates/gpu/src/k_attn.rs:667`), `sdpa_sparse` (`engine/crates/gpu/src/k_attn.rs:260`), `sdpa_vector` (`engine/crates/gpu/src/k_attn.rs:992`) | `gpu/tests/v7_qsa.rs` |
| `k_qmm.rs` | kernels | matmul quantizado, split-K e gather do RHS | `qmm` (`engine/crates/gpu/src/k_qmm.rs:221`), `quantized_matmul` (`engine/crates/gpu/src/k_qmm.rs:288`) | `gpu/tests/v8b_qmm.rs` |
| `k_index.rs` | kernels | indexer QSA: pooling, score, top-k de blocos | `IndexerCache` (`engine/crates/gpu/src/k_index.rs:423`), `IndexerWorkspace` (`engine/crates/gpu/src/k_index.rs:515`), `IndexerWeights` (`engine/crates/gpu/src/k_index.rs:682`) | `gpu/tests/idxb_indexer.rs`, `idxb_sparse.rs` |
| `k_fused.rs` | kernels | fusões guiadas por perfil (V11b) e variante BF16 de `qmv_wide` | `FusionConfig` (`engine/crates/gpu/src/k_fused.rs:75`), `kernel_source` (`engine/crates/gpu/src/k_fused.rs:194`) | `gpu/tests/v11b_fused.rs` |
| `blk_gdn.rs` | blocks | bloco GDN de decode (conv + recorrência + gates) | `BlkGdn` (`engine/crates/gpu/src/blk_gdn.rs:64`), `GdnStateGpu` (`engine/crates/gpu/src/blk_gdn.rs:248`), `GdnWorkspace` (`engine/crates/gpu/src/blk_gdn.rs:272`) | `gpu/tests/v5b_gdn_block.rs` |
| `blk_hc.rs` | blocks | hyper-connection: read (low-rank) e write (mixer) | `HcBlock` (`engine/crates/gpu/src/blk_hc.rs:178`), `HcWorkspace` (`engine/crates/gpu/src/blk_hc.rs:491`), `HcOutputs` (`engine/crates/gpu/src/blk_hc.rs:548`) | `gpu/tests/v4b_hc_top.rs` |
| `blk_moe.rs` | blocks | bloco MoE de decode (router + experts + combine) | `MoeBlock` (`engine/crates/gpu/src/blk_moe.rs:109`), `MoeWorkspace` (`engine/crates/gpu/src/blk_moe.rs:540`), `MoeRouting` (`engine/crates/gpu/src/blk_moe.rs:640`) | `gpu/tests/v2b_moe_block.rs` |
| `blk_ple.rs` | blocks | PLE na GPU: gate + conv1d sobre o embedding vindo do sidecar CPU | `PleBlock` (`engine/crates/gpu/src/blk_ple.rs:247`), `PleGpuWeights` (`engine/crates/gpu/src/blk_ple.rs:184`), `PleSnapshot` (`engine/crates/gpu/src/blk_ple.rs:222`) | `gpu/tests/v6_ple.rs` |
| `blk_qsa.rs` | blocks | bloco QSA de decode: projeções, KV, atenção esparsa/densa | `BlkQsa` (`engine/crates/gpu/src/blk_qsa.rs:60`), `QsaWorkspace` (`engine/crates/gpu/src/blk_qsa.rs:507`), `AttnMode` (`engine/crates/gpu/src/blk_qsa.rs:447`) | `gpu/tests/v7_qsa.rs` |
| `blk_top.rs` | blocks | hyper-mixer + `lm_head` + argmax na GPU | `TopHead` (`engine/crates/gpu/src/blk_top.rs:198`), `ArgmaxScratch` (`engine/crates/gpu/src/blk_top.rs:85`), `TopOutputs` (`engine/crates/gpu/src/blk_top.rs:328`) | `gpu/tests/v4b_hc_top.rs` |
| `plan.rs` | plans | captura, agendamento DAG, fusões e replay do decode | `DecodePlan` (`engine/crates/gpu/src/plan.rs:1612`), `ScheduledPlan` (`engine/crates/gpu/src/plan.rs:63`), `PosPatch` (`engine/crates/gpu/src/plan.rs:55`), `FusionScratch` (`engine/crates/gpu/src/plan.rs:646`), `PlePlanSlot` (`engine/crates/gpu/src/plan.rs:588`) | `gpu/tests/idxc_plan.rs` |
| `prefill.rs` | strategies | prefill em lote (teacher-forced) com per-layer e multi-layer | `PrefillWorkspace` (`engine/crates/gpu/src/prefill.rs:260`), `GdnWeights` (`engine/crates/gpu/src/prefill.rs:313`), `qsa_layer` (`engine/crates/gpu/src/prefill.rs:1315`), `prefill_batched_all_logits` (`engine/crates/gpu/src/prefill.rs:1540`) | `gpu/tests/v12_prefill.rs`, `v17_prefill.rs` |
| `verify.rs` | strategies | verify de largura r ∈ {2,3,4}, checkpoints e rollback | `VerifyState` (`engine/crates/gpu/src/verify.rs:2447`), `PendingVerify` (`engine/crates/gpu/src/verify.rs:2086`), `VerifyResult` (`engine/crates/gpu/src/verify.rs:2067`), `LayerStateRef` (`engine/crates/gpu/src/verify.rs:2440`) | `gpu/tests/v14_verify.rs`, `idxj_verify_identity.rs` |
| `mtp.rs` | strategies | cabeça MTP na GPU: preparação, draft e histórico | `MtpHead` (`engine/crates/gpu/src/mtp.rs:900`), `MtpDraft` (`engine/crates/gpu/src/mtp.rs:884`), `MtpPrepareOutput` (`engine/crates/gpu/src/mtp.rs:891`) | `gpu/tests/v13b_mtp.rs` |
| `spec.rs` | strategies | laço especulativo: política, `DepthController`, FRSpec, aceitação | `SpecMetalEngine` (`engine/crates/gpu/src/spec.rs:2464`), `DepthController` (`engine/crates/gpu/src/spec.rs:371`), `TokenPolicy` (`engine/crates/gpu/src/spec.rs:294`), `SpeculativeDecision` (`engine/crates/gpu/src/spec.rs:136`), `SpecStats` (`engine/crates/gpu/src/spec.rs:2412`) | `gpu/tests/v15_spec.rs` |
| `metal_engine.rs` | runtime | ciclo de vida do engine: estado KV/GDN/PLE, planos, commit/rollback | `MetalEngine` (`engine/crates/gpu/src/metal_engine.rs:218`), `EncodeMode` (`engine/crates/gpu/src/metal_engine.rs:54`), `PlanSummary` (`engine/crates/gpu/src/metal_engine.rs:67`), `MetalLayer` (`engine/crates/gpu/src/metal_engine.rs:187`) | `gpu/tests/v9_e2e.rs`, `v9_bench.rs` |
| `lib.rs` | fachada | fachada do crate + tabela de dono de cada módulo | `pub mod …` (`engine/crates/gpu/src/lib.rs:43-69`), re-exports (`engine/crates/gpu/src/lib.rs:71-74`) | unit tests do crate (`engine/crates/gpu/src/lib.rs:79-99`) |

### Onde mora cada comportamento

| Comportamento | Onde mora | Contrato / gate |
|---|---|---|
| **Verify esparso** | `engine/crates/gpu/src/verify.rs` (estado, pesos, plano; `VerifyState` `engine/crates/gpu/src/verify.rs:2447`), `engine/crates/gpu/src/k_index.rs` (indexer; `IndexerCache` `engine/crates/gpu/src/k_index.rs:423`), `engine/crates/gpu/src/blk_qsa.rs` (atenção esparsa; `BlkQsa` `engine/crates/gpu/src/blk_qsa.rs:60`), `engine/crates/gpu/src/metal_engine.rs` (pending/commit; `engine/crates/gpu/src/metal_engine.rs:1395`, `engine/crates/gpu/src/metal_engine.rs:1648`) | `v14_verify`, `idxj_verify_identity`, `idxb_sparse` |
| **MTP** | `engine/crates/gpu/src/mtp.rs` (cabeça GPU; `MtpHead` `engine/crates/gpu/src/mtp.rs:900`), `engine/crates/gpu/src/spec.rs` (draft/aceitação; `SpecMetalEngine` `engine/crates/gpu/src/spec.rs:2464`), `engine/crates/model/src/mtp.rs` (oráculo CPU) | `v13b_mtp`, `model/tests/parity_v13a_mtp.rs`, `v15_spec` |
| **DepthController** | `engine/crates/gpu/src/spec.rs:371` (`choose` `engine/crates/gpu/src/spec.rs:412`, `observe` `engine/crates/gpu/src/spec.rs:442`); em `judge-IDXl`: `:378`/`:425`/`:471`, probe da profundidade não escolhida | `v15_spec` (aceitação por profundidade), `idxj_verify_profile.rs:544`, teste de unidade `depth_controller_reprobes_shallow_depth_after_settling_deep` |
| **FRSpec** | `engine/crates/gpu/src/spec.rs:686-689` (nomes/defaults), `resolve_frspec_ids` `engine/crates/gpu/src/spec.rs:1327`, `canonical_frspec_ids` `engine/crates/gpu/src/spec.rs:1474`, fonte MSL inline `FRSPEC_KERNEL_SOURCE` `engine/crates/gpu/src/spec.rs:1139` | `v15_spec.rs:1134` (`v15_canonical_frspec_matches_mtplx_list`) |
| **Rollback GDN** | `engine/crates/gpu/src/verify.rs` (kernels de checkpoint `engine/crates/gpu/src/verify.rs:95-98`, `restore_gdn_and_ple` `engine/crates/gpu/src/verify.rs:3500`), `engine/crates/gpu/src/blk_gdn.rs` (estado recorrente `GdnStateGpu` `engine/crates/gpu/src/blk_gdn.rs:248`), `engine/crates/gpu/src/metal_engine.rs:1648` (`commit`); diferido desde a IDXk: `commit_deferred`/`settle_restore` (ver o topo) | `v14_verify`, `idxj_verify_identity`, `idxk_spec_identity` |
| **Sidecar PLE** | `engine/crates/model/src/ple.rs` (mmap borrowado de 12,8 GB; `NGramSidecar` `engine/crates/model/src/ple.rs:115`, `gather` `engine/crates/model/src/ple.rs:162`), `engine/crates/gpu/src/blk_ple.rs` (bloco GPU; `PleBlock` `engine/crates/gpu/src/blk_ple.rs:247`), `engine/crates/gpu/src/plan.rs:588` (`PlePlanSlot`) | `v6_ple`, `model/tests/parity_s4a_ple.rs` |
| **Servidor SSE** | `engine/crates/server/src/lib.rs:377` (`chat_completions`), `Sse::new` `engine/crates/server/src/lib.rs:614`, eventos `EngineEvent` em `engine/crates/server/src/engine_thread.rs:244`, detok em `engine/crates/server/src/detok.rs:16` | `server/tests/api_mock.rs:210`, `thinking_mock.rs:378`, `v10_metal_smoke.rs:346` |

---

## Invariantes

### Invariantes do ADR 006 (invariantes de ausência incluídas)

| # | Invariante (`docs/ADRs/006-engine-layered-runtime.md:47-54`) | Estado hoje | Evidência (HEAD) |
|---|---|---|---|
| 1 | Kernel **não** importa bloco, plano, estratégia nem runtime | ❌ **violada** | `gpu/src/k_index.rs:766` — kernel chama `crate::blk_qsa::project` (bloco); `gpu/src/k_index.rs:972` — teste chama `crate::metal_engine::pipeline_cache` (runtime) |
| 2 | Estratégia **não** chama o runtime de volta; recebe contexto do runtime | ❌ **violada** | `gpu/src/spec.rs:53` (`use crate::metal_engine::MetalEngine`), `gpu/src/verify.rs:54` (`use crate::metal_engine::host_prof`), `gpu/src/mtp.rs:626` (`crate::metal_engine::kernel_source`) |
| 3 | Plano montado uma vez; replay por passo não aloca, não lê env e não clona | ⚠️ **vale para o replay GPU; o passo completo ainda aloca** | Plano montado na abertura do engine (`metal_engine.rs:410`, `.context("build pre-resolved DecodePlan")` → `plan.rs:1632`); replay sem env/alocação em `plan.rs:1868` → `backend/src/recorder.rs:406-465`. **Caveat:** a preparação de host chama `PlePlanSlot::prepare` (`plan.rs:620-623`), que usa `PleWeights::embedding` → `NGramSidecar::gather` e aloca `Vec` (`model/src/ple.rs:162-169`) — fora do replay GPU, mas dentro do passo |
| 4 | Um command buffer por verify | ✅ **cumprida** | `gpu/src/verify.rs:3416-3419` (um `Recorder`, um `begin_step`) e `gpu/src/verify.rs:3461-3465` (`ensure!(stats.command_buffers == 1)`) |
| 5 | Mudança de estrutura é bit-idêntica (hash `idxj_verify_identity` + greedy iguais) | ✅ **gate externo, não invariante de código** | `gpu/tests/idxj_verify_identity.rs:283` (hash FNV por passo), `gpu/tests/v15_spec.rs:969-1015` (E1(b)) |
| 6 | `server` não conhece tipos de `gpu` além de traits de engine | ❌ **violada** | `engine/crates/server/Cargo.toml:15` (dependência do crate `gpu`), `server/src/engine_thread.rs:7-8` (`use gpu::metal_engine::host_prof`, `use gpu::spec::{SamplerTokenPolicy, SpecLmEngine}`), `server/src/engine_thread.rs:41` (`gpu::metal_engine::LONG_CONTEXT`) |

### Ciclos concretos entre módulos

| Ciclo | Evidência | Camadas envolvidas |
|---|---|---|
| `metal_engine` ↔ `verify` | runtime→estratégia em `metal_engine.rs:263`/`:1399-1410`; estratégia→runtime em `verify.rs:54` | runtime ↔ strategies |
| `metal_engine` ↔ `mtp` | runtime→estratégia em `engine/crates/gpu/src/metal_engine.rs:1709` (`&mut crate::mtp::MtpHead`); estratégia→runtime em `engine/crates/gpu/src/mtp.rs:626` | runtime ↔ strategies |
| `metal_engine` ↔ `spec` | estratégia→runtime em `spec.rs:53-54`; `spec` também usa o submódulo de plano do runtime (`spec.rs:54`) | strategies → runtime |
| `blk_top` ↔ `blk_hc` | `blk_top.rs:36` (`use crate::blk_hc::{HcBlock, HcWorkspace}`) e `blk_top.rs:420-422`; referência inversa documentada em `blk_hc.rs:31` | blocks ↔ blocks |
| `plan` → `verify` | `gpu/src/plan.rs:33-36` (`use crate::{…, verify}`) | plans → strategies |

### Invariantes operacionais adicionais (mantidas hoje)

| Invariante | Onde é garantido |
|---|---|
| Pesos nunca são copiados para a GPU (no-copy pack) | `gpu/src/pack.rs:1-9`; `backend/src/nocopy.rs:130` |
| Sidecar PLE é CPU-only e nunca vai para a GPU | `gpu/src/pack.rs:27-30` (`CPU_ONLY_FILES = ["ngram-table.safetensors"]`); `model/src/ple.rs:113-120` |
| Reduções sem atomics (determinismo) | `gpu/src/k_fused.rs:6`; `gpu/src/blk_top.rs:24-29`; teste `gpu/src/verify.rs:3683-3685` (`verify_source_compiles_without_atomics`) |
| Argmax totalmente ordenado (empate resolve pelo índice menor) | `gpu/src/blk_top.rs:24-29` |
| Um único processo GPU por vez, sob `lockf -k /tmp/llmh-pack.lock`, em AC, prefill serial | `docs/tasks/_worker_specs/TIDX-COMMON.md:16-20` |
| O `model` (oráculo CPU) não é editado pelas fatias Metal | `gpu/src/lib.rs:1-10` |

---

## Preocupações transversais

### Paridade e onde vivem os limiares

Os limiares **não** estão centralizados: cada gate carrega o seu.

| Onde | O que define |
|---|---|
| `gpu/src/harness.rs:56-86` | tiers genéricos: T0 bit-idêntico; T1 linear `mismatch_frac ≤ 1e-3`, `rel_l2 ≤ 3e-3`, ≤ 1 ULP BF16; T1 transcendental `mismatch_frac ≤ 2e-2`; T2 estado f32 com `rel_l2` explícito |
| `gpu/tests/idxb_sparse.rs:138` | atenção esparsa vs densa: `rel_l2 < 1e-2`; o teto publicado do gate é `≤ 3,633e-3` (`docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md:143`) |
| `gpu/tests/idxc_plan.rs:279-281` e `:308-312` | plano unfused **bit-idêntico** ao serial; fused `rel_l2 < 2e-2` e mesmo top-1 |
| `gpu/tests/v14_verify.rs` | paridade de estado/rollback do verify (critérios (a)–(d) do ADR 005) |
| `gpu/tests/v15_spec.rs:969-1015` | regra E1(b) e margem de 2 ULP BF16 |
| `docs/benchmarks/ratchet.json` | registro do ratchet (métricas de desempenho e corretude) |
| `docs/tasks/_worker_specs/TIDX-COMMON.md:21-27` | gates obrigatórios da trilha (idxb_sparse, idxc_plan, v9_e2e e a lista de pack) |

> Observação: o critério escrito no código (`idxb_sparse.rs:138`, `< 1e-2`) é mais frouxo que o teto
> publicado do gate (`≤ 3,633e-3`). Quem decidir o padrão deve reconciliar os dois — esta
> documentação **não** altera limiar.

### E1(b)

- Regra: a saída greedy especulativa deve ser **exata**; na primeira divergência, a margem AR
  pode ser `≤ 2 ULP bf16` (inclusivo) e o resultado ainda passa
  (`docs/reviews/2026-12-13-emenda-e9-v15-spec.md:16`).
- **E1(b) nunca aceita token em produto**: o servidor compara os tokens escolhidos
  (`docs/ADRs/005-mtp-speculative.md:79`).
- Implementação: `gpu/tests/v15_spec.rs:969-1015` (`evaluate_e1b_parity`) e
  `gpu/tests/idxg_long_mtp.rs:330` (`long_context_mtp_depth2_matches_depth0_greedy`).
- Situação registrada no último bench: `prefill_8k`, `prefill_32k` e os prompts de código passam;
  `decode_1k` reprova por divergência pré-existente de 4 ULP
  (`docs/benchmarks/2026-12-15-idxg-mtp-long-context.md:33-45`).

### Ratchet

- Ferramenta: `docs/tasks/_runner/ratchet.py` (`check`/`update`/`show`; registro em
  `docs/tasks/_runner/ratchet.py:1-11` e `docs/benchmarks/ratchet.json:1-3`).
- Regra: o *best-so-far* da máquina é o piso; **qualquer** regressão bloqueia, exceto métricas
  marcadas como informacionais (`ratchet.py:109-112`).
- `docs/benchmarks/ratchet.json` **não pode ser editado** pelas fatias; métricas novas vão para
  `docs/tasks/TASK-003-artifacts/ratchet_pending/<FATIA>.json` (`TIDX-COMMON.md:28`).
- Ruído: diferenças < 3 % exigem A/B alternado (`TIDX-COMMON.md:29`).

### Lock da GPU e do pack

- O `lockf -k /tmp/llmh-pack.lock` é um **lock de sistema de arquivos** usado como convenção de
  exclusão mútua entre workers que tocam GPU/pack — não é um lock do driver Metal
  (`TIDX-COMMON.md:16`).
- Regras que andam junto: `--release`, `--test-threads=1`, máquina em AC (`pmset -g batt`),
  nenhum outro processo de GPU, e o lock só é retido durante o comando.
- Pack canônico: `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned` (`TIDX-COMMON.md:17`).

### Determinismo

- Nenhuma redução usa atomics; o argmax é uma ordem total (valor decrescente, índice crescente)
  (`gpu/src/blk_top.rs:24-29`, `gpu/src/k_fused.rs:6`).
- O sampler estocástico usa `SplitMix64` com semente explícita
  (`model/src/sampler.rs:88`, `model/tests/sampler.rs:197`).
- `SpecMetalEngine::reset_stats` zera contadores por request (`gpu/src/spec.rs:2571`).

---

## Variáveis de ambiente `LLMH_*`

Inventário completo das 105 variáveis `LLMH_*` lidas no código de `engine/crates` no HEAD.
Nesta seção, os caminhos são relativos a `engine/crates/` (ex.: `gpu/src/spec.rs:121` =
`engine/crates/gpu/src/spec.rs:121`).

> Método de levantamento: varredura de `LLMH_[A-Z0-9_]+` sobre **todo** o Rust de `engine/crates`
> (inclusive comentários, constantes e usos nãoliterais), não apenas o literal quoted da spec
> (`grep -rhoE '"LLMH_[A-Z0-9_]+"' engine/crates`). O resultado é um superconjunto do da spec:
> 105 nomes, conferidos um a um contra o inventário do código.

**Classes:** `Prod` (produção), `A/B` (kill switch de comparação em processo), `Diag` (diagnóstico),
`Teste` (gate/benchmark), `Ferram` (ferramenta).

**Legenda de remoção:** `não` = manter; `quando` = remover após a decisão de produto/owner;
`unificar` = mover para config única (ARQ0d); `manter` = parte do protocolo de teste.

### Produção, A/B e diagnóstico (24)

| Variável | Arquivo:linha → função | Efeito | Padrão | Classe | Remoção |
|---|---|---|---|---|---|
| `LLMH_BACKEND` | `server/src/bin/serve.rs:29` → `Backend::from_env` | seleciona backend `cpu` ou `metal` | `cpu` (`serve.rs:31`, `:40`) | Prod | não |
| `LLMH_BIND` | `server/src/bin/serve.rs:136` → `main` | endereço de escuta do servidor HTTP | `127.0.0.1:8000` (`serve.rs:137`) | Prod | não |
| `LLMH_PACK` | `server/src/bin/serve.rs:84` → `pack_dir`; `gpu/tests/v0_infra.rs:90` → `pack_path` | caminho do pack de pesos | `$HOME/.cache/llm-homelab/pack-aligned` (`serve.rs:73-77`) | Prod | unificar com `QWEN4_PACK` |
| `LLMH_KV_CAP` | `server/src/engine_thread.rs:67` → `ContextCap::from_env` | teto de contexto pedido ao engine | `2048` (`SERVER_CONTEXT_LIMIT`, `engine_thread.rs:18`, `:75`) | Prod | não |
| `LLMH_QSA_INDEXER` | `gpu/src/metal_engine.rs:82` → `qsa_indexer_enabled`; `server/src/engine_thread.rs:68` → `ContextCap::from_env` | liga o indexer QSA (habilita contexto longo) | desligado (`0`) | Prod | não |
| `LLMH_MTP_DEPTH` | `gpu/src/spec.rs:121` → `mtp_depth_from_env` | profundidade do draft MTP (`0` desliga) | `2` (`spec.rs:62`, `:123`) | Prod | não |
| `LLMH_MTP_KV_CAP` | `gpu/src/spec.rs:78` → `mtp_kv_cap_from_env` | cap do KV da cabeça MTP; precisa `> 512 + 3*2` e `≤ 32768` | `2048` (`MAX_CONTEXT`, `spec.rs:92`) | Prod | não |
| `LLMH_MTP_ADAPTIVE` | `gpu/src/spec.rs:357` → `adaptive_depth_enabled` | liga/desliga o `DepthController` | ligado (≠ `0`) | A/B | quando (decisão de produto) |
| `LLMH_MTP_PROBE_OTHER` | `gpu/src/spec.rs:362` → `probe_other_enabled` (em `judge-IDXl`) | probe do `DepthController` na profundidade não escolhida (IDXl) | ligado (≠ `0`) | A/B | quando |
| `LLMH_IDXK_SYNC_ROLLBACK` | `gpu/src/metal_engine.rs:1693` → `commit_deferred` (em `judge-IDXl`) | `1` volta ao rollback GDN síncrono (IDXk) | desligado (diferido) | A/B | quando |
| `LLMH_SPEC_OVERLAP` | `gpu/src/spec.rs:351` → `overlap_enabled` | overlap entre draft e verify-encode | ligado (≠ `0`) | A/B | quando |
| `LLMH_FRSPEC_N` | `gpu/src/spec.rs:1328` → `resolve_frspec_ids` | tamanho do vocabulário do draft; `0` desliga o FRSpec | `65536` (`FRSPEC_DEFAULT_N`, `spec.rs:688`) | Prod | não |
| `LLMH_FRSPEC_VOCAB` | `gpu/src/spec.rs:1340` → `resolve_frspec_ids` | vocabulário do draft (`builtin:…` ou arquivo externo) | `builtin:qwen38-code-64k` (`spec.rs:689`) | Prod | não |
| `LLMH_PLE_PREFETCH` | `model/src/ple.rs:224` → `prefetch_enabled` | prefetch do sidecar PLE | ligado (≠ `0`) | A/B | quando |
| `LLMH_HOST_PROF` | `gpu/src/metal_engine.rs:121` → `host_prof::enabled` | imprime timers de host por request | desligado | Diag | sim |
| `LLMH_SPEC_LOG` | `gpu/src/spec.rs:2645` → `log_stats_if_enabled` | imprime contadores da geração especulativa | desligado | Diag | sim |
| `LLMH_V12_DEBUG_LAYERS` | `gpu/src/metal_engine.rs:932` → `prefill_batched_chunk` | quantas camadas o prefill processa | todas (`self.layers.len()`) | Diag | sim |
| `LLMH_V12_PROFILE_LAYERS` | `gpu/src/metal_engine.rs:936` → `prefill_batched_chunk` | perfil por camada no prefill | desligado | Diag | sim |
| `LLMH_V17_TRACE` | `gpu/src/metal_engine.rs:1091` → `prefill_batched_chunk` | trace de tempo por chunk do prefill | desligado | Diag | sim |
| `LLMH_VERIFY_SLOT0` | `gpu/src/metal_engine.rs:1429` → `skip_slot0_checkpoint_once` | mantém o checkpoint GDN do slot 0 | desligado (pula o checkpoint) | A/B | sim |
| `LLMH_VERIFY_DENSE` | `gpu/src/verify.rs:2473` → `verify_dense_forced` | força o verify denso antigo | desligado | Diag | sim |
| `LLMH_VERIFY_QMV_RPS` | `gpu/src/verify.rs:2147` → `qmv_wide_rows_per_sg` | força rows/simdgroup do `qmv_wide` (`1`,`2`,`4`,`8`,`q4_8`) | heurística por shape (`verify.rs:2155-2160`) | A/B | sim |
| `LLMH_PROFILE_BY_SHAPE` | `gpu/src/plan.rs:2545` → `profile_by_shape` | agrupa o perfil por `(kernel, params)` | desligado | Diag | sim |
| `LLMH_PROFILE_ONLY_FULL` | `gpu/src/plan.rs:2592` → `ablation_profile` | roda só o perfil completo (sem ablação) | desligado | Diag | sim |
| `LLMH_IDXJ_GAP_US` | `gpu/src/plan.rs:2563` → `ablation_profile` | gap (µs) entre replays no ablation | `0` | Diag | sim |

### Ferramentas (1)

| Variável | Arquivo:linha → função | Efeito | Padrão | Classe | Remoção |
|---|---|---|---|---|---|
| `LLMH_PYTHON` | `model/src/bin/generate_cli.rs:146` → `encode_prompt` | interpretador usado para tokenizar `--prompt` | `python3` | Ferram | unificar (config) |

### Testes, gates e benchmarks (80)

Padrões repetidos (o valor vem do pai; o filho só o consome):
`LLMH_<FATIA>_CHILD` marca o processo filho; `..._CHILD_ARTIFACT` é o caminho do JSON de saída;
`..._REPETITION` é o índice da repetição; `..._CHILD_IDX`/`..._CHILD_OUT` são índice e arquivo de saída.

| Variável | Arquivo:linha → função | Efeito | Padrão | Classe | Remoção |
|---|---|---|---|---|---|
| `LLMH_DUMPS` | `engine/crates/gpu/tests/v0_infra.rs:98` → `dumps_path` (idem em ~20 testes) | diretório dos dumps v2 | `$HOME/.cache/llm-homelab/dumps/v2` (`engine/crates/gpu/tests/v0_infra.rs:102`) | Teste | manter |
| `LLMH_SOURCE_PACK` | `engine/crates/loader/tests/pack_align.rs:21` → `source_path` | pack de origem do realinhamento | `$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (`engine/crates/loader/tests/pack_align.rs:25`) | Teste | manter |
| `LLMH_IDXA_CAPTURE` | `model/tests/idxa_indexer_parity.rs:18` → `capture_root` | pasta das capturas do indexer | `docs/tasks/TASK-003-artifacts` (`idxa_indexer_parity.rs:26`) | Teste | manter |
| `LLMH_QSA_DEBUG` | `model/tests/parity_s4b_qsa.rs:88` → `check_phase` | imprime shapes/dados na paridade QSA | desligado | Teste | manter |
| `LLMH_S8_CHILD_MODE` | `model/tests/bench_s8.rs:14` (const) | modo do filho CPU (`Bf16Emu`/`F32`) | injetado pelo pai | Teste | manter |
| `LLMH_S8_CHILD_REPETITION` | `model/tests/bench_s8.rs:15` (const) | índice da repetição do filho | injetado pelo pai | Teste | manter |
| `LLMH_S8_CHILD_ARTIFACT` | `model/tests/bench_s8.rs:16` (const) | arquivo JSON do filho | injetado pelo pai | Teste | manter |
| `LLMH_S9_PROMPTS` | `model/tests/parity_s9_oracle64.rs:159` → `s9_oracle64_logits_and_metrics` | prompts do oráculo f64 | `P1,P2,P3` | Teste | manter |
| `LLMH_IDXG_PROMPT` | `gpu/tests/idxg_long_mtp.rs:336` → `long_context_mtp_depth2_matches_depth0_greedy` | prompt do gate IDXg | `prefill_8k` (`:336`); `decode_1k` em `:607` | Teste | manter |
| `LLMH_IDXG_PROMPT_FILE` | `gpu/tests/idxg_long_mtp.rs:346` → idem | arquivo de texto alternativo | prompt nomeado | Teste | manter |
| `LLMH_IDXG_TOKENS` | `gpu/tests/idxg_long_mtp.rs:337` → idem | tokens gerados (mín. 64) | `128` (`:340`) | Teste | manter |
| `LLMH_IDXG_CHAIN` | `gpu/tests/idxg_long_mtp.rs:605` → `verify_commit_chain_matches_ar` | modo da cadeia de commit (`accept`/`reject`) | `accept` | Teste | manter |
| `LLMH_IDXJ_PROMPT` | `gpu/tests/idxj_verify_profile.rs:305`; `idxj_verify_identity.rs:288` | prompt do perfil/identidade IDXj | `decode_1k` | Teste | manter |
| `LLMH_IDXJ_PROMPT_FILE` | `gpu/tests/idxj_verify_profile.rs:278` → `load_prompt` | arquivo de prompt alternativo | prompt nomeado | Teste | manter |
| `LLMH_IDXJ_PROMPTS` | `gpu/tests/idxj_verify_profile.rs:550` → `spec_depth_sweep` | lista de prompts do depth sweep | `decode_1k` | Teste | manter |
| `LLMH_IDXJ_DEPTHS` | `gpu/tests/idxj_verify_profile.rs:551` → `spec_depth_sweep` | profundidades MTP varridas | `1,2` | Teste | manter |
| `LLMH_IDXJ_ITERS` | `gpu/tests/idxj_verify_profile.rs:306` → `verify_vs_decode_gpu_profile` | iterações do perfil | `24` (`:309`) | Teste | manter |
| `LLMH_IDXJ_ROWS` | `gpu/tests/idxj_verify_profile.rs:337` → idem | largura do verify medida | `3` | Teste | manter |
| `LLMH_IDXJ_REPS` | `gpu/tests/idxj_verify_profile.rs:557` → `spec_depth_sweep` | repetições por profundidade | `2` | Teste | manter |
| `LLMH_IDXJ_TOKENS` | `gpu/tests/idxj_verify_profile.rs:556` → `spec_depth_sweep` | tokens gerados no sweep | `64` | Teste | manter |
| `LLMH_IDXJ_ROUNDS` | `gpu/tests/idxj_verify_profile.rs:454` → `verify_ab_interleaved` | rodadas do A/B intercalado | `8` | Teste | manter |
| `LLMH_IDXJ_AB_A` | `gpu/tests/idxj_verify_profile.rs:452` → idem | spec `VAR=val,…` da variante A | vazio | Teste | manter |
| `LLMH_IDXJ_AB_B` | `gpu/tests/idxj_verify_profile.rs:453` → idem | spec `VAR=val,…` da variante B | vazio | Teste | manter |
| `LLMH_IDXJ_ABLATION` | `gpu/tests/idxj_verify_profile.rs:403` → `verify_vs_decode_gpu_profile` | habilita o ablation profile | desligado | Teste | manter |
| `LLMH_IDXJ_FULL_ONLY` | `gpu/tests/idxj_verify_profile.rs:405` → idem | só o perfil completo | desligado | Teste | manter |
| `LLMH_IDXJ_NO_KERNELS` | `gpu/tests/idxj_verify_profile.rs:389` → idem | pula o perfil por kernel | desligado | Teste | manter |
| `LLMH_IDXJ_REPEAT` | `gpu/tests/idxj_verify_profile.rs:354` → idem | repete os mesmos 3 tokens | desligado | Teste | manter |
| `LLMH_V0B_CHILD` | `gpu/tests/v0_infra.rs:85` (const) | executa o gate como processo filho | desligado | Teste | manter |
| `LLMH_V0B_CHILD_ARTIFACT` | `gpu/tests/v0_infra.rs:87` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V0B_REPETITION` | `gpu/tests/v0_infra.rs:86` (const) | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V1_CHILD` | `gpu/tests/v1_qmv.rs:25` (const) | modo filho do gate V1 | desligado | Teste | manter |
| `LLMH_V1_CHILD_ARTIFACT` | `gpu/tests/v1_qmv.rs:665` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V1_REPETITION` | `gpu/tests/v1_qmv.rs:660` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V2A_CHILD` | `gpu/tests/v2a_router_gather.rs:1467` → `run_parent` | modo filho do gate V2a | desligado | Teste | manter |
| `LLMH_V2A_CHILD_ARTIFACT` | `gpu/tests/v2a_router_gather.rs:1438` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V2A_REPETITION` | `gpu/tests/v2a_router_gather.rs:1433` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V2A_TF` | `gpu/tests/v2a_router_gather.rs:430` → `tf_cache_path` | cache de referência TensorFlow | caminho derivado do repo | Teste | manter |
| `LLMH_V2B_CHILD` | `gpu/tests/v2b_moe_block.rs:1072` → `run_parent` | modo filho do gate V2b | desligado | Teste | manter |
| `LLMH_V2B_CHILD_ARTIFACT` | `gpu/tests/v2b_moe_block.rs:1045` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V2B_REPETITION` | `gpu/tests/v2b_moe_block.rs:1040` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V2B_TF` | `gpu/tests/v2b_moe_block.rs:400` → `tf_cache_path` | cache de referência TensorFlow | caminho derivado do repo | Teste | manter |
| `LLMH_V4A_CHILD` | `gpu/tests/v4a_dense.rs:67` (const) | modo filho do gate V4a | desligado | Teste | manter |
| `LLMH_V4A_CHILD_ARTIFACT` | `gpu/tests/v4a_dense.rs:69` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V4A_REPETITION` | `gpu/tests/v4a_dense.rs:68` (const) | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V4B_CHILD` | `gpu/tests/v4b_hc_top.rs:92` (const) | modo filho do gate V4b | desligado | Teste | manter |
| `LLMH_V4B_CHILD_ARTIFACT` | `gpu/tests/v4b_hc_top.rs:94` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V4B_REPETITION` | `gpu/tests/v4b_hc_top.rs:93` (const) | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V5B_CHILD` | `gpu/tests/v5b_gdn_block.rs:1293` → `run_parent` | modo filho do gate V5b | desligado | Teste | manter |
| `LLMH_V5B_CHILD_ARTIFACT` | `gpu/tests/v5b_gdn_block.rs:1273` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V5B_REPETITION` | `gpu/tests/v5b_gdn_block.rs:1269` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V6_CHILD` | `gpu/tests/v6_ple.rs:40` (const) | modo filho do gate V6 | desligado | Teste | manter |
| `LLMH_V6_CHILD_ARTIFACT` | `gpu/tests/v6_ple.rs:42` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V6_REPETITION` | `gpu/tests/v6_ple.rs:41` (const) | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V7_CHILD` | `gpu/tests/v7_qsa.rs:2545` → `run_parent` | modo filho do gate V7 | desligado | Teste | manter |
| `LLMH_V7_CHILD_ARTIFACT` | `gpu/tests/v7_qsa.rs:2522` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V7_REPETITION` | `gpu/tests/v7_qsa.rs:2517` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V7_EXPORT_2PASS` | `gpu/tests/v7_qsa.rs:1266` → `export_two_pass_case` | exporta casos 2-pass (kL ∈ {1024,1100,2048}) | desligado | Teste | manter |
| `LLMH_V8A_CHILD` | `gpu/tests/v8a_qmv_wide.rs:712` → `run_parent` | modo filho do gate V8a | desligado | Teste | manter |
| `LLMH_V8A_CHILD_ARTIFACT` | `gpu/tests/v8a_qmv_wide.rs:662` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V8A_REPETITION` | `gpu/tests/v8a_qmv_wide.rs:661` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V8B_CHILD` | `gpu/tests/v8b_qmm.rs:597` → `run_parent` | modo filho do gate V8b | desligado | Teste | manter |
| `LLMH_V8B_CHILD_ARTIFACT` | `gpu/tests/v8b_qmm.rs:577` → `run_child` | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V8B_REPETITION` | `gpu/tests/v8b_qmm.rs:575` → `run_child` | índice da repetição | injetado pelo pai | Teste | manter |
| `LLMH_V9_BENCH_CHILD` | `gpu/tests/v9_bench.rs:16` (const) | modo filho do bench V9 | desligado | Teste | manter |
| `LLMH_V9_BENCH_ARTIFACT` | `gpu/tests/v9_bench.rs:17` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V11A_BENCH_CHILD` | `gpu/tests/v11a_bench.rs:50` (const) | modo filho do bench V11a | desligado | Teste | manter |
| `LLMH_V11A_BENCH_ARTIFACT` | `gpu/tests/v11a_bench.rs:51` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V11B_CHILD` | `gpu/tests/v11b_fused.rs:31` (const) | modo filho do gate V11b | desligado | Teste | manter |
| `LLMH_V11B_CHILD_IDX` | `gpu/tests/v11b_fused.rs:32` (const) | índice do filho | injetado pelo pai | Teste | manter |
| `LLMH_V11B_CHILD_OUT` | `gpu/tests/v11b_fused.rs:33` (const) | arquivo de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V12_LAYERS` | `gpu/tests/v12_prefill.rs:377` → `v12_layer_parity` | lista de camadas na paridade do prefill | todas (0..40, `:386`) | Teste | manter |
| `LLMH_V13B_BENCH_CHILD` | `gpu/tests/v13b_mtp.rs:33` (const) | modo filho do bench V13b | desligado | Teste | manter |
| `LLMH_V13B_BENCH_ARTIFACT` | `gpu/tests/v13b_mtp.rs:34` (const) | JSON de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V14_CHILD` | `gpu/tests/v14_verify.rs:28` (const) | modo filho do gate V14 | desligado | Teste | manter |
| `LLMH_V14_CHILD_IDX` | `gpu/tests/v14_verify.rs:29` (const) | índice do filho | injetado pelo pai | Teste | manter |
| `LLMH_V14_CHILD_OUT` | `gpu/tests/v14_verify.rs:30` (const) | arquivo de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V15_CHILD` | `gpu/tests/v15_spec.rs:60` (const) | modo filho do gate V15 | desligado | Teste | manter |
| `LLMH_V15_CHILD_IDX` | `gpu/tests/v15_spec.rs:61` (const) | índice do filho | injetado pelo pai | Teste | manter |
| `LLMH_V15_CHILD_OUT` | `gpu/tests/v15_spec.rs:62` (const) | arquivo de saída do filho | injetado pelo pai | Teste | manter |
| `LLMH_V15_COOLDOWN_S` | `gpu/tests/v15_spec.rs:1659` → `v15_spec_gate` | pausa de resfriamento entre processos | `15` s (`v15_spec.rs:56`) | Teste | manter |
| `LLMH_V17_ROWS` | `gpu/tests/v17_prefill.rs:71` → `v17_profile_stages` | largura do chunk medido | `PREFILL_CHUNK = 1024` (`prefill.rs:112`; o prefill do motor usa 2048 por padrão desde a IDXr2, `IDXR_PREFILL_CHUNK`, `prefill.rs:118`) | Teste | manter |

**Contagem:** 24 (produção/A-B/diag) + 1 (ferramenta) + 80 (testes) = **105** variáveis.

> Nota de hygiene: `LLMH_PACK` e `LLMH_DUMPS` aparecem em dezenas de arquivos de teste; a tabela
> cita a ocorrência canônica. `PACK` (sem prefixo) ainda é aceito como fallback legado em
> `gpu/tests/v0_infra.rs:90` e `model/tests/bench_s8.rs:40` — candidato natural a remoção.

---

## Mapa teste → o que prova

### Gates de pack (GPU + pack; `lockf`, `--release`, `--ignored`, `--test-threads=1`)

| Teste | O que prova | Referência |
|---|---|---|
| `gpu/tests/v0_infra.rs` | device Metal, buffers no-copy, cache de pipelines, recorder, harness GPU×CPU e microbench de dispatch | `v0_infra_gate` (`:1264`) |
| `gpu/tests/v1_qmv.rs` | `qmv` q4/q8 (M=1) bate com a porta MLX | `v1_qmv_gate` (`:873`) |
| `gpu/tests/v2a_router_gather.rs` | router MoE (softmax, top-8, normalização) e `gather_qmv` | `v2a_router_gather_gate` (`:1594`) |
| `gpu/tests/v2b_moe_block.rs` | bloco MoE de decode (M=1) no pack real | `v2b_moe_block_gate` (`:1230`) |
| `gpu/tests/v3_elem.rs` | kernels elementwise, normas e embedding | `v3_elem_gate` (`:1725`) |
| `gpu/tests/v4a_dense.rs` | GEMV/GEMM denso BF16 | `v4a_dense_gate` (`:812`) |
| `gpu/tests/v4b_hc_top.rs` | HC read/write, top mixer, `lm_head` e argmax | `v4b_hc_top_gate` (`:1503`) |
| `gpu/tests/v5a_gdn_pre.rs` | conv1d, split+L2 e gates do GDN | `v5a_gdn_pre_gate` (`:754`) |
| `gpu/tests/v5b_gdn_block.rs` | recorrência delta-rule, gated norm, checkpoints e bloco GDN | `v5b_gdn_block_gate` (`:1427`) |
| `gpu/tests/v6_ple.rs` | bloco PLE na GPU com gather exato do sidecar CPU | `v6_ple_gate` (`:1070`) |
| `gpu/tests/v7_qsa.rs` | QSA de decode (`blk_qsa` + `k_attn`), 1 e 2 passes | `v7_qsa_gate` (`:2781`) |
| `gpu/tests/v8a_qmv_wide.rs` | `qmv_wide` para M ∈ {2,3,4,8,12} e `gather_qmv` por par | `v8a_qmv_wide_gate` (`:846`) |
| `gpu/tests/v8b_qmm.rs` | `qmm`, `qmm_splitk` e `gather_qmm_rhs` | `v8b_qmm_gate` (`:688`) |
| `gpu/tests/v9_e2e.rs` | pipeline end-to-end e limiares do plano autoritativo | `v9_e2e_gate` (`:249`), `thresholds_match_the_authoritative_plan` (`:239`) |
| `gpu/tests/v9_bench.rs` | tok/s de decode/prefill, RSS e protocolo de medição | `v9_bench_gate` (`:388`), `protocol_matches_s8_and_v_m1` (`:380`) |
| `gpu/tests/v11a_bench.rs` | `DecodePlan` pré-resolvido + double buffer + chain BF16 | `v11a_bench_gate` (`:913`) |
| `gpu/tests/v11b_fused.rs` | fusões V11b, zero atomics e paridade por fusão | `v11b_fused_gate` (`:816`), `v11b_fused_synthetic_and_zero_atomics` (`:784`) |
| `gpu/tests/v12_prefill.rs` | paridade de kernel e de camada do prefill em lote | `v12_kernel_parity` (`:357`), `v12_layer_parity` (`:367`), `v12_batched_gate` (`:570`) |
| `gpu/tests/v13b_mtp.rs` | draft MTP no pack real contra o oráculo CPU Bf16Emu | `v13b_mtp_gate` (`:328`) |
| `gpu/tests/v14_verify.rs` | verify r ∈ {2,3,4}: paridade, checkpoints, rollback, zero atomics | `v14_verify_gate` (`:987`), `v14_constants_and_zero_atomics` (`:959`) |
| `gpu/tests/v15_spec.rs` | aceitação E1(b), marginal χ², validação de `LLMH_MTP_DEPTH`, FRSpec canônico | `v15_spec_gate` (`:1160`), `v15_criterion_b_chi2_marginal_passes` (`:1097`), `v15_mtp_depth_env_validation` (`:1121`), `v15_canonical_frspec_matches_mtplx_list` (`:1134`) |
| `gpu/tests/v17_prefill.rs` | perfil por sub-etapa do prefill e bytes do workspace | `v17_profile_stages` (`:70`), `v18_workspace_bytes` (`:244`) |
| `gpu/tests/idxb_indexer.rs` | kernels do indexer contra a captura MLX; top-k paralelo | `indexer_kernels_match_the_capture` (`:170`), `query_preparation_matches_the_capture` (`:311`) |
| `gpu/tests/idxb_pack.rs` | indexer ligado nos pesos reais do pack | `indexer_runs_on_the_real_pack` (`:55`) |
| `gpu/tests/idxb_sparse.rs` | atenção esparsa vs densa (qualidade do top-k) | `sparse_attention_matches_dense_on_a_short_context` (`:46`), `evaluate_topk_quality_vs_dense_2k` (`:144`) |
| `gpu/tests/idxc_plan.rs` | `DecodePlan` com indexer: patching de posição/grade, unfused bit-idêntico, fused `rel_l2 < 2e-2` | `sparse_indexer_plan_patches_positions_and_grid_shapes` (`:70`), `decode_plan_with_indexer_matches_legacy_serial` (`:201`) |
| `gpu/tests/idxg_long_mtp.rs` | MTP depth 2 em contexto longo vs depth 0 (E1(b)) e cadeia de commit/rollback | `long_context_mtp_depth2_matches_depth0_greedy` (`:330`), `verify_commit_chain_matches_ar` (`:600`) |
| `gpu/tests/idxj_verify_identity.rs` | identidade bit a bit do verify (hash FNV de logits/argmax/hidden) | `verify_outputs_hash` (`:283`) |
| `gpu/tests/idxj_verify_profile.rs` | custo do verify r=3 vs decode M=1, A/B intercalado, depth sweep | `verify_vs_decode_gpu_profile` (`:300`), `verify_ab_interleaved` (`:446`), `spec_depth_sweep` (`:544`) |

### Oráculo CPU e paridade por etapa (`model/tests`)

| Teste | O que prova | Referência |
|---|---|---|
| `s0_foundation.rs` | quantização q4/q8 e dense BF16 contra referência escalar; `MockEngine` determinístico | `qlinear_matches_scalar_reference_for_4_and_8_bit_with_three_rows` (`:126`) |
| `sampler.rs` | contrato do sampler (penalties, top-k/top-p, min_p, seed, χ²) | `defaults_match_spec_001` (`:44`), `unfiltered_sampling_matches_softmax_chi_square` (`:216`) |
| `parity_s1_top_head.rs` | top mixer + `lm_head` no pack real | `real_pack_plumbing_top_mixer` (`:33`) |
| `parity_s3a_hc.rs` | bloco HC (prefill + decode) | `parity_s3a_hc_p2_prefill_and_decode` (`:78`) |
| `parity_s3b_moe.rs` | MoE nas camadas 0, 3 e 39 | `moe_parity_p2_layers_0_3_39` (`:286`) |
| `parity_s3c_gdn.rs` | GDN real: prefill, decode e chunking | `real_pack_gdn_parity_prefill_decode_and_chunking` (`:73`) |
| `parity_s3d_layer0.rs` | camada 0 teacher-forced e a partir do embed | `parity_s3d_layer0_p2_teacher_forced_and_p1_from_embed` (`:87`) |
| `parity_s4a_ple.rs` | n-gram/sidecar PLE e paridade P1/P2/decode | `ngram_rows_eos_in_the_middle_matches_numpy_reference` (`:10`), `parity_p1_p2_and_decode_against_v2` (`:139`) |
| `parity_s4b_qsa.rs` | QSA nas camadas 3 e 7 | `parity_s4b_qsa_p2_prefill_and_decode_layers_3_and_7` (`:129`) |
| `parity_s4c_layers04.rs` | camadas 0..4 | `parity_s4c_layers_0_through_4` (`:124`) |
| `parity_s5a_full.rs` | prefill completo P2, logits e roteamento | `parity_s5a_full_prefill_logits` (`:400`) |
| `parity_s5b_decode.rs` | cache KV + greedy | `parity_s5b_cache_and_greedy` (`:122`) |
| `parity_s9_oracle64.rs` | logits/métricas do oráculo f64 de 64 bits | `s9_oracle64_logits_and_metrics` (`:158`) |
| `parity_v13a_mtp.rs` | oráculo CPU da cabeça MTP contra a captura MTPLX | `parity_v13a_mtp_oracle` (`:216`) |
| `idxa_indexer_parity.rs` | indexer QSA contra a referência MLX | `indexer_matches_the_mlx_reference` (`:161`), `query_preparation_matches_the_mlx_reference` (`:154`) |
| `bf16emu_*_stages.rs` | cada estágio (HC, GDN, MoE, PLE, QSA) contra o MLX | `hc_stages_against_mlx` (`bf16emu_hc_stages.rs:29`), `gdn_stages_against_mlx` (`:43`), `moe_stages_against_mlx` (`:41`), `ple_against_mlx` (`:27`), `qsa_attention_against_mlx` (`:28`) |
| `bench_s8.rs` | baseline CPU (Bf16Emu vs F32) para o bench V9 | `s8_cpu_baseline` (`:295`) |

### Servidor (`server/tests`)

| Teste | O que prova | Referência |
|---|---|---|
| `api_mock.rs` | contrato HTTP: `/health`, `/v1/models`, stream e não-stream, usage, 400/429, stop tokens | `health_and_models_report_the_configured_model` (`:134`), `stream_preserves_split_utf8_usage_finish_and_done_sentinel` (`:210`), `second_request_is_429_while_the_engine_is_occupied` (`:312`) |
| `api_real.rs` | servidor real: stream e não-stream batem com o greedy S5b | `real_server_matches_s5b_greedy_stream_and_non_stream` (`:319`) |
| `thinking_mock.rs` | política de thinking: precedência, budget, deltas SSE separados, bit-exactness | `precedence_covers_fourteen_request_combinations` (`:187`), `sse_has_separate_reasoning_deltas_and_detailed_usage` (`:378`) |
| `toolcalls_mock.rs` | streaming de tool calls (shape OpenAI, `tool_choice=none`) | `stream_emits_complete_indexed_calls_only_at_block_close` (`:273`) |
| `toolcalls_real.rs` | tool call real com tokenizer real | `real_weather_tool_call_smoke` (`:73`) |
| `v10_metal_smoke.rs` | binário `serve` real: backend inválido, bind efêmero, Metal + pack, SSE | `serve_rejects_unknown_backend_without_loading_pack` (`:327`), `v10_metal_smoke` (`:346`) |
| `v15_spec_server.rs` | servidor com MTP: `LLMH_MTP_DEPTH` inválido, budget e paridade greedy | `serve_rejects_invalid_mtp_depth_without_loading_pack` (`:335`), `v15_spec_server_metal_budget_and_greedy_parity` (`:671`) |

### Loader e tokenizer

| Teste | O que prova | Referência |
|---|---|---|
| `loader/tests/pack_align.rs` | realinhamento do pack real é completo e idempotente | `real_pack_alignment_is_complete_and_idempotent` (`:72`) |
| `tokenizer/tests/golden_tokenizer.rs` | encode/decode BPE contra goldens | `golden_tokenizer_encode_decode` (`:12`) |
| `tokenizer/tests/golden_encoder.rs` | chat encoder contra goldens | `golden_encoder_ids` (`:14`) |
| `tokenizer/tests/golden_toolcall.rs` | parser de tool calls | `golden_toolcall_parser` (`:78`) |

### Estrutural (sem pack)

| Teste | O que prova | Referência |
|---|---|---|
| `gpu/src/verify.rs` unit tests | fonte MSL do verify sem atomics | `verify_source_compiles_without_atomics` (`:3683`) |
| `gpu/src/lib.rs` unit tests | crate linka com Metal e fontes MSL embutidas | `crate_links_metal` (`:84`), `kernel_sources_are_embedded` (`:96`) |
| `gpu/tests/*` sintéticos (`synthetic_*`, `bad_shapes_*`) | cada kernel contra o oráculo escalar e erros de shape antes do dispatch | p.ex. `gpu/tests/v7_qsa.rs:2800`, `gpu/tests/v6_ple.rs:1077` |

### Gates estruturais e de documentação

| Gate | O que exige | Referência |
|---|---|---|
| G-doc | conteúdo do doc confere com o código, com caminho e linha citados; nenhum arquivo de código alterado | `docs/tasks/_worker_specs/ARQ-COMMON.md:24-26` |
| G-pack | mesmos resultados dos 8 gates de pack após mudança em `gpu` | `docs/tasks/_worker_specs/ARQ-COMMON.md:35-36` |
| Ratchet | `python3 docs/tasks/_runner/ratchet.py check` sem regressão nova; `ratchet.json` intocado | `docs/tasks/_worker_specs/ARQ-COMMON.md:42-44` |
| G-ident | hash de `idxj_verify_identity` igual ao checkpoint + greedy igual em 1K, depth 0 e 2 | `docs/tasks/_worker_specs/ARQ-COMMON.md:31-33` |
