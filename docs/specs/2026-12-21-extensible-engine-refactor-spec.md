---
id: SPEC-EXTENSIBLE-ENGINE-REFACTOR
title: "Refatoração Extensível do Engine — Modularização, OCP Multi-Hardware & Design Patterns"
type: spec
status: completed
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Refatoração Extensível do Engine (`llm-homelab`)

Base: [`docs/ADRs/006-engine-layered-runtime.md`](../ADRs/006-engine-layered-runtime.md), [`docs/reference/architecture-vertical-slices.md`](../reference/architecture-vertical-slices.md), [`engine/ARCHITECTURE.md`](../../engine/ARCHITECTURE.md).

## 1. Objetivo

Preparar o `engine/` para contribuidores externos e **múltiplas arquiteturas de hardware** (Apple **M3 Max**, **M4/M5** com tensor units, **NVIDIA CUDA**, e fallback **CPU**) sem duplicar o runtime nem sacrificar desempenho ou paridade bit-a-bit.

---

## 2. Princípio Aberto-Fechado (OCP) para Multi-Hardware

O engine **hoje** acopla o runtime (`engine/crates/gpu/`) diretamente a `backend::MetalContext` e kernels MSL otimizados para M3 Max (`qmv_wide`, `simdgroup_matrix` 8×8×8, `260 GB/s` memory-bound). Para estender para M4/M5/CUDA sem tocar o coração do sistema:

### Fechado para modificação (núcleo compartilhado)
- **`server/`**: HTTP/SSE, `thinking`, `toolcalls`, `detok`, `response_format`, `PrefixCache`, `BatchScheduler` (conhece apenas `LmEngine` / `SpecLmEngine`).
- **Camada de estratégias**: `spec/policy`, `spec/depth`, `spec/frspec`, `spec/lookup`, contratos de commit/rollback e semântica de `PREFIX_CACHE=exact`.
- **Contratos de paridade**: tiers **T0 / T1 / T2** (`harness.rs`), oráculo CPU `f64` (`model/`), e invariantes de determinismo (sem atomics não-determinísticos; tie-break → menor índice).

### Aberto para extensão (pontos de plugin por hardware)
1. **`DeviceCaps` (`backend/src/caps.rs`)** — detectado **uma vez** na abertura do engine (zero env/branching no hot path):
   - `family`: enum fechado (`AppleM3`, `AppleM4`, `AppleM5`, `Cuda`, `Cpu`) — extensível por Cargo feature (`metal`, `cuda`, `cpu`).
   - `has_tensor_units: bool` (M4/M5 matrix/tensor ops; Tensor Cores CUDA).
   - `page_size_bytes: usize` (16 KiB macOS, 4 KiB Linux).
   - `max_shared_mem_bytes`, `simd_width`, `preferred_kv_dtype`.
2. **Despacho de kernels por família (compilado na abertura do `Plan`):**
   - `DecodePlan` / `VerifyPlan` já compilam os dispatches **uma vez** na abertura (`plan.rs`).
   - Selecionar a variante de kernel (`qmv`, `gemm`, `attention`, `gdn_recurrence`, `topk`) via uma tabela/`KernelRegistry` indexada por `DeviceCaps` — **zero `dyn` no hot path** de decode/verify.
   - Um backend novo (ex.: `metal_m4`, `cuda`) adiciona apenas:
     - implementação de backend em `engine/crates/backend/src/<target>.rs` (atrás de `#[cfg(feature = "...")]`)
     - pasta de kernels própria (`kernels/metal_m3/`, `kernels/metal_m4/`, `kernels/cuda/`)
     - registro no `KernelRegistry` — **sem reescrever `server/`, `spec/`, `PrefixCache` ou `BatchEngine`.**
3. **Fronteira `backend` (`engine/crates/backend/src/lib.rs`):**
   - Hoje exporta diretamente `MetalContext`, `Pipeline`, `Recorder`, `NoCopyRegion`.
   - Evoluir oportunisticamente para aliases/traits de fronteira (`BackendContext`, `CompiledPlan`, `BufferRegion`) conforme o segundo backend real entrar — **sem criar traits especulativos antes de existir um segundo backend** (regra ADR-006 / Google Rust Style Guide).

---

## 3. Posição sobre Vertical Slice Architecture (VSA)

Conforme [`docs/reference/architecture-vertical-slices.md`](../reference/architecture-vertical-slices.md):
- **Dentro de `engine/crates/gpu/`:** manter **arquitetura em camadas** (uma única fonte de verdade por kernel; zero duplicação).
- **Entrega:** sempre **vertical** (uma fatia = mudança mínima + teste/gate de ponta a ponta + 0 warnings).
- **Dentro de `engine/crates/server/`:** módulos por feature/capacidade (`thinking.rs`, `toolcalls.rs`, `detok.rs`, `prefix_cache.rs`, `batch_rt.rs`).
- **Posse por arquivo (~800 linhas alvo):** permite que humanos e agentes trabalhem em paralelo sem conflito.

---

## 4. Design Patterns (ADR-006) — Status & Onde Aplicar

| Padrão | Status | Regra / Próximo uso |
|---|---|---|
| **Strategy** (`TokenPolicy`, `DepthController`) | ✅ Aplicado | Usar `enum` + `match` para conjuntos fechados; trait só em fronteira real |
| **Command / Interpreter** (`Recorder`, `DecodePlan`) | ✅ Aplicado | Manter "montar" e "executar" como tipos distintos |
| **Enum > `bool`** (`CopyLogits`, `KeepSlot0`) | ✅ Aplicado | Proibir novos `bool` posicionais ambíguos em APIs públicas |
| **Builder / Config** (`FusionConfig`) | ✅ Aplicado | Usar para configurações de plano/verify com muitos campos |
| **Typestate** | ⏳ Oportunista | Aplicar em `PendingVerify` (`verify/result.rs:44`) para impedir `commit(0)` em tempo de compilação quando a API for tocada |
| **Newtype** | ⏳ Oportunista | Introduzir `Pos`, `SlotId`, `TokenId`, `Rows` quando a API correspondente for tocada |
| **RAII guard** | ⚠️ Parcial | Manter `Drop` para recursos temporários, buffers e locks |

---

## 5. Roadmap de Refatoração em Fatias

> **Regra de ouro:** fatias estruturais (**R1, R3, R4, R5**) são **movimentos mecânicos**, sem mudança de algoritmo, kernel ou número. Qualquer mudança de comportamento (ex.: reserva de `thinking_budget`) vai em fatia própria.

### `R1` — Modularizar `engine/crates/server/src/engine_thread.rs` (`2.096` linhas) — ✅ `d7fa2a3`
- Extrair `engine/crates/server/src/prefix_cache.rs`:
  - `PrefixCache`, `PrefixCacheSlot`, `PrefixCacheConfig`, `capture_lm_snapshot`, `capture_spec_snapshot`, `align_prefix_checkpoint`, `choose_checkpoint_len`, `prefill_with_cache`, `try_spec_prefix_cache_hit` e os respectivos testes unitários.
- Extrair `engine/crates/server/src/batch_rt.rs`:
  - `MAX_BATCH_SLOTS`, `batch_decode_enabled`, `batch_decode_cap`, `ActiveBatchSlot`, `admit_batch_slot`, `finish_batch_slot`, `run_batch_wave`.
- Limpar referências obsoletas `"até a IDXb"` em `engine_thread.rs` (linhas 21, 107, 562 — a IDXb já existe em `k_index.rs`).
- Adicionar doc de módulo `//!` no topo de `prefix_cache.rs` e `batch_rt.rs` (camada, dependências permitidas, testes).
- **Aceite:** `engine_thread.rs` significativamente menor (~900–1.100 linhas), `cargo check --release --workspace --tests` com **0 warnings / 0 erros**, `cargo test --release -p server --lib -- --skip ignored` **100% PASS**, nenhuma mudança de comportamento ou API pública do crate `server`.

### `R2` — `DeviceCaps` & `KernelRegistry` (base OCP, sem mudar kernel) — ✅ `347ce0f` (`DeviceCaps` + `MetalContext::caps()`), `MetalEngine::caps()` em `4c3290c`
- Adicionar `engine/crates/backend/src/caps.rs` (`DeviceCaps`, `DeviceFamily::AppleM3`, detecção única na abertura).
- Expor `caps(&self) -> &DeviceCaps` no `MetalContext` / `MetalEngine`.
- Nenhuma mudança de comportamento; prepara o terreno para variantes `AppleM4`/`AppleM5`/`Cuda`.

### `R3` — Modularizar `engine/crates/gpu/src/metal_engine.rs` (`3.704` linhas) — ✅ `4c3290c`
- Dividir mecanicamente em `metal_engine/{mod,snapshot,prefill_api,forward}.rs` mantendo a API pública intacta.
- Auditar `legacy_indexer_prefill` e `EncodeMode::LegacySerial` (documentar o que ainda é usado por visão/testes).
- **Gate:** `idxj_verify_identity` bit-exato + A/B 1K/8K.

### `R4` — Modularizar `engine/crates/gpu/src/prefill.rs` (`3.454` linhas) — ✅ `22b661c`
- Dividir em `prefill/{mod,weights,pipeline,vision}.rs`.
- **Gate:** `v11b_fused`, `idxc_plan`, `idxj_verify_identity`.

### `R5` — Modularizar `plan.rs` (`2.785`), `k_attn.rs` (`2.262`), `batch_engine.rs` (`2.093`) — ✅ `plan.rs` (`d8ef575`), `batch_engine.rs` (`eb3caad`), `blk_top.rs:19` typo (`d8ef575`) *(split de `k_attn.rs` opcional)*
- Mesmo critério: ~800 linhas por arquivo, `//!` no topo, bit-identidade garantida.
- Corrigir typo `依赖` → `dependência` em `engine/crates/gpu/src/blk_top.rs:19`.

### `R6` — Lints de arquitetura + Typestate/Newtype oportunistas — ✅ `arq3_arch_layers` **4/4 PASS** (atualizado para `src/plan/` em `d8ef575`; `PendingVerify` typestate e `Newtype`s mantidos oportunistas per ADR-006)
- Teste de arquitetura leve verificando a regra de camadas (ex.: nenhum `k_*.rs` importa `metal_engine`/`blk_*`/`verify`/`prefill`/`spec`/`plan`).
- `PendingVerify` typestate e `Newtype`s onde surgirem novas alterações.

---

## 6. Como Adicionar um Novo Backend (ex.: M4 / M5 / CUDA)

1. Adicionar a variante em `DeviceFamily` (`backend/src/caps.rs`) e Cargo feature correspondente.
2. Implementar o contexto de backend em `backend/src/<target>.rs` (dispatches, memória zero-copy/arena, gravação de comando).
3. Adicionar kernels especializados em `gpu/kernels/<target>/` e registrá-los na seleção do plano por `DeviceCaps`.
4. Provar paridade **T0 / T1 / T2** contra o oráculo CPU `f64` (`model/`).
5. Validar com `scripts/bench_coding_agent.py` (8K/32K mixed) e `scripts/bench_greenfield_suite.py` (5 domínios).
