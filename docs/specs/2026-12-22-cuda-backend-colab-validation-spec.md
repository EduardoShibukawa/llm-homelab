---
id: SPEC-CUDA-BACKEND-COLAB
title: "Backend CUDA do engine e validação na GPU grátis do Google Colab"
type: spec
status: accepted
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-22
---

# Spec — Backend CUDA do engine e validação no Google Colab

Base: [`docs/specs/2026-12-21-extensible-engine-refactor-spec.md`](2026-12-21-extensible-engine-refactor-spec.md) (§6, "Como adicionar um novo backend"), [`docs/ADRs/004-metal-backend.md`](../ADRs/004-metal-backend.md), [`docs/ADRs/006-engine-layered-runtime.md`](../ADRs/006-engine-layered-runtime.md), [`engine/ARCHITECTURE.md`](../../engine/ARCHITECTURE.md).

Commit lido: `0c340c2` (`main`, 2026-12-22). Esta spec é o plano de como e em que ordem o engine ganha um backend CUDA e um fluxo de validação na GPU grátis do Colab. As decisões em aberto foram tomadas em 2026-12-22 (§7), e a implementação começou em #8 (C0) e #10 (C2).

## 1. Objetivo e não-objetivos

**Objetivo.** Permitir que melhorias do engine sejam validadas numa GPU NVIDIA sem depender do Mac:

1. o workspace `engine/` compila e testa a parte de CPU no Linux;
2. existe um backend `cuda` atrás de Cargo feature, com os mesmos gates de paridade T0/T1/T2 contra o oráculo CPU (`model/`);
3. um script dispara a validação no Colab (T4 grátis) e devolve um relatório JSON versionável.

**Não-objetivos.**

- Paridade bit a bit com os hashes de identidade do Metal (`idxk_spec_identity`, `idxj_verify_identity` etc.). Esses hashes são do Metal; o CUDA tem os próprios gates contra o oráculo CPU (§5.4).
- Desempenho comparável ao M3 Max na T4. Na T4 os tempos são só informativos.
- Rodar o Qwen4-35B-A3B inteiro na T4 grátis. Não cabe (§3.2).

> **Superseded for the full model (owner, 2026-12-22):** running the whole Qwen4-35B-A3B on
> the free T4 is now the goal of [LH-I002](../../intents/2026-12-22-qwen4-colab-t4/INTENT.md)
> (low-bit experts, GPU expert cache, offload). This spec still covers the kernel and block
> validation path.
- Trocar o Metal como backend de produção no Mac.

## 2. Pesquisa: Colab grátis, termos e formas de disparar

### 2.1 O que o plano grátis oferece

| Item | O que as fontes dizem |
|---|---|
| GPU | NVIDIA T4 (Turing, `sm_75`), 16 GB anunciados, **~15 GB utilizáveis** (1 GB vai para ECC). A T4 **não tem bf16 nativo** ([McCormick, Colab GPUs](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)). |
| RAM do sistema | ~12 GB no perfil padrão ([pasqualepillitteri.it, 2026-05-18](https://pasqualepillitteri.it/news/2733/google-colab-vs-code-estensione-gpu-gratis), números de fim de 2025). |
| Sessão | No máximo 12 h, conforme disponibilidade e uso; runtime cai se ficar ocioso ([FAQ do Colab](https://research.google.com/colaboratory/faq.html)). O artigo acima cita 90 min de ociosidade. |
| Garantia | Nenhuma. "Colab resources are not guaranteed and not unlimited", limites flutuam e não são publicados; GPU no grátis é "heavily restricted" ([FAQ](https://research.google.com/colaboratory/faq.html)). |

### 2.2 O que os termos dizem sobre execução automatizada

Fontes primárias lidas em 2026-12-22:

- **Termos adicionais do Colab** ([tos_v6, "Last Modified: August 13, 2026"](https://research.google.com/colaboratory/tos_v6.html)): proíbem compartilhar conta, "access Colab other than as authorized by Google" e revender acesso. Não falam de scripts, bots ou CLI. Remetem ao FAQ para atividades restritas e limites.
- **FAQ** ([research.google.com/colaboratory/faq.html](https://research.google.com/colaboratory/faq.html)): em qualquer runtime gerenciado são proibidos, entre outros, servir arquivos ou web services não ligados à computação interativa, proxies remotos, mineração, múltiplas contas para contornar limites e "containerization to circumvent anti-abuse policies". **No grátis sem saldo de compute units** também são proibidos, podendo ser encerrados sem aviso: "remote control such as SSH shells, remote desktops", "bypassing the notebook UI to interact primarily via a web UI" e "running distributed computing workers". O FAQ diz ainda que o Colab "prioritizes users who are actively programming in a notebook".
- **Colab CLI oficial** ([blog do Google, 2026-06-05](https://developers.googleblog.com/en/introducing-the-google-colab-cli/); [repositório](https://github.com/googlecolab/google-colab-cli)): o próprio Google lançou um CLI "designed to support ... headless automation, and AI agent integrations", usável "by Claude Code, Codex, and other agents". Tem `colab run --gpu T4 script.py` (sobe a VM, roda e libera), `colab exec`, `colab upload/download`, `colab stop`. Autentica por OAuth2 ou ADC (`gcloud auth application-default login`). Nem o blog nem o README dizem se a conta grátis recebe GPU pelo CLI.

**Conclusão.**

1. Usar o **CLI oficial do Google** é acesso autorizado pelo Google; não é o caso de "access Colab other than as authorized". É a via mais limpa para disparar por script.
2. **No grátis, não usar `colab ssh`** nem qualquer túnel SSH/ngrok, nem subir servidor (o engine HTTP, UI) dentro do Colab. Isso cai direto nas proibições do FAQ.
3. **Não pôr o Colab grátis num loop de CI** (por exemplo, GitHub Actions disparando a cada push com a credencial Google dele guardada como secret). Os termos não proíbem isso por escrito, mas o FAQ diz que o grátis prioriza uso interativo, e guardar o OAuth da conta pessoal num CI é risco de segurança da conta. Rodar **sob demanda**, uma rodada curta por mudança, com ele presente, é o uso que se encaixa.
4. **Ponto não confirmado:** se a conta grátis consegue T4 pelo CLI. Isso só se confirma com um teste real (`colab run --gpu T4` com um script de `nvidia-smi`). Se falhar, o caminho manual do §6.3 continua válido.

### 2.3 Formas de disparar e coletar resultados

| Via | Como dispara | Como coleta | Avaliação |
|---|---|---|---|
| **A. Notebook aberto do GitHub** | *File → Open notebook → GitHub* abre `scripts/colab/validate_cuda.ipynb`; o notebook (com token dos Secrets do Colab só se o repo for privado) busca o código e roda tudo; ele clica *Run all* | Célula final imprime o resumo; `/content/llmh_report.json` | **Recomendada.** O próprio Colab faz tudo, sem o Mac, e é uso interativo, o que o grátis prioriza. |
| B. CLI oficial a partir do Mac | `scripts/colab/run.sh <ref>` (`colab new/upload/exec/download/stop`) | `~/.cache/llm-homelab/colab-runs/<sha>.json` | Alternativa por linha de comando. Falta confirmar se a conta grátis recebe T4 pelo CLI. |
| C. Extensão do Colab para VS Code | Conecta o editor a um runtime T4 ([extensão oficial, nov/2025](https://pasqualepillitteri.it/news/2733/google-colab-vs-code-estensione-gpu-gratis)) | Interativo | Bom para depurar kernel à mão, não para automação. |
| D. GitHub Actions → Colab | Secret com credencial Google | Artefato do Actions | **Não recomendada** no grátis (§2.2, item 3). |
| E. CLIs de terceiros (`MurphyLo/colab-cli` etc.) | OAuth via navegador | `--json` | Sem vantagem sobre o oficial e sem garantia de estar autorizado. |

## 3. Mapa do que depende de Metal/macOS (commit `0c340c2`)

### 3.1 Por crate

| Crate | Depende de Metal/macOS? | Compila no Linux? |
|---|---|---|
| `loader` | Não | **Sim** (`cargo check` em Linux x86_64, 2026-12-22) |
| `model` (oráculo CPU) | Só `vision.rs`: `cblas_sgemm` do Accelerate atrás de `#[cfg(target_os = "macos")]` | **Sim** |
| `tokenizer` | Não | **Sim** |
| `harness-io` | Não | **Sim** |
| `backend` | Sim: `objc2`, `objc2-metal`, `objc2-foundation` incondicionais; teste `page_size_is_16kib` (Linux usa 4 KiB) | **Não** ("`objc2` only works on Apple platforms") |
| `gpu` | Sim: depende de `backend` e usa `objc2-metal` direto | Não |
| `server` | Sim: `gpu`, mais `mach2::mach_host_self` em `metrics.rs:770` sem `cfg`; QoS de thread já atrás de `cfg` | Não |

O oráculo CPU compilar no Linux é a peça mais útil: os testes de paridade podem gerar a referência **dentro do próprio Colab**, sem dumps do Mac.

### 3.2 Tamanho do acoplamento no `gpu`

- `gpu/src`: ~42,8 mil linhas Rust em 69 arquivos; **37 arquivos** usam tipos `objc2`/`MTL*` diretamente (não só via `backend`). Os mais frequentes: `MTLSize` (107), `MTLBuffer` (48), `MTLResourceOptions` (14), `MTLDevice` (10). Isso inclui todos os `k_*`, todos os `blk_*`, `plan/`, `spec/`, `verify/`, `prefill/`, `metal_engine/` e `batch_engine/`.
- `backend`: ~2 mil linhas (`metal.rs`, `recorder.rs`, `pipeline.rs`, `nocopy.rs`, `caps.rs`). `gpu` usa principalmente `PipelineCache`, `MetalContext`, `recorder::{InFlightCommandBuffer, CapturedDispatch, ResolvedDispatch}`, `SharedEvent`, `DispatchShape`, `BufferHandle`, `DeviceCaps`.
- Kernels: **158 `kernel void`** em 37 arquivos `.metal`, ~14,7 mil linhas em `gpu/kernels` (~18 mil em todos os `.metal`). Os maiores: `k_index` (2.293), `k_attn` (2.093), `k_prefill_attn` (1.872), `k_prefill_idxn` (1.545). Compilados no processo por `newLibraryWithSource` (`backend/src/metal.rs:56`).

### 3.3 Recursos de MSL usados e equivalente CUDA

Contagem por ocorrência em `*.metal` e nas fontes embutidas em `gpu/src`:

| MSL | Ocorrências | CUDA | Risco de paridade |
|---|---|---|---|
| `bfloat` | 469 | `uint16_t` de armazenamento + conversão manual f32↔bf16 RNE (igual ao `Bf16Emu`). Na T4 (`sm_75`) não há aritmética bf16 nativa; mesmo em `sm_80+` a conta deve ser em f32 para seguir o oráculo. | Baixo se a conversão for a mesma do oráculo |
| `fma(` explícito | 242 | `fmaf` | Nenhum |
| `#pragma METAL fp contract(off)` | — | NVRTC/nvcc com `--fmad=false` | Alto se esquecer: o compilador funde mul+add e quebra T0 |
| `simd_sum`, `simd_max`, `simd_shuffle_xor/down` | 205 / 29 / 29 / 24 | redução com `__shfl_xor_sync` / `__shfl_down_sync` | Simdgroup do Apple e warp da NVIDIA têm 32 lanes: dá para reproduzir a mesma árvore de redução |
| `simd_prefix_exclusive_sum` | 4 | scan de warp com shuffles | Baixo |
| `threadgroup` / `threadgroup_barrier` | 189 | `__shared__` / `__syncthreads()` | Nenhum |
| `simdgroup_matrix` / `simdgroup_multiply_accumulate` (8×8) | 106 / 30 | 1ª versão: laço escalar com a mesma ordem de soma; depois `mma.sync` fp16 (Tensor Cores da T4 não fazem bf16) | **Alto**: Tensor Cores mudam a ordem de soma; usar só onde o tier permitir T1 |
| `metal::precise::exp/…` | 73 | `expf`, `logf` etc. sem `--use_fast_math` | Médio: as funções da libdevice têm erro de até ~2 ULP f32; esses kernels ficam no tier T1 Transcendental (`harness.rs`, limite 2e-2) |
| `half` | 153 | `__half` | Baixo |
| `function_constant` | 1 | constante de compilação NVRTC (`-D`) | Nenhum |
| atomics | 6 | `atomicAdd` etc. | O ADR 004 diz que reduções não usam atomics; manter |

### 3.4 Memória: o ponto que muda o desenho

O Metal usa memória unificada: o pack `safetensors` é mapeado com `mmap` e vira `MTLBuffer` sem cópia (ADR 004 §2, `gpu/src/pack.rs`, `backend/src/nocopy.rs`). Numa GPU NVIDIA discreta isso não existe:

- os pesos precisam ser **copiados para a VRAM** (do `mmap` via staging pinado) ou acessados por PCIe com memória mapeada, o que é lento demais para decode;
- o Qwen4-35B-A3B em q4/g64 com partes q8 ocupa por volta de 20 GB. **Não cabe nos ~15 GB da T4**, e a RAM de ~12 GB do Colab grátis também não segura offload de experts;
- consequência: na T4 grátis valida-se **kernel e bloco**, não o modelo inteiro. E2E em CUDA pede GPU de 24 GB ou mais (L4 ou A100, só com compute units pagos) ou offload de experts, que fica fora desta spec.

### 3.5 Outras dependências de macOS fora do caminho da GPU

| Onde | O que é | Tratamento proposto |
|---|---|---|
| `server/src/metrics.rs:770` | `mach2::mach_host_self` para métricas do host | `cfg(target_os = "macos")`; no Linux ler `/proc/meminfo` e `/proc/stat` |
| `server/Cargo.toml` | `mach2` incondicional | mover para `[target.'cfg(target_os = "macos")'.dependencies]` |
| `gpu/src/harness.rs` `BenchGuard` | lê `pmset -g batt` | no Linux, `power = "n/a"`, `valid = true` para correção e `valid = false` para benchmark admissível |
| `backend/src/nocopy.rs` | `MACOS_PAGE_SIZE` e teste que exige 16 KiB | teste atrás de `cfg(target_os = "macos")` |
| `model/src/vision.rs` | Accelerate `cblas_sgemm` | já tem `cfg`; conferir que o caminho não-macOS existe e é testado |
| testes de identidade com hash | hashes produzidos pelo Metal | rodam só com `feature = "metal"` |
| scripts de bench (`gpufreq.py`, `lockf`) | ferramentas do macOS | fora do fluxo Colab |

## 4. Desenho do backend CUDA

Segue o §6 da spec de refatoração extensível (variante em `DeviceFamily`, Cargo feature, `backend/src/<target>.rs`, kernels em pasta própria, paridade contra o oráculo). Esta seção detalha o que falta decidir.

### 4.1 Features e dependências

```toml
# engine/crates/backend/Cargo.toml (proposta)
[features]
default = ["metal"]
metal = ["dep:objc2", "dep:objc2-foundation", "dep:objc2-metal"]
cuda  = ["dep:cudarc"]

[target.'cfg(target_os = "macos")'.dependencies]
objc2 = { version = "0.6", features = ["alloc"], optional = true }
# objc2-foundation, objc2-metal idem

[dependencies]
cudarc = { version = "0.19", optional = true, features = ["driver", "nvrtc"] }
```

- No Linux, `cargo test -p gpu --no-default-features --features cuda`.
- `cudarc` ([docs.rs, 0.19.x](https://docs.rs/crate/cudarc/latest)) dá a driver API e o NVRTC em Rust. **Recomendação: NVRTC em tempo de execução**, porque espelha o desenho atual (fonte MSL compilada no processo por `newLibraryWithSource`) e não exige `nvcc` no `build.rs`. Alternativa: `nvcc` → PTX no `build.rs` (decisão em §7).

### 4.2 Fronteira do `backend`

A regra do ADR 006 é não criar trait especulativo antes de existir o segundo backend. Com o CUDA, o segundo backend passa a existir, e a fronteira vira real:

| Hoje (Metal) | Fronteira proposta | CUDA |
|---|---|---|
| `MetalContext` | `BackendContext` | `CudaContext` (device, stream padrão, módulo NVRTC) |
| `ProtocolObject<dyn MTLBuffer>` espalhado no `gpu` | `BufferRegion` opaco (ptr de device + offset + len) | `CudaSlice<u8>` / ponteiro de device |
| `MTLSize`, `DispatchShape` | `DispatchShape` neutro (grid, block) | `LaunchConfig` |
| `PipelineCache`/`PipelineKey` | igual, chave neutra | cache de `CudaFunction` por (fonte, constantes) |
| `Recorder` + `DecodePlan` (captura ~2.052 dispatches e replay por ondas) | `CompiledPlan` | **CUDA Graphs**: capturar uma vez, `cudaGraphLaunch` por passo; as ondas por hazard viram dependências de nós |
| `SharedEvent` | `BackendEvent` | `cudaEvent_t` |
| `NoCopyRegion` (mmap = buffer) | `WeightStore` | upload único para a VRAM a partir do `mmap` |

O trabalho mais pesado não é o `backend`: são os 37 arquivos do `gpu` que tocam `objc2` direto. A ordem sugerida é primeiro tirar `objc2` do `gpu` mantendo só Metal (refatoração bit-idêntica, validada no Mac pelos gates atuais), e só depois plugar o CUDA.

### 4.3 Kernels

- Pasta `engine/crates/gpu/kernels/cuda/`, um `.cu` por `.metal`, mesmo nome e mesma assinatura lógica.
- Primeira versão de cada kernel: **tradução fiel da ordem de operações**, sem Tensor Cores, com `--fmad=false`, sem `--use_fast_math`. Meta T0 onde o kernel Metal é T0, T1 onde há transcendentais.
- Otimização (Tensor Cores, `cp.async`, layout próprio) só depois, em kernel separado, com o tier declarado.
- Ordem de porte segue a ordem dos gates que já existem: `v0_infra` → `v1_qmv` → `v2a_router_gather` → `v3_elem` → `v4a_dense` → `v4b_hc_top` → `v5a_gdn_pre`/`v5b_gdn_block` → `v6_ple` → `v7_qsa` → `v8a_qmv_wide`/`v8b_qmm` → `v2b_moe_block` → MTP/verify/spec.

### 4.4 Gates de paridade no CUDA

- Mesmos tiers do `harness.rs`: T0 (bits BF16), T1 Linear (`mismatch_frac ≤ 1e-3`), T1 Transcendental (`≤ 2e-2`), T2 (estado f32).
- Referência sempre o oráculo CPU, rodando no mesmo processo (compila no Linux, §3.1).
- Dois níveis de dados:
  1. **sintéticos** (já existem testes não-ignorados assim, como `synthetic_qmv_matches_the_cpu_oracle_in_both_paths` em `v1_qmv.rs`): cabem em qualquer GPU e não precisam do pack;
  2. **tensores reais de 1–2 camadas**: um subconjunto do pack (centenas de MB), não o modelo inteiro.
- Determinismo: duas execuções bit-idênticas, como no Metal.
- Invariância ao batch: quando um kernel aceita M > 1, o mesmo vetor dá o mesmo resultado com M = 1 e com M = N, ou a diferença fica medida e declarada no tier ([Thinking Machines, 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)).

## 5. Script de validação no Colab

### 5.1 Arquivos (em #10)

```text
scripts/colab/validate_cuda.ipynb  # caminho principal: abre do GitHub no Colab, roda tudo
scripts/colab/validate_cuda.py     # roda DENTRO do runtime (chamado pelo notebook ou pelo run.sh)
scripts/colab/run.sh               # alternativa: dispara pelo Colab CLI a partir do Mac
scripts/colab/README.md            # uso e regras do Colab grátis
```

O relatório **não** entra no git (`CONTRIBUTING.md` §2.6): fica em
`/content/llmh_report.json` no runtime, ou em `~/.cache/llm-homelab/colab-runs/<sha>.json`
quando vem pelo `run.sh`. No PR vai só o resumo impresso.

### 5.2 `validate_cuda.py` (dentro do runtime)

1. `nvidia-smi` (nome, memória, driver, compute capability); falha cedo sem GPU.
2. Procura a `libnvrtc` e o `nvcc` (o cudarc usa o `nvcc` para escolher os bindings da versão instalada).
3. Pega o código: desempacota `/content/llmh_src.tgz` se existir (via `run.sh`), senão faz `git fetch --depth 1` do `ref` pedido. Com o repo público não precisa de token; se ele for privado, o token de leitura (`LLMH_GH_TOKEN`) vai por `http.extraheader` em variável de ambiente: não aparece no log nem fica no `.git/config`.
4. Instala o Rust do `engine/rust-toolchain.toml` com `rustup`.
5. `cargo test --release -p cuda --features cuda --lib`, depois cada teste pedido (padrão `nvrtc_compile` e `v0_infra`); com `cpu: true` também os testes de CPU do workspace.
6. Recolhe as linhas `DEVICE {...}` e `PARITY {...}` que os testes imprimem e grava o relatório, também impresso como `LLMH_REPORT {json}`.

### 5.3 Fluxo

```text
mudança em kernel Metal   → valida no Mac (gates atuais)
mudança em kernel CUDA    → notebook no Colab (T4) com REF = branch do PR
mudança compartilhada     → os dois; o resumo do Colab vai no PR
sempre                    → CI engine-linux: check, testes de CPU, código Metal com
                            --target aarch64-apple-darwin, kernels .cu no NVRTC
```

Não há servidor, túnel ou SSH no Colab, e o Colab grátis não agenda execuções
sozinho (agendamento é do Colab Enterprise, pago).

## 6. Fases

Cada fase fecha com gate verificável. Tamanho medido em arquivos, não em tempo.
A C1 vem só depois de o CUDA ter kernels provados, para não criar uma fronteira
neutra com um backend só.

| Fase | Entrega | Gate | Onde valida | Estado |
|---|---|---|---|---|
| **C0** | Workspace compila no Linux: deps `objc2`/`mach2` por alvo, crates Metal vazios fora do macOS, `serve` com stub, CI `engine-linux` | `cargo check --release --workspace --tests` e `cargo test --release --workspace` no Linux; `cargo check --target aarch64-apple-darwin -p backend -p gpu --tests` | CI Linux | #8 |
| **C2** | Crate `cuda` (feature `cuda`): contexto cudarc + NVRTC, porta da V0b, tiers, scripts do Colab | `nvrtc_compile` no CI; `v0_infra` (scale T0, GEMVs T1, determinismo) na GPU | CI + Colab T4 | #10: passou na T4 em 2026-12-22 (Tesla T4, cc 7.5): scale T0, GEMVs com 0 ULP BF16 contra o oráculo, determinismo ok |
| **C3** | Kernels por ordem do §4.3, só sintéticos, no crate `cuda` | Cada `v*` sintético no seu tier | Colab T4 | — |
| **C4** | Blocos com tensores reais de 1–2 camadas | P1/P2 por camada contra o oráculo | Colab T4 | — |
| **C1** | Fronteira comum (`BackendContext`, `BufferRegion`, `CompiledPlan`) e `gpu` sem `objc2` direto; `parity` sobe para `harness-io` | Gates Metal bit-idênticos (hashes de identidade iguais) | Mac | depois de C3 |
| **C5** | Plano/replay com CUDA Graphs e decode E2E | E1, greedy, duas execuções bit-idênticas | GPU ≥ 24 GB | depende de gasto (§7) |
| **C6** | `server` no Linux (`LLMH_BACKEND=cuda`) | `qwen4_text_smoke` | GPU ≥ 24 GB | depende de gasto (§7) |

> **Superseded for C5/C6 (owner, 2026-12-22):** the "GPU ≥ 24 GB" plan for C5 and C6 is
> replaced by [LH-I002](../../intents/2026-12-22-qwen4-colab-t4/INTENT.md), which brings the
> full model and the decode E2E to the free T4; its SPECs own those steps.

## 7. Decisões (2026-12-22)

O Shibuka pediu que as escolhas técnicas abertas fossem decididas aqui, com o
motivo registrado, e que ele ajusta o rumo pelo `docs/INTENT.md` (ainda em
proposta no #6). Gastar dinheiro continua sendo decisão dele.

1. **Prioridade: C0 e C2 agora; C1 depois de C3.** C0 é pequena, não muda nada
   no macOS e já dá CI no Linux. C2 vive num crate novo (`engine/crates/cuda`)
   e não toca em `backend` nem `gpu`, então não conflita com as fatias Metal
   abertas (#3, #5, #7). C1 mexe nos 37 arquivos do `gpu` e só se valida no Mac,
   e a revisão do #4 apontou que fazê-la antes criaria abstração para um backend
   só (ADR 006).
2. **Disparo: workflow `cuda (Colab T4)` no runner do Mac (atualizado em
   2026-12-22).** O owner escolheu o Colab CLI no runner self-hosted, disparado
   pelo label `cuda-colab` ou por *Run workflow*, nunca a cada push. O login é
   por ADC do gcloud, porque o serviço do runner não lê o chaveiro do macOS. A
   conta grátis recebeu a T4 pelo CLI. O notebook aberto do GitHub continua
   como caminho manual.
3. **GPU: só a T4 grátis.** C5 e C6 (modelo inteiro) precisam de GPU com 24 GB
   ou mais, o que custa compute units. Isso fica parado até ele decidir gastar.
4. **NVRTC via `cudarc` 0.19**, com `dynamic-loading`. Espelha o Metal
   (compilação no processo), compila sem toolkit instalado e deixa o CI checar
   os kernels com a `libnvrtc` do pip, sem GPU. A versão dos bindings vem do
   `nvcc` do runtime (`cuda-version-from-build-system`, com `fallback-latest`
   onde não há `nvcc`).
5. **Tensores reais (C4): adiado.** C3 usa só dados sintéticos. Na C4, a opção
   preferida é recortar 1–2 camadas do pack no Mac e guardar no Drive dele; vai
   precisar dele para enviar, porque o pack não está num lugar público.
6. **Código no Colab:** o repositório é público no GitHub (conferido em 2026-12-22),
   então o notebook busca o código com `git fetch` sem credencial. Só se o repo
   voltar a ser privado entra um *fine-grained token* só de leitura, de um
   repositório, com expiração, guardado nos Secrets do Colab, criado por ele. No
   `run.sh`, por `git archive`, sem token.
7. **Tier do CUDA:** julgado só contra o oráculo CPU (T0/T1/T2). Os hashes de
   identidade do Metal não se aplicam ao CUDA.
8. **Onde fica o código:** crate próprio `engine/crates/cuda`, em vez de
   `backend/src/cuda.rs` como o §4.1 propunha, pelo motivo do item 1. Os tiers
   ficam copiados em `cuda::parity` até a C1 levá-los para `harness-io`.

## 8. Fontes

- [Colab FAQ](https://research.google.com/colaboratory/faq.html) — limites, atividades proibidas, regras do grátis.
- [Colab Additional Terms of Service, tos_v6 (2026-08-13)](https://research.google.com/colaboratory/tos_v6.html).
- [Introducing the Google Colab CLI (2026-06-05)](https://developers.googleblog.com/en/introducing-the-google-colab-cli/) e [googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli).
- [Colab GPUs Features & Pricing (McCormick)](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/) — T4 com 15 GB utilizáveis, sem bf16.
- [Colab na extensão do VS Code (2026-05-18)](https://pasqualepillitteri.it/news/2733/google-colab-vs-code-estensione-gpu-gratis) — RAM, ociosidade, sessão.
- [cudarc no docs.rs](https://docs.rs/crate/cudarc/latest).
- [Colab Enterprise: agendar execução de notebook](https://docs.cloud.google.com/colab/docs/schedule-notebook-run) — agendamento é recurso pago do Google Cloud.
- [Tokens fine-grained do GitHub](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).
