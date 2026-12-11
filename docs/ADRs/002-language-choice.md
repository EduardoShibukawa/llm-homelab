---
id: ADR-002
title: "ADR 002: Escolha de Linguagem"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-10
---

# ADR 002: Escolha de Linguagem

## Status
Aceito após Fase -1 (Spike de decisão com medições reais)

## Contexto
Precisamos escolher a linguagem para o inference engine. Analisamos:
- Zig (zero hidden allocations, mas async/await removido, std instável, IA gera com dificuldade)
- Rust (safety, ecossistema ML, async maduro, IA gera bem)
- Python (ecossistema rico, mas GC/overhead)
- C++ (máxima performance, build complexo)
- Clojure/Elixir/Haskell (funcionais, GC pauses/JVM overhead)

## Fatos corrigidos (validação Opus 5.5)

1. **Zig não compila para Metal**: Zig não gera MSL nem AIR. Os shaders são MSL compilados com `xcrun metal` ou em runtime. A API do Metal é Objective-C: em Zig você chama via `objc_msgSend` (zig-objc) ou por shim C/ObjC. **Rust e Zig estão empatados neste ponto** (Rust usa objc2-metal).
2. **async/await removido no Zig 0.11**: Não existe em 0.13/0.14/0.15. A nova interface `std.Io` está chegando e ainda é instável. A camada de servidor/scheduler precisa de threads + kqueue/libxev, ou linguagem com async maduro.
3. **Zig 0.13 desatualizado**: Cada versão menor quebra a std (ArrayList, std.Io, build API). Precisa fixar versão exata e política de upgrade.
4. **"Zero hidden allocations via comptime"**: Não tem relação com comptime. Alocações são explícitas (alocadores). Para o hot path de inferência, importa pouco: decode é limitado por banda de memória na GPU.
5. **IA gera Zig com dificuldade**: Pouco Zig nos dados de treino, std muda a cada versão. O modelo mistura APIs de 0.11 a 0.15.
6. **MTPLX é Apache 2.0**: Não proprietário. Portar código é permitido (manter aviso e NOTICE).

## Decisão
- **Linguagem principal: Rust**
- **Kernels**: Metal (MSL shaders) + Rust (via objc2-metal)
- **API**: OpenAI-compatible (Rust + Axum/tokio)
- **Concorrência**: tokio (async server) + dedicated Metal worker thread
- **Sem Python no engine**: Python apenas para ferramentas externas

## Justificativa para Rust
1. **IA gera Rust melhor**: mais treino, ecossistema maduro
2. **Async maduro**: tokio para servidor/scheduler
3. **Ecossistema ML**: candle, mistral.rs, tiktoken-rs, tokenizers, minijinja
4. **Safety**: borrow checker previne bugs de memória
5. **Metal via objc2-metal**: mesmo custo de FFI que Zig

## Consequências
- **Rust**: ecossistema rico, async maduro, IA gera bem, build mais complexo (Cargo)
- **Zig**: não selecionado — std instável, async removido, IA gera código pouco confiável

## Alternativas consideradas
- **Python + MLX (oMLX)**: rápido, 98 tok/s, mas dependência de Python e MLX
- **mlx-c (rota híbrida)**: engine próprio sobre mlx-c, MVP em semanas — **hipótese padrão, a validar no início da Fase 0**
- **llama.cpp (GGUF)**: máximo suporte, mas não MLX-native
- **Clojure/Elixir/Haskell**: GC pauses/JVM overhead, sem Metal nativo

## Fase -1: Spike de decisão (1-1.5 semanas)

Medir GEMV 4-bit + dispatch Metal em Zig, Rust e mlx-c contra MLX:
1. Kernel de GEMV quantizado 4-bit em Zig (via zig-objc)
2. Kernel de GEMV quantizado 4-bit em Rust (via objc2-metal)
3. Braço mlx-c: mesmo GEMV via mlx_quantized_matmul chamado de Rust e Zig
4. Medir GB/s efetivos no M3 Max
5. Medir overhead de dispatch (tokens/s de decode sintético com N kernels por camada)
6. Decidir linguagem (Zig ou Rust): se a diferença de GB/s efetivos entre os braços for ≤ 10%, decide pela produtividade (Rust)
7. Conferir no header da API C do mlx-c a presença de `mlx_fast_metal_kernel` e `gather_qmm`
8. Decidir rota (do zero vs mlx-c): mlx-c como padrão; do zero só se mlx-c inviável (falta `metal_kernel`/`gather_qmm` na API C, ou overhead de dispatch do braço mlx-c > 2× o do braço Metal direto)
9. Registrar resultado no ADR-002

## Resultados da Fase -1 (2026-12-10) — Validação Final

### Configuração do Spike (comum a todos os braços)
- **Hardware**: MacBook Pro M3 Max (48 GB unificado)
- **Kernel fonte único**: `spike/phase_minus_1/shared/gemv_4bit.metal`
- **Kernel SHA256**: `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` (todos os braços Metal direto)
- **Kernel function**: `gemv_4bit_opt` (otimizado: 512 threadgroups × 64 threads, 2 simdgroups/TG, 4 linhas/simdgroup, uint2 loads, bias factoring, simd_sum)
- **Configuração GEMV**: K=4096, N=4096, group_size=64, bits=4 (afim, formato MLX: w uint32 [N,K/8], scales/biases half [N,K/gs])
- **Protocolo de dados**: documentado em `shared/README.md`. (Nota: os braços não usam todos o mesmo gerador de dados — Zig/Obj-C usam splitmix64; Rust chained_v2 usa ChaCha8 com distribuição diferente; por isso `max_abs_err` não é comparável entre Rust e Zig/Obj-C, apenas `max_rel_err`/corretude.)
- **Iterações**: 10 warmup (cadeia completa) + 50 medições (Rust/Obj-C) / 100 medições (Zig)
- **Kernels por eval**: 80 (simula ~40 layers × 2 GEMV/layer)
- **Matrizes distintas**: 80 (~756 MB total, > SLC)
- **Encadeamento real**: output do kernel i alimenta input do kernel i+1
- **Tempo de GPU**: medido via GPUStartTime/GPUEndTime do command buffer
- **Roofline medido**: 354.24 GB/s (3 streams: 1 read + 2 writes, `spike/phase_minus_1/results/roofline.json`)

### Tabela Unificada de Resultados (Metal Direto)

| Métrica | Zig + Metal | Rust + Metal | Obj-C + Metal |
|---|---|---|---|
| **Arquivo de resultado** | `zig_metal_opt.json` | `rust_metal_chained_v2.json` (válido; `rust_metal_gemv_opt.json` marcado `invalid=true`) | `objc_metal_gemv_opt.json` |
| **kernel_sha256** | `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` | `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` | `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767` |
| **correctness_passed** | true | true | true |
| **max_abs_err** | 6.73e-04 | 2.50e-01 | 6.01e-04 |
| **max_rel_err** | 2.93e-04 | 3.20e-04 | 2.63e-04 |
| **Chained (80 kernels) GPU p50** | 2364.9 µs | 2404.8 µs | 2365.3 µs |
| **Chained (80 kernels) GB/s (GPU p50)** | **319.8 GB/s** | **314.5 GB/s** | **319.7 GB/s** |
| **Chained (80 kernels) wall p50** | 2708.0 µs | 4792.2 µs | 2634.7 µs |
| **% Roofline (GPU p50)** | **90.3%** | **88.8%** | **90.3%** |
| **Single kernel GPU p50** | 17.8 µs | 17.6 µs | 17.2 µs |
| **Single kernel GB/s (GPU p50)** | 531 GB/s* | 536 GB/s* | 549 GB/s* |
| **Encode/host CPU p50 (80 dispatches)** | 49.1 µs | 1718 µs | N/A** |
| **Iterações** | 100 | 50 | 50 |

*Single-kernel reusa a mesma matriz (9,45 MB) e provavelmente fica no SLC; não usar como banda DRAM.
**Obj-C não mede encode/commit separadamente.
Nota: `rust_metal_gemv_opt.json` (574 GB/s, 162% roofline) está marcado `invalid=true` no disco (dispatch errado 512/4096 rows, corretude inserida à mão). O resultado Rust válido é `rust_metal_chained_v2.json`.

### Braço MLX Python (referência, não é mlx-c)
- **Chained (80 kernels, 80 matrizes distintas, ~756 MB)**: 278 GB/s (78.5% roofline), `mlx_c_proper_v2.json` (script Python usando `mlx.core`, não a API C do mlx-c).
- **Single kernel**: 44.6 GB/s
- Nota: O nome do arquivo é histórico/enganoso; o script usa Python `mlx.core`.

### Braço Rust + mlx-c
- **Status**: Binário linka e compila, mas falha em runtime com **SIGSEGV** ao chamar `mlx_matmul`/`mlx_quantized_matmul` (exit 139). Nenhum benchmark válido foi produzido. Ver `spike/phase_minus_1/results/rust_mlx_c_gemv_4bit.json` (erro registrado) e `spike/phase_minus_1/mlx_c/BUILD.md`.
- **Próximo**: Isolar causa com exemplo C mínimo do mlx-c (`mlx_array_new()` como saída, shapes/dtypes válidos, `mlx.metallib` no path) antes de atribuir a bug do MLX.

### Verificação da API C do mlx-c (headers em `third_party/mlx-c/mlx/c/`)
- ✅ `mlx_fast_metal_kernel_new` em `fast.h:161` — kernels Metal customizados
- ✅ `mlx_gather_qmm` em `ops.h:539` — MoE com gather
- ✅ `mlx_quantized_matmul` em `ops.h:925` — GEMV/GEMM quantizado 4-bit
- ✅ API é **C puro** (extern "C") — usável via FFI de Rust/Zig

### Decisões

**Linguagem: Rust** (aceito)
- Razão de performance: Zig e Obj-C atingem ~90% do roofline (320 GB/s) e Rust chained_v2 atinge 88,8% (314,5 GB/s) com o **mesmo kernel otimizado**. A diferença entre braços Metal direto é < 10% quando o kernel é idêntico.
- Razão de produtividade: async/await maduro (tokio), ecossistema ML rico (candle, tokenizers, tiktoken-rs), IA gera código Rust com alta confiabilidade.
- Zig 0.17.1 resolveu incompatibilidade com macOS 27 (símbolos libSystem), mas não foi selecionado por: async/await removido, ecossistema ML menor, IA gera código menos confiável.

**Rota: mlx-c (híbrida) — hipótese padrão, a validar no início da Fase 0**
- MLX C API expõe todos os primitivos necessários em C puro.
- Próximo passo obrigatório: resolver SIGSEGV do mlx-c (binário compila mas falha em runtime ao chamar `mlx_matmul`/`mlx_quantized_matmul`, exit 139), depois compilar mlx-c, gerar bindings Rust via `bindgen`, medir overhead de FFI vs MLX Python direto.
- Se FFI overhead < 10%, confirmar mlx-c + Rust como padrão; caso contrário, reavaliar rota "do zero" (Metal direto com kernels otimizados).

**Próximos passos (início da Fase 0)**
1. Resolver SIGSEGV do mlx-c (exemplo C mínimo com `mlx_array_new()`, shapes/dtypes válidos, `mlx.metallib` no path); compilar mlx-c fixado no commit `3a68346`.
2. Gerar bindings Rust (`mlx-sys`) via `bindgen` sobre headers `mlx/c/*.h`.
3. Medir overhead de FFI do mlx-c vs MLX Python direto com GEMV 4-bit encadeado (80 kernels).
4. Se FFI overhead < 10%, confirmar rota mlx-c + Rust como padrão.
5. Iniciar Fase 0 (forward pass + paridade + tokenizer/encoder + API OpenAI-compatible).

### Experimentos (paralelo, não bloqueiam a Fase 0)
10. Testar no MTPLX: top-k 8 vs 16 em matemática (N ≥ 3 seeds)
11. Testar no MTPLX: indexer_budget padrão vs 4× vs denso (N ≥ 3 seeds)