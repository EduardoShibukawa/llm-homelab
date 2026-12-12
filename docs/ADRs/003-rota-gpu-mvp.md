---
id: ADR-003
title: "ADR 003: Modo CPU de produção e rota GPU para o MVP"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-12
---

# ADR 003: Modo CPU de produção e rota GPU para o MVP

## Status

Aceito para o MVP-α CPU e como direção da Fase 4. Nenhum kernel Metal foi implementado na S8.

## Contexto

A S8 mediu o engine completo em Rust release, no pack real e sob lock exclusivo. O protocolo usou N=3 processos novos por modo, P3 com 156 tokens, um decode de aquecimento e 64 decodes cronometrados; todos os números abaixo são medianas. O detalhamento e os dados brutos estão em:

- `docs/benchmarks/2026-12-1x-engine-cpu-baseline.md`
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S8.json`

| Medida | Bf16Emu | F32 |
|---|---:|---:|
| Decode, tok/s | 1,578166 | **2,055977** |
| Prefill P3, tok/s | **4,080347** | 2,276620 |
| Startup (open/mmap), s | **0,006049** | 0,006617 |
| Startup+prefill+primeiro decode, s | **38,857388** | 69,004030 |
| Pico RSS, GB decimal | **13,724369** | 13,812498 |

A meta informativa de 3 tok/s CPU não foi alcançada. A referência MTPLX já mediu 101,1 tok/s com thinking off (`docs/benchmarks/2026-12-10-decode-referencia.md`), enquanto a meta de ≥40 tok/s pertence ao MVP-β/rota GPU, não ao MVP-α.

A Emenda E1 §4 permite escolher F32 quando ele for mais preciso **e não houver custo relevante de desempenho**. Após a otimização, F32 é 30,28% mais rápido no decode, mas 44,21% mais lento no prefill P3 e leva 77,58% mais tempo até o primeiro token. Esse custo é relevante para uso interativo. Além disso, a comparação contra um oráculo f64 é S9, ainda deferida: F32 não deve ser apresentado como vencedor de precisão somente pelo nome do modo.

## Decisão

### 1. Modo CPU padrão de produção: Bf16Emu

Manter `Precision::Bf16Emu` como padrão de produção do MVP-α.

Razões:

1. prefill 4,080 versus 2,277 tok/s e tempo até o primeiro token de 38,857 versus 69,004 s;
2. RSS ligeiramente menor e startup equivalente na prática;
3. paridade oficial S5a inalterada e greedy S5b de 32/32 tokens sem divergência;
4. a condição “sem custo relevante” para trocar o padrão por F32 não é satisfeita.

F32 permanece disponível como modo explícito para experimentos e cargas dominadas por decode, nas quais mediu 2,056 versus 1,578 tok/s. A invariância lote-versus-incremental de Bf16Emu continua coberta empiricamente pelo greedy S5b; a invariância estrutural F32 do cache é bit-exata. Os diagnósticos F32 informacionais da S5a mudaram com a redução em quatro acumuladores e não são promovidos a gate.

### 2. Rota recomendada para GPU: Metal direto em Rust

Para a Fase 4, recomendar **Metal direto em Rust (MSL via objc2-metal)** como rota principal, mantendo mlx-c como alternativa condicionada a uma nova medição válida.

| Evidência | Metal direto em Rust | mlx-c |
|---|---|---|
| Situação | Benchmark válido | Binário compila/linka, mas termina em SIGSEGV (exit 139) |
| Chained GEMV, 80 kernels | **314,5 GB/s** | Não medido |
| Roofline medido no spike | **88,8% de 354,24 GB/s** | Não medido |
| Kernel/corretude | MSL compartilhado, SHA e corretude registrados | Sem benchmark válido |
| Primitivos C necessários | Não se aplica | `mlx_fast_metal_kernel_new`, `mlx_gather_qmm`, `mlx_quantized_matmul` presentes nos headers |

Fontes: ADR-002 e `spike/phase_minus_1/results/{rust_metal_chained_v2.json,rust_mlx_c_gemv_4bit.json}`. O resultado de 278 GB/s obtido via MLX Python é referência útil, mas **não é benchmark do mlx-c**.

O spike mostra que Rust não impede atingir banda alta quando o MSL é adequado. Com mlx-c ainda sem execução válida, não há evidência para pagar o custo de integração nem para aplicar a regra de overhead >2×. Metal direto também evita tornar o SIGSEGV um bloqueador da rota GPU.

### 3. Condições para reabrir a escolha

Reavaliar mlx-c somente depois de:

1. isolar o SIGSEGV com um exemplo C mínimo, fixando o commit `3a68346` ou outro explicitamente registrado;
2. chamar `mlx_quantized_matmul` de Rust com shapes/dtypes válidos e `mlx.metallib` localizável;
3. medir 80 kernels encadeados, matrizes distintas, mesma geometria e mesmo protocolo do spike;
4. registrar GB/s GPU e wall, overhead de FFI/dispatch e corretude;
5. demonstrar paridade por bloco antes de substituir o backend CPU validado.

Se mlx-c produzir benchmark válido e sua integração reduzir substancialmente o prazo sem perda relevante de desempenho/paridade, esta decisão pode ser revista.

## Consequências

- O MVP-α conserva o backend CPU e Bf16Emu como default; nenhum servidor ou arquivo de outra fatia precisa mudar.
- O gargalo seguinte é compute, não startup: o mmap abre em milissegundos, mas o primeiro token paga o forward completo. Métricas de saúde devem distinguir bind/`health` de tempo até o primeiro token.
- O resultado de 314,5 GB/s não é promessa de tok/s end-to-end. Kernels GDN/QSA/PLE/HC/MoE, dispatch, caches e sincronização ainda precisam ser implementados e medidos.
- O trabalho de GPU fica para a Fase 4/S11. Não começar kernels Metal dentro da S8.
- Metas de ≥40 tok/s e paridade com o desempenho MTPLX continuam no MVP-β; a S8 fornece a linha de base e o ratchet, não fecha essas metas.
