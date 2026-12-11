---
id: REV-2026-12-10-FASE-1-R2
title: "Revalidação da Fase −1 (ADR-002), rodada 2 — 2026-12-10"
type: review
status: approved-with-reservations
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Revalidação da Fase −1 (ADR-002), rodada 2

Revisor: Claude Opus 5.5 (validador independente). A entrega auditada é a do worker `pi` (`ctx_7c7d94f697c8`), conferida contra `2026-12-10-validacao-fase-menos-1.md` (F1–F7, R1). Estado dos arquivos (`mtime`): `mlx_c_proper.json` 12:40, `rust_metal_chained.json` 12:44, `ADR-002` 12:45, `PLANO_ENGINE.md` 12:49 e `HANDOFF.md` 12:50. Só este arquivo foi escrito. Rodei `cargo build --release --examples`, que compila (6 warnings).

## Veredito: COM RESSALVAS (bloqueantes)

Houve progresso real: o Rust agora compila e mede, os headers C do mlx-c foram conferidos, o passo "criar wrapper C" saiu e o Zig aparece como "não medido, descartado por produtividade". Mesmo assim, **os números que sustentam a regra do passo 8 (razão 187/195) e os GB/s não medem o que dizem medir**. Os percentis do Rust são fabricados, e o PLANO ainda diz "Zig ou Rust, a decidir" em 2 lugares. **Não dá para chamar a Fase −1 de "EXECUTADA E FECHADA".**

A escolha **Rust** por produtividade se sustenta e pode ficar. Já a rota **mlx-c como padrão** é plausível, mas continua sem medição válida.

## 1. Resultados (`mlx_c_proper.json`, `rust_metal_chained.json`)

| ID | Sev. | Problema | Evidência |
|---|---|---|---|
| G1 | **alta** | **O p10/p90 do Rust não é percentil.** O código usa `.nth(0)`, ou seja, a 1ª amostra, para o p10 e o p90. Por isso p10 = p90 = 48410.916 e 799.125. Não existe mediana em nenhum dos dois JSONs, mas o PLANO L255 marca "feito (mediana + p10/p90)" | `rust/examples/bench_chained.rs` L256–259. O JSON tem p10 == p90 |
| G2 | **alta** | **"Dispatch overhead/kernel" é, na verdade, o custo fixo por commit/eval.** A fórmula `(N·T_single − T_chained)/(N−1)` isola o custo fixo de cada submissão (commit + wait, ou o round-trip do `mx.eval`), não o custo marginal de cada kernel. Prova interna: no MLX, 80 kernels custam 1266 µs, ou **~15,8 µs/kernel no total**, e isso é incompatível com "187 µs/kernel". Assim, a razão **187/195 = 1,04×** compara dois round-trips de sincronização e não responde ao passo 8, que pede o dispatch com N kernels por camada | Os scripts L86–93 (py) e L237 (rs) |
| G3 | **alta** | **Os GB/s do MLX são fisicamente impossíveis para DRAM.** 597 GB/s (chained) e 701 GB/s (per-kernel) ficam acima do pico de ~400 GB/s do M3 Max. Os 80 GEMVs reusam **a mesma** matriz (~9,4 MB), que cabe no SLC. O resultado mede o cache, não a banda. "(fusão)" no ADR, PLANO e HANDOFF é uma explicação sem evidência | `bench_mlx_c_proper.py` L18–22 e L40–42: mesmo `w_q`/`x` nas 80 chamadas |
| G4 | **alta** | **Não há encadeamento de verdade nem tempo de GPU.** As 80 saídas são independentes (nenhum `y` alimenta o próximo `x`), então o MLX pode executá-las de forma concorrente. O F2 pedia `GPUStartTime/GPUEndTime`. O `bench_chained.rs` não usa esses campos (só o `src/main.rs` usa) e o script Python declara que usa a CPU "como proxy" (L49–51, com `gpu_times_*` vazios) | Os scripts |
| G5 | média | **O braço "mlx-c" continua sendo MLX-Python (F1 só parcialmente resolvido).** O ADR L77 agora diz "MLX Python API → MLX C++", o que é honesto, mas o JSON (`"mlx-c path"`), o nome do arquivo (`mlx_c_proper`), o PLANO L252 e o HANDOFF L70 chamam isso de "mlx-c". O passo 3 (mlx-c chamado de Rust) não foi feito. O mlx-c foi clonado, mas não foi compilado (não existe `libmlxc*` em `/private/tmp/mlx-c/build`) | `bench_mlx_c_proper.py` L6 |
| G6 | média | **A estimativa de tok/s ainda usa 40×2 GEMV 4096².** O F6 pedia as dimensões reais do Qwen4-35B-A3B ou a remoção da estimativa. Os 927 tok/s (MLX) contradizem os 101 tok/s medidos no MTPLX, e os 20,7 tok/s (Rust) não têm significado | Os scripts L99–103 (py) e L246–247 (rs), ADR L82 e L90 |
| G7 | média | **O shader Rust é ingênuo** (1 thread por coluna, sem SIMD/threadgroup reduction). Por isso dá 15,7 GB/s, 45× abaixo do MLX. A regra dos ≤ 10% (passo 6) não se aplica a esse par, e o ADR L107 diz o que o Rust "alcançaria" (especulação, F7). Para Rust vs Zig isso é irrelevante, porque o Zig foi descartado explicitamente. Mas os números não podem ser usados como "comparação de braços" | ADR L107 |

## 2. ADR-002 (headers e wrapper C)

- ✅ Os headers de `/private/tmp/mlx-c/mlx/c/` existem e batem: `mlx_fast_metal_kernel_new` em fast.h:161, `mlx_gather_qmm` em ops.h:539 e `mlx_quantized_matmul` em ops.h:925, com `extern "C"` em ambos.
- ✅ O passo "criar wrapper C" saiu. O ADR L114 indica `bindgen` + `mlx-sys`.
- ⚠️ **G8 (baixa):** a versão do mlx-c não foi registrada. O checkout é o commit `3a68346` (2026-12-08, grafted). Além disso, `/private/tmp` é volátil: é preciso fixar a tag/commit no ADR e não depender do caminho em /tmp.
- ⚠️ **G9 (baixa):** a razão de dispatch **187/195** aparece no ADR L113 como prova do passo 8. Ver G2: a métrica não é essa.
- ⚠️ **G10 (baixa):** o ADR L100 diz "Zig 0.13.0 instalado em `~/.local/bin/zig`" (o binário existe), mas o HANDOFF L100 diz "Zig não instalado na máquina", o que é contraditório. O ADR L123–125 também traz "Experimentos 10, 11", numerados como continuação dos passos 1–9.

## 3. Alinhamento PLANO e HANDOFF

- ❌ **G11 (média): restam 2 ocorrências de "Zig ou Rust, a decidir"** em `docs/PLANO_ENGINE.md`: na **L237** ("IA gera código (Zig ou Rust, a decidir)") e na **L276** ("Setup do projeto (Zig ou Rust, a decidir na Fase -1)").
- ⚠️ No PLANO, a L46 justifica o Rust com "Fase -1: medição real", mas a decisão é de produtividade (ADR L106–109). Os checkboxes L251–258 marcam como `[x]` itens que não foram feitos como especificado: o Zig "não medido", o mlx-c via Python, e "mediana + p10/p90".
- ⚠️ No HANDOFF, a L5 e a L70 dizem "Fase −1 EXECUTADA E FECHADA", e a L70 repete "597 GB/s (fusão)" e "dispatch/kernel" (G2, G3).
- ✅ O HANDOFF L53–54 e o PLANO L59/L75 estão alinhados com Rust + mlx-c e o descarte explícito do Zig.

## 4. Para fechar a Fase −1

1. Substituir o `.nth(0)` por percentis reais e reportar a **mediana** nos dois braços (G1).
2. Usar **80 matrizes distintas** (> SLC, por ex. 80 × 9,4 MB ≈ 750 MB) e **encadear de verdade** (`x_{i+1} = y_i`, ou pelo menos uma dependência), com tempo de GPU (`GPUStartTime/GPUEndTime` no Rust; no MLX, `mx.metal` capture ou o tempo dividido por N com dependência) (G3, G4).
3. Medir o **custo marginal por kernel** = (T(N=80) − T(N=1)) / 79 com kernel trivial (ex.: 64×64) nos dois braços, e aplicar a regra 2× a esse número (G2, G9).
4. Compilar o mlx-c fixado em uma tag e chamar `mlx_quantized_matmul` de Rust (mesmo que via `bindgen` mínimo) para a medição do passo 3. Se não for viável agora, rebaixar a rota para "mlx-c como hipótese padrão, a validar no início da Fase 0" e dizer isso no ADR/PLANO/HANDOFF (G5, G8).
5. Remover a estimativa de tok/s, ou refazê-la com as dimensões reais do modelo (G6).
6. Corrigir as L237 e L276 do PLANO, a L46 do PLANO e a contradição sobre o Zig instalado (G10, G11). Trocar "EXECUTADA E FECHADA" por "decisão de linguagem fechada; rota com ressalvas" até os itens 1–4.
