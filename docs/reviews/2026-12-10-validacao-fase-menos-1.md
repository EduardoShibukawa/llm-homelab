---
id: REV-2026-12-10-FASE-1
title: "Validação das correções V12 e da Fase −1 (ADR-002) — 2026-12-10"
type: review
status: approved-with-reservations
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação das correções V12 e da Fase −1 (ADR-002)

Revisor: Claude Opus 5.5 (validador independente). Estado dos arquivos (`mtime`): `HANDOFF.md` 11:28:33, `TASK-000-harness.md` 11:26:01, `ASR-001-performance.md` 11:14:45, `ADR-002` 11:47:07 e `PLANO_ENGINE.md` 11:14:45. O único arquivo escrito nesta rodada foi este. Nenhum request ao MTPLX foi feito.

## 1. Vereditos

- **Correções V12-1 a V12-6: APROVADO.** Sobra um resíduo baixo (R1).
- **Fase −1 / ADR-002: COM RESSALVAS (bloqueantes).** A decisão "Rust + mlx-c" não se apoia em medição. O spike não cumpre os passos 1–3 e 5–8 do próprio ADR (L66–77) nem do PLANO (L249–257). A Fase −1 **não está concluída**, e a Fase 0 continua bloqueada por ela.

## 2. V12

Os 3 greps da §3 da v12 rodam vazios (rc=1). Os 5 testes de `bench/gate/test_run_gate.py` passam (5 passed).

| # | Status | Evidência |
|---|---|---|
| V12-1 | ✅ | O item 24 (TASK L40) traz os testes (a)–(e) com os valores 1.200/1.800 s. Eles estão implementados e passando |
| V12-2 | ✅ | A ASR-001 L106 diz "por tarefa e por braço" e que o `timeout_engine` é calculado por tarefa. O item 24 tem o mesmo texto |
| V12-3 | ✅ | O item 18 (L34) usa o request log default ON, tem a alternativa offline, proíbe a instrumentação e usa `cached_tokens_i`. A regra < 1K também está lá |
| V12-4 | ✅ | A ASR L97 traz `ram_hits`/`ssd_hits` e cita o `/health` como fonte. O item 24 grava os 4 Δ |
| V12-5 | ✅ | A ASR L96 checa a saída com `kill -0`/`lsof`. O item 17 remete ao procedimento da ASR |
| V12-6 | ✅ | O HANDOFF diz "v6 … v11", tem o bullet V11-x, cita "v10 e v11" nos greps e já tem a linha da v12 |

**R1 (baixa):** o item 17 (TASK L33) diz "procedimento do ASR-001 L87", mas o procedimento agora está na **L96**. Corrigir para citar a seção ("Cache de sessão em SSD") em vez da linha. Também é cosmético que o bullet V11-x aparece antes do V10-x no HANDOFF.

## 3. Fase −1: pendências

| ID | Sev. | Problema | Evidência | Correção |
|---|---|---|---|---|
| F1 | alta | **O "braço mlx-c" não usa mlx-c.** O script usa `mlx.core` do Python. Não há chamada à API C nem a Rust ou Zig, então o passo 3 não foi feito | `spike/phase_minus_1/mlx_c/bench_mlx_gemv.py` L6, L27, L35 | Renomear para "baseline MLX-Python". O braço mlx-c real deve chamar `mlx_quantized_matmul` da API C a partir de Rust |
| F2 | alta | **A métrica mede a latência de sincronização, não a banda.** Cada iteração faz `mx.eval` isolado. O volume é ~9,4 MB por GEMV (8,39 MB de pesos e 1,05 MB de scales/biases): 9,4 MB / 264 µs = 35,8 GB/s, cerca de 9% dos ~400 GB/s do M3 Max. Os "211 µs de dispatch" vêm de um 64×64 com eval próprio: é o round-trip Python → commit → wait, não o custo de dispatch por kernel. A estimativa de "47 tok/s" contradiz os **101,1 tok/s** que o MTPLX, sobre o mesmo MLX, mediu no item 16 (`docs/benchmarks/2026-12-10-decode-referencia.md` L39) | O JSON e o script L32–38, L74–86 | Medir com N GEMVs encadeados por eval (ex.: 80 por "token"), com tempo de GPU (`MTLCommandBuffer.GPUStartTime/GPUEndTime`) ou dividido por N. Reportar a mediana e o p10/p90, não só a média e o min/max |
| F3 | alta | **Os braços Rust e Zig não existem como medição.** O `cargo build --release` falha com 5× E0782 e 4× E0599 (`MTLResourceStorageModeShared`), e não há binário. O Zig não foi avaliado (o diretório `zig/` está vazio). A regra "≤ 10%" (passo 6) foi aplicada a uma estimativa ("teria performance comparável", ADR L113), não a GB/s medidos | `spike/phase_minus_1/rust`, ADR L99–108, L113 | Fazer o Rust compilar e medir. Se o Zig for descartado sem medição, o ADR deve dizer isso como decisão explícita por produtividade ("Zig não medido; descartado por X"), e não como resultado da regra dos 10% |
| F4 | alta | **O passo 7 olhou o header errado.** Foram conferidos os headers **C++** do MLX (`mlx/include/mlx/fast.h`, `ops.h`). Os números de linha 77/1567/1618 batem com o MLX **0.32.2** (venv do MTPLX), mas o bench rodou no **0.32.5** (Python do mise). O mlx-c não está instalado. A conclusão "API é C++, requer wrapper C" e o próximo passo "criar wrapper C (`mlx_c_api.h`)" reinventam o mlx-c, que já é a API C oficial (o próprio PLANO L428 diz isso) | ADR L93–97, L120, L124 | Instalar o mlx-c (ml-explore/mlx-c), conferir `mlx_fast_metal_kernel*` e `mlx_gather_qmm` nos headers `mlx/c/*.h` e registrar a versão. Remover o passo "criar wrapper C" |
| F5 | média | **O passo 8 não foi medido.** O texto diz que o dispatch do mlx-c "não é > 2× o do Metal direto (que seria similar)", mas o Metal direto não foi medido | ADR L119 | Medir o overhead de dispatch do Metal direto (Rust) e do mlx-c com o mesmo número de kernels por camada |
| F6 | média | **Os documentos se contradizem.** O ADR diz "A decidir" (L33, L36) e tem `status: proposed`, mas a L112 diz "Rust". O PLANO (L42, L46, L59, L249–257) continua "a decidir", com os checkboxes vazios. O HANDOFF não registra a Fase −1. A configuração "40 camadas × 2 GEMV 4096²" não corresponde ao Qwen4-35B-A3B (MoE + GDN) | ADR, PLANO, HANDOFF | Só alinhar depois de F1–F5. A estimativa de tok/s deve usar as dimensões reais do modelo ou ser removida |
| F7 | baixa | **Slop e imprecisões:** "Rust toolchain (1.80+)", quando o cargo real é 1.100. "Implementação em andamento" mascara um build quebrado. "Zig 0.13.0 instalado" convive com o fato 3, que diz que 0.13 está desatualizado. A L103 é especulação apresentada como dado. As razões de produtividade (L114–115) repetem o Contexto. O script tem caminho de saída absoluto e usa `datetime.utcnow()` (deprecado). O JSON não registra o Python nem o venv | ADR L99–115 | Reescrever a seção de resultados só com o que foi medido. Mover as estimativas para "hipóteses" |

**Observação:** escolher Rust pode continuar sendo razoável por produtividade (async, ecossistema, geração por IA), e o PLANO já aceita isso como desempate. O que não se sustenta é apresentar a escolha como resultado do spike.

## 4. Para fechar a Fase −1

1. Fazer o braço Rust (objc2-metal) compilar e medir o GEMV 4-bit com encadeamento e tempo de GPU (F2, F3).
2. Rodar o braço mlx-c real: instalar o mlx-c, chamá-lo de Rust e conferir os headers C (F1, F4).
3. Medir o dispatch sintético com N kernels por camada nos dois braços (F5).
4. Decidir pela regra dos passos 6 e 8 e alinhar ADR, PLANO e HANDOFF (F6, F7).
5. Corrigir a referência L87 → L96 no item 17 (R1).
