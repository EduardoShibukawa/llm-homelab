---
id: ADR-004
title: "ADR 004: Backend Metal direto em Rust com pack realinhado e no-copy"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-14
---

# ADR 004: Backend Metal direto em Rust com pack realinhado e no-copy

## Status

Aceito para o gate V1 da decode (`V-M4`). A T-IDX e o suporte a contexto maior que 2.048 tokens permanecem fora desta entrega.

## Contexto

O Qwen4-35B-A3B é híbrido: combina MoE, GDN, QSA, PLE, hyper-connections e uma cabeça MTP. O backend CPU `Bf16Emu` é a referência numérica, mas não atinge o throughput de decode exigido pelo gate V1.

A portabilidade direta dos kernels do MTPLX não é suficiente: o engine usa Metal/MSL diretamente, precisa preservar a ordem de operações do MLX quantizado e não pode copiar o pack inteiro para a RAM. O launch congelado do MTPLX também não é um contrato de memória: `phys_footprint`, páginas de arquivo mapeadas, buffers Metal e o sidecar n-gram não são equivalentes entre as duas implementações.

## Decisão

### 1. Metal direto em Rust

O backend de produção é Rust + Metal (`objc2-metal`) com kernels MSL compilados no processo. Python/MLX permanece somente como oráculo e ferramenta de captura, nunca no caminho de serving.

O backend é selecionado por `LLMH_BACKEND=metal`; o servidor expõe a API OpenAI-compatible, SSE, thinking e tool-calls. `QWEN4_PACK`/`LLMH_PACK` devem apontar para o mesmo pack realinhado usado nos testes.

### 2. Pack realinhado e no-copy

O pack operacional é `$HOME/.cache/llm-homelab/pack-aligned`:

- cada arquivo safetensors é reescrito com header válido preenchido por espaços;
- a área de dados começa em múltiplo de 16 KiB;
- cada tensor começa em offset absoluto múltiplo de 256 B;
- os arquivos terminam em múltiplo de 16 KiB;
- os hashes de conteúdo são preservados;
- `ngram-table.safetensors` é CPU-only e pode permanecer como symlink.

Pesos quantizados são mapeados em buffers Metal sem cópia integral. Ativações e estados pertencem ao engine. É proibido materializar o lm_head ou qualquer shard em `f32`.

### 3. Contrato de dispatch e precisão

A receita autoritativa é `docs/reference/mlx-0.32.2-quantized-dispatch.md`. O engine preserva:

- seleção `qmv_fast`/`qmv`/`qmv_wide`/`qmm` pela geometria real;
- layout U32 + scales/biases BF16;
- ordem de soma BF16 do MLX;
- `#pragma METAL fp contract(off)` e funções `precise::` onde FMA ou `fast::exp` alterariam o resultado.

A validação usa três tiers:

- **T0**: bit-idêntico ao oráculo CPU `Bf16Emu`;
- **T1**: no máximo 1 ULP BF16, `mismatch_frac` e `rel_l2` conforme o plano;
- **T2**: estado recorrente em `f32`, com deriva limitada por passo e ao longo de 156 passos.

O E2E exige P1, P2 nas 40 camadas e P3 nos pisos E1, greedy E1(b) e duas execuções bit-idênticas. Reduções não usam atomics.

### 4. Pipeline e blocos da GPU

O engine Metal cobre:

- `qmv` q4/q8, `qmv_wide` e `qmm`/split-k;
- router MoE, gather de experts e bloco MoE de decode;
- elementwise, norms e embedding;
- GDN (conv, recurrence, gates e norm);
- PLE;
- QSA (projeções, RoPE parcial, KV e SDPA);
- hyper-connection, top mixer e lm_head;
- fusões de decode e prefill em lote;
- verify de largura `r` e rollback de checkpoints;
- cabeça MTP e laço especulativo (ADR-005).

### 5. Protocolo operacional

Todo acesso concorrente a pack/GPU/MLX usa `lockf -k /tmp/llmh-pack.lock`. Testes Rust são executados em release. Medidas de desempenho são tomadas na alimentação AC, com máquina ociosa, cooldown e comparação no mesmo dia.

O ratchet é por máquina. Novos números de cada fatia vão para `docs/tasks/TASK-003-artifacts/ratchet_pending/`; o coordenador faz o merge após o PASS do juiz.

### 6. Contexto da entrega V1

A entrega atual é **V1-decode**: o servidor rejeita prompt + geração acima de 2.048 tokens. TTFT 8K/32K e janela de 65.536 dependem da trilha T-IDX. O cap é documentado aqui e no relatório do gate; a exposição estruturada do cap pelo payload de `/health` é uma lacuna de interface a ser corrigida pelo responsável pelo servidor, fora da lista editável da V16a.

## Consequências

### Positivas

- O engine atinge o gate de throughput sem usar Python/MLX no serving.
- Pesos não são copiados para a RAM e o startup é rápido.
- A paridade é verificável contra um oráculo CPU independente.
- O servidor mantém SSE, thinking e tool-calls sobre a mesma API.

### Negativas e riscos

- Metal/MSL exige atenção explícita à ordem de soma, FMA e contratos de redução.
- O cap de 2.048 tokens impede declarar contexto longo/65K.
- A comparação de `phys_footprint` entre no-copy e MTPLX é apenas informativa: páginas mapeadas, buffers Metal e sidecar n-gram têm contabilidade diferente (risco R4 do plano).
- Alterações no layout do pack invalidam offsets e exigem revalidação do manifesto.

## Alternativas consideradas

- **MLX via `mlx-c`**: rejeitada para o hot path; o spike de `mlx-c` terminou em `SIGSEGV` e o Metal direto em Rust já atingiu 314,5 GB/s no chained GEMV.
- **Servir pelo MTPLX/MLX**: não atende ao requisito de engine próprio e aumenta acoplamento/custo operacional.
- **Copiar pesos para a RAM**: simples, mas viola o objetivo de memória/startup e não é necessário com o pack realinhado.
- **Backend CPU como padrão V1**: mantido apenas como fallback explícito; não passa o gate de throughput.

## Referências

- `docs/reviews/2026-12-12-plano-v1-fatias.md` — convenções V e V16a.
- `docs/reference/mlx-0.32.2-quantized-dispatch.md` — dispatch e aritmética.
- `docs/tasks/_worker_reports/V0a.md` — realinhamento do pack.
- `docs/tasks/_worker_reports/V9.md` — E2E Metal.
- `docs/tasks/_worker_reports/V11b.md` — fusões e eficiência.
- `docs/tasks/_worker_reports/V12.md` — prefill em lote.
- `docs/tasks/_worker_reports/V14.md` — verify/rollback.
- `docs/tasks/_worker_reports/V15.md` — MTP integrado.
- `docs/benchmarks/2026-12-xx-gate-v1.md` — evidência do gate V1.
