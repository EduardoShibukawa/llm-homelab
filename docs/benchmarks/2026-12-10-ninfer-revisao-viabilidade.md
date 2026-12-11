---
id: BENCH-2026-12-10-NINFER-VIABILIDADE
title: "ninfer (Neroued/ninfer) — revisão de viabilidade como referência de infer engine"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# ninfer (Neroued/ninfer) — revisão de viabilidade como referência de infer engine

Data: 2026-12-10
Autor: Buffy (freebuff)

## O que é

`Neroued/ninfer` é um motor de inferência **nativo C++/CUDA**, single-GPU, para um conjunto explícito de checkpoints de modelos (Principalmente Qwen e GLM variantes), servido via CLI local ou HTTP compatível com OpenAI e Anthropic.

Diferente de MLX/oMLX/MTPLX (Apple Silicon, Metal), o ninfer é construído sobre CUDA e é **in-tilizável somente em hardware NVIDIA**: RTX 5090 (`sm_120a`) ou DGX Spark (`sm_121a`). O repo distribui também container Docker de build (`docker build --tag ninfer:local .`) e TOML de configuração de implantação por hardware/modelo.

Fonte: https://github.com/Neroued/ninfer

## Modelos suportados (seleção relevante para nosso escopo)

- **Qwen4-35B-A3B** (Qwen4 MoE) — RTX 5090 com experts residentes + Host RAM PLE (single-device) ou 1 DGX Spark com resident weights + Device PLE. Suporta MTP ou DFlash2 como speculative backend.
- **Qwen3.6-35B-A3B** — RTX 5090, resident ou CPU expert offload; MTP ou DFlash com companion weights.
- Também: Qwen3.6/3.8-27B, GLM-5.3-Flash, Inkling-2-Mini.

## Artefato e representação do Qwen4-35B-A3B

- **Artifact**: `Qwen4-35B-A3B-NInfer` (Hugging Face `neroued/Qwen4-35B-A3B-NInfer`), single-file **v3 de ~31.86 GiB**.
- Calibração: **W4A4 NVFP4 routed MoE experts** (`AllowA4`) + **FP8 row-scaled linear/shared/embedding/Main** + **NF4 10M-row PLE table (~10.73 GiB)** + Vision encoder + **1-layer MTP nativa** + (opcional) Q4 proposal head + 5-layer causal sliding-window **DFlash2 draft model** (block_size=8, sliding_window=2048, mixed Q8/BF16).
- Toc: tokenizador + chat template (`qwen4.jinja`) + generation config + PLE hash controls + image/video configs embutidos. Extension `.ninfer`.
- A posição `ple_placement = "auto"` no RTX 5090 coloca a tabela PLE no Host RAM para **zero MoE expert CPU offload** na placa de 32 GiB.

Fonte: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/README.md

## Deploy e API

- Configurações em TOML no `examples/configs/` (ex. `rtx5090-qwen4-35b-a3b.toml`): RTX 5090, context limit 262,144, active requests 8, speculation DFlash2 (K=7).
- Serviço HTTP compatível com OpenAI/Anthropic; também CLI `ninfer` e `ninfer-serve` (RTX 5090 release binary).
- Features: CUDA Graph decode, speculative decoding, shared-prefix caching, resident-request capacity, vision, tools, constrained output, offline perplexity scoring.

Fonte: https://github.com/Neroued/ninfer/blob/master/docs/cli.md e `examples/configs/README.md`

## Números declarados (RTX 5090, zero MoE expert CPU offload, medidos em 2026-12-05)

- **DFlash2 K=7 decode saturation (structured JSONL decode)**: 1,288.6 tok/s em C=1; 9,197.5 tok/s em C=32 (acceptance 79.3–92.1%, scaling 7.14×).
- **C++ copy-edit saturation**: 860.3 tok/s em C=1; 6,210.5 tok/s em C=32 (scaling 7.22×).
- **Corpus 75-request makespan (fixed corpus)**: 661.5 tok/s em C=1 (subietos: Code 859.0 tok/s, Structured 993.7 tok/s); 1,993.6 tok/s em C=8 (2.97× speedup de makespan).
- **DGX Spark (one Spark)**: DFlash2 K=7 para Qwen4-35B-A3B, ver page de performance `performance/qwen4-35b-a3b.md`.

Fonte: https://github.com/Neroued/ninfer/blob/master/docs/performance/qwen4-35b-a3b.md

## Nossa base (semanalização para contraste de contexto)

No nosso bench local (Apple Silicon, MTPLX/oMLX, Qwen4-35B-A3B-MTPLX-Bare-Speed, `model_type=qwen4_moe`, thinking high, frio):

- Decode s2_kv_wal: ~125–144 tok/s (samples neste pilot: 125.0 / 127.4 / 138.9 / 144.3 tok/s); sessão de referência fatiada adotada de ~101 tok/s (off) e ~88–89 tok/s (thinking low); thinking high medida fria ~84.9 tok/s (token para timeout do gate).
- Contexto: nosso objetivo é **correctness + timing no harness pi** com baixo custo operacional em HW Apple — o ninfer foca em **throughput NVIDIA em CUDA**.

## Viabilidade como braço no gate (agora)

**Neste momento: não viable para integração ativa no gate.**

Motivos:

1. **Plataforma**: ninfer depende de CUDA e requer hardware NVIDIA (RTX 5090 ou DGX Spark). Nossa máquina é Apple Silicon; não há port MLX/CUDA ou execução possível aqui.
2. **Artefato**: o artifact ninfer é uma representação convertida do checkpoint (NVFP4 + FP8 + PLE + DFlash2), não o nosso pack MTPLX (`Youssofal–Qwen4-35B-A3B-MTPLX-Bare-Speed`, model_type qwen4_moe). Para comparar o "mesmo modelo" precisariamos converter o checkpoint BF16 Qwen4-35B-A3B ao artifato ninfer ou baixar o artifact de Neroued e rodá-lo em NVIDIA — o que não temos.
3. **Serviço**: sendo servido via HTTP OpenAI-/Anthropic-compatible, poderia ser braço do gate (como o MTPLX). Mas exigiria (a) GPU NVIDIA + build do motor, (b) artifact dispónível, (c) wrapper de |arm| no `run_gate.py` capaz de falar com o endpoint e com campo model adequado. Isso é um trabalho de infraestrutura adicional.

## Valor de referência externa

Útil como **ponto de referência externo de throughput SOTA em hardware diferente**, para documentar no docs que Qwen4-35B-A3B MoE em CUDA Blackwell + DFlash2 descreve até ~860–1289 tok/s C=1 (e escalando até 6200–9197 tok/s com C=32) — para contextualis relación, não para invalidar nosso gate, já que objetivos e infraestruturas diferem. Nosso gate mede timing/correctness em Apple Silicon para o propósito do plano (decisão sobre implementar ou não engine próprio). O ninfer não substitui our benchmark local e não participa do gate por enquanto.

## Se quisermos investigar ninfer mais tarde

Trabalho mínimo para elevar ao plano de bench (se houver GPU NVIDIA disponível, por exemplo DGX Spark em estágio, ou em outra máquina):

1. Acessar hardware NVIDIA (RTX 5090 ou DGX Spark) com driver CUDA apropriado (RTX 5090: CUDA 13.4; DGX Spark: sm_121a).
2. Baixar build/release ninfer (binary ou build Docker `ninfer:local`) + artifact `Qwen4-35B-A3B-NInfer` (~31.86 GiB) — da Hugging Face `neroued/Qwen4-35B-A3B-NInfer` (artifact ID 43b22931feef47d8a8ad5ea9fd6f37fb).
3. Servir com configuração `rtx5090-qwen4-35b-a3b.toml` (ou equivalente para DGX Spark), OpenMP do endpoint HTTP OpenAI-compatible.
4. Adaptar/adicionar um braço no `run_gate.py` (por exemplo `--arm ninfer`) com:
   - base_url do endpoint ninfer,
   - model identifier do ninfer para o campo `model` no pi (ex. `ninfer/qwen4-35b-a3b` — a confirmar com API do engine),
   - sampling mantendo `--effort high` e thinking high para comparabilidade do our protocolo.
5. Definir política de comparabilidade do artefato:
   - Se a intenção é medir **mesmo checkpoint**, converter o BF16 `Qwen/Qwen4-35B-A3B` usando a herramienta de conversão do ninfer (`python3 -m tools.convert --model ... --recipe qwen4_35b_a3b_a16 --components text,vision,mtp,dflash2 --proposal`) e gerar o artifato local; mas isso exige calibração ativa off-line e é trabalho pesado.
   - Se a intenção é medir **artefato de referência externo**, usar o artifact de Neroued tal como está, com ressalva de que é representação diferente (NVFP4/FP8/etc.) — e documentar essa diferenção nos limites.
6. Fazer o **protocolo frio** com session-bank limpo e medir frio (ASR-001 L87), mesma lógica de `n` e seed que usamos para o MTPLX (pilot N=6 → N final após decisão do escopo).
7. Documentar em `docs/benchmarks/` com mesmo formato, e registrar como braço de referência alternativa ao MTPLX.

## Decisão atual (documentada)

**Manter o ninfer como referência estratégica externo documentada, sem integrar, sem alterar o livebench/ário do engine, e não assume prioridade sobre o gate atual.** Trazemos para o lab como possível braço futuro caso tenha hardware NVIDIA, sem bloquear o pilot N=6 em andamento nem o resumo do MTPLX.

## Referências

- Repo: https://github.com/Neroued/ninfer (commit revisado `22fefbb3784a7416c15b3995a0c1365311b95777`; docs performance para Qwen4-35B-A3B)
- Artifact model card Qwen4-35B-A3B: `model-cards/Qwen4-35B-A3B-NInfer/README.md`
- Performance: `docs/performance/qwen4-35b-a3b.md` e `docs/performance.md` (DGX Spark)
- CLI/docs: `docs/cli.md`, `examples/configs/README.md`, `docs/weight-conversion.md`
