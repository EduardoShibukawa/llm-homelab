---
id: REV-2026-12-09-V1
title: "Validação do plano do inference engine (2026-12-09)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-09
---

# Validação do plano do inference engine (2026-12-09)

Revisão de `docs/PLANO_ENGINE.md`, `ADRs/001`, `ADRs/002`, `vision/{MVP,V1,FINAL}.md`, mais `ASR-001`, `PRD-001`, `SPEC-001` e `TASK-001`.
Fatos conferidos na máquina: Apple M3 Max, 48 GB; Zig **não instalado**; MTPLX em `/Users/shibuka/Projetos/mtplx` tem LICENSE **Apache 2.0**; o tokenizer do Qwen4 (`tokenization_qwen4.py` + `encoding_qwen4.py`, ~1.150 linhas) usa tiktoken + um encoder de chat em Python; o MTPLX roda o Qwen4 com camadas `linear_attn` (GatedDeltaNet), ou seja, o modelo é **híbrido** (linear attention + full attention + MoE).

## 1. Veredito geral

**APROVADO COM RESSALVAS** — e as ressalvas bloqueiam a Fase 0.
A visão, a arquitetura em camadas, o harness "medir antes e depois" e a ordem MVP → V1 → Final estão certos. Os dois ADRs de stack, porém, se apoiam em afirmações técnicas falsas, os documentos se contradizem, e o plano ignora a característica mais difícil do modelo-alvo (GatedDeltaNet). Reescreva ADR-001 e ADR-002 e rode um spike de decisão antes de escrever código do engine.

## 2. Pontos fortes

- **Alvo e máquina bem definidos**: um modelo, um chip, métricas numéricas. Isso evita o maior risco de projetos de engine, que é virar "framework genérico".
- **Harness primeiro**: baseline + medição a cada mudança + exatidão contra AR. É a decisão mais importante do plano.
- **Metas escalonadas** (80 → 110 → 130 tok/s) e um escopo de MVP enxuto (sem MTP, sem quantização de KV, sem batching).
- **Camadas da arquitetura**: a separação API → Request Policy → Scheduler → Generation → KV → Model → Kernels é a mesma de vLLM/oMLX e funciona. Separar Request Policy (thinking, sampling, tools) da geração é uma boa escolha.
- **Referências reais e locais**: MTPLX e oMLX estão no disco, com código e números medidos (110 e 98 tok/s), o que dá um teto de comparação concreto.
- **SPEC-001 e PRD-001** são objetivos e testáveis.

## 3. Pontos fracos

### 3.1 Erros factuais nos ADRs de stack (bloqueantes)
| Afirmação | Realidade |
|---|---|
| "Zig compila para Metal", "Metal nativo, zero FFI" | Zig não gera MSL nem AIR. Os shaders são MSL compilados com `xcrun metal` ou em runtime (`newLibraryWithSource`). A API do Metal é Objective-C: em Zig você chama via `objc_msgSend` (ex.: `zig-objc`) ou por um shim C/ObjC. É FFI exatamente como em Rust (`objc2-metal`, `metal-rs`). **Rust e Zig estão empatados neste ponto**, e o argumento central do ADR-002 cai. |
| "Concorrência: Zig async/await" | `async/await` foi **removido** no Zig 0.11 e não existe em 0.13/0.14/0.15. A nova interface `std.Io` está chegando aos poucos e ainda é instável. A camada de servidor/scheduler precisa ser desenhada com threads + kqueue/libxev, ou numa linguagem com async maduro. |
| "Zig 0.13+" | O 0.13 já está bem desatualizado e cada versão menor quebra a std (`ArrayList`, `std.Io`, build API). O ADR precisa fixar uma versão exata e uma política de upgrade. |
| "Zero hidden allocations via comptime" | Não há alocações escondidas porque os alocadores são explícitos, e isso não tem relação com comptime. Para o hot path de inferência isso importa pouco: o decode é limitado por banda de memória na GPU, não por alocação na CPU. Python + MLX já chega a 98–110 tok/s. |
| "MTPLX (fork local, proprietário)" | O LICENSE é Apache 2.0. Portar o código é permitido, mas exige manter o aviso e o NOTICE, e o projeto final MIT precisa respeitar isso. Corrija o rótulo. |
| "IA gera Zig com qualidade" | É o pior caso para geração por IA: pouco Zig nos dados de treino e uma std que muda a cada versão, então o modelo mistura APIs de 0.11 a 0.15. O próprio ADR-002 admite isso como consequência negativa, mas mantém o item como justificativa. |

### 3.2 Inconsistências entre documentos
- O título do PLANO diz "baseado em MLX", mas a stack diz "sem MLX". O diagrama ainda mostra "Model (MLX)". As Notas dizem "usar oMLX como base de código".
- A seção Justificativa do ADR-001 justifica uma decisão diferente da que ele toma (MLX, oMLX como base, Python 3.13). Mesmo assim o status é "Aceito".
- A numeração de fases diverge: o PLANO tem as fases 0–6 com MTP na fase 2; o MVP tem 0–5 com tool-calling na 4; a V1 tem 6–12. Tool-calling a 100% é critério do MVP, mas no PLANO só aparece na Fase 5.
- O "O que NÃO está na V1" do V1.md lista "Zig + Metal (ainda em Zig + Metal…)", uma frase sem sentido.
- O ASR exige ≥ 80 tok/s no MVP, mas o TASK-001 aceita ≥ 50, e os kernels otimizados só entram na Fase 4.
- A Referência do TASK-001 aponta para um checkpoint `oQ3e` (quantização do oMLX). Esse formato precisa ser lido pelo seu loader, e isso não está em nenhuma spec.

### 3.3 O modelo-alvo é híbrido, e o plano trata como transformer puro
O Qwen4-35B-A3B usa GatedDeltaNet (linear attention com estado recorrente) intercalado com full attention. Isso afeta quatro partes do plano:
- **"KV cache paginado + prefix cache"** só vale para as camadas de full attention. As camadas GDN têm um estado de tamanho fixo por sequência. O prefix cache exige snapshot desse estado em pontos de checkpoint, que é o que o `gdn_capture.py` do MTPLX resolve.
- **MTP/speculative**: rejeitar tokens exige rollback do estado recorrente, não só truncar o KV. Isso é o que o MTPLX chama de "GDN state-capture verify". É o item mais difícil do engine e não aparece no plano.
- **Kernels**: além de qmatmul/MoE/attention, é preciso conv1d causal, gated norm e o scan do delta rule, tanto em prefill (chunked) quanto em decode.
- O **"KV streaming", "KV host registration (pinned memory)", "Multi-GPU"** do FINAL, vindos do Strata, são conceitos de CUDA/VRAM discreta. Em memória unificada (UMA) e GPU única eles não se aplicam. O "CPU pool para experts" provavelmente piora o desempenho no M3 Max.

### 3.4 Os kernels do MTPLX não são "portáveis" diretamente
Os 184 usos de `mx.fast.metal_kernel` no MTPLX são corpos MSL embutidos no grafo do MLX. Eles dependem do layout de buffers, do formato de quantização affine e do agendamento de command buffers do MLX. Ao sair do MLX, você reescreve o dispatch, a gestão de memória e o pipeline de command buffers, e também todos os kernels básicos que o MLX já entrega (qmv/qmm quantizados, `gather_qmm` para MoE, SDPA, RMSNorm, RoPE, softmax, top-k/sampling). O ganho do MTPLX vem justamente de estar **em cima** desses kernels.

### 3.5 Cronograma
São 12–16 semanas para tokenizer tiktoken, encoder de chat do Qwen4 (814 linhas, com parser de tool calls), loader com a quantização oQ, forward híbrido GDN + MoE, kernels Metal no nível do MLX, MTP com rollback de estado, servidor HTTP/SSE e tool-calling, tudo do zero em Zig. É otimista por um fator de 2–3.

## 4. Sugestões (mudanças específicas)

1. **Reescrever o ADR-002** com argumentos corretos. Minha recomendação é **Rust**, a menos que o objetivo principal seja aprender Zig:
   - Metal via `objc2-metal` tem o mesmo custo de FFI que o Zig.
   - O crate `tiktoken-rs` e o `tokenizers` resolvem o tokenizer; o `minijinja` cobre templates; `axum`/`hyper` + `tokio` cobrem o HTTP/SSE e o scheduler async maduro.
   - A IA gera Rust muito melhor que Zig.
   - Há referências diretas em Rust + Metal: `candle` (backend Metal), `mistral.rs` e o `uzu` (engine de inferência para Apple Silicon).
   - Se o Zig ficar, registre isso explicitamente como escolha de aprendizado/estética e fixe a versão (ex.: 0.15.x), `zig-objc` para Metal e libxev/threads para I/O.
2. **Adicionar uma Fase −1 "Spike de decisão" (1 semana)**: um kernel de GEMV quantizado 4-bit + dispatch Metal em Zig e em Rust, medindo GB/s efetivos no M3 Max contra o `mx.quantized_matmul`. Decida pela evidência e registre o resultado no ADR-002.
3. **Considerar a rota híbrida** como alternativa explícita no ADR-001: engine próprio (scheduler, KV/GDN state, MTP, API, policy) sobre o **mlx-c** (API C oficial do MLX), substituindo kernels pontuais por MSL próprio. Isso entrega o MVP em semanas e permite trocar o compute depois, camada a camada.
4. **Adicionar um critério de correção numérica** aos critérios de sucesso, que hoje só medem velocidade e notas de benchmark:
   - logits por camada contra o `mlx-lm` / MTPLX como referência (max abs err < tolerância definida no ASR);
   - greedy idêntico por N ≥ 256 tokens em M prompts fixos;
   - golden tests para o tokenizer e o encoder de chat, comparando byte a byte com o Python.
5. **Reordenar as fases**: 0 Harness + referência de paridade → 1 Loader + tokenizer + encoder de chat (golden) → 2 Forward AR correto (kernels ingênuos) → 3 API/SSE + sampling + thinking → 4 Tool-calling (parser) → **5 KV/GDN state com snapshot e rollback** → 6 Kernels (chegar a ≥ 80 tok/s em AR) → 7 MTP → 8 Prefix cache e quantização de KV → 9 Polimento. O MTP precisa vir depois do rollback de estado e dos kernels, porque o ganho do speculative depende do custo do verify.
6. **Limpar o FINAL.md**: remover Multi-GPU, KV host registration, KV streaming para "VRAM" e CPU pool. Substituir por SSD-tiered prefix cache e expert streaming, se o modelo-alvo mudar para algo maior que a RAM.
7. **Unificar a numeração de fases** em um único documento. O PLANO é a fonte da verdade e o MVP/V1/FINAL apenas referenciam as fases.
8. **Processo mais leve**: o PRD → Spec → ADR → ASR → Task para cada feature vai gerar mais documento que código. Sugestão: ADR só para decisões irreversíveis; uma spec por fase com os critérios de aceite executáveis; tasks como checklists. Renomear ASR para o termo padrão *Architecturally Significant Requirement*. O passo de verificação deve ser um gate automático (`zig build test` / `cargo test` + paridade + bench), não manual.

## 5. Critérios de sucesso — são realistas?

| Critério | Avaliação |
|---|---|
| ≥ 130 tok/s (thinking off) | **Possível, mas é a meta mais arriscada.** Cerca de 3B parâmetros ativos a ~4 bits dão ~1,7–2 GB lidos por token. Com os 400 GB/s do M3 Max e ~70% de eficiência, o teto em AR fica em ~140 tok/s, e o realista é 90–110. Chegar a 130 exige MTP com aceitação alta **e** verify barato. O MTPLX, com todo o MLX por baixo, está em 110. Trate como meta *stretch* e defina "≥ MTPLX no mesmo prompt/medição" como a meta firme. |
| ≥ 80 tok/s no MVP | Só com kernels já no nível do MLX. Isso contradiz o MVP sem otimização. Mova para o fim da Fase 6 ou baixe para ≥ 40 no MVP. |
| Thinking off = 0 reasoning tokens | Realista. É uma questão de template/encoder, determinística. |
| Grade PASS (s2_kv_wal, e1_etl_pipeline) | Mede o **modelo**, não o engine. Com paridade numérica garantida, deveria igualar o MTPLX. Mantenha, mas como regressão ("não pior que a referência"), com N ≥ 3 runs por causa do sampling. |
| Tool-calling 100% em 12 runs | **Estatisticamente fraco**: 0/12 falhas é compatível com uma taxa real de até ~25% de falha (regra do 3, IC 95%). Além disso, depende muito do modelo. Melhor separar: parser **100%** em um conjunto golden de saídas (determinístico) + taxa de sucesso end-to-end ≥ a da referência em N ≥ 50 runs. |
| Startup < 30 s, memória < 36 GB | Realistas: o checkpoint de ~20 GB é mmap-ado. Há folga no limite de 48 GB, mas defina o tamanho de contexto em que a memória é medida (ver a memória de benchmark: o contexto default de 262K distorce tudo). |
| Faltando | Paridade numérica; TTFT/prefill (já no ASR, ausente no PLANO); exatidão do speculative definida para **sampling** (rejection sampling preserva a distribuição; "output idêntico" só vale para greedy, e mesmo assim pode divergir por ordem de redução em ponto flutuante — defina uma tolerância). |

## 6. Referências que faltaram

- **MLX / mlx-lm** (kernels `quantized.metal`, `steel` attention, `gather_qmm`; e o `mlx_lm/models/qwen3_5.py`, que é a implementação GatedDeltaNet de referência). Está em Referências, mas não na lista de estudo. Deveria ser a **referência nº 1**, porque o MTPLX é uma camada sobre ele.
- **mlx-c**: API C oficial, chamável de Zig ou Rust.
- **llama.cpp `ggml-metal`**: kernels Metal sem framework, que é exatamente o modelo que vocês querem seguir. Hoje só aparece em Notas.
- **Rust + Metal**: `candle`, `mistral.rs`, `uzu` (trymirai), `objc2-metal`.
- **Zig**: `zig-objc` (Metal via ObjC runtime), `libxev`, ZML (framework de ML em Zig).
- **Tokenizer**: `tiktoken`/`tiktoken-rs` (o Qwen4 usa tiktoken BPE), `xgrammar` (já importado pelo tokenizer do Qwen4; útil para tool calls com constrained decoding).
- **Artigos**: Leviathan et al. / Chen et al. (speculative sampling), DeepSeek-V3 (MTP), EAGLE-2/3 (tree drafting), Gated DeltaNet (Yang et al.), PagedAttention (vLLM), FlashDecoding.
- **Apple**: Metal Shading Language Spec, Metal Best Practices, Instruments Metal System Trace (para profiling de kernels).
- **Verificar existência e números** de TensorFold, Strata, Magnitude e ds4: os números citados ("11k+ commits", "98,3%", "4x") não foram conferidos, e o Strata ainda está "(a pesquisar)" nas Referências.

## 7. Riscos e mitigação

| # | Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|---|
| R1 | Kernels próprios ficam 2–5x mais lentos que o MLX por meses; o MVP não passa de 30–50 tok/s | Alta | Alto | Rota híbrida (mlx-c), ou o spike da Fase −1 com meta de GB/s antes de comprometer |
| R2 | Rollback/snapshot do estado GDN no MTP e no prefix cache sai errado ou lento | Alta | Alto | Spec dedicada; estudar o `gdn_capture.py` do MTPLX; teste de paridade de estado após aceitar/rejeitar |
| R3 | O encoder de chat e o parser de tool calls do Qwen4 (814 linhas de Python) são portados com divergências sutis, e o tool-calling/thinking quebra silenciosamente | Média | Alto | Golden tests byte a byte contra o Python, gerados automaticamente a partir de centenas de conversas |
| R4 | Instabilidade do Zig e IA gerando API de versões antigas | Alta | Médio | Fixar versão; vendorizar a std docs no contexto dos agentes; ou migrar para Rust |
| R5 | Loader incompatível com o formato de quantização oQ3e/oQ4e do oMLX | Média | Médio | Ler o formato no código do oMLX; começar com uma quantização affine 4-bit padrão do MLX |
| R6 | Exatidão do speculative "idêntica ao AR" vira teste flaky | Média | Médio | Definir tolerância e comparar distribuições; para greedy, comparar com o mesmo caminho de verify em batch 1 |
| R7 | Escopo inflado pelo Strata/Magnitude (session files, expert streaming, CPU pool) | Alta | Médio | Corte do FINAL (sugestão 6); só entra feature com ganho medido no harness |
| R8 | Benchmarks inválidos (bateria, processos concorrentes, contexto default enorme) | Média | Alto | Checklist pré-medição: na tomada, nenhum outro servidor de LLM, contexto fixo, warm-up |
| R9 | Licenças: código Apache 2.0 (MTPLX, oMLX, vllm-mlx) portado para um projeto MIT sem NOTICE | Média | Médio | Manter NOTICE e headers; registrar a origem de cada kernel portado no ADR do kernel |
| R10 | Cronograma de 12–16 semanas estoura e o projeto perde tração antes de superar o MTPLX | Alta | Médio | Marcos que entregam valor sozinhos (ex.: tokenizer/encoder como biblioteca, engine AR funcional) |

## 8. Recomendação final — próximo passo

1. Corrigir o ADR-001 e o ADR-002: remover as afirmações falsas, alinhar a Justificativa com a Decisão e corrigir a licença do MTPLX. Voltar o status para **Proposto**.
2. Fazer a **Fase −1** (1 semana): spike de GEMV 4-bit + dispatch Metal em Zig e em Rust contra o MLX, mais uma avaliação do mlx-c. Decidir o ADR-002 com esses números.
3. Escrever a **SPEC-002 "Estado híbrido (KV + GDN)"** e o **ASR de correção numérica** antes da TASK-001.
4. Construir o harness de paridade (referência: mlx-lm/MTPLX, dump de logits e golden tests do tokenizer/encoder) **antes** do forward pass.
5. Unificar as fases no PLANO e limpar o FINAL dos itens de CUDA.
