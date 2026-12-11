---
id: REV-2026-12-09-V3
title: "Validação do plano do inference engine — v3 (2026-12-09)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-09
---

# Validação do plano do inference engine — v3 (2026-12-09)

Revisão da versão corrigida de `PLANO_ENGINE.md`, `ADRs/001` e `ADRs/002`, `vision/{MVP,V1,FINAL}.md`, `PRD-001` a `PRD-004`, `SPEC-001`, `SPEC-002`, `ASR-001`, `ASR-002`, `TASK-000` e `TASK-001`, comparada com a v2 (`2026-12-09-validacao-plano-engine-v2.md`).

Fatos conferidos no disco nesta rodada. Os que **corrigem a própria v2** estão marcados com ⚠:
- **Checkpoint real em uso:** `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (`model_type = qwen4_moe_text`). Os checkpoints `oQ3e-mtp` e `oQ4e-mtp` citados na TASK-001 **não estão baixados**: no cache do HF só existe `refs/`.
- **Topologia** (`config.json` do pack):
  - 40 camadas no padrão `LLLF` × 10, ou seja, **exatamente 30 GDN e 10 QSA**;
  - hidden 2048, 16 cabeças de atenção, 2 cabeças KV, head_dim 256;
  - 256 experts, top-8, intermediate 512, expert compartilhado de 512;
  - `hc_count` 4;
  - `indexer_budget` 2048, `compress_ratio` 4, `indexer_head_dim` 128, 1 cabeça KV no indexer;
  - `mtp_num_hidden_layers` 1, `mtp_depth_max` 3;
  - mRoPE intercalado (`mrope_section` [11, 11, 10], `partial_rotary_factor` 0,25);
  - `max_position_embeddings` = **1.048.576** no config do pack.
- ⚠ **PLE só existe numa camada:** `ple_layer_ids = [2]` (one-indexed). Os tensores `layers.1.ple.*` são os únicos. A camada PLE tem **estado convolucional próprio** (`ple_conv_kernel_size` 4; o `make_cache` do MTPLX usa `ArraysCache(size=4)` nessa camada, contra `size=2` nas outras GDN).
- ⚠ **Tabela de n-gramas:** `ngram_vocab_size_base` = **10M** no pack (20M é o default do código). O arquivo `ngram-table.safetensors` ocupa **12,8 GB** (q4/g32) e é lido sob demanda.
- **Quantização mista:**
  - routed q4/g64;
  - **q8/g64** no expert compartilhado, no roteador (`mlp.gate`), nas projeções q/k/v/o, no `index_qk_proj`, no `out_proj` da GDN, no `embed_tokens` e no `lm_head`;
  - MTP q4/g32;
  - n-gram q4/g32.
- **Cache do QSA** (`QSACache`, `qwen4_exp.py:3149`) tem três partes:
  - o KV;
  - **chaves brutas do indexer em comprimento total** (`raw_keys`, 1 × 128 por token);
  - blocos agrupados (`pooled`, ÷4).

  O indexer seleciona os top `budget/ratio` blocos **completos** mais a cauda incompleta (`qwen4_exp.py:3384`). O próprio MTPLX já teve crash de rollback exatamente aqui (comentário do bug de 2026-08-27).
- ⚠ **A cabeça MTP tem uma `DecoderLayer` completa** (QSA + MoE + HC), com `QSACache` próprio (`make_mtp_cache`, `qwen4_exp.py:6968`). É mais um estado para fazer snapshot e rollback.
- ⚠ **O HF transformers tem `qwen4_moe`** (no venv do MTPLX), mas só o tronco: o docstring da `Qwen4ExpMTP` diz que nenhuma referência pública implementa a cabeça MTP. Em bf16 o modelo tem ~70 GB, o que **não cabe em 48 GB**.
- **Ruído de quantização do próprio pack** (`mtplx_runtime.json`, `kl_vs_bf16`): KL médio 0,045, p95 0,21, top-1 94,5% contra bf16. O status `exactness_baseline` é `pending_full_load`.
- **Encoder:** `SUPPORTED_REASONING_EFFORTS = (xhigh, high, low, off)`. O servidor do MTPLX **mapeia `medium` e `minimal` do cliente para `low`** e responde 400 para valores inválidos (`openai.py:39821`). Ele também aplica um teto de raciocínio por effort (`_AGENT_THINKING_BUDGET_BY_EFFORT`: low 1536 / high 6144 / xhigh 12288).
- **Medição real do MTPLX em agente** (`bench/livebench/REPORT_BY_EFFORT.md`, 144 runs):
  - 68–80 tok/s no servidor;
  - **pico de memória física de 40–44 GB**;
  - `e1_etl_pipeline` passa em **2/36 (5,6%)**;
  - `s2_kv_wal` passa em 32/36;
  - `xhigh` tem *menor* taxa de sucesso que `low` (52% × 73%), por timeouts.

---

## 1. Veredito geral

**Fase −1: APROVADA.** Pode começar agora.
**TASK-000: APROVADA COM RESSALVAS.** Pode começar em paralelo com a Fase −1 depois de fixar o checkpoint-alvo (R1).
**Fase 0: NÃO APROVADA.** Ainda faltam correções, mas elas são bem menores que as da v2.

A v3 resolveu a maior parte do que a v2 pediu. A estrutura está certa: a TASK-000 existe, o ASR-002 tem tolerâncias alcançáveis e referência existente, a SPEC-002 cobre os quatro componentes e os PRDs viraram experimentos. Sobram três tipos de problema:

1. **A lista "✅ corrigido" não corresponde ao disco.** A TASK-001 não foi atualizada: ainda pede `max abs err < 1e-3` contra o mlx-lm e "814 linhas", não cita QSA, PLE nem HC e chama o mlx-lm de "referência nº 1". O PLANO (critérios de sucesso, linhas 28–29), o MVP.md e o FINAL.md também conservam a tolerância antiga e o "+ Zig". O MVP.md ainda inclui "Multi-GPU". A afirmação de que o ADR-002 está "sem mudanças, já correto" não procede (seção 3).
2. **A SPEC-002 tem erros factuais novos.** Alguns deles vieram da própria v2: PLE em 40 camadas, n-gram de 20M, cache do indexer "comprimido 4×". Também faltam dois estados que precisam de rollback: o QSA da cabeça MTP e a convolução da PLE.
3. **O cronograma e os critérios de aceite não fecham com a evidência.** O "MVP = Fase 0" contradiz o MVP.md. Duas metas de aceite são inalcançáveis pelo próprio MTPLX: o PASS em `e1_etl_pipeline` e a memória < 36 GB.

---

## 2. Respostas às perguntas

### P1. As correções são suficientes para desbloquear a Fase 0?
**Não, mas o que falta é pequeno: ~1–2 dias de edição mais a TASK-000.** Para liberar a Fase 0:
- **R1 (bloqueante): fixar o checkpoint-alvo.** A paridade só faz sentido com **os mesmos pesos**. O pack do MTPLX (q4/g64 com q8 misto) e o oQ3e/oQ4e do oMLX são quantizações diferentes, e só o ruído de quantização já dá KL ≈ 0,045 contra bf16, 45× acima da tolerância do ASR-002. Recomendação: **alvo = `Qwen4-35B-A3B-MTPLX-Bare-Speed`**, que já está no disco e é o que a referência roda. O oQ3e fica para depois do V1. Atualize a TASK-001 (linha 44) e a nota do PLANO (linha 570).
- **R2 (bloqueante): corrigir a SPEC-002** com os fatos acima (seção 4.1).
- **R3 (bloqueante): atualizar de fato a TASK-001**, os critérios do PLANO, o MVP e o V1. São edições textuais (seção 3).
- **R4: a TASK-000 concluída é o gate de entrada da Fase 0**, como o próprio PLANO já diz. Hoje ela não tem estimativa. Estimo 1,5–3 semanas (seção 4.3).

### P2. Faltam ressalvas?
Sim. Estão nas seções 3 e 4. As de maior impacto:
- checkpoint-alvo indefinido (R1);
- SPEC-002 com PLE, n-gram e cache do indexer errados, sem o estado da cabeça MTP e sem a conv da PLE;
- referência secundária "HF bf16" que não cabe na máquina;
- critérios de aceite inalcançáveis pela própria referência (`e1` PASS, memória < 36 GB);
- SPEC-001 pedindo `rope_scaling` e `num_experts_per_token` por request, e rejeitando `medium` em vez de mapear;
- cronograma rotulado de forma incoerente com o MVP.md e o V1.md.

### P3. O plano está pronto para execução?
**A Fase −1 está.** A TASK-000 também, depois do R1. **A Fase 0 não.** Ajuste à Fase −1:
- O ADR-002 (linhas 57–66) ainda descreve outro spike: 1 semana, sem o braço mlx-c, com a regra "≥ 70% do MLX". O PLANO usa 1–1,5 semana, três braços e a regra "≤ 10% → produtividade". Unifique as duas descrições antes de rodar.
- A regra para **rota** ("do zero × mlx-c") não tem limiar. Ver P4.

### P4. A reordenação das fases está correta?
**Parcialmente.** O que melhorou: o MTP foi para depois do KV/estado e dos kernels, e a TASK-000 entrou antes da Fase 0. O que continua errado:
1. **A Fase 1 ("Harness + Paridade") duplica e contradiz o pré-requisito.** A TASK-000 é pré-requisito da Fase 0 (linha 256), mas aparece como item da Fase 1 (linha 279). Além disso, a Fase 0 já "mede paridade" (linha 275). Paridade não é uma fase posterior: é o **método da Fase 0**. Cada bloco (embed + PLE, GDN, QSA, MoE, HC, lm_head) só é dado por pronto quando passa no dump teacher-forced daquela camada. **Funda a Fase 1 dentro da Fase 0** e transforme os critérios do ASR-002 em gate de saída dela.
2. **A Fase 4 (kernels) não faz sentido na rota do zero.** Sem kernels de GDN, QSA, MoE q4/g64 e HC, não existe forward pass na Fase 0. As fases precisam ser **por rota**:
   - **mlx-c:** a Fase 0 usa ops do MLX, e a Fase 4 é "substituir ops por kernels fundidos" (`mlx_fast_metal_kernel`).
   - **do zero:** a Fase 0 inclui kernels corretos e lentos, e a Fase 4 é "otimizar kernels".
3. **O tool-calling (Fase 5) vem depois dos kernels (Fase 4), mas é critério do MVP.** O parser já sai do port do encoder na Fase 0, com golden tests. O end-to-end só precisa de geração funcionando. Mova para **antes** da Fase 4.
4. **A Fase 2 implementa `min_thinking_tokens`** e a Fase 3 implementa **quantização de KV**. As duas coisas contradizem outros documentos: o PLANO diz que os experimentos "não ocupam fase do engine" (linha 576), e o MVP.md exclui a quantização de KV. Tire as duas do caminho do MVP.
5. **As fases do MVP.md (0–5) e do V1.md (6–12) ainda têm numeração e conteúdo próprios.** Elas não batem com as do PLANO. Exemplos: "Fase 1 = Sampling" no MVP.md contra "Fase 1 = Harness" no PLANO; "Fase 7 = KV quantization" no V1.md contra "Fase 7 = Polimento" no PLANO. **Uma única numeração, no PLANO**, com os documentos de visão apontando para ela.

Ordem sugerida: −1 → TASK-000 (em paralelo com −1) → **0: forward + paridade + tokenizer/encoder + API** → 1: sampling/thinking (teto) → 2: tool-calling end-to-end → **gate do MVP** → 3: KV paginado + estado (GDN, conv, QSA, MTP-QSA) + prefix cache → 4: kernels → 5: MTP → **gate do V1** → 6: polimento. Os experimentos (PRDs 002–004) rodam no MTPLX, fora dessa sequência.

### P5. O cronograma por rota é realista?
**Os números absolutos são plausíveis, mas os rótulos estão errados e as fases não sustentam a tabela.**
- **"MVP (Fase 0)" está errado.** O MVP.md exige sampling, thinking, tool-calling end-to-end e `s2_kv_wal` PASS. Isso é Fases 0–5 do PLANO atual (ou 0–2 na ordem sugerida), não só a Fase 0.
- **"V1 (Fases 0–6)" também está errado.** O V1.md acrescenta quantização de KV, expert cache, tool-call recovery, session files, continuous batching e prefill otimizado. Nenhuma dessas entregas está nas Fases 0–6.
- **As estimativas por fase não mudam com a rota.** A Fase 0 tem 6–10 semanas nas duas rotas. Mesmo assim a tabela diz que o MVP leva 6–10 semanas pelo mlx-c e 10–16 do zero. A soma das fases (sem a TASK-000) é ~17–26 semanas até a Fase 6, mas a tabela diz 24–36 e 36–48. A tabela precisa ser derivada das fases, não estimada à parte.
- **Minha estimativa** (tempo integral, com IA, alvo = pack do MTPLX):

| Rota | Gate MVP (critérios do MVP.md) | Gate V1 do PLANO (MTP, ≥ MTPLX) | V1.md completo |
|---|---|---|---|
| mlx-c | 12–18 sem | 22–32 sem | +8–12 sem |
| Do zero | 20–30 sem | 40–56 sem | +8–12 sem |

- **"Meta firme ≥ MTPLX (110 tok/s)" precisa de definição de medição.** Os 110 tok/s são de microbench (warm, 256 tokens). Na carga real de agente, o MTPLX roda a 68–80 tok/s. Fixe o benchmark: `run_one.py`, warm, 256 tokens, contexto X, na tomada, servidor recém-iniciado. Além disso, na rota do zero, chamar de "firme" uma meta que a própria tabela classifica como "improvável" é contraditório. Na rota do zero, a meta firme do V1 deveria ser "≥ 0,8× MTPLX no mesmo benchmark".
- **Recomendação de rota:** a decisão "do zero × mlx-c" não depende de GB/s de GEMV. Ela depende de escopo: um modelo de referência com 7,6 mil linhas, 184 kernels e quatro tipos de estado. Assuma **mlx-c como padrão para chegar ao MVP**. A rota do zero só vale se o spike mostrar mlx-c inviável a partir de Rust ou Zig, por exemplo se faltar `metal_kernel` ou `gather_qmm` na API C, ou se o overhead de dispatch for maior que 2× o do Python/MLX. Escreva essa regra no PLANO e no ADR-001.

---

## 3. Resíduos: o que a lista "✅" diz e o que o disco mostra

| Item declarado | Status real | Onde |
|---|---|---|
| TASK-001 "atualizado com paridade numérica" | ❌ **não atualizado** | L9 "referência: mlx-lm/MTPLX"; L16 "814 linhas"; L17 forward sem QSA/PLE/HC; **L33 "max abs err < 1e-3 contra mlx-lm"**; L34 greedy idêntico por 256 tokens; L40 "MLX/MLX-LM: referência nº 1"; L44 checkpoint `oQ3e-mtp` (não baixado; ver R1) |
| ASR-002 "tolerâncias alcançáveis" | ✅ no ASR | ❌ PLANO L28–29 e MVP.md L11–12 ainda têm `1e-3` e "idêntico por 256" |
| MVP.md "linguagem corrigida" | ❌ | L43 "Metal (shaders) + **Zig**", L45 "API: **Zig** (httpz)"; L37 "Multi-GPU"; L22 forward "attention, MoE", sem GDN/QSA/PLE/HC; L24 só `enable_thinking`, sem `reasoning_effort` |
| FINAL.md "linguagem corrigida" e "CUDA removido" | ⚠ parcial | L33 "+ Zig", L35 "API: Zig (httpz)"; L22 "SSD → RAM → **VRAM**" |
| V1.md "frase sem sentido corrigida" | ❌ | L31, em "O que NÃO está na V1": "Metal shaders (MSL) + linguagem escolhida (sem otimizações avançadas)". Continua sem sentido: os shaders estão em todas as versões. Apague a linha |
| ADR-001 tokenizer 1.165 linhas | ✅ no ADR | ❌ PLANO L42, L72 e L313 ainda dizem "814 linhas"; ADR-001 L29 ainda diz "intercalado com full attention", sem QSA |
| ADR-002 "sem mudanças, já correto" | ❌ | L57–66: spike de 1 semana, **sem braço mlx-c, sem medida de dispatch**, regra "≥ 70% do MLX". Tudo isso contradiz o PLANO L244–254 |
| PLANO "Model (MLX)" e "Fluxo (Zig)" | ⚠ | L120 corrigido; **L231 "IA gera código (Zig)"** ficou |
| PLANO "13 kernels" | ❌ | L138 e L484 "13 kernels Metal", contra os 184 `metal_kernel` (L302 e L418) |
| PLANO Strata / CUDA | ❌ | L171–209 e L509–545 continuam com "Nossa abordagem: portar" para KV streaming RAM→VRAM, CPU pool, Multi-GPU e KV host registration. O FINAL.md L28 diz que isso foi removido por não se aplicar a UMA. O Strata segue "(a pesquisar)" (L561), e seus números (98,3%, "11k+ commits") não têm verificação |
| PLANO referências | ❌ | L420–421: a linha do llama.cpp está duplicada |
| PLANO "atenção densa" | ❌ **erro** | L397, PRD-004 L9 e L55 ("já é o padrão") e SPEC-001 L54 ("modelo já é densa"). Ver 4.2 |
| PLANO "output idêntico" | ⚠ | L238, L308 e L574, e V1.md L21: "output idêntico ao AR" sem qualificar. Use a redação do ASR-002 (bit-exato MTP × AR no mesmo caminho, greedy; para sampling, preservação de distribuição) |

**Sugestão:** antes de cada nova rodada de validação, rode um `grep` de resíduos como checagem automática. Este, por exemplo, achou todos os itens acima em um segundo:
`grep -rnE "Zig 0\.13|propriet|1e-3|idêntico por|814 linhas|mlx-lm|\+ Zig|API\*\*: Zig|VRAM|Multi-GPU|13 kernels|densa" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs,ASRs,tasks}`

---

## 4. Ressalvas novas

### 4.1 (Bloqueante) SPEC-002: fatos errados e estados faltando
| Afirmação na SPEC-002 | Fato (pack + `qwen4_exp.py`) | Ação |
|---|---|---|
| "~30 GDN / ~10 QSA" | Exatamente 30 e 10, padrão `LLLF`; QSA nos índices 3, 7, …, 39 (zero-based) | Tirar o "~" e listar os índices |
| PLE "40 camadas", "embeddings por camada" | **Uma camada só** (`ple_layer_ids=[2]`, tensores `layers.1.ple.*`), com `conv_weight`, `key_proj` e normas próprias | Reescrever a seção PLE |
| n-gram "20M entradas" | **10M** no pack; sidecar de **12,8 GB** q4/g32 | Corrigir. Especificar o I/O do sidecar: mmap ou `pread`, e se as páginas tocadas contam na memória medida |
| Seção PLE: "Quantização: q4/g64 (routed), q8/g64 (shared)" | Isso é quantização do MoE, no lugar errado. A tabela real é mista (ver o cabeçalho deste documento) | Criar a seção "Formato e quantização" com o mapa por tensor; o loader precisa de bits e group size por tensor |
| Cache do indexer "comprimido 4×" | `raw_keys` em **comprimento total** (1 × 128 por token) mais `pooled` (÷4); seleção de blocos completos mais cauda incompleta | Especificar os dois buffers e o rollback no meio de um bloco de 4 (onde o MTPLX já quebrou) |
| Estado GDN = 63 MB (só o recorrente) | Cada camada GDN também tem **estado de conv1d** (kernel 4); a camada PLE tem conv própria (`ArraysCache(size=4)`) | Incluir os estados conv no snapshot e no rollback |
| Rollback = "GDN + cache do indexer" | A **cabeça MTP tem a própria camada QSA + MoE + HC e o próprio `QSACache`** (`mtp_depth_max` 3, pesos q4/g32) | Adicionar a seção "Cabeça MTP": topologia, cache e rollback |
| Sem seção de MoE | Roteador q8, `norm_topk_prob`, expert compartilhado q8 com gate | Adicionar |
| Sem RoPE | mRoPE intercalado [11, 11, 10], rotary parcial 0,25, θ = 1e7. Em texto puro equivale a RoPE simples, mas o indexer tem RoPE próprio | Especificar. Declarar a visão (`model-vision.safetensors`, 0,9 GB) **fora de escopo** |
| Contexto nativo 262.144 + YaRN | O config do pack declara `max_position_embeddings` = 1.048.576 com `rope_type: default` | Conferir na fonte qual vale e registrar |
| KV ≈ 20 KB/token | 20 KB do KV + 2,5 KB de `raw_keys` + 0,6 KB de `pooled` + a camada da cabeça MTP ≈ **25 KB/token** (≈ 6,5 GB em 262K) | Corrigir também no PRD-004 e no FINAL |

### 4.2 (Alta) "Atenção densa" está errado em quatro lugares
O QSA **é** a atenção esparsa. Acima de `indexer_budget` (2048 tokens), cada query atende só `budget/ratio` = 512 blocos de 4 tokens mais a cauda. Em agente de código, praticamente todo prompt passa de 2K tokens (system prompt + tools), então **o modo normal de operação é esparso**. O "Removidos: ~~full context attention~~ (já é o padrão)" do PRD-004 está errado: atenção densa é exatamente a variante "denso" que o próprio PRD propõe testar. Corrija o PLANO L397, o PRD-004 L9 e L55 e a SPEC-001 L54 para "esparsa acima de 2048 tokens; densa abaixo".

### 4.3 (Alta) TASK-000: dependências, referência secundária e falta de estimativa
- **"Dependência: Fase −1 concluída (linguagem decidida)" é falsa.** O harness é Python sobre o MTPLX e gera artefatos neutros: dumps em safetensors e goldens em JSONL. Ele não depende da linguagem do engine. Rode em paralelo com a Fase −1. Isso tira de 1,5 a 3 semanas do caminho crítico.
- **O MTPLX não tem dump teacher-forced por camada** (`grep` não encontra nada). É preciso instrumentar o `qwen4_exp.py` com hooks na saída de cada bloco e nas entradas e saídas do HC. Esse é o grosso da task.
- **A referência secundária "HF bf16" não cabe em 48 GB** (~70 GB). Troque por: HF `qwen4_moe` **camada a camada**, com os pesos daquela camada desquantizados e a entrada capturada do dump. É viável e independe do MLX. O MTP não tem referência HF; vale só a aceitação mais o contrato de verify exato.
- **Golden de estado:** inclua conv da GDN, conv da PLE, `raw_keys`/`pooled` com rollback no meio de um bloco e o cache QSA da cabeça MTP (seção 4.1).
- **Inventário de ops:** hoje está na Fase 0 (L266), mas a v2 o pediu **antes de estimar**. Mova para a TASK-000 e use o resultado para refazer a estimativa da Fase 0.
- **Estimativa:** 1,5–3 semanas. Não há nenhuma hoje.

### 4.4 (Alta) Critérios de aceite inalcançáveis pela própria referência
- **`e1_etl_pipeline` PASS** (PLANO L25, V1, FINAL): o MTPLX passa em 2/36. **`s2_kv_wal` PASS com N ≥ 3:** o MTPLX passa em 32/36, então um gate binário com N = 3 falha por acaso em ~30% das vezes (1 − 0,89³). Substitua por **não inferioridade da taxa de sucesso** contra o MTPLX no mesmo build de harness, com N ≥ 12 por braço e margem δ definida (ex.: −15 pp). Use o `e1` como métrica informativa, não como gate.
- **Memória:** MVP < 36 GB, V1 < 34 GB, final < 32 GB. O ASR-001 diz que o MTPLX usa 26 GB, mas o LiveBench mostra **40–44 GB de pico físico** no MTPLX em carga de agente. Os pesos são ~21 GB, mais 0,6 GB do MTP e 12,8 GB de sidecar n-gram com acesso preguiçoso. Defina a medida: microbench ou agente, contexto, quantização do KV, se o page cache do sidecar conta e tamanho do session bank. Depois ajuste as metas para valores que o MTPLX atinge no mesmo protocolo.
- **ASR-001 é inconsistente consigo mesmo.** "Decode latency < 15 ms/token" equivale a ≥ 67 tok/s, o que contradiz o MVP ≥ 40 tok/s (25 ms). Prefill ≥ 500 tok/s e TTFT < 1 s não têm referência medida. Use `bench/prefill_ttft_results.json` do MTPLX como base.
- **tok/s:** diga explicitamente que os 110 tok/s do MTPLX são de microbench (ver P5).

### 4.5 (Alta) SPEC-001: semântica de API
- **L8 lista `num_experts_per_token`, `indexer_budget` e `rope_scaling` como campos de request**, contradizendo a L39 e o PRD-003 ("configuração de carga, não campo de request"). `rope_scaling` e `context_window_size` por request são **impossíveis** com prefix cache, porque o KV já guardado foi rotacionado com outras frequências. Mova os dois para configuração de carga. `"linear"` nem é suportado (o MTPLX só aceita `default` e `yarn` estático).
- **`medium` tem que ser mapeado, não omitido.** OpenCode e clientes OpenAI mandam `reasoning_effort: "medium"`. Copie o contrato do MTPLX: `medium`/`minimal` → `low`; valor inválido → **400**, não 500.
- **Aceite os campos padrão, não só o campo próprio `thinking`:** `reasoning_effort`, `chat_template_kwargs.enable_thinking`, `thinking_budget`, `reasoning.max_tokens` e `thinking.budget_tokens` (o MTPLX aceita todos em `_client_thinking_budget`). Defina a precedência quando mais de um vier no mesmo request.
- **Falta o formato da resposta:** `reasoning_content` em stream e não stream, `usage.completion_tokens_details.reasoning_tokens` (necessário para o critério "Thinking off = 0 reasoning tokens"), `finish_reason` com tool calls, e erros (400/422).
- `thinking_budget_mode` só se aplica ao mínimo. Renomeie para `min_thinking_mode`.
- A L18 junta os defaults de produção com a config de teste na mesma frase. Separe: os defaults são os do `mtplx_runtime.json` (temp 1,0, top_p 0,95, top_k 20, min_p 0), e a config de teste é um perfil do harness.

### 4.6 (Média) PRDs 002–004: experimentos sem eval executável
- **Não existe eval de matemática** no `bench/`. O que existe é evalplus (HumanEval+) e LiveBench. Escolha um conjunto (ex.: um subconjunto fixo de GSM8K ou MATH-500, com hash do subconjunto) e escreva o script **antes** da Fase −1, que é onde o PLANO coloca esses testes.
- **"Alucinações"** (PRD-004) não tem métrica, e a "suíte 3D" não existe. Sem métrica, o experimento não decide nada. Proposta: recuperação em contexto longo (needle/multi-needle a 32K–128K) ou QA sobre o próprio repositório com resposta verificável.
- **PRD-002:** a evidência local já é **contra** a hipótese do mínimo em agente: no LiveBench, `xhigh` (mais raciocínio) passou 52% e `low` passou 73%, por timeouts. Registre isso no PRD e restrinja o experimento do mínimo a tarefas offline. O teto, por sua vez, **já existe no MTPLX** (`_AGENT_THINKING_BUDGET_BY_EFFORT`): especifique o mecanismo de corte (injeção do token de fim de raciocínio ao atingir N) e reaproveite os valores. Os placeholders "eval X" e "Y%" continuam abertos.
- **PRD-004:** o critério "se sim → implementar como parâmetro de request" vale para `indexer_budget`, que é barato e não invalida o cache. Mas os números de 20% e 30% precisam de base (N, seeds, IC).
- **PRD-001 L28:** "min_p 0.1 → tokens com prob < 0.1 filtrados" está **errado**. O min_p é relativo: filtra p < 0,1 · p_max. O teste vai validar uma implementação errada.

### 4.7 (Baixa) Diversos
- V1.md L34 e FINAL.md L23 **confundem duas coisas**: a "n-gram table (PLE, sidecar)" é um **componente do modelo**, obrigatório desde o MVP, e a "n-gram table" do Strata é **drafting especulativo**. Renomeie a segunda para "n-gram drafting / prompt lookup".
- PLANO L391: "−20–25% tok/s em AR (−25% de tok/s total)". A frase entre parênteses é redundante e confusa.
- ADR-001 L43: "Zig puro do zero: 12–16 semanas" contradiz a tabela de cronograma.
- O `exactness_baseline` do pack está `pending_full_load`. Antes de usar o MTPLX como referência de paridade, rode a verificação de exatidão MTP × AR do próprio MTPLX nesse pack e anexe o resultado à TASK-000.

---

## 5. Próximos passos (ordem)

1. **Começar a Fase −1 agora**, depois de unificar a descrição do spike no ADR-002 com a do PLANO e escrever a regra de rota (P5).
2. **Fixar o checkpoint-alvo** (R1: pack MTPLX Bare-Speed) e **começar a TASK-000 em paralelo**, com as correções da seção 4.3 e o inventário de ops dentro dela.
3. **Limpar os resíduos** da seção 3 (TASK-001, critérios do PLANO, MVP, V1, FINAL, ADR-002), rodando o `grep` como checagem.
4. **Corrigir a SPEC-002** (4.1) e a redação sobre "atenção densa" (4.2).
5. **Reescrever os critérios de aceite** (4.4) com não inferioridade estatística e um protocolo de memória e tok/s definido; corrigir a SPEC-001 (4.5).
6. **Refazer as fases e o cronograma por rota** (P4/P5), derivando a tabela da soma das fases e usando o resultado do inventário de ops.
7. **Liberar a Fase 0** quando os passos 2–6 estiverem concluídos e a TASK-000 passar nos próprios critérios de aceite.
