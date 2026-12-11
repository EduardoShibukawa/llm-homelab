---
id: REV-2026-12-09-V4
title: "Validação do plano do inference engine — v4 (2026-12-09)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-09
---

# Validação do plano do inference engine — v4 (2026-12-09)

Revisão da v4 de `PLANO_ENGINE.md`, `ADRs/001` e `ADRs/002`, `vision/{MVP,V1,FINAL}.md`, `PRD-001` a `PRD-004`, `SPEC-001`, `SPEC-002`, `ASR-001`, `ASR-002`, `TASK-000` e `TASK-001`, comparada com a v3 (`2026-12-09-validacao-plano-engine-v3.md`).

Fatos conferidos no disco nesta rodada. Os que **corrigem a própria v3** estão marcados com ⚠:
- **Pesos do pack:** 5 shards somam 21,1 GB; `mtp.safetensors` 0,57 GB; `ngram-table.safetensors` 12,8 GB; `model-vision.safetensors` 0,89 GB. O mapa de quantização por tensor do `config.json` confirma a tabela da SPEC-002 (q8/g64 em `lm_head`, `embed_tokens`, `out_proj` da GDN, `mlp.gate`, expert compartilhado e o gate dele, q/k/v/o e `index_qk_proj`; o resto q4/g64).
- ⚠ **O estado da camada PLE tem duas partes, não uma** (`qwen4_exp.py:6256`, docstring do `PLELayer`): `state_idx 2` = estado conv e `state_idx 3` = **ids de contexto dos n-gramas** (histórico de tokens). A conv da PLE é **dilatada** (`conv_dilation = ngram_size = 3`), então o estado guarda `(4 − 1) × 3 = 9` posições, não 3. A PLE roda **dentro da camada GDN 1**, antes das hyper-connections. Por isso o cache dela é `ArraysCache(size=4)`: GDN conv + GDN recorrente + PLE conv + histórico de n-gramas (`qwen4_exp.py:6970–6980`). A v3 só citou a conv. O histórico de n-gramas também precisa de snapshot e rollback.
- **Invariante do `QSACache`** (`qwen4_exp.py:3130–3160` e `3328–3370`): `raw_keys` e `pooled` são **buffers posicionais indexados por `kv.offset`**, não logs só de append. O `trim` não mexe em `raw_keys`, porque a próxima escrita sobrescreve as mesmas posições. Ele faz `pooled_len = min(pooled_len, offset // ratio)`. O crash de 2026-08-27 aconteceu justamente com streams só de append, que saíram de sincronia com o KV. O setter de `state` também recalcula `pooled_len` a partir do KV restaurado, por causa de um segundo bug: o restore de sub-prefixo herdava o `pooled` do doador.
- ⚠ **O `run_one.py` não é microbench.** Ele recebe `harness task` e roda uma tarefa de agente (contexto padrão 86.016). O `trace_avg_decode_tps` vem do `mtplx trace record` (`mtplx_trace.py:31`, `:187`), ou seja, **só existe para o MTPLX**. Não há "run_one.py, warm, 256 tokens".
- ⚠ **O grader do `e1` mudou depois do relatório de 144 runs** (`REPORT_BY_EFFORT.md:166`: timestamp aceita `Z` ou `+00:00`). Dez das falhas do `e1` eram desse formato. O 2/36 é um baseline vencido.
- `mtplx_runtime.json`: `mtp_depth_max` 3, `exactness_baseline` continua `pending_full_load`.

---

## 1. Veredito geral

**Fase −1: APROVADA.** Ressalva: os itens 6 e 7 do spike (top-k 8×16 e `indexer_budget` no MTPLX) não podem ser executados, porque não existe eval de matemática nem métrica de "alucinação" (seção 4.6). Tire esses dois itens do critério de saída do spike.
**TASK-000: APROVADA.** O checkpoint-alvo está fixado e pode começar agora, com os ajustes da seção 4.3, que não bloqueiam o início.
**Fase 0: AINDA NÃO, mas a pendência saiu do caminho crítico.** Faltam cerca de 1 dia de edição e a TASK-000 concluída. A TASK-000 leva 1,5–3 semanas e já é o gate de entrada da Fase 0, então as correções de texto cabem dentro desse prazo. Proposta: a **Fase 0 libera automaticamente** quando a TASK-000 passar nos próprios critérios e os bloqueantes B1–B5 abaixo estiverem fechados. Não precisa de nova rodada de validação completa. Basta o `grep` da seção 3 voltar vazio e alguém conferir B1–B5.

A v4 acertou o que mais importava: fases reordenadas e fundidas com a paridade, SPEC-002 reescrita com quantização, MTP e QSA corretos, SPEC-001 com mapeamento de `medium` e campos padrão, TASK-000 independente da linguagem e ADR-002 unificado. Sobram dois tipos de problema:

1. **A lista "✅" continua maior que o disco.** Os itens 4 (resíduos), 5 ("densa"), 6 (critérios) e 10 (cronograma "derivado") estão parciais. O PLANO ainda diz que a TASK-001 usa `oQ3e-mtp` (L581), justamente o que o item 1 diz ter resolvido. A seção 3 lista tudo.
2. **Três falhas novas em critérios que o próprio plano trata como gate.** O protocolo de tok/s não existe para o nosso engine (B1). A não inferioridade com N ≥ 12 que **a v3 sugeriu** reprova por acaso um engine equivalente em ~2/3 das vezes (B2). O estado da PLE está incompleto (B4).

### Bloqueantes para liberar a Fase 0
| # | Problema | Correção |
|---|---|---|
| **B1** | O "microbench run_one.py, warm, 256 tok" (PLANO L21 e L348, ASR-001 L29) não existe. O tok/s do LiveBench vem do trace do MTPLX, que o nosso engine não emite. Hoje nenhum gate de tok/s (MVP ≥ 40, V1 ≥ MTPLX) é mensurável. | Na TASK-000, escrever um `bench/decode_bench.py` neutro de engine: cliente OpenAI com SSE e tempo medido no cliente (TTFT e tok/s de decode = tokens/(t_último − t_primeiro)). Parâmetros fixos: prompt fixo de ~1K tokens, 256 tokens gerados, `temperature 0`, thinking off, 1 descarte e 5 medidas, servidor recém-iniciado, na tomada. Rodar no MTPLX para obter o número de referência, que **substitui o "110"**. Para o tok/s em agente, o engine expõe `usage` + timings por request, ou o harness mede pelo SSE. |
| **B2** | O gate de taxa de sucesso não tem poder estatístico. Com p ≈ 0,89 (s2: 32/36), δ = −15 pp e N = 12 por braço, um engine **igual** ao MTPLX passa no teste unilateral (α = 0,05) só **32%** das vezes. Com N = 36, 65%. **A sugestão da v3 ("N ≥ 12") estava errada.** Além disso, PLANO L24–25, MVP.md L14, V1.md L13–14 e FINAL.md L13–14 continuam com "PASS" binário e N ≥ 3. | Para 80% de poder: **N ≈ 55 por braço com δ = −15 pp, ou N ≈ 31 com δ = −20 pp**. Recomendo δ = −20 pp e N = 36 por braço (85% de poder): o MTPLX já roda 36 por suíte e cada braço leva uma noite. Usar intervalo de Newcombe/Wilson para a diferença. Os dois braços rodam no **mesmo build de harness e grader**, então o MTPLX precisa ser medido de novo, porque o grader do `e1` mudou. O `e1` fica como métrica informativa. Aplicar o mesmo texto em PLANO, MVP, V1, FINAL, SPEC-001 L78 e TASK-001. Unificar o N do tool-calling end-to-end (hoje 50 no PLANO L27 e 12 na SPEC-001). |
| **B3** | As metas de memória não mudaram (MVP < 36, V1 < 34, final < 32 GB), mas o MTPLX tem pico de 40–44 GB em agente. O ASR-001 continua com "MTPLX 26 GB". A SPEC-001 L46 põe como **contexto padrão 1.048.576**, o que dá ~27 GB só de KV + indexer a 25,5 KB/token. É a mesma armadilha do contexto padrão de 262K do Ollama, que já invalidou benchmarks nesta máquina. | Contexto padrão do engine = **86.016** (o mesmo do `run_one.py`) ou 131.072, configurável na carga. Protocolo de memória: `peak_phys_gb` do processo no `decode_bench` e no `s2` com o contexto padrão; page cache do sidecar n-gram medido à parte (RSS × footprint). Metas = valor do MTPLX no mesmo protocolo, depois desse valor −2 GB (V1) e −4 GB (final). |
| **B4** | SPEC-002, ASR-002 e TASK-000: o estado da PLE está incompleto (falta o histórico de n-gramas e a dilatação 3 da conv). A invariante posicional do `QSACache` não está escrita. A tabela "Camadas" soma 41, porque lista a PLE como camada à parte. | Ver seção 4.1. |
| **B5** | Contradições internas no PLANO e nos documentos de visão sobre o checkpoint, o modelo, as fases e a meta firme. | Ver seção 3. É edição de texto. |

---

## 2. Respostas às perguntas

### P1. As correções são suficientes para desbloquear a Fase 0?
**Ainda não. Faltam B1–B5, cerca de 1 dia de edição mais o `decode_bench`, que entra na TASK-000.** Nada disso atrasa o projeto: a Fase 0 já depende da TASK-000, e a TASK-000 pode começar hoje. Se B1–B5 forem feitos durante a TASK-000, a Fase 0 começa no mesmo dia em que a TASK-000 terminar.

### P2. Faltam ressalvas?
Sim. Em ordem de impacto:
1. B1–B5 acima.
2. **Reuso de prefixo entre turnos fora do caminho do MVP** (seção 4.2). É o maior risco de escopo que sobrou.
3. Critérios mal posicionados na TASK-001: não inferioridade em agente e ≥ 40 tok/s na Fase 0 (seção 4.4).
4. ASR-001 ainda inconsistente (15 ms/token contra MVP ≥ 40 tok/s; prefill e TTFT sem referência).
5. PRDs 002–004 ainda sem eval executável (seção 4.6). A v3 pediu isso e nada mudou.

### P3. O plano está pronto para execução?
**Fase −1 e TASK-000: sim, podem começar hoje.** Na Fase −1, tirem os itens 6 e 7 do critério de saída, ou escrevam o eval de matemática antes. **Fase 0: ainda não** (P1).

### P4. A reordenação das fases está correta?
**No PLANO, sim.** A ordem −1 ∥ TASK-000 → 0 (forward + paridade + tokenizer/encoder + API) → 1 sampling/thinking → 2 tool-calling → gate MVP → 3 estado/prefix → 4 kernels → 5 MTP → gate V1 → 6 polimento é a que a v3 sugeriu. O texto por rota da Fase 4 também está correto. Sobram cinco ajustes:
1. **MVP.md L51–58 e V1.md L38–46 continuam com numeração e conteúdo próprios.** Exemplos: "Fase 2 = API & Streaming" e "Fase 3 = KV Cache" no MVP.md; "Fase 6 = MTP" e "Fase 7 = KV quantization" no V1.md. A v3 pediu uma numeração única. Troquem essas seções por "ver PLANO, Fases 0–2" e "ver PLANO, Fases 3–5 + lista de extras do V1".
2. **O MVP.md L28 promete "KV cache básico (paged)"**, mas o KV paginado está na Fase 3, depois do gate do MVP. Decidam um dos dois. A decisão depende da seção 4.2.
3. **O tool-call recovery** está na Fase 2 (caminho do MVP) e também no V1.md L24 como funcionalidade do V1. Além disso, os números do Strata (98,3%) não foram verificados. Recomendo tirar do MVP: o gate do MVP é não inferioridade contra o MTPLX, e o MTPLX não tem esse recurso.
4. **O parser de tool calls aparece duas vezes**: no port do encoder (Fase 0; o ASR-002 L30 diz que os goldens do encoder incluem o parser) e na Fase 2 L291. A Fase 2 é só end-to-end.
5. **A Fase 5 diz "depth 2"** (L319, também em L133, L429 e L497), mas o pack declara `mtp_depth_max` 3. Confiram qual profundidade o perfil `turbo` usa e escrevam "profundidade d (padrão X, máximo 3)".

### P5. O cronograma por rota é realista?
**Os números da tabela são plausíveis, mas não foram derivados das fases.** O item 10 da lista "✅" não procede: a tabela é cópia literal da estimativa da v3, e as fases continuam com a mesma duração nas duas rotas.
- **Soma das fases (rota mlx-c):** caminho crítico até o MVP = máx(Fase −1 1–1,5; TASK-000 1,5–3) + Fase 0 6–10 + Fase 1 1 + Fase 2 1–2 = **9,5–16 sem**, contra 12–18 na tabela. Até o gate V1, + Fase 3 2–3 + Fase 4 3–4 + Fase 5 2–3 = **16,5–26 sem**, contra 22–32 na tabela. A diferença pode ser margem de risco, mas então ela tem que estar escrita como tal.
- **Rota do zero:** nada nas fases justifica 20–30 e 40–56. Nessa rota a Fase 0 inclui escrever todos os kernels (GDN, QSA, MoE q4/g64 com q8 misto, HC, PLE com n-gram). Dêem à Fase 0 e à Fase 4 durações **por rota** (minha estimativa para a Fase 0 do zero é 14–22 sem) e marquem a Fase 0 como **provisória até o inventário de ops** da TASK-000.
- **Risco que muda o cronograma:** se o reuso de prefixo entrar no MVP (seção 4.2), são +1 a +3 semanas antes do gate do MVP.
- **Duplicata contraditória:** PLANO L348 e L352 repetem a nota. A L352 diz "meta firme ≥ MTPLX (110 tok/s)", e esse 110 é exatamente o número sem protocolo que B1 substitui. A L348 diz que a meta da rota do zero "deveria ser" 0,8×. Isso é texto da revisão, não decisão. Escrevam a decisão. Apaguem a L352.
- **Conclusão:** na rota mlx-c, 12–18 semanas até o MVP e 22–32 até o V1 em tempo integral continuam sendo a minha estimativa, com o risco da seção 4.2 por cima. Na rota do zero, a tabela só fica defensável depois do inventário de ops.

---

## 3. Resíduos: o que a lista "✅" diz e o que o disco mostra

| Item declarado | Status real | Onde |
|---|---|---|
| 1. Checkpoint-alvo fixado | ⚠ TASK-000/001 ok | ❌ PLANO L581: "Formato oQ3e/oQ4e: loader precisa suportar (TASK-001 aponta para checkpoint `oQ3e-mtp`)". Apagar, ou trocar por "oQ3e/oQ4e: depois do V1" |
| 2. Fatos do modelo corrigidos | ✅ SPEC-002 | ❌ PLANO L82–88 conserva o texto antigo: "cache do indexer comprimido 4×", "embeddings por camada + 20M entradas", rollback = "GDN + cache do indexer" (sem PLE nem cabeça MTP). Substituir por um resumo de 5 linhas que aponte para a SPEC-002 |
| 4. Resíduos limpos | ⚠ parcial | PLANO: L314 "output idêntico"; L431–432 llama.cpp duplicado; L198–204, L531, L538, L554 CPU pool e KV host registration ainda "portar" ou listados; L521 e ADR-001 L10 "11k+ commits" sem verificação; L572 Strata "(a pesquisar)"; L578 "110 tok/s" sem protocolo; L402 parêntese redundante "(−25% de tok/s total)"; L355–377 lista `ADRs/002-sampling-controls.md`, mas o ADR-002 real é linguagem. MVP.md L39 ainda cita "Multi-GPU" (apagar a linha). MVP.md L49 e FINAL.md L35 "httpz" (biblioteca Zig) como se fosse neutro |
| 5. "Atenção densa" corrigida | ✅ | — |
| 6. Critérios de aceite reescritos | ⚠ só SPEC-001 e TASK-001 | PLANO L24–25, MVP L14, V1 L13–14, FINAL L13–14 ainda com PASS binário e N ≥ 3. Ver B2 |
| 8. PRDs corrigidos | ⚠ parcial | PRD-001 ✅. PRD-002 mantém "eval X", "Y%" e eval de matemática inexistente; o mecanismo de corte do teto não está especificado; o default "null" diverge do MTPLX, que aplica teto por effort (1536/6144/12288). PRD-004 L27–29 continua com 20 KB/token e ~21 GB em 1M (correto: ~25,5 KB e ~27 GB); "3D" e "alucinações" sem métrica |
| 10. Cronograma derivado das fases | ❌ | Ver P5 |
| 11. TASK-000 corrigida | ⚠ | Ver 4.3: inventário de ops, exatidão e estimativa estão em "Referências", não em sub-tarefas e critérios; numeração "2." repetida; goldens de estado sem conv, PLE e cabeça MTP (o PLANO L260 tem, a TASK-000 não) |
| 13. ADR-001 corrigido | ⚠ | L38 "1 semana de spike" (é 1–1,5). L43 "Zig puro do zero: 12–16 semanas" contradiz a tabela (v3 4.7). A **regra de rota** pedida na v3 para o ADR-001 só está no ADR-002. L24–25 rollback "de estado GDN" só |
| ASR-002 | ⚠ não estava na lista | L6 ainda diz "Secundária: HF transformers com modelo em bf16" (~70 GB, não cabe). A TASK-000 já corrigiu; copiar a redação. L33–39 sem conv da GDN, sem PLE e sem cabeça MTP. L42 "output idêntico ao AR (tolerância definida acima)" contradiz L22 ("bit-exato MTP × AR no mesmo caminho") |
| ASR-001 | ❌ não estava na lista | Só o MVP mudou. Continuam: 15 ms/token (≥ 67 tok/s) contra MVP ≥ 40; prefill ≥ 500 tok/s e TTFT < 1 s sem referência. ⚠ A v3 citou `bench/prefill_ttft_results.json` do MTPLX, mas esse arquivo não existe. Meçam o MTPLX no `decode_bench` de B1 com prompts de 1K, 8K e 32K tokens; memória 26 GB do MTPLX; método de medição inexistente (B1) |
| V1.md / FINAL.md | ⚠ | V1 L21 "output idêntico ao AR"; V1 L10–11 ≥ 110/90 "LiveBench tok_s", que o MTPLX não atinge em agente (68–80). V1 L34 e FINAL L23 ainda confundem a n-gram table da PLE (componente obrigatório do modelo) com n-gram drafting (v3 4.7). FINAL L25 "~21 GB em 1M" (é ~27 GB) |

**`grep` de resíduos para rodar antes da próxima validação** (hoje retorna os itens acima):
```
grep -rnE "oQ3e|20M|21 GB|20 KB|comprimido 4|output idêntico|N ≥ 3 runs|\| PASS|110 tok|26 GB|15ms|CPU pool|host registration|11k|httpz|Multi-GPU|modelo em bf16|eval X|Y%|depth 2|run_one.py tok_s" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks}
```

---

## 4. Ressalvas

### 4.1 (Bloqueante, B4) SPEC-002: estado da PLE e invariante do QSA
| Afirmação na SPEC-002 | Fato | Ação |
|---|---|---|
| "Estado PLE: conv própria" (L52–57) | O cache da camada 1 tem **4 slots**: GDN conv, GDN recorrente, **PLE conv dilatada (9 posições)** e **histórico de ids de n-gramas** (`qwen4_exp.py:6256`) | Listar os 4 slots e as formas deles. Snapshot, restore e rollback precisam cobrir o histórico de n-gramas: depois de um rollback de k tokens, ele precisa voltar a conter os ids certos, senão o lookup da tabela usa os tokens rejeitados |
| Tabela "Camadas" com PLE como linha à parte (L29) | A PLE é um módulo **dentro** da camada GDN 1, antes do HC | Trocar por uma nota na linha da GDN, para a tabela não somar 41 |
| Rollback "no meio de um bloco de 4" só como critério (L42, L149) | A invariante que resolve isso está no código: buffers posicionais indexados por `kv.offset`; `trim` só ajusta `pooled_len = min(pooled_len, offset // ratio)`; a cauda incompleta não é agrupada; restore recalcula `pooled_len` a partir do KV | Escrever a invariante como requisito, com as duas falhas históricas (append-only e restore de sub-prefixo) como casos de teste obrigatórios |
| PLE "lookup de n-gramas" (L131) | `ngram_size` 3, `heads_per_ngram` 8, `split_ngram_parts` 128, hash por multiplicadores (`_build_layer_multipliers`, L5261) | Especificar o hash e o layout dos heads. É requisito de paridade bit a bit do lookup |
| "Páginas tocadas contam na memória medida? (definir)" (L73) | Continua em aberto | Decidir junto com B3 |
| HC: só "4 fluxos residuais" | `hc_lowrank` 256; o HC tem pesos e parâmetros próprios | Pelo menos a fórmula do HC e a lista de tensores, ou um ponteiro explícito para a função de referência no `qwen4_exp.py` |

A TASK-000 (goldens) e o ASR-002 (seção "Estado") precisam da mesma lista de estados: GDN recorrente, GDN conv, PLE conv, histórico de n-gramas da PLE, QSA (KV + `raw_keys` + `pooled`) e QSA da cabeça MTP.

### 4.2 (Alta) Reuso de prefixo entre turnos está fora do caminho do MVP
Sem prefix cache (Fase 3, depois do gate do MVP), o engine refaz o prefill do histórico inteiro a cada turno do agente. As sessões do LiveBench chegam a dezenas de milhares de tokens. Com prefill de 500–1000 tok/s, são dezenas de segundos por turno. O `REPORT_BY_EFFORT.md` mostra que as falhas do `s2` no MTPLX já são **por tempo**, e o MTPLX tem session bank. Um MVP sem reuso provavelmente reprova na não inferioridade do `s2` pelo mesmo motivo. O custo do reuso depende de um fato que ainda falta medir. O `encoding_qwen4.py` preserva o raciocínio por padrão (`preserve_thinking=True`). Se o cliente (pi/OpenCode) reenviar o `reasoning_content`, cada prompt **estende** o anterior, e basta manter o estado da sessão (append-only, sem snapshot). Se o cliente não reenviar, o prompt diverge do cache no último turno do assistente, e é preciso voltar a um snapshot de GDN + PLE (incluindo o histórico de n-gramas) + QSA na fronteira do turno.
**Decidir com dois experimentos baratos antes do fim da Fase 0:**
1. Logar os prompts tokenizados de uma sessão do `s2` e medir o prefixo comum entre turnos consecutivos.
2. Rodar o `s2` no MTPLX com o reuso de cache desligado (se houver flag) e com o timeout do harness.

Se a taxa cair além de δ, o reuso entra no caminho do MVP: +1 sem na variante append-only, +2–3 sem na variante com snapshot. Nesse caso o MVP.md L28 passa a valer.

### 4.3 (Média) TASK-000: ajustes que não bloqueiam o início
- Mover para **sub-tarefas e critérios de aceite** o que está em "Referências" (L45–47): inventário de ops (com saída = tabela op → forma → dtype → kernel MTPLX, e a re-estimativa da Fase 0 por rota), verificação de `exactness_baseline` e estimativa. Corrigir a numeração (dois "2.").
- Adicionar o `decode_bench.py` neutro de engine (B1) e a medição de referência do MTPLX nele.
- **Calibrar as tolerâncias antes de usá-las:** comparar o MTPLX com fusões ligadas contra o MTPLX com fusões desligadas no mesmo pack. Se esse KL já passar de 1e-3, a tolerância do ASR-002 não é alcançável pelo próprio MTPLX e precisa subir. "Flags `MTPLX_*=0`" não é um mecanismo: há dezenas de flags com defaults diferentes. Listar no checklist as flags exatas que desligam as fusões (por exemplo `MTPLX_FUSED_QSA_QKV`, `MTPLX_QWEN4_VERIFY_GLUE`, `MTPLX_QWEN4EXP_COMPILE`…) e verificar que o MTPLX é determinístico run a run com elas.
- **Orçamento de disco dos dumps:** resíduo HC (4 × 2048) em bf16 é 16 KB por token por camada, ~0,65 MB/token nas 40 camadas, ~1,3 MB com as saídas de bloco. 100 conversas de 2K tokens dariam ~260 GB. Fixar algo como 16 prompts × 512 tokens (~11 GB) e guardar o resto só como logits.
- Critério "Dump de logits por camada" → "dump de **ativações** por bloco + logits finais".

### 4.4 (Média) TASK-001: critérios no lugar errado
- **L38, não inferioridade de taxa de sucesso:** exige thinking, tool-calling end-to-end e o tempo por turno do MVP (Fases 1–2 e seção 4.2). Isso é critério do **gate do MVP**, não da Fase 0. Na Fase 0, troquem por "end-to-end de uma conversa com tool call por `curl` funciona".
- **L30, tok/s ≥ 40:** na rota do zero a Fase 0 usa "kernels corretos e lentos" (PLANO L272), então esse critério contradiz a definição da fase. Na Fase 0, **medir e registrar** no `decode_bench`. O ≥ 40 é gate do MVP.
- Adicionar a especificação de I/O do sidecar n-gram (mmap × `pread`, prefetch) como sub-tarefa, porque o loader da Fase 0 depende dela (`MTPLX_NGRAM_HOT_MB` e `MTPLX_NGRAM_PREFETCH` mostram que o MTPLX trata isso como parâmetro de desempenho).

### 4.5 (Média) SPEC-001
- Falta a precedência entre `thinking`, `reasoning_effort` e `chat_template_kwargs.enable_thinking` quando vêm em conflito (ex.: `reasoning_effort: "high"` + `enable_thinking: false`). Copiem a ordem do MTPLX.
- `rope_scaling: "none" | "yarn"` (L45) e "apenas default e yarn" no mesmo item. Usem um nome só.
- Faltam `finish_reason` (`stop`, `length`, `tool_calls`), `usage` em stream (`stream_options.include_usage`) e o formato incremental de `delta.tool_calls` (`index`, `id`, `function.arguments` em pedaços). O OpenCode depende disso.
- O `indexer_budget` aparece como "perfil de carga" (L49–51), mas o PRD-004 L47 diz "implementar como parâmetro de request". Por request é seguro: a seleção é por query e não invalida o cache. Escolham um e alinhem os dois documentos.

### 4.6 (Média) PRDs 002–004 continuam sem eval executável
Nada mudou desde a v3 4.6:
- Não há eval de matemática no `bench/`.
- "Alucinações" e "3D" não têm métrica.
- O PRD-002 tem "eval X" e "Y%".
- Os critérios "≥ 5 pontos", "≥ 20%" e "≥ 30%" com N ≥ 3 seeds não têm intervalo de confiança.

Enquanto isso não existir, os itens 6 e 7 da Fase −1 não podem ser executados. Tirem esses dois itens do critério de saída do spike e façam os experimentos depois, quando o eval existir. Isso não atrasa nada: o PLANO L587 diz que eles não ocupam fase do engine.

### 4.7 (Baixa)
- ASR-002 L44 "Definir tolerância para divergência por ordem de redução": como o bit-exato é no mesmo caminho, não há divergência a tolerar. Apaguem a linha, ou expliquem qual caminho diferente ela cobre (por exemplo, verify em lote contra AR de 1 token).
- O PRD-002 L13 tem default `null` para o teto. No servidor, o MTPLX aplica teto por effort. Para a comparação de não inferioridade, o engine precisa do **mesmo** teto padrão, ou o braço MTPLX roda sem ele.
- O FINAL.md L22 fala em "Expert streaming SSD → RAM → GPU". Em UMA, RAM e GPU são a mesma memória: o correto é "SSD → memória unificada".

---

## 5. Próximos passos (ordem)

1. **Hoje:** começar a Fase −1, sem os itens 6 e 7 no critério de saída, e a TASK-000, com os ajustes da seção 4.3.
2. **Durante a TASK-000 (~1 dia de edição):** fechar B2, B3 e B5 (seções 3 e 4.4), B4 (seção 4.1) e a SPEC-001 (4.5). Rodar o `grep` da seção 3 até voltar vazio.
3. **Dentro da TASK-000:** entregar o `decode_bench.py` (B1) e medir o MTPLX nele. Medir o MTPLX de novo no `s2`/`e1` com N = 36 e o grader atual. Rodar o experimento de reuso de prefixo (4.2). Fazer o inventário de ops e, com ele, a re-estimativa da Fase 0 por rota.
4. **Liberar a Fase 0** quando a TASK-000 passar nos critérios dela e o passo 2 estiver concluído. Não precisa de nova rodada de validação completa.
5. **Até o fim da Fase 0:** decidir se o reuso de prefixo entra no MVP (4.2) e refazer a tabela do cronograma a partir das fases.
