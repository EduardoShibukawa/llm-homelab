---
id: REV-2026-12-10-V5
title: "Validação do plano do inference engine — v5 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v5 (2026-12-10)

Revisão dos 16 documentos (`PLANO_ENGINE.md`, `ADRs/001–002`, `vision/{MVP,V1,FINAL}.md`, `PRD-001` a `PRD-004`, `SPEC-001`, `SPEC-002`, `ASR-001`, `ASR-002`, `TASK-000`, `TASK-001`) contra a v4 (`2026-12-09-validacao-plano-engine-v4.md`).

Fatos conferidos no disco nesta rodada:
- **Só a camada da PLE tem 4 slots de cache.** `make_cache` (`qwen4_exp.py:6970–6980`) cria `ArraysCache(size=4)` apenas para a camada GDN que contém `ple` e `ArraysCache(size=2)` para as outras 29. `ple_layer_ids = [2]` no `config.json` é one-indexed (`qwen4_exp.py:125`, `:171–173`), então a PLE está no índice 1 (0-based).
- **Formas do estado da PLE:** a conv da PLE opera na largura do HC (`hc_hidden = 4 × 2048 = 8192` canais), então o estado é `(B, 9, 8192)` (`qwen4_exp.py:6275–6290`). O histórico de n-gramas guarda os últimos `ngram_size − 1 = 2` ids (`context_len`, `qwen4_exp.py:5858`).
- **Profundidade do MTP:** o padrão do CLI e do servidor é 3 (`cli.py:3922`, `server/openai.py:38141`), limitado por `mtp_depth_max = 3` do pack. O `tuning.json` local com "depth 3 wins" é do Qwen3.8-27B, não do Qwen4.
- **Precedência de thinking no MTPLX** (`server/openai.py:39780–39800`): `enable_thinking` no topo do request vence `chat_template_kwargs.enable_thinking`, que vence o padrão do servidor. `reasoning_effort` só é lido se o thinking estiver ligado (`_reasoning_effort_for_state` retorna `None` caso contrário). Não existe campo string `thinking: "off"|"low"|…` na rota OpenAI: `thinking` é o objeto estilo Anthropic, convertido em `enable_thinking` (`:7414`).
- **Teto de raciocínio no MTPLX** (`_client_thinking_budget`, `:39716`): a precedência é `thinking_budget` > `thinking_token_budget` > `reasoning.max_tokens` > `chat_template_kwargs.thinking_budget`, e `thinking.budget_tokens` chega como `thinking_budget`.
- `ngram_vocab_size_base = 10.000.000`: o "10M" está certo. `mtplx_runtime.json` continua com `exactness_baseline: pending_full_load`.
- **A TASK-000 ainda não começou.** Não existe `bench/decode_bench.py`, e `docs/benchmarks/` e `docs/learnings/` estão vazios.

---

## 1. Veredito geral

**Fase −1: APROVADA**, com uma ressalva que agora tem efeito: os itens 6 e 7 (top-k 8×16 e `indexer_budget`) continuam no checklist do spike (PLANO L246–247, ADR-002 L65–66). A TASK-001 exige "Fase −1 concluída". Como esses itens não podem ser executados (não há eval de matemática nem métrica de alucinação), **a Fase 0 fica bloqueada de fato** enquanto eles estiverem lá. Movam os dois para "Experimentos".
**TASK-000: APROVADA.** Pode começar hoje. Faltam três ajustes pequenos (seção 4.3).
**Fase 0: AINDA NÃO.** A regra da v4 continua valendo: a Fase 0 libera sozinha quando a TASK-000 passar nos critérios dela e B1–B5 estiverem fechados. Hoje **B1 está quase fechado, B2/B3/B5 estão parciais e B4 ganhou um erro novo**. Sobra cerca de meio dia de edição. Nada disso atrasa o projeto, porque a TASK-000 (1,5–3 semanas) ainda nem começou.

O padrão é o mesmo das rodadas anteriores: a correção entra no documento principal da ressalva e não se propaga para os documentos que repetem o texto. Exemplos: o B2 foi feito em PLANO/MVP/V1/FINAL e esquecido na SPEC-001; o B3 foi feito em PLANO/ASR-001/SPEC-001 e esquecido em MVP/V1/FINAL; o B4 foi feito na SPEC-002 e esquecido em PLANO L257/L297. **Recomendação de processo:** cada fato (gate de taxa, meta de memória, estado por camada, meta de tok/s) deve ter **um dono** (ASR-001, ASR-002 ou SPEC-002), e os outros documentos apenas apontam para ele, sem copiar número. Isso elimina a classe inteira de resíduos.

### Status dos bloqueantes da v4
| # | Status | O que falta |
|---|---|---|
| **B1** tok/s mensurável | ⚠ quase | `decode_bench` está na TASK-000 (item 15) e no ASR-001 ✅. Faltam: (a) **PLANO L345** ainda define a meta firme por "microbench: run_one.py, warm, 256 tokens" e mantém o "deveria ser 0,8×". É exatamente o texto que a v4 mandou trocar. Foi apagada a duplicata errada: a L349 (correta) ficou e a L345 (errada) também. Apaguem a L345 e escrevam a decisão para a rota do zero. (b) **V1.md L10–11** ainda diz "≥ 110 / ≥ 90 (microbench)". Troquem por "≥ MTPLX no decode_bench (sem/com thinking)". (c) **ASR-001 L44** afirma que os 110 tok/s "são de microbench (warm, 256 tokens)", mas esse protocolo nunca existiu. Troquem por "110 tok/s: origem sem protocolo; substituído pela medição da TASK-000". (d) PLANO L496 "110 tok/s decode" → "a medir no decode_bench". (e) O item 15 da TASK-000 não fixa os parâmetros da v4: prompt de ~1K tokens, 256 gerados, `temperature 0`, thinking off. Nem os prompts de prefill de 1K, 8K e 32K de que o ASR-001 L11 depende |
| **B2** gate de taxa | ⚠ | PLANO, MVP, V1 e FINAL ✅. **SPEC-001 L86 continua com "N ≥ 12, δ = −15 pp"**. O método (Newcombe/Wilson para a diferença) e a regra "mesmo build de harness e grader nos dois braços" não estão escritos em lugar nenhum (`grep -i newcombe` volta vazio). Escrevam isso uma vez no ASR-001 e apontem para lá. Ver também N3 (o N depende do p medido) |
| **B3** memória/contexto | ⚠ | PLANO L31, ASR-001 e SPEC-001 L47 ✅. **MVP.md L17, V1.md L17 e FINAL.md L17 continuam com "< 36 / < 34 / < 32 GB" via `hw_trace`**, o que contradiz o ASR-001 L20–22. O ASR-001 contradiz a si mesmo: a L19 diz "page cache do sidecar medido à parte" e a L33 diz "RSS + footprint do sidecar". **"86.016 ou 131.072" não é decisão.** Os dois braços precisam do mesmo contexto: escolham **86.016** (o do `run_one.py`). A SPEC-002 L92 ("páginas tocadas contam? definir junto com B3") e o ASR-002 L73 ("especificar qual") continuam abertos. Fechem os dois apontando para o ASR-001 |
| **B4** estado | ⚠ + erro novo | SPEC-002 com 4 slots, invariante QSA, falhas históricas e parâmetros do hash ✅. **Erro novo (N1):** "Cada camada GDN tem `ArraysCache(size=4)`" (SPEC-002 L35; também PLANO L82 e ASR-002 L36) está errado. Só a camada da PLE tem 4 slots. Restam ainda: PLANO L257 e L297 "PLE (conv)" sem o histórico de n-gramas; ASR-002 com a seção "Estado QSA" duplicada (L42–44 e L50–52) e a L55/L57 contradizendo a L23 (a v4 4.7 mandou apagar "definir tolerância por ordem de redução", que agora aparece removida na L23 e mantida na L57). O HC continua só com "4 fluxos, `hc_lowrank` 256", sem fórmula, lista de tensores ou ponteiro para a função de referência (v4 4.1, última linha) |
| **B5** resíduos | ⚠ parcial | Ver seção 3. Os principais: o placeholder **"padrão X"** foi colado literalmente em 6 lugares; MVP.md/V1.md mantêm numeração de fases própria; a V1.md lista a n-gram table da PLE em "O que NÃO está na V1" |

---

## 2. Respostas às perguntas

### P1. As correções são suficientes para desbloquear a Fase 0?
**Ainda não. Faltam cerca de meio dia de edição e a TASK-000 executada.** O que falta é texto (seções 1 e 3), mais um ponto com efeito real: os itens 6 e 7 da Fase −1 travam o pré-requisito da TASK-001. Nenhuma pendência exige nova rodada completa de validação. Rodem o `grep` da seção 3 até voltar vazio, conferindo junto o N1, e liberem a Fase 0 quando a TASK-000 fechar.

### P2. Faltam ressalvas?
Sim. Novas nesta rodada, em ordem de impacto:
1. **N1 (alta). O cache tem 4 slots só na camada da PLE** (fatos acima). O erro muda o layout de snapshot, o tamanho do estado e o código de cache: 29 camadas com 2 slots (conv `(B, 3, C_conv)` e recorrente `(B, 32, 128, 128)` fp32) e 1 camada com 4 slots (as mesmas duas + PLE conv `(B, 9, 8192)` + histórico `(B, 2)` int). Corrijam SPEC-002 L35, PLANO L82, ASR-002 L36, TASK-000 L16/L38 e SPEC-002 L164/L173, e incluam as formas.
2. **N2 (média). A precedência da SPEC-001 não é a do MTPLX, embora diga "copiar ordem do MTPLX".** A SPEC-001 L36 põe `reasoning_effort` acima de `enable_thinking`. No MTPLX, `enable_thinking: false` desliga o thinking e o `reasoning_effort` é ignorado. Além disso, o MTPLX não tem campo `thinking` string, e a SPEC-001 não lista o `enable_thinking` no topo do request (o campo que o MTPLX lê primeiro), nem `thinking_token_budget` e `chat_template_kwargs.thinking_budget`. Isso conta para o gate: o mesmo cliente (pi/OpenCode) fala com os dois braços, e um campo interpretado de outro jeito muda o thinking de um braço só. Reescrevam a seção com a ordem real (fatos acima). Se o campo `thinking` string for mantido, documentem-no como extensão própria, abaixo de `enable_thinking`. Registrem também que o MTPLX aceita `depth` e `frequency_penalty` por request e decidam se o engine os ignora ou rejeita.
3. **N3 (média). O N = 36 só dá 85% de poder se p ≈ 0,89.** Pela aproximação normal, com δ = −20 pp e α = 0,05 unilateral, um engine igual ao MTPLX passa com probabilidade 86% se p = 0,89, 68% se p = 0,80 e 62% se p = 0,75. Nos três casos N = 36. O p do `s2` vem do relatório de 144 runs. A TASK-000 item 17 vai medir o MTPLX de novo com o grader atual. Escrevam a regra: **"N por braço = o menor N com poder ≥ 80% para o p medido na TASK-000; mínimo 36"** (p = 0,80 → N ≈ 50).
4. **N4 (média). A meta de 40 tok/s ficou contraditória no lugar oposto ao da v4.** A v4 4.4 tirou o ≥ 40 da **Fase 0** e o deixou como gate do **MVP**. O ASR-001 L6 agora diz "MVP: medir e registrar (não gate)", enquanto o MVP.md L10 diz ≥ 40 e a TASK-001 tem as duas coisas (L30 "≥ 40" e L39 "não gate"). A correção é: MVP.md ≥ 40 no `decode_bench` = gate do MVP; ASR-001 L6 → "MVP: ≥ 40 no decode_bench (gate do MVP)"; apagar a TASK-001 L30.
5. **N5 (baixa). O `grep` da v4 agora tem falsos positivos e falsos negativos.** "CPU pool/host registration: removido", "Pesos ~21 GB", "`pooled` comprimido 4×" e "output idêntico" em negação estão corretos, mas aparecem no grep. "padrão X", "N ≥ 12" e "< 36 GB" estão errados, mas não aparecem. Usem o grep da seção 3, que substitui o da v4.
6. **N6 (baixa). O PLANO L253–263 é uma cópia defasada da TASK-000** (sem `decode_bench`, sem o re-medição N = 36, sem o experimento de prefixo, ainda com "flags `MTPLX_*=0`"). Troquem por "ver `tasks/TASK-000-harness.md`". O mesmo vale para PLANO L265–278 → TASK-001.

Continuam abertas da v4, sem bloquear a Fase 0: o experimento de reuso de prefixo só tem a metade 1 (4.2: falta "rodar o `s2` no MTPLX com reuso desligado" e a regra de decisão); 4.5 `rope_scaling` com dois nomes (SPEC-001 L46) e `indexer_budget` "perfil de carga" × "por request" (SPEC-001 L50–52 contradiz a si mesma, e o PRD-004 L47 diz request); 4.6 PRD-003/004 com "N ≥ 3 seeds" e limiares sem intervalo, "alucinações" e "3D" sem métrica; PRD-002 L43 ("null → sem teto") contradiz a L13 ("o servidor aplica teto por effort").

### P3. O plano está pronto para execução?
**Fase −1 e TASK-000: sim, hoje**, desde que os itens 6 e 7 saiam do checklist da Fase −1. **Fase 0: ainda não** (P1). Os documentos estão maduros o bastante para que a próxima informação útil venha da execução da TASK-000 (p do MTPLX, tok/s de referência, calibração de KL, inventário de ops), não de outra rodada de revisão de texto.

### P4. A reordenação das fases está correta?
**No PLANO, sim. Nos documentos de visão, não foi aplicada.** Dos cinco ajustes da v4 P4, nenhum foi feito:
1. MVP.md L51–58 ("Fase 2 = API & Streaming", "Fase 3 = KV Cache"…) e V1.md L39–47 ("Fase 6 = MTP" … "Fase 12") continuam com numeração própria. Troquem por "ver PLANO, Fases 0–2" e "ver PLANO, Fases 3–5 + extras".
2. MVP.md L28 "KV cache básico (paged)", com o paged na Fase 3. Continua pendente da decisão 4.2. Até ela sair, escrevam "KV contíguo; paged na Fase 3 (ou antes, se 4.2 decidir)".
3. Tool-call recovery na Fase 2 (PLANO L289), dentro do caminho do MVP, e no V1.md L24 como "98%+ de sucesso", número que o próprio PLANO marca como não verificado. Tirem da Fase 2. No V1, troquem a meta por "medido no s2".
4. PLANO L288 "parsing de tool calls (encoder)" duplica a Fase 0 (o encoder inclui o parser, ASR-002 L31). A Fase 2 é só end-to-end.
5. ✅ A profundidade virou "d (máximo 3)", mas com o placeholder literal "padrão X". O padrão é **3** (fatos acima).

Também: a **V1.md L34 lista "n-gram table (PLE, componente do modelo, obrigatório)" em "O que NÃO está na V1"**, o que se lê como "a V1 não tem a PLE". Apaguem a linha (a PLE é Fase 0). A FINAL.md L23 ainda descreve a n-gram table como "drafting de tokens repetidos (PLE, sidecar)", que é exatamente a confusão que a L26–27 corrige, e a lista repete o número "5.". Apaguem a L23.

### P5. O cronograma por rota é realista?
**A tabela não mudou desde a v3 e continua sem derivação.** Os números continuam plausíveis para a rota mlx-c, como na v4. Nenhum dos três pedidos da v4 P5 foi feito:
- **A soma das fases (mlx-c) dá 9,5–16 semanas até o MVP e 16,5–26 até o V1**, contra 12–18 e 22–32 na tabela. Se a diferença é margem de risco (~25%), escrevam isso numa linha ("tabela = soma das fases + 25% de margem + risco 4.2").
- **A Fase 0 continua com uma duração só (6–10 semanas) nas duas rotas.** Na rota do zero, ela inclui escrever todos os kernels. Marquem "Fase 0: 6–10 sem (mlx-c) / 14–22 sem (do zero), provisória até o inventário de ops (TASK-000 item 20)".
- **A TASK-000 cresceu de 9 para 21 sub-tarefas**, incluindo duas re-medições de 36 runs no MTPLX (`s2` e `e1`, cerca de uma noite cada) e o inventário de ops. Os 1,5–3 semanas continuam possíveis, mas agora no limite superior. Contem 2,5–3.
- PLANO L345 ("deveria ser 0,8×") ainda é texto de revisão, não decisão (ver B1).

**Conclusão:** rota mlx-c, **12–18 semanas até o MVP e 22–32 até o V1** em tempo integral, mais 1–3 semanas se o reuso de prefixo entrar no MVP. Rota do zero: só defensável depois do inventário de ops. Refaçam a tabela quando a TASK-000 entregar o item 20, não antes.

---

## 3. Resíduos (linhas a corrigir)

| Documento | Linha | Problema | Correção |
|---|---|---|---|
| PLANO | 130, 316, 426, 493 | "padrão X" (placeholder) | "padrão 3, máximo 3 (`--depth`)" |
| SPEC-002 | 19, 80 | "padrão X" | idem |
| SPEC-002 | 35 | "Cada camada GDN tem `ArraysCache(size=4)`" | "A camada GDN com PLE (índice 1) tem 4 slots; as outras 29 têm 2" + formas (N1) |
| PLANO | 82 | "30 camadas, 4 slots de cache" | "30 camadas (2 slots; 4 na camada da PLE)" |
| ASR-002 | 36 | "estado GDN (4 slots …)" | idem |
| PLANO | 257, 297 | "PLE (conv)" | "PLE (conv dilatada + histórico de n-gramas)" |
| PLANO | 296, 43–44, 74–75 | rollback/snapshot "de GDN" | "GDN + PLE + QSA + cabeça MTP (SPEC-002)"; L43 "+30–50%" sem fonte → "a medir" |
| ADR-001 | 24–25 | rollback/snapshot "de estado GDN" | idem |
| PLANO | 254; ASR-002 5 | "flags `MTPLX_*=0`" | "flags listadas na TASK-000 item 2" |
| PLANO | 246–247; ADR-002 65–66 | itens 6/7 no spike | mover para "Experimentos" |
| PLANO | 253–278 | cópia defasada da TASK-000/001 | apontar para os arquivos (N6) |
| PLANO | 288–289 | parser duplicado; recovery no MVP | apagar as duas linhas (P4.3, P4.4) |
| PLANO | 345 | run_one.py microbench + "deveria ser" | apagar; decisão escrita na L349 |
| PLANO | 337–343 | cronograma sem derivação | P5 |
| PLANO | 355–374 | lista `002-sampling-controls.md` (o ADR-002 real é linguagem) | renumerar a partir de 003 |
| PLANO | 399 | "(−25% de tok/s total)" redundante | apagar |
| PLANO | 496 | "110 tok/s decode" | "tok/s: a medir no decode_bench" |
| PLANO | 529 | "números não verificados" duas vezes na mesma linha | uma vez |
| PLANO | 568 | "Strata: (a pesquisar)" com URL na L517 | apontar para a L517 |
| PLANO 409, PRD-004 29, SPEC-002 134, FINAL 25 | — | "~26 GB em 1M" | "~25,5 GiB (≈ 27 GB) em 1M": 25,5 KiB × 1.048.576 |
| MVP | 17 | "< 36 GB, hw_trace" | "≤ MTPLX no protocolo do ASR-001" |
| V1 | 17 | "< 34 GB, hw_trace" | "MTPLX −2 GB (ASR-001)" |
| FINAL | 17 | "< 32 GB, hw_trace" | "MTPLX −4 GB (ASR-001)" |
| V1 | 10–11 | "≥ 110 / ≥ 90 (microbench)" | "≥ MTPLX no decode_bench" |
| V1 | 24 | "98%+ de sucesso" | "medido no s2" |
| V1 | 34 | PLE em "O que NÃO está" | apagar |
| V1 | 39–47; MVP 51–58 | numeração própria | apontar para o PLANO |
| MVP | 28 | "paged" | P4.2 |
| FINAL | 23, 28 | n-gram drafting × PLE; "5." duplicado | apagar a L23; renumerar |
| ASR-001 | 6 | "MVP: não gate" | "MVP: ≥ 40 (gate)" (N4) |
| ASR-001 | 18 | "86.016 ou 131.072" | "86.016" |
| ASR-001 | 33 | "RSS + footprint do sidecar" | igual à L19 (sidecar à parte) |
| ASR-001 | 44 | "110 … microbench (warm, 256)" | "origem sem protocolo; substituído pela TASK-000" |
| ASR-002 | 50–52 | seção QSA duplicada | apagar |
| ASR-002 | 55, 57 | "tolerância definida acima" / "Definir tolerância…" | apagar a L57; L55 → "bit-exato no mesmo caminho" |
| ASR-002 | 73 | "(especificar qual)" | "ASR-001" |
| SPEC-001 | 36 | precedência errada | N2 |
| SPEC-001 | 46 | "none" × "default" | um nome só |
| SPEC-001 | 50–52 | `indexer_budget` carga × request | escolher um; alinhar com o PRD-004 L47 |
| SPEC-001 | 86 | "N ≥ 12, δ = −15 pp" | "ver ASR-001 (N ≥ 36, δ = −20 pp, Newcombe)" |
| SPEC-002 | 92 | "definir junto com B3" | "ASR-001: medido à parte" |
| SPEC-002 | 109–114 | HC sem fórmula nem tensores | ponteiro para a função do `qwen4_exp.py` + lista de tensores |
| TASK-001 | 30 | "tok/s ≥ 40" | apagar (a L39 já cobre) |
| PRD-002 | 43 | "null → sem teto" | "null → teto padrão por effort (L13)" |

**`grep` para a próxima conferência** (substitui o da v4; deve voltar vazio):
```
grep -rnE "padrão X|Cada camada GDN tem|PLE \(conv\)|MTPLX_\*=0|run_one\.py, warm|deveria ser|N ≥ 12|δ = −15|< 3[246] GB|hw_trace|≥ 110|≥ 90 \(micro|98%\+|ou 131\.072|RSS \+ footprint|Definir tolerância|especificar qual|002-sampling-controls|a pesquisar|26 GB|110 tok/s decode|null → sem teto|tok/s ≥ 40 \(baseline|\*\*Fase [0-9]+\*\*:" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks}
```
Conferência manual que o `grep` não pega: N1 (formas por camada), N2 (precedência), a seção "Estado QSA" duplicada no ASR-002 e os itens 6 e 7 fora do checklist da Fase −1.

---

## 4. Ressalvas detalhadas

### 4.1 (Alta) N1: layout de estado por camada
Texto proposto para a SPEC-002, seção "Cache da camada GDN":

| Camadas | Cache | Slots |
|---|---|---|
| GDN, 29 camadas (todas exceto 1 e 3,7,…,39) | `ArraysCache(2)` | 0 conv `(B, 3, C_conv)`; 1 recorrente `(B, 32, 128, 128)` fp32 |
| GDN com PLE, índice 1 (`ple_layer_ids=[2]` one-indexed) | `ArraysCache(4)` | 0, 1 como acima; 2 PLE conv `(B, 9, 8192)`; 3 histórico de n-gramas `(B, 2)` int |
| QSA, 10 camadas | `QSACache(4)` | KV + `raw_keys` + `pooled` (invariante posicional) |
| Cabeça MTP | `QSACache(4)` próprio | idem |

(`C_conv` = canais da conv da GDN; confiram no inventário de ops da TASK-000.)

### 4.2 (Média) N2: SPEC-001, thinking e teto
Ordem real do MTPLX, para copiar:
1. `enable_thinking` (topo do request) → `chat_template_kwargs.enable_thinking` → padrão do servidor. O objeto `thinking` (Anthropic) é convertido em `enable_thinking`.
2. Só se o thinking estiver ligado: `reasoning_effort` (`medium`/`minimal` → `low`; inválido → 400).
3. Teto: `thinking_budget` > `thinking_token_budget` > `reasoning.max_tokens` > `chat_template_kwargs.thinking_budget`. Só inteiro positivo conta como teto; "0" não desliga o thinking.

### 4.3 (Baixa) TASK-000
- Item 15 (`decode_bench`): fixar prompt de ~1K tokens, 256 gerados, `temperature 0`, thinking off e `max_tokens` fixo. Adicionar prompts de 1K, 8K e 32K para prefill/TTFT (o ASR-001 L11 depende disso).
- Item 18 (reuso de prefixo): adicionar a metade 2 da v4 4.2 (o `s2` no MTPLX com reuso desligado) e a regra de decisão (se a taxa cair além de δ, o reuso entra no MVP: +1 sem append-only, +2–3 sem com snapshot).
- Item 10/L39 (QSA): nomear os dois casos históricos (append-only e restore de sub-prefixo) como testes obrigatórios, como a SPEC-002 L57–59 já faz.
- Item 17: depois da medição, aplicar a regra de N3.

---

## 5. Próximos passos (ordem)

1. **Hoje:** tirar os itens 6 e 7 do checklist da Fase −1. Começar a Fase −1 e a TASK-000.
2. **Na primeira semana da TASK-000 (~meio dia de edição):** corrigir N1, N2 e N4 e a tabela da seção 3. Rodar o `grep` da seção 3 até voltar vazio. Aplicar a regra "um dono por fato" (seção 1).
3. **Dentro da TASK-000:** `decode_bench` com parâmetros fixos → número de referência do MTPLX (substitui o 110). Re-medir o `s2` com o grader atual → recalcular o N (N3). Experimento de prefixo, metades 1 e 2. Inventário de ops → duração da Fase 0 por rota.
4. **Liberar a Fase 0** quando a TASK-000 passar e o passo 2 estiver feito. Não precisa de nova rodada completa: basta o `grep` vazio e a conferência manual de N1 e N2.
5. **Com o inventário pronto:** refazer a tabela do cronograma a partir das fases (P5) e decidir o reuso de prefixo no MVP (v4 4.2).
