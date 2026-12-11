---
id: REV-2026-12-10-V6
title: "Validação do plano do inference engine — v6 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v6 (2026-12-10)

Revisão dos 16 documentos (`PLANO_ENGINE.md`, `ADRs/001–002`, `vision/{MVP,V1,FINAL}.md`, `PRD-001` a `PRD-004`, `SPEC-001`, `SPEC-002`, `ASR-001`, `ASR-002`, `TASK-000`, `TASK-001`) depois das correções da v5 (B1–B5, N1, N3–N6 e resíduos da seção 3) e da conferência (N2 substituída, C1, C2). As linhas citadas são do estado dos arquivos às 00:08–00:09 (último `mtime`: `vision/FINAL.md`, 00:08:46).

Fatos conferidos no disco nesta rodada:
- **O `grep` da v5 e o da conferência voltam vazios.** A limpeza mecânica foi feita: "padrão X", "Cada camada GDN tem", "(4 slots)", "N ≥ 12", "< 36 GB", "hw_trace", "98%+", "ou 131.072", "deveria ser" e o "máximo 3" duplicado sumiram.
- **A TASK-000 continua sem começar.** Não existe `bench/decode_bench.py`, e `docs/benchmarks/` e `docs/learnings/` estão vazios.
- **`ADRs/002-language-choice.md` não foi tocado nesta rodada** (`mtime` 23:46 de ontem). Os itens 6 e 7 continuam no checklist da Fase −1 (L65–66).
- **O teto de raciocínio por effort vem desligado no MTPLX.** `_AGENT_THINKING_BUDGET_BY_EFFORT` (`openai.py:39865`: low 1536, medium 3072, high 6144, xhigh 12288) só vale com `--agent-thinking-budget auto` ou `MTPLX_THINKING_BUDGET`, e só em requests com tools, a menos que `MTPLX_THINKING_GUARD_SCOPE=all` (`:39880–39918`). Sem essas opções e sem teto do cliente, não há teto (`_thinking_guard_config_for_request`, `:39926`). O `docstring` diz: "DISABLED BY DEFAULT".
- **As rodadas do LiveBench que servem de base rodaram com uma configuração específica do MTPLX:** `--context-window 65536`, `--ssd-session-cache on`, `--clear-cache-every 1024` e `--agent-thinking-budget auto` (`bench/livebench/runs_xhigh_toggles/REPORT_XHIGH_VS_LOW.md:3`). O `REPORT_BY_EFFORT.md:149` diz que 65.536 é o limite da máquina (48 GiB) e que janelas maiores fariam swap. Os **86.016** são o `--context-window` padrão do **`run_one.py`** (`run_one.py:861`), ou seja, o `contextWindow` que o cliente declara, não a janela do servidor.
- **O `s2` cai só por timeout de relógio** (`run_one.py:863`, `--timeout 600`). Nas 36 runs do `s2` (`runs_{high,xhigh}_toggles`, `runs_hkit_toggles_v3`), foram 32 passes e 4 timeouts, sem nenhuma falha de lógica. Os passes geraram de 3,5K a 32K tokens de saída.
- O MTPLX aceita `depth` e `frequency_penalty` no `ChatCompletionRequest` (`openai.py:1993–1994`).

---

## 1. Veredito geral

**Fase −1: APROVADA, mas o PLANO e o ADR-002 agora discordam entre si.** O PLANO tirou os itens 6 e 7 do spike, como a v5 pediu. Na mesma edição, porém, levou para "Experimentos (paralelo, não bloqueiam a Fase 0)" também **"Decidir rota"** e **"Registrar resultado no ADR-002"** (PLANO L251–252). Esses dois itens são o produto da Fase −1, e a Fase 0 depende da rota. O ADR-002 (L57–69) ficou como estava, ainda com os itens 6 e 7. Como a TASK-001 exige "Fase −1 concluída", **o bloqueio de fato que a v5 apontou continua valendo enquanto o ADR-002 não for corrigido.**

**TASK-000: APROVADA, com um aviso novo.** Os itens 1–16 e 18–21 podem começar hoje. **O item 17 (re-medir o MTPLX no `s2`/`e1` com N = 36) não deve rodar antes de V6-1 e V6-2 estarem decididas.** Se rodar antes, a medição de referência terá de ser refeita.

**Fase 0: AINDA NÃO.** A regra continua a mesma: a Fase 0 é liberada quando a TASK-000 passar nos critérios dela e as pendências de texto estiverem fechadas. O que falta de texto caiu de ~meio dia para **~2–3 horas**. Mas esta rodada encontrou dois problemas de método no **gate** (V6-1 e V6-2) que não são resíduos de texto. Os dois precisam de decisão antes do item 17 da TASK-000.

O padrão das rodadas anteriores mudou: agora a limpeza mecânica está completa (os dois `grep` voltam vazios). O que sobra é **conteúdo que o `grep` não pega**: formas de tensor, a seção do gate no ASR-001, a precedência interna da SPEC-001 e os parâmetros do `decode_bench`. A recomendação "um dono por fato" da v5 ficou pela metade: os documentos já apontam para o ASR-001 ("ver ASR-001: … Newcombe"), mas **o ASR-001 não tem a seção do gate**. O ponteiro aponta para o vazio.

### Status das pendências da v5 e da conferência
| # | Status | O que falta |
|---|---|---|
| **B1** tok/s mensurável | ⚠ quase | L345, V1 L10–11, ASR-001 L44 e PLANO L496 ✅. Faltam: (a) PLANO L21 ainda diz "≥ MTPLX **microbench** (firme)" → "≥ MTPLX no decode_bench"; (b) **os parâmetros do `decode_bench` não estão escritos em lugar nenhum** (prompt de ~1K tokens, 256 gerados, `temperature 0`, thinking off, `max_tokens` fixo), nem os prompts de prefill de 1K/8K/32K que o ASR-001 L12 cita. Escrevam isso uma vez no ASR-001 ("Como medir") e no item 15 da TASK-000 |
| **B2** gate de taxa | ⚠ | SPEC-001 L88 ✅ (aponta para o ASR-001). **O ASR-001 não tem seção de gate**: Newcombe/Wilson, "mesmo build de harness e grader nos dois braços", a regra de N da N3 e a regra de timeout (V6-1). `grep -i newcombe` só acha o ponteiro da SPEC-001 |
| **B3** memória/contexto | ✅ texto / ⚠ valor | MVP/V1/FINAL L17, ASR-001 L19–23/L34 e SPEC-002 L92 ✅. O valor 86.016 é discutível (V6-3) |
| **B4/N1** estado | ⚠ | Contagem de slots ✅ em todos os documentos. **As formas da v5 §4.1 não entraram:** a SPEC-002 não tem `(B, 3, 8192)`, `(B, 32, 128, 128)` fp32, `(B, 9, 8192)` nem `(B, 2)` int, e `C_conv = 8192` (conferência C1) não está escrito. A SPEC-002 L40 põe "~63 MB/seq" no slot de **uma** camada. São 2 MiB por camada e ~63 MB nas 30 |
| **B5** resíduos | ⚠ | Restam PLANO L43 ("+30-50% throughput", sem fonte → "a medir") e PLANO L74–75 ("snapshot/rollback de estado GDN" → "GDN + PLE + QSA + cabeça MTP"). Ver seção 3 |
| **N2** (conferência) | ⚠ | A ordem da L37 está certa, e a L31 também (`minimal` desliga). Mas a SPEC-001 **contradiz a si mesma** (V6-5) e não resolve `depth`/`frequency_penalty` |
| **N3** N pelo p medido | ✗ | A regra não está escrita (TASK-000 item 17 e ASR-001). Com o `s2` em 32/36 (p ≈ 0,89), N = 36 dá 85% de poder **se os dois braços tiverem o mesmo p**. A V6-1 mostra que não terão |
| **N4** 40 tok/s | ✅ | ASR-001 L6, MVP L10 e TASK-001 L38 coerentes. Só sobrou a linha duplicada "Final: ≥ 130" no ASR-001 (L8–9) |
| **N5** `grep` | ✅ | Os dois voltam vazios. Para a v7 há um `grep` novo (seção 3) |
| **N6** cópia da TASK-000/001 | ✅ | O PLANO aponta para os arquivos |
| **C1** slots | ✅ | O `grep` da conferência volta vazio. Faltam as formas (N1, acima) |
| **C2** bf16 | ✅ | ASR-002 L6 |
| v5 4.2 prefixo | ✗ | TASK-000 item 18: falta a metade 2 (`s2` no MTPLX com reuso desligado) e a regra de decisão. O MVP L28 aponta para "decisão 4.2", que é uma seção de revisão. Apontem para a TASK-000 item 18 |
| v5 4.3 TASK-000 | ✗ | Itens 15 (parâmetros), 17 (regra N3) e 10 (nomear os dois casos históricos) sem mudança |
| v5 4.5 `indexer_budget` | ✗ | SPEC-001 L52–54: o título diz "não por request", o texto diz "perfil de carga (por request é seguro…)" e o PRD-004 L47 diz "parâmetro de request". Escolham um |

---

## 2. Respostas às perguntas

### P1. A Fase 0 pode ser liberada agora?
**Não.** São três motivos, em ordem de peso:
1. **A TASK-000 não foi executada.** Não há `decode_bench`, dump, calibração de KL nem inventário de ops. Esse é o critério de liberação desde a v4, e nenhuma edição de texto o substitui.
2. **A Fase −1 não foi concluída e, pelo ADR-002, não pode ser concluída.** O ADR-002 ainda inclui os itens 6 e 7 no spike, e o PLANO tirou a decisão de rota do spike. A TASK-001 exige as duas coisas.
3. **O gate do MVP tem dois problemas de método** (V6-1 e V6-2). Eles não bloqueiam o *início* da Fase 0, mas bloqueiam o item 17 da TASK-000, que é critério de aceite dela e, portanto, da liberação.

Caminho: corrijam a seção 3 (~2–3 h), decidam V6-1 e V6-2 (uma decisão cada), executem a TASK-000 e liberem a Fase 0 quando ela passar. Não é preciso nova rodada completa: bastam o `grep` da seção 3 vazio e a conferência manual listada lá.

### P2. Faltam ressalvas?
Sim. Novas nesta rodada, em ordem de impacto:

**V6-1 (alta). O gate de grade mede velocidade junto com qualidade.** O `run_one.py` corta cada run em 600 s de relógio, e no `s2` **todas** as falhas observadas são timeout. O MVP só exige ≥ 40 tok/s, e a referência gera bem mais rápido. Estimativa grosseira a partir das 32 runs que passaram, reescalando só o tempo de geração (`tok_output / 40` no lugar de `tok_output / tok_s`): **3 dos 32 passes viram timeout a 40 tok/s** (p cai de 0,89 para ~0,81). Com N = 36, δ = −20 pp e α = 0,05 unilateral, **o poder cai de 85% para ~40%**. Ou seja: um engine numericamente idêntico ao MTPLX, mas a 40 tok/s, reprova no gate do MVP em mais da metade das tentativas. Com N = 50, o poder fica em ~50%. A V1 não tem o problema, porque lá a meta é ≥ MTPLX em tok/s.
**Correção:** escrevam no ASR-001 (seção nova do gate) que os dois braços rodam com **orçamento em tokens** (`max_response_tokens` fixo, a recomendação do próprio `REPORT_BY_EFFORT.md` item 2) **ou** com timeout escalado pela razão de tok/s medida no `decode_bench`. Gravem também o `passed_if_graded` ao lado do `failure: timeout` (mesmo relatório, item 3). A medição do item 17 da TASK-000 precisa usar essa mesma regra.

**V6-2 (alta). O braço MTPLX do gate não tem configuração fixa, e o PRD-002 descreve errado o padrão do MTPLX.** O PRD-002 L13/L43 diz que, com `thinking_budget = null`, "o servidor aplica teto por effort (1536/6144/12288), como no MTPLX". No MTPLX esse teto vem **desligado**: só vale com `--agent-thinking-budget auto` ou `MTPLX_THINKING_BUDGET`, e só em requests com tools (fatos acima). O "null → sem teto" que a v5 mandou trocar estava certo para o MTPLX de fábrica. A correção da v5 só vale para o MTPLX lançado como nas rodadas do LiveBench, com `auto`. A conferência pediu para checar isso, e agora está checado. O problema de fundo é maior: **nenhum documento fixa os flags de lançamento do braço de referência**: `--context-window`, `--agent-thinking-budget`, `--ssd-session-cache`, `--clear-cache-every` e `--depth`. Esses flags mudam o thinking (teto), a memória e o tok/s do MTPLX.
**Correção:** acrescentem à TASK-000 um item "fixar e registrar o comando de lançamento do MTPLX de referência" e copiem esse comando para o ASR-001 (dono). No PRD-002 L13/L43, escrevam o padrão escolhido para o engine e digam que ele precisa ser igual ao do braço MTPLX do gate. Se o braço de referência usar `--agent-thinking-budget auto`, o engine aplica o teto por effort só em requests com tools. Se não usar, o padrão é sem teto.

**V6-3 (média). O contexto de 86.016 é o do cliente, não o do servidor.** A v5 escolheu 86.016 como "o do `run_one.py`". Esse número é o `contextWindow` que o `run_one.py` declara ao OpenCode/pi. O MTPLX das rodadas de base rodou com `--context-window 65536`, e o relatório diz que mais que isso faz swap em 48 GiB. Se a medição de memória (ASR-001 L19–23) rodar o MTPLX a 86.016, a referência pode entrar em swap e o "MTPLX −2 GB" fica sem significado.
**Correção:** o contexto do protocolo é o `--context-window` do servidor no comando de lançamento da V6-2. Hoje esse valor é 65.536. Mantenham 86.016 só se a TASK-000 medir o MTPLX nesse valor sem swap (`hw_peak_swap_mb = 0`). Alinhem também o `contextWindow` do cliente com a janela do servidor, senão o cliente pode mandar prompts maiores do que o servidor aceita.

**V6-4 (média). A decisão de rota saiu da Fase −1** (seção 1). Devolvam "Decidir rota" e "Registrar no ADR-002" ao checklist da Fase −1 (PLANO L246). Em "Experimentos", deixem só os itens 6 e 7. Apliquem o mesmo no ADR-002 L57–69 e acrescentem "Rota decidida (mlx-c ou do zero)" aos pré-requisitos da TASK-001 (L7–9).

**V6-5 (média). A SPEC-001 contradiz a si mesma na parte de thinking.**
- A L31 diz que o `reasoning_effort` é "só lido se thinking estiver ligado". A L37 diz que ele é o **primeiro** nível da precedência do liga/desliga. As duas valem, mas para coisas diferentes (conferência §2): a **presença** do effort, no topo ou em `chat_template_kwargs`, decide o liga/desliga, e o **nível** é lido só do topo e só com o thinking ligado. Reescrevam a L31 assim.
- A L34 define `thinking` como **string** (extensão), e a L41 aceita `thinking.budget_tokens` como **objeto** no mesmo endpoint. Um campo não pode ser as duas coisas. Na rota OpenAI do MTPLX não existe campo `thinking`. Ou renomeiem a extensão (por exemplo, `thinking_level`) ou tirem a L41: o objeto `thinking` é de `/v1/messages`, e a API Anthropic está marcada como "futuro".
- A L37 não diz onde a extensão `thinking` entra na cadeia. Escrevam explicitamente: "`reasoning_effort` > `thinking` (extensão) > `enable_thinking` > …".
- A L40 ("thinking_budget > reasoning.max_tokens > thinking.budget_tokens") contradiz a L38. Apaguem a L40.
- A L8 não lista o `enable_thinking` do topo, embora a L32 o aceite. Decidam se `depth` e `frequency_penalty`, que o MTPLX aceita, são ignorados ou rejeitados (pendente desde a v5 N2).

**V6-6 (baixa). A ordem das fases tem um teste fora de lugar.** A Fase 4 (Kernels, PLANO L300) traz "Testar correção (bit-exato **MTP × AR**)", mas o MTP só entra na Fase 5. Na Fase 4 o critério é "AR determinístico run a run + paridade do ASR-002 depois de cada fusão". Ver P4.

**V6-7 (baixa). Números e ponteiros.**
- SPEC-002 L40: "~63 MB/seq" no slot de uma camada (ver B4).
- PLANO L22: "≥ 100" com thinking não está marcado como stretch, mas o FINAL L11 está.
- PLANO L256 diz que a TASK-000 leva "2.5-3 semanas", e a TASK-000 L65 diz "1.5-3".
- PLANO L556 "Strata: ver L517": a URL está na L505. Ponteiros por número de linha quebram a cada edição. Apontem para a seção ("Engines Analisados › Strata").
- ASR-002 L63 lista golden tests só de GDN e QSA. Faltam PLE e cabeça MTP (L39–49).
- V1.md L10–11: as linhas da tabela têm 2 células para 3 colunas (falta "Como medir").

### P3. O plano está pronto para execução?
**Fase −1: sim**, depois de duas edições de 10 minutos (V6-4: itens 6/7 fora e rota de volta, no PLANO e no ADR-002).
**TASK-000: sim, hoje**, com uma ordem a respeitar: **o item 17 só depois de V6-1 e V6-2 decididas**, e o comando de lançamento do MTPLX fixado antes de qualquer medição dos itens 15–17. Todo o resto (hooks, flags de fusão, dumps, golden tests, scripts, inventário) é independente dessas decisões.
**Fase 0: não** (P1).

Os documentos estão maduros. O que falta é uma seção de gate no ASR-001 (V6-1, V6-2, V6-3, Newcombe e a regra de N) e os parâmetros do `decode_bench`. Os dois são definição de método, e a próxima informação útil continua vindo da execução da TASK-000.

### P4. A reordenação das fases está correta?
**Sim, no essencial. Os cinco ajustes da v5 P4 foram feitos:** MVP.md e V1.md apontam para o PLANO, o MVP L28 diz "contíguo; paged na Fase 3", a recuperação de tool calls saiu da Fase 2, o parser duplicado saiu da Fase 2, e a profundidade virou "padrão 3, máximo 3". A V1.md não lista mais a PLE em "O que NÃO está", e a FINAL L23 separa n-gram drafting de PLE.

Restam três pontos:
1. **A decisão de rota está fora da Fase −1** (V6-4). É o único ponto que afeta a sequência de verdade.
2. **Fase 4 × Fase 5:** a Fase 4 testa "MTP × AR" antes de o MTP existir (V6-6). A Fase 3 já captura o "cache da cabeça MTP" antes da Fase 5. Isso é aceitável se for só a interface de snapshot, mas escrevam "interface + teste com cache vazio; teste real na Fase 5".
3. **O gate do MVP fica antes da Fase 4 (kernels).** Na rota mlx-c isso é coerente, porque os ops do MLX já são rápidos. Na rota do zero, a Fase 0 entrega "kernels corretos e lentos", e ≥ 40 tok/s antes da Fase 4 é um risco sem estimativa. Com a V6-1 sem correção, um engine lento reprova também no gate de grade. Escrevam: "rota do zero: o gate do MVP pode exigir parte da Fase 4 antes; reavaliar com o inventário de ops".

### P5. O cronograma por rota é realista?
**Para a rota mlx-c, continua plausível. Mas a tabela não mudou desde a v3 e continua sem derivação.** Nenhum dos três pedidos da v5 P5 foi atendido: a linha de derivação, a Fase 0 por rota e a TASK-000 em 2,5–3 semanas (o PLANO L256 diz isso, mas o arquivo da TASK-000 L65 ainda diz 1,5–3).

Derivação com os números do próprio PLANO (rota mlx-c, tempo integral):
- O **caminho crítico até a Fase 0 é a TASK-000** (2,5–3 sem), não a Fase −1 (1–1,5 sem), porque as duas correm em paralelo e a Fase 0 exige ambas.
- **MVP** = TASK-000 2,5–3 + Fase 0 6–10 + Fase 1 1 + Fase 2 1–2 = **10,5–16 sem**. A tabela diz 12–18, cerca de +12–15% de margem.
- **V1 (gate MTP)** = MVP + Fase 3 2–3 + Fase 4 3–4 + Fase 5 2–3 = **17,5–26 sem**. A tabela diz 22–32, cerca de +23–25%.

A tabela cobre a soma com folga razoável. Escrevam isso numa linha: "tabela = soma das fases (caminho crítico pela TASK-000) + ~15–25% de margem". Duas coisas pesam contra a margem:
- **V6-1:** se o gate do MVP continuar sendo medido em relógio, um engine a 40–55 tok/s pode reprovar por timeout. A saída seria antecipar kernels da Fase 4 para passar no gate, o que consome a margem inteira do MVP.
- **Reuso de prefixo** (TASK-000 item 18): +1 a +3 semanas no MVP se entrar.

**Rota do zero (20–30 / 40–56):** continua sem base. A Fase 0 tem uma duração só (6–10) nas duas rotas, mas a linha da rota do zero na tabela pressupõe uma Fase 0 de 14–22 semanas. Escrevam no PLANO L258 "6–10 sem (mlx-c) / 14–22 sem (do zero), provisória até a TASK-000 item 20".

**Conclusão:** rota mlx-c, **12–18 semanas até o MVP e 22–32 até o V1** em tempo integral (×2 em meio período), **desde que a V6-1 seja corrigida**. Sem a correção, o MVP pode ter de puxar parte da Fase 4 (+3–4 sem). Refaçam a tabela quando a TASK-000 entregar os itens 19–20.

---

## 3. Resíduos (linhas a corrigir)

| Documento | Linha | Problema | Correção |
|---|---|---|---|
| PLANO | 21 | "≥ MTPLX microbench (firme)" | "≥ MTPLX no decode_bench (firme)" |
| PLANO | 22 | "≥ 100" sem rótulo | "≥ 100 (stretch)" |
| PLANO | 43 | "+30-50% throughput" sem fonte | "a medir (Fase 5)" |
| PLANO | 44, 74, 75 | "GDN snapshot", "snapshot/rollback de estado GDN" | "GDN + PLE + QSA + cabeça MTP (SPEC-002)" |
| PLANO | 246–252 | rota e registro no ADR-002 em "Experimentos" | voltar para a Fase −1 (V6-4) |
| PLANO | 256 × TASK-000 65 | 2.5-3 × 1.5-3 sem | 2,5–3 nos dois |
| PLANO | 258 | Fase 0 com uma duração só | "6–10 (mlx-c) / 14–22 (do zero), provisória" |
| PLANO | 300 | "bit-exato MTP × AR" na Fase 4 | "AR determinístico + paridade ASR-002 por fusão" (V6-6) |
| PLANO | 326–336 | cronograma sem derivação | linha de derivação (P5) |
| PLANO | 556 | "ver L517" (URL na L505) | apontar para a seção |
| ADR-002 | 65–69 | itens 6 e 7 no spike | mover para "Experimentos"; manter 8–10 no spike |
| TASK-001 | 7–9 | sem "rota decidida" | acrescentar |
| ASR-001 | 8–9 | "Final: ≥ 130" duplicado | apagar uma |
| ASR-001 | nova seção | gate sem dono | **"Gate de não inferioridade":** Newcombe/Wilson; mesmo build de harness e grader; N = menor N com poder ≥ 80% para o p medido, mínimo 36; orçamento em tokens ou timeout escalado (V6-1); `passed_if_graded`; comando de lançamento do MTPLX (V6-2) |
| ASR-001 | 19 | 86.016 | janela do servidor no lançamento de referência (hoje 65.536), conferida sem swap (V6-3) |
| ASR-001 | 32 | `decode_bench` sem parâmetros | prompt ~1K, 256 gerados, `temperature 0`, thinking off, `max_tokens` fixo; prefill 1K/8K/32K |
| ASR-002 | 63 | golden tests só GDN e QSA | "+ PLE + cabeça MTP" |
| SPEC-001 | 8 | falta `enable_thinking` | acrescentar; decidir `depth`/`frequency_penalty` |
| SPEC-001 | 31 | "só lido se thinking ligado" × L37 | presença decide on/off; nível só do topo e só com thinking ligado (V6-5) |
| SPEC-001 | 34, 41 | `thinking` string × `thinking.budget_tokens` objeto | renomear a extensão ou tirar a L41 |
| SPEC-001 | 37 | extensão `thinking` fora da cadeia | inserir abaixo do `reasoning_effort` |
| SPEC-001 | 40 | segunda precedência do teto | apagar (a L38 vale) |
| SPEC-001 | 52–54 | `indexer_budget` carga × request | escolher um; alinhar o PRD-004 L47 |
| SPEC-002 | 33–42 | slots sem formas | tabela da v5 §4.1 com `C_conv = 8192` |
| SPEC-002 | 40 | "~63 MB/seq" num slot | "2 MiB/camada; ~63 MB nas 30 camadas" |
| PRD-002 | 13, 43 | "teto por effort, como no MTPLX" | "como no braço MTPLX de referência (V6-2); no MTPLX de fábrica, sem teto" |
| TASK-000 | 10 | casos históricos não nomeados | "append-only fora de sincronia; restore de sub-prefixo herdando `pooled`" |
| TASK-000 | 15 | `decode_bench` sem parâmetros | igual ao ASR-001 L32 |
| TASK-000 | 17 | sem regra de N e sem regra de timeout | "aplicar o gate do ASR-001 (N3, V6-1); só depois de fixado o lançamento (V6-2)" |
| TASK-000 | 18 | só a metade 1 | + `s2` no MTPLX com reuso desligado + regra de decisão (v5 4.3) |
| TASK-000 | nova | — | "fixar e registrar o comando de lançamento do MTPLX de referência" (V6-2/V6-3) |
| MVP | 28 | "decisão 4.2" (seção de revisão) | "TASK-000 item 18" |
| V1 | 10–11 | linhas com 2 células | acrescentar "decode_bench" |

**`grep` para a próxima conferência** (deve voltar vazio):
```
grep -rnE "microbench \(firme\)|\+30-50%|snapshot de estado GDN|rollback de estado GDN|ver L517|decisão 4\.2|1\.5-3 semanas|Só lido se thinking|thinking\.budget_tokens > |reasoning\.max_tokens > thinking|como no MTPLX\)|~63 MB/seq\)" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks}
grep -nE "^(6|7)\. Testar no MTPLX" docs/ADRs/002-language-choice.md
```
**Conferência manual que o `grep` não pega:** (1) o ASR-001 tem a seção do gate com os cinco elementos da tabela; (2) a SPEC-002 tem as formas por slot; (3) "Decidir rota" está no checklist da Fase −1 do PLANO e do ADR-002; (4) a SPEC-001 tem uma só cadeia de precedência para o liga/desliga e uma só para o teto; (5) o comando de lançamento do MTPLX está registrado.

---

## 4. Ressalvas detalhadas

### 4.1 (Alta) V6-1: como a estimativa foi feita
Entrada: os 36 JSONs `*s2_kv_wal.json` de `runs_high_toggles`, `runs_xhigh_toggles` e `runs_hkit_toggles_v3` (o mesmo conjunto do `REPORT_BY_EFFORT.md`): 32 passes, 4 timeouts. Para cada pass, `novo_tempo = elapsed_s − tok_output/tok_s + tok_output/v`, com corte em 600 s. Resultado: 29/32 a 40 tok/s, 29/32 a 50 tok/s e 30/32 a 57 tok/s. Os passes perdidos são os de maior saída (22K, 29K e 32K tokens). A estimativa é grosseira: não modela o prefill nem o thinking proporcional à velocidade. Mas a direção não depende disso, porque um corte em relógio sempre penaliza o braço mais lento.

Poder do gate (aproximação normal, δ = −20 pp, α = 0,05 unilateral):

| p MTPLX | p engine | N por braço | Poder |
|---|---|---|---|
| 0,89 | 0,89 | 36 | 85% |
| 0,89 | 0,81 | 36 | 40% |
| 0,89 | 0,81 | 50 | 50% |

Com orçamento em tokens igual nos dois braços, a tarefa passa a medir qualidade, e o poder volta à primeira linha.

### 4.2 (Alta) V6-2: comando de referência a registrar
Valores das rodadas de base (`REPORT_XHIGH_VS_LOW.md:3`): `--context-window 65536 --ssd-session-cache on --clear-cache-every 1024 --agent-thinking-budget auto`, com `--depth` no padrão (3). Confiram na TASK-000 se esse é o lançamento atual e registrem o comando junto com o commit do MTPLX. O engine precisa reproduzir três dessas escolhas: a janela, o teto por effort (só em requests com tools) e a profundidade.

---

## 5. Próximos passos (ordem)

1. **Hoje (10 min):** V6-4. Tirar os itens 6 e 7 do spike no ADR-002, devolver a rota à Fase −1 no PLANO e acrescentar "rota decidida" à TASK-001. **Começar a Fase −1 e a TASK-000 (itens 1–16, 18–21).**
2. **Hoje ou amanhã (~2–3 h de edição):** escrever a seção do gate no ASR-001 (Newcombe, mesmo build, regra de N, V6-1 e V6-2/V6-3), os parâmetros do `decode_bench`, a SPEC-001 (V6-5) e as formas da SPEC-002. Rodar o `grep` da seção 3 até voltar vazio.
3. **Antes do item 17 da TASK-000:** fixar e registrar o comando de lançamento do MTPLX de referência e decidir a regra de timeout (V6-1). Só então medir o `s2`/`e1`.
4. **Liberar a Fase 0** quando a TASK-000 passar nos critérios de aceite e os passos 1–3 estiverem feitos, sem nova rodada completa: basta o `grep` vazio e a conferência manual dos cinco pontos.
5. **Com o inventário de ops (itens 19–20):** refazer o cronograma a partir das fases e decidir o reuso de prefixo no MVP.
