---
id: REV-2026-12-10-V7
title: "Validação do plano do inference engine — v7 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v7 (2026-12-10)

Revisão independente dos 16 documentos (`PLANO_ENGINE.md`, `ADRs/001–002`, `vision/{MVP,V1,FINAL}.md`, `PRD-001` a `PRD-004`, `SPEC-001`, `SPEC-002`, `ASR-001`, `ASR-002`, `TASK-000`, `TASK-001`) e do `HANDOFF.md`, depois das correções que fecharam a v6. As linhas citadas referem-se ao estado dos arquivos às 00:35–00:36 (últimos `mtime`: `PLANO_ENGINE.md` 00:35:46 e `HANDOFF.md` 00:36:02). Nenhum documento do plano foi editado nesta revisão.

Fatos conferidos no disco nesta rodada:
- **Os dois `grep` da v6 voltam vazios.** O de resíduos da §3 e o `^(6|7)\. Testar no MTPLX` no ADR-002 terminaram com `rc=1` e nenhuma linha.
- **A TASK-000 continua sem começar.** Não existe `bench/decode_bench.py`, e `docs/benchmarks/` e `docs/learnings/` estão vazios.
- **O serviço `local.mtplx.qwen4` roda com `--depth 2`, não 3.** O plist ativo (`~/Library/LaunchAgents/local.mtplx.qwen4.plist`, `mtime` 2026-12-08 15:40:07) e o `/health` do servidor em execução (`depth = 2`, PID 84202, iniciado em 2026-12-09 22:53:16) concordam nisso. O backup `plist.bak-pre-idletrim` também usa `--depth 2`. **Nenhum artefato mostra profundidade 3.** O "3" do ASR-001 L94, da TASK-000 L29 e do HANDOFF L23/L81 é o padrão do *backend* (`draft_control.default = 3`), não o valor do serviço.
- **O plist tem bem mais coisas do que o ASR-001 lista.** Programa: `/opt/homebrew/var/mtplx/venv-2.13.3/bin/python -m mtplx.server.openai`. Flags: `--model <caminho do pack>`, `--backend-id qwen4_exp`, `--model-id mtplx-qwen4-35b-a3b-bare-speed`, `--profile turbo`, `--context-window 65536`, `--clear-cache-every 1024`, `--allow-swap`, `--prefill-chunk-tokens 2048`, `--ssd-session-cache on`, `--ssd-session-cache-max-size 16G`, `--warmup-tokens 16`, `--host 127.0.0.1 --port 8010`, `--default-temperature 1.0`, `--default-top-p 0.95`, `--no-auth`, `--agent-thinking-budget auto` e `--depth 2`. Variáveis de ambiente: `PYTHONPATH=/Users/shibuka/Projetos/MTPLX`, `MTPLX_SESSION_BANK_MAX_BYTES=auto`, `MTPLX_IDLE_CLEAR_CACHE_AFTER_S=30`, `MTPLX_PREFILL_CHUNK_SIZE_DENSE=2048`, `MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY=1`, `MTPLX_THINKING_NOVELTY_CLOSE=1`, `MTPLX_QWEN4_MOE_FIXED_VERIFY=1` e `MTPLX_QWEN4_FIXED_M_MIN_DEPTH=2`. O perfil `turbo` ativa mais ~45 variáveis `MTPLX_*` (`/health › profile.env`).
- **O MTPLX em execução tem código fora de commit.** O HEAD é `3e6782b` (2026-12-09 18:45). Há diff não commitado em `mtplx/server/openai.py` (L39767–39775, palavras "off" do `reasoning_effort`) e em `mtplx/server/request_policy.py` (L858). Esses arquivos mudaram às 22:52 e o servidor subiu às 22:53:16, então ele roda com o diff. Registrar só o commit não reproduz o servidor.
- **O orçamento em tokens não existe no harness.** O `run_one.py` não tem `max_response_tokens` nem um `maxTokens` para o pi (L225–255; só o OpenCode recebe `maxTokens: 16384`, L315). O grade-on-timeout já existe, mas o campo se chama **`graded`** (L937–941 e L974), não `passed_if_graded`.
- **O JSON do `run_one.py` não tem o campo `build`** que o ASR-001 L64 manda registrar. `harness_yaml_hash` e `hkit_features` saem `null` quando o harness é `pi` (L1000–1002).
- **Nenhuma das runs de base esteve livre de swap a 65.536.** As 36 runs de `s2` (`runs_{hkit_toggles_v3,xhigh_toggles,high_toggles}`) têm `hw_peak_swap_mb` entre 1.388 e 5.165 MB. Esse campo mede o swap **do sistema** (`mtplx_trace.py:97–100`, que lê `host_swap.raw "used=…M"`), não o do servidor.
- **O p ≈ 0,89 do `s2` (32/36) mistura configurações.** Ele soma 3 efforts (`low`, `xhigh` e `high`), 12 braços de harness (`pi` e `pi-hkit` com toggles diferentes) e pelo menos 5 builds do hkit (`REPORT_BY_EFFORT.md:6–10`). Também foi medido com o `run_one.py` antigo (sem `graded` nem `sampling` no JSON) e com corte de 600 s.
- **As formas da SPEC-002 batem com o código e com o pack.** `C_conv = 2·16·128 + 32·128 = 8192`. A PLE conv tem `hc_hidden = 4 × 2048 = 8192` canais (`qwen4_exp.py:6267–6279`) e `(4−1) × 3 = 9` posições. `ple_layer_ids = [2]` é one-indexed, o que dá o índice 1 em 0-based (`qwen4_exp.py:125, 171–173`). O pack declara `mtp_depth_max = 3` (`mtplx_runtime.json`), embora o `/health` anuncie máximo 5 para o controle de draft.

---

## 1. Veredito geral

**Fase −1: APROVADA, pode começar.** O PLANO L240–248 e o ADR-002 L57–67 têm os mesmos 8 itens, na mesma ordem, e "Decidir rota" e "Registrar no ADR-002" voltaram ao spike. Os itens 6 e 7 da v5 estão só em "Experimentos" (PLANO L250–252, ADR-002 L69–71), e a TASK-001 L9 exige "Rota decidida". Resta uma ressalva de conteúdo de severidade média (V7-11): o critério de rota "falta `metal_kernel` ou `gather_qmm` na API C" não tem um passo no spike que o confira, e "overhead > 2×" e "≤ 10%" não dizem contra o quê. Isso não impede o início do spike. Só precisa estar escrito antes do item 7.

**TASK-000: APROVADA para os itens 1–15 e 19–21. Os itens 16, 17, 18 (metade 2) e 22 ficam parados até V7-1, V7-2 e V7-3.** Os itens independentes do servidor (hooks, flags de fusão, dumps, golden tests, scripts, inventário) podem rodar hoje. O item 16, porém, mede o tok/s de referência e depende da configuração de lançamento: `--depth`, `--profile` e as variáveis de ambiente mudam o tok/s. O HANDOFF L45 libera os itens 1–16 agora. **O item 16 tem de esperar o item 22.**

**Fase 0: NÃO LIBERADA.** O motivo principal é o mesmo da v6: **a TASK-000 não foi executada** e a Fase −1 não foi concluída. Nenhuma edição de texto substitui isso. Esta rodada achou também **três problemas de alta severidade no gate** (V7-1 a V7-3). Eles não bloqueiam o *início* da Fase 0, mas bloqueiam o item 17 da TASK-000, que é critério de aceite dela e, portanto, da liberação. O HANDOFF L49 diz que basta "o `grep` vazio e a conferência manual dos 5 pontos (ambos já executados)". **A conferência manual do ponto 5 ("comando de lançamento registrado") reprova:** o comando registrado não é o do serviço (V7-1).

O padrão confirmou a previsão da v6. A limpeza mecânica está completa e as cinco correções pedidas estão no disco. O que sobra é conteúdo que só aparece quando se compara o texto com o artefato real: o plist, o `/health`, o JSON do `run_one.py` e o cálculo de poder exato.

### Status das correções declaradas
| # | Correção | Status | Evidência |
|---|---|---|---|
| 1 | Seção do gate no ASR-001 | ✅ existe / ⚠ conteúdo | ASR-001 L46–98. Os cinco elementos estão lá (ver P-a), mas três estão errados ou não são executáveis (V7-1, V7-3, V7-4) |
| 2 | Parâmetros do `decode_bench` | ✅ | ASR-001 L33–39 e TASK-000 item 15 (L22), idênticos. Falta fixar o prompt e o caso "com thinking" (V7-10) |
| 3 | 65.536 e 86.016 = cliente | ✅ texto / ⚠ protocolo | ASR-001 L18–20 e L90, SPEC-001 L50, PLANO L31, TASK-000 L29. O protocolo de swap não se sustenta (V7-7) |
| 4a | KV com snapshot completo | ✅ | PLANO L44, L74, L75, L287, L306 |
| 4b | Rota/ADR fora de "Experimentos" | ✅ | PLANO L247–248 (Fase −1) e L250–252 (só os experimentos) |
| 4c | Derivação do cronograma | ✅ mlx-c / ⚠ do zero | PLANO L334. A linha "do zero" (L331) não segue a própria derivação (V7-12) |
| 4d | 22 sub-tarefas | ✅ | PLANO L256 e TASK-000 L8–29 (22 itens, contados) |
| 5a | PRD-004 × `indexer_budget` | ✅ | PRD-004 L47 e SPEC-001 L52 concordam: perfil de carga no engine, parâmetro de request no MTPLX |
| 5b | TASK-000 item 22 | ✅ existe / ✗ valor | L29 diz `--depth 3`, mas o serviço usa 2 (V7-1) |
| 5c | HANDOFF atualizado | ⚠ | L21–24 atualizados, mas L52–53 ainda dizem "pendente V6-1/2/3" e "item 17 bloqueado até V6-1/2". L81 (`--depth 3`) e L83 ("poder volta a 85%") estão errados (V7-13) |

### Status das pendências da v6
| # | Status | Observação |
|---|---|---|
| V6-1 timeout | ⚠ escrita, não decidida | ASR-001 L71 diz "escolher uma e registrar". Ninguém escolheu, e a opção preferida não existe no harness (V7-3) |
| V6-2 lançamento | ✗ | Registrado com a profundidade errada e sem as variáveis de ambiente, o perfil, o interpretador e o diff (V7-1) |
| V6-3 contexto | ✅ texto / ⚠ | 65.536 aparece de forma coerente. Mas a regra "`hw_peak_swap_mb = 0`" também reprova a 65.536 (V7-7) |
| V6-4 rota | ✅ | PLANO L247, ADR-002 L66 e TASK-001 L9 |
| V6-5 SPEC-001 | ✅ | L8 (`enable_thinking`, `depth`/`frequency_penalty` ignorados), L31, L34, L37 e L38. As antigas L40/L41 saíram. Fica um resíduo baixo (V7-15) |
| V6-6 Fase 4 | ✅ | PLANO L300 |
| V6-7 números | ✅ | SPEC-002 L40, PLANO L22 e L558, ASR-002 L63, V1 L10–11 (3 células) e TASK-000 L66 = PLANO L256 |
| B1 `decode_bench` | ✅ | PLANO L21 e ASR-001 L33–39 |
| B4/N1 formas | ✅ | SPEC-002 L37–42, conferidas contra o código (acima) |
| v5 4.2 prefixo | ⚠ | MVP L28 aponta para a TASK-000 item 18 ✅. A regra de decisão do item 18 é incompatível com a V6-1 (V7-9) |
| v5 4.3 TASK-000 | ⚠ | Itens 15, 17 e 18 ✅ no texto. Os casos históricos foram para o item **9** (GDN), e não para o 10 (QSA), onde pertencem (V7-8) |
| v6 P4.2/P4.3 | ✗ (baixa) | Ficaram de fora: "Fase 3: interface + teste com cache vazio da cabeça MTP; teste real na Fase 5" e "rota do zero: o gate do MVP pode exigir parte da Fase 4". Não estavam na tabela da §3 da v6 |

---

## 2. Respostas às perguntas

### (a) A seção do gate tem os cinco elementos?
**Sim, os cinco estão presentes.** Três não funcionam como estão.
1. **Newcombe/Wilson** (L53–54): presente, mas **o nível de confiança não está fixado** (V7-4). "α = 0,05 unilateral" equivale a um IC **bilateral de 90%**. Quem implementar com o padrão das bibliotecas (95% bilateral) testa com α = 0,025, e o poder com p = 0,89 e N = 36 cai para **72%** (cálculo exato abaixo). O "valor-p" da L55 não sai do intervalo de Newcombe: é preciso escolher um teste (por exemplo, Farrington–Manning ou Miettinen–Nurminen) ou tirar o valor-p.
2. **Mesmo build** (L64–68): presente, mas **o campo `build` não existe** no JSON do `run_one.py`. `harness_yaml_hash` e `hkit_features` saem `null` para o `pi`. E o gate não diz **qual harness, qual effort e quais features** (V7-2).
3. **Regra de N** (L57–61): está correta na forma. O exemplo da L60 está errado (V7-5).
4. **Orçamento/timeout** (L70–75): presente, mas sem decisão. A opção preferida não tem implementação nem valor, e o campo citado tem outro nome (V7-3).
5. **Comando de lançamento** (L77–98): presente, mas não reproduz o serviço (V7-1, abaixo).

### (b) O comando de lançamento está fixo e é reproduzível?
**Não.** São quatro motivos:
- **A profundidade está errada:** a tabela diz `--depth 3 (padrão)` (L94), mas o serviço e o `/health` mostram **2**. O plist com `--depth 2` é de 2026-12-08 15:40. As suítes `xhigh` (início 15:41, primeiro JSON 15:48) e `high` (16:16 em diante) rodaram depois dele. A suíte `low` (`v3`, 10:51–15:07) rodou antes, com um plist que não foi preservado, então a profundidade dela **não foi verificada**. No MTP com amostragem exata, a profundidade não muda a distribuição, mas muda o tok/s. Isso afeta o gate da V1 ("≥ MTPLX") e a regra de timeout escalado.
- **`launchctl kickstart -k` não fixa nada.** O comando reinicia o que o plist disser naquele momento, e o plist mudou pelo menos três vezes em cinco dias (`.bak` de 12-05, `.bak-pre-idletrim` de 12-08 10:47 e o atual de 12-08 15:40). O que precisa ser congelado é o **conteúdo** do plist: `ProgramArguments` **e** `EnvironmentVariables`.
- **Faltam itens que mudam o comportamento:** `--profile turbo`, `--allow-swap`, `--prefill-chunk-tokens 2048`, `--ssd-session-cache-max-size 16G`, `--default-temperature 1.0`/`--default-top-p 0.95` e as 8 variáveis de ambiente listadas nos fatos. `MTPLX_QWEN4_FIXED_M_MIN_DEPTH=2` e `MTPLX_QWEN4_MOE_FIXED_VERIFY=1` mudam o caminho de verify (`qwen4_fixed_verify.py:154–188`). `MTPLX_THINKING_NOVELTY_CLOSE=1` não aparece em nenhum `.py` do checkout: o efeito **não foi verificado**.
- **Código:** o interpretador é o venv `2.13.3`, mas `PYTHONPATH` aponta para o checkout (`/Users/shibuka/Projetos/MTPLX`, o mesmo diretório que `mtplx`, porque o APFS não diferencia maiúsculas). O checkout está em `3e6782b` **com diff não commitado**, e esse diff está carregado no servidor em execução. "Registrar o commit" (TASK-000 item 22) não basta: é preciso o commit e o hash do `git diff`, ou um commit do diff.

O item 22 ainda pergunta qual é o binário/subcomando. A resposta é `…/venv-2.13.3/bin/python -m mtplx.server.openai`. A linha "modelo `mtplx/mtplx-qwen4-35b-a3b-bare-speed`" (L88) é o `provider/id` do **cliente** (`run_one.py --model`). No servidor, o modelo é `--model <caminho do pack>` mais `--model-id mtplx-qwen4-35b-a3b-bare-speed`, e o `/v1/models` responde `mtplx-qwen4-35b-a3b-bare-speed`. Porta 8010 ✅ e janela 65.536 ✅ (o `/v1/models` mostra `context_length 65536`).

### (c) O 65.536 é coerente em todos os documentos e com o protocolo de memória?
**Nos documentos, sim:** ASR-001 L18–20 e L90, SPEC-001 L50, PLANO L31, TASK-000 L29 e HANDOFF L24/L81. O FINAL L18 ("Contexto máximo ≥ 262K") e o PRD-004 L27–29 tratam de máximo e de YaRN, não do padrão, então não há contradição.

**Com o protocolo de memória, não** (V7-7). O ASR-001 L19 só aceita 86.016 se `hw_peak_swap_mb = 0`, mas o mesmo critério reprova a 65.536: as 36 runs de base têm de 1,4 a 5,2 GB de swap, e o `REPORT_BY_EFFORT.md:146` registra 5,15 GB numa suíte. O argumento da V6-3 ("a referência pode entrar em swap e o '−2 GB' fica sem significado") vale também para 65.536. Além disso, o campo mede o swap **do sistema**, que não volta a zero sem reboot, e o plist tem `--allow-swap`. Do jeito que está escrito, o critério é inatingível ou mede a máquina, não o servidor. Mais um ponto: o ASR-001 L20 exige `contextWindow` do cliente = janela do servidor, mas o `run_one.py` usa 86.016 por padrão (L861) e **nenhum item da TASK-000 manda passar `--context-window 65536` ao `run_one.py`**.

### (d) A regra de N e o poder estão corretos para o p medido?
**A regra está certa. O exemplo e o p de referência, não.** Fiz o cálculo exato por enumeração binomial com o intervalo de Newcombe (hybrid score), δ = 20 pp e N igual nos dois braços (script em §4.1):

| p MTPLX | p engine | N = 36, normal | N = 36, Newcombe IC 90% | N = 36, Newcombe IC 95% | N mín. (IC 90%) | N mín. (IC 95%) |
|---|---|---|---|---|---|---|
| 0,89 | 0,89 | 85,7% | **83,4%** | 72,5% | 34 → **36** | 43 |
| 0,81 | 0,81 | 69,8% | 69,7% | 59,4% | **47** | 59 |
| 0,89 | 0,81 | 41,7% | 40,8% | 29,8% | 110 | 140 |
| 0,70 | 0,70 | 58,2% | 60,8% | 47,7% | 63 | 80 |
| 0,50 | 0,50 | 52,1% | 54,7% | 45,3% | 73 | 96 |

Erro tipo I exato no limite (p_engine = p_ref − 20 pp, IC 90%): 5,2–5,3%. O teste está calibrado.

- **"N = 36 dá ~85%" (L59)** vale só com IC de 90% (83%). Com IC de 95%, não passa de 80% (V7-4).
- **"Com p ≈ 0,81, N = 36 cai para ~40%" (L60) está errado.** Os 40% são do cenário da v6 em que os braços **diferem** (0,89 contra 0,81). Com os dois braços em 0,81, o poder é ~70% e o N mínimo é 47 (V7-5). Escrevam que o poder é calculado sob `p_engine = p_MTPLX`.
- **O p = 0,89 não serve de referência.** Ele mistura 3 efforts, 12 braços e várias builds, com corte de 600 s e grader antigo (V7-2). Com orçamento em tokens, o próprio p_ref muda: os passes de 22K, 29K e 32K tokens podem cair, dependendo do orçamento. Se o p_ref cair para ~0,8, N = 36 já não basta. O "poder volta a 85%" do HANDOFF L83 não tem base.
- **O gate é vazio quando o p_ref é baixo.** Com o `e1` em 2/36, um engine com **0/36** passa: o limite inferior fica em −15,5 pp, acima de −20 pp. O `e1` é só informativo, então aqui isso não pesa. Mas o gate de **tool-calling end-to-end** (ASR-001 L48, PLANO L27, SPEC-001 L86) não tem métrica, conjunto de tarefas nem p definidos, então a regra de N não tem como ser aplicada (V7-6).
- **Independência:** "seed fixo" está na config de teste (HANDOFF L41, SPEC-001 L19, PRD-001 L34), mas o gate trata as N runs como Bernoulli independentes. Com seed fixa e servidor determinístico, as N runs não são amostras independentes. Escrevam: "seeds distintas por run, a mesma lista de seeds nos dois braços" (V7-2).

### (e) A Fase −1 e a TASK-000 têm itens duplicados ou fora de ordem?
**Fase −1: não há duplicatas, e a ordem está correta** (PLANO L241–248 = ADR-002 L60–67). Falta um passo (V7-11). O PLANO tem duas seções "Experimentos" (L250–252 e L320–324): os itens não se repetem, mas o PRD-002 só aparece na segunda (baixa).

**TASK-000: não há duplicatas, mas há quatro problemas de ordem e de critério** (V7-8):
1. **O item 16 (medir o MTPLX no `decode_bench`) vem antes do item 22 (fixar o lançamento).** O tok/s depende de `--depth`, `--profile` e das variáveis de ambiente. O item 17 já diz "só depois do 22", e o 16 precisa dizer o mesmo. O HANDOFF L45 libera os itens 1–16 agora.
2. **Os casos históricos estão no item errado.** "Append-only fora de sincronia" e "restore de sub-prefixo herdando `pooled`" estão no item **9 (GDN)**, mas são falhas do cache do **QSA** (SPEC-002 L57–59). O item 10 (QSA) não os menciona, e o HANDOFF L17 diz "item 10".
3. **Os critérios de aceite (L31–49) não cobrem os itens 18 e 22.** Como a Fase 0 é liberada quando "a TASK-000 passar nos critérios", hoje ela pode ser liberada **sem o comando de lançamento fixado** e sem a decisão de reuso de prefixo.
4. **O item 17 e o critério L46 fixam "N = 36"**, enquanto o ASR-001 manda calcular N pelo p medido. Escrevam: "N piloto = 36; N do gate pela regra do ASR-001".

### A Fase 0 pode ser liberada?
**Não.** Pela ordem de peso:
1. A TASK-000 não foi executada (critério desde a v4).
2. A Fase −1 não foi executada.
3. O braço de referência do gate não está fixado de verdade (V7-1), e a regra de orçamento não foi decidida nem é executável na forma preferida (V7-3). Os dois bloqueiam o item 17, que é critério de aceite.

**Não há bloqueante de texto para o *início* da Fase −1 nem dos itens 1–15 e 19–21 da TASK-000.**

---

## 3. Resíduos e ressalvas novas (linhas a corrigir)

| ID | Sev. | Documento | Linha | Problema | Correção |
|---|---|---|---|---|---|
| V7-1 | **alta** | ASR-001 | 78–98 | `--depth 3`, mas o serviço usa **2**. Faltam `--profile turbo`, `--allow-swap`, `--prefill-chunk-tokens`, `--default-temperature/top-p`, as 8 variáveis de ambiente, o interpretador e o diff não commitado. `kickstart -k` reinicia o que o plist disser na hora | Copiar `ProgramArguments` e `EnvironmentVariables` do plist **literalmente** (ou versionar o plist no repo, com sha256). Registrar commit + hash do `git diff` (ou commitar o diff). Corrigir `--depth` para 2, ou decidir 3 e remedir. Trocar "modelo" por `--model <caminho>` / `--model-id` (o `mtplx/…` é do cliente) |
| V7-1 | **alta** | TASK-000 | 29 | `--depth 3`; "conferir binário/subcomando" | `--depth 2`; o binário é `venv-2.13.3/bin/python -m mtplx.server.openai`; registrar commit **e diff** |
| V7-1 | média | HANDOFF | 23, 81 | `--depth 3` | 2 (ou "a confirmar no item 22") |
| V7-2 | **alta** | ASR-001 | 59, 63–68 | O gate não fixa harness, effort nem `hkit_features`. O p ≈ 0,89 mistura 3 efforts × 12 braços × ≥5 builds. O campo `build` não existe. Não há regra de seeds | Fixar: harness (`pi` ou `pi-hkit` com features X), `--thinking` Y, conjunto de tarefas e lista de seeds distintas (a mesma nos dois braços). Trocar `build` por campos que existam ou que o item 17 passe a gravar (sha do `run_one.py`, versão do hkit). Marcar 0,89 como "histórico, não referência" |
| V7-3 | **alta** | ASR-001 | 71–75 | "Escolher uma" sem escolha. `max_response_tokens` não existe no `run_one.py` e não diz se é por request ou por tarefa (acumulado) nem tem valor. O campo é `graded`, não `passed_if_graded` | Decidir agora. Se for tokens: orçamento **acumulado por tarefa**, com valor (por exemplo ≥ 34K, o teto observado em 600 s, `REPORT_BY_EFFORT.md:129`), mais um item novo na TASK-000 para implementar no `run_one.py`. Se for o fallback: o braço MTPLX = 600 s, executável hoje. Renomear para `graded` |
| V7-4 | média-alta | ASR-001 | 52–55 | Nível do IC de Newcombe não fixado (90% bilateral × 95%); "valor-p" sem teste definido | "IC de Newcombe **bilateral de 90%** (= limite inferior unilateral de 95%)"; valor-p por Farrington–Manning, ou remover |
| V7-5 | média | ASR-001 | 59–60 | "p ≈ 0,81 → ~40%" errado (40% é 0,89 × 0,81); hipótese do cálculo não declarada | "Poder calculado sob p_engine = p_MTPLX. Com p = 0,81: ~70%, N mínimo 47. Com p_MTPLX = 0,89 e p_engine = 0,81: ~41%" |
| V7-5 | média | HANDOFF | 83 | "com orçamento em tokens o poder volta a 85%" | "o orçamento muda o p_ref; recalcular N depois do item 17" |
| V7-6 | média | ASR-001 / PLANO / SPEC-001 | 48 / 27 / 86 | Tool-calling end-to-end sem métrica, sem tarefas e sem p. O gate é vazio quando p_ref < δ (0/36 passa contra 2/36) | Definir a métrica (por exemplo, fração de runs sem falha de protocolo de tool call nas 4 tarefas) ou fundir com o gate do `s2`. Acrescentar: "se p_ref < 0,3, o gate não se aplica (métrica informativa)" |
| V7-7 | média-alta | ASR-001 | 19, 21, 39 | `hw_peak_swap_mb = 0` não acontece a 65.536 (base: 1,4–5,2 GB) e o campo mede o swap do sistema. O plist tem `--allow-swap` | Trocar por "Δswap (fim − início) = 0 na janela da medição", ou medir a memória logo depois do boot. Reportar o swap inicial. Para `peak_phys_gb`, exigir Δswap = 0 nos dois braços |
| V7-7 | média | TASK-000 | 17, 22 | Nada manda alinhar o `contextWindow` do cliente (o padrão do `run_one.py` é 86.016, L861) | "`run_one.py --context-window 65536` nos dois braços" |
| V7-8 | média | TASK-000 | 23 | O item 16 mede o tok/s de referência antes do item 22 | "só depois do item 22"; o mesmo no HANDOFF L45 |
| V7-8 | média | TASK-000 | 16, 17 | Os casos históricos do QSA estão no item 9 (GDN) | Movê-los para o item 10 |
| V7-8 | média | TASK-000 | 31–49 | Sem critério para os itens 18 e 22 | "[ ] Comando de lançamento congelado (plist + commit + diff) e idêntico ao ASR-001" e "[ ] Decisão de reuso de prefixo registrada" |
| V7-8 | baixa | TASK-000 | 24, 46 | "N = 36" fixo | "N piloto = 36; N do gate pela regra do ASR-001" |
| V7-9 | média | TASK-000 | 25 | Com orçamento em tokens, desligar o reuso no MTPLX só muda a velocidade, então "a taxa cair além de δ" nunca dispara | Decidir por TTFT/tempo por turno (`trace_avg_ttft_s`, wall por step) ou declarar que a metade 2 roda com o corte de 600 s |
| V7-10 | média | ASR-001 | 37 | "Prompt de ~1K tokens" sem arquivo fixo (a aceitação do MTP depende do conteúdo); "≥ MTPLX" sem margem de ruído; estado térmico não controlado (`REPORT_BY_EFFORT.md:144`) | Versionar os prompts (sha256); gate "mediana_engine ≥ mediana_MTPLX × (1 − ε)" com ε a calibrar no item 16; registrar `thermal_pressure` e esperar o resfriamento entre braços |
| V7-10 | média | V1 / PLANO / FINAL | 11 / 22, 370 / 11 | "com thinking" medido no `decode_bench`, que é definido com thinking off (ASR-001 L37) | Definir a variante (por exemplo, `reasoning_effort=low`, 256 tokens contando o raciocínio) no ASR-001, ou tirar as linhas |
| V7-11 | média | PLANO / ADR-002 | 247 / 66 | Critério de rota sem passo que o confira; "> 2×" e "≤ 10%" sem base | Novo passo: "conferir no header do mlx-c `mlx_fast_metal_kernel` e `gather_qmm`"; "overhead de dispatch do braço mlx-c > 2× o do braço Metal direto"; "diferença em GB/s efetivos" |
| V7-12 | baixa | PLANO | 331, 334 | A linha "do zero" não segue a derivação: MVP 18,5–28 → tabela 20–30 (+7%); V1 25,5–38 → 40–56 (+50%) | Recalcular, ou escrever "do zero: margem maior pela incerteza da Fase 0" |
| V7-13 | baixa | HANDOFF | 17, 52–53 | "item 10"; "pendente V6-1/2/3"; "item 17 bloqueado até V6-1/2 decididas" | Atualizar |
| V7-14 | baixa | PLANO / vision | 24, 27, 372 / MVP 14–15, V1 13/15, FINAL 13/15 | "δ = −20 pp", contra o ASR-001 "δ = 20 pp, limite > −δ" | Uma convenção só: "margem δ = 20 pp" |
| V7-15 | baixa | SPEC-001 | 38, 46–48, 52 | A cadeia do teto não termina no padrão do servidor (`auto` → por effort, só com tools); o título diz "afetam o KV cache", mas o `indexer_budget` "não invalida cache"; "Ver PRD-004 L47" aponta para uma linha | "… > chat_template_kwargs.thinking_budget > padrão do servidor (ASR-001)"; ajustar o título; apontar para a seção |
| V7-16 | baixa | ASR-001 / ASR-002 | 93 / 33 | O MTPLX mapeia `medium` → `low` no Qwen4 quando o cliente manda o effort (`openai.py:39821–39829`), então o "medium 3072" pode nunca valer. O `/health` anuncia `effort_levels [xhigh, medium, low]`, contra "xhigh, high, low, off (não medium)" | Conferir no item 8/22 qual effort chega ao `_AGENT_THINKING_BUDGET_BY_EFFORT` (**não verificado**) |
| V7-17 | baixa | PLANO | 284–300 | A v6 P4.2/P4.3 não foi aplicada | "Fase 3: interface + teste com cache vazio da cabeça MTP"; "rota do zero: o gate do MVP pode exigir parte da Fase 4" |

**`grep` para a próxima conferência** (deve voltar vazio):
```
grep -rnE "depth\` \| \`3|--depth 3|passed_if_graded|N = 36 cai para ~40%|poder volta a 85%|pendente V6-1/2/3" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks} HANDOFF.md
grep -nE "^9\..*append-only" docs/tasks/TASK-000-harness.md
```
**Conferência manual que o `grep` não pega:**
1. O bloco de lançamento do ASR-001 bate, flag por flag e variável por variável, com `launchctl print gui/$(id -u)/local.mtplx.qwen4`. Commit e diff registrados.
2. O ASR-001 diz qual harness, effort, features e seeds o gate usa, e o nível do IC.
3. A regra V6-1 foi **escolhida**. Se for tokens, existe o item da TASK-000 que a implementa.
4. O critério de memória não exige swap absoluto zero.
5. A TASK-000 tem critérios para os itens 18 e 22, e o item 16 depende do 22.

---

## 4. Ressalvas detalhadas

### 4.1 Cálculo de poder
Script: `/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/50f0b27e-646d-4b9e-bc0c-ed042a154450/scratchpad/power.py`. Ele enumera todos os pares (x₁, x₂) ~ Bin(N, p), calcula o limite inferior de Newcombe (hybrid score, Wilson por braço com z do nível escolhido) e soma a probabilidade de "limite > −0,20". A aproximação normal da v6 (85% para 0,89) se confirma (85,7%). O exato com IC de 90% dá 83,4%. A regra "mínimo 36" protege bem o caso p ≈ 0,89. **O risco está no p_ref real depois da V6-1:** qualquer valor abaixo de ~0,85 exige N > 36. Com N ≈ 47–63 por braço, o `s2` (~5–7 min/run) passa de 4–7 h por braço, e isso precisa entrar na estimativa da TASK-000 e do gate do MVP.

### 4.2 Por que a profundidade importa mesmo sem mudar a distribuição
O `/health` declara `exact_speculative_sampling` e `target_distribution_policy.exact = True`, então a profundidade não deve mudar o grade. Ela muda o tok/s, e isso alcança: (i) o gate da V1 (`≥ MTPLX no decode_bench`); (ii) o `tok_s_ref` do timeout escalado (ASR-001 L73); (iii) a referência do item 16. Com `MTPLX_QWEN4_FIXED_M_MIN_DEPTH=2`, o caminho de verify fixed-M também depende da profundidade (`qwen4_fixed_verify.py:154–158`, ganho de +24% medido em D3). Se o plano quiser D3, é uma decisão nova: tem de ser registrada e remedida, não "corrigida" no texto.

### 4.3 O que não foi verificado
- Com que plist/profundidade a suíte `low` (`runs_hkit_toggles_v3`, 2026-12-08 10:51–15:07) rodou. O backup preservado não bate com o `REPORT_POST_FIX.md:3`, que fala em 65.536 com SSD cache ligado.
- O efeito de `MTPLX_THINKING_NOVELTY_CLOSE=1`: a variável não aparece nos `.py` do checkout.
- Se o teto `auto` consulta o effort antes ou depois do mapeamento `medium → low`.
- Se o `mlx-c` expõe `mlx_fast_metal_kernel`/`gather_qmm` (mlx-c não instalado/consultado).
- O horário de início do PID (o `ps` foi bloqueado). Usei o `startup.started_at` do `/health`.

---

## 5. Próximos passos (ordem)

1. **Hoje:** começar a Fase −1 e os itens 1–15 e 19–21 da TASK-000. Nada no texto impede.
2. **Hoje (~1 h de edição), antes de qualquer medição no servidor:** V7-1 (congelar o plist, corrigir a profundidade, registrar commit + diff), V7-2 (harness, effort, features, seeds), V7-3 (escolher a regra de orçamento; se for tokens, abrir o item de implementação no `run_one.py`), V7-4 (IC de 90%) e V7-8.1 (item 16 depois do 22). Rodar o `grep` da §3.
3. **Item 22 → item 16 → item 17**, nessa ordem, com `run_one.py --context-window 65536` e o critério de swap da V7-7. Recalcular N pelo p medido (tabela da §2-d) antes de qualquer comparação com o engine.
4. **Antes de liberar a Fase 0:** a TASK-000 com os critérios novos (itens 18 e 22) e a Fase −1 registrada no ADR-002. Não é preciso uma rodada completa de validação: bastam o `grep` vazio e a conferência manual dos cinco pontos da §3.
5. **Médias e baixas (V7-5 a V7-17):** podem ser corrigidas junto com o passo 2 ou na primeira janela de edição depois do item 17. Nenhuma bloqueia a Fase −1.
