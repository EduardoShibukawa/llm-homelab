---
id: REV-2026-12-10-V12
title: "Validação do plano do inference engine — v12 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v12 (2026-12-10)

Esta é a revisão independente feita depois das correções da v11 (V11-1 a V11-4). As linhas citadas referem-se ao estado dos arquivos nesta rodada (`mtime`): `ASR-001-performance.md` 01:23:42, `TASK-000-harness.md` 01:23:55, `HANDOFF.md` 01:24:14, `PLANO_ENGINE.md` 01:11:28 e `ADR-002` 00:52:07. O PLANO e o ADR-002 não mudaram desde a v11. Nenhum documento do plano foi editado: este arquivo é o único escrito.

Não fiz nenhum request HTTP ao MTPLX, nem mesmo `GET /health`. Não reiniciei o serviço e não rodei o LiveBench. As leituras foram estas:
- `launchctl print gui/501/local.mtplx.qwen4`;
- código do checkout do MTPLX (`openai.py`, `session_bank.py`, `cold_tier.py`, `trace_record.py`) e do `bench/livebench/run_one.py`;
- a última linha do log de requests já existente `~/.mtplx/logs/request-log-8010.jsonl`, só para ver os nomes dos campos;
- hashes recalculados no disco.

## 0. Fatos conferidos no disco nesta rodada

- **O plist congelado continua idêntico ao ativo.** `bench/mtplx/local.mtplx.qwen4.plist` e `~/Library/LaunchAgents/local.mtplx.qwen4.plist` têm o mesmo sha256, `4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`, e o `cmp` não acha diferença. O hash é o mesmo do ASR-001 L114 e da L87 (`4cb1ee07…`). O `mtime` do plist ativo continua 2026-12-08 15:40:07.
- **O bloco XML do ASR-001 (L120–173) confere com o plist e com o `launchctl`.** Comparei por script (`plistlib` e regex):
  - `ProgramArguments` é igual nos três, com 37 strings.
  - `EnvironmentVariables` é igual, com 9 chaves. O bloco `environment` do `launchctl` só acrescenta `OSLogRateLimit` e `XPC_SERVICE_NAME`.
  - `WorkingDirectory` é `/Users/shibuka/Projetos/MTPLX`.
  - O serviço continua no PID 84202, com `state = running`, `keepalive | runatload` e `exit timeout = 5`.
- **O commit e o diff conferem.** O HEAD é `3e6782b28173969eeedf4de7210e49edbb83d4b5`. O diff mexe em `openai.py` (+6/−3) e `request_policy.py` (+1/−1). O sha256 do diff é `9191a744…fcb64bf` ✅. Os `mtime` não mudaram (22:52:46 e 22:52:58 de 2026-12-09).
- **O binário nativo confere.** O sha256 do `_engine.cpython-313-darwin.so` é `ce972b42…b1c1635` ✅.
- **O venv confere.** `pip freeze` (sem `--all`) dá `bdf481cb…c03d7` ✅. As versões são `mlx==0.32.2`, `mlx-metal==0.32.2` e `mlx-lm==0.31.3` ✅.
- **O pack confere: os 9 hashes da L183 batem byte a byte.** O `tokenizer_config.json` continua sem `chat_template` e não existe `.jinja`.
- **O harness não mudou.** `run_one.py` = `23a26633…c5a689` e `run_batch.py` = `7965df82…68bdf`.
- **Os contadores de Δ são expostos pelo `/health`, conferido só no código.** Em `openai.py:40525`, o handler `/health` publica `session_bank` (com `ram_hits`, `ssd_hits` e `cold_tier` aninhado; ver `session_bank.py:3528–3554`) e `ssd_session_cache` (`cold_tier.stats()`, que contém `restore_hits` e `restore_misses`; ver `openai.py:40659`). Isso fecha, pelo código, a dúvida do §4 da v11. O payload vivo não foi lido.
- **O MTPLX já grava, por padrão, um log por request com os dados do item 18.** O arquivo é `~/.mtplx/logs/request-log-8010.jsonl` (`openai.py:18458–18486`). É "default ON", nenhuma variável do plist o liga, e ele rotaciona em 64 MB (`openai.py:18454`); o arquivo atual tem 57 MB. Cada linha traz `prompt_tokens`, `cached_tokens`, `new_prefill_tokens`, `prefill_tok_s`, `prompt_eval_time_s`, `ttft_s`, `cache_source`, `session_cache_hit`, `ssd_cache_hit`, `ssd_cached_tokens` e `session_id`, sem conteúdo de prompt. Isso é relevante para a V12-3.
- **O desligamento pode passar do `exit timeout` do launchd.** O flush do cold tier no desligamento tem orçamento padrão de 10 s (`_shutdown_flush_timeout_s`, `openai.py:27359–27374`). O `exit timeout` do serviço é 5 s. Portanto, um `bootout` com escritas pendentes pode terminar em SIGKILL no meio de uma escrita. Como o diretório antigo vai para o backup, isso não contamina o braço, desde que o processo tenha saído antes do `mv` (V12-5).
- **A TASK-000 e a Fase −1 continuam sem execução.** Não existe `bench/decode_bench*`, `docs/benchmarks/` e `docs/learnings/` estão vazios, o `zig` não está instalado e o ADR-002 L57–68 continua com os mesmos 9 passos e sem resultado. O PLANO L240–249 é idêntico.

---

## 1. Vereditos

**Fase −1: APROVADO.** O escopo não muda desde a v8. Os 9 passos do ADR-002 L57–68 e do PLANO L240–249 são idênticos, e nenhuma ressalva desta rodada toca a Fase −1.

**TASK-000: APROVADO (itens 1–25).** Não há ressalva alta nem média. A ressalva média V11-1 foi corrigida: a fórmula da L97 está certa e as duas razões são > 1 para engine mais lento. O item 24 sai da ressalva e pode codificar a fórmula. As seis ressalvas desta rodada são baixas. Recomendo corrigi-las antes dos itens que tocam:
- **V12-1** (teste de sanidade do wrapper): antes de fechar o item 24.
- **V12-2** (mediana por tarefa): antes de fechar o item 24.
- **V12-3** (fonte do prefixo no item 18): antes do item 17, porque a metade 1 roda nas mesmas runs.
- **V12-4** (contadores de RAM): antes do item 17.
- **V12-5** (checagem de saída do processo): antes do item 17.
- **V12-6** (HANDOFF): cosmética.

Nenhuma delas muda a regra do gate. Por isso, corrigi-las não obriga a refazer a referência (L102).

**Fase 0: NÃO LIBERADA.** O motivo é o mesmo da v7 à v11, e não é de texto: a TASK-000 e a Fase −1 **não foram executadas**. A liberação depende dos critérios de aceite da TASK-000 (L36–58) e do resultado da Fase −1 registrado no ADR-002.

---

## 2. Conferência item a item (V11-1 a V11-4)

| # | Status | Evidência |
|---|---|---|
| **V11-1** razão de wall | ✅ / resíduo | ASR-001 L97: `timeout_engine = timeout_ref × max(tok_s_ref / tok_s_engine, wall_step_engine / wall_step_ref)` ✅. A frase "As duas razões são > 1 quando o engine é mais lento" está lá ✅. "Excluir da mediana runs com `steps = 0` e registrar a exclusão" está na L97 e no item 24 (L31) ✅. Conferi a fórmula com o exemplo da v11 (decode 70 → 40 e wall 2,5×): o `max` dá 2,5, e o s2 recebe 1.500 s ✅.<br>**Resíduo (V12-1, baixa):** **o teste de sanidade "2× por turno = 2× `timeout_ref`" não está descrito em nenhum lugar.** O grep por `sanidade|unitári|2 ?×|dobro` na ASR-001, na TASK-000 e no HANDOFF não acha nada relevante. O item 24 não pede teste do wrapper |
| **V11-2** item 18 | ✅ / resíduo | TASK-000 L25: "por run, `wall_step_sem_reuso(run) = elapsed_s/steps + média_turnos(prefixo_i / prefill_tok_s(prefixo_i))`; comparar a mediana sobre as runs do item 17 com a mediana de `wall_step_ref`" ✅. A metade 1 loga "nas mesmas runs do item 17" ✅. "Interpolado em log(L), e acima de 32K usa a taxa de 32K" ✅. L51: "estimativa analítica de wall por step, limiar +20%", sem "TTFT/wall" ✅. "SSD off" aparece no ASR L89 (com "ela não é 'sem cache'"), na TASK L25/L54 e no HANDOFF L23/L31 ✅.<br>**Resíduo (V12-3, baixa):** a metade 1 não diz **como** logar os prompts sem alterar a referência. O "prefixo comum" teórico conta duas vezes o re-prefill nos turnos em que o cache já errou |
| **V11-3** isolamento | ✅ / resíduo | ASR-001 L87: "`bootout` → confirmar que `launchctl print` não mostra PID → `mv` … → `mkdir` → `shasum -a 256` do plist ativo = `4cb1ee07…` → `bootstrap` → `/health`" ✅. L88: "Δ de `cold_tier.restore_hits` e de `restore_misses` … (contadores do processo, zerados no reinício; ler antes e depois de cada run)" ✅.<br>**Resíduos (V12-5, baixa):** (i) depois do `bootout`, o serviço sai do domínio e `launchctl print` falha de qualquer jeito. Por isso, ele não prova que o processo saiu. (ii) A sequência abreviada do item 17 (TASK L24) não tem os dois passos novos. **(V12-4, baixa):** os contadores do Δ cobrem só o tier SSD |
| **V11-4** HANDOFF | ✅ / resíduo | L10: "docs corrigidos até v10" ✅. L123: "v10: … 2 médias + 5 baixas, corrigidas" ✅. L124: linha da v11 ✅. L70: arquivo da v11 ✅. L5: "v11 fechada, aguardando conferência v12" ✅.<br>**Resíduo (V12-6, cosmético):** o título da L12 ainda diz "(v6 + v7 + v8 + v9)" e não existe bullet "V11-x". A L24 fala nos "greps da v6 … e v10", sem a v11. A L60 diz "conferidos nas v9/v10", mas a TASK L29 diz "v9, v10 e v11" |

### Greps (todos em `bash`, com array de caminhos; rc=1 = vazio)
- **§3 da v11, grep 1** (`wall_step_ref / wall_step_engine|TTFT/wall por step`): **vazio**. Controle positivo: `wall_step_engine / wall_step_ref` acha 1 linha (L97).
- **§3 da v11, grep 2** (`variante (de lançamento )?sem cache`): **vazio**.
- **§3 da v11, grep 3** (`corrigidos até v9|\+ 7 baixas, corrigidas nesta rodada`): **vazio**.
- **§3 da v10** (3 greps), **§3 da v9** (2), **§3 da v8** (2), **§3 da v7** (2), **v6** (2), **conferência da v5** (1) e **v5** (grep longo): **todos vazios**. Os diretórios `docs/vision`, `docs/PRDs` e `docs/specs/SPEC-00*` existem, então o vazio não vem de caminho inexistente.
- **Grep extra desta rodada** (`sem cache|wall_step|TTFT/wall|tok_s_ref|timeout_engine|sem reuso|SSD off|sanidade|unitári|steps = 0|restore_hits|bootout`) em todo o plano: o PLANO, os ADRs, as specs, os PRDs e a vision não têm fórmula de timeout nem "sem cache" (sem resíduo). As ocorrências de "sem cache" estão só na negação da L89. O HANDOFF L16/L20 traz a fórmula e o "reuso por TTFT/wall" da V7, como **histórico**, o que é aceitável. Não há nenhuma descrição do teste de sanidade (V12-1).

### Conferência manual dos 3 pontos da §3 da v11
1. **As duas razões da fórmula corrigida são > 1 para engine mais lento, e o teste do wrapper com 2× por turno dá 2 × `timeout_ref`:** a fórmula ✅. O teste ❌: **não está descrito** (V12-1). Pela fórmula, o resultado esperado seria s2/egd4 = 1.200 s e e1/c1 = 1.800 s (no teto).
2. **O item 18 diz como agregar e o que fazer acima de 32K:** ✅ (por run, mediana sobre as runs do item 17, log(L), taxa de 32K acima de 32K). Resíduo na V12-3.
3. **O isolamento confirma a saída do PID e o sha256 do plist antes do `bootstrap`:** ✅ no texto da L87. A checagem de PID escolhida é fraca e o item 17 não a repete (V12-5).

---

## 3. Ressalvas novas

| ID | Sev. | Arquivo | Linha | Problema | Correção |
|---|---|---|---|---|---|
| V12-1 | baixa | TASK-000 (ASR-001) | 31 (L97) | **O teste de sanidade do wrapper não está descrito.** A V11-1 recomendava um teste unitário do wrapper com engine 2× mais lento por turno. A conferência manual da v11 (§3, ponto 1) o tratava como critério. Nem o item 24 nem a L97 o mencionam. A inversão da V11-1 passou por três rodadas, e o teste é a proteção barata contra reintroduzi-la no código | No item 24, acrescentar: "Testes do wrapper: (a) `wall_step_engine = 2 × wall_step_ref` e decode igual → `timeout_engine = 2 × timeout_ref` (s2/egd4 1.200 s; e1/c1 1.800 s); (b) decode 2× mais lento e wall igual → o mesmo; (c) as duas razões 4× → teto de 1.800 s; (d) engine mais rápido → piso = `timeout_ref`; (e) run com `steps = 0` excluída da mediana e listada". Opcional: o mesmo bullet no critério de aceite L52 |
| V12-2 | baixa | ASR-001 / TASK-000 | 97 / 31 | **A mediana de `wall_step` não diz se é por tarefa.** O `timeout_ref` é por tarefa (600/900 s), mas `wall_step = mediana(elapsed_s / steps)` não diz se a mediana junta s2 e e1 (ou as 4 tarefas do tool-calling). O s2 e o e1 têm turnos de custo diferente. Uma mediana juntada desloca a razão para a tarefa com mais runs válidas | L97: "`wall_step` = mediana por tarefa e por braço; o `timeout_engine` é calculado por tarefa". Item 24: "mediana por tarefa" |
| V12-3 | baixa | TASK-000 | 25 | **(a) A metade 1 não diz como logar os prompts tokenizados.** Se isso for feito com patch no `openai.py` ou com variável de ambiente no plist, a referência fica inválida (ASR L185: diff e env vars). Mas o MTPLX já grava, por padrão, `~/.mtplx/logs/request-log-8010.jsonl`, com `prompt_tokens`, `cached_tokens`, `new_prefill_tokens`, `prompt_eval_time_s`, `prefill_tok_s` e `session_id` por request (§0). Ele não exige mudança, mas rotaciona em 64 MB, e o arquivo atual já tem 57 MB. **(b) O "prefixo comum" teórico conta o re-prefill duas vezes.** Nos turnos em que o cache errou (miss), o re-prefill do prefixo já está dentro do `elapsed_s`. Somá-lo de novo infla a estimativa. O viés vai para "reuso entra", o que é conservador para o projeto, mas superestima o custo | (a) "Metade 1: os dados vêm do request log do MTPLX (default ON, já parte da referência), copiado ao fim de cada braço e recortado pela janela de tempo de cada run (ou `session_id`). Alternativa: reconstrução offline a partir do `pi` `session.jsonl` com `encoding_qwen4.py`. É proibido instrumentar o servidor, o plist ou as env vars". (b) Na fórmula, trocar `prefixo_i` por `cached_tokens_i`, os tokens efetivamente reaproveitados naquele turno. Opcional: registrar o prefixo comum teórico ao lado, como diagnóstico |
| V12-4 | baixa | ASR-001 / TASK-000 | 88, 90 / 31, 54 | **O Δ registra só o tier SSD.** `cold_tier.restore_hits/misses` conta restores do disco. O reuso entre turnos da mesma run vem quase todo do SessionBank em RAM, que tem contadores próprios (`session_bank.ram_hits` e `ssd_hits`, em `session_bank.py:3528–3530`, publicados no `/health`). Assim, o Δ gravado não mede "o benefício do cache" que a L88 diz que o `p_ref` inclui. A fonte da leitura também não está nomeada | L88: "ler de `/health` › `ssd_session_cache.restore_hits/restore_misses` e `session_bank.ram_hits/ssd_hits`, antes e depois de cada run". L90 e item 24: acrescentar `ram_hits_delta` e `ssd_hits_delta`. Conferir os nomes no primeiro `/health` do item 16 (aqui foram conferidos só no código) |
| V12-5 | baixa | ASR-001 / TASK-000 | 87 / 24 | **(i) "`launchctl print` não mostra PID" não prova que o processo saiu.** Depois do `bootout`, o serviço sai do domínio e o `print` falha de qualquer jeito. O flush de desligamento do cold tier tem orçamento de 10 s, contra um `exit timeout` de 5 s (§0). Não verifiquei se o `bootout` bloqueia até o processo ser colhido, porque isso exigiria reiniciar o serviço. **(ii)** O item 17 (L24) repete a sequência sem a checagem de PID e sem o sha256 do plist. Quem seguir só a TASK pula os dois passos | (i) L87: "anotar o PID antes do `bootout`; depois, `kill -0 <PID>` deve falhar e `lsof -nP -iTCP:8010 -sTCP:LISTEN` deve voltar vazio; só então `mv`". (ii) Item 17: "isolar o session-bank pelo procedimento do ASR-001 L87", em vez de repetir a sequência abreviada |
| V12-6 | baixa (cosmética) | HANDOFF | 12, 24, 60 | O título da L12 é "Correções aplicadas (v6 + v7 + v8 + v9)", mas a seção já traz V10-x e não tem V11-x. A L24 diz "Greps da v6, v7, v8, v9 e v10 rodam vazios". A L60 diz "conferidos nas v9/v10", e a TASK L29 diz "v9, v10 e v11" | L12: "(v6 … v11)". Acrescentar "**V11-x:** razão de wall corrigida (`wall_step_engine / wall_step_ref`), `steps = 0` excluído, item 18 por run com log(L), isolamento com PID e sha256 do plist, Δ de `cold_tier`". L24: "… v10 e v11". L60: "v9/v10/v11". Na próxima atualização, incluir a linha da v12 |

**Observações sem ressalva:**
- **Taxa de 32K acima de 32K:** superestima a taxa de prefill em prefixos longos. Com isso, subestima o custo sem reuso, e o viés vai para "reuso não entra". O efeito deve ser pequeno no Qwen4 (30 das 40 camadas são GDN, com custo linear). Mesmo assim, recomendo registrar a fração de turnos com prefixo > 32K. Se passar de ~25%, vale acrescentar 64K ao decode_bench. O request log também traz o `prefill_tok_s` medido no próprio processo de referência, que serve para conferir a interpolação.
- **Prefixos < 1K:** a regra não diz qual taxa usar. O custo é desprezível, e basta usar a taxa de 1K.
- **Teto de compensação:** continua valendo a observação da v11. O e1 e o c1 têm compensação máxima de 2× (900 → 1.800 s), e o s2 e o egd4 têm 3×. Deixar isso explícito no relatório do gate.

**`grep` para a próxima conferência** (deve voltar vazio; rodar em `bash`):
```
grep -nE "Correções aplicadas \(v6 \+ v7 \+ v8 \+ v9\)|v6, v7, v8, v9 e v10 rodam|conferidos nas v9/v10;" HANDOFF.md
grep -nE "prefixo_i / prefill_tok_s|confirmar que .launchctl print. não mostra PID" docs/ASRs/ASR-001-performance.md docs/tasks/TASK-000-harness.md
grep -nE "isolar o session-bank antes do braço \(.bootout. → .mv." docs/tasks/TASK-000-harness.md
```
**Conferência manual que o `grep` não pega:**
1. O item 24 descreve os testes do wrapper (2× por turno → 2 × `timeout_ref`, teto, piso e `steps = 0`) (V12-1), e a mediana de `wall_step` é por tarefa (V12-2).
2. A metade 1 do item 18 usa o request log (ou o `pi` session offline) sem instrumentar o servidor, e a fórmula usa `cached_tokens` (V12-3).
3. O Δ inclui `ram_hits`/`ssd_hits` e nomeia o `/health` como fonte (V12-4). O isolamento checa a saída por `kill -0`/`lsof` (V12-5).

---

## 4. O que não foi verificado

- **O `/health` vivo:** não fiz request, por instrução. Os nomes `session_bank.ram_hits/ssd_hits` e `ssd_session_cache.restore_hits/restore_misses` foram conferidos só no código (`openai.py:40525–40662`, `session_bank.py:3528–3554`). O `tokenizer_template_hash` vivo (`fa5c7fb06ab489f8`) segue sem leitura direta, como na v11. Conferir no primeiro `/health` do item 16.
- **Se o `launchctl bootout` bloqueia até o processo sair:** não testei, porque exigiria reiniciar o serviço. Por isso a V12-5 pede uma checagem que não dependa disso.
- **O conteúdo do request log ao longo de uma run do `pi`:** li só os campos da última linha (de um request sem `session_id`). Não confirmei que cada turno do `pi` gera exatamente um registro nem que o `session_id` vem preenchido nas runs do LiveBench. Conferir no piloto do item 17.
- **O conteúdo dos shards** (21 GB + mtp + ngram): não recalculei, como na v10 e na v11, para não mexer no page cache do serviço. O `.mtplx-source.json`, que traz o sha256 por shard, confere.
- **O effort efetivo em tempo de execução e o `seed`/`min_p` nas lanes MTP:** ficam para os itens 23 e 17.
- **A tabela de poder do ASR-001 (L68–73):** não recalculei. Os valores são idênticos aos conferidos na v7.
- **A API C do mlx-c:** continua sem mlx-c instalado. É o passo 7 da Fase −1.

---

## 5. Próximos passos (ordem)

1. **Agora:** começar a Fase −1 e os itens 1–16, 18 (metade 1), 19–25 da TASK-000. O item 24 já pode codificar a fórmula da L97.
2. **Antes do item 17 (~10 min de texto):** corrigir as V12-3, V12-4 e V12-5, porque elas mudam o que é gravado nas runs do piloto. Corrigir as V12-1 e V12-2 antes de fechar o item 24. A V12-6 entra na mesma edição.
3. **Item 17:** isolar o session-bank pela L87 (com a V12-5), rodar o piloto com N = 36, copiar o request log do braço, gravar os Δ (SSD e RAM) e o `wall_step` por tarefa e recalcular o N pelo p medido.
4. **Item 18, metade 2:** aplicar a estimativa com `cached_tokens` sobre as runs do item 17.
5. **Liberação da Fase 0:** quando a TASK-000 passar nos critérios L36–58 e o ADR-002 tiver o resultado da Fase −1. Bastam o `grep` acima vazio e a conferência manual dos 3 pontos. Não é preciso outra rodada completa de validação.
