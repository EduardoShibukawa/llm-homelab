---
id: REV-2026-12-10-V9
title: "Validação do plano do inference engine — v9 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v9 (2026-12-10)

Esta é a revisão independente feita depois das correções da v8 (V8-1 a V8-13). As linhas citadas referem-se ao estado dos arquivos às 01:02–01:04 (último `mtime`: `HANDOFF.md`, 01:04:12). Nenhum documento do plano foi editado. Não fiz request de geração ao MTPLX, não o reiniciei e não rodei o LiveBench. As leituras do servidor foram só estas: `GET /health`, `launchctl print` e `lsof -p 84202`. Também li o código do checkout do MTPLX e recalculei os hashes no disco.

## 0. Fatos conferidos no disco nesta rodada

- **O plist congelado continua idêntico ao ativo.** `bench/mtplx/local.mtplx.qwen4.plist` e `~/Library/LaunchAgents/local.mtplx.qwen4.plist` têm o mesmo sha256, `4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`, e o `cmp` não acha diferença. Esse hash é o mesmo do ASR-001 L111.
- **O bloco do ASR-001 confere com o plist e com o `launchctl`.** Comparei por script (`plistlib` contra o XML das L117–169):
  - `ProgramArguments` é igual nos três (37 strings; a v8 contou 31, o que foi erro de contagem dela e não muda nada).
  - `EnvironmentVariables` é igual (9 chaves). O `launchctl print` acrescenta só `OSLogRateLimit` e `XPC_SERVICE_NAME`.
  - `WorkingDirectory` = `/Users/shibuka/Projetos/MTPLX` (L172 ✅).
  - O serviço está assim: PID 84202, `state = running`, `KeepAlive = true`.
- **O commit e o diff conferem.** HEAD = `3e6782b28173969eeedf4de7210e49edbb83d4b5`. O diff não commitado está em `openai.py` (+6/−3) e em `request_policy.py` (+1/−1). O comando registrado na L172 (`git -C … diff | shasum -a 256`) dá `9191a744…fcb64bf` ✅.
- **O binário nativo confere.** O `lsof -p 84202` mostra carregado `/Users/shibuka/Projetos/MTPLX/native/build/cpython-313-darwin/_engine.cpython-313-darwin.so`, com sha256 `ce972b42…b1c1635` ✅, `VERSION` 0.6.4 e `/health › native_engine.module_version` = `0.6.4` ✅. Existem mais duas cópias:
  - `native/build-stage/.../_engine…so`, com o mesmo hash;
  - `venv-2.13.3/.../site-packages/mtplx/_engine…so`, com **outro** hash (`997f835d…`, de 2026-12-04). Esta é a que carregaria se o `PYTHONPATH` saísse do plist, e a regra da L182 já cobre isso.
- **O venv confere.** `venv-2.13.3/bin/pip freeze | shasum -a 256` = `bdf481cb…c03d7` ✅ (`python -m pip freeze` dá o mesmo). As versões são `mlx==0.32.2`, `mlx-metal==0.32.2` e `mlx-lm==0.31.3` ✅, e o `/health › mlx_runtime.version` também diz 0.32.2. Observação: `pip freeze --all` dá outro hash (`b2f747c6…`), então o comando exato importa (V9-5).
- **O pack confere.** `config.json` = `6124051a…`, `mtplx_runtime.json` = `4ca00773…` e `model.safetensors.index.json` = `d7f0c1bf…`, os três ✅. Os arquivos são de 2026-12-04.
- **O `/health` mostra o estado esperado:** `depth = 2`, `context_window = 65536`, `thermal_pressure.level = nominal`, `requests_completed = 0`, `ssd_session_cache.restore_hits = 0` e o `startup.pid` 84202. O servidor não atendeu nenhum request desde que subiu.
- **O novelty-close confere com o código.** `mtplx/thinking_guard.py:150` (docstring) e `:165–167` (leitura da env) estão certos. Os padrões em `:83–93` e `:205–217` são estes:
  - `novelty_ngram = 24`, `novelty_occurrences = 3`, `novelty_window = 4096`, `novelty_min_tokens = 1024`;
  - `reentry_ban_tokens = 64` e `scan_interval = 64`.

  O escopo é só requests com tools (`openai.py:39880–39903`, a não ser que `MTPLX_THINKING_GUARD_SCOPE=all`). O ASR-001 L174 está correto.
- **O codec do effort confere, com uma exceção.** `QWEN4_MOE_REASONING_CODEC` = (`xhigh`, `high`, `low`), com padrão `low` (`descriptors.py:523–530`). O teto `auto` é `high → 6144` (`openai.py:39865–39872`), e `medium → low` em `openai.py:39823–39829` ✅. A exceção é `minimal`: para `qwen4_moe`, um `reasoning_effort: "minimal"` explícito **desliga o thinking** (`openai.py:39770–39775`), então o mapeamento para `low` nunca chega a ser aplicado. O ASR-001 L89 erra aqui, e a SPEC-001 L31 está certa (V9-2).
- **O cache SSD funciona por prefixo de tokens, entre sessões.** O `cold_tier.lookup_prefix_boundary` (`cold_tier.py:1347`) casa pelo prefixo de token ids e não pelo `session_id`. O mínimo é de 512 tokens (`DEFAULT_COLD_TIER_MIN_PREFIX_TOKENS`, L93), em blocos de 256. O `restore_hits` do `/health` é um contador **cumulativo** do processo (`cold_tier.py:3190`). O processo mantém `~/.mtplx/session-bank/manifest.sqlite` aberto (`lsof`). Hoje o diretório tem 16 GB. Também existe o session bank em RAM (`/health › session_bank`: 24 entradas, `idle_ttl_s = 3600`), que um reinício zera (V9-1).
- **O harness não mudou.** `run_one.py` sha256 = `23a26633…c5a689`, o mesmo da v8. Ele tem `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--seed`, `--context-window` e `--timeout`. Não tem `--repetition-penalty`, mas o padrão do servidor é 1,0, então não faz diferença. A sessão do `pi` é preservada em `traces/{harness}_{task}.session.jsonl` mesmo sem `--keep` (`run_one.py:739–760`), o que basta para o classificador do item 25. O `run_batch.py` (`7965df82…`) tem `TASK_TIMEOUTS = {"e1_etl_pipeline": 900, "c1_cli_query": 900}` (L23), ou seja, **também o c1** (V9-4). O `pi --version` dá 1.8.0.
- **A TASK-000 e a Fase −1 continuam sem execução.** Não existe `bench/decode_bench*`, `docs/benchmarks/` e `docs/learnings/` estão vazios, o ADR-002 não tem resultado e o `zig` não está instalado.

---

## 1. Vereditos

**Fase −1: APROVADO.** Nada mudou desde a v8: o ADR-002 L57–68 e o PLANO L240–249 têm os mesmos 9 passos, e a "Recomendação de rota" (PLANO L338) agora diz contra o que compara. Pode começar.

**TASK-000: APROVADO para os itens 1–16, 18 (metade 1), 19–23 e 25, e para o item 24 menos a parte do session-bank.**
- **Item 22:** pode ser marcado. Conferi todos os hashes e o bloco contra o `launchctl print` (§0).
- **Item 16:** está liberado, porque a condição da v8 (hashes da V8-1) foi cumprida.
- **Item 17, item 18 (metade 2) e a parte de isolamento do session-bank no item 24:** ficam com ressalva até a V9-1. A regra escrita para o cache SSD provavelmente descarta runs válidas e não garante a independência que ela própria alega.

Não há ressalva alta. Há uma média (V9-1), e as demais são baixas.

**Fase 0: NÃO LIBERADA.** O motivo é o mesmo da v7 e da v8, e não é de texto. A TASK-000 e a Fase −1 **não foram executadas** (não há nenhum artefato). Quando as duas acabarem, a liberação depende dos critérios de aceite da TASK-000 (L36–58) e do resultado no ADR-002.

---

## 2. Conferência item a item (V8-1 a V8-13)

| # | Status | Evidência |
|---|---|---|
| **V8-1** binário, venv e pack | ✅ | ASR-001 L178 registra o sha256 do `_engine…so` carregado, o module version 0.6.4, o mlx/mlx-metal 0.32.2, o mlx-lm 0.31.3 e o fingerprint do venv. A L180 registra os três hashes do pack. A L182 diz que "rebuild nativo ou upgrade do venv também invalidam". O item 22 (TASK-000 L29) repete tudo. **Recalculei tudo e confere** (§0). Ficam dois detalhes baixos: o comando exato do freeze e a falta dos arquivos do tokenizer (V9-5) |
| **V8-2** wrapper | ✅ | Item 24 (L31): o comando completo com `--context-window 65536`, `--seed <s_i>`, `--timeout <t>`, saída por run sem cache `{harness}_{task}.json`, o `TASK_TIMEOUTS` do e1 tratado, os campos do ASR-001 L88 mais `timeout_s`, `pi_version`, `swap_start_mb`/`swap_end_mb` e `restore_hits`. O critério está na L52. Resíduo baixo: o `TASK_TIMEOUTS` também vale para o `c1` (V9-4) |
| **V8-3** tool-calling | ✅ | ASR-001 L102–104: as 4 tarefas nomeadas, o classificador (JSON inválido, tool desconhecida, argumento fora do schema; a run conta com ≥ 1 ocorrência) e a taxa agregada com N total. Item 25 (L32) e critério L53. O PLANO L282 agora lista as 4. Resíduo baixo: a alocação do N entre as tarefas não está dita (V9-4) |
| **V8-4** session-bank | ✅ texto / ⚠ método | ASR-001 L87, item 24 e critério L54: backup datado, recriar vazio antes do braço, `restore_hits = 0` na 1ª run de cada tarefa, run descartada se não. A decisão existe, mas a regra tem problemas de execução e de coerência (V9-1, média) |
| **V8-5** novelty-close | ✅ | ASR-001 L174 está correto (conferi no código: 24-grama, 3×, 4096, ≥ 1024, ponte, `reentry_ban` 64). A L176 fala em "quatro escolhas" e diz o que acontece se o engine não reproduzir a quarta. O PRD-002 L13 menciona o novelty-close no braço de referência |
| **V8-6** codec | ✅ (com 1 erro) | ASR-001 L89 separa o codec do request do `/health` (`QWEN4_EXP`). O item 23 (L30) reflete isso. **Erro novo:** "`minimal` vira `low`". No código, o `minimal` explícito desliga o thinking (V9-2, baixa; o gate usa `high`) |
| **V8-7** seed fixo | ✅ | SPEC-001 L19 e PRD-001 L34 apontam para o ASR-001 › Comparabilidade. O "Seed fixo → output determinístico/idêntico" do PRD-001 L19/L26 é requisito de determinismo do sampler do engine e não é resíduo |
| **V8-8** HANDOFF | ⚠ parcial | Corrigidos: L5 (status), L76 (microbench "sem protocolo"), L94–98 (V6-x resolvidos) e L111 (v8). **Desatualizados:** L54 diz que ainda faltam os hashes, que já estão no ASR-001 e no item 22. L55 descreve o item 23 como "medium → low", mas o gate usa `high` → 6144. L10/L12 dizem "corrigidos até v7". "Decisões de método" (L23–27) não tem as decisões da v8 (V9-3, baixa) |
| **V8-9** limiar do item 18 | ✅ | Item 18 (L25): "mediana de `trace_avg_ttft_s` ou do wall por step piorar > +20%". Critério L51 |
| **V8-10** ε | ✅ | O item 15 (L22) não fala mais em ε. O item 16 (L23) diz "calibrar aqui a margem ε". O ASR-001 L7 e a L39 concordam |
| **V8-11** passed/graded | ✅ | ASR-001 L96: a taxa do gate conta `passed` e `graded` é diagnóstico. A L98 registra o risco de prefill e quem o cobre (teto de 1.800 s, item 18, wall por step no piloto) |
| **V8-12** WorkingDirectory e comando | ✅ | ASR-001 L172. Recalculado ✅ |
| **V8-13** profundidade e rota | ✅ / resíduo | SPEC-002 L19 e L80 e PLANO L307 dizem "padrão do backend 3 … serviço de referência usa 2". PLANO L338 = L248 = ADR-002 L67. **Resíduo:** o PLANO L130, L418 e L485 ainda dizem "padrão 3, máximo 3" sem a nota (V9-8, cosmético) |

### Greps
- **§3 da v8, grep 1** (`seed fixo|não aparece em nenhum|três escolhas|V6 fechado|já foi respondida com a v8|piorar além de δ`): **vazio** (rc=1).
- **§3 da v8, grep 2** (`registrar o sha256 do prompt e a margem` na TASK-000): **vazio** (rc=1).
- **§3 da v7, grep 1** (`depth\` | \`3|--depth 3|passed_if_graded|N = 36 cai para ~40%|poder volta a 85%|pendente V6-1/2/3`): **vazio** (rc=1).
- **§3 da v7, grep 2** (`^9\..*append-only`): **vazio** (rc=1).
- **v6, resíduos** (`microbench \(firme\)|\+30-50%|…|~63 MB/seq\)`): **vazio** (rc=1).
- **v6, ADR-002** (`^(6|7)\. Testar no MTPLX`): **vazio** (rc=1).
- **v5 e conferência da v5** (os dois greps longos): **vazios** (rc=1).
- **Grep extra desta rodada** (`seed fixo|minimal\` viram|padrão 3, máximo 3|−20 pp|-20 pp`): acha o **ASR-001 L89**, que é o V9-2, e o **PLANO L130, L418 e L485**, que é o V9-8. O "85 ?%" só aparece no HANDOFF L94 ("não de 85% fixo"), que está correto.

### Conferência manual dos 4 pontos da §3 da v8
1. **O sha256 do `_engine*.so` carregado (conferido com `lsof`), as versões do mlx e o hash do pack estão no ASR-001 e no item 22:** ✅. Recalculei tudo e confere.
2. **Existe item na TASK-000, com critério, que grava os campos da L88, o Δswap e o `timeout_s`, com seeds distintas e `--context-window 65536`:** ✅ (item 24 + L52). O wrapper ainda não existe, o que é esperado: é trabalho da TASK-000.
3. **As 4 tarefas estão nomeadas e o classificador está definido:** ✅ (ASR-001 L102–104, item 25 + L53, PLANO L282).
4. **Há decisão escrita sobre o session-bank:** ✅ existe, mas a regra precisa de ajuste (V9-1).

---

## 3. Ressalvas novas

| ID | Sev. | Arquivo | Linha | Problema | Correção |
|---|---|---|---|---|---|
| **V9-1** | **média** | ASR-001 / TASK-000 | 87 / 31, 54 | **A regra do session-bank não é executável como está e não garante o que alega.** São quatro problemas:<br>**(a)** O `restore_hits` do `/health` é cumulativo no processo (`cold_tier.py:3190`), então "por run" exige um Δ antes e depois de cada run. Isso não está escrito.<br>**(b)** O lookup casa por **prefixo de tokens entre sessões** (`lookup_prefix_boundary`, mínimo de 512 tokens, blocos de 256), não por sessão. A 1ª run da 2ª tarefa do braço pode restaurar o prefixo comum (system prompt e tools do `pi`) gravado pela tarefa anterior. A 1ª run de qualquer tarefa também pode restaurar dos próprios turnos anteriores. A regra "1ª run com `restore_hits = 0`, senão descarta" tende a descartar sistematicamente, e um descarte repetido não resolve porque o cache continua cheio.<br>**(c)** O isolamento é só **entre braços**. Dentro do braço MTPLX, as runs 2..N continuam restaurando do SSD e do session bank em RAM (24 entradas, TTL de 3600 s). Isso contradiz a justificativa da própria L87 ("ligado só de um lado quebra a independência"). O viés deixa o MTPLX mais rápido, o que sobe o p_ref com timeout fixo de 600 s. É conservador contra o engine (risco de falso "não passa", não de falso "passa"), e o fator do timeout, que usa só o tok/s de decode, não compensa isso.<br>**(d)** Com o serviço rodando, o processo mantém `manifest.sqlite` aberto e o plist tem `KeepAlive = true`. "Mover e recriar" fora de ordem deixa o processo antigo gravando no backup, ou o launchd relança o serviço antes do `mkdir` | Reescrever a L87 e o item 24 com uma de duas opções:<br>**(1) Independência real:** isolar **antes de cada run** com `launchctl bootout gui/501/local.mtplx.qwen4` → `mv ~/.mtplx/session-bank <backup>` → `mkdir` → `launchctl bootstrap gui/501 ~/Library/LaunchAgents/local.mtplx.qwen4.plist` → esperar o `/health` → conferir `restore_hits = 0` antes da run. Custa cerca de 30 s de startup mais o warmup por run.<br>**(2) Aceitar o viés:** isolar só antes do braço, na mesma ordem `bootout → mv → mkdir → bootstrap`. Gravar `Δrestore_hits` e `Δrestore_misses` por run (snapshot do `/health` antes e depois) como **diagnóstico**, sem descarte. Escrever explicitamente que o braço de referência inclui reuso entre runs e que o viés é conservador contra o engine.<br>Recomendo a (2), mais barata e já coerente com "timeout escalado". Nas duas: atualizar o critério L54 e a justificativa da L87 |
| V9-2 | baixa | ASR-001 | 89 | "`medium` e `minimal` viram `low`" está errado para `minimal`. No `qwen4_moe`, o `reasoning_effort: "minimal"` explícito desliga o thinking (`openai.py:39770–39775`). O mapeamento `{medium, minimal} → low` em `:39827` só roda com thinking ligado, então na prática vale só para `medium`. A SPEC-001 L31 está certa e as duas se contradizem | "`medium` vira `low` (teto 1536); `minimal`/`none`/`off` desligam o thinking" |
| V9-3 | baixa | HANDOFF | 10, 12, 23–27, 54, 55 | A L54 diz que "faltam os hashes do `_engine*.so`, do venv e do pack", que já estão no ASR-001 L178–180 e no item 22. A L55 descreve o item 23 como "medium → low", mas o que importa para o gate é `high` → 6144 com novelty-close. As L10/L12 dizem "corrigidos até v7". "Decisões de método" não tem as decisões da v8 (session-bank, taxa = `passed`, classificador, 4 tarefas, quatro escolhas) | L54: "Item 22: hashes registrados e conferidos na v9; marcar". L55: "confirmar `high` → 6144 com tools e `medium` → `low`". Atualizar os cabeçalhos e acrescentar as decisões da v8 (e a da V9-1) |
| V9-4 | baixa | TASK-000 / ASR-001 | 31 / 104 | O item 24 só trata o `TASK_TIMEOUTS` do `e1`, mas o `run_batch.py:23` também dá 900 s ao `c1_cli_query`, que está na métrica de tool-calling (e é onde o `REPORT_BY_EFFORT.md` L36 situa os fails de protocolo). A taxa agregada usa "N total", mas não diz como o N se distribui entre as 4 tarefas. Uma alocação desigual muda a taxa | Item 24: "não aplicar `TASK_TIMEOUTS` (e1 e c1)". ASR-001 L104: "N total dividido igualmente entre as 4 tarefas (N/4 por tarefa, arredondado para cima), mesma lista de seeds por tarefa nos dois braços" |
| V9-5 | baixa | ASR-001 / TASK-000 | 178, 180 / 29 | Dois detalhes do fingerprint:<br>**(i)** "`pip freeze \| shasum`" não diz qual pip. Só o do venv (`/opt/homebrew/var/mtplx/venv-2.13.3/bin/pip freeze`, sem `--all`) reproduz `bdf481cb…`; com `--all` dá `b2f747c6…`.<br>**(ii)** O hash do pack não cobre o tokenizer nem o template de chat (`tokenizer_config.json`, `tiktoken.model`, `encoding_qwen4.py`, `generation_config.json`), que mudam a saída, nem o conteúdo dos shards | **(i)** Escrever o caminho completo do pip.<br>**(ii)** Acrescentar o sha256 de `.mtplx-source.json`, que já traz o sha256 de cada shard, e o `/health › tokenizer_template_hash` (`fa5c7fb06ab489f8` hoje), ou o sha256 dos 4 arquivos do tokenizer |
| V9-6 | baixa | ASR-001 | 45 | O decode_bench manda reportar só `mtplx_commit`/`diff_sha256` do braço de referência. O número do item 16 é a referência do gate da V1 e também depende do `_engine`, do venv e do pack | "Reportar … e os campos de fingerprint da L88 (`native_engine_sha256`, `venv_freeze_sha256`, `pack_*_sha256`)" |
| V9-7 | baixa | TASK-000 | 25 | A metade 2 do item 18 ("rodar s2 no MTPLX com reuso desligado") não diz como desligar. Com `--ssd-session-cache on` e o session bank em RAM, "reuso desligado" é ambíguo, e o resultado depende disso | Especificar: `--ssd-session-cache off` mais o bank em RAM desligado (o knob ainda precisa ser confirmado no código; candidato: `MTPLX_SESSION_BANK_MAX_ENTRIES`). Registrar que é uma variante de lançamento (outro sha256 de plist), não a referência |
| V9-8 | baixa (cosmética) | PLANO | 130, 418, 485 | "padrão 3, máximo 3 (`--depth`)" sem a nota do serviço de referência. A L307 já foi corrigida | Acrescentar "(serviço de referência: 2, ASR-001)" ou apontar para a L307 |

**Sem ressalva alta.** A V9-1 (média) só afeta o item 17, a metade 2 do item 18 e o isolamento no item 24. Não afeta a Fase −1 nem os demais itens da TASK-000. Ela se resolve com texto: escolher a opção (1) ou a (2) e reescrever a L87 e a L54. As baixas cabem na mesma janela de edição.

**`grep` para a próxima conferência** (deve voltar vazio):
```
grep -rnE "e .minimal. viram|faltam os hashes|corrigidos até v7|padrão 3, máximo 3 \(\`--depth\`\)\)" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks} HANDOFF.md
grep -nE "A primeira run de cada tarefa no braço deve ter .restore_hits = 0." docs/ASRs/ASR-001-performance.md
```
**Conferência manual que o `grep` não pega:**
1. O ASR-001 L87 escolhe a opção (1) ou a (2) da V9-1, com a ordem `bootout → mv → mkdir → bootstrap` e o `restore_hits` medido como Δ por run.
2. O item 24 trata o `TASK_TIMEOUTS` do `e1` **e** do `c1`, e o ASR-001 L104 diz como o N se distribui entre as 4 tarefas.
3. O item 18 diz quais knobs desligam o reuso.

---

## 4. O que não foi verificado

- **Se o SSD restaura de fato entre tarefas e entre turnos da mesma run** no protocolo do gate. A V9-1(b) vem da leitura do código (lookup por prefixo de tokens, mínimo de 512), não de uma run medida. Não mandei request para não mexer no cache. O piloto do item 17 mostra isso com o Δ de `restore_hits` por run.
- **O effort que chega ao teto em tempo de execução** no build atual (`3e6782b` + diff): verificado só pelo código. É o item 23.
- **Se o `pi` 1.8.0 envia `reasoning_effort: "high"` com `--thinking high`** sob o `models.json` do `run_one.py`. Continua como na v8: os traces históricos indicam que sim.
- **Se o MTPLX honra `seed` e `min_p` em todas as lanes MTP** (o mesmo ponto em aberto da v8). Fica para o piloto do item 17, via trace.
- **O conteúdo dos shards do pack** (21 GB): não calculei o hash. O `.mtplx-source.json` traz o sha256 por shard, mas não o recalculei.
- **O knob que desliga o session bank em RAM** (V9-7): não confirmei.
- **O poder da tabela do ASR-001 (L68–73):** não recalculei. Os valores são idênticos aos conferidos na v7 e na v8.
- **A API C do mlx-c** (`mlx_fast_metal_kernel`, `gather_qmm`): continua sem mlx-c instalado. É o passo 7 da Fase −1.

---

## 5. Próximos passos (ordem)

1. **Agora:** marcar o item 22 (conferido nesta revisão) e começar a Fase −1 e os itens 1–16, 19–23 e 25 da TASK-000, mais o item 18 (metade 1) e o wrapper do item 24 (menos o isolamento).
2. **Na mesma janela de edição (~20 min):** corrigir a V9-1 (escolher a opção 2, salvo se a independência entre runs for requisito), a V9-2 e a V9-4, e depois as baixas V9-3 e V9-5 a V9-8.
3. **Antes do item 17:** o wrapper (24) e o classificador (25) implementados. Rodar o piloto com N = 36, com o Δ de `restore_hits` por run. Recalcular o N pelo p medido e só então montar a referência.
4. **Liberação da Fase 0:** quando a TASK-000 passar nos critérios L36–58 e o ADR-002 tiver o resultado da Fase −1. Basta o `grep` acima vazio e a conferência manual dos 3 pontos. Não é preciso outra rodada completa de validação.
