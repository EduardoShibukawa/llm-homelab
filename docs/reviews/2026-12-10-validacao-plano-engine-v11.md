---
id: REV-2026-12-10-V11
title: "Validação do plano do inference engine — v11 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v11 (2026-12-10)

Esta é a revisão independente feita depois das correções da v10 (V10-1 a V10-7). As linhas citadas referem-se ao estado dos arquivos nesta rodada (`mtime`): `ASR-001-performance.md` 01:18, `TASK-000-harness.md` 01:19, `HANDOFF.md` 01:19, `PLANO_ENGINE.md` 01:11 e `ADR-002` 00:52. Nenhum documento do plano foi editado: este arquivo é o único escrito.

Não fiz nenhum request HTTP ao MTPLX, nem mesmo `GET /health`. Não reiniciei o serviço e não rodei o LiveBench. As leituras foram estas:
- `launchctl print gui/501/local.mtplx.qwen4`;
- leitura somente-leitura (`?mode=ro`) do `~/.mtplx/session-bank/manifest.sqlite`;
- código do checkout do MTPLX e do `bench/livebench/run_one.py`;
- hashes recalculados no disco.

## 0. Fatos conferidos no disco nesta rodada

- **O plist congelado continua idêntico ao ativo.** `bench/mtplx/local.mtplx.qwen4.plist` e `~/Library/LaunchAgents/local.mtplx.qwen4.plist` têm o mesmo sha256, `4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`, e o `cmp` não acha diferença. O hash é o mesmo do ASR-001 L114. O plist ativo não muda desde 2026-12-08 15:40:07.
- **O bloco XML do ASR-001 (L120–173) confere com o plist e com o `launchctl`.** Comparei por script (`plistlib` e regex):
  - `ProgramArguments` é igual nos três, com 37 strings.
  - `EnvironmentVariables` é igual, com 9 chaves. O `launchctl` só acrescenta `OSLogRateLimit` e `XPC_SERVICE_NAME`.
  - `WorkingDirectory` é `/Users/shibuka/Projetos/MTPLX`.
  - O serviço continua no PID 84202, com `state = running` e `keepalive | runatload`.
- **O commit e o diff conferem.** O HEAD é `3e6782b28173969eeedf4de7210e49edbb83d4b5`. O diff mexe em `openai.py` (+6/−3) e `request_policy.py` (+1/−1). O sha256 do diff é `9191a744…fcb64bf` ✅. Os `mtime` não mudaram (22:52:46 e 22:52:58 de 2026-12-09).
- **O binário nativo confere.** O sha256 do `_engine.cpython-313-darwin.so` é `ce972b42…b1c1635` ✅.
- **O venv confere.** `pip freeze` (sem `--all`) dá `bdf481cb…c03d7` ✅. As versões são `mlx==0.32.2`, `mlx-metal==0.32.2` e `mlx-lm==0.31.3` ✅.
- **O pack confere: os 9 hashes da L183 batem byte a byte.** Os arquivos são `config.json`, `mtplx_runtime.json`, `model.safetensors.index.json`, `.mtplx-source.json`, `tokenizer_config.json`, `generation_config.json`, `encoding_qwen4.py`, `tokenization_qwen4.py` e `tiktoken.model`. O `tokenizer_config.json` continua sem `chat_template` e não existe `.jinja`. A nota da L183, que diz que o template hash não cobre o encoder, está correta.
- **O `tokenizer_template_hash` confere só de forma indireta.** As 43 entradas do manifest têm `template_hash = fa5c7fb06ab489f8`, que é o valor da L183. O valor vivo do `/health` não foi lido (§4).
- **O harness não mudou.** `run_one.py` = `23a26633…c5a689` e `run_batch.py` = `7965df82…`. No `pi`, o `steps` conta os eventos `turn_end` (`run_one.py:603`). Portanto, `elapsed_s / steps` é o wall por turno do agente, incluindo a execução das tools.
- **Os contadores `restore_hits` e `restore_misses` ficam em memória no cold tier** (`cold_tier.py:555–556`). O `trace_record.py:33` os lê de `cold_tier.*`, e eles zeram a cada reinício. Isso é compatível com o Δ por run.
- **O `mkdir` vazio basta para o servidor subir.** O cold tier recria `entries/` e `blobs/` com `mkdir(parents=True, exist_ok=True)` (`cold_tier.py:3357–3359`).
- **A TASK-000 e a Fase −1 continuam sem execução.** Não existe `bench/decode_bench*`, `docs/benchmarks/` e `docs/learnings/` estão vazios, o `zig` não está instalado e o ADR-002 L57–68 continua com os mesmos 9 passos e sem resultado.

---

## 1. Vereditos

**Fase −1: APROVADO.** O escopo não muda desde a v8. Os 9 passos do ADR-002 L57–68 e do PLANO L240–249 são idênticos, e nenhuma ressalva desta rodada toca a Fase −1.

**TASK-000: APROVADO para os itens 1–23 e 25. O item 24 fica aprovado com a ressalva média V11-1.**
- A V11-1 é uma inversão na fórmula do `timeout_engine` (ASR-001 L97), que o item 24 implementa ("aplicar o `timeout_engine` post hoc"). A correção é trocar um quociente. Até ela ser feita, o wrapper do item 24 pode ser construído, mas **não deve codificar a fórmula como está**.
- O item 17 (braço de referência) não depende da fórmula, porque o `timeout_ref` é fixo. Mesmo assim, a L102 diz "se a regra mudar, a referência é refeita". Por isso, corrijam a V11-1 **antes** do item 17, para não abrir discussão sobre refazer a referência.
- O item 18, metade 2, agora pode rodar. Ele saiu da ressalva da v10 e tem só a ressalva baixa V11-2 (texto).
- O item 22 está corretamente marcado `[x]`. A anotação "conferido nas v9, v10 e v11" foi escrita antes desta rodada, mas é verdadeira agora: recalculei tudo e confere.

Não há ressalva alta. Há uma média (V11-1, que bloqueia só a parte post hoc do item 24) e três baixas.

**Fase 0: NÃO LIBERADA.** O motivo é o mesmo da v7 à v10, e não é de texto: a TASK-000 e a Fase −1 **não foram executadas**. A liberação depende dos critérios de aceite da TASK-000 (L36–58) e do resultado da Fase −1 registrado no ADR-002.

---

## 2. Conferência item a item (V10-1 a V10-7)

| # | Status | Evidência |
|---|---|---|
| **V10-1** item 18, metade 2 | ✅ / resíduo | **Corrigido:** a TASK-000 L25 adota a **estimativa analítica** "sem depender de knob do SessionBank em RAM": `wall_step_sem_reuso = wall_step_ref + (tokens_de_prefixo_comum / prefill_tok_s)` por turno, com o prefill do decode_bench em 1K/8K/32K. O limiar é "+20%" sobre a mediana. A variante `--ssd-session-cache off` é chamada "SSD off", "não 'sem reuso'", e "serve só de diagnóstico". O MVP L28 e o PLANO L291 não precisavam mudar.<br>**Resíduos (V11-2, baixa):** (a) a agregação está ambígua: `wall_step_ref` é mediana por run, mas o prefixo é medido por turno; (b) prefixos > 32K não têm taxa medida; (c) o critério de aceite L51 ainda diz "TTFT/wall por step"; (d) o ASR-001 L89, a TASK-000 L54 e o HANDOFF L23/L31 chamam a mesma variante de "sem cache", e não de "SSD off" |
| **V10-2** comparador | ✅ | ASR-001 L89: "Comparador primário: MTPLX **com** cache. A variante … sem cache … é **só diagnóstico** … não converte falha em aprovação. Não há segundo teste." A frase invertida ("antes de declarar não inferioridade") sumiu (grep vazio). A TASK-000 L54 diz "variante sem cache só como diagnóstico" e o HANDOFF L31 é coerente |
| **V10-3** isolamento | ✅ / resíduo | ASR-001 L87: "Antes de cada braço de referência (piloto e gate): `launchctl bootout …` → `mv ~/.mtplx/session-bank <backup datado>` → `mkdir` → `launchctl bootstrap …` → esperar o `/health`; registrar a contagem inicial de entradas, que deve ser 0". L88: ordem fixa (todas as seeds de `s2`, depois `e1`; no tool-calling, `s2 → egd4 → c1 → e1`) e Δ de `restore_hits`/`restore_misses`. L185: "Rebuild nativo, upgrade do venv ou mudança de diff também exigem esvaziar o `~/.mtplx/session-bank`". A TASK-000 L24 (item 17) repete a ordem.<br>**Resíduo (V11-3, baixa):** falta confirmar a saída do processo antes do `mv` e o sha256 do plist antes do `bootstrap` |
| **V10-4** wall_step | ✅ / **erro novo** | L97: `wall_step = mediana(elapsed_s / steps)`. L98: o engine roda com `--timeout 1800` e o timeout é aplicado post hoc (`passed` e `elapsed_s ≤ timeout_engine`). O `wall_step_engine` sai das mesmas runs. L101 reescrita, sem a contradição ("O fator usa o maior entre a razão de decode e a de wall por step; o teto de 1.800 s limita a compensação"). O item 24 é coerente.<br>**Porém a razão de wall está invertida (V11-1, média, §3).** O erro já existia na v10 e não foi apontado lá |
| **V10-5** `timeout_ref` | ✅ | ASR-001 L96: "`timeout_ref = 600 s` para `s2_kv_wal` e `egd4_webhook_api`; `900 s` para `e1_etl_pipeline` e `c1_cli_query`". Item 24 (L31): "usar `timeout_ref` 600 s em s2/egd4 e 900 s em e1/c1". Item 17 (L24): "600 s (s2)/900 s (e1)". O "ou declarar 900 s" sumiu (grep vazio) |
| **V10-6** campos/hashes | ✅ | ASR-001 L90 inclui `pack_source_sha256`, `tokenizer_config_sha256`, `generation_config_sha256`, `tokenizer_template_hash`, `restore_hits_delta` e `restore_misses_delta`. A L183 traz os sha256 de `encoding_qwen4.py`, `tokenization_qwen4.py` e `tiktoken.model`, **conferidos byte a byte**, e a nota de que o template hash não cobre o encoder. O item 22 lista os 9 arquivos.<br>**Observação sem ressalva:** a L90 não tem campos próprios para os sha256 dos três arquivos do encoder. Sugiro `pack_encoder_sha256`, `pack_tokenization_sha256` e `pack_tiktoken_sha256`, ou um campo agregado. Isso é cosmético, porque a L185 já invalida a referência por qualquer hash do pack |
| **V10-7** HANDOFF/TASK | ✅ / resíduo | O item 22 está `[x]` (o grep `^22\. \[ \]` volta vazio). HANDOFF L28: "timeout escalado por `max(tok/s, wall por step)`". L59: "itens 1–17, 18 metade 1, 19–25". A numeração 1–7 está sem duplicata (L59–65). As L70–71 listam a v10 e a v9. "session-bank" está correto (grep vazio para "sessão-bank").<br>**Resíduos (V11-4, baixa):** a L10 ainda diz "docs corrigidos até v9" e a L122 diz "2 médias + 7 baixas" para a v10, que teve 2 médias e 5 baixas |

### Greps (todos em `bash`, com array de caminhos; rc=1 = vazio)
- **§3 da v10, grep 1** (`antes de declarar não inferioridade|ignora prefill|ou declarar 900 s`): **vazio**.
- **§3 da v10, grep 2** (`timeout escalado por tok/s|itens 1-15, 19-21|sessão-bank` no HANDOFF): **vazio**.
- **§3 da v10, grep 3** (`^22\. \[ \]`): **vazio**.
- **§3 da v9** (2 greps), **§3 da v8** (2 greps), **§3 da v7** (2 greps), **v6** (resíduos e ADR-002), **v5** (grep longo) e **conferência da v5**: **todos vazios**.
- **Grep extra desta rodada** (`wall_step_ref / wall_step_engine|corrigidos até v9|7 baixas|variante sem cache|variante de lançamento sem cache`): acha a ASR-001 L97 (V11-1), as ASR-001 L89, TASK-000 L54 e HANDOFF L23/L31 (V11-2d) e as HANDOFF L10/L122 (V11-4).

### Conferência manual dos 3 pontos da §3 da v10
1. **Item 18, metade 2, por knob validado ou por estimativa analítica:** ✅ adota a estimativa analítica, declara que é estimativa e chama a variante SSD de "SSD off, só diagnóstico". O resíduo de agregação e de faixa está na V11-2 (baixa).
2. **O ASR-001 pré-especifica o comparador primário e a variante sem cache não converte falha em aprovação:** ✅ L89, incluindo "Não há segundo teste".
3. **Isolamento antes de cada braço na ordem `bootout → mv → mkdir → bootstrap`, com a ordem das tarefas nomeada:** ✅ L87 e L88, mais "/health com 0 entradas" e a L185 para rebuild, diff e upgrade. O resíduo operacional está na V11-3 (baixa).

---

## 3. Ressalvas novas

| ID | Sev. | Arquivo | Linha | Problema | Correção |
|---|---|---|---|---|---|
| **V11-1** | **média** | ASR-001 (implementado pelo item 24 da TASK-000) | 97 (TASK-000 L31) | **A razão de wall por step está invertida.** `timeout_engine = timeout_ref × max(tok_s_ref / tok_s_engine, wall_step_ref / wall_step_engine)`. A razão de decode está certa: um engine mais lento tem `tok_s_engine` menor e a razão fica > 1. Já a de wall está ao contrário: um engine mais lento por turno tem `wall_step_engine` **maior**, e a razão fica < 1. Exemplo: decode 70 → 40 tok/s (razão 1,75) e wall por turno 2,5× maior por re-prefill sem reuso. O termo de wall dá 0,4, o `max` fica em 1,75 e o s2 ganha 1.050 s em vez de 1.500 s. Ou seja, a compensação de prefill que a V9-1/V10-4 introduziu **nunca dispara** no caso para o qual foi criada (L101: "O item 18 cobre o risco de prefill sem reuso"). Ela só dispara quando o engine é *mais rápido* por turno, e aí dá tempo extra a quem não precisa. O efeito líquido é um viés contra o engine (falso "não passa") no gate do MVP, exatamente na Fase em que o MVP pode não ter reuso. O erro já estava no texto revisado pela v10 e passou despercebido | Na L97, trocar por `max(tok_s_ref / tok_s_engine, wall_step_engine / wall_step_ref)`. Acrescentar uma frase de sanidade: "as duas razões são > 1 quando o engine é mais lento". Opcional: notar que, com o termo de wall, o critério equivale a um orçamento de turnos (`elapsed_s / wall_step_engine ≤ timeout_ref / wall_step_ref`) limitado pelo teto de 1.800 s. No item 24, nada muda no texto, mas o wrapper deve usar a fórmula corrigida. Recomendo um teste unitário do wrapper com um engine 2× mais lento por turno, que deve dar `timeout_engine` = 2 × `timeout_ref` |
| V11-2 | baixa | TASK-000 / ASR-001 / HANDOFF | 25, 51, 54 / 89 / 23, 31 | **(a)** A fórmula do item 18 mistura escalas: `wall_step_ref` é a mediana por run (ASR L97), mas o prefixo comum é medido por turno. Não diz como agregar (por turno e depois por run? sobre quais runs?) nem se a metade 1 loga os prompts **nas mesmas runs** do item 17. **(b)** O decode_bench mede o prefill só em 1K/8K/32K, mas os prefixos de uma run s2/e1 com janela de 65.536 passam de 32K. **(c)** O critério de aceite L51 ainda diz "TTFT/wall por step", o que sugere medir o TTFT com reuso desligado, que a metade 2 não faz mais. **(d)** A V10-1 pediu "SSD off" em qualquer caso, mas o ASR L89, a TASK L54 e o HANDOFF L23/L31 chamam a mesma variante de "sem cache". Com o SessionBank em RAM ligado, ela não é "sem cache" | **(a)** "Por run: `wall_step_sem_reuso(run) = elapsed_s/steps + média_turnos(prefixo_i / prefill_tok_s(prefixo_i))`; comparar a mediana sobre as runs do piloto do item 17 (prompts logados nessas runs) com a mediana de `wall_step_ref`; decide se > +20%". **(b)** "Interpolar linearmente em log(L) entre 1K/8K/32K; acima de 32K, usar a taxa de 32K (conservador contra 'reuso entra') ou acrescentar 64K ao decode_bench". **(c)** L51: "estimativa analítica de wall por step, limiar +20%". **(d)** Trocar "sem cache" por "SSD off" nos quatro pontos |
| V11-3 | baixa | ASR-001 / TASK-000 | 87 / 24 | O procedimento de isolamento não diz: **(i)** que é preciso confirmar que o PID saiu antes do `mv`. O cold tier tem escritor assíncrono (`writer_backlog_bytes`) e o `bootout` encerra o processo com `exit timeout = 5`. Um `mv` com o escritor ainda ativo pode deixar o backup ou o diretório novo inconsistentes. **(ii)** Que é preciso conferir o sha256 do plist ativo contra o congelado imediatamente antes do `bootstrap`, porque o `bootstrap` carrega o plist ativo, não o congelado. **(iii)** De onde vêm os contadores para o Δ. Eles são do processo (`cold_tier.restore_hits`/`restore_misses`, zerados no reinício) e são lidos pelo `/health` ou pelo snapshot do `trace_record` | L87: "… `bootout` → confirmar que `launchctl print gui/501/local.mtplx.qwen4` falha ou não mostra PID → `mv` … → `mkdir` → `shasum -a 256` do plist ativo = L114 → `bootstrap` → `/health`". L88: "Δ lido de `cold_tier.restore_hits`/`restore_misses` (contadores do processo) antes e depois de cada run" |
| V11-4 | baixa | HANDOFF | 10, 122 | A L10 diz "Estado atual (docs corrigidos até v9)", mas devia dizer v10. A L122 diz "2 médias … + 7 baixas" para a v10. A v10 teve 2 médias e 5 baixas (V10-3 a V10-7), ou 7 ressalvas no total | L10: "até v10". L122: "2 médias + 5 baixas". Na próxima atualização, incluir a linha da v11 |

**Observações sem ressalva:**
- **Item 24:** `wall_step = elapsed_s / steps` não trata `steps = 0`, que é possível numa run morta antes do primeiro `turn_end`. Basta excluir essas runs da mediana e registrar a exclusão.
- **Teto de compensação:** com o teto fixo de 1.800 s, o e1 e o c1 (`timeout_ref` de 900 s) têm compensação máxima de 2×, e o s2 e o egd4 têm 3×. É coerente com a regra, mas vale deixar explícito no relatório do gate.

**`grep` para a próxima conferência** (deve voltar vazio; rodar em `bash` ou com os caminhos expandidos):
```
grep -nE "wall_step_ref / wall_step_engine|TTFT/wall por step" docs/ASRs/ASR-001-performance.md docs/tasks/TASK-000-harness.md
grep -nE "variante (de lançamento )?sem cache" docs/ASRs/ASR-001-performance.md docs/tasks/TASK-000-harness.md HANDOFF.md
grep -nE "corrigidos até v9|\+ 7 baixas, corrigidas nesta rodada" HANDOFF.md
```
**Conferência manual que o `grep` não pega:**
1. Na fórmula corrigida da L97, as duas razões são > 1 para um engine mais lento (V11-1). O teste do wrapper do item 24 com 2× por turno dá 2 × `timeout_ref`.
2. O item 18 diz como agregar (por run, nas runs do item 17) e o que fazer com prefixos > 32K (V11-2).
3. O isolamento confirma a saída do PID e o sha256 do plist antes do `bootstrap` (V11-3).

---

## 4. O que não foi verificado

- **O `tokenizer_template_hash` vivo e o `/health` como um todo:** não fiz request, por instrução. O valor `fa5c7fb06ab489f8` aparece no ASR-001 L183 como se fosse leitura do `/health`, mas foi corroborado só pelas 43 entradas do manifest (gravadas pelo processo anterior, com o mesmo pack). Conferir no primeiro `/health` do item 16.
- **Se os contadores `restore_hits`/`restore_misses` aparecem no `/health`** com esses nomes: confirmei só que existem no cold tier e no snapshot do `trace_record.py`. Não li o payload do `/health`.
- **O comportamento do `bootout` com o escritor do cold tier ativo** (V11-3): verificado só pela leitura do código e do `exit timeout = 5` do `launchctl`. Não testei, porque exigiria reiniciar o serviço.
- **O conteúdo dos shards** (21 GB + mtp + ngram): não recalculei, como na v10, para não mexer no page cache do serviço. O `.mtplx-source.json`, que traz o sha256 por shard, confere.
- **O effort efetivo em tempo de execução** (`high` → 6144 com tools, novelty-close ativo) e **o `seed`/`min_p` em todas as lanes MTP:** ficam para os itens 23 e 17.
- **O poder da tabela do ASR-001 (L68–73):** não recalculei. Os valores são idênticos aos conferidos na v7.
- **A API C do mlx-c:** continua sem mlx-c instalado. É o passo 7 da Fase −1.

---

## 5. Próximos passos (ordem)

1. **Agora:** começar a Fase −1 e os itens 1–16, 18 (metade 1), 19–23 e 25 da TASK-000. O item 24 pode ser construído em paralelo, desde que não codifique a fórmula da L97 como está.
2. **Antes do item 24 (post hoc) e do item 17:** corrigir a V11-1. É um quociente na L97 e uma frase de sanidade. Na mesma edição (~10 min), corrigir as baixas V11-2, V11-3 e V11-4.
3. **Item 17:** isolar o session-bank com o procedimento da L87 (com os acréscimos da V11-3), rodar o piloto com N = 36, gravar o Δ de `restore_hits`/`restore_misses` e o `wall_step` e logar os prompts tokenizados (metade 1 do item 18) nas mesmas runs. Depois, recalcular o N pelo p medido.
4. **Item 18, metade 2:** aplicar a estimativa analítica sobre as runs do item 17, com a regra de agregação da V11-2.
5. **Liberação da Fase 0:** quando a TASK-000 passar nos critérios L36–58 e o ADR-002 tiver o resultado da Fase −1. Bastam o `grep` acima vazio e a conferência manual dos 3 pontos. Não é preciso outra rodada completa de validação.
