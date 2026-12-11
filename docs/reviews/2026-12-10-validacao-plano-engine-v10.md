---
id: REV-2026-12-10-V10
title: "Validação do plano do inference engine — v10 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v10 (2026-12-10)

Esta é a revisão independente feita depois das correções da v9 (V9-1 a V9-8). As linhas citadas referem-se ao estado dos arquivos às 01:11 (`mtime` de `ASR-001-performance.md`, `TASK-000-harness.md`, `PLANO_ENGINE.md` e `HANDOFF.md`). Nenhum documento do plano foi editado: este arquivo é o único escrito.

Não fiz nenhum request HTTP ao MTPLX, nem mesmo `GET /health`. Não reiniciei o serviço e não rodei o LiveBench. As leituras foram estas:
- `launchctl print gui/501/local.mtplx.qwen4` e `lsof -p 84202`;
- leitura somente-leitura (`?mode=ro`) do `~/.mtplx/session-bank/manifest.sqlite`;
- código do checkout do MTPLX;
- hashes recalculados no disco.

## 0. Fatos conferidos no disco nesta rodada

- **O plist congelado continua idêntico ao ativo.** `bench/mtplx/local.mtplx.qwen4.plist` e `~/Library/LaunchAgents/local.mtplx.qwen4.plist` têm o mesmo sha256 (`4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`), e o `cmp` não acha diferença. É o mesmo hash do ASR-001 L111. O plist ativo não muda desde 2026-12-08 15:40.
- **O bloco do ASR-001 confere com o plist e com o `launchctl`.** Comparei por script (`plistlib` e regex contra o XML das L117–169):
  - `ProgramArguments` é igual nos três (37 strings).
  - `EnvironmentVariables` é igual (9 chaves). O `launchctl` acrescenta só `OSLogRateLimit` e `XPC_SERVICE_NAME`.
  - `WorkingDirectory` = `/Users/shibuka/Projetos/MTPLX`.
  - O serviço está assim: PID 84202, `state = running`, `keepalive | runatload`.
- **O commit e o diff conferem.** HEAD = `3e6782b28173969eeedf4de7210e49edbb83d4b5`. O diff está em `openai.py` e `request_policy.py`. `git -C … diff | shasum -a 256` = `9191a744…fcb64bf` ✅. Esse diff é exatamente o que faz `minimal`/`none`/`disable(d)` desligarem o thinking (`openai.py:39770–39775`). Ou seja, o comportamento descrito no ASR-001 L89 e na SPEC-001 L31 depende do diff não commitado, que já faz parte da referência.
- **O binário nativo confere.** O `lsof -p 84202` mostra carregado `native/build/cpython-313-darwin/_engine.cpython-313-darwin.so`. O sha256 dele é `ce972b42…b1c1635` ✅, com `mtime` de 2026-12-07 19:20.
- **O venv confere.** `/opt/homebrew/var/mtplx/venv-2.13.3/bin/pip freeze | shasum -a 256` = `bdf481cb…c03d7` ✅. Com `--all` dá `b2f747c6…`, que é o que a L178 diz. As versões são `mlx==0.32.2`, `mlx-metal==0.32.2` e `mlx-lm==0.31.3` ✅.
- **O pack confere: os seis hashes da L180 batem.**

  | Arquivo | sha256 |
  |---|---|
  | `config.json` | `6124051a…` |
  | `mtplx_runtime.json` | `4ca00773…` |
  | `model.safetensors.index.json` | `d7f0c1bf…` |
  | `.mtplx-source.json` | `49ebc2cf…` |
  | `tokenizer_config.json` | `905ca410…` |
  | `generation_config.json` | `fd7aeda4…` |

  Também conferi o conteúdo do disco contra o próprio `.mtplx-source.json`. O git blob id bate em `encoding_qwen4.py`, `tokenization_qwen4.py`, `tokenizer_config.json`, `generation_config.json`, `config.json`, `mtplx_runtime.json`, `model.safetensors.index.json` e `qwen4_detector.py`. O sha256 do `tiktoken.model` (`0962a705…`) também bate.
- **O `tokenizer_template_hash` foi verificado só de forma indireta.** Não li o `/health` por causa da restrição de não fazer requests. As 43 entradas do manifest do session-bank têm `template_hash = fa5c7fb06ab489f8`, o mesmo valor da L180. Pelo código, esse hash é `sha256(chat_template)[:16]` ou, sem template, `sha256(repr(type(tokenizer)))[:16]` (`openai.py:1680–1684`). O `tokenizer_config.json` do pack **não tem** `chat_template` e não existe `.jinja`. Portanto, esse hash **não** cobre o conteúdo do encoder Python (`encoding_qwen4.py`) (V10-6).
- **Estado do session-bank SSD:** 16 GB, no teto do `--ssd-session-cache-max-size 16G`. São **43 entradas**, criadas entre 2026-12-09 19:52 e 22:52:36, todas do mesmo pack e template, com soma de `hits` = 1. As entradas são **anteriores ao diff atual**: o `openai.py` foi modificado às 22:52:46 e o `request_policy.py` às 22:52:58. O `policy_fingerprint`, que é a chave do lookup junto com `model_path`, `template_hash` e `draft_head`, **não inclui** commit, diff nem binário nativo (`openai.py:29502–29565`). Entradas de um build anterior continuam restauráveis. Hoje isso é inócuo, porque o diff só mexe em `minimal`/`none` e o gate usa `high`, mas a regra não protege rebuilds futuros (V10-3).
- **`--ssd-session-cache off` desliga só o tier frio (SSD).** O `lookup_prefix_boundary` retorna `ssd_cache_off` (`cold_tier.py:1388–1390`). O SessionBank em RAM é outra coisa e continua ativo: é ele que faz a continuação do prefixo vivo entre os turns de uma mesma run. Ele é controlado por `MTPLX_SESSION_BANK_MAX_BYTES`/`_MAX_ENTRIES`/`_IDLE_TTL_S` (`engine_session.py:153–180, 325–360`). `MAX_ENTRIES` não aceita 0 (mínimo 1, `engine_session.py:102–120`). Não achei um knob único que desligue todo o reuso (V10-1).
- **O harness não mudou.** `run_one.py` = `23a26633…c5a689` e `run_batch.py` = `7965df82…`, os mesmos da v9. `TASK_TIMEOUTS = {"e1_etl_pipeline": 900, "c1_cli_query": 900}` (L23). O comentário das L20–22 diz que o e1 e o c1 "regularly hit 600s mid-work". O `run_one.py` grava `steps` (L627) e `elapsed_s` (L988). O `trace_avg_ttft_s` vem de `mtplx_trace.py`/`compare.py` e é específico do MTPLX.
- **A TASK-000 e a Fase −1 continuam sem execução.** Não existe `bench/decode_bench*`, `docs/benchmarks/` e `docs/learnings/` estão vazios, o ADR-002 não tem resultado (L68 ainda é instrução) e o `zig` não está instalado. O checkbox do item 22 continua `[ ]` (TASK-000 L29).

---

## 1. Vereditos

**Fase −1: APROVADO.** Nada mudou no escopo desde a v8 e a v9: o ADR-002 L57–68 e o PLANO L240–249 têm os mesmos 9 passos. Pode começar.

**TASK-000: APROVADO para os itens 1–17, 18 (metade 1) e 19–25.**
- **Item 22:** pode ser marcado. Recalculei todos os hashes e todos conferem. O `tokenizer_template_hash` foi corroborado pelo manifest, e o valor vivo fica para o primeiro `/health` do item 16. O isolamento do session-bank no item 24, que a v9 deixou em ressalva, está resolvido pela opção 2.
- **Item 18, metade 2: com ressalva média (V10-1), não rodar como está.** A variante desliga só o SSD. O reuso entre turns, que é o que a decisão do item 18 precisa medir, continua ligado pelo SessionBank em RAM.
- **Item 17:** pode rodar. A ressalva média V10-2 diz respeito ao *fallback* do gate, que só entra em jogo quando existir o engine. Recomendo corrigir a V10-2 e a V10-3 (texto, ~10 min) **antes** do item 17, porque é ele que fixa a referência.

Não há ressalva alta. Há duas médias (V10-1 e V10-2), e nenhuma afeta a Fase −1 nem os itens aprovados acima. As demais são baixas.

**Fase 0: NÃO LIBERADA.** O motivo é o mesmo da v7, da v8 e da v9, e não é de texto. A TASK-000 e a Fase −1 **não foram executadas** (não há nenhum artefato). A liberação depende dos critérios de aceite da TASK-000 (L36–58) e do resultado da Fase −1 no ADR-002.

---

## 2. Conferência item a item (V9-1 a V9-8)

| # | Status | Evidência |
|---|---|---|
| **V9-1** session-bank | ✅ / resíduos | O ASR-001 L87 escolhe a opção 2: o cache é parte da referência e fica ligado. Grava o Δ de `restore_hits` por run ("contador cumulativo: medir antes e depois"), não descarta runs e declara o viés conservador. O timeout usa o wall por step (L87 e L95), e há fallback para a variante sem cache. O item 24 (L31) e o critério L54 são coerentes. `restore_hits = 0` não aparece mais como condição de descarte (grep vazio). **Resíduos:** (a) o fallback troca o comparador depois de ver a falha (V10-2, média); (b) o estado inicial do cache não é fixado, ao contrário do que a opção 2 da v9 incluía ("isolar só antes do braço") (V10-3, baixa); (c) a fonte de `wall_step_engine` não é definida e a L98 ficou contraditória (V10-4, baixa) |
| **V9-2** codec | ✅ | ASR-001 L89: "`medium` vira `low` (teto 1536); `minimal`/`none`/`off` desligam o thinking". Bate com a SPEC-001 L31 e com o código (via diff). O HANDOFF L60 repete |
| **V9-3** HANDOFF | ✅ / resíduos | L5 = "v9 fechada, aguardando conferência v10". L10 = "corrigidos até v9". L59: item 22 "conferidos na v9; marcar". L60: `high` → 6144 com tools. L22 e L25–32 trazem as decisões v8/v9. L100–104 trazem os V6-x resolvidos. **Resíduos:** o checkbox do item 22 na TASK-000 L29 continua desmarcado, a L27 diz "timeout escalado por tok/s", a L58 lista "itens 1-15, 19-21" e há outros detalhes (V10-7, baixa) |
| **V9-4** `TASK_TIMEOUTS` e N/4 | ✅ / resíduo | O item 24 cita `e1` e `c1`. ASR-001 L104 e item 25: "N/4 por tarefa, arredondado para cima, mesma lista de seeds por tarefa nos dois braços". **Resíduo:** o item 24 deixa em aberto "ou declarar 900 s como `timeout_ref` deles", o que contradiz o ASR-001 L94 (`timeout_ref = 600 s`) (V10-5, baixa) |
| **V9-5** fingerprint | ✅ / resíduo | L178: caminho completo do pip, sem `--all`, com a observação sobre o `--all`. L180: hashes de `.mtplx-source.json`, `tokenizer_config.json` e `generation_config.json`, mais o `tokenizer_template_hash`. Item 22 coerente. **Recalculei tudo e confere** (§0). **Resíduo:** a lista de campos por JSON (L88) não ganhou os novos campos, e o template hash não cobre o encoder Python (V10-6, baixa) |
| **V9-6** decode_bench | ✅ | ASR-001 L45: "campos de fingerprint da lista de comparabilidade (`native_engine_sha256`, `venv_freeze_sha256`, `pack_*_sha256`), não só `mtplx_commit`/`diff_sha256`" |
| **V9-7** item 18 metade 2 | ⚠ parcial | Item 18 (L25): "variante de lançamento sem reuso: `--ssd-session-cache off` e serviço reiniciado, plist próprio com sha256" ✅ como texto. Mas o SessionBank em RAM continua ativo, como a v9 já apontava ("mais o bank em RAM desligado"). O reinício só zera o bank no início, e ele volta a se encher dentro da run. **Vira a V10-1 (média)** |
| **V9-8** PLANO | ✅ | L130, L418 e L485: "(padrão do backend 3, máximo 3 (`--depth`); serviço de referência 2, ASR-001)". A L307, a SPEC-002 L19 e a L80 são coerentes |

### Greps (todos com bash e array de caminhos; rc=1 = vazio)
- **§3 da v9, grep 1** (`e .minimal. viram|faltam os hashes|corrigidos até v7|padrão 3, máximo 3 \(\`--depth\`\)\)`): **vazio**.
- **§3 da v9, grep 2** (`A primeira run de cada tarefa no braço deve ter .restore_hits = 0.` no ASR-001): **vazio**.
- **§3 da v8, grep 1** (`seed fixo|não aparece em nenhum|três escolhas|V6 fechado|já foi respondida com a v8|piorar além de δ`): **vazio**.
- **§3 da v8, grep 2** (`registrar o sha256 do prompt e a margem` na TASK-000): **vazio**.
- **§3 da v7, grep 1** (`depth\` | \`3|--depth 3|passed_if_graded|N = 36 cai para ~40%|poder volta a 85%|pendente V6-1/2/3`): **vazio**.
- **§3 da v7, grep 2** (`^9\..*append-only`): **vazio**.
- **v6, resíduos** (`microbench \(firme\)|\+30-50%|…|~63 MB/seq\)`): **vazio**.
- **v6, ADR-002** (`^(6|7)\. Testar no MTPLX`): **vazio**.
- **v5** (grep longo) e **conferência da v5** (`máximo 3 (\`--depth\`), máximo 3|(4 slots)|…`): **vazios**.
- **Grep extra desta rodada** (`restore_hits = 0|descartad|minimal. vira|padrão 3, máximo 3|−20 pp|-20 pp|85 ?%|serviço de referência`):
  - acha só ocorrências corretas: as notas do "serviço de referência 2" no PLANO e na SPEC-002;
  - o PRD-004 L12 ("KV descartado"), que não tem relação com o session-bank;
  - o HANDOFF L100 ("não de 85% fixo").

  Nenhum resíduo.

Observação de método: no zsh, `$D` com vários caminhos não sofre word-splitting. O grep sai com rc=2 ("No such file") e **parece** vazio. Os greps da §3 devem rodar como estão escritos (com `docs/{…}` expandido pelo shell) ou dentro de `bash -c`. Conferi o rc de cada um.

### Conferência manual dos 3 pontos da §3 da v9
1. **O ASR-001 L87 escolhe a opção (1) ou a (2), com a ordem `bootout → mv → mkdir → bootstrap` e o `restore_hits` medido como Δ por run:** ✅ escolhe a (2), com Δ por run e sem descarte. Porém **a ordem `bootout → mv → mkdir → bootstrap` não foi escrita**, porque a L87 não isola o cache em momento nenhum, nem antes do braço. A opção 2 da v9 previa isolar "só antes do braço". Sem isso, o braço de referência começa com as 43 entradas de ontem (V10-3, baixa: o viés continua conservador contra o engine).
2. **O item 24 trata o `TASK_TIMEOUTS` do `e1` e do `c1`, e o ASR-001 L104 diz como o N se distribui:** ✅, com o resíduo do "ou 900 s" (V10-5).
3. **O item 18 diz quais knobs desligam o reuso:** ⚠ só `--ssd-session-cache off`. Isso não desliga o reuso entre turns (V10-1).

---

## 3. Ressalvas novas

| ID | Sev. | Arquivo | Linha | Problema | Correção |
|---|---|---|---|---|---|
| **V10-1** | **média** | TASK-000 (e PLANO, MVP) | 25 (PLANO 290–291; MVP L28) | **A metade 2 do item 18 mede a ablação errada.** `--ssd-session-cache off` desliga só o tier frio (`cold_tier.py:1388–1390`). A continuação do prefixo entre turns de uma mesma run, que é o "reuso entre turns" da Fase 3 (PLANO L291) e o que o item 18 decide se entra no MVP, é feita pelo SessionBank em RAM. Esse bank continua ligado: o reinício o zera, mas ele volta a se encher dentro da run. Com isso, o `trace_avg_ttft_s` e o wall por step com "reuso desligado" vão piorar pouco. A regra de +20% tende a concluir "reuso **não** entra no MVP", que é um falso negativo. O engine do MVP sem reuso refaria o prefill do contexto inteiro a cada turn, e isso só apareceria no gate do MVP (teto de 1.800 s). `MTPLX_SESSION_BANK_MAX_ENTRIES` não aceita 0 (`engine_session.py:102–120`), então não existe um knob óbvio | Reescrever a metade 2 com uma de duas opções:<br>**(a) Ablação completa:** identificar no código o knob que desliga a restauração/continuação do SessionBank (candidatos a confirmar: `MTPLX_SESSION_BANK_MAX_BYTES` mínimo, `MTPLX_SESSION_*_RESTORE=0`, `MTPLX_SESSION_LIVE_FRONTIER_REFERENCE_RESTORE`) e registrá-lo no item com o sha256 do plist da variante. **Critério de validade:** o trace mostra prefill ≈ tamanho do prompt inteiro em todo turn (0 tokens reaproveitados). Se não houver knob, usar a (b).<br>**(b) Estimativa analítica:** a partir da metade 1 (tokens de prefixo comum por turn) × prefill tok/s do decode_bench (1K/8K/32K), estimar o wall por step sem reuso e aplicar o mesmo limiar de +20%. Declarar que é estimativa.<br>Em qualquer caso, renomear a variante só-SSD para "SSD off", e não "sem reuso" |
| **V10-2** | **média** | ASR-001 / TASK-000 / HANDOFF | 87 / 54 / 30 | **O fallback troca o comparador depois de ver o resultado.** "Se o engine falhar por timeout, repetir o piloto com uma variante sem cache … antes de declarar não inferioridade". O engine ganha uma segunda chance contra um comparador mais fraco (MTPLX sem cache, com `timeout_ref` fixo de 600 s e `wall_step_ref` maior, o que também aumenta o `timeout_engine`). A escolha é condicionada à falha, então são dois testes e o α real passa de 0,05 (até ~2α, menos pela correlação). Isso invalida a garantia de "risco de falso passa" que a própria L87 usa como justificativa. Além disso, a frase está invertida: "antes de declarar **não inferioridade**" é o resultado de *aprovação*. O sentido pretendido parece ser "antes de declarar que não passa" | Pré-especificar antes do item 17, com uma de três opções:<br>**(a) Comparador primário = MTPLX com cache** (como hoje). A variante sem cache é **só diagnóstico**: explica a falha e alimenta o item 18 e a Fase 3, mas não converte falha em aprovação.<br>**(b) Comparador primário = MTPLX sem cache**, decidido agora. O braço com cache vira diagnóstico.<br>**(c) Dois comparadores com α dividido:** IC de Newcombe bilateral de 95% em cada um (α = 0,025 unilateral por teste). Aprova só se passar no primário, ou declarar a regra de Bonferroni.<br>Recomendo a (a). Corrigir também a frase invertida e o critério L54 ("variante sem cache só se o engine falhar por timeout" → "só como diagnóstico") |
| V10-3 | baixa | ASR-001 | 87, 182 | **O estado inicial do cache SSD não é fixado.** O braço de referência (piloto e gate) começa com o que estiver no `~/.mtplx/session-bank`. Hoje são 43 entradas de 2026-12-09 19:52–22:52, criadas por um processo com código **anterior** ao diff da referência, e o diretório está no teto de 16 GB (evicção LRU durante o braço). O `policy_fingerprint` não inclui commit, diff nem binário, então um rebuild futuro (que a L182 diz invalidar a referência) não invalida o cache. A "ordem fixa" das tarefas não é dita. O `restore_misses` não é gravado. O viés continua conservador contra o engine, mas a referência não é reproduzível: o piloto e o gate começam com caches diferentes | Na L87: "Antes de cada braço de referência (piloto e gate): `launchctl bootout gui/501/local.mtplx.qwen4` → `mv ~/.mtplx/session-bank <backup datado>` → `mkdir` → `launchctl bootstrap gui/501 ~/Library/LaunchAgents/local.mtplx.qwen4.plist` → esperar o `/health`; registrar a contagem inicial de entradas (0)". Nomear a ordem (ex.: todas as seeds de `s2`, depois `e1`; no tool-calling, `s2 → egd4 → c1 → e1`). Gravar o Δ de `restore_hits` e de `restore_misses`. Na L182: "rebuild, diff ou upgrade também exigem esvaziar o session-bank" |
| V10-4 | baixa | ASR-001 | 87, 95, 98 | O `timeout_engine` usa `wall_step_ref / wall_step_engine`, mas não diz de onde vem `wall_step_engine`. Ele precisa existir **antes** de fixar o timeout do engine, então a definição é circular. O "wall por step" também não tem fórmula. A L98 ("O fator escala só pelo tok/s de decode e ignora prefill") contradiz a L95, que agora usa o `max(…)` com o wall por step | Definir `wall_step = mediana(elapsed_s / steps)` dos JSONs do `run_one.py` (L627, L988). Para o engine: rodar com `--timeout 1800` (o teto) e aplicar o `timeout_engine` **post hoc** (passa só se `passed` e `elapsed_s ≤ timeout_engine`), calculando `wall_step_engine` nas mesmas runs. Reescrever a L98: "o fator usa o maior entre a razão de decode e a de wall por step; o teto de 1.800 s limita a compensação" |
| V10-5 | baixa | TASK-000 / ASR-001 | 31 / 94 | O item 24 deixa a escolha em aberto: "não aplicar `TASK_TIMEOUTS` (`e1` e `c1`; **ou** declarar 900 s como `timeout_ref` deles)". O ASR-001 L94 fixa `timeout_ref = 600 s`. O próprio `run_batch.py:20–22` diz que o e1 e o c1 "regularly hit 600s mid-work", então a escolha muda o `p_ref`, o N e a métrica de tool-calling | Decidir uma das duas e escrever igual nos dois lugares. Se for 900 s, a L94 vira "600 s (s2, egd4); 900 s (e1, c1)", e o piso e o teto do engine passam a ser relativos a esse valor |
| V10-6 | baixa | ASR-001 / TASK-000 | 88, 180 / 29 | **(i)** A lista de campos por JSON (L88) não ganhou os campos novos da L180 (`pack_source_sha256`, `tokenizer_config_sha256`, `generation_config_sha256`, `tokenizer_template_hash`). Ela grava `ssd_session_cache.restore_hits` absoluto, não o Δ.<br>**(ii)** O `tokenizer_template_hash` é `sha256(chat_template)[:16]` ou, sem template, `sha256(repr(type(tokenizer)))[:16]` (`openai.py:1680`). O pack não tem `chat_template`, então o hash não cobre o encoder Python. `encoding_qwen4.py`, `tokenization_qwen4.py` e `tiktoken.model` não têm sha256 direto. O hash do `.mtplx-source.json` prova o manifesto, não o conteúdo do disco | **(i)** Acrescentar os quatro campos à L88 e trocar por `restore_hits_delta`/`restore_misses_delta`.<br>**(ii)** Acrescentar à L180 os sha256 de `encoding_qwen4.py` = `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`, `tokenization_qwen4.py` = `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18` e `tiktoken.model` = `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` (recalculados nesta rodada). Ou escrever "conferir os arquivos do pack contra o `.mtplx-source.json` (git blob id / sha256)", o que já fiz e confere |
| V10-7 | baixa | HANDOFF / TASK-000 | 22, 27, 58, 59, 62–63, 69 / 29 | Vários pontos:<br>• O checkbox do item 22 continua `[ ]` (TASK-000 L29), embora o HANDOFF L59 diga "marcar".<br>• L27: "timeout escalado por tok/s" está desatualizado (agora é `max(tok/s, wall por step)`).<br>• L58: "itens 1-15, 19-21" não reflete o escopo aprovado.<br>• Numeração "5." duplicada nas L62–63.<br>• "Arquivos-chave" não lista a review v9 nem a v10.<br>• L22: "sessão-bank" | Marcar o item 22 (`[x]`, com "conferido na v9 e na v10").<br>L27: "timeout escalado por `max(tok/s, wall por step)`".<br>L58: "itens 1–17, 18 (metade 1), 19–25".<br>Renumerar.<br>Acrescentar a v9/v10.<br>"session-bank" |

**Sem ressalva alta.** As duas médias se resolvem com texto:
- **V10-1** pede uma busca curta no código pelo knob, ou a troca para a estimativa analítica. Bloqueia só a metade 2 do item 18.
- **V10-2** é pré-especificar o comparador. Não bloqueia nenhum item da TASK-000, mas deve ser fechada antes do item 17, junto com a V10-3, para que a referência nasça com a regra definitiva.

**`grep` para a próxima conferência** (deve voltar vazio; rodar em bash ou com os caminhos expandidos):
```
grep -nE "antes de declarar não inferioridade|ignora prefill|ou declarar 900 s" docs/ASRs/ASR-001-performance.md docs/tasks/TASK-000-harness.md
grep -nE "timeout escalado por tok/s|itens 1-15, 19-21|sessão-bank" HANDOFF.md
grep -nE "^22\. \[ \]" docs/tasks/TASK-000-harness.md
```
**Conferência manual que o `grep` não pega:**
1. O item 18, metade 2, nomeia o knob que desliga a continuação do SessionBank em RAM (com o critério "0 tokens reaproveitados no trace") ou adota a estimativa analítica (V10-1).
2. O ASR-001 L87 pré-especifica o comparador primário, e a variante sem cache não converte falha em aprovação (V10-2).
3. O ASR-001 L87 isola o session-bank antes de cada braço de referência, na ordem `bootout → mv → mkdir → bootstrap`, e nomeia a ordem das tarefas (V10-3).

---

## 4. O que não foi verificado

- **O `tokenizer_template_hash` vivo, e o `/health` como um todo:** não fiz request, por instrução. O valor foi corroborado pelas 43 entradas do manifest (`fa5c7fb06ab489f8`), que foram gravadas pelo processo anterior com o mesmo pack. Conferir no primeiro `/health` do item 16.
- **A hora de início do PID 84202:** o `ps` foi bloqueado pelo sandbox. Pelo histórico, o processo subiu depois das 22:52:58 de 2026-12-09, porque o diff carregado é posterior às últimas entradas do cache, e não atendeu requests até a v9.
- **O knob que desliga o SessionBank em RAM (V10-1):** não confirmei. Listei os candidatos pelo nome das variáveis de ambiente, mas não li a semântica de cada um.
- **Se o SSD restaura de fato entre tarefas e entre turns** no protocolo do gate: continua só pela leitura do código. O piloto do item 17 mostra isso com o Δ de `restore_hits`.
- **O conteúdo dos shards** (21 GB + mtp + ngram): não recalculei o sha256. O `.mtplx-source.json` traz o sha256 por shard e confere com o hash registrado, mas os shards em si não foram lidos, para não mexer no page cache do serviço.
- **O effort efetivo em tempo de execução** (`high` → 6144 com tools, novelty-close ativo): verificado só pelo código e pelo diff. É o item 23.
- **Se o `pi` 1.8.0 envia `reasoning_effort: "high"`** com `--thinking high`, e **se o MTPLX honra `seed`/`min_p` em todas as lanes MTP**: como na v8 e na v9, fica para o piloto do item 17.
- **O poder da tabela do ASR-001 (L68–73):** não recalculei. Os valores são idênticos aos conferidos na v7.
- **A API C do mlx-c:** continua sem mlx-c instalado. É o passo 7 da Fase −1.

---

## 5. Próximos passos (ordem)

1. **Agora:** marcar o item 22 e começar a Fase −1 e os itens 1–16, 18 (metade 1) e 19–25 da TASK-000.
2. **Na mesma janela de edição (~20 min), antes do item 17:** corrigir a V10-2 (recomendo a opção a), a V10-3 e a V10-5. Depois, as baixas V10-4, V10-6 e V10-7.
3. **Antes da metade 2 do item 18:** resolver a V10-1. Achar o knob e validar pelo trace, ou usar a estimativa analítica a partir da metade 1 e do prefill do decode_bench.
4. **Item 17:** com o session-bank isolado antes do braço (V10-3), rodar o piloto com N = 36, o Δ de `restore_hits`/`restore_misses` e o wall por step. Recalcular o N pelo p medido e só então montar a referência.
5. **Liberação da Fase 0:** quando a TASK-000 passar nos critérios L36–58 e o ADR-002 tiver o resultado da Fase −1. Para isso bastam o `grep` acima vazio e a conferência manual dos 3 pontos. Não é preciso outra rodada completa de validação.
