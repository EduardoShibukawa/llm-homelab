---
id: REV-2026-12-10-V8
title: "Validação do plano do inference engine — v8 (2026-12-10)"
type: review
status: approved
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-12-10
---

# Validação do plano do inference engine — v8 (2026-12-10)

Esta é a revisão independente feita depois das correções que fecharam a v7 (V7-1 a V7-17). As linhas citadas referem-se ao estado dos arquivos às 00:51–00:53 (último `mtime`: `HANDOFF.md`, 00:53). Nenhum documento do plano foi editado. Também não fiz nenhum request ao MTPLX, não o reiniciei e não rodei o LiveBench. As leituras do servidor foram apenas `GET /health`, `launchctl print` e `lsof` do PID.

## 0. Fatos conferidos no disco nesta rodada

- **O plist congelado é idêntico ao ativo.** O sha256 de `bench/mtplx/local.mtplx.qwen4.plist` e o de `~/Library/LaunchAgents/local.mtplx.qwen4.plist` são o mesmo: `4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`, igual ao do ASR-001 L106. O `cmp` não acha diferença.
- **O bloco do ASR-001 bate com o plist, item por item.** Comparei com um script (`plistlib` contra o XML da L112–165). O resultado foi `ProgramArguments` igual (31 strings) e `EnvironmentVariables` igual (9 chaves). O `launchctl print gui/501/local.mtplx.qwen4` mostra os mesmos argumentos, `working directory = /Users/shibuka/Projetos/MTPLX`, as mesmas 9 variáveis e mais duas que o launchd injeta (`OSLogRateLimit`, `XPC_SERVICE_NAME`), que não fazem diferença. O PID é 84202, `state = running`.
- **O `/health` confirma a configuração.** Ele mostra `depth = 2`, `profile.name = turbo`, `context_window = 65536`, `model_id = mtplx-qwen4-35b-a3b-bare-speed`, `long_context_mtp_depth_policy = off` e `opencode_short_context_depth_policy.active = false`, com `default_depth` 2. Também mostra `startup.started_at` = 2026-12-09 22:53:16 e `requests_completed = 0`. Nada troca a profundidade em tempo de execução.
- **O commit e o diff conferem.** O HEAD de `/Users/shibuka/Projetos/MTPLX` é `3e6782b28173969eeedf4de7210e49edbb83d4b5`. O diff não commitado está em `mtplx/server/openai.py` (+6/−3) e em `mtplx/server/request_policy.py` (+1/−1). O sha256 de `git diff`, `git diff HEAD` e `git diff --no-color` dá o mesmo valor, `9191a744f0a01bf42f8be4437bb483fb4fe2d0dc71e08ccd6f6fe6f53fcb64bf`, igual ao do ASR-001 L110. Os arquivos mudaram às 22:52:46 e 22:52:58 e o servidor subiu às 22:53:16, então o diff está carregado.
- **O código fora do commit não está todo registrado.** O `lsof -p 84202` mostra que o processo carrega `/Users/shibuka/Projetos/MTPLX/native/build/cpython-313-darwin/_engine.cpython-313-darwin.so`. Esse arquivo está **ignorado pelo git** (`!! native/build/`), tem `mtime` 2026-12-07 19:20:08 e sha256 `ce972b42bfe17ae3dd8d2023b3daa4ea98f51f82635821f8cbfb08559b1c1635`. O processo também carrega o `mlx` 0.32.2 e o `libmlx.dylib` do venv `venv-2.13.3` (`mlx-metal` 0.32.2, `mlx-lm` 0.31.3). O commit e o diff não registram nenhum desses (V8-1).
- **O `MTPLX_THINKING_NOVELTY_CLOSE` existe, sim, no checkout.** Ele está em `mtplx/thinking_guard.py:150,165`, que o processo carrega do checkout porque o `PYTHONPATH` tem precedência. O ASR-001 L167 repete o erro da v7 ("não aparece em nenhum `.py`"). O efeito: com o guard ligado (tools + `--agent-thinking-budget auto`), o MTPLX fecha o raciocínio quando um 24-grama se repete 3 vezes numa janela de 4096 tokens, depois de pelo menos 1024 tokens. Para fechar, ele força o texto-ponte "I have enough analysis — deciding now and acting." e `</think>`. Isso muda a saída do braço de referência (V8-5).
- **O effort no caminho de request não é o que o `/health` anuncia.** O modelo é `qwen4_moe`/`qwen4_moe_text` (`config.json`), então `_reasoning_codec_for_state` devolve o `QWEN4_MOE_REASONING_CODEC`, com `effort_levels = (xhigh, high, low)` e padrão `low` (`openai.py:2708–2711`, `descriptors.py:523–530`). O `/health › model_controls` mostra outro codec, o `QWEN4_EXP` (`xhigh, medium, low`, `descriptors.py:533–545`). Consequências:
  - `high` vale e recebe o teto de 6144 (`openai.py:39865–39913`).
  - `medium` e `minimal` vindos do cliente viram `low`, com teto 1536 (`openai.py:~39820`).
  - Os traces de `runs_high_toggles` mostram `"request_reasoning_effort": "high"` 892 vezes.
  - O PRD-002 L13 e o ASR-002 L33 estão certos. O item 23 já pode ser respondido pelo código (V8-6).
- **O harness não grava a maior parte do que o ASR-001 manda registrar.** O JSON do `run_one.py` (sha256 `23a26633…`) tem `sampling.{thinking, temperature, top_p, top_k, presence_penalty, min_p, seed}`, `graded`, `failure`, `hw_peak_swap_mb` (o máximo, não o início e o fim) e `trace_avg_ttft_s`. **Não tem** `context_window`, `run_one_sha256`, `plist_sha256`, `mtplx_commit`, `diff_sha256`, o timeout aplicado, o swap inicial e final nem a versão do `pi` (1.8.0 no `PATH`). O `run_batch.py` tem quatro problemas para o gate:
  - não repassa `--context-window`, então cai no padrão de 86.016;
  - passa **uma** `--seed` para todas as runs;
  - dá 900 s ao `e1` (`TASK_TIMEOUTS`, L22);
  - pula runs com cache por `{harness}_{task}.json` no mesmo diretório de saída (V8-2).
- **O cache de sessão em SSD sobrevive a reinícios.** O diretório `~/.mtplx/session-bank` tem 16 GB no disco (`--ssd-session-cache on`, `max 16G`). Reiniciar o serviço não o limpa (V8-4).
- **A taxonomia de falhas do `run_one.py` não separa erro de tool call.** As categorias são `timeout`, `rss-limit`, `runtime-error`, `nonzero-exit` e `none` (L645–680). Nenhuma corresponde a "falha de protocolo de tool call" (V8-3).
- **A TASK-000 continua sem começar.** Não existe `bench/decode_bench.py` nem `bench/decode_bench/prompts/`, e `docs/benchmarks/` e `docs/learnings/` estão vazios.

---

## 1. Vereditos

**Fase −1: APROVADA, pode começar.** O PLANO L240–249 e o ADR-002 L57–68 têm os mesmos 9 passos, na mesma ordem. Entrou o passo de verificação da API C (`mlx_fast_metal_kernel`/`gather_qmm`). O critério de linguagem passou a ser "diferença de GB/s efetivos ≤ 10%", e o critério de rota agora diz contra o que compara ("overhead do braço mlx-c > 2× o do braço Metal direto"). A TASK-001 L9 continua exigindo "Rota decidida". Não há bloqueante.

**TASK-000: APROVADA para os itens 1–15, 19–21, 22 (concluir) e 23.** Os demais têm condições:
- **Item 16:** liberado quando o item 22 for concluído com os hashes da V8-1. O texto atual do ASR-001 basta para a flag e a variável, mas não para o binário.
- **Item 17 e item 18 (metade 2):** ficam parados até V8-1, V8-2 e V8-4. A parte de tool-calling do item 17 também depende da V8-3.

As três altas da v7 (V7-1, V7-2 e V7-3) estão **fechadas de fato**: conferi no plist, no `launchctl`, no `git` e no `run_one.py`. Os novos problemas são médios e de execução. São campos e protocolo que o texto exige e que o harness ainda não entrega.

**Fase 0: NÃO LIBERADA.** O motivo é o mesmo da v7 e não é de texto. **A TASK-000 não foi executada** (não há nenhum artefato: nem `decode_bench.py`, nem prompts, nem dumps, nem golden tests) e **a Fase −1 não foi executada** (o ADR-002 está sem resultado). Nenhuma correção de documento substitui isso. Quando as duas acabarem, a liberação depende dos critérios de aceite da TASK-000 (L32–53), que agora cobrem os itens 18, 22 e 23.

**Não há bloqueante de severidade alta.** Há cinco ressalvas médias (V8-1 a V8-5). Nenhuma impede a Fase −1 nem os itens independentes do servidor. Elas impedem que o item 17 produza uma referência válida e, portanto, a liberação da Fase 0.

---

## 2. Conferência item a item das correções declaradas (V7-1 a V7-17)

| # | Status | Evidência / observação |
|---|---|---|
| **V7-1** lançamento | ✅ (com a ressalva da V8-1) | ASR-001 L102–171. Bloco literal = plist = `launchctl` (comparado por script). `--depth 2` (L107, L151; o `/health` também mostra 2). sha256 do plist ✅. Commit `3e6782b…` ✅ e sha256 do diff ✅ (recalculados). O modelo do cliente (`--model mtplx/…`) e o do servidor (`--model <pack>` + `--model-id`) estão separados (L108) ✅. TASK-000 L29 ✅. Falta o que o commit não cobre: a extensão nativa ignorada pelo git, as versões do mlx e o pack (V8-1). O bloco não reproduz `WorkingDirectory`, mas o plist congelado tem esse campo (baixa, V8-12) |
| **V7-2** comparabilidade | ✅ texto / ⚠ execução | L80: `pi` sem hkit, `--thinking high`. L81: tarefas. L82: sampling. L83: seeds distintas, a mesma lista nos dois braços. L76: o p ≈ 0,89 está marcado como "não é referência" ✅. L87 lista campos que o `run_one.py` **não grava** (só `seed`, `thinking`, sampling e `graded` existem), e nenhum item da TASK-000 manda gravá-los (V8-2). Fica o resíduo "seed fixo" em SPEC-001 L19 e PRD-001 L34 (V8-7) |
| **V7-3** orçamento | ✅ | L89–95: timeout escalado decidido, piso de 600 s, teto de 1.800 s e campo `graded` (o nome real, `run_one.py:943–987`). O orçamento em tokens ficou explicitamente como "melhoria futura, condicionada a um item novo" (L90) ✅. Falta dizer se a taxa do gate usa `passed` ou `graded`, e o fator escala só pelo tok/s de decode (V8-11, baixa) |
| **V7-4** IC | ✅ | L59: Newcombe hybrid score **bilateral de 90%**, com a equivalência unilateral escrita. L61: sem valor-p |
| **V7-5** poder | ✅ | L65: "sob `p_engine = p_MTPLX`". Tabela L68–73: 0,89 → 83,4% / N 36, 0,81 → 69,7% / N 47, 0,70 → 60,8% / 63 e 0,50 → 54,7% / 73, idênticos ao cálculo exato da v7. L75: o cenário de 41% está separado. O `grep "85 ?%"` só acha HANDOFF L93 ("não de 85% fixo"), que é correto |
| **V7-6** tool-calling | ✅ texto / ⚠ métrica | L97–100: métrica definida e regra de p_ref < 0,3 ✅. Mas (i) o `run_one.py` não classifica falha de protocolo de tool call, (ii) "as 4 tarefas" não são nomeadas e o PLANO L282 diz 2 (s2, e1), e (iii) não está dito se o N é por tarefa ou agregado (V8-3) |
| **V7-7** memória | ✅ texto / ⚠ execução | L19–22: Δswap = 0 na janela, swap inicial registrado e repetição se Δswap > 0 ✅. L20 e TASK-000 L23–24: `--context-window 65536` nos dois braços ✅. Porém o `mtplx_trace.summarize_hw_window` só produz `hw_peak_swap_mb` (o máximo), não o início e o fim, e o `run_batch.py` não repassa `--context-window` (V8-2) |
| **V7-8** TASK-000 | ✅ | Item 16 "só depois do item 22" (L23). Casos históricos do QSA no item 10 (L17). O `grep "^9\..*append-only"` volta vazio. Critérios para o 18 (L49), o 22 (L48) e o 23 (L52) ✅. N piloto separado do N do gate (L24, L47; ASR-001 L77) ✅ |
| **V7-9** reuso | ✅ / baixa | L25: decisão por `trace_avg_ttft_s` e wall por step, "não decidir por tok/s" ✅. "Piorar além de δ" usa δ = 20 pp (pontos percentuais de taxa) para um tempo. Falta um limiar relativo (V8-9) |
| **V7-10** decode_bench | ✅ | ASR-001 L39 e L43: prompts versionados em `bench/decode_bench/prompts/` com sha256. L42: a variante com thinking é `reasoning_effort=low` com 256 tokens totais. L44: `thermal_pressure`, temperatura e espera para resfriar. L7: margem ε. O `/health` já expõe `thermal_pressure.level` (`nominal` agora). O item 15 diz que o ε é registrado no 15, e o ASR-001 diz que é calibrado no 16 (V8-10) |
| **V7-11** rota | ✅ | PLANO L247–248 e ADR-002 L66–67. Resíduo: a "Recomendação" do PLANO L338 ainda diz "overhead de dispatch > 2×" sem o termo de comparação (V8-13) |
| **V7-12** cronograma | ✅ | PLANO L333: "do zero 20–30 / 40–56 (margem maior pela incerteza da Fase 0)". L336: Fase 0 provisória até o item 20 |
| **V7-13** HANDOFF | ⚠ parcial | L17 ("item 10") e L52–58 atualizados. Restam L5 ("V6 fechado"), L58 ("a v7 já foi respondida com a v8", escrito antes da v8 existir), L97–99 (V6-5/6/7 no presente, como se estivessem abertos) e L54 (item 22 "copiar o plist", que já foi copiado) (V8-8) |
| **V7-14** δ | ✅ | `grep "−20 pp\|-20 pp\|δ = −20"` volta vazio. PLANO L24/L27/L374, MVP L14–15, V1 L13/L15 e FINAL L13/L15 dizem "margem δ = 20 pp" |
| **V7-15** SPEC-001 | ✅ | L38: a cadeia termina em "padrão do servidor (teto por effort só com `auto` e tools)". L48: o título fala em "KV cache ou o perfil de carga". L52: "Ver PRD-004 › Critérios de aceite" |
| **V7-16** medium → low | ✅ (e respondível) | PRD-002 L13, SPEC-001 L31 e TASK-000 item 23. O código confirma: `high` existe no caminho de request e `medium` vira `low`. O `/health` anuncia outro codec (V8-6) |
| **V7-17** fases 3/4 | ✅ | PLANO L284 (nota de rota no gate do MVP) e L289 (interface + teste com cache vazio da cabeça MTP; teste real na Fase 5). A Fase 4 testa AR determinístico + paridade, e o MTP × AR fica na Fase 5 |

### Greps
- **§3 da v7, grep 1** (`depth\` | \`3|--depth 3|passed_if_graded|N = 36 cai para ~40%|poder volta a 85%|pendente V6-1/2/3`): **vazio** (rc=1).
- **§3 da v7, grep 2** (`^9\..*append-only` na TASK-000): **vazio** (rc=1).
- **v6, resíduos** (`microbench \(firme\)|\+30-50%|…|~63 MB/seq\)`): **vazio** (rc=1).
- **v6, ADR-002** (`^(6|7)\. Testar no MTPLX`): **vazio** (rc=1).
- **Grep extra desta rodada** (`seed fixo|85 ?%|max_response_tokens|não aparece em nenhum`): acha **SPEC-001 L19 e PRD-001 L34 ("seed fixo")**, que é resíduo (V8-7), e **ASR-001 L167 ("não aparece em nenhum `.py`")**, que está errado (V8-5). ASR-001 L90 (`max_response_tokens`, "melhoria futura") e HANDOFF L93 estão corretos.

### Conferência manual dos 5 pontos da §3 da v7
1. **Bloco de lançamento = `launchctl print`, flag por flag e variável por variável, com commit e diff:** ✅ por script (os argumentos e as variáveis são iguais e os hashes conferem). Isso garante a configuração, mas **não o binário** (V8-1).
2. **Harness, effort, features, seeds e nível do IC:** ✅ no texto (ASR-001 L59, L80–84). A lista concreta de seeds ainda não existe, e o caminho de execução (`run_batch.py`) só aceita uma seed (V8-2).
3. **Regra V6-1 escolhida:** ✅ timeout escalado. O orçamento em tokens ficou explicitamente para o futuro, então não precisa de item novo agora.
4. **Critério de memória sem swap absoluto zero:** ✅ no texto. A medição de Δswap não existe no harness (V8-2).
5. **Critérios da TASK-000 para os itens 18 e 22, e o 16 depois do 22:** ✅.

### Item 23 e PRD-002
- **Item 23** (TASK-000 L30) existe e tem critério (L52). O código já responde ao que ele pergunta (V8-6): `high` existe, `medium` só chega como `low`, e o teto `auto` lê o effort **resolvido** (`request_policy.py:866` grava o retorno de `_reasoning_effort_for_state`). Para o gate (`--thinking high` + tools), o teto efetivo é **6144** com novelty-close. A premissa do item ("o `/health` anuncia xhigh/medium/low") descreve o codec errado. O `/health` não é a fonte certa. Falta só uma confirmação em tempo de execução (um request com tools e `reasoning_effort=high`, lendo `request_reasoning_effort` no trace). Os traces de `runs_high_toggles` já mostram `high`, mas de uma build anterior do MTPLX. **Não executei** esse request nesta revisão.
- **PRD-002:** a L13 está correta (low 1536 / high 6144 / xhigh 12288; `medium` → `low`; sem teto no MTPLX de fábrica). Ela não diz que o teto só vale com tools (o ASR-001 L169 e a SPEC-001 L38 dizem) nem menciona o novelty-close, que faz parte do mesmo guard (V8-5). L29 ✅ e L46–47: os pendentes ("eval de matemática não existe", "Y a definir") estão declarados. Isso é aceitável para um experimento que não bloqueia.

---

## 3. Ressalvas novas

| ID | Sev. | Arquivo | Linha | Problema | Correção |
|---|---|---|---|---|---|
| **V8-1** | **média-alta** | ASR-001 / TASK-000 | 102–110, 171 / 29 | O commit + diff não reproduzem o servidor. O processo carrega `native/build/cpython-313-darwin/_engine.cpython-313-darwin.so`, **ignorado pelo git** (sha256 `ce972b42…`, compilado em 2026-12-07 19:20:08), e o `mlx`/`mlx-metal` 0.32.2 do venv. Rebuild nativo ou `pip install -U mlx` mudam o tok/s sem mudar nenhum hash registrado, e a regra da L171 ("trocar … invalida") não detecta isso. O pack também não tem hash | Acrescentar ao bloco e ao item 22: sha256 do `_engine*.so` carregado (conferir com `lsof -p <pid>`), `module_version` do `/health › native_engine` (0.6.4), `pip freeze` do venv (sha256) ou pelo menos as versões de `mlx`/`mlx-metal`/`mlx-lm`, e sha256 de `config.json` + `mtplx_runtime.json` + índice de shards do pack. Incluir "rebuild nativo ou upgrade do venv" na L171 |
| **V8-2** | **média** | ASR-001 / TASK-000 | 21, 45, 87 / 17 (L24) | Os campos exigidos não são produzidos. O `run_one.py` não grava `context_window`, `run_one_sha256`, `plist_sha256`, `mtplx_commit`, `diff_sha256`, o timeout aplicado, o swap inicial e final nem a versão do `pi` (1.8.0). O `hw_peak_swap_mb` é um máximo, não um Δ. O `run_batch.py` não repassa `--context-window` (vai 86.016), usa uma seed só, dá 900 s ao `e1` (`TASK_TIMEOUTS`) e pula runs com cache por `{h}_{t}.json` | Novo item na TASK-000 (ou uma extensão explícita do 17): "wrapper do gate" que, para cada run, passa `--context-window 65536 --thinking high --temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.1 --presence-penalty 0 --seed <s_i> --timeout <t>`, grava os campos da L87 + `timeout_s` + `pi_version` + `swap_start_mb`/`swap_end_mb`, e usa um diretório de saída por run. Para o `e1`, `--no-task-timeouts` ou declarar 900 s como `timeout_ref` do `e1`. Critério de aceite correspondente |
| **V8-3** | **média** | ASR-001 / PLANO | 81, 97–99 / 282 | A métrica de tool-calling não é computável. A taxonomia de `failure` do `run_one.py` não tem categoria de protocolo de tool call. Erros de argumento no `pi` voltam ao modelo como resultado de tool e não viram falha da run. "As 4 tarefas do LiveBench" não são nomeadas (pelo `REPORT_BY_EFFORT.md` são `s2_kv_wal`, `egd4_webhook_api`, `c1_cli_query` e `e1_etl_pipeline`), e o PLANO L282 diz só `s2`/`e1`. Também não diz se o N é por tarefa ou agregado | Nomear as 4 tarefas (e alinhar o PLANO L282). Definir o classificador: parse da sessão do `pi` com JSON inválido, tool desconhecida e argumento fora do schema; contar runs com ≥ 1 ocorrência. Dizer se a taxa é agregada sobre as 4 tarefas, com o N total pela regra. Pôr a implementação num item da TASK-000 |
| **V8-4** | **média** | ASR-001 | 85–86 | O cache de sessão em SSD (`~/.mtplx/session-bank`, 16 GB no disco) **sobrevive ao reinício**. "Reiniciar o servidor entre braços" não zera o estado. Dentro do braço MTPLX, as runs restauram prefixos das anteriores (mesma tarefa e mesmo system prompt): elas não são independentes e ficam mais rápidas que a 1ª. Com timeout fixo, isso aumenta o p_ref. O engine do MVP não tem cache equivalente | Decidir e escrever. Opção (a): mover ou limpar `~/.mtplx/session-bank` antes de cada braço, ou antes de cada run, e gravar `ssd_session_cache.restore_hits` por run. Opção (b): declarar o cache SSD parte da referência e cruzar com a decisão do item 18. Não apagar sem backup: hoje são 16 GB de estado do serviço em uso |
| **V8-5** | **média** | ASR-001 / PRD-002 | 167, 169 / 13 | A L167 está **errada**: `MTPLX_THINKING_NOVELTY_CLOSE` é lido em `mtplx/thinking_guard.py:165` (checkout carregado). Com o guard ativo (tools + `auto`), o MTPLX fecha o raciocínio quando um 24-grama se repete 3× numa janela de 4096, depois de ≥ 1024 tokens, injetando o texto-ponte + `</think>`. Há também o `reentry_ban` de 64 tokens. A L169 diz que o engine reproduz "três escolhas" (janela, teto, profundidade) e omite esta quarta, que muda a saída e não só a velocidade | Corrigir a L167 com o efeito acima e fechar a pendência do item 22. Na L169: "quatro escolhas: … + novelty-close/ponte/reentry-ban do thinking guard", ou declarar explicitamente que o engine não as reproduz e que o gate de não inferioridade absorve a diferença. Mencionar no PRD-002 L13 que o teto vem com o novelty-close no braço de referência |
| V8-6 | baixa | TASK-000 / ASR-001 | 30 / — | O item 23 pressupõe que o `/health` reflete o codec do request, e não reflete. O caminho de request usa `QWEN4_MOE_REASONING_CODEC` (`xhigh, high, low`, padrão `low`). O `/health › model_controls` mostra `QWEN4_EXP` (`xhigh, medium, low`, padrão `xhigh`). Pelo código, `high` → teto 6144 e `medium`/`minimal` → `low` → 1536 | Registrar no ASR-001 (seção de comparabilidade): "`--thinking high` → effort `high`, teto 6144 (com tools), novelty-close ativo; o `/health` anuncia o codec do backend, não o do request". Confirmar com um request e fechar o item 23 |
| V8-7 | baixa | SPEC-001 / PRD-001 | 19 / 34 | "temp 0.3-0.5 … seed fixo" contradiz o ASR-001 L82–83 (temp 0.3; seeds distintas por run) | "Config de teste do gate: ver ASR-001 › Comparabilidade (temp 0.3, seeds distintas por run, a mesma lista nos dois braços)" |
| V8-8 | baixa | HANDOFF | 5, 54, 58, 75, 97–99 | L5 "V6 fechado" (deveria dizer v7 fechada). L54 manda copiar um plist que já foi copiado. L58 cita a v8 como já existente. L75 "~110 tok/s microbench" sem "sem protocolo" (ASR-001 L181). L97–99 descrevem V6-5/6/7 no presente, como se estivessem abertos | Atualizar o status. Item 22: "plist copiado; faltam hashes da V8-1 e o efeito do novelty (V8-5)". Marcar V6-5/6/7 como resolvidos |
| V8-9 | baixa | TASK-000 | 25 | "Piorar além de δ" aplica uma margem de taxa (20 pp) a tempos (TTFT, wall por step) | Limiar relativo explícito, por exemplo "mediana de `trace_avg_ttft_s` ou do wall por step > +20% com reuso desligado" |
| V8-10 | baixa | TASK-000 / ASR-001 | 22 / 7 | O item 15 manda registrar o ε, mas o ε só pode ser calibrado com medidas do MTPLX (item 16, como diz o ASR-001 L7) | Mover "margem ε" do item 15 para o item 16 |
| V8-11 | baixa | ASR-001 | 60, 93–94 | Não diz se a taxa do gate conta `passed` (timeout = falha) ou `graded`. O fator do timeout usa só o tok/s de decode. Num agente com prefill a cada turno e sem reuso de prefixo, isso subcompensa um engine com prefill mais lento | "Taxa do gate = `passed`; `graded` é diagnóstico". Registrar que o fator ignora o prefill e que o item 18 e o teto de 1.800 s cobrem esse risco, ou calibrar o fator pelo wall por step num piloto |
| V8-12 | baixa | ASR-001 | 110, 112–165 | O bloco não traz `WorkingDirectory` (`/Users/shibuka/Projetos/MTPLX`). O sha256 do diff não diz com que comando foi gerado | Acrescentar `WorkingDirectory` ao bloco, ou escrever "o bloco é um excerto; vale o arquivo com sha256". Registrar o comando: "`git -C /Users/shibuka/Projetos/MTPLX diff \| shasum -a 256`" |
| V8-13 | baixa | PLANO / SPEC-002 | 307, 338 / 19, 80 | "Padrão 3" da profundidade sem dizer que o serviço de referência usa 2. A "Recomendação de rota" diz "> 2×" sem o termo de comparação | "(padrão do backend 3; serviço de referência 2, ASR-001)". L338 igual à L248 |

**Sem bloqueante alto.** Os médios (V8-1 a V8-5) **não bloqueiam a Fase −1 nem os itens 1–15, 19–21, 22 e 23 da TASK-000**. Eles bloqueiam o item 17 (V8-1, V8-2 e V8-4; mais V8-3 para a parte de tool-calling) e o item 16 (só V8-1). Todos se resolvem com edição de texto mais um script pequeno (o wrapper da V8-2 e o classificador da V8-3). Não há decisão de método em aberto além da V8-4 (limpar ou manter o cache SSD).

**`grep` para a próxima conferência** (deve voltar vazio):
```
grep -rnE "seed fixo|não aparece em nenhum|três escolhas|V6 fechado|já foi respondida com a v8|piorar além de δ" docs/{PLANO_ENGINE.md,ADRs,vision,PRDs,specs/SPEC-00*,ASRs,tasks} HANDOFF.md
grep -nE "registrar o sha256 do prompt e a margem" docs/tasks/TASK-000-harness.md
```
**Conferência manual que o `grep` não pega:**
1. O ASR-001 e o item 22 registram o sha256 do `_engine*.so` carregado (conferido com `lsof`), as versões do `mlx` e o hash do pack.
2. Existe na TASK-000 um item (com critério) que grava os campos da L87 do ASR-001, o Δswap e o `timeout_s`, e passa seeds distintas e `--context-window 65536`.
3. As 4 tarefas de tool-calling estão nomeadas e o classificador de falha de protocolo está definido.
4. Há uma decisão escrita sobre o `~/.mtplx/session-bank` entre braços.

---

## 4. O que não foi verificado

- **O effort que chega ao teto em tempo de execução, com o build atual** (`3e6782b` + diff). Isso só foi verificado pelo código e pelos traces históricos de uma build anterior. Não mandei request para não alterar o estado do serviço (cache de sessão e de prefixo).
- **Se o `pi` 1.8.0 envia `reasoning_effort: "high"` com `--thinking high`** sob o `models.json` do `run_one.py` (`thinkingLevelMap` só mapeia `minimal` e `xhigh`). Os traces históricos indicam que sim.
- **Se o MTPLX honra `seed` em todas as lanes MTP com `min_p`.** Os commits de 2026-12-09 17:40–18:45 mexem exatamente nisso ("carry client sampler controls on the MTP lanes", "degrade a min_p request off the target-prefix lane"). Pode haver lane que degrada `min_p` (a confirmar no piloto do item 17, via trace).
- **O poder da tabela do ASR-001:** não recalculei nesta rodada. Os valores são idênticos aos do cálculo exato da v7 (§4.1 da v7).
- **A presença de `mlx_fast_metal_kernel` e `gather_qmm` no mlx-c:** continua sem mlx-c instalado. É o próprio passo novo da Fase −1.
- **O conteúdo do pack** (os shards de 21 GB): não calculei o hash.

---

## 5. Próximos passos (ordem)

1. **Hoje:** a Fase −1 inteira e os itens 1–15, 19–21 e 23 da TASK-000. O item 23 pode ser fechado com a evidência do §0/V8-6 mais um request de confirmação.
2. **Hoje (~30–45 min de edição):** V8-1 (hashes do binário nativo, do venv e do pack no ASR-001 e no item 22), V8-5 (corrigir a L167 e a L169) e V8-4 (decidir o cache SSD). Depois disso o item 22 pode ser marcado e o **item 16 fica liberado**.
3. **Antes do item 17:** o wrapper do gate (V8-2) e o classificador de tool-calling (V8-3), cada um como item da TASK-000 com critério de aceite. Rodar o piloto com N = 36, recalcular o N pelo p medido e só então montar a referência.
4. **Baixas (V8-6 a V8-13):** na mesma janela de edição. Nenhuma bloqueia.
5. **Liberação da Fase 0:** quando a TASK-000 passar nos critérios L34–53 e o ADR-002 tiver o resultado da Fase −1. Basta o `grep` acima vazio e a conferência manual dos 4 pontos. Não é preciso outra rodada completa de validação.
