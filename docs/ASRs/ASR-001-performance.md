---
id: ASR-001
title: "ASR-001: Performance Requirements"
type: asr
status: approved
layer: "3. Architecturally Significant Requirements (ASRs)"
updated: 2026-12-10
---

# ASR-001: Performance Requirements

## Requisitos

### Decode throughput
- MVP: ≥ 40 tok/s no decode_bench (gate do MVP)
- V1: ≥ MTPLX no mesmo decode_bench, com **ε = 5%** (`tok_s_engine ≥ 0,95 × tok_s_MTPLX`), medido frio e com o mesmo `--effort`; ver `docs/benchmarks/2026-12-10-decode-referencia.md`
- Final: ≥ 130 tok/s (stretch, não deve definir datas)

### Prefill throughput
- Medir no decode_bench com prompts de 1K, 8K e 32K tokens. Referência MTPLX (fria): TTFT 0,88/7,07/35,6 s no braço off, ~1.200/~1.150/~900 tok/s de prefill

### Latência
- TTFT (time to first token): medir no decode_bench. Referência MTPLX (fria): 1K 0,88 s (off) / 0,94 s (thinking), 8K 7,07/7,06 s, 32K 35,6/38,5 s
- Decode latency: consistente com tok/s (ex.: 40 tok/s = 25 ms/token)

### Memória
- Contexto do protocolo: a janela do **servidor** no lançamento de referência do MTPLX (65.536; ver "Comando de lançamento de referência"). O 86.016 do `run_one.py` é o `contextWindow` declarado pelo **cliente**, não a janela do servidor.
- O contexto padrão do engine é o mesmo valor (65.536), configurável na carga. 86.016 só entra se a medição do MTPLX nesse valor tiver Δswap = 0 na janela (abaixo) e `peak_phys_gb` abaixo do guard de memória.
- `contextWindow` do cliente = janela do servidor nos dois braços: `run_one.py --context-window 65536`.
- Protocolo: `peak_phys_gb` no decode_bench e no s2 com o contexto acima; Δswap = 0 na janela da medição (swap fim − swap início), com o swap inicial registrado. Não exigir swap absoluto zero: o campo `hw_peak_swap_mb` mede o swap do **sistema** e não volta a zero sem reboot; o serviço roda com `--allow-swap`.
- Se Δswap > 0 em qualquer braço, a comparação de memória é inválida e o run é repetido após reinício da máquina/serviço, com o swap inicial reportado.
- Page cache do sidecar n-gram medido à parte.
- MVP: MTPLX no mesmo protocolo
- V1: MTPLX no mesmo protocolo −2 GB
- Final: MTPLX no mesmo protocolo −4 GB

### Startup
- MVP: < 30s (cold)
- V1: < 20s
- Final: < 15s

## Como medir

### decode_bench (parâmetros fixos)
- Cliente OpenAI com SSE; tempo medido no **cliente**
- 1 descarte + 5 medidas (reportar mediana)
- Servidor recém-iniciado; na tomada; nenhum outro servidor de modelo rodando
- Prompt: arquivo versionado `bench/decode_bench/prompts/decode_1k.txt` (~1K tokens), com sha256 registrado no item 15 da TASK-000; nenhuma medição vale antes do arquivo existir. A margem ε do gate da V1 é calibrada no item 16, não no 15.
- 256 tokens gerados; `max_tokens` fixo; `temperature 0`
- Variante "thinking off": `enable_thinking=false`
- Variante "com thinking": `reasoning_effort=low`, com os 256 tokens contando o raciocínio
- Prefill/TTFT: arquivos versionados em `bench/decode_bench/prompts/` (1K/8K/32K), mesma configuração e sha256 registrado no item 15
- Registrar `thermal_pressure` e a temperatura no início de cada braço; aguardar resfriamento entre braços (o `REPORT_BY_EFFORT.md` registra `heavy`/98,8 °C em carga sustentada)
- Reportar também o contexto do servidor, o swap inicial/final e os campos de fingerprint da lista de comparabilidade (`native_engine_sha256`, `venv_freeze_sha256`, `pack_*_sha256`), não só `mtplx_commit`/`diff_sha256`

### Outras métricas
- TTFT: decode_bench (tempo até primeiro token)
- Memória: peak_phys_gb + Δswap (sidecar à parte)
- Startup: tempo até /health retornar ok

## Gate de não inferioridade (grade e tool-calling)

Vale para os gates de `s2_kv_wal` e de tool-calling end-to-end do MVP e da V1. A medição do item 17 da TASK-000 usa exatamente esta regra.

### Hipótese e estatística
- Hipótese nula do gate: `p_engine ≤ p_MTPLX − δ`, com margem `δ = 20 pp`
- Teste unilateral, `α = 0,05`
- Estatística: intervalo de **Newcombe** (hybrid score) **bilateral de 90%** para a diferença de duas proporções independentes; o limite inferior de 90% é o limite unilateral de 95% usado na decisão. Para uma proporção isolada, intervalo de **Wilson** com o mesmo nível
- Aprovação: o limite inferior do intervalo de Newcombe para `p_engine − p_MTPLX` fica acima de `−δ`
- Não comparar contagens brutas, não usar Wald e não reportar valor-p (o intervalo de Newcombe não produz um). Reportar os dois `p`, os intervalos e a decisão

### Tamanho amostral (N)
- N = menor N com poder ≥ 80% para o `p` medido no braço MTPLX, com `δ = 20 pp`, `α = 0,05` unilateral e IC de Newcombe de 90%; **mínimo 36**
- O poder é calculado sob `p_engine = p_MTPLX` (cenário de não inferioridade), não sob os dois braços diferentes
- Referência corrigida, por enumeração binomial exata:

| p (ambos os braços) | Poder com N = 36 | N mínimo |
|---|---|---|
| 0,89 | 83,4% | 36 |
| 0,81 | 69,7% | 47 |
| 0,70 | 60,8% | 63 |
| 0,50 | 54,7% | 73 |

- Com `p_MTPLX = 0,89` e `p_engine = 0,81` (braços diferentes), o poder com N = 36 é ~41%; esse não é o cenário do cálculo de N.
- O p ≈ 0,89 do `s2` histórico **não é referência**: soma 3 efforts, 12 braços de harness e ≥5 builds do hkit, com corte de 600 s e grader antigo. O p_ref do gate é o medido no item 17 sob a configuração fixada abaixo.
- Recalcular N sempre que o p_ref ou o protocolo mudar, antes de qualquer comparação. N piloto = 36; N do gate pela regra acima.

### Comparabilidade
- **Harness fixo do gate: `pi` (sem hkit), `--thinking high`.** As features do `hkit` variaram entre as runs históricas e não são reproduzíveis; não entram no braço de referência. O harness é o mesmo nos dois braços.
- Tarefas: `s2_kv_wal` (gate) e `e1_etl_pipeline` (informativo). Tool-calling end-to-end: as 4 tarefas do LiveBench.
- Sampling fixo: `temperature 0.3`, `top_k 64`, `top_p 0.95`, `min_p 0.1`, `presence_penalty 0.0`, `repetition_penalty 1.0`
- **Seeds distintas por run**, com a mesma lista de seeds nos dois braços; não usar uma seed única para todas as N runs (as runs precisam ser amostras independentes)
- Mesmo `run_one.py` (registrar sha256), mesmo N, mesmos prompts e mesmo `contextWindow` de cliente
- Mesmo comando de lançamento do MTPLX (abaixo) e mesma janela de servidor
- Não rodar os dois braços em paralelo no mesmo servidor; reiniciar o servidor entre braços
- **Cache de sessão em SSD:** o `~/.mtplx/session-bank` (16 GB) sobrevive ao reinício e casa por prefixo de tokens entre sessões, não por `session_id`. O cache é **parte da referência** e fica ligado. **Antes de cada braço de referência (piloto e gate):** `launchctl bootout gui/501/local.mtplx.qwen4` → anotar o PID antes e confirmar que `kill -0 <PID>` falha e `lsof -nP -iTCP:8010 -sTCP:LISTEN` volta vazio → `mv ~/.mtplx/session-bank <backup datado>` → `mkdir ~/.mtplx/session-bank` → `shasum -a 256` do plist ativo = `4cb1ee07…` → `launchctl bootstrap gui/501 ~/Library/LaunchAgents/local.mtplx.qwen4.plist` → esperar o `/health`; registrar a contagem inicial de entradas, que deve ser 0. O cache não é limpo entre runs do mesmo braço; isso é aceito como parte do comparador.
- **Ordem fixa das tarefas:** no gate de grade, todas as seeds de `s2_kv_wal`, depois todas as de `e1_etl_pipeline`; no tool-calling, `s2 → egd4 → c1 → e1`. Gravar o Δ de `cold_tier.restore_hits`/`restore_misses` e de `session_bank.ram_hits`/`ssd_hits` por run (contadores do processo, zerados no reinício; ler do `/health` antes e depois de cada run). O `p_ref` medido inclui o benefício do cache, e o viés é conservador contra o engine (risco de falso "não passa", não de falso "passa").
- **Comparador primário:** MTPLX **com** cache. A variante de lançamento "SSD off" (`--ssd-session-cache off`, plist próprio com sha256) é **só diagnóstico**: explica uma falha por timeout e alimenta o item 18 e a Fase 3, mas não converte falha em aprovação. O SessionBank em RAM continua ativo nessa variante, então ela não é "sem cache". Não há segundo teste.
- Registrar em cada JSON: `run_one_sha256`, lista de `seeds`, `thinking`, sampling, `context_window`, `plist_sha256`, `mtplx_commit`, `diff_sha256`, `native_engine_sha256`, `venv_freeze_sha256`, `pack_config_sha256`, `pack_runtime_sha256`, `pack_index_sha256`, `pack_source_sha256`, `tokenizer_config_sha256`, `generation_config_sha256`, `tokenizer_template_hash`, `timeout_s`, `pi_version`, `swap_start_mb`, `swap_end_mb`, `restore_hits_delta`, `restore_misses_delta`, `ram_hits_delta`, `ssd_hits_delta` e `graded`
- **Codec do effort:** `--thinking high` chega como `high` no caminho de request do `qwen4_moe` (teto 6144 com tools); `medium` vira `low` (teto 1536); `minimal`/`none`/`off` desligam o thinking. O `/health › model_controls` anuncia o codec do backend (`QWEN4_EXP`), não o do request; não usar o `/health` como fonte do effort efetivo. Confirmar em tempo de execução no item 23.

### Orçamento de tempo e tokens (V6-1)
Decisão desta revisão: usar o **timeout escalado** (executável hoje, sem mudar o harness). O orçamento em tokens fica como melhoria futura, condicionada a um item novo que implemente `max_response_tokens` acumulado por tarefa no `run_one.py`.

- Braço MTPLX: `timeout_ref = 600 s` para `s2_kv_wal` e `egd4_webhook_api`; `900 s` para `e1_etl_pipeline` e `c1_cli_query` (os dois "regularly hit 600 s mid-work" no `run_batch.py`). O mesmo valor por tarefa vale para o engine.
- Braço engine: `timeout_engine = timeout_ref × max(tok_s_ref / tok_s_engine, wall_step_engine / wall_step_ref)`, com `tok_s` medido no decode_bench e `wall_step` = mediana de `elapsed_s / steps` **por tarefa e por braço** nos JSONs do `run_one.py`; o `timeout_engine` é calculado por tarefa; piso = `timeout_ref` da tarefa e teto de 1.800 s. As duas razões são > 1 quando o engine é mais lento. Se só o decode existir, usa só a razão de decode. Excluir da mediana runs com `steps = 0` e registrar a exclusão.
- O engine roda com `--timeout 1800` (o teto) e o `timeout_engine` é aplicado **post hoc**: passa só se `passed` e `elapsed_s ≤ timeout_engine`. `wall_step_engine` é calculado nas mesmas runs; não é preciso antes de fixar o timeout.
- A **taxa do gate** conta `passed` (timeout = falha); `graded` é diagnóstico e não entra na taxa.
- Gravar `graded` (nome real do campo do `run_one.py`) ao lado de `failure: timeout`, para que um timeout não esconda um passe.
- O fator usa o maior entre a razão de decode e a de wall por step; o teto de 1.800 s limita a compensação. O item 18 cobre o risco de prefill sem reuso.
- A medição de referência do item 17 da TASK-000 (s2/e1) usa esta regra; se a regra mudar, a referência é refeita.

### Tool-calling end-to-end
- Métrica: fração de runs que terminam **sem falha de protocolo de tool call** nas 4 tarefas do LiveBench: `s2_kv_wal`, `egd4_webhook_api`, `c1_cli_query` e `e1_etl_pipeline`.
- Classificador: parse da sessão do `pi`; conta a run com pelo menos uma ocorrência de JSON inválido, tool desconhecida ou argumento fora do schema. A taxonomia `failure` do `run_one.py` não separa isso e não deve ser usada como proxy.
- Taxa **agregada** sobre as 4 tarefas, com o N total dividido igualmente entre elas (N/4 por tarefa, arredondado para cima) e a mesma lista de seeds por tarefa nos dois braços. Mesmo gate de não inferioridade.
- Se o `p_ref` medido for < 0,3, o gate não se aplica (métrica informativa): com p_ref baixo o intervalo fica largo e um engine com 0 passes poderia "passar".

### Comando de lançamento de referência (V6-2)
O braço MTPLX do gate roda exatamente o serviço `local.mtplx.qwen4`. O que vale é o **conteúdo do plist**, não o `kickstart`: o plist mudou pelo menos três vezes em cinco dias.

- Plist congelado: `bench/mtplx/local.mtplx.qwen4.plist` (cópia literal; a versão ativa está em `~/Library/LaunchAgents/local.mtplx.qwen4.plist`)
- sha256 do plist ativo nesta revisão: `4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`
- Label: `local.mtplx.qwen4`; porta `8010`; janela `65536`; `--depth 2`
- O cliente usa `--model mtplx/mtplx-qwen4-35b-a3b-bare-speed`; o servidor usa `--model <caminho do pack>` + `--model-id mtplx-qwen4-35b-a3b-bare-speed` (detalhes abaixo)
- Commit do MTPLX: `3e6782b28173969eeedf4de7210e49edbb83d4b5`
- O servidor roda com diff não commitado em `mtplx/server/openai.py` e `mtplx/server/request_policy.py`; sha256 do `git diff` nesta revisão: `9191a744f0a01bf42f8be4437bb483fb4fe2d0dc71e08ccd6f6fe6f53fcb64bf`. Registrar commit **e** hash do diff; se o diff for commitado, atualizar o hash.

```xml
<key>ProgramArguments</key>
<array>
  <string>/opt/homebrew/var/mtplx/venv-2.13.3/bin/python</string>
  <string>-m</string>
  <string>mtplx.server.openai</string>
  <string>--model</string>
  <string>/Users/shibuka/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed</string>
  <string>--backend-id</string>
  <string>qwen4_exp</string>
  <string>--model-id</string>
  <string>mtplx-qwen4-35b-a3b-bare-speed</string>
  <string>--profile</string>
  <string>turbo</string>
  <string>--context-window</string>
  <string>65536</string>
  <string>--clear-cache-every</string>
  <string>1024</string>
  <string>--allow-swap</string>
  <string>--prefill-chunk-tokens</string>
  <string>2048</string>
  <string>--ssd-session-cache</string>
  <string>on</string>
  <string>--ssd-session-cache-max-size</string>
  <string>16G</string>
  <string>--warmup-tokens</string>
  <string>16</string>
  <string>--host</string>
  <string>127.0.0.1</string>
  <string>--port</string>
  <string>8010</string>
  <string>--default-temperature</string>
  <string>1.0</string>
  <string>--default-top-p</string>
  <string>0.95</string>
  <string>--no-auth</string>
  <string>--agent-thinking-budget</string>
  <string>auto</string>
  <string>--depth</string>
  <string>2</string>
</array>
<key>EnvironmentVariables</key>
<dict>
  <key>PYTHONPATH</key><string>/Users/shibuka/Projetos/MTPLX</string>
  <key>MTPLX_SESSION_BANK_MAX_BYTES</key><string>auto</string>
  <key>MTPLX_IDLE_CLEAR_CACHE_AFTER_S</key><string>30</string>
  <key>MTPLX_PREFILL_CHUNK_SIZE_DENSE</key><string>2048</string>
  <key>MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY</key><string>1</string>
  <key>MTPLX_THINKING_NOVELTY_CLOSE</key><string>1</string>
  <key>MTPLX_QWEN4_MOE_FIXED_VERIFY</key><string>1</string>
  <key>MTPLX_QWEN4_FIXED_M_MIN_DEPTH</key><string>2</string>
  <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
</dict>
```

`WorkingDirectory` = `/Users/shibuka/Projetos/MTPLX`. O sha256 do diff foi gerado com `git -C /Users/shibuka/Projetos/MTPLX diff | shasum -a 256`.

`MTPLX_QWEN4_FIXED_M_MIN_DEPTH=2` e `MTPLX_QWEN4_MOE_FIXED_VERIFY=1` mudam o caminho de verify fixed-M. `MTPLX_THINKING_NOVELTY_CLOSE=1` é lido em `mtplx/thinking_guard.py:150,165`: com o guard ativo (tools + `auto`), o MTPLX fecha o raciocínio quando um 24-grama se repete 3× numa janela de 4096, depois de ≥ 1024 tokens, injetando o texto-ponte `I have enough analysis — deciding now and acting.` e `</think>` (com `reentry_ban` de 64 tokens). Isso muda a **saída**, não só a velocidade.

Se o braço de referência **não** usar `--agent-thinking-budget auto`, o padrão do engine é **sem teto** e o gate roda sem teto nos dois braços. O engine deve reproduzir quatro escolhas: a janela, o teto por effort (só em requests com tools), a profundidade (2) e o novelty-close/ponte/reentry-ban do thinking guard. Se o engine não reproduzir a quarta, a diferença é absorvida pelo gate de não inferioridade e isso fica registrado.

**Binário e runtime fora do commit:** o processo carrega `native/build/cpython-313-darwin/_engine.cpython-313-darwin.so` (ignorado pelo git; sha256 `ce972b42bfe17ae3dd8d2023b3daa4ea98f51f82635821f8cbfb08559b1c1635`; module version `0.6.4`), `mlx`/`mlx-metal` 0.32.2 e `mlx-lm` 0.31.3 do venv `2.13.3`. Fingerprint do venv: `/opt/homebrew/var/mtplx/venv-2.13.3/bin/pip freeze | shasum -a 256` = `bdf481cbf805b492c158491331d7089ad31932bd6bb5123367d54aa9d50c03d7` (sem `--all`; com `--all` o hash é outro).

**Pack:** sha256 de `config.json` = `6124051a78cb815804851a9fad89e08dd6e0d2a1a6252386c8909d672f96fc5b`; de `mtplx_runtime.json` = `4ca00773085a238467274660d8bb418eb1b784467f813fa435c636e7090b8b6e`; de `model.safetensors.index.json` = `d7f0c1bfe4d8b53f666fcda5924831f41c2c25dce612b69e693d4dfb9dfb0a9d`; de `.mtplx-source.json` (traz o sha256 de cada shard) = `49ebc2cf97efeef36da986cb0642df4dc71cbef09dc8aa7af6c1faefc13f8f32`; de `tokenizer_config.json` = `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`; de `generation_config.json` = `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc`; de `encoding_qwen4.py` = `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`; de `tokenization_qwen4.py` = `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18`; de `tiktoken.model` = `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`. O `/health › tokenizer_template_hash` é `fa5c7fb06ab489f8`, mas ele cobre `sha256(chat_template)[:16]`/tipo do tokenizer, não o conteúdo do encoder Python; os hashes acima é que cobrem o encoder.

Trocar qualquer flag, variável de ambiente, commit, diff, binário nativo, versão do mlx, fingerprint do venv ou hash do pack invalida a referência. Rebuild nativo, upgrade do venv ou mudança de diff também exigem esvaziar o `~/.mtplx/session-bank` antes do braço: o `policy_fingerprint` do cache não inclui commit, diff nem binário.

## Baseline (referência — a medir)

| Engine | tok/s (decode_bench) | Memória (protocolo) | Startup |
|---|---|---|---|
| MTPLX | 101,1 (off) / 88,9 (thinking low) / 84,9 (thinking high) | peak_phys ~10,4 GB; Δswap 0 | ~30s |
| oMLX oQ3e | a medir | a medir | ~20s |
| Target (Final) | 130 (stretch) | MTPLX −4 GB | 15s |

Nota: os 110 tok/s do MTPLX eram de origem sem protocolo; substituídos pela medição do item 16 (`docs/benchmarks/2026-12-10-decode-referencia.md`). O braço de decode do MTPLX varia até −20% quando medido emendado a uma bateria anterior, por isso a referência é sempre medida fria.
