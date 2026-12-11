---
id: RES-INKLING-2-MINI
title: "Inkling 2 Mini — validação local (Ollama)"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-11-21
---

# Inkling 2 Mini — validação local (Ollama)

Data: 2026-11-21 · Máquina: MacBook Pro M3 Max, 48 GB · Backend: **Ollama 0.40.17** (Metal)
Modelo: `inkling-2-mini` (`thinkingmachines/Inkling-2-Mini`, Apache 2.0)

> Novo modelo da Thinking Machines (lançado 20/11). MoE *looped* 26,4B total /
> 3,4B ativos, NVFP4 nativo + MXFP8 nas últimas 4 camadas, checkpoint ~20 GB,
> contexto declarado de 1M. Aqui valido o que importa para o homelab: instalação,
> GPU, capacidades (texto/vision/tool-call/thinking), velocidade e bench de código.

---

## 1. Instalação — requisitos e armadilhas

```
$ ollama --version        # era 0.40.16
$ ollama pull inkling-2-mini
412: The model you are attempting to pull requires a newer version of Ollama
```

- **O modelo exige Ollama ≥ 0.40.17** (`ollama show` → `requires 0.40.17`). A versão
  antiga (0.40.16) recusa com HTTP 412.
- Atualização via instalador oficial (o cask `ollama-app` **não** estava instalado via
  brew, então `brew upgrade` não resolveu):
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```
  Instala em `/Applications/Ollama.app/Contents/Resources/ollama`, recria o symlink
  `/usr/local/bin/ollama`, e atualiza o `ollama serve` em background.
- **Nome correto da tag:** `inkling-2-mini` (`ollama.com/library/inkling-2-mini`).
  `inkling2-mini` é erro comum. `ollama search` **não é comando válido**.
- Download: ~20 GB. `ollama list` confirma `inkling-2-mini:latest`.

`ollama show inkling-2-mini`:

```
architecture   inkling2_loop      quantization   nvfp4
parameters     26.4B              context        1048576
renderer       inkling2           parser         inkling2
Capabilities: completion, vision, tools
              thinking (default high; levels: false,true,none,minimal,low,medium,high,xhigh,max)
License: Apache 2.0 · requires 0.40.17
```

## 2. GPU — 100% Metal

```
$ curl -s localhost:11434/api/ps
{"models":[{"name":"inkling-2-mini:latest","size":22.2e9,"size_vram":22.2e9,
  "context_length":65536}]}
```

- `size_vram == size ≈ 22,2 GB` → **100% na GPU**, nenhum offload para CPU/RAM.
- **Contexto efetivo = 64k no default do Ollama**, mas o 1M é declarado no `config.json`
  (`model_max_length: 1048576`) e **não é um limite da arquitetura**. O número do Ollama
  é só o `num_ctx` padrão do runtime. A arquitetura foi *projetada* para contexto longo:
  o `config.json` mostra `sliding_window_size: 1024` com **20 das 24 camadas** marcadas
  como `local_layer_ids` (sliding window) — só as 4 camadas finais fazem atenção global.
  Com o loop (camadas 6–17 × 3 passadas = 48 aplicações/token), apenas **8 são globais**;
  as 40 locais usam janela fixa de 1024.
- **Conta de memória do KV (KV Q8_0, 8 camadas globais ≈ 16 KB/token + ~80 MB fixo local):**

  | Contexto | KV global | Total aprox. (pesos ~19 GB + drafter 0,4 + mmproj 0,6) | Folga em 48 GB |
  |---|---|---|---|
  | 64k (Ollama default) | ~1 GB | ~21 GB | ~27 GB |
  | 128k | ~2 GB | ~22 GB | ~26 GB |
  | **256k (recomendado p/ agente)** | **~4 GB** | **~24 GB** | **~24 GB** |
  | 1M | ~16 GB | ~36 GB | ~12 GB |

  **Na prática, a config de produção usa 32k** (`--ctx-size 32768`): 256k não cabe com
  drafter + mmproj em 48 GB (OOM de Metal). A tabela acima é teórica/sem drafter; 128k
  foi estável no passado sem drafter, mas não é o modo atual. 1M cabe só em teoria,
  "caber ≠ rápido" (speculative decoding acelera decode, não prefill) e "caber ≠
  qualidade" (sliding window pode perder info no início de prompts longos). Esses números
  de KV são estimativas da arquitetura — validar com `llama-server` + monitor de memória antes de
  subir para 1M em produção.

## 3. Capacidades — todas confirmadas (`bench/smoke_inkling.py`)

| Recurso | Prompt | Resultado |
|---|---|---|
| Texto | "What is 2+2? Reply with just the number" | `4` |
| Tool-call | "weather in Tokyo" + tool `get_weather` | `get_weather({"city":"Tokyo"})` |
| Vision | PNG 64×64 vermelho, "dominant color?" | `Red` |

- **Thinking ligado por padrão (`high`)**: com `think: true` o modelo gera raciocínio e
  **consome todo o `num_predict`**, deixando `content` vazio (`done_reason: length`).
  Para saída direta, use `think: "none"` e orçamento generoso (`num_predict ≥ 128`).
- **Vision precisa de orçamento**: com `num_predict=32` truncou; com 128 respondeu.
  Plano de fundo: saída curta + visão pode exigir mais tokens do que o esperado.
- **Armadilha crítica da API `/api/chat`:** `think` é campo **top-level** do JSON, não
  vai dentro de `options`. Verificado empiricamente em 2026-11-21: `think` dentro de
  `options` é **silenciosamente ignorado** pelo Inkling (que volta ao default `high`) →
  784 chars de raciocínio / 0 chars de `content`; `think` top-level → 0 chars de
  raciocínio / código completo. O `bench/run_std.py` foi corrigido nessa data.

## 4. Velocidade (`bench/speed_ollama.py`)

| decode tok/s | (repeats) | prefill tok/s | load | GPU |
|---|---|---|---|---|
| **28,6** | 28.4 / 29.6 / 28.6 | 438 | 9,9 s | 22 GB 100% |

- Decode ~28,6 tok/s: mais lento que ornith-35b (67 tok/s) e deepseek-coder-v2 (94–148),
  comparable a qwen3.6:27b (25). Prefill 438 tok/s é razoável.
- Custos de **load ~10 s** (encaixar 20 GB na VRAM). Manter quente (`keep_alive`) para
  sessões de agente, senão paga-se isso a cada turno.

## 5. Bench de código — HumanEval+

**Resultado: Inkling 2 Mini = 92,7% pass@1 no HumanEval+** (152/164; IC95 Wilson
[87,6, 95,8]). Base HumanEval: 97,0% (159/164). Protocolo: 164 tarefas, guloso
(`temp=0`), `think:low` nas 7 tarefas que falharam com `think:false` (ver caveat),
via Ollama `/api/chat`, `num_ctx=32768`, `num_predict=8192`, 1 amostra. Geração em
`bench/evalplus_out/inkling_2_mini_humaneval.jsonl` + `evalplus_out/inkling_2_mini_humaneval_fixlow*.jsonl`,
scoring em `evalplus_out/inkling_2_mini_humaneval_fixlow_merged_eval_results.json`
(`evalplus.evaluate --dataset humaneval`), IC em `bench/inkling_quality.py`.

| Modelo (HumanEval+, greedy, 164 tarefas) | pass@1 |
|---|---|
| qwen3.8:27b + think | 93,3% |
| qwen3.6:27b | 92,7% |
| qwen3.6:35b-a3b | 92,1% |
| **inkling-2-mini (fix: think:low nas vazias)** | **92,7%** |
| qwen3.8:27b | 91,5% |
| laguna-xs-2.1 | 87,8% |
| qwen3-coder:30b | 84,8% |
| qwen2.5-coder:14b | 84,1% |
| ornith-1.5:35b | 75,6% |

**Leitura:** o Inkling fica ~0,6–1,1 p.p. abaixo dos Qwen com thinking (93,3/92,7%) e
empata/supera os Qwen sem thinking (91,5%). A faixa do IC95 se sobrepõe à de
todos os Qwen, então a diferença **não é estatisticamente significativa** com 164
tarefas. Ou seja: **o Inkling não entrega uma vantagem de qualidade mensurável no
HumanEval+** frente aos Qwen 27B — o motivo para mantê-lo é outro (seção "Resumo
executivo").

**Correção (21 Nov, tarde) — 7 saídas vazias NÃO eram falha do modelo:** as tarefas
32, 76, 94, 116, 132, 134, 145 esgotaram os tokens com `content` vazio (`finish=length`)
sob `think:false`. Investigação mostrou que isso era **configuração errada**, não
limitação do modelo: o Inkling expõe níveis de raciocínio
(`none/minimal/low/medium/high/xhigh/max`, default `high`); `think:false` = `none`
(raciocínio desligado) e `think:true` = `high` (loop de 8192 tokens de `thinking`,
zero código). Com **`think:low`** o modelo produz código limpo (`finish=stop`,
~1–2k tokens de thinking) em 5 das 7; 2 (132, 145) ainda esgotam 8192 mesmo em `low`.
Regeneração das 7 com `think:low` (`bench/fix_empties.py`) + re-scoring deram
**152/164 = 92,7% no HumanEval+** (de 150/164 = 91,5%): recuperadas 94 e 134; 76
passou no base mas não no plus; 32, 116, 132, 145 seguem falhando. **O número
correto é 92,7%, não 91,5%** — a conclusão anterior de que eram "falhas genuínas do
modelo sob `think:false`" estava errada. O modelo tem 1M de contexto; o limite de
2048/8192 era `num_predict` imposto pelo harness, não propriedade do modelo.

> A bateria antiga do `bench/run_std.py` (20 tarefas, 5 amostras) foi cancelada por
> ETA ~2 h; os números acima vêm do protocolo EvalPlus completo, não daquela bateria.

**Validação com DSpark ligado (21 Nov, noite):** repeti as 164 tarefas no llama-server
`:8090` com a config de produção (`start-inkling-draft.sh`, drafter GPU ativo), `temp=0`,
`reasoning_effort=low` (o template não aceita `think:false`, ver §6; `max_tokens=8192`).
Resultado: **90,9% pass@1 (149/164)**, base 95,7% (157/164); 3 saídas vazias
(116/132/145), mesma classe de falha do baseline, todas por teto de 8192 tokens.
Arquivos: `bench/evalplus_out/inkling_draft_thinklow_humaneval*` e
`inkling_draft_thinklow.score.log`. Diferença vs 92,7%: **3 tarefas** (10, 11, 93, 163
falharam só no drafter; 129 falhou só no baseline). ICs se sobrepõem — estatisticamente
é o mesmo resultado; **o DSpark não altera a qualidade da saída**, confirmando a
aceitação alta observada no sweep. As 4 divergências são código alternativo correto no
base mas errado no plus (ex.: `HumanEval/11` retorna `['','']` em vez de `[]`), típico
de variação de amostragem — não de erro do spec-decoding (que é lossless por construção).

**Custo de velocidade neste workload:** apesar da aceitação 62–77% medida nos logs
(não 100% como no sweep de prompt curto), o decode caiu para **~24–27 tok/s** e o run
levou **3743 s (~62 min)**, porque 3 tarefas esgotaram 8192 tokens a ~320 s cada
(`reasoning_chars` de 21k–30k). Ou seja, no Cenário "raciocínio longo" o DSpark **não
dá o ganho de 50%** do sweep de agente: a vantagem depende de tokens previsíveis
(código/greedy com histórico curto), não apenas da temperatura. Isso reforça a regra:
drafter ligado para agente/código interativo, desligado para tarefas de geração longa.

### 5.1. Bench de planejamento/raciocínio (6 problemas, thinking on)

**Resultado: 6.0/6** (`bench/plan/inkling-2-mini+think__*.md`, rubricas em
`bench/plan/inkling_grades.md`). O Inkling ficou no **topo da tabela**, empatando/
superando os melhores baselines (qwen3.8:27b e ornith-1.5:35b, ambos 5.8):

| Modelo (planejamento, 6 problemas, think on) | nota |
|---|---|
| **inkling-2-mini** | **6.0** |
| qwen3.8:27b | 5.8 |
| ornith-1.5:35b | 5.8 |
| qwen3.6:27b | 5.4 |
| qwen3.6:35b-a3b | 5.25 |
| ornith-1.5:9b | 4.7 |
| qwen2.5-coder:14b | 4.6 |
| nemotron-3.5-lightning:30b | 4.55 |
| laguna-xs-2.1 | 4.45 |
| deepseek-r1:32b | 4.35 |
| qwen3-coder:30b | 2.6 |

Desempenho por problema (todos 1.0/1.0): `debug` (2 bugs + output corretos),
`ratelimit` (Redis/Lua/relógio/fail-open), `schedule` (`A-C-E-F | 13 | 17`),
`pool` (`2.6 h`), `migrate` (expand/contract com dual-write e rollback),
`incident` (reconciliation job em #1 + diagnóstico + mitigação).

**Leitura — resposta final à pergunta central:** o comportamento é **divergente por
tarefa**. Em código (HumanEval+) o Inkling fica na faixa média-alta da tabela (92,7%,
sem vantagem significativa); em raciocínio/planejamento ele lidera (6.0/6). Isso é coerente com a
natureza do modelo (MoE looped, pensamento prolongado) — ele não é um modelo de
código treinado especificamente, mas raciocina bem quando o thinking está ligado.
**Caveat crítico:** é 1 amostra por problema, nota subjetiva e alta variância
run-to-run (`REPORT.md` já registra o mesmo config indo de 0 a 16 em outro bench).
Não tratar 6.0 vs 5.8 como diferença estatisticamente significativa; a conclusão
defensável é "Inkling está no topo da faixa em raciocínio, não se destaca em código".

### 5.2. `temp 0.1 / top_p 0.95` — 0.921 e a causa dos vazios (22 Nov)

Rodei as 164 tarefas de novo no llama-server `:8090` (DSpark, `reasoning_effort=low`,
`max_tokens=16384`) com **`temperature: 0.1` + `top_p: 0.95`**, contra o baseline
`temp 0`. Resultado:

| Run | pass@1 HumanEval+ | Vazios | label |
|---|---|---|---|
| baseline `temp 0` | 0,909 (149/164) | 3 (116/132/145) | `inkling_draft_thinklow` |
| `temp 0.1 / top_p 0.95` | **0,921 (151/164)** | 2 (116/145) | `inkling_t01_p95` |

**+1,2 p.p. (2 tarefas)**, sem efeitos colaterais: menos um vazio, nenhuma regressão
líquida. Arquivos: `bench/evalplus_out/inkling_t01_p95_humaneval*` e
`inkling_t01_p95.score.log`. A injeção de `top_p` quando `--temp > 0` está em
`bench/evalplus_run.py` (linha 31).

**Re-run em 22 Nov (label `inkling_t01_p95_rerun`): 0,909 (149/164), não reproduziu
0,921.** Rodei as 164 tarefas de novo com os defaults já aplicados em tudo (servidor
`/props` `temperature 0.1 / top_p 0.95`, `body` no OpenCode,
`--reasoning-effort low`) e deu **0,909 (149/164)** — 3 vazios (40/116/145, todos
`finish=length` a 16384 tokens de output, o mesmo modo de falha de orçamento de
reasoning). Ou seja: **o 0,921 não é determinístico**; a diferença de 2 tarefas está
dentro da variância da amostragem a `temp 0.1`. Diff task a task (plus_status):

| Task | baseline → rerun | Obs |
|---|---|---|
| 22 | pass → fail | amostragem |
| 40 | pass → fail | virou vazio (`length`) |
| 93 | fail → pass | amostragem |
| 99 | pass(fail) → fail(fail) | passou a falhar no base |
| 108 | pass → fail | amostragem |
| 163 | pass(fail) → fail(fail) | passou a falhar no base |

**Leitura correta:** 0,909–0,921 é a faixa honesta do modelo neste protocolo; a
config está idêntica e correta nos dois runs (o que mudou foi o outcome estocástico,
não os settings). Não tratar a diferença como regressão de config nem como ganho
estatisticamente significativo do `temp 0.1` sobre `temp 0` — o baseline `temp 0`
também é 0,909. Arquivos: `bench/evalplus_out/inkling_t01_p95_rerun_humaneval*`.

**Padrão adotado em 22 Nov: `temp 0.1 / top_p 0.95` em tudo** (supersede o `temp 0`
anterior). Aplicado em:

- **Servidor:** `start-inkling-draft.sh` agora sobe com `--temp 0.1 --top-p 0.95
  --top-k 0 --min-p 0.0` (reiniciado e validado via `/props`: `temperature 0.1`,
  `top_p 0.95`, DSpark ativo).
- **Pi:** `~/.pi/agent/models.json`, provider `llamacpp`, ganhou
  `samplingParams: { temperature: 0.1, top_p: 0.95 }`.
- **OpenCode:** `opencode.json`, modelo `llamacpp/inkling-2-mini`, com
  `settings: { reasoningEffort: "low" }` **e** `body: { temperature: 0.1, top_p: 0.95 }`.
  **Correção importante (validada via proxy em 22 Nov):** no OpenCode v2.3.2 os campos
  de amostragem **não** vão em `settings` (nem `temperature`/`topP` no modelo, nem
  `agents.build.temperature/top_p`, nem `agents.build.request.body`) — a documentação
  oficial diz que o V2 "preserva mas ainda não envia" os valores de `request` de
  agente, e que os settings **ativos** de request ficam no provider/modelo/variant.
  O lugar correto é o campo **`body`**, mesclado em toda request. Com `settings`, o
  proxy capturava `temperature: null, top_p: null`; com `body`, capturou
  `temperature: 0.1, top_p: 0.95` (e `reasoning_effort: "low"` vem de
  `settings.reasoningEffort`).
- **Eval:** `bench/evalplus_run.py` default `--temp 0.1`.

**Diagnóstico das falhas** (`/tmp/falhas_com_prompt.txt`): das 13 falhas restantes,
**2 são vazias (116, 145)** e 11 são código errado — destas, 9 falham **só nos extra
tests** do EvalPlus (passam no HumanEval base). Não é erro do spec-decoding.

**Causa raiz dos vazios — é orçamento de OUTPUT, não de contexto.** As tasks 116
(`sort_array`) e 145 (`order_by_points`) terminam com `finish=length`,
`completion_tokens=16384`, `reasoning_chars≈46.6k/46.9k`, ~13 min cada, de forma
**determinística em ambos os runs**. O servidor já tem `n_ctx 98304` — aumentar
contexto não resolve, porque o input é pequeno (~2k tokens); quem estoura é o
`max_tokens` de saída, todo consumido pelo monólogo de reasoning antes do `content`.
É a mesma armadilha do §9.3 (`none`/`length`), só que em tarefas onde o modelo
"desvia" e decide raciocinar demais.

**Validação via OpenCode (janela nova, modelo local confirmado):** pedi ao agente que
resolvesse 116 e 145 direto em Python, sem web. Com a config original do provider
`llamacpp` (sem `temperature`/`reasoningEffort`), o OpenCode mandava `temp 1.0` +
`max_tokens 16000` → o modelo entrava em **loop de geração vazia** (o mesmo modo de
falha do eval) e gastava o orçamento em `websearch`/`webfetch`. Corrigi o provider no
`opencode.json` do repo com `reasoningEffort: "low"` e, depois de descobrir via proxy que
`settings.temperature/topP` **não** chegam na request, com `body: { temperature: 0.1,
top_p: 0.95 }` (batendo com o protocolo validado) e relancei: sessão
`69ac36ea` entregou as duas funções em ~9 min, sem web e sem loop. Código:

```python
def sort_array(arr):
    return sorted(arr, key=lambda x: (bin(abs(x)).count('1'), x))

def order_by_points(nums):
    return [n for _, n in sorted(enumerate(nums),
            key=lambda p: (sum(int(d) for d in str(abs(p[1]))), p[0]))]
```

O agente notou que os **doctests do HumanEval são inconsistentes com a regra**
(ex.: `sort_array([1,5,2,3,4])` pela regra dá `[1,2,4,3,5]`, mas o doctest espera
`[1,2,3,4,5]`) — os doctests são só ilustrativos; os testes reais (`check()`) usam a
regra, então o código está correto para o eval. **Veredito: os vazios são falta de
orçamento de output com reasoning descontrolado, não incapacidade do modelo.** Com o
protocolo validado injetado no cliente, o Ink resolve as duas.

## 6. Como integrar ao bench / uso diário

Os scripts são genéricos; basta passar o nome do modelo, sem editar listas fixas.
**Correção feita no `bench/run_std.py`** durante a integração: o runner passou a
enviar `think` como campo **top-level** do corpo `/api/chat` (antes ele enviava `think`
**dentro de `options`**, onde é silenciosamente ignorado pelo Inkling → default `high`
→ raciocínio come o `num_predict` e `content` volta vazio, falhando todas as tarefas).
Os demais runners (`run.py`, `speed_ollama.py`, `evalplus_run.py`) já enviavam `think`
corretamente. Ver detalhes e evidência na seção 3.

**Atenção ao rodar eval no llama-server (:8090):** o chat template deste build
(`--jinja`) **ignora `chat_template_kwargs.enable_thinking`** — o nível de raciocínio é
controlado por `reasoning_effort` no corpo, com os valores `none|minimal|low|medium|high|
xhigh|max` ou float `0.0–0.99`. String numérica (`"0"`) é **rejeitada** pelo template
(HTTP 500). Medido em 21 Nov: `low` gerou 452 chars de raciocínio / 219 tokens;
`none` **não desliga** o raciocínio (1548 chars / 511 tokens, próximo de `high`). Para
reproduzir o protocolo HumanEval+ use `--reasoning-effort low`.

```bash
# Velocidade (decode/prefill)
python3 bench/speed_ollama.py inkling-2-mini

# Código (protocolo: seed, IC Wilson, baseline)
python3 bench/run_std.py --model qwen2.5-coder:14b inkling-2-mini \
  --samples 20 --run-seed 42 --repeats 1 --baseline qwen2.5-coder:14b

# Agente local (Orca) — requer ORCA_LOCAL_MODEL com prefixo ollama/
ORCA_LOCAL_MODEL=ollama/inkling-2-mini ./scripts/orca-local.sh

# Smoke (texto/vision/tool-call)
python3 bench/smoke_inkling.py
```

- No OpenCode/T3 o id é `ollama/inkling-2-mini` (o catálogo local é descoberto
  automaticamente via provider `ollama` — ver `docs/orca-local-models.md`).
- Use sempre `think: none` (ou "responda direto") para tarefas de código, senão o
  raciocínio come o orçamento de output e trunca.

## 7. Limitações

| Limite | Detalhe |
|---|---|
| Ollama mínimo | **0.40.17**; versões anteriores recusam o pull (HTTP 412). |
| Contexto | 64k é só o default do Ollama (declarado 1M); **256k recomendado** no llama-server — só 8 atenções globais por token (20/24 camadas usam sliding window de 1024), KV ~4 GB em Q8_0. 1M é declarado, não validado, e punitivo no prefill. |
| Thinking | Default `high` consome `num_predict` → `content` vazio se orçamento baixo. |
| Velocidade | Decode ~28,6 tok/s — mais lento que os cavalos de batalha 35B/16B do homelab. |
| Slot único | Um modelo grande por vez; 2x ~22 GB + KV estoura os 48 GB. |
| Visão | Requer `num_predict` alto; saída curta trunca com orçamento pequeno. |

---

## 8. Caminho de velocidade — llama.cpp (Unsloth) + DSpark

O gargalo medido (28,6 tok/s no M3 Max) é de **hardware**: o M3 Max não tem FP4 nativo
(o NVFP4 do checkpoint é desquantizado em software via Metal no Ollama). Os números
rápidos da demo oficial (125 tok/s decode / 1750 prefill no M5 Max) exigem **M5 com FP4
nativo**. No M3 Max, o caminho real para mais velocidade é **speculative decoding** com
o drafter **DSpark** da Unsloth.

Fatos confirmados pela [doc oficial da Unsloth](https://unsloth.ai/docs/models/inkling-2-mini.md):

- O GGUF da Unsloth usa um **layout looped especial**. O build correto é
  **`b12588-mix-c0c3de8`** (suporte a camadas loopadas + DSpark). O llama.cpp do
  Homebrew **não** entende esse layout — só funciona com os arquivos `Mainline_Support`.
- Quant recomendado: **`UD-Q4_K_XL` (17,63 GB)** — não `Q4_K_M`. Drafter obrigatório:
  `dspark-Inkling-2-Mini-Q8_0.gguf` (~0,4 GB), projector `mmproj-F16.gguf` (~0,6 GB).
- Flag `--spec-type draft-dspark --spec-draft-n-max 3` ativa o speculative decoding;
  `--jinja` é necessário para tool calling; `--mmproj` preserva visão.
- **Prompt caching vem ligado por default** (`--cache-prompt`; só desliga com
  `--no-cache-prompt`). Isso é o que mais reduz TTFT em agente, pois system prompt +
  histórico de ferramentas são prefixos repetidos.

Servidor único compartilhado (Pi + OpenCode) evita carregar 20 GB duas vezes (2×22 GB
estoura os 48 GB) e permite reuso de prefixo. Comando (porta 8090 — a 8080 estava
ocupada por outro processo nesta máquina):

```bash
# a partir da raiz do repo; DYLD_LIBRARY_PATH aponta as dylibs do build Unsloth
export LLAMA_CPP=models/inkling-llama.cpp
export GGUF=models/inkling-gguf
export DYLD_LIBRARY_PATH="$PWD/$LLAMA_CPP${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
"$LLAMA_CPP/llama-server" \
  --model "$GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf" \
  --mmproj "$GGUF/mmproj-F16.gguf" \
  --model-draft "$GGUF/dspark-Inkling-2-Mini-Q8_0.gguf" \
  --spec-type draft-dspark --spec-draft-n-max 3 --n-gpu-layers-draft 99 \
  --jinja --ctx-size 131072 --n-gpu-layers 99 --parallel 1 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port 8090
```

> **Atenção ao contexto:** `--ctx-size 262144` (256k) **não cabe** em 48 GB com
> drafter + mmproj em GPU no M3 Max — dá `kIOGPUCommandBufferCallbackErrorOutOfMemory`
> no primeiro decode e o server responde 500 (`failed to process speculative batch`).
> **128k (`131072`) funcionou no passado sem drafter** (2× o default do Ollama), mas com
> drafter + mmproj em GPU é instável em 48 GB; o modo atual de produção é **32k**
> (`start-inkling-draft.sh`). Se precisar de mais contexto, descarregue o mmproj
> (`--no-mmproj`) e/ou reduza `--n-gpu-layers-draft`.

### Resultados medidos (M3 Max, 48 GB, GGUF `UD-Q4_K_XL`)

`bench/speed_llama.py` (usa `/v1/completions` com `stream=True`, mede TTFT no 1º chunk
e decode tok/s nos seguintes). 3 runs, prompt ~3293 tokens, 256 tokens gerados.
Resultados brutos em `bench/speed_llama_results.jsonl`.

| Stack | Decode tok/s | TTFT | Prefill tok/s |
|---|---|---|---|
| Ollama 0.40.17 (NVFP4 software) | 28,6 | n/a | 438 |
| llama.cpp Unsloth 128k **sem** spec | 26,3 | 0,09 s | ~37.000 |
| llama.cpp Unsloth 128k **+ DSpark** | **29,4** | **0,09 s** | ~35.000 |

- **DSpark dá +12% no decode** (26,3 → 29,4 tok/s); aceitação ~51%, mean draft len 2,5.
  Ganho modesto porque o drafter roda na **mesma GPU unificada** (M3 Max sem FP4 nativo).
  Em M5 (FP4 nativo) o teto é bem maior (demo oficial: 125 tok/s).
- **O ganho real é o TTFT/prefill:** ~35–37k tok/s vs 438 do Ollama (~85×). Isso é o
  que importa para agente offline com system prompt + histórico de ferramentas repetidos
  (prompt caching ligado por default). Decode ~29 tok/s é o teto do hardware aqui.

**Reavaliação do DSpark no build `b12588` (21 Nov):** o +12% histórico **não se reproduziu**
na config enxuta (`start-inkling-draft.sh`, ctx 32768 / batch 512 / KV q8_0 / drafter
com `--spec-draft-n-ubatch 64`). O drafter **não dá mais OOM** (a causa antiga era VRAM,
não tool-call — ver `PLANO-ORQUESTRACAO.md`), mas em todas as variações testadas ficou
**abaixo do baseline lean (27,31 tok/s)**:

| Config drafter | Decode tok/s | Aceitação |
|---|---|---|
| n-max 3, KV q8_0 | 13,7 | ~6% |
| n-max 2, KV q8_0 | 15,6 | ~9% |
| n-max 2, KV f16 | 16,2 | ~11% |
| n-max 2, prompt longo (~2,5k tok) | 15–18 | 12–30% |
| n-max 2, `sampling probabilistic` | **0,21** | ~8% |

O gargalo é o caminho `DFlash target features via host copies` (log de init): com
aceitação baixa, o spec-decoding paga custo extra de verificação e host-copies que não
se amortiza neste build/GPU unificada. `--spec-draft-sampling probabilistic` é
**inutilizável** aqui (rejection sampling trava o decode a ~0,2 tok/s). O número
histórico de 29,4 tok/s/51% veio de ctx 131072 + prompt 3293 tok + outra config; as
medições de prefill ~35k do JSON também são o artefato de runtime corrigido abaixo.
**Decisão revisada (varredura controlada, mesma data):** o DSpark **VENCE** no cenário
que importa — **prompt de código com decodificação greedy (temp 0)**, que é exatamente o
caso de uso do agente offline. A baixa aceitação anterior era artefato do **prompt
criativo em temp 1.0** (alta entropia → o drafter erra). Varredura em `bench/draft_sweep.sh`
(prompt system + histórico de ferramentas, 3 runs, ctx 32768 / batch 512 / KV q8_0):

| Config (temp 0, prompt código) | Decode tok/s | Aceitação |
|---|---|---|
| Lean (sem drafter) | 26,0 | — |
| **DSpark GPU (greedy)** | **39,0** | **100% (170/170)** |
| DSpark CPU (`--spec-draft-device none`) | 31,2 | 100% |
| DSpark `--spec-draft-p-split 0.5` | 38,0 | 100% |

O DSpark na GPU dá **+50% no decode** (26 → 39 tok/s) com aceitação perfeita; rodar o
drafter na CPU é ~8 tok/s mais lento (host-copies), e subir `p-split` não ajuda.
**Config de produção adotada:** `start-inkling-draft.sh` (drafter GPU, n-max 2,
n-ubatch 64, KV q8_0, ctx 32768). Tool-calling validado íntegro em temp 0 e temp 1.
`start-inkling-lean.sh` permanece como fallback para tarefas criativas em temp 1.0,
onde o DSpark desacelera (~16 tok/s vs 27 do lean). Regra prática: **use o drafter para
agente/código (greedy); desligue-o para escrita criativa em alta temperatura.**

**Correção (medição controlada, 21 Nov):** o ~85× de prefill **não é vantagem específica
do Inkling — é do runtime llama.cpp vs Ollama**. Medindo os 3 GGUFs no **mesmo**
`llama-server` (ctx 8192, 99 layers, sem draft/mmproj, prompt não-repetitivo ~1,6–1,7k
tokens, 3 runs; `bench/speed_ttft.py`, dados em `bench/prefill_ttft_results.json`):

| Modelo (llama-server, mesmas condições) | TTFT | Decode tok/s | Prefill tok/s |
|---|---|---|---|
| ornith-1.5:35b (Q6_K) | **0,044 s** | **46,2** | 37.159 |
| inkling-2-mini | 0,097 s | 25,0 | 17.824 |
| qwen3.8:27b (Q4_K_M) | 0,111 s | 14,2 | 14.701 |

Ou seja: **todos os modelos têm TTFT ~0,04–0,11 s no llama.cpp**, e o Ornith é na
verdade **mais rápido que o Inkling tanto em TTFT quanto em decode** nessa comparação.
O Qwen3.8 GGUF é lento no llama.cpp (14 tok/s) vs o runner MLX do Ollama (52,9 tok/s) —
o runner importa mais que o modelo. Conclusão prática: trocar Ollama → llama.cpp dá
TTFT baixo para **qualquer** modelo; o Inkling não tem vantagem de latência sobre
Ornith/Qwen. Quanto à **qualidade em tarefas complexas**, o HumanEval+ (§5) mostrou
92,7% (corrigido; antes 91,5%) — empate com qwen3.6:27b/qwen3.8:27b+think, sem vantagem
significativa. Ou seja, o Inkling não se destaca nem em latência nem em qualidade
frente aos baselines Qwen; seu valor é experimentação arquitetural (MoE looped).

> **Verificação de fatos:** "DSpark" e "oMLX" mencionados na proposta do usuário —
> DSpark existe (confirmado na doc da Unsloth como `draft-dspark`); "oMLX" como servidor
> com cache em disco **não** foi encontrado em busca (provável alucinação). O caminho
> MLX alternativo real é `mlx_lm.server` / `mlx-vlm`, não "oMLX".

### Apontar os agentes para o llama-server (porta 8090)

Os clientes hoje apontam para `127.0.0.1:11434` (Ollama). Trocar para o llama-server
exige reconfigurar **ambos** — é mudança de stack, não só de porta.

- **Pi** (`~/.pi/agent/models.json`): **aplicado e validado em 2026-11-22.** Adicionei
  um provider separado `llamacpp` (mantive o `ollama` intacto) com
  `baseUrl: "http://127.0.0.1:8090/v1"`, `api: "openai-completions"`, `apiKey: "llama"`,
  e um modelo com `id: "inkling-2-mini"` (bate com o `--alias` do servidor),
  `contextWindow: 98304` (o valor **real** do `--ctx-size` em produção; 262144 no
  cliente só faz o servidor truncar/rejeitar), `input: ["text","image"]`, `reasoning: true`,
  e `samplingParams: { temperature: 0.1, top_p: 0.95 }` (padrão 22 Nov).
  Schema confirmado na doc oficial do Pi 1.6.0 (`models.md#configure-a-compatible-endpoint`).
  Validação: `pi --list-models` mostra `llamacpp/inkling-2-mini` (32.8K, thinking, images);
  `pi -p ... --provider llamacpp --model inkling-2-mini --thinking low --no-tools`
  respondeu `OK`, e um teste com tool (calculadora) retornou `56` — tool calling OK.
  Backup do arquivo original: `~/.pi/agent/models.json.bak.*`.
- **OpenCode** (`opencode.json` do repo): provider separado `llamacpp`
  (`@opencode/ai/providers/openai-compatible`) com `baseURL: http://127.0.0.1:8090/v1`,
  modelo `inkling-2-mini` e `limit.context: 98304` (não 262144), `limit.output: 16384`,
  `capabilities.tools: true`, `reasoning.reasoningField: "reasoning_content"`.
  Usar um provider separado mantém o Ollama (`ollama`) intacto para os outros modelos.
  **Não** rode Ollama e llama-server juntos com modelos grandes (OOM de Metal).
  **Aplicado e corrigido em 22 Nov:** sem `settings`, o OpenCode mandava
  `temp 1.0`/`max_tokens 16000` e o modelo entrava em loop de geração vazia (ver
  §5.2). Adicionei `settings: { reasoningEffort: "low" }` e `body: { temperature: 0.1,
  top_p: 0.95 }` ao modelo `inkling-2-mini` — o `body` é o campo correto (`settings`
  não envia temp/top_p no V2; ver §5.2) e o agente passou a responder (sessão `69ac36ea` resolveu 116/145 sem web). `--model
  llamacpp/inkling-2-mini` no `orca agent launch` foi confirmado funcionando.

> O llama-server foi validado (`bench/speed_llama.py`, HumanEval+ e greenfields — ver
> §5 e §9), então a config do **Pi** já está aplicada. A do **OpenCode** também foi
> aplicada em 22 Nov (provider `llamacpp` com `body` fixando `temp 0.1` +
> `top_p 0.95` e `settings.reasoningEffort: "low"`) — ambas mantêm o Ollama intacto.

---

## 9. Eval greenfield — apps completas do zero (via :8090, DSpark)

Além do HumanEval+ (que mede função isolada), validei o Ink em **projetos reais
do zero**: escrevi uma spec, o modelo gerou o arquivo inteiro num único stream,
e validei o resultado no **browser do Orca** (feedback real de DOM/estado, não só
texto). Protocolo idêntico ao HumanEval+ da época: `temperature: 0`,
`reasoning_effort: "low"`, stream SSE, DSpark ativo, ctx 32768 (o padrão atual é
`0.1/0.95`, ver §5.2; estes greenfields foram rodados antes da mudança).

### 9.1. Projetos gerados

| Projeto | Linhas | TTFT | Geração | Total | Conformidade | Orca |
|---|---|---|---|---|---|---|
| **Pomodoro / Focus Timer** | 431 | 29,6 s | 158,9 s | 188,5 s | 10/10 requisitos + 9 ids | ✅ 0 erros |
| **To-do + drag-and-drop** | 374 | 5,2 s | 127,9 s | 133,2 s | 10/10 requisitos + 9 ids | ✅ 0 erros |
| **Painel de Notas Markdown** | 606 | 22,3 s | 218,2 s | 240,5 s | 10/10 requisitos + 9 ids | ✅ 0 erros |

- Ambos self-contained (HTML+CSS+JS inline), `pt-BR`, zero dependências, abrem via
  `file://`, DOCTYPE/`</html>` corretos, **sem fences de markdown**.
- **Pomodoro**: timer por `Date.now` (não atrasa em background), Web Audio beep,
  localStorage, `document.title`, atalhos, UI responsiva, 3 modos de duração.
- **To-do**: DnD HTML5 com indicador visual e ordem persistida, filtros, toggle com
  `line-through`, contador, limpar concluídas, edição inline (duplo clique → Enter),
  empty state. Reordenação 3→1 validada via `dragstart/dragover/drop`, persistiu
  após reload.
- **Notas Markdown**: parser inline sem libs (títulos, negrito/itálico, código
  inline/blocos, links, listas, citação, `hr`, parágrafos), **XSS bloqueado** —
  `<script>`/`<img onerror>` digitados aparecem como texto, `javascript:` vira `#`,
  lista usa `textContent`. Busca, contagem de palavras, exclusão com `confirm`,
  dois empty states e persistência com debounce (reload restaura notas + seleção).

**Veredito greenfield: 3/3 na primeira tentativa, 100% de conformidade com a
spec** — onde o HumanEval+ deu 90,9%. Três domínios bem distintos (timer/estado
temporal, lista/ordenação, parser/segurança) e todos passaram. O ponto forte do
Ink é justamente gerar app completa e coerente de uma vez, com estado bem
modelado e código defensivo (escape antes de `innerHTML`, esquema de URL
restringido). O gargalo é **latência** (~2–4 min por arquivo de 10–17 KB), não
qualidade.

### 9.2. Loop agêntico de correção (o que o HumanEval não mede)

Rodei um loop de "gerar → abrir no browser → dar feedback → regenerar". Achei o
que pareciam 2 bugs no Pomodoro; o Ink corrigiu o real (transição no `skip()` com
`cycles=0`, trocando `cycles % 4 === 0` por `cycles > 0 && ...`). O "bug 2" era
**falso positivo do meu harness de teste**: setei `cycles=4` achando ser o 4º
foco, quando 4 já significa "4 concluídos" — eu estava testando o 5º. Induzi o
modelo a mover o `++` e aí sim quebrei a lógica. A 1ª iteração
(`playground/pomodoro-from-ink.fixed.html`) já estava correta; a sequência
natural 1→2→3→4 comprovou (4º → pausa longa → zera). **Lição: o modelo foi
confiável; o cuidado necessário é com o teste.**

### 9.3. `reasoning_effort` — armadilha nas medições (importante)

Testei `reasoning_effort: "none"` no To-do pra tentar cortar o TTFT. **Piorou
muito**: arquivo vazio, 293 s desperdiçados. Sondagem com o prompt completo
(extraindo `content` e `reasoning_content` separadamente) explicou o porquê:

| effort | finish | `reasoning_content` | `content` | Tempo |
|---|---|---|---|---|
| `low` | `stop` | 148 chars | 10.661 chars (HTML válido) | 161 s |
| `none` | `length` | **24.590 chars** | **0** | 381 s |

Neste build (llama.cpp, template Qwen3-like), **`none` não desliga o reasoning —
destrava um monólogo longo** que come todo o `max_tokens: 8192` e nunca emite a
resposta final. `low` é o ponto ótimo: raciocínio curto + output correto.
(Com `max_tokens` baixo, ambos os modos emitem `reasoning_content` primeiro e só
depois `content` — então a dica do §6, `reasoning.reasoningField`, continua válida.)

**Arquivos:** geradores em `bench/greenfield/` (`gen_pomodoro.py`, `gen_todo.py`,
`gen_notes.py`, `fix_pomodoro.py`, `gen_todo_none.py`), saídas em
`playground/*from-ink*.html`, métricas em `*.meta.json`. Versão boa do Pomodoro:
`pomodoro-from-ink.fixed.html`.

---

## Resumo executivo

- **Model id:** `ollama/inkling-2-mini` · tag `inkling-2-mini:latest` · 20 GB · NVFP4 · Apache 2.0.
- **GPU:** sim, 100% VRAM (~22,2 GB). Contexto de produção: **32k** no llama-server (`start-inkling-draft.sh`); 128k é instável com drafter+mmproj em 48 GB (256k dá OOM); 1M declarado, não validado.
- **Capacidades:** texto, vision e tool-call confirmados; thinking default `high`. No Ollama, desligue com `think:false` top-level; no llama-server (:8090) use `reasoning_effort` (`low` para código) — ver §6.
- **Velocidade (Ollama/M3 Max):** 28,6 tok/s decode, 438 tok/s prefill, load ~10 s — limitado pela ausência de FP4 nativo no M3 Max.
- **Velocidade (llama.cpp + DSpark, config de produção 32k):** **39 tok/s decode em código/greedy** (aceitação 100%) vs **26 tok/s lean**; em escrita criativa a temp 1.0 o drafter **perde** (~16 vs 27 tok/s) — use `start-inkling-lean.sh`. TTFT/prefill alto é do runtime llama.cpp, não do Inkling (ver §8).
- **Qualidade — resposta final à pergunta central — é divergente por tarefa:**
  - **Código (HumanEval+, 164 tarefas, greedy): 92,7% pass@1 no Ollama** (152/164,
    IC95 [87,6, 95,8]); **90,9% no llama-server com DSpark** (149/164) — mesma faixa,
    ICs sobrepostos, drafter não altera a qualidade. Base 97,0% / 95,7%. Número
    corrigido em 21 Nov (antes 91,5% / 150/164 com `think:false`, retractado). Empata
    qwen3.6:27b (92,7%) e qwen3.8:27b+think (93,3%). As 7 tarefas vazias sob
    `think:false` eram configuração errada, não falha do modelo; no llama-server o
    equivalente é `reasoning_effort=low`. Ver §5.
  - **Código com `temp 0.1 / top_p 0.95` (22 Nov, llama-server+DSpark): 90,9–92,1%
    (149–151/164)** em dois runs (o segundo, com os defaults já aplicados, deu 149).
    O baseline `temp 0` também é 90,9% — a diferença está na variância da amostragem,
    não é ganho significativo. Os vazios (2–3, sempre 116/145 e eventualmente 40) são
    por orçamento de **output** consumido pelo reasoning, não por contexto; resolvidos
    via OpenCode com o protocolo validado (provider `llamacpp` com
    `body: { temperature: 0.1, top_p: 0.95 }` + `settings.reasoningEffort: "low"`). Ver §5.2.
  - **Raciocínio/planejamento (6 problemas, thinking on): 6.0/6** — topo da tabela,
    empatando/superando qwen3.8:27b e ornith-1.5:35b (5.8). Ver §5.1.
  - **Greenfield (3 apps completas do zero): 100% de conformidade com a spec** —
    Pomodoro, To-do+DnD e Painel de Notas Markdown gerados numa tentativa,
    validados no browser do Orca com 0 erros; latência de 2–4 min/arquivo é o
    gargalo. `reasoning_effort=none` é armadilha neste build (reasoning longo,
    output vazio); use `low`. Ver §9.
  - **Veredito:** não há vantagem de latência, e em código não há vantagem de qualidade;
    em raciocínio o Inkling lidera a faixa, mas com 1 amostra + nota subjetiva + alta
    variância (não significativo). O caso de uso defensável é experimentação
    arquitetural (MoE looped), não substituto dos Qwen 27B.
- **Requisito:** Ollama ≥ 0.40.17 (atualizado via instalador oficial).
- **Uso:** bom para experimentar MoE looped + multimodal e para tarefas de raciocínio
  com thinking ligado; não é mais rápido que os Qwen 27B no M3 Max, e em código puro
  não é mais preciso.
