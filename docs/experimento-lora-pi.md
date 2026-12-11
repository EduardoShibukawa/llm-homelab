---
id: EXP-LORA-PI
title: "Experimento: LoRA validado dentro do Pi (harness real)"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Experimento: LoRA validado dentro do Pi (harness real)

Objetivo: testar se um LoRA treinado com dados **reais** (gerados pelo próprio
modelo via Pi, a partir de falhas em benchmark) melhora o modelo **dentro do
Pi**, com baseline e critérios de aceitação claros.

## Motivação

- O `bench/REPORT.md` mostrou LoRA sem ganho em código geral (0.5B 5→6, 1.5B
  16→15, n=20). O ganho plausível é em **tarefa estreita** (formato, tool call),
  não em código aberto.
- Medir só via `/api/chat` não captura falhas de harness (tool schema, system
  prompt, truncagem). O Pi é o agente que usamos de fato; então **medir via Pi**
  é o teste que importa.
- O Songe automatiza esse ciclo, mas o treino em GGUF `inkling2_loop` é
  impossível (o arquivo não nomeia repo original no HF). Aqui fazemos o ciclo
  na mão, de forma controlada, primeiro com um modelo que aceita LoRA.

## Pipeline (4 etapas)

### 1. Baseline via Pi

```bash
python3 bench/run_pi.py --model <provider/model> --samples 20 --tag <modelo>-base
```

- 25 tarefas do `bench/tasks.py` × 20 amostras = 500 chamadas `pi -p`.
- Mesmo system prompt do `bench/run_std.py` (`SYS`), `--no-tools`, `--no-session`.
- Grava `bench/runs/pi/<tag>.jsonl` (incremental — se cair, o que já rodou
  está salvo) com `__summary__` contendo pass rate e IC95 Wilson.
- **Nunca** comparar sem baseline: `bench/protocol.md` exige `samples >= 20`
  para qualquer afirmação de "melhor".

### 2. Gerar dados reais com Pi

```bash
PI_MODEL=<provider/model> python3 bench/gen_pi_data.py \
  --runs bench/runs/pi/<modelo>-base.jsonl \
  --out train/data_pi/<modelo>.jsonl
```

- Lê as **falhas** do baseline.
- Pede ao mesmo modelo (via `pi -p`) que corrija e escreva uma lição.
- **Verifica a correção executando o teste**; só emite o par se passar.
- Formato de saída = o mesmo de `train/prep.py` (`messages` com
  system/user/assistant), pronto para `mlx_lm.lora`.
- É auto-distilação on-policy: teacher = o próprio modelo, com o erro real
  dele como contexto.

### 3. Treinar LoRA

Reaproveitar `train/` com mlx-lm, apontando `--data train/data_pi/<modelo>`.
Receita inicial: rank 64, lr 5e-5, 1-2 épocas, `--mask-prompt`, replay de
dados gerais misturado.

### 4. Medir de novo no Pi

```bash
python3 bench/run_pi.py --model <provider/model-com-adapter> --samples 20 --tag <modelo>-lora
```

Comparar com o baseline: pass rate, IC95 Wilson, tempo total.

## Critérios de aceitação

O adapter só é adotado se:

1. **Ganho pareado**: pass rate maior que o baseline, com ICs que não se
   sobreponham (ou, no mínimo, delta ≥ 2 p.p. com 500 amostras).
2. **Sem regressão grave**: nenhuma tarefa que era 100% cai abaixo de 80%.
3. **Tempo**: latência por chamada não piora mais que 20% (medir wall-clock).
4. **Dados verificados**: todo exemplo emitido por `gen_pi_data.py` passou
   no teste real.

Se falhar, o resultado ainda é útil: ele diz que o gargalo não é o modelo e
sim o prompt/harness — e aí a jogada é mexer no system prompt, não nos pesos.

## Seleção do modelo de teste (pesquisa de 29-30 Nov)

Critérios: treinável pelo `mlx-lm` instalado (0.32.2, 136 famílias), servível
dentro do Pi, com headroom no baseline (se passa tudo, não há o que aprender),
e rápido de iterar em 48 GB.

| Modelo | Treinável | Via Pi | Headroom | Veredito |
|---|---|---|---|---|
| `train/fused_1.5b` (Qwen2.5-Coder-1.5B) | ✅ qwen2, já treinamos | ✅ `start-coder.sh` + provider `mlxlm` | ✅ falha `lru_cache`, `parse_expr` | **ALVO do experimento** |
| Inkling (MTPLX) | ❌ GGUF não treinável (#278) | ✅ rápido (~6s/chamada) | ❌ 40/40 no smoke | referência de harness |
| Devstral-Small-2-24B-4bit (MLX) | ⚠️ conferir `model_type` | ✅ já no cache HF, servível | provável em tarefas difíceis | escala pós-validação |
| Qwen3.8-27B / Flint 40B | ⚠️ pesado p/ 48GB | ✅ | — | não agora |

**Peça-chave descoberta:** `mlx_lm.server --adapter-path DIR` serve base+LoRA
**sem fundir** — o A/B base vs adapter vira só trocar a flag do server e
re-rodar o mesmo `run_pi.py`. Custo do ciclo inteiro: ~50 min por condição.

Setup do provider (feito, backup em `models.json.bak`):

```jsonc
"mlxlm": { "baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions",
  "models": [{ "id": "/Users/shibuka/Projetos/llm-homelab/train/fused_1.5b", ... }] }
```

O `id` precisa ser exatamente o path/repo que o server lista em `/v1/models`
(id desconhecido → server tenta baixar do HF e falha com 401).

## Métricas capturadas pelo harness (v2 do runner)

Via `pi -p --mode json`: `usage` por chamada (`input`/`output`/`reasoning`/
`cacheRead`/`cacheWrite`/`totalTokens`/`cost`), `turns`, `stopReason`,
`errorMessage`, wall-clock → `tok_s`. O resumo por run agrega tokens, custo,
contagem de erros e IC95 Wilson do pass rate.

## Estado atual (30 Nov 2026)

- [x] `bench/run_pi.py` v2 — métricas completas via `--mode json` (validado:
      coder selftest gravou tokens/turns/stop corretamente)
- [x] `bench/gen_pi_data.py` — geração de dados verificados das falhas
- [x] `start-coder.sh` — server `mlx_lm` do `fused_1.5b` na porta 8080
- [x] Provider `mlxlm` no Pi (modelos: coder 1.5B; mesmo server expõe
      Devstral-24B-4bit e Qwen3.8-27B do cache HF)
- [x] Baseline Inkling 20 amostras — **395/400 (98.75%)**, IC95 [0.747,1.0],
      6.13s/chamada, 0 erros; único ponto fraco: `n_queens` 15/20
- [x] Baseline coder 1.5B 20 amostras — **236/400 (59%)**, IC95 [0,1] largo
      pela correlação entre repetições; 13 tarefas com falha, 0 erros
- [x] Auto-distilação falhou: 1/164 verificadas (teacher = próprio coder)
- [x] **Cross-distillation** Inkling→coder: 12/13 lições verificadas
      (`train/data_pi/coder15-from-inkling.jsonl`)
- [x] Treino LoRA no coder 1.5B — **concluído** (exit=0, val_loss 0.471,
      `train/adapters_pi`, 300 iters, lr 5e-5)
- [ ] Re-medição A/B no Pi com adapter — em execução (`coder15-lora`)

## Riscos conhecidos

- O MTPLX recusa quando a memória está apertada (experiência: Flint carregado
  no Ollama + MTPLX estouraram os 48 GB). Descarregar o outro modelo antes.
- Pi `pi -p` não expõe `eval_count`/`eval_duration` — medimos wall-clock,
  não tok/s. Para tok/s, trocar `--mode json` (muda o parser).
- `inkling2_loop` GGUF não é treinável pelo Songe nem pelo transformers
  direto; usar pesos originais ou outro modelo para o treino.
=== 2026-11-30 A/B check @175/400 ===
LoRA parcial: 101/175 = 57.7%
Base nas mesmas 9 tarefas: 96/180 = 53.3% (delta +4.4p.p. parcial)
Processos vivos: server 34409, runner 35784
Sem erros; 4 length-stops ( esperado )

=== 2026-11-30 VEREDITO FINAL A/B (coder 1.5B) ===
Base: 236/400 (59.0%)  |  LoRA: 240/400 (60.0%)  |  delta: +1.0 p.p.
IC95 cluster-bootstrap (20 tarefas, 20k resamples): [-3.25%, +5.50%] -> contém 0.
Ganhos: roman_to_int +5, topo_sort +4, two_sum +4, rle +1.
Perdas: n_queens -4, merge_intervals -2, e -1 em 4 tarefas já fortes.
CRITERIOS DE ACEITACAO:
  1) delta >= +2p.p.: FAIL (+1.0); CI exclui 0: FAIL -> sem sinal estatistico.
  2) regressao grave (>=10/20 numa tarefa): PASS (pior = n_queens -4/20).
  3) latencia 5.91s -> 5.40s (-8.6%, dentro do limite 20%): PASS; 0 erros, length-stops 7->6.
VEREDITO: NAO promover o adapter. Ganho de +1p.p. e indistinguivel de ruido,
com regressao em tarefas de raciocinio (n_queens 5->1). Cross-distillacao
Inkling->coder com apenas 12 liencias verificadas nao foi suficiente para
mover o modelo de forma confiavel. Proximo passo: iterative-DAG / mais dados
verificados / tentar em modelo maior (Devstral-24B, Qwen3.8-27B) antes de
considerar Inkling/Bonsai.

=== 2026-11-30 ITERACAO 2 — cross-distillation direta do teacher ===
Dados: `bench/gen_pi_data_v2.py` gerou **118 solucoes canonicas verificadas**
do teacher Inkling (6/tarefa, 20 tarefas; dedup por codigo normalizado).
Inclui `lis`, `parse_expr`, `word_freq`, `n_queens` — que na v1 nao tinham
nenhuma lição verificada. Split `train/lora_data_v2`: 110 treino / 20 valid.
Treino: rank 16 (via `train/lora_v2_config.yaml`), lr 5e-5, batch 4, 200 iters.
Val_loss minima em **iter25 (0.353)** — overfit rapido novamente; checkpoint
25 isolado em `train/adapters_pi_v2_best`.

Base: 236/400 (59.0%)  |  LoRA v2: 246/400 (61.5%)  |  delta: **+2.50 p.p.**
IC95 cluster-bootstrap (20 tarefas, 20k resamples): [-1.50%, +6.75%] -> contém 0.
Ganhos: roman_to_int +25, topo_sort +25, lru_cache +10, two_sum +10,
balanced_brackets +5. Perdas: n_queens -20, dijkstra -5.
Tarefas em 0% em ambos (sem capacidade base): lis, parse_expr, rle, word_freq.
Latencia 5.80s -> 9.74s (+67.8%) por geracoes degeneradas em `lis` (o baseline
tambem tem 7; a v2 teve 13 length-stops). 0 erros.
CRITERIOS: delta>=2p.p. PASS; IC exclui 0 FAIL; sem regressao grave PASS
(pior = n_queens -20, nao grave); latencia<=20% FAIL.
VEREDITO: NAO promover. O ganho subiu de +1.0 para +2.5 p.p. e se concentra
em tarefas onde o modelo ja tinha headroom, mas ainda indistinguível de ruido
e com custo de latencia alto. O modelo 1.5B nao tem capacidade para as 4 tarefas
em 0%, e sobreajusta com ~1 epoca. Proximo passo: tentar modelo maior
(Devstral-24B / Qwen3.8-27B) antes de Inkling/Bonsai — ver abaixo.

=== 2026-11-30 MUDANCA DE ALVO — modelo maior (Devstral-24B) ===
Hipótese: os dois A/B no 1.5B falharam por FALTA DE CAPACIDADE, não por dados.
Confirmado: Devstral-Small-2-24B (MLX 4bit, via provider mlxlm na 8080) resolve
10/12 amostras das 4 tarefas em 0% no 1.5B (word_freq 3/3, lis 3/3, rle 3/3,
parse_expr 1/3) — 83.3%, 0 erros, ~10s/chamada. O Ollama foi descartado:
streaming via Pi quebra ("Stream ended without finish_reason") e o provider
marca reasoning=true (rejeita --thinking). Servidor MLX funciona.

Plano: (1) baseline completo Devstral 20 amostras (400 chamadas, ~67min,
PID 58403, log bench/runs/pi/devstral-base.log); (2) treinar LoRA no Devstral
com os 118 dados verificados; (3) A/B pareado. NOTA: treino 24B 4bit (~14GB)
pode não caber em memória unificada (48GB, ~43% livre) — validar antes.
ADICIONAL: corrigi models.json (Ollama reasoning=false + devstral entry);
backup ~/.pi/agent/models.json.bak2.

=== 2026-11-30 BASELINE DEVSTRAL — VEREDITO FINAL DA VALIDACAO ===
Baseline completo Devstral-24B (MLX 4bit) via Pi: **394/400 = 98.5%**,
8.93s/chamada, 0 erros, 400 stops normais. Quase identico ao teacher Inkling
(98.75%). Unica tarefa com falha: parse_expr 14/20 (as 6 falhas parecem bugs
de precedencia/parentheses, nao formato). As outras 19 tarefas: 100%.

CONCLUSAO (fecha a validacao LoRA/Songe):
- 1.5B: falhou por FALTA DE CAPACIDADE (0% em 4 tarefas); dois A/B sem sinal.
- 24B: satura o benchmark (98.5%) — sem HEADROOM para ganho mensuravel.
  Mesmo acertando as 6 falhas de parse_expr, o delta global seria +1.5 p.p.,
  abaixo do criterio de +2 p.p., com IC provavelmente contendo 0.
- Logo, a hipotese "LoRA melhora o coder dentro do Pi" foi FALSIFICADA nos
  dois extremos de capacidade. Nao ha evidencia empirica para promover LoRA.

RECOMENDACAO: NAO promover LoRA para Inkling/Bonsai. Manter teacher Inkling
(98.75%) como referencia. Se quiser continuar, o proximo experimento util nao
e mais um A/B generico, mas uma TAREFA DE FORMATO ESTREITO (ex.: forcar saida
JSON/tool-call fixes) onde o modelo base falha de forma sistematica e o LoRA
tem headroom real. Fica como decisao em aberto.

=== 2026-11-30 ANALISE DOS LOGS REAIS DO Pi COMO FONTE DE DADOS LORA ===
Pedido: avaliar se os logs de sessoes reais (`~/.pi/agent/sessions`, 65 arquivos
`.jsonl`) e as "melhorias em modelos locais" podem virar dados de treino LoRA.

INVENTARIO (dados brutos):
- 65 sessoes, 2089 tool calls e 2089 toolResults (100% pareados por toolCallId).
- Ferramentas: bash 1704, read 242, edit 68, write 62, web_search 8,
  web_fetch 3, codemode 2. Ou seja: **81% e execucao de shell**, nao e
  tool-calling de funcoes sinteticas como o benchmark Pi.
- Por modelo que gerou a chamada: nemotron-3-ultra-550b 1052 (50%),
  inkling-2-mini 553 (26%), inkling-2-small 323 (15%),
  nemotron-3.5-lightning 116 (6%), qwen3.8 20, inkling mtplx 8.
- 520/2089 toolResults (25%) sao `isError: true`. Desses, 381 (73%) sao o MESMO
  erro de configuracao do harness (`HG-CONFIG-INVALID: unexpected list
  indentation`) repetido em sessoes inteiras — sessoes que ficaram presas
  repetindo a mesma acao falha. Nao sao dados de qualidade.
- Apenas 328 toolResults (~16%) trazem sinal explicito de sucesso
  ("passed"/"ok"/"all tests pass"). O resto e saida muda/lista de arquivos.

FORMATO DOS LOGS:
- Cada mensagem do assistant traz `thinking` + `toolCall` (com
  `thinkingSignature` especifico do provider) e metadados `provider`/`model`.
- O toolResult e uma mensagem separada (`toolCallId`, `isError`, `durationMs`).
- Da para reconstruir pares (contexto -> chamada -> resultado), mas o
  `thinking` e um rastro de raciocinio de OUTRO modelo (geralmente 550B),
  com assinatura de thinking proprietaria. Copiar isso para um coder 1.5B/24B
  e komprometido: o aluno nao foi treinado para aquele estilo de reasoning,
  e a assinatura nao e transportavel entre providers.

AS "MELHORIAS EM MODELOS LOCAIS":
- A sessao do proprio repo llm-homelab (2026-11-23T13-40-03, 277 chamadas,
  9 erros, modelo inkling-2-mini) e sobre instalar/benchmarkar o SIE
  (Superlinked Inference Engine), registrar perfis YAML (Inkling, Qwen3.8),
  e comparar a rota SIE vs llama.cpp direto. Gerou artefatos reais em
  `sie-gen/`, `.venv-sie/`, `.venv-sie-gen/`, `bench/sie_inkling_remote.py`
  e `bench/sie_local_benchmark.py`. E um registro de EXPLORACAO/ENGENHARIA,
  nao um conjunto de pares pergunta->resposta verificados como o dataset
  `train/data_pi/coder15-teacher-v2.jsonl` (118 lioes verificadas por teste).

VEREDITO SOBRE USAR OS LOGS COMO DADOS LORA:
- **NAO usar diretamente como treino.** Os tres motivos:
  1) DOMINIO: o benchmark Pi mede funcoes Python puras com saida code-block;
     os logs sao quase todo bash/read/edit em repos alheios (hkit, sie).
     Treinar com isso nao ataca a tarefa que medimos (e o 24B ja satura).
  2) QUALIDADE: 25% dos resultados sao erro, 18% deles o mesmo erro preso;
     nao ha verificacao automatica por tarefa (diferente dos 118 dados do
     teacher, que passam por teste real antes de entrar no dataset).
  3) FORMATO: o `thinking` dos logs e de modelos grandes/proprietarios e
     nao e transferivel; o formato de tool-call do Pi difere do formato de
     function-call/code-block usado no treino atual.
- **SIM como insumo indireto**, com filtro: extrair so as sessoes do
  `llm-homelab` (inkling-2-mini, 9 erros em 277 chamadas), descartar erros e
  pensamentos longos, e transformar em pares (diff de comando/arquivo ->
  resultado verificado por teste) para um dataset ESTREITO de engenharia.
  Isso so faz sentido se o proximo experimento for uma tarefa de formato
  estreito (ex.: "gerar comando de teste correto / corrigir YAML"), nao o
  benchmark Pi generico.
- Custo/beneficio: converter 2089 chamadas em ~300 pares verificaveis daria
  um dataset ~3x maior que o atual (118 lioes), mas sem o sinal de
  verificacao por tarefa o risco de poluir o adapter e alto. Recomendacao:
  se seguir, comecar pelos 553 tool calls do inkling-2-mini, filtrar
  `isError=false` + sinal de teste passou, e validar com A/B pareado antes
  de qualquer promocao. Decisao em aberto.

