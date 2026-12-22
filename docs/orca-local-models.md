---
id: RES-ORCA-LOCAL-MODELS
title: "Modelos locais no Orca — execução validada"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-11-18
---

# Modelos locais no Orca — execução validada

Data: 2026-11-18 · Máquina: MacBook Pro M3 Max, 48 GB, macOS
Escopo: janela "Orca" do plano em [modelos-locais-t3-orca.md](./modelos-locais-t3-orca.md).
Modelo: `ollama/ornith-1.5:35b` · Agente: `opencode` · Orca CLI 1.4.261

Resumo: **funciona nas duas surfaces** (`terminal` e `chat`), com resposta real
`LOCAL-OK`, custo zero e 100% na GPU. O que **não** existe é flag de modelo
default — a persistência é UI ou script versionado (§6).

---

## 1. O catálogo já continha o modelo (nenhuma edição manual)

`~/Library/Application Support/orca/agent-model-catalog.db` (tabela `rows`) tem
dois snapshots por agente: `discovered` (probe) e `live` (sessão viva). Ambos já
listavam o modelo local.

**Pegadinha ao ler o banco:** a coluna `key` não é `"opencode"` — é
`agentId` + `\0` (NUL) + `fingerprint`. E o banco guarda **uma linha por
fingerprint** (gerações antigas ficam), então `key='opencode'` retorna **zero
linhas** e `select key from rows` parece mostrar "duplicatas" idênticas. A geração
corrente é a de **maior `seq`**.

```bash
DB="$HOME/Library/Application Support/orca/agent-model-catalog.db"
sqlite3 "$DB" "select seq, hex(key) from rows where key like 'opencode'||char(0)||'%' order by seq;"

# geração corrente do agente opencode
sqlite3 "$DB" "
  select value from rows
  where key like 'opencode'||char(0)||'%'
  order by seq desc limit 1;" \
| python3 -c 'import sys,json;d=json.load(sys.stdin)
print("fingerprint", d["fingerprint"][:16], "| configured", d["configured"])
print([m["id"] for m in d["live"]["models"] if "ollama/" in m["id"]])'
```

Saída (geração `seq=33`, `live` escrito às 09:59:35 pelo próprio lançamento):

```
fingerprint 2fa286c221998897 | configured {'modelId': 'opencode/gpt-6.2-sol', 'effort': 'default', ...}
['ollama/deepseek-coder-v2:16b', 'ollama/deepseek-r1:32b', 'ollama/laguna-xs-2.1:latest',
 'ollama/nemotron-3.5-lightning:30b', 'ollama/ornith-1.5:35b', 'ollama/ornith-1.5:9b',
 'ollama/qwen2.5-coder:14b', 'ollama/qwen2.5-coder:7b', 'ollama/qwen3-coder:30b',
 'ollama/qwen3.6:27b', 'ollama/qwen3.6:35b-a3b', 'ollama/qwen3.8:27b']
```

Notas:
- O snapshot `live` é `origin: "live-session"` — é o runtime que escreve; **nada a fazer**
  e **nunca** editar o `.db` à mão (é WAL: `-wal`/`-shm` mudam sem o arquivo principal
  mudar de tamanho).
- `orca status` estava `appRunning: true / runtimeState: ready / graphState: ready`,
  então a redescoberta não foi necessária. O `live` se atualiza sozinho a cada
  lançamento de agente. Se um dia o modelo sumir, o caminho suportado é abrir o app
  (ou `orca open`) e deixar o runtime reprovar.

## 2. Pré-requisito que faltava: o diretório não era workspace

O comando literal do briefing falhou porque `/Users/shibuka/Projetos/llm-homelab`
não estava registrado no Orca:

```
$ orca agent launch --agent opencode --model ollama/ornith-1.5:35b \
    --prompt "Responda apenas: LOCAL-OK" --surface terminal --json
{
  "id": "local",
  "ok": false,
  "error": {
    "code": "selector_not_found",
    "message": "No Orca workspace contains the current directory: /Users/shibuka/Projetos/llm-homelab"
  }
}
```

`--worktree` aceita `path:`/`active`/`name:`, mas só para workspaces já existentes.
Como a pasta não é repositório git, `orca worktree create` não serve — o caminho
suportado é importar como *folder workspace*:

```bash
orca repo add --path /Users/shibuka/Projetos/llm-homelab --kind folder --json
# result.repo.kind = "folder", projectId = repo:e0a3862e-…
orca worktree current   # confirma: id e0a3862e-8344-4af4-821f-28ce6f5104a9::/Users/shibuka/Projetos/llm-homelab
```

Isso é estado do Orca (não versionado), feito por CLI — não editei nenhum arquivo
de configuração à mão.

## 3. Lançamento validado — `--surface terminal`

```bash
cd /Users/shibuka/Projetos/llm-homelab
time orca agent launch --agent opencode --model ollama/ornith-1.5:35b \
  --prompt "Responda apenas: LOCAL-OK" --surface terminal --json
```

Receipt (íntegro, campos relevantes):

```json
{
  "ok": true,
  "result": {
    "outcome": {
      "kind": "terminal",
      "handle": "term_a2a52cc3-4059-43b1-a05f-bca2b7434b33",
      "paneKey": "4f7fe5e6-a8e1-4c61-b21f-f0dccd0d248a:73eaac98-fc08-40cc-9cab-b242a5af4fac"
    },
    "worktreeId": "e0a3862e-8344-4af4-821f-28ce6f5104a9::/Users/shibuka/Projetos/llm-homelab",
    "receipt": { "mode": "terminal", "preferred": "terminal", "reason": "requested",
                 "detail": "Started a terminal agent, as requested." },
    "prompt": { "delivery": "submit", "outcome": "handed-to-terminal" },
    "operationId": "1795006705148-74df3483bed74733834860360745ee38"
  },
  "_meta": { "runtimeId": "94020ddf-cf38-4e63-ac98-3dee02fc5541" }
}
```

`real 1.00s` — o launch só abre o terminal; a inferência acontece depois.
O TUI abriu como `Build · ornith-1.5:35b Ollama` e o prompt foi entregue.

Resposta no terminal:

```
LOCAL-OK
Build · ornith-1.5:35b · 19.5s · 74.2 tok/s · 19.1s ttft
```

Métricas canônicas do turno (lidas da própria sessão do OpenCode, não da UI):

| Campo | Valor |
|---|---|
| sessão | `ses_e1143494affei4i0IaDsubFBMd` |
| modelo | `{"id":"ornith-1.5:35b","providerID":"ollama"}` |
| user → first token | **19,085 s** (TTFT) |
| user → completed | **19,546 s** |
| tokens | 9 665 in / 34 out |
| finish | `stop` · `idle_outcome: succeeded` |
| custo | **US$ 0,00** |

## 4. Lançamento validado — `--surface chat`

`--surface chat` **é aceito** para o agente `opencode`: vira sessão estruturada
(`kind: "structured"`), não TUI.

```bash
time orca agent launch --agent opencode --model ollama/ornith-1.5:35b \
  --prompt "Responda apenas: LOCAL-OK" --surface chat --json
```

```json
{
  "ok": true,
  "result": {
    "outcome": {
      "kind": "structured",
      "sessionId": "opencode_ea0852df_59c1_47fd_8be2_b0ad3f128c27",
      "handle": "structured-agent-session-opencode_ea0852df_59c1_47fd_8be2_b0ad3f128c27",
      "tabId": "structured-agent-session-opencode_ea0852df_59c1_47fd_8be2_b0ad3f128c27"
    },
    "receipt": { "mode": "structured", "preferred": "structured", "reason": "requested",
                 "detail": "Started a structured chat session, as requested." },
    "prompt": { "delivery": "submit", "outcome": "journaled",
                "messageId": "1795006773946-ff7ce4049a1547ad9b2b1abe1bb257d8" }
  }
}
```

Resposta real (mensagem assistente, sessão `ses_e11423ff4ffeav7DfLoNGGZo1q`):

```
reasoning: "The user said \"Responda apenas: LOCAL-OK\" ... This is a simple test/prompt."
text:      "LOCAL-OK"
finish:    "stop"   cost: 0   tokens: 9757 in / 38 out
```

| Campo | Valor |
|---|---|
| user → first token | **35,978 s** |
| user → completed | **36,673 s** |
| `idle_outcome` | `succeeded` |

### Qual surface funcionou

As duas. Recomendação: **`terminal` como padrão** (mais rápido no teste e mantém
`search`/`resume` do TUI), `chat` quando você quer a conversa na UI do Orca.

**Por que o chat foi ~1,9x mais lento no TTFT?** É hipótese, não medição fechada: o
`/api/ps` mudou de `size 27 020 398 426` → `27 437 584 873` bytes entre os dois
lançamentos (≈ +417 MB, típico de KV cache com `num_ctx` maior), e o chat carrega
mais contexto de agente por turno. Uma amostra por surface não separa isso.

## 5. GPU: carregou 100% no Metal

```bash
curl -s localhost:11434/api/ps
```

```json
{"models":[{"name":"ornith-1.5:35b","model":"ornith-1.5:35b",
 "size":27437584873,"size_vram":27437584873,
 "details":{"family":"qwen35moe","parameter_size":"35.5B","quantization_level":"Q4_K_M"},
 "context_length":262144,"runner":"llamacpp"}]}
```

`size_vram == size == 27,4 GB` → **100% na GPU** (nenhum offload para RAM/CPU).

## 6. Persistir a escolha do modelo (não existe flag)

Procurado e confirmado:

- `orca agent launch --help` → só `--model`/`--effort`, **por lançamento**.
- `orca agent-context --json` (335 comandos, schema v1) → zero ocorrências de
  `defaultModel`, `preferredModel`, `agentModel`.
- `orca --help` / `orca account --help` → `account select` escolhe **conta**, não modelo.
- O catálogo guarda `configured: {"modelId": "...", "effort": "...", "at": <ts>}`
  por agente — a geração corrente tem `configured.modelId = "opencode/gpt-6.2-sol"`
  (o default do app), **diferente** do `--model` usado no launch. Ou seja: `configured`
  é o default persistido do agente, `--model` é override de um lançamento. Quem
  escreve `configured` é o app (Settings → agente); o CLI não expõe flag.

Consequência prática: para deixar o local como padrão da UI, troque o modelo do
agente em **Settings** no app — é a leitura mais provável do campo, já que o
`configured.at` é reescrito a cada lançamento mas não existe nenhum comando no CLI
que o altere (não testei a tela em si). Para uso por CLI/automação, use o script
abaixo. Nenhuma das vias exige editar o `.db`.

### Workaround versionado (usado aqui)

`scripts/orca-local.sh` (não versionado; fica só na máquina local) — preflight do Ollama, aviso de
modelo já carregado, e `--model` fixo:

```bash
./scripts/orca-local.sh                              # TUI com o modelo local
./scripts/orca-local.sh "Explique o módulo de auth"   # já com prompt
ORCA_LOCAL_SURFACE=chat ./scripts/orca-local.sh "oi"  # mesma coisa na UI
ORCA_LOCAL_MODEL=ollama/qwen2.5-coder:14b ./scripts/orca-local.sh
```

Alias opcional para uso diário (fora do repo, escolha sua):

```bash
# ~/.zshrc
alias olocal='cd ~/Projetos/llm-homelab && ./scripts/orca-local.sh'
```

## 7. Limitações medidas

1. **Um slot só.** O Ollama serializa. Um terceiro lançamento feito durante esta
   janela ficou **preso em "New session" por >2 min sem gerar nada**, porque a janela
   T3 (`ses_e1143995bffe…`) já estava num turno de 17 329 tokens no mesmo modelo.
   Evidência no `~/.ollama/logs/server.log`:
   ```
   task 1114 | new prompt, n_ctx_slot = 262144, n_keep = 4, task.n_tokens = 17329
   task 1114 | n_gen = 2840, tg = 18.55 t/s, tg_3s = 5.64 t/s   ← degradando
   ```
   Conclusão: **não valide latência com duas sessões locais ativas**. O turno não
   falha, ele espera — e o Orca não mostra erro, só o spinner.
2. **TTFT domina.** 19–36 s por turno, quase tudo prefill (9,6–9,8k tokens de
   contexto de agente). O decode é rápido (74 tok/s); o custo é ler o contexto.
3. **`num_ctx` efetivo não está fixado.** `~/.config/opencode/opencode.json` não tem
   bloco `provider.ollama` (li, não editei — arquivo compartilhado). Sem ele o
   autodetect usa o máximo do modelo (262 144) e o `size_vram`/TTFT variam entre
   surfaces. **Resolvido em 18/11:** provider `ollama` declarado e `context_length` fixado em 64k (era 32k). Ver doc-base, §Fase 1 e §Incidente.
4. **Thinking ligado por padrão** (`common_reaso: activated, budget=2147483647`):
   consome output em prompt trivial. Use "responda direto" quando não precisar.
5. **`--surface chat` cai para terminal** em agentes/hosts sem suporte; aqui não caiu,
   mas o receipt (`mode`/`detail`) é a única fonte confiável de qual surface abriu.
6. **Não há flag de modelo default** (§6) — cada launch sem script precisa de `--model`.
7. Registrar a pasta como folder workspace é **estado local do Orca**, não versionado;
   em outra máquina o passo §2 precisa ser repetido.

## 8. Snippet de uso diário

```bash
# 0) saúde antes de sessão longa (1 s)
curl -s localhost:11434/api/ps | jq -r '.models[]? | "\(.name) \(.size_vram/1e9|floor)GB ctx=\(.context_length)"'

# 1) garantir que o workspace está no Orca (uma vez por pasta)
orca worktree current || orca repo add --path "$PWD" --kind folder --json

# 2) lançar no modelo local
./scripts/orca-local.sh "sua tarefa"

# 3) conferir o que abriu e por quê
orca terminal list --json          # surface terminal
orca search "termo" --scope conversation --fresh --json   # o que o agente respondeu
```

Manter o modelo quente para não pagar 20 GB de load a cada turno:
`OLLAMA_KEEP_ALIVE=30m` no serviço do Ollama (fora do escopo desta janela).
