---
id: RES-CI-SELF-HOSTED-RUNNER
title: "Runner self-hosted do GitHub no Mac (testes de engine e GPU)"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-22
---

# Runner self-hosted no Mac

O workflow `.github/workflows/engine-mac-gpu.yml` roda os testes de biblioteca do
engine (`backend`, `gpu`, `server` e o resto do workspace) no Mac com M3 Max, porque o
runner macOS hospedado pelo GitHub não tem a GPU que esses testes usam. É o mesmo
comando de `mise run test`, sob o lock de GPU (`lockf -k /tmp/llmh-pack.lock`).

## Quando ele roda

- Em PRs que mudam `engine/**`, abertos de um branch deste repo (nunca de fork) pela
  conta `EduardoShibukawa` ou pelo app `claude[bot]`.
- À mão: Actions > "engine (Mac GPU)" > Run workflow.
- Só quando o runner está ligado. Sem runner, o job fica na fila (até 24 h) e começa
  sozinho quando o runner volta.

Os gates de identidade e paridade com o pack (`--ignored`) continuam locais.

## Instalar e registrar (uma vez)

1. No GitHub: repo `llm-homelab` > Settings > Actions > Runners > **New self-hosted
   runner** > macOS, ARM64. A página mostra os comandos com um token que vale 1 h.
2. No Terminal do Mac, rode os comandos de **Download** da página numa pasta própria,
   por exemplo `~/actions-runner-llmh` (fora do repo).
3. Rode o `./config.sh` da página e acrescente o label `llmh-gpu`:

   ```
   ./config.sh --url https://github.com/EduardoShibukawa/llm-homelab --token <TOKEN DA PÁGINA> --labels llmh-gpu
   ```

   Aceite o nome e a pasta de trabalho padrão. Os labels `self-hosted`, `macOS` e
   `ARM64` entram sozinhos.
4. Deixe o runner como serviço, para ligar com o login:

   ```
   ./svc.sh install
   ./svc.sh start
   ```

   Para rodar só enquanto o Terminal estiver aberto, use `./run.sh` no lugar.
5. Confira em Settings > Actions > Runners: o runner aparece como **Idle**, com os
   labels `self-hosted`, `macOS`, `ARM64` e `llmh-gpu`.

## Cuidados

- **Forks:** o repo é público, então PR de fork sempre pode disparar workflow, e o fork
  pode editar o próprio YAML e tirar o filtro do job. A trava que vale é a do repo:
  Settings > Actions > General > "Require approval for all external contributors"
  (`approval_policy=all_external_contributors`, já ligado). Nunca aprove um run de
  fork neste workflow, nunca troque para `pull_request_target` e não ponha secrets nele.
- **PATH do serviço:** o serviço não lê o `~/.zshrc`. O workflow já põe
  `~/.cargo/bin` no PATH; se `cargo` ou `rustup` não forem achados, acrescente o
  caminho no arquivo `.path` da pasta do runner e rode `./svc.sh stop` e
  `./svc.sh start`.
- **Uma execução por vez:** só existe um runner com o label `llmh-gpu`, e ele roda um
  job por vez; jobs de PRs diferentes esperam na fila (não são cancelados). Push novo
  no mesmo PR substitui o run antigo. Benchmarks e gates com pack (`--ignored`) não
  rodam aqui: continuam manuais, com `lockf`.
- **Estado da máquina:** `.github/scripts/machine_state.sh pre` espera até 20 min (e
  falha depois) enquanto houver `serve` rodando, algo ouvindo em 8000/8011, o lock
  `/tmp/llmh-pack.lock` ocupado, pressão de memória crítica, swap ≥ 90% ou bateria.
  O passo `post` registra o estado depois e falha se o job deixou `serve` ou dono do
  lock vivo. As duas tabelas aparecem no resumo do job. Para rodar os testes, pare o
  `serve` (`mise run serve:stop`) e suba de novo depois.
- **Desligar:** `./svc.sh stop`. Para remover: `./svc.sh uninstall` e depois
  `./config.sh remove --token <TOKEN>` (token da mesma página do GitHub).

## Jobs do agent-harness no mesmo runner

O runner é registrado só neste repo (conta pessoal não compartilha runner entre repos).
Por isso o workflow `.github/workflows/agent-harness-mac.yml` ("agent-harness (Mac)") mora
aqui e faz checkout do `agent-harness` (público, sem token). É a mesma fila: um job por vez
no runner `llmh-gpu`, atrás dos jobs de engine e de bench.

- **Disparo:** só manual (`workflow_dispatch`), por quem tem escrita neste repo. Aceita só
  nome de branch do `agent-harness` (nada de SHA ou `pull/...`), então código de fork não
  roda no Mac.
- **verify / doctor:** espera o Mac livre (`machine_state.sh pre`) e roda sob o lock de GPU.
  O `hkit` é compilado do branch em `~/.cache/ah-mac-runner/target`.
- **dogfood:** roda o `mix workshop.goal` num worktree descartável, com modelo
  `local/<modelo>`. Com `llm=local`, usa o `serve` que já estiver saudável em
  `127.0.0.1:8000`; se não houver, espera o Mac livre, sobe um sob o lock e derruba só esse.
  Com `llm=orca`, usa o Ollama que o Orca usa em `127.0.0.1:11434`, só sem `serve` rodando,
  segura o lock durante o job e descarrega o modelo no fim. **O job nunca sobe um segundo
  servidor e nunca liga o Ollama.**
- **Nada é instalado:** o job só acrescenta ao PATH o que já existe (`~/.cargo/bin`,
  `~/.bun/bin`, shims do mise, Homebrew) e roda o mise sem instalar ferramenta faltando.
  Exceção herdada do workflow de engine: o `rustup` pode baixar o toolchain fixado no repo.
- **Resultado:** artefato `ah-mac-<job>-<label>-<run>` (logs com a home trocada por `~`,
  `result.json`; no dogfood também `goal.json`, `worker_result.json` e `dogfood.patch`), o resumo do job e uma linha
  `AH_MAC_RESULT {json}` no log e como aviso do job. No dogfood, o log traz também
  `AH_WORKER_RESULT {json}` e o patch em base64 entre `AH_PATCH_BEGIN` e `AH_PATCH_END`. A
  sessão na nuvem lê o aviso e o log pela API, porque não consegue baixar o zip do artefato.
- O fluxo inteiro (quem dispara, quando, como a decisão fica no PR) está em
  [`intents/EXECUTOR.md`](../intents/EXECUTOR.md).
