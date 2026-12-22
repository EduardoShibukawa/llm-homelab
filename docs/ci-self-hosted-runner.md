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

- **Forks:** em Settings > Actions > General, deixe desmarcado "Run workflows from fork
  pull requests". O repo é privado; o workflow também recusa PRs de fork.
- **PATH do serviço:** o serviço não lê o `~/.zshrc`. O workflow já põe
  `~/.cargo/bin` no PATH; se `cargo` ou `rustup` não forem achados, acrescente o
  caminho no arquivo `.path` da pasta do runner e rode `./svc.sh stop` e
  `./svc.sh start`.
- **GPU compartilhada:** os testes usam a mesma GPU do servidor local. O lock evita
  colisão com gates e benches; com o servidor de modelos rodando, os testes ficam
  mais lentos.
- **Desligar:** `./svc.sh stop`. Para remover: `./svc.sh uninstall` e depois
  `./config.sh remove --token <TOKEN>` (token da mesma página do GitHub).
