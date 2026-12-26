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
3. Run the page's `./config.sh` with the runner name and the `llmh-gpu` label:

   ```
   ./config.sh --url https://github.com/EduardoShibukawa/llm-homelab --token <TOKEN FROM THE PAGE> --name llmh-m3max --labels llmh-gpu
   ```

   `--name llmh-m3max` is the name of the runner already registered, so the runner name
   does not repeat the Mac's name (the `Machine name` line still shows it; owner exception
   in `docs/INTENT.md`). Accept the default work folder. The `self-hosted`, `macOS` and
   `ARM64` labels are added on their own.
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
aqui e faz checkout do `agent-harness` (público). É a mesma fila: um job por vez no runner
`llmh-gpu`, atrás dos jobs de engine e de bench. Este é o único lugar com estas regras; o
workflow e o `intents/EXECUTOR.md` do agent-harness apontam para cá.

- **Disparo:** só manual (`workflow_dispatch`), por quem tem escrita neste repo. Aceita só
  nome de branch do `agent-harness`, conferido com `git ls-remote` (nada de SHA ou
  `pull/...`), então código de fork não roda no Mac. Essa validação não protege contra quem
  tem escrita, porque o dispatch roda o YAML do branch escolhido: a fronteira real é quem
  tem escrita aqui e no agent-harness (o owner e as sessões de Claude).
- **Sem clique por execução (decisão do owner, 2026-12-22):** os jobs rodam sem aprovação
  humana a cada disparo; o gate humano é a aprovação da SPEC (`intents/`).
- **Token:** o checkout usa o `GITHUB_TOKEN` do run, só leitura (`contents: read`) e não
  persistido (`persist-credentials: false`); o código do agent-harness não recebe token nem
  secret.
- **O que roda no Mac:** `cargo build` do `hkit` (baixa crates e roda `build.rs` das
  dependências), `hkit verify`/`hkit doctor`, e no dogfood `mix deps.get` (baixa pacotes
  Hex), `mix workshop.goal` e o verificador do goal, que rodam o código do branch e o que o
  modelo escrever, como o usuário do runner, com acesso à home e a `127.0.0.1`. O job não
  instala ferramenta (só acrescenta ao PATH o que já existe e roda o mise sem instalar);
  como no workflow de engine, o `rustup` pode baixar o toolchain fixado no repo.
- **verify / doctor:** espera o Mac livre (`machine_state.sh pre`) e roda sob o lock de GPU.
  O `hkit` é compilado do branch em `~/.cache/ah-mac-runner/target`.
- **dogfood:** `mix workshop.goal` numa worktree descartável, com modelo `local/<modelo>` no
  `serve` do llm-homelab. Se um `serve` saudável já responde em `127.0.0.1:8000`, o job usa
  esse, sem pegar o lock (o lock é do `serve`), e divide o servidor com quem estiver usando,
  inclusive o pi. Se não houver, espera o Mac livre, sobe um sob o lock e derruba só esse.
  **O job nunca sobe um segundo servidor.**
- **Resultado:** artefato `ah-mac-<job>-<label>-<run>` (logs com a home trocada por `~`,
  `result.json`; no dogfood também `goal.json`, `worker_result.json` e `dogfood.patch`), o
  resumo do job e uma linha `AH_MAC_RESULT {json}` no log e como aviso do job. No dogfood, o
  log traz também `AH_WORKER_RESULT {json}` e o patch em base64 entre `AH_PATCH_BEGIN` e
  `AH_PATCH_END`. A sessão na nuvem lê o aviso e o log pela API, porque não consegue baixar
  o zip do artefato.
- **Public:** the repo is public, so Actions logs and artifacts can be read by any GitHub
  account. Every Mac job starts with a step that masks `$HOME` (`::add-mask::`), so the home
  path shows as `***` in the rest of its log; artifacts replace it with `~`. Lines the runner
  prints before the first step, such as `Machine name` (owner exception in `docs/INTENT.md`),
  are not masked.
- **Ordem:** o workflow só pode ser disparado depois de estar no `main`, e o script que ele
  chama (`scripts/mac_runner_job.ts`) precisa estar no branch do agent-harness escolhido.

## Light runner (`mac-light`) for short macOS jobs

GitHub-hosted macOS often has no free machine, so short macOS jobs wait or get
cancelled. They can run on a second runner on the same Mac, labelled `mac-light`.
The `llmh-gpu` runner stays alone, one job at a time: two benches at once skew the
numbers and fight for memory.

- **One light runner per repo:** a personal account cannot share a runner between
  repos, so there are two instances, one registered in `llm-homelab` and one in
  `agent-harness`, each in its own folder. The folder name must start with
  `actions-runner-light` (the bench guard below finds the light jobs by it):
  `~/actions-runner-light-llmh` and `~/actions-runner-light-ah`, with
  `--name llmh-m3max-light` / `ah-m3max-light`, so the runner name does not repeat the Mac's
  name (the `Machine name` line still shows it; owner exception in `docs/INTENT.md`).
- **Jobs:** agent-harness `ci.yml` > `sandbox-real` (Seatbelt suite) and this repo's
  `engine.yml` > `clippy (macOS)` (#3, #28). Never a GPU test, a bench or anything that takes
  `/tmp/llmh-pack.lock`; those keep `llmh-gpu`.
- **Before the switch:** check that Settings > Actions > General says "Require approval for
  all external contributors" in both repos. The `runs-on` guards only route jobs; a fork PR
  can edit them, so that setting is what keeps fork code off the Mac.
- **Switch:** each repo reads the Actions variable `MAC_LIGHT_RUNNER`. `self` sends the
  jobs to `mac-light`; unset (or any other value) keeps them on hosted macOS, as
  before. Delete the variable to go back.
- **Forks:** only pushes, merge-queue runs and PRs from a branch of the same repo opened
  by `EduardoShibukawa` or `claude[bot]` use the Mac (same rule as `engine-mac-gpu.yml`);
  fork PRs stay on hosted macOS. As for `llmh-gpu`, the lock that holds even against a
  fork that edits the YAML is "Require approval for all external contributors" in
  Settings > Actions > General, in both repos.
- **Nothing is installed:** the jobs use the toolchains already on the Mac (mise shims,
  `~/.cargo/bin`) with mise auto-install off; `rustup` may download the toolchain pinned
  in the repo. Clippy keeps its build in `~/.cache/llmh-light-runner/target`.
- **Bench guard:** the bench (`llmh-bench.yml`) runs `machine_state.sh pre` again right
  before measuring, with `LLMH_CI_WAIT_LIGHT=1`, which also waits while a light runner
  has a job (a `Runner.Worker` under `~/actions-runner-light*`). A light job that starts
  while a bench script runs (`pgrep -f 'bench_[a-z0-9_]+[.]py|decode_bench'`, which also
  catches benches started by hand) waits up to 60 min and then fails; re-run it after the
  bench. Why: decode is bound by the 400 GB/s memory bandwidth that CPU and GPU share
  (`docs/reference/metal-msl-apple-silicon-perf.md`), the GPU clock alone moves the
  verify time by 10-17% (`docs/benchmarks/2026-12-16-idxl-gpu-variance.md`), and the
  M2b runs already start with 2.5-4.9 GB of swap. GPU tests, verify/doctor and a `serve`
  are not measurements, so light jobs run next to them.
- **Install (per repo):** Settings > Actions > Runners > New self-hosted runner >
  macOS, ARM64; run the Download commands in the folder above, then
  `./config.sh --url <repo URL> --token <TOKEN> --name <name above> --labels mac-light`,
  `./svc.sh install` and `./svc.sh start`. Then set `MAC_LIGHT_RUNNER=self` in that
  repo (Settings > Secrets and variables > Actions > Variables). Remove the same way as
  the GPU runner.
