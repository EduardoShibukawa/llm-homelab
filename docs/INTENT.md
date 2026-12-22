---
pause: false  # true = nenhuma rotina faz merge até o owner voltar para false
id: INTENT
title: "Intent do projeto — llm-homelab"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-22
---

# Intent do projeto — llm-homelab

> **Este arquivo é do owner.** Toda rotina, tarefa e revisão lê este arquivo antes de agir
> e segue o que está aqui. Quando um spec, uma tarefa ou um pedido contradiz o intent, quem
> está agindo para e pergunta ao owner, em vez de escolher sozinho.
>
> O conteúdo abaixo é um **ponto de partida**, montado em 2026-12-22 a partir dos docs do
> repo, para o owner ajustar. Cada linha diz de onde veio.

## Como usar

- O owner edita direto, num commit ou PR. A direção nova vale a partir do commit.
- Linhas curtas; o detalhe fica nos docs apontados.
- A rubrica de revisão ([`review/RUBRIC.md`](review/RUBRIC.md)) usa este arquivo como
  referência de visão (V1, V4) e de alinhamento de cada PR (E4).
- O owner revisa o trabalho enquanto ele anda e corrige o rumo aqui; quem está trabalhando
  relê este arquivo a cada rodada.

## Direção

- Um inference engine próprio, em Rust + Metal, para rodar o Qwen4-35B-A3B no Mac (M3 Max,
  48 GB), documentando cada decisão e aprendizado. *([PLANO_ENGINE](PLANO_ENGINE.md),
  [visão final](vision/FINAL.md))*
- Uso real: servir agentes de código locais (`pi`, `opencode`) com contexto longo e prefixo
  reaproveitado. *([plano de otimização para agente, 2026-12-21](specs/2026-12-21-coding-agent-optimization-plan.md))*
- Ideia em estudo: separar o engine num repo público, `choro`, com docs educacionais.
  *([plano do split](specs/2026-12-21-choro-repo-split-and-readme-plan.md), rascunho)*

## Prioridade agora (decisão do owner, 2026-12-22)

- **As frentes andam em paralelo:** M2b, qwen4 no Colab (backend CUDA) e dogfood do
  agent-harness no runner avançam ao mesmo tempo.
- **O M2b é a prioridade 1** ([LH-I001](../intents/2026-12-22-m2b-prod-readiness/INTENT.md)):
  ela só decide quando as frentes disputam a mesma coisa, como a fila do runner do Mac (um
  job por vez) ou o mesmo trecho do engine.
- **Se o engine não deixa trabalhar em paralelo sem conflito, é sinal de que ele precisa
  ser refatorado**, sem perder performance (medido como em "Como medimos").

## Como medimos

- Decode: ≥ MTPLX no `decode_bench` (meta firme da V1); ≥ 130 tok/s sem thinking é a meta
  esticada da visão final. *([V1](vision/V1.md), [FINAL](vision/FINAL.md))*
- Qualidade: paridade contra o oráculo CPU nos tiers T0/T1/T2; mudança com perda passa no
  KL/top1. *([`CONTRIBUTING.md`](../CONTRIBUTING.md) §2.1 e §2.3)*
- Tool-calling e grade: não inferioridade na matriz LiveBench. *(V1)*
- Promoção para padrão só com ganho medido em carga real de agente. *(`CONTRIBUTING.md` §2.2)*

## Não-objetivos e invariantes

- Paridade não se negocia; o oráculo (`model`) não é editado por fatias Metal.
  *(`CONTRIBUTING.md` §2.1, [`AGENTS.md`](../AGENTS.md))*
- O ratchet é do owner. *(`AGENTS.md`, regra 5)*
- Sem artefatos de benchmark, pesos ou dumps no git. *(`CONTRIBUTING.md` §2.6)*
- **Segredos e infraestrutura (regra do owner para qualquer repo, mesmo privado,
  2026-12-22):** nenhuma chave, token ou senha no código nem no histórico do git; nenhum
  IP (de rede privada ou pública), hostname ou porta de máquina real do homelab nos
  arquivos nem nos logs dos jobs. `localhost` e `127.0.0.1` com porta ficam de fora, porque
  não revelam nada da rede. Segredo que vazar é revogado primeiro; reescrever o histórico
  não apaga as cópias em clones e forks.
  **Exceção decidida pelo owner (2026-12-22, no chat):** o runner self-hosted grava a
  linha `Machine name` com o nome real do Mac nos logs dos jobs, que são públicos; fica
  assim. Vale só para essa linha do runner.

## Merge (decisão do owner, 2026-12-22)

- **PR aberto por Claude** (rotina ou tarefa) entra sozinho quando, no SHA atual: foi
  revisado com a [rubrica](review/RUBRIC.md), com o comentário no PR, e o veredito não é
  "Blocked" ("Bloqueado" na rubrica v2); não é rascunho; e nenhum check falha, a não ser um que também falhe no
  `main`. Vale para qualquer área do repo, kernels e paridade inclusive.
- **PR aberto pelo owner** recebe só revisão e comentário; quem mergeia é ele.
- **Pausa:** com `pause: true` no topo deste arquivo, nenhuma rotina faz merge até o owner
  voltar para `pause: false`.
- "Aberto por Claude" = commits com autoria ou coautoria de Claude e descrição com a marca
  do Claude Code (todo PR aparece com a conta do owner no GitHub).
- Os testes de lib do engine rodam no Mac pelo runner self-hosted (`engine (Mac GPU)`,
  só para PRs que mexem em `engine/**`), mas os gates de paridade com pack ainda não rodam
  no CI: um PR de kernel pode entrar sozinho sem eles. Os gates de paridade ficam para o Mac.

## Em aberto para o owner decidir aqui

1. **Ordem entre as outras frentes.** O M2b decide as disputas (seção "Prioridade agora");
   a ordem entre as demais frentes, quando disputarem algo, fica para o owner.
2. **Kernels sem gate de GPU no CI.** Pela regra acima, um PR de kernel entra sem rodar a
   paridade. Se quiser, uma linha aqui exige o gate rodado no Mac antes do merge desses PRs.
3. **O que mais você quer que toda rotina saiba antes de agir.**
