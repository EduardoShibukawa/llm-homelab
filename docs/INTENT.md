---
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

## Em aberto para o owner decidir aqui

1. **Prioridade entre frentes.** Hoje há specs abertos para batching e cache (`choro`), UI
   (`palco`), split do repo e backend CUDA (PR #4). Qual vem primeiro?
2. **Merge automático.** A rotina de revisar, corrigir e mergear combinada em 2026-12-22
   precisa de uma linha aqui dizendo o que pode entrar sozinho. A
   [rubrica](review/RUBRIC.md) §3.1 propõe que kernels, oráculo, ratchet, CI e instruções
   de agente sempre esperem você.
3. **O que mais você quer que toda rotina saiba antes de agir.**
