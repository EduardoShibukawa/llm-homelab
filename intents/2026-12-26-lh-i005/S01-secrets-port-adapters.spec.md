---
kind: spec
id: LH-I005-S01
title: "Ports, Doppler adapter, local vault adapter and migration"
state: approved     # draft | aligned | approved | running | blocked | done | dropped
intent: LH-I005
milestone: M1
priority: 1
author: "owner chat, 2026-12-26"
updated: 2026-12-26
depends_on: []
needs_mac: false
draft: S01-secrets-port-adapters.draft.md
approval:
  by: owner
  at: 2026-12-26T00:00:00Z
  spec_hash: d42c716d8b06bc71c6f5c6337832115ce362270ea9e99fe468e79b7413291c7c
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEDqRvjWzSprzNRPRu3BHxFy
  quote: "O Doppler tambem faria sentido, mas com alguma forma facil de migrar quando acabar o estudante neh"
pr: ""
---
# LH-I005-S01 — Ports, Doppler adapter, local vault adapter and migration

## Por que

O Doppler deveria ter um comando para migrar de x para y tambem. O dono queria gerenciar segredos atras das portas que definimos, com adaptadores: Doppler atraves do SDK oficial enquanto o plano estudantil e livre, e um vault local como caminho de saida quando o plano acaba. Um comando roda outro comando com os segredos no seu ambiente, e nao depende de qual provedor os guarda. O estudante nao pode migrar segredos automaticamente (doc: `doppler secrets download` + `doppler secrets upload`, que aceita .env/JSON/YAML; sync GitHub eo vento uma via Doppler->GitHub). O comando de migrar e nosso, entre adaptadores.

## Escopo

1. **Portas.** `SecretStore` com `names`, `get`, `load` e `SecretWriter` com `put` existem em TypeScript (Bun). O nucleo importa nenhum SDK e os testes usam um adaptador em memoria (Gate: `bun test` no pacote, 0 falhas, 0 pulados).
2. **Adaptador Doppler.** Le segredos atraves de `@dopplerhq/node-sdk` com um token de servico do keychain. A CLI e nossa (nome, comandos e flags nao copiam a CLI do Doppler; `project`, `config` e `token` vivem dentro do adaptador). `run` injeta os segredos num processo filho; nenhum valor aparece em log, artefato ou arquivo (Gate: `bun test` 0 falhas, 0 pulados; `bunx tsc --noEmit` exit 0).
3. **Adaptador vault local.** Armazena segredos em um arquivo unico cifrado sob `~/.config/llmh/`, com a chave no keychain do macOS. Passa os mesmos testes de contrato que o adaptador Doppler (Gate: `bun test` 0 falhas, 0 pulados).
4. **`migrate` comando.** Copia todo segredo de um adaptador para outro (Doppler <-> local). Rodando duas vezes deixa o destino inalterado. Nao imprime valores (Gate: `bun test` 0 falhas, 0 pulados).
5. **`doctor` comando.** Relata o provedor ativo, se o token existe e o que falta, jamais revela um valor, sai 0 so quando o provedor usavel (Gate: `bun test` 0 falhas, 0 pulados).
6. **Teste de saida.** Com o vault local segurando os segredos, `run` funciona com Doppler indisponivel, e migrar de volta para Doppler funciona da mesma forma (manual, dono).

## Critérios de pronto

- [ ] `bun test` no pacote: 0 falhas, 0 pulados.
- [ ] `bunx tsc --noEmit`: exit 0.
- [ ] `secret-scan` (gitleaks) no PR: passa.
- [ ] Uso manual do dono: `doctor` e `run` com um token de servico real, exit 0, nenhum valor impresso.

## Gates

| Gate | Comando ou job | Onde | Passa quando |
|---|---|---|---|
| Teste de contrato | `bun test` no pacote | cloud | 0 falhas, 0 pulados |
| Tipos | `bunx tsc --noEmit` | cloud | exit 0 |
| Nenhum segredo no diff ou logs | `secret-scan` (gitleaks) no PR | cloud | passa |
| Uso real do Doppler (manual, dono) | `doctor` e `run` com um token de servico real | local (dono) | exit 0, nenhum valor impresso |

## Riscos e rollback

- O DKV pode variar entre rodadas: cada rodada registra o estado inicial; se variar muito, o relatorio diz e a meta usa apenas rodadas comparaveis.
- O dono precisa criar o projeto Doppler e o token de servico, armazenar itens no keychain e instalar tudo; esses sao passos que o dono faz a mao, aprovar um SPEC nunca aprova eles.
- Segredos ficam fora do repo e fora do `git`; um arquivo local fica sob `~/.config/` com a chave fora do repo (keychain).
- A CLI nao usa scripts `.sh` (regra do dono: "nada de sh, typescript").

## Perguntas para o owner

| # | Pergunta | Bloqueante | Resposta |
|---|---|---|---|
| 1 | Onde mora o codigo das portas e adaptadores? (LH-I005 Q1) | nao | `tools/secrets/`, seu proprio pacote Bun. |
| 2 | Como o vault local guarda os segredos? (LH-I005 Q2) | nao | Arquivo cifrado em `~/.config/llmh/` + chave no keychain do macOS. |
| 3 | Qual consumidor real usa `secrets run` primeiro? (LH-I005 Q3) | nao | Nenhum forcado: o dono escolhe o primeiro uso depois do S02. |

## Aceite

Nenhum valor de segredo, caminho home, IP ou hostname aparece em logs, artefatos ou saida de comando. O repositorio e publico. Nenhuma maquina hostname, IP ou port real.

## Limite de fronteira

Nada disso afeta o engine ou a UI. Os apps continuam lendo variaveis de ambiente ordinarias.
