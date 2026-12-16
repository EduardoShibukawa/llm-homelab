# <FATIA> — <título curto da fatia>

> Template de spec de worker. Copie para `docs/tasks/_worker_specs/<FATIA>.md` e
> preencha. Seções marcadas com `<!-- remover -->` podem ser apagadas.
> Derive do que funcionou nas fatias IDXg…IDXk e da trilha T-ARQ.

## Contexto

<!-- O que já existe, em uma ou duas frases. Cite o arquivo e a linha. -->

## Objetivo

<!-- Uma frase. O que passa a ser verdade depois desta fatia. -->

## Escopo

**Incluído:**

- <!-- arquivo/função/constante concretos; cite caminho:linha -->

**Fora do escopo:**

- <!-- o que explicitamente NÃO entra;cite a spec/ADR que manda não mexer -->

## Regras e invariantes

<!-- As regras que a fatia precisa respeitar, com a fonte de cada uma:
     ADR, preâmbulo comum, convenção de referência. Ex.: "Nenhuma mudança de
     algoritmo ou limiar (ARQ-COMMON regra 1)". -->

## Critérios de aceitação

<!-- O que o juiz vai checar. Cada critério precisa ser verificável por comando
     ou por leitura de arquivo. -->

| # | Critério | Como verificar |
|---|---|---|
| 1 | <!-- ... --> | <!-- comando ou arquivo:linha --> |

## Gates

<!-- Marque os gates que se aplicam (ARQ-COMMON). Remova os que não. -->

- **G-doc** — <!-- o que confere -->
- **G-build** — `cd engine && cargo test --workspace --release` → 0 falhas
- **G-ident** — <!-- hash / saída greedy esperada -->
- **G-pack** — <!-- quais gates de paridade -->
- **G-perf** — <!-- protocolo de A/B -->

## Ratchet

- `python3 docs/tasks/_runner/ratchet.py check` sem regressão nova.
- **Não** editar `docs/benchmarks/ratchet.json`.

## Entrega

- Relatório em `docs/tasks/_worker_reports/<FATIA>.md`: arquivos alterados,
  comandos com trechos de saída, gates, desvios, pendências.
- Depois, `worker_done` com resumo de 5–10 linhas.

<!-- remover
## Checklist do worker

- [ ] Li o preâmbulo comum e os docs listados em "Leia antes".
- [ ] conferi `ollama ps` / `pmset -g batt` antes de qualquer medição.
- [ ] Editei **só** os arquivos da spec.
- [ ] Sem commit, reset, checkout, stash, clean nem `cargo clean`.
- [ ] Se achei bug: registrei no relatório e **não** corrigi na mesma fatia.
- [ ] Citações de código conferidas no HEAD, com `arquivo:linha`.
-->
