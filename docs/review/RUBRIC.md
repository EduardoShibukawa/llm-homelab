---
id: REVIEW-RUBRIC
title: "Rubrica de revisão — auditoria do repositório e revisão de PR (versão 2)"
type: reference
status: proposed
layer: "Layer 7 - Reviews, Audits & Model Validations"
updated: 2026-12-22
---

# Rubrica de revisão — llm-homelab (versão 2)

Uma rubrica para dois usos, com os mesmos IDs nos dois repositórios (`agent-harness` e
`llm-homelab`) para comparar rodadas:

- **Parte A — auditoria do repositório** (diária): as seis dimensões e os 30 critérios da
  versão 1, usada na auditoria de 2026-12-22 (`docs/reviews/2026-12-22-repo-audit.md`, no PR #1).
  A versão 2 não muda os critérios; acrescenta a referência de cada um.
- **Parte B — revisão de PR**: o que um revisor olha num diff, com perguntas explícitas
  sobre o que dá para apagar, abstração sem uso e duplicação.

A rubrica **não substitui** os gates que já existem neste repo. Ela é a camada que vira
comentário legível no PR. A seção 6 diz o que veio de cada fonte local, o que é novo e o
que sugiro mudar.

## 1. Regras de pontuação

1. Cada critério recebe **0** (ausente ou violado), **1** (parcial) ou **2** (atende), ou
   **N/A** com o motivo numa linha.
2. Nota da dimensão = pontos ÷ (2 × critérios aplicáveis) × 10, arredondada para inteiro.
   Na Parte A, com os 5 critérios aplicáveis, é a soma (igual à versão 1).
3. **Toda nota cita o ID do critério e a evidência**: `arquivo:linha`, comando com
   resultado, ou link. Critério sem evidência conta 0 e fica marcado `sem evidência`,
   (mesma regra `UNKNOWN = 0` do validator rubric do `agent-harness`).
   Motivo externo: juízes LLM têm viés de posição, de verbosidade e de favorecer texto
   parecido com o próprio ([Zheng et al., NeurIPS 2023](https://arxiv.org/abs/2306.05685));
   exigir evidência citável reduz a nota "por impressão".
4. **O revisor declara quem é.** O ideal é contexto limpo e outra família de modelo
   (mesma regra do validator rubric do `agent-harness`).
   Quando o revisor é da mesma família do autor, o comentário diz isso.
5. **Determinístico primeiro.** O que `fmt`, clippy, os testes de lib, os gates de
   paridade ou o ratchet já cobrem não vira comentário de estilo; o revisor só cita o
   resultado do check ([Google, What to look for in a code review](https://google.github.io/eng-practices/review/reviewer/looking-for.html), seção Style).
6. Notas valem para o SHA revisado. PR que muda depois da revisão volta a ser revisado.

## 2. Parte A — auditoria do repositório

Os critérios são os da versão 1. A coluna "2 quando" diz o que é atender; "Base" é a
referência. Onde não achei fonte externa sólida, a célula diz isso e o critério fica
como regra local.

### 2.1 Arquitetura

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| A1 | Fronteiras documentadas | `ARCHITECTURE.md` e ADRs descrevem módulos, dependências e o que é proibido | [Nygard, Documenting Architecture Decisions (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) |
| A2 | Código respeita as fronteiras | Camadas do ADR 006 respeitadas; `model` é o oráculo e não depende de Metal | [Functional Core, Imperative Shell (Destroy All Software)](https://www.destroyallsoftware.com/screencasts/catalog/functional-core-imperative-shell); local: [ADR 006](../ADRs/006-engine-layered-runtime.md), [avaliação de fatias verticais](../reference/architecture-vertical-slices.md) (não se aplica ao engine) |
| A3 | Modularidade e acoplamento | Módulos profundos: interface pequena, implementação rica; sem pass-through | [Ousterhout, CS190 Modular Design](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign) |
| A4 | Mapa bate com a árvore | Todo diretório e módulo citado existe, e o que existe está no mapa | [AGENTS.md](https://agents.md/) (agentes leem o mapa como verdade); local: [`engine/ARCHITECTURE.md`](../../engine/ARCHITECTURE.md) |
| A5 | Decisões registradas e reversíveis | ADR com status; decisão trocada fica `superseded` com link | [Nygard (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) |

### 2.2 Código

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| C1 | Format e lint limpos | `cargo fmt --check` e clippy sem aviso; `bunx tsc --noEmit` na UI | [Rust Style Guide](https://doc.rust-lang.org/style-guide), [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/checklist.html); local: `CONTRIBUTING.md` §2, skill `llmh-pr-verify` (0 avisos) |
| C2 | Disciplina de erro e segurança | Erro propagado com contexto; sem `unwrap`/pânico fora de teste; sem erro como controle de fluxo | [Rust Book, Recoverable Errors](https://doc.rust-lang.org/book/ch09-02-recoverable-errors-with-result.html), [Rust API Guidelines (Dependability, Documentation)](https://rust-lang.github.io/api-guidelines/checklist.html) |
| C3 | Orçamento de tamanho respeitado | Existe um teto por arquivo e ele é respeitado | Sem fonte externa para um número, e este repo ainda não tem teto (a auditoria de 2026-12-22 sugeriu 1.000 linhas em `src/`). Profundidade, não tamanho, é o critério de [Ousterhout](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign) |
| C4 | Higiene | Sem código morto, órfão ou artefato versionado | [Google TotT, Eliminate YAGNI Smells (2017)](https://testing.googleblog.com/2017/08/code-health-eliminate-yagni-smells.html), [DORA, Code maintainability](https://dora.dev/devops-capabilities/technical/code-maintainability/) (mede código duplicado e sem uso) |
| C5 | Consistência | Mesmos padrões no repo todo | [PEP 8, "A Foolish Consistency"](https://peps.python.org/pep-0008/), [Rust Style Guide (motivação)](https://doc.rust-lang.org/style-guide) |

### 2.3 Testes

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| T1 | Volume e cobertura de stacks | Cada stack com código tem suíte que roda | Sem fonte externa sólida para "volume"; a profundidade fica no T5 |
| T2 | Verde numa máquina limpa | Suíte passa num checkout novo com os comandos declarados | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/) (build automático e repetível), [pytest, Good Integration Practices](https://docs.pytest.org/goodpractices.html) |
| T3 | Determinismo e isolamento | Mesmo resultado em série e em paralelo; sem rede ou relógio real | [Google, Flaky Tests (Micco, 2016)](https://testing.googleblog.com/2016/05/flaky-tests-at-google-and-how-we.html) |
| T4 | Gates no CI e bloqueio de merge | CI roda em todo PR e o merge espera o verde | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/) (consertar o build quebrado antes de tudo) |
| T5 | Profundidade | Testes de comportamento público, negativos e de mutação | [Google TotT, Test Behavior Not Implementation (2013)](https://testing.googleblog.com/2013/08/testing-on-toilet-test-behavior-not.html), [Change-Detector Tests (2015)](https://testing.googleblog.com/2015/01/testing-on-toilet-change-detector-tests.html), [Petrović et al., mutation testing no Google](https://arxiv.org/abs/2103.07189v1) |

### 2.4 Visão

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| V1 | Norte e métricas | O intent do owner ([`docs/INTENT.md`](../INTENT.md)) diz o objetivo e como medir, e os docs de visão batem com ele | [Scrum Guide 2020, Product Goal](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf); local: [`docs/INTENT.md`](../INTENT.md), a referência de visão desta rubrica |
| V2 | Marcos com critério de saída | Cada marco tem "pronto quando" verificável | [Scrum Guide 2020, Definition of Done](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf) |
| V3 | Fonte única sem contradição | O status de cada item mora num lugar só | Sem fonte externa sólida; o mais próximo é "confiabilidade" em [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/). Regra local |
| V4 | Status honesto | O que diz "feito" tem evidência (gate, ratchet, bench) | Sem fonte externa sólida. Regra local |
| V5 | Foco e estabilidade | Pouca coisa em andamento ao mesmo tempo; marco fecha antes do próximo abrir | Fonte parcial: [DORA, Working in small batches](https://dora.dev/capabilities/working-in-small-batches/) |

### 2.5 Docs

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| D1 | Índice e entrada | Uma porta de entrada que acha qualquer doc | [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/) (findability) |
| D2 | Links e caminhos resolvem | 0 link relativo quebrado | Mesmo link acima (reliability); a checagem é mecânica |
| D3 | Docs batem com o código | Sem doc que descreve código que não existe mais | [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/) ("actively created and maintained") |
| D4 | Onboarding humano | Uma pessoa nova sobe o projeto só com o README | [Diátaxis](https://diataxis.fr/) (tutorial e how-to) |
| D5 | Volume e navegação | Cada doc tem um tipo claro; nada duplicado | [Diátaxis](https://diataxis.fr/) (tutorial, how-to, referência, explicação); local: camadas OKF do [`docs/README.md`](../README.md) |

### 2.6 AI quality/readiness

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| R1 | Instruções de agente na raiz, curtas | `AGENTS.md` curto, com comandos, regras e mapa | [AGENTS.md](https://agents.md/), [Claude Code best practices ("Keep CLAUDE.md short")](https://code.claude.com/docs/en/best-practices) |
| R2 | Build e teste claros e rodáveis | Um comando de check que o agente roda sozinho e que dá pass/fail | [Claude Code best practices ("Give Claude a check to run")](https://code.claude.com/docs/en/best-practices), [SWE-agent (Yang et al.)](https://arxiv.org/abs/2405.15793v3) |
| R3 | Guardrails automáticos com feedback | Hooks e gates que bloqueiam e explicam; ação de risco exige humano | [Anthropic, Building effective agents (poka-yoke)](https://www.anthropic.com/research/building-effective-agents), [OWASP LLM06 Excessive Agency](https://genai.owasp.org/llmrisk/llm06:2025-excessive-agency/) |
| R4 | Skills, templates e specs para agentes | Contexto sob demanda, não tudo no prompt | [Anthropic, Effective context engineering (2025)](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents) |
| R5 | Custo de contexto e veracidade | Docs que o agente lê são curtos e verdadeiros | [Effective context engineering](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents) (context rot), [Liu et al., Lost in the Middle (TACL)](https://arxiv.org/abs/2307.03172v3) |

## 3. Parte B — revisão de PR

### 3.1 Área tocada (antes das notas)

O comentário diz se o PR toca uma destas áreas: kernels e paridade
(`engine/crates/gpu/kernels/**`, `gpu/src/k_*`, `gpu/src/harness.rs`), oráculo
(`engine/crates/model/**`), ratchet (`docs/benchmarks/ratchet.json`), CI (`.github/**`) e
instruções de agente (`AGENTS.md`, `CLAUDE.md`, `.claude/**`). A área define a profundidade
da revisão e os gates que o revisor cobra (seção 7). Quem entra sem o owner é o
[`docs/INTENT.md`](../INTENT.md) que diz (seção Merge): desde 2026-12-22, PR aberto por
Claude, revisado com esta rubrica e sem veredito "Bloqueado".

### 3.2 Critérios

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| **Escopo** | | | |
| E1 | Uma mudança autocontida | O PR faz uma coisa; refatoração separada de feature | [Google, Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html) |
| E2 | Descrição bate com o diff | Before/after e "how" dizem o que o diff faz, nem mais nem menos | Mesma fonte; local: modelo de descrição do repo |
| E3 | Tamanho revisável | Cabe numa leitura; mudança mecânica grande vem em PR próprio | [Google, Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html) (~100 linhas ok, ~1000 grande demais) |
| E4 | Alinhado ao intent | O PR serve a uma prioridade do intent ([`docs/INTENT.md`](../INTENT.md)) ou diz por que não | Local: [`docs/INTENT.md`](../INTENT.md). Sem fonte externa: é a regra do owner |
| **Arquitetura** | | | |
| PA1 | Respeita as fronteiras locais | Nada viola o ADR 006, o `engine/ARCHITECTURE.md` ou a separação oráculo/Metal | Base de A1–A2 |
| PA2 | Mudança de fronteira registrada | Nova dependência, crate, backend ou contrato de API vem com ADR ou spec | [Nygard (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions); local: `docs/ADRs/` |
| PA3 | Conflito com outros PRs abertos | Diz em que PRs encosta e em que ordem entram | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/) (integrar cedo, branches curtas) |
| **Design e padrões** | | | |
| PD1 | Módulo mais profundo, não mais raso | Sem wrapper que só repassa; interface menor que a implementação | [Ousterhout](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign); local: checklist do [`anti-slop-and-architecture-references.md`](../reference/anti-slop-and-architecture-references.md) §4 ("Deep Abstraction") |
| PD2 | Decisão pura, efeito na borda | Política e plano testáveis sem GPU; entrada validada na fronteira | [Functional Core, Imperative Shell](https://www.destroyallsoftware.com/screencasts/catalog/functional-core-imperative-shell); local: §4 "Parse Boundaries" |
| PD3 | Erros explícitos | Sem fallback silencioso, erro engolido ou string como erro de controle | [Rust Book cap. 9](https://doc.rust-lang.org/book/ch09-02-recoverable-errors-with-result.html), [Rust API Guidelines (Dependability)](https://rust-lang.github.io/api-guidelines/checklist.html) |
| PD4 | Idioma da linguagem e do hardware | Rust idiomático; `unsafe` com `// SAFETY:`; hot path sem alocação | [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/checklist.html); local: §4 "Zero-Alloc Hot Loop", "FFI Safety", [`rust-perf-conventions.md`](../reference/rust-perf-conventions.md) |
| **Testes** | | | |
| PT1 | Testa comportamento público | Nenhum teste espelha a implementação | [TotT 2013](https://testing.googleblog.com/2013/08/testing-on-toilet-test-behavior-not.html), [TotT 2015](https://testing.googleblog.com/2015/01/testing-on-toilet-change-detector-tests.html) |
| PT2 | Falharia se o código quebrasse | Inverter o ramo principal quebra um teste | [Google, What to look for](https://google.github.io/eng-practices/review/reviewer/looking-for.html) ("Will the tests actually fail when the code is broken?"), [Petrović et al.](https://arxiv.org/abs/2103.07189v1) |
| PT3 | Nada enfraquecido | Nenhum teste apagado, pulado ou com limite de paridade afrouxado | Local: `CONTRIBUTING.md` §2.1 ("do not relax thresholds"), skill `llmh-pr-verify` |
| PT4 | Evidência no SHA revisado | CI verde, ou o gate rodado com `--ignored` e o pack, no SHA do comentário | [DORA, Continuous integration](https://dora.dev/capabilities/continuous-integration/); local: `CONTRIBUTING.md` §2 |
| **Anti-slop e subtração** | | | |
| PS1 | Dá para apagar código ou doc? | O revisor procurou e não achou nada a apagar, ou o PR já apaga | [Fowler, Yagni](https://www.martinfowler.com/bliki/Yagni.html), [TotT, YAGNI Smells](https://testing.googleblog.com/2017/08/code-health-eliminate-yagni-smells.html); local: skill `llmh-pr-verify` ("remove truly dead ... helpers") |
| PS2 | Abstração sem uso? | Nenhuma trait, interface ou helper com um só chamador | [TotT, YAGNI Smells](https://testing.googleblog.com/2017/08/code-health-eliminate-yagni-smells.html) (classe base com uma subclasse); local: §4 "Deep Abstraction" |
| PS3 | Duplica algo que existe? | Reusa o kernel, helper ou doc canônico (uma fonte MSL por kernel) | [DORA, Code maintainability](https://dora.dev/devops-capabilities/technical/code-maintainability/); local: [`kernel-conventions.md`](../reference/kernel-conventions.md) |
| PS4 | Supressão ou mascaramento? | Nenhum `#[allow]`, `#[ignore]` ou `--skip` novo sem motivo aceito | Local: skill `llmh-pr-verify` ("Never mask warnings or failures") |
| PS5 | Prosa e comentário sem ruído | Comentário diz por quê; sem banner, narração ou "atualização" colada em doc velho | [Google, What to look for](https://google.github.io/eng-practices/review/reviewer/looking-for.html) (Comments) |
| **Segurança** | | | |
| SG1 | Sem segredo nem dado de infraestrutura | Nenhuma chave, token ou senha no diff, no histórico do branch ou no log dos jobs; nenhum IP (privado ou público), hostname ou porta de máquina real do homelab; `localhost` e `127.0.0.1` com porta não contam. Achado vale 0 e bloqueia, com a orientação de revogar o segredo primeiro | [OWASP, Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html) (§8.1 detectar antes do commit; §9.2 revogar o exposto), [GitHub, Removing sensitive data](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) (revogar primeiro; clones e forks guardam a cópia), [CWE-200](https://cwe.mitre.org/data/definitions/200.html) (configuração de rede é informação sensível), [GitHub Actions, Secure use](https://docs.github.com/en/actions/reference/security/secure-use) (`::add-mask::` para valor sensível que não é secret); local: regra do owner no [intent](../INTENT.md) |
| **Docs** | | | |
| PDo1 | Docs que o PR torna falsos foram corrigidos | README, mapa, índice e specs batem com o diff | [DORA, Documentation quality](https://dora.dev/capabilities/documentation-quality/) |
| PDo2 | Doc novo tem lugar e tipo | Está no índice e tem um tipo (Diátaxis) | [Diátaxis](https://diataxis.fr/) |
| **Agentes** | | | |
| PAI1 | Instrução de agente curta e verdadeira | `AGENTS.md`, skills e briefs continuam curtos e certos | [AGENTS.md](https://agents.md/), [Claude Code best practices](https://code.claude.com/docs/en/best-practices) |
| PAI2 | Não amplia agência sem gate | Ferramenta, permissão ou ação automática nova tem gate e aprovação humana onde há risco | [OWASP LLM06](https://genai.owasp.org/llmrisk/llm06:2025-excessive-agency/), [OWASP LLM01](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) |
| PAI3 | Afirmação com evidência | Todo "passa", "verificado" ou número cita comando, gate ou JSON de bench | Sem fonte externa; mesma regra do validator rubric do `agent-harness` |

### 3.3 Perguntas obrigatórias de subtração

O comentário responde as quatro, mesmo quando a resposta é "não achei":

1. Que código, teste ou doc este PR permite apagar, e não apagou?
2. Há abstração, flag, parâmetro ou trait com um só uso?
3. Isto duplica algo que já existe no repo? Onde?
4. Que refatoração deixaria o módulo mais profundo, e ela cabe neste PR ou num próximo?

Motivo: agentes de código encontram poucas oportunidades de refatoração sem orientação
(15,6% com prompt genérico, 86,7% com o tipo de refatoração indicado) e parte das
refatorações sugeridas muda comportamento
([Liu et al., 2024](https://arxiv.org/html/2411.04444v1)). Em projetos que adotaram um
editor com IA, avisos de análise estática e complexidade subiram de forma persistente
([He et al., MSR 2026](https://arxiv.org/abs/2511.04427)). Perguntar sempre é a forma
barata de compensar.

### 3.4 Nota geral e veredito

- **Nota geral** = média das dimensões aplicáveis, com uma casa decimal.
- **Bloqueado**, qualquer que seja a nota: PT3 = 0; PS4 = 0; SG1 = 0 (segredo ou dado de
  infraestrutura no diff, no histórico ou no log); CI vermelho
  causado pelo PR.
- Repo sem CI: PT4 vale pelo comando que o revisor ou o autor rodou, citado.
- **Pronto para merge**: nota geral ≥ 8, nenhuma dimensão abaixo de 6, CI verde no SHA (ou
  vermelho só por falha que já existe na base, com o teste citado), e
  o intent permite o caminho de merge pedido.
- **Ajustar antes**: o resto.

Correção de refatoração feita por agente só entra com teste que prova o comportamento
igual (mesmo motivo de [Liu et al.](https://arxiv.org/html/2411.04444v1)).

## 4. Formato do comentário no PR

```markdown
## Revisão — rubrica v2 — <veredito>

SHA revisado `<sha>` · área tocada `<3.1>` · revisor `<quem; mesma família do autor?>`
Nota geral **<x.x>** · CI `<estado no SHA>`

| Dimensão | Nota | Motivo (critério e evidência) |
|---|---|---|
| Escopo | n | E1=2 …; E3=1 … `arquivo:linha` |
| … | | |

### O que dá para apagar ou simplificar
1. … (PS1–PS3, com caminho)

### Sugestões de refatoração e design
1. … (PD/PA, com motivo)

### Riscos e conflitos com outros PRs
- …

### Fixes e decisões
- Nesta revisão: nenhum. Quando houver: o fix, o porquê e o critério.

Registro: `docs/reviews/<data>-pr-<n>.md`
```

## 5. Registro em `docs/reviews/`

O mesmo texto do comentário vai para `docs/reviews/AAAA-MM-DD-pr-<n>.md`, a pasta de
revisões que o repo já usa, com frontmatter
`pr`, `sha`, `rubric_version`, `nota_geral` e `veredito`. Uma nova rodada do mesmo PR vira
um arquivo novo com outra data, para o histórico ficar no git.

## 6. Alinhamento com o que já existe

### 6.1 O que veio do repo

| Fonte local | Como entra aqui |
|---|---|
| `CONTRIBUTING.md` §2 (paridade, bench, quality gate, lock de GPU, ratchet) | PT3, PT4 e a seção 7 citam esses gates; a rubrica não os repete |
| [`anti-slop-and-architecture-references.md`](../reference/anti-slop-and-architecture-references.md) §4 | O checklist de 7 linhas vira PD1, PD2, PD4 e PS2 |
| [ADR 006](../ADRs/006-engine-layered-runtime.md) e [`architecture-vertical-slices.md`](../reference/architecture-vertical-slices.md) | A2 e PA1 julgam pelas camadas; fatia vertical não é critério para o engine, ao contrário do `agent-harness` |
| [`numeric-conventions.md`](../reference/numeric-conventions.md), [`kernel-conventions.md`](../reference/kernel-conventions.md), `gpu/src/harness.rs` | Tiers T0/T1/T2 e uma fonte MSL por kernel (L1, PS3) |
| Skill `llmh-pr-verify` | PS4 (não mascarar), C1 (0 avisos), PS1 (apagar o morto) |
| Auditoria de 2026-12-22 (rubrica v1, PR #1) | Parte A inteira, com os mesmos IDs |
| `AGENTS.md` da raiz (PR #2, ainda aberto) | R1 e PAI1 passam a ter alvo quando ele entrar |

### 6.2 O que é novo

- [`docs/INTENT.md`](../INTENT.md) como referência de visão (V1) e de alinhamento de PR (E4).
- A referência externa de cada critério (seções 2, 3 e 7).
- A Parte B como lista única de critérios de PR, com as quatro perguntas de subtração.
- O formato do comentário e o registro em `docs/reviews/`.

### 6.3 O que sugiro mudar no que existe

1. **Pasta.** Os registros de cada PR ficam em `docs/reviews/`, com as validações e a
   auditoria. Só esta rubrica fica em `docs/review/`, o caminho que as rotinas leem, igual
   ao `agent-harness`.
2. **Referências sem link.** O
   [`anti-slop-and-architecture-references.md`](../reference/anti-slop-and-architecture-references.md)
   cita TigerStyle, Ousterhout, "Parse, Don't Validate", Horace He, vLLM e o guia de Metal
   da Apple sem link. Conferi e posso ligar dois: [Ousterhout, CS190](https://web.stanford.edu/%7Eouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign)
   e [Kwon et al., PagedAttention](https://arxiv.org/abs/2309.06180). Os outros ficam para
   conferir. Motivo: regra citada sem fonte não se verifica.
3. **Regra de `#[allow]`.** O `AGENTS.md` do PR #2 proíbe `#[allow]` "para fazer passar"; o
   PR #3 adiciona um `#[allow(clippy::reversed_empty_ranges, reason = ...)]`. Sugiro dizer
   no `AGENTS.md` se `allow` com `reason` é aceito, para a regra não depender de quem lê.
4. **Merge automático sem gate de GPU (decidido em 2026-12-22).** O owner decidiu que PR
   aberto por Claude entra sozinho depois desta revisão ([`docs/INTENT.md`](../INTENT.md)).
   O CI não roda os gates de paridade, então um PR de kernel pode entrar só com fmt,
   clippy e testes de lib. Sugiro exigir o gate do Mac citado no PR para a área "kernels e
   paridade" da seção 3.1 ([OWASP LLM06](https://genai.owasp.org/llmrisk/llm06:2025-excessive-agency/):
   aprovação humana para ação de alto impacto).
5. **CI obrigatório.** O PR #3 cria o CI, mas o merge só espera o verde se o owner ligar a
   proteção de branch. É configuração do repositório, decisão do owner.
6. **Doc velho com aviso colado.** `HANDOFF.md` e `engine/ARCHITECTURE.md` (PR #1) ganham um
   bloco "Atualização 2026-12-22" em vez de serem corrigidos. Funciona como aviso, mas é o
   padrão que PS5 e D3 pedem para evitar. Sugiro, numa rodada própria, apagar ou mover o
   `HANDOFF.md` para `docs/handoff/` e corrigir os caminhos do `ARCHITECTURE.md`.

## 7. Domínio: engine de inferência

Critérios extras quando o PR mexe em kernel, plano, scheduler, cache ou quantização:

| ID | Critério | 2 quando | Base |
|---|---|---|---|
| L1 | Paridade contra o oráculo | Gate do tier certo (T0/T1/T2) rodou com `--ignored` e o pack; limite não mudou | Local: `CONTRIBUTING.md` §2.1, `numeric-conventions.md` |
| L2 | Especulação preserva a saída | Verify/MTP mantém o resultado do decode normal (gates de identidade) | [Leviathan et al., Speculative Decoding](https://arxiv.org/abs/2211.17192v2) (mesma distribuição, saída idêntica) |
| L3 | Determinismo sob batch | O resultado de uma requisição não muda com o tamanho do batch, ou a diferença está medida e aceita | [Thinking Machines, Defeating Nondeterminism in LLM Inference (2025)](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (batch invariance) |
| L4 | Perda medida além da acurácia | Mudança com perda passa pelo KL/top1 do `quality_gate.py` | [Dutta et al., Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141) (KL e flips); local: `CONTRIBUTING.md` §2.3 |
| L5 | Benchmark sem viés de montagem | Antes e depois na mesma sessão, lock, tomada, repetições | [Mytkowicz et al., ASPLOS 2009](https://sape.inf.usi.ch/publications/asplos09); local: `CONTRIBUTING.md` §2.2 e §2.4 |
| L6 | Cache e scheduling comparados ao estado da arte | Desenho de KV e de admissão cita a referência que segue ou de que diverge | [Kwon et al., PagedAttention (SOSP 2023)](https://arxiv.org/abs/2309.06180), [Yu et al., Orca (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu) |

## 8. Fontes

Todas abertas em 2026-12-22. Artigos: [Zheng et al. 2023](https://arxiv.org/abs/2306.05685),
[Liu et al. 2023 (TACL)](https://arxiv.org/abs/2307.03172v3),
[Yang et al. 2024](https://arxiv.org/abs/2405.15793v3),
[Petrović et al. 2021](https://arxiv.org/abs/2103.07189v1),
[Liu et al. 2024](https://arxiv.org/html/2411.04444v1),
[He et al. 2026 (MSR)](https://arxiv.org/abs/2511.04427),
[Kwon et al. 2023](https://arxiv.org/abs/2309.06180), [Yu et al. 2022](https://www.usenix.org/conference/osdi22/presentation/yu),
[Leviathan et al.](https://arxiv.org/abs/2211.17192v2), [Dutta et al. 2024](https://arxiv.org/abs/2407.09141),
[Mytkowicz et al. 2009](https://sape.inf.usi.ch/publications/asplos09).
Guias: Google eng-practices, Google Testing Blog, DORA, Diátaxis, AGENTS.md, Rust (style
guide, API guidelines, Book), Anthropic (context engineering, building effective agents,
Claude Code best practices), OWASP GenAI, Thinking Machines, Scrum Guide 2020, Fowler
(Yagni), Nygard (ADR), Ousterhout (CS190).
