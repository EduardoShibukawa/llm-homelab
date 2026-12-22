---
id: AUDIT-2026-12-22
title: "Auditoria do repositório — llm-homelab — 2026-12-22"
date: 2026-12-22
status: report
audit:
  rubric_version: 1
  repo: EduardoShibukawa/llm-homelab
  sha_start: 0897507707109a383307d11947947220c9a3131c
  sha_audited: 507d2c9
  sha_final_check: 507d2c9
  scores:
    arquitetura: 7
    codigo: 3
    testes: 5
    visao: 7
    docs: 5
    ai_readiness: 6
---

# Auditoria do repositório — llm-homelab — 2026-12-22

Auditoria feita na nuvem (Linux), a partir do GitHub, sem acesso ao Mac nem à GPU. A
mesma rubrica foi usada no `agent-harness` (`docs/reports/2026-12-22-repo-audit.md`
naquele repo), para comparar os dois. As correções de docs deste PR estão na seção 10
e não mudam as notas.

## 1. Commits auditados

| Campo | Valor |
| --- | --- |
| SHA inicial | `0897507` (m2b: batch cap/split-k gqa, 2026-12-22 08:59 -03) |
| SHA auditado e da checagem final | `507d2c9` (e3: srpt pending admission selection, 09:11 -03) |

Durante a auditoria entraram 3 commits, todos em `engine/crates/server/src/batch_rt.rs`:
`c43bf9b` (clamp de cap e teste do erro 400 estruturado), `5df9f65` (admissão
intercalada passa a usar o prefix cache) e `507d2c9` (escolha da admissão pendente por
SRPT, +22/−12). A análise desse diff está nas seções 5 e 6.

## 2. Notas

| Dimensão | Nota | Resumo |
| --- | --- | --- |
| Arquitetura | **7** | Camadas bem desenhadas e documentadas com `arquivo:linha` (ADR 006); o oráculo CPU vazou para o caminho de produto e o mapa ficou atrás do split ARQ2. |
| Código | **3** | Formatação não confere com o toolchain fixado (154 de 229 arquivos), sem gate de lint, arquivos de 1.400–2.262 linhas e 19 MB de artefatos versionados. |
| Testes | **5** | Paridade e ratchet rigorosos, mas sem CI, e o engine só compila em macOS com GPU e pack; fora do Mac só a UI roda. |
| Visão | **7** | Metas numéricas claras (tok/s, TTFT, memória) e V1 entregue; os docs de visão são de 2026-12-10 e não cobrem a virada para `choro`/`palco`. |
| Docs | **5** | Muito conhecimento registrado, mas o README da raiz descreve outro repo, o índice `docs/README.md` parou em 2026-12-10 e o mapa do engine cita arquivos que não existem mais. |
| AI quality/readiness | **6** | Skills e specs de worker boas; falta `AGENTS.md`/`CLAUDE.md` versionado na raiz e qualquer guardrail automático. |

## 3. Método e rubrica (versão 1)

Cada dimensão tem 5 critérios de 0 a 2 pontos; a nota é a soma. Critérios: ver a
tabela da seção 3 do relatório do `agent-harness` (mesmos IDs A1–A5, C1–C5, T1–T5,
V1–V5, D1–D5, R1–R5). Repetido aqui para o relatório ficar sozinho:

| Dimensão | Critérios |
| --- | --- |
| Arquitetura | A1 fronteiras documentadas; A2 código respeita as fronteiras; A3 modularidade e acoplamento; A4 mapa bate com a árvore; A5 decisões registradas |
| Código | C1 format/lint limpos; C2 disciplina de erro e segurança; C3 orçamento de tamanho; C4 higiene (sem órfãos/artefatos); C5 consistência |
| Testes | T1 volume e stacks; T2 verde numa máquina limpa; T3 determinismo e isolamento; T4 gates no CI; T5 profundidade |
| Visão | V1 norte e métricas; V2 marcos com saída; V3 fonte única; V4 status honesto; V5 foco |
| Docs | D1 índice/entrada; D2 links resolvem; D3 docs batem com o código; D4 onboarding; D5 volume e navegação |
| AI readiness | R1 instruções na raiz; R2 build/test rodáveis; R3 guardrails automáticos; R4 skills/templates; R5 custo de contexto e veracidade |

### Comandos rodados

| Comando | Resultado |
| --- | --- |
| `cd engine && cargo test --workspace --lib --release` (toolchain 1.100.0 do `rust-toolchain.toml`) | **não compila no Linux**: `objc2` só existe para Apple |
| `cd engine && cargo fmt --all -- --check` | **falha**: diferenças em 154 de 229 arquivos `.rs` |
| `cargo clippy --workspace --all-targets --target aarch64-apple-darwin` (checagem cruzada, parcial) | 86 avisos nos crates que compilaram; parou no build C do `onig_sys` (precisa do SDK da Apple). Indicativo, não definitivo. |
| `cd ui && bun install --frozen-lockfile && bun test server src` | 59 passaram, 0 falharam |
| `cd ui && bunx tsc --noEmit -p .` | ok |
| link check de todos os `.md` (script da auditoria) | 93 links relativos, 2 quebrados |

**Não rodado:** testes do engine (lib, integração, 134 gates `#[ignore]` de GPU/pack),
`make ratchet`, `make gates-pack`, benches, Playwright e2e, e os 35 testes Python em
`docs/tasks/TASK-000-artifacts/` (dependem de dumps e do pack local).

## 4. Arquitetura — 7/10

| Critério | Pontos | Evidência |
| --- | --- | --- |
| A1 fronteiras documentadas | 2 | `engine/ARCHITECTURE.md` (camadas server → runtime → strategies → plans → blocks → kernels → backend → loader, com `arquivo:linha`); ADR 006; `docs/reference/{kernel,numeric,rust-perf}-conventions.md`. |
| A2 código respeita fronteiras | 1 | O mapa diz que `model` (oráculo CPU f64) fica "fora da cadeia" e serve "só para testes de paridade" (`engine/ARCHITECTURE.md`, seção "Camadas"; ADR 006:44). Mas `engine/crates/gpu/Cargo.toml` e `engine/crates/server/Cargo.toml` têm `model` em `[dependencies]`, e 36 arquivos de `gpu/src` usam `model::` (ex.: `gpu/src/blk_ple.rs:13`, `gpu/src/k_qmv_wide.rs:51`). O mesmo mapa também chama `model` de "fonte das constantes de shape", então a regra e o uso se contradizem. |
| A3 modularidade e acoplamento | 1 | 7 crates com direção limpa (`server → gpu → backend/loader/model`), mas o `gpu` sozinho tem 75 arquivos em `src/` e o engine soma 73,7 mil linhas de código e 48,6 mil de testes; o split ARQ2 está em andamento. |
| A4 mapa bate com a árvore | 1 | `engine/ARCHITECTURE.md` cita `gpu/src/{metal_engine,plan,prefill,spec,verify}.rs`, que viraram pastas no commit `f0507cc` (2026-12-18). Corrigido com nota de mapeamento neste PR. |
| A5 decisões registradas | 2 | 6 ADRs, 2 ASRs, 6 PRDs, emendas aprovadas em `docs/reviews/2026-12-13-emenda-*`. |

**Sugestões:**

1. **Decidir o papel do crate `model`**: separar as constantes de shape num crate pequeno (ou em `loader`) e deixar o oráculo f64 só como `dev-dependency` de `gpu`/`server`. Motivo: o binário de produção hoje linka o oráculo. Por quê: o ADR 006 promete que o oráculo não entra no caminho do produto, e mudar o oráculo sem querer muda o servidor. Onde: `engine/crates/gpu/Cargo.toml`, `engine/crates/server/Cargo.toml`, `engine/crates/model/src/`.
2. **Terminar o split do `gpu`** pelos arquivos mais longos (seção 5, C3). Por quê: arquivos de 2 mil linhas são onde workers e juízes mais erram de contexto.

## 5. Código — 3/10

| Critério | Pontos | Evidência |
| --- | --- | --- |
| C1 format/lint limpos | 0 | `cargo fmt --check` com o toolchain fixado (`engine/rust-toolchain.toml`: 1.100.0) aponta diferença em 154 de 229 arquivos (ex.: `engine/crates/backend/src/lib.rs:8`). Não há `rustfmt.toml` nem gate. Os lints do workspace (`engine/Cargo.toml`) são só `warn`, e a checagem cruzada achou 86 avisos (35 `chunks_exact` com tamanho constante, 20 `is_multiple_of` manual). |
| C2 erro e segurança | 1 | 131 blocos `unsafe {` e 102 comentários `SAFETY` (cerca de 78%); `undocumented_unsafe_blocks` é só `warn`. 355 `.unwrap()` em arquivos de `src/`. O diff `5df9f65` adiciona `.expect("checked above")` e usa a string `"__NO_CACHE__"` como erro para controle de fluxo, e o `if let Ok(...)` em seguida descarta qualquer erro real do cache sem log (`engine/crates/server/src/batch_rt.rs`, função `advance_pending_admission`). |
| C3 orçamento de tamanho | 0 | Nenhum teto definido; `gpu/src/k_attn.rs` 2.262 linhas, `k_fused.rs` 1.992, `prefill/ops.rs` 1.580, `server/src/lib.rs` 1.507, `server/src/prefix_cache.rs` 1.490; `server/src/batch_rt.rs` chegou a 1.376 com os diffs de hoje. |
| C4 higiene | 0 | `CONTRIBUTING.md` §2.6 diz que JSONs de benchmark "are not committed to the tree", mas o git tem 19 MB de artefatos (`docs/tasks/TASK-003-artifacts/compare_V5b.json` 3,4 MB, `.npy` de dumps, 68 JSONs em `docs/benchmarks/`, 30 arquivos `.json.partial` só no commit `0897507`). 296 dos 454 commits (incluindo os 4 de hoje) têm autor `Test <test@test.com>`. Um arquivo tem nome com acento e espaço de encoding (`docs/benchmarks/decode_bench_..._decode-pós-cooldown.json`). |
| C5 consistência | 2 | Convenções escritas e seguidas: tiers de paridade T0/T1/T2 (`gpu/src/harness.rs:34-94`), uma fonte MSL por kernel, nomes `k_*`/`blk_*`. |

**Por que 3:** o núcleo numérico é cuidadoso (paridade, SAFETY na maioria), mas não há
nenhum gate mecânico de forma, tamanho ou higiene, e o próprio repo descumpre a regra
de artefatos que escreveu.

**Sugestões:**

1. **Rodar `cargo fmt` uma vez e travar com `cargo fmt --check`** no `mise run check` e no CI. Motivo: 154 arquivos fora do formato do toolchain fixado. Por quê: sem isso, todo diff de worker mistura formatação com lógica e o juiz revisa ruído. Onde: `engine/`, `mise.toml` (task `check`).
2. **Tirar artefatos do git**: GitHub Releases/Actions artifacts ou Git LFS para JSON/NPY grandes, e `.gitignore` para `*.partial`. Motivo: 19 MB e crescendo a cada fatia. Por quê: clone lento, diffs ilegíveis e a regra do `CONTRIBUTING.md` §2.6 perde valor. Onde: `docs/tasks/*-artifacts/`, `docs/benchmarks/*.json*`.
3. **Corrigir a identidade dos commits** (`git config user.name/user.email` nos workers). Por quê: 65% do histórico aparece como `Test`, o que tira rastreabilidade de quem fez o quê (worker, juiz, owner).
4. **Tratar erro do prefix cache em vez de engolir** (`batch_rt.rs`, `advance_pending_admission`): um `enum` para "miss" e log/métrica para erro real. Por quê: um erro de restauração do cache hoje vira um miss silencioso e só aparece como TTFT pior.
5. **Teto de tamanho por arquivo** (ex.: 1.000 linhas em `src/`) e `undocumented_unsafe_blocks = "deny"`.

## 6. Testes — 5/10

| Critério | Pontos | Evidência |
| --- | --- | --- |
| T1 volume e stacks | 2 | 543 `#[test]` no engine (134 `#[ignore]` de GPU/pack), 59 testes bun e e2e Playwright na UI, 35 testes Python de paridade. |
| T2 verde numa máquina limpa | 0 | O engine não compila fora do macOS (`objc2`), e os gates precisam do pack de 21 GB, AC e lock da GPU. Numa máquina limpa só a UI roda (59/59). |
| T3 determinismo e isolamento | 1 | Gates serializados com `lockf` e `--test-threads=1`, `bench_guard()` aborta na bateria; não deu para medir instabilidade sem GPU. |
| T4 gates no CI | 0 | Não existe `.github/workflows/`. Os gates rodam a mão ou pelo fluxo worker/juiz; o ratchet (`make ratchet`) também é manual. |
| T5 profundidade | 2 | Paridade T0/T1/T2 contra oráculo, `proptest-regressions/`, ratchet de métricas, quality gate KL/top-1 (`scripts/quality_gate.py`), identidade de hash nos gates de MTP. |

**Diff do dia:** `c43bf9b` trouxe um teste (`budget_too_small_error_is_structured_400`);
`5df9f65` (admissão com cache) e `507d2c9` (seleção SRPT, com mais dois `.expect("non-empty")`)
mudaram a admissão sem teste novo.

**Sugestões:**

1. **CI no GitHub com runner macOS** só para o que não precisa do pack: `cargo fmt --check`, `cargo clippy`, `cargo test --workspace --lib` e `bun test` + `tsc` da UI. Motivo: hoje nada roda sozinho. Por quê: pega quebra de compilação, formatação e testes puros antes do juiz; os gates de GPU continuam locais. Onde: `.github/workflows/ci.yml` novo; o repo é privado, então os minutos de macOS contam do plano (multiplicador 10×).
2. **Testes para a admissão nova** (`5df9f65` e `507d2c9`): cache com hit total, hit parcial e erro; e a ordem SRPT com fila de prompts de tamanhos diferentes. Por quê: são caminhos novos que mudam o TTFT e a justiça entre sessões.
3. **Separar testes puros de testes de GPU** por feature ou crate (`cfg(target_os = "macos")`), para que `cargo test` de lógica (tokenizer, loader, harness_io, server sem engine) rode em Linux.

## 7. Visão — 7/10

| Critério | Pontos | Evidência |
| --- | --- | --- |
| V1 norte e métricas | 2 | `docs/vision/FINAL.md`: ≥ 130 tok/s (stretch), contexto ≥ 262K, startup < 15 s, memória; `docs/ASRs/ASR-001-performance.md`. |
| V2 marcos com saída | 2 | MVP (≥ 40 tok/s), V1 (≥ MTPLX, ε = 5%) com gate V16a PASS e tag `v1` (`HANDOFF.md`). |
| V3 fonte única | 1 | Status espalhado entre `HANDOFF.md` (2026-12-10/14), `docs/handoff/` e `docs/handoffs/` (duas pastas para a mesma coisa), `docs/vision/*` (2026-12-10) e specs de 2026-12-21. |
| V4 status honesto | 1 | Relatórios de worker e juiz registram FAIL (ex.: IDXf), o que é ótimo; mas a visão não diz em que marco o projeto está depois do V1. |
| V5 foco | 1 | O escopo cresceu de engine para dashboard (`palco`), A/B multi-stack, split de repo (`choro`), análises de agentsview; nada disso aparece em `docs/vision/`. |

**Sugestões:**

1. **Atualizar `docs/vision/` com o pós-V1**: o que é V2 (batching M2, contexto longo, `choro` open-source, `palco`) e o critério de saída. Por quê: os planos de 2026-12-21 são specs soltas sem marco.
2. **Juntar `docs/handoff/` e `docs/handoffs/`** e manter um único "estado atual" curto que aponte para o handoff mais novo.

## 8. Docs — 5/10

| Critério | Pontos | Evidência |
| --- | --- | --- |
| D1 índice/entrada | 1 | `docs/README.md` (OKF) existe, mas parou em 2026-12-10: listava 2 de 6 ADRs, com o ADR 002 como "Proposed (Spike pendente)" quando o arquivo diz `accepted`, e nenhuma das 13 specs de 2026-12-21. |
| D2 links resolvem | 2 | 93 links relativos, 2 quebrados (`docs/orca-local-models.md:238` para um script não versionado e um `[...](k)` em `docs/tasks/_worker_reports/IDXl.md`). Os docs usam mais caminhos em crase do que links. |
| D3 docs batem com o código | 0 | O README da raiz descrevia `research_notes/`, `train/`, `reports/` e `bench/REPORT.md`, que não estão no git, e não citava `engine/` nem `ui/`. `CONTRIBUTING.md:8` mandava ler um `AGENTS.md` da raiz que não está versionado. `engine/ARCHITECTURE.md` cita 5 arquivos removidos pelo ARQ2. |
| D4 onboarding | 1 | `CONTRIBUTING.md` tem um checklist de PR muito bom (paridade, A/B, ratchet, lock); faltava no README como compilar o engine, subir o servidor e a UI. |
| D5 volume e navegação | 1 | 736 arquivos em `docs/`, 499 em `docs/tasks/` (muitos artefatos); `HANDOFF.md` de 210 linhas com histórico v6–v12. |

**Sugestões:**

1. **Gerar o índice das specs/ADRs a partir do frontmatter** (o repo já usa `id`/`status`/`updated`). Por quê: o índice manual ficou 12 dias atrás.
2. **Mover artefatos para fora de `docs/`** (seção 5, C4), deixando `docs/` só com texto.
3. **Cortar o `HANDOFF.md`** para o estado atual em 30–50 linhas e mover o histórico v6–v12 para `docs/handoffs/`.

## 9. AI quality/readiness — 6/10

| Critério | Pontos | Evidência |
| --- | --- | --- |
| R1 instruções na raiz | 1 | Não há `AGENTS.md` nem `CLAUDE.md` versionados na raiz: o `.gitignore` começa com `/*` e só libera algumas pastas. Há `engine/crates/gpu/AGENTS.md` (91 linhas) e `engine/crates/server/AGENTS.md` (79). |
| R2 build/test rodáveis | 1 | Três runners para os mesmos comandos (`mise.toml`, `justfile`, `Makefile`); tudo depende de macOS + GPU + pack. A task `mise run test` usa `-- --skip ignored`, enquanto a skill `llmh-pr-verify` diz para nunca mascarar com `--skip` (o filtro pula testes cujo nome contém "ignored", não os `#[ignore]`). |
| R3 guardrails automáticos | 1 | Ratchet, juiz de outra família e checklist existem, mas nada roda sozinho (sem hooks, sem CI): o agente precisa lembrar. |
| R4 skills e templates | 2 | 4 skills em `.claude/skills/` (orchestrate, pr-verify, kernel-parity, bench); specs de worker em `docs/tasks/_worker_specs/`; relatórios de worker e juiz por fatia. |
| R5 contexto e veracidade | 1 | Docs de entrada desatualizados (D3) e `HANDOFF.md` com caminhos da máquina (`/Users/shibuka/...`, `/private/tmp/mlx-c`) fazem o agente partir de um estado velho. |

**Sugestões:**

1. **Versionar um `AGENTS.md` curto na raiz** (≤ 80 linhas) e um `CLAUDE.md` com `@AGENTS.md`, liberados no `.gitignore` (`!/AGENTS.md`, `!/CLAUDE.md`). Conteúdo: mapa das pastas, comandos de check/test, regra do lock da GPU, não comitar artefatos, ponteiro para as skills. Por quê: é o primeiro arquivo que qualquer agente lê; hoje ele só existe na máquina local, e agentes na nuvem não o veem.
2. **Um comando de verificação único** (`mise run verify`) que faça fmt + clippy + testes puros + `bun test`, e o mesmo comando no CI. Por quê: três runners e regras contraditórias (`--skip`) confundem.
3. **Corrigir `-- --skip ignored`** no `mise.toml` (provavelmente era para não rodar os `#[ignore]`, que já não rodam por padrão).

## 10. Correções de docs feitas neste PR

| Arquivo | Mudança | Motivo |
| --- | --- | --- |
| `README.md` | Seção "Estrutura" reescrita com o que está no git (`engine/`, `ui/`, `docs/`, `bench/`, `scripts/`, `.claude/skills/`, runners) e uma seção de comandos do engine e da UI; nota de que `scripts/orca-local.sh` não é versionado | A tabela antiga descrevia pastas fora do git e omitia o engine e a UI. |
| `docs/README.md` | ADRs 001–006 com o status do frontmatter de cada um; specs SPEC-003 e as 13 de 2026-12-21 na tabela §5; `updated` | O índice tinha 2 ADRs (um com status errado) e nenhuma spec recente. |
| `engine/ARCHITECTURE.md` | Nota no topo com o mapa `arquivo.rs → pasta/` do split ARQ2 (`f0507cc`) | Cinco arquivos citados não existem mais; as linhas citadas valem para o commit-base `88cb74d`. As referências não foram reescritas porque os números de linha mudaram. |
| `CONTRIBUTING.md` | O ponteiro para o `AGENTS.md` da raiz agora diz que ele não é versionado e aponta para a skill `llmh-orchestrate` e os `AGENTS.md` dos crates | O arquivo citado não existe no repo. |
| `HANDOFF.md` | Nota no topo: snapshot de 2026-12-10 a 12-14, com ponteiro para `docs/handoff/` | O arquivo é lido como estado atual e não é. |
| `docs/orca-local-models.md` | Link para `scripts/orca-local.sh` trocado por texto que diz que o script é local | Link quebrado. |

Nenhum arquivo de código, teste ou config foi alterado.

## 11. Para a rodada incremental (diária)

1. Guardar `audit.sha_audited`; rodar só se `git rev-list <sha>..origin/main` não estiver vazio.
2. Reavaliar pelos caminhos tocados: `engine/` → A*/C*/T*; `ui/` → T*/C*; `docs/` → D*/V*; `.claude/`, `mise.toml`, `justfile`, `Makefile` → R*.
3. Repetir os comandos da seção 3 e comparar: arquivos fora do `cargo fmt`, avisos do clippy cruzado, testes da UI, links quebrados, MB de artefatos versionados (`du` em `docs/tasks/*-artifacts` e `docs/benchmarks/*.json*`), commits com autor `Test`.
4. Se um runner macOS ou o Mac do owner estiver disponível, rodar também `cargo test --workspace --lib` e `make ratchet` e registrar à parte (essas notas não são comparáveis com rodadas só-Linux).
5. Novo arquivo `docs/reviews/AAAA-MM-DD-repo-audit.md` com "nota anterior → nota nova" e o motivo.

## 12. O que não foi verificado

- Compilação e testes do engine (só macOS), gates de GPU/pack, ratchet, benches e e2e Playwright.
- Desempenho real (tok/s, TTFT, memória): os números citados vêm dos docs do repo, não foram medidos aqui.
- Os 35 testes Python de paridade (dependem de dumps locais).
- O clippy cruzado parou antes de compilar todos os crates; a contagem de 86 avisos é parcial.
