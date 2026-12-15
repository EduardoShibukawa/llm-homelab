# Vertical Slice Architecture: faz sentido no llm-homelab?

Avaliação de 2026-12-15 sobre o `engine/` (commit `8a32120`).

## O que é

A Vertical Slice Architecture (VSA), popularizada por Jimmy Bogard, organiza o código **por funcionalidade (caso de uso)**, não por camada técnica. Cada fatia junta tudo o que precisa: entrada, regra, validação, acesso a dados e testes. Cada fatia escolhe a sua própria abordagem.

O custo admitido é duplicação: extrai-se código compartilhado só quando a duplicação dói. As fontes concordam sobre quando ela **não** serve:
- quando o núcleo de regras é fortemente compartilhado entre funcionalidades (aí vale um modelo de domínio);
- quando as funcionalidades se sobrepõem muito.

Ela brilha com funcionalidades independentes e com times desenvolvendo em paralelo sem conflitos de merge.

## O engine hoje

- **Crates por camada técnica:** `loader` → `model` (referência CPU/f64) → `backend` (Metal, recorder) → `gpu` (kernels `k_*`, blocos `blk_*`, planos, `spec`, `verify`) → `server`. Ao lado ficam `tokenizer` e `harness_io`.
- **Uma funcionalidade só:** gerar tokens rápido e certo. Decode, prefill, MTP, verify e contexto longo são estágios de um mesmo pipeline. Todos compartilham pesos, cache KV, estado GDN, kernels e planos.

## Veredito

**Para a arquitetura do engine: não.** É o caso clássico de "núcleo compartilhado". Nada de ganho é independente:
- uma melhoria de verify mexe em kernels, plano, estado e MTP ao mesmo tempo;
- a paridade bit a bit exige uma única fonte de verdade para cada kernel.

Fatiar por funcionalidade duplicaria kernels e estado. Seria exatamente a duplicação que a VSA aceita e que os nossos gates de paridade proíbem.

**A ideia de fundo, porém, se aplica a dois lugares:**

1. **Entrega já é vertical, e deve continuar.** As fatias T-IDX (IDXg…IDXk) são verticais de entrega: cada uma leva uma métrica de ponta a ponta, do kernel ao servidor, com o seu próprio gate. Isso já funciona; manter.

2. **Arquivos grandes demais atrapalham o trabalho em paralelo.** A dor real que a VSA resolve, "times em paralelo sem conflito", aparece aqui como **posse de arquivos**. Como o Orca não cria worktrees neste projeto, os workers dividem o diretório. `verify.rs` (3.740 linhas) e `spec.rs` (3.146) concentram tantas abstrações que duas fatias quase sempre precisam do mesmo arquivo e têm de ser serializadas. Partir em módulos coesos (Google: "um arquivo por abstração, nomeado pelo item principal") permite dar posse por módulo:

   | Hoje | Proposta de módulos |
   |---|---|
   | `verify.rs` | `verify/kernels.rs` (fonte MSL, linhas 1–2033), `verify/weights.rs` (`Verify*Weights`), `verify/state.rs` (`VerifyState`, build/execute), `verify/result.rs` |
   | `spec.rs` | `spec/math.rs` (aceite, residual, amostragem), `spec/policy.rs` (`TokenPolicy`, `SamplerTokenPolicy`), `spec/depth.rs` (`DepthController`), `spec/frspec.rs`, `spec/fast_mtp.rs` (`FastMtp`, `PlanPair`), `spec/engine.rs` (`SpecMetalEngine`, `spec_step`) |

   A divisão deve ser um movimento mecânico, sem mudar lógica. Prova: `cargo test --workspace` mais o hash de `idxj_verify_identity` igual antes e depois. Faça numa janela sem fatias abertas, porque mexe em arquivos de todos.

3. **No `server` (opcional, baixo valor hoje).** Rotas OpenAI, `thinking`, `toolcalls` e `detok` já são quase fatias. Se o servidor crescer em endpoints, organizar por endpoint é natural.

## Recomendação

- Não adotar VSA como arquitetura do engine.
- Adotar a lição de modularização: quebrar `verify.rs` e `spec.rs` em módulos coesos numa fatia mecânica própria, depois da IDXk, e passar a especificar posse por módulo nas specs.

## Fontes

- [Vertical Slice Architecture: conceito e trade-offs (wiki)](https://aleburrascano.github.io/software-architecture-design/wiki/concepts/Vertical-Slice-Architecture)
- [Vertical Slice Architecture: a balanced evaluation (DEV)](https://dev.to/arthus15/vertical-slice-architecture-a-balanced-evaluation-1i3f)
- [When to choose VSA over layered architecture (Milan Jovanović)](https://milanjovanovic.tech/blog/when-to-choose-vertical-slice-architecture.md)
- [VSA folder structure from 5 to 50+ features (Milan Jovanović)](https://milanjovanovic.tech/blog/vertical-slice-project-structure-dotnet)
- [Structuring a Rust backend: feature-based architecture (Rust forum)](https://users.rust-lang.org/t/structuring-a-rust-backend-feature-based-architecture-that-scales/137452)
- [Google Rust Style Guide (estrutura de crates e módulos)](https://google.github.io/styleguide/rustguide.html)
