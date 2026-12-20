# Rust no engine: convenções de desempenho

Pesquisa de 2026-12-15, conferida contra o código em `engine/` (commit `8a32120`). Vale para quem escreve código de host do engine: workers, juízes e coordenação. Para kernels, ver `metal-msl-apple-silicon-perf.md`; para a arquitetura objc2/Metal, `rust-objc2-metal-architecture.md`.

## 1. Onde o tempo vai (o que decide se uma otimização vale)

No decode com MTP, cada passo leva ~18,5 ms: ~16 ms de verify na GPU, ~1,3 ms de draft na GPU, e o resto é host mais a latência de ~200–250 µs de cada command buffer (envio até retorno). Por isso:

- **Otimização de CPU em Rust rende pouco no decode.** 10% a menos de CPU no host dá ~0,1–0,2 ms por passo, menos de 1% de tok/s.
- **O que rende:** menos trabalho de GPU, menos idas e voltas CPU↔GPU por passo e mais tokens aceitos por passo.
- **Onde a CPU pesa de verdade:** startup (carga do pack, mmap), prefill do PLE sidecar (page cache, `madvise`), tokenizer e o sampler fora do greedy.

## 2. Regras gerais (Rust Performance Book, guia da Microsoft)

1. **Meça antes e depois.** Use a carga real (o protocolo de servidor do `TIDX-COMMON.md`). Para diferenças abaixo de 3%, faça A/B alternado com código idêntico (`docs/tasks/_runner/ab_identical_code.sh`).
2. **Algoritmo e estrutura de dados antes de micro-otimização.**
3. **Evite alocar no caminho quente.**
   - Reuse buffers (`clear()` em vez de um `Vec` novo).
   - Use `with_capacity` quando o tamanho é conhecido.
   - Empreste (`&[T]`, `&str`) em vez de `clone()` ou `to_vec()`.
4. **Mapas.**
   - Use `entry()` em vez de `get` seguido de `insert`.
   - Troque o SipHash padrão por `FxHashMap` (`rustc_hash`) quando não há entrada adversarial; o tokenizer já faz isso.
5. **Ordem que não importa:** `swap_remove` em vez de `remove`.
6. **Paralelismo (Rayon)** só compensa quando cada tarefa leva vários µs e não disputa o host com a thread que alimenta a GPU. No engine hoje: não usar no decode.
7. **Configuração lida uma vez.**
   - `std::env::var` aloca uma `String` e trava o ambiente a cada chamada.
   - No caminho quente use `OnceLock`, como já fazem `LLMH_MTP_ADAPTIVE`, `LLMH_SPEC_OVERLAP` e `LLMH_HOST_PROF`.
   - Leituras dentro de `build()` de plano são aceitáveis (rodam uma vez).
8. **Legibilidade primeiro** fora do caminho quente.

## 3. Convenções do engine (já em uso, mantenha)

- **Plano montado uma vez, reexecutado a cada passo.** `DecodePlan` e `VerifyPlan::build` capturam os dispatches e o passo só faz replay. Clones e `vec!` pertencem ao `build`, nunca ao replay. Antes de mexer, confira em qual dos dois o código roda.
- **Um command buffer por verify.** Há `ensure!` em `verify.rs`. Cada CB extra custa ~0,2 ms de latência.
- **Readback mínimo.**
  - O greedy não copia os logits inteiros (`copy_logits`).
  - Só voltam argmax, valores máximos e o hidden necessário.
  - Leia da memória compartilhada sem cópia quando o dado é consumido na hora.
- **Greedy sem materializar a distribuição** (`Sampler::greedy_token`, IDXi). A semântica tem que ser idêntica ao caminho de referência, inclusive empate pelo menor índice e penalidades.
- **Mudança de custo deve ser bit-idêntica** (hash de identidade, ex. `tests/idxj_verify_identity.rs`). Mudança numérica passa pelos gates de paridade.

## 4. Build

Situação atual: `engine/Cargo.toml` **não tem `[profile.release]`** (defaults do Cargo: sem LTO, 16 codegen units, `panic = "unwind"`).

| Opção | Efeito esperado aqui | Recomendação |
|---|---|---|
| `lto = "fat"` + `codegen-units = 1` | Pequeno no decode (host); pode ajudar startup e prefill CPU. Build mais lento. | Testar em A/B de servidor e de `v9_bench` (startup). Adotar só com ganho medido. |
| `panic = "abort"` | Ganho de runtime desprezível. Muda a semântica: um panic na thread do engine derruba o servidor inteiro. | Não adotar sem decisão do owner. |
| `-C target-cpu=native` | Laços pesados estão na GPU; o binário fica preso à máquina. | Não adotar. |
| `debug = "line-tables-only"` no release | Perfis de CPU com linha de código, sem custo de runtime. | Útil para sessões de profiling. |
| PGO | Técnica avançada, setup caro; o host não é o gargalo. | Não agora. |

## 5. Ferramentas

- **Lints de desempenho:** `cargo clippy --workspace --release -- -W clippy::perf -W clippy::redundant_clone`. Compila: rode só com a GPU livre, porque o build disputa CPU com as medições.
- **Perfil de CPU:** `samply`, Instruments (Time Profiler) ou `LLMH_HOST_PROF=1`.
- **Perfil de GPU:** os do engine, `LLMH_PROFILE_BY_SHAPE=1` e `ablation_profile`.
- **Alocações:** DHAT (`dhat-rs`) ou o Instruments Allocations, quando houver suspeita no host.

## 6. Guia de estilo de Rust do Google, conferido contra o engine

O [guia do Google](https://google.github.io/styleguide/rustguide.html) mira legibilidade, automação e consistência; desempenho aparece só de passagem. Itens relevantes e situação no `engine/` (levantamento por grep em 2026-12-15):

| Regra do Google | Situação aqui | Ação sugerida |
|---|---|---|
| Comentário `// SAFETY:` acima de todo bloco `unsafe`; `unsafe` isolado atrás de abstração segura, de preferência num crate pequeno | 62 blocos `unsafe {`, 24 comentários `SAFETY`. O `unsafe` já se concentra em `backend` (`recorder.rs`, `nocopy.rs`) e `gpu` (`arena.rs`, `plan.rs`, `pack.rs`). | Completar os `SAFETY:` faltantes; ligar `clippy::undocumented_unsafe_blocks`. |
| `expect("contexto")` em vez de `unwrap()`; provar invariante com pattern matching | 174 `unwrap()` e 158 `expect(` em `src/` (inclui testes inline). | Trocar `unwrap` em código de produção por `expect` ou `?`; não é desempenho, é diagnóstico. |
| Sem glob imports (exceto `use super::*` em módulo inline) | 5 arquivos em `model/` com `use …::*;`. | Baixa prioridade. |
| Panic só para bug/invariante; `catch_unwind` proibido em código próprio | Nenhum `catch_unwind`. | Manter. Pesa contra `panic = "abort"` só se o servidor passar a depender de isolamento por thread. |
| Parâmetro: `&[T]`, `&str`, `Option<&T>` em vez de `&Vec<T>`, `&String`, `&Option<T>`; retornar iterador quando der | Ver com clippy (`ptr_arg`, `borrowed_box`). | Coberto pela passada de clippy. |
| Enum em vez de `bool` sem significado óbvio | Há flags `bool` em APIs de plano e verify (ex. `keep_slot0`, `copy_logits`). | Ao tocar nessas APIs, considerar enum. |
| Genéricos em vez de `dyn Trait` em bibliotecas (inlining) | `spec_step(…, policy: &mut dyn TokenPolicy)`: uma chamada por passo, custo irrelevante. | Nada. |
| `rustfmt` obrigatório; sugere `max_width = 100`, `imports_granularity = Module` | Sem `rustfmt.toml`, `clippy.toml` nem `[workspace.lints]`. | Adicionar `[workspace.lints]` com os lints acima. Reformatar tudo de uma vez gera diff grande e conflita com workers em paralelo: fazer numa janela sem fatias abertas. |
| Arquivo nomeado pelo item principal; um arquivo por abstração | `verify.rs` (3.740 linhas) e `spec.rs` (3.146) juntam várias abstrações. | Ver `architecture-vertical-slices.md`. |

## 7. Pendências identificadas

1. A/B do perfil de release (LTO + `codegen-units = 1`) no servidor e no startup do V9.
2. Passada de `clippy::perf` e `redundant_clone` nos arquivos do caminho quente (`spec.rs`, `verify.rs`, `metal_engine.rs`, `plan.rs` no replay, `engine_thread.rs`, `sampler.rs`).
3. Decisão do owner sobre `panic = "abort"`.
4. `[workspace.lints]` com `clippy::undocumented_unsafe_blocks`, `clippy::perf`, `clippy::redundant_clone`, `clippy::ptr_arg`; completar `SAFETY:`; `unwrap` → `expect` em produção.

## Fontes

- [The Rust Performance Book](https://nnethercote.github.io/perf-book/print.html)
  - [Heap Allocations](https://nnethercote.github.io/perf-book/heap-allocations.html)
  - [Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- [Microsoft Rust Guidelines: Performance](https://microsoft.github.io/rust-guidelines/guidelines/performance/index.html)
- [Google Rust Style Guide](https://google.github.io/styleguide/rustguide.html) (estilo e estrutura de build; quase nada de desempenho)
- [Cargo: Profiles](https://doc.rust-lang.org/cargo/reference/profiles.html)
- [Rust performance optimization guide 2026 (Reintech)](https://reintech.io/blog/rust-performance-optimization-complete-guide-2026) (Rayon e tamanho mínimo de tarefa)

## Controle de fluxo / design patterns (2026-12-18)
- Preferir guard clauses + early return a `if` aninhado; extrair helpers com nomes claros.
- Preferir Strategy/Policy/enum dispatch a cadeias de if por tipo.
- Loops aninhados: aceitar só quando justificado por performance/localidade (hot path) e documentar o motivo + tradeoff.
- Exceção de performance deve ser explícita no código/comentário e na doc (`tradeoff: legibilidade vs X ms/tok`).
