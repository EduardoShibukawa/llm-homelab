# ARQ1 — `engine/ARCHITECTURE.md` (relatório)

**Task:** `task_45ed5c19dc5d` · **Dispatch:** `ctx_d9a5d0a9c1a8` · **Terminal:** `term_8d692de8-9cf3-42a4-9c7a-ac4166088382`
**Coordenador:** `orca_session_id:6561c9b7-30c5-48b7-be47-b98d6bbc8086`
**Baseline lido:** `88cb74d1d7340349cadef75c2857e278ce200f00` (2026-12-15)

---

## 1. Resumo

Documento novo `engine/ARCHITECTURE.md` no estilo matklad/rust-analyzer, cobrindo os seis itens
da spec ARQ1: visão geral, codemap (7 crates + 27 arquivos de `gpu/src` + "onde mora"), invariantes
(inclusive as de ausência, com o que é violado hoje e `arquivo:linha`), preocupações transversais
(paridade/limiares, E1(b), ratchet, lock da GPU, determinismo), inventário das 105 variáveis
`LLMH_*` e mapa teste → o que prova.

Nenhum arquivo de código foi alterado. Nenhum comando de compilação, GPU ou servidor foi executado.

## 2. Arquivos alterados

| Arquivo | Tipo | Observação |
|---|---|---|
| `engine/ARCHITECTURE.md` | novo (≈470 linhas) | deliverable da ARQ1 |
| `docs/tasks/_worker_reports/ARQ1.md` | novo | este relatório |

Nenhum outro arquivo foi tocado — em particular, `engine/crates/gpu/src/{metal_engine,spec,verify}.rs`
(editados pela fatia IDXk) foram lidos **apenas** via `git show HEAD:<arquivo>`.

## 3. Como o conteúdo foi apurado (comandos e trechos)

Restrição da spec: só leitura (`git show`/`git ls-tree`/`grep`) + escrita dos dois arquivos.
Nenhum `cargo build/test/clippy`, nenhum acesso a GPU, nenhum servidor.

```text
$ git rev-parse HEAD
88cb74d1d7340349cadef75c2857e278ce200f00

$ git ls-tree -d --name-only HEAD:engine/crates
backend
gpu
harness_io
loader
model
server
tokenizer
                     # 7 crates

$ git ls-tree -r --name-only HEAD engine/crates/gpu/src | wc -l
27                     # 27 arquivos em gpu/src, todos com linha no codemap
```

Inventário de `LLMH_*` (varredura ampla, não só o literal quoted da spec):

```text
$ python3 - <<'PY'   # git show HEAD:<arquivo> + regex LLMH_[A-Z0-9_]+ sobre engine/crates/**/*.rs
...                   # nomes únicos: 105
$ # conference final doc × código
code vars: 105 doc vars: 105
MISSING in doc: []   EXTRA in doc: []
```

Checagem automática de todas as citações `arquivo:linha` do documento:

```text
citations: 345 unresolvable: 0 ambiguous: 0
```

Cada citação resolve para um arquivo existente no HEAD e uma linha dentro do arquivo; nenhum nome
de arquivo ficou ambíguo entre crates.

Amostragem manual de 34 citações de maior peso (invariantes e codemap) — todas conferem com o HEAD:

```text
engine/crates/gpu/src/k_index.rs:766   crate::blk_qsa::project(rec, &weights.proj, x, qk, rows)?;
engine/crates/gpu/src/k_index.rs:972   let pipelines = crate::metal_engine::pipeline_cache(&ctx)?;
engine/crates/gpu/src/spec.rs:53        use crate::metal_engine::MetalEngine;
engine/crates/gpu/src/verify.rs:54      use crate::metal_engine::host_prof;
engine/crates/gpu/src/mtp.rs:626        let mut source = crate::metal_engine::kernel_source();
engine/crates/gpu/src/plan.rs:35        verify,
engine/crates/gpu/src/verify.rs:3461    ensure!(
engine/crates/gpu/src/blk_top.rs:36     use crate::blk_hc::{HcBlock, HcWorkspace};
engine/crates/server/Cargo.toml:15      gpu = { path = "../gpu" }
engine/crates/server/src/engine_thread.rs:7   use gpu::metal_engine::host_prof;
engine/crates/gpu/src/metal_engine.rs:1709    mtp: &mut crate::mtp::MtpHead,
engine/crates/gpu/src/verify.rs:3684    assert!(!WIDE_QMV_KERNEL_SOURCE.contains("atomic_"));
engine/crates/gpu/src/spec.rs:688       pub const FRSPEC_DEFAULT_N: usize = 65_536;
engine/crates/gpu/tests/idxc_plan.rs:309        fused_l2 < 2e-2,
```

## 4. O que o documento afirma (resumo para amostragem do coordenador)

### Invariantes do ADR 006 — estado real em HEAD

| # | Invariante | Veredito e evidência |
|---|---|---|
| 1 | Kernel não importa bloco/plano/estratégia/runtime | ❌ violada — `gpu/src/k_index.rs:766` (kernel→bloco), `gpu/src/k_index.rs:972` (teste→runtime) |
| 2 | Estratégia não chama o runtime de volta | ❌ violada — `gpu/src/spec.rs:53`, `gpu/src/verify.rs:54`, `gpu/src/mtp.rs:626` |
| 3 | Plano montado uma vez; replay sem alocação/env/clone | ⚠️ parcial — replay GPU cumpre (`plan.rs:1868` → `backend/src/recorder.rs:406-465`); o passo completo ainda aloca no gather PLE (`plan.rs:620-623` → `model/src/ple.rs:162-169`) |
| 4 | Um command buffer por verify | ✅ cumprida — `verify.rs:3416-3419` e `ensure!(stats.command_buffers == 1)` em `verify.rs:3461-3465` |
| 5 | Mudança de estrutura bit-idêntica | ✅ gate externo (`gpu/tests/idxj_verify_identity.rs:283`) |
| 6 | `server` não conhece tipos de `gpu` além de traits | ❌ violada — `server/Cargo.toml:15`, `server/src/engine_thread.rs:7-8`, `:41` |

Também documentados os ciclos concretos (`metal_engine ↔ verify`, `metal_engine ↔ mtp`,
`metal_engine ↔ spec`, `blk_top ↔ blk_hc`, `plan → verify`).

### "Onde mora"

verify esparso (`verify.rs` + `k_index.rs` + `blk_qsa.rs` + `metal_engine.rs`), MTP (`mtp.rs` + `spec.rs` +
oráculo `model/src/mtp.rs`), `DepthController` (`spec.rs:371`, `choose :412`, `observe :442`), FRSpec
(`spec.rs:686-689`, `:1327`, `:1474`, `:1139`), rollback GDN (`verify.rs:95-98` + `restore_gdn_and_ple :3500`
+ `metal_engine.rs:1648`), sidecar PLE (`model/src/ple.rs:115-162` + `blk_ple.rs:247` + `plan.rs:588`),
servidor SSE (`server/src/lib.rs:377` + `Sse::new :614` + `engine_thread.rs:244`).

### Variáveis `LLMH_*`

105 variáveis, inventário exato (nenhuma faltando, nenhuma inventada), com arquivo, função, efeito,
padrão, classe (Prod / A-B / Diag / Teste / Ferram) e candidata a remoção. Candidatas explícitas:
`LLMH_HOST_PROF`, `LLMH_SPEC_LOG`, `LLMH_V12_DEBUG_LAYERS`, `LLMH_V12_PROFILE_LAYERS`, `LLMH_V17_TRACE`,
`LLMH_VERIFY_DENSE`, `LLMH_VERIFY_QMV_RPS`, `LLMH_VERIFY_SLOT0`, `LLMH_PROFILE_BY_SHAPE`,
`LLMH_PROFILE_ONLY_FULL`, `LLMH_IDXJ_GAP_US` (diagnóstico) e `LLMH_MTP_ADAPTIVE`, `LLMH_SPEC_OVERLAP`,
`LLMH_PLE_PREFETCH` (A/B, dependem de decisão de produto). `LLMH_PACK`/`LLMH_DUMPS` foram marcados como
candidatos a unificação; o alias legado `PACK` (sem prefixo) foi registrado como resíduo removível.

## 5. Gates

| Gate | Resultado |
|---|---|
| G-doc (conteúdo confere com o código, com caminho e linha citados) | ✅ 345/345 citações resolvem para arquivo+linha existentes no HEAD; nenhum arquivo de código alterado |
| G-build / G-pack / G-ident / ratchet | **não aplicáveis** — esta fatia é só documentação; nenhum build/teste/GPU executado (restrição explícita da spec ARQ1) |
| Nenhum arquivo de código alterado | ✅ `git status` mostra apenas `engine/ARCHITECTURE.md` e este relatório adicionados por esta fatia |

## 6. Desvios, ressalvas e pendências

1. **Não houve execução de build/teste/GPU** — proibido pela spec ("não compila nem usa GPU"). O gate
   aplicável é apenas G-doc.
2. **Citações são do HEAD, não da working copy.** `metal_engine.rs`, `spec.rs` e `verify.rs` têm
   edições paralelas da IDXk; o documento descreve o HEAD `88cb74d` e isso está declarado no cabeçalho.
   Se a IDXk mover linhas, o coordenador pode querer um refresh das citações desses três arquivos.
3. **Limiares divergentes registrados, não corrigidos.** O assert do código em
   `gpu/tests/idxb_sparse.rs:138` é `rel_l2 < 1e-2`, enquanto o teto publicado do gate é
   `≤ 3,633e-3` (`docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md:143`). O doc aponta a divergência
   e **não** muda limiar nem comportamento (regra da ARQ-COMMON §1).
4. **Levantamento de env mais largo que o da spec.** A spec pede
   `grep -rhoE '"LLMH_[A-Z0-9_]+"' engine/crates`; usei varredura de `LLMH_[A-Z0-9_]+` sobre todo o Rust
   de `engine/crates` (inclui comentários e constantes), o que é superconjunto e cobre também usos não
   literais. Resultado: 105 nomes, conferido um a um.
5. **Detalhes "que mudam toda semana" foram deixados de fora** (números de tok/s, listas de commits,
   estado de branches). O doc aponta para `docs/benchmarks/` e `docs/benchmarks/ratchet.json` quando o
   dado é volátil.
6. **Pendência para o owner/coordenador:** o doc lista `LLMH_MTP_ADAPTIVE`, `LLMH_SPEC_OVERLAP` e
   `LLMH_PLE_PREFETCH` como kill switches A/B ainda em produção; a remoção depende de decisão de produto
   (não decidida aqui).

## Revisão do coordenador (Claude Opus, família diferente do worker MiniMax), 2026-12-15

G-doc por amostragem: 10 afirmações conferidas contra o HEAD `88cb74d`, todas corretas:
1. `k_index.rs:766` chama `crate::blk_qsa::project`.
2. `spec.rs:53` importa `metal_engine::MetalEngine`.
3. `verify.rs:54` importa `metal_engine::host_prof`.
4. `server/Cargo.toml:15` declara `gpu = { path = "../gpu" }`.
5. `engine_thread.rs:7-8` importa `host_prof` e `SamplerTokenPolicy`/`SpecLmEngine`.
6. `model/src/ple.rs:162-169`: `gather` aloca `vec![0.0f32; …]` por chamada.
7. `idxb_sparse.rs:138` usa `rel_l2 < 1e-2`.
8. `arena.rs:175` `Arena`, `k_index.rs:423` `IndexerCache`, `verify.rs:2447` `VerifyState`, `blk_qsa.rs:60` `BlkQsa`.
9. `serve.rs:84` lê `LLMH_PACK`.
10. O inventário de 105 variáveis bate com o HEAD. As 6 a mais na cópia de trabalho (`LLMH_IDXK_*`) são da IDXk e ainda não foram commitadas; foram excluídas corretamente.

Ressalva: a invariante 6 ("server só conhece traits") está marcada como violada pela dependência do crate. Depender do crate é inevitável; a violação real é usar tipos concretos (`host_prof`, `SamplerTokenPolicy`). O ADR 006 deve precisar a redação.

Veredito: **PASS**.
