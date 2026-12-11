---
id: REVIEW-J1-PLANO-FATIAS-MVP
title: "Juiz J1 — Revisão do plano de fatias para finalizar o MVP (engine Rust Qwen4)"
type: review
status: final
date: 2026-12-10
judge: Claude Opus 5.5 (sessão nova, somente leitura)
task: task_e52d1abe73ca
---

# Juiz J1 — Revisão do plano de fatias S1–S8

Fontes lidas: handoff `docs/handoffs/2026-12-10-mvp-engine-qwen4.md`, `docs/vision/MVP.md`, `docs/PLANO_ENGINE.md` (Fases 0–2), `SPEC-001`, `SPEC-002`, `TASK-002` + `SMOKE_VS_PARIDADE.md`, todo `engine/crates/**`, referência limpa `/tmp/mtplx-clean/mtplx` (`models/qwen4_exp.py` 7.647 linhas, `mlx_lm` do venv para `gated_delta.py`/`qwen3_next.py`/`qwen3_5.py`), pack real e dumps v1.

## 0. Evidências que produzi nesta revisão (reprodutíveis)

Todas rodadas fora do repo: scripts e `CARGO_TARGET_DIR` no scratchpad. Nenhum processo de modelo MLX foi carregado.

| # | Verificação | Resultado |
|---|---|---|
| E1 | Mixer top (numpy f32, pesos bf16 do pack) aplicado a `layer_39_out.npy` vs `final_mixed.npy` | `max_abs=0.1508` (igual ao handoff), **`rel_l2=2.83e-3`**, pior índice 390: ref `-40.75`, nosso `-40.599`. Em \|x\|∈[32,64) o ULP bf16 é 0.25, então 0.15 está abaixo de 1 ULP. **Não é bug: é arredondamento bf16 da referência.** |
| E2 | lm_head 8-bit g64 (numpy) sobre `final_mixed` de referência vs `logits_last.npy` | `rel_l2=1.68e-3`, KL=1.4e-4, top-5 idêntico `[11,4858,0,321,660]` |
| E3 | Cadeia nossa completa `layer_39_out → mixer f32 → lm_head` vs `logits_last` | `rel_l2=4.47e-3`, **KL=1.10e-4**, top-1/top-5 idênticos, margem top1−top2 da ref = 0.625 |
| E4 | `cargo test --release -p model real_pack_plumbing_top_mixer -- --ignored` | **1.30 s** em release contra 17.09 s em debug no handoff (**13×**). Inferido: o lm_head (≈540 MB) roda a ~0.5 GB/s numa thread com o código escalar atual. |
| E5 | Pesos de norm do pack (`hc_norm`, `linear_attn.norm`, `q_norm`, `ple.norm_*`) | Média ≈ 0.92–1.30, ou seja, **já com +1 aplicado**. O pack é convertido, então `sanitize` não soma de novo (`qwen4_exp.py:7436-7490`, ramo `else`). O Rust **não pode somar 1**. |
| E6 | Header de `ngram-table.safetensors` | `ngram.weight U32 [160003584,16]`, `scales/biases BF16 [160003584,4]`, meta `ngram_bits=4, group_size=32, dim=128` |
| E7 | QSA com contexto curto | `qwen4_exp.py:4589-4590`: `if last_nb <= self.block_topk: return None  # dense == sparse`. Com `block_topk=2048/4=512`, **contexto T ≤ 2048 é atenção densa causal exata**, e o indexer não altera nada. |
| E8 | Dumps v1 | Todos de **1 token** (`[9419]`, posição 0). Ver risco R1. |

Script de E1–E3: `/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/7ccd27a6-45fd-4944-9ff4-8b7cf40c492a/scratchpad/s1check.py` (efêmero; a lógica está descrita em S1).

---

## 1. Veredito: **GO condicional**

O plano tem a direção certa: CPU-oracle por bloco com paridade, depois API. Do jeito que está escrito, porém, falha em quatro pontos que invalidam as fatias S3/S4 e tornam o S8 irrealista. GO assim que as condições C1–C5 forem incorporadas, o que já está feito no plano corrigido da seção 2.

**Condições:**
- **C1. Dumps multi-token.** Paridade só contra dumps de 1 token não prova RoPE, atenção, conv1d, recorrência GDN nem conv/histórico PLE. O S2 tem de capturar prompts com S≥16 e um passo de decode com cache.
- **C2. PLE vira fatia própria.** O plano não menciona a PLE. A camada 1 tem `ple` antes do HC (`qwen4_exp.py:6371-6373`), com hash n-gram, sidecar de 12.8 GB e conv dilatada. Sem ela, `layer_01_out` nunca fecha.
- **C3. S0 de fundação antes das fatias de bloco.** Hoje existem 4 cópias de dequant em `real_forward.rs` e nenhum leitor `.npy`, `QLinear` 3D (experts), métrica comum ou paralelismo. Workers de capacidade média vão divergir se cada um reinventar isso.
- **C4. Release obrigatório e proibição de materializar tensores grandes em f32.** `RealEmbedLmHead::load` aloca cerca de 4 GB f32 (embed e lm_head). Todo teste real roda com `--release`, sob lock de pack.
- **C5. Escopo do MVP-sessão explícito.** ≥40 tok/s e LiveBench N≥36 **não** cabem em CPU-oracle numa sessão (ver R4). O plano precisa de uma definição de "concluído" que não dependa disso (seção 5).

### Riscos principais

| ID | Risco | Sev. | Mitigação (fatia) |
|---|---|---|---|
| R1 | **Dumps v1 com 1 token.** Na posição 0, RoPE vira identidade (cos=1, sin=0). Atenção sobre 1 chave devolve exatamente v. GDN parte do estado zero e a conv só vê o token atual. A PLE só usa o histórico `[eos,eos]`. Bugs de RoPE, GQA, máscara, conv e recorrência passariam despercebidos. | Alta | S2 captura P2 (16 tokens), P3 (chat, ~100–200 tokens) e 1 passo de decode |
| R2 | **PLE omitida no plano.** Inclui aritmética int64 com wrap, `%` não negativo do numpy, segmentação por EOS e dequant q4/g32 do sidecar. | Alta | S4a dedicada, com igualdade **exata** dos índices de linha |
| R3 | **Deriva f32 (Rust) vs bf16 (MTPLX) ao longo de 40 camadas.** Por bloco ela é ~3e-3 (E1), mas a meta KL<1e-3 / top-1≥99.5% é estrita. Para comparar: MTPLX vs HF bf16 dá KL 0.045 (`mtplx_runtime.json`), e o mesmo pack em outra implementação pode divergir. | Média-alta | Paridade **teacher-forced por camada** (entrada = dump ref) + toggle `Precision::{F32, Bf16Emu}` desde o S0, que arredonda para bf16 nas mesmas fronteiras do MLX |
| R4 | **Latência CPU e meta de 40 tok/s.** Ver tabela abaixo: ~3 GB de pesos tocados por token. O código atual (0.5 GB/s/thread) dá ~6 s/token numa thread. Com rayon em 12 P-cores, ~0.5–0.8 s/token; com o loop interno otimizado (scale/bias por grupo fora do loop interno), ~0.15–0.3 s/token. O teto teórico da banda de CPU do M3 Max (≈100–120 GB/s) é ~35 tok/s e não é atingível em Rust escalar. | Alta (para o gate de tok/s) | 40 tok/s fica **deferido** para a rota GPU (Fase 4). No MVP-sessão, mede-se o baseline e registra-se a decisão de rota em ADR |
| R5 | **RAM 48 GB.** O MLX carrega ~21 GB em buffers próprios (cópia, não mmap compartilhado). Se Rust e MLX tocarem o pack ao mesmo tempo, o page cache dobra (~42 GB). O sidecar de 12.8 GB é mmap preguiçoso, e a PLE toca 16 linhas/token. | Média | Lock único `lockf` para tudo que toca o pack (MLX ou Rust `--ignored`). Nada de f32 materializado >64 MB. Nenhum Ollama/llama-server/`local.mtplx.qwen4` ativo |
| R6 | Build debug ~13× mais lento (E4), o que leva a timeouts e falsos "trava" nos workers | Média | Todos os comandos com `--release` |
| R7 | Conflitos de edição em `crates/model/src/lib.rs` com fatias paralelas | Média | O S0 pré-cria todos os módulos-stub e linhas `pub mod`. Cada fatia edita só os próprios arquivos e o próprio `tests/parity_*.rs` |
| R8 | QSA com contexto >2048 (indexer real: pooled, top-k de blocos, tie-break) sem teste | Média | **Cap de contexto 2048** no MVP-sessão, com `bail!` explícito. Indexer vira fatia deferida (S10) |
| R9 | Empates no roteador MoE (argpartition) ou quase-empates fazem o Rust escolher outro expert | Baixa-média | Teste do MoE com roteamento teacher-forced (índices ref) separado do teste de seleção, e registro dos gaps |
| R10 | `/tmp/mtplx-clean` some após reboot. Proveniência v1 incompleta (`layer_captures: []`) | Média | O S2 re-extrai `3e6782b2` num diretório novo e grava a árvore git, o sha do script, env `MTPLX_*` e versões |
| R11 | O manifest marca `bits=4, group_size=64` também em tensores **BF16 não quantizados** (HC, PLE, norms) | Baixa | Workers decidem quantizado/não quantizado pelo `dtype` (`U32` + `.scales`), nunca pelo campo `bits` do manifest |

**Bytes de peso por token (decode, estimativa a partir de shapes do manifest):**

| Componente | Por camada | Total |
|---|---|---|
| HC (2 `GatedResidual`, down+up 256×8192 + inject 4×8192, **bf16**) | ~16.9 MB | **~676 MB** (×40) |
| GDN (qkv 8192×2048 q4, z 4096×2048 q4, a/b, out_proj 2048×4096 q8) | ~21.5 MB | ~645 MB (×30) |
| QSA (q 8192×2048 q8, k/v 512×2048 q8, o 2048×4096 q8, indexer 640×2048 q8) | ~28.5 MB | ~285 MB (×10) |
| MoE (8 experts × 3 × 512×2048 q4 + shared q8 + router q8) | ~16.2 MB | ~648 MB (×40) |
| PLE (key_proj 8192×2048 bf16, value_proj 2048² bf16, 16 linhas do sidecar) | — | ~42 MB |
| lm_head 248320×2048 q8 + scales/biases | — | ~540 MB |
| **Total** | | **≈2.8–3.0 GB/token** |

Latência do oracle (inferida de E4 e da tabela; o S0 deve medir): debug ~60–80 s/token, inviável. Release numa thread ~6 s/token. Release com rayon ~0.5–0.8 s/token. Com o loop otimizado na S8, 0.15–0.3 s/token. No prefill, com linhas em lote, o custo de dequant se amortiza, e um prompt de 200 tokens deve ficar em ~20–60 s. Isso basta para testes de paridade, greedy de 32 tokens e um e2e de API com respostas curtas. **Não** basta para LiveBench nem para 40 tok/s.

---

## 2. Plano de fatias corrigido

### Ordem e dependências

```
S0 Fundação ─┬─> S1 Top mixer+lm_head (Rust, fecha E1–E3)
             ├─> S3a HC ─────┐
S2 Captura v2┼─> S3b MoE ────┼─> S3d Camada 0 ─┐
 (GPU, lock) ├─> S3c GDN ────┘                 ├─> S4c Camadas 0–4 ─> S5a 40 camadas prefill ─> S5b Decode+cache+greedy ─┐
             ├─> S4a PLE ──────────────────────┤                                                                          │
             └─> S4b QSA denso ────────────────┘                                                                          │
S6a Sampler (puro, a qualquer momento) ──────────────────────────────────────────────────┐                                │
S0 ─> S6b Server: engine-thread + SSE + stop (com MockEngine) ─> S6c Thinking on/off+budget ┴─> S6d Integração motor real <┘
S7a Parser tool-call + goldens (puro) ─> S7b tool_calls na API + e2e smoke  (após S6d)
S5b ─> S8 Baseline tok/s + rayon/loop otimizado + ADR de rota GPU
Deferido: S9 docs/inconsistências · S10 indexer QSA >2048 · S11 Metal/mlx-c (Fase 4) · S12 LiveBench
```

Caminho crítico: **S0 → S2 → S3c/S4a/S4b → S3d → S4c → S5a → S5b → S6d → S7b → S8**.

### Convenções comuns a todas as fatias (copiar para cada spec)

- Raiz: `/Users/shibuka/Projetos/llm-homelab`. Rust em `engine/`. **Não tocar** `/Users/shibuka/Projetos/mtplx` (o venv `/Users/shibuka/Projetos/mtplx/.venv/bin/python` só é usado como interpretador).
- Pack: `PACK=~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`.
- Dumps v2: `LLMH_DUMPS=~/.cache/llm-homelab/dumps/v2` (fora do repo, por tamanho). No repo ficam só `docs/tasks/TASK-002-artifacts/dumps/v2/CAPTURE_MANIFEST.json` (com sha256 de cada arquivo) e os JSONs de comparação.
- **Lock de pack/GPU:** todo comando que carrega MLX ou roda teste Rust `--ignored` sobre o pack é prefixado por `lockf -k /tmp/llmh-pack.lock`.
- **Sempre `--release`** em testes que tocam o pack.
- Métrica oficial: `rel_l2 = ‖ref−cand‖₂ / ‖ref‖₂` (igual a `docs/tasks/TASK-000-artifacts/compare_logits_activations.py:127`). Reportar também `max_abs` e `cos`. KL = `Σ p_ref (log p_ref − log p_cand)` em float64.
- Todo teste de paridade imprime uma linha JSON `{"test":..,"tensor":..,"rel_l2":..,"max_abs":..,"cos":..,"pass":..}` e grava `docs/tasks/TASK-002-artifacts/dumps/v2/compare_<fatia>.json`.
- **Proibido em todas:** materializar em f32 tensor de peso >64 MB (usar dequant on-the-fly por linha); usar `RealEmbedLmHead::load`; somar +1 a pesos de norm; usar o campo `bits` do manifest para tensores BF16; editar arquivos fora da lista da fatia; rodar Ollama, llama-server ou `local.mtplx.qwen4`.
- Evidência de conclusão: saída dos comandos de gate colada no `worker_done`, mais `cd engine && cargo test --workspace` verde (sem `--ignored`).

---

### S0 — Fundação (Rust, sem paridade nova)

**Escopo**
1. `engine/crates/harness_io/src/npy.rs`: `read_npy_f32/_i64/_f16 -> (Vec<T>, Vec<usize>)` e `write_npy_f32`. Formato `.npy` v1.0/v2.0, little-endian, C-order. Erro claro se `fortran_order=True`.
2. `engine/crates/harness_io/src/metrics.rs`: `rel_l2`, `max_abs`, `cosine`, `kl_from_logits(ref, cand) -> f64` (log-softmax em f64), `topk(v,k)`, `bf16_ulp(x)`, e um `struct ParityReport` serializável.
3. `engine/crates/model/src/qlinear.rs`:
   - `QLinear<'a>` sobre bytes mmap (`weight U32`, `scales/biases BF16`). `out = shape[0]`, `groups = scales.shape[-1]`, `group_size` vindo do manifest/config (g64 no trunk, g32 no MTP/ngram), `in = groups*group_size`, `bits = kpacked*32/in` (valida ∈{4,8}).
   - `QLinear::expert(pack, base, e)` para tensores 3D `[256, out, kpacked]` (fatia do expert `e` por offset).
   - `forward(&self, x: &[f32], rows: usize) -> Vec<f32>`, com x `[rows,in]` e y `[rows,out]`, rayon sobre linhas de saída e dequant de cada linha de peso uma única vez para todas as `rows`.
   - `DenseBf16<'a>` com a mesma API, para pesos BF16 2D (HC e PLE).
4. `engine/crates/model/src/precision.rs`: `round_bf16(f32)->f32` (round-to-nearest-even, igual ao `astype(bf16)` do MLX), `enum Precision { F32, Bf16Emu }` e `fn rp(&mut [f32], Precision)`.
5. `engine/crates/model/src/engine_api.rs`: trait `LmEngine: Send { fn reset(&mut self); fn prefill(&mut self, ids:&[u32]) -> Result<Vec<f32>> /*logits do último*/; fn decode(&mut self, id:u32) -> Result<Vec<f32>>; fn vocab(&self)->usize; fn max_context(&self)->usize; }` e um `MockEngine` determinístico para testes.
6. Stubs vazios com `pub mod` em `lib.rs` para `gdn`, `moe_block`, `qsa`, `ple`, `decoder`, `model40`, `kvcache`, `top_head`. Cada stub contém só um comentário `// owned by S_x`.
7. Dependências: `rayon = "1"` em `model`, e `harness-io` como `[dev-dependencies]` de `model`.
8. Teste de medição: `qlinear_bench_lm_head` (`#[ignore]`) mede GB/s do `QLinear::forward` no lm_head real, com rows=1.

**Arquivos editáveis:** `engine/crates/harness_io/src/{lib.rs,npy.rs,metrics.rs}`, `engine/crates/harness_io/Cargo.toml`, `engine/crates/model/src/{lib.rs,qlinear.rs,precision.rs,engine_api.rs}` e os stubs listados, `engine/crates/model/Cargo.toml`, `engine/crates/model/tests/s0_foundation.rs`.

**Gate**
```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
cargo test --release -p harness-io
cargo test --release -p model --test s0_foundation
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test s0_foundation -- --ignored --nocapture
```

**Aceite**
- `npy`: round-trip f32/i64 bit-exato. Lê `docs/tasks/TASK-002-artifacts/dumps/embed_out.npy` com shape `[2048]` e checksum Σ igual ao do numpy (±1e-6 relativo).
- `QLinear` vs referência escalar (`dequant_affine_u32` + matvec) em matriz sintética 4-bit e 8-bit, 3 rows: `max_abs ≤ 1e-5`. `expert(e)` sintético 3D confere com a fatia manual.
- `round_bf16`: 1.0→1.0; 1.00390625 (meio ULP) → 1.0 (par); NaN preservado.
- `qlinear_bench_lm_head` imprime `{"gbps":..}`, e o número entra no `worker_done`. Meta ≥2 GB/s com rayon (informativo, não bloqueia).

**NÃO fazer:** implementar blocos do modelo; alterar `real_forward.rs`, `hc.rs`, `attn.rs`, `moe.rs`, `rope.rs`; adicionar dependências além de `rayon`.

---

### S1 — Top mixer + lm_head em Rust (fechamento do 0.1508)

**Diagnóstico do juiz:** já está fechado numericamente (E1–E3). O 0.1508 é arredondamento bf16 em |x|≈40, e a métrica certa é `rel_l2`. Esta fatia só codifica a evidência em Rust e fixa o `top_head` reutilizável.

**Escopo:** `engine/crates/model/src/top_head.rs` com `fn top_mixer(pack, hyper:&[f32] /*[rows,8192]*/, rows) -> Vec<f32> /*[rows,2048]*/` (reusa `hc::gated_residual_mix_no_combine` ou `DenseBf16`) e `fn lm_head(pack, x, rows) -> Vec<f32>` com `QLinear` 8-bit g64. **Não existe `model.norm`**: o lm_head recebe direto a saída do mixer (`qwen4_exp.py:6609`, `6876-6895`).

**Arquivos:** `engine/crates/model/src/top_head.rs`, `engine/crates/model/tests/parity_s1_top_head.rs`.

**Gate**
```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s1_top_head -- --ignored --nocapture
```

**Aceite (contra os dumps v1 existentes)**
- `top_mixer(layer_39_out)` vs `final_mixed.npy`: `rel_l2 ≤ 5e-3` (juiz mediu 2.83e-3) e `max_abs ≤ 0.25` (1 ULP bf16 em [32,64)).
- `lm_head(final_mixed.npy)` vs `logits_last.npy`: `rel_l2 ≤ 5e-3` (juiz: 1.68e-3), top-5 idêntico.
- Cadeia `lm_head(top_mixer(layer_39_out))` vs `logits_last`: KL ≤ 1e-3 (juiz: 1.1e-4), top-1 = 11.
- Tempo total do teste <10 s em release.

**NÃO fazer:** alterar a fórmula para "bater" o max_abs; emular bf16 aqui (só se `Precision::Bf16Emu` vier pronto do S0, e nesse caso reportar os dois modos).

---

### S2 — Captura v2 com proveniência e dumps por bloco (Python, GPU, lock exclusivo)

**Escopo:** novo script `docs/tasks/TASK-002-artifacts/capture_blocks_v2.py`. Loop manual de camadas como em `/tmp/capture_layers2.py`, o que evita o caminho GDN compilado de `_forward` (`qwen4_exp.py:6577-6590`). As instrumentações são **monkeypatch em processo**, sem editar arquivos MTPLX:
- `GatedResidual.__call__` → grava `hc_{attn|mlp}_in` `[S,8192]` (para o MLP, o `hyper` já escrito com `pending`), `mixed` `[S,2048]` e `inject` `[S,4]`.
- `GatedDeltaNet.__call__` → `gdn_in` e `gdn_out` `[S,2048]`, mais `conv_state` `[3,8192]` e `rec_state` `[32,128,128]` f32 finais do cache.
- `mlx_lm.models.gated_delta.gated_delta_update`: é importado dentro do `__call__` (`qwen4_exp.py:803`), então o patch no módulo pega. Grava `q,k` `[S,16,128]` (pós-l2norm e escala), `v` `[S,32,128]`, `a,b` `[S,32]` e `y` `[S,32,128]`.
- `Attention.__call__` → `qsa_in`/`qsa_out` `[S,2048]`. `qwen4_exp._verify_sdpa` → `q,k,v` pós-RoPE pré-SDPA (`[1,16,S,256]`, `[1,2,T,256]`).
- `SparseMoeBlock.__call__` → `moe_in`, `moe_out` `[S,2048]`, `router_probs` `[S,256]` (softmax f32 recomputado do `gate`), `topk_idx` `[S,8]` i64.
- `PLELayer.__call__` → `ple_in` `[S,8192]`, `ple_out` `[S,8192]`. `NGramEmbedding._graph_path`/`_rows_np` → `ple_rows` `[S,16]` i64 e `ple_emb` `[S,2048]`.
- Por camada: `layer_in`, `layer_out` `[S,8192]`.

**Prompts**
- **P1** `Hello` `[9419]`: re-captura para checar determinismo contra v1.
- **P2** texto cru fixo com ≥16 tokens, sem EOS. Sugestão: `"The quick brown fox jumps over the lazy dog. In 1492, Columbus sailed the ocean blue."` Grava os ids. Todos os internos nas camadas **0,1,2,3,4,7,39**; `layer_in/out` nas 40.
- **P2+decode:** depois do prefill de P2, 1 passo S=1 com o token argmax. Mesmos internos, para testar o caminho de cache.
- **P3** chat via `Qwen4ChatEncoder` com `enable_thinking=False`, 1 mensagem de usuário, total de 100–200 tokens. Só `layer_in/out` das 40 camadas, **logits de todas as posições** (`[S,248320]` f32, ~100–200 MB) e greedy de 32 tokens com `top1, top2, margem` por passo (mtp=False, temperature 0).

**Pré-condições (o script verifica e aborta se falhar)**
- `pgrep -fl "ollama|llama-server|mtplx serve"` vazio.
- Re-extração limpa num diretório novo: `rm -rf /tmp/mtplx-clean-v2 && mkdir /tmp/mtplx-clean-v2 && git -C /Users/shibuka/Projetos/mtplx archive --format=tar 3e6782b2 mtplx | tar -x -C /tmp/mtplx-clean-v2`. Grava `git -C /Users/shibuka/Projetos/mtplx rev-parse 3e6782b2^{tree}`.
- Asserção da classe do tokenizer `Qwen4Tokenizer` (lição registrada: fallback silencioso).

**Manifest** `docs/tasks/TASK-002-artifacts/dumps/v2/CAPTURE_MANIFEST.json`: commit e árvore MTPLX, método de extração, versões (python, mlx, mlx_lm, numpy), env `MTPLX_*` completo (mesmo vazio), `resolved_sha` de `$PACK/.mtplx-source.json`, sha256 de `config.json` e `model.safetensors.index.json`, sha256 do próprio script, prompts, ids, `eos_token_id=248044`, e para cada arquivo `{path, shape, dtype, sha256}`. Inclui também timestamp, duração e `mx.default_device()`.

**Arquivos:** `docs/tasks/TASK-002-artifacts/capture_blocks_v2.py`, `docs/tasks/TASK-002-artifacts/dumps/v2/*.json`; dumps em `$LLMH_DUMPS` (fora do repo).

**Gate**
```bash
cd /Users/shibuka/Projetos/llm-homelab
lockf -k /tmp/llmh-pack.lock env PYTHONPATH=/tmp/mtplx-clean-v2 /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-002-artifacts/capture_blocks_v2.py --out ~/.cache/llm-homelab/dumps/v2 --prompts P1,P2,P3 --decode-steps 1 --greedy 32
/Users/shibuka/Projetos/mtplx/.venv/bin/python -I docs/tasks/TASK-002-artifacts/capture_blocks_v2.py --self-check ~/.cache/llm-homelab/dumps/v2
```

**Aceite (`--self-check`, só numpy, sem MLX)**
- P1 `layer_{00..04,39}_out` e `logits` iguais aos v1 (`max_abs == 0`, ou ≤1 ULP bf16 se o kernel não for determinístico; nesse caso, reportar).
- Consistência interna em P2: `layer_in[i] == layer_out[i-1]` bit a bit. Também `hc_attn_in[i] == layer_in[i]` (ou `== layer_in+ple_out` na camada 1) e `layer_out ≈ hc_mlp_in + moe_out⊗inject_mlp` com `rel_l2 ≤ 1e-2`.
- Mixer recomputado em numpy (lógica de E1) a partir de `layer_out[39]` de P2/P3 vs logits capturados: KL ≤ 1e-3.
- Todos os arquivos da lista fixa existem; o sha256 do manifest confere.

**NÃO fazer:** editar arquivos em `/tmp/mtplx-clean-v2` ou no repo MTPLX; ligar `local.mtplx.qwen4`; capturar prompt >2048 tokens (fica para S10); usar `MTPLX_*` não default sem registrar.

---

### S3a — HC por camada (read/write)

**Fórmula** (`qwen4_exp.py:1351-1366` eager, `594-627` write, `688-705` GroupedRMSNorm):
- `normed = rmsnorm_por_grupo_de_2048(hyper) * hc_norm.weight[8192]`, com eps 1e-6 dentro de `mean(x²)+eps`.
- `mix = sigmoid(up · silu((down · normed) / 4))`, com `[8192]` vista como `[4,2048]`.
- `mixed = mean_s(mix[s] ⊙ normed[s])` → `[2048]`.
- `inject = 2·sigmoid((block_inject · normed) / 4)` → `[4]`.
- Write: `hyper'[s] = hyper[s] + inject[s] · block_out`. Soma sobre o `hyper` **não normalizado**.
- Tensores: `language_model.model.layers.{i}.{attn,mlp}_hyper_connection.{hc_norm.weight[8192], input_mix_weight_down.weight[256,8192], input_mix_weight_up.weight[8192,256], block_inject_weight.weight[4,8192]}`, todos BF16.

**Arquivos:** `engine/crates/model/src/hc.rs` (estender: `hc_read`, `hc_write`, `HcWeights::load(pack, layer, which)`), `engine/crates/model/tests/parity_s3a_hc.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3a_hc -- --ignored --nocapture`

**Aceite (P2 e P2+decode, camadas 0 e 3, entrada = dump `hc_*_in`):** `mixed` e `inject` com `rel_l2 ≤ 1e-2`. `hc_write(hc_attn_in, gdn_out|qsa_out, inject_attn)` vs `hc_mlp_in` com `rel_l2 ≤ 1e-2`.

**NÃO fazer:** quebrar `gated_residual_mix_no_combine` (o S1 usa); implementar GDN/MoE.

---

### S3b — Bloco MoE

**Fórmula:** `qwen3_next.py:327-353` do venv mlx_lm, mais `qwen4_exp.py:1382-1475`, que roteia igual.
- `probs = softmax_f32(gate · x)` sobre 256 experts. Top-8 por prob: ordenação desc estável, empate → menor índice. `w = top/Σtop` (`norm_topk_prob=True`).
- Expert e: `down_e(silu(gate_e x) ⊙ up_e x)`. `gate/up` `[256,512,256]` U32 q4 g64 (in=2048), `down` `[256,2048,64]` U32 q4 g64 (in=512).
- Shared: `sigmoid(shared_expert_gate · x) · down_s(silu(gate_s x) ⊙ up_s x)`. Pesos q8 g64; `shared_expert_gate` é `[1,512]` U32 q8 (in=2048).
- `y = Σ w_e·expert_e(x) + shared`.

**Arquivos:** `engine/crates/model/src/moe_block.rs`, `engine/crates/model/tests/parity_s3b_moe.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture`

**Aceite (P2, camadas 0,3,39, entrada = `moe_in`)**
- `router_probs` com `rel_l2 ≤ 1e-2`.
- Conjunto top-8 igual ao `topk_idx` em ≥ 99% das linhas. Linhas divergentes só são aceitas se o gap prob8−prob9 da referência for < 1e-3 (listar).
- `moe_out` com roteamento **forçado** pelos `topk_idx` da referência: `rel_l2 ≤ 1e-2`.
- `moe_out` com roteamento próprio: `rel_l2 ≤ 1e-2` (informativo se houver empate).

**NÃO fazer:** tocar o `moe.rs` toy; materializar experts inteiros.

---

### S3c — Bloco GDN (linear attention) com estado

**Fórmula:** `qwen4_exp.py:797-1016` (ramo eager 896-931, norm 1015, `SigmoidRMSNormGated` 708-732), `qwen3_5.py:86-130` para shapes, `gated_delta.py:9-11` (`compute_g`), `127-169` (passo) e `242-244` (repeat de cabeças).
1. `qkv = in_proj_qkv·x` `[8192]` (q4), `z = in_proj_z·x` `[4096]` (q4), `b = in_proj_b·x` `[32]`, `a = in_proj_a·x` `[32]` (q4; `[32,256]` U32 → in=2048).
2. Conv depthwise causal k=4 com estado `[3,8192]` (zeros no início): `out[t,c] = Σ_j w[c,j,0]·in[t+j,c]` sobre `concat(state, qkv)`, seguido de `silu`. O novo estado são as últimas 3 linhas do input **pré-conv**. `conv1d.weight` `[8192,4,1]` BF16.
3. Split `[2048 | 2048 | 4096]` → `q[16,128]`, `k[16,128]`, `v[32,128]`.
4. `q = 128^-0.5 · l2norm(q)`, `k = l2norm(k)`, com `l2norm(x) = x·rsqrt(Σx² + 1e-6)` em f32 (`:925-931`; **não** é rms_norm).
5. Repeat de cabeças: a cabeça v `h` usa q/k da cabeça `h/2`. `mx.repeat` duplica de forma consecutiva: 0,0,1,1,…
6. `g = exp(−exp(A_log)·softplus(a + dt_bias))`, `beta = sigmoid(b)`. `A_log`, `dt_bias` `[32]` BF16 → f32.
7. Por token e cabeça (estado `S[32][128 v][128 k]` f32):
   - `S *= g`
   - `kv = S·k` (soma em k)
   - `δ = (v − kv)·beta`
   - `S += δ ⊗ k`, ou seja `S[v][k] += δ[v]·k[k]`
   - `y = S·q`
8. `y_h = rmsnorm(y_h, eps 1e-6)·norm.weight[128] · sigmoid(z_h)` por cabeça, e `out = out_proj·flatten(y)` (q8, `[2048,1024]` U32 → in=4096).

**Arquivos:** `engine/crates/model/src/gdn.rs` (`GdnState{conv,rec}`, `gdn_forward(pack, layer, x[S,2048], &mut state)`), `engine/crates/model/tests/parity_s3c_gdn.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3c_gdn -- --ignored --nocapture`

**Aceite (P2, camadas 0 e 2)**
- **Recorrência isolada** (entradas = dumps `q,k,v,a,b` da referência): `rec_state` final `rel_l2 ≤ 1e-4` (f32 puro, tolerância fp32 da TASK-002 C4) e `y` `rel_l2 ≤ 1e-2` (a referência sai em bf16).
- **Bloco completo** (`gdn_in` → `gdn_out`): `rel_l2 ≤ 1e-2`. `conv_state` `rel_l2 ≤ 1e-2`.
- **Decode** (estado do prefill P2 + 1 token) vs dump `P2+decode`: `gdn_out` `rel_l2 ≤ 1e-2`.
- Auto-consistência: `prefill(P2[0..16])` == `prefill(P2[0..15]) + decode(P2[15])` com `rel_l2 ≤ 1e-5`.

**NÃO fazer:** portar kernels fused (`gdn_step_fused`, `gdn_conv_norm`); implementar snapshot/rollback (Fase 3).

---

### S3d — Camada 0 completa (composição)

**Fórmula do `DecoderLayer`** (`qwen4_exp.py:6371-6387`):
1. `[PLE se houver]`
2. `(m, hyp, inj) = attn_hc.read(h)`
3. `bo = gdn|qsa(m)`
4. `hyp = hyp + bo⊗inj`
5. `(m2, hyp, inj2) = mlp_hc.read(hyp)`
6. `h' = hyp + moe(m2)⊗inj2`

Entrada do modelo: `h = tile(embed(ids), 4)`, isto é, `[e,e,e,e]` (`:6576`).

**Arquivos:** `engine/crates/model/src/decoder.rs` (`DecoderLayer::forward(&mut self, h[S,8192], ids, &mut LayerState)`, com enum de estado por tipo), `engine/crates/model/tests/parity_s3d_layer0.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3d_layer0 -- --ignored --nocapture`

**Aceite**
- P2 camada 0 teacher-forced (`layer_in[0]` → `layer_out[0]`): `rel_l2 ≤ 1e-2`.
- P1 a partir de `tile(embed)` vs `layer_00_out.npy` v1: `rel_l2 ≤ 1e-2`.
- Reportar os dois modos de `Precision`.

**NÃO fazer:** implementar PLE ou QSA aqui; o `decoder.rs` só aceita camadas GDN sem PLE nesta fatia (`bail!` nas outras).

---

### S4a — PLE (camada 1) + gather do sidecar

**Fórmula:** `qwen4_exp.py:6256-6351` (PLELayer), `5808-5852` (`_ngram_rows_np`), `5854-5906` (NGramEmbedding, shift com EOS), `5254-5296` (hash/primos, só para entender: os valores vêm do pack), `5318-5332` e `5738-5772` (sidecar e dequant).
- **Constantes do pack (I64):** `layers.1.ple.ple_embedding.{layer_multipliers[3], ngram_heads_vocab_sizes[16], ngram_heads_offsets[16]}`. `eos = 248044` (`text_config.eos_token_id`), `context_len = 2`, histórico inicial `[eos, eos]`.
- **Shift(s)** sobre `hist = prev ++ ids`: vale `hist[p−s]` se `p−s ≥ 0` **e** a posição dentro do segmento for ≥ s; caso contrário vale `eos`. Segmento = após o último EOS **anterior** a p.
- Para `n ∈ {2,3}`: `mixed = sh0·m0 ^ sh1·m1 (^ sh2·m2)` em **i64 com `wrapping_mul`**. Para cada uma das 8 cabeças daquele n: `row = mixed.rem_euclid(size_h) + off_h`. A ordem é as 8 cabeças de n=2 seguidas das 8 de n=3 → 16 linhas/token.
- **Gather:** `ngram.weight[row]` (16 U32 = 128 valores q4), `scales[row]`/`biases[row]` (4 BF16, g32) → 128 f32. Concatenar as 16 → `emb[2048]`. mmap de `$PACK/ngram-table.safetensors` (12.8 GB, nunca materializar).
- **PLE:**
  - `key = norm_key(key_proj·emb)` `[8192]`, com GroupedRMSNorm por 2048 e `key_proj` `[8192,2048]` BF16.
  - `value = value_proj·emb` `[2048]` (BF16).
  - `query = norm_query(h)` `[8192]`.
  - `gate_s = ⟨key_s, query_s⟩/√2048`, depois `gate_s = sqrt(max(|gate_s|,1e-6))·sign(gate_s)`.
  - `gated_s = value·sigmoid(gate_s)` → `[4,2048]` achatado `[8192]`.
  - `conv = silu(depthwise_conv_dilatada(norm_conv(gated)))` com k=4, dilation=3, estado `[9,8192]` (zeros no início) e `conv_weight` `[8192,4,1]`.
  - `ple_out = gated + conv`. Na camada: `h = h + ple_out` **antes** do `attn_hc.read`.
- Estado PLE: `conv[9,8192]` e `hist[2]` (últimos 2 ids).

**Arquivos:** `engine/crates/model/src/ple.rs`, `engine/crates/model/tests/parity_s4a_ple.rs`. O `loader` já suporta I64 e não precisa mudar. Se faltar um acessor, pedir ao coordenador em vez de editar.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4a_ple -- --ignored --nocapture`

**Aceite**
- `ple_rows` (P1, P2, P2+decode) **idênticos inteiro a inteiro**.
- `ple_emb` `rel_l2 ≤ 1e-3` (dequant determinística).
- `ple_out` (entrada = `ple_in`) `rel_l2 ≤ 1e-2`.
- Teste unitário de EOS no meio do prompt (sintético, comparado com a fórmula numpy de `_ngram_rows_np` copiada no teste como vetor esperado).

**NÃO fazer:** pread ou prefetch com threads (otimização deferida); carregar o sidecar inteiro.

---

### S4b — QSA denso (camadas 3, 7, …, 39), RoPE parcial, KV cache

**Fórmula:** `qwen4_exp.py:4940-5243` (Attention), `4978` (split q/gate), `442-457` (`_apply_partial_rope`), `191-213` e `299-311` (inv_freq/cos/sin), `5226-5243` (máscara + SDPA), `4589-4590` (denso quando T ≤ 2048), `attention_math.py:39-45` (gate).
1. `q_proj` `[8192,512]` U32 q8 → `[16 cabeças, 512]`. Por cabeça, os primeiros 256 são **q** e os 256 seguintes são **gate**; `gate` achatado vira `[4096]`.
2. `k = k_proj·x` `[2,256]`, `v = v_proj·x` `[2,256]` (q8).
3. `q_norm`/`k_norm`: RMSNorm por cabeça (256) com peso, eps 1e-6.
4. RoPE parcial: `rot = 64` (head_dim 256 × 0.25). `inv_freq[i] = 1/(1e7^(2i/64))` para i<32. `ang = pos·inv_freq`, e cos/sin = `concat(ang,ang)`. Sobre `x[:64]`: `x·cos + rotate_half(x)·sin`, com `rotate_half = [−x[32:64], x[0:32]]`. O resto passa intacto. `pos = offset_do_cache + t`. Em texto, o mRoPE intercalado equivale à RoPE simples (`qwen4_exp.py:26-29`).
5. GQA: a cabeça q `h` usa a kv `h/8`. `scale = 1/16`. Máscara causal. Softmax em f32.
6. `out[4096] · sigmoid(gate)` → `o_proj` `[2048,1024]` U32 q8 (in=4096).
7. KV cache contíguo por camada (append). **Indexer:** não computar; `bail!` se `T > 2048`.

**Arquivos:** `engine/crates/model/src/{qsa.rs,kvcache.rs}`, `engine/crates/model/tests/parity_s4b_qsa.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4b_qsa -- --ignored --nocapture`

**Aceite (P2 e P2+decode, camadas 3 e 7)**
- q/k pós-RoPE vs dumps de `_verify_sdpa`: `rel_l2 ≤ 1e-2`.
- `qsa_out` (entrada = `qsa_in`): `rel_l2 ≤ 1e-2`.
- Decode com cache de P2: `rel_l2 ≤ 1e-2`.
- Unitário: RoPE na posição 0 é identidade; na posição p, a norma é preservada (±1e-6).

**NÃO fazer:** tocar o `rope.rs`/`attn.rs` toy; implementar pooled/raw_keys/top-k de blocos (S10).

---

### S4c — Camadas 0–4 (GDN, PLE, GDN, QSA, GDN)

**Escopo:** o `decoder.rs` passa a aceitar os três tipos (consumindo S3d, S4a, S4b). `model40.rs::forward_layers(range)`.

**Arquivos:** `engine/crates/model/src/{decoder.rs,model40.rs}`, `engine/crates/model/tests/parity_s4c_layers04.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4c_layers04 -- --ignored --nocapture`

**Aceite**
- P2 teacher-forced, camadas 0–4 uma a uma: `rel_l2 ≤ 1e-2` cada.
- Free-running de `tile(embed)` até a camada 4: `layer_04_out` com `rel_l2 ≤ 2e-2`.
- P1 vs `layer_0{0..4}_out.npy` v1: `rel_l2 ≤ 2e-2`.

**NÃO fazer:** encadear 40 camadas (é a S5a).

---

### S5a — 40 camadas, prefill, logits

**Arquivos:** `engine/crates/model/src/model40.rs` (`Qwen4Model::open(pack)`, `prefill(ids) -> logits [S,V]` ou só o último), `engine/crates/model/tests/parity_s5a_full.rs`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture`

**Aceite**
- P2 teacher-forced: as 40 camadas com `rel_l2 ≤ 1e-2`. Listar a pior.
- P1: logits vs `logits_last.npy`, top-1 = 11 e KL ≤ 1e-3.
- P3 (tokens teacher-forced, todas as posições): **KL médio ≤ 1e-3**, **top-1 ≥ 99.5%**. Posições com margem top1−top2 da referência < 2 ULP bf16 do top1 contam como quase-empate e ficam fora do denominador, mas são registradas. Logits `rel_l2 ≤ 1e-2`.
- Se F32 falhar e `Bf16Emu` passar, o gate passa em `Bf16Emu` e isso é registrado. Se ambos falharem, escalar com o pior bloco identificado pelo teacher-forcing.
- Medição: tempo de prefill de P3 e RSS de pico (`/usr/bin/time -l`).

**NÃO fazer:** decode, sampler ou server.

---

### S5b — Decode incremental, cache e greedy

**Escopo:** `Qwen4Model` implementa `LmEngine` (S0): `prefill`, depois `decode` com estados GDN, PLE e KV. `max_context = 2048`.

**Arquivos:** `engine/crates/model/src/{model40.rs,kvcache.rs}`, `engine/crates/model/tests/parity_s5b_decode.rs`, `engine/crates/model/src/bin/generate_cli.rs` (novo; `--pack --ids|--prompt --n --greedy`).

**Gate**
```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s5b_decode -- --ignored --nocapture
lockf -k /tmp/llmh-pack.lock cargo run --release -p model --bin generate_cli -- --pack "$PACK" --dump-ids ~/.cache/llm-homelab/dumps/v2/P3/ids.npy --n 32 --greedy
```

**Aceite**
- Consistência: `prefill(x[0..N])` vs `prefill(x[0..N-1]) + decode(x[N-1])` com logits `rel_l2 ≤ 1e-4` em P3.
- Greedy de 32 tokens a partir de P3 **idêntico** ao da referência até o primeiro passo em que a margem ref < 2 ULP bf16. Divergência depois desse ponto é aceita e registrada.
- `decode` com T>2048 devolve erro tipado (não panic).
- Registrar s/token de decode (média de 32).

**NÃO fazer:** MTP, snapshot/rollback, KV paginado ou quantizado.

---

### S6a — Sampler completo (puro, paralelizável desde já)

**Ordem** (MTPLX `generation.py:8179-8190`, `sampling.py:58,235,255,301`):
1. `repetition_penalty` em todos os tokens do prompt e da completion (logit>0 divide, <0 multiplica).
2. `presence_penalty` / `frequency_penalty`.
3. temperatura, com `temp ≤ 0` → argmax.
4. top-k com ordem determinística (empate → menor índice).
5. top-p.
6. `min_p` sobre a distribuição já moldada.
7. Sorteio com RNG semeado (SplitMix64/ChaCha, documentado).

Defaults (SPEC-001): temp 1.0, top_p 0.95, top_k 20, min_p 0, presence 0, repetition 1.0, seed null (aleatório).

**Arquivos:** `engine/crates/model/src/sampler.rs`, `engine/crates/model/tests/sampler.rs`.

**Gate:** `cd engine && cargo test --release -p model --test sampler`

**Aceite**
- Vetores sintéticos com resultado esperado à mão para cada controle.
- Mesma seed → mesma sequência (100 draws).
- `top_k=1` ≡ argmax. `top_p=1, top_k=0, min_p=0, temp=1` reproduz o softmax (χ² com 10⁵ amostras num vocab de 8, p>0.01).
- NaN/Inf → erro tipado.

**NÃO fazer:** tocar o forward ou o server.

---

### S6b — Server: thread do motor, SSE, non-stream e stop

**Escopo**
- O `server` passa a depender de `model` e `tokenizer`.
- Uma thread dedicada é dona do `Box<dyn LmEngine>` (sem `spawn_blocking` por token). Fila de 1 request em voo: se ocupado, `429` ou espera (documentar).
- Request → `Qwen4ChatEncoder` → ids → prefill → loop decode com sampler.
- Stop: ids `<|im_end|>` e EOS (`248044`, mais os do `generation_config.json`), `max_tokens` → `finish_reason="length"`.
- Detokenização incremental segura para UTF-8 (não emitir bytes parciais).
- `usage.{prompt_tokens, completion_tokens}`, `data: [DONE]`. `/health` → `{ok:true, model}` (SPEC-001).
- Prompt + `max_tokens` > 2048 → `400` com mensagem.

**Arquivos:** `engine/crates/server/src/{lib.rs,engine_thread.rs,detok.rs}`, `engine/crates/server/src/bin/serve.rs` (novo), `engine/crates/server/Cargo.toml`, `engine/crates/server/tests/api_mock.rs`.

**Gate:** `cd engine && cargo test --release -p server` (com `MockEngine`).

**Aceite:** os testes com `MockEngine` cobrem stream e non-stream, stop por EOS, `length`, usage correto, 400 de contexto, UTF-8 multi-byte dividido entre tokens e `[DONE]` final.

**NÃO fazer:** ligar o modelo real (S6d); tool_calls (S7b).

---

### S6c — Thinking on/off, reasoning_content e budget

**Escopo**
- Precedência on/off e teto conforme SPEC-001 ("Thinking parameters"). Mapeamento `reasoning_effort` via `mtplx/reasoning_effort.py:46-55` (`medium→low`; inválido → 400).
- Separação na saída por **ids** de `<think>`/`</think>` (o parser de `encoding_qwen4.py:743-800` serve de referência).
- `reasoning_content` em delta SSE separado.
- `usage.completion_tokens_details.reasoning_tokens`.
- **Budget:** ao atingir N tokens de raciocínio sem `</think>`, força o id de `</think>` como próximo token (semântica de `mtplx/thinking_guard.py`; política em `server/openai.py:39716-39750` e `39918-39972`). Abaixo do budget, o decode fica bit-exato.

**Arquivos:** `engine/crates/server/src/{thinking.rs,lib.rs}`, `engine/crates/server/tests/thinking_mock.rs`.

**Gate:** `cd engine && cargo test --release -p server --test thinking_mock`

**Aceite**
- Com thinking off, o encoder produz o prompt golden (reusar os casos `off` dos goldens do encoder) e a resposta tem **0** reasoning tokens.
- O budget força `</think>` exatamente no passo N (MockEngine que nunca fecha `</think>`).
- Precedência coberta com ≥8 combinações de request.

**NÃO fazer:** `min_thinking_tokens` (experimental, fora do MVP).

---

### S6d — Integração com o motor real

**Arquivos:** `engine/crates/server/src/bin/serve.rs`, `engine/crates/server/tests/api_real.rs` (`#[ignore]`).

**Gate**
```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test api_real -- --ignored --nocapture
```
O teste sobe o server em uma porta efêmera e faz `POST /v1/chat/completions` com `temperature=0`, `max_tokens=16`, stream e non-stream, thinking off.

**Aceite**
- Os tokens gerados batem com o greedy da S5b para o mesmo prompt.
- SSE válido terminando em `[DONE]`.
- Startup do server (até o `/health` responder) < 30 s. Registrar o tempo.

---

### S7a — Parser de tool-call + goldens (puro, paralelizável desde já)

**Escopo**
- Porte de `parse_assistant_response_ids` + `_parse_parameters` (`$PACK/encoding_qwen4.py:725-800`, regex `_PARAMETER_RE`/`_TOOLCALL_RE`).
- O formato é `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`. Valores passam por `json.loads` com fallback para string.
- Gerador de goldens em Python (só CPU, **sem carregar modelo**): ≥30 casos com texto puro, think + texto, 1 e N tool calls, parâmetro JSON, parâmetro com newline, markup inválido → erro, `<|im_end|>` terminal opcional.

**Arquivos:** `engine/crates/tokenizer/src/toolcall.rs` (+ `pub mod` no `lib.rs` do tokenizer), `engine/crates/tokenizer/tests/golden_toolcall.rs`, `docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py`, `docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json`.

**Gate**
```bash
cd /Users/shibuka/Projetos/llm-homelab && PYTHONPATH=/tmp/mtplx-clean-v2 /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-002-artifacts/generate_toolcall_goldens.py
cd engine && cargo test --release -p tokenizer --test golden_toolcall -- --ignored --nocapture
```

**Aceite:** **100%** dos goldens (`reasoning_content`, `content`, `tool_calls[].name/arguments` iguais após normalização JSON canônica; erros nos mesmos casos).

---

### S7b — tool_calls na API + e2e smoke

**Escopo**
- `tools`/`tool_choice` são repassados ao encoder (já suportado).
- Na saída, o parser S7a gera `message.tool_calls` (non-stream) e deltas `tool_calls[{index,id,function{name,arguments}}]` (stream: emitir na finalização do bloco `</tool_call>`), com `finish_reason="tool_calls"`.
- `tool_choice:"none"` → nenhuma chamada.

**Arquivos:** `engine/crates/server/src/{toolcalls.rs,lib.rs}`, `engine/crates/server/tests/{toolcalls_mock.rs,toolcalls_real.rs}`.

**Gate:** `cargo test --release -p server --test toolcalls_mock` e `lockf -k /tmp/llmh-pack.lock cargo test --release -p server --test toolcalls_real -- --ignored --nocapture`.

**Aceite:** os testes mock passam. No real, um prompt com 1 tool (`get_weather(city)`) e pergunta explícita, `temperature=0`, thinking off, produz 1 `tool_call` parseável com `name=="get_weather"`. Se o modelo não chamar, registrar a saída: é aceito como smoke **só** se o mesmo prompt no MTPLX também não chamar (rodar a referência em janela de lock separada).

---

### S8 — Baseline de desempenho + otimização CPU barata + ADR de rota

**Escopo**
- Medir decode tok/s (média de 64 tokens, warm), prefill tok/s (P3), startup e RSS de pico.
- Otimizar `QLinear::forward`: scale/bias por grupo fora do loop interno, desempacotar 8 nibbles por u32 com shifts fixos, acumuladores f32×4 e `rayon` com chunk ≥ 64 linhas.
- Pré-converter os pesos HC BF16→f32 **não** é permitido (dobraria 676 MB); usar leitura bf16 direto.
- Escrever `docs/ADRs/003-rota-gpu-mvp.md` com números e recomendação: Metal direto (spike mediu 314 GB/s em Rust) vs mlx-c (ainda SIGSEGV, sem benchmark).

**Arquivos:** `engine/crates/model/src/qlinear.rs`, `engine/crates/model/tests/bench_s8.rs`, `docs/benchmarks/2026-12-1x-engine-cpu-baseline.md`, `docs/ADRs/003-rota-gpu-mvp.md`.

**Gate:** `lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test bench_s8 -- --ignored --nocapture`, e a S5a/S5b reexecutadas verdes (sem regressão de paridade).

**Aceite:** relatório com números. Paridade S5a e S5b inalterada (mesmos números ±1e-6). Meta informativa: ≥3 tok/s de decode em CPU.

**NÃO fazer:** começar kernels Metal nesta fatia.

---

## 3. Detalhes arquiteturais críticos por fatia (colar nas specs)

Todos os caminhos são relativos a `/tmp/mtplx-clean/mtplx` (equivalente a `mtplx@3e6782b2`). `V=/Users/shibuka/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx_lm/models`.

| Fatia | Onde ler | O que importa |
|---|---|---|
| Todas | `models/qwen4_exp.py:30-35` | Norms zero-centrados no HF são **+1 no sanitize**. O pack já está convertido (E5). A norm gated do GDN é armazenada centrada em 1 e não é deslocada. |
| Todas | `models/qwen4_exp.py:7551-7590` (`quant_predicate`) | 8-bit g64: embed, lm_head, `linear_attn.out_proj`, `mlp.gate`, `shared_expert*`, `indexer.index_qk_proj`. BF16 sem quantização: HC (`input_mix_*`, `block_inject`), `ple.key_proj/value_proj`. O resto é 4-bit g64 no trunk. QSA q/k/v/o são q8 conforme o manifest (in=2048 → 512 u32). Inferir bits pelo shape. |
| Todas | `models/qwen4_exp.py:6568-6609`, `6868-6895` | `embed → tile×4 → 40× DecoderLayer → hyper_connection_mixer (sem combine) → lm_head`. **Sem `model.norm`**, sem tie. |
| S1/S3a | `:688-705` GroupedRMSNorm; `:1165-1177` init; `:1351-1366` read eager; `:594-627` write | Fórmulas da S3a. A divisão por `hc_count=4` acontece **antes** do silu e **antes** do sigmoid do inject. |
| S3b | `$V/qwen3_next.py:327-353`; `$V/switch_layers.py` (SwitchGLU: `down(silu(gate)·up)`); `models/qwen4_exp.py:1382-1475` | softmax "precise" em f32 sobre os 256 experts **antes** do top-k; renormalização; shared com gate sigmoid (`attention_gate` = `out·sigmoid(gate)` fora do verify, `attention_math.py:39-45`). |
| S3c | `models/qwen4_exp.py:780-795` (docstring do l2norm), `797-1016`; `$V/qwen3_5.py:86-130`; `$V/gated_delta.py:9-11, 127-169, 214-260` | l2norm com eps **dentro** de Σx² (não rms_norm); escala `128^-0.5` só em q; repeat de cabeça consecutivo; estado `[Hv,Dv,Dk]` f32; `y.astype(q.dtype)`, então a ref sai bf16. Shapes: `in_proj_qkv [8192,256]U32`, `in_proj_z [4096,256]`, `in_proj_a/b [32,256]`, `conv1d [8192,4,1]BF16`, `A_log/dt_bias [32]`, `norm [128]`, `out_proj [2048,1024]U32 q8`. |
| S4a | `models/qwen4_exp.py:6256-6351` (PLELayer), `5808-5852` (`_ngram_rows_np`), `5854-5906` (shift com EOS), `5254-5296` (hash/primos), `5298-5343` + `5738-5772` (sidecar + `mx.dequantize`), `124-135` + `149-177` (TextArgs: `ple_layer_ids` 1-indexed → camada 1) | Constantes I64 do pack; `eos=248044`; `context_len=2`; `rem_euclid`/`wrapping_mul`; conv dilatada `k=4, d=3`, estado 9; ordem das cabeças; PLE soma em `h` **antes** do HC. Sidecar: `ngram.weight [160003584,16]U32`, `scales/biases [160003584,4]BF16`, q4 g32, dim 128. |
| S4b | `models/qwen4_exp.py:4889-4921` (init), `4940-5243` (forward), `4978` (split q/gate por cabeça), `442-457` (RoPE parcial rotate_half), `191-213` + `299-311` (inv_freq e tabelas), `5226-5243` (máscara causal + SDPA), `4580-4590` (denso ≤2048), `3087-3170` (`QSACache`/`QSAKVCache`) | `rot=64`, θ=1e7, `attention_scaling=1.0` (rope_type default), GQA 16/2, scale 1/16, gate sigmoid no output. |
| S10 (deferido) | `:3381-3437`, `3441-3459` (pool), `3738-3800` (`_select_eager`: relu-score/√128, tie-break −1e-12·blk), `4501-4664`, `4814-4870` | Indexer `index_qk_proj [640,512]U32 q8` = (4+1)×128, `q/k_layernorm[128]`, RoPE própria nos blocos pooled. |
| S5b | `$V/cache.py` (ArraysCache/KVCache), `models/qwen4_exp.py:6967-6980` (`make_cache`) | Slots por camada: GDN `[conv, rec]`, camada 1 `[conv, rec, ple_conv, ngram_hist]`, QSA `QSACache`. |
| S6a | `generation.py:8131-8176`, `8179-8190`; `sampling.py:58-70, 235-300, 301-347` | Ordem dos controles e tie-break do top-k. |
| S6c | `reasoning_effort.py:46-55`; `server/openai.py:39716-39750`, `39918-39972`; `thinking_guard.py`; `constrained.py:221-350` (ids de think) | Precedência, budget e marcadores. |
| S7a | `$PACK/encoding_qwen4.py:63-65` (tags), `455-482` (render de tool_call), `725-800` (parser) | Formato XML-ish e parse por **ids de controle**. |

---

## 4. Paralelização segura

**Recurso exclusivo:** pack/GPU/RAM, via o lock `/tmp/llmh-pack.lock`. Com o lock, *implementação* pode correr em paralelo; só a *execução* de testes `--ignored` e da captura é serializada.

| Onda | Em paralelo | Conflito de arquivos | Conflito de recurso |
|---|---|---|---|
| A | **S0**, **S2**, **S6a**, **S7a** | Nenhum: S0 (harness_io, model/qlinear, precision, engine_api, stubs), S2 (script Python), S6a (`sampler.rs`), S7a (tokenizer/toolcall). Atenção: S0 e S6a tocam ambos `crates/model`, e o S6a **não** edita `lib.rs` nem `Cargo.toml`. | O S2 segura o lock durante a captura (~10–30 min). S0/S6a/S7a não precisam do pack, exceto o bench `--ignored` do S0, que espera o lock. |
| B (após S0+S2) | **S1**, **S3a**, **S3b**, **S3c**, **S4a**, **S4b**, e **S6b** (com Mock) | Arquivos disjuntos (stubs criados no S0). `hc.rs` só na S3a; `kvcache.rs` só na S4b. | Testes reais serializados pelo lock. Cada um lê só os pesos das próprias camadas, então RAM não é problema. |
| C | **S3d** → **S4c** → **S5a** → **S5b** (sequencial); em paralelo **S6c** e **S7b-mock** | `decoder.rs`/`model40.rs` têm um dono por vez | Lock |
| D | **S6d** → **S7b-real** → **S8** | — | Lock; o S8 mede com a máquina ociosa (sem outra fatia rodando testes) |

Regras extras: (i) nenhum worker roda `cargo clean` nem apaga `$LLMH_DUMPS`; (ii) ao rodar o MTPLX de referência (S2, ou o fallback da S7b), nenhum teste Rust real roda junto (o lock garante); (iii) sem Ollama/llama-server na máquina durante as ondas B–D.

---

## 5. Definição realista de "MVP concluído" (orçamento: uma sessão longa)

O `MVP.md` mistura correção funcional com metas de desempenho e qualidade que dependem da rota GPU (Fase 4). Proponho dividir em **MVP-α (CPU-oracle, fecha nesta sessão)** e **MVP-β (gate oficial do MVP.md)**.

### Must-have do MVP-α

| # | Item | Gate | Por quê |
|---|---|---|---|
| 1 | Forward 40 camadas (GDN, PLE, QSA denso, HC, MoE) em Rust CPU | S5a: 40/40 camadas teacher-forced `rel_l2 ≤ 1e-2`; P3 com KL ≤ 1e-3 e top-1 ≥ 99.5% | É o núcleo da Fase 0 ("paridade é o método"). Sem isso, nada acima tem valor. |
| 2 | Decode incremental com estado e greedy idêntico até quase-empate | S5b | É o critério de greedy do MVP.md e garante a correção do cache. |
| 3 | API real `/v1/chat/completions` stream e non-stream, `/v1/models`, `/health`, stop ids, usage | S6b + S6d | Funcionalidades MVP 6 e 7. |
| 4 | Sampler completo e determinístico por seed | S6a | Funcionalidade MVP 4. Puro e barato. |
| 5 | Thinking on/off (0 reasoning tokens com off) + `reasoning_content` + budget | S6c | Funcionalidade MVP 5. O encoder já está pronto. |
| 6 | Parser de tool-call 100% golden + `tool_calls` na API + 1 smoke e2e | S7a + S7b | Funcionalidade MVP 9 (o parser golden é critério do MVP.md). |
| 7 | Baseline medido (tok/s, prefill, startup, RSS) + ADR de rota GPU | S8 | Sem número não há decisão. |

### Deferível para MVP-β ou fases seguintes

| Item | Para onde | Justificativa |
|---|---|---|
| **≥ 40 tok/s** | MVP-β, rota GPU (Fase 4: Metal direto ou mlx-c) | ~3 GB/token. A CPU dá ~3–7 tok/s otimista. O teto de banda de CPU (~35 tok/s) não se atinge em Rust escalar. O spike Metal (314 GB/s) torna ~100 tok/s plausível, mas isso é semanas de kernels. |
| LiveBench `s2_kv_wal` e tool-calling e2e com N ≥ 36 e δ=20 pp | MVP-β | 36+ tarefas com raciocínio a ~0.2–0.5 s/token levam dias. Depende do item acima. |
| Indexer QSA para contexto > 2048 | S10, antes do MVP-β | Exato e denso até 2048 (E7). Basta o cap com erro claro no MVP-α. Precisa de dump P4 > 2048 tokens. |
| Memória de pico ≤ MTPLX (ASR-001) | MVP-β | Medida no S8 como informação. O mmap do oracle já tende a ficar abaixo, mas o protocolo de 65.536 de contexto exige o indexer. |
| KV paginado/quantizado, snapshot/rollback, prefix cache | Fase 3 | Fora do MVP.md, exceto "KV básico", que é coberto. |
| MTP, `min_thinking_tokens`, rope scaling | Fase 5 / experimental | Já fora do MVP.md. |
| Prefetch/pread em threads do sidecar n-gram | Fase 4 | Só desempenho. |
| Correções de docs (SMOKE_VS_PARIDADE 35/11 → 55/12; handoff; campo `bits` do manifest em BF16) | S9 (coordenador, ~15 min) | Não bloqueia nada. |

**Critério de encerramento da sessão:** S0–S8 com `worker_done` succeeded, `cd engine && cargo test --workspace` verde, os JSONs `compare_s*.json` presentes com `pass:true`, e o ADR-003 escrito. O MVP-β passa a ser o próximo épico, com o gate oficial do `MVP.md` inalterado.

**Se a sessão apertar,** a ordem de corte é: S8 parcial (só a medição, sem otimização) → S7b-real → S6c-budget. **Nunca** cortar S2 multi-token nem S4a (PLE), porque sem eles a paridade não prova nada.
