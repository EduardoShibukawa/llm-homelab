# IDXm — estudo de design: prefill em lote em produção, inclusive com o indexer

**Worker**: IDXm-design · **Dispatch**: `ctx_174d990cae24` · **Task**: `task_c1cac90a18df`
**Base**: HEAD `0f33555cd14be83ed10473dc9c79b527bae30009` — *"spec IDXm: prefill em lote em produção com indexer (TTFT)"*
**Escopo respeitado**: estudo **somente-leitura**. Nenhum compile, nenhum acesso a GPU, nenhum servidor, nenhum arquivo existente alterado. Única escrita: este relatório. Citações `arquivo:linha` são relativas à raiz do repositório; para o MTPLX, relativas a `/tmp/mtplx-clean-v2`.

---

## 0. Sumário executivo

1. **A premissa da spec — "o servidor não usa o prefill em lote" — está desatualizada.** `SpecMetalEngine::open` fixa `use_batched_prefill: true` de forma incondicional (`engine/crates/gpu/src/spec.rs:2505`) e `SpecMetalEngine::prefill` usa `prefill_batched_with_hidden_from` (`engine/crates/gpu/src/spec.rs:2697-2704`); o servidor cria o engine especulativo quando `mtp_depth > 0` (`engine/crates/server/src/bin/serve.rs:99-107`) e a ponte do servidor herda `LmEngine` (`engine/crates/server/src/engine_thread.rs:136-149`, com `SpecLmEngine: LmEngine` em `engine/crates/gpu/src/spec.rs:469`). **O lote denso já está em produção**; o que falta é o lote *com indexer* coberto pelos kernels e pelos gates da V12/V17.
2. **O gargalo provável do TTFT não é a GPU: é o *host* serializado com a GPU dentro do chunk.** O caminho em lote grava **um único command buffer por chunk** (`engine/crates/gpu/src/metal_engine.rs:930-931`, commit em `:1104`), e o gather do sidecar PLE (12,8 GB, páginas frias) roda no host **antes** de qualquer pixel de GPU (`engine/crates/gpu/src/prefill.rs:622` → `engine/crates/model/src/ple.rs:162-194`, com `MADV_WILLNEED` em `:205-218`). O caminho M=1, ao contrário, **sobrepõe** prep host e GPU com dois buffers em voo (`engine/crates/gpu/src/metal_engine.rs:1236-1284`). Isto é uma **hipótese a medir** (passo 1 do plano), não uma medição deste estudo.
3. **O caminho em lote com indexer existe, mas é um desvio, não o caminho da V12.** `prefill_batched_chunk` desvia para `BlkQsa::forward_rows` quando o indexer está ligado (`engine/crates/gpu/src/metal_engine.rs:1009-1019`), e esse ramo **não usa nenhum kernel da V12/V17** (nem `qmm_project`, nem `prefill_attention`) — logo **não tem cobertura de gate** (`engine/crates/gpu/tests/v12_prefill.rs:513,570` cobrem só o caminho denso) e **não tem paridade contra o oráculo CPU do indexer**.
4. **A etapa de score do indexer é `O(rows × n_blocks)` e materializa um plano f32 por camada.** `scores` é reservado como `capacity × max_blocks` f32 (`engine/crates/gpu/src/k_index.rs:545`) com `capacity = min(cap, 1024)` e `max_blocks = cap/ratio` (`engine/crates/gpu/src/blk_qsa.rs:163-170`): em 32K são **32 MiB por camada QSA × 10 camadas = 320 MiB residentes desde a abertura**, e o plano inteiro é reescrito a cada chunk (`engine/crates/gpu/src/k_index.rs:650`).
5. **A regra E1(b) pode endurecer exatamente no primeiro token do prompt**, porque é o *logits do prompt* que muda (o `lm_head` é avaliado só na última linha do chunk, `engine/crates/gpu/src/metal_engine.rs:1087-1104`) — e a ordem de soma do softmaxonline em lote (`k_attn_sparse_gqa`, `engine/crates/gpu/kernels/k_index.metal:1325`) é estruturalmente diferente da 2-pass do M=1 (`engine/crates/gpu/kernels/k_index.metal:1618`).
6. **Plano**: 9 passos (§6), cada um com o teste que o prova. O primeiro passo é de **diagnóstico** (medir onde o TTFT actually se perde), porque trocar o caminho antes de medir seria trocar no escuro.

---

## 1. Mapa do prefill atual

### 1.1 Caminho M=1 (o que o `LmEngine::prefill` faz)

| Passo | Arquivo:linha | O que faz |
|---|---|---|
| Trait | `engine/crates/model/src/engine_api.rs:3-11` | `LmEngine::prefill(&mut self, ids) -> Result<Vec<f32>>` (L6), `decode` (L8) |
| Implementação Metal | `engine/crates/gpu/src/metal_engine.rs:1829-1833` | `prefill_impl(ids, false)` + `sync_qsa_cache_lengths()` |
| Corpo | `engine/crates/gpu/src/metal_engine.rs:1208-1230` | `reset()`, valida ids e então **laço token a token**: `forward_token(id)` (L1221) + `history.push(id)` (L1227) |
| Modo planejado | `engine/crates/gpu/src/metal_engine.rs:1236-1284` | `prefill_double_buffered`: dois slots, `Recorder::new_concurrent` + `commit_in_flight` (L1252-1256) → **prep do host do token n+1 sobrepõe o GPU do token n** |
| Modo legado | `engine/crates/gpu/src/metal_engine.rs:1299-1339` / `:1340-…` | `forward_token_planned` / `forward_token_legacy` |
| Bloco QSA | `engine/crates/gpu/src/blk_qsa.rs:255-264` → `:274-442` | `forward` → `forward_rows` com `AttnMode::for_rows(rows)` (`Fused` para rows ≤ 4, `Unfused` acima, `engine/crates/gpu/src/blk_qsa.rs:456-462`) |
| Bloco GDN | `engine/crates/gpu/src/blk_gdn.rs` | recorrência por token |
| Bloco PLE | `engine/crates/gpu/src/blk_ple.rs` | gather do sidecar + conv1d + histórico n-gram **no host** |

No M=1 com indexer ligado, a camada QSA desvia para o ramo esparso dentro de `forward_rows`: `indexer_step` + `sdpa_sparse_2pass_opt` (`engine/crates/gpu/src/blk_qsa.rs:358-397`).

### 1.2 Caminho em lote denso (V12/V17)

| Elemento | Arquivo:linha | Detalhe |
|---|---|---|
| Entry point | `engine/crates/gpu/src/metal_engine.rs:570-611` | `prefill_batched`: `reset()`, chunks de `PREFILL_CHUNK = 1024` (`engine/crates/gpu/src/prefill.rs:72`), cauda < 128 linhas volta ao M=1 validado (`engine/crates/gpu/src/metal_engine.rs:586-608`) |
| Com hidden | `engine/crates/gpu/src/metal_engine.rs:678-748` | `prefill_batched_with_hidden_from`: mesma coisa + hiddens da janela MTP (`:710-716`) |
| Chunk | `engine/crates/gpu/src/metal_engine.rs:910-1130` | `prefill_batched_chunk`: 1 `Recorder`, 1 command buffer (`:930-931`, commit `:1104`) |
| Workspace | `engine/crates/gpu/src/prefill.rs:259-305` | `PrefillWorkspace`; `workspace_capacity(rows) = min(rows, 1024).max(128)` (`engine/crates/gpu/src/prefill.rs:282-283`) |
| Projeções | `engine/crates/gpu/src/prefill.rs:716-…` (`qmm_batch`), `:1337-1339` (`qmm_project`) | `qmm` com tile BM=128/BN=64 (split-k para matrizes estreitas) |
| MoE | `engine/crates/gpu/src/prefill.rs:1133-…` (`moe_layer`) | `gather_qmm_rhs` + ordenação de experts |
| GDN | `engine/crates/gpu/src/prefill.rs:838-950` | convolução + **delta-rule scan sequencial em T** num único dispatch (`:936-950`), escrevendo `state.conv` e `state.rec` |
| PLE | `engine/crates/gpu/src/prefill.rs:603-708` | gather do sidecar **no host** (`:622`), conv1d, `ws.history = embedding.next_history` (`:707`) |
| QSA denso | `engine/crates/gpu/src/prefill.rs:1315-1383` (`qsa_layer`) | 4 `qmm_project`, split q/gate, 2 RMSNorm, RoPE, `cache.append` (`:1365`), `prefill_attention` (`:1369-1379`) |
| Atenção densa do chunk | `engine/crates/gpu/src/prefill.rs:1254-1309` | exige `rows > 8` (`:1265`); `k_prefill_attention_gqa8` se `kv_len ≤ 1024` (`:1271-1290`), senão `k_attn_unfused` (`:1291-1308`) |

**Estado tocado pelo lote denso**: KV denso (`cache.append`), estado GDN (`state.conv`/`state.rec`), `PLE history` + `conv_state` (sincronizados de volta ao vivo em `engine/crates/gpu/src/metal_engine.rs:723-734`), `history` do motor (`extend_from_slice` por chunk, `:600` e `:717`).

### 1.3 Caminho em lote **com indexer** (o que existe hoje)

Não existe um `qsa_layer` com indexer. O motor desvia:

```rust
// engine/crates/gpu/src/metal_engine.rs:1008-1034
Attention::Qsa(block) => {
    if block.indexer_enabled() {
        block.forward_rows(&mut rec, &mixed, &block_out, &workspace.qsa_workspace,
                           rows, crate::blk_qsa::AttnMode::Unfused)?;   // <- ramo do indexer
    } else {
        crate::prefill::qsa_layer(...)?;                                // <- caminho V12
    }
}
```

Dentro de `forward_rows` o ramo do indexer (`engine/crates/gpu/src/blk_qsa.rs:358-401`) faz:
1. projeções `q/k/v/o` pelo despacho do MLX (`project`, `engine/crates/gpu/src/blk_qsa.rs:467-484`: `qmv` / `qmv_wide` / `qmm_batched`);
2. split q/gate, RMSNorm, RoPE (`:342-348`);
3. `cache.append` do KV denso (`:351`);
4. `indexer_step` (`:367-377` → `engine/crates/gpu/src/k_index.rs:585-675`);
5. `sdpa_sparse_gqa` para `rows > 1`, `sdpa_sparse_2pass_opt` para `rows == 1` (`:393-397`);
6. gate de saída e `o_proj` (`:398-399`).

### 1.4 O que cada caminho atualiza (estado que precisa sair igual ao M=1)

| Estado | M=1 | Lote denso (V12/V17) | Lote com indexer (hoje) |
|---|---|---|---|
| **KV denso** | `BlkQsa::forward` → `cache.append` (`engine/crates/gpu/src/blk_qsa.rs:351`) | `prefill::qsa_layer` → `cache.append` (`engine/crates/gpu/src/prefill.rs:1365`) | `BlkQsa::forward_rows` → `cache.append` (`engine/crates/gpu/src/blk_qsa.rs:351`) |
| **Cache do indexer** (raw f32 + pooled f32/bf16) | `indexer_step` (`engine/crates/gpu/src/k_index.rs:585-675`), cursor em `cache.tokens/blocks` (`:642-643`) | **não existe** (o `qsa_layer` nunca abre o indexer) | `indexer_step` (`engine/crates/gpu/src/blk_qsa.rs:367-377`) |
| **Estado GDN** (`conv`, `rec`) | recorrência por token (`blk_gdn`) | scan sequencial no chunk (`engine/crates/gpu/src/prefill.rs:936-950`), escreve `state.conv`/`state.rec` | idem (o desvio só troca a camada QSA) |
| **Histórico PLE** (`history` n-gram + `conv_state`) | `blk_ple` por token; `history` no host (`engine/crates/gpu/src/blk_ple.rs:224,251,282-293`) | `ple_layer` (`engine/crates/gpu/src/prefill.rs:603-708`); `ws.history = embedding.next_history` (`:707`); sincronizado de volta em `engine/crates/gpu/src/metal_engine.rs:723-734` | idem |
| **Cache da cabeça MTP** (janela IDXg) | semeado por `SpecMetalEngine::prefill` (`engine/crates/gpu/src/spec.rs:2716-2722`) | idem — o lote só muda **de onde** vêm os hiddens (`engine/crates/gpu/src/metal_engine.rs:710-716`) | idem |
| **`last_trunk_hidden`** | `engine/crates/gpu/src/spec.rs:2731-2733` (última linha do `hyper`) | `engine/crates/gpu/src/spec.rs:2713-2715` (última linha do chunk) | idem |
| **`history` do motor** | `history.push` por token (`engine/crates/gpu/src/metal_engine.rs:1827`) | `history.extend_from_slice(chunk)` (`engine/crates/gpu/src/metal_engine.rs:600`, `:717`) + cauda M=1 (`:738-744`) | idem |
| **Reconciliação cache/indexer** | `sync_qsa_cache_lengths` (`engine/crates/gpu/src/metal_engine.rs:1813-1821`) → `cache.set_len` + `block.sync_indexer` (`engine/crates/gpu/src/blk_qsa.rs:207-211`) | idem (`:735`, `:745`) | idem |

Ponto delicate: o `reset()` do motor (`engine/crates/gpu/src/metal_engine.rs:1395-1408`) zera o KV e o indexer (`engine/crates/gpu/src/blk_qsa.rs:242-246`), e a reconciliação fina do cursor do indexer depende de `truncate`/`sync_indexer` (`engine/crates/gpu/src/blk_qsa.rs:237-240`). **Qualquer caminho novo em lote precisa devolver o cursor do indexer exatamente como o M=1** — inclusive o bloco final incompleto (o indexer só pooleia blocos completos: `engine/crates/gpu/src/k_index.rs:628-641`, `engine/crates/gpu/src/k_index.rs:506-510`).

---

## 2. Por que o lote não cobre o indexer hoje

### 2.1 O que falta em `prefill.rs::qsa_layer` (`engine/crates/gpu/src/prefill.rs:1315`)

`qsa_layer` é **100 % denso**. Ele:

- abre `QsaWeights` (só `q/k/v/o_proj` + norma), **sem `IndexerWeights`** (que traz `index_qk_proj`, `q_layernorm`, `k_layernorm` — `engine/crates/gpu/src/k_index.rs:688-728`);
- faz `qmm_project` nas 4 projeções (`:1337-1339`), split q/gate (`:1340`), 2 RMSNorm (`:1341-1356`), RoPE (`:1363-1364`), `cache.append` (`:1365`);
- chama `prefill_attention` (`:1369-1379`), que é a **atenção densa sobre todo o KV** (`engine/crates/gpu/src/prefill.rs:1254-1309`): exige `rows > 8` (`:1265`) e despacha `k_prefill_attention_gqa8` (só `kv_len ≤ 1024`, `:1271`) ou `k_attn_unfused` sobre `kv_len` tokens. Com o indexer ligado o KV tem 32K tokens → esse kernel é inviável (1024 linhas × 32K tokens × 16 cabeças por camada por chunk);
- **não** pooleia blocos, **não** pontua, **não** faz top-k, **não** produz `block_ids`/`block_valid`.

Ou seja: para ter o indexer no lote **dentro do conjunto de kernels da V12**, `qsa_layer` precisa ganhar um ramo esparso equivalente, ou o motor precisa continuar pelo desvio `BlkQsa::forward_rows` — e aí perde os gates da V12.

### 2.2 O que falta em `blk_qsa.rs` / `k_index.rs` para o prefill esparso em lote

**(a) Pooling por chunk — existe, mas só para blocos *completados* e com cache persistente.**
`indexer_step` (`engine/crates/gpu/src/k_index.rs:585-675`) faz: projeção do chunk inteiro (`:600-614`), preparo das consultas (`:616-626`), pooling dos blocos que o chunk completou (`:628-641`, via `pool_span` em `:506-510`) e só então avança o cursor (`:642-643`).
Falta: (i) um pooling **por chunk** que aceite `block_start` dinâmico (o chunk pode começar no meio de um bloco — o MTPLX usa `block_start` explícito, `mtplx/kernels/qsa_indexer_prepare.py:405-439`); (ii) a variante *bf16* fundida com RMSNorm+RoPE num único dispatch, como no MTPLX (`mtplx/kernels/qsa_indexer_prepare.py:259-307`).

**(b) Score/top-k por linha — existe, mas materializa o plano `[rows × n_blocks]` inteiro.**
`score_blocks_allow_empty` exige `scores.elements() >= rows * n_blocks` (`engine/crates/gpu/src/k_index.rs:348-353`) e despacha `k_index_score` com `groups = rows * ceil(n_blocks/32)` (`engine/crates/gpu/src/k_index.rs:354-373`). O workspace reserva `capacity * max_blocks` f32 (`engine/crates/gpu/src/k_index.rs:545`), com `capacity = min(cap_tokens, 1024)` e `max_blocks = cap_tokens/ratio` (`engine/crates/gpu/src/blk_qsa.rs:163-170`).
Em 32K (`cap = 32768`, `ratio = 4`): `1024 × 8192 × 4 B = 32 MiB` **por camada QSA** (10 camadas → 320 MiB) + `ids`/`valid` 2 MiB + 2 MiB por camada. O plano é reescrito a cada chunk (`engine/crates/gpu/src/k_index.rs:650`).

**(c) O caminho rápido bf16 do score só existe para `rows ≤ 4`.**
`engine/crates/gpu/src/k_index.rs:651-661`: `if rows <= 4 && head_dim == 128 && n_heads == 4` → `score_blocks_bf16` (`engine/crates/gpu/kernels/k_index.metal:1131`), que lê o `pooled_bf16` (2 MiB por camada). No lote (rows = 1024) cai **sempre** no caminho f32 `score_blocks_allow_empty` (`:662-673`), que lê o `pooled` f32 (4 MiB por camada) — o dobro de tráfego na etapa dominante.

**(d) Reuso das chaves pooladas: cada linha recalcula o dot com todas as chaves.**
`k_index_score` (`engine/crates/gpu/kernels/k_index.metal:168-292`) é parametrizado por `(row, n_blocks)`, com 4 simdgroups/TG e 32 blocos/TG (`engine/crates/gpu/kernels/k_index.metal:11,50`); cada linha recalcula 4 cabeças × 128 dims contra **todas** as chaves pooladas (`:191-292`). Em 32K: 1024 linhas × 8192 blocos × 4 cabeças × 128 dims ≈ **4,3 GMAC por camada por chunk**, e cada chave é re-lida por linha. O MTPLX carrega cada chave **uma vez por 16 linhas** (`mtplx/kernels/qsa_indexer_prefill.py:329-330`).

**(e) A máscara causal dentro do chunk + histórico está correta, mas por consequência de fórmulas, e com duas armadilhas.**

- No *score*: `visible = (query_pos + 1) / ratio`, com `query_pos = pos_start + row` (`engine/crates/gpu/kernels/k_index.metal:191-192`); blocos `≥ visible` recebem `-inf` (`:249-250`, `:288`). Isso dá a fronteira causal **por bloco completo**, linha a linha, cobrindo histórico + chunk. O ajuste de desempate `- block * 1e-12` é aplicado aqui (`:239`, `:263`, `:288`), **dentro do produtor** — e é o mesmo do oráculo CPU (`engine/crates/model/src/qsa_indexer.rs:311-313`).
- Na *atenção*: a cauda incompleta (0..3 tokens) é gerada no kernel — `complete_blocks = visible / ratio`, `tail_start = complete_blocks * ratio` (`engine/crates/gpu/kernels/k_attn.metal:956-958`; idem em `engine/crates/gpu/kernels/k_index.metal:1351-1352`) e o laço da cauda (`engine/crates/gpu/kernels/k_index.metal:1568-1600`).
- **Armadilha 1**: a atenção esparsa em lote assume que o chunk é a **cauda** do KV: `visible = kv_len - q_len + row + 1` (`engine/crates/gpu/kernels/k_index.metal:1351`). Isso vale no prefill contíguo, mas quebra (a) se um chunk no meio do histórico for processado, e (b) no verify multi-linha sobre cache já longo. Um desenho novo precisa de `pos0`/`q_offset` explícito.
- **Armadilha 2**: a lista de blocos é top-k **global** por linha (512 = `budget/ratio`, `engine/crates/model/src/qsa_indexer.rs:59-62`), e o kernel de atenção **interrompe no primeiro inválido** (`if (row_valid[slot] == 0u) break;`, `engine/crates/gpu/kernels/k_attn.metal:977`): os válidos precisam vir **primeiro e em ordem cronológica**. O top-k garante isso hoje (`engine/crates/gpu/kernels/k_index.metal:299-301`: *"já escrito em ordem cronológica estrita"*), mas é uma **invariante implícita** que qualquer redesenho do seletor precisa preservar.

**(f) O caminho em lote com indexer não tem paridade.**
`v12_batched_gate`/`v12_layer_parity` (`engine/crates/gpu/tests/v12_prefill.rs:513,570`) exercitam `prefill::qsa_layer` (denso). O ramo `BlkQsa::forward_rows` com indexer **não tem gate**. O oráculo existe e é completo: seleção, pooling, máscara e desempate (`engine/crates/model/src/qsa_indexer.rs:160-200` pooling, `:250-330` seleção, `:332-338` `needs_selection`).

**(g) Duas despachagens de projeção diferentes para o mesmo bloco QSA.**
Denso: `prefill::qmm_project` (`engine/crates/gpu/src/prefill.rs:1337-1339`, kernels V12/V17). Indexer: `blk_qsa::project` → `qmv`/`qmv_wide`/`k_attn::qmm_batched` (`engine/crates/gpu/src/blk_qsa.rs:467-484`). São numerically different; a paridade da V12 (`rel_l2 ≤ 2e-3` por camada, `docs/tasks/_judge_reports/V12.md:206,237`) foi medida só no caminho denso.

### 2.3 Resumo do que falta (contrato do desenho)

| Lacuna | Onde | Forma do buraco |
|---|---|---|
| ramo esparso no `qsa_layer` | `engine/crates/gpu/src/prefill.rs:1315-1383` | sem `index_qk_proj`, sem pooling, sem score, sem top-k, sem `SparseArgs` |
| plano de scores sem plano materializado | `engine/crates/gpu/src/k_index.rs:545,650` | `[1024 × 8192]` f32 por camada = 32 MiB × 10 |
| produtor de scores que reaproveita chaves | `engine/crates/gpu/kernels/k_index.metal:168-292` | 1 leitura de chave por linha, em vez de 1 por 16 linhas |
| seletor exato por linha que não exige o plano inteiro | `engine/crates/gpu/kernels/k_index.metal:305-…` | o radix select atual lê o plano completo da linha |
| `pos0`/`q_offset` explícito na atenção esparsa | `engine/crates/gpu/kernels/k_index.metal:1351` | assume chunk = cauda do KV |
| pooling por chunk com `block_start` dinâmico | `engine/crates/gpu/src/k_index.rs:628-641` | chunk alinhado a bloco apenas |
| sobreposição host/GPU dentro do chunk | `engine/crates/gpu/src/metal_engine.rs:930-931,1104` | 1 command buffer ⇒ prep host serializado |
| gate de paridade do lote com indexer | `engine/crates/gpu/tests/v12_prefill.rs` | inexistente |

---

## 3. Como o MTPLX faz (`/tmp/mtplx-clean-v2`, somente leitura)

### 3.1 Chunking e chunk size

- Chunk de prefill **2048** por padrão: `MTPLX_PREFILL_CHUNK_SIZE` → 2048, e `..._DENSE` / `..._REPAGE` → 2048 (`mtplx/generation.py:2425-2444`).
- Admissão de memória para "wide prefill": fração de pressão (`:1086-1106`), necessidade (`:1186`), degraus (`:1265`), tokens por chunk (`:1289-1329`).
- Largura canônica de captura de grafo: 2048 linhas (`mtplx/models/qwen4_exp.py:2422-2434`); constante `_QSA_PREFILL_WIDE_ROWS = 2048` (`mtplx/models/qwen4_exp.py:2437`).
- No QSA, o cruzamento para o regime esparso é por *contexto*, não por largura: `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` default **32768** (`mtplx/models/qwen4_exp.py:2403-2409`), com piso 2049.

### 3.2 Divisão produtor/seletor (o coração da solução)

O docstring do módulo (`mtplx/kernels/qsa_indexer_prefill.py:1-25`) é explícito:

1. **Produtor de scores**: kernel Metal 4 TensorOps que calcula um **tile de 16 consultas × 32 chaves** (`:10-12`; constantes `QSA_SCORE_QUERY_TILE = 16`, `QSA_SCORE_KEY_TILE = 32` em `:291-292`), **funde o ReLU por cabeça e a redução por cabeça** e emite **apenas o plano f32 reduzido `[C, N]`** dentro de um orçamento de bytes. O tile de 32 chaves é carregado uma vez e compartilhado por 4 simdgroups (`:329-330`: *"Each key is therefore fetched once per sixteen output query rows"*).
2. **Seletor**: **um threadgroup dedicado por linha de score**, que aplica a **fronteira causal de blocos completos**, o ajuste **load-bearing** `score - block_id * 1e-12` e o **top-k exato** por hibrido inserção-adaptativa/radix (`:16-19`).
3. **Sem fallback para o seletor exato** (`:21-22`): só o produtor de scores tem especialização estática + oráculo MLX.

O orçamento de bytes do plano é **128 MiB** (`DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES`, `:59-63`) e a largura do chunk é **producer-aware** (`qsa_indexer_prefill_score_chunk_rows`, `:109-130`): o MPP é cobrado por 1 plano, o MLX por `H + 1` planos. Em `N = 65.536`, o produtor MPP cabe **512 linhas** e o produtor MLX H=4 cabe ~102 (96 após o tiling do GEMM) (`:59-61`).

O ajuste `1e-12` e o tie-break por menor índice são os mesmos do nosso oráculo e do nosso kernel — é a mesma matemática (`mtplx/models/qwen4_exp.py:3786-3793` ↔ `engine/crates/model/src/qsa_indexer.rs:311-313` ↔ `engine/crates/gpu/kernels/k_index.metal:239,263,288`).

### 3.3 Preparo (pooling e consultas)

- `qsa_indexer_prepare_queries_metal`: **RMSNorm + RoPE parcial fundidos** num dispatch, grade `(rows*heads*_SIMD, 1, 1)` (`mtplx/kernels/qsa_indexer_prepare.py:259-307`).
- `qsa_indexer_pool_keys_metal`: **média do bloco completado + RMSNorm + RoPE parcial fundidos**, com `block_start` **dinâmico** (`:405-439`; o `block_start` entra como tensor em `:397`).
- Contrato de dtype: a chave crua volta ao dtype de entrada antes da norma (`:335`).

### 3.4 Atenção esparsa em prefill

- Kernel Steel vendorizado do oMLX PR #3244 (`native_extensions/qsa_kernels/kernels/steel_qwen4_qsa_sparse_gqa.h`):
  - **um threadgroup por (linha de query, cabeça KV)**; as 12 cabeças de query são padronizadas num tile MMA de 16 linhas para que os dois grupos GQA reusem K/V **sem materializar tensores coletados** (`:47-60`);
  - blocos inválidos do prefixo são mascarados **antes** do softmax online em FP32 (`:54-55`);
  - a lista de blocos é **cronológica** e a **cauda causal de 0 a 3 tokens é gerada dentro do kernel**: `selected_tokens = topk * kCompressRatio + kTail`, `valid_blocks = min(topk, complete_blocks)`, checagem `candidate <= q_abs` (`:160-190`) → a acumulação segue a **ordem de token da máscara densa** sem expandir um tensor de 2051 índices (`:55-57`);
  - instanciações `BK = 64`, `DC = 64`, fp16 e bf16 (`native_extensions/qsa_kernels/qwen4_qsa_sparse_gqa.metal:21-52`).
- Contrato de falha fechada no wrapper (`mtplx/kernels/qsa_prefill_direct.py:18`: *"Fail-closed, not fail-quiet"*; `:440-690` com as cláusulas de "unsupported reason" espelhando o C++).
- Fallbacks: `_qsa_blocks_to_dense_mask` (`mtplx/models/qwen4_exp.py:4814-4885`) reconstrói a máscara densa a partir dos blocos (com coluna sentinela); `_qsa_rows_gather_attention` (`:4697-…`) atende por tokens coletados linha a linha, evitando materializar `[S, H_kv, rep, S, K]`. O gather só compensa a partir de `16384` tokens de contexto e até 8 linhas (`_qsa_gather_min_context`, `_qsa_gather_max_rows` — `mtplx/models/qwen4_exp.py:2014-2034`).

### 3.5 Truques de memória

- **Tiling do score eager**: `_qsa_score_tile_rows` (`mtplx/models/qwen4_exp.py:2042-2055`) — o matmul de score do chunk inteiro produz `[1, S, H, nb]` fp32 **mais** o gêmeo do ReLU: **~2,1 GB por camada por chunk de 2048 em contexto de 262K**, o termo dominante do transiente de prefill (#393). O tiling limita o fp32 vivo a `tile/S` **com matemática de seleção idêntica por linha** (cada linha não vê as outras). today está *opt-in* (default 0) até haver medição do custo de sync por tile (`:2049-2051`; uso em `:3774-3779`).
- Scratch fundido: **32 MiB** (`_fused_score_scratch_bytes`, `mtplx/models/qwen4_exp.py:3393`).
- Orçamento global de bytes do estágio de score: 128 MiB (`mtplx/kernels/qsa_indexer_prefill.py:62`), com largura de chunk derivada desse orçamento (`:109-130`).

### 3.6 O que dá para trazer (e o que não dá)

| Trazível | Onde no MTPLX | Observação |
|---|---|---|
| Tile 16×32 do produtor de scores | `mtplx/kernels/qsa_indexer_prefill.py:291-292,329-330` | exige Metal 4 TensorOps; alternativa: tiling simples no nosso `k_index_score` |
| Seletor por linha com fronteira causal + `1e-12` + top-k exato | `mtplx/kernels/qsa_indexer_prefill.py:16-19` | é o que permite trocar "plano inteiro" por "plano por tile" |
| Orçamento de bytes → largura de chunk | `mtplx/kernels/qsa_indexer_prefill.py:59-63,109-130` | espelha `workspace_capacity` do nosso `prefill.rs:282-283` |
| Pooling fundido com `block_start` dinâmico | `mtplx/kernels/qsa_indexer_prepare.py:405-439` | resolve o chunk não alinhado a bloco |
| Cauda causal gerada in-kernel | `steel_qwen4_qsa_sparse_gqa.h:160-190` | nós já temos o equivalente (`k_attn.metal:1568-1600`) |
| Chunk 2048 + admissão de memória | `mtplx/generation.py:2425-2444,1086-1329` | nós já temos `PREFILL_CHUNK = 1024` (`prefill.rs:72`) e um `workspace_capacity` |

---

## 4. Kernels reaproveitáveis e kernels novos (com shapes)

### 4.1 Reaproveitáveis (já existem no repositório)

| Kernel / helper | Arquivo:linha | Shape | Papel no desenho IDXm |
|---|---|---|---|
| `k_prefill_dense_steel`, `k_prefill_qmm_q4/q8`, `k_prefill_gather_qmm_rhs_*`, `k_prefill_moe_sort`, `k_prefill_attention_gqa8` | lista em `docs/tasks/_worker_reports/V12.md:16` | `[rows, …]` | projeções, MoE e atenção densa do chunk — já em lote |
| `prefill::qmm_project` / `qmm_batch` | `engine/crates/gpu/src/prefill.rs:716-…`, `:1337-1339` | `[rows, out]` | reuso no ramo esparso do `qsa_layer` |
| `k_index_pool_bf16` / `k_index_prep_pool_multi` | `engine/crates/gpu/kernels/k_index.metal:925`, `:996` | `[blocks, 128]` bf16 | pooling por chunk (base do `k_index_pool_chunk`) |
| `k_index_prepare` | `engine/crates/gpu/kernels/k_index.metal:613` | `[rows, 4, 128]` | RMSNorm + RoPE das consultas por linha |
| `k_index_split_qk` | `engine/crates/gpu/kernels/k_index.metal:586` | `[rows, 640] → q [rows,512], k [rows,128]` | separação q/k do indexer |
| `k_index_score_bf16` | `engine/crates/gpu/kernels/k_index.metal:1131` | scores `[rows, n_blocks]` | produtor de scores (hoje só `rows ≤ 4`) |
| `k_index_topk_parallel` | `engine/crates/gpu/kernels/k_index.metal:305` | ids/valid `[rows, top_k]` u32 | seletor determinístico (radix) — hoje exige o plano completo da linha |
| `k_attn_sparse_gqa` | `engine/crates/gpu/kernels/k_index.metal:1325` | out `[rows, 16, 256]` | atenção esparsa em lote (1-pass, softmax online) — **já é o que o lote usa** |
| `k_attn_sparse_2pass_1_opt` / `k_attn_sparse_2pass_2_gate` | `engine/crates/gpu/kernels/k_index.metal:1618`, `:1937` | — | referência M=1 para paridade |
| `k_attn_sparse` (1-pass genérico) | `engine/crates/gpu/kernels/k_attn.metal:929` | out `[rows, heads, dim]` | alternativa ao `k_attn_sparse_gqa` |
| `k_index_prefill`/`k_index_score` (oráculo CPU) | `engine/crates/model/src/qsa_indexer.rs:160-200,250-330` | — | oráculo de paridade do indexer |
| `Recorder::new_concurrent` / `commit_in_flight` | `engine/crates/backend/src/recorder.rs:215,554` | — | sobrepor prep host × GPU dentro do chunk |
| `NGramSidecar::prefetch` (`MADV_WILLNEED`) | `engine/crates/model/src/ple.rs:205-218` | — | pré-aquecer as páginas do sidecar do próximo chunk |

### 4.2 Novos necessários

| # | Kernel / mudança | Entrada → Saída (shapes) | Observação de projeto |
|---|---|---|---|
| N1 | **`k_index_score_tile`** (produtor tiled) | `q_prepared [C, 4, 128] bf16` + `pooled_bf16 [N, 128] bf16` → `scores [C, N] f32` | Com orçamento de bytes `B`: `C × N × 4 ≤ B`. Com `B = 128 MiB` e `N = 8192` (32K): `C ≤ 4096`; o gargalo prático é o produtor (o MPP do MTPLX cabe 512 linhas em N=65536, `qsa_indexer_prefill.py:59-61`). Para o nosso `k_index_score` (4 SGs/TG, 32 blocos/TG) o tile é por **linhas**, não por blocos: manter oProducer e escrever `[C, N]` tile a tile. |
| N2 | **`k_index_select_row`** (seletor fundido por linha) | `scores [C, N] f32` + `(pos_start, ratio, top_k)` → `ids [C, top_k] u32`, `valid [C, top_k] u32` | **É o que permite o tiling**: o `1e-12` e a fronteira causal precisam **sair do produtor** e entrar no seletor (hoje estão em `k_index.metal:239,263,288`), senão o plano por tile não pode ser reusado. Deve preservar o tie-break por menor índice e a **ordem cronológica** da saída. |
| N3 | **`k_index_pool_chunk`** (pooling por chunk, `block_start` dinâmico) | `raw_keys [rows, 128] f32` (do chunk) + `block_start` → `pooled_bf16 [new_blocks, 128]` | Necessário quando o chunk começa no meio de um bloco; hoje `pool_span` (`k_index.rs:506-510`) só cobre blocos completados pelo chunk, alinhados. |
| N4 | **`k_attn_sparse_gqa` com `pos0`/`q_offset` explícito** | idem, mas com `visible = pos0 + row + 1` | Remove a suposição "chunk = cauda do KV" (`k_index.metal:1351`) e habilita chunk no meio do histórico e verify multi-linha. |
| N5 | **Recorte do workspace do indexer** (`scores` por tile em vez de `[capacity × max_blocks]`) | `scores [C_tile, N] f32` | Elimina os 32 MiB/camada residentes; exige N1+N2. |
| N6 | **Múltiplos command buffers por chunk** (`Recorder::new_concurrent` + commit a cada grupo de camadas) | — | Sobrepõe o gather PLE (host) com o trabalho de GPU; ver §5.3. |
| N7 | **`LLMH_PREFILL_M1=1`** (chave de A/B) +flag de modo no `SpecMetalEngine::open` | — | Hoje `use_batched_prefill` é **incondicional** (`spec.rs:2505`) e não há env equivalente (a spec pede `LLMH_PREFILL_M1=1`). |
| N8 | **Pré-aquecimento do sidecar PLE por chunk** (`madvise` do chunk seguinte durante o atual) | — | `prefetch` já existe (`model/src/ple.rs:205-218`) e é usado no decode (`spec.rs:2826`), mas **não** no prefill em lote. |

### 4.3 Shapes de referência (chunk C = 1024, contexto 32K, `top_k = 512`)

| Tensor | Shape | Bytes |
|---|---|---|
| `q_prepared` | `[1024, 4, 128]` bf16 | 1 MiB |
| `pooled_bf16` (histórico) | `[8192, 128]` bf16 | 2 MiB |
| `scores` (plano por tile, `C_tile = 512`) | `[512, 8192]` f32 | 16 MiB (dentro do orçamento de 128 MiB do MTPLX) |
| `scores` (plano atual, por camada) | `[1024, 8192]` f32 | **32 MiB × 10 camadas = 320 MiB** |
| `ids` / `valid` | `[1024, 512]` u32 | 2 MiB + 2 MiB (por camada) |
| KV denso bf16 | `[32768, 2, 256]` × 2 (K,V) | 64 MiB por camada → 640 MiB (10 camadas) |

---

## 5. Riscos

### 5.1 Paridade (a ordem de soma muda; onde E1(b) pode endurecer)

- **Estrutural**: o M=1 usa `sdpa_sparse_2pass_opt` (2-pass, 32 partições combinadas em f32 — `engine/crates/gpu/kernels/k_index.metal:1618`, e o combinador `k_attn_sparse_2pass_2` em `engine/crates/gpu/kernels/k_attn.metal:1387`); o lote usa `k_attn_sparse_gqa`, 1-pass com softmax online (`engine/crates/gpu/kernels/k_index.metal:1325`). **Não há bit-exatidão possível**; a spec já assume isso.
- **Onde E1(b) pode endurecer — e é o ponto que mais importa**: a regra aceita a **primeira** divergência se a margem AR ≤ 2 ULP bf16, inclusiva (`docs/tasks/_worker_specs/TIDX-COMMON.md:27`; Emenda E9 em `docs/reviews/2026-12-13-emenda-e9-v15-spec.md:16`). A divergência do lote aparece no **logits do prompt** (o `lm_head` roda só na última linha do chunk, `engine/crates/gpu/src/metal_engine.rs:1087-1104`) — ou seja, **na posição 0**, não no decode. Já há precedente de divergência por empate de MoE top-8 com margem = 2 ULP exatamente (`docs/reviews/2026-12-13-emenda-e9-v15-spec.md:11`; `docs/tasks/_judge_reports/V12.md:126`) → é plausível que o primeiro token divirja com margem > 2 ULP e **reprove**. **Mitigação obrigatória**: medir a margem AR do primeiro token em 1K/8K/32K **antes** de trocar o padrão; se > 2 ULP, escalar via `ask` (a spec proíbe relaxar limiar).
- **Cobertura de gate**: hoje **não existe** paridade do lote com indexer. Os gates V12 (`v12_kernel_parity`, `v12_layer_parity`, `v12_batched_gate` — `engine/crates/gpu/tests/v12_prefill.rs:570,513`) cobrem o caminho denso. Com o indexer, os testes novos precisam comparar o lote contra o **oráculo de CPU** (`engine/crates/model/src/qsa_indexer.rs`) e contra o M=1 **com os mesmos limiares da V12**: `rel_l2 ≤ 2e-3` por camada × CPU, `≤ 1e-2` × MLX, P3 `KL ≤ 0,212894` e top-1 `≥ 0,8926` (`docs/tasks/_judge_reports/V12.md:206,237`), mais determinismo bit-idêntico (`docs/tasks/_judge_reports/V12.md:126`).
- **O invariant mais frágil**: o desempate do indexer. O oráculo CPU ordena com *tie-break por menor índice* e aplica `- block * 1e-12` (`engine/crates/model/src/qsa_indexer.rs:309-315`); o kernel aplica o mesmo ajuste (`engine/crates/gpu/kernels/k_index.metal:239,263,288`) e o radix select emite em ordem cronológica (`:299-301,470-560`). **Se N1/N2 mexerem no lugar do `1e-12` ou na ordem de emissão, a paridade do indexer quebra silenciosamente** (empates são comuns: blocos com todos os dots negativos viram exatamente 0.0 — `engine/crates/model/src/qsa_indexer.rs:309-310`). O teste do passo 5 deve exigir **igualdade bit a bit de `ids`/`valid`**, não só "o mesmo conjunto".
- **Duas dispatch tables de projeção** para o mesmo bloco (V12 `qmm_project` vs `blk_qsa::project`): se o ramo esparso continuar pelo desvio, a paridade por camada ≤ 2e-3 **não** está garantida pelo gate da V12 — é preciso medir.
- **Estado final**: o cursor do indexer e o `history` precisam sair **idênticos** ao M=1 (bloco final incompleto inclusive), senão o primeiro decode pós-prefill já nasce diferente (`engine/crates/gpu/src/k_index.rs:642-643`, `engine/crates/gpu/src/blk_qsa.rs:207-211`).

### 5.2 Memória em 32K (~700 MiB de workspace; SIGKILL)

- **Workspace do prefill denso**: **700,59 MiB** em `PREFILL_CHUNK = 1024` (contra ~350 MiB em 512) — `docs/tasks/_worker_reports/V18.md:65,86`. O `peak_phys_gb` da V18 ficou +63 MB acima do best da V16a, e a causa foi deemed **estrutural**, não falta de folga de pool (mesma linha).
- **Estado do indexer com `LLMH_QSA_INDEXER=1` (cap 32768, `engine/crates/gpu/src/metal_engine.rs:78,86-88`), por camada QSA (10 camadas — `docs/tasks/_worker_reports/IDXf.md:52`)**:

| Item | Cálculo | Por camada | 10 camadas |
|---|---|---|---|
| KV denso bf16 | 32768 × 2 heads × 256 dim × 2 B × 2 (K,V) | 64 MiB | 640 MiB |
| cache do indexer (raw f32 + pooled f32 + pooled bf16) | `engine/crates/gpu/src/k_index.rs:443-446` | 16 + 4 + 2 = 22 MiB | 220 MiB |
| workspace do indexer (qk 2,5 + q_raw 2 + q 2 + **scores 32** + ids 2 + valid 2 + partials 5) | `engine/crates/gpu/src/k_index.rs:542-548` | ≈ 45,5 MiB | **455 MiB** |
| **Total do estado do indexer + QVA** | | | **≈ 1,3 GiB** |

Isso é **residente desde a abertura do engine** (o `attach_indexer` aloca no `Arena` em `engine/crates/gpu/src/metal_engine.rs:332-336`), **antes** de qualquer chunk — e o `scores` de 32 MiB por camada é reescrito a cada chunk (`engine/crates/gpu/src/k_index.rs:650`).
- **O item que o IDXm deve atacar primeiro é o `scores`**: N1+N2 (plano por tile) trocam 320 MiB residentes por ~16 MiB por tile compartilhado.
- **SIGKILL intermitente em 32K**: visto pelo juiz IDXij na 3ª requisição após warmup, **também no base** → não atribuível à IDXj (`docs/tasks/_judge_reports/IDXij.md:144`; detalhe em `docs/tasks/_judge_reports/IDXij.md.deepseek-parcial.md:159-160`). O relatório IDXk registra **nenhum** SIGKILL em 4 servidores × 4 requests de 32K (`docs/tasks/_worker_reports/IDXk.md:93`) → é **intermitente e não atribuído**. Hipóteses a investigar no passo 1 (nenhuma é conclusiva sem medição): (i) acúmulo de `Arena`/pools (a V18 mediu crescimento 1,5×, `docs/tasks/_worker_reports/V18.md:86`); (ii) retenção de buffers no host; (iii) page cache do sidecar PLE (12,8 GB) competindo com o unified memory; (iv) fragmentação. **O IDXm não pode aumentar o workspace** — o primeiro passo precisa reportar `phys_footprint` antes/depois.
- **Host**: `prefill_batched_with_hidden_from` reserva `Vec::with_capacity((ids.len() - hidden_from) * DECODER_FLAT_HIDDEN)` (`engine/crates/gpu/src/metal_engine.rs:698-699`); com a janela IDXg o `hidden_from` é `P-1-window` (`engine/crates/gpu/src/spec.rs:2698-2699`), então a reserva é ~janela + 1 — ok. Mas `SpecMetalEngine::prefill` **clona** `last_trunk_hidden` (`engine/crates/gpu/src/spec.rs:2713-2715`) — pequeno.
- **Fragmentação do `Arena`**: o `PrefillWorkspace` (700 MiB) é criado **por prefill** (`engine/crates/gpu/src/metal_engine.rs:694-697`) e destruído no fim → em requisições sucessivas isso é alocar/liberar 700 MiB por requisição, com o risco de fragmentação no unified memory. O passo 7 deve checar se o `Arena` pode ser **reutilizado** entre chunks/requisições.

### 5.3 Interação com o servidor (`engine_thread`) e com a cabeça MTP (janela IDXg)

- **Um único thread de engine**: `EngineHandle::start/start_slot` (`engine/crates/server/src/engine_thread.rs:299-334`) e o prefill roda **inteiro** dentro dele (`engine/crates/server/src/engine_thread.rs:143-149`, `:453`, `:505`). Um prefill de 32K em lote monopoliza o servidor pelo tempo do TTFT (meta: ≤ 45 s, hoje ~330 s) — durante esse tempo nenhuma outra requisição é servida. Com o lote, o TTFT cai e a **ocupação** da conexão também; é preciso conferir o comportamento de *streaming* (o primeiro delta só sai depois do prefill inteiro) e se há timeout/cancelamento no servidor.
- **Serialização host × GPU dentro do chunk** (hipótese principal do §0.2): `prefill_batched_chunk` usa **um** `Recorder` e faz **um** `commit_and_wait` no fim (`engine/crates/gpu/src/metal_engine.rs:930-931,1104`). Logo, **todo** o prep host do chunk (em especial o gather do sidecar PLE: 1024 tokens × 30 camadas PLE, `engine/crates/gpu/src/prefill.rs:622` → `engine/crates/model/src/ple.rs:162-194`, com páginas frias do sidecar de 12,8 GB — o próprio código mede "~0,2 ms × 48" por token de decode, `engine/crates/model/src/ple.rs:199-203`) acontece **antes** de a GPU começar. O M=1 sobrepõe prep e GPU (dois buffers em voo, `engine/crates/gpu/src/metal_engine.rs:1236-1284`). **Se essa hipótese for verdadeira, o lote não reduz o TTFT** — e o conserto é N6 (vários command buffers por chunk) e/ou N8 (`madvise` do chunk seguinte durante o atual), **não** mexer no indexer.
- **Janela MTP (IDXg)**: `SpecMetalEngine::prefill` semeia a cabeça MTP só com a cauda (`engine/crates/gpu/src/spec.rs:2697-2722`): `hidden_from = (P-1) - window_rows`, `mtp.set_pos_offset(hidden_from)` (`:2716`) e `update_history_batch` com os hiddens da cauda (`:2718-2722`). No caminho em lote os hiddens vêm do `workspace.hyper` do chunk (`engine/crates/gpu/src/metal_engine.rs:710-716`) → **o conteúdo e a ordem dos hiddens precisam ser idênticos ao M=1**, senão a cabeça MTP nasce com estado diferente e o decode pós-prefill diverge. O gate `idxg_long_mtp` (citado em `docs/tasks/_worker_reports/IDXj.md:73`) precisa continuar verde.
- **`last_trunk_hidden`**: no lote é a **última linha** do `hyper` do chunk (`engine/crates/gpu/src/spec.rs:2705-2715`), e o `lm_head` é avaliado só na última linha do chunk (`engine/crates/gpu/src/metal_engine.rs:1087-1104`) → por construção é o hidden da posição P-1, igual ao M=1. Mas é o **primeiro draft** que depende dele (`engine/crates/gpu/src/spec.rs:2820`) → qualquer divergência aqui aparece já no primeiro passo do decode.
- **Fronteira lote/M=1**: o lote termina a cauda < 128 linhas no M=1 validado (`engine/crates/gpu/src/metal_engine.rs:738-744`, e o ajuste de chunk em `:704-707`) → a reconciliação de estado (`sync_qsa_cache_lengths`, `:735`, `:745`) precisa deixar KV/indexer/PLE/MTP exatamente como o M=1 puro. O teste do passo 3 deve comparar o **snapshot de estado** (`v12_state_snapshot`, `engine/crates/gpu/src/metal_engine.rs:751-…`) entre "lote com cauda M=1" e "M=1 puro".
- **Chave de A/B**: não existe `LLMH_PREFILL_M1` no código (a spec pede um equivalente) → N7 é pré-requisito de qualquer A/B honesto.

---

## 6. Plano em passos pequenos (cada passo com o teste que prova)

> Regra da trilha: **nenhum passo avança sem o teste do passo anterior verde**; qualquer divergência de paridade acima de 2 ULP bf16 **escala via `ask`** e não se relaxa limiar (`docs/tasks/_worker_specs/TIDX-COMMON.md:27`).

| # | Passo (escopo do código) | Teste que prova |
|---|---|---|
| **1** | **Diagnóstico do TTFT atual, sem tocar no caminho de produção.** Instrumentar o servidor (ou um bench in-process equivalente) para reportar, por requisição: tempo de prefill por chunk, tempo **host** (prep PLE/RoPE/tabelas) × **GPU**, `phys_footprint` e o custo por camada (`LLMH_V12_PROFILE_LAYERS=1`, `engine/crates/gpu/src/metal_engine.rs:943-949,1044-1049`; `LLMH_HOST_PROF=1`, `engine/crates/gpu/src/metal_engine.rs:90-100`). Medir 1K/8K/32K em A/B (M=1 × lote) e registrar onde o TTFT se perde: prep host serializado, score do indexer, atenção esparsa ou PLE. | **`tests/idxm_baseline.rs`** (ou script de bench versionado) que produz uma tabela `contexto × {ttft_s, host_s, gpu_s, phys_footprint_mb, tok/s}` e um **A/B** com `LLMH_PREFILL_M1=1` vs sem ele. Este passo é o que decide se o gargalo é o indexer (passos 4-6) ou o host (passo 6/N6-N8). Sem ele, os passos seguintes são chutes. |
| **2** | **Chave de A/B do modo de prefill.** `LLMH_PREFILL_M1=1` → `use_batched_prefill = false` no `SpecMetalEngine::open` (`engine/crates/gpu/src/spec.rs:2485-2513`) e em `MetalEngine`; default permanece **lote** (decisão do owner). | Teste unitário em `engine/crates/gpu/src/spec.rs` (ou `tests/idxm_prefill_mode.rs`): com e sem a env, `prefill` escolhe `prefill_batched_with_hidden_from` vs `prefill_with_hidden_from` — observável por um contador/flag exposto. Mais `cargo test --workspace` verde. |
| **3** | **Paridade do caminho em lote com indexer (antes de otimizar).** Construir o gate que hoje não existe: lote com indexer × oráculo CPU do indexer (`engine/crates/model/src/qsa_indexer.rs:160-200,250-330`) e × M=1 com indexer, nos **mesmos limiares da V12** (`rel_l2 ≤ 2e-3` × CPU; `≤ 1e-2` × MLX; P3 `KL ≤ 0,212894`, top-1 `≥ 0,8926` — `docs/tasks/_judge_reports/V12.md:206,237`), mais determinismo bit-idêntico e **igualdade do snapshot de estado** (KV, indexer, GDN, PLE, MTP) contra o M=1 puro. | **`tests/idxm_indexer_batched.rs`**: (a) `ids`/`valid` do lote **bit-idênticos** ao do M=1 para rows ∈ {128, 512, 1024} e N ∈ {1, 17, 2048, 8192}; (b) camada × CPU `rel_l2 ≤ 2e-3` nas 10 camadas QSA; (c) P3 nos pisos da V12; (d) duas execuções → ids/valid/logits bit-idênticos; (e) `v12_state_snapshot` igual ao do M=1. |
| **4** | **Parametrizar a posição na atenção esparsa** (`pos0`/`q_offset` explícito em `k_attn_sparse_gqa`, `engine/crates/gpu/kernels/k_index.metal:1325-1352`), para que o chunk não precise ser a cauda do KV e a cauda causal (0..3 tokens) seja gerada a partir da posição absoluta da linha. | **`tests/idxm_sparse_tail_offset.rs`**: chunk no meio do histórico (ex.: 8K de histórico + chunk de 1024) comparado token a token com o M=1; e o caso "bloco final incompleto" (posição ≡ 1, 2, 3 mod 4) com a ordem de acumulação igual à da máscara densa. |
| **5** | **Núcleo: tiling do produtor + seletor fundido por linha** (N1, N2, N5). Mover o `- block*1e-12` e a fronteira causal do produtor para o seletor; trocar o plano `[rows × n_blocks]` por `[C_tile × n_blocks]` com orçamento de bytes; eliminar os 32 MiB/camada residentes. | **`tests/idxm_indexer_tiled_scores.rs`**: `ids`/`valid` **bit-idênticos** aos do caminho de plano completo (mesmo ajuste `1e-12`, mesmo tie-break, mesma ordem cronológica), incluindo casos de empate (scores 0.0) e `top_k` > nº de blocos; e **orçamento de bytes** respeitado (`C_tile × N × 4 ≤ 128 MiB`, como `mtplx/kernels/qsa_indexer_prefill.py:62`). |
| **6** | **Pooling por chunk com `block_start` dinâmico** (N3) **e** sobreposição host × GPU (N6) e pré-aquecimento do sidecar (N8). | (a) **`tests/idxm_indexer_pool_chunk.rs`**: `pooled_bf16` do chunk **bit-idêntico** ao do caminho incremental (`engine/crates/gpu/src/k_index.rs:104-167,183-227`) para chunks alinhados e desalinhados a bloco. (b) **Teste de pareamento**: em uma janela quieta, `wall ≈ max(host, gpu)` em vez de `host + gpu` — medido por `LLMH_HOST_PROF` + `last_gpu_seconds` (`engine/crates/gpu/src/metal_engine.rs:1113-1114`), com `host` caindo de forma mensurável no A/B. |
| **7** | **Memória e 32K.** Eliminar o `scores` residente; escolher o chunk por admissão de memória (espelhando `workspace_capacity`, `engine/crates/gpu/src/prefill.rs:282-283`, e a admissão do MTPLX, `mtplx/generation.py:1086-1329`); avaliar reuso do `Arena` entre chunks/requisições. | (a) **`tests/idxm_workspace_bytes.rs`** (análogo ao `v18_workspace_bytes`, `docs/tasks/_worker_reports/V18.md`): o workspace **não cresce** com o contexto (1K = 8K = 32K no mesmo valor) e o total do indexer cai de ≈ 455 MiB para < 100 MiB. (b) Rodada de 32K reportando `phys_footprint` **antes e depois**, mais 3 servidores × 4 requests de 32K **sem SIGKILL**. |
| **8** | **E1(b) pós-prefill.** Medir a saída greedy do lote contra o M=1 nos prompts de 1K, 8K, 32K e um de código, ≥ 64 tokens, em depth 0 e depth 2. | **`tests/idxm_e1b_post_prefill.rs`**: exatamente igual, ou primeira divergência com margem AR ≤ 2 ULP bf16 (regra E1(b), `docs/tasks/_worker_specs/TIDX-COMMON.md:27`). Margem > 2 ULP → **`ask`**, sem relaxar limiar. |
| **9** | **Flip do padrão de produção + medição final.** Default = lote (com `LLMH_PREFILL_M1=1` como saída de emergência); A/B alternado base × novo, N = 3, com `pmset` gravado; decode 1K/8K/32K sem regressão; relatório de pico de memória em 32K. | **Gate próprio da IDXm**: TTFT 1K ≤ 1,5 s, 8K ≤ 10 s, 32K ≤ 45 s (protocolo comum, `docs/benchmarks/2026-12-14-idxe-context-32k.md:8-13`); decode 1K/8K/32K sem regressão no A/B; `ratchet_pending/IDXm.json` com as métricas novas de TTFT; `docs/benchmarks/2026-12-1x-idxm-batched-prefill.md`. |

### 6.1 Ordem de ataque e por quê

```
1 (diagnóstico) ──► decide entre:
   ├─ gargalo = host (PLE/serialização) ──► 6 (N6/N8) → 7 → 8 → 9
   └─ gargalo = indexer (score/atenção)  ──► 3 → 4 → 5 → 7 → 8 → 9
```

O passo **3** (paridade do lote com indexer) é **obrigatório antes de qualquer otimização**: sem ele, uma otimização do score/top-k pode mudar a seleção de blocos e a paridade só aparecer tarde (e a regra da trilha é escalar, não relaxar).

### 6.2 Riscos do plano

- **Não mexer no `1e-12` nem na ordem de emissão** dos ids (passo 5): é o invariant que sustenta a paridade do indexer.
- **Não aumentar o workspace** (passo 7): o SIGKILL de 32K já é um problema pré-existente e não atribuído (`docs/tasks/_judge_reports/IDXij.md:144`).
- **Não trocar o padrão antes do passo 8**: a regra E1(b) pode reprovar na posição 0 do prompt, e a spec exige escalar nesse caso.
- **Medições em máquina quieta** e com `lockf -k /tmp/llmh-pack.lock` (restrição da trilha), porque as janelas do IDXj showed deriva de ~5 % no decode M=1 (`docs/tasks/_worker_reports/IDXj.md:31`).

---

## Apêndice A — Índice das citações principais

| Tema | Arquivo:linha |
|---|---|
| Trait do engine | `engine/crates/model/src/engine_api.rs:3-11` |
| M=1 `prefill` | `engine/crates/gpu/src/metal_engine.rs:1829-1833`, `:1208-1230`, `:1236-1284` |
| Lote: entry points | `engine/crates/gpu/src/metal_engine.rs:570-611`, `:678-748` |
| Lote: chunk | `engine/crates/gpu/src/metal_engine.rs:910-1130` (commit único em `:1104`) |
| Lote: desvio do indexer | `engine/crates/gpu/src/metal_engine.rs:1009-1019` |
| `qsa_layer` denso | `engine/crates/gpu/src/prefill.rs:1315-1383` |
| Atenção densa do chunk | `engine/crates/gpu/src/prefill.rs:1254-1309` |
| Workspace do prefill | `engine/crates/gpu/src/prefill.rs:259-305`, `:282-283`, `:72`, `:78` |
| GDN em lote | `engine/crates/gpu/src/prefill.rs:838-950` |
| PLE em lote | `engine/crates/gpu/src/prefill.rs:603-708` (gather host em `:622`) |
| Sidecar PLE / prefetch | `engine/crates/model/src/ple.rs:162-194`, `:199-218` |
| Bloco QSA | `engine/crates/gpu/src/blk_qsa.rs:60-81`, `:150-178`, `:255-264`, `:274-442`, `:358-401`, `:467-484` |
| Indexer: cache/workspace | `engine/crates/gpu/src/k_index.rs:423-452`, `:506-510`, `:515-574` |
| Indexer: passo | `engine/crates/gpu/src/k_index.rs:585-675` |
| Indexer: oráculo CPU | `engine/crates/model/src/qsa_indexer.rs:1-120`, `:160-200`, `:250-330` |
| Kernel de score | `engine/crates/gpu/kernels/k_index.metal:168-292` (bf16: `:1131-1310`) |
| Kernel de top-k | `engine/crates/gpu/kernels/k_index.metal:305-585` |
| Atenção esparsa (lote / M=1) | `engine/crates/gpu/kernels/k_index.metal:1325-1617`, `:1618-…` |
| Atenção esparsa genérica | `engine/crates/gpu/kernels/k_attn.metal:929-1153` |
| Spec: modo de prefill | `engine/crates/gpu/src/spec.rs:2469-2513`, `:2532-2537`, `:2687-2736` |
| Servidor | `engine/crates/server/src/bin/serve.rs:90-113`, `engine/crates/server/src/engine_thread.rs:136-149`, `:299-334` |
| Memória 32K / SIGKILL | `docs/tasks/_worker_reports/V18.md:65,86`, `docs/tasks/_judge_reports/IDXij.md:144`, `docs/tasks/_worker_reports/IDXk.md:93` |
| Paridade (limiares V12) | `docs/tasks/_judge_reports/V12.md:83,126,206,237` |
| E1(b) | `docs/tasks/_worker_specs/TIDX-COMMON.md:27`, `docs/reviews/2026-12-13-emenda-e9-v15-spec.md:11,16` |
| MTPLX: chunk | `mtplx/generation.py:2425-2444`, `:1086-1329` |
| MTPLX: produtor/seletor | `mtplx/kernels/qsa_indexer_prefill.py:1-25`, `:59-63`, `:109-130`, `:291-292`, `:329-330` |
| MTPLX: preparo | `mtplx/kernels/qsa_indexer_prepare.py:259-307`, `:405-439` |
| MTPLX: atenção | `native_extensions/qsa_kernels/kernels/steel_qwen4_qsa_sparse_gqa.h:47-190` |
| MTPLX: memória | `mtplx/models/qwen4_exp.py:2042-2055`, `:3393`, `:4814-4885` |
