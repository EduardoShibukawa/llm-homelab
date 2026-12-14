# Relatório do Juiz — IDXc (integração do indexer QSA ao motor)

**Data:** 2026-12-14  
**Commit auditado:** `85be718` (`IDXc: liga indexer QSA ao motor (contexto 8K/32K, atenção esparsa)`)  
**VERDICT: FAIL**

---

## 1. Resumo executivo

A bateria nominal do commit `85be718` passa (`cargo test --workspace` = 78 suítes ok, `ratchet.py check` = `RATCHET OK`, `idxb_sparse` = `rel_l2 3.633e-3`, servidor com `LLMH_QSA_INDEXER=1 LLMH_KV_CAP=8192` responde sem NaN em prompt curto). Porém, a auditoria do código revelou **3 bugs críticos de correção** nos kernels/cache do indexer e **lacunas estruturais** no `plan.rs` que impedem a aprovação de IDXc como está:

1. **Corrupção de memória na `Arena` (`BufView::rebind` com offset absoluto em `k_index.rs`)** — `raw_tail`, `pool_range` e `indexer_step` passam offsets relativos (ou `0`) para `BufView::rebind`, que sobrescreve `self.offset` absoluto no `MTLBuffer` do pool da `Arena`. Isso faz `ws.qk`, `ws.q_raw`, `ws.q`, `ws.scores`, `raw_tail` e `pool_range` pisarem no offset 0 do pool (sobrescrevendo uns aos outros, impedindo `cache.pooled` de receber os blocos pooleados, e sobrescrevendo `token`, `embedded` e `hyper` no pool 0 do `MetalEngine` a partir do token 17).
2. **RoPE incorreto no pooling incremental (`k_index_pool` em `k_index.metal:79`)** — `blk_start = uint(gid) * ratio` não considera o índice inicial do bloco (`block_offset`). Todo bloco pooleado incrementalmente (decode M=1 ou chunks subsequentes de prefill) recebe RoPE da posição `0` em vez da posição absoluta do bloco.
3. **Mismatch de stride e lixo residual em `block_ids`/`block_valid` (`k_index.rs:450` vs `blk_qsa.rs:352`)** — `topk_blocks_parallel` escreve com `top_k = ws.top_k.min(cache.blocks)`, mas `sdpa_sparse` lê com stride `ws.top_k` (512). Em `rows > 1` com `cache.blocks < 512` (prefill em lote), as linhas leem slots de outras linhas; após `reset()` em M=1, slots `cache.blocks..512` retêm valores antigos.

---

## 2. Evidência de execução (estado `85be718`)

- **Alimentação / lock:** AC Power (100%), comandos de GPU sob `lockf -k /tmp/llmh-pack.lock`.
- **Árvore:** `git status` limpo nos rastreados; 4 arquivos não rastreados pré-existentes em `docs/benchmarks/decode_bench_20261214T*_8k-sparse.json`.
- **`cd engine && lockf -k /tmp/llmh-pack.lock cargo test --workspace`:** exit code 0, **78 suítes ok**, 0 falhas.
- **`python3 docs/tasks/_runner/ratchet.py check`:** exit code 0, **`RATCHET OK`**.
- **`cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxb_sparse -- --nocapture`:**
  - `96 passos, cap 256: esparsa×densa rel_l2=3.633e-3; cursor do indexer 96` (passou).
- **Smoke do servidor (`serve` release, `LLMH_BACKEND=metal LLMH_MTP_DEPTH=0`, prompt de 35 tokens, `max_tokens=24`, `temperature=0.0`):**
  - Sem indexer (`/health`: `context_limit=2048, indexer=false`): `1.51 s`, sem NaN, `reasoning='The user asks a simple question: "What is 2+2? Answer in one short sentence." Just answer.'`.
  - Com indexer (`LLMH_QSA_INDEXER=1 LLMH_KV_CAP=8192`, `/health`: `context_limit=8192, kv_cap_requested=8192, indexer=true, indexer_block_topk=512`): `1.71 s`, sem NaN, `reasoning='The user asks "What is 2+2?" and wants a one short sentence answer.'`, `content='2 + 2'`.
  - **Divergência observada abaixo do orçamento (59 < 2048 tokens):** num contexto de 59 tokens todos os blocos cabem no `top_k=512`; a divergência precoce no 4º token gerado é sintoma direto da corrupção do offset 0 do pool 0 (`hyper` pisado por `k_dest` a partir do token 17).

---

## 3. Auditoria técnica detalhada

### 3.1 Bugs críticos

1. **`BufView::rebind` com offset absoluto ([arena.rs:80-85](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/arena.rs#L80-L85), [k_index.rs:288-313](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/k_index.rs#L288-L313), [k_index.rs:399-439](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/k_index.rs#L399-L439)):**
   - `BufView::rebind(offset, elements, element_size)` atribui `self.offset = offset` (absoluto no buffer da `Arena`).
   - `IndexerCache::raw_tail` faz `view.rebind(start * 4, ...)` sem somar `self.raw.offset()`.
   - `IndexerCache::pool_range` faz `raw.rebind(...)` e `pooled.rebind(...)` sem somar `self.raw.offset()` e `self.pooled.offset()`. Como `score_blocks` lê `&cache.pooled` (offset original), o pooling grava em outro endereço e `cache.pooled` nunca é preenchido.
   - `indexer_step` chama `rebind(0, ...)` em `ws.qk`, `ws.q_raw`, `ws.q` e `ws.scores`, colapsando todos os 4 buffers temporários no offset 0 do pool (aliasing `q_prepared` com `scores` durante `k_index_score` e sobrescrevendo `token`/`embedded`/`hyper` do `MetalEngine` no pool 0).
   - `idxb_sparse` não detectou porque `TOKENS = 96` (24 blocos < 512) seleciona todos os blocos mesmo com `scores` zerados/corrompidos, e `x_buf`/`sparse_out` foram alocados após o indexer no pool.

2. **RoPE de bloco sem `block_offset` ([k_index.metal:79](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/kernels/k_index.metal#L79), [k_index.rs:89-127](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/k_index.rs#L89-L127)):**
   - `k_index_pool` usa `const uint blk_start = uint(gid) * ratio;`.
   - Em pooling incremental (`pool_range`), `gid` começa em `0` para cada bloco novo; portanto todo bloco novo recebe RoPE na posição `0` em vez de `(block_offset + gid) * ratio`, divergindo do oráculo `model::qsa_indexer::prepare_blocks`.

3. **Stride incompatível e slots residuais em `ids`/`valid` ([k_index.rs:450-451](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/k_index.rs#L450-L451), [blk_qsa.rs:352-367](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/blk_qsa.rs#L352-L367)):**
   - `indexer_step` despacha `topk_blocks_parallel` com `top_k = ws.top_k.min(cache.blocks)`, mas `sdpa_sparse` recebe `top_k = state.workspace.top_k()` (`512`).
   - Para `rows > 1` com `cache.blocks < 512`, `row_ids = block_ids + row * 512` lê dados de outras linhas.
   - Para `rows == 1` após `reset()`, slots `cache.blocks..512` preservam lixo de sequências anteriores.

### 3.2 Verificação de `plan.rs` (máscaras e `pos_patches`)

- **`kernel_rw_mask` ([plan.rs:128](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/plan.rs#L128), [plan.rs:133-137](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/plan.rs#L133-L137)):**
  - `k_attn_sparse`: `(0b110111, 0b01000)` — lê `q(0), kcache(1), vcache(2), block_ids(4), block_valid(5)`, escreve `out(3)`. **Correto.**
  - `k_index_pool`: `(0b011, 0b100)` — lê `raw_keys(0), norm_weight(1)`, escreve `pooled(2)`. **Correto.**
  - `k_index_score`: `(0b011, 0b100)` — lê `q(0), pooled(1)`, escreve `scores(2)`. **Correto.**
  - `k_index_topk` / `k_index_topk_parallel`: `(0b001, 0b110)` — lê `scores(0)`, escreve `ids(1), valid(2)`. **Correto.**
  - `k_index_split_qk`: `(0b001, 0b110)` — lê `qk(0)`, escreve `q(1), k(2)`. **Correto.**
  - `k_index_prepare`: `(0b011, 0b100)` — lê `raw(0), norm_weight(1)`, escreve `out(2)`. **Correto.**
  - Lacuna menor: o teste unitário `every_known_decode_kernel_has_rw_mask` não lista esses novos kernels.
- **`pos_param_index` ([plan.rs:199-207](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/plan.rs#L199-L207)):**
  - `k_kv_append` → param `1` (`pos0`): **correto.**
  - `k_index_prepare` → param `4` (`pos_start`): **correto.**
  - `k_index_score` → param `5` (`pos_start`): **correto**, mas `k_index_score` também depende de `n_blocks` (param `3`) e da grade `groups = ceil(n_blocks / 128)`, e nem chega a ser capturado em `pos0 = 0` (`cache.blocks == 0`).
  - `k_attn_sparse` → **ausente**: param `2` é `kv_len = pos0 + 1` (não `pos0`). Sem patchear `kv_len`, o replay ficaria preso em `visible = 1`.
- **Outras lacunas observadas:**
  - `MetalEngine::sync_qsa_cache_lengths` ([metal_engine.rs:1538](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/metal_engine.rs#L1538)) não sincroniza o cursor do indexer (`block.sync_indexer(len)`).
  - `MetalEngine::open` deixa `plan = None` com indexer, o que quebra `SpecMetalEngine` (default `LLMH_MTP_DEPTH=2` do servidor) ao acessar `plan.rope_cache()`.
  - `HANDOFF.md` afirma que os kernels esparsos ainda não têm máscara RW em `plan.rs`, mas o próprio commit `85be718` já as incluiu.

---

## 4. Veredito e ações necessárias

**VERDICT: FAIL** (commit `85be718` contém corrupção de memória na `Arena`, RoPE incorreto no pooling incremental e mismatch de stride em `ids`/`valid`).

Para passar para a Parte 2 (reativação do `DecodePlan` com indexer):
1. Corrigir os offsets relativos (`base + offset`) em `k_index.rs` (usando `sub_f32` / `self.raw.offset() + ...`).
2. Passar `block_offset` para `k_index_pool` para RoPE absoluto por bloco e validar pooling incremental contra o oráculo CPU.
3. Passar sempre `ws.top_k` consistente para `topk_blocks_parallel` e `sdpa_sparse` (o kernel já preenche `slot >= count` com `valid = 0`).
4. Adaptar `DecodePlan` para suportar o indexer (offsets/parâmetros dinâmicos por passo e `kv_len` em `k_attn_sparse`), validar `unknown_kernels == 0`, paridade e benchmark 8K.
