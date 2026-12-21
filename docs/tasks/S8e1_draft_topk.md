# Task S8e-1 — Draft Não-Greedy com GPU `topk_rows` + `draft_probs` Esparso

**Motivação (medida pelo `spec_prof:` de S8e-0):**
Com `ThinkingTokenPolicy` encaminhando `topk_verify_k`, `accept_host_ms` caiu de **`746.9 ms → 0.69 ms` (`1,082×`)** e `T=0.2` subiu para `99.0 tok/s`. O último gargalo do caminho não-greedy é **`draft_ms`**:

| `511 tok` | `T=0.0` (greedy) | `T=0.2` (`top_k=20`) | `T=0.6` (`top_k=20`) |
|---|---:|---:|---:|
| **`draft_ms`** | **`411.8 ms`** | **`1,073.3 ms` (`+661 ms`!)** | **`1,192.2 ms` (`+780 ms`!)** |
| `accept_host_ms` | `0.34 ms` | `0.69 ms` | `0.78 ms` |

Em `engine/crates/gpu/src/spec/engine/step.rs:301-322`, cada token de draft ainda:
1. Copia `248,320` floats (`~1 MB`, `3×/step`) em `FastMtp::draft_one_logits`.
2. Chama `policy.sample_draft(&logits)` → `shaped_distribution` (`O(V log V)` + alocações `~2 MB` `Vec<f64>`).

## Arquivos permitidos
- `engine/crates/gpu/src/spec/fast_mtp.rs`
- `engine/crates/gpu/src/spec/fast_mtp/draft.rs`
- `engine/crates/gpu/src/spec/policy.rs`
- `engine/crates/gpu/src/spec/engine/step.rs`
- `engine/crates/server/src/thinking.rs`

*(Não editar outros arquivos; não commitar/push; não reiniciar `serve` nem rodar testes GPU.)*

## Contrato e Invariantes

1. **`FastMtp` (`fast_mtp.rs` + `fast_mtp/draft.rs`):**
   - Adicionar scratch lazy para top-k (`Option<(usize, TopkScratch, BufView, BufView)>`, seguindo o mesmo padrão de `VerifyState::topk_scratch` em `verify/state.rs` e `verify/state/execute.rs`).
   - Adicionar `pub(in crate::spec) fn draft_one_topk(&mut self, ctx: &MetalContext, widened: &[f32], token: u32, k: usize) -> Result<(Option<Vec<(u32, f32)>>, Vec<f32>, Option<f64>)>`:
     - Espelha `draft_one_logits` (`draft.rs:439-487`), usando `self.draft_plans[0].select_mut(pos)`.
     - Se `self.frspec.is_some()`, retornar `Ok((None, h_next, gpu_s))` (ou cair no caminho denso no caller — manter FRSpec 100% intacto!).
     - Se `self.frspec.is_none()` e `1 <= k <= blk_top::MAX_TOPK`: após `rec.replay_resolved(&plan.dispatches)?;`, emitir `rec.memory_barrier()?;` e `blk_top::topk_rows(&mut rec, &self.logits, scratch, &out_vals, &out_idxs, self.vocab, 1, k)?;` no **mesmo command buffer**.
     - Ler de volta **apenas** `k` pares `(token_id, logit)` (`160 B` para `k=20`), sem copiar `self.logits`.
     - Garantir que `k_topk_block` / `k_topk_reduce` estão no `PipelineCache` de `FastMtp` (eles vêm de `blk_top::KERNEL_SOURCE`; verifique `fast_mtp.rs`!).

2. **`TokenPolicy` (`spec/policy.rs` + `server/src/thinking.rs`):**
   - Adicionar métodos default no trait `TokenPolicy`:
     - `sample_draft_topk(&mut self, topk: &[(u32, f32)]) -> Result<(u32, Vec<(usize, f64)>)>` (reusa `model::sampler::shaped_distribution_from_topk` e amostra direto nos `K` pares!).
     - `verify_draft_topk_sparse(&mut self, topk: &[(u32, f32)], draft_token: u32, draft_probs: &[(usize, f64)]) -> Result<VerifyStepOutcome>` (mesma matemática exata de rejection sampling de `verify_draft_topk`, mas fazendo lookup `q_at` no slice esparso de `K` entradas em vez de `Vec<f64>` de 248K!).
   - Implementar ambos em `SamplerTokenPolicy` **e encaminhar ambos em `ThinkingTokenPolicy`** (`engine/crates/server/src/thinking.rs:357+`, observando `self.processor.observe(outcome.token)`!).

3. **Loop especulativo (`spec/engine/step.rs:301-385`):**
   - Quando `!policy.is_greedy()` e `let Some(topk_k) = policy.topk_verify_k()`:
     - Chamar `self.mtp.draft_one_topk(ctx, &cur_hidden, cur_token, topk_k)?` e `policy.sample_draft_topk(&cands)?` (guardando `draft_probs_sparse: Vec<Option<Vec<(usize, f64)>>>`).
     - Se `draft_one_topk` retornar `None` (ex.: FRSpec), fazer fallback limpo para `draft_one_logits` + `sample_draft` (ou manter a variável de fallback coerente).
     - Na verificação (linha `364`), quando `draft_probs_sparse[i]` for `Some(ref q)` e `!vr.topk.is_empty()`, chamar `policy.verify_draft_topk_sparse(&vr.topk[i], draft_tokens[i], q)?`.
   - Caminho greedy (`T=0.0`), `top_k == 0`, `top_k > 64`, penalidades ativas e `logprobs` permanecem **100% inalterados**.

## Verificação obrigatória (CPU-only)
1. `cd engine && cargo check --release --workspace --tests`
2. `cd engine && cargo test --release -p gpu --lib -- --skip ignored`
3. `cd engine && cargo test --release -p server --lib`

Reporte o resultado exato dos 3 comandos e o `git diff --stat`.
