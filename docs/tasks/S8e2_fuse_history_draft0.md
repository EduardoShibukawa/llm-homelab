# Task S8e-2 — Fundir `pending_mtp_history` + `draft_0` no caminho não-greedy (`T>0`)

**Motivação (medida pelo `spec_prof:` após S8e-1 `7381c8b`):**
O caminho não-greedy já tem `accept_host_ms = 0.91 ms` e zero cópia de logits no verify e no draft, mas `draft_ms` ainda está em **`1,141–1,170 ms`** vs **`413 ms`** no greedy porque `spec/engine/step.rs:306` chama `self.flush_pending_mtp_history()?` (1 command buffer síncrono extra **todo step**) antes de rodar `draft_one_topk` para `depth_idx = 0..k`.

## Arquivos permitidos
- `engine/crates/gpu/src/spec/fast_mtp/draft.rs`
- `engine/crates/gpu/src/spec/engine/step.rs`

*(Não editar outros arquivos; não commitar/push; não reiniciar `serve` nem rodar testes GPU.)*

## Contrato e Invariantes

1. **`FastMtp::history_and_draft_one_topk` em `engine/crates/gpu/src/spec/fast_mtp/draft.rs`:**
   - Adicionar `pub(in crate::spec) fn history_and_draft_one_topk(&mut self, ctx: &MetalContext, pending_hiddens: &[f32], pending_tokens: &[u32], widened: &[f32], token: u32, k: usize) -> Result<(Option<Vec<(u32, f32)>>, Vec<f32>, Option<f64>)>`.
   - Se `self.frspec.is_some()`, retornar `Ok((None, Vec::new(), None))` **sem** alterar `self.cache` nem buffers (caller faz o fallback).
   - Validar `h = pending_tokens.len() <= MAX_MTP_DEPTH`, `pending_hiddens.len() == h * MTP_WIDENED`, `1 <= k <= blk_top::MAX_TOPK`.
   - Chamar `self.make_room(h + 1)?`, pegar `base_pos = self.cache.len()` e checar overflow (`base_pos + h + 1 <= self.cache.cap()`).
   - Seguir exatamente o staging de `history_and_draft_greedy_commit` (`draft.rs:140-176`):
     - Stage `hist_widened[i]`, `hist_token[i]`, `rope_slots[i]` para `pos = base_pos + i` (`0..h`).
     - Stage `draft0_widened`, `draft_tokens[0]`, `rope_slots[MAX_MTP_DEPTH]` para `pos = base_pos + h`.
     - Garantir `draft_topk_scratch` alocado (lazy, mesmo padrão de `draft_one_topk`).
   - Em **um único** `Recorder::new_concurrent`:
     - Replay `hist_plans[i].select_mut(base_pos + i)` para `i in 0..h` com `rec.memory_barrier()?` entre cada etapa.
     - Se `h > 0`, `rec.memory_barrier()?`; replay `draft_plans[0].select_mut(base_pos + h)`.
     - `rec.memory_barrier()?`; `blk_top::topk_rows(..., vocab, 1, k)?`.
     - `rec.commit_and_wait()?`.
   - Atualizar `self.cache.set_len(base_pos + h + 1)?` e retornar apenas os `k` pares `(id, val)` + `self.hyper_a.as_f32().to_vec()` + `gpu_s`.
   - Dica de reuso: evitar duplicação desnecessária extraindo um helper privado se ficar mais limpo (opcional).

2. **`engine/crates/gpu/src/spec/engine/step.rs` (branch não-greedy, linhas `305-355`):**
   - Quando `draft_topk_k` for `Some(topk_k)`:
     - **Não** chamar `self.flush_pending_mtp_history()?` antes do loop!
     - Em `depth_idx == 0`, chamar `self.mtp.history_and_draft_one_topk(ctx, &self.pending_mtp_hiddens, &self.pending_mtp_tokens, &cur_hidden, cur_token, topk_k)?`.
     - Se retornar `Some(cands)`, limpar `self.pending_mtp_hiddens` e `self.pending_mtp_tokens` (pois já foram gravados no CB fundido!), amostrar com `policy.sample_draft_topk(&cands)?` e seguir normalmente.
     - Se retornar `None` (FRSpec), chamar `self.flush_pending_mtp_history()?` e cair no caminho denso (`draft_one_logits` + `sample_draft`).
     - Em `depth_idx > 0`, continuar chamando `self.mtp.draft_one_topk(...)`.
   - Quando `draft_topk_k` for `None`, manter `self.flush_pending_mtp_history()?` + `draft_one_logits` exatamente como antes.
   - O caminho greedy (`T=0.0`) permanece 100% inalterado.

## Verificação obrigatória (CPU-only)
1. `cd engine && cargo check --release --workspace --tests`
2. `cd engine && cargo test --release -p gpu --lib -- --skip ignored`
3. `cd engine && cargo test --release -p server --lib`

Reporte o resultado exato dos 3 comandos e o `git diff --stat`.
