# Task S8e-0 — Emitir `spec_prof:` por request no `serve`

**Objetivo:** Adicionar telemetria `spec_prof:` (1 linha `eprintln!` ao final de cada request especulativo no `serve`) expondo `SpecStats` para separar exatamente quanto do gap `T=0.0 (101.5 tok/s)` vs `T=0.2/0.6 (73–75 tok/s)` vem de **tempo de draft/verify/host** vs **taxa de aceitação MTP**.

## Arquivos permitidos (apenas estes 3)
1. `engine/crates/gpu/src/spec/engine.rs`
2. `engine/crates/gpu/src/spec/engine/step.rs`
3. `engine/crates/server/src/engine_thread.rs`

## Especificação exata (`file:line`)

### 1. `engine/crates/gpu/src/spec/engine.rs` (linhas 38–72, trait `SpecLmEngine`)
Adicionar dois métodos com implementação default no final do trait `SpecLmEngine`:
```rust
    /// Reset cumulative speculative stats before a request (no-op if unsupported).
    fn spec_reset_stats(&mut self) {}
    /// Snapshot cumulative speculative stats for telemetry (`None` if unsupported).
    fn spec_stats(&self) -> Option<SpecStats> { None }
```

### 2. `engine/crates/gpu/src/spec/engine/step.rs` (linhas 12–36, `impl SpecLmEngine for SpecMetalEngine`)
Implementar os dois métodos usando os métodos já existentes `SpecMetalEngine::reset_stats` (`engine.rs:399`) e `SpecMetalEngine::stats` (`engine.rs:395`):
```rust
    fn spec_reset_stats(&mut self) {
        self.reset_stats();
    }

    fn spec_stats(&self) -> Option<SpecStats> {
        Some(self.stats().clone())
    }
```

### 3. `engine/crates/server/src/engine_thread.rs`
- Logo **antes** do loop `'outer: while generated_ids.len() < request.max_tokens` (linha `1763`):
  ```rust
  engine.spec_reset_stats();
  ```
- Logo **após** `report_host_prof("spec", generated_ids.len(), decode_started);` (linha `1799`):
  ```rust
  if let Some(st) = engine.spec_stats()
      && st.steps > 0
  {
      eprintln!(
          "spec_prof: steps={} emitted={} drafted={} accepted={} accept_rate={:.3} tok_per_step={:.3} draft_ms={:.2} verify_ms={:.2} accept_host_ms={:.2} commit_ms={:.2} total_step_ms={:.2} decode_tok_s={:.2} rollbacks={} fallback_ar={}",
          st.steps,
          st.emitted_tokens,
          st.drafted,
          st.accepted_drafts,
          st.acceptance_rate(),
          st.tokens_per_step(),
          st.draft_s * 1000.0,
          st.verify_s * 1000.0,
          st.accept_host_s * 1000.0,
          st.commit_rollback_s * 1000.0,
          st.total_step_s * 1000.0,
          st.decode_tok_s(),
          st.rollbacks,
          st.fallback_ar_steps,
      );
  }
  ```

## Regras
- Não editar nenhum outro arquivo.
- Não commitar nem fazer push.
- Não reiniciar `serve` nem rodar testes GPU (somente CPU).
- Verificar com:
  1. `cd engine && cargo check --release --workspace --tests`
  2. `cd engine && cargo test --release -p server --lib`
- Ao terminar, reporte o resultado exato dos dois comandos e o `git diff --stat`.
