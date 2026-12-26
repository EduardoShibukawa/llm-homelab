use anyhow::{Result, bail};

pub trait LmEngine: Send {
    fn reset(&mut self);
    /// Prefill a fresh sequence and return the logits for its last token.
    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>>;
    /// Append one token and return the logits for the new last position.
    fn decode(&mut self, id: u32) -> Result<Vec<f32>>;
    fn vocab(&self) -> usize;
    fn max_context(&self) -> usize;

    /// Snapshot opaco para prefix cache (default: não suportado).
    fn take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
    /// Portable snapshot including QSA KV/indexer bytes so divergent prompts
    /// can be restored without losing cached prefixes (default: None).
    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
    /// Estimated heap size in bytes of a snapshot returned by this engine.
    fn prefix_snapshot_bytes(&self, _snap: &dyn std::any::Any) -> usize {
        0
    }
    /// True if the snapshot contains full QSA KV bytes (safe across divergent prompts).
    fn prefix_snapshot_has_kv(&self, _snap: &dyn std::any::Any) -> bool {
        false
    }
    /// Restaura snapshot opaco de prefix cache.
    fn restore_prefix_snapshot(&mut self, _snap: &dyn std::any::Any) -> Result<()> {
        bail!("prefix cache snapshot not supported by this engine")
    }
    /// Prefill continuando estado atual (sem reset). Default: reset+prefill.
    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.reset();
        self.prefill(ids)
    }
    /// Prefill a sequence with vision embeddings injected at every `image_token_id`
    /// position (default: unsupported).
    fn prefill_vision(
        &mut self,
        _ids: &[u32],
        _image_token_id: u32,
        _image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        bail!("vision prefill not supported by this engine")
    }
    /// Lazily initialize a row-batched continuous batching pool (`B = 2..=4`).
    /// Returns `Ok(true)` if supported and ready, `Ok(false)` otherwise.
    fn ensure_batch_pool(&mut self, _num_slots: usize, _cap_tokens: usize) -> Result<bool> {
        Ok(false)
    }
    /// Import a portable `PrefixSnapshot` into a batch pool slot.
    fn batch_import_snapshot(&mut self, _slot: usize, _snap: &dyn std::any::Any) -> Result<()> {
        bail!("batch decode not supported by this engine")
    }
    /// Export a batch pool slot back to a portable `PrefixSnapshot`.
    fn batch_export_snapshot(&self, _slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
    /// Advance `slot_ids` (`2..=4` active slots) by one token, returning `[rows][vocab]` logits.
    fn batch_step_logits(
        &mut self,
        _slot_ids: &[u32],
        _token_ids: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        bail!("batch decode not supported by this engine")
    }
    /// Advance `slot_ids` (`2..=4` active slots) by one token, returning greedy argmax token IDs.
    fn batch_step_argmax(&mut self, _slot_ids: &[u32], _token_ids: &[u32]) -> Result<Vec<u32>> {
        bail!("batch decode not supported by this engine")
    }
    /// Effective cap of the initialized batch pool (if any).
    fn batch_pool_cap_tokens(&self) -> Option<usize> {
        None
    }
    /// Effective number of slots in the initialized batch pool (if any).
    fn batch_pool_num_slots(&self) -> Option<usize> {
        None
    }
    /// Optional single-pass packed speculative verify wave for greedy batch
    /// slots (audit #2, gated by `LLMH_BATCH_SPEC_PACKED=1`). Default falls
    /// back to `batch_step_argmax` returning 1 token per slot.
    fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        _max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let toks = self.batch_step_argmax(slot_ids, last_tokens)?;
        Ok(toks.into_iter().map(|t| vec![t]).collect())
    }
    /// Reset per-slot speculative lookup state when a new request is admitted
    /// into `slot`. Default is a no-op.
    fn batch_reset_spec_slot(&mut self, _slot: usize, _prompt_tokens: &[u32]) {}
    /// Release any on-demand paged KV pages owned by `slot`. Default is a no-op.
    fn batch_release_slot(&mut self, _slot: usize) {}
    /// Format and reset accumulated batch speculative stats for logging at wave end.
    fn batch_spec_stats_summary(&mut self) -> Option<String> {
        None
    }
}

impl LmEngine for crate::model40::Qwen4Model {
    fn reset(&mut self) {
        crate::model40::Qwen4Model::reset(self);
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        // The inherent S5a API returns `[S,V]`; the engine trait intentionally
        // narrows that result to the final row without another forward pass.
        let logits = crate::model40::Qwen4Model::prefill(self, ids)?;
        let vocab = crate::model40::Qwen4Model::vocab(self);
        Ok(logits[logits.len() - vocab..].to_vec())
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        crate::model40::Qwen4Model::decode(self, id)
    }

    fn vocab(&self) -> usize {
        crate::model40::Qwen4Model::vocab(self)
    }

    fn max_context(&self) -> usize {
        crate::model40::Qwen4Model::max_context(self)
    }
}

/// Deterministic in-memory engine for API and orchestration tests.
#[derive(Debug, Clone)]
pub struct MockEngine {
    vocab: usize,
    max_context: usize,
    history: Vec<u32>,
}

impl MockEngine {
    pub fn new(vocab: usize, max_context: usize) -> Self {
        assert!(vocab > 0, "MockEngine vocabulary must be non-empty");
        assert!(max_context > 0, "MockEngine context must be non-zero");
        Self {
            vocab,
            max_context,
            history: Vec::new(),
        }
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    fn validate_token(&self, id: u32) -> Result<()> {
        if id as usize >= self.vocab {
            bail!(
                "token id {id} is outside MockEngine vocabulary {}",
                self.vocab
            );
        }
        Ok(())
    }

    fn deterministic_logits(&self) -> Vec<f32> {
        let last = self.history.last().copied().unwrap_or(0) as u64;
        let position = self.history.len() as u64;
        (0..self.vocab)
            .map(|index| {
                let mixed = (index as u64)
                    .wrapping_mul(31)
                    .wrapping_add(last.wrapping_mul(17))
                    .wrapping_add(position.wrapping_mul(13));
                (mixed % 1009) as f32 / 1008.0
            })
            .collect()
    }
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new(256, 2048)
    }
}

impl LmEngine for MockEngine {
    fn reset(&mut self) {
        self.history.clear();
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            bail!("prefill requires at least one token");
        }
        if ids.len() > self.max_context {
            bail!(
                "prefill length {} exceeds maximum context {}",
                ids.len(),
                self.max_context
            );
        }
        for &id in ids {
            self.validate_token(id)?;
        }
        self.history.clear();
        self.history.extend_from_slice(ids);
        Ok(self.deterministic_logits())
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        self.validate_token(id)?;
        if self.history.is_empty() {
            bail!("decode requires a prior prefill or reset followed by prefill");
        }
        if self.history.len() == self.max_context {
            bail!("decode would exceed maximum context {}", self.max_context);
        }
        self.history.push(id);
        Ok(self.deterministic_logits())
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn max_context(&self) -> usize {
        self.max_context
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_is_deterministic_and_resettable() {
        let mut engine = MockEngine::new(32, 8);
        let prefill = engine.prefill(&[1, 2, 3]).unwrap();
        let decode = engine.decode(4).unwrap();
        assert_eq!(prefill.len(), 32);
        assert_eq!(decode.len(), 32);
        assert_eq!(engine.history(), &[1, 2, 3, 4]);
        engine.reset();
        assert!(engine.history().is_empty());
        assert_eq!(engine.prefill(&[1, 2, 3]).unwrap(), prefill);
        assert_eq!(engine.decode(4).unwrap(), decode);
    }

    #[test]
    fn mock_rejects_invalid_sequences_without_mutating() {
        let mut engine = MockEngine::new(4, 2);
        assert!(engine.prefill(&[]).is_err());
        assert!(engine.prefill(&[0, 1, 2]).is_err());
        assert!(engine.prefill(&[4]).is_err());
        assert!(engine.decode(0).is_err());
        engine.prefill(&[0, 1]).unwrap();
        let history = engine.history().to_vec();
        assert!(engine.decode(2).is_err());
        assert_eq!(engine.history(), history);
    }
}
