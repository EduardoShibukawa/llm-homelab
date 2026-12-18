//! V15 spec — política de token (`TokenPolicy`) e adaptador do sampler.
//!
//! - **Camada:** strategies (spec); padrão Strategy (`TokenPolicy`), CPU.
//! - **Responsabilidade:** [`VerifyStepOutcome`], [`TokenPolicy`],
//!   [`SamplerTokenPolicy`] (penalidades por posição + RNG).
//! - **Quem pode depender:** `spec::engine`, `server` e testes; reexportado
//!   por `crate::spec`.
//! - **Paridade:** `tests::sampler_policy_respects_penalties_per_position`;
//!   `tests/v15_spec.rs`, `tests/idxk_spec_identity.rs`.

use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use model::sampler::{
    Sampler, SamplerConfig, SplitMix64, argmax, shaped_distribution, try_sample_with_history,
};

use super::math::*;

// ---------------------------------------------------------------------------
// TokenPolicy and SpecLmEngine traits
// ---------------------------------------------------------------------------

/// Per-position verification outcome returned by [`TokenPolicy::verify_draft`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyStepOutcome {
    pub accepted: bool,
    pub token: u32,
    pub accept_probability: f64,
}

/// Per-position token selection, logit processing, and speculative verification policy.
pub trait TokenPolicy {
    /// True when the policy selects deterministically (`temperature <= 0.0`).
    fn is_greedy(&self) -> bool;

    /// True when raw GPU `argmax` is guaranteed identical to sampling from the
    /// target logits at the current position (greedy, no active penalties, and
    /// no active logit processor modifying this position).
    fn can_use_raw_argmax(&self) -> bool {
        false
    }

    /// True if any of the next `positions` verified/bonus rows could require
    /// host access to `target_logits` (e.g., stochastic sampling, active
    /// penalties, or a thinking budget that may trigger within `positions`).
    fn needs_target_logits(&self, _positions: usize) -> bool {
        !self.can_use_raw_argmax()
    }

    /// Maximum number of new tokens allowed from this `spec_step` (`None` = unbounded).
    fn max_new_tokens(&self) -> Option<usize> {
        None
    }

    /// True if `token` is a terminal stop token.
    fn is_stop_token(&self, _token: u32) -> bool {
        false
    }

    /// Apply any per-position logit processor before sampling/verification.
    fn process_logits(&mut self, _logits: &mut [f32]) -> Result<()> {
        Ok(())
    }

    /// Propose one draft token from draft logits. In stochastic mode, returns
    /// the exact draft distribution `q` used to draw the token.
    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)>;

    /// Verify `draft_token` against `target_logits` at the current position,
    /// applying logit processors and penalties over accepted history, and
    /// recording the resulting emitted token in the accepted history.
    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome>;

    /// Sample the bonus token after all drafted tokens were accepted (or a
    /// fallback single AR step), applying logit processors and penalties over
    /// accepted history and recording the sampled token.
    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32>;
}

// ---------------------------------------------------------------------------
// SamplerTokenPolicy: CPU sampler adapter with exact penalties + RNG state
// ---------------------------------------------------------------------------

/// [`TokenPolicy`] backed by `model::sampler` (`shaped_distribution`,
/// `try_sample_with_history`, `SplitMix64`) with per-position penalties over
/// accepted history.
#[derive(Debug, Clone)]
pub struct SamplerTokenPolicy {
    config: SamplerConfig,
    rng: SplitMix64,
    seed: u64,
    prompt_tokens: Vec<usize>,
    completion_tokens: Vec<usize>,
    stop_token_ids: BTreeSet<u32>,
    max_new_tokens: Option<usize>,
}

impl SamplerTokenPolicy {
    pub fn new(
        config: SamplerConfig,
        prompt_tokens: &[u32],
        stop_token_ids: BTreeSet<u32>,
    ) -> Result<Self> {
        let prompt_usize: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
        let validator = Sampler::new(config.clone(), &[])?;
        let seed = validator.seed();
        Ok(Self {
            config,
            rng: SplitMix64::new(seed),
            seed,
            prompt_tokens: prompt_usize,
            completion_tokens: Vec::new(),
            stop_token_ids,
            max_new_tokens: None,
        })
    }

    pub fn greedy(prompt_tokens: &[u32], stop_token_ids: BTreeSet<u32>) -> Result<Self> {
        Self::new(
            SamplerConfig {
                temperature: 0.0,
                top_k: 1,
                seed: Some(0),
                ..SamplerConfig::default()
            },
            prompt_tokens,
            stop_token_ids,
        )
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn has_penalties(&self) -> bool {
        self.config.repetition_penalty != 1.0
            || self.config.presence_penalty != 0.0
            || self.config.frequency_penalty != 0.0
    }

    pub fn set_max_new_tokens(&mut self, limit: Option<usize>) {
        self.max_new_tokens = limit;
    }

    pub fn completion_tokens(&self) -> &[usize] {
        &self.completion_tokens
    }

    pub fn observe(&mut self, token: u32) {
        self.completion_tokens.push(token as usize);
    }

    /// Sample the first token from prefill logits and append it to completion history.
    pub fn sample_initial(&mut self, logits: &[f32]) -> Result<u32> {
        let token = if self.config.temperature <= 0.0 && !self.has_penalties() {
            ensure!(!logits.is_empty(), "logits must not be empty");
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite logit in greedy sample_initial"
            );
            argmax(logits) as u32
        } else {
            try_sample_with_history(
                logits,
                &self.config,
                &self.prompt_tokens,
                &self.completion_tokens,
                &mut self.rng,
            )? as u32
        };
        self.completion_tokens.push(token as usize);
        Ok(token)
    }

    fn greedy_target_token(&mut self, logits: &[f32], gpu_argmax: Option<u32>) -> Result<u32> {
        if !self.has_penalties() {
            if let Some(tok) = gpu_argmax {
                return Ok(tok);
            }
            ensure!(!logits.is_empty(), "logits must not be empty");
            return Ok(argmax(logits) as u32);
        }
        Ok(try_sample_with_history(
            logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
            &mut self.rng,
        )? as u32)
    }
}

impl TokenPolicy for SamplerTokenPolicy {
    fn is_greedy(&self) -> bool {
        self.config.temperature <= 0.0
    }

    fn can_use_raw_argmax(&self) -> bool {
        self.config.temperature <= 0.0 && !self.has_penalties()
    }

    fn max_new_tokens(&self) -> Option<usize> {
        self.max_new_tokens
    }

    fn is_stop_token(&self, token: u32) -> bool {
        self.stop_token_ids.contains(&token)
    }

    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)> {
        if self.config.temperature <= 0.0 {
            ensure!(!draft_logits.is_empty(), "draft logits must not be empty");
            return Ok((argmax(draft_logits) as u32, None));
        }
        let q = shaped_distribution(
            draft_logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
        )?;
        let token = sample_from_distribution(&q, &mut self.rng)? as u32;
        Ok((token, Some(q)))
    }

    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        if self.config.temperature <= 0.0 {
            let target_token = self.greedy_target_token(target_logits, gpu_argmax)?;
            let accepted = target_token == draft_token;
            let token = if accepted { draft_token } else { target_token };
            self.completion_tokens.push(token as usize);
            return Ok(VerifyStepOutcome {
                accepted,
                token,
                accept_probability: if accepted { 1.0 } else { 0.0 },
            });
        }
        let target_p = shaped_distribution(
            target_logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
        )?;
        let one_hot_storage;
        let q: &[f64] = match draft_probs {
            Some(q) => q,
            None => {
                let mut oh = vec![0.0f64; target_p.len()];
                if let Some(slot) = oh.get_mut(draft_token as usize) {
                    *slot = 1.0;
                }
                one_hot_storage = oh;
                &one_hot_storage
            }
        };
        let decision = verify_one_token(&target_p, q, draft_token, &mut self.rng)?;
        self.completion_tokens.push(decision.token_id as usize);
        Ok(VerifyStepOutcome {
            accepted: decision.accepted,
            token: decision.token_id,
            accept_probability: decision.accept_probability,
        })
    }

    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32> {
        let token = if self.config.temperature <= 0.0 {
            self.greedy_target_token(target_logits, gpu_argmax)?
        } else {
            try_sample_with_history(
                target_logits,
                &self.config,
                &self.prompt_tokens,
                &self.completion_tokens,
                &mut self.rng,
            )? as u32
        };
        self.completion_tokens.push(token as usize);
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_policy_respects_penalties_per_position() {
        let config = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            presence_penalty: 2.0,
            seed: Some(42),
            ..SamplerConfig::default()
        };
        let mut policy = SamplerTokenPolicy::new(config, &[0], BTreeSet::new()).unwrap();
        assert!(!policy.can_use_raw_argmax());
        let first = policy.sample_initial(&[0.0, 1.5, 1.0]).unwrap();
        assert_eq!(first, 1);
        let mut logits = vec![0.0, 1.5, 1.0];
        let out = policy.verify_draft(&mut logits, Some(1), 1, None).unwrap();
        assert!(!out.accepted);
        assert_eq!(out.token, 2);
    }
}
