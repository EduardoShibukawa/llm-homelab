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

use anyhow::{Context as _, Result, ensure};
use model::sampler::{
    Sampler, SamplerConfig, SplitMix64, argmax, shaped_distribution, try_sample_with_history,
};

use super::math::*;

// ---------------------------------------------------------------------------
// Logprob records (audit #4: minimal logprobs support, default off)
// ---------------------------------------------------------------------------

/// Per-token logprob record recorded by [`SamplerTokenPolicy`] when logprobs
/// are enabled. `top_logprobs` holds the top-k `(id, logprob)` pairs sorted
/// descending by logit (same softmax normalization as `logprob`).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobRecord {
    pub id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Log-softmax record for `token` under `logits`, computed with a numerically
/// stable log-sum-exp in `f64` (`max_l`, then `sum(exp(x - max_l))`,
/// `lse = max_l + sum.ln()`). Out-of-bounds token or empty logits yield
/// `f32::NEG_INFINITY`. When `top_k > 0`, the top `top_k.min(logits.len())`
/// `(id, logprob)` pairs are collected in O(V) via `select_nth_unstable_by`
/// plus a sort on the selected slice.
pub fn compute_logprob_record(logits: &[f32], token: u32, top_k: usize) -> TokenLogprobRecord {
    if logits.is_empty() {
        return TokenLogprobRecord {
            id: token,
            logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        };
    }
    let mut max_l = f64::NEG_INFINITY;
    for &x in logits {
        let x = x as f64;
        if x > max_l {
            max_l = x;
        }
    }
    let mut sum = 0.0f64;
    for &x in logits {
        sum += (x as f64 - max_l).exp();
    }
    let lse = max_l + sum.ln();
    let logprob = logits
        .get(token as usize)
        .map(|&x| (x as f64 - lse) as f32)
        .unwrap_or(f32::NEG_INFINITY);
    let mut top_logprobs = Vec::new();
    if top_k > 0 {
        let k = top_k.min(logits.len());
        let mut order: Vec<usize> = (0..logits.len()).collect();
        // O(V) partition to the top-k by logit (descending), then exact sort.
        order.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        let mut top = order[..k].to_vec();
        top.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        top_logprobs = top
            .into_iter()
            .map(|id| (id as u32, (logits[id] as f64 - lse) as f32))
            .collect();
    }
    TokenLogprobRecord {
        id: token,
        logprob,
        top_logprobs,
    }
}

/// Sample one vocab index from a sparse `(vocab_index, prob)` distribution
/// using [`SplitMix64`], with the same semantics as
/// `super::math::sample_from_distribution` (skip non-finite/non-positive mass,
/// fall back to the last non-zero entry).
///
/// The cumulative walk runs in **ascending token-id order**, exactly like the
/// dense `Vec<f64>` walk it replaces, so the same `SplitMix64` draw selects the
/// same token on both paths (S8e-1 parity).
fn sample_from_sparse(entries: &[(usize, f64)], rng: &mut SplitMix64) -> Result<usize> {
    let total: f64 = entries
        .iter()
        .filter(|&&(_, p)| p.is_finite() && p > 0.0)
        .map(|&(_, p)| p)
        .sum();
    ensure!(
        total.is_finite() && total > 0.0,
        "sampling distribution has no finite positive mass"
    );
    let draw = rng.next_f64() * total;
    let mut cumulative = 0.0;
    let mut last_nonzero = None;
    // Ascending id order; `shaped_distribution_from_topk` returns descending
    // probability, so sort a small (<= MAX_TOPK) copy instead of walking it.
    let mut by_id: Vec<(usize, f64)> = entries.to_vec();
    by_id.sort_unstable_by_key(|&(id, _)| id);
    for &(index, prob) in &by_id {
        if !prob.is_finite() || prob <= 0.0 {
            continue;
        }
        last_nonzero = Some(index);
        cumulative += prob;
        if draw < cumulative {
            return Ok(index);
        }
    }
    last_nonzero.context("sampling distribution has no non-zero probability")
}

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

    /// When `Some(k)`, speculative verification can run GPU top-`k` instead of
    /// copying `[r * vocab]` logits to the host (S8c).
    fn topk_verify_k(&self) -> Option<usize> {
        None
    }

    /// Verify `draft_token` against GPU top-`k` `(token_id, logit)` candidates.
    fn verify_draft_topk(
        &mut self,
        _topk: &[(u32, f32)],
        _draft_token: u32,
        _draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        anyhow::bail!("verify_draft_topk not supported by this TokenPolicy")
    }

    /// Sample the bonus token from GPU top-`k` `(token_id, logit)` candidates.
    fn sample_bonus_topk(&mut self, _topk: &[(u32, f32)]) -> Result<u32> {
        anyhow::bail!("sample_bonus_topk not supported by this TokenPolicy")
    }

    /// Sample one draft token directly from GPU top-`k` `(token_id, logit)`
    /// candidates (S8e-1), returning the token and the exact sparse draft
    /// distribution `q` as `(vocab_index, prob)` pairs. Avoids the `O(V log V)`
    /// dense `shaped_distribution` over the full vocabulary.
    fn sample_draft_topk(&mut self, _topk: &[(u32, f32)]) -> Result<(u32, Vec<(usize, f64)>)> {
        anyhow::bail!("sample_draft_topk not supported by this TokenPolicy")
    }

    /// Verify `draft_token` against GPU top-`k` `(token_id, logit)` candidates
    /// using the exact rejection-sampling math of
    /// [`TokenPolicy::verify_draft_topk`], but looking `q` up in the sparse
    /// `K`-entry draft distribution instead of a `[vocab]` dense `Vec<f64>`
    /// (S8e-1).
    fn verify_draft_topk_sparse(
        &mut self,
        _topk: &[(u32, f32)],
        _draft_token: u32,
        _draft_probs: &[(usize, f64)],
    ) -> Result<VerifyStepOutcome> {
        anyhow::bail!("verify_draft_topk_sparse not supported by this TokenPolicy")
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
    /// `Some` once [`SamplerTokenPolicy::enable_logprobs`] has been called;
    /// records one [`TokenLogprobRecord`] per emitted token while enabled.
    logprobs_out: Option<Vec<TokenLogprobRecord>>,
    /// Top-k width requested via [`SamplerTokenPolicy::enable_logprobs`].
    top_logprobs: usize,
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
            logprobs_out: None,
            top_logprobs: 0,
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

    /// Start recording per-token logprob records with the given top-k width.
    /// While enabled, [`TokenPolicy::can_use_raw_argmax`] is false and
    /// [`TokenPolicy::needs_target_logits`] is true so the engine feeds real
    /// target logits to the policy.
    pub fn enable_logprobs(&mut self, top_k: usize) {
        self.logprobs_out = Some(Vec::new());
        self.top_logprobs = top_k;
    }

    /// Drain the recorded logprob records while keeping logging enabled.
    pub fn take_logprobs(&mut self) -> Vec<TokenLogprobRecord> {
        match self.logprobs_out.take() {
            Some(records) => {
                self.logprobs_out = Some(Vec::new());
                records
            }
            None => Vec::new(),
        }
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
        if let Some(out) = self.logprobs_out.as_mut() {
            out.push(compute_logprob_record(logits, token, self.top_logprobs));
        }
        self.completion_tokens.push(token as usize);
        Ok(token)
    }

    /// Shared rejection-sampling core of [`Self::verify_draft_topk`] and
    /// [`Self::verify_draft_topk_sparse`]: identical math, only the `q_at`
    /// lookup differs (dense `[vocab]` slice vs. sparse `K`-entry slice).
    fn verify_topk_with_q(
        &mut self,
        p_entries: &[(usize, f64)],
        draft_token: u32,
        q_at: &dyn Fn(usize) -> f64,
    ) -> Result<VerifyStepOutcome> {
        let draft_id = draft_token as usize;
        let p_d = p_entries
            .iter()
            .find_map(|&(id, p)| (id == draft_id).then_some(p))
            .unwrap_or(0.0);
        let q_d = q_at(draft_id);
        let accept_prob = if q_d <= 0.0 {
            if p_d > 0.0 { 1.0 } else { 0.0 }
        } else {
            (p_d / q_d).clamp(0.0, 1.0)
        };
        let accepted = self.rng.next_f64() < accept_prob;
        let token = if accepted {
            draft_token
        } else {
            let residual: Vec<(usize, f64)> = p_entries
                .iter()
                .filter_map(|&(id, p)| {
                    let r = (p - q_at(id)).max(0.0);
                    (r > 0.0).then_some((id, r))
                })
                .collect();
            let sum: f64 = residual.iter().map(|&(_, r)| r).sum();
            let sampled = if sum > 0.0 && sum.is_finite() {
                let u = self.rng.next_f64() * sum;
                let mut acc = 0.0f64;
                let mut pick = residual[residual.len() - 1].0;
                for &(id, r) in &residual {
                    acc += r;
                    if u < acc {
                        pick = id;
                        break;
                    }
                }
                pick
            } else {
                // Fallback to sampling directly from p_entries.
                let u = self.rng.next_f64();
                let mut acc = 0.0f64;
                let mut pick = p_entries[p_entries.len() - 1].0;
                for &(id, p) in p_entries {
                    acc += p;
                    if u < acc {
                        pick = id;
                        break;
                    }
                }
                pick
            };
            sampled as u32
        };
        self.completion_tokens.push(token as usize);
        Ok(VerifyStepOutcome {
            accepted,
            token,
            accept_probability: accept_prob,
        })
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
        self.config.temperature <= 0.0 && !self.has_penalties() && self.logprobs_out.is_none()
    }

    fn needs_target_logits(&self, _positions: usize) -> bool {
        self.logprobs_out.is_some() || !self.can_use_raw_argmax()
    }

    fn topk_verify_k(&self) -> Option<usize> {
        let eligible = self.config.temperature > 0.0
            && (1..=crate::blk_top::MAX_TOPK).contains(&self.config.top_k)
            && !self.has_penalties()
            && self.logprobs_out.is_none();
        eligible.then_some(self.config.top_k)
    }

    fn verify_draft_topk(
        &mut self,
        topk: &[(u32, f32)],
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        let p_entries = model::sampler::shaped_distribution_from_topk(topk, &self.config)?;
        let q_at = |tok: usize| -> f64 {
            match draft_probs {
                Some(q) => q.get(tok).copied().unwrap_or(0.0),
                None => {
                    if tok == draft_token as usize {
                        1.0
                    } else {
                        0.0
                    }
                }
            }
        };
        self.verify_topk_with_q(&p_entries, draft_token, &q_at)
    }

    /// Sparse counterpart of [`Self::sample_draft`]: shapes the distribution
    /// over the `K` GPU candidates instead of the full vocabulary. Penalties are
    /// not applied here, which matches [`Self::topk_verify_k`] (it returns
    /// `Some(k)` only when no penalty is active), so the caller only reaches
    /// this path when the dense `shaped_distribution` would have been
    /// penalty-free too. Like `sample_draft`, the drafted token is **not**
    /// appended to the completion history (only verified/bonus tokens are).
    fn sample_draft_topk(&mut self, topk: &[(u32, f32)]) -> Result<(u32, Vec<(usize, f64)>)> {
        ensure!(!topk.is_empty(), "draft top-k candidates must not be empty");
        if self.config.temperature <= 0.0 {
            // Deterministic: the GPU orders candidates by descending logit.
            let token = topk[0].0;
            return Ok((token, vec![(token as usize, 1.0f64)]));
        }
        let q = model::sampler::shaped_distribution_from_topk(topk, &self.config)?;
        let token = sample_from_sparse(&q, &mut self.rng)? as u32;
        Ok((token, q))
    }

    fn verify_draft_topk_sparse(
        &mut self,
        topk: &[(u32, f32)],
        draft_token: u32,
        draft_probs: &[(usize, f64)],
    ) -> Result<VerifyStepOutcome> {
        let p_entries = model::sampler::shaped_distribution_from_topk(topk, &self.config)?;
        let q_at = |tok: usize| -> f64 {
            draft_probs
                .iter()
                .find_map(|&(id, p)| (id == tok).then_some(p))
                .unwrap_or(0.0)
        };
        self.verify_topk_with_q(&p_entries, draft_token, &q_at)
    }

    fn sample_bonus_topk(&mut self, topk: &[(u32, f32)]) -> Result<u32> {
        let p_entries = model::sampler::shaped_distribution_from_topk(topk, &self.config)?;
        let u = self.rng.next_f64();
        let mut acc = 0.0f64;
        let mut pick = p_entries[p_entries.len() - 1].0;
        for &(id, p) in &p_entries {
            acc += p;
            if u < acc {
                pick = id;
                break;
            }
        }
        let token = pick as u32;
        self.completion_tokens.push(token as usize);
        Ok(token)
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
            if let Some(out) = self.logprobs_out.as_mut() {
                out.push(compute_logprob_record(
                    target_logits,
                    token,
                    self.top_logprobs,
                ));
            }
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
        if let Some(out) = self.logprobs_out.as_mut() {
            out.push(compute_logprob_record(
                target_logits,
                decision.token_id,
                self.top_logprobs,
            ));
        }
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
        if let Some(out) = self.logprobs_out.as_mut() {
            out.push(compute_logprob_record(
                target_logits,
                token,
                self.top_logprobs,
            ));
        }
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

    #[test]
    fn compute_logprob_record_normalizes_and_orders_top_k() {
        let logits = [1.0f32, 3.0, 2.0];
        // lse = 3 + ln(e^(1-3) + e^(2-3) + e^0), computed in f64.
        let lse = 3.0f64 + ((1.0f64 - 3.0).exp() + (2.0f64 - 3.0).exp() + 1.0).ln();
        let lp0 = (1.0f64 - lse) as f32;
        let lp1 = (3.0f64 - lse) as f32;
        let lp2 = (2.0f64 - lse) as f32;

        let rec = compute_logprob_record(&logits, 1, 2);
        assert_eq!(rec.id, 1);
        assert!((rec.logprob - lp1).abs() < 1e-6, "{} != {lp1}", rec.logprob);
        // Descending by logit: ids 1 then 2, never 0.
        assert_eq!(rec.top_logprobs, vec![(1, lp1), (2, lp2)]);

        // top_k larger than the vocab clamps to logits.len().
        let rec_all = compute_logprob_record(&logits, 0, 10);
        assert_eq!(rec_all.top_logprobs.len(), 3);
        assert_eq!(rec_all.top_logprobs[0].0, 1);
        assert!((rec_all.top_logprobs[0].1 - lp1).abs() < 1e-6);
        assert!((rec_all.top_logprobs[2].1 - lp0).abs() < 1e-6);

        // top_k = 0 disables the top slice.
        let rec_off = compute_logprob_record(&logits, 0, 0);
        assert!(rec_off.top_logprobs.is_empty());
        assert!((rec_off.logprob - lp0).abs() < 1e-6);

        // Out-of-bounds token id and empty logits are -inf.
        let oob = compute_logprob_record(&logits, 7, 2);
        assert_eq!(oob.logprob, f32::NEG_INFINITY);
        assert_eq!(oob.top_logprobs.len(), 2);
        let empty = compute_logprob_record(&[], 0, 4);
        assert_eq!(empty.logprob, f32::NEG_INFINITY);
        assert!(empty.top_logprobs.is_empty());
    }

    /// S8e-1: with `top_p == 1.0` the sparse draft/verify path must draw the
    /// exact same tokens as the dense one for the same seed — `q` is bit
    /// identical and `verify_topk_with_q` only changes *where* `q` is looked up.
    #[test]
    fn sparse_draft_and_verify_match_the_dense_path() {
        for (label, vocab, top_k) in [("small", 8usize, 4usize), ("wide", 512, 20)] {
            let mut state = 0x5eed_u64;
            let mut logits: Vec<f32> = Vec::with_capacity(vocab);
            for i in 0..vocab {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / 2147483648.0 - 1.0;
                logits.push(u * 4.0 + (i as f32) * 0.1);
            }
            let config = SamplerConfig {
                temperature: 0.8,
                top_k,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: Some(1234),
            };
            // Top-k candidates in GPU order (descending logit, ties by lower id).
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            let topk: Vec<(u32, f32)> = order[..top_k]
                .iter()
                .map(|&i| (i as u32, logits[i]))
                .collect();

            let mut dense = SamplerTokenPolicy::new(config.clone(), &[0], BTreeSet::new()).unwrap();
            let mut sparse = SamplerTokenPolicy::new(config, &[0], BTreeSet::new()).unwrap();

            // Draft: same token and bit-identical distribution on both sides.
            let (d_tok, d_q) = dense.sample_draft(&logits).unwrap();
            let (s_tok, s_q) = sparse.sample_draft_topk(&topk).unwrap();
            assert_eq!(d_tok, s_tok, "[{label}] draft token diverges");
            let d_q = d_q.expect("stochastic draft must return q");
            assert_eq!(d_q.len(), vocab);
            for &(id, p) in &s_q {
                assert_eq!(
                    p.to_bits(),
                    d_q[id].to_bits(),
                    "[{label}] q[{id}] is not bit-identical"
                );
            }

            // Verify: identical acceptance decision, token and probability.
            let dense_out = dense.verify_draft_topk(&topk, d_tok, Some(&d_q)).unwrap();
            let sparse_out = sparse.verify_draft_topk_sparse(&topk, d_tok, &s_q).unwrap();
            assert_eq!(dense_out, sparse_out, "[{label}] verify outcome diverges");
        }
    }

    /// S8e-1 known limitation, measured: `shaped_distribution_from_topk`
    /// normalises the nucleus over the `K` candidates only, while the dense
    /// `shaped_distribution` uses the exact global softmax denominator. With
    /// `top_p == 1.0` the two agree bit for bit; with `top_p < 1.0` they agree
    /// to `1.1e-16` on a peaked row but diverge by up to `~5.6e-3` on a flat
    /// one. The same approximation already backs `verify_draft_topk` and
    /// `sample_bonus_topk` (S8c), so the draft side now matches the verify
    /// side rather than introducing a new kind of error.
    #[test]
    fn sparse_topk_nucleus_divergence_is_bounded() {
        let vocab = 4096usize;
        let mut state = 0x5eed_u64;
        let mut logits: Vec<f32> = Vec::with_capacity(vocab);
        for _ in 0..vocab {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / 2147483648.0 - 1.0;
            logits.push(u * 4.0);
        }
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let topk: Vec<(u32, f32)> = order[..20].iter().map(|&i| (i as u32, logits[i])).collect();

        for (top_p, bound) in [(1.0f32, 0.0f64), (0.95, 1.0e-2), (0.9, 1.0e-2)] {
            let config = SamplerConfig {
                temperature: 0.6,
                top_k: 20,
                top_p,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: Some(1),
            };
            let sparse = model::sampler::shaped_distribution_from_topk(&topk, &config).unwrap();
            let dense = model::sampler::shaped_distribution(&logits, &config, &[], &[]).unwrap();
            let mut max_diff = 0.0f64;
            for &(id, p) in &sparse {
                max_diff = max_diff.max((p - dense[id]).abs());
            }
            assert!(
                max_diff <= bound,
                "top_p={top_p}: max|dp|={max_diff} exceeds {bound}"
            );
        }
    }

    /// S8e-1: a draft token outside the top-k support still verifies
    /// (p = 0, q = 0 -> accept probability 0; q = 0 with p > 0 -> 1).
    #[test]
    fn sparse_verify_handles_draft_token_outside_topk() {
        let config = SamplerConfig {
            temperature: 0.8,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: Some(7),
        };
        let mut policy = SamplerTokenPolicy::new(config, &[0], BTreeSet::new()).unwrap();
        let topk = vec![(5u32, 3.0f32), (2, 1.0)];
        let q = vec![(5usize, 0.75f64), (2, 0.25)];
        // Token 9 has p = 0 and q = 0 -> accept probability 0, never accepted.
        let out = policy.verify_draft_topk_sparse(&topk, 9, &q).unwrap();
        assert!(!out.accepted);
        assert_eq!(out.accept_probability, 0.0);
        // Token 5 has q = 0.75 and p > 0 -> accept probability clamped to 1.
        let out = policy.verify_draft_topk_sparse(&topk, 5, &q).unwrap();
        assert!(out.accepted);
        assert_eq!(out.token, 5);
        assert_eq!(out.accept_probability, 1.0);
    }

    #[test]
    fn logprobs_toggle_disables_raw_argmax_and_records_per_token() {
        let mut policy = SamplerTokenPolicy::greedy(&[0], BTreeSet::new()).unwrap();
        assert!(policy.can_use_raw_argmax());
        policy.enable_logprobs(2);
        assert!(!policy.can_use_raw_argmax());
        assert!(policy.needs_target_logits(1));
        let first = policy.sample_initial(&[0.0, 1.5, 1.0]).unwrap();
        assert_eq!(first, 1);
        let recs = policy.take_logprobs();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].id, 1);
        assert_eq!(recs[0].top_logprobs.len(), 2);
        // Draining keeps logging enabled for subsequent tokens.
        let mut logits = vec![0.0f32, 1.5, 1.0];
        let out = policy.verify_draft(&mut logits, None, 1, None).unwrap();
        assert_eq!(out.token, 1);
        let recs = policy.take_logprobs();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].id, 1);
    }
}
