//! V15 spec — aceitação especulativa exata e distribuição residual.
//!
//! - **Camada:** strategies (spec), matemática pura em CPU (`f64`), sem GPU.
//! - **Responsabilidade:** `acceptance_probability`, `residual_distribution`,
//!   `sample_from_distribution`, `verify_one_token`,
//!   `speculative_output_marginal` (MTPLX `sampling.py:384-480`).
//! - **Quem pode depender:** `spec::policy` e testes; reexportado por
//!   `crate::spec`.
//! - **Paridade:** testes unitários deste arquivo; `tests/v15_spec.rs`.

use anyhow::{Context as _, Result, ensure};
use model::sampler::SplitMix64;

// ---------------------------------------------------------------------------
// Exact speculative acceptance & residual distribution (MTPLX sampling.py)
// ---------------------------------------------------------------------------

/// Decision of one speculative verification position (`sampling.py:440-458`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeDecision {
    pub accepted: bool,
    pub token_id: u32,
    pub accept_probability: f64,
}

/// Exact acceptance probability `min(1, p(x) / q(x))` (`sampling.py:384-389`).
pub fn acceptance_probability(target_p: &[f64], draft_q: &[f64], token_id: usize) -> f64 {
    let p = target_p.get(token_id).copied().unwrap_or(0.0);
    let q = draft_q.get(token_id).copied().unwrap_or(0.0);
    if q <= 0.0 {
        if p > 0.0 { 1.0 } else { 0.0 }
    } else {
        (p / q).min(1.0)
    }
}

/// Exact normalized residual distribution `norm(max(target_p - draft_q, 0))`
/// (`sampling.py:392-428`).
pub fn residual_distribution(target_p: &[f64], draft_q: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        target_p.len() == draft_q.len() && !target_p.is_empty(),
        "residual_distribution requires non-empty equal-length distributions ({} vs {})",
        target_p.len(),
        draft_q.len()
    );
    let mut residual = Vec::with_capacity(target_p.len());
    let mut total = 0.0f64;
    for (&p, &q) in target_p.iter().zip(draft_q.iter()) {
        let diff = p - q;
        let v = if diff.is_finite() && diff > 0.0 {
            diff
        } else {
            0.0
        };
        residual.push(v);
        total += v;
    }
    if !total.is_finite() || total <= 0.0 {
        total = 0.0;
        for (dst, &p) in residual.iter_mut().zip(target_p.iter()) {
            let v = if p.is_finite() && p > 0.0 { p } else { 0.0 };
            *dst = v;
            total += v;
        }
    }
    ensure!(
        total.is_finite() && total > 0.0,
        "cannot build residual distribution from empty target"
    );
    for v in &mut residual {
        *v /= total;
    }
    Ok(residual)
}

/// Sample one index from a normalized probability slice using [`SplitMix64`].
pub fn sample_from_distribution(probs: &[f64], rng: &mut SplitMix64) -> Result<usize> {
    let total: f64 = probs
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    ensure!(
        total.is_finite() && total > 0.0,
        "sampling distribution has no finite positive mass"
    );
    let draw = rng.next_f64() * total;
    let mut cumulative = 0.0;
    let mut last_nonzero = None;
    for (index, &prob) in probs.iter().enumerate() {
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

/// Verify one drafted token against target/draft distributions (`sampling.py:447-458`).
pub fn verify_one_token(
    target_p: &[f64],
    draft_q: &[f64],
    draft_token: u32,
    rng: &mut SplitMix64,
) -> Result<SpeculativeDecision> {
    let accept_p = acceptance_probability(target_p, draft_q, draft_token as usize);
    if rng.next_f64() <= accept_p {
        return Ok(SpeculativeDecision {
            accepted: true,
            token_id: draft_token,
            accept_probability: accept_p,
        });
    }
    let residual = residual_distribution(target_p, draft_q)?;
    let corrected = sample_from_distribution(&residual, rng)? as u32;
    Ok(SpeculativeDecision {
        accepted: false,
        token_id: corrected,
        accept_probability: accept_p,
    })
}

/// Exact analytical marginal induced by one-token speculative sampling
/// (`sampling.py:461-480`).
pub fn speculative_output_marginal(target_p: &[f64], draft_q: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        target_p.len() == draft_q.len() && !target_p.is_empty(),
        "speculative_output_marginal requires non-empty equal-length distributions"
    );
    let p_sum: f64 = target_p.iter().sum();
    let q_sum: f64 = draft_q.iter().sum();
    ensure!(
        p_sum.is_finite() && p_sum > 0.0 && q_sum.is_finite() && q_sum > 0.0,
        "distributions must have positive finite sum"
    );
    let p: Vec<f64> = target_p.iter().map(|&v| v / p_sum).collect();
    let q: Vec<f64> = draft_q.iter().map(|&v| v / q_sum).collect();
    let residual = residual_distribution(&p, &q)?;
    let mut out = vec![0.0f64; p.len()];
    for (token_id, &q_val) in q.iter().enumerate() {
        let accept_p = acceptance_probability(&p, &q, token_id);
        out[token_id] += q_val * accept_p;
        if accept_p < 1.0 {
            let reject_mass = q_val * (1.0 - accept_p);
            for (dst, &r_val) in out.iter_mut().zip(residual.iter()) {
                *dst += reject_mass * r_val;
            }
        }
    }
    let out_sum: f64 = out.iter().sum();
    ensure!(
        out_sum.is_finite() && out_sum > 0.0,
        "empty output marginal"
    );
    for v in &mut out {
        *v /= out_sum;
    }
    Ok(out)
}

#[cfg(test)]
fn arq7_proptest_config() -> proptest::test_runner::Config {
    proptest::test_runner::contextualize_config(proptest::test_runner::Config {
        rng_algorithm: proptest::test_runner::RngAlgorithm::ChaCha,
        rng_seed: proptest::test_runner::RngSeed::Fixed(0x4152_5137_5350_4543),
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::SourceParallel("proptest-regressions"),
        )),
        ..proptest::test_runner::Config::default()
    })
}

#[cfg(test)]
mod arq7_acceptance;
#[cfg(test)]
mod arq7_marginal;
#[cfg(test)]
mod arq7_residual;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_marginal_recovers_target_exactly() {
        let p = [0.05, 0.40, 0.25, 0.15, 0.10, 0.05];
        let q = [0.20, 0.15, 0.30, 0.10, 0.20, 0.05];
        let marginal = speculative_output_marginal(&p, &q).unwrap();
        for (pi, mi) in p.iter().zip(marginal.iter()) {
            assert!((pi - mi).abs() < 1e-12, "marginal {mi} != target {pi}");
        }
    }

    #[test]
    fn acceptance_probability_edge_cases() {
        let p = [0.3, 0.7, 0.0];
        let q = [0.0, 0.5, 0.0];
        assert_eq!(acceptance_probability(&p, &q, 0), 1.0);
        assert_eq!(acceptance_probability(&p, &q, 1), 1.0);
        assert_eq!(acceptance_probability(&p, &q, 2), 0.0);
    }
}
