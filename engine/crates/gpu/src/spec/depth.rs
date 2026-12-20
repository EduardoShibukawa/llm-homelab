//! V15 spec — profundidade do draft MTP (fixa e adaptativa).
//!
//! - **Camada:** strategies (spec), CPU.
//! - **Responsabilidade:** `DEFAULT/MAX_MTP_DEPTH`, `parse_mtp_depth`,
//!   `mtp_depth_from_env`, chaves `LLMH_MTP_ADAPTIVE`/`LLMH_MTP_PROBE_OTHER`
//!   e [`DepthController`] (IDXj/IDXl).
//! - **Quem pode depender:** `spec::engine`, `spec::fast_mtp`, `server` e
//!   testes; reexportado por `crate::spec`.
//! - **Paridade:** testes unitários deste arquivo; `tests/idxp_draft_chain.rs`.

use anyhow::{Context as _, Result, bail};

/// Default speculative draft depth (`LLMH_MTP_DEPTH` unset/empty).
pub const DEFAULT_MTP_DEPTH: usize = 2;
/// Maximum speculative draft depth (`mtplx_runtime.json`: `mtp_depth_max = 3`).
pub const MAX_MTP_DEPTH: usize = 3;

/// Parse an explicit `LLMH_MTP_DEPTH` string.
///
/// Empty string returns [`DEFAULT_MTP_DEPTH`] (2). `0` disables speculation;
/// `1..=3` sets the speculative depth; anything else is rejected.
pub fn parse_mtp_depth(raw: &str) -> Result<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_MTP_DEPTH);
    }
    let parsed = trimmed.parse::<usize>().with_context(|| {
        format!(
            "unsupported LLMH_MTP_DEPTH={raw:?}; expected integer in 0..={MAX_MTP_DEPTH} (mtp_depth_max={MAX_MTP_DEPTH})"
        )
    })?;
    if parsed > MAX_MTP_DEPTH {
        bail!(
            "unsupported LLMH_MTP_DEPTH={parsed}; maximum supported depth is {MAX_MTP_DEPTH} (mtp_depth_max={MAX_MTP_DEPTH})"
        );
    }
    Ok(parsed)
}

/// Read `LLMH_MTP_DEPTH` from the environment (default 2, max 3).
pub fn mtp_depth_from_env() -> Result<usize> {
    match std::env::var("LLMH_MTP_DEPTH") {
        Ok(raw) => parse_mtp_depth(&raw),
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_MTP_DEPTH),
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("LLMH_MTP_DEPTH must be valid UTF-8 (integer in 0..={MAX_MTP_DEPTH})")
        }
    }
}

/// IDXj: adaptive draft depth (`LLMH_MTP_ADAPTIVE=0` disables; default on).
pub(super) fn adaptive_depth_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| crate::config::mtp_adaptive())
}

/// IDXl: the periodic probe refreshes the stalest non-chosen depth
/// (`LLMH_MTP_PROBE_OTHER=0` restores the IDXj probe of the maximum depth).
fn probe_other_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| crate::config::mtp_probe_other())
}

/// IDXj: picks the draft depth `k <= depth` that maximizes expected emitted
/// tokens per second of step time.
///
/// Each extra verify row costs ~2.6 ms of GPU at r = 3 (IDXj profile), so a
/// deeper draft only pays when its conditional acceptance is high. The
/// controller keeps an EMA of the acceptance at each draft depth (given the
/// previous drafts were accepted) and of the wall time of a step at each `k`,
/// and periodically re-probes the stalest non-chosen depth (IDXl; the IDXj
/// probe of the maximum depth with `LLMH_MTP_PROBE_OTHER=0`) so every
/// estimate stays fresh. Only the speed changes: greedy verification makes every emitted
/// token the target's argmax regardless of `k`.
#[derive(Debug, Clone)]
pub struct DepthController {
    /// EMA of P(draft i accepted | drafts < i accepted).
    accept: [f64; MAX_MTP_DEPTH],
    accept_obs: [usize; MAX_MTP_DEPTH],
    /// EMA of step wall seconds for `k = index` (index 0 unused).
    cost: [f64; MAX_MTP_DEPTH + 1],
    cost_obs: [usize; MAX_MTP_DEPTH + 1],
    steps_since_probe: usize,
    /// IDXl: step counter and the step at which each `k` was last run, so the
    /// periodic probe can refresh the stalest non-chosen depth.
    step: usize,
    last_run: [usize; MAX_MTP_DEPTH + 1],
}

impl Default for DepthController {
    fn default() -> Self {
        Self {
            accept: [0.6; MAX_MTP_DEPTH],
            accept_obs: [0; MAX_MTP_DEPTH],
            cost: [0.0; MAX_MTP_DEPTH + 1],
            cost_obs: [0; MAX_MTP_DEPTH + 1],
            steps_since_probe: 0,
            step: 0,
            last_run: [0; MAX_MTP_DEPTH + 1],
        }
    }
}

impl DepthController {
    const ACCEPT_ALPHA: f64 = 0.15;
    const COST_ALPHA: f64 = 0.2;
    /// Steps between forced probes of a non-chosen depth.
    const PROBE_EVERY: usize = 12;
    /// Observations of a depth before its estimate is trusted.
    const WARMUP: usize = 3;

    fn expected_tokens(&self, k: usize) -> f64 {
        let mut total = 1.0;
        let mut chain = 1.0;
        for i in 0..k {
            chain *= self.accept[i];
            total += chain;
        }
        total
    }

    /// Choose `k` in `1..=max_k`.
    pub fn choose(&mut self, max_k: usize) -> usize {
        if max_k <= 1 {
            return max_k;
        }
        // Warm-up: measure every depth's cost and acceptance first.
        for k in (1..=max_k).rev() {
            if self.cost_obs[k] < Self::WARMUP || self.accept_obs[k - 1] < Self::WARMUP {
                return k;
            }
        }
        let best = self.best(max_k);
        if self.steps_since_probe >= Self::PROBE_EVERY {
            self.steps_since_probe = 0;
            if !probe_other_enabled() {
                return max_k;
            }
            // IDXl: probe the depth that has not run for the longest time
            // (never the current choice). Probing only `max_k` left `cost[1]`
            // frozen once the controller settled on `max_k`, so one noisy cost
            // sample (GPU DVFS moves a step by 10–20 %) locked the choice for
            // the whole server process.
            return (1..=max_k)
                .filter(|&k| k != best)
                .min_by_key(|&k| self.last_run[k])
                .unwrap_or(max_k);
        }
        best
    }

    fn best(&self, max_k: usize) -> usize {
        let mut best = max_k;
        let mut best_rate = f64::MIN;
        for k in 1..=max_k {
            let rate = self.expected_tokens(k) / self.cost[k];
            if rate > best_rate {
                best_rate = rate;
                best = k;
            }
        }
        best
    }

    /// Snapshot for logs/tests (acceptance EMA per position, cost EMA per depth).
    pub fn debug_snapshot(&self) -> ([f64; MAX_MTP_DEPTH], [f64; MAX_MTP_DEPTH + 1]) {
        (self.accept, self.cost)
    }

    /// Record one speculative step with `k` drafts, `accepted` leading drafts
    /// accepted, and `elapsed_s` wall time.
    /// `judged` is how many drafts were compared against the target (a stop
    /// token or budget cut after an accepted draft leaves the rest unjudged).
    pub fn observe(&mut self, k: usize, accepted: usize, judged: usize, elapsed_s: f64) {
        if k == 0 || k > MAX_MTP_DEPTH {
            return;
        }
        for i in 0..k.min(judged) {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            self.accept[i] += Self::ACCEPT_ALPHA * (hit - self.accept[i]);
            self.accept_obs[i] += 1;
        }
        if self.cost_obs[k] == 0 {
            self.cost[k] = elapsed_s;
        } else {
            self.cost[k] += Self::COST_ALPHA * (elapsed_s - self.cost[k]);
        }
        self.cost_obs[k] += 1;
        self.steps_since_probe += 1;
        self.step += 1;
        self.last_run[k] = self.step;
    }
}

#[cfg(test)]
fn arq7_proptest_config() -> proptest::test_runner::Config {
    proptest::test_runner::contextualize_config(proptest::test_runner::Config {
        rng_algorithm: proptest::test_runner::RngAlgorithm::ChaCha,
        rng_seed: proptest::test_runner::RngSeed::Fixed(0x4152_5137_4445_5044),
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::SourceParallel("proptest-regressions"),
        )),
        ..proptest::test_runner::Config::default()
    })
}

#[cfg(test)]
mod arq7_controller;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_controller_prefers_shallow_when_deep_drafts_fail() {
        let mut ctl = DepthController::default();
        // Warm-up probes the maximum depth.
        assert_eq!(ctl.choose(2), 2);
        for _ in 0..40 {
            let k = ctl.choose(2);
            // Depth 1 accepted 70%, depth 2 (given 1) 30%; k=2 costs 22 ms, k=1 18 ms.
            match k {
                2 => ctl.observe(2, 1, 2, 0.022),
                _ => ctl.observe(1, 1, 1, 0.018),
            }
            ctl.accept = [0.7, 0.3, ctl.accept[2]];
        }
        // 1.7 / 18 > 1.91 / 22: depth 1 wins except on probes.
        let picks: Vec<usize> = (0..11).map(|_| ctl.choose(2)).collect();
        assert!(picks.iter().filter(|&&k| k == 1).count() >= 10, "{picks:?}");

        let mut ctl = DepthController::default();
        for _ in 0..40 {
            let k = ctl.choose(2);
            ctl.observe(k, k, k, if k == 2 { 0.022 } else { 0.018 });
        }
        // Everything accepted: 3 / 22 > 2 / 18.
        assert_eq!(ctl.choose(2), 2);
    }

    #[test]
    fn depth_controller_reprobes_shallow_depth_after_settling_deep() {
        // IDXl: one inflated k=1 cost sample must not lock k=2 forever.
        let mut ctl = DepthController::default();
        for _ in 0..12 {
            let k = ctl.choose(2);
            let cost = if k == 1 { 0.030 } else { 0.022 }; // noisy k=1 warm-up
            ctl.observe(k, k, k, cost);
        }
        let mut picked_one = 0;
        for _ in 0..200 {
            let k = ctl.choose(2);
            // Real costs: k=1 18 ms, k=2 23 ms; the first draft is accepted,
            // the second rejected.
            ctl.observe(k, 1, k, if k == 2 { 0.023 } else { 0.018 });
            if k == 1 {
                picked_one += 1;
            }
        }
        // Both depths emit 2 tokens/step, so k=1 (18 ms) must win once its
        // stale 30 ms warm-up cost is re-measured. The IDXj probe (always
        // `max_k`) never re-runs k=1 here and stays on k=2.
        assert!(picked_one > 150, "k=1 picked {picked_one}/200");
    }

    #[test]
    fn debug_snapshot_tracks_ema_updates() {
        let mut ctl = DepthController::default();
        let (acc0, cost0) = ctl.debug_snapshot();
        assert!(acc0.iter().all(|v| v.is_finite()));
        assert!(cost0.iter().all(|v| v.is_finite()));
        // observe a perfect depth-2 step: accepted both drafts.
        ctl.observe(2, 2, 2, 0.020);
        let (acc1, cost1) = ctl.debug_snapshot();
        assert!(acc1[0] > 0.0 && acc1[0] <= 1.0);
        assert!(acc1[1] > 0.0 && acc1[1] <= 1.0);
        assert!(cost1[2] > 0.0);
    }

    #[test]
    fn parse_mtp_depth_respects_default_and_max() {
        assert_eq!(parse_mtp_depth("").unwrap(), DEFAULT_MTP_DEPTH);
        assert_eq!(parse_mtp_depth("  ").unwrap(), DEFAULT_MTP_DEPTH);
        assert_eq!(parse_mtp_depth("0").unwrap(), 0);
        assert_eq!(parse_mtp_depth("1").unwrap(), 1);
        assert_eq!(parse_mtp_depth("2").unwrap(), 2);
        assert_eq!(parse_mtp_depth("3").unwrap(), 3);
        assert!(parse_mtp_depth("4").is_err());
        assert!(parse_mtp_depth("-1").is_err());
        assert!(parse_mtp_depth("abc").is_err());
    }
}
