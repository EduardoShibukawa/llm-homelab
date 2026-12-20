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

/// Audit #4.5 (A/B): `LLMH_LOOKUP_POLICY=0` isolates the [`LookupPolicy`]
/// EMA gating from always-on `LLMH_LOOKUP_DRAFT=1` for clean comparisons.
/// Default on; `0` / `false` / `off` (trimmed, case-insensitive) disable.
pub fn parse_lookup_policy(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("false") | Some("off") => false,
        _ => true,
    }
}

pub(super) fn lookup_policy_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| parse_lookup_policy(std::env::var("LLMH_LOOKUP_POLICY").ok().as_deref()))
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

    /// Maximum measured `expected_tokens(k) / cost[k]` over `k in 1..=max_k`
    /// where the depth has warmed up (`cost_obs >= WARMUP`) and the cost is
    /// positive; `None` while no depth has warmed up yet. Used to gate
    /// lookup drafts against the MTP path (see [`LookupPolicy`]).
    pub fn best_rate(&self, max_k: usize) -> Option<f64> {
        let mut best: Option<f64> = None;
        for k in 1..=max_k {
            if self.cost_obs[k] >= Self::WARMUP && self.cost[k] > 0.0 {
                let rate = self.expected_tokens(k) / self.cost[k];
                best = Some(best.map_or(rate, |b| b.max(rate)));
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

/// Audit #4.5: gates CPU suffix-automaton lookup drafts
/// (`LLMH_LOOKUP_DRAFT=1`) against the measured MTP `tok/s` rate.
///
/// The policy keeps an EMA of the lookup draft acceptance and of the step
/// wall time. Once warmed up, a `lookup_k`-token lookup draft is suppressed
/// when its geometric expected tokens per second fall below the best
/// warmed-up MTP depth's rate ([`DepthController::best_rate`]); every
/// [`Self::PROBE_EVERY`] suppressed steps it re-probes the lookup draft so a
/// context that becomes repetitive again is picked up without waiting for the
/// EMA to recover.
#[derive(Debug, Clone)]
pub struct LookupPolicy {
    /// EMA of the lookup draft acceptance rate (accepted / judged).
    accept_ema: f64,
    /// EMA of the lookup step wall seconds.
    cost_ema_s: f64,
    /// Observations recorded so far.
    obs: usize,
    /// Consecutive steps the policy has suppressed the lookup draft.
    steps_since_probe: usize,
}

impl Default for LookupPolicy {
    fn default() -> Self {
        Self {
            accept_ema: 0.7,
            cost_ema_s: 0.0,
            obs: 0,
            steps_since_probe: 0,
        }
    }
}

impl LookupPolicy {
    const ACCEPT_ALPHA: f64 = 0.2;
    const COST_ALPHA: f64 = 0.2;
    /// Lookup observations before the policy's estimates are trusted.
    const WARMUP: usize = 3;
    /// Steps between forced lookup probes while the draft is suppressed.
    const PROBE_EVERY: usize = 16;

    /// Whether a lookup draft of `lookup_k` tokens may run this step.
    ///
    /// `mtp_rate` is the best warmed-up MTP rate in tokens/second
    /// ([`DepthController::best_rate`]). While the policy is warming up, the
    /// MTP rate is unknown or the lookup cost is unmeasured, every lookup
    /// draft is allowed; a suppressed draft is re-probed every
    /// [`Self::PROBE_EVERY`] steps.
    pub fn allow_lookup(&mut self, lookup_k: usize, mtp_rate: Option<f64>) -> bool {
        if lookup_k == 0 {
            return false;
        }
        if self.obs < Self::WARMUP || mtp_rate.is_none() || self.cost_ema_s <= 0.0 {
            return true;
        }
        if self.steps_since_probe >= Self::PROBE_EVERY {
            self.steps_since_probe = 0;
            return true;
        }
        // Geometric expected tokens for `lookup_k` drafts at the EMA acceptance.
        let mut total = 1.0;
        let mut chain = 1.0;
        for _ in 0..lookup_k {
            chain *= self.accept_ema;
            total += chain;
        }
        let rate = total / self.cost_ema_s;
        if rate >= mtp_rate.unwrap() {
            true
        } else {
            self.steps_since_probe += 1;
            false
        }
    }

    /// Record one step that ran the lookup draft: `accepted` of `judged`
    /// drafts accepted, `elapsed_s` step wall time.
    pub fn observe(&mut self, accepted: usize, judged: usize, elapsed_s: f64) {
        if judged > 0 {
            let sample = (accepted as f64 / judged as f64).clamp(0.0, 1.0);
            self.accept_ema += Self::ACCEPT_ALPHA * (sample - self.accept_ema);
        }
        if elapsed_s > 0.0 {
            if self.obs == 0 || self.cost_ema_s <= 0.0 {
                self.cost_ema_s = elapsed_s;
            } else {
                self.cost_ema_s += Self::COST_ALPHA * (elapsed_s - self.cost_ema_s);
            }
        }
        self.obs += 1;
        self.steps_since_probe = 0;
    }

    /// Snapshot for logs/tests `(accept_ema, cost_ema_s, obs)`.
    pub fn debug_snapshot(&self) -> (f64, f64, usize) {
        (self.accept_ema, self.cost_ema_s, self.obs)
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
    fn lookup_policy_warms_up_then_suppresses_low_rate() {
        let mut lp = LookupPolicy::default();
        // Zero acceptance while warming up: every lookup draft is allowed.
        for _ in 0..LookupPolicy::WARMUP {
            assert!(lp.allow_lookup(1, Some(10.0)));
            lp.observe(0, 1, 0.02);
        }
        // (1 + 0.3584) tokens / 20 ms ≈ 68 tok/s < 100 tok/s: suppressed.
        assert!(!lp.allow_lookup(1, Some(100.0)));
        // A fresh policy never suppresses (obs < WARMUP); a zero-length
        // lookup never runs.
        let mut fresh = LookupPolicy::default();
        assert!(fresh.allow_lookup(1, Some(1e9)));
        assert!(!fresh.allow_lookup(0, None));
    }

    #[test]
    fn lookup_policy_reprobes_after_interval() {
        let mut lp = LookupPolicy::default();
        for _ in 0..LookupPolicy::WARMUP {
            lp.observe(0, 1, 0.02);
        }
        // Rate stays below the MTP rate: suppressed every step...
        assert!(!lp.allow_lookup(1, Some(100.0)));
        for _ in 1..LookupPolicy::PROBE_EVERY {
            assert!(!lp.allow_lookup(1, Some(100.0)));
        }
        // ...until PROBE_EVERY suppressed steps force a probe.
        assert!(lp.allow_lookup(1, Some(100.0)));
        // Suppression resumes right after the probe.
        assert!(!lp.allow_lookup(1, Some(100.0)));
    }

    #[test]
    fn lookup_policy_allows_when_rate_beats_mtp() {
        let mut lp = LookupPolicy::default();
        // Perfect acceptance keeps the rate far above any realistic MTP rate.
        for _ in 0..LookupPolicy::WARMUP {
            lp.observe(2, 2, 0.005);
        }
        assert!(lp.allow_lookup(2, Some(100.0)));
        // An unmeasured MTP rate (None) never suppresses the lookup draft.
        assert!(lp.allow_lookup(2, None));
        let (accept_ema, cost_ema_s, obs) = lp.debug_snapshot();
        assert!(accept_ema > 0.8 && accept_ema <= 1.0);
        assert!((cost_ema_s - 0.005).abs() < 1e-12);
        assert_eq!(obs, LookupPolicy::WARMUP);
    }

    #[test]
    fn depth_controller_best_rate_none_before_warmup() {
        let mut ctl = DepthController::default();
        // Nothing has warmed up yet.
        assert_eq!(ctl.best_rate(MAX_MTP_DEPTH), None);
        ctl.observe(1, 1, 1, 0.02);
        assert_eq!(ctl.best_rate(MAX_MTP_DEPTH), None);
        for _ in 0..DepthController::WARMUP - 1 {
            ctl.observe(1, 1, 1, 0.02);
        }
        // Only depth 1 has warmed up: its rate is the only candidate.
        let rate = ctl.best_rate(MAX_MTP_DEPTH).expect("depth 1 warmed up");
        assert!(rate > 1.0 && rate < 200.0, "rate = {rate}");
        // max_k = 0 has no candidates.
        assert_eq!(ctl.best_rate(0), None);
    }

    #[test]
    fn parse_lookup_policy_toggle() {
        // Default on: unset, empty, or any value that is not a disable token.
        assert!(parse_lookup_policy(None));
        assert!(parse_lookup_policy(Some("")));
        assert!(parse_lookup_policy(Some("1")));
        assert!(parse_lookup_policy(Some("true")));
        // Disable: 0 / false / off, trimmed and case-insensitive.
        assert!(!parse_lookup_policy(Some("0")));
        assert!(!parse_lookup_policy(Some("false")));
        assert!(!parse_lookup_policy(Some("off")));
        assert!(!parse_lookup_policy(Some(" OFF ")));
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
