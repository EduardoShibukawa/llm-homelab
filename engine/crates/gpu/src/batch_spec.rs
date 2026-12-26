//! Minimal batched speculative decode foundation (audit #2, CPU-only slice).
//!
//! Establishes the multi-slot speculative contract over [`crate::batch_engine`]
//! slots without any GPU kernel churn:
//!
//! - per-slot draft proposal via the CPU suffix-automaton drafter
//!   ([`crate::spec::lookup::SuffixAutomaton`]),
//! - exact greedy verification of drafts against the target's argmax row
//!   ([`verify_greedy_slot`] / [`verify_greedy_batch`]),
//! - acceptance/rollback accounting ([`BatchSpecOutcome`], [`BatchSpecStats`]),
//! - and per-slot state commit with rollback-aware automaton sync
//!   ([`BatchSpecState`]).
//!
//! Cross-slot isolation is structural: every lookup, history and stat entry is
//! indexed by slot, so no token can bleed between slots.

use crate::spec::lookup::SuffixAutomaton;

/// Minimum suffix match length required before a slot drafts at all.
pub const BATCH_SPEC_MIN_MATCH: usize = 4;

/// Smoothing factor for the per-slot acceptance EMA. `alpha = 0.5` weights the
/// most recent verify step equally with all prior history; higher reacts
/// faster, lower is smoother. `0.5` keeps the tracker responsive to a slot's
/// current draft quality without chasing single-step noise.
pub const BATCH_SPEC_ACCEPT_EMA_ALPHA: f64 = 0.5;

/// Number of drafted tokens a slot must have accumulated before its acceptance
/// EMA is trusted ("warmed up"). Below this, [`BatchSpecState::accept_scores`]
/// reports `f64::INFINITY` so the slot is never parked and trimmed last.
pub const BATCH_SPEC_ACCEPT_EMA_WARMUP: usize = 8;

/// Acceptance EMA below which a *warmed-up* slot is parked (`draft.clear()`)
/// before row-budget trimming. Parked slots stop proposing drafts for the
/// wave, freeing verify rows for slots that actually accept their drafts.
/// `0.25` means a slot whose recent drafts are accepted less than a quarter
/// of the time is considered not worth the verify rows it consumes.
pub const BATCH_SPEC_ACCEPT_PARK_THRESHOLD: f64 = 0.25;

/// Parse the `LLMH_BATCH_SPEC` toggle: only `1`, `true`, `on` (case-
/// insensitive, whitespace-trimmed) enable the batched speculative path.
pub fn parse_batch_spec(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Whether `LLMH_BATCH_SPEC` enables the batched speculative verify path
/// ([`crate::batch_engine::BatchEngine::step_spec_verify`]). Default off.
pub fn batch_spec_enabled() -> bool {
    parse_batch_spec(std::env::var("LLMH_BATCH_SPEC").ok().as_deref())
}

/// Parse the `LLMH_BATCH_SPEC_PACKED` toggle: same accepted values as
/// [`parse_batch_spec`] (`1`, `true`, `on`, case-insensitive, trimmed). When
/// enabled, `BatchEngine::step_spec_verify` may verify a whole wave in ONE
/// `step_packed_argmax` forward pass instead of `1 + max_draft` serial passes.
pub fn parse_batch_spec_packed(raw: Option<&str>) -> bool {
    parse_batch_spec(raw)
}

/// Whether `LLMH_BATCH_SPEC_PACKED` enables the single-pass packed
/// speculative verify path in
/// [`crate::batch_engine::BatchEngine::step_spec_verify`]. Default off.
pub fn batch_spec_packed_enabled() -> bool {
    parse_batch_spec(std::env::var("LLMH_BATCH_SPEC_PACKED").ok().as_deref())
}

/// Parse the `LLMH_BATCH_MTP` toggle (default ON after Exp 6A/6B: `326.69 s`,
/// `-121.4 s` vs `mtplx 3.1.0`, `accept_rate=0.846-0.902`, `5/5` quality).
/// Disable explicitly with `0`, `false`, or `off`.
pub fn parse_batch_mtp(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Whether `LLMH_BATCH_MTP` enables batched neural MTP drafting. Default on.
pub fn batch_mtp_enabled() -> bool {
    parse_batch_mtp(std::env::var("LLMH_BATCH_MTP").ok().as_deref())
}

/// Parse `LLMH_BATCH_MTP_MAX_ROWS`: maximum total packed rows per batch MTP
/// wave. Default `8` hits the AMX `k_verify_qmv_q8_sgm_m8` sweet spot and
/// avoids splitting `dispatch_qmv_wide` (`rows > 8` reads weights twice).
pub fn parse_batch_mtp_max_rows(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse::<usize>().map(|n| n.clamp(4, 16)).unwrap_or(8),
        _ => 8,
    }
}

pub fn batch_mtp_max_rows() -> usize {
    parse_batch_mtp_max_rows(std::env::var("LLMH_BATCH_MTP_MAX_ROWS").ok().as_deref())
}

/// Distribute `max_rows - num_slots` draft rows round-robin across ready slots
/// up to `max_depth` each so `sum(1 + ks[i]) <= max_rows`.
pub fn allocate_mtp_draft_depths(
    num_slots: usize,
    has_hidden: &[bool],
    max_depth: usize,
    max_rows: usize,
) -> Vec<usize> {
    let mut ks = vec![0usize; num_slots];
    if num_slots >= max_rows || max_depth == 0 {
        return ks;
    }
    let mut rem = max_rows - num_slots;
    for _ in 0..max_depth {
        for i in 0..num_slots {
            if rem == 0 {
                return ks;
            }
            if has_hidden.get(i).copied().unwrap_or(false) && ks[i] < max_depth {
                ks[i] += 1;
                rem -= 1;
            }
        }
    }
    ks
}

/// Aggregate counters for the batched speculative loop.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchSpecStats {
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub emitted: usize,
    pub rollbacks: usize,
}

impl BatchSpecStats {
    /// Fraction of drafted tokens that were accepted; `0.0` when nothing was
    /// ever drafted.
    pub fn accept_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Exact verification result for one slot: emitted tokens (accepted drafts +
/// the bonus/correction token), acceptance, and rollback accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchSpecOutcome {
    pub slot: u32,
    pub emitted: Vec<u32>,
    pub accepted: usize,
    pub drafted: usize,
    pub rollback: usize,
}

/// Verify one slot's draft against the target's exact greedy argmax row.
///
/// Checks at most `k = draft.len().min(target_argmax.len().saturating_sub(1))`
/// leading drafts; `emitted` is every accepted draft plus the bonus/correction
/// token (`target_argmax[accepted]`), and `rollback` counts the checked drafts
/// rejected by the target.
pub fn verify_greedy_slot(slot: u32, draft: &[u32], target_argmax: &[u32]) -> BatchSpecOutcome {
    assert!(
        !target_argmax.is_empty(),
        "verify_greedy_slot: target_argmax must not be empty"
    );
    let k = draft.len().min(target_argmax.len().saturating_sub(1));
    let mut accepted = 0usize;
    while accepted < k && draft[accepted] == target_argmax[accepted] {
        accepted += 1;
    }
    let emitted = target_argmax[..=accepted].to_vec();
    let rollback = k - accepted;
    BatchSpecOutcome {
        slot,
        emitted,
        accepted,
        drafted: k,
        rollback,
    }
}

/// Verify a whole batch slot-by-slot; the returned outcomes follow the order
/// of `slot_ids` (zipped with `drafts` and `target_argmax_rows`).
pub fn verify_greedy_batch(
    slot_ids: &[u32],
    drafts: &[Vec<u32>],
    target_argmax_rows: &[Vec<u32>],
) -> Vec<BatchSpecOutcome> {
    slot_ids
        .iter()
        .zip(drafts.iter())
        .zip(target_argmax_rows.iter())
        .map(|((slot, draft), row)| verify_greedy_slot(*slot, draft, row))
        .collect()
}

/// Park low-acceptance slots and trim drafts until the wave fits in
/// `max_total_rows` packed-decode rows (`sum(1 + draft.len()) <= max_total_rows`).
///
/// This is the deterministic admission gate for the single-pass packed verify
/// path: it keeps a wave on that fast path instead of falling back to the
/// `1 + max_draft` serial loop whenever too many draft rows are proposed.
///
/// * `drafts` — per-slot drafts, mutated in place.
/// * `accept_scores` — per-slot acceptance scores, aligned with `drafts`; a
///   slot whose score is finite and below
///   [`BATCH_SPEC_ACCEPT_PARK_THRESHOLD`] is parked (`draft.clear()`). A
///   non-finite score (typically `f64::INFINITY`, the sentinel
///   [`BatchSpecState::accept_scores`] uses for not-yet-warmed-up slots) is
///   never parked and is trimmed last.
/// * `max_total_rows` — the packed row budget (e.g.
///   `crate::batch_engine::MAX_BATCH_DECODE_ROWS`).
///
/// Trimming removes one token at a time from the slot with the lowest
/// acceptance score (tie-broken by the longest remaining draft, then by slot
/// index) until the budget holds, so the highest-acceptance slots keep the
/// longest drafts. When `drafts.len() <= max_total_rows` this always terminates
/// within budget (emptying every draft yields `sum(1 + 0) == drafts.len()`).
pub fn trim_drafts_to_row_budget(
    drafts: &mut [Vec<u32>],
    accept_scores: &[f64],
    max_total_rows: usize,
) {
    assert_eq!(
        drafts.len(),
        accept_scores.len(),
        "trim_drafts_to_row_budget: drafts {} vs accept_scores {} must match",
        drafts.len(),
        accept_scores.len()
    );

    // When the whole wave already fits in `max_total_rows`, keep every slot's
    // draft alive so a temporary dip in acceptance EMA cannot permanently
    // starve (park) a slot that has no way to update its EMA while silent.
    if drafts.iter().map(|d| 1 + d.len()).sum::<usize>() <= max_total_rows {
        return;
    }

    // Under budget contention, park any warmed-up slot whose acceptance EMA
    // has fallen below the threshold so higher-acceptance peers keep verify rows.
    for (draft, &score) in drafts.iter_mut().zip(accept_scores) {
        if score.is_finite() && score < BATCH_SPEC_ACCEPT_PARK_THRESHOLD {
            draft.clear();
        }
    }

    // Greedily trim the lowest-acceptance slot first (longest draft, then
    // lowest slot index, as deterministic tie-breaks) until within budget.
    while drafts.iter().map(|d| 1 + d.len()).sum::<usize>() > max_total_rows {
        let mut best: Option<(f64, usize, usize)> = None; // (score, -len, index)
        for (i, draft) in drafts.iter().enumerate() {
            if draft.is_empty() {
                continue;
            }
            let score = accept_scores[i];
            let score = if score.is_finite() {
                score
            } else {
                f64::INFINITY
            };
            let key = (score, draft.len(), i);
            match best {
                None => best = Some(key),
                Some(cur) => {
                    // Lower score wins; on equal score, longer draft wins; on
                    // equal length, lower slot index wins.
                    let (cs, cl, ci) = cur;
                    let (ks, kl, ki) = key;
                    if ks < cs || (ks == cs && (kl > cl || (kl == cl && ki < ci))) {
                        best = Some(key);
                    }
                }
            }
        }
        match best {
            Some((_, _, i)) => {
                drafts[i].pop();
            }
            // All drafts empty: total == drafts.len() <= max_total_rows by the
            // caller's precondition, so the loop is done.
            None => break,
        }
    }
}

/// Per-slot speculative state: histories, CPU suffix-automaton drafters,
/// per-slot acceptance EMAs, and aggregate stats. Slot `i` state is only ever
/// touched by calls carrying slot `i`, which is what guarantees no cross-slot
/// bleed.
pub struct BatchSpecState {
    histories: Vec<Vec<u32>>,
    lookups: Vec<SuffixAutomaton>,
    /// Per-slot EMA of the recent acceptance rate (`accepted / drafted`),
    /// seeded at `0.0` and reset with the slot.
    accept_emas: Vec<f64>,
    /// Per-slot count of drafted tokens accumulated since the last reset; the
    /// EMA is only "warmed up" once this reaches [`BATCH_SPEC_ACCEPT_EMA_WARMUP`].
    accept_drafted: Vec<usize>,
    stats: BatchSpecStats,
}

impl BatchSpecState {
    pub fn new(num_slots: usize) -> Self {
        Self {
            histories: vec![Vec::new(); num_slots],
            lookups: (0..num_slots)
                .map(|_| SuffixAutomaton::new(BATCH_SPEC_MIN_MATCH))
                .collect(),
            accept_emas: vec![0.0; num_slots],
            accept_drafted: vec![0; num_slots],
            stats: BatchSpecStats::default(),
        }
    }

    /// Re-seed one slot from a fresh prompt (new request, rollback to prompt,
    /// or reuse after completion). Resets the slot's acceptance tracker too,
    /// so a reused slot starts with a fresh (unwarmed) EMA.
    pub fn reset_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        self.histories[slot].clear();
        self.histories[slot].extend_from_slice(prompt_tokens);
        self.lookups[slot].sync_to(&self.histories[slot]);
        self.accept_emas[slot] = 0.0;
        self.accept_drafted[slot] = 0;
    }

    pub fn stats(&self) -> &BatchSpecStats {
        &self.stats
    }

    /// Resolved per-slot acceptance scores for [`trim_drafts_to_row_budget`]:
    /// the warmed-up EMA where the slot has drafted at least
    /// [`BATCH_SPEC_ACCEPT_EMA_WARMUP`] tokens, and `f64::INFINITY` for
    /// not-yet-warmed-up slots (never parked, trimmed last).
    pub fn accept_scores(&self, slot_ids: &[u32]) -> Vec<f64> {
        slot_ids
            .iter()
            .map(|&slot| {
                let slot = slot as usize;
                if slot < self.accept_drafted.len()
                    && self.accept_drafted[slot] >= BATCH_SPEC_ACCEPT_EMA_WARMUP
                {
                    self.accept_emas[slot]
                } else {
                    f64::INFINITY
                }
            })
            .collect()
    }

    /// Propose up to `max_depth` draft tokens per slot via the per-slot suffix
    /// automaton. A slot only drafts when its longest earlier suffix match is
    /// at least [`BATCH_SPEC_MIN_MATCH`]; otherwise its draft is empty.
    pub fn propose_drafts(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Vec<Vec<u32>> {
        slot_ids
            .iter()
            .zip(last_tokens.iter())
            .map(|(slot, last)| {
                let slot = *slot as usize;
                if slot >= self.histories.len() {
                    return Vec::new();
                }
                match self.lookups[slot].propose_after_synced(*last, max_depth) {
                    Some((toks, match_len)) if match_len >= BATCH_SPEC_MIN_MATCH => toks,
                    _ => Vec::new(),
                }
            })
            .collect()
    }

    /// Commit verification results: append each slot's newly consumed tokens
    /// (`[last_tokens[i]] ++ outcome.emitted[..emitted.len() - 1]`) — strictly
    /// excluding the new pending token `*outcome.emitted.last()` — to its
    /// slot's history, incrementally extend that slot's automaton, fold the
    /// outcome's accounting into the stats (one step per outcome), and update
    /// the slot's acceptance EMA.
    pub fn commit_outcomes_with_last(
        &mut self,
        outcomes: &[BatchSpecOutcome],
        last_tokens: &[u32],
    ) {
        assert_eq!(
            outcomes.len(),
            last_tokens.len(),
            "commit_outcomes_with_last: outcomes {} vs last_tokens {} must match",
            outcomes.len(),
            last_tokens.len()
        );
        for (outcome, &last_tok) in outcomes.iter().zip(last_tokens.iter()) {
            let slot = outcome.slot as usize;
            if slot >= self.histories.len() {
                continue;
            }
            let consumed_tail = &outcome.emitted[..outcome.emitted.len().saturating_sub(1)];
            self.histories[slot].push(last_tok);
            self.histories[slot].extend_from_slice(consumed_tail);
            self.lookups[slot].extend(std::slice::from_ref(&last_tok));
            if !consumed_tail.is_empty() {
                self.lookups[slot].extend(consumed_tail);
            }
            self.stats.steps += 1;
            self.stats.drafted += outcome.drafted;
            self.stats.accepted += outcome.accepted;
            self.stats.emitted += outcome.emitted.len();
            self.stats.rollbacks += outcome.rollback;
            if outcome.drafted > 0 {
                let ratio = outcome.accepted as f64 / outcome.drafted as f64;
                let ema = self.accept_emas[slot];
                self.accept_emas[slot] = ema + BATCH_SPEC_ACCEPT_EMA_ALPHA * (ratio - ema);
                self.accept_drafted[slot] += outcome.drafted;
            }
        }
    }

    pub fn reset_stats(&mut self) {
        self.stats = BatchSpecStats::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_batch_spec_toggle() {
        assert!(!parse_batch_spec(None));
        assert!(!parse_batch_spec(Some("")));
        assert!(!parse_batch_spec(Some("0")));
        assert!(parse_batch_spec(Some("1")));
        assert!(parse_batch_spec(Some("true")));
        assert!(parse_batch_spec(Some("on")));
        assert!(!parse_batch_spec(Some(" off ")));
    }

    #[test]
    fn parse_batch_spec_packed_toggle() {
        assert!(!parse_batch_spec_packed(None));
        assert!(!parse_batch_spec_packed(Some("")));
        assert!(!parse_batch_spec_packed(Some("0")));
        assert!(parse_batch_spec_packed(Some("1")));
        assert!(parse_batch_spec_packed(Some("true")));
        assert!(parse_batch_spec_packed(Some("on")));
        assert!(!parse_batch_spec_packed(Some(" OFF ")));
    }

    #[test]
    fn parse_batch_mtp_toggle() {
        assert!(parse_batch_mtp(None));
        assert!(parse_batch_mtp(Some("")));
        assert!(!parse_batch_mtp(Some("0")));
        assert!(!parse_batch_mtp(Some("false")));
        assert!(parse_batch_mtp(Some("1")));
        assert!(parse_batch_mtp(Some("true")));
        assert!(parse_batch_mtp(Some("on")));
        assert!(!parse_batch_mtp(Some(" OFF ")));
    }

    #[test]
    fn parse_batch_mtp_max_rows_defaults_and_clamps() {
        assert_eq!(parse_batch_mtp_max_rows(None), 8);
        assert_eq!(parse_batch_mtp_max_rows(Some("")), 8);
        assert_eq!(parse_batch_mtp_max_rows(Some("bad")), 8);
        assert_eq!(parse_batch_mtp_max_rows(Some("2")), 4);
        assert_eq!(parse_batch_mtp_max_rows(Some("12")), 12);
        assert_eq!(parse_batch_mtp_max_rows(Some("99")), 16);
    }

    #[test]
    fn allocate_mtp_draft_depths_hits_rows8_sweet_spot() {
        assert_eq!(
            allocate_mtp_draft_depths(2, &[true, true], 3, 8),
            vec![3, 3]
        );
        assert_eq!(
            allocate_mtp_draft_depths(3, &[true, true, true], 3, 8),
            vec![2, 2, 1]
        );
        assert_eq!(
            allocate_mtp_draft_depths(4, &[true, true, true, true], 2, 8),
            vec![1, 1, 1, 1]
        );
        assert_eq!(
            allocate_mtp_draft_depths(5, &[true; 5], 2, 8),
            vec![1, 1, 1, 0, 0]
        );
        assert_eq!(
            allocate_mtp_draft_depths(4, &[true, false, true, true], 3, 8),
            vec![2, 0, 1, 1]
        );
    }

    #[test]
    fn verify_greedy_batch_handles_full_partial_and_empty_drafts() {
        let slot_ids = [0u32, 1, 2];
        let drafts = vec![
            vec![10u32, 11, 12], // fully accepted
            vec![10u32, 99, 12], // only the first token accepted
            vec![],              // empty draft: bonus token only
        ];
        let rows = vec![
            vec![10u32, 11, 12, 13],
            vec![10u32, 11, 12, 13],
            vec![7u32, 8],
        ];

        let outcomes = verify_greedy_batch(&slot_ids, &drafts, &rows);
        assert_eq!(outcomes.len(), 3);

        assert_eq!(
            outcomes[0],
            BatchSpecOutcome {
                slot: 0,
                emitted: vec![10, 11, 12, 13],
                accepted: 3,
                drafted: 3,
                rollback: 0,
            }
        );
        assert_eq!(
            outcomes[1],
            BatchSpecOutcome {
                slot: 1,
                emitted: vec![10, 11],
                accepted: 1,
                drafted: 3,
                rollback: 2,
            }
        );
        assert_eq!(
            outcomes[2],
            BatchSpecOutcome {
                slot: 2,
                emitted: vec![7],
                accepted: 0,
                drafted: 0,
                rollback: 0,
            }
        );

        // An empty target row is a contract violation and must panic.
        let result = std::panic::catch_unwind(|| verify_greedy_slot(0, &[1], &[]));
        assert!(result.is_err());
    }

    #[test]
    fn batch_spec_state_proposes_and_commits_per_slot_without_bleed() {
        let mut state = BatchSpecState::new(2);
        // Repeating 4-token cycle in each slot: suffix ending in the last token
        // matches an earlier occurrence of length 4 (>= BATCH_SPEC_MIN_MATCH).
        state.reset_slot(0, &[1, 2, 3, 4, 1, 2, 3]);
        state.reset_slot(1, &[5, 6, 7, 8, 5, 6, 7]);

        let slot_ids = [0u32, 1];
        let drafts = state.propose_drafts(&slot_ids, &[4, 8], 4);
        assert_eq!(drafts, vec![vec![1u32, 2, 3, 4], vec![5u32, 6, 7, 8]]);

        // max_depth = 0 never drafts.
        assert_eq!(
            state.propose_drafts(&slot_ids, &[4, 8], 0),
            vec![Vec::<u32>::new(), Vec::<u32>::new()]
        );

        // Slots verify independently: slot 0 fully accepted, slot 1 rejected.
        let outcomes = verify_greedy_batch(
            &slot_ids,
            &drafts,
            &[vec![1u32, 2, 3, 4, 9], vec![6u32, 6, 6, 6, 6]],
        );
        state.commit_outcomes_with_last(&outcomes, &[4, 8]);

        // Histories store consumed tokens strictly before the new pending token
        // (`9` for slot 0, `6` for slot 1), with zero cross-slot bleed.
        assert_eq!(state.histories[0], vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(state.histories[1], vec![5, 6, 7, 8, 5, 6, 7, 8]);
        assert!(!state.histories[0].contains(&5));
        assert!(!state.histories[1].contains(&1));

        // After a fresh non-matching continuation, slot 1 stays silent while
        // slot 0 keeps drafting from its cycle.
        let drafts2 = state.propose_drafts(&[0, 1], &[9, 6], 4);
        assert_eq!(drafts2[1], Vec::<u32>::new());

        // Reset isolates a reused slot from all prior state.
        state.reset_slot(0, &[42]);
        assert_eq!(state.histories[0], vec![42]);
        assert_eq!(
            state.propose_drafts(&[0], &[42], 4),
            vec![Vec::<u32>::new()]
        );
    }

    #[test]
    fn batch_spec_stats_tracks_accept_rate_and_rollbacks() {
        let mut state = BatchSpecState::new(2);
        assert_eq!(state.stats().accept_rate(), 0.0);

        state.commit_outcomes_with_last(&[], &[]);
        assert_eq!(*state.stats(), BatchSpecStats::default());
        assert_eq!(state.stats().accept_rate(), 0.0);

        let outcomes = vec![
            BatchSpecOutcome {
                slot: 0,
                emitted: vec![10, 11, 12],
                accepted: 2,
                drafted: 4,
                rollback: 2,
            },
            BatchSpecOutcome {
                slot: 1,
                emitted: vec![7],
                accepted: 0,
                drafted: 0,
                rollback: 0,
            },
        ];
        state.commit_outcomes_with_last(&outcomes, &[9, 6]);
        assert_eq!(
            *state.stats(),
            BatchSpecStats {
                steps: 2,
                drafted: 4,
                accepted: 2,
                emitted: 4,
                rollbacks: 2,
            }
        );
        assert_eq!(state.stats().accept_rate(), 0.5);

        // A perfect follow-up step accumulates without breaking the ratio math.
        state.commit_outcomes_with_last(
            &[BatchSpecOutcome {
                slot: 0,
                emitted: vec![1, 2],
                accepted: 1,
                drafted: 1,
                rollback: 0,
            }],
            &[12],
        );
        assert_eq!(state.stats().steps, 3);
        assert_eq!(state.stats().drafted, 5);
        assert_eq!(state.stats().accepted, 3);
        assert_eq!(state.stats().emitted, 6);
        assert_eq!(state.stats().rollbacks, 2);
        let expected = 3.0 / 5.0;
        assert!((state.stats().accept_rate() - expected).abs() < 1e-12);
    }

    #[test]
    fn trim_drafts_parks_low_acceptance_slots_under_contention() {
        let mut drafts = vec![
            vec![1u32, 2, 3], // warmed-up score 0.1 < 0.25 -> parked when over budget
            vec![4u32, 5],
            vec![6u32],
        ];
        let scores = vec![0.1, 0.9, 0.8];
        // total rows = 4 + 3 + 2 = 9 > 8 -> contention triggers parking.
        trim_drafts_to_row_budget(&mut drafts, &scores, 8);
        assert_eq!(drafts, vec![Vec::<u32>::new(), vec![4, 5], vec![6]]);
    }

    #[test]
    fn trim_drafts_under_budget_keeps_low_ema_slot_alive() {
        let mut drafts = vec![vec![1u32, 2, 3], vec![4u32, 5], vec![6u32]];
        let scores = vec![0.1, 0.9, 0.8];
        let before = drafts.clone();
        // total rows = 9 <= 16 -> no permanent parking when rows are free.
        trim_drafts_to_row_budget(&mut drafts, &scores, 16);
        assert_eq!(drafts, before);
    }

    #[test]
    fn trim_drafts_b8_from_32_rows_keeps_longest_for_highest_acceptance() {
        // 8 slots x 3-token drafts => 8*(1+3) = 32 rows; must fit in 16.
        let mut drafts = vec![
            vec![10u32, 11, 12],
            vec![20u32, 21, 22],
            vec![30u32, 31, 32],
            vec![40u32, 41, 42],
            vec![50u32, 51, 52],
            vec![60u32, 61, 62],
            vec![70u32, 71, 72],
            vec![80u32, 81, 82],
        ];
        // Descending acceptance: slot 0 highest, slot 7 lowest (0.25 is not <
        // threshold, so nothing is parked).
        let scores = vec![0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25];
        trim_drafts_to_row_budget(&mut drafts, &scores, 16);

        let total: usize = drafts.iter().map(|d| 1 + d.len()).sum();
        assert!(total <= 16, "total {total} must be <= 16");

        // Highest-acceptance slots keep the longest drafts: slot 0 and 1 keep
        // all 3, slot 2 keeps 2, slots 3..7 are fully trimmed.
        assert_eq!(drafts[0], vec![10, 11, 12]);
        assert_eq!(drafts[1], vec![20, 21, 22]);
        assert_eq!(drafts[2], vec![30, 31]);
        assert_eq!(drafts[3], Vec::<u32>::new());
        assert_eq!(drafts[4], Vec::<u32>::new());
        assert_eq!(drafts[5], Vec::<u32>::new());
        assert_eq!(drafts[6], Vec::<u32>::new());
        assert_eq!(drafts[7], Vec::<u32>::new());
    }

    #[test]
    fn trim_drafts_under_budget_untouched() {
        let mut drafts = vec![vec![1u32, 2], vec![3u32], Vec::<u32>::new(), vec![4u32]];
        let scores = vec![0.9, 0.8, 0.7, 0.6];
        // total = 3 + 2 + 1 + 2 = 8 <= 16.
        let before = drafts.clone();
        trim_drafts_to_row_budget(&mut drafts, &scores, 16);
        assert_eq!(drafts, before);
    }

    #[test]
    fn trim_drafts_b16_trims_all_to_empty() {
        let mut drafts: Vec<Vec<u32>> = (0..16).map(|i| vec![i as u32]).collect();
        let scores = vec![0.5; 16];
        trim_drafts_to_row_budget(&mut drafts, &scores, 16);
        assert!(drafts.iter().all(|d| d.is_empty()));
        assert_eq!(drafts.iter().map(|d| 1 + d.len()).sum::<usize>(), 16);
    }

    #[test]
    fn trim_drafts_never_parks_or_trim_first_unwarmed_slots() {
        // f64::INFINITY is the "not warmed up" sentinel: it is never parked and
        // is trimmed only after every finite (warmed-up) slot.
        let mut drafts = vec![vec![1u32, 2, 3], vec![4u32, 5, 6]];
        let scores = vec![f64::INFINITY, 0.9];
        trim_drafts_to_row_budget(&mut drafts, &scores, 4);
        // Finite slot 1 is trimmed to empty first; the unwarmed slot 0 is
        // trimmed last and keeps more tokens. Total = (1+2) + (1+0) = 4.
        assert_eq!(drafts, vec![vec![1, 2], Vec::<u32>::new()]);
        assert_eq!(drafts.iter().map(|d| 1 + d.len()).sum::<usize>(), 4);
    }

    #[test]
    fn accept_scores_ema_warmup_and_reset() {
        let mut state = BatchSpecState::new(2);
        assert_eq!(
            state.accept_scores(&[0, 1]),
            vec![f64::INFINITY, f64::INFINITY]
        );

        // 4 drafted / 2 accepted -> ratio 0.5, EMA 0.25, drafted 4 < warmup 8.
        state.commit_outcomes_with_last(
            &[BatchSpecOutcome {
                slot: 0,
                emitted: vec![1, 2, 3],
                accepted: 2,
                drafted: 4,
                rollback: 2,
            }],
            &[0],
        );
        assert_eq!(state.accept_scores(&[0]), vec![f64::INFINITY]);

        // 4 drafted / 4 accepted -> EMA 0.625, drafted 8 >= warmup 8.
        state.commit_outcomes_with_last(
            &[BatchSpecOutcome {
                slot: 0,
                emitted: vec![4, 5, 6, 7, 8],
                accepted: 4,
                drafted: 4,
                rollback: 0,
            }],
            &[3],
        );
        let scores = state.accept_scores(&[0]);
        assert!((scores[0] - 0.625).abs() < 1e-12);

        // reset_slot clears the per-slot tracker.
        state.reset_slot(0, &[42]);
        assert_eq!(state.accept_scores(&[0]), vec![f64::INFINITY]);
    }

    #[test]
    fn commit_outcomes_with_last_keeps_continuing_cycle_aligned() {
        let mut state = BatchSpecState::new(1);
        // Repeating 4-token cycle `[1, 2, 3, 4]`, pending token `last = 4`.
        state.reset_slot(0, &[1, 2, 3, 4, 1, 2, 3]);
        let drafts1 = state.propose_drafts(&[0], &[4], 4);
        assert_eq!(drafts1, vec![vec![1u32, 2, 3, 4]]);
        let outcomes1 = verify_greedy_batch(&[0], &drafts1, &[vec![1u32, 2, 3, 4, 1]]);
        state.commit_outcomes_with_last(&outcomes1, &[4]);
        // New pending token is `1`, so consumed history ends in `[..., 1, 2, 3, 4]`.
        assert_eq!(state.histories[0], vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
        let drafts2 = state.propose_drafts(&[0], &[1], 4);
        assert_eq!(drafts2, vec![vec![2u32, 3, 4, 1]]);
    }
}
