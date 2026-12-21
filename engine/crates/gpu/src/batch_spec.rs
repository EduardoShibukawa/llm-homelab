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

/// Per-slot speculative state: histories, CPU suffix-automaton drafters, and
/// aggregate stats. Slot `i` state is only ever touched by calls carrying slot
/// `i`, which is what guarantees no cross-slot bleed.
pub struct BatchSpecState {
    histories: Vec<Vec<u32>>,
    lookups: Vec<SuffixAutomaton>,
    stats: BatchSpecStats,
}

impl BatchSpecState {
    pub fn new(num_slots: usize) -> Self {
        Self {
            histories: vec![Vec::new(); num_slots],
            lookups: (0..num_slots).map(|_| SuffixAutomaton::new(BATCH_SPEC_MIN_MATCH)).collect(),
            stats: BatchSpecStats::default(),
        }
    }

    /// Re-seed one slot from a fresh prompt (new request, rollback to prompt,
    /// or reuse after completion).
    pub fn reset_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        self.histories[slot].clear();
        self.histories[slot].extend_from_slice(prompt_tokens);
        self.lookups[slot].sync_to(&self.histories[slot]);
    }

    pub fn stats(&self) -> &BatchSpecStats {
        &self.stats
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
                self.lookups[slot].sync_to(&self.histories[slot]);
                match self.lookups[slot].propose_after(&self.histories[slot], *last, max_depth) {
                    Some((toks, match_len)) if match_len >= BATCH_SPEC_MIN_MATCH => toks,
                    _ => Vec::new(),
                }
            })
            .collect()
    }

    /// Commit verification results: append each outcome's emitted tokens to its
    /// slot's history, re-sync that slot's automaton, and fold the outcome's
    /// accounting into the stats (one step per outcome).
    pub fn commit_outcomes(&mut self, outcomes: &[BatchSpecOutcome]) {
        for outcome in outcomes {
            let slot = outcome.slot as usize;
            if slot >= self.histories.len() {
                continue;
            }
            self.histories[slot].extend_from_slice(&outcome.emitted);
            self.lookups[slot].sync_to(&self.histories[slot]);
            self.stats.steps += 1;
            self.stats.drafted += outcome.drafted;
            self.stats.accepted += outcome.accepted;
            self.stats.emitted += outcome.emitted.len();
            self.stats.rollbacks += outcome.rollback;
        }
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
        state.commit_outcomes(&outcomes);

        // Histories diverge per slot: no token from slot 1 lands in slot 0.
        assert_eq!(state.histories[0], vec![1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 4, 9]);
        assert_eq!(state.histories[1], vec![5, 6, 7, 8, 5, 6, 7, 6]);
        assert!(!state.histories[0].contains(&5));
        assert!(!state.histories[1].contains(&1));

        // After a fresh non-matching continuation, slot 1 stays silent while
        // slot 0 keeps drafting from its cycle.
        let drafts2 = state.propose_drafts(&[0, 1], &[9, 6], 4);
        assert_eq!(drafts2[1], Vec::<u32>::new());

        // Reset isolates a reused slot from all prior state.
        state.reset_slot(0, &[42]);
        assert_eq!(state.histories[0], vec![42]);
        assert_eq!(state.propose_drafts(&[0], &[42], 4), vec![Vec::<u32>::new()]);
    }

    #[test]
    fn batch_spec_stats_tracks_accept_rate_and_rollbacks() {
        let mut state = BatchSpecState::new(2);
        assert_eq!(state.stats().accept_rate(), 0.0);

        state.commit_outcomes(&[]);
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
        state.commit_outcomes(&outcomes);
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
        state.commit_outcomes(&[BatchSpecOutcome {
            slot: 0,
            emitted: vec![1, 2],
            accepted: 1,
            drafted: 1,
            rollback: 0,
        }]);
        assert_eq!(state.stats().steps, 3);
        assert_eq!(state.stats().drafted, 5);
        assert_eq!(state.stats().accepted, 3);
        assert_eq!(state.stats().emitted, 6);
        assert_eq!(state.stats().rollbacks, 2);
        let expected = 3.0 / 5.0;
        assert!((state.stats().accept_rate() - expected).abs() < 1e-12);
    }
}
