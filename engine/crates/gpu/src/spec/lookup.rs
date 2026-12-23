//! SamLookup — Suffix Automaton prompt-lookup drafter (CPU, zero GPU cost).
//!
//! Inspired by `qwen4_fast` (`SamLookup`), `Strata` (`suffix_drafter.cpp`), and
//! `Nibbler` (`lookup.cpp`). Maintains an incremental O(1)-amortized suffix
//! automaton over the token history (prompt + committed outputs) and proposes
//! up to `k` continuation tokens whenever a suffix of length `>= min_match`
//! appears earlier in the context.
//!
//! All proposed tokens are verified through the trunk's exact greedy verify
//! path, so outputs remain 100% bit-identical while skipping the MTP draft
//! command buffer on code edits, rewrites, tool-call JSON, and repetitions.

use std::collections::HashMap;

pub const DEFAULT_MIN_MATCH: usize = 3;
pub const MAX_MATCH_SCAN: usize = 32;

/// Toggle: `LLMH_LOOKUP_DRAFT=1` enables SamLookup drafting (default off for A/B).
pub fn lookup_draft_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("LLMH_LOOKUP_DRAFT").as_deref().map(str::trim),
            Ok("1") | Ok("on") | Ok("true")
        )
    })
}

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: Option<usize>,
    /// Most recent occurrence end index in `tokens` (0-based inclusive).
    end_pos: usize,
    next: HashMap<u32, usize>,
}

impl SamState {
    fn new(len: usize, link: Option<usize>, end_pos: usize) -> Self {
        Self {
            len,
            link,
            end_pos,
            next: HashMap::new(),
        }
    }
}

/// Incremental Suffix Automaton over committed token IDs.
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    states: Vec<SamState>,
    last: usize,
    tokens: Vec<u32>,
    min_match: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new(DEFAULT_MIN_MATCH)
    }
}

impl SuffixAutomaton {
    pub fn new(min_match: usize) -> Self {
        Self {
            states: vec![SamState::new(0, None, 0)],
            last: 0,
            tokens: Vec::new(),
            min_match: min_match.max(1),
        }
    }

    pub fn clear(&mut self) {
        self.states.clear();
        self.states.push(SamState::new(0, None, 0));
        self.last = 0;
        self.tokens.clear();
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Extend the automaton with one token ID in amortized O(1) time.
    pub fn push(&mut self, token: u32) {
        let pos = self.tokens.len();
        self.tokens.push(token);

        let cur = self.states.len();
        self.states
            .push(SamState::new(self.states[self.last].len + 1, Some(0), pos));

        let mut p = Some(self.last);
        while let Some(pi) = p {
            if self.states[pi].next.contains_key(&token) {
                break;
            }
            self.states[pi].next.insert(token, cur);
            p = self.states[pi].link;
        }

        if let Some(pi) = p {
            let q = self.states[pi].next[&token];
            if self.states[pi].len + 1 == self.states[q].len {
                self.states[cur].link = Some(q);
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[pi].len + 1;
                self.states.push(cloned);
                let mut pp = Some(pi);
                while let Some(ppi) = pp {
                    if self.states[ppi].next.get(&token) == Some(&q) {
                        self.states[ppi].next.insert(token, clone);
                        pp = self.states[ppi].link;
                    } else {
                        break;
                    }
                }
                self.states[q].link = Some(clone);
                self.states[cur].link = Some(clone);
            }
        }

        // Propagate `end_pos` along the suffix-link chain for fast recency lookup.
        let mut up = Some(self.states[cur].link.unwrap_or(0));
        while let Some(ui) = up {
            if ui == 0 || self.states[ui].end_pos >= pos {
                break;
            }
            self.states[ui].end_pos = pos;
            up = self.states[ui].link;
        }
        self.last = cur;
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Synchronize the automaton to match `history` (used after cache restore
    /// or rollback).
    pub fn sync_to(&mut self, history: &[u32]) {
        if history.len() >= self.tokens.len() && history.starts_with(&self.tokens) {
            self.extend(&history[self.tokens.len()..]);
        } else {
            self.clear();
            self.extend(history);
        }
    }

    /// Propose up to `k` draft tokens following an earlier match of the suffix
    /// formed by `self.tokens` followed by the unfed token `last_token`,
    /// without mutating the automaton.
    ///
    /// Callers that already keep `self` synchronized with their committed
    /// history (such as `BatchSpecState`) should call this directly to avoid
    /// both `starts_with` checks and rebuilds on every wave.
    pub fn propose_after_synced(&self, last_token: u32, k: usize) -> Option<(Vec<u32>, usize)> {
        let hlen = self.tokens.len();
        if k == 0 || hlen + 1 < self.min_match {
            return None;
        }
        // Fast O(min_match) negative check: a suffix automaton recognizes all
        // substrings of `self.tokens`, so if the shortest required suffix
        // ending with `last_token` has no path from root, no longer suffix can
        // exist either.
        let min_prefix = self.min_match - 1;
        let mut st = 0usize;
        for &tok in &self.tokens[hlen - min_prefix..] {
            st = *self.states[st].next.get(&tok)?;
        }
        st = *self.states[st].next.get(&last_token)?;
        let mut best: (usize, usize) = (self.min_match, self.states[st].end_pos);

        // Only scan longer suffixes when the minimum match actually exists.
        let max_len = (hlen + 1).min(MAX_MATCH_SCAN);
        for len in (self.min_match + 1..=max_len).rev() {
            let prefix_start = hlen - (len - 1);
            let mut cur = 0usize;
            let mut ok = true;
            for &tok in &self.tokens[prefix_start..] {
                match self.states[cur].next.get(&tok) {
                    Some(&nxt) => cur = nxt,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if let Some(&nxt) = self.states[cur].next.get(&last_token) {
                    best = (len, self.states[nxt].end_pos);
                    break;
                }
            }
        }

        let (match_len, end_pos) = best;
        let mut drafts = Vec::with_capacity(k);
        for offset in 1..=k {
            let idx = end_pos + offset;
            if idx < hlen {
                drafts.push(self.tokens[idx]);
            } else if idx == hlen {
                drafts.push(last_token);
            } else {
                break;
            }
        }
        if drafts.is_empty() {
            None
        } else {
            Some((drafts, match_len))
        }
    }

    /// Propose up to `k` draft tokens following an earlier match of the suffix
    /// formed by `history` followed by the unfed token `last_token`.
    ///
    /// Does not append `last_token` to the automaton, so repeated calls against
    /// a growing `history` stay O(1)-amortized instead of rebuilding on the
    /// next `sync_to`.
    pub fn propose_after(
        &mut self,
        history: &[u32],
        last_token: u32,
        k: usize,
    ) -> Option<(Vec<u32>, usize)> {
        if k == 0 || history.len() < self.min_match {
            return None;
        }
        self.sync_to(history);
        self.propose_after_synced(last_token, k)
    }

    /// Propose up to `k` draft tokens following the longest earlier match of
    /// the suffix ending with `last_token`.
    ///
    /// Returns `None` if no match of length `>= min_match` with a valid
    /// continuation exists before the current tail.
    pub fn propose(
        &mut self,
        history: &[u32],
        last_token: u32,
        k: usize,
    ) -> Option<(Vec<u32>, usize)> {
        if k == 0 || history.len() < self.min_match + 1 {
            return None;
        }
        self.sync_to(history);
        let cur_end = self.tokens.len() - 1;
        if self.tokens[cur_end] != last_token {
            return None;
        }

        // Walk the suffix backwards to find the longest suffix that occurred
        // strictly earlier in `self.tokens` (i.e. `end_pos < cur_end`).
        // Using a direct suffix walk bounded by `MAX_MATCH_SCAN` from the tail
        // against the SAM gives exact longest-match semantics in O(min(L, 32)).
        let max_len = self.tokens.len().min(MAX_MATCH_SCAN);
        let mut best: Option<(usize, usize)> = None; // (match_len, end_pos)

        for len in (self.min_match..=max_len).rev() {
            let start = self.tokens.len() - len;
            let mut st = 0usize;
            let mut ok = true;
            for &tok in &self.tokens[start..] {
                match self.states[st].next.get(&tok) {
                    Some(&nxt) => st = nxt,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            // Check if this state has an earlier occurrence with a continuation token.
            let end_pos = self.states[st].end_pos;
            if end_pos < cur_end && end_pos + 1 < self.tokens.len() {
                best = Some((len, end_pos));
                break;
            }
        }

        // Fallback: fast reverse scan for the most recent earlier match of the
        // tail `min_match` tokens (handles the case where `state.end_pos` equals
        // `cur_end` because the current tail itself is the newest occurrence).
        let (match_len, end_pos) = match best {
            Some(pair) => pair,
            None => {
                let needle_len = self.min_match;
                let needle = &self.tokens[self.tokens.len() - needle_len..];
                let limit = self.tokens.len() - needle_len;
                let mut found = None;
                for pos in (0..limit).rev() {
                    if self.tokens[pos..pos + needle_len] == *needle {
                        // Extend backwards to measure true suffix match length.
                        let mut full_len = needle_len;
                        while full_len < max_len
                            && pos >= full_len - needle_len + 1
                            && self.tokens[pos - (full_len - needle_len + 1)]
                                == self.tokens[self.tokens.len() - full_len - 1]
                        {
                            full_len += 1;
                        }
                        found = Some((full_len, pos + needle_len - 1));
                        break;
                    }
                }
                found?
            }
        };

        let mut drafts = Vec::with_capacity(k);
        for offset in 1..=k {
            let idx = end_pos + offset;
            if idx >= self.tokens.len() {
                break;
            }
            drafts.push(self.tokens[idx]);
        }
        if drafts.is_empty() {
            None
        } else {
            Some((drafts, match_len))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_repeated_code_edit_continuation() {
        let mut sam = SuffixAutomaton::new(3);
        let history = vec![1, 2, 3, 4, 5, 6, 9, 10, 2, 3, 4];
        let (drafts, match_len) = sam.propose(&history, 4, 2).expect("should match 2,3,4");
        assert!(match_len >= 3);
        assert_eq!(drafts, vec![5, 6]);
    }

    #[test]
    fn returns_none_without_min_match() {
        let mut sam = SuffixAutomaton::new(3);
        let history = vec![1, 2, 3, 4, 5, 6, 3, 4];
        assert!(sam.propose(&history, 4, 2).is_none());
    }

    #[test]
    fn sync_handles_rewind_and_extension() {
        let mut sam = SuffixAutomaton::new(3);
        let h1 = vec![10, 20, 30, 40, 50, 20, 30, 40];
        let (d1, _) = sam.propose(&h1, 40, 1).unwrap();
        assert_eq!(d1, vec![50]);
        // Rewind to a different history.
        let h2 = vec![1, 2, 3, 7, 8, 1, 2, 3];
        let (d2, _) = sam.propose(&h2, 3, 2).unwrap();
        assert_eq!(d2, vec![7, 8]);
    }

    #[test]
    fn propose_after_reports_extended_match_length() {
        let mut sam = SuffixAutomaton::new(3);
        let history = vec![1, 2, 3, 4, 5, 6, 7, 9, 10, 2, 3, 4, 5];
        let (drafts, match_len) = sam
            .propose_after(&history, 6, 1)
            .expect("should match 2..6");
        assert!(match_len >= 5, "expected match_len >= 5, got {match_len}");
        assert_eq!(drafts, vec![7]);
        assert_eq!(sam.len(), history.len());
    }

    #[test]
    fn propose_after_does_not_mutate_and_continues_into_last_token() {
        let mut sam = SuffixAutomaton::new(4);
        let history = vec![1, 2, 3, 4, 1, 2, 3];
        sam.sync_to(&history);
        let (drafts, match_len) = sam.propose_after_synced(4, 4).expect("should match 1..4");
        assert_eq!(match_len, 4);
        assert_eq!(drafts, vec![1, 2, 3, 4]);
        assert_eq!(sam.len(), history.len());
        assert!(sam.propose_after_synced(99, 4).is_none());
        assert_eq!(sam.len(), history.len());
    }
}
