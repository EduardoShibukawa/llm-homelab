//! Prefix cache de múltiplos slots (LRU portável ou cadeia monotônica zero-copy).
//!
//! Camada: runtime interno do crate `server` (abaixo de `engine_thread` e `batch_rt`).
//! Dependências permitidas: `anyhow`, `gpu::spec::SpecLmEngine`, `model::engine_api::LmEngine`.
//! Testes: `cargo test --release -p server --lib prefix_cache`.

use anyhow::Result;
use gpu::spec::SpecLmEngine;
use model::engine_api::LmEngine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixCachePolicy {
    Off,
    Exact,
}

impl PrefixCachePolicy {
    pub(crate) fn from_env() -> Self {
        match std::env::var("LLMH_PREFIX_CACHE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0") | Some("off") | Some("none") | Some("false") => Self::Off,
            _ => Self::Exact,
        }
    }
}

pub(crate) struct PrefixCacheSlot {
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) snapshot: Box<dyn std::any::Any + Send>,
    pub(crate) byte_size: usize,
    pub(crate) has_kv: bool,
    pub(crate) last_used: u64,
}

/// Multi-slot prefix cache supporting two modes:
/// - **Portable LRU pool** (`LLMH_PREFIX_CACHE_MAX_MB > 0` and engine returns
///   full KV+indexer snapshots): divergent agent conversations coexist cleanly
///   within the byte budget and `LLMH_PREFIX_CACHE_SLOTS`.
/// - **Monotonic zero-copy chain** (fallback when `max_bytes == 0` or snapshot
///   has no KV bytes): only prefixes of the live GPU KV buffer are retained.
pub(crate) struct PrefixCache {
    pub(crate) slots: Vec<PrefixCacheSlot>,
    max_slots: usize,
    max_bytes: usize,
    pub(crate) total_bytes: usize,
    clock: u64,
}

impl PrefixCache {
    pub(crate) fn from_env() -> Self {
        let max_slots = std::env::var("LLMH_PREFIX_CACHE_SLOTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(4);
        let max_mb = std::env::var("LLMH_PREFIX_CACHE_MAX_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2048);
        Self {
            slots: Vec::with_capacity(max_slots),
            max_slots,
            max_bytes: max_mb.saturating_mul(1024 * 1024),
            total_bytes: 0,
            clock: 0,
        }
    }

    pub(crate) fn use_full_snapshots(&self) -> bool {
        self.max_bytes > 0
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    pub(crate) fn find_exact_idx(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .rposition(|s| s.prompt_ids.as_slice() == prompt_ids)
    }

    /// Longest block-aligned common prefix length with any cached slot strictly
    /// shorter than `prompt_ids.len()` and at least `MIN_SYSTEM_CHECKPOINT_TOKENS`.
    pub(crate) fn find_best_partial_prefix_len(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .filter_map(|s| {
                let lcp = s
                    .prompt_ids
                    .iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let aligned = (lcp / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
                if aligned >= MIN_SYSTEM_CHECKPOINT_TOKENS && aligned < prompt_ids.len() {
                    Some(aligned)
                } else {
                    None
                }
            })
            .max()
    }

    pub(crate) fn find_longest_prefix_idx(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                prompt_ids.len() > s.prompt_ids.len() && prompt_ids.starts_with(&s.prompt_ids)
            })
            .max_by_key(|(_, s)| s.prompt_ids.len())
            .map(|(i, _)| i)
    }

    pub(crate) fn touch(&mut self, idx: usize) {
        let tick = self.next_tick();
        if let Some(slot) = self.slots.get_mut(idx) {
            slot.last_used = tick;
        }
    }

    fn evict_lru_until(&mut self, incoming_bytes: usize) {
        while !self.slots.is_empty()
            && (self.slots.len() >= self.max_slots
                || self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes)
        {
            let evict_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let removed = self.slots.remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
        }
    }

    pub(crate) fn store_after_reset(&mut self, mut slot: PrefixCacheSlot) {
        slot.last_used = self.next_tick();
        if slot.has_kv && self.max_bytes > 0 {
            if slot.byte_size > self.max_bytes {
                return;
            }
            // Drop any non-portable slots since the GPU KV buffer was reset.
            self.retain_portable();
            // Deduplicate identical prompt before inserting.
            self.remove_exact(&slot.prompt_ids);
            self.evict_lru_until(slot.byte_size);
            self.total_bytes = self.total_bytes.saturating_add(slot.byte_size);
            self.slots.push(slot);
        } else {
            self.slots.clear();
            self.total_bytes = slot.byte_size;
            self.slots.push(slot);
        }
    }

    pub(crate) fn store_checkpoint(&mut self, mut slot: PrefixCacheSlot) {
        slot.last_used = self.next_tick();
        if slot.has_kv && self.max_bytes > 0 {
            if slot.byte_size > self.max_bytes {
                return;
            }
            self.retain_portable();
            self.remove_exact(&slot.prompt_ids);
            self.evict_lru_until(slot.byte_size);
            self.total_bytes = self.total_bytes.saturating_add(slot.byte_size);
            self.slots.push(slot);
        } else {
            // Retain only checkpoints that remain valid prefixes of the extended KV cache.
            self.slots.retain(|s| {
                s.prompt_ids.len() < slot.prompt_ids.len()
                    && slot.prompt_ids.starts_with(&s.prompt_ids)
            });
            if self.slots.len() >= self.max_slots {
                // Keep slot 0 (usually system/root prompt) and evict oldest intermediate turn.
                let evict_idx = if self.slots.len() > 1 { 1 } else { 0 };
                self.slots.remove(evict_idx);
            }
            self.total_bytes = self.slots.iter().map(|s| s.byte_size).sum::<usize>() + slot.byte_size;
            self.slots.push(slot);
        }
    }

    fn retain_portable(&mut self) {
        let mut kept = 0usize;
        self.slots.retain(|s| {
            if s.has_kv {
                kept = kept.saturating_add(s.byte_size);
                true
            } else {
                false
            }
        });
        self.total_bytes = kept;
    }

    fn remove_exact(&mut self, prompt_ids: &[u32]) {
        if let Some(idx) = self.find_exact_idx(prompt_ids) {
            let removed = self.slots.remove(idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.total_bytes = 0;
    }
}

pub(crate) fn capture_lm_snapshot<E: LmEngine + ?Sized>(
    engine: &E,
    cache: &PrefixCache,
) -> Option<(Box<dyn std::any::Any + Send>, usize, bool)> {
    let snap = if cache.use_full_snapshots() {
        engine
            .take_full_prefix_snapshot()
            .or_else(|| engine.take_prefix_snapshot())?
    } else {
        engine.take_prefix_snapshot()?
    };
    let bytes = engine.prefix_snapshot_bytes(snap.as_ref());
    let has_kv = engine.prefix_snapshot_has_kv(snap.as_ref());
    Some((snap, bytes, has_kv))
}

pub(crate) fn capture_spec_snapshot(
    engine: &dyn SpecLmEngine,
    cache: &PrefixCache,
) -> Option<(Box<dyn std::any::Any + Send>, usize, bool)> {
    let snap = if cache.use_full_snapshots() {
        engine
            .spec_take_full_prefix_snapshot()
            .or_else(|| engine.spec_take_prefix_snapshot())?
    } else {
        engine.spec_take_prefix_snapshot()?
    };
    let bytes = engine.spec_prefix_snapshot_bytes(snap.as_ref());
    let has_kv = engine.spec_prefix_snapshot_has_kv(snap.as_ref());
    Some((snap, bytes, has_kv))
}

pub(crate) const MIN_SYSTEM_CHECKPOINT_TOKENS: usize = 64;
/// Align prefix checkpoints to block boundaries so shared prefixes are reusable
/// across divergent conversations (paged-KV block size = 64).
const PREFIX_BLOCK_TOKENS: usize = 64;

pub(crate) fn align_prefix_checkpoint(cp_len: usize) -> usize {
    let aligned = (cp_len / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    if aligned >= MIN_SYSTEM_CHECKPOINT_TOKENS { aligned } else { cp_len }
}

/// Chooses the checkpoint length for a cold prefill: the codec-supplied
/// system checkpoint (aligned), a block-aligned partial prefix discovered
/// against existing `PrefixCache` slots, or whichever of the two is longer.
pub(crate) fn choose_checkpoint_len(
    prompt_ids: &[u32],
    prefix_checkpoint_len: Option<usize>,
    cache: &PrefixCache,
) -> Option<usize> {
    let explicit = prefix_checkpoint_len
        .map(align_prefix_checkpoint)
        .filter(|&len| len >= MIN_SYSTEM_CHECKPOINT_TOKENS && len < prompt_ids.len());
    let partial = cache.find_best_partial_prefix_len(prompt_ids);
    match (explicit, partial) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

pub(crate) fn prefill_with_cache<E: LmEngine + ?Sized>(
    engine: &mut E,
    prompt_ids: &[u32],
    prefix_checkpoint_len: Option<usize>,
    cache: &mut PrefixCache,
) -> Result<(Vec<f32>, usize)> {
    let policy = PrefixCachePolicy::from_env();
    eprintln!(
        "ttft_prof: prefix_cache_policy={:?} slots={} cache_mb={:.1}",
        policy,
        cache.slots.len(),
        cache.total_bytes as f64 / (1024.0 * 1024.0)
    );
    if policy == PrefixCachePolicy::Exact {
        if let Some(idx) = cache.find_exact_idx(prompt_ids) {
            cache.touch(idx);
            let s = &cache.slots[idx];
            engine.restore_prefix_snapshot(s.snapshot.as_ref())?;
            eprintln!("ttft_prof: prefix_cache=exact_hit prefix_tokens={}", s.prompt_ids.len());
            return Ok((s.logits.clone(), s.prompt_ids.len().min(prompt_ids.len())));
        }
        if let Some(idx) = cache.find_longest_prefix_idx(prompt_ids) {
            cache.touch(idx);
            let prefix_len = cache.slots[idx].prompt_ids.len();
            engine.restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
            let delta = &prompt_ids[prefix_len..];
            let prefill_started = std::time::Instant::now();
            let logits = engine.prefill_continue(delta)?;
            eprintln!(
                "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
                prefix_len,
                delta.len(),
                prefill_started.elapsed().as_secs_f64() * 1000.0
            );
            if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache) {
                cache.store_checkpoint(PrefixCacheSlot {
                    prompt_ids: prompt_ids.to_vec(),
                    logits: logits.clone(),
                    snapshot,
                    byte_size,
                    has_kv,
                    last_used: 0,
                });
                eprintln!(
                    "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
                    prompt_ids.len(),
                    cache.slots.len(),
                    has_kv,
                    cache.total_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            return Ok((logits, prefix_len.min(prompt_ids.len())));
        }
    }
    engine.reset();
    let prefill_started = std::time::Instant::now();
    let logits = if policy == PrefixCachePolicy::Exact
        && cache.use_full_snapshots()
        && let Some(cp_len) = choose_checkpoint_len(prompt_ids, prefix_checkpoint_len, cache)
    {
        let sys_logits = engine.prefill(&prompt_ids[..cp_len])?;
        if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache)
            && has_kv
        {
            cache.store_after_reset(PrefixCacheSlot {
                prompt_ids: prompt_ids[..cp_len].to_vec(),
                logits: sys_logits,
                snapshot,
                byte_size,
                has_kv,
                last_used: 0,
            });
            eprintln!(
                "ttft_prof: prefix_cache=store_system prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                cache.slots.len(),
                cache.total_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        engine.prefill_continue(&prompt_ids[cp_len..])?
    } else {
        engine.prefill(prompt_ids)?
    };
    eprintln!("ttft_prof: prefill_ms={:.2} prompt_tokens={}", prefill_started.elapsed().as_secs_f64()*1000.0, prompt_ids.len());
    if policy == PrefixCachePolicy::Exact {
        if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache) {
            cache.store_after_reset(PrefixCacheSlot {
                prompt_ids: prompt_ids.to_vec(),
                logits: logits.clone(),
                snapshot,
                byte_size,
                has_kv,
                last_used: 0,
            });
            eprintln!(
                "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
                prompt_ids.len(),
                cache.slots.len(),
                has_kv,
                cache.total_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    } else {
        cache.clear();
    }
    Ok((logits, 0))
}

pub(crate) fn try_spec_prefix_cache_hit(
    engine: &mut dyn SpecLmEngine,
    prompt_ids: &[u32],
    cache: &mut PrefixCache,
    policy: PrefixCachePolicy,
) -> Result<Option<(Vec<f32>, usize)>> {
    if policy != PrefixCachePolicy::Exact {
        return Ok(None);
    }
    if let Some(idx) = cache.find_exact_idx(prompt_ids) {
        cache.touch(idx);
        let s = &cache.slots[idx];
        engine.spec_restore_prefix_snapshot(s.snapshot.as_ref())?;
        eprintln!("ttft_prof: prefix_cache=exact_hit prefix_tokens={}", s.prompt_ids.len());
        return Ok(Some((s.logits.clone(), s.prompt_ids.len().min(prompt_ids.len()))));
    }

    let Some(idx) = cache.find_longest_prefix_idx(prompt_ids) else {
        return Ok(None);
    };
    cache.touch(idx);
    let prefix_len = cache.slots[idx].prompt_ids.len();
    engine.spec_restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
    let delta = &prompt_ids[prefix_len..];
    let t0 = std::time::Instant::now();
    let logits = engine.spec_prefill_continue(delta)?;
    eprintln!(
        "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
        prefix_len,
        delta.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    if let Some((snapshot, byte_size, has_kv)) = capture_spec_snapshot(engine, cache) {
        cache.store_checkpoint(PrefixCacheSlot {
            prompt_ids: prompt_ids.to_vec(),
            logits: logits.clone(),
            snapshot,
            byte_size,
            has_kv,
            last_used: 0,
        });
        eprintln!(
            "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
            prompt_ids.len(),
            cache.slots.len(),
            has_kv,
            cache.total_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(Some((logits, prefix_len.min(prompt_ids.len()))))
}

#[cfg(test)]
mod tests {
    use super::{PrefixCache, PrefixCacheSlot, align_prefix_checkpoint, choose_checkpoint_len};

    #[test]
    fn align_prefix_checkpoint_rounds_down_to_block() {
        assert_eq!(align_prefix_checkpoint(64), 64);
        assert_eq!(align_prefix_checkpoint(65), 64);
        assert_eq!(align_prefix_checkpoint(127), 64);
        assert_eq!(align_prefix_checkpoint(128), 128);
        assert_eq!(align_prefix_checkpoint(200), 192);
        // below min block keeps original
        assert_eq!(align_prefix_checkpoint(32), 32);
    }

    fn cache_with_slots(slot_seqs: &[Vec<u32>]) -> PrefixCache {
        PrefixCache {
            slots: slot_seqs
                .iter()
                .enumerate()
                .map(|(i, ids)| PrefixCacheSlot {
                    prompt_ids: ids.clone(),
                    logits: vec![],
                    snapshot: Box::new(()),
                    byte_size: 0,
                    has_kv: false,
                    last_used: i as u64,
                })
                .collect(),
            max_slots: 8,
            max_bytes: 0,
            total_bytes: 0,
            clock: 0,
        }
    }

    #[test]
    fn partial_prefix_finds_block_aligned_lcp() {
        // Slot shares 150 tokens with the prompt; aligned LCP is 128.
        let slot_ids: Vec<u32> = (0..150).collect();
        let prompt: Vec<u32> = (0..200).collect();
        let cache = cache_with_slots(&[slot_ids]);
        assert_eq!(cache.find_best_partial_prefix_len(&prompt), Some(128));
    }

    #[test]
    fn partial_prefix_ignores_short_and_full_matches() {
        // Shared prefix of only 32 tokens aligns to 0 blocks -> ignored.
        let prompt_short_share: Vec<u32> = (0..100).collect();
        let cache_short = cache_with_slots(&[(0..32).collect::<Vec<u32>>()]);
        assert_eq!(
            cache_short.find_best_partial_prefix_len(&prompt_short_share),
            None
        );

        // Full match (slot == prompt, len multiple of block): not strictly shorter aligned.
        let prompt_full: Vec<u32> = (0..192).collect();
        let cache_full = cache_with_slots(&[prompt_full.clone()]);
        assert_eq!(cache_full.find_best_partial_prefix_len(&prompt_full), None);
    }

    #[test]
    fn choose_checkpoint_len_prefers_longer_of_explicit_and_partial() {
        let prompt: Vec<u32> = (0..300).collect();
        // explicit Some(70) aligns to 64, partial from a 200-token slot aligns to 192
        // -> the longer partial wins.
        let cache = cache_with_slots(&[(0..200).collect::<Vec<u32>>()]);
        assert_eq!(choose_checkpoint_len(&prompt, Some(70), &cache), Some(192));

        // explicit longer than partial: explicit wins.
        let cache_short = cache_with_slots(&[(0..128).collect::<Vec<u32>>()]);
        assert_eq!(
            choose_checkpoint_len(&prompt, Some(256), &cache_short),
            Some(256)
        );

        // explicit only / partial only / none.
        let empty = cache_with_slots(&[]);
        assert_eq!(choose_checkpoint_len(&prompt, Some(129), &empty), Some(128));
        assert_eq!(choose_checkpoint_len(&prompt, None, &cache), Some(192));
        assert_eq!(choose_checkpoint_len(&prompt, None, &empty), None);
    }

    fn dummy_slot(ids: &[u32], byte_size: usize, has_kv: bool) -> PrefixCacheSlot {
        PrefixCacheSlot {
            prompt_ids: ids.to_vec(),
            logits: vec![1.0],
            snapshot: Box::new(()),
            byte_size,
            has_kv,
            last_used: 0,
        }
    }

    #[test]
    fn portable_prefix_cache_retains_divergent_prompts_with_lru_eviction() {
        let mut cache = PrefixCache {
            slots: Vec::new(),
            max_slots: 3,
            max_bytes: 250,
            total_bytes: 0,
            clock: 0,
        };
        cache.store_after_reset(dummy_slot(&[1, 2, 3], 100, true));
        cache.store_after_reset(dummy_slot(&[4, 5, 6], 100, true));
        assert_eq!(cache.slots.len(), 2);
        assert_eq!(cache.total_bytes, 200);

        let idx = cache.find_exact_idx(&[1, 2, 3]).expect("find [1,2,3]");
        cache.touch(idx);

        cache.store_after_reset(dummy_slot(&[7, 8, 9], 100, true));
        assert_eq!(cache.slots.len(), 2);
        assert_eq!(cache.total_bytes, 200);
        assert!(cache.find_exact_idx(&[1, 2, 3]).is_some());
        assert!(cache.find_exact_idx(&[7, 8, 9]).is_some());
        assert!(cache.find_exact_idx(&[4, 5, 6]).is_none());
    }

    #[test]
    fn monotonic_prefix_cache_clears_on_reset_when_no_kv() {
        let mut cache = PrefixCache {
            slots: Vec::new(),
            max_slots: 4,
            max_bytes: 0,
            total_bytes: 0,
            clock: 0,
        };
        cache.store_after_reset(dummy_slot(&[1, 2], 10, false));
        cache.store_checkpoint(dummy_slot(&[1, 2, 3], 10, false));
        assert_eq!(cache.slots.len(), 2);
        cache.store_after_reset(dummy_slot(&[9, 9], 10, false));
        assert_eq!(cache.slots.len(), 1);
        assert_eq!(cache.slots[0].prompt_ids, vec![9, 9]);
    }
}
