//! Prefix cache de múltiplos slots (LRU portável, cadeia monotônica zero-copy
//! ou índice radix de sub-prefixos via `LLMH_PREFIX_CACHE=radix`).
//!
//! Camada: runtime interno do crate `server` (abaixo de `engine_thread` e `batch_rt`).
//! Dependências permitidas: `anyhow`, `gpu::spec::SpecLmEngine`, `model::engine_api::LmEngine`,
//! `crate::radix_cache::RadixPrefixIndex`.
//! Testes: `cargo test --release -p server --lib prefix_cache`.

use anyhow::Result;
use gpu::metal_engine::PrefixSnapshot;
use gpu::spec::SpecLmEngine;
use model::engine_api::LmEngine;

use crate::prefix_disk_tier::{DiskTierConfig, DiskTierStore};
use crate::radix_cache::RadixPrefixIndex;

/// FNV-1a 64-bit hash over the prompt ids: the deterministic key used for the
/// SSD cold tier. Collisions are still verified against the full `prompt_ids`
/// stored in [`PrefixCache::disk_index`] before a hit is accepted.
fn fnv1a64(prompt_ids: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &id in prompt_ids {
        hash ^= u64::from(id);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Serialize an opaque snapshot to bytes. Only the GPU engine's portable
/// [`PrefixSnapshot`] is supported; anything else returns `None` and is skipped.
fn serialize_snapshot(snap: &dyn std::any::Any) -> Option<Vec<u8>> {
    snap.downcast_ref::<PrefixSnapshot>()
        .map(PrefixSnapshot::to_bytes)
}

/// Rebuild an opaque snapshot from bytes (`None` on decode failure).
fn deserialize_snapshot(bytes: &[u8]) -> Option<Box<dyn std::any::Any + Send>> {
    PrefixSnapshot::from_bytes(bytes)
        .ok()
        .map(|snap| Box::new(snap) as Box<dyn std::any::Any + Send>)
}

/// Disk-tier blob layout: `[u64 logits_len][logits f32 …][PrefixSnapshot bytes]`.
fn encode_disk_entry(logits: &[f32], snap: &dyn std::any::Any) -> Option<Vec<u8>> {
    let snap_bytes = serialize_snapshot(snap)?;
    let mut out = Vec::with_capacity(8 + logits.len() * 4 + snap_bytes.len());
    out.extend_from_slice(&(logits.len() as u64).to_le_bytes());
    for &v in logits {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&snap_bytes);
    Some(out)
}

/// Inverse of [`encode_disk_entry`], bounds-checked; `None` on any corruption.
fn decode_disk_entry(bytes: &[u8]) -> Option<(Vec<f32>, Box<dyn std::any::Any + Send>)> {
    let logits_len = usize::try_from(u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?)).ok()?;
    let logits_byte_len = logits_len.checked_mul(4)?;
    let snap_start = 8usize.checked_add(logits_byte_len)?;
    let snap_bytes = bytes.get(snap_start..)?;
    let mut logits = Vec::with_capacity(logits_len);
    for chunk in bytes[8..snap_start].chunks_exact(4) {
        logits.push(f32::from_le_bytes(chunk.try_into().ok()?));
    }
    let snap = deserialize_snapshot(snap_bytes)?;
    Some((logits, snap))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixCachePolicy {
    Off,
    Exact,
    /// Radix tree of block-aligned prefixes (`RadixPrefixIndex`) on top of the
    /// LRU pool: divergent agents sharing a sub-prefix hit `radix_hit` instead
    /// of only `exact`/`extend_hit`. Opt-in via `LLMH_PREFIX_CACHE=radix`.
    Radix,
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
            Some("radix") => Self::Radix,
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

/// Multi-slot prefix cache supporting three modes:
/// - **Portable LRU pool** (`LLMH_PREFIX_CACHE_MAX_MB > 0` and engine returns
///   full KV+indexer snapshots): divergent agent conversations coexist cleanly
///   within the byte budget and `LLMH_PREFIX_CACHE_SLOTS`.
/// - **Radix sub-prefix index** (`LLMH_PREFIX_CACHE=radix`): the LRU pool plus
///   a [`RadixPrefixIndex`] over block-aligned prefixes, so a prompt sharing a
///   cached sub-prefix (e.g. a system prompt) hits `radix_hit` and only
///   prefills the divergent delta. The LRU `exact`/`extend` paths stay as
///   fallback when the radix tree finds no match.
/// - **Monotonic zero-copy chain** (fallback when `max_bytes == 0` or snapshot
///   has no KV bytes): only prefixes of the live GPU KV buffer are retained.
pub(crate) struct PrefixCache {
    pub(crate) slots: Vec<PrefixCacheSlot>,
    max_slots: usize,
    max_bytes: usize,
    /// Proactive spill watermark in bytes (0 = disabled). When > 0 and a disk
    /// tier is configured, LRU slots are spilled to SSD before the hard
    /// `max_bytes` limit once `total_bytes >= watermark_bytes`.
    /// Configured via `LLMH_PREFIX_CACHE_WATERMARK_PCT` (percent of
    /// `LLMH_PREFIX_CACHE_MAX_MB`; default 0 = disabled).
    watermark_bytes: usize,
    pub(crate) total_bytes: usize,
    clock: u64,
    /// Policy resolved once at construction (`LLMH_PREFIX_CACHE`); the hit
    /// paths in [`prefill_with_cache`] dispatch on it.
    policy: PrefixCachePolicy,
    /// Block-aligned radix index over stored slot prefixes (maintained only
    /// when `policy == Radix`). Entries are validated against `slots` on hit,
    /// so entries left behind by LRU eviction simply fall through to the LRU
    /// paths until the tree's own LRU evicts them.
    radix: RadixPrefixIndex<Vec<u32>>,
    /// SSD cold tier (present only when `LLMH_PREFIX_DISK_DIR` is configured).
    disk_tier: Option<DiskTierStore>,
    /// `(hash, prompt_ids, byte_len)` for every disk-resident snapshot, so exact
    /// and longest-prefix lookups can be answered without touching the SSD.
    disk_index: Vec<(u64, Vec<u32>, usize)>,
}

impl PrefixCache {
    pub(crate) fn policy(&self) -> PrefixCachePolicy {
        self.policy
    }

    /// Test-only cache: 4 slots, 1 MiB, no disk tier, the given policy.
    #[cfg(test)]
    pub(crate) fn for_test(policy: PrefixCachePolicy) -> Self {
        Self {
            slots: Vec::new(),
            max_slots: 4,
            max_bytes: 1024 * 1024,
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy,
            radix: RadixPrefixIndex::new(1024 * 1024),
            disk_tier: None,
            disk_index: Vec::new(),
        }
    }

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
        let disk_tier = DiskTierConfig::from_env().and_then(|cfg| match DiskTierStore::open(cfg) {
            Ok(mut store) => {
                // The in-memory `disk_index` is rebuilt from spill metadata, so
                // any files left by a previous process cannot be resolved back to
                // their prompt ids. Start clean.
                if let Err(e) = store.clear() {
                    eprintln!("aviso: prefix disk tier clear failed: {e}");
                    None
                } else {
                    Some(store)
                }
            }
            Err(e) => {
                eprintln!("aviso: prefix disk tier disabled ({e})");
                None
            }
        });
        let max_bytes = max_mb.saturating_mul(1024 * 1024);
        let watermark_pct = std::env::var("LLMH_PREFIX_CACHE_WATERMARK_PCT")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let watermark_bytes = if watermark_pct == 0 || max_bytes == 0 {
            0
        } else {
            max_bytes.saturating_mul(watermark_pct.min(100)) / 100
        };
        Self {
            slots: Vec::with_capacity(max_slots),
            max_slots,
            max_bytes,
            watermark_bytes,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::from_env(),
            radix: RadixPrefixIndex::new(max_bytes),
            disk_tier,
            disk_index: Vec::new(),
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

    /// Rebuild the radix index from live RAM slots. Used after eviction paths
    /// that remove RAM slots without going through `remove_exact` (which only
    /// removes a single exact slot). Cheap: eviction is rare and slot count is
    /// bounded by `max_slots`.
    fn rebuild_radix_from_slots(&mut self) {
        if self.policy != PrefixCachePolicy::Radix {
            return;
        }
        self.radix = RadixPrefixIndex::new(self.radix.max_bytes());
        for slot in &self.slots {
            self.radix
                .insert(&slot.prompt_ids, slot.prompt_ids.clone(), slot.byte_size);
        }
    }

    fn evict_lru_until(&mut self, incoming_bytes: usize) {
        let mut evicted_any = false;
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
            // Spill the evicted portable snapshot to the SSD cold tier (no-op
            // when `LLMH_PREFIX_DISK_DIR` is unset) so a later miss can restore it.
            // Hard-limit eviction must still free RAM even if spill fails.
            let _spilled =
                Self::spill_slot_to_disk(&mut self.disk_tier, &mut self.disk_index, &removed);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
            evicted_any = true;
        }
        if evicted_any {
            // Keep radix consistent with live RAM slots (stale entries would be
            // harmless on lookup but would leak index memory).
            self.rebuild_radix_from_slots();
        }
    }

    /// Proactively spill LRU RAM slots to the SSD cold tier when usage reaches
    /// the configured watermark (`LLMH_PREFIX_CACHE_WATERMARK_PCT`). Disabled
    /// by default (pct=0) and a no-op without a disk tier, so default behavior
    /// is unchanged.
    fn spill_to_watermark(&mut self) {
        if self.watermark_bytes == 0 || self.disk_tier.is_none() {
            return;
        }
        let mut evicted_any = false;
        while self.total_bytes >= self.watermark_bytes && !self.slots.is_empty() {
            let Some(evict_idx) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            // Proactive spill: if the disk write fails/does not fit, keep the
            // RAM slot (do not discard) and stop the watermark loop.
            if !Self::spill_slot_to_disk(
                &mut self.disk_tier,
                &mut self.disk_index,
                &self.slots[evict_idx],
            ) {
                eprintln!(
                    "ttft_prof: prefix_cache=watermark_spill_skip prefix_tokens={} reason=spill_failed",
                    self.slots[evict_idx].prompt_ids.len()
                );
                break;
            }
            let removed = self.slots.remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
            evicted_any = true;
            eprintln!(
                "ttft_prof: prefix_cache=watermark_spill prefix_tokens={} cache_mb={:.1} watermark_mb={:.1}",
                removed.prompt_ids.len(),
                self.total_bytes as f64 / (1024.0 * 1024.0),
                self.watermark_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        if evicted_any {
            self.rebuild_radix_from_slots();
        }
    }

    /// Current on-disk usage in MiB (0 when the cold tier is disabled).
    pub(crate) fn disk_tier_mb(&self) -> f64 {
        self.disk_tier
            .as_ref()
            .map(|t| t.used_bytes() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0)
    }

    /// Serialize an evicted slot and write it under its FNV-1a key. Returns
    /// `true` only when the snapshot was actually written to disk. Skips
    /// non-portable snapshots, unsupported types and entries too large for the
    /// disk budget (returns `false`).
    fn spill_slot_to_disk(
        disk_tier: &mut Option<DiskTierStore>,
        disk_index: &mut Vec<(u64, Vec<u32>, usize)>,
        slot: &PrefixCacheSlot,
    ) -> bool {
        let Some(store) = disk_tier.as_mut() else {
            return false;
        };
        if !slot.has_kv {
            return false;
        }
        let Some(blob) = encode_disk_entry(&slot.logits, slot.snapshot.as_ref()) else {
            return false;
        };
        let key = fnv1a64(&slot.prompt_ids);
        match store.put(key, &blob) {
            Ok(true) => {
                disk_index.retain(|(k, _, _)| *k != key);
                disk_index.push((key, slot.prompt_ids.clone(), blob.len()));
                eprintln!(
                    "ttft_prof: prefix_cache=disk_spill prefix_tokens={} disk_mb={:.1}",
                    slot.prompt_ids.len(),
                    store.used_bytes() as f64 / (1024.0 * 1024.0)
                );
                crate::metrics::RuntimeMetrics::global().record_disk_spill();
                true
            }
            Ok(false) => false,
            Err(e) => {
                eprintln!("ttft_prof: prefix_cache=disk_spill_error err={e}");
                false
            }
        }
    }

    /// Hash key of a disk-resident snapshot whose prompt ids exactly match.
    fn disk_find_exact_key(&self, prompt_ids: &[u32]) -> Option<u64> {
        self.disk_index
            .iter()
            .find(|(_, ids, _)| ids.as_slice() == prompt_ids)
            .map(|(key, _, _)| *key)
    }

    /// `(hash key, prefix_len)` of the longest disk-resident snapshot that is a
    /// strict prefix of `prompt_ids`.
    fn disk_find_longest_prefix(&self, prompt_ids: &[u32]) -> Option<(u64, usize)> {
        self.disk_index
            .iter()
            .filter(|(_, ids, _)| {
                prompt_ids.len() > ids.len() && prompt_ids.starts_with(ids.as_slice())
            })
            .max_by_key(|(_, ids, _)| ids.len())
            .map(|(key, ids, _)| (*key, ids.len()))
    }

    /// Read and decode a disk entry by key, pruning stale/corrupt index entries.
    fn disk_read(&mut self, key: u64) -> Option<(Vec<f32>, Box<dyn std::any::Any + Send>)> {
        let blob = match self.disk_tier.as_mut()?.get(key) {
            Ok(Some(blob)) => blob,
            _ => {
                self.disk_index.retain(|(k, _, _)| *k != key);
                return None;
            }
        };
        match decode_disk_entry(&blob) {
            Some(entry) => Some(entry),
            None => {
                self.disk_index.retain(|(k, _, _)| *k != key);
                None
            }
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
            self.radix_insert(&slot);
            self.slots.push(slot);
            self.spill_to_watermark();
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
            self.radix_insert(&slot);
            self.slots.push(slot);
            self.spill_to_watermark();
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
            self.total_bytes =
                self.slots.iter().map(|s| s.byte_size).sum::<usize>() + slot.byte_size;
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

    /// Indexes a freshly stored slot in the radix tree (no-op unless the
    /// policy is `Radix`). The value is a copy of the slot's prompt ids; a hit
    /// is only honoured when that prompt is still present in `slots` and is a
    /// strict block-aligned prefix of the incoming prompt.
    fn radix_insert(&mut self, slot: &PrefixCacheSlot) {
        if self.policy != PrefixCachePolicy::Radix {
            return;
        }
        self.radix
            .insert(&slot.prompt_ids, slot.prompt_ids.clone(), slot.byte_size);
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.total_bytes = 0;
        self.radix = RadixPrefixIndex::new(self.radix.max_bytes());
    }
}

/// Radix sub-prefix hit for the plain AR path: looks up the longest
/// block-aligned prefix of `prompt_ids` present in the radix tree and, when it
/// resolves to a live slot that is a strict prefix of the prompt, restores
/// that slot's snapshot and prefills only the divergent delta.
///
/// TODO(RX2b): zero-copy KV — when the matched node's snapshot covers exactly
/// the shared prefix, restore it through `gpu::paged_kv::fork_prefix` +
/// `cow_if_shared` (`PAGE_TOKENS == RADIX_BLOCK_TOKENS == 64`) instead of
/// `restore_prefix_snapshot` + `prefill_continue`, so divergent agents share
/// the prefix's KV pages without re-prefilling the delta.
fn radix_subprefix_hit<E: LmEngine + ?Sized>(
    engine: &mut E,
    prompt_ids: &[u32],
    cache: &mut PrefixCache,
) -> Result<Option<(Vec<f32>, usize)>> {
    let (matched_tokens, value) = cache.radix.longest_match(prompt_ids);
    let Some(value) = value.cloned() else {
        return Ok(None);
    };
    debug_assert_eq!(matched_tokens, value.len());
    // Only a strict, block-aligned prefix can reuse the snapshot as-is; a full
    // match is handled by the exact-hit path below.
    if value.len() >= prompt_ids.len() || !prompt_ids.starts_with(&value) {
        return Ok(None);
    }
    // The tree entry may be stale (slot evicted from the LRU pool): fall
    // through to the LRU exact/extend paths in that case.
    let Some(idx) = cache.find_exact_idx(&value) else {
        return Ok(None);
    };
    cache.touch(idx);
    let prefix_len = value.len();
    engine.restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
    let delta = &prompt_ids[prefix_len..];
    let prefill_started = std::time::Instant::now();
    let logits = engine.prefill_continue(delta)?;
    let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "ttft_prof: prefix_cache=radix_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
        prefix_len,
        delta.len(),
        prefill_ms
    );
    crate::metrics::RuntimeMetrics::global().record_cache_ram_hit();
    crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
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
    crate::metrics::RuntimeMetrics::global()
        .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
    Ok(Some((logits, prefix_len.min(prompt_ids.len()))))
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
    if aligned >= MIN_SYSTEM_CHECKPOINT_TOKENS {
        aligned
    } else {
        cp_len
    }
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
    history_checkpoint_len: Option<usize>,
    cache: &mut PrefixCache,
) -> Result<(Vec<f32>, usize)> {
    let policy = cache.policy;
    eprintln!(
        "ttft_prof: prefix_cache_policy={:?} slots={} cache_mb={:.1} disk_mb={:.1}",
        policy,
        cache.slots.len(),
        cache.total_bytes as f64 / (1024.0 * 1024.0),
        cache.disk_tier_mb()
    );
    let cache_enabled = policy != PrefixCachePolicy::Off;
    if cache_enabled {
        // Radix sub-prefix sharing first; the LRU exact/extend/disk paths below
        // remain the fallback whenever the tree finds no match.
        if policy == PrefixCachePolicy::Radix
            && let Some(hit) = radix_subprefix_hit(engine, prompt_ids, cache)?
        {
            return Ok(hit);
        }
        if let Some(idx) = cache.find_exact_idx(prompt_ids) {
            cache.touch(idx);
            let s = &cache.slots[idx];
            engine.restore_prefix_snapshot(s.snapshot.as_ref())?;
            eprintln!(
                "ttft_prof: prefix_cache=exact_hit prefix_tokens={}",
                s.prompt_ids.len()
            );
            crate::metrics::RuntimeMetrics::global().record_cache_ram_hit();
            crate::metrics::RuntimeMetrics::global()
                .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
            return Ok((s.logits.clone(), s.prompt_ids.len().min(prompt_ids.len())));
        }
        if let Some(idx) = cache.find_longest_prefix_idx(prompt_ids) {
            cache.touch(idx);
            let prefix_len = cache.slots[idx].prompt_ids.len();
            engine.restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
            let delta = &prompt_ids[prefix_len..];
            let prefill_started = std::time::Instant::now();
            let logits = if cache.use_full_snapshots()
                && let Some(raw_cp) = history_checkpoint_len
            {
                let cp_len = align_prefix_checkpoint(raw_cp);
                if cp_len >= prefix_len + MIN_SYSTEM_CHECKPOINT_TOKENS
                    && cp_len + 16 < prompt_ids.len()
                {
                    let mid_logits = engine.prefill_continue(&prompt_ids[prefix_len..cp_len])?;
                    if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache)
                        && has_kv
                    {
                        cache.store_checkpoint(PrefixCacheSlot {
                            prompt_ids: prompt_ids[..cp_len].to_vec(),
                            logits: mid_logits,
                            snapshot,
                            byte_size,
                            has_kv,
                            last_used: 0,
                        });
                        eprintln!(
                            "ttft_prof: prefix_cache=store_history prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                            cache.slots.len(),
                            cache.total_bytes as f64 / (1024.0 * 1024.0)
                        );
                    }
                    engine.prefill_continue(&prompt_ids[cp_len..])?
                } else {
                    engine.prefill_continue(delta)?
                }
            } else {
                engine.prefill_continue(delta)?
            };
            let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
                prefix_len,
                delta.len(),
                prefill_ms
            );
            crate::metrics::RuntimeMetrics::global().record_cache_ram_hit();
            crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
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
            crate::metrics::RuntimeMetrics::global()
                .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
            return Ok((logits, prefix_len.min(prompt_ids.len())));
        }
        // RAM lookup exhausted (radix/exact/extend) with no hit.
        crate::metrics::RuntimeMetrics::global().record_cache_ram_miss();
        // SSD cold tier: restore an exact or longest-prefix match that was
        // evicted from RAM without paying a full cold prefill.
        if let Some(key) = cache.disk_find_exact_key(prompt_ids)
            && let Some((logits, snap)) = cache.disk_read(key)
        {
            engine.restore_prefix_snapshot(snap.as_ref())?;
            eprintln!(
                "ttft_prof: prefix_cache=disk_hit prefix_tokens={} disk_mb={:.1}",
                prompt_ids.len(),
                cache.disk_tier_mb()
            );
            crate::metrics::RuntimeMetrics::global().record_cache_disk_hit();
            crate::metrics::RuntimeMetrics::global()
                .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
            return Ok((logits, prompt_ids.len()));
        }
        if let Some((key, prefix_len)) = cache.disk_find_longest_prefix(prompt_ids)
            && let Some((_logits, snap)) = cache.disk_read(key)
        {
            engine.restore_prefix_snapshot(snap.as_ref())?;
            let delta = &prompt_ids[prefix_len..];
            let prefill_started = std::time::Instant::now();
            let logits = if cache.use_full_snapshots()
                && let Some(raw_cp) = history_checkpoint_len
            {
                let cp_len = align_prefix_checkpoint(raw_cp);
                if cp_len >= prefix_len + MIN_SYSTEM_CHECKPOINT_TOKENS
                    && cp_len + 16 < prompt_ids.len()
                {
                    let mid_logits = engine.prefill_continue(&prompt_ids[prefix_len..cp_len])?;
                    if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache)
                        && has_kv
                    {
                        cache.store_checkpoint(PrefixCacheSlot {
                            prompt_ids: prompt_ids[..cp_len].to_vec(),
                            logits: mid_logits,
                            snapshot,
                            byte_size,
                            has_kv,
                            last_used: 0,
                        });
                        eprintln!(
                            "ttft_prof: prefix_cache=store_history prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                            cache.slots.len(),
                            cache.total_bytes as f64 / (1024.0 * 1024.0)
                        );
                    }
                    engine.prefill_continue(&prompt_ids[cp_len..])?
                } else {
                    engine.prefill_continue(delta)?
                }
            } else {
                engine.prefill_continue(delta)?
            };
            let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "ttft_prof: prefix_cache=disk_hit prefix_tokens={prefix_len} delta_tokens={} prefill_ms={:.2} disk_mb={:.1}",
                delta.len(),
                prefill_ms,
                cache.disk_tier_mb()
            );
            crate::metrics::RuntimeMetrics::global().record_cache_disk_hit();
            crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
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
            crate::metrics::RuntimeMetrics::global()
                .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
            return Ok((logits, prefix_len.min(prompt_ids.len())));
        }
        // Disk tier lookup exhausted with no hit.
        crate::metrics::RuntimeMetrics::global().record_cache_disk_miss();
    }
    engine.reset();
    let prefill_started = std::time::Instant::now();
    let logits = if cache_enabled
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
    let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "ttft_prof: prefill_ms={:.2} prompt_tokens={}",
        prefill_ms,
        prompt_ids.len()
    );
    crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
    if cache_enabled {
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
        crate::metrics::RuntimeMetrics::global()
            .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
    } else {
        cache.clear();
        crate::metrics::RuntimeMetrics::global().record_cache_state(0, 0);
    }
    Ok((logits, 0))
}

/// Restore-only lookup for chunked (interleaved) admission. Restores the
/// longest cached prefix of `prompt_ids` through `restore` (RAM exact, RAM
/// longest prefix, then the disk tier) and prefills nothing, so the caller
/// prefills the remaining delta in chunks.
///
/// Returns the cached slot's logits and the restored prefix length. The
/// logits belong to the prompt only when the length equals
/// `prompt_ids.len()`. `Ok(None)` on a miss or when the policy is `Off`.
pub(crate) fn restore_cached_prefix(
    prompt_ids: &[u32],
    cache: &mut PrefixCache,
    restore: &mut dyn FnMut(&dyn std::any::Any) -> Result<()>,
) -> Result<Option<(Vec<f32>, usize)>> {
    if cache.policy == PrefixCachePolicy::Off {
        return Ok(None);
    }
    let metrics = crate::metrics::RuntimeMetrics::global();
    let ram_hit = cache
        .find_exact_idx(prompt_ids)
        .or_else(|| cache.find_longest_prefix_idx(prompt_ids));
    if let Some(idx) = ram_hit {
        cache.touch(idx);
        let slot = &cache.slots[idx];
        restore(slot.snapshot.as_ref())?;
        let prefix_len = slot.prompt_ids.len().min(prompt_ids.len());
        eprintln!("ttft_prof: prefix_cache=restore_hit tier=ram prefix_tokens={prefix_len}");
        metrics.record_cache_ram_hit();
        return Ok(Some((slot.logits.clone(), prefix_len)));
    }
    metrics.record_cache_ram_miss();
    let disk_hit = match cache.disk_find_exact_key(prompt_ids) {
        Some(key) => Some((key, prompt_ids.len())),
        None => cache.disk_find_longest_prefix(prompt_ids),
    };
    if let Some((key, prefix_len)) = disk_hit
        && let Some((logits, snap)) = cache.disk_read(key)
    {
        restore(snap.as_ref())?;
        eprintln!("ttft_prof: prefix_cache=restore_hit tier=disk prefix_tokens={prefix_len}");
        metrics.record_cache_disk_hit();
        return Ok(Some((logits, prefix_len)));
    }
    metrics.record_cache_disk_miss();
    Ok(None)
}

pub(crate) fn try_spec_prefix_cache_hit(
    engine: &mut dyn SpecLmEngine,
    prompt_ids: &[u32],
    history_checkpoint_len: Option<usize>,
    cache: &mut PrefixCache,
    policy: PrefixCachePolicy,
) -> Result<Option<(Vec<f32>, usize)>> {
    if policy != PrefixCachePolicy::Exact {
        // TODO(RX2b): the radix sub-prefix path is wired into the plain AR
        // prefill only (`radix_subprefix_hit`); the speculative path keeps
        // Exact semantics until the zero-copy KV fork/cow lands.
        return Ok(None);
    }
    if let Some(idx) = cache.find_exact_idx(prompt_ids) {
        cache.touch(idx);
        let s = &cache.slots[idx];
        engine.spec_restore_prefix_snapshot(s.snapshot.as_ref())?;
        eprintln!(
            "ttft_prof: prefix_cache=exact_hit prefix_tokens={}",
            s.prompt_ids.len()
        );
        crate::metrics::RuntimeMetrics::global().record_cache_ram_hit();
        crate::metrics::RuntimeMetrics::global()
            .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
        return Ok(Some((
            s.logits.clone(),
            s.prompt_ids.len().min(prompt_ids.len()),
        )));
    }

    // SSD cold tier exact hit.
    if let Some(key) = cache.disk_find_exact_key(prompt_ids)
        && let Some((logits, snap)) = cache.disk_read(key)
    {
        engine.spec_restore_prefix_snapshot(snap.as_ref())?;
        eprintln!(
            "ttft_prof: prefix_cache=disk_hit prefix_tokens={} disk_mb={:.1}",
            prompt_ids.len(),
            cache.disk_tier_mb()
        );
        // RAM exact missed before this disk hit (RAM extend not checked on this path).
        crate::metrics::RuntimeMetrics::global().record_cache_ram_miss();
        crate::metrics::RuntimeMetrics::global().record_cache_disk_hit();
        crate::metrics::RuntimeMetrics::global()
            .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
        return Ok(Some((logits, prompt_ids.len())));
    }

    if let Some(idx) = cache.find_longest_prefix_idx(prompt_ids) {
        // Disk exact was consulted above and missed; RAM extend hit here.
        crate::metrics::RuntimeMetrics::global().record_cache_disk_miss();
        cache.touch(idx);
        let prefix_len = cache.slots[idx].prompt_ids.len();
        engine.spec_restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
        let delta = &prompt_ids[prefix_len..];
        let t0 = std::time::Instant::now();
        let logits = if cache.use_full_snapshots()
            && let Some(raw_cp) = history_checkpoint_len
        {
            let cp_len = align_prefix_checkpoint(raw_cp);
            if cp_len >= prefix_len + MIN_SYSTEM_CHECKPOINT_TOKENS && cp_len + 16 < prompt_ids.len()
            {
                let mid_logits = engine.spec_prefill_continue(&prompt_ids[prefix_len..cp_len])?;
                if let Some((snapshot, byte_size, has_kv)) = capture_spec_snapshot(engine, cache)
                    && has_kv
                {
                    cache.store_checkpoint(PrefixCacheSlot {
                        prompt_ids: prompt_ids[..cp_len].to_vec(),
                        logits: mid_logits,
                        snapshot,
                        byte_size,
                        has_kv,
                        last_used: 0,
                    });
                    eprintln!(
                        "ttft_prof: prefix_cache=store_history prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                        cache.slots.len(),
                        cache.total_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
                engine.spec_prefill_continue(&prompt_ids[cp_len..])?
            } else {
                engine.spec_prefill_continue(delta)?
            }
        } else {
            engine.spec_prefill_continue(delta)?
        };
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
            prefix_len,
            delta.len(),
            prefill_ms
        );
        crate::metrics::RuntimeMetrics::global().record_cache_ram_hit();
        crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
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
        crate::metrics::RuntimeMetrics::global()
            .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
        return Ok(Some((logits, prefix_len.min(prompt_ids.len()))));
    }

    // SSD cold tier longest-prefix hit.
    if let Some((key, prefix_len)) = cache.disk_find_longest_prefix(prompt_ids)
        && let Some((_logits, snap)) = cache.disk_read(key)
    {
        engine.spec_restore_prefix_snapshot(snap.as_ref())?;
        let delta = &prompt_ids[prefix_len..];
        let t0 = std::time::Instant::now();
        let logits = if cache.use_full_snapshots()
            && let Some(raw_cp) = history_checkpoint_len
        {
            let cp_len = align_prefix_checkpoint(raw_cp);
            if cp_len >= prefix_len + MIN_SYSTEM_CHECKPOINT_TOKENS && cp_len + 16 < prompt_ids.len()
            {
                let mid_logits = engine.spec_prefill_continue(&prompt_ids[prefix_len..cp_len])?;
                if let Some((snapshot, byte_size, has_kv)) = capture_spec_snapshot(engine, cache)
                    && has_kv
                {
                    cache.store_checkpoint(PrefixCacheSlot {
                        prompt_ids: prompt_ids[..cp_len].to_vec(),
                        logits: mid_logits,
                        snapshot,
                        byte_size,
                        has_kv,
                        last_used: 0,
                    });
                    eprintln!(
                        "ttft_prof: prefix_cache=store_history prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                        cache.slots.len(),
                        cache.total_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
                engine.spec_prefill_continue(&prompt_ids[cp_len..])?
            } else {
                engine.spec_prefill_continue(delta)?
            }
        } else {
            engine.spec_prefill_continue(delta)?
        };
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "ttft_prof: prefix_cache=disk_hit prefix_tokens={prefix_len} delta_tokens={} prefill_ms={:.2} disk_mb={:.1}",
            delta.len(),
            prefill_ms,
            cache.disk_tier_mb()
        );
        // No RAM hit on this lookup cycle (exact+extend both missed).
        crate::metrics::RuntimeMetrics::global().record_cache_ram_miss();
        crate::metrics::RuntimeMetrics::global().record_cache_disk_hit();
        crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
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
        crate::metrics::RuntimeMetrics::global()
            .record_cache_state(cache.total_bytes as u64, cache.max_bytes as u64);
        return Ok(Some((logits, prefix_len.min(prompt_ids.len()))));
    }

    // Full lookup cycle: no RAM hit and no disk hit.
    crate::metrics::RuntimeMetrics::global().record_cache_ram_miss();
    crate::metrics::RuntimeMetrics::global().record_cache_disk_miss();
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::{
        PrefixCache, PrefixCachePolicy, PrefixCacheSlot, align_prefix_checkpoint,
        choose_checkpoint_len, decode_disk_entry, encode_disk_entry, fnv1a64, prefill_with_cache,
    };
    use crate::prefix_disk_tier::{DiskTierConfig, DiskTierStore};
    use crate::radix_cache::RadixPrefixIndex;
    use gpu::metal_engine::PrefixSnapshot;
    use model::engine_api::LmEngine;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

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
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(0),
            disk_tier: None,
            disk_index: Vec::new(),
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
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(250),
            disk_tier: None,
            disk_index: Vec::new(),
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
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(0),
            disk_tier: None,
            disk_index: Vec::new(),
        };
        cache.store_after_reset(dummy_slot(&[1, 2], 10, false));
        cache.store_checkpoint(dummy_slot(&[1, 2, 3], 10, false));
        assert_eq!(cache.slots.len(), 2);
        cache.store_after_reset(dummy_slot(&[9, 9], 10, false));
        assert_eq!(cache.slots.len(), 1);
        assert_eq!(cache.slots[0].prompt_ids, vec![9, 9]);
    }

    fn temp_dir(name: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("llmh-prefix-cache-{name}-{nanos}-{count}"))
    }

    fn sample_prefix_snapshot(history: &[u32]) -> PrefixSnapshot {
        PrefixSnapshot {
            prompt_len: history.len(),
            history: history.to_vec(),
            last_hidden: vec![0.25],
            gdn: vec![(0, vec![1.0], vec![2.0])],
            qsa_lens: Vec::new(),
            qsa_kv: Vec::new(),
            qsa_indexer: Vec::new(),
            ple: Vec::new(),
        }
    }

    fn disk_slot(ids: &[u32], snapshot: PrefixSnapshot, logits: Vec<f32>) -> PrefixCacheSlot {
        PrefixCacheSlot {
            prompt_ids: ids.to_vec(),
            logits,
            snapshot: Box::new(snapshot),
            byte_size: 100,
            has_kv: true,
            last_used: 0,
        }
    }

    fn cache_with_disk(dir: PathBuf) -> PrefixCache {
        let store = DiskTierStore::open(DiskTierConfig {
            dir,
            max_bytes: 1024 * 1024,
        })
        .unwrap();
        PrefixCache {
            slots: Vec::new(),
            max_slots: 2,
            max_bytes: 1024 * 1024,
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(1024 * 1024),
            disk_tier: Some(store),
            disk_index: Vec::new(),
        }
    }

    #[test]
    fn fnv1a64_is_deterministic_and_sensitive_to_input() {
        assert_eq!(fnv1a64(&[1, 2, 3]), fnv1a64(&[1, 2, 3]));
        assert_ne!(fnv1a64(&[1, 2, 3]), fnv1a64(&[1, 2, 4]));
        assert_ne!(fnv1a64(&[]), fnv1a64(&[0]));
    }

    #[test]
    fn spills_evicted_slot_to_disk_and_restores_on_miss() {
        let dir = temp_dir("spill-restore");
        let mut cache = cache_with_disk(dir.clone());
        cache.store_after_reset(disk_slot(
            &[1, 2, 3],
            sample_prefix_snapshot(&[1, 2, 3]),
            vec![0.5],
        ));
        cache.store_after_reset(disk_slot(
            &[4, 5, 6],
            sample_prefix_snapshot(&[4, 5, 6]),
            vec![0.6],
        ));
        cache.store_after_reset(disk_slot(
            &[7, 8, 9],
            sample_prefix_snapshot(&[7, 8, 9]),
            vec![0.7],
        ));

        // max_slots=2 evicted [1,2,3] from RAM; it must now be disk-resident.
        assert_eq!(cache.slots.len(), 2);
        assert!(cache.find_exact_idx(&[1, 2, 3]).is_none());
        let key = cache
            .disk_find_exact_key(&[1, 2, 3])
            .expect("disk exact key");
        let (logits, snap) = cache.disk_read(key).expect("disk read");
        assert_eq!(logits, vec![0.5]);
        let restored = snap
            .downcast_ref::<PrefixSnapshot>()
            .expect("PrefixSnapshot");
        assert_eq!(restored.history, vec![1, 2, 3]);

        // Longest-prefix lookup resolves the spilled prefix without reading SSD.
        let (prefix_key, prefix_len) = cache
            .disk_find_longest_prefix(&[1, 2, 3, 100])
            .expect("longest prefix");
        assert_eq!(prefix_key, key);
        assert_eq!(prefix_len, 3);
        assert!(cache.disk_find_longest_prefix(&[9, 9, 9]).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watermark_keeps_ram_slot_when_disk_spill_fails() {
        // If the disk tier cannot accept the spill (e.g. entry too large for its
        // budget), proactive watermark must NOT discard the RAM slot; it should
        // keep it and stop the watermark loop (no data loss for a proactive path).
        let dir = temp_dir("watermark-spill-fail");
        let store = DiskTierStore::open(DiskTierConfig {
            dir: dir.clone(),
            max_bytes: 1, // too small for any real entry
        })
        .unwrap();
        let mut cache = PrefixCache {
            slots: Vec::new(),
            max_slots: 10,
            max_bytes: 1024 * 1024,
            watermark_bytes: 150,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(1024 * 1024),
            disk_tier: Some(store),
            disk_index: Vec::new(),
        };

        cache.store_after_reset(disk_slot(
            &[1, 2, 3],
            sample_prefix_snapshot(&[1, 2, 3]),
            vec![0.1],
        ));
        cache.store_after_reset(disk_slot(
            &[4, 5, 6],
            sample_prefix_snapshot(&[4, 5, 6]),
            vec![0.2],
        ));
        // Third insert crosses watermark (300 >= 150) but disk spill cannot fit:
        // RAM slots must be preserved (no silent discard).
        cache.store_after_reset(disk_slot(
            &[7, 8, 9],
            sample_prefix_snapshot(&[7, 8, 9]),
            vec![0.3],
        ));
        assert_eq!(
            cache.slots.len(),
            3,
            "no RAM slot should be discarded when spill fails"
        );
        assert_eq!(cache.total_bytes, 300);
        assert!(cache.find_exact_idx(&[1, 2, 3]).is_some());
        assert!(cache.find_exact_idx(&[4, 5, 6]).is_some());
        assert!(cache.find_exact_idx(&[7, 8, 9]).is_some());
        // Nothing should have landed on disk.
        assert!(cache.disk_find_exact_key(&[1, 2, 3]).is_none());
        assert!(cache.disk_find_exact_key(&[4, 5, 6]).is_none());
        assert!(cache.disk_find_exact_key(&[7, 8, 9]).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watermark_spills_to_disk_before_hard_max_and_default_zero_is_unchanged() {
        // Watermark enabled: spill LRU RAM slots to disk when total_bytes reaches
        // watermark, before the hard max_bytes limit is hit.
        let dir = temp_dir("watermark-spill");
        let store = DiskTierStore::open(DiskTierConfig {
            dir: dir.clone(),
            max_bytes: 1024 * 1024,
        })
        .unwrap();
        let mut cache = PrefixCache {
            slots: Vec::new(),
            max_slots: 10,
            max_bytes: 1024 * 1024,
            watermark_bytes: 250,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(1024 * 1024),
            disk_tier: Some(store),
            disk_index: Vec::new(),
        };

        cache.store_after_reset(disk_slot(
            &[1, 2, 3],
            sample_prefix_snapshot(&[1, 2, 3]),
            vec![0.1],
        ));
        assert_eq!(cache.total_bytes, 100);
        assert_eq!(cache.slots.len(), 1);

        cache.store_after_reset(disk_slot(
            &[4, 5, 6],
            sample_prefix_snapshot(&[4, 5, 6]),
            vec![0.2],
        ));
        assert_eq!(cache.total_bytes, 200);
        assert_eq!(cache.slots.len(), 2);

        // Third insert pushes total to 300 >= watermark (250): proactive spill
        // must evict LRU slots to disk until RAM drops below watermark, without
        // hitting the hard max_bytes limit (1024*1024).
        cache.store_after_reset(disk_slot(
            &[7, 8, 9],
            sample_prefix_snapshot(&[7, 8, 9]),
            vec![0.3],
        ));
        assert!(
            cache.total_bytes < cache.watermark_bytes,
            "ram bytes {} should be below watermark {}",
            cache.total_bytes,
            cache.watermark_bytes
        );
        // Only the oldest LRU slot needed to spill to get below watermark (300 -> 200).
        assert_eq!(cache.total_bytes, 200);
        assert_eq!(cache.slots.len(), 2);
        assert!(cache.find_exact_idx(&[1, 2, 3]).is_none());
        assert!(cache.find_exact_idx(&[4, 5, 6]).is_some());
        assert!(cache.find_exact_idx(&[7, 8, 9]).is_some());
        assert!(cache.disk_find_exact_key(&[1, 2, 3]).is_some());
        assert!(cache.disk_find_exact_key(&[4, 5, 6]).is_none());
        assert!(cache.disk_find_exact_key(&[7, 8, 9]).is_none());

        let _ = std::fs::remove_dir_all(&dir);

        // Watermark pct 0 (default): no proactive spill, behavior unchanged.
        let dir2 = temp_dir("watermark-default");
        let store2 = DiskTierStore::open(DiskTierConfig {
            dir: dir2.clone(),
            max_bytes: 1024 * 1024,
        })
        .unwrap();
        let mut no_watermark = PrefixCache {
            slots: Vec::new(),
            max_slots: 10,
            max_bytes: 1024 * 1024,
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy: PrefixCachePolicy::Exact,
            radix: RadixPrefixIndex::new(1024 * 1024),
            disk_tier: Some(store2),
            disk_index: Vec::new(),
        };

        no_watermark.store_after_reset(disk_slot(
            &[1, 2, 3],
            sample_prefix_snapshot(&[1, 2, 3]),
            vec![0.1],
        ));
        no_watermark.store_after_reset(disk_slot(
            &[4, 5, 6],
            sample_prefix_snapshot(&[4, 5, 6]),
            vec![0.2],
        ));
        no_watermark.store_after_reset(disk_slot(
            &[7, 8, 9],
            sample_prefix_snapshot(&[7, 8, 9]),
            vec![0.3],
        ));
        assert_eq!(no_watermark.total_bytes, 300);
        assert_eq!(no_watermark.slots.len(), 3);
        assert!(no_watermark.find_exact_idx(&[1, 2, 3]).is_some());
        assert!(no_watermark.find_exact_idx(&[4, 5, 6]).is_some());
        assert!(no_watermark.find_exact_idx(&[7, 8, 9]).is_some());
        assert!(no_watermark.disk_find_exact_key(&[1, 2, 3]).is_none());
        assert!(no_watermark.disk_find_exact_key(&[4, 5, 6]).is_none());
        assert!(no_watermark.disk_find_exact_key(&[7, 8, 9]).is_none());

        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn disk_entry_roundtrip_and_rejects_corruption() {
        let snap = sample_prefix_snapshot(&[1, 2, 3]);
        let blob = encode_disk_entry(&[0.5, -1.0], &snap).expect("encode");
        let (logits, restored) = decode_disk_entry(&blob).expect("decode");
        assert_eq!(logits, vec![0.5, -1.0]);
        assert_eq!(
            restored.downcast_ref::<PrefixSnapshot>().unwrap().history,
            vec![1, 2, 3]
        );

        // Truncated and empty blobs are rejected.
        assert!(decode_disk_entry(&blob[..blob.len() - 1]).is_none());
        assert!(decode_disk_entry(&[]).is_none());
        // A corrupt logits-length header must not over-allocate or panic.
        let mut bad = blob.clone();
        bad[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_disk_entry(&bad).is_none());
    }

    // --- RX2: radix sub-prefix policy -------------------------------------

    fn policy_cache(policy: PrefixCachePolicy) -> PrefixCache {
        PrefixCache {
            slots: Vec::new(),
            max_slots: 4,
            max_bytes: 1024 * 1024,
            watermark_bytes: 0,
            total_bytes: 0,
            clock: 0,
            policy,
            radix: RadixPrefixIndex::new(1024 * 1024),
            disk_tier: None,
            disk_index: Vec::new(),
        }
    }

    /// Deterministic logits derived from the full token sequence seen so far, so
    /// a restore+continue path and a cold prefill of the same sequence must
    /// agree bit-for-bit (greedy parity oracle).
    fn echo_logits(ids: &[u32]) -> Vec<f32> {
        let mut logits = vec![-1.0f32; 8];
        let sum: u64 = ids.iter().map(|&t| u64::from(t)).sum();
        logits[(sum % 8) as usize] = 1.0;
        logits
    }

    #[derive(Clone, Default)]
    struct EchoState {
        ids: Vec<u32>,
        logits: Vec<f32>,
    }

    /// CPU-only engine with portable KV snapshots: exercises the real
    /// `prefill_with_cache` hit paths without touching the GPU.
    #[derive(Default)]
    struct SnapshotEchoEngine {
        state: EchoState,
    }

    impl LmEngine for SnapshotEchoEngine {
        fn reset(&mut self) {
            self.state = EchoState::default();
        }
        fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            self.state.ids = ids.to_vec();
            self.state.logits = echo_logits(ids);
            Ok(self.state.logits.clone())
        }
        fn prefill_continue(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            self.state.ids.extend_from_slice(ids);
            self.state.logits = echo_logits(&self.state.ids);
            Ok(self.state.logits.clone())
        }
        fn decode(&mut self, id: u32) -> anyhow::Result<Vec<f32>> {
            self.state.ids.push(id);
            self.state.logits = echo_logits(&self.state.ids);
            Ok(self.state.logits.clone())
        }
        fn vocab(&self) -> usize {
            8
        }
        fn max_context(&self) -> usize {
            4096
        }
        fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
            Some(Box::new(self.state.clone()))
        }
        fn prefix_snapshot_bytes(&self, _snap: &dyn std::any::Any) -> usize {
            64
        }
        fn prefix_snapshot_has_kv(&self, _snap: &dyn std::any::Any) -> bool {
            true
        }
        fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> anyhow::Result<()> {
            self.state = snap
                .downcast_ref::<EchoState>()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("unexpected snapshot type"))?;
            Ok(())
        }
    }

    #[test]
    fn radix_policy_reuses_block_aligned_prefix_with_greedy_parity() {
        let sys: Vec<u32> = (1..=128).collect();
        let prompt_a: Vec<u32> = [sys.clone(), (200..264u32).collect::<Vec<u32>>()].concat();
        let prompt_b: Vec<u32> = [sys.clone(), (300..364u32).collect::<Vec<u32>>()].concat();

        // Oracle: cold prefill with the cache off.
        let mut oracle = SnapshotEchoEngine::default();
        let mut off = policy_cache(PrefixCachePolicy::Off);
        let (oracle_a, cached_off) =
            prefill_with_cache(&mut oracle, &prompt_a, None, None, &mut off).unwrap();
        let (oracle_b, _) =
            prefill_with_cache(&mut oracle, &prompt_b, None, None, &mut off).unwrap();
        assert_eq!(cached_off, 0);

        // Radix: store `sys` first, then both divergent agents must hit the
        // shared 128-token sub-prefix and prefill only their own delta.
        let mut cache = policy_cache(PrefixCachePolicy::Radix);
        let mut eng = SnapshotEchoEngine::default();
        prefill_with_cache(&mut eng, &sys, None, None, &mut cache).unwrap();
        assert_eq!(cache.radix.len(), 1);

        let (logits_a, cached_a) =
            prefill_with_cache(&mut eng, &prompt_a, None, None, &mut cache).unwrap();
        assert_eq!(cached_a, 128);
        assert_eq!(logits_a, oracle_a);

        let (logits_b, cached_b) =
            prefill_with_cache(&mut eng, &prompt_b, None, None, &mut cache).unwrap();
        assert_eq!(cached_b, 128);
        assert_eq!(logits_b, oracle_b);

        // Greedy parity: the Exact policy must produce the same logits through
        // the LRU extend-hit path.
        let mut exact = policy_cache(PrefixCachePolicy::Exact);
        let mut eng_exact = SnapshotEchoEngine::default();
        prefill_with_cache(&mut eng_exact, &sys, None, None, &mut exact).unwrap();
        let (l_a, _) =
            prefill_with_cache(&mut eng_exact, &prompt_a, None, None, &mut exact).unwrap();
        let (l_b, _) =
            prefill_with_cache(&mut eng_exact, &prompt_b, None, None, &mut exact).unwrap();
        assert_eq!(l_a, oracle_a);
        assert_eq!(l_b, oracle_b);
    }

    #[test]
    fn radix_index_is_only_maintained_under_radix_policy() {
        let ids: Vec<u32> = (1..=128).collect();
        let divergent: Vec<u32> = [ids.clone(), (200..264u32).collect::<Vec<u32>>()].concat();

        let mut exact = policy_cache(PrefixCachePolicy::Exact);
        exact.store_after_reset(dummy_slot(&ids, 64, true));
        assert!(exact.radix.is_empty());

        let mut radix = policy_cache(PrefixCachePolicy::Radix);
        radix.store_after_reset(dummy_slot(&ids, 64, true));
        assert_eq!(radix.radix.len(), 1);
        assert_eq!(radix.radix.longest_match(&ids).0, 128);
        // A divergent prompt sharing the 128-token prefix still matches it.
        assert_eq!(radix.radix.longest_match(&divergent).0, 128);
        // An unrelated prompt matches nothing.
        assert_eq!(
            radix
                .radix
                .longest_match(&(300..428u32).collect::<Vec<u32>>())
                .0,
            0
        );

        // clear() must drop the tree as well (stale KV after reset).
        radix.clear();
        assert!(radix.radix.is_empty());
        assert!(radix.slots.is_empty());
    }

    #[test]
    fn shared_page_restore_matches_host_copy() {
        use gpu::paged_kv::{PageAllocator, SequencePageTable, SharedPrefixPageStore};

        let prefix: Vec<u32> = (1..=128).collect();
        let next_turn: Vec<u32> = prefix.iter().copied().chain(500..520).collect();

        // Host-copy restore oracle.
        let mut host_cache = policy_cache(PrefixCachePolicy::Exact);
        let mut eng_host = SnapshotEchoEngine::default();
        prefill_with_cache(&mut eng_host, &prefix, None, None, &mut host_cache).unwrap();
        let (logits_host, cached_host) =
            prefill_with_cache(&mut eng_host, &next_turn, None, None, &mut host_cache).unwrap();

        // Shared-page restore: forks the exact full-page prefix and prefills only the delta.
        let mut alloc = PageAllocator::new(16);
        let mut page_store = SharedPrefixPageStore::new();
        let mut turn1_tbl = SequencePageTable::new();
        turn1_tbl.ensure_tokens(&mut alloc, prefix.len()).unwrap();
        page_store
            .cache_prefix(&mut alloc, prefix.clone(), &turn1_tbl)
            .unwrap();
        turn1_tbl.release_all(&mut alloc);

        let (matched, mut turn2_tbl) = page_store
            .restore_prefix(&mut alloc, &next_turn)
            .unwrap()
            .expect("shared page hit");
        assert_eq!(matched, cached_host);
        let mut eng_shared = SnapshotEchoEngine::default();
        let _ = eng_shared.prefill(&next_turn[..matched]).unwrap();
        let logits_shared = eng_shared.prefill_continue(&next_turn[matched..]).unwrap();
        assert_eq!(logits_shared, logits_host);

        turn2_tbl.release_all(&mut alloc);
        page_store.clear(&mut alloc);
        assert_eq!(alloc.used_pages(), 0);
    }
}
