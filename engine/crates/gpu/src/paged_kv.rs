//! Paged KV Cache (`PAGE_TOKENS = 64`) for dynamic context limits (`1M`-ready)
//! and zero-copy prefix sharing across concurrent agent slots.
//!
//! Each logical page covers `64` consecutive tokens — an exact multiple of the
//! QSA indexer compression ratio (`64 = 16 * 4`). Memory is capped by a runtime
//! budget (`LLMH_KV_BUDGET_MB`, default `8192` MB) and derived from
//! `model.max_position_embeddings` rather than a hardcoded constant.

use std::collections::VecDeque;

use anyhow::{Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineKey, Recorder};

use crate::arena::{Arena, BufView};
use crate::k_attn::QSA_HEAD_DIM;

/// Logical/physical page size in tokens (`64 = 16 * indexer_ratio(4)`).
pub const PAGE_TOKENS: usize = 64;

/// Default GPU KV + indexer memory budget in MiB when `LLMH_KV_BUDGET_MB` is unset.
pub const DEFAULT_KV_BUDGET_MB: usize = 8192;

/// Exact per-token bytes for Qwen4-35B-A3B QSA layers (BF16 K+V + F32 raw + pooled).
pub const fn qwen4_kv_bytes_per_token(
    num_qsa_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_dim: usize,
    idx_ratio: usize,
) -> usize {
    let kv_bf16 = 2 * kv_heads * head_dim * 2; // K + V in BF16
    let idx_raw = idx_dim * 4; // F32 raw key
    let idx_pooled = (idx_dim * (4 + 2)) / idx_ratio; // F32 + BF16 pooled key per ratio tokens
    num_qsa_layers * (kv_bf16 + idx_raw + idx_pooled)
}

/// Exact per-token bytes for Qwen4-35B-A3B QSA layers com KV em int8 por grupo de 32
/// (`LLMH_KV_DTYPE=int8`): K+V em `int8` (1 B/valor) + 1 expoente por grupo de 32.
/// O indexer QSA permanece como no caminho BF16 (F32 raw + BF16 pooled).
pub const fn qwen4_kv_int8_bytes_per_token(
    num_qsa_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_dim: usize,
    idx_ratio: usize,
) -> usize {
    let kv_groups = head_dim / crate::kv_quant::KV_INT8_GROUP;
    let kv_i8 = 2 * kv_heads * head_dim + 2 * kv_heads * kv_groups; // K + V int8 + expoentes
    let idx_raw = idx_dim * 4; // F32 raw key
    let idx_pooled = (idx_dim * (4 + 2)) / idx_ratio; // F32 + BF16 pooled key per ratio tokens
    num_qsa_layers * (kv_i8 + idx_raw + idx_pooled)
}

/// Derive the effective context limit at runtime from the model's declared
/// `max_position_embeddings`, the memory budget, and an optional user override.
///
/// Always rounds down to a multiple of [`PAGE_TOKENS`].
pub fn effective_kv_cap(
    model_max_pos: usize,
    bytes_per_token: usize,
    budget_bytes: usize,
    env_cap: Option<usize>,
) -> usize {
    let safe_bpt = bytes_per_token.max(1);
    let budget_cap = budget_bytes / safe_bpt;
    let raw = model_max_pos.min(budget_cap);
    let bounded = match env_cap {
        Some(limit) if limit > 0 => raw.min(limit),
        _ => raw,
    };
    (bounded / PAGE_TOKENS) * PAGE_TOKENS
}

/// Read `LLMH_KV_BUDGET_MB` (or default [`DEFAULT_KV_BUDGET_MB`]) in bytes.
pub fn kv_budget_bytes_from_env() -> usize {
    let mb = std::env::var("LLMH_KV_BUDGET_MB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v >= 128)
        .unwrap_or(DEFAULT_KV_BUDGET_MB);
    mb * 1024 * 1024
}

/// What stays free for macOS and other apps (`LLMH_BATCH_MEM_RESERVE_MB`).
pub const DEFAULT_KV_RESERVE_MB: u64 = 12288;
/// Share of the remaining memory the KV budget uses (`LLMH_BATCH_BUDGET_SAFETY`).
pub const DEFAULT_KV_SAFETY: f64 = 0.80;

/// The one KV budget in bytes, by the batch pool's rule applied to the whole of it:
/// keep the reserve free, use `safety` of the rest and take the weights out. An
/// explicit `LLMH_KV_GLOBAL_BUDGET_MB` replaces that, but never eats the reserve.
pub fn global_kv_budget_bytes(
    detected_bytes: u64,
    weights_bytes: u64,
    reserve_mb: Option<u64>,
    safety: Option<f64>,
    explicit_mb: Option<u64>,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    let reserve = reserve_mb.unwrap_or(DEFAULT_KV_RESERVE_MB);
    let free = detected_bytes.saturating_sub(reserve.saturating_mul(MIB));
    if let Some(mb) = explicit_mb {
        return mb.saturating_mul(MIB).min(free) as usize;
    }
    let safety = safety.unwrap_or(DEFAULT_KV_SAFETY).clamp(0.5, 0.95);
    ((free as f64 * safety) as u64).saturating_sub(weights_bytes) as usize
}

/// [`global_kv_budget_bytes`] with its three settings read from the environment.
pub fn global_kv_budget_bytes_from_env(detected_bytes: u64, weights_bytes: u64) -> usize {
    fn read<T: std::str::FromStr>(name: &str) -> Option<T> {
        std::env::var(name).ok()?.trim().parse().ok()
    }
    global_kv_budget_bytes(
        detected_bytes,
        weights_bytes,
        read("LLMH_BATCH_MEM_RESERVE_MB"),
        read("LLMH_BATCH_BUDGET_SAFETY"),
        read("LLMH_KV_GLOBAL_BUDGET_MB"),
    )
}

/// Accounting for the one KV budget: the trunk KV is taken up front and the batch
/// takes pages from what is left.
#[derive(Debug)]
pub struct KvBudget {
    total_bytes: usize,
    trunk_bytes: usize,
    page_bytes: usize,
    used_pages: usize,
}

impl KvBudget {
    /// Fails when the trunk KV alone does not fit.
    pub fn new(total_bytes: usize, trunk_bytes: usize, page_bytes: usize) -> Result<Self> {
        ensure!(page_bytes > 0, "KvBudget: page_bytes must be > 0");
        ensure!(
            trunk_bytes <= total_bytes,
            "KvBudget: trunk KV ({trunk_bytes} B) exceeds the budget ({total_bytes} B)"
        );
        Ok(Self {
            total_bytes,
            trunk_bytes,
            page_bytes,
            used_pages: 0,
        })
    }

    pub fn free_pages(&self) -> usize {
        (self.total_bytes - self.trunk_bytes) / self.page_bytes - self.used_pages
    }

    /// Takes `pages` when they all fit; takes nothing otherwise.
    pub fn try_take(&mut self, pages: usize) -> bool {
        let fits = pages <= self.free_pages();
        if fits {
            self.used_pages += pages;
        }
        fits
    }

    pub fn release(&mut self, pages: usize) {
        self.used_pages = self.used_pages.saturating_sub(pages);
    }

    /// Trunk KV plus the pages taken.
    pub fn used_bytes(&self) -> usize {
        self.trunk_bytes + self.used_pages * self.page_bytes
    }
}

/// Pure parser for the `LLMH_KV_ONDEMAND` toggle: accepts `1`, `true`, `on`
/// (case-insensitive, whitespace-trimmed); everything else is off.
pub fn parse_kv_ondemand(raw: Option<&str>) -> bool {
    parse_paged_kv_read(raw)
}

/// Read `LLMH_KV_ONDEMAND=1` feature flag (default off). When enabled, the
/// batch pool skips allocating the contiguous `slots x cap` KV buffers and
/// serves attention directly from on-demand 64-token physical pages.
pub fn kv_ondemand_enabled() -> bool {
    parse_kv_ondemand(std::env::var("LLMH_KV_ONDEMAND").ok().as_deref())
}

/// Pure parser for the `LLMH_PREFIX_PAGES` toggle.
pub fn parse_prefix_pages(raw: Option<&str>) -> bool {
    parse_paged_kv_read(raw)
}

/// Read `LLMH_PREFIX_PAGES=1` feature flag (requires `LLMH_KV_ONDEMAND=1`).
pub fn prefix_pages_enabled() -> bool {
    kv_ondemand_enabled() && parse_prefix_pages(std::env::var("LLMH_PREFIX_PAGES").ok().as_deref())
}

/// Read `LLMH_PAGED_KV=1` feature flag (implied by `LLMH_KV_ONDEMAND=1`).
pub fn paged_kv_enabled() -> bool {
    kv_ondemand_enabled()
        || std::env::var("LLMH_PAGED_KV").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Pure parser for the `LLMH_PAGED_KV_READ` toggle: accepts `1`, `true`, `on`
/// (case-insensitive, whitespace-trimmed); everything else is off.
pub fn parse_paged_kv_read(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Read `LLMH_PAGED_KV_READ=1` feature flag (default off; implied by `LLMH_KV_ONDEMAND=1`).
pub fn paged_kv_read_enabled() -> bool {
    kv_ondemand_enabled()
        || parse_paged_kv_read(std::env::var("LLMH_PAGED_KV_READ").ok().as_deref())
}

/// Read `LLMH_PAGED_KV_COLD_DIR`: opt-in directory for the file-backed cold tier.
/// Empty/whitespace-only values are treated as unset (default RAM-only behavior).
pub fn paged_kv_cold_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var("LLMH_PAGED_KV_COLD_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

/// Simple file-backed cold tier for evicted physical KV pages (audit #2.1).
///
/// One file per spilled page — `page_{layer_idx}_{key_hash:016x}.bin` holding the raw
/// concatenation `[k_page_bytes, v_page_bytes]` of the BF16 physical page. Spills are
/// written atomically (tmp file + rename) so a crash never leaves a half-written page.
pub struct PagedKvColdTier {
    root: std::path::PathBuf,
}

impl PagedKvColdTier {
    pub fn new(root: impl Into<std::path::PathBuf>) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn page_path(&self, layer_idx: usize, key_hash: u64) -> std::path::PathBuf {
        self.root
            .join(format!("page_{layer_idx}_{key_hash:016x}.bin"))
    }

    /// Pure-CPU primitive: write raw `[k_bytes, v_bytes]` atomically to the page file.
    /// Returns the total bytes written (`2 * page_bytes`). No Metal device involved.
    pub fn spill_bytes(
        &self,
        layer_idx: usize,
        key_hash: u64,
        k_bytes: &[u8],
        v_bytes: &[u8],
    ) -> Result<usize> {
        ensure!(
            k_bytes.len() == v_bytes.len(),
            "paged_kv cold tier: K page ({} B) != V page ({} B)",
            k_bytes.len(),
            v_bytes.len()
        );
        let page_bytes = k_bytes.len();
        let path = self.page_path(layer_idx, key_hash);
        let tmp = self.root.join(format!(
            ".page_{layer_idx}_{key_hash:016x}.bin.tmp-{}",
            std::process::id()
        ));
        let write = || -> Result<()> {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(k_bytes)?;
            f.write_all(v_bytes)?;
            f.flush()?;
            Ok(())
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(2 * page_bytes)
    }

    /// Pure-CPU primitive: read the page file back, splitting into the K and V halves.
    /// Returns `Ok(None)` when the key is absent and `Err` on a wrong-length file.
    pub fn restore_bytes(
        &self,
        layer_idx: usize,
        key_hash: u64,
        expected_page_bytes: usize,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        let path = self.page_path(layer_idx, key_hash);
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&path)?;
        ensure!(
            bytes.len() == 2 * expected_page_bytes,
            "paged_kv cold tier: {} has {} bytes, expected {}",
            path.display(),
            bytes.len(),
            2 * expected_page_bytes
        );
        Ok(Some((
            bytes[..expected_page_bytes].to_vec(),
            bytes[expected_page_bytes..].to_vec(),
        )))
    }

    /// Spill the physical page `phys_page` of `layer` (raw BF16 bytes) to disk under
    /// `key_hash`. Returns the total bytes written (`2 * page_bytes`).
    pub fn spill_page(
        &self,
        layer: &PagedKvLayer,
        layer_idx: usize,
        phys_page: PageId,
        key_hash: u64,
    ) -> Result<usize> {
        let page_bytes = PAGE_TOKENS * layer.kv_heads * layer.head_dim * 2;
        let k_all = layer.k_pages.as_bytes();
        let v_all = layer.v_pages.as_bytes();
        let start = phys_page as usize * page_bytes;
        ensure!(
            start + page_bytes <= k_all.len() && start + page_bytes <= v_all.len(),
            "paged_kv cold tier: physical page {phys_page} out of range (layer {layer_idx})"
        );
        self.spill_bytes(
            layer_idx,
            key_hash,
            &k_all[start..start + page_bytes],
            &v_all[start..start + page_bytes],
        )
    }

    /// Restore the page stored under `key_hash` into physical page `dst_phys_page` of
    /// `layer`, byte-identical. Returns `Ok(false)` when the key is absent on disk.
    pub fn restore_page(
        &self,
        layer: &mut PagedKvLayer,
        layer_idx: usize,
        dst_phys_page: PageId,
        key_hash: u64,
    ) -> Result<bool> {
        let page_bytes = PAGE_TOKENS * layer.kv_heads * layer.head_dim * 2;
        let Some((k, v)) = self.restore_bytes(layer_idx, key_hash, page_bytes)? else {
            return Ok(false);
        };
        let start = dst_phys_page as usize * page_bytes;
        ensure!(
            start + page_bytes <= layer.k_pages.len_bytes()
                && start + page_bytes <= layer.v_pages.len_bytes(),
            "paged_kv cold tier: dst physical page {dst_phys_page} out of range (layer {layer_idx})"
        );
        layer.k_pages.as_bytes_mut()[start..start + page_bytes].copy_from_slice(&k);
        layer.v_pages.as_bytes_mut()[start..start + page_bytes].copy_from_slice(&v);
        Ok(true)
    }

    /// Delete the page file for `(layer_idx, key_hash)`; returns `false` when absent.
    pub fn remove_page(&self, layer_idx: usize, key_hash: u64) -> Result<bool> {
        match std::fs::remove_file(self.page_path(layer_idx, key_hash)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

/// Physical page identifier inside a [`PagedKvPool`].
pub type PageId = u32;

/// O(1) free-list allocator with reference counting for zero-copy prefix sharing.
#[derive(Debug, Clone)]
pub struct PageAllocator {
    max_pages: usize,
    refcounts: Vec<u32>,
    free_list: VecDeque<PageId>,
    used_pages: usize,
}

impl PageAllocator {
    pub fn new(max_pages: usize) -> Self {
        let mut free_list = VecDeque::with_capacity(max_pages);
        for id in 0..max_pages {
            free_list.push_back(id as PageId);
        }
        Self {
            max_pages,
            refcounts: vec![0; max_pages],
            free_list,
            used_pages: 0,
        }
    }

    pub fn max_pages(&self) -> usize {
        self.max_pages
    }

    pub fn used_pages(&self) -> usize {
        self.used_pages
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn refcount(&self, page: PageId) -> u32 {
        self.refcounts.get(page as usize).copied().unwrap_or(0)
    }

    /// Allocate a fresh physical page with `refcount = 1`.
    pub fn alloc(&mut self) -> Result<PageId> {
        let Some(page) = self.free_list.pop_front() else {
            anyhow::bail!(
                "paged_kv: out of physical pages ({} / {} in use)",
                self.used_pages,
                self.max_pages
            );
        };
        let slot = &mut self.refcounts[page as usize];
        debug_assert_eq!(*slot, 0);
        *slot = 1;
        self.used_pages += 1;
        Ok(page)
    }

    /// Increment reference count for zero-copy sharing across sequences.
    pub fn retain(&mut self, page: PageId) -> Result<()> {
        let idx = page as usize;
        ensure!(
            idx < self.max_pages,
            "paged_kv: page {page} out of range {}",
            self.max_pages
        );
        let slot = &mut self.refcounts[idx];
        ensure!(*slot > 0, "paged_kv: cannot retain free page {page}");
        *slot = slot.checked_add(1).expect("page refcount overflow");
        Ok(())
    }

    /// Decrement reference count; returns `true` if the page was returned to the free list.
    pub fn release(&mut self, page: PageId) -> bool {
        let idx = page as usize;
        if idx >= self.max_pages || self.refcounts[idx] == 0 {
            return false;
        }
        self.refcounts[idx] -= 1;
        if self.refcounts[idx] == 0 {
            self.used_pages -= 1;
            self.free_list.push_back(page);
            return true;
        }
        false
    }
}

/// Logical-to-physical page table for a single sequence.
#[derive(Debug, Clone, Default)]
pub struct SequencePageTable {
    pages: Vec<PageId>,
    tokens: usize,
}

impl SequencePageTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn pages(&self) -> &[PageId] {
        &self.pages
    }

    pub fn physical_page(&self, logical_page: usize) -> Option<PageId> {
        self.pages.get(logical_page).copied()
    }

    /// Ensure enough physical pages are allocated to hold `total_tokens`.
    pub fn ensure_tokens(&mut self, alloc: &mut PageAllocator, total_tokens: usize) -> Result<()> {
        let needed = total_tokens.div_ceil(PAGE_TOKENS);
        while self.pages.len() < needed {
            let page = alloc.alloc()?;
            self.pages.push(page);
        }
        self.tokens = total_tokens;
        Ok(())
    }

    /// Zero-copy fork of all complete prefix pages covering `prefix_tokens`.
    /// Only full `PAGE_TOKENS` pages are retained so tail writes never mutate a shared page.
    pub fn fork_prefix(&self, alloc: &mut PageAllocator, prefix_tokens: usize) -> Result<Self> {
        let clamped = prefix_tokens.min(self.tokens);
        let full_pages = clamped / PAGE_TOKENS;
        let mut forked = Vec::with_capacity(full_pages);
        for &p in &self.pages[..full_pages] {
            alloc.retain(p)?;
            forked.push(p);
        }
        Ok(Self {
            pages: forked,
            tokens: full_pages * PAGE_TOKENS,
        })
    }

    /// Copy-on-write check: if `logical_page` is shared (`refcount > 1`), allocates a
    /// private replacement page and returns `Some((old_page, new_page))` so the caller
    /// can copy its contents on the GPU. Returns `None` if already exclusively owned.
    pub fn cow_if_shared(
        &mut self,
        alloc: &mut PageAllocator,
        logical_page: usize,
    ) -> Result<Option<(PageId, PageId)>> {
        ensure!(
            logical_page < self.pages.len(),
            "paged_kv: logical page {logical_page} out of range"
        );
        let old = self.pages[logical_page];
        if alloc.refcount(old) <= 1 {
            return Ok(None);
        }
        let fresh = alloc.alloc()?;
        alloc.release(old);
        self.pages[logical_page] = fresh;
        Ok(Some((old, fresh)))
    }

    /// Truncate sequence length to `new_tokens`, releasing any trailing unused pages.
    pub fn truncate(&mut self, alloc: &mut PageAllocator, new_tokens: usize) {
        if new_tokens >= self.tokens {
            return;
        }
        let keep_pages = new_tokens.div_ceil(PAGE_TOKENS);
        while self.pages.len() > keep_pages {
            if let Some(page) = self.pages.pop() {
                alloc.release(page);
            }
        }
        self.tokens = new_tokens;
    }

    /// Release every physical page held by this sequence.
    pub fn release_all(&mut self, alloc: &mut PageAllocator) {
        for page in self.pages.drain(..) {
            alloc.release(page);
        }
        self.tokens = 0;
    }
}

struct CachedPrefixEntry {
    prompt_ids: Vec<u32>,
    table: SequencePageTable,
    last_used: u64,
}

/// RAM-only shared-page prefix cache (LH-I001-S03): retains complete
/// `PAGE_TOKENS`-aligned pages via `PageAllocator` refcounts so subsequent
/// turns fork them zero-copy instead of restoring a host copy, and evicts LRU
/// entries before any active slot is preempted.
#[derive(Default)]
pub struct SharedPrefixPageStore {
    entries: Vec<CachedPrefixEntry>,
    clock: u64,
}

impl SharedPrefixPageStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn cached_pages(&self) -> usize {
        self.entries.iter().map(|e| e.table.num_pages()).sum()
    }

    fn bump(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// Fork all complete `PAGE_TOKENS` pages of `src` into the cache under
    /// `prompt_ids`. Returns the number of cached pages retained.
    pub fn cache_prefix(
        &mut self,
        alloc: &mut PageAllocator,
        prompt_ids: Vec<u32>,
        src: &SequencePageTable,
    ) -> Result<usize> {
        let prefix_len = (prompt_ids.len().min(src.tokens()) / PAGE_TOKENS) * PAGE_TOKENS;
        if prefix_len == 0 {
            return Ok(0);
        }
        let forked = src.fork_prefix(alloc, prefix_len)?;
        let pages = forked.num_pages();
        let trimmed = prompt_ids[..prefix_len].to_vec();
        let stamp = self.bump();
        if let Some(existing) = self.entries.iter_mut().find(|e| e.prompt_ids == trimmed) {
            existing.table.release_all(alloc);
            existing.table = forked;
            existing.last_used = stamp;
        } else {
            self.entries.push(CachedPrefixEntry {
                prompt_ids: trimmed,
                table: forked,
                last_used: stamp,
            });
        }
        Ok(pages)
    }

    /// Fork the longest cached prefix matching `prompt_ids`. Returns
    /// `Some((matched_tokens, forked_table))` on hit, or `None` on miss.
    pub fn restore_prefix(
        &mut self,
        alloc: &mut PageAllocator,
        prompt_ids: &[u32],
    ) -> Result<Option<(usize, SequencePageTable)>> {
        let Some(best_idx) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| prompt_ids.starts_with(&e.prompt_ids))
            .max_by_key(|(_, e)| e.prompt_ids.len())
            .map(|(i, _)| i)
        else {
            return Ok(None);
        };
        let stamp = self.bump();
        let entry = &mut self.entries[best_idx];
        entry.last_used = stamp;
        let matched_len = entry.prompt_ids.len();
        let forked = entry.table.fork_prefix(alloc, entry.table.tokens())?;
        Ok(Some((matched_len, forked)))
    }

    /// Evict least-recently-used cached prefixes until `alloc.free_pages() >= needed_free`
    /// or the store is empty. Returns `(evicted_entries, freed_pages)`.
    pub fn evict_lru_for_pages(
        &mut self,
        alloc: &mut PageAllocator,
        needed_free: usize,
    ) -> (usize, usize) {
        let mut evicted = 0usize;
        let mut freed = 0usize;
        while alloc.free_pages() < needed_free && !self.entries.is_empty() {
            let Some(lru_idx) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let mut entry = self.entries.swap_remove(lru_idx);
            let before = alloc.free_pages();
            entry.table.release_all(alloc);
            freed += alloc.free_pages().saturating_sub(before);
            evicted += 1;
        }
        (evicted, freed)
    }

    /// Release every cached prefix entry and its retained page references.
    pub fn clear(&mut self, alloc: &mut PageAllocator) {
        for mut entry in self.entries.drain(..) {
            entry.table.release_all(alloc);
        }
    }
}

/// Embedded MSL kernel source for paged KV append and attention.
pub const PAGED_KV_KERNEL_SOURCE: &str = include_str!("../kernels/paged_kv.metal");

pub const KERNEL_PAGED_KV_APPEND: &str = "k_paged_kv_append";
pub const KERNEL_PAGED_KV_APPEND_BATCHED: &str = "k_paged_kv_append_batched";
pub const KERNEL_PAGED_SDPA_VECTOR: &str = "k_paged_sdpa_vector";
pub const KERNEL_PAGED_COPY_PAGE: &str = "k_paged_copy_page";

/// Arguments for [`PagedKvLayer::append_batched`].
pub struct BatchedAppendArgs<'a> {
    pub k_in: &'a BufView,
    pub v_in: &'a BufView,
    pub page_tables: &'a BufView,
    pub slot_ids: &'a BufView,
    pub positions: &'a BufView,
    pub rows: usize,
    pub pages_per: usize,
}

/// Contiguous Metal-backed physical page pool for a single QSA layer's K and V.
///
/// Layout per buffer: `[max_pages, PAGE_TOKENS, kv_heads, head_dim]` packed BF16 pairs (`u32`).
pub struct PagedKvLayer {
    pub max_pages: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub k_pages: BufView,
    pub v_pages: BufView,
}

impl PagedKvLayer {
    pub fn new(
        arena: &mut Arena,
        max_pages: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        ensure!(
            max_pages > 0 && kv_heads > 0 && head_dim % 2 == 0,
            "paged_kv: invalid geometry"
        );
        let words = max_pages * PAGE_TOKENS * kv_heads * (head_dim / 2);
        Ok(Self {
            max_pages,
            kv_heads,
            head_dim,
            k_pages: arena.alloc_f32(words)?,
            v_pages: arena.alloc_f32(words)?,
        })
    }

    pub fn byte_size(&self) -> usize {
        (self.k_pages.elements() + self.v_pages.elements()) * 4
    }

    /// Upload a sequence's logical-to-physical page table into a reusable GPU `u32` buffer.
    pub fn upload_page_table(dst: &mut BufView, table: &SequencePageTable) -> Result<()> {
        let pages = table.pages();
        ensure!(
            dst.elements() >= pages.len(),
            "paged_kv: page table buffer too small"
        );
        let bytes = dst.as_bytes_mut();
        for (i, &p) in pages.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        Ok(())
    }

    /// Dispatch `k_paged_copy_page` for copy-on-write page cloning.
    pub fn copy_page(
        &self,
        rec: &mut Recorder<'_>,
        src_page: PageId,
        dst_page: PageId,
    ) -> Result<()> {
        let words_per_page = PAGE_TOKENS * self.kv_heads * (self.head_dim / 2);
        let groups = words_per_page.div_ceil(256);
        rec.dispatch(
            &PipelineKey::new(KERNEL_PAGED_COPY_PAGE),
            &[
                (self.k_pages.buffer(), self.k_pages.offset()),
                (self.v_pages.buffer(), self.v_pages.offset()),
            ],
            &[src_page, dst_page, words_per_page as u32],
            2,
            DispatchShape::linear(groups, 256),
        )
    }

    /// Append `rows` new K/V tokens starting at logical position `pos0`.
    pub fn append(
        &self,
        rec: &mut Recorder<'_>,
        k_in: &BufView,
        v_in: &BufView,
        page_table: &BufView,
        pos0: usize,
        rows: usize,
    ) -> Result<()> {
        let width_pairs = self.kv_heads * (self.head_dim / 2);
        let total = rows * width_pairs;
        let groups = total.div_ceil(256);
        rec.dispatch(
            &PipelineKey::new(KERNEL_PAGED_KV_APPEND),
            &[
                (k_in.buffer(), k_in.offset()),
                (v_in.buffer(), v_in.offset()),
                (self.k_pages.buffer(), self.k_pages.offset()),
                (self.v_pages.buffer(), self.v_pages.offset()),
                (page_table.buffer(), page_table.offset()),
            ],
            &[
                pos0 as u32,
                rows as u32,
                self.kv_heads as u32,
                self.head_dim as u32,
                PAGE_TOKENS as u32,
            ],
            5,
            DispatchShape::linear(groups, 256),
        )
    }

    /// Append 1 K/V row per `(slot_ids[r], positions[r])` in a single dispatch.
    pub fn append_batched(
        &self,
        rec: &mut Recorder<'_>,
        args: &BatchedAppendArgs<'_>,
    ) -> Result<()> {
        let width_pairs = self.kv_heads * (self.head_dim / 2);
        let total = args.rows * width_pairs;
        let groups = total.div_ceil(256);
        rec.dispatch(
            &PipelineKey::new(KERNEL_PAGED_KV_APPEND_BATCHED),
            &[
                (args.k_in.buffer(), args.k_in.offset()),
                (args.v_in.buffer(), args.v_in.offset()),
                (self.k_pages.buffer(), self.k_pages.offset()),
                (self.v_pages.buffer(), self.v_pages.offset()),
                (args.page_tables.buffer(), args.page_tables.offset()),
                (args.slot_ids.buffer(), args.slot_ids.offset()),
                (args.positions.buffer(), args.positions.offset()),
            ],
            &[
                args.rows as u32,
                self.kv_heads as u32,
                self.head_dim as u32,
                PAGE_TOKENS as u32,
                args.pages_per as u32,
            ],
            7,
            DispatchShape::linear(groups, 256),
        )
    }

    /// Single-token paged SDPA vector attention (`head_dim = 256`, `gqa = heads / kv_heads`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_vector(
        &self,
        rec: &mut Recorder<'_>,
        q: &BufView,
        out: &BufView,
        page_table: &BufView,
        heads: usize,
        kv_len: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            self.head_dim == QSA_HEAD_DIM,
            "paged_kv: sdpa_vector requires head_dim={QSA_HEAD_DIM}"
        );
        rec.dispatch(
            &PipelineKey::new(KERNEL_PAGED_SDPA_VECTOR),
            &[
                (q.buffer(), q.offset()),
                (self.k_pages.buffer(), self.k_pages.offset()),
                (self.v_pages.buffer(), self.v_pages.offset()),
                (page_table.buffer(), page_table.offset()),
                (out.buffer(), out.offset()),
            ],
            &[
                heads as u32,
                self.kv_heads as u32,
                kv_len as u32,
                PAGE_TOKENS as u32,
                scale.to_bits(),
            ],
            5,
            DispatchShape::linear(heads, 32),
        )
    }
}

/// Compile the paged KV Metal kernels into a `PipelineCache` helper for tests/runtime.
pub fn compile_source_into(ctx: &MetalContext) -> Result<backend::PipelineCache> {
    backend::PipelineCache::new(ctx, PAGED_KV_KERNEL_SOURCE)
}

/// Fonte MSL dos kernels int8 (`kernels/paged_kv_i8.metal`).
pub const PAGED_KV_I8_KERNEL_SOURCE: &str = include_str!("../kernels/paged_kv_i8.metal");

pub const KERNEL_PAGED_KV_APPEND_I8: &str = "k_paged_kv_append_i8";
pub const KERNEL_PAGED_SDPA_VECTOR_I8: &str = "k_paged_sdpa_vector_i8";

/// Fonte combinada (BF16 + int8) para compilar as duas trilhas num único pipeline cache.
pub fn compile_i8_source_into(ctx: &MetalContext) -> Result<backend::PipelineCache> {
    let source = format!("{PAGED_KV_KERNEL_SOURCE}\n{PAGED_KV_I8_KERNEL_SOURCE}");
    backend::PipelineCache::new(ctx, &source)
}

/// Reserva `bytes` bytes no arena como uma view opaca de bytes. O Metal não diferencia o
/// tipo do elemento (`device int8_t*` aponta para o mesmo storage que a view F32), então a
/// arena continua sendo a única fonte de buffers; só usamos os primeiros `bytes`.
fn alloc_byte_view(arena: &mut Arena, bytes: usize) -> Result<BufView> {
    let words = bytes.div_ceil(4);
    if words == 0 {
        return Ok(arena.alloc_f32(0)?);
    }
    arena.alloc_f32(words)
}

/// KV paginado em int8 por grupo de 32 ([`crate::kv_quant`]), ativado por `LLMH_KV_DTYPE=int8`.
///
/// Layout por buffer: `k_pages`/`v_pages` em `int8` com shape
/// `[max_pages, PAGE_TOKENS, kv_heads, head_dim]`, e `k_scales`/`v_scales` em `int8` com
/// shape `[max_pages, PAGE_TOKENS, kv_heads, head_dim / 32]` guardando o expoente assinado
/// `e` (`scale = exp2((float)e)`). Custo: `1 + 1/32` byte por valor contra `2` do BF16.
pub struct PagedKvInt8Layer {
    pub max_pages: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Grupos de 32 por vetor (`head_dim / KV_INT8_GROUP`).
    pub groups: usize,
    pub k_pages: BufView,
    pub v_pages: BufView,
    pub k_scales: BufView,
    pub v_scales: BufView,
}

impl PagedKvInt8Layer {
    pub fn new(
        arena: &mut Arena,
        max_pages: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        ensure!(
            max_pages > 0 && kv_heads > 0 && head_dim > 0,
            "paged_kv: invalid int8 geometry"
        );
        ensure!(
            head_dim % crate::kv_quant::KV_INT8_GROUP == 0,
            "paged_kv: int8 head_dim={head_dim} deve ser múltiplo de {}",
            crate::kv_quant::KV_INT8_GROUP
        );
        let groups = head_dim / crate::kv_quant::KV_INT8_GROUP;
        let page_elems = max_pages * PAGE_TOKENS * kv_heads;
        Ok(Self {
            max_pages,
            kv_heads,
            head_dim,
            groups,
            k_pages: alloc_byte_view(arena, page_elems * head_dim)?,
            v_pages: alloc_byte_view(arena, page_elems * head_dim)?,
            k_scales: alloc_byte_view(arena, page_elems * groups * 2)?,
            v_scales: alloc_byte_view(arena, page_elems * groups * 2)?,
        })
    }

    /// Bytes vivos de K+V + escalas `f16` (sem o padding da arena): `1 + 2/32 = 1.0625` B por valor.
    pub fn byte_size(&self) -> usize {
        let elems = self.max_pages * PAGE_TOKENS * self.kv_heads * self.head_dim;
        2 * elems + 2 * (elems / crate::kv_quant::KV_INT8_GROUP) * 2
    }

    /// Bytes por token desta camada (só KV, sem o indexer QSA).
    pub fn bytes_per_token(&self) -> usize {
        2 * self.kv_heads * self.head_dim
            + 2 * self.kv_heads * (self.head_dim / crate::kv_quant::KV_INT8_GROUP) * 2
    }

    /// Anexa `rows` novos K/V (F32) quantizando cada grupo de 32 elementos.
    pub fn append(
        &self,
        rec: &mut Recorder<'_>,
        k_in: &BufView,
        v_in: &BufView,
        page_table: &BufView,
        pos0: usize,
        rows: usize,
    ) -> Result<()> {
        let total = rows * self.kv_heads * self.groups;
        let threadgroups = total.div_ceil(256);
        rec.dispatch(
            &PipelineKey::new(KERNEL_PAGED_KV_APPEND_I8),
            &[
                (k_in.buffer(), k_in.offset()),
                (v_in.buffer(), v_in.offset()),
                (self.k_pages.buffer(), self.k_pages.offset()),
                (self.v_pages.buffer(), self.v_pages.offset()),
                (self.k_scales.buffer(), self.k_scales.offset()),
                (self.v_scales.buffer(), self.v_scales.offset()),
                (page_table.buffer(), page_table.offset()),
            ],
            &[
                pos0 as u32,
                rows as u32,
                self.kv_heads as u32,
                self.head_dim as u32,
                self.groups as u32,
                PAGE_TOKENS as u32,
            ],
            7,
            DispatchShape::linear(threadgroups, 256),
        )
    }

    /// SDPA paginado int8 de token único (`head_dim = 256`, `gqa = heads / kv_heads`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_vector(
        &self,
        rec: &mut Recorder<'_>,
        q: &BufView,
        out: &BufView,
        page_table: &BufView,
        heads: usize,
        kv_len: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            self.head_dim == QSA_HEAD_DIM,
            "paged_kv: sdpa_vector requires head_dim={QSA_HEAD_DIM}"
        );
        rec.dispatch(
            &PipelineKey::new(KERNEL_PAGED_SDPA_VECTOR_I8),
            &[
                (q.buffer(), q.offset()),
                (self.k_pages.buffer(), self.k_pages.offset()),
                (self.v_pages.buffer(), self.v_pages.offset()),
                (self.k_scales.buffer(), self.k_scales.offset()),
                (self.v_scales.buffer(), self.v_scales.offset()),
                (page_table.buffer(), page_table.offset()),
                (out.buffer(), out.offset()),
            ],
            &[
                heads as u32,
                self.kv_heads as u32,
                kv_len as u32,
                PAGE_TOKENS as u32,
                self.head_dim as u32,
                self.groups as u32,
                scale.to_bits(),
            ],
            7,
            DispatchShape::linear(heads, 32),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_paged_kv_read_toggle() {
        assert!(!parse_paged_kv_read(None));
        assert!(!parse_paged_kv_read(Some("")));
        assert!(!parse_paged_kv_read(Some("0")));
        assert!(parse_paged_kv_read(Some("1")));
        assert!(parse_paged_kv_read(Some("true")));
        assert!(parse_paged_kv_read(Some("on")));
        assert!(!parse_paged_kv_read(Some(" off ")));
        // Case-insensitive and whitespace-trimmed.
        assert!(parse_paged_kv_read(Some("TRUE")));
        assert!(parse_paged_kv_read(Some(" On ")));
    }

    #[test]
    fn effective_cap_respects_budget_and_model_max() {
        // Qwen4-35B-A3B: 10 QSA layers, kv_heads=2, head_dim=256, idx_dim=128, ratio=4
        let bpt = qwen4_kv_bytes_per_token(10, 2, 256, 128, 4);
        assert_eq!(bpt, 10 * (2048 + 512 + 192));

        // 8 GiB budget allows ~305K tokens, rounded down to PAGE_TOKENS=64.
        let cap_8g = effective_kv_cap(1_048_576, bpt, 8 * 1024 * 1024 * 1024, None);
        assert!(cap_8g > 262_144 && cap_8g < 350_000);
        assert_eq!(cap_8g % PAGE_TOKENS, 0);

        // Smaller model caps at model_max_pos even with huge budget.
        let cap_small = effective_kv_cap(32_768, bpt, 32 * 1024 * 1024 * 1024, None);
        assert_eq!(cap_small, 32_768);

        // Explicit env override clamps cleanly.
        let cap_env = effective_kv_cap(1_048_576, bpt, 32 * 1024 * 1024 * 1024, Some(131_072));
        assert_eq!(cap_env, 131_072);
    }

    #[test]
    fn allocator_and_page_table_fork_cow_truncate() {
        let mut alloc = PageAllocator::new(8);
        assert_eq!(alloc.free_pages(), 8);

        let mut seq_a = SequencePageTable::new();
        seq_a.ensure_tokens(&mut alloc, 150).unwrap(); // 3 pages (0..64, 64..128, 128..150)
        assert_eq!(seq_a.num_pages(), 3);
        assert_eq!(alloc.used_pages(), 3);

        // Fork prefix of 140 tokens -> shares only the 2 complete pages (128 tokens).
        let mut seq_b = seq_a.fork_prefix(&mut alloc, 140).unwrap();
        assert_eq!(seq_b.tokens(), 128);
        assert_eq!(seq_b.num_pages(), 2);
        assert_eq!(alloc.used_pages(), 3); // zero extra physical pages!
        assert_eq!(alloc.refcount(seq_a.pages()[0]), 2);
        assert_eq!(alloc.refcount(seq_a.pages()[1]), 2);
        assert_eq!(alloc.refcount(seq_a.pages()[2]), 1);

        // Copy-on-write on shared page 1 allocates a new private page.
        let cow = seq_b.cow_if_shared(&mut alloc, 1).unwrap();
        assert!(cow.is_some());
        let (old_p, new_p) = cow.unwrap();
        assert_ne!(old_p, new_p);
        assert_eq!(alloc.refcount(old_p), 1);
        assert_eq!(alloc.refcount(new_p), 1);
        assert_eq!(alloc.used_pages(), 4);

        // Truncating seq_a releases page 2; releasing both frees all pages.
        seq_a.truncate(&mut alloc, 64);
        assert_eq!(seq_a.num_pages(), 1);
        assert_eq!(alloc.used_pages(), 2);
        seq_a.release_all(&mut alloc);
        seq_b.release_all(&mut alloc);
        assert_eq!(alloc.used_pages(), 0);
        assert_eq!(alloc.free_pages(), 8);
    }

    #[test]
    fn cold_tier_spills_and_restores_page_bytes() {
        // Pure CPU test: uses the spill_bytes/restore_bytes primitives so it needs no Metal device.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "llmh_paged_kv_cold_tier_test_{}_{nanos:x}",
            std::process::id()
        ));
        let tier = PagedKvColdTier::new(&root).unwrap();
        assert_eq!(tier.root(), root.as_path());

        // Tiny page geometry mirroring kv_heads=2, head_dim=16: 64 tokens * 2 * 16 * 2 B = 4096 B.
        let page_bytes = PAGE_TOKENS * 2 * 16 * 2;
        let k: Vec<u8> = (0..page_bytes).map(|i| (i % 251) as u8).collect();
        let v: Vec<u8> = (0..page_bytes)
            .map(|i| (i.wrapping_mul(7) % 199) as u8)
            .collect();
        let key = 0xdead_beef_cafe_f00du64;

        // Roundtrip is byte-exact, file layout is [k_page_bytes, v_page_bytes].
        let written = tier.spill_bytes(0, key, &k, &v).unwrap();
        assert_eq!(written, 2 * page_bytes);
        let path = root.join(format!("page_0_{key:016x}.bin"));
        assert!(path.exists());
        assert_eq!(
            std::fs::read(&path).unwrap(),
            [k.as_slice(), v.as_slice()].concat()
        );
        let (k2, v2) = tier.restore_bytes(0, key, page_bytes).unwrap().unwrap();
        assert_eq!(k2, k);
        assert_eq!(v2, v);

        // Missing key returns Ok(None).
        assert!(tier.restore_bytes(0, 0, page_bytes).unwrap().is_none());

        // Wrong-length file returns Err.
        let bad = root.join("page_1_0000000000000001.bin");
        std::fs::write(&bad, &k[..page_bytes - 1]).unwrap();
        assert!(tier.restore_bytes(1, 1, page_bytes).is_err());

        // remove_page deletes cleanly; second removal reports absent.
        assert!(tier.remove_page(0, key).unwrap());
        assert!(!path.exists());
        assert!(!tier.remove_page(0, key).unwrap());
        assert!(tier.remove_page(1, 1).unwrap());
        assert!(!bad.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn int8_kv_bytes_near_half_of_bf16() {
        // Aritmética pura primeiro: 1 B por valor + 1 expoente por grupo de 32.
        let bpt_bf16 = qwen4_kv_bytes_per_token(10, 2, 256, 128, 4);
        let bpt_i8 = qwen4_kv_int8_bytes_per_token(10, 2, 256, 128, 4);
        // Só a parte KV muda: 2048 B de KV BF16 contra 1056 B de KV int8
        // (2*2*256 = 1024 valores + 2*2*8 = 32 expoentes).
        assert_eq!(bpt_bf16 - bpt_i8, 10 * (2048 - 1056));
        assert!(bpt_i8 < bpt_bf16);

        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let (max_pages, kv_heads, head_dim) = (4usize, 2usize, QSA_HEAD_DIM);
        let bf16 = PagedKvLayer::new(&mut arena, max_pages, kv_heads, head_dim).unwrap();
        let i8 = PagedKvInt8Layer::new(&mut arena, max_pages, kv_heads, head_dim).unwrap();

        let elems = 2 * max_pages * PAGE_TOKENS * kv_heads * head_dim; // K + V
        assert_eq!(bf16.byte_size(), elems * 2);
        assert_eq!(
            i8.byte_size(),
            elems + (elems / crate::kv_quant::KV_INT8_GROUP) * 2
        );
        assert_eq!(
            i8.bytes_per_token(),
            2 * kv_heads * head_dim + 2 * kv_heads * (head_dim / 32) * 2
        );

        let ratio = i8.byte_size() as f64 / bf16.byte_size() as f64;
        assert!(ratio < 0.55, "int8/bf16 = {ratio}");
        assert!(
            (ratio - (1.0 + 2.0 / 32.0) / 2.0).abs() < 1e-9,
            "ratio={ratio}"
        );
    }

    #[test]
    #[ignore = "GPU parity test; run under lockf when GPU is idle"]
    fn gpu_paged_kv_i8_matches_bf16() {
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = compile_i8_source_into(&ctx).expect("compile paged_kv_i8.metal");

        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = QSA_HEAD_DIM;
        let n_tokens = 128usize; // 2 páginas lógicas
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut arena = Arena::new(&ctx.device);
        let mut alloc = PageAllocator::new(8);
        // Páginas físicas não contíguas: um filler intercalado entre as alocações espalha a
        // tabela da sequência ([1, 3] em vez de [0, 1]).
        let mut filler = SequencePageTable::new();
        filler.ensure_tokens(&mut alloc, 64).unwrap();
        let mut table = SequencePageTable::new();
        table.ensure_tokens(&mut alloc, 64).unwrap();
        filler.ensure_tokens(&mut alloc, 128).unwrap();
        table.ensure_tokens(&mut alloc, n_tokens).unwrap();
        assert_ne!(
            table.physical_page(0).unwrap(),
            table.physical_page(1).unwrap(),
            "o teste exige páginas físicas não contíguas"
        );

        let bf16 = PagedKvLayer::new(&mut arena, 8, kv_heads, head_dim).unwrap();
        let i8 = PagedKvInt8Layer::new(&mut arena, 8, kv_heads, head_dim).unwrap();
        let mut pt_buf = arena.alloc_f32(16).unwrap();
        PagedKvLayer::upload_page_table(&mut pt_buf, &table).unwrap();

        let mut k_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut v_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut q_data = vec![0.0f32; heads * head_dim];
        for (i, x) in k_data.iter_mut().enumerate() {
            *x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
        }
        for (i, x) in v_data.iter_mut().enumerate() {
            *x = (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02;
        }
        for (i, x) in q_data.iter_mut().enumerate() {
            *x = (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02;
        }

        let mut k_in = arena.alloc_f32(k_data.len()).unwrap();
        let mut v_in = arena.alloc_f32(v_data.len()).unwrap();
        let mut q_in = arena.alloc_f32(q_data.len()).unwrap();
        let out_bf16 = arena.alloc_f32(heads * head_dim).unwrap();
        let out_i8 = arena.alloc_f32(heads * head_dim).unwrap();
        k_in.fill_f32(&k_data);
        v_in.fill_f32(&v_data);
        q_in.fill_f32(&q_data);

        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            bf16.append(&mut rec, &k_in, &v_in, &pt_buf, 0, n_tokens)
                .unwrap();
            bf16.sdpa_vector(&mut rec, &q_in, &out_bf16, &pt_buf, heads, n_tokens, scale)
                .unwrap();
            rec.commit_and_wait().unwrap();
        }
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            i8.append(&mut rec, &k_in, &v_in, &pt_buf, 0, n_tokens)
                .unwrap();
            i8.sdpa_vector(&mut rec, &q_in, &out_i8, &pt_buf, heads, n_tokens, scale)
                .unwrap();
            rec.commit_and_wait().unwrap();
        }

        let (max_abs, rel_l2) =
            crate::kv_quant::max_abs_and_rel_l2(&out_bf16.as_f32(), &out_i8.as_f32());
        println!("gpu_paged_kv_i8_matches_bf16: max_abs={max_abs} rel_l2={rel_l2}");
        assert!(
            rel_l2 < 0.03,
            "int8 KV sai longe do BF16: max_abs={max_abs} rel_l2={rel_l2}"
        );
    }

    #[test]
    #[ignore = "GPU parity test; run under lockf when GPU is idle"]
    fn gpu_paged_kv_matches_contiguous_kv() {
        use crate::k_attn::{self, KvCacheGpu};
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = compile_source_into(&ctx).expect("compile paged_kv.metal");
        let attn_pipes = backend::PipelineCache::new(&ctx, &crate::kernel_source::combined())
            .expect("compile attn");

        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = QSA_HEAD_DIM;
        let n_tokens = 140usize; // spans 3 pages (64, 64, 12)
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut arena = Arena::new(&ctx.device);
        let mut alloc = PageAllocator::new(8);
        let mut table = SequencePageTable::new();
        table.ensure_tokens(&mut alloc, n_tokens).unwrap();

        let paged = PagedKvLayer::new(&mut arena, 8, kv_heads, head_dim).unwrap();
        let mut pt_buf = arena.alloc_f32(16).unwrap();
        PagedKvLayer::upload_page_table(&mut pt_buf, &table).unwrap();

        let mut contig = KvCacheGpu::new(&ctx, kv_heads, head_dim, n_tokens).unwrap();

        let mut k_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut v_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut q_data = vec![0.0f32; heads * head_dim];
        for (i, x) in k_data.iter_mut().enumerate() {
            *x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
        }
        for (i, x) in v_data.iter_mut().enumerate() {
            *x = (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02;
        }
        for (i, x) in q_data.iter_mut().enumerate() {
            *x = (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02;
        }

        let mut k_in = arena.alloc_f32(k_data.len()).unwrap();
        let mut v_in = arena.alloc_f32(v_data.len()).unwrap();
        let mut q_in = arena.alloc_f32(q_data.len()).unwrap();
        let out_paged = arena.alloc_f32(heads * head_dim).unwrap();
        let out_contig = arena.alloc_f32(heads * head_dim).unwrap();
        k_in.fill_f32(&k_data);
        v_in.fill_f32(&v_data);
        q_in.fill_f32(&q_data);

        // 1. Run paged append + paged sdpa_vector
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            paged
                .append(&mut rec, &k_in, &v_in, &pt_buf, 0, n_tokens)
                .unwrap();
            paged
                .sdpa_vector(&mut rec, &q_in, &out_paged, &pt_buf, heads, n_tokens, scale)
                .unwrap();
            rec.commit_and_wait().unwrap();
        }
        // 2. Run contiguous append + sdpa_vector
        {
            let mut rec = Recorder::new(&ctx, &attn_pipes);
            rec.begin_step().unwrap();
            contig.append(&mut rec, &k_in, &v_in, n_tokens).unwrap();
            let scratch = k_attn::TwoPassScratch::new(&mut arena, heads, 1).unwrap();
            let args = k_attn::SdpaArgs {
                q: &q_in,
                keys: contig.keys(),
                values: contig.values(),
                out: &out_contig,
                heads,
                kv_heads,
                kv_len: n_tokens,
                pos0: n_tokens - 1,
                rows: 1,
                scratch: &scratch,
            };
            k_attn::sdpa(&mut rec, &args).unwrap();
            rec.commit_and_wait().unwrap();
        }

        let got = out_paged.as_f32();
        let exp = out_contig.as_f32();
        let mut max_abs = 0.0f32;
        for (a, b) in got.iter().zip(exp.iter()) {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
        assert!(max_abs < 1e-4, "paged_kv mismatch: max_abs={max_abs}");
    }

    #[test]
    fn kv_budget_counts_trunk_and_pages() {
        let mut b = KvBudget::new(1000, 300, 100).unwrap();
        assert_eq!((b.free_pages(), b.used_bytes()), (7, 300));
        assert!(b.try_take(5));
        assert!(!b.try_take(3), "more than what is left");
        assert_eq!((b.free_pages(), b.used_bytes()), (2, 800));
        b.release(5);
        assert_eq!((b.free_pages(), b.used_bytes()), (7, 300));
        assert!(KvBudget::new(1000, 1001, 100).is_err());
    }

    #[test]
    fn kv_budget_default_keeps_12gib_and_80pct() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let free = (64 - 12) * GIB;
        let expected = (free as f64 * 0.80) as u64 - 20 * GIB;
        let got = global_kv_budget_bytes(64 * GIB, 20 * GIB, None, None, None);
        assert_eq!(got as u64, expected);
        // Weights larger than the share leave nothing, and an override keeps the reserve.
        assert_eq!(
            global_kv_budget_bytes(32 * GIB, 30 * GIB, None, None, None),
            0
        );
        let got = global_kv_budget_bytes(16 * GIB, 0, None, None, Some(1 << 20));
        assert_eq!(got as u64, 4 * GIB);
    }

    #[test]
    fn batch_paged_append_matches_per_row() {
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = compile_source_into(&ctx).expect("compile paged_kv.metal");

        let kv_heads = 2usize;
        let head_dim = QSA_HEAD_DIM;
        let num_slots = 3usize;
        let pages_per = 4usize;
        let max_pages = 16usize;
        let positions: [u32; 4] = [0, 63, 64, 130];
        let slot_ids: [u32; 4] = [0, 1, 1, 2];
        let rows = positions.len();
        // Scrambled non-sequential physical pages per slot.
        let tables: [[u32; 4]; 3] = [[7, 2, 11, 4], [13, 0, 9, 5], [3, 15, 6, 1]];

        let mut arena = Arena::new(&ctx.device);
        let layer_a = PagedKvLayer::new(&mut arena, max_pages, kv_heads, head_dim).unwrap();
        let layer_b = PagedKvLayer::new(&mut arena, max_pages, kv_heads, head_dim).unwrap();

        let kv_elems = kv_heads * head_dim;
        let mut k_data = vec![0.0f32; rows * kv_elems];
        let mut v_data = vec![0.0f32; rows * kv_elems];
        for (i, x) in k_data.iter_mut().enumerate() {
            *x = (((i * 31 + 17) % 101) as f32 - 50.0) * 0.03;
        }
        for (i, x) in v_data.iter_mut().enumerate() {
            *x = (((i * 47 + 9) % 97) as f32 - 48.0) * 0.03;
        }
        let mut k_in = arena.alloc_f32(k_data.len()).unwrap();
        let mut v_in = arena.alloc_f32(v_data.len()).unwrap();
        k_in.fill_f32(&k_data);
        v_in.fill_f32(&v_data);

        let mut flat_pt = arena.alloc_f32(num_slots * pages_per).unwrap();
        let mut pt_bytes = Vec::with_capacity(num_slots * pages_per * 4);
        let mut per_slot_pt = Vec::with_capacity(num_slots);
        for tbl in &tables {
            let mut buf = arena.alloc_f32(pages_per).unwrap();
            let b = buf.as_bytes_mut();
            for (i, &p) in tbl.iter().enumerate() {
                let le = p.to_le_bytes();
                b[i * 4..i * 4 + 4].copy_from_slice(&le);
                pt_bytes.extend_from_slice(&le);
            }
            per_slot_pt.push(buf);
        }
        flat_pt.as_bytes_mut().copy_from_slice(&pt_bytes);

        let mut slots_buf = arena.alloc_f32(rows).unwrap();
        for (i, &s) in slot_ids.iter().enumerate() {
            slots_buf.as_bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&s.to_le_bytes());
        }
        let mut pos_buf = arena.alloc_f32(rows).unwrap();
        for (i, &p) in positions.iter().enumerate() {
            pos_buf.as_bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }

        // Pool A: per-row append.
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            for r in 0..rows {
                let mut kr = k_in.clone();
                kr.rebind(k_in.offset() + r * kv_elems * 4, kv_elems, 4);
                let mut vr = v_in.clone();
                vr.rebind(v_in.offset() + r * kv_elems * 4, kv_elems, 4);
                layer_a
                    .append(
                        &mut rec,
                        &kr,
                        &vr,
                        &per_slot_pt[slot_ids[r] as usize],
                        positions[r] as usize,
                        1,
                    )
                    .unwrap();
            }
            rec.commit_and_wait().unwrap();
        }
        // Pool B: single batched dispatch.
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            layer_b
                .append_batched(
                    &mut rec,
                    &BatchedAppendArgs {
                        k_in: &k_in,
                        v_in: &v_in,
                        page_tables: &flat_pt,
                        slot_ids: &slots_buf,
                        positions: &pos_buf,
                        rows,
                        pages_per,
                    },
                )
                .unwrap();
            rec.commit_and_wait().unwrap();
        }

        assert_eq!(layer_b.k_pages.as_bytes(), layer_a.k_pages.as_bytes());
        assert_eq!(layer_b.v_pages.as_bytes(), layer_a.v_pages.as_bytes());
    }

    #[test]
    fn batch_sdpa_paged_splitk_matches_contiguous() {
        use crate::batch_slots::{self, PagedSplitKArgs};
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = backend::PipelineCache::new(&ctx, batch_slots::KERNEL_SOURCE)
            .expect("compile batch_slots.metal");

        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = QSA_HEAD_DIM;
        let cap_tokens = 4096usize;
        let pages_per = cap_tokens / PAGE_TOKENS; // 64
        let num_slots = 3usize;
        let positions: [u32; 3] = [319, 580, 73];
        let slot_ids: [u32; 3] = [0, 1, 2];
        let max_visible = 581usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let per_tok_w = (kv_heads * head_dim) / 2;
        let slot_stride_w = cap_tokens * per_tok_w;
        let max_pages = num_slots * pages_per;

        // Deterministic permutation of physical page IDs across all slots.
        let mut tables = vec![vec![0u32; pages_per]; num_slots];
        let mut page_cursor = 0usize;
        for slot in 0..num_slots {
            for lp in 0..pages_per {
                tables[slot][lp] = ((page_cursor * 17 + 11) % max_pages) as u32;
                page_cursor += 1;
            }
        }

        let mut arena = Arena::new(&ctx.device);
        let mut k_contig = arena.alloc_f32(num_slots * slot_stride_w).unwrap();
        let mut v_contig = arena.alloc_f32(num_slots * slot_stride_w).unwrap();
        let mut k_paged = arena
            .alloc_f32(max_pages * PAGE_TOKENS * per_tok_w)
            .unwrap();
        let mut v_paged = arena
            .alloc_f32(max_pages * PAGE_TOKENS * per_tok_w)
            .unwrap();

        let pack_bf16_pair = |lo: f32, hi: f32| -> u32 {
            let round = |v: f32| -> u32 {
                let bits = v.to_bits();
                let lsb = (bits >> 16) & 1;
                bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000
            };
            (round(hi)) | (round(lo) >> 16)
        };

        let kc = k_contig.as_bytes_mut();
        let vc = v_contig.as_bytes_mut();
        let kp = k_paged.as_bytes_mut();
        let vp = v_paged.as_bytes_mut();
        for slot in 0..num_slots {
            let vis = positions[slot] as usize + 1;
            for pos in 0..vis {
                let lp = pos / PAGE_TOKENS;
                let in_p = pos % PAGE_TOKENS;
                let phys = tables[slot][lp] as usize;
                for w in 0..per_tok_w {
                    let seed = slot * 100_003 + pos * 257 + w;
                    let k_lo = (((seed * 37 + 13) % 97) as f32 - 48.0) * 0.02;
                    let k_hi = (((seed * 41 + 7) % 89) as f32 - 44.0) * 0.02;
                    let v_lo = (((seed * 53 + 19) % 83) as f32 - 41.0) * 0.02;
                    let v_hi = (((seed * 59 + 3) % 79) as f32 - 39.0) * 0.02;
                    let kw = pack_bf16_pair(k_lo, k_hi).to_le_bytes();
                    let vw = pack_bf16_pair(v_lo, v_hi).to_le_bytes();
                    let c_idx = (slot * slot_stride_w + pos * per_tok_w + w) * 4;
                    let p_idx = ((phys * PAGE_TOKENS + in_p) * per_tok_w + w) * 4;
                    kc[c_idx..c_idx + 4].copy_from_slice(&kw);
                    vc[c_idx..c_idx + 4].copy_from_slice(&vw);
                    kp[p_idx..p_idx + 4].copy_from_slice(&kw);
                    vp[p_idx..p_idx + 4].copy_from_slice(&vw);
                }
            }
        }

        let mut q_data = vec![0.0f32; num_slots * heads * head_dim];
        for (i, x) in q_data.iter_mut().enumerate() {
            *x = (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02;
        }
        let mut q = arena.alloc_f32(q_data.len()).unwrap();
        q.fill_f32(&q_data);

        let mut slots_buf = arena.alloc_f32(num_slots).unwrap();
        let mut pos_buf = arena.alloc_f32(num_slots).unwrap();
        for (i, (&s, &p)) in slot_ids.iter().zip(positions.iter()).enumerate() {
            slots_buf.as_bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&s.to_le_bytes());
            pos_buf.as_bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
        }
        let mut pt_buf = arena.alloc_f32(num_slots * pages_per).unwrap();
        for slot in 0..num_slots {
            for lp in 0..pages_per {
                let idx = (slot * pages_per + lp) * 4;
                pt_buf.as_bytes_mut()[idx..idx + 4]
                    .copy_from_slice(&tables[slot][lp].to_le_bytes());
            }
        }

        let (o_elems, ml_elems) =
            batch_slots::splitk_partial_elems(num_slots, heads, cap_tokens).unwrap();
        let part_o = arena.alloc_f32(o_elems).unwrap();
        let part_ml = arena.alloc_f32(ml_elems).unwrap();
        let out_contig = arena.alloc_f32(num_slots * heads * head_dim).unwrap();
        let out_paged = arena.alloc_f32(num_slots * heads * head_dim).unwrap();

        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            batch_slots::sdpa_vector_splitk(
                &mut rec,
                &q,
                &k_contig,
                &v_contig,
                &out_contig,
                &part_o,
                &part_ml,
                &slots_buf,
                &pos_buf,
                heads,
                kv_heads,
                cap_tokens,
                max_visible,
                scale,
                num_slots,
                true,
            )
            .unwrap();
            rec.commit_and_wait().unwrap();
        }
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            batch_slots::sdpa_vector_paged_splitk(
                &mut rec,
                &PagedSplitKArgs {
                    q: &q,
                    k_pages: &k_paged,
                    v_pages: &v_paged,
                    out: &out_paged,
                    part_o: &part_o,
                    part_ml: &part_ml,
                    slot_ids_u32: &slots_buf,
                    positions_u32: &pos_buf,
                    page_tables_u32: &pt_buf,
                    heads,
                    kv_heads,
                    pages_per,
                    page_tokens: PAGE_TOKENS,
                    cap_tokens,
                    max_visible,
                    scale,
                    rows: num_slots,
                },
            )
            .unwrap();
            rec.commit_and_wait().unwrap();
        }

        assert_eq!(
            out_paged.as_bytes(),
            out_contig.as_bytes(),
            "paged split-K GQA output must be bit-identical to contiguous split-K GQA"
        );
    }

    #[test]
    fn prefix_pages_fork_on_next_turn() {
        let mut alloc = PageAllocator::new(8);
        let mut store = SharedPrefixPageStore::new();
        let mut turn1 = SequencePageTable::new();
        let prompt1: Vec<u32> = (0..140).collect(); // 2 full pages (128 tok) + 12 tail
        turn1.ensure_tokens(&mut alloc, prompt1.len()).unwrap();
        assert_eq!(turn1.num_pages(), 3);
        let orig_pages = turn1.pages().to_vec();

        let retained = store
            .cache_prefix(&mut alloc, prompt1.clone(), &turn1)
            .unwrap();
        assert_eq!(retained, 2);
        assert_eq!(alloc.refcount(orig_pages[0]), 2);
        assert_eq!(alloc.refcount(orig_pages[1]), 2);
        assert_eq!(alloc.refcount(orig_pages[2]), 1);

        // Turn 1 finishes; cache still keeps the 2 full prefix pages alive.
        turn1.release_all(&mut alloc);
        assert_eq!(alloc.refcount(orig_pages[0]), 1);
        assert_eq!(alloc.refcount(orig_pages[1]), 1);
        assert_eq!(alloc.refcount(orig_pages[2]), 0);

        // Turn 2 extends the prompt and forks the exact same physical pages zero-copy.
        let prompt2: Vec<u32> = (0..180).collect();
        let (matched, mut turn2) = store
            .restore_prefix(&mut alloc, &prompt2)
            .unwrap()
            .expect("prefix hit");
        assert_eq!(matched, 128);
        assert_eq!(turn2.pages(), &orig_pages[..2]);
        assert_eq!(alloc.refcount(orig_pages[0]), 2);
        turn2.release_all(&mut alloc);
        store.clear(&mut alloc);
        assert_eq!(alloc.used_pages(), 0);
    }

    #[test]
    fn prefix_pages_release_with_last_owner() {
        let mut alloc = PageAllocator::new(4);
        let mut store = SharedPrefixPageStore::new();
        let mut slot = SequencePageTable::new();
        let prompt: Vec<u32> = (0..128).collect();
        slot.ensure_tokens(&mut alloc, 128).unwrap();
        let pages = slot.pages().to_vec();
        store.cache_prefix(&mut alloc, prompt, &slot).unwrap();
        assert_eq!(alloc.used_pages(), 2);

        // Releasing the slot alone keeps pages alive because the cache owns a ref.
        slot.release_all(&mut alloc);
        assert_eq!(alloc.used_pages(), 2);
        assert_eq!(alloc.refcount(pages[0]), 1);

        // Clearing the cache releases the last owner and frees all pages.
        store.clear(&mut alloc);
        assert_eq!(alloc.used_pages(), 0);
        assert_eq!(alloc.free_pages(), 4);
    }

    #[test]
    fn running_slot_evicts_cached_prefixes_before_preempt() {
        let mut alloc = PageAllocator::new(4);
        let mut store = SharedPrefixPageStore::new();

        // Cache two 2-page prefixes (A is older, B is more recent) filling the 4-page pool.
        let mut ta = SequencePageTable::new();
        ta.ensure_tokens(&mut alloc, 128).unwrap();
        store
            .cache_prefix(&mut alloc, (1..=128).collect(), &ta)
            .unwrap();
        ta.release_all(&mut alloc);

        let mut tb = SequencePageTable::new();
        tb.ensure_tokens(&mut alloc, 128).unwrap();
        store
            .cache_prefix(&mut alloc, (201..=328).collect(), &tb)
            .unwrap();
        tb.release_all(&mut alloc);
        assert_eq!(alloc.free_pages(), 0);

        // Running slot needs 2 pages -> LRU prefix A is evicted, B stays cached.
        let (evicted, freed) = store.evict_lru_for_pages(&mut alloc, 2);
        assert_eq!((evicted, freed), (1, 2));
        assert_eq!(alloc.free_pages(), 2);
        assert!(
            store
                .restore_prefix(&mut alloc, &(1..=128).collect::<Vec<_>>())
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .restore_prefix(&mut alloc, &(201..=328).collect::<Vec<_>>())
                .unwrap()
                .is_some()
        );
    }
}
