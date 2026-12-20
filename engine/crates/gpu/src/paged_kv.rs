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
pub const fn qwen4_kv_bytes_per_token(num_qsa_layers: usize, kv_heads: usize, head_dim: usize, idx_dim: usize, idx_ratio: usize) -> usize {
    let kv_bf16 = 2 * kv_heads * head_dim * 2; // K + V in BF16
    let idx_raw = idx_dim * 4; // F32 raw key
    let idx_pooled = (idx_dim * (4 + 2)) / idx_ratio; // F32 + BF16 pooled key per ratio tokens
    num_qsa_layers * (kv_bf16 + idx_raw + idx_pooled)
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

/// Read `LLMH_PAGED_KV=1` feature flag.
pub fn paged_kv_enabled() -> bool {
    std::env::var("LLMH_PAGED_KV").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Pure parser for the `LLMH_PAGED_KV_READ` toggle: accepts `1`, `true`, `on`
/// (case-insensitive, whitespace-trimmed); everything else is off.
pub fn parse_paged_kv_read(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// Read `LLMH_PAGED_KV_READ=1` feature flag (default off).
pub fn paged_kv_read_enabled() -> bool {
    parse_paged_kv_read(std::env::var("LLMH_PAGED_KV_READ").ok().as_deref())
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
            anyhow::bail!("paged_kv: out of physical pages ({} / {} in use)", self.used_pages, self.max_pages);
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
        ensure!(idx < self.max_pages, "paged_kv: page {page} out of range {}", self.max_pages);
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
        ensure!(logical_page < self.pages.len(), "paged_kv: logical page {logical_page} out of range");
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

/// Embedded MSL kernel source for paged KV append and attention.
pub const PAGED_KV_KERNEL_SOURCE: &str = include_str!("../kernels/paged_kv.metal");

pub const KERNEL_PAGED_KV_APPEND: &str = "k_paged_kv_append";
pub const KERNEL_PAGED_SDPA_VECTOR: &str = "k_paged_sdpa_vector";
pub const KERNEL_PAGED_COPY_PAGE: &str = "k_paged_copy_page";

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
    pub fn new(arena: &mut Arena, max_pages: usize, kv_heads: usize, head_dim: usize) -> Result<Self> {
        ensure!(max_pages > 0 && kv_heads > 0 && head_dim % 2 == 0, "paged_kv: invalid geometry");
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
        ensure!(dst.elements() >= pages.len(), "paged_kv: page table buffer too small");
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
        ensure!(self.head_dim == QSA_HEAD_DIM, "paged_kv: sdpa_vector requires head_dim={QSA_HEAD_DIM}");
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
    #[ignore = "GPU parity test; run under lockf when GPU is idle"]
    fn gpu_paged_kv_matches_contiguous_kv() {
        use crate::k_attn::{self, KvCacheGpu};
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = compile_source_into(&ctx).expect("compile paged_kv.metal");
        let attn_pipes = backend::PipelineCache::new(&ctx, &crate::kernel_source::combined()).expect("compile attn");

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
            paged.append(&mut rec, &k_in, &v_in, &pt_buf, 0, n_tokens).unwrap();
            paged.sdpa_vector(&mut rec, &q_in, &out_paged, &pt_buf, heads, n_tokens, scale).unwrap();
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
}
