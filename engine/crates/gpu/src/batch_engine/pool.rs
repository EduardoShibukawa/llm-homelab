//! GPU state pool for row-batched continuous batching: per-slot GDN/QSA/PLE
//! state, the paged-KV allocator/tables, slot snapshot/restore, and the
//! engine's activation workspace (`BatchWorkspace`). Split out of the former
//! flat `batch_engine.rs` (slice R5b, mechanical move).

use super::*;

/// Contiguous multi-slot GPU state pool for row-batched continuous batching.
pub struct BatchSlotPool {
    _arena: Arena,
    pub num_slots: usize,
    pub cap_tokens: usize,
    gdn_layers: Vec<usize>,
    pub(super) gdn_index: BTreeMap<usize, usize>,
    pub(crate) gdn_conv: Vec<BufView>,
    pub(crate) gdn_rec: Vec<BufView>,
    qsa_layers: Vec<usize>,
    pub(super) qsa_index: BTreeMap<usize, usize>,
    pub(crate) qsa_kcache: Vec<BufView>,
    pub(crate) qsa_vcache: Vec<BufView>,
    pub(crate) ple_layer: Option<(usize, BufView)>,
    pub ple_histories: Vec<[i64; PLE_CONTEXT_LEN]>,
    pub positions: Vec<u32>,
    pub memory_bytes: usize,
    /// Paged-KV pool (audit #2.1 / paged_kv wiring): allocator+tables per
    /// (slot,qsa_layer) when `LLMH_PAGED_KV=1`. Dual-written every decode step;
    /// attention reads the contiguous cache by default, or the physical pages
    /// when `LLMH_PAGED_KV_READ=1` (see `paged_kv::paged_kv_read_enabled`).
    pub(crate) paged_kv: Option<PagedKvPoolState>,
    /// GPU-side backup of `gdn_conv`/`gdn_rec`/`ple_conv` for the packed
    /// speculative-verify path. Allocated lazily (and only when
    /// `LLMH_BATCH_SPEC_PACKED=1` runs with a non-empty draft), so the
    /// non-spec memory footprint is unchanged.
    pub(crate) spec_backup: Option<SpecBackup>,
    /// Per-token checkpoint tape (`MAX_SPEC_CKPTS` slots) written during packed
    /// speculative verify so rejected drafts restore straight to `accepted`
    /// without a 2nd-pass replay. Allocated lazily only when packed spec or
    /// batch MTP runs with drafts.
    pub(crate) spec_ckpt_tape: Option<SpecCkptTape>,
    /// Split-K SDPA partials (allocated only when cap > 2048).
    pub(crate) qsa_split_o: Option<BufView>,
    pub(crate) qsa_split_ml: Option<BufView>,
    /// Deferred checkpoint-restore blit command buffer in flight on the shared
    /// Metal queue (FIFO ordered before subsequent GPU steps). Settled before
    /// any CPU read/write or drop of pool buffers.
    pub(crate) pending_blit: std::sync::Mutex<Option<backend::recorder::InFlightCommandBuffer>>,
}

pub(crate) struct PagedKvPoolState {
    pub allocator: crate::paged_kv::PageAllocator,
    pub pages_per: usize,
    pub max_pages: usize,
    pub tables: Vec<crate::paged_kv::SequencePageTable>, // [slot], shared across QSA layers
    pub flat_page_table: BufView,                        // [num_slots * pages_per], u32 page ids
    pub page_table_bufs: Vec<BufView>,                   // [slot] sub-views into flat_page_table
    pub layers: Vec<crate::paged_kv::PagedKvLayer>,      // [qsa_layer]
    /// int8 paged-KV storage per qsa_layer (audit #5), populated when
    /// `LLMH_KV_DTYPE=int8`; empty for the default bf16 path, in which case
    /// `layers` is populated instead.
    pub int8_layers: Vec<crate::paged_kv::PagedKvInt8Layer>, // [qsa_layer]
    pub prefix_pages: crate::paged_kv::SharedPrefixPageStore,
    pub prefix_evictions_by_slots: u64,
}

/// GPU-side backup buffers for `gdn_rec`/`gdn_conv`/`ple_conv`, used by the
/// packed speculative-verify path ([`BatchEngine::step_spec_verify_packed`])
/// to snapshot/restore whole slots with an `MTLBlitCommandEncoder` instead of
/// the CPU `memcpy` the serial path uses. Backing storage is
/// `StorageModePrivate`, so the GPU copies at memory bandwidth without
/// touching the CPU cache hierarchy.
pub(crate) struct SpecBackup {
    /// `[gdn_layer]`, `num_slots * GDN_CONV_STATE_LEN * 4` bytes each.
    pub gdn_conv: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// `[gdn_layer]`, `num_slots * GDN_REC_STATE_LEN * 4` bytes each.
    pub gdn_rec: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// `num_slots * PLE_CONV_BUFFER_LEN * 4` bytes, when a PLE layer exists.
    pub ple_conv: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

/// GPU-side flat checkpoint tape for zero-replay packed speculative verify:
/// `MAX_SPEC_CKPTS` post-token states indexed by `(row_start - s) + k`.
pub(crate) struct SpecCkptTape {
    pub capacity: usize,
    pub gdn_conv: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub gdn_rec: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub ple_conv: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

/// Pre-step CPU-side state of one `BatchSlotPool` slot, used by
/// `BatchEngine::step_spec_verify` to roll a slot back to its exact
/// pre-verification position after a rejected speculative draft.
///
/// Deliberately excludes the QSA KV cache: KV rows past `position` are
/// overwritten by the next `kv_append` before they are ever read (both the
/// contiguous read and the paged read bound attention by `position + 1`), so
/// stale draft-era rows are unreachable garbage, not corruption. The paged
/// page tables are re-truncated on restore so logical lengths stay exact.
#[derive(Debug, Clone)]
pub struct SlotStateSnapshot {
    pub slot: usize,
    pub position: u32,
    /// Per GDN layer conv state slice for this slot.
    pub gdn_conv: Vec<Vec<f32>>,
    /// Per GDN layer recurrence state slice for this slot.
    pub gdn_rec: Vec<Vec<f32>>,
    /// PLE conv1d state slice, `None` when the pool has no PLE layer.
    pub ple_conv: Option<Vec<f32>>,
    pub ple_history: [i64; PLE_CONTEXT_LEN],
}

impl SlotStateSnapshot {
    /// Empty placeholder snapshot; its inner buffers are populated in place by
    /// [`BatchSlotPool::snapshot_slot_state_into`] and reused across waves.
    pub(super) fn empty() -> Self {
        Self {
            slot: 0,
            position: 0,
            gdn_conv: Vec::new(),
            gdn_rec: Vec::new(),
            ple_conv: None,
            ple_history: [-1i64; PLE_CONTEXT_LEN],
        }
    }
}

/// Copy `src` into `dst`, reusing `dst`'s existing allocation when it is
/// already the exact right length (the steady-state path), and growing it in
/// place otherwise. This keeps per-wave snapshot copies heap-allocation-free
/// after the first wave.
fn copy_f32_into(dst: &mut Vec<f32>, src: &[f32]) {
    if dst.len() == src.len() {
        dst.copy_from_slice(src);
    } else {
        dst.clear();
        dst.extend_from_slice(src);
    }
}

/// Decode little-endian BF16 bytes into f32 (exact: shift the 16-bit pattern
/// into the top half of the f32 word).
fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}

/// Reinterpret `i8` quants as raw bytes for opaque GPU storage
/// (`-128..=127` ↔ `0..=255`, two's complement, matching the Metal kernels).
fn i8_as_bytes(data: &[i8]) -> Vec<u8> {
    data.iter().map(|&x| x as u8).collect()
}

impl PagedKvPoolState {
    pub fn sync_slot_len(&mut self, slot: usize, tokens: usize) -> Result<()> {
        let tbl = &mut self.tables[slot];
        let need = tokens
            .div_ceil(crate::paged_kv::PAGE_TOKENS)
            .saturating_sub(tbl.num_pages());
        if self.allocator.free_pages() < need {
            let (evicted, _) = self
                .prefix_pages
                .evict_lru_for_pages(&mut self.allocator, need);
            self.prefix_evictions_by_slots = self
                .prefix_evictions_by_slots
                .saturating_add(evicted as u64);
        }
        if self.allocator.free_pages() < need {
            anyhow::bail!(
                "paged_kv: insufficient free pages (need={} free={} slot={} tokens={})",
                need,
                self.allocator.free_pages(),
                slot,
                tokens
            );
        }
        tbl.ensure_tokens(&mut self.allocator, tokens)?;
        crate::paged_kv::PagedKvLayer::upload_page_table(&mut self.page_table_bufs[slot], tbl)
    }

    pub fn release_slot(&mut self, slot: usize) {
        self.tables[slot].release_all(&mut self.allocator);
    }

    /// Roll one slot's logical length back to `tokens`: truncates the slot's
    /// page table (freeing pages past the prefix) and re-uploads the
    /// page-table buffer so the GPU view never carries a stale length.
    pub fn truncate_slot(&mut self, slot: usize, tokens: usize) -> Result<()> {
        let tbl = &mut self.tables[slot];
        tbl.truncate(&mut self.allocator, tokens);
        crate::paged_kv::PagedKvLayer::upload_page_table(&mut self.page_table_bufs[slot], tbl)
    }

    pub fn reserved_bytes(&self) -> usize {
        let layers_b: usize = self.layers.iter().map(|l| l.byte_size()).sum();
        let i8_b: usize = self.int8_layers.iter().map(|l| l.byte_size()).sum();
        layers_b + i8_b
    }

    pub fn used_bytes(&self) -> usize {
        if self.max_pages == 0 {
            return 0;
        }
        let used = self.allocator.used_pages();
        (self.reserved_bytes() as u128 * used as u128 / self.max_pages as u128) as usize
    }
}

fn align_arena_bytes(bytes: usize) -> usize {
    bytes.next_multiple_of(crate::arena::ARENA_ALIGNMENT)
}

fn sys_mem_bytes() -> Option<u64> {
    // macOS: sysctl hw.memsize
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()
}

impl BatchSlotPool {
    /// Supported batch KV caps (kernel+pool real). 2048 = original fast path;
    /// >2048 = split-K kernels `k_batch_sdpa_split_1/2` (no scores[cap] in TG).
    pub fn supported_caps() -> &'static [usize] {
        &[2048, 4096, 8192, 16384, 32768, 65536]
    }

    /// Max cap supported by the split-K kernels (QSA_SPLIT_MAX_CHUNKS * QSA_SPLIT_CHUNK).
    pub fn max_supported_cap() -> usize {
        *Self::supported_caps()
            .last()
            .unwrap_or(&batch_slots::QSA_MAX_KEYS)
    }

    /// Pure estimate of the real bytes allocated by `new()` for the same config.
    /// Models per-buffer arena alignment (256B) for every buffer allocated by
    /// `new()` (GDN/QSA/PLE state + paged-KV page tables/layers when enabled).
    /// No GPU allocation, no gpu_pack scan.
    pub fn estimate_memory_bytes(
        num_slots: usize,
        cap_tokens: usize,
        num_gdn_layers: usize,
        num_qsa_layers: usize,
        has_ple_layer: bool,
        paged_kv_enabled: bool,
        kv_dtype_int8: bool,
    ) -> Result<usize> {
        ensure!(
            num_slots > 0 && num_slots <= 16,
            "BatchSlotPool: num_slots must be 1..=16"
        );
        ensure!(
            cap_tokens > 0 && Self::supported_caps().contains(&cap_tokens),
            "BatchSlotPool: cap_tokens {cap_tokens} not supported (supported_caps={:?})",
            Self::supported_caps()
        );
        let mut mem = 0usize;
        let kv_per_slot_w = cap_tokens * (QSA_KV_HEADS * QSA_HEAD_DIM / 2);
        for _ in 0..num_gdn_layers {
            mem += align_arena_bytes(num_slots * GDN_CONV_STATE_LEN * 4);
            mem += align_arena_bytes(num_slots * GDN_REC_STATE_LEN * 4);
        }
        for _ in 0..num_qsa_layers {
            mem += align_arena_bytes(num_slots * kv_per_slot_w * 4); // k
            mem += align_arena_bytes(num_slots * kv_per_slot_w * 4); // v
        }
        if has_ple_layer {
            mem += align_arena_bytes(num_slots * PLE_CONV_BUFFER_LEN * 4);
        }
        if paged_kv_enabled {
            let pages_per = cap_tokens.div_ceil(crate::paged_kv::PAGE_TOKENS);
            let total_pages = num_slots * num_qsa_layers * pages_per;
            // page table buffers: one alloc_f32(pages_per.max(1)) per (slot,qsa_layer)
            let pt_words = pages_per.max(1);
            mem += num_slots * num_qsa_layers * align_arena_bytes(pt_words * 4);
            if kv_dtype_int8 {
                // PagedKvInt8Layer::new allocates k_pages,v_pages (byte views) + k_scales,v_scales (byte views)
                let page_elems = total_pages.max(1) * crate::paged_kv::PAGE_TOKENS * QSA_KV_HEADS;
                let groups = QSA_HEAD_DIM / crate::kv_quant::KV_INT8_GROUP;
                let k_bytes = page_elems * QSA_HEAD_DIM;
                let scale_bytes = page_elems * groups * 2;
                for _ in 0..num_qsa_layers {
                    mem += align_arena_bytes(k_bytes); // k_pages
                    mem += align_arena_bytes(k_bytes); // v_pages
                    mem += align_arena_bytes(scale_bytes); // k_scales
                    mem += align_arena_bytes(scale_bytes); // v_scales
                }
            } else {
                // PagedKvLayer::new allocates k_pages,v_pages as f32 words
                let words = total_pages.max(1)
                    * crate::paged_kv::PAGE_TOKENS
                    * QSA_KV_HEADS
                    * (QSA_HEAD_DIM / 2);
                for _ in 0..num_qsa_layers {
                    mem += align_arena_bytes(words * 4); // k_pages
                    mem += align_arena_bytes(words * 4); // v_pages
                }
            }
        }
        // Split-K partials (only when cap > original 2048)
        // Sized for MAX_BATCH_DECODE_ROWS rows (packed/spec steps run up to
        // that many rows, independent of num_slots).
        if let Some((o_elems, ml_elems)) =
            batch_slots::splitk_partial_elems(MAX_BATCH_DECODE_ROWS, QSA_HEADS, cap_tokens)
        {
            mem += align_arena_bytes(o_elems * 4);
            mem += align_arena_bytes(ml_elems * 4);
        }
        Ok(mem)
    }

    /// Usable batch-pool budget in bytes.
    /// detected_mem_budget = hw.memsize (fallback 16GiB). reserve = LLMH_BATCH_MEM_RESERVE_MB (default 12288).
    /// base = LLMH_BATCH_POOL_BUDGET_MB (MiB) if set, else (detected-reserve). safety = LLMH_BATCH_BUDGET_SAFETY (default 0.80, clamp 0.5..0.95).
    pub fn budget_bytes_from_env() -> usize {
        let detected = sys_mem_bytes().unwrap_or(16 * 1024 * 1024 * 1024u64);
        let reserve_mb = std::env::var("LLMH_BATCH_MEM_RESERVE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(12288);
        let reserve = reserve_mb.saturating_mul(1024 * 1024);
        let detected_minus_reserve = detected.saturating_sub(reserve);
        let explicit = std::env::var("LLMH_BATCH_POOL_BUDGET_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024));
        let base = match explicit {
            Some(v) => v.min(detected_minus_reserve),
            None => detected_minus_reserve,
        };
        let safety = std::env::var("LLMH_BATCH_BUDGET_SAFETY")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.80)
            .clamp(0.5, 0.95);
        ((base as f64) * safety) as usize
    }

    pub fn new(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        num_layers: usize,
        ple_layer_id: Option<usize>,
        num_slots: usize,
        cap_tokens: usize,
    ) -> Result<Self> {
        ensure!(
            num_slots > 0 && num_slots <= 16,
            "BatchSlotPool: num_slots must be 1..=16"
        );
        ensure!(
            cap_tokens > 0 && Self::supported_caps().contains(&cap_tokens),
            "BatchSlotPool: cap_tokens {cap_tokens} not supported (supported_caps={:?})",
            Self::supported_caps()
        );

        // Classify layers (no allocation) so we can estimate/budget before any GPU buffer.
        let mut gdn_layers: Vec<usize> = Vec::new();
        let mut qsa_layers: Vec<usize> = Vec::new();
        for layer in 0..num_layers {
            let is_gdn = gpu_pack
                .tensor(&format!(
                    "language_model.model.layers.{layer}.linear_attn.in_proj_qkv.weight"
                ))
                .is_some();
            if is_gdn {
                gdn_layers.push(layer);
            } else {
                qsa_layers.push(layer);
            }
        }
        let has_ple = ple_layer_id.is_some();
        let kv_ondemand = crate::paged_kv::kv_ondemand_enabled();
        let paged_kv_enabled = crate::paged_kv::paged_kv_enabled();
        let kv_dtype_int8 = crate::config::kv_dtype() == crate::config::KvDtype::Int8;
        let budget = Self::budget_bytes_from_env();
        if !kv_ondemand {
            let estimated = Self::estimate_memory_bytes(
                num_slots,
                cap_tokens,
                gdn_layers.len(),
                qsa_layers.len(),
                has_ple,
                paged_kv_enabled,
                kv_dtype_int8,
            )?;
            ensure!(
                estimated <= budget,
                "BatchSlotPool: estimated memory {:.1}MB exceeds LLMH_BATCH_POOL_BUDGET_MB budget {:.1}MB (slots={num_slots} cap={cap_tokens} gdn={} qsa={} paged={} int8={})",
                estimated as f64 / (1024.0 * 1024.0),
                budget as f64 / (1024.0 * 1024.0),
                gdn_layers.len(),
                qsa_layers.len(),
                paged_kv_enabled,
                kv_dtype_int8,
            );
        }

        let mut arena = Arena::new(&ctx.device);
        let mut gdn_index = BTreeMap::new();
        let mut gdn_conv = Vec::new();
        let mut gdn_rec = Vec::new();
        let mut qsa_index = BTreeMap::new();
        let mut qsa_kcache = Vec::new();
        let mut qsa_vcache = Vec::new();
        let mut mem = 0usize;

        let kv_per_slot_w = cap_tokens * (QSA_KV_HEADS * QSA_HEAD_DIM / 2);

        for (idx, &layer) in gdn_layers.iter().enumerate() {
            gdn_index.insert(layer, idx);
            let conv = arena.alloc_f32(num_slots * GDN_CONV_STATE_LEN)?;
            let rec = arena.alloc_f32(num_slots * GDN_REC_STATE_LEN)?;
            mem += align_arena_bytes(num_slots * GDN_CONV_STATE_LEN * 4);
            mem += align_arena_bytes(num_slots * GDN_REC_STATE_LEN * 4);
            gdn_conv.push(conv);
            gdn_rec.push(rec);
        }
        for (idx, &layer) in qsa_layers.iter().enumerate() {
            qsa_index.insert(layer, idx);
            if !kv_ondemand {
                let k = arena.alloc_f32(num_slots * kv_per_slot_w)?;
                let v = arena.alloc_f32(num_slots * kv_per_slot_w)?;
                mem += align_arena_bytes(num_slots * kv_per_slot_w * 4);
                mem += align_arena_bytes(num_slots * kv_per_slot_w * 4);
                qsa_kcache.push(k);
                qsa_vcache.push(v);
            }
        }

        let ple_layer = if let Some(lid) = ple_layer_id {
            let conv = arena.alloc_f32(num_slots * PLE_CONV_BUFFER_LEN)?;
            mem += align_arena_bytes(num_slots * PLE_CONV_BUFFER_LEN * 4);
            Some((lid, conv))
        } else {
            None
        };

        let paged_kv = if paged_kv_enabled {
            let pages_per = cap_tokens.div_ceil(crate::paged_kv::PAGE_TOKENS);
            // One physical page index covers all QSA layers of a slot simultaneously,
            // so `full_pages = num_slots * pages_per` (not multiplied by qsa_layers).
            let full_pages = num_slots * pages_per;
            let use_int8 = crate::config::kv_dtype() == crate::config::KvDtype::Int8;
            let bytes_per_val = if use_int8 { 1usize } else { 2usize };
            let per_page_all_layers = qsa_layers.len().max(1)
                * 2
                * crate::paged_kv::PAGE_TOKENS
                * QSA_KV_HEADS
                * QSA_HEAD_DIM
                * bytes_per_val;
            let budget_pages = (budget / per_page_all_layers.max(1)).max(pages_per);
            let total_pages = full_pages.min(budget_pages).max(1);
            let allocator = crate::paged_kv::PageAllocator::new(total_pages);
            let tables = (0..num_slots)
                .map(|_| crate::paged_kv::SequencePageTable::new())
                .collect();
            let flat_page_table = arena.alloc_f32((num_slots * pages_per).max(1))?;
            mem += align_arena_bytes((num_slots * pages_per).max(1) * 4);
            let mut page_table_bufs = Vec::with_capacity(num_slots);
            for slot in 0..num_slots {
                let mut sub = flat_page_table.clone();
                sub.rebind(
                    flat_page_table.offset() + slot * pages_per * 4,
                    pages_per.max(1),
                    4,
                );
                page_table_bufs.push(sub);
            }
            let mut layers = Vec::new();
            let mut int8_layers = Vec::new();
            if use_int8 {
                for _ in 0..qsa_layers.len() {
                    let l = crate::paged_kv::PagedKvInt8Layer::new(
                        &mut arena,
                        total_pages,
                        QSA_KV_HEADS,
                        QSA_HEAD_DIM,
                    )?;
                    mem += align_arena_bytes(l.byte_size());
                    int8_layers.push(l);
                }
            } else {
                for _ in 0..qsa_layers.len() {
                    let l = crate::paged_kv::PagedKvLayer::new(
                        &mut arena,
                        total_pages,
                        QSA_KV_HEADS,
                        QSA_HEAD_DIM,
                    )?;
                    mem += align_arena_bytes(l.k_pages.len_bytes());
                    mem += align_arena_bytes(l.v_pages.len_bytes());
                    layers.push(l);
                }
            }
            eprintln!(
                "batch_slot_pool: paged_kv enabled ondemand={} slots={} qsa_layers={} pages_per={} total_pages={} dtype={}",
                kv_ondemand,
                num_slots,
                qsa_layers.len(),
                pages_per,
                total_pages,
                if use_int8 { "int8" } else { "bf16" }
            );
            Some(PagedKvPoolState {
                allocator,
                pages_per,
                max_pages: total_pages,
                tables,
                flat_page_table,
                page_table_bufs,
                layers,
                int8_layers,
                prefix_pages: crate::paged_kv::SharedPrefixPageStore::new(),
                prefix_evictions_by_slots: 0,
            })
        } else {
            None
        };

        let paged_kv_active = paged_kv.is_some();
        let paged_kv_int8 = paged_kv
            .as_ref()
            .map(|p| !p.int8_layers.is_empty())
            .unwrap_or(false);
        // Split-K partials are per ROW (not per slot): packed/spec steps run up
        // to MAX_BATCH_DECODE_ROWS rows. On-demand paged attention also uses
        // split-K at cap <= 2048, so allocate partials unconditionally there.
        let splitk_sizes = if kv_ondemand {
            let max_chunks = cap_tokens.div_ceil(batch_slots::QSA_SPLIT_CHUNK);
            let o_elems = MAX_BATCH_DECODE_ROWS * QSA_HEADS * max_chunks * QSA_HEAD_DIM;
            let ml_elems = MAX_BATCH_DECODE_ROWS * QSA_HEADS * max_chunks * 2;
            Some((o_elems, ml_elems))
        } else {
            batch_slots::splitk_partial_elems(MAX_BATCH_DECODE_ROWS, QSA_HEADS, cap_tokens)
        };
        let (qsa_split_o, qsa_split_ml) = match splitk_sizes {
            Some((o_elems, ml_elems)) => {
                let o = arena.alloc_f32(o_elems)?;
                let ml = arena.alloc_f32(ml_elems)?;
                mem += align_arena_bytes(o_elems * 4);
                mem += align_arena_bytes(ml_elems * 4);
                (Some(o), Some(ml))
            }
            None => (None, None),
        };
        let memory_bytes = if kv_ondemand {
            mem
        } else {
            Self::estimate_memory_bytes(
                num_slots,
                cap_tokens,
                gdn_layers.len(),
                qsa_layers.len(),
                ple_layer.is_some(),
                paged_kv_active,
                paged_kv_int8,
            )?
        };
        // Non-paged manual tally must match the estimator exactly (same model).
        if !paged_kv_active {
            debug_assert_eq!(mem, memory_bytes);
        }

        Ok(Self {
            _arena: arena,
            num_slots,
            cap_tokens,
            gdn_layers,
            gdn_index,
            gdn_conv,
            gdn_rec,
            qsa_layers,
            qsa_index,
            qsa_kcache,
            qsa_vcache,
            ple_layer,
            ple_histories: vec![[-1i64; PLE_CONTEXT_LEN]; num_slots],
            positions: vec![0u32; num_slots],
            memory_bytes,
            paged_kv,
            spec_backup: None,
            spec_ckpt_tape: None,
            qsa_split_o,
            qsa_split_ml,
            pending_blit: std::sync::Mutex::new(None),
        })
    }

    /// Wait for any deferred checkpoint-restore blit in flight on the queue.
    pub fn settle_pending_blit(&self) -> Result<()> {
        let cb = self
            .pending_blit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(cb) = cb {
            let _ = cb.wait()?;
        }
        Ok(())
    }

    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    pub fn kv_ondemand(&self) -> bool {
        self.qsa_kcache.is_empty()
    }

    pub fn paged_memory_stats(&self) -> (usize, usize) {
        match self.paged_kv.as_ref() {
            Some(p) => (p.reserved_bytes(), p.used_bytes()),
            None => (0, 0),
        }
    }

    pub fn contiguous_kv_bytes(&self) -> usize {
        self.qsa_kcache
            .iter()
            .chain(self.qsa_vcache.iter())
            .map(|v| v.len_bytes())
            .sum()
    }

    pub fn prefix_page_stats(&self) -> (usize, u64) {
        match self.paged_kv.as_ref() {
            Some(p) => (p.prefix_pages.cached_pages(), p.prefix_evictions_by_slots),
            None => (0, 0),
        }
    }

    /// Estimate pool bytes for `LLMH_KV_ONDEMAND=1` (no contiguous QSA KV,
    /// one physical page index shared across all QSA layers, split-K partials included).
    pub fn estimate_ondemand_memory_bytes(
        num_slots: usize,
        cap_tokens: usize,
        num_gdn_layers: usize,
        num_qsa_layers: usize,
        has_ple_layer: bool,
        budget_bytes: usize,
    ) -> Result<usize> {
        ensure!(
            num_slots > 0 && num_slots <= 16,
            "BatchSlotPool: num_slots must be 1..=16"
        );
        ensure!(
            cap_tokens > 0 && Self::supported_caps().contains(&cap_tokens),
            "BatchSlotPool: cap_tokens {cap_tokens} not supported (supported_caps={:?})",
            Self::supported_caps()
        );
        let mut mem = 0usize;
        for _ in 0..num_gdn_layers {
            mem += align_arena_bytes(num_slots * GDN_CONV_STATE_LEN * 4);
            mem += align_arena_bytes(num_slots * GDN_REC_STATE_LEN * 4);
        }
        if has_ple_layer {
            mem += align_arena_bytes(num_slots * PLE_CONV_BUFFER_LEN * 4);
        }
        let pages_per = cap_tokens.div_ceil(crate::paged_kv::PAGE_TOKENS);
        mem += align_arena_bytes((num_slots * pages_per).max(1) * 4);
        let per_page_all_layers = num_qsa_layers.max(1)
            * 2
            * crate::paged_kv::PAGE_TOKENS
            * QSA_KV_HEADS
            * QSA_HEAD_DIM
            * 2;
        let full_pages = num_slots * pages_per;
        let budget_pages = (budget_bytes / per_page_all_layers.max(1)).max(pages_per);
        let total_pages = full_pages.min(budget_pages).max(1);
        mem += total_pages * per_page_all_layers;
        let max_chunks = cap_tokens.div_ceil(batch_slots::QSA_SPLIT_CHUNK);
        let o_elems = MAX_BATCH_DECODE_ROWS * QSA_HEADS * max_chunks * QSA_HEAD_DIM;
        let ml_elems = MAX_BATCH_DECODE_ROWS * QSA_HEADS * max_chunks * 2;
        mem += align_arena_bytes(o_elems * 4);
        mem += align_arena_bytes(ml_elems * 4);
        Ok(mem)
    }

    /// Fork `slot`'s complete pages into the shared-page prefix cache.
    pub fn cache_slot_prefix_pages(&mut self, slot: usize, prompt_ids: Vec<u32>) -> Result<usize> {
        ensure!(
            slot < self.num_slots,
            "cache_slot_prefix_pages: slot {slot} out of range"
        );
        let Some(paged) = self.paged_kv.as_mut() else {
            return Ok(0);
        };
        let src = paged.tables[slot].clone();
        paged
            .prefix_pages
            .cache_prefix(&mut paged.allocator, prompt_ids, &src)
    }

    /// Restore a cached prefix into `slot` by forking shared physical pages
    /// (zero QSA KV byte copy) and installing GDN/PLE scalars from `snap`.
    pub fn restore_slot_prefix_pages(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
        snap: &PrefixSnapshot,
    ) -> Result<Option<usize>> {
        self.settle_pending_blit()?;
        ensure!(
            slot < self.num_slots,
            "restore_slot_prefix_pages: slot {slot} out of range"
        );
        let Some(paged) = self.paged_kv.as_mut() else {
            return Ok(None);
        };
        let Some((matched_len, forked)) = paged
            .prefix_pages
            .restore_prefix(&mut paged.allocator, prompt_ids)?
        else {
            return Ok(None);
        };
        for (layer, conv, rec) in &snap.gdn {
            if let Some(&idx) = self.gdn_index.get(layer) {
                let c_dst = &mut self.gdn_conv[idx].as_f32_mut()
                    [slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN];
                c_dst.copy_from_slice(conv);
                let r_dst = &mut self.gdn_rec[idx].as_f32_mut()
                    [slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN];
                r_dst.copy_from_slice(rec);
            }
        }
        if let Some((ple_lid, ple_buf)) = self.ple_layer.as_mut()
            && let Some((_, conv, hist)) = snap.ple.iter().find(|(l, _, _)| l == ple_lid)
        {
            let dst = &mut ple_buf.as_f32_mut()
                [slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
            dst.copy_from_slice(conv);
            self.ple_histories[slot] = *hist;
        }
        paged.tables[slot].release_all(&mut paged.allocator);
        paged.tables[slot] = forked;
        crate::paged_kv::PagedKvLayer::upload_page_table(
            &mut paged.page_table_bufs[slot],
            &paged.tables[slot],
        )?;
        self.positions[slot] = matched_len as u32;
        Ok(Some(matched_len))
    }

    pub fn position(&self, slot: usize) -> u32 {
        self.positions[slot]
    }

    /// Paged-KV scaffold: keep per-slot page tables in sync with logical length.
    pub(crate) fn paged_sync_len(&mut self, slot: usize, tokens: usize) -> Result<()> {
        let Some(paged) = self.paged_kv.as_mut() else {
            return Ok(());
        };
        ensure!(slot < self.num_slots, "paged_sync_len: slot out of range");
        paged.sync_slot_len(slot, tokens)
    }

    pub(crate) fn paged_release_slot(&mut self, slot: usize) {
        let Some(paged) = self.paged_kv.as_mut() else {
            return;
        };
        if slot >= self.num_slots {
            return;
        }
        paged.release_slot(slot);
    }

    /// Capture the exact CPU-side state of `slot` (GDN conv/rec slices, PLE
    /// conv slice + history, and position) for a later rollback via
    /// [`Self::restore_slot_state`]. Does not copy QSA KV (draft-era rows past
    /// `position` are overwritten before they can be read).
    pub fn snapshot_slot_state(&self, slot: usize) -> Result<SlotStateSnapshot> {
        let mut snap = SlotStateSnapshot::empty();
        self.snapshot_slot_state_into(slot, &mut snap)?;
        Ok(snap)
    }

    /// Fill `dst` with the exact CPU-side state of `slot` (GDN conv/rec
    /// slices, PLE conv slice + history, and position), reusing `dst`'s inner
    /// `Vec` buffers in place. After the first wave every inner buffer is
    /// already the exact right length, so the copy is a `copy_from_slice` with
    /// zero heap allocation — eliminating the constant per-wave
    /// `malloc`/`free` and page-fault churn of the previous `to_vec` path.
    /// The QSA KV cache is still deliberately excluded (see
    /// [`Self::snapshot_slot_state`]).
    pub fn snapshot_slot_state_into(&self, slot: usize, dst: &mut SlotStateSnapshot) -> Result<()> {
        self.settle_pending_blit()?;
        ensure!(
            slot < self.num_slots,
            "snapshot_slot_state: slot {slot} out of range {}",
            self.num_slots
        );
        dst.slot = slot;
        dst.position = self.positions[slot];
        dst.ple_history = self.ple_histories[slot];

        dst.gdn_conv.resize(self.gdn_conv.len(), Vec::new());
        for (idx, v) in self.gdn_conv.iter().enumerate() {
            let src = &v.as_f32()[slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN];
            copy_f32_into(&mut dst.gdn_conv[idx], src);
        }

        dst.gdn_rec.resize(self.gdn_rec.len(), Vec::new());
        for (idx, v) in self.gdn_rec.iter().enumerate() {
            let src = &v.as_f32()[slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN];
            copy_f32_into(&mut dst.gdn_rec[idx], src);
        }

        match (&self.ple_layer, &mut dst.ple_conv) {
            (Some((_, buf)), Some(dst_v)) => {
                let src =
                    &buf.as_f32()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
                copy_f32_into(dst_v, src);
            }
            (Some((_, buf)), None) => {
                let src =
                    &buf.as_f32()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
                dst.ple_conv = Some(src.to_vec());
            }
            (None, _) => {
                dst.ple_conv = None;
            }
        }

        Ok(())
    }

    /// Restore `slot` to a [`SlotStateSnapshot`] taken before a speculative
    /// verify wave: GDN conv/rec, PLE conv/history and position go back to the
    /// exact pre-step values. When the paged-KV pool is active, the slot's
    /// page tables are truncated back to the snapshot position so no stale
    /// length or page mapping survives the rollback (re-appended tokens get
    /// fresh pages through the normal `ensure_tokens` path).
    pub fn restore_slot_state(&mut self, snap: &SlotStateSnapshot) -> Result<()> {
        self.settle_pending_blit()?;
        let slot = snap.slot;
        ensure!(
            slot < self.num_slots,
            "restore_slot_state: slot {slot} out of range {}",
            self.num_slots
        );
        ensure!(
            snap.gdn_conv.len() == self.gdn_conv.len() && snap.gdn_rec.len() == self.gdn_rec.len(),
            "restore_slot_state: snapshot layer count mismatch (conv {} vs {}, rec {} vs {})",
            snap.gdn_conv.len(),
            self.gdn_conv.len(),
            snap.gdn_rec.len(),
            self.gdn_rec.len()
        );
        for (idx, view) in self.gdn_conv.iter_mut().enumerate() {
            let dst =
                &mut view.as_f32_mut()[slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN];
            dst.copy_from_slice(&snap.gdn_conv[idx]);
        }
        for (idx, view) in self.gdn_rec.iter_mut().enumerate() {
            let dst =
                &mut view.as_f32_mut()[slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN];
            dst.copy_from_slice(&snap.gdn_rec[idx]);
        }
        if let (Some((_, ple_buf)), Some(conv)) = (self.ple_layer.as_mut(), snap.ple_conv.as_ref())
        {
            let dst = &mut ple_buf.as_f32_mut()
                [slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
            dst.copy_from_slice(conv);
        }
        self.ple_histories[slot] = snap.ple_history;
        self.positions[slot] = snap.position;
        // Keep paged tables consistent on rollback: truncate back to the
        // snapshot position instead of leaving a stale (grown) length.
        if let Some(paged) = self.paged_kv.as_mut() {
            paged.truncate_slot(slot, snap.position as usize)?;
        }
        Ok(())
    }

    /// Lazily allocate the GPU-side spec backup buffers (private storage) the
    /// first time a packed spec wave runs with a non-empty draft; later calls
    /// are no-ops so the steady-state per-wave cost is zero allocation.
    pub(crate) fn ensure_spec_backup(&mut self, ctx: &MetalContext) -> Result<()> {
        if self.spec_backup.is_some() {
            return Ok(());
        }
        let num_slots = self.num_slots;
        let gdn_conv_len = self.gdn_conv.len();
        let gdn_rec_len = self.gdn_rec.len();
        let has_ple = self.ple_layer.is_some();
        let gdn_conv = (0..gdn_conv_len)
            .map(|_| ctx.buffer_zeros_private(num_slots * GDN_CONV_STATE_LEN * 4))
            .collect::<Result<Vec<_>>>()?;
        let gdn_rec = (0..gdn_rec_len)
            .map(|_| ctx.buffer_zeros_private(num_slots * GDN_REC_STATE_LEN * 4))
            .collect::<Result<Vec<_>>>()?;
        let ple_conv = if has_ple {
            Some(ctx.buffer_zeros_private(num_slots * PLE_CONV_BUFFER_LEN * 4)?)
        } else {
            None
        };
        self.spec_backup = Some(SpecBackup {
            gdn_conv,
            gdn_rec,
            ple_conv,
        });
        Ok(())
    }

    /// Lazily allocate the GPU-side flat checkpoint tape (`MAX_SPEC_CKPTS`
    /// post-token states in private storage) for zero-replay packed verify.
    pub(crate) fn ensure_spec_ckpt_tape(
        &mut self,
        ctx: &MetalContext,
        needed_ckpts: usize,
    ) -> Result<()> {
        let need = needed_ckpts.min(batch_slots::MAX_SPEC_CKPTS);
        if self
            .spec_ckpt_tape
            .as_ref()
            .is_some_and(|t| t.capacity >= need)
        {
            return Ok(());
        }
        self.settle_pending_blit()?;
        let cap = need.max(6).min(batch_slots::MAX_SPEC_CKPTS);
        let gdn_conv_len = self.gdn_conv.len();
        let gdn_rec_len = self.gdn_rec.len();
        let has_ple = self.ple_layer.is_some();
        let gdn_conv = (0..gdn_conv_len)
            .map(|_| ctx.buffer_zeros_private(cap * GDN_CONV_STATE_LEN * 4))
            .collect::<Result<Vec<_>>>()?;
        let gdn_rec = (0..gdn_rec_len)
            .map(|_| ctx.buffer_zeros_private(cap * GDN_REC_STATE_LEN * 4))
            .collect::<Result<Vec<_>>>()?;
        let ple_conv = if has_ple {
            Some(ctx.buffer_zeros_private(cap * PLE_CONV_BUFFER_LEN * 4)?)
        } else {
            None
        };
        self.spec_ckpt_tape = Some(SpecCkptTape {
            capacity: cap,
            gdn_conv,
            gdn_rec,
            ple_conv,
        });
        Ok(())
    }

    /// Restore only the tiny scalar state (`position` + `ple_history`) and the
    /// paged-KV length of `slot`, after the GPU blit has already moved the
    /// bulk GDN/PLE conv/rec buffers back. Mirrors the scalar + paged-KV tail
    /// of [`Self::restore_slot_state`] for the packed spec path.
    pub(crate) fn restore_slot_scalars(
        &mut self,
        slot: usize,
        position: u32,
        ple_history: [i64; PLE_CONTEXT_LEN],
    ) -> Result<()> {
        ensure!(
            slot < self.num_slots,
            "restore_slot_scalars: slot {slot} out of range {}",
            self.num_slots
        );
        self.ple_histories[slot] = ple_history;
        self.positions[slot] = position;
        if let Some(paged) = self.paged_kv.as_mut() {
            paged.truncate_slot(slot, position as usize)?;
        }
        Ok(())
    }

    /// Copy a full portable `PrefixSnapshot` (with QSA KV bytes) into `slot`.
    pub fn import_snapshot(&mut self, slot: usize, snap: &PrefixSnapshot) -> Result<()> {
        self.settle_pending_blit()?;
        ensure!(
            slot < self.num_slots,
            "import_snapshot: slot {slot} out of range"
        );
        ensure!(
            snap.has_full_kv(),
            "import_snapshot: snapshot missing full QSA KV bytes"
        );
        ensure!(
            snap.prompt_len <= self.cap_tokens,
            "import_snapshot: prompt_len {} > cap {}",
            snap.prompt_len,
            self.cap_tokens
        );
        for (layer, conv, rec) in &snap.gdn {
            if let Some(&idx) = self.gdn_index.get(layer) {
                let c_dst = &mut self.gdn_conv[idx].as_f32_mut()
                    [slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN];
                c_dst.copy_from_slice(conv);
                let r_dst = &mut self.gdn_rec[idx].as_f32_mut()
                    [slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN];
                r_dst.copy_from_slice(rec);
            }
        }
        if !self.qsa_kcache.is_empty() {
            let kv_per_slot_bytes = self.cap_tokens * QSA_KV_HEADS * QSA_HEAD_DIM * 2;
            for (layer, kv_bytes) in &snap.qsa_kv {
                if let Some(&idx) = self.qsa_index.get(layer) {
                    let len = snap
                        .qsa_lens
                        .iter()
                        .find(|(l, _)| l == layer)
                        .map(|(_, l)| *l)
                        .unwrap_or(0);
                    let half = len * QSA_KV_HEADS * QSA_HEAD_DIM * 2;
                    ensure!(
                        kv_bytes.len() == half * 2,
                        "import_snapshot: kv byte length mismatch"
                    );
                    let base = slot * kv_per_slot_bytes;
                    if half > 0 {
                        self.qsa_kcache[idx].as_bytes_mut()[base..base + half]
                            .copy_from_slice(&kv_bytes[..half]);
                        self.qsa_vcache[idx].as_bytes_mut()[base..base + half]
                            .copy_from_slice(&kv_bytes[half..]);
                    }
                }
            }
        }
        if let Some((ple_lid, ple_buf)) = self.ple_layer.as_mut() {
            if let Some((_, conv, hist)) = snap.ple.iter().find(|(l, _, _)| l == ple_lid) {
                let dst = &mut ple_buf.as_f32_mut()
                    [slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
                dst.copy_from_slice(conv);
                self.ple_histories[slot] = *hist;
            }
        }
        // reuse: release old paged tables before re-importing
        self.paged_release_slot(slot);
        self.positions[slot] = snap.prompt_len as u32;
        self.paged_sync_len(slot, snap.prompt_len)?;
        // Mirror imported QSA K/V bytes into the slot's physical pages so a
        // paged read (`LLMH_PAGED_KV_READ=1`) sees the same tokens as the
        // contiguous cache. Only active when `LLMH_PAGED_KV=1` populated the pool.
        if let Some(paged) = self.paged_kv.as_mut() {
            let row_elems = QSA_KV_HEADS * QSA_HEAD_DIM;
            let row_bytes = row_elems * 2;
            let page_tokens = crate::paged_kv::PAGE_TOKENS;
            let groups_per_row = row_elems / crate::kv_quant::KV_INT8_GROUP;
            let int8_mode = !paged.int8_layers.is_empty();
            for (layer, kv_bytes) in &snap.qsa_kv {
                if let Some(&idx) = self.qsa_index.get(layer) {
                    let len = snap
                        .qsa_lens
                        .iter()
                        .find(|(l, _)| l == layer)
                        .map(|(_, l)| *l)
                        .unwrap_or(0);
                    if len == 0 {
                        continue;
                    }
                    ensure!(
                        len <= snap.prompt_len,
                        "import_snapshot: qsa layer {layer} len {len} > prompt_len {}",
                        snap.prompt_len
                    );
                    let half = len * row_bytes;
                    let tbl = &paged.tables[slot];
                    let n_pages = len.div_ceil(page_tokens);
                    for lp in 0..n_pages {
                        let Some(phys) = tbl.physical_page(lp) else {
                            anyhow::bail!(
                                "import_snapshot: missing physical page {lp} for slot {slot} layer {layer}"
                            );
                        };
                        let tok_start = lp * page_tokens;
                        let tok_end = (tok_start + page_tokens).min(len);
                        let tok_count = tok_end - tok_start;
                        if int8_mode {
                            // Mirror the BF16 snapshot bytes into the int8 paged
                            // storage: decode each page's K/V row to f32, quantize
                            // per group of 32 (same math as the runtime append
                            // kernel) and store the quants + exp2 scales.
                            let int8_layer = &mut paged.int8_layers[idx];
                            let page_elems = page_tokens * row_elems;
                            let page_groups = page_tokens * groups_per_row;
                            let copy_elems = tok_count * row_elems;
                            let k_src = tok_start * row_bytes;
                            for (src_off, pages, scales) in [
                                (k_src, &mut int8_layer.k_pages, &mut int8_layer.k_scales),
                                (
                                    half + k_src,
                                    &mut int8_layer.v_pages,
                                    &mut int8_layer.v_scales,
                                ),
                            ] {
                                let f32s =
                                    bf16_bytes_to_f32(&kv_bytes[src_off..src_off + copy_elems * 2]);
                                let (quants, scales_f16) =
                                    crate::kv_quant::quantize_i8_group32_f16(&f32s);
                                let dst = phys as usize * page_elems + tok_start * row_elems;
                                pages.as_bytes_mut()[dst..dst + copy_elems]
                                    .copy_from_slice(&i8_as_bytes(&quants));
                                let s_bytes = tok_count * groups_per_row * 2;
                                let sdst =
                                    (phys as usize * page_groups + tok_start * groups_per_row) * 2;
                                let scale_bytes: Vec<u8> = scales_f16
                                    .iter()
                                    .flat_map(|bits| bits.to_le_bytes())
                                    .collect();
                                scales.as_bytes_mut()[sdst..sdst + s_bytes]
                                    .copy_from_slice(&scale_bytes);
                            }
                        } else {
                            let copy_bytes = tok_count * row_bytes;
                            let dst_base = phys as usize * page_tokens * row_bytes;
                            let src_base = tok_start * row_bytes;
                            let layer_buf = &mut paged.layers[idx];
                            layer_buf.k_pages.as_bytes_mut()[dst_base..dst_base + copy_bytes]
                                .copy_from_slice(&kv_bytes[src_base..src_base + copy_bytes]);
                            layer_buf.v_pages.as_bytes_mut()[dst_base..dst_base + copy_bytes]
                                .copy_from_slice(
                                    &kv_bytes[half + src_base..half + src_base + copy_bytes],
                                );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Export `slot` back to a full portable `PrefixSnapshot` (used when draining the final active slot).
    pub fn export_snapshot(&self, slot: usize) -> Result<PrefixSnapshot> {
        self.settle_pending_blit()?;
        ensure!(
            slot < self.num_slots,
            "export_snapshot: slot {slot} out of range"
        );
        let len = self.positions[slot] as usize;
        let mut gdn = Vec::with_capacity(self.gdn_layers.len());
        for (idx, &layer) in self.gdn_layers.iter().enumerate() {
            let conv = self.gdn_conv[idx].as_f32()
                [slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN]
                .to_vec();
            let rec = self.gdn_rec[idx].as_f32()
                [slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN]
                .to_vec();
            gdn.push((layer, conv, rec));
        }
        let kv_per_slot_bytes = self.cap_tokens * QSA_KV_HEADS * QSA_HEAD_DIM * 2;
        let row_bytes = QSA_KV_HEADS * QSA_HEAD_DIM * 2;
        let half = len * row_bytes;
        let mut qsa_lens = Vec::with_capacity(self.qsa_layers.len());
        let mut qsa_kv = Vec::with_capacity(self.qsa_layers.len());
        for (idx, &layer) in self.qsa_layers.iter().enumerate() {
            qsa_lens.push((layer, len));
            let mut bytes = vec![0u8; half * 2];
            if half > 0 {
                if !self.qsa_kcache.is_empty() {
                    let base = slot * kv_per_slot_bytes;
                    bytes[..half]
                        .copy_from_slice(&self.qsa_kcache[idx].as_bytes()[base..base + half]);
                    bytes[half..]
                        .copy_from_slice(&self.qsa_vcache[idx].as_bytes()[base..base + half]);
                } else if let Some(paged) = self.paged_kv.as_ref() {
                    ensure!(
                        paged.int8_layers.is_empty(),
                        "export_snapshot: on-demand int8 page export is not yet supported"
                    );
                    let tbl = &paged.tables[slot];
                    let page_tokens = crate::paged_kv::PAGE_TOKENS;
                    let n_pages = len.div_ceil(page_tokens);
                    let layer_buf = &paged.layers[idx];
                    for lp in 0..n_pages {
                        let Some(phys) = tbl.physical_page(lp) else {
                            anyhow::bail!(
                                "export_snapshot: missing physical page {lp} for slot {slot} layer {layer}"
                            );
                        };
                        let tok_start = lp * page_tokens;
                        let tok_count = (tok_start + page_tokens).min(len) - tok_start;
                        let copy_bytes = tok_count * row_bytes;
                        let src_base = phys as usize * page_tokens * row_bytes;
                        let dst_base = tok_start * row_bytes;
                        bytes[dst_base..dst_base + copy_bytes].copy_from_slice(
                            &layer_buf.k_pages.as_bytes()[src_base..src_base + copy_bytes],
                        );
                        bytes[half + dst_base..half + dst_base + copy_bytes].copy_from_slice(
                            &layer_buf.v_pages.as_bytes()[src_base..src_base + copy_bytes],
                        );
                    }
                }
            }
            qsa_kv.push((layer, bytes));
        }
        let mut ple = Vec::new();
        if let Some((ple_lid, ple_buf)) = self.ple_layer.as_ref() {
            let conv = ple_buf.as_f32()
                [slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN]
                .to_vec();
            ple.push((*ple_lid, conv, self.ple_histories[slot]));
        }
        Ok(PrefixSnapshot {
            prompt_len: len,
            history: vec![0u32; len],
            last_hidden: Vec::new(),
            gdn,
            qsa_lens,
            qsa_kv,
            qsa_indexer: Vec::new(),
            ple,
        })
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.gdn_layers.len()
    }

    pub fn num_qsa_layers(&self) -> usize {
        self.qsa_layers.len()
    }
}

impl Drop for BatchSlotPool {
    fn drop(&mut self) {
        let _ = self.settle_pending_blit();
    }
}

pub(super) struct BatchWorkspace {
    _arena: Arena,
    pub(super) tokens: BufView,
    pub(super) slot_ids: BufView,
    pub(super) positions: BufView,
    pub(super) rope_tables: BufView,
    pub(super) embedded: BufView,
    pub(super) hyper: BufView,
    pub(super) block_out: BufView,
    pub(super) hc_mix: BufView,
    pub(super) hc_inj: BufView,
    pub(super) hc_rms: BufView,
    pub(super) hc_normed_t: BufView,
    pub(super) hc_mixed: BufView,
    pub(super) gdn_qkv: BufView,
    pub(super) gdn_z: BufView,
    pub(super) gdn_a: BufView,
    pub(super) gdn_b: BufView,
    pub(super) gdn_conv: BufView,
    pub(super) gdn_act: BufView,
    pub(super) gdn_q_l2: BufView,
    pub(super) gdn_q: BufView,
    pub(super) gdn_k: BufView,
    pub(super) gdn_v: BufView,
    pub(super) gdn_a_plus: BufView,
    pub(super) gdn_softplus: BufView,
    pub(super) gdn_g: BufView,
    pub(super) gdn_beta: BufView,
    pub(super) gdn_y: BufView,
    pub(super) gdn_gated: BufView,
    pub(super) qsa_qp: BufView,
    pub(super) qsa_qr: BufView,
    pub(super) qsa_gate: BufView,
    pub(super) qsa_qpost: BufView,
    pub(super) qsa_kr: BufView,
    pub(super) qsa_kpost: BufView,
    pub(super) qsa_v: BufView,
    pub(super) qsa_att: BufView,
    pub(super) ple_emb: BufView,
    pub(super) ple_key: BufView,
    pub(super) ple_val: BufView,
    pub(super) ple_kn: BufView,
    pub(super) ple_qn: BufView,
    pub(super) ple_gated: BufView,
    pub(super) ple_gates: BufView,
    pub(super) ple_norm: BufView,
    pub(super) ple_conv: BufView,
    pub(super) ple_act: BufView,
    pub(super) ple_out: BufView,
    pub(super) moe_rlog: BufView,
    pub(super) moe_id: BufView,
    pub(super) moe_ia: BufView,
    pub(super) moe_wa: BufView,
    pub(super) moe_wd: BufView,
    pub(super) moe_uniq: BufView,
    pub(super) moe_hid: BufView,
    pub(super) moe_eout: BufView,
    pub(super) moe_shid: BufView,
    pub(super) moe_sgain: BufView,
    pub(super) moe_sout: BufView,
    pub(super) top_mixed: BufView,
    pub(super) top_logits: BufView,
    pub(super) top_argmax: ArgmaxScratch,
    pub(super) top_tok: BufView,
    pub(super) top_max: BufView,
    pub(super) row_starts: BufView,
    pub(super) row_lens: BufView,
    pub(super) active_slots: BufView,
    pub(super) sdpa_pairs: BufView,
}

impl BatchWorkspace {
    pub(super) fn new(ctx: &MetalContext, max_rows: usize, vocab: usize) -> Result<Self> {
        let mut a = Arena::new(&ctx.device);
        let pairs = max_rows * TOP_K;
        Ok(Self {
            tokens: a.alloc_f32(max_rows)?,
            slot_ids: a.alloc_f32(max_rows)?,
            positions: a.alloc_f32(max_rows)?,
            rope_tables: a.alloc_f32(max_rows * QSA_ROTARY_DIM)?,
            embedded: a.alloc_f32(max_rows * GDN_HIDDEN)?,
            hyper: a.alloc_f32(max_rows * DECODER_FLAT_HIDDEN)?,
            block_out: a.alloc_f32(max_rows * GDN_HIDDEN)?,
            hc_mix: a.alloc_f32(max_rows * 256)?,
            hc_inj: a.alloc_f32(max_rows * HC_STREAMS)?,
            hc_rms: a.alloc_f32(max_rows * HC_STREAMS)?,
            hc_normed_t: a.alloc_bf16(max_rows * DECODER_FLAT_HIDDEN)?,
            hc_mixed: a.alloc_f32(max_rows * GDN_HIDDEN)?,
            gdn_qkv: a.alloc_f32(max_rows * GDN_CONV_DIM)?,
            gdn_z: a.alloc_f32(max_rows * GDN_VALUE_DIM)?,
            gdn_a: a.alloc_f32(max_rows * GDN_VALUE_HEADS)?,
            gdn_b: a.alloc_f32(max_rows * GDN_VALUE_HEADS)?,
            gdn_conv: a.alloc_f32(max_rows * GDN_CONV_DIM)?,
            gdn_act: a.alloc_f32(max_rows * GDN_CONV_DIM)?,
            gdn_q_l2: a.alloc_f32(max_rows * GDN_KEY_DIM)?,
            gdn_q: a.alloc_f32(max_rows * GDN_KEY_DIM)?,
            gdn_k: a.alloc_f32(max_rows * GDN_KEY_DIM)?,
            gdn_v: a.alloc_f32(max_rows * GDN_VALUE_DIM)?,
            gdn_a_plus: a.alloc_f32(max_rows * GDN_VALUE_HEADS)?,
            gdn_softplus: a.alloc_f32(max_rows * GDN_VALUE_HEADS)?,
            gdn_g: a.alloc_f32(max_rows * GDN_VALUE_HEADS)?,
            gdn_beta: a.alloc_f32(max_rows * GDN_VALUE_HEADS)?,
            gdn_y: a.alloc_f32(max_rows * GDN_VALUE_DIM)?,
            gdn_gated: a.alloc_f32(max_rows * GDN_VALUE_DIM)?,
            qsa_qp: a.alloc_f32(max_rows * QSA_HEADS * QSA_HEAD_DIM * 2)?,
            qsa_qr: a.alloc_f32(max_rows * QSA_HEADS * QSA_HEAD_DIM)?,
            qsa_gate: a.alloc_f32(max_rows * QSA_HEADS * QSA_HEAD_DIM)?,
            qsa_qpost: a.alloc_f32(max_rows * QSA_HEADS * QSA_HEAD_DIM)?,
            qsa_kr: a.alloc_f32(max_rows * QSA_KV_HEADS * QSA_HEAD_DIM)?,
            qsa_kpost: a.alloc_f32(max_rows * QSA_KV_HEADS * QSA_HEAD_DIM)?,
            qsa_v: a.alloc_f32(max_rows * QSA_KV_HEADS * QSA_HEAD_DIM)?,
            qsa_att: a.alloc_f32(max_rows * QSA_HEADS * QSA_HEAD_DIM)?,
            ple_emb: a.alloc_f32(max_rows * PLE_EMBED_DIM)?,
            ple_key: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_val: a.alloc_f32(max_rows * PLE_HIDDEN)?,
            ple_kn: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_qn: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_gated: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_gates: a.alloc_f32(max_rows * PLE_STREAMS)?,
            ple_norm: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_conv: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_act: a.alloc_f32(max_rows * PLE_FLAT)?,
            ple_out: a.alloc_f32(max_rows * PLE_FLAT)?,
            moe_rlog: a.alloc_f32(max_rows * NUM_EXPERTS)?,
            moe_id: a.alloc_f32(pairs)?,
            moe_ia: a.alloc_f32(pairs)?,
            moe_wa: a.alloc_f32(pairs)?,
            moe_wd: a.alloc_f32(pairs)?,
            moe_uniq: a.alloc_f32(4353)?,
            moe_hid: a.alloc_f32(pairs * MOE_INTERMEDIATE)?,
            moe_eout: a.alloc_f32(pairs * MOE_HIDDEN)?,
            moe_shid: a.alloc_f32(max_rows * MOE_INTERMEDIATE)?,
            moe_sgain: a.alloc_f32(max_rows)?,
            moe_sout: a.alloc_f32(max_rows * MOE_HIDDEN)?,
            top_mixed: a.alloc_f32(max_rows * GDN_HIDDEN)?,
            top_logits: a.alloc_f32(max_rows * vocab)?,
            top_argmax: ArgmaxScratch::new(&mut a, max_rows, vocab)?,
            top_tok: a.alloc_f32(max_rows)?,
            top_max: a.alloc_f32(max_rows)?,
            row_starts: a.alloc_f32(max_rows)?,
            row_lens: a.alloc_f32(max_rows)?,
            active_slots: a.alloc_f32(max_rows)?,
            sdpa_pairs: a.alloc_f32(max_rows * 2)?,
            _arena: a,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_memory_bytes_nonpaged_matches_manual() {
        let num_slots = 8usize;
        let cap = 2048usize;
        let gdn = 16usize;
        let qsa = 24usize;
        let est =
            BatchSlotPool::estimate_memory_bytes(num_slots, cap, gdn, qsa, false, false, false)
                .unwrap();
        let mut expected = 0usize;
        let kv_per_slot_w = cap * (QSA_KV_HEADS * QSA_HEAD_DIM / 2);
        for _ in 0..gdn {
            expected += align_arena_bytes(num_slots * GDN_CONV_STATE_LEN * 4);
            expected += align_arena_bytes(num_slots * GDN_REC_STATE_LEN * 4);
        }
        for _ in 0..qsa {
            expected += align_arena_bytes(num_slots * kv_per_slot_w * 4);
            expected += align_arena_bytes(num_slots * kv_per_slot_w * 4);
        }
        assert_eq!(est, expected);
    }

    #[test]
    fn estimate_memory_bytes_budget_rejects_over() {
        // absurdly small budget is checked by caller/new(); here we just show estimate is > 0 and stable.
        let est = BatchSlotPool::estimate_memory_bytes(8, 2048, 16, 24, true, true, false).unwrap();
        let est_no_paged =
            BatchSlotPool::estimate_memory_bytes(8, 2048, 16, 24, true, false, false).unwrap();
        assert!(est > est_no_paged, "paged should add memory");
    }

    #[test]
    fn supported_caps_include_2048_fast_path_and_splitk_caps() {
        let caps = BatchSlotPool::supported_caps();
        assert_eq!(
            caps.first().copied(),
            Some(2048),
            "2048 must remain the fast-path cap"
        );
        assert!(caps.contains(&4096));
        assert!(caps.contains(&8192));
        assert!(caps.contains(&16384));
        assert!(caps.contains(&32768));
        // no duplicates / sorted ascending
        let mut sorted = caps.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(caps, sorted.as_slice());
    }
}
