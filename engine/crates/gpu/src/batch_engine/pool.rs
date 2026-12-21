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
}

pub(crate) struct PagedKvPoolState {
    pub allocator: crate::paged_kv::PageAllocator,
    pub tables: Vec<Vec<crate::paged_kv::SequencePageTable>>, // [slot][qsa_layer]
    pub page_table_bufs: Vec<Vec<BufView>>, // [slot][qsa_layer], u32 page ids
    pub layers: Vec<crate::paged_kv::PagedKvLayer>, // [qsa_layer]
    /// int8 paged-KV storage per qsa_layer (audit #5), populated when
    /// `LLMH_KV_DTYPE=int8`; empty for the default bf16 path, in which case
    /// `layers` is populated instead.
    pub int8_layers: Vec<crate::paged_kv::PagedKvInt8Layer>, // [qsa_layer]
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
        for (qidx, tbl) in self.tables[slot].iter_mut().enumerate() {
            tbl.ensure_tokens(&mut self.allocator, tokens)?;
            crate::paged_kv::PagedKvLayer::upload_page_table(&mut self.page_table_bufs[slot][qidx], tbl)?;
        }
        Ok(())
    }

    pub fn release_slot(&mut self, slot: usize) {
        for tbl in &mut self.tables[slot] {
            tbl.release_all(&mut self.allocator);
        }
    }

    /// Roll one slot's logical length back to `tokens`: truncates every qsa
    /// layer's page table (freeing pages past the prefix) and re-uploads the
    /// page-table buffers so the GPU view never carries a stale length.
    pub fn truncate_slot(&mut self, slot: usize, tokens: usize) -> Result<()> {
        for (qidx, tbl) in self.tables[slot].iter_mut().enumerate() {
            tbl.truncate(&mut self.allocator, tokens);
            crate::paged_kv::PagedKvLayer::upload_page_table(&mut self.page_table_bufs[slot][qidx], tbl)?;
        }
        Ok(())
    }
}

impl BatchSlotPool {
    pub fn new(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        num_layers: usize,
        ple_layer_id: Option<usize>,
        num_slots: usize,
        cap_tokens: usize,
    ) -> Result<Self> {
        ensure!(num_slots > 0 && num_slots <= 16, "BatchSlotPool: num_slots must be 1..=16");
        ensure!(
            cap_tokens > 0 && cap_tokens <= batch_slots::QSA_MAX_KEYS,
            "BatchSlotPool: cap_tokens {cap_tokens} must be 1..={}",
            batch_slots::QSA_MAX_KEYS
        );
        let mut arena = Arena::new(&ctx.device);
        let mut gdn_layers = Vec::new();
        let mut gdn_index = BTreeMap::new();
        let mut gdn_conv = Vec::new();
        let mut gdn_rec = Vec::new();
        let mut qsa_layers = Vec::new();
        let mut qsa_index = BTreeMap::new();
        let mut qsa_kcache = Vec::new();
        let mut qsa_vcache = Vec::new();
        let mut mem = 0usize;

        let kv_per_slot_w = cap_tokens * (QSA_KV_HEADS * QSA_HEAD_DIM / 2);

        for layer in 0..num_layers {
            let is_gdn = gpu_pack
                .tensor(&format!("language_model.model.layers.{layer}.linear_attn.in_proj_qkv.weight"))
                .is_some();
            if is_gdn {
                gdn_index.insert(layer, gdn_layers.len());
                gdn_layers.push(layer);
                let conv = arena.alloc_f32(num_slots * GDN_CONV_STATE_LEN)?;
                let rec = arena.alloc_f32(num_slots * GDN_REC_STATE_LEN)?;
                mem += num_slots * (GDN_CONV_STATE_LEN + GDN_REC_STATE_LEN) * 4;
                gdn_conv.push(conv);
                gdn_rec.push(rec);
            } else {
                qsa_index.insert(layer, qsa_layers.len());
                qsa_layers.push(layer);
                let k = arena.alloc_f32(num_slots * kv_per_slot_w)?;
                let v = arena.alloc_f32(num_slots * kv_per_slot_w)?;
                mem += num_slots * kv_per_slot_w * 4 * 2;
                qsa_kcache.push(k);
                qsa_vcache.push(v);
            }
        }

        let ple_layer = if let Some(lid) = ple_layer_id {
            let conv = arena.alloc_f32(num_slots * PLE_CONV_BUFFER_LEN)?;
            mem += num_slots * PLE_CONV_BUFFER_LEN * 4;
            Some((lid, conv))
        } else {
            None
        };

        let paged_kv = if crate::paged_kv::paged_kv_enabled() {
            let pages_per = cap_tokens.div_ceil(crate::paged_kv::PAGE_TOKENS);
            let total_pages = num_slots * qsa_layers.len() * pages_per;
            let allocator = crate::paged_kv::PageAllocator::new(total_pages.max(1));
            let tables = (0..num_slots)
                .map(|_| (0..qsa_layers.len()).map(|_| crate::paged_kv::SequencePageTable::new()).collect())
                .collect();
            let mut page_table_bufs = Vec::with_capacity(num_slots);
            for _ in 0..num_slots {
                let mut bufs = Vec::with_capacity(qsa_layers.len());
                for _ in 0..qsa_layers.len() {
                    bufs.push(arena.alloc_f32(pages_per.max(1))?);
                }
                page_table_bufs.push(bufs);
            }
            let use_int8 = crate::config::kv_dtype() == crate::config::KvDtype::Int8;
            let mut layers = Vec::new();
            let mut int8_layers = Vec::new();
            if use_int8 {
                for _ in 0..qsa_layers.len() {
                    int8_layers.push(crate::paged_kv::PagedKvInt8Layer::new(
                        &mut arena,
                        total_pages.max(1),
                        QSA_KV_HEADS,
                        QSA_HEAD_DIM,
                    )?);
                }
            } else {
                for _ in 0..qsa_layers.len() {
                    layers.push(crate::paged_kv::PagedKvLayer::new(
                        &mut arena,
                        total_pages.max(1),
                        QSA_KV_HEADS,
                        QSA_HEAD_DIM,
                    )?);
                }
            }
            eprintln!(
                "batch_slot_pool: paged_kv scaffold enabled slots={} qsa_layers={} pages_per={} total_pages={} dtype={}",
                num_slots,
                qsa_layers.len(),
                pages_per,
                total_pages,
                if use_int8 { "int8" } else { "bf16" }
            );
            Some(PagedKvPoolState { allocator, tables, page_table_bufs, layers, int8_layers })
        } else {
            None
        };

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
            memory_bytes: mem,
            paged_kv,
            spec_backup: None,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    pub fn position(&self, slot: usize) -> u32 {
        self.positions[slot]
    }

    /// Paged-KV scaffold: keep per-slot page tables in sync with logical length.
    pub(crate) fn paged_sync_len(&mut self, slot: usize, tokens: usize) -> Result<()> {
        let Some(paged) = self.paged_kv.as_mut() else { return Ok(()); };
        ensure!(slot < self.num_slots, "paged_sync_len: slot out of range");
        paged.sync_slot_len(slot, tokens)
    }

    pub(crate) fn paged_release_slot(&mut self, slot: usize) {
        let Some(paged) = self.paged_kv.as_mut() else { return; };
        if slot >= self.num_slots { return; }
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
        ensure!(slot < self.num_slots, "snapshot_slot_state: slot {slot} out of range {}", self.num_slots);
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
                let src = &buf.as_f32()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
                copy_f32_into(dst_v, src);
            }
            (Some((_, buf)), None) => {
                let src = &buf.as_f32()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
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
        let slot = snap.slot;
        ensure!(slot < self.num_slots, "restore_slot_state: slot {slot} out of range {}", self.num_slots);
        ensure!(
            snap.gdn_conv.len() == self.gdn_conv.len() && snap.gdn_rec.len() == self.gdn_rec.len(),
            "restore_slot_state: snapshot layer count mismatch (conv {} vs {}, rec {} vs {})",
            snap.gdn_conv.len(),
            self.gdn_conv.len(),
            snap.gdn_rec.len(),
            self.gdn_rec.len()
        );
        for (idx, view) in self.gdn_conv.iter_mut().enumerate() {
            let dst = &mut view.as_f32_mut()[slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN];
            dst.copy_from_slice(&snap.gdn_conv[idx]);
        }
        for (idx, view) in self.gdn_rec.iter_mut().enumerate() {
            let dst = &mut view.as_f32_mut()[slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN];
            dst.copy_from_slice(&snap.gdn_rec[idx]);
        }
        if let (Some((_, ple_buf)), Some(conv)) = (self.ple_layer.as_mut(), snap.ple_conv.as_ref()) {
            let dst = &mut ple_buf.as_f32_mut()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN];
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
        self.spec_backup = Some(SpecBackup { gdn_conv, gdn_rec, ple_conv });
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
        ensure!(slot < self.num_slots, "restore_slot_scalars: slot {slot} out of range {}", self.num_slots);
        self.ple_histories[slot] = ple_history;
        self.positions[slot] = position;
        if let Some(paged) = self.paged_kv.as_mut() {
            paged.truncate_slot(slot, position as usize)?;
        }
        Ok(())
    }

    /// Copy a full portable `PrefixSnapshot` (with QSA KV bytes) into `slot`.
    pub fn import_snapshot(&mut self, slot: usize, snap: &PrefixSnapshot) -> Result<()> {
        ensure!(slot < self.num_slots, "import_snapshot: slot {slot} out of range");
        ensure!(snap.has_full_kv(), "import_snapshot: snapshot missing full QSA KV bytes");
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
                ensure!(kv_bytes.len() == half * 2, "import_snapshot: kv byte length mismatch");
                let base = slot * kv_per_slot_bytes;
                if half > 0 {
                    self.qsa_kcache[idx].as_bytes_mut()[base..base + half]
                        .copy_from_slice(&kv_bytes[..half]);
                    self.qsa_vcache[idx].as_bytes_mut()[base..base + half]
                        .copy_from_slice(&kv_bytes[half..]);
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
                    let tbl = &paged.tables[slot][idx];
                    let n_pages = len.div_ceil(page_tokens);
                    for lp in 0..n_pages {
                        let Some(phys) = tbl.physical_page(lp) else {
                            anyhow::bail!("import_snapshot: missing physical page {lp} for slot {slot} layer {layer}");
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
                                let (quants, scales_f16) = crate::kv_quant::quantize_i8_group32_f16(&f32s);
                                let dst = phys as usize * page_elems + tok_start * row_elems;
                                pages.as_bytes_mut()[dst..dst + copy_elems]
                                    .copy_from_slice(&i8_as_bytes(&quants));
                                let s_bytes = tok_count * groups_per_row * 2;
                                let sdst = (phys as usize * page_groups + tok_start * groups_per_row) * 2;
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
                                .copy_from_slice(&kv_bytes[half + src_base..half + src_base + copy_bytes]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Export `slot` back to a full portable `PrefixSnapshot` (used when draining the final active slot).
    pub fn export_snapshot(&self, slot: usize) -> Result<PrefixSnapshot> {
        ensure!(slot < self.num_slots, "export_snapshot: slot {slot} out of range");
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
        let half = len * QSA_KV_HEADS * QSA_HEAD_DIM * 2;
        let mut qsa_lens = Vec::with_capacity(self.qsa_layers.len());
        let mut qsa_kv = Vec::with_capacity(self.qsa_layers.len());
        for (idx, &layer) in self.qsa_layers.iter().enumerate() {
            qsa_lens.push((layer, len));
            let base = slot * kv_per_slot_bytes;
            let mut bytes = vec![0u8; half * 2];
            if half > 0 {
                bytes[..half]
                    .copy_from_slice(&self.qsa_kcache[idx].as_bytes()[base..base + half]);
                bytes[half..]
                    .copy_from_slice(&self.qsa_vcache[idx].as_bytes()[base..base + half]);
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
            _arena: a,
        })
    }
}
