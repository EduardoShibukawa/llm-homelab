//! Full 40-layer row-batched continuous batching engine (`B ∈ {2, 3, 4}`).
//!
//! Shares a single zero-copy read of the quantized model weights across all
//! active agent slots per decode step by combining:
//! - `verify`'s wide quantized projections (`qmv_wide`), fused HC read, and
//!   deduplicated MoE (`moe_uniq_table` + `KERNEL_MOE_GATE_UP_SWIGLU` +
//!   `KERNEL_MOE_DOWN` + `KERNEL_MOE_COMBINE`).
//! - `batch_slots`'s slot-indexed stateful Metal kernels (`gdn_conv1d`,
//!   `gdn_recurrence`, `ple_conv1d`, `kv_append`, `sdpa_vector`).
//!
//! Single-user `MetalEngine` / `SpecMetalEngine` paths are completely untouched.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_STATE_LEN, GDN_HIDDEN, GDN_KEY_DIM, GDN_REC_STATE_LEN, GDN_VALUE_DIM,
    GDN_VALUE_HEADS,
};
use model::moe_block::{
    HIDDEN as MOE_HIDDEN, INTERMEDIATE as MOE_INTERMEDIATE, NUM_EXPERTS, TOP_K,
};
use model::ple::{PLE_CONTEXT_LEN, PLE_EMBED_DIM, PLE_FLAT, PLE_HIDDEN, PLE_STREAMS};
use model::qsa::{HEAD_DIM as QSA_HEAD_DIM, NUM_HEADS as QSA_HEADS, NUM_KV_HEADS as QSA_KV_HEADS};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLSize};

use crate::arena::{Arena, BufView};
use crate::batch_slots::{self, PLE_CONV_BUFFER_LEN};
use crate::blk_gdn::{self, GDN_RMS_EPS};
use crate::blk_hc::{self, HC_STREAMS};
use crate::blk_ple;
use crate::blk_top::{self, ArgmaxScratch, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE, MIXER_BASE};
use crate::k_attn::{self, QSA_ROTARY_DIM};
use crate::k_elem;
use crate::k_gdn;
use crate::k_qmv::Qmat;
use crate::metal_engine::PrefixSnapshot;
use crate::pack::{GpuPack, GpuTensor};
use crate::verify::kernels::{
    KERNEL_GDN_NORM_GATE, KERNEL_MOE_COMBINE, KERNEL_SHARED_GATE_UP_M2, KERNEL_SHARED_GATE_UP_M3,
    KERNEL_SHARED_GATE_UP_M4, combined_kernel_source, dispatch_dense_gemv_bn1, dispatch_hc_read,
    dispatch_qmv_wide,
};
use crate::verify::weights::{
    VerifyGdnWeights, VerifyHcWeights, VerifyMoeWeights, VerifyPleWeights, VerifyQsaWeights,
};

pub const MIN_BATCH_DECODE_ROWS: usize = 2;
pub const MAX_BATCH_DECODE_ROWS: usize = 16;
const DECODER_FLAT_HIDDEN: usize = HC_STREAMS * GDN_HIDDEN;
const RMS_NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 1e7;

/// One GPU blit copy: `(source, source_offset, destination, destination_offset, size_bytes)`.
type BlitCopy<'a> = (
    &'a ProtocolObject<dyn MTLBuffer>,
    usize,
    &'a ProtocolObject<dyn MTLBuffer>,
    usize,
    usize,
);

fn slice_f32(view: &BufView, start: usize, elements: usize) -> Result<BufView> {
    ensure!(
        start.checked_add(elements).is_some_and(|end| end <= view.elements()),
        "batch slice out of bounds: {start} + {elements} > {}",
        view.elements()
    );
    let mut out = view.clone();
    out.rebind(view.offset() + start * 4, elements, 4);
    Ok(out)
}

fn fill_u32(view: &mut BufView, vals: &[u32]) -> Result<()> {
    ensure!(view.elements() >= vals.len(), "batch fill_u32 overflow");
    let bytes = view.as_bytes_mut();
    for (i, &v) in vals.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn fill_rope_tables(view: &mut BufView, positions: &[u32]) -> Result<()> {
    let half = QSA_ROTARY_DIM / 2;
    ensure!(view.elements() >= positions.len() * QSA_ROTARY_DIM, "rope table overflow");
    let out = view.as_f32_mut();
    for (row, &pos) in positions.iter().enumerate() {
        let base = row * QSA_ROTARY_DIM;
        let p = pos as f64;
        for f in 0..half {
            let inv_freq = ROPE_THETA_INV(f, half);
            let angle = p * inv_freq;
            out[base + f] = angle.cos() as f32;
            out[base + half + f] = angle.sin() as f32;
        }
    }
    Ok(())
}

#[allow(non_snake_case)]
fn ROPE_THETA_INV(freq_idx: usize, half: usize) -> f64 {
    let exp = (freq_idx as f64) / (half as f64);
    (ROPE_THETA as f64).powf(-exp)
}

/// Contiguous multi-slot GPU state pool for row-batched continuous batching.
pub struct BatchSlotPool {
    _arena: Arena,
    pub num_slots: usize,
    pub cap_tokens: usize,
    gdn_layers: Vec<usize>,
    gdn_index: BTreeMap<usize, usize>,
    pub(crate) gdn_conv: Vec<BufView>,
    pub(crate) gdn_rec: Vec<BufView>,
    qsa_layers: Vec<usize>,
    qsa_index: BTreeMap<usize, usize>,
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
    fn empty() -> Self {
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

struct BatchLayerWeights {
    attn_hc: VerifyHcWeights,
    mlp_hc: VerifyHcWeights,
    gdn: Option<VerifyGdnWeights>,
    qsa: Option<VerifyQsaWeights>,
    ple: Option<VerifyPleWeights>,
    moe: VerifyMoeWeights,
}

struct BatchWorkspace {
    _arena: Arena,
    tokens: BufView,
    slot_ids: BufView,
    positions: BufView,
    rope_tables: BufView,
    embedded: BufView,
    hyper: BufView,
    block_out: BufView,
    hc_mix: BufView,
    hc_inj: BufView,
    hc_rms: BufView,
    hc_mixed: BufView,
    gdn_qkv: BufView,
    gdn_z: BufView,
    gdn_a: BufView,
    gdn_b: BufView,
    gdn_conv: BufView,
    gdn_act: BufView,
    gdn_q_l2: BufView,
    gdn_q: BufView,
    gdn_k: BufView,
    gdn_v: BufView,
    gdn_a_plus: BufView,
    gdn_softplus: BufView,
    gdn_g: BufView,
    gdn_beta: BufView,
    gdn_y: BufView,
    gdn_gated: BufView,
    qsa_qp: BufView,
    qsa_qr: BufView,
    qsa_gate: BufView,
    qsa_qpost: BufView,
    qsa_kr: BufView,
    qsa_kpost: BufView,
    qsa_v: BufView,
    qsa_att: BufView,
    ple_emb: BufView,
    ple_key: BufView,
    ple_val: BufView,
    ple_kn: BufView,
    ple_qn: BufView,
    ple_gated: BufView,
    ple_gates: BufView,
    ple_norm: BufView,
    ple_conv: BufView,
    ple_act: BufView,
    ple_out: BufView,
    moe_rlog: BufView,
    moe_id: BufView,
    moe_ia: BufView,
    moe_wa: BufView,
    moe_wd: BufView,
    moe_uniq: BufView,
    moe_hid: BufView,
    moe_eout: BufView,
    moe_shid: BufView,
    moe_sgain: BufView,
    moe_sout: BufView,
    top_mixed: BufView,
    top_logits: BufView,
    top_argmax: ArgmaxScratch,
    top_tok: BufView,
    top_max: BufView,
    row_starts: BufView,
    row_lens: BufView,
    active_slots: BufView,
}

impl BatchWorkspace {
    fn new(ctx: &MetalContext, max_rows: usize, vocab: usize) -> Result<Self> {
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

/// Zero-copy 40-layer row-batched continuous batching decode engine (`B ∈ {2..=16}`).
pub struct BatchEngine {
    ctx: MetalContext,
    pipelines: PipelineCache,
    embed_weight: GpuTensor,
    embed_scales: GpuTensor,
    embed_biases: GpuTensor,
    layers: Vec<BatchLayerWeights>,
    top_hc: VerifyHcWeights,
    lm_head: Qmat,
    vocab: usize,
    ws: BatchWorkspace,
    /// Reusable `SlotStateSnapshot` buffers for `step_spec_verify` waves:
    /// after the first wave each snapshot's inner `Vec`s are reused in place
    /// (`copy_from_slice`), so the per-wave ~66 MB/slot snapshot copy stops
    /// allocating on the heap entirely.
    spec_snap_pool: Vec<SlotStateSnapshot>,
}

impl BatchEngine {
    pub fn open(
        ctx: MetalContext,
        gpu_pack: &GpuPack,
        num_layers: usize,
        ple_layer_id: Option<usize>,
        vocab: usize,
    ) -> Result<Self> {
        let mut source = combined_kernel_source();
        // Append GDN pre/rec kernels (k_gdn_l2norm_precise, k_gdn_gates, k_gdn_compute_g_precise).
        for src in [
            k_gdn::KERNEL_SOURCE,
            blk_gdn::REC_KERNEL_SOURCE,
            batch_slots::KERNEL_SOURCE,
            crate::paged_kv::PAGED_KV_KERNEL_SOURCE,
            crate::paged_kv::PAGED_KV_I8_KERNEL_SOURCE,
        ] {
            let body = src
                .replace("#include <metal_stdlib>", "")
                .replace("using namespace metal;", "");
            source.push('\n');
            source.push_str(&body);
        }
        let pipelines = PipelineCache::new(&ctx, &source)?;

        let get = |name: &str| -> Result<GpuTensor> {
            gpu_pack
                .tensor(name)
                .cloned()
                .with_context(|| format!("batch_engine: missing tensor {name}"))
        };
        let embed_weight = get("language_model.model.embed_tokens.weight")?;
        let embed_scales = get("language_model.model.embed_tokens.scales")?;
        let embed_biases = get("language_model.model.embed_tokens.biases")?;

        let mut layers = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let base = format!("language_model.model.layers.{layer}");
            let attn_hc = VerifyHcWeights::open(gpu_pack, &format!("{base}.attn_hyper_connection"), true)?;
            let mlp_hc = VerifyHcWeights::open(gpu_pack, &format!("{base}.mlp_hyper_connection"), true)?;
            let is_gdn = gpu_pack
                .tensor(&format!("{base}.linear_attn.in_proj_qkv.weight"))
                .is_some();
            let (gdn, qsa) = if is_gdn {
                (Some(VerifyGdnWeights::open(gpu_pack, layer)?), None)
            } else {
                (None, Some(VerifyQsaWeights::open(gpu_pack, layer)?))
            };
            let ple = if ple_layer_id == Some(layer) {
                Some(VerifyPleWeights::open(gpu_pack, layer)?)
            } else {
                None
            };
            let moe = VerifyMoeWeights::open(gpu_pack, layer)?;
            layers.push(BatchLayerWeights {
                attn_hc,
                mlp_hc,
                gdn,
                qsa,
                ple,
                moe,
            });
        }

        let top_hc = VerifyHcWeights::open(gpu_pack, MIXER_BASE, false)?;
        let lm_head = Qmat::open(gpu_pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;
        let ws = BatchWorkspace::new(&ctx, MAX_BATCH_DECODE_ROWS, vocab)?;

        Ok(Self {
            ctx,
            pipelines,
            embed_weight,
            embed_scales,
            embed_biases,
            layers,
            top_hc,
            lm_head,
            vocab,
            ws,
            spec_snap_pool: Vec::new(),
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Run one full 40-layer batched decode step for `rows ∈ {2, 3, 4}` active slots,
    /// returning per-slot greedy argmax token IDs without copying `[rows, vocab]` logits.
    pub fn step_argmax(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<Vec<u32>> {
        self.run_step(pool, slot_ids, token_ids, ple_embeds)?;
        let rows = slot_ids.len();
        let top_tok = slice_f32(&self.ws.top_tok, 0, rows)?;
        let bytes = top_tok.as_bytes();
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            out.push(u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]));
        }
        Ok(out)
    }

    /// Single-pass packed speculative-verification step (audit #2): runs
    /// multiple consecutive tokens per slot in ONE forward pass over the
    /// 40 layers' weights, using the GPU-verified `batch_slots::*_packed`
    /// stateful kernels so each slot's conv/recurrence state evolves in exact
    /// token order. `active_slots`/`row_starts`/`row_lens` describe a
    /// contiguous partition of `0..token_ids.len()`: slot `s` owns rows
    /// `[row_starts[s], row_starts[s] + row_lens[s])` with tokens
    /// `token_ids[row]`, fed at causal positions
    /// `pool.positions[active_slots[s]] + k`. Returns one greedy argmax token
    /// ID per row (length `token_ids.len()`).
    ///
    /// Existing `step`/`step_argmax` (1 token per slot per pass) are untouched.
    pub fn step_packed_argmax(
        &mut self,
        pool: &mut BatchSlotPool,
        active_slots: &[u32],
        row_starts: &[u32],
        row_lens: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<Vec<u32>> {
        ensure!(
            !active_slots.is_empty(),
            "step_packed_argmax: active_slots must not be empty"
        );
        ensure!(
            active_slots.len() == row_starts.len() && active_slots.len() == row_lens.len(),
            "step_packed_argmax: length mismatch slots {} starts {} lens {}",
            active_slots.len(),
            row_starts.len(),
            row_lens.len()
        );
        let total_rows = token_ids.len();
        ensure!(
            (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&total_rows),
            "step_packed_argmax: total_rows {total_rows} must be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}"
        );

        // Build the per-row expanded slot/position arrays while validating the
        // partition: row_starts/row_lens must cover 0..total_rows contiguously
        // (no overlaps, no gaps, every row_lens[s] > 0), every slot must exist,
        // and each slot's run must fit in its KV capacity.
        let mut cursor = 0usize;
        let mut slot_ids_exp = Vec::with_capacity(total_rows);
        let mut positions_exp = Vec::with_capacity(total_rows);
        for s in 0..active_slots.len() {
            let slot = active_slots[s] as usize;
            ensure!(
                slot < pool.num_slots,
                "step_packed_argmax: slot {} out of range {}",
                active_slots[s],
                pool.num_slots
            );
            let len = row_lens[s] as usize;
            ensure!(len > 0, "step_packed_argmax: row_lens[{s}] must be > 0");
            ensure!(
                row_starts[s] as usize == cursor,
                "step_packed_argmax: row_starts[{s}] = {} != contiguous cursor {cursor}",
                row_starts[s]
            );
            let base = pool.positions[slot];
            ensure!(
                (base as usize) + len <= pool.cap_tokens,
                "step_packed_argmax: slot {slot} pos {base} + len {len} exceeds cap {}",
                pool.cap_tokens
            );
            for k in 0..len {
                slot_ids_exp.push(active_slots[s]);
                positions_exp.push(base + k as u32);
            }
            cursor += len;
        }
        ensure!(
            cursor == total_rows,
            "step_packed_argmax: row_lens sum {cursor} != token_ids len {total_rows}"
        );

        self.run_step_inner(
            pool,
            &slot_ids_exp,
            &positions_exp,
            token_ids,
            ple_embeds,
            Some((active_slots, row_starts, row_lens)),
        )?;

        let top_tok = slice_f32(&self.ws.top_tok, 0, total_rows)?;
        let bytes = top_tok.as_bytes();
        let mut out = Vec::with_capacity(total_rows);
        for i in 0..total_rows {
            out.push(u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]));
        }
        Ok(out)
    }

    /// Run exact speculative verify + rollback for one batch wave using
    /// `batch_spec` (audit #2). Active slots must be in
    /// `2..=MAX_BATCH_DECODE_ROWS`.
    ///
    /// For each slot, proposes up to `max_depth` lookup drafts from
    /// `spec_state`, steps the batch `0..=max_draft` times recording the
    /// target's greedy argmax rows, verifies every slot with
    /// [`crate::batch_spec::verify_greedy_batch`], restores
    /// [`SlotStateSnapshot`] for every slot that ran dummy tokens past its
    /// draft (including an empty-draft slot next to drafting peers in a
    /// mixed wave) or had a draft rejection, then commits the outcomes to
    /// `spec_state`.
    ///
    /// Packed single-pass branch (audit #2): when `LLMH_BATCH_SPEC_PACKED=1`
    /// (default off), the whole wave is verified in ONE
    /// [`Self::step_packed_argmax`] forward pass via
    /// [`Self::step_spec_verify_packed`] instead of `1 + max_draft` serial
    /// passes. Low-acceptance slots are parked and drafts are trimmed via
    /// [`crate::batch_spec::trim_drafts_to_row_budget`] so
    /// `sum(1 + draft_len)` always fits in
    /// `MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS`; the serial loop below
    /// then never runs for that wave.
    ///
    /// After this call, a slot whose snapshot was restored sits at its exact
    /// pre-step position with pre-step GDN/PLE state: callers must replay
    /// `outcome.emitted` through normal steps for such slots (rollback > 0,
    /// or a draft shorter than `max_draft`). Slots with
    /// `outcome.rollback == 0 && outcome.emitted.len() == max_draft + 1` and
    /// a full-length draft already advanced in place — the caller advances
    /// those without replay. The flag `LLMH_BATCH_SPEC=1` gates whether any
    /// caller invokes this; default behavior is untouched.
    pub fn step_spec_verify(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>> {
        let rows = slot_ids.len();
        ensure!(
            slot_ids.len() == last_tokens.len()
                && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "step_spec_verify: slots {} vs tokens {} must match and be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}",
            slot_ids.len(),
            last_tokens.len()
        );

        let mut drafts = spec_state.propose_drafts(slot_ids, last_tokens, max_depth);
        let max_draft = drafts.iter().map(|d| d.len()).max().unwrap_or(0);

        // Fast path (hypothesis slice): no drafts anywhere in the wave — run
        // ONE plain argmax step directly, with ZERO slot snapshots and no
        // serial verify loop. Semantics match the serial path at
        // `max_draft == 0`: every slot advances by its greedy token and
        // `verify_greedy_batch` returns `rollback == 0` outcomes.
        if max_draft == 0 {
            let argmax = self.step_argmax(pool, slot_ids, last_tokens, None)?;
            let target_rows: Vec<Vec<u32>> = argmax.into_iter().map(|t| vec![t]).collect();
            let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);
            spec_state.commit_outcomes(&outcomes);
            return Ok(outcomes);
        }

        // Packed single-pass branch (audit #2, LLMH_BATCH_SPEC_PACKED=1,
        // default off): park low-acceptance slots and trim drafts so EVERY wave
        // `B=2..=MAX_BATCH_DECODE_ROWS` fits in ONE `step_packed_argmax` forward
        // pass (`MIN_BATCH_DECODE_ROWS <= sum(1 + draft_len) <=
        // MAX_BATCH_DECODE_ROWS`) instead of falling back to the `1 + max_draft`
        // serial loop below. `rows <= MAX_BATCH_DECODE_ROWS` is already enforced
        // by the ensure above, so trimming always reaches the budget and the
        // serial loop never runs for a packed wave.
        if crate::batch_spec::batch_spec_packed_enabled() {
            let accept_scores = spec_state.accept_scores(slot_ids);
            crate::batch_spec::trim_drafts_to_row_budget(
                &mut drafts,
                &accept_scores,
                MAX_BATCH_DECODE_ROWS,
            );
            return self.step_spec_verify_packed_with_drafts(
                pool,
                spec_state,
                slot_ids,
                last_tokens,
                drafts,
            );
        }

        // Snapshot every slot that can run dummy tokens past its draft or
        // reject a draft, so rollback is exact for mixed batches: whenever
        // `max_draft > 0` every slot is snapshotted (an empty-draft slot runs
        // dummy steps next to drafting peers and must be restored identically),
        // and when `max_draft == 0` no snapshot is taken at all. Reuse the
        // engine's preallocated snapshot buffers across waves (zero heap
        // allocation after the first wave).
        if self.spec_snap_pool.len() < rows {
            self.spec_snap_pool.resize_with(rows, SlotStateSnapshot::empty);
        }
        let mut saved: Vec<Option<usize>> = Vec::with_capacity(rows);
        let mut snap_idx = 0usize;
        for i in 0..rows {
            if drafts[i].len() < max_draft || !drafts[i].is_empty() {
                pool.snapshot_slot_state_into(slot_ids[i] as usize, &mut self.spec_snap_pool[snap_idx])?;
                saved.push(Some(snap_idx));
                snap_idx += 1;
            } else {
                saved.push(None);
            }
        }

        let mut target_rows: Vec<Vec<u32>> = vec![Vec::with_capacity(max_draft + 1); rows];
        for step_idx in 0..=max_draft {
            let step_tokens: Vec<u32> = (0..rows)
                .map(|i| {
                    if step_idx == 0 {
                        last_tokens[i]
                    } else {
                        drafts[i].get(step_idx - 1).copied().unwrap_or(last_tokens[i])
                    }
                })
                .collect();
            let argmax = self.step_argmax(pool, slot_ids, &step_tokens, None)?;
            for i in 0..rows {
                if step_idx <= drafts[i].len() {
                    target_rows[i].push(argmax[i]);
                }
            }
        }

        let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);

        // Roll back every slot that either ran a dummy token past its draft or
        // had a draft rejection, so no slot keeps corrupted GDN/PLE state. A
        // fully accepted full-length draft with rollback == 0 stays advanced.
        for (i, outcome) in outcomes.iter().enumerate() {
            let ran_dummy = drafts[i].len() < max_draft;
            if (ran_dummy || outcome.rollback > 0) && let Some(idx) = saved[i] {
                pool.restore_slot_state(&self.spec_snap_pool[idx])?;
            }
        }

        spec_state.commit_outcomes(&outcomes);
        Ok(outcomes)
    }

    /// Single-pass packed speculative verify + rollback for one batch wave
    /// (audit #2): proposes drafts, runs ONE [`Self::step_packed_argmax`]
    /// forward pass over the whole wave, verifies every slot with
    /// [`crate::batch_spec::verify_greedy_batch`], restores
    /// [`SlotStateSnapshot`] only for slots with `outcome.rollback > 0`, then
    /// commits the outcomes to `spec_state`.
    ///
    /// Packed mode runs ZERO dummy tokens: a slot owns rows
    /// `[start, start + 1 + draft_len)` — its pending `last` token followed by
    /// its draft tokens — so an empty-draft slot simply gets `row_len = 1`,
    /// advances by 1 cleanly in place, and needs NO rollback or replay. Slots
    /// with `outcome.rollback == 0` advanced exactly `row_len` rows in place
    /// (no caller replay needed); slots with `rollback > 0` sit back at their
    /// exact pre-wave position and follow the same replay contract as the
    /// serial path: replay `[last] ++ emitted[..emitted.len() - 1]`.
    ///
    /// This is the deterministic entry point for the packed branch (called by
    /// [`Self::step_spec_verify`] when `LLMH_BATCH_SPEC_PACKED=1` and the
    /// packed rows fit); it does not read any environment variable itself.
    pub fn step_spec_verify_packed(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>> {
        let drafts = spec_state.propose_drafts(slot_ids, last_tokens, max_depth);
        self.step_spec_verify_packed_with_drafts(pool, spec_state, slot_ids, last_tokens, drafts)
    }

    /// Shared body of [`Self::step_spec_verify_packed`] and the packed
    /// branch of [`Self::step_spec_verify`]: `drafts` are already proposed
    /// (the caller may pass pre-computed drafts to avoid a second proposal).
    fn step_spec_verify_packed_with_drafts(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        drafts: Vec<Vec<u32>>,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>> {
        let rows = slot_ids.len();
        ensure!(
            slot_ids.len() == last_tokens.len()
                && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "step_spec_verify_packed: slots {} vs tokens {} must match and be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}",
            slot_ids.len(),
            last_tokens.len()
        );
        let total_packed_rows: usize = drafts.iter().map(|d| 1 + d.len()).sum();
        ensure!(
            (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&total_packed_rows),
            "step_spec_verify_packed: total_packed_rows {total_packed_rows} must be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}"
        );

        // Fast path (hypothesis slice): no drafts in ANY slot — one plain
        // argmax step, zero snapshots and zero row_starts/row_lens/
        // packed_tokens allocations. Packed mode runs no dummy tokens, so an
        // empty-draft slot advances by 1 cleanly in place with rollback == 0.
        if drafts.iter().all(|d| d.is_empty()) {
            let argmax = self.step_argmax(pool, slot_ids, last_tokens, None)?;
            let target_rows: Vec<Vec<u32>> = argmax.into_iter().map(|t| vec![t]).collect();
            let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);
            spec_state.commit_outcomes(&outcomes);
            return Ok(outcomes);
        }

        // Snapshot only slots that own draft tokens up front: in packed mode
        // no dummy tokens are ever run, so only a slot with a rejected draft
        // (rollback > 0) — which requires a non-empty draft — can corrupt its
        // GDN/PLE state and need an exact rollback to the pre-wave position.
        // The bulk GDN/PLE conv/rec state is snapshotted with ONE
        // `MTLBlitCommandEncoder` (live → private backup) instead of the CPU
        // `memcpy` of ~66 MB/slot that dominates B=4/B=8 packed waves; only
        // the tiny scalar state (position + ple_history) is captured on CPU.
        pool.ensure_spec_backup(&self.ctx)?;
        let backup = pool.spec_backup.as_ref().expect("spec backup ensured");
        let mut draft_scalars: Vec<Option<(u32, [i64; PLE_CONTEXT_LEN])>> = Vec::with_capacity(rows);
        let mut snapshot_copies: Vec<BlitCopy<'_>> = Vec::new();
        for i in 0..rows {
            if drafts[i].is_empty() {
                draft_scalars.push(None);
                continue;
            }
            let slot = slot_ids[i] as usize;
            draft_scalars.push(Some((pool.positions[slot], pool.ple_histories[slot])));
            for (idx, view) in pool.gdn_conv.iter().enumerate() {
                snapshot_copies.push((
                    view.buffer(),
                    view.offset() + slot * GDN_CONV_STATE_LEN * 4,
                    &*backup.gdn_conv[idx],
                    slot * GDN_CONV_STATE_LEN * 4,
                    GDN_CONV_STATE_LEN * 4,
                ));
            }
            for (idx, view) in pool.gdn_rec.iter().enumerate() {
                snapshot_copies.push((
                    view.buffer(),
                    view.offset() + slot * GDN_REC_STATE_LEN * 4,
                    &*backup.gdn_rec[idx],
                    slot * GDN_REC_STATE_LEN * 4,
                    GDN_REC_STATE_LEN * 4,
                ));
            }
            if let (Some((_, view)), Some(backup_ple)) = (pool.ple_layer.as_ref(), backup.ple_conv.as_ref()) {
                snapshot_copies.push((
                    view.buffer(),
                    view.offset() + slot * PLE_CONV_BUFFER_LEN * 4,
                    &**backup_ple,
                    slot * PLE_CONV_BUFFER_LEN * 4,
                    PLE_CONV_BUFFER_LEN * 4,
                ));
            }
        }
        // Commit the snapshot blit without waiting: Metal executes command
        // buffers on this queue in commit order, so the backup is complete
        // before the verify pass below touches the live buffers.
        self.ctx.copy_buffers(&snapshot_copies, false)?;

        // Packed layout: slot `i` owns rows `[offset, offset + 1 + draft_len)`
        // — its pending `last` token followed by its draft tokens. No dummy
        // tokens anywhere; empty-draft slots get `row_len = 1`.
        let mut row_starts: Vec<u32> = Vec::with_capacity(rows);
        let mut row_lens: Vec<u32> = Vec::with_capacity(rows);
        let mut packed_tokens: Vec<u32> = Vec::with_capacity(total_packed_rows);
        let mut offset = 0usize;
        for i in 0..rows {
            let row_len = 1 + drafts[i].len();
            row_starts.push(offset as u32);
            row_lens.push(row_len as u32);
            packed_tokens.push(last_tokens[i]);
            packed_tokens.extend_from_slice(&drafts[i]);
            offset += row_len;
        }

        // ONE forward pass over the 40 layers' weights for the whole wave.
        let packed_argmax =
            self.step_packed_argmax(pool, slot_ids, &row_starts, &row_lens, &packed_tokens, None)?;

        // Slice each slot's greedy argmax row: its bonus/correction token
        // (row 0) plus one verification target per drafted token.
        let mut target_rows: Vec<Vec<u32>> = Vec::with_capacity(rows);
        let mut start = 0usize;
        for i in 0..rows {
            let len = row_lens[i] as usize;
            target_rows.push(packed_argmax[start..start + len].to_vec());
            start += len;
        }

        let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);

        // Packed mode ran ZERO dummy tokens: only slots with a rejected draft
        // (rollback > 0) are restored to their pre-wave snapshot. The bulk
        // GDN/PLE conv/rec state is blitted back from the private backup in
        // ONE command buffer (awaited, so the live buffers are exact on
        // return); the tiny scalar state (position + ple_history + paged-KV
        // length) is put back on the CPU. Slots with `rollback == 0` advanced
        // exactly `row_len` rows in place and keep their evolved state —
        // including empty-draft slots (which carry no backup copy at all, so
        // rollback there is a no-op by construction).
        let backup = pool.spec_backup.as_ref().expect("spec backup ensured");
        let mut restore_copies: Vec<BlitCopy<'_>> = Vec::new();
        let mut restore_scalars: Vec<(usize, u32, [i64; PLE_CONTEXT_LEN])> = Vec::new();
        for (i, outcome) in outcomes.iter().enumerate() {
            if outcome.rollback > 0
                && let Some((position, ple_history)) = draft_scalars[i]
            {
                let slot = slot_ids[i] as usize;
                for (idx, view) in pool.gdn_conv.iter().enumerate() {
                    restore_copies.push((
                        &*backup.gdn_conv[idx],
                        slot * GDN_CONV_STATE_LEN * 4,
                        view.buffer(),
                        view.offset() + slot * GDN_CONV_STATE_LEN * 4,
                        GDN_CONV_STATE_LEN * 4,
                    ));
                }
                for (idx, view) in pool.gdn_rec.iter().enumerate() {
                    restore_copies.push((
                        &*backup.gdn_rec[idx],
                        slot * GDN_REC_STATE_LEN * 4,
                        view.buffer(),
                        view.offset() + slot * GDN_REC_STATE_LEN * 4,
                        GDN_REC_STATE_LEN * 4,
                    ));
                }
                if let (Some((_, view)), Some(backup_ple)) = (pool.ple_layer.as_ref(), backup.ple_conv.as_ref()) {
                    restore_copies.push((
                        &**backup_ple,
                        slot * PLE_CONV_BUFFER_LEN * 4,
                        view.buffer(),
                        view.offset() + slot * PLE_CONV_BUFFER_LEN * 4,
                        PLE_CONV_BUFFER_LEN * 4,
                    ));
                }
                restore_scalars.push((slot, position, ple_history));
            }
        }
        self.ctx.copy_buffers(&restore_copies, true)?;
        for (slot, position, ple_history) in restore_scalars {
            pool.restore_slot_scalars(slot, position, ple_history)?;
        }

        spec_state.commit_outcomes(&outcomes);
        Ok(outcomes)
    }

    /// Run one full 40-layer batched decode step for `rows ∈ {2, 3, 4}` active slots,
    /// returning `[rows][vocab]` logits.
    pub fn step(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<Vec<Vec<f32>>> {
        self.run_step(pool, slot_ids, token_ids, ple_embeds)?;
        let rows = slot_ids.len();
        let logits_all = self.ws.top_logits.as_f32();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            out.push(logits_all[r * self.vocab..(r + 1) * self.vocab].to_vec());
        }
        Ok(out)
    }

    fn run_step(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<()> {
        let rows = slot_ids.len();
        ensure!(
            rows == token_ids.len() && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "BatchEngine::step: rows {rows} must be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}"
        );
        let mut positions = Vec::with_capacity(rows);
        for &s in slot_ids {
            let si = s as usize;
            ensure!(si < pool.num_slots, "slot {s} out of range {}", pool.num_slots);
            let pos = pool.positions[si];
            ensure!(
                (pos as usize) < pool.cap_tokens,
                "slot {s} pos {pos} >= cap {}",
                pool.cap_tokens
            );
            positions.push(pos);
        }
        self.run_step_inner(pool, slot_ids, &positions, token_ids, ple_embeds, None)
    }

    /// Shared 40-layer body of `run_step` / `step_packed_argmax`. The caller
    /// supplies the per-row expanded `slot_ids_exp` (one entry per row) and
    /// `positions_exp` (the causal position of each row, read from the pool
    /// pre-step); `packed = Some((active_slots, row_starts, row_lens))` selects
    /// the `batch_slots::*_packed` multi-token stateful kernels and advances
    /// each active slot by `row_lens[s]` after the step, while `None` keeps
    /// the original 1-token-per-slot behavior bit-for-bit.
    fn run_step_inner(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids_exp: &[u32],
        positions_exp: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
        packed: Option<(&[u32], &[u32], &[u32])>,
    ) -> Result<()> {
        let rows = slot_ids_exp.len();
        ensure!(
            positions_exp.len() == rows && token_ids.len() == rows,
            "BatchEngine::run_step_inner: rows {rows} vs positions {} vs tokens {}",
            positions_exp.len(),
            token_ids.len()
        );

        // Packed multi-token metadata buffers for the `*_packed` stateful
        // kernels (active-slot-indexed, NOT per-row). Unpacked steps skip this.
        let (row_starts_v, row_lens_v, active_slots_v, num_active) = match packed {
            Some((act, rs, rl)) => {
                let n = act.len();
                let mut s_v = slice_f32(&self.ws.row_starts, 0, n)?;
                let mut l_v = slice_f32(&self.ws.row_lens, 0, n)?;
                let mut a_v = slice_f32(&self.ws.active_slots, 0, n)?;
                fill_u32(&mut s_v, rs)?;
                fill_u32(&mut l_v, rl)?;
                fill_u32(&mut a_v, act)?;
                (Some(s_v), Some(l_v), Some(a_v), n)
            }
            None => (None, None, None, 0),
        };

        // Paged-KV dual-write: ensure every active slot's page tables cover the
        // write position(s) this step appends (pos + 1 unpacked, pos +
        // row_lens[s] packed) before the layer loop records any append.
        // No-op when `LLMH_PAGED_KV` is unset.
        if pool.paged_kv.is_some() {
            if let Some((act, _, rl)) = packed {
                for (s, &slot) in act.iter().enumerate() {
                    let slot = slot as usize;
                    let pos = pool.positions[slot] as usize;
                    pool.paged_sync_len(slot, pos + rl[s] as usize)?;
                }
            } else {
                for (row, &s) in slot_ids_exp.iter().enumerate() {
                    let slot = s as usize;
                    let pos = positions_exp[row] as usize;
                    pool.paged_sync_len(slot, pos + 1)?;
                }
            }
        }

        // Copy pre-gathered per-slot PLE n-gram embeddings into GPU workspace.
        if pool.ple_layer.is_some() {
            let dst = &mut self.ws.ple_emb.as_f32_mut()[..rows * PLE_EMBED_DIM];
            if let Some(src) = ple_embeds {
                ensure!(src.len() == rows * PLE_EMBED_DIM, "ple_embeds len {} != {}", src.len(), rows * PLE_EMBED_DIM);
                dst.copy_from_slice(src);
            } else {
                dst.fill(0.0);
            }
            // Rows of one slot are contiguous and ascending, so the per-row
            // history update below keeps packed multi-token runs exact.
            for (r, &s) in slot_ids_exp.iter().enumerate() {
                let si = s as usize;
                let hist = pool.ple_histories[si];
                pool.ple_histories[si] = [hist[1], token_ids[r] as i64];
            }
        }

        let mut tokens_v = slice_f32(&self.ws.tokens, 0, rows)?;
        let mut slots_v = slice_f32(&self.ws.slot_ids, 0, rows)?;
        let mut pos_v = slice_f32(&self.ws.positions, 0, rows)?;
        let mut rope_v = slice_f32(&self.ws.rope_tables, 0, rows * QSA_ROTARY_DIM)?;
        fill_u32(&mut tokens_v, token_ids)?;
        fill_u32(&mut slots_v, slot_ids_exp)?;
        fill_u32(&mut pos_v, positions_exp)?;
        fill_rope_tables(&mut rope_v, positions_exp)?;

        let embedded_v = slice_f32(&self.ws.embedded, 0, rows * GDN_HIDDEN)?;
        let hyper_v = slice_f32(&self.ws.hyper, 0, rows * DECODER_FLAT_HIDDEN)?;
        let block_out_v = slice_f32(&self.ws.block_out, 0, rows * GDN_HIDDEN)?;
        let hc_mix_v = slice_f32(&self.ws.hc_mix, 0, rows * 256)?;
        let hc_inj_v = slice_f32(&self.ws.hc_inj, 0, rows * HC_STREAMS)?;
        let hc_rms_v = slice_f32(&self.ws.hc_rms, 0, rows * HC_STREAMS)?;
        let hc_mixed_v = slice_f32(&self.ws.hc_mixed, 0, rows * GDN_HIDDEN)?;

        let gdn_qkv_v = slice_f32(&self.ws.gdn_qkv, 0, rows * GDN_CONV_DIM)?;
        let gdn_z_v = slice_f32(&self.ws.gdn_z, 0, rows * GDN_VALUE_DIM)?;
        let gdn_a_v = slice_f32(&self.ws.gdn_a, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_b_v = slice_f32(&self.ws.gdn_b, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_conv_v = slice_f32(&self.ws.gdn_conv, 0, rows * GDN_CONV_DIM)?;
        let gdn_act_v = slice_f32(&self.ws.gdn_act, 0, rows * GDN_CONV_DIM)?;
        let gdn_q_l2_v = slice_f32(&self.ws.gdn_q_l2, 0, rows * GDN_KEY_DIM)?;
        let gdn_q_v = slice_f32(&self.ws.gdn_q, 0, rows * GDN_KEY_DIM)?;
        let gdn_k_v = slice_f32(&self.ws.gdn_k, 0, rows * GDN_KEY_DIM)?;
        let gdn_v_v = slice_f32(&self.ws.gdn_v, 0, rows * GDN_VALUE_DIM)?;
        let gdn_aplus_v = slice_f32(&self.ws.gdn_a_plus, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_sp_v = slice_f32(&self.ws.gdn_softplus, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_g_v = slice_f32(&self.ws.gdn_g, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_beta_v = slice_f32(&self.ws.gdn_beta, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_y_v = slice_f32(&self.ws.gdn_y, 0, rows * GDN_VALUE_DIM)?;
        let gdn_gated_v = slice_f32(&self.ws.gdn_gated, 0, rows * GDN_VALUE_DIM)?;

        let qsa_qp_v = slice_f32(&self.ws.qsa_qp, 0, rows * QSA_HEADS * QSA_HEAD_DIM * 2)?;
        let qsa_qr_v = slice_f32(&self.ws.qsa_qr, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_gate_v = slice_f32(&self.ws.qsa_gate, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_qpost_v = slice_f32(&self.ws.qsa_qpost, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_kr_v = slice_f32(&self.ws.qsa_kr, 0, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_kpost_v = slice_f32(&self.ws.qsa_kpost, 0, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_v_v = slice_f32(&self.ws.qsa_v, 0, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_att_v = slice_f32(&self.ws.qsa_att, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;

        let ple_emb_v = slice_f32(&self.ws.ple_emb, 0, rows * PLE_EMBED_DIM)?;
        let ple_key_v = slice_f32(&self.ws.ple_key, 0, rows * PLE_FLAT)?;
        let ple_val_v = slice_f32(&self.ws.ple_val, 0, rows * PLE_HIDDEN)?;
        let ple_kn_v = slice_f32(&self.ws.ple_kn, 0, rows * PLE_FLAT)?;
        let ple_qn_v = slice_f32(&self.ws.ple_qn, 0, rows * PLE_FLAT)?;
        let ple_gated_v = slice_f32(&self.ws.ple_gated, 0, rows * PLE_FLAT)?;
        let ple_gates_v = slice_f32(&self.ws.ple_gates, 0, rows * PLE_STREAMS)?;
        let ple_norm_v = slice_f32(&self.ws.ple_norm, 0, rows * PLE_FLAT)?;
        let ple_conv_v = slice_f32(&self.ws.ple_conv, 0, rows * PLE_FLAT)?;
        let ple_act_v = slice_f32(&self.ws.ple_act, 0, rows * PLE_FLAT)?;
        let ple_out_v = slice_f32(&self.ws.ple_out, 0, rows * PLE_FLAT)?;

        let pairs = rows * TOP_K;
        let moe_rlog_v = slice_f32(&self.ws.moe_rlog, 0, rows * NUM_EXPERTS)?;
        let moe_id_v = slice_f32(&self.ws.moe_id, 0, pairs)?;
        let moe_ia_v = slice_f32(&self.ws.moe_ia, 0, pairs)?;
        let moe_wa_v = slice_f32(&self.ws.moe_wa, 0, pairs)?;
        let moe_wd_v = slice_f32(&self.ws.moe_wd, 0, pairs)?;
        let moe_hid_v = slice_f32(&self.ws.moe_hid, 0, pairs * MOE_INTERMEDIATE)?;
        let moe_eout_v = slice_f32(&self.ws.moe_eout, 0, pairs * MOE_HIDDEN)?;
        let moe_shid_v = slice_f32(&self.ws.moe_shid, 0, rows * MOE_INTERMEDIATE)?;
        let moe_sgain_v = slice_f32(&self.ws.moe_sgain, 0, rows)?;
        let moe_sout_v = slice_f32(&self.ws.moe_sout, 0, rows * MOE_HIDDEN)?;

        let top_mixed_v = slice_f32(&self.ws.top_mixed, 0, rows * GDN_HIDDEN)?;
        let top_logits_v = slice_f32(&self.ws.top_logits, 0, rows * self.vocab)?;
        let top_tok_v = slice_f32(&self.ws.top_tok, 0, rows)?;
        let top_max_v = slice_f32(&self.ws.top_max, 0, rows)?;

        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;

        k_elem::embed_rows(
            &mut rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &tokens_v,
            &embedded_v,
            GDN_HIDDEN,
        )?;
        k_elem::tile_embed(&mut rec, &embedded_v, &hyper_v, GDN_HIDDEN, HC_STREAMS)?;

        let qsa_scale = 1.0f32 / (QSA_HEAD_DIM as f32).sqrt();

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            // 1. Optional PLE
            if let (Some(ple_w), Some((ple_lid, ple_states))) = (lw.ple.as_ref(), pool.ple_layer.as_ref()) {
                if *ple_lid == layer_idx {
                    dispatch_dense_gemv_bn1(&mut rec, &ple_w.key_proj, &ple_emb_v, &ple_key_v, rows)?;
                    dispatch_dense_gemv_bn1(&mut rec, &ple_w.value_proj, &ple_emb_v, &ple_val_v, rows)?;
                    k_elem::grouped_rms_norm(&mut rec, &ple_key_v, &ple_w.norm_key, &ple_kn_v, PLE_HIDDEN, blk_ple::RMS_EPS)?;
                    k_elem::grouped_rms_norm(&mut rec, &hyper_v, &ple_w.norm_query, &ple_qn_v, PLE_HIDDEN, blk_ple::RMS_EPS)?;
                    // Verify's `blk_ple::gate` expects single-row slices (`PLE_HIDDEN` for value).
                    blk_ple::gate(&mut rec, &ple_kn_v, &ple_qn_v, &ple_val_v, &ple_gated_v, &ple_gates_v)?;
                    k_elem::grouped_rms_norm(&mut rec, &ple_gated_v, &ple_w.norm_conv, &ple_norm_v, PLE_HIDDEN, blk_ple::RMS_EPS)?;
                    let conv_w_view = gpu_tensor_as_bufview(&ple_w.conv_weight);
                    match (active_slots_v.as_ref(), row_starts_v.as_ref(), row_lens_v.as_ref()) {
                        (Some(a_v), Some(s_v), Some(l_v)) => {
                            batch_slots::ple_conv1d_packed(
                                &mut rec,
                                &ple_norm_v,
                                &conv_w_view,
                                ple_states,
                                &ple_conv_v,
                                a_v,
                                s_v,
                                l_v,
                                num_active,
                                rows,
                            )?;
                        }
                        _ => {
                            batch_slots::ple_conv1d(&mut rec, &ple_norm_v, &conv_w_view, ple_states, &ple_conv_v, &slots_v, rows)?;
                        }
                    }
                    k_elem::silu(&mut rec, &ple_conv_v, &ple_act_v)?;
                    k_elem::add_rp(&mut rec, &ple_gated_v, &ple_act_v, &ple_out_v)?;
                    k_elem::add_rp(&mut rec, &hyper_v, &ple_out_v, &hyper_v)?;
                }
            }

            // 2. Attention HC read
            dispatch_hc_read(
                &mut rec,
                &lw.attn_hc.norm,
                &lw.attn_hc.down,
                &lw.attn_hc.up,
                lw.attn_hc.inject.as_ref(),
                &hyper_v,
                &hc_mix_v,
                &hc_inj_v,
                &hc_rms_v,
                &hc_mixed_v,
                rows,
            )?;

            // 3. GDN or QSA (slot-indexed!)
            if let Some(gw) = lw.gdn.as_ref() {
                let gidx = pool.gdn_index[&layer_idx];
                dispatch_qmv_wide(&mut rec, &gw.in_proj_qkv, &hc_mixed_v, &gdn_qkv_v, rows)?;
                dispatch_qmv_wide(&mut rec, &gw.in_proj_z, &hc_mixed_v, &gdn_z_v, rows)?;
                dispatch_qmv_wide(&mut rec, &gw.in_proj_b, &hc_mixed_v, &gdn_b_v, rows)?;
                dispatch_qmv_wide(&mut rec, &gw.in_proj_a, &hc_mixed_v, &gdn_a_v, rows)?;
                let conv_w_view = gpu_tensor_as_bufview(&gw.conv_weight);
                match (active_slots_v.as_ref(), row_starts_v.as_ref(), row_lens_v.as_ref()) {
                    (Some(a_v), Some(s_v), Some(l_v)) => {
                        batch_slots::gdn_conv1d_packed(
                            &mut rec,
                            &gdn_qkv_v,
                            &conv_w_view,
                            &pool.gdn_conv[gidx],
                            &gdn_conv_v,
                            a_v,
                            s_v,
                            l_v,
                            num_active,
                            rows,
                        )?;
                    }
                    _ => {
                        batch_slots::gdn_conv1d(&mut rec, &gdn_qkv_v, &conv_w_view, &pool.gdn_conv[gidx], &gdn_conv_v, &slots_v, rows)?;
                    }
                }
                k_elem::silu(&mut rec, &gdn_conv_v, &gdn_act_v)?;
                blk_gdn::l2norm_precise(&mut rec, &gdn_act_v, &gdn_q_l2_v, &gdn_q_v, &gdn_k_v, &gdn_v_v, rows)?;
                k_gdn::gates(&mut rec, &gdn_a_v, &gdn_b_v, &gw.a_log, &gw.dt_bias, &gdn_g_v, &gdn_beta_v, &gdn_aplus_v, &gdn_sp_v)?;
                blk_gdn::compute_g_precise(&mut rec, &gdn_sp_v, &gw.a_log, &gdn_g_v)?;
                match (active_slots_v.as_ref(), row_starts_v.as_ref(), row_lens_v.as_ref()) {
                    (Some(a_v), Some(s_v), Some(l_v)) => {
                        batch_slots::gdn_recurrence_packed(
                            &mut rec,
                            &gdn_q_v,
                            &gdn_k_v,
                            &gdn_v_v,
                            &gdn_g_v,
                            &gdn_beta_v,
                            &pool.gdn_rec[gidx],
                            &gdn_y_v,
                            a_v,
                            s_v,
                            l_v,
                            num_active,
                            rows,
                        )?;
                    }
                    _ => {
                        batch_slots::gdn_recurrence(&mut rec, &gdn_q_v, &gdn_k_v, &gdn_v_v, &gdn_g_v, &gdn_beta_v, &pool.gdn_rec[gidx], &gdn_y_v, &slots_v, rows)?;
                    }
                }
                rec.dispatch(
                    &PipelineKey::new(KERNEL_GDN_NORM_GATE),
                    &[
                        (gdn_y_v.buffer(), gdn_y_v.offset()),
                        (gdn_z_v.buffer(), gdn_z_v.offset()),
                        (gw.norm_weight.buffer(), gw.norm_weight.offset),
                        (gdn_gated_v.buffer(), gdn_gated_v.offset()),
                    ],
                    &[GDN_RMS_EPS.to_bits()],
                    4,
                    DispatchShape::linear(rows * GDN_VALUE_HEADS, 32),
                )?;
                dispatch_qmv_wide(&mut rec, &gw.out_proj, &gdn_gated_v, &block_out_v, rows)?;
            } else if let Some(qw) = lw.qsa.as_ref() {
                let qidx = pool.qsa_index[&layer_idx];
                dispatch_qmv_wide(&mut rec, &qw.q_proj, &hc_mixed_v, &qsa_qp_v, rows)?;
                dispatch_qmv_wide(&mut rec, &qw.k_proj, &hc_mixed_v, &qsa_kr_v, rows)?;
                dispatch_qmv_wide(&mut rec, &qw.v_proj, &hc_mixed_v, &qsa_v_v, rows)?;
                k_attn::split_q_gate(&mut rec, &qsa_qp_v, &qsa_qr_v, &qsa_gate_v, QSA_HEADS)?;
                k_attn::norm_rope_partial(&mut rec, &qsa_qr_v, &qw.q_norm, &qsa_qpost_v, &rope_v, QSA_HEADS, RMS_NORM_EPS)?;
                k_attn::norm_rope_partial(&mut rec, &qsa_kr_v, &qw.k_norm, &qsa_kpost_v, &rope_v, QSA_KV_HEADS, RMS_NORM_EPS)?;
                batch_slots::kv_append(
                    &mut rec,
                    &qsa_kpost_v,
                    &qsa_v_v,
                    &pool.qsa_kcache[qidx],
                    &pool.qsa_vcache[qidx],
                    &slots_v,
                    &pos_v,
                    QSA_KV_HEADS,
                    pool.cap_tokens,
                    rows,
                )?;
                // Paged-KV dual-write: mirror this step's K/V into the physical
                // paged pool per (slot, qsa_layer). The contiguous caches above
                // remain the source of truth; sdpa_vector below still reads them.
                if let Some(paged) = pool.paged_kv.as_ref() {
                    let kv_elems = QSA_KV_HEADS * QSA_HEAD_DIM;
                    for (row, &s) in slot_ids_exp.iter().enumerate() {
                        let slot = s as usize;
                        let pos = positions_exp[row] as usize;
                        let mut k_row = qsa_kpost_v.clone();
                        k_row.rebind(qsa_kpost_v.offset() + row * kv_elems * 4, kv_elems, 4);
                        let mut v_row = qsa_v_v.clone();
                        v_row.rebind(qsa_v_v.offset() + row * kv_elems * 4, kv_elems, 4);
                        if !paged.int8_layers.is_empty() {
                            paged.int8_layers[qidx].append(
                                &mut rec,
                                &k_row,
                                &v_row,
                                &paged.page_table_bufs[slot][qidx],
                                pos,
                                1,
                            )?;
                        } else {
                            paged.layers[qidx].append(
                                &mut rec,
                                &k_row,
                                &v_row,
                                &paged.page_table_bufs[slot][qidx],
                                pos,
                                1,
                            )?;
                        }
                    }
                }
                // Attention read path: paged (`LLMH_PAGED_KV_READ=1`, requires
                // `LLMH_PAGED_KV=1` so the pool exists) or the default
                // contiguous-cache read. Both read the dual-written K/V.
                if crate::paged_kv::paged_kv_read_enabled()
                    && let Some(paged) = pool.paged_kv.as_ref()
                {
                    let q_elems = QSA_HEADS * QSA_HEAD_DIM;
                    for (row, &s) in slot_ids_exp.iter().enumerate() {
                        let slot = s as usize;
                        let kv_len = positions_exp[row] as usize + 1;
                        let mut q_row = qsa_qpost_v.clone();
                        q_row.rebind(qsa_qpost_v.offset() + row * q_elems * 4, q_elems, 4);
                        let mut att_row = qsa_att_v.clone();
                        att_row.rebind(qsa_att_v.offset() + row * q_elems * 4, q_elems, 4);
                        if !paged.int8_layers.is_empty() {
                            paged.int8_layers[qidx].sdpa_vector(
                                &mut rec,
                                &q_row,
                                &att_row,
                                &paged.page_table_bufs[slot][qidx],
                                QSA_HEADS,
                                kv_len,
                                qsa_scale,
                            )?;
                        } else {
                            paged.layers[qidx].sdpa_vector(
                                &mut rec,
                                &q_row,
                                &att_row,
                                &paged.page_table_bufs[slot][qidx],
                                QSA_HEADS,
                                kv_len,
                                qsa_scale,
                            )?;
                        }
                    }
                } else {
                    batch_slots::sdpa_vector(
                        &mut rec,
                        &qsa_qpost_v,
                        &pool.qsa_kcache[qidx],
                        &pool.qsa_vcache[qidx],
                        &qsa_att_v,
                        &slots_v,
                        &pos_v,
                        QSA_HEADS,
                        QSA_KV_HEADS,
                        pool.cap_tokens,
                        qsa_scale,
                        rows,
                    )?;
                }
                k_attn::qsa_output_gate(&mut rec, &qsa_att_v, &qsa_gate_v, &qsa_att_v)?;
                dispatch_qmv_wide(&mut rec, &qw.o_proj, &qsa_att_v, &block_out_v, rows)?;
            }

            // 4. Attention HC write
            blk_hc::hc_write(&mut rec, &hyper_v, &block_out_v, &hc_inj_v, &hyper_v, PLE_FLAT, GDN_HIDDEN, HC_STREAMS)?;

            // 5. MLP HC read
            dispatch_hc_read(
                &mut rec,
                &lw.mlp_hc.norm,
                &lw.mlp_hc.down,
                &lw.mlp_hc.up,
                lw.mlp_hc.inject.as_ref(),
                &hyper_v,
                &hc_mix_v,
                &hc_inj_v,
                &hc_rms_v,
                &hc_mixed_v,
                rows,
            )?;

            // 6. MoE (deduplicated across all active agents, B <= 16!)
            let mw = &lw.moe;
            dispatch_qmv_wide(&mut rec, &mw.router, &hc_mixed_v, &moe_rlog_v, rows)?;
            rec.dispatch(
                &PipelineKey::new("k_batch_router_select"),
                &[
                    (moe_rlog_v.buffer(), moe_rlog_v.offset()),
                    (moe_id_v.buffer(), moe_id_v.offset()),
                    (moe_ia_v.buffer(), moe_ia_v.offset()),
                    (moe_wa_v.buffer(), moe_wa_v.offset()),
                    (moe_wd_v.buffer(), moe_wd_v.offset()),
                    (self.ws.moe_uniq.buffer(), self.ws.moe_uniq.offset()),
                ],
                &[NUM_EXPERTS as u32, TOP_K as u32, rows as u32],
                6,
                DispatchShape::linear(1, rows * 64),
            )?;
            rec.dispatch(
                &PipelineKey::new("k_batch_moe_gate_up_swiglu"),
                &[
                    (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                    (mw.expert_gate.weight.buffer(), mw.expert_gate.weight.offset),
                    (mw.expert_gate.scales.buffer(), mw.expert_gate.scales.offset),
                    (mw.expert_gate.biases.buffer(), mw.expert_gate.biases.offset),
                    (mw.expert_up.weight.buffer(), mw.expert_up.weight.offset),
                    (mw.expert_up.scales.buffer(), mw.expert_up.scales.offset),
                    (mw.expert_up.biases.buffer(), mw.expert_up.biases.offset),
                    (self.ws.moe_uniq.buffer(), self.ws.moe_uniq.offset()),
                    (moe_hid_v.buffer(), moe_hid_v.offset()),
                ],
                &[MOE_HIDDEN as u32, MOE_INTERMEDIATE as u32, mw.expert_gate.group_size as u32, TOP_K as u32],
                9,
                DispatchShape {
                    threadgroups: MTLSize { width: pairs, height: MOE_INTERMEDIATE.div_ceil(4), depth: 1 },
                    threads_per_threadgroup: MTLSize { width: 64, height: 1, depth: 1 },
                },
            )?;
            rec.dispatch(
                &PipelineKey::new("k_batch_moe_down"),
                &[
                    (moe_hid_v.buffer(), moe_hid_v.offset()),
                    (mw.expert_down.weight.buffer(), mw.expert_down.weight.offset),
                    (mw.expert_down.scales.buffer(), mw.expert_down.scales.offset),
                    (mw.expert_down.biases.buffer(), mw.expert_down.biases.offset),
                    (self.ws.moe_uniq.buffer(), self.ws.moe_uniq.offset()),
                    (moe_eout_v.buffer(), moe_eout_v.offset()),
                ],
                &[MOE_INTERMEDIATE as u32, MOE_HIDDEN as u32, mw.expert_down.group_size as u32],
                6,
                DispatchShape {
                    threadgroups: MTLSize { width: pairs, height: MOE_HIDDEN.div_ceil(8), depth: 1 },
                    threads_per_threadgroup: MTLSize { width: 64, height: 1, depth: 1 },
                },
            )?;
            let shared_kernel = match rows {
                2 => KERNEL_SHARED_GATE_UP_M2,
                3 => KERNEL_SHARED_GATE_UP_M3,
                4 => KERNEL_SHARED_GATE_UP_M4,
                5 => "k_verify_shared_gate_up_swiglu_m5",
                6 => "k_verify_shared_gate_up_swiglu_m6",
                7 => "k_verify_shared_gate_up_swiglu_m7",
                8 => "k_verify_shared_gate_up_swiglu_m8",
                9 => "k_verify_shared_gate_up_swiglu_m9",
                10 => "k_verify_shared_gate_up_swiglu_m10",
                11 => "k_verify_shared_gate_up_swiglu_m11",
                12 => "k_verify_shared_gate_up_swiglu_m12",
                13 => "k_verify_shared_gate_up_swiglu_m13",
                14 => "k_verify_shared_gate_up_swiglu_m14",
                15 => "k_verify_shared_gate_up_swiglu_m15",
                16 => "k_verify_shared_gate_up_swiglu_m16",
                _ => unreachable!(),
            };
            rec.dispatch(
                &PipelineKey::new(shared_kernel),
                &[
                    (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                    (mw.shared_gate.weight.buffer(), mw.shared_gate.weight.offset),
                    (mw.shared_gate.scales.buffer(), mw.shared_gate.scales.offset),
                    (mw.shared_gate.biases.buffer(), mw.shared_gate.biases.offset),
                    (mw.shared_up.weight.buffer(), mw.shared_up.weight.offset),
                    (mw.shared_up.scales.buffer(), mw.shared_up.scales.offset),
                    (mw.shared_up.biases.buffer(), mw.shared_up.biases.offset),
                    (mw.shared_switch.weight.buffer(), mw.shared_switch.weight.offset),
                    (mw.shared_switch.scales.buffer(), mw.shared_switch.scales.offset),
                    (mw.shared_switch.biases.buffer(), mw.shared_switch.biases.offset),
                    (moe_shid_v.buffer(), moe_shid_v.offset()),
                    (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                ],
                &[MOE_HIDDEN as u32, MOE_INTERMEDIATE as u32, mw.shared_gate.group_size as u32],
                12,
                DispatchShape {
                    threadgroups: MTLSize { width: 1, height: MOE_INTERMEDIATE.div_ceil(4) + 1, depth: 1 },
                    threads_per_threadgroup: MTLSize { width: 64, height: 1, depth: 1 },
                },
            )?;
            dispatch_qmv_wide(&mut rec, &mw.shared_down, &moe_shid_v, &moe_sout_v, rows)?;
            rec.dispatch(
                &PipelineKey::new(KERNEL_MOE_COMBINE),
                &[
                    (moe_eout_v.buffer(), moe_eout_v.offset()),
                    (moe_wa_v.buffer(), moe_wa_v.offset()),
                    (moe_sout_v.buffer(), moe_sout_v.offset()),
                    (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                    (block_out_v.buffer(), block_out_v.offset()),
                ],
                &[TOP_K as u32, MOE_HIDDEN as u32],
                5,
                DispatchShape {
                    threadgroups: MTLSize { width: MOE_HIDDEN.div_ceil(256), height: rows, depth: 1 },
                    threads_per_threadgroup: MTLSize { width: 256, height: 1, depth: 1 },
                },
            )?;

            // 7. MLP HC write
            blk_hc::hc_write(&mut rec, &hyper_v, &block_out_v, &hc_inj_v, &hyper_v, PLE_FLAT, GDN_HIDDEN, HC_STREAMS)?;
        }

        // 8. Top head: mixer + wide lm_head + argmax
        dispatch_hc_read(
            &mut rec,
            &self.top_hc.norm,
            &self.top_hc.down,
            &self.top_hc.up,
            None,
            &hyper_v,
            &hc_mix_v,
            &hc_inj_v,
            &hc_rms_v,
            &top_mixed_v,
            rows,
        )?;
        dispatch_qmv_wide(&mut rec, &self.lm_head, &top_mixed_v, &top_logits_v, rows)?;
        blk_top::argmax(&mut rec, &top_logits_v, &self.ws.top_argmax, &top_tok_v, &top_max_v, self.vocab, rows)?;

        rec.commit_and_wait()?;

        match packed {
            Some((act, _, rl)) => {
                for (s, &slot) in act.iter().enumerate() {
                    let slot = slot as usize;
                    pool.positions[slot] += rl[s];
                    let pos = pool.positions[slot] as usize;
                    pool.paged_sync_len(slot, pos)?;
                }
            }
            None => {
                for &s in slot_ids_exp {
                    let slot = s as usize;
                    pool.positions[slot] += 1;
                    let pos = pool.positions[slot] as usize;
                    pool.paged_sync_len(slot, pos)?;
                }
            }
        }
        Ok(())
    }
}

fn gpu_tensor_as_bufview(t: &GpuTensor) -> BufView {
    BufView::from_tensor(t)
}
