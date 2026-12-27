//! V6 — PLE on Metal, with CPU n-gram rows and sidecar gather.
//!
//! The 12.8 GB sidecar remains mmap'ed on the CPU. Only the sixteen gathered
//! q4/g32 rows per token are copied to a shared activation buffer. Dense BF16
//! projections and norms reuse V4a/V3; this module adds the stream gate and
//! the dilated convolution. Convolution state stays in a dedicated shared
//! GPU buffer and n-gram history stays in Rust. No weight is materialized as
//! f32 and no production path waits for GPU completion.

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::{DType, Pack};
use model::ple::{
    PLE_CONTEXT_LEN, PLE_CONV_DILATION, PLE_CONV_KERNEL, PLE_CONV_STATE_LEN, PLE_EMBED_DIM,
    PLE_EOS_ID, PLE_FLAT, PLE_HIDDEN, PLE_STREAMS, PleEmbedding, PleWeights,
};
use model::precision::round_bf16 as cpu_round_bf16;

use crate::arena::{Arena, BufView};
use crate::pack::{GpuPack, GpuTensor};
use crate::{k_dense, k_elem};

pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_ple.metal");
pub const KERNEL_GATE: &str = "k_ple_gate";
pub const KERNEL_CONV1D: &str = "k_ple_conv1d";
pub const GATE_THREADS: usize = PLE_HIDDEN / 4;
pub const ELEM_THREADS: usize = 256;
pub const RMS_EPS: f32 = 1e-6;

pub fn gate_key() -> PipelineKey {
    PipelineKey::new(KERNEL_GATE)
}

pub fn conv1d_key() -> PipelineKey {
    PipelineKey::new(KERNEL_CONV1D)
}

/// BF16-rounded `sqrt(2048)`, the divisor used by the eager MLX gate.
pub fn gate_divisor() -> f32 {
    cpu_round_bf16((PLE_HIDDEN as f64).sqrt() as f32)
}

/// BF16-rounded gate magnitude floor.
pub fn gate_floor() -> f32 {
    cpu_round_bf16(1e-6)
}

fn ensure_f32(view: &BufView, label: &str) -> Result<()> {
    ensure!(
        view.len_bytes() == view.elements() * 4 && view.offset().is_multiple_of(4),
        "{label} must be an aligned f32 BufView"
    );
    Ok(())
}

fn rows_for(view: &BufView, width: usize, label: &str) -> Result<usize> {
    ensure_f32(view, label)?;
    ensure!(
        view.elements() > 0 && view.elements().is_multiple_of(width),
        "{label} length {} is not a non-zero multiple of {width}",
        view.elements()
    );
    Ok(view.elements() / width)
}

fn ensure_bf16_weight(tensor: &GpuTensor, shape: &[usize], label: &str) -> Result<()> {
    ensure!(
        tensor.dtype == DType::BF16,
        "{label} {} has dtype {:?}, expected BF16",
        tensor.name,
        tensor.dtype
    );
    let shape_ok = tensor.shape == shape
        || (tensor.shape.len() == shape.len()
            && tensor.shape.iter().product::<usize>() == shape.iter().product::<usize>());
    ensure!(
        shape_ok,
        "{label} {} has shape {:?}, expected {shape:?}",
        tensor.name,
        tensor.shape
    );
    ensure!(
        tensor.offset.is_multiple_of(4),
        "{label} {} has unaligned byte offset {}",
        tensor.name,
        tensor.offset
    );
    Ok(())
}

/// `gated[row,stream,:] = value[row,:] * sigmoid(gate(row,stream))`.
/// `gates` is `[rows,4]`, useful for parity and later fusion work.
pub fn gate(
    rec: &mut Recorder<'_>,
    key: &BufView,
    query: &BufView,
    value: &BufView,
    gated: &BufView,
    gates: &BufView,
) -> Result<()> {
    let rows = rows_for(key, PLE_FLAT, "PLE gate key")?;
    for (view, label) in [(query, "query"), (gated, "gated")] {
        ensure_f32(view, label)?;
        ensure!(
            view.elements() == key.elements(),
            "PLE gate {label} has {} elements, expected {}",
            view.elements(),
            key.elements()
        );
    }
    ensure_f32(value, "PLE gate value")?;
    ensure!(
        value.elements() == rows * PLE_HIDDEN,
        "PLE gate value has {} elements, expected {}",
        value.elements(),
        rows * PLE_HIDDEN
    );
    ensure_f32(gates, "PLE gate scalars")?;
    ensure!(
        gates.elements() == rows * PLE_STREAMS,
        "PLE gate scalars have {} elements, expected {}",
        gates.elements(),
        rows * PLE_STREAMS
    );
    rec.dispatch(
        &gate_key(),
        &[
            (key.buffer(), key.offset()),
            (query.buffer(), query.offset()),
            (value.buffer(), value.offset()),
            (gated.buffer(), gated.offset()),
            (gates.buffer(), gates.offset()),
        ],
        &[gate_divisor().to_bits(), gate_floor().to_bits()],
        5,
        DispatchShape::linear(rows * PLE_STREAMS, GATE_THREADS),
    )
}

/// Raw BF16-rounded dilated convolution plus the next nine-line state.
pub fn conv1d(
    rec: &mut Recorder<'_>,
    normed: &BufView,
    weight: &GpuTensor,
    state: &BufView,
    convolution: &BufView,
) -> Result<()> {
    let rows = rows_for(normed, PLE_FLAT, "PLE convolution input")?;
    ensure_f32(state, "PLE convolution state")?;
    ensure!(
        state.elements() == PLE_CONV_STATE_LEN * PLE_FLAT,
        "PLE convolution state has {} elements, expected {}",
        state.elements(),
        PLE_CONV_STATE_LEN * PLE_FLAT
    );
    ensure_f32(convolution, "PLE convolution output")?;
    ensure!(
        convolution.elements() == normed.elements(),
        "PLE convolution output has {} elements, expected {}",
        convolution.elements(),
        normed.elements()
    );
    ensure_bf16_weight(
        weight,
        &[PLE_FLAT, PLE_CONV_KERNEL, 1],
        "PLE convolution weight",
    )?;
    ensure!(
        PLE_CONV_DILATION == 3,
        "the V6 kernel is specialized for dilation 3"
    );
    rec.dispatch(
        &conv1d_key(),
        &[
            (normed.buffer(), normed.offset()),
            (weight.buffer(), weight.offset),
            (state.buffer(), state.offset()),
            (convolution.buffer(), convolution.offset()),
        ],
        &[rows as u32],
        4,
        DispatchShape::linear(PLE_FLAT.div_ceil(ELEM_THREADS), ELEM_THREADS),
    )
}

/// GPU-resident BF16 parameters, cloned as no-copy `(buffer,offset)` views.
pub struct PleGpuWeights {
    key_proj: GpuTensor,
    value_proj: GpuTensor,
    norm_key: GpuTensor,
    norm_query: GpuTensor,
    norm_conv: GpuTensor,
    conv_weight: GpuTensor,
}

impl PleGpuWeights {
    pub fn load(pack: &GpuPack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.ple");
        let get = |suffix: &str, shape: &[usize]| -> Result<GpuTensor> {
            let name = format!("{base}.{suffix}");
            let tensor = pack
                .tensor(&name)
                .with_context(|| format!("missing PLE tensor {name}"))?;
            ensure_bf16_weight(tensor, shape, "PLE parameter")?;
            Ok(tensor.clone())
        };
        let result = Self {
            key_proj: get("key_proj.weight", &[PLE_FLAT, PLE_EMBED_DIM])?,
            value_proj: get("value_proj.weight", &[PLE_HIDDEN, PLE_EMBED_DIM])?,
            norm_key: get("norm_key.weight", &[PLE_FLAT])?,
            norm_query: get("norm_query.weight", &[PLE_FLAT])?,
            norm_conv: get("norm_conv.weight", &[PLE_FLAT])?,
            conv_weight: get("conv_weight", &[PLE_FLAT, PLE_CONV_KERNEL, 1])?,
        };
        ensure!(
            result.key_proj.offset.is_multiple_of(8) && result.value_proj.offset.is_multiple_of(8),
            "PLE dense projections require 8-byte-aligned pack offsets"
        );
        Ok(result)
    }
}

/// Full PLE state checkpoint. Call only when prior GPU work is synchronized.
#[derive(Debug, Clone)]
pub struct PleSnapshot {
    pub conv: Vec<f32>,
    pub history: [i64; PLE_CONTEXT_LEN],
}

/// Activation views produced by one block call. They remain owned by the
/// caller's arena; do not reset that arena while using any of these views.
pub struct PleForward {
    pub rows: Vec<i64>,
    pub next_history: [i64; PLE_CONTEXT_LEN],
    pub embedding: BufView,
    pub key: BufView,
    pub key_normed: BufView,
    pub query_normed: BufView,
    pub value: BufView,
    pub gates: BufView,
    pub gated: BufView,
    pub normed_gated: BufView,
    pub convolution: BufView,
    pub activated: BufView,
    pub output: BufView,
}

/// Stateful PLE block. The CPU weights are used only for exact row hashing and
/// selective sidecar gather; all remaining arithmetic is encoded on the GPU.
pub struct PleBlock<'a> {
    cpu_weights: PleWeights<'a>,
    gpu_weights: PleGpuWeights,
    conv_state: BufView,
    history: [i64; PLE_CONTEXT_LEN],
}

impl<'a> PleBlock<'a> {
    pub fn load(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        cpu_pack: &'a Pack,
        layer: usize,
    ) -> Result<Self> {
        let cpu_weights = PleWeights::load(cpu_pack, layer)?;
        let gpu_weights = PleGpuWeights::load(gpu_pack, layer)?;
        let mut state_arena = Arena::new(&ctx.device);
        let mut conv_state = state_arena.alloc_f32(PLE_CONV_STATE_LEN * PLE_FLAT)?;
        conv_state.fill_f32(&vec![0.0; PLE_CONV_STATE_LEN * PLE_FLAT]);
        // BufView retains its MTLBuffer, so dropping this one-allocation arena
        // does not release or alias the persistent state with activation pools.
        drop(state_arena);
        Ok(Self {
            cpu_weights,
            gpu_weights,
            conv_state,
            history: [PLE_EOS_ID; PLE_CONTEXT_LEN],
        })
    }

    pub fn history(&self) -> [i64; PLE_CONTEXT_LEN] {
        self.history
    }

    /// Update the host-side n-gram history (used by V14 verify/commit rollback).
    pub fn set_history(&mut self, history: [i64; PLE_CONTEXT_LEN]) {
        self.history = history;
    }

    /// Persistent GPU convolution state view `[9, 8192]` (used by V14 verify/commit).
    pub fn conv_state(&self) -> &BufView {
        &self.conv_state
    }

    /// Mutable view of the persistent GPU convolution state (used by V14 commit rollback).
    pub fn conv_state_mut(&mut self) -> &mut BufView {
        &mut self.conv_state
    }

    /// Borrow the read-only CPU n-gram sidecar weights (`Sync` for parallel gather).
    pub fn cpu_weights(&self) -> &PleWeights<'a> {
        &self.cpu_weights
    }

    /// Compute exact rows and gather the sidecar using an explicit starting history.
    pub fn embedding_with_history(
        &self,
        ids: &[u32],
        history: [i64; PLE_CONTEXT_LEN],
    ) -> Result<PleEmbedding> {
        self.cpu_weights.embedding(ids, history)
    }

    /// Advisory sidecar page prefetch for `ids` after `history` (IDXi).
    pub fn prefetch_with_history(&self, ids: &[u32], history: [i64; PLE_CONTEXT_LEN]) {
        self.cpu_weights.prefetch(ids, history);
    }

    /// Compute exact rows and gather the sidecar without changing block state.
    pub fn embedding(&self, ids: &[u32]) -> Result<PleEmbedding> {
        self.cpu_weights.embedding(ids, self.history)
    }

    /// Snapshot both GPU convolution state and Rust n-gram history.
    pub fn snapshot(&self) -> PleSnapshot {
        PleSnapshot {
            conv: self.conv_state.as_f32().to_vec(),
            history: self.history,
        }
    }

    /// Restore a checkpoint into the persistent shared GPU buffer and Rust.
    pub fn restore(&mut self, snapshot: &PleSnapshot) -> Result<()> {
        ensure!(
            snapshot.conv.len() == PLE_CONV_STATE_LEN * PLE_FLAT,
            "PLE snapshot has {} convolution values, expected {}",
            snapshot.conv.len(),
            PLE_CONV_STATE_LEN * PLE_FLAT
        );
        self.conv_state.fill_f32(&snapshot.conv);
        self.history = snapshot.history;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.conv_state
            .fill_f32(&vec![0.0; PLE_CONV_STATE_LEN * PLE_FLAT]);
        self.history = [PLE_EOS_ID; PLE_CONTEXT_LEN];
    }

    /// Encode one PLE call in the current command buffer. CPU row/gather work
    /// happens before dispatch; history advances only after all validation and
    /// encoding succeed. The caller commits and, in tests, synchronizes.
    pub fn forward(
        &mut self,
        rec: &mut Recorder<'_>,
        arena: &mut Arena,
        hidden: &BufView,
        ids: &[u32],
    ) -> Result<PleForward> {
        let rows = rows_for(hidden, PLE_FLAT, "PLE hidden")?;
        ensure!(!ids.is_empty(), "PLE forward requires at least one token");
        ensure!(
            ids.len() == rows,
            "PLE token count {} does not match hidden rows {rows}",
            ids.len()
        );
        let embedding = self.embedding(ids)?;
        ensure!(
            embedding.values.len() == rows * PLE_EMBED_DIM,
            "PLE gather returned {} values, expected {}",
            embedding.values.len(),
            rows * PLE_EMBED_DIM
        );

        let mut embedding_gpu = arena.alloc_f32(rows * PLE_EMBED_DIM)?;
        embedding_gpu.fill_f32(&embedding.values);
        let key = arena.alloc_f32(rows * PLE_FLAT)?;
        let value = arena.alloc_f32(rows * PLE_HIDDEN)?;
        let key_normed = arena.alloc_f32(rows * PLE_FLAT)?;
        let query_normed = arena.alloc_f32(rows * PLE_FLAT)?;
        let gates = arena.alloc_f32(rows * PLE_STREAMS)?;
        let gated = arena.alloc_f32(rows * PLE_FLAT)?;
        let normed_gated = arena.alloc_f32(rows * PLE_FLAT)?;
        let convolution = arena.alloc_f32(rows * PLE_FLAT)?;
        let activated = arena.alloc_f32(rows * PLE_FLAT)?;
        let output = arena.alloc_f32(rows * PLE_FLAT)?;

        k_dense::matmul(rec, &embedding_gpu, &self.gpu_weights.key_proj, &key, rows)?;
        k_dense::matmul(
            rec,
            &embedding_gpu,
            &self.gpu_weights.value_proj,
            &value,
            rows,
        )?;
        k_elem::grouped_rms_norm(
            rec,
            &key,
            &self.gpu_weights.norm_key,
            &key_normed,
            PLE_HIDDEN,
            RMS_EPS,
        )?;
        k_elem::grouped_rms_norm(
            rec,
            hidden,
            &self.gpu_weights.norm_query,
            &query_normed,
            PLE_HIDDEN,
            RMS_EPS,
        )?;
        gate(rec, &key_normed, &query_normed, &value, &gated, &gates)?;
        k_elem::grouped_rms_norm(
            rec,
            &gated,
            &self.gpu_weights.norm_conv,
            &normed_gated,
            PLE_HIDDEN,
            RMS_EPS,
        )?;
        conv1d(
            rec,
            &normed_gated,
            &self.gpu_weights.conv_weight,
            &self.conv_state,
            &convolution,
        )?;
        k_elem::silu(rec, &convolution, &activated)?;
        k_elem::add_rp(rec, &gated, &activated, &output)?;

        self.history = embedding.next_history;
        Ok(PleForward {
            rows: embedding.rows,
            next_history: embedding.next_history,
            embedding: embedding_gpu,
            key,
            key_normed,
            query_normed,
            value,
            gates,
            gated,
            normed_gated,
            convolution,
            activated,
            output,
        })
    }
}

/// Combined V3 + V4a + V6 library. Helper names are region-prefixed, so no
/// source rewriting is needed (unlike kernels that share `bf16_element`).
pub fn kernel_source() -> String {
    format!(
        "// PLE block: V3 elementwise + V4a dense + V6 gate/conv.\n{}\n{}\n{}",
        k_elem::KERNEL_SOURCE,
        k_dense::KERNEL_SOURCE,
        KERNEL_SOURCE
    )
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_sources_match_the_oracle() {
        assert_eq!(PLE_CONV_STATE_LEN, 9);
        assert_eq!(PLE_STREAMS, 4);
        assert_eq!(GATE_THREADS, 512);
        assert_eq!(gate_divisor(), cpu_round_bf16(45.25483399593904));
        assert!(KERNEL_SOURCE.contains(KERNEL_GATE));
        assert!(KERNEL_SOURCE.contains(KERNEL_CONV1D));
        assert!(KERNEL_SOURCE.contains("fp contract(off)"));
        let combined = kernel_source();
        assert!(combined.contains(k_elem::KERNEL_RMS_NORM_ROW));
        assert!(combined.contains(k_dense::KERNEL_GEMV_BN1));
    }
}
