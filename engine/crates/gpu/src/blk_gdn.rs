//! V5b — complete GDN block, f32 delta-rule state and per-row checkpoints.
//!
//! The composition mirrors `model::gdn::GdnWeights::forward` in `Bf16Emu`:
//! V1 qmv projections → V5a conv/split/gates → delta-rule recurrence → V3
//! RMSNorm → f32 sigmoid gate → V1 out projection. Weights stay in the
//! no-copy pack. A whole call is encoded without host synchronization.
//!
//! `rows` is 1 for decode and at most 4 for the V14 verify path. Since V5b
//! depends on V1 (not V8a), projections are dispatched independently per row.
//! The recurrence itself is one dispatch: each `(head,dv)` simdgroup loops
//! over rows in time order, which is the required sequential delta rule.

use anyhow::{Context, Result, anyhow, bail, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::DType;
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_CONV_STATE_LEN, GDN_HEAD_DIM, GDN_HIDDEN, GDN_KEY_DIM,
    GDN_REC_STATE_LEN, GDN_VALUE_DIM, GDN_VALUE_HEADS,
};

use crate::arena::{Arena, BufView};
use crate::k_elem;
use crate::k_gdn::{self, MAX_ROWS};
use crate::k_qmv::{Qmat, qmv};
use crate::pack::{GpuPack, GpuTensor};

const GROUP_SIZE: usize = 64;
const REC_THREADS: usize = 32;
const GATE_THREADS: usize = 256;
pub const GDN_RMS_EPS: f32 = 1e-6;

/// f32 elements in one row checkpoint: convolution tail + recurrent state.
pub const GDN_CHECKPOINT_LEN: usize = GDN_CONV_STATE_LEN + GDN_REC_STATE_LEN;

pub const REC_KERNEL_SOURCE: &str = include_str!("../kernels/k_gdn_rec.metal");
pub const KERNEL_RECURRENCE: &str = "k_gdn_recurrence";
pub const KERNEL_COMPUTE_G_PRECISE: &str = "k_gdn_compute_g_precise";
pub const KERNEL_L2NORM_PRECISE: &str = "k_gdn_l2norm_precise";
pub const KERNEL_CONV_CHECKPOINTS: &str = "k_gdn_conv_checkpoints";
pub const KERNEL_SIGMOID_GATE: &str = "k_gdn_sigmoid_gate";

pub fn recurrence_key() -> PipelineKey {
    PipelineKey::new(KERNEL_RECURRENCE)
}

pub fn l2norm_precise_key() -> PipelineKey {
    PipelineKey::new(KERNEL_L2NORM_PRECISE)
}

pub fn compute_g_precise_key() -> PipelineKey {
    PipelineKey::new(KERNEL_COMPUTE_G_PRECISE)
}

pub fn conv_checkpoints_key() -> PipelineKey {
    PipelineKey::new(KERNEL_CONV_CHECKPOINTS)
}

pub fn sigmoid_gate_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SIGMOID_GATE)
}

/// Quantized projections and small BF16 parameters of one GDN layer.
#[derive(Debug, Clone)]
pub struct BlkGdn {
    layer: usize,
    prefix: String,
    in_proj_qkv: Qmat,
    in_proj_z: Qmat,
    in_proj_b: Qmat,
    in_proj_a: Qmat,
    out_proj: Qmat,
    conv_weight: GpuTensor,
    a_log: GpuTensor,
    dt_bias: GpuTensor,
    norm_weight: GpuTensor,
}

impl BlkGdn {
    /// Open layer `layer` (0-based) without copying any weight to the GPU.
    pub fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        ensure!(
            layer < 40,
            "GDN layer {layer} is outside the 40-layer trunk"
        );
        let prefix = format!("language_model.model.layers.{layer}.linear_attn");
        let in_proj_qkv = Qmat::open(pack, &format!("{prefix}.in_proj_qkv"), GROUP_SIZE)
            .with_context(|| format!("{prefix}.in_proj_qkv"))?;
        let in_proj_z = Qmat::open(pack, &format!("{prefix}.in_proj_z"), GROUP_SIZE)
            .with_context(|| format!("{prefix}.in_proj_z"))?;
        let in_proj_b = Qmat::open(pack, &format!("{prefix}.in_proj_b"), GROUP_SIZE)
            .with_context(|| format!("{prefix}.in_proj_b"))?;
        let in_proj_a = Qmat::open(pack, &format!("{prefix}.in_proj_a"), GROUP_SIZE)
            .with_context(|| format!("{prefix}.in_proj_a"))?;
        let out_proj = Qmat::open(pack, &format!("{prefix}.out_proj"), GROUP_SIZE)
            .with_context(|| format!("{prefix}.out_proj"))?;
        for (mat, input, output, bits, label) in [
            (&in_proj_qkv, GDN_HIDDEN, GDN_CONV_DIM, 4, "in_proj_qkv"),
            (&in_proj_z, GDN_HIDDEN, GDN_VALUE_DIM, 4, "in_proj_z"),
            (&in_proj_b, GDN_HIDDEN, GDN_VALUE_HEADS, 4, "in_proj_b"),
            (&in_proj_a, GDN_HIDDEN, GDN_VALUE_HEADS, 4, "in_proj_a"),
            (&out_proj, GDN_VALUE_DIM, GDN_HIDDEN, 8, "out_proj"),
        ] {
            // HF BF16 dense fallback loads as 8-bit; accept it to keep MTPLX path unchanged.
            ensure!(
                mat.input == input && mat.out == output && (mat.bits == bits || mat.bits == 8),
                "{prefix}.{label}: got [{} -> {}, {} bits], expected [{input} -> {output}, {bits} bits]",
                mat.input,
                mat.out,
                mat.bits
            );
        }

        let conv_weight = bf16_tensor(
            pack,
            &format!("{prefix}.conv1d.weight"),
            &[GDN_CONV_DIM, GDN_CONV_KERNEL, 1],
        )?;
        let a_log = bf16_tensor(pack, &format!("{prefix}.A_log"), &[GDN_VALUE_HEADS])?;
        let dt_bias = bf16_tensor(pack, &format!("{prefix}.dt_bias"), &[GDN_VALUE_HEADS])?;
        let norm_weight = bf16_tensor(pack, &format!("{prefix}.norm.weight"), &[GDN_HEAD_DIM])?;
        Ok(Self {
            layer,
            prefix,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            out_proj,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Run `x=[rows,2048]` to `out=[rows,2048]`, advancing `state`.
    ///
    /// When `ckpt` is present it has `rows * GDN_CHECKPOINT_LEN` f32 elements.
    /// Row `r` receives the state immediately after accepting that row, in
    /// `[conv | rec]` layout, ready for V14's `commit(n_accept)` rollback.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        out: &BufView,
        state: &GdnStateGpu,
        ws: &GdnWorkspace,
        rows: usize,
        ckpt: Option<&BufView>,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "{}: rows must be 1..={MAX_ROWS}, got {rows}",
            self.prefix
        );
        ensure!(
            rows <= ws.capacity,
            "{}: rows {rows} exceed workspace capacity {}",
            self.prefix,
            ws.capacity
        );
        ensure_f32_len(x, rows * GDN_HIDDEN, "GDN input")?;
        ensure_f32_len(out, rows * GDN_HIDDEN, "GDN output")?;
        if let Some(checkpoint) = ckpt {
            ensure_f32_len(checkpoint, rows * GDN_CHECKPOINT_LEN, "GDN row checkpoints")?;
        }

        let qkv = prefix_f32(&ws.qkv, rows * GDN_CONV_DIM)?;
        let z = prefix_f32(&ws.z, rows * GDN_VALUE_DIM)?;
        let a = prefix_f32(&ws.a, rows * GDN_VALUE_HEADS)?;
        let b = prefix_f32(&ws.b, rows * GDN_VALUE_HEADS)?;
        project_rows(rec, &self.in_proj_qkv, x, &qkv, rows)?;
        project_rows(rec, &self.in_proj_z, x, &z, rows)?;
        project_rows(rec, &self.in_proj_b, x, &b, rows)?;
        project_rows(rec, &self.in_proj_a, x, &a, rows)?;

        if let Some(checkpoint) = ckpt {
            conv_checkpoints(rec, &qkv, &state.conv, checkpoint, rows)?;
        }
        let conv = prefix_f32(&ws.conv, rows * GDN_CONV_DIM)?;
        let activated = prefix_f32(&ws.activated, rows * GDN_CONV_DIM)?;
        k_gdn::conv1d(rec, &qkv, &self.conv_weight, &state.conv, &conv)?;
        k_elem::silu(rec, &conv, &activated)?;

        let q_l2 = prefix_f32(&ws.q_l2, rows * GDN_KEY_DIM)?;
        let q = prefix_f32(&ws.q, rows * GDN_KEY_DIM)?;
        let k = prefix_f32(&ws.k, rows * GDN_KEY_DIM)?;
        let v = prefix_f32(&ws.v, rows * GDN_VALUE_DIM)?;
        l2norm_precise(rec, &activated, &q_l2, &q, &k, &v, rows)?;
        let g = prefix_f32(&ws.g, rows * GDN_VALUE_HEADS)?;
        let beta = prefix_f32(&ws.beta, rows * GDN_VALUE_HEADS)?;
        let a_plus = prefix_f32(&ws.a_plus, rows * GDN_VALUE_HEADS)?;
        let softplus = prefix_f32(&ws.softplus, rows * GDN_VALUE_HEADS)?;
        k_gdn::gates(
            rec,
            &a,
            &b,
            &self.a_log,
            &self.dt_bias,
            &g,
            &beta,
            &a_plus,
            &softplus,
        )?;
        compute_g_precise(rec, &softplus, &self.a_log, &g)?;

        let y = prefix_f32(&ws.y, rows * GDN_VALUE_DIM)?;
        recurrence(rec, &q, &k, &v, &g, &beta, &state.rec, &y, rows, ckpt)?;
        let normed = prefix_f32(&ws.normed, rows * GDN_VALUE_DIM)?;
        k_elem::rms_norm_row(
            rec,
            &y,
            Some(&self.norm_weight),
            &normed,
            GDN_HEAD_DIM,
            GDN_RMS_EPS,
        )?;
        let gated = prefix_f32(&ws.gated, rows * GDN_VALUE_DIM)?;
        sigmoid_gate(rec, &normed, &z, &gated)?;
        project_rows(rec, &self.out_proj, &gated, out, rows)?;
        Ok(())
    }

    /// Decode convenience wrapper (one row, no checkpoint).
    pub fn decode(
        &self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        out: &BufView,
        state: &GdnStateGpu,
        ws: &GdnWorkspace,
    ) -> Result<()> {
        self.forward(rec, x, out, state, ws, 1, None)
    }
}

/// Persistent f32 convolution and recurrent states of one GDN layer.
#[derive(Debug, Clone)]
pub struct GdnStateGpu {
    pub conv: BufView,
    pub rec: BufView,
}

impl GdnStateGpu {
    /// Allocate from the engine's shared arena and zero both states.
    pub fn new(arena: &mut Arena) -> Result<Self> {
        let mut conv = arena.alloc_f32(GDN_CONV_STATE_LEN)?;
        let mut rec = arena.alloc_f32(GDN_REC_STATE_LEN)?;
        conv.fill_f32(&vec![0.0; GDN_CONV_STATE_LEN]);
        rec.fill_f32(&vec![0.0; GDN_REC_STATE_LEN]);
        Ok(Self { conv, rec })
    }

    /// Reset outside a command buffer (host writes to shared activation memory).
    pub fn reset(&mut self) {
        self.conv.as_f32_mut().fill(0.0);
        self.rec.as_f32_mut().fill(0.0);
    }
}

/// Preallocated activation scratch. All views have `capacity` rows.
#[derive(Debug, Clone)]
pub struct GdnWorkspace {
    capacity: usize,
    pub qkv: BufView,
    pub z: BufView,
    pub a: BufView,
    pub b: BufView,
    pub conv: BufView,
    pub activated: BufView,
    pub q_l2: BufView,
    pub q: BufView,
    pub k: BufView,
    pub v: BufView,
    pub g: BufView,
    pub beta: BufView,
    pub a_plus: BufView,
    pub softplus: BufView,
    pub y: BufView,
    pub normed: BufView,
    pub gated: BufView,
}

impl GdnWorkspace {
    pub fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&capacity),
            "GdnWorkspace capacity must be 1..={MAX_ROWS}, got {capacity}"
        );
        Ok(Self {
            capacity,
            qkv: arena.alloc_f32(capacity * GDN_CONV_DIM)?,
            z: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            a: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            b: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            conv: arena.alloc_f32(capacity * GDN_CONV_DIM)?,
            activated: arena.alloc_f32(capacity * GDN_CONV_DIM)?,
            q_l2: arena.alloc_f32(capacity * GDN_KEY_DIM)?,
            q: arena.alloc_f32(capacity * GDN_KEY_DIM)?,
            k: arena.alloc_f32(capacity * GDN_KEY_DIM)?,
            v: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            g: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            beta: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            a_plus: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            softplus: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            y: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            normed: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            gated: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Split q/k/v and apply correctly rounded L2 normalization in one dispatch.
pub fn l2norm_precise(
    rec: &mut Recorder<'_>,
    x: &BufView,
    q_l2: &BufView,
    q: &BufView,
    k: &BufView,
    v: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "GDN precise L2 rows must be 1..={MAX_ROWS}, got {rows}"
    );
    ensure_f32_len(x, rows * GDN_CONV_DIM, "GDN precise L2 input")?;
    ensure_f32_len(q_l2, rows * GDN_KEY_DIM, "GDN precise L2 q_l2")?;
    ensure_f32_len(q, rows * GDN_KEY_DIM, "GDN precise L2 q")?;
    ensure_f32_len(k, rows * GDN_KEY_DIM, "GDN precise L2 k")?;
    ensure_f32_len(v, rows * GDN_VALUE_DIM, "GDN precise L2 v")?;
    rec.dispatch(
        &l2norm_precise_key(),
        &[
            (x.buffer(), x.offset()),
            (q_l2.buffer(), q_l2.offset()),
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
        ],
        &[k_gdn::q_scale().to_bits(), k_gdn::L2_EPS.to_bits()],
        5,
        DispatchShape::linear(rows * model::gdn::GDN_KEY_HEADS, 32),
    )
}

/// Precise f32 `compute_g` from V5a's BF16 softplus and the no-copy A_log.
/// This prevents small default-exp differences from accumulating in T2 state.
pub fn compute_g_precise(
    rec: &mut Recorder<'_>,
    softplus: &BufView,
    a_log: &GpuTensor,
    g: &BufView,
) -> Result<()> {
    ensure_f32(softplus, "GDN precise compute_g softplus")?;
    ensure_f32_len(g, softplus.elements(), "GDN precise compute_g output")?;
    ensure!(
        !softplus.as_f32().is_empty() && softplus.elements().is_multiple_of(GDN_VALUE_HEADS),
        "GDN precise compute_g needs complete 32-head rows"
    );
    ensure!(
        a_log.dtype == DType::BF16
            && a_log.elements() == GDN_VALUE_HEADS
            && a_log.offset.is_multiple_of(4),
        "GDN precise compute_g A_log must be aligned BF16 [32]"
    );
    rec.dispatch(
        &compute_g_precise_key(),
        &[
            (softplus.buffer(), softplus.offset()),
            (a_log.buffer(), a_log.offset),
            (g.buffer(), g.offset()),
        ],
        &[softplus.elements() as u32],
        3,
        DispatchShape::linear(softplus.elements().div_ceil(GATE_THREADS), GATE_THREADS),
    )
}

/// Delta-rule scan over one to four rows, with optional per-row recurrent
/// checkpoints. `ckpt` uses the combined layout documented by [`BlkGdn::forward`].
#[allow(clippy::too_many_arguments)]
pub fn recurrence(
    rec: &mut Recorder<'_>,
    q: &BufView,
    k: &BufView,
    v: &BufView,
    g: &BufView,
    beta: &BufView,
    state: &BufView,
    y: &BufView,
    rows: usize,
    ckpt: Option<&BufView>,
) -> Result<()> {
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "GDN recurrence rows must be 1..={MAX_ROWS}, got {rows}"
    );
    ensure_f32_len(q, rows * GDN_KEY_DIM, "GDN recurrence q")?;
    ensure_f32_len(k, rows * GDN_KEY_DIM, "GDN recurrence k")?;
    ensure_f32_len(v, rows * GDN_VALUE_DIM, "GDN recurrence v")?;
    ensure_f32_len(g, rows * GDN_VALUE_HEADS, "GDN recurrence g")?;
    ensure_f32_len(beta, rows * GDN_VALUE_HEADS, "GDN recurrence beta")?;
    ensure_f32_len(state, GDN_REC_STATE_LEN, "GDN recurrent state")?;
    ensure_f32_len(y, rows * GDN_VALUE_DIM, "GDN recurrence y")?;
    if let Some(checkpoint) = ckpt {
        ensure_f32_len(
            checkpoint,
            rows * GDN_CHECKPOINT_LEN,
            "GDN recurrence checkpoints",
        )?;
    }
    let checkpoint_binding = ckpt.map_or((state.buffer(), state.offset()), |checkpoint| {
        (checkpoint.buffer(), checkpoint.offset())
    });
    rec.dispatch(
        &recurrence_key(),
        &[
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (state.buffer(), state.offset()),
            (y.buffer(), y.offset()),
            checkpoint_binding,
        ],
        &[
            rows as u32,
            GDN_CHECKPOINT_LEN as u32,
            u32::from(ckpt.is_some()),
        ],
        8,
        DispatchShape::linear(GDN_VALUE_HEADS * GDN_HEAD_DIM, REC_THREADS),
    )
}

/// Write the convolution part of each row checkpoint before the live conv
/// state is advanced by V5a.
pub fn conv_checkpoints(
    rec: &mut Recorder<'_>,
    qkv: &BufView,
    initial_conv: &BufView,
    ckpt: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "GDN conv checkpoints rows must be 1..={MAX_ROWS}, got {rows}"
    );
    ensure_f32_len(qkv, rows * GDN_CONV_DIM, "GDN checkpoint qkv")?;
    ensure_f32_len(initial_conv, GDN_CONV_STATE_LEN, "GDN initial conv state")?;
    ensure_f32_len(ckpt, rows * GDN_CHECKPOINT_LEN, "GDN conv checkpoints")?;
    rec.dispatch(
        &conv_checkpoints_key(),
        &[
            (qkv.buffer(), qkv.offset()),
            (initial_conv.buffer(), initial_conv.offset()),
            (ckpt.buffer(), ckpt.offset()),
        ],
        &[rows as u32, GDN_CHECKPOINT_LEN as u32],
        3,
        DispatchShape::linear(GDN_CONV_DIM.div_ceil(GATE_THREADS), GATE_THREADS),
    )
}

/// F32 sigmoid of `z`, multiplied by the RMS-normalized row and rounded once.
pub fn sigmoid_gate(
    rec: &mut Recorder<'_>,
    normed: &BufView,
    z: &BufView,
    out: &BufView,
) -> Result<()> {
    ensure_f32(normed, "GDN gated norm input")?;
    ensure_f32_len(z, normed.elements(), "GDN sigmoid gate z")?;
    ensure_f32_len(out, normed.elements(), "GDN sigmoid gate output")?;
    ensure!(!normed.as_f32().is_empty(), "GDN sigmoid gate is empty");
    rec.dispatch(
        &sigmoid_gate_key(),
        &[
            (normed.buffer(), normed.offset()),
            (z.buffer(), z.offset()),
            (out.buffer(), out.offset()),
        ],
        &[normed.elements() as u32],
        3,
        DispatchShape::linear(normed.elements().div_ceil(GATE_THREADS), GATE_THREADS),
    )
}

/// Prefix view of the first `elements` f32 values.
pub fn prefix_f32(view: &BufView, elements: usize) -> Result<BufView> {
    slice_f32(view, 0, elements)
}

/// Typed subview used by V14 to select checkpoint rows and by projections.
pub fn slice_f32(view: &BufView, start: usize, elements: usize) -> Result<BufView> {
    let end = start
        .checked_add(elements)
        .context("GDN f32 subview overflows")?;
    ensure!(
        end <= view.elements(),
        "GDN f32 subview [{start},{end}) exceeds {} elements",
        view.elements()
    );
    ensure!(
        view.len_bytes() == view.elements() * 4 && view.offset().is_multiple_of(4),
        "GDN subview source must be an aligned f32 BufView"
    );
    let mut slice = view.clone();
    slice.rebind(view.offset() + start * 4, elements, 4);
    Ok(slice)
}

fn project_rows(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows > 0, "{}: projection needs rows > 0", mat.weight.name);
    ensure_f32_len(x, rows * mat.input, "GDN projection input")?;
    ensure_f32_len(y, rows * mat.out, "GDN projection output")?;
    for row in 0..rows {
        let input = slice_f32(x, row * mat.input, mat.input)?;
        let output = slice_f32(y, row * mat.out, mat.out)?;
        qmv(rec, mat, &input, &output)?;
    }
    Ok(())
}

fn bf16_tensor(pack: &GpuPack, name: &str, shape: &[usize]) -> Result<GpuTensor> {
    let tensor = pack
        .tensor(name)
        .or_else(|| pack.tensor(&name.replace(".weight", "")))
        .cloned()
        .with_context(|| format!("missing GDN tensor {name}"))?;
    // Accept equivalent shapes (e.g. conv1d HF [8192,1,4] vs MTPLX [8192,4,1]).
    let shape_ok = tensor.shape == shape
        || (tensor.elements() == shape.iter().product::<usize>()
            && tensor.shape.len() == shape.len());
    ensure!(
        shape_ok,
        "{name}: expected shape {shape:?}, got {:?}",
        tensor.shape
    );
    ensure!(
        tensor.offset % 4 == 0 || tensor.offset % 2 == 0,
        "{name}: byte offset {} is not aligned",
        tensor.offset
    );
    match tensor.dtype {
        DType::BF16 => {
            // Return with expected logical shape.
            if tensor.shape == shape {
                return Ok(tensor);
            }
            return Ok(GpuTensor {
                shape: shape.to_vec(),
                ..tensor
            });
        }
        DType::F32 => {
            // Convert F32 -> BF16 (HF stores A_log/norm.weight as F32 sometimes).
            use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLResource as _};
            let ptr = tensor.buffer().contents().as_ptr() as *const f32;
            let src = unsafe {
                std::slice::from_raw_parts(ptr.add(tensor.offset / 4), tensor.elements())
            };
            let mut out = Vec::with_capacity(src.len());
            for &v in src {
                let bits = v.to_bits();
                let bf = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                out.push(bf);
            }
            let device = tensor.buffer().device();
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 2) };
            let buf = unsafe {
                use objc2_metal::MTLResourceOptions;
                device.newBufferWithBytes_length_options(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or_else(|| anyhow!("alloc bf16 tensor {name}"))?;
            Ok(GpuTensor {
                shape: shape.to_vec(),
                dtype: DType::BF16,
                ..GpuTensor::detached(
                    name.to_string(),
                    "synthetic".to_string(),
                    buf,
                    0,
                    vec![],
                    DType::BF16,
                )
            })
        }
        DType::F16 => {
            use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLResource as _};
            let ptr = tensor.buffer().contents().as_ptr() as *const u16;
            let src = unsafe {
                std::slice::from_raw_parts(ptr.add(tensor.offset / 2), tensor.elements())
            };
            let mut out = Vec::with_capacity(src.len());
            for &h in src {
                let v = half::f16::from_bits(h).to_f32();
                let bits = v.to_bits();
                out.push(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
            }
            let device = tensor.buffer().device();
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 2) };
            let buf = unsafe {
                use objc2_metal::MTLResourceOptions;
                device.newBufferWithBytes_length_options(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or_else(|| anyhow!("alloc bf16 tensor {name}"))?;
            Ok(GpuTensor {
                shape: shape.to_vec(),
                dtype: DType::BF16,
                ..GpuTensor::detached(
                    name.to_string(),
                    "synthetic".to_string(),
                    buf,
                    0,
                    vec![],
                    DType::BF16,
                )
            })
        }
        other => bail!("{name}: expected BF16/F16/F32, got {:?}", other),
    }
}

fn ensure_f32(view: &BufView, label: &str) -> Result<()> {
    ensure!(
        view.len_bytes() == view.elements() * 4 && view.offset().is_multiple_of(4),
        "{label} must be an aligned f32 BufView"
    );
    Ok(())
}

fn ensure_f32_len(view: &BufView, elements: usize, label: &str) -> Result<()> {
    ensure_f32(view, label)?;
    ensure!(
        view.elements() == elements,
        "{label} has {} elements, expected {elements}",
        view.elements()
    );
    Ok(())
}

/// Combined MTLLibrary: V1 + V3 + V5a + V5b. Only V1/V3 share the helper name
/// `bf16_element`; region-local macro renaming avoids redefinition without
/// modifying either sibling's source.
pub fn kernel_source() -> String {
    let mut source = String::with_capacity(96 * 1024);
    source.push_str("// Combined GDN block library: V1 + V3 + V5a + V5b.\n");
    for (label, text) in [
        ("gdn_qmv", crate::k_qmv::KERNEL_SOURCE),
        ("gdn_elem", k_elem::KERNEL_SOURCE),
    ] {
        source.push_str(&format!("#define bf16_element {label}_bf16_element\n"));
        source.push_str(text);
        source.push_str("\n#undef bf16_element\n");
    }
    source.push_str(k_gdn::KERNEL_SOURCE);
    source.push('\n');
    source.push_str(REC_KERNEL_SOURCE);
    source
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_contains_every_stage_and_keeps_state_f32() {
        let source = kernel_source();
        for kernel in [
            crate::k_qmv::KERNEL_FAST_Q4,
            crate::k_qmv::KERNEL_FAST_Q8,
            k_gdn::KERNEL_CONV1D,
            k_gdn::KERNEL_SPLIT_L2NORM,
            k_gdn::KERNEL_GATES,
            k_elem::KERNEL_RMS_NORM_ROW,
            KERNEL_RECURRENCE,
            KERNEL_COMPUTE_G_PRECISE,
            KERNEL_L2NORM_PRECISE,
            KERNEL_CONV_CHECKPOINTS,
            KERNEL_SIGMOID_GATE,
        ] {
            assert!(source.contains(kernel), "missing kernel {kernel}");
        }
        assert!(REC_KERNEL_SOURCE.contains("device float*       state"));
        assert!(REC_KERNEL_SOURCE.contains("simd_sum"));
        assert!(!REC_KERNEL_SOURCE.contains("atomic_"));
        assert!(!REC_KERNEL_SOURCE.contains("device bfloat*"));
    }

    #[test]
    fn checkpoint_layout_covers_both_states() {
        assert_eq!(GDN_CONV_STATE_LEN, 3 * 8192);
        assert_eq!(GDN_REC_STATE_LEN, 32 * 128 * 128);
        assert_eq!(GDN_CHECKPOINT_LEN, 24_576 + 524_288);
    }
}
