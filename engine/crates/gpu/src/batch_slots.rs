//! Row-batched continuous batching primitives (`slot_id[row]` + `pos[row]`).
//!
//! These kernels generalize the stateful blocks (GDN conv/recurrence, PLE conv,
//! and QSA KV append/SDPA) so `B` independent active sequences share a single
//! GPU dispatch pass over the stateless model weights.
//!
//! This module is currently a standalone, GPU-verified prototype slice. See
//! `docs/architecture/row-batched-continuous-batching.md` for the full wiring
//! plan into `MetalEngine` and `EngineHandle`.

use anyhow::{Result, ensure};
use backend::{DispatchShape, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::BufView;

pub const KERNEL_SOURCE: &str = include_str!("../kernels/batch_slots.metal");

pub const GDN_CONV_DIM: usize = 8192;
pub const GDN_CONV_KERNEL: usize = 4;
pub const GDN_CONV_STATE_LEN: usize = (GDN_CONV_KERNEL - 1) * GDN_CONV_DIM;
pub const GDN_KEY_HEADS: usize = 16;
pub const GDN_VALUE_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_KEY_DIM: usize = GDN_KEY_HEADS * GDN_HEAD_DIM;
pub const GDN_VALUE_DIM: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM;
pub const GDN_REC_STATE_LEN: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM;

pub const PLE_FLAT: usize = 2048 * 4;
pub const PLE_CONV_KERNEL: usize = 4;
pub const PLE_CONV_DILATION: usize = 3;
pub const PLE_CONV_STATE_LEN: usize = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION;
pub const PLE_CONV_BUFFER_LEN: usize = PLE_CONV_STATE_LEN * PLE_FLAT;

pub const QSA_HEAD_DIM: usize = 256;
/// Max KV tokens per batch slot supported by the ORIGINAL dense QSA kernel
/// (`k_batch_sdpa_vector`, scores[2048] in batch_slots.metal). Keep 2048.
/// For caps > 2048 the engine uses split-K (`k_batch_sdpa_split_1/2`).
pub const QSA_MAX_KEYS: usize = 2048;

const ELEM_THREADS: usize = 256;
const SIMD_THREADS: usize = 32;

fn key(entry: &'static str) -> PipelineKey {
    PipelineKey::new(entry)
}

pub fn gdn_conv1d_key() -> PipelineKey {
    key("k_batch_gdn_conv1d")
}

pub fn gdn_recurrence_key() -> PipelineKey {
    key("k_batch_gdn_recurrence")
}

pub fn ple_conv1d_key() -> PipelineKey {
    key("k_batch_ple_conv1d")
}

pub fn kv_append_key() -> PipelineKey {
    key("k_batch_kv_append")
}

pub fn sdpa_vector_key() -> PipelineKey {
    key("k_batch_sdpa_vector")
}

/// Keys per split-K chunk (1 key per thread of the 256-thread TG). Must match
/// `BS_QSA_SPLIT_CHUNK` in batch_slots.metal.
pub const QSA_SPLIT_CHUNK: usize = 256;
/// Max chunks the combine kernel reduces (`BS_QSA_SPLIT_MAX_CHUNKS`): 65536 / 256.
pub const QSA_SPLIT_MAX_CHUNKS: usize = 256;

pub fn sdpa_split_1_key() -> PipelineKey {
    key("k_batch_sdpa_split_1")
}

pub fn sdpa_split_1_gqa_key() -> PipelineKey {
    key("k_batch_sdpa_split_1_gqa")
}

pub fn sdpa_paged_split_1_gqa_key() -> PipelineKey {
    key("k_batch_sdpa_paged_split_1_gqa")
}

pub fn sdpa_split_1_gqa_r2_key() -> PipelineKey {
    key("k_batch_sdpa_split_1_gqa_r2")
}

/// Query heads per KV head served by one `k_batch_sdpa_split_1_gqa` TG
/// (`BS_QSA_SPLIT_GQA`).
pub const QSA_SPLIT_GQA: usize = 8;

pub fn sdpa_split_2_key() -> PipelineKey {
    key("k_batch_sdpa_split_2")
}

/// `LLMH_BATCH_SPLITK_GQA`: select the GQA-fused split-K pass 1
/// (`k_batch_sdpa_split_1_gqa`, bit-identical outputs, 8x less K/V traffic).
/// `0`/`false`/`off` selects the per-head `k_batch_sdpa_split_1`.
pub fn splitk_gqa_enabled() -> bool {
    parse_splitk_gqa(std::env::var("LLMH_BATCH_SPLITK_GQA").ok().as_deref())
}

/// `LLMH_BATCH_SPLITK_R2`: pair adjacent same-slot rows in split-K GQA pass 1
/// (`k_batch_sdpa_split_1_gqa_r2`, bit-identical, 2x less K/V traffic).
/// Default ON; `0`/`false`/`off`/`no` disables.
pub fn splitk_r2_enabled() -> bool {
    parse_splitk_gqa(std::env::var("LLMH_BATCH_SPLITK_R2").ok().as_deref())
}

fn parse_splitk_gqa(raw: Option<&str>) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "0" | "false" | "off" | "no") => false,
        Some(v) if matches!(v.as_str(), "1" | "true" | "on" | "yes") => true,
        _ => SPLITK_GQA_DEFAULT,
    }
}

/// Default for `LLMH_BATCH_SPLITK_GQA` when unset/unparseable.
const SPLITK_GQA_DEFAULT: bool = true;

/// `LLMH_BATCH_SPLITK_SMALL=1`: also use split-K for caps <= 2048 instead of the
/// original `k_batch_sdpa_vector` fast path. Default off: the fast path stays
/// bit-identical; split-K differs by <= 1 bf16 ulp there (lossy tier, needs the
/// KL/top1 gate before promotion).
pub fn splitk_small_enabled() -> bool {
    matches!(
        std::env::var("LLMH_BATCH_SPLITK_SMALL")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Whether a batch pool with `cap_tokens` attends through split-K (vs the
/// original 2048 fast path). Decided once at pool creation.
pub fn splitk_used_for_cap(cap_tokens: usize) -> bool {
    cap_tokens > QSA_MAX_KEYS || splitk_small_enabled()
}

/// Split-K partial sizes `(part_o_elems, part_ml_elems)` for `rows` query rows
/// at `cap_tokens`, or `None` when the pool uses the original 2048 fast path.
pub fn splitk_partial_elems(
    rows: usize,
    heads: usize,
    cap_tokens: usize,
) -> Option<(usize, usize)> {
    if !splitk_used_for_cap(cap_tokens) {
        return None;
    }
    let max_chunks = cap_tokens.div_ceil(QSA_SPLIT_CHUNK);
    let pairs = rows * heads * max_chunks;
    Some((pairs * QSA_HEAD_DIM, pairs * 2))
}

/// Maximum intermediate checkpoints per packed speculative wave:
/// `MAX_BATCH_DECODE_ROWS - MIN_BATCH_DECODE_ROWS = 16 - 2 = 14`.
pub const MAX_SPEC_CKPTS: usize = 14;

pub fn gdn_conv1d_packed_key() -> PipelineKey {
    key("k_batch_gdn_conv1d_packed")
}

pub fn gdn_recurrence_packed_key() -> PipelineKey {
    key("k_batch_gdn_recurrence_packed")
}

pub fn ple_conv1d_packed_key() -> PipelineKey {
    key("k_batch_ple_conv1d_packed")
}

pub fn gdn_conv1d_packed_ckpt_key() -> PipelineKey {
    key("k_batch_gdn_conv1d_packed_ckpt")
}

pub fn gdn_recurrence_packed_ckpt_key() -> PipelineKey {
    key("k_batch_gdn_recurrence_packed_ckpt")
}

pub fn ple_conv1d_packed_ckpt_key() -> PipelineKey {
    key("k_batch_ple_conv1d_packed_ckpt")
}

fn shape_2d(tg_x: usize, tg_y: usize, tpg_x: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: tg_x,
            height: tg_y,
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: tpg_x,
            height: 1,
            depth: 1,
        },
    }
}

fn shape_3d(tg_x: usize, tg_y: usize, tg_z: usize, tpg_x: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: tg_x,
            height: tg_y,
            depth: tg_z,
        },
        threads_per_threadgroup: MTLSize {
            width: tpg_x,
            height: 1,
            depth: 1,
        },
    }
}

/// Slot-indexed 1-token GDN causal conv1d for `rows` independent active slots.
pub fn gdn_conv1d(
    rec: &mut Recorder<'_>,
    qkv: &BufView,
    weight_bf16: &BufView,
    states: &BufView,
    out: &BufView,
    slot_ids_u32: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows > 0, "batch gdn_conv1d: rows must be > 0");
    ensure!(
        qkv.elements() == rows * GDN_CONV_DIM,
        "batch gdn_conv1d: qkv shape mismatch"
    );
    ensure!(
        out.elements() == rows * GDN_CONV_DIM,
        "batch gdn_conv1d: out shape mismatch"
    );
    rec.dispatch(
        &gdn_conv1d_key(),
        &[
            (qkv.buffer(), qkv.offset()),
            (weight_bf16.buffer(), weight_bf16.offset()),
            (states.buffer(), states.offset()),
            (out.buffer(), out.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
        ],
        &[],
        0,
        shape_2d(GDN_CONV_DIM.div_ceil(ELEM_THREADS), rows, ELEM_THREADS),
    )
}

/// Slot-indexed 1-token GDN delta-rule recurrence for `rows` independent active slots.
pub fn gdn_recurrence(
    rec: &mut Recorder<'_>,
    q: &BufView,
    k: &BufView,
    v: &BufView,
    g: &BufView,
    beta: &BufView,
    states: &BufView,
    y: &BufView,
    slot_ids_u32: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows > 0, "batch gdn_recurrence: rows must be > 0");
    ensure!(
        q.elements() == rows * GDN_KEY_DIM,
        "batch gdn_recurrence: q shape mismatch"
    );
    ensure!(
        k.elements() == rows * GDN_KEY_DIM,
        "batch gdn_recurrence: k shape mismatch"
    );
    ensure!(
        v.elements() == rows * GDN_VALUE_DIM,
        "batch gdn_recurrence: v shape mismatch"
    );
    ensure!(
        y.elements() == rows * GDN_VALUE_DIM,
        "batch gdn_recurrence: y shape mismatch"
    );
    rec.dispatch(
        &gdn_recurrence_key(),
        &[
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (states.buffer(), states.offset()),
            (y.buffer(), y.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
        ],
        &[],
        0,
        shape_2d(GDN_VALUE_HEADS * GDN_HEAD_DIM, rows, SIMD_THREADS),
    )
}

/// Slot-indexed 1-token PLE dilated depthwise conv1d.
pub fn ple_conv1d(
    rec: &mut Recorder<'_>,
    normed: &BufView,
    weight_bf16: &BufView,
    states: &BufView,
    convolution: &BufView,
    slot_ids_u32: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows > 0, "batch ple_conv1d: rows must be > 0");
    ensure!(
        normed.elements() == rows * PLE_FLAT,
        "batch ple_conv1d: normed shape mismatch"
    );
    ensure!(
        convolution.elements() == rows * PLE_FLAT,
        "batch ple_conv1d: convolution shape mismatch"
    );
    rec.dispatch(
        &ple_conv1d_key(),
        &[
            (normed.buffer(), normed.offset()),
            (weight_bf16.buffer(), weight_bf16.offset()),
            (states.buffer(), states.offset()),
            (convolution.buffer(), convolution.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
        ],
        &[],
        0,
        shape_2d(PLE_FLAT.div_ceil(ELEM_THREADS), rows, ELEM_THREADS),
    )
}

/// Packed multi-token GDN causal conv1d: each active slot's consecutive rows
/// `[row_starts[s], row_starts[s] + row_lens[s])` are processed sequentially
/// inside one dispatch, so the conv state evolves in exact token order.
/// Grid height is `num_active_slots`; `gid.y` is the active slot index.
pub fn gdn_conv1d_packed(
    rec: &mut Recorder<'_>,
    qkv: &BufView,
    weight_bf16: &BufView,
    states: &BufView,
    out: &BufView,
    slot_ids_u32: &BufView,
    row_starts_u32: &BufView,
    row_lens_u32: &BufView,
    num_active_slots: usize,
    total_rows: usize,
) -> Result<()> {
    ensure!(
        num_active_slots > 0,
        "batch gdn_conv1d_packed: num_active_slots must be > 0"
    );
    ensure!(
        qkv.elements() == total_rows * GDN_CONV_DIM,
        "batch gdn_conv1d_packed: qkv shape mismatch"
    );
    ensure!(
        out.elements() == total_rows * GDN_CONV_DIM,
        "batch gdn_conv1d_packed: out shape mismatch"
    );
    ensure!(
        slot_ids_u32.elements() >= num_active_slots,
        "batch gdn_conv1d_packed: slot_ids too short"
    );
    ensure!(
        row_starts_u32.elements() >= num_active_slots,
        "batch gdn_conv1d_packed: row_starts too short"
    );
    ensure!(
        row_lens_u32.elements() >= num_active_slots,
        "batch gdn_conv1d_packed: row_lens too short"
    );
    rec.dispatch(
        &gdn_conv1d_packed_key(),
        &[
            (qkv.buffer(), qkv.offset()),
            (weight_bf16.buffer(), weight_bf16.offset()),
            (states.buffer(), states.offset()),
            (out.buffer(), out.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (row_starts_u32.buffer(), row_starts_u32.offset()),
            (row_lens_u32.buffer(), row_lens_u32.offset()),
        ],
        &[],
        0,
        shape_2d(
            GDN_CONV_DIM.div_ceil(ELEM_THREADS),
            num_active_slots,
            ELEM_THREADS,
        ),
    )
}

/// Packed multi-token GDN delta-rule recurrence: each active slot's consecutive
/// rows are stepped sequentially inside one dispatch (`tgid.y` is the active
/// slot index), matching sequential 1-token dispatches bit-for-bit.
pub fn gdn_recurrence_packed(
    rec: &mut Recorder<'_>,
    q: &BufView,
    k: &BufView,
    v: &BufView,
    g: &BufView,
    beta: &BufView,
    states: &BufView,
    y: &BufView,
    slot_ids_u32: &BufView,
    row_starts_u32: &BufView,
    row_lens_u32: &BufView,
    num_active_slots: usize,
    total_rows: usize,
) -> Result<()> {
    ensure!(
        num_active_slots > 0,
        "batch gdn_recurrence_packed: num_active_slots must be > 0"
    );
    ensure!(
        q.elements() == total_rows * GDN_KEY_DIM,
        "batch gdn_recurrence_packed: q shape mismatch"
    );
    ensure!(
        k.elements() == total_rows * GDN_KEY_DIM,
        "batch gdn_recurrence_packed: k shape mismatch"
    );
    ensure!(
        v.elements() == total_rows * GDN_VALUE_DIM,
        "batch gdn_recurrence_packed: v shape mismatch"
    );
    ensure!(
        y.elements() == total_rows * GDN_VALUE_DIM,
        "batch gdn_recurrence_packed: y shape mismatch"
    );
    ensure!(
        slot_ids_u32.elements() >= num_active_slots,
        "batch gdn_recurrence_packed: slot_ids too short"
    );
    ensure!(
        row_starts_u32.elements() >= num_active_slots,
        "batch gdn_recurrence_packed: row_starts too short"
    );
    ensure!(
        row_lens_u32.elements() >= num_active_slots,
        "batch gdn_recurrence_packed: row_lens too short"
    );
    rec.dispatch(
        &gdn_recurrence_packed_key(),
        &[
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (states.buffer(), states.offset()),
            (y.buffer(), y.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (row_starts_u32.buffer(), row_starts_u32.offset()),
            (row_lens_u32.buffer(), row_lens_u32.offset()),
        ],
        &[],
        0,
        shape_2d(
            GDN_VALUE_HEADS * GDN_HEAD_DIM,
            num_active_slots,
            SIMD_THREADS,
        ),
    )
}

/// Packed multi-token PLE dilated depthwise conv1d: each active slot's
/// consecutive rows are processed sequentially inside one dispatch
/// (`gid.y` is the active slot index).
pub fn ple_conv1d_packed(
    rec: &mut Recorder<'_>,
    normed: &BufView,
    weight_bf16: &BufView,
    states: &BufView,
    convolution: &BufView,
    slot_ids_u32: &BufView,
    row_starts_u32: &BufView,
    row_lens_u32: &BufView,
    num_active_slots: usize,
    total_rows: usize,
) -> Result<()> {
    ensure!(
        num_active_slots > 0,
        "batch ple_conv1d_packed: num_active_slots must be > 0"
    );
    ensure!(
        normed.elements() == total_rows * PLE_FLAT,
        "batch ple_conv1d_packed: normed shape mismatch"
    );
    ensure!(
        convolution.elements() == total_rows * PLE_FLAT,
        "batch ple_conv1d_packed: convolution shape mismatch"
    );
    ensure!(
        slot_ids_u32.elements() >= num_active_slots,
        "batch ple_conv1d_packed: slot_ids too short"
    );
    ensure!(
        row_starts_u32.elements() >= num_active_slots,
        "batch ple_conv1d_packed: row_starts too short"
    );
    ensure!(
        row_lens_u32.elements() >= num_active_slots,
        "batch ple_conv1d_packed: row_lens too short"
    );
    rec.dispatch(
        &ple_conv1d_packed_key(),
        &[
            (normed.buffer(), normed.offset()),
            (weight_bf16.buffer(), weight_bf16.offset()),
            (states.buffer(), states.offset()),
            (convolution.buffer(), convolution.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (row_starts_u32.buffer(), row_starts_u32.offset()),
            (row_lens_u32.buffer(), row_lens_u32.offset()),
        ],
        &[],
        0,
        shape_2d(
            PLE_FLAT.div_ceil(ELEM_THREADS),
            num_active_slots,
            ELEM_THREADS,
        ),
    )
}

pub fn gdn_conv1d_packed_ckpt(
    rec: &mut Recorder<'_>,
    qkv: &BufView,
    weight_bf16: &BufView,
    states: &BufView,
    out: &BufView,
    slot_ids_u32: &BufView,
    row_starts_u32: &BufView,
    row_lens_u32: &BufView,
    ckpt: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    ckpt_offset: usize,
    num_active_slots: usize,
    total_rows: usize,
) -> Result<()> {
    ensure!(
        num_active_slots > 0,
        "batch gdn_conv1d_packed_ckpt: num_active_slots must be > 0"
    );
    ensure!(
        total_rows.saturating_sub(num_active_slots) <= MAX_SPEC_CKPTS,
        "batch gdn_conv1d_packed_ckpt: checkpoints exceed {MAX_SPEC_CKPTS}"
    );
    ensure!(
        qkv.elements() == total_rows * GDN_CONV_DIM,
        "batch gdn_conv1d_packed_ckpt: qkv shape mismatch"
    );
    ensure!(
        out.elements() == total_rows * GDN_CONV_DIM,
        "batch gdn_conv1d_packed_ckpt: out shape mismatch"
    );
    rec.dispatch(
        &gdn_conv1d_packed_ckpt_key(),
        &[
            (qkv.buffer(), qkv.offset()),
            (weight_bf16.buffer(), weight_bf16.offset()),
            (states.buffer(), states.offset()),
            (out.buffer(), out.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (row_starts_u32.buffer(), row_starts_u32.offset()),
            (row_lens_u32.buffer(), row_lens_u32.offset()),
            (ckpt, ckpt_offset),
        ],
        &[],
        0,
        shape_2d(
            GDN_CONV_DIM.div_ceil(ELEM_THREADS),
            num_active_slots,
            ELEM_THREADS,
        ),
    )
}

pub fn gdn_recurrence_packed_ckpt(
    rec: &mut Recorder<'_>,
    q: &BufView,
    k: &BufView,
    v: &BufView,
    g: &BufView,
    beta: &BufView,
    states: &BufView,
    y: &BufView,
    slot_ids_u32: &BufView,
    row_starts_u32: &BufView,
    row_lens_u32: &BufView,
    ckpt: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    ckpt_offset: usize,
    num_active_slots: usize,
    total_rows: usize,
) -> Result<()> {
    ensure!(
        num_active_slots > 0,
        "batch gdn_recurrence_packed_ckpt: num_active_slots must be > 0"
    );
    ensure!(
        total_rows.saturating_sub(num_active_slots) <= MAX_SPEC_CKPTS,
        "batch gdn_recurrence_packed_ckpt: checkpoints exceed {MAX_SPEC_CKPTS}"
    );
    ensure!(
        q.elements() == total_rows * GDN_KEY_DIM,
        "batch gdn_recurrence_packed_ckpt: q shape mismatch"
    );
    ensure!(
        k.elements() == total_rows * GDN_KEY_DIM,
        "batch gdn_recurrence_packed_ckpt: k shape mismatch"
    );
    ensure!(
        v.elements() == total_rows * GDN_VALUE_DIM,
        "batch gdn_recurrence_packed_ckpt: v shape mismatch"
    );
    ensure!(
        y.elements() == total_rows * GDN_VALUE_DIM,
        "batch gdn_recurrence_packed_ckpt: y shape mismatch"
    );
    rec.dispatch(
        &gdn_recurrence_packed_ckpt_key(),
        &[
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (states.buffer(), states.offset()),
            (y.buffer(), y.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (row_starts_u32.buffer(), row_starts_u32.offset()),
            (row_lens_u32.buffer(), row_lens_u32.offset()),
            (ckpt, ckpt_offset),
        ],
        &[],
        0,
        shape_2d(
            GDN_VALUE_HEADS * GDN_HEAD_DIM,
            num_active_slots,
            SIMD_THREADS,
        ),
    )
}

pub fn ple_conv1d_packed_ckpt(
    rec: &mut Recorder<'_>,
    normed: &BufView,
    weight_bf16: &BufView,
    states: &BufView,
    convolution: &BufView,
    slot_ids_u32: &BufView,
    row_starts_u32: &BufView,
    row_lens_u32: &BufView,
    ckpt: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    ckpt_offset: usize,
    num_active_slots: usize,
    total_rows: usize,
) -> Result<()> {
    ensure!(
        num_active_slots > 0,
        "batch ple_conv1d_packed_ckpt: num_active_slots must be > 0"
    );
    ensure!(
        total_rows.saturating_sub(num_active_slots) <= MAX_SPEC_CKPTS,
        "batch ple_conv1d_packed_ckpt: checkpoints exceed {MAX_SPEC_CKPTS}"
    );
    ensure!(
        normed.elements() == total_rows * PLE_FLAT,
        "batch ple_conv1d_packed_ckpt: normed shape mismatch"
    );
    ensure!(
        convolution.elements() == total_rows * PLE_FLAT,
        "batch ple_conv1d_packed_ckpt: convolution shape mismatch"
    );
    rec.dispatch(
        &ple_conv1d_packed_ckpt_key(),
        &[
            (normed.buffer(), normed.offset()),
            (weight_bf16.buffer(), weight_bf16.offset()),
            (states.buffer(), states.offset()),
            (convolution.buffer(), convolution.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (row_starts_u32.buffer(), row_starts_u32.offset()),
            (row_lens_u32.buffer(), row_lens_u32.offset()),
            (ckpt, ckpt_offset),
        ],
        &[],
        0,
        shape_2d(
            PLE_FLAT.div_ceil(ELEM_THREADS),
            num_active_slots,
            ELEM_THREADS,
        ),
    )
}

/// Slot-indexed 1-token BF16 KV cache append.
pub fn kv_append(
    rec: &mut Recorder<'_>,
    k: &BufView,
    v: &BufView,
    kcache_u32: &BufView,
    vcache_u32: &BufView,
    slot_ids_u32: &BufView,
    positions_u32: &BufView,
    kv_heads: usize,
    cap_tokens: usize,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows > 0 && kv_heads > 0 && cap_tokens > 0,
        "batch kv_append: invalid dims"
    );
    let per_token_w = (kv_heads * QSA_HEAD_DIM) / 2;
    let slot_stride_w = cap_tokens * per_token_w;
    rec.dispatch(
        &kv_append_key(),
        &[
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
            (kcache_u32.buffer(), kcache_u32.offset()),
            (vcache_u32.buffer(), vcache_u32.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (positions_u32.buffer(), positions_u32.offset()),
        ],
        &[kv_heads as u32, slot_stride_w as u32],
        6,
        shape_2d(per_token_w.div_ceil(ELEM_THREADS), rows, ELEM_THREADS),
    )
}

/// Slot-indexed 1-token dense SDPA vector attention (`<= 2048` tokens/slot).
/// Original fast path: bit-identical behavior (scores[2048] in TG).
pub fn sdpa_vector(
    rec: &mut Recorder<'_>,
    q: &BufView,
    kcache_u32: &BufView,
    vcache_u32: &BufView,
    out: &BufView,
    slot_ids_u32: &BufView,
    positions_u32: &BufView,
    heads: usize,
    kv_heads: usize,
    cap_tokens: usize,
    scale: f32,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows > 0 && cap_tokens <= QSA_MAX_KEYS,
        "batch sdpa_vector: invalid dims"
    );
    let per_token_w = (kv_heads * QSA_HEAD_DIM) / 2;
    let slot_stride_w = cap_tokens * per_token_w;
    let scale_bits = scale.to_bits();
    rec.dispatch(
        &sdpa_vector_key(),
        &[
            (q.buffer(), q.offset()),
            (kcache_u32.buffer(), kcache_u32.offset()),
            (vcache_u32.buffer(), vcache_u32.offset()),
            (out.buffer(), out.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (positions_u32.buffer(), positions_u32.offset()),
        ],
        &[
            heads as u32,
            kv_heads as u32,
            slot_stride_w as u32,
            scale_bits,
        ],
        6,
        shape_2d(heads, rows, ELEM_THREADS),
    )
}

/// Split-K (flash-decoding) slot-indexed 1-token SDPA for caps > 2048.
/// Pass 1: grid `(heads, rows, ceil(max_visible/256))`, each TG reduces one
/// 256-key chunk to unnormalized `O` + `(m, l)`. Pass 2: grid `(heads, rows)`
/// combines the `ceil(visible_row/256)` chunks. `max_visible` = max(positions)+1
/// for this step (sizes the z axis without empty TGs).
pub fn sdpa_vector_splitk(
    rec: &mut Recorder<'_>,
    q: &BufView,
    kcache_u32: &BufView,
    vcache_u32: &BufView,
    out: &BufView,
    part_o: &BufView,
    part_ml: &BufView,
    slot_ids_u32: &BufView,
    positions_u32: &BufView,
    heads: usize,
    kv_heads: usize,
    cap_tokens: usize,
    max_visible: usize,
    scale: f32,
    rows: usize,
    gqa_fused: bool,
) -> Result<()> {
    ensure!(
        rows > 0 && heads > 0 && cap_tokens > 0,
        "batch sdpa_vector_splitk: invalid dims"
    );
    ensure!(
        !gqa_fused || heads == kv_heads * QSA_SPLIT_GQA,
        "batch sdpa_vector_splitk: gqa_fused needs heads {heads} == kv_heads {kv_heads} * {QSA_SPLIT_GQA}"
    );
    let max_chunks = cap_tokens.div_ceil(QSA_SPLIT_CHUNK);
    ensure!(
        max_chunks <= QSA_SPLIT_MAX_CHUNKS,
        "batch sdpa_vector_splitk: cap {cap_tokens} > {}",
        QSA_SPLIT_MAX_CHUNKS * QSA_SPLIT_CHUNK
    );
    ensure!(
        max_visible > 0 && max_visible <= cap_tokens,
        "batch sdpa_vector_splitk: max_visible {max_visible} not in 1..={cap_tokens}"
    );
    // Partials are indexed per (row, head, chunk) with stride max_chunks: the
    // buffers must hold `rows` rows (packed/spec steps exceed num_slots).
    let pairs = rows * heads * max_chunks;
    ensure!(
        part_o.len_bytes() >= pairs * QSA_HEAD_DIM * 4 && part_ml.len_bytes() >= pairs * 2 * 4,
        "batch sdpa_vector_splitk: partials too small for rows={rows} heads={heads} chunks={max_chunks} (o={}B ml={}B)",
        part_o.len_bytes(),
        part_ml.len_bytes()
    );
    let n_z = max_visible.div_ceil(QSA_SPLIT_CHUNK);
    let per_token_w = (kv_heads * QSA_HEAD_DIM) / 2;
    let slot_stride_w = cap_tokens * per_token_w;
    let scale_bits = scale.to_bits();
    let (split_1, tg_x) = if gqa_fused {
        (sdpa_split_1_gqa_key(), kv_heads)
    } else {
        (sdpa_split_1_key(), heads)
    };
    rec.dispatch(
        &split_1,
        &[
            (q.buffer(), q.offset()),
            (kcache_u32.buffer(), kcache_u32.offset()),
            (vcache_u32.buffer(), vcache_u32.offset()),
            (part_o.buffer(), part_o.offset()),
            (part_ml.buffer(), part_ml.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (positions_u32.buffer(), positions_u32.offset()),
        ],
        &[
            heads as u32,
            kv_heads as u32,
            slot_stride_w as u32,
            scale_bits,
            max_chunks as u32,
        ],
        7,
        shape_3d(tg_x, rows, n_z, ELEM_THREADS),
    )?;
    if rec.dispatch_type() == objc2_metal::MTLDispatchType::Concurrent {
        rec.memory_barrier()?;
    }
    rec.dispatch(
        &sdpa_split_2_key(),
        &[
            (part_o.buffer(), part_o.offset()),
            (part_ml.buffer(), part_ml.offset()),
            (out.buffer(), out.offset()),
            (positions_u32.buffer(), positions_u32.offset()),
        ],
        &[heads as u32, max_chunks as u32],
        4,
        shape_2d(heads, rows, ELEM_THREADS),
    )
}

/// Arguments for [`sdpa_vector_paged_splitk`].
pub struct PagedSplitKArgs<'a> {
    pub q: &'a BufView,
    pub k_pages: &'a BufView,
    pub v_pages: &'a BufView,
    pub out: &'a BufView,
    pub part_o: &'a BufView,
    pub part_ml: &'a BufView,
    pub slot_ids_u32: &'a BufView,
    pub positions_u32: &'a BufView,
    pub page_tables_u32: &'a BufView,
    pub heads: usize,
    pub kv_heads: usize,
    pub pages_per: usize,
    pub page_tokens: usize,
    pub cap_tokens: usize,
    pub max_visible: usize,
    pub scale: f32,
    pub rows: usize,
}

/// Paged split-K GQA-fused attention (`k_batch_sdpa_paged_split_1_gqa` +
/// `k_batch_sdpa_split_2`). Bit-identical to `sdpa_vector_splitk(..., true)`
/// on the same K/V vectors.
pub fn sdpa_vector_paged_splitk(rec: &mut Recorder<'_>, args: &PagedSplitKArgs<'_>) -> Result<()> {
    ensure!(
        args.rows > 0 && args.heads > 0 && args.cap_tokens > 0 && args.page_tokens > 0,
        "batch sdpa_vector_paged_splitk: invalid dims"
    );
    ensure!(
        args.heads == args.kv_heads * QSA_SPLIT_GQA,
        "batch sdpa_vector_paged_splitk: needs heads {} == kv_heads {} * {QSA_SPLIT_GQA}",
        args.heads,
        args.kv_heads
    );
    let max_chunks = args.cap_tokens.div_ceil(QSA_SPLIT_CHUNK);
    ensure!(
        max_chunks <= QSA_SPLIT_MAX_CHUNKS,
        "batch sdpa_vector_paged_splitk: cap {} > {}",
        args.cap_tokens,
        QSA_SPLIT_MAX_CHUNKS * QSA_SPLIT_CHUNK
    );
    ensure!(
        args.max_visible > 0 && args.max_visible <= args.cap_tokens,
        "batch sdpa_vector_paged_splitk: max_visible {} not in 1..={}",
        args.max_visible,
        args.cap_tokens
    );
    let pairs = args.rows * args.heads * max_chunks;
    ensure!(
        args.part_o.len_bytes() >= pairs * QSA_HEAD_DIM * 4
            && args.part_ml.len_bytes() >= pairs * 2 * 4,
        "batch sdpa_vector_paged_splitk: partials too small"
    );
    let n_z = args.max_visible.div_ceil(QSA_SPLIT_CHUNK);
    rec.dispatch(
        &sdpa_paged_split_1_gqa_key(),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.k_pages.buffer(), args.k_pages.offset()),
            (args.v_pages.buffer(), args.v_pages.offset()),
            (args.part_o.buffer(), args.part_o.offset()),
            (args.part_ml.buffer(), args.part_ml.offset()),
            (args.slot_ids_u32.buffer(), args.slot_ids_u32.offset()),
            (args.positions_u32.buffer(), args.positions_u32.offset()),
            (args.page_tables_u32.buffer(), args.page_tables_u32.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.pages_per as u32,
            args.page_tokens as u32,
            args.scale.to_bits(),
            max_chunks as u32,
        ],
        8,
        shape_3d(args.kv_heads, args.rows, n_z, ELEM_THREADS),
    )?;
    if rec.dispatch_type() == objc2_metal::MTLDispatchType::Concurrent {
        rec.memory_barrier()?;
    }
    rec.dispatch(
        &sdpa_split_2_key(),
        &[
            (args.part_o.buffer(), args.part_o.offset()),
            (args.part_ml.buffer(), args.part_ml.offset()),
            (args.out.buffer(), args.out.offset()),
            (args.positions_u32.buffer(), args.positions_u32.offset()),
        ],
        &[args.heads as u32, max_chunks as u32],
        4,
        shape_2d(args.heads, args.rows, ELEM_THREADS),
    )
}

/// Split-K GQA-fused 2-row-per-TG variant (`k_batch_sdpa_split_1_gqa_r2`).
/// `pair_rows_u32` holds `n_pairs` pairs `[row0, row1]` sharing the same slot
/// (`row1 == u32::MAX` for singletons). Uses the same `k_batch_sdpa_split_2`.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_vector_splitk_r2(
    rec: &mut Recorder<'_>,
    q: &BufView,
    kcache_u32: &BufView,
    vcache_u32: &BufView,
    out: &BufView,
    part_o: &BufView,
    part_ml: &BufView,
    slot_ids_u32: &BufView,
    positions_u32: &BufView,
    pair_rows_u32: &BufView,
    n_pairs: usize,
    heads: usize,
    kv_heads: usize,
    cap_tokens: usize,
    max_visible: usize,
    scale: f32,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows > 0 && n_pairs > 0 && heads > 0 && cap_tokens > 0,
        "batch sdpa_vector_splitk_r2: invalid dims"
    );
    ensure!(
        heads == kv_heads * QSA_SPLIT_GQA,
        "batch sdpa_vector_splitk_r2: needs heads {heads} == kv_heads {kv_heads} * {QSA_SPLIT_GQA}"
    );
    ensure!(
        pair_rows_u32.elements() >= n_pairs * 2,
        "batch sdpa_vector_splitk_r2: pair_rows too short"
    );
    let max_chunks = cap_tokens.div_ceil(QSA_SPLIT_CHUNK);
    ensure!(
        max_chunks <= QSA_SPLIT_MAX_CHUNKS,
        "batch sdpa_vector_splitk_r2: cap {cap_tokens} > {}",
        QSA_SPLIT_MAX_CHUNKS * QSA_SPLIT_CHUNK
    );
    ensure!(
        max_visible > 0 && max_visible <= cap_tokens,
        "batch sdpa_vector_splitk_r2: max_visible {max_visible} not in 1..={cap_tokens}"
    );
    let pairs = rows * heads * max_chunks;
    ensure!(
        part_o.len_bytes() >= pairs * QSA_HEAD_DIM * 4 && part_ml.len_bytes() >= pairs * 2 * 4,
        "batch sdpa_vector_splitk_r2: partials too small"
    );
    let n_z = max_visible.div_ceil(QSA_SPLIT_CHUNK);
    let per_token_w = (kv_heads * QSA_HEAD_DIM) / 2;
    let slot_stride_w = cap_tokens * per_token_w;
    let scale_bits = scale.to_bits();
    rec.dispatch(
        &sdpa_split_1_gqa_r2_key(),
        &[
            (q.buffer(), q.offset()),
            (kcache_u32.buffer(), kcache_u32.offset()),
            (vcache_u32.buffer(), vcache_u32.offset()),
            (part_o.buffer(), part_o.offset()),
            (part_ml.buffer(), part_ml.offset()),
            (slot_ids_u32.buffer(), slot_ids_u32.offset()),
            (positions_u32.buffer(), positions_u32.offset()),
            (pair_rows_u32.buffer(), pair_rows_u32.offset()),
        ],
        &[
            heads as u32,
            kv_heads as u32,
            slot_stride_w as u32,
            scale_bits,
            max_chunks as u32,
        ],
        8,
        shape_3d(kv_heads, n_pairs, n_z, ELEM_THREADS),
    )?;
    if rec.dispatch_type() == objc2_metal::MTLDispatchType::Concurrent {
        rec.memory_barrier()?;
    }
    rec.dispatch(
        &sdpa_split_2_key(),
        &[
            (part_o.buffer(), part_o.offset()),
            (part_ml.buffer(), part_ml.offset()),
            (out.buffer(), out.offset()),
            (positions_u32.buffer(), positions_u32.offset()),
        ],
        &[heads as u32, max_chunks as u32],
        4,
        shape_2d(heads, rows, ELEM_THREADS),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use backend::{MetalContext, PipelineCache};

    fn round_bf16(x: f32) -> f32 {
        model::precision::round_bf16(x)
    }

    fn f32_to_bf16_bits(x: f32) -> u16 {
        (round_bf16(x).to_bits() >> 16) as u16
    }

    fn write_u32_slice(buf: &mut crate::arena::BufView, vals: &[u32]) {
        let bytes = buf.as_bytes_mut();
        for (i, &v) in vals.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    #[test]
    fn batch_gdn_conv_and_ple_conv_match_per_slot_cpu_reference() {
        let ctx = MetalContext::new().expect("MetalContext");
        let mut arena = Arena::new(&ctx.device);
        let num_slots = 4usize;
        let active_slots = [3u32, 0u32, 2u32]; // deliberately out-of-order
        let rows = active_slots.len();

        // --- GDN conv1d parity ---
        let mut gdn_qkv = arena.alloc_f32(rows * GDN_CONV_DIM).expect("qkv");
        let mut gdn_w = arena.alloc_bf16(GDN_CONV_DIM * GDN_CONV_KERNEL).expect("w");
        let mut gdn_states = arena
            .alloc_f32(num_slots * GDN_CONV_STATE_LEN)
            .expect("states");
        let gdn_out = arena.alloc_f32(rows * GDN_CONV_DIM).expect("out");
        let mut slot_buf = arena.alloc_f32(rows).expect("slots");
        write_u32_slice(&mut slot_buf, &active_slots);
        let mut w_f32 = vec![0.0f32; GDN_CONV_DIM * GDN_CONV_KERNEL];
        for (i, w) in w_f32.iter_mut().enumerate() {
            *w = round_bf16(((i % 13) as f32 - 6.0) * 0.05);
        }
        gdn_w.as_bytes_mut().copy_from_slice(
            &w_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        for (i, v) in gdn_qkv.as_f32_mut().iter_mut().enumerate() {
            *v = round_bf16(((i % 17) as f32 - 8.0) * 0.1);
        }
        let mut states_init = vec![0.0f32; num_slots * GDN_CONV_STATE_LEN];
        for s in 0..num_slots {
            for idx in 0..GDN_CONV_STATE_LEN {
                states_init[s * GDN_CONV_STATE_LEN + idx] =
                    round_bf16(((s * 7 + idx) % 19) as f32 * 0.03 - 0.25);
            }
        }
        gdn_states.as_f32_mut().copy_from_slice(&states_init);

        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");
        let mut rec = Recorder::new(&ctx, &cache);
        rec.begin_step().expect("begin");
        gdn_conv1d(
            &mut rec,
            &gdn_qkv,
            &gdn_w,
            &gdn_states,
            &gdn_out,
            &slot_buf,
            rows,
        )
        .expect("dispatch gdn_conv1d");
        rec.commit_and_wait().expect("wait");

        // Verify every active slot output + untouched slot 1 state
        let out_got = gdn_out.as_f32();
        let states_after = gdn_states.as_f32();
        for (row, &slot) in active_slots.iter().enumerate() {
            let s = slot as usize;
            for ch in 0..GDN_CONV_DIM {
                let mut acc = 0.0f32;
                for tap in 0..GDN_CONV_KERNEL {
                    let inp = if tap < GDN_CONV_KERNEL - 1 {
                        states_init[s * GDN_CONV_STATE_LEN + tap * GDN_CONV_DIM + ch]
                    } else {
                        gdn_qkv.as_f32()[row * GDN_CONV_DIM + ch]
                    };
                    acc += inp * w_f32[ch * GDN_CONV_KERNEL + tap];
                }
                let expected = round_bf16(acc);
                let got = out_got[row * GDN_CONV_DIM + ch];
                assert_eq!(got, expected, "gdn_conv1d row={row} slot={s} ch={ch}");
            }
        }
        // Slot 1 was inactive — must be completely untouched.
        assert_eq!(
            &states_after[GDN_CONV_STATE_LEN..2 * GDN_CONV_STATE_LEN],
            &states_init[GDN_CONV_STATE_LEN..2 * GDN_CONV_STATE_LEN],
            "inactive slot 1 must not be mutated"
        );
    }

    #[test]
    fn batch_kv_append_and_sdpa_isolate_slots_and_positions() {
        let ctx = MetalContext::new().expect("MetalContext");
        let mut arena = Arena::new(&ctx.device);
        let num_slots = 4usize;
        let cap_tokens = 16usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let per_token = kv_heads * QSA_HEAD_DIM;
        let per_token_w = per_token / 2;
        let slot_stride_w = cap_tokens * per_token_w;

        let active_slots = [2u32, 0u32, 3u32];
        let positions = [5u32, 0u32, 3u32];
        let rows = active_slots.len();

        let mut q = arena.alloc_f32(rows * heads * QSA_HEAD_DIM).expect("q");
        let mut k = arena.alloc_f32(rows * per_token).expect("k");
        let mut v = arena.alloc_f32(rows * per_token).expect("v");
        let kcache = arena.alloc_f32(num_slots * slot_stride_w).expect("kcache");
        let vcache = arena.alloc_f32(num_slots * slot_stride_w).expect("vcache");
        let out = arena.alloc_f32(rows * heads * QSA_HEAD_DIM).expect("out");
        let mut slot_buf = arena.alloc_f32(rows).expect("slots");
        let mut pos_buf = arena.alloc_f32(rows).expect("pos");
        write_u32_slice(&mut slot_buf, &active_slots);
        write_u32_slice(&mut pos_buf, &positions);
        // Populate constant Q/K/V per row so attention weighted sum == V[row] for position 0.
        for r in 0..rows {
            let val = round_bf16((r as f32 + 1.0) * 0.25);
            for d in 0..(heads * QSA_HEAD_DIM) {
                q.as_f32_mut()[r * heads * QSA_HEAD_DIM + d] = 0.0;
            }
            for d in 0..per_token {
                k.as_f32_mut()[r * per_token + d] = val;
                v.as_f32_mut()[r * per_token + d] = val;
            }
        }
        let scale = 1.0f32 / (QSA_HEAD_DIM as f32).sqrt();

        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");
        let mut rec = Recorder::new(&ctx, &cache);
        rec.begin_step().expect("begin");
        kv_append(
            &mut rec, &k, &v, &kcache, &vcache, &slot_buf, &pos_buf, kv_heads, cap_tokens, rows,
        )
        .expect("kv_append");
        sdpa_vector(
            &mut rec, &q, &kcache, &vcache, &out, &slot_buf, &pos_buf, heads, kv_heads, cap_tokens,
            scale, rows,
        )
        .expect("sdpa_vector");
        rec.commit_and_wait().expect("wait");

        // Row 1 is slot=0, pos=0 -> only its own single token (val = 0.5) is visible!
        let row1_out = &out.as_f32()[heads * QSA_HEAD_DIM..2 * heads * QSA_HEAD_DIM];
        for (i, &got) in row1_out.iter().enumerate() {
            assert_eq!(got, 0.5, "slot 0 pos 0 output mismatch at {i}: got {got}");
        }
    }

    /// Packed multi-token dispatches must match sequential 1-token dispatches
    /// bit-for-bit on outputs AND on mutated slot states, including untouched
    /// inactive slots. Slot 3 carries 3 packed tokens, slot 0 carries 2
    /// (total_rows = 5); slots 1 and 2 stay inactive.
    #[test]
    #[ignore]
    fn batch_packed_stateful_matches_sequential_1tok() {
        let ctx = MetalContext::new().expect("MetalContext");
        let mut arena = Arena::new(&ctx.device);
        let num_slots = 4usize;
        let active_slots = [3u32, 0u32];
        let row_starts = [0u32, 3u32];
        let row_lens = [3u32, 2u32];
        let total_rows = 5usize;
        let num_active = active_slots.len();

        // --- Shared inputs; every row is distinct so row order matters ---
        let mut gdn_qkv = arena.alloc_f32(total_rows * GDN_CONV_DIM).expect("qkv");
        let mut ple_normed = arena.alloc_f32(total_rows * PLE_FLAT).expect("normed");
        for r in 0..total_rows {
            for ch in 0..GDN_CONV_DIM {
                gdn_qkv.as_f32_mut()[r * GDN_CONV_DIM + ch] =
                    round_bf16(((r * 31 + ch) % 17) as f32 * 0.1 - 0.8);
            }
            for ch in 0..PLE_FLAT {
                ple_normed.as_f32_mut()[r * PLE_FLAT + ch] =
                    round_bf16(((r * 13 + ch) % 23) as f32 * 0.05 - 0.5);
            }
        }

        let mut gdn_w_f32 = vec![0.0f32; GDN_CONV_DIM * GDN_CONV_KERNEL];
        for (i, w) in gdn_w_f32.iter_mut().enumerate() {
            *w = round_bf16(((i % 11) as f32 - 5.0) * 0.07);
        }
        let mut gdn_w = arena
            .alloc_bf16(GDN_CONV_DIM * GDN_CONV_KERNEL)
            .expect("gw");
        gdn_w.as_bytes_mut().copy_from_slice(
            &gdn_w_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect::<Vec<_>>(),
        );

        let mut ple_w_f32 = vec![0.0f32; PLE_FLAT * PLE_CONV_KERNEL];
        for (i, w) in ple_w_f32.iter_mut().enumerate() {
            *w = round_bf16(((i % 7) as f32 - 3.0) * 0.09);
        }
        let mut ple_w = arena.alloc_bf16(PLE_FLAT * PLE_CONV_KERNEL).expect("pw");
        ple_w.as_bytes_mut().copy_from_slice(
            &ple_w_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect::<Vec<_>>(),
        );

        let gdn_states_init: Vec<f32> = (0..num_slots * GDN_CONV_STATE_LEN)
            .map(|i| round_bf16(((i * 7) % 19) as f32 * 0.03 - 0.25))
            .collect();
        let ple_states_init: Vec<f32> = (0..num_slots * PLE_CONV_BUFFER_LEN)
            .map(|i| round_bf16(((i * 5) % 29) as f32 * 0.02 - 0.15))
            .collect();

        let mut slot_buf = arena.alloc_f32(num_active).expect("slots");
        let mut starts_buf = arena.alloc_f32(num_active).expect("starts");
        let mut lens_buf = arena.alloc_f32(num_active).expect("lens");
        write_u32_slice(&mut slot_buf, &active_slots);
        write_u32_slice(&mut starts_buf, &row_starts);
        write_u32_slice(&mut lens_buf, &row_lens);

        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");

        // --- One packed dispatch over all 5 rows ---
        let mut gdn_states_packed = arena
            .alloc_f32(num_slots * GDN_CONV_STATE_LEN)
            .expect("gsp");
        gdn_states_packed
            .as_f32_mut()
            .copy_from_slice(&gdn_states_init);
        let mut ple_states_packed = arena
            .alloc_f32(num_slots * PLE_CONV_BUFFER_LEN)
            .expect("psp");
        ple_states_packed
            .as_f32_mut()
            .copy_from_slice(&ple_states_init);
        let gdn_out = arena.alloc_f32(total_rows * GDN_CONV_DIM).expect("gout");
        let ple_conv = arena.alloc_f32(total_rows * PLE_FLAT).expect("pconv");

        let mut rec_packed = Recorder::new(&ctx, &cache);
        rec_packed.begin_step().expect("begin packed");
        gdn_conv1d_packed(
            &mut rec_packed,
            &gdn_qkv,
            &gdn_w,
            &gdn_states_packed,
            &gdn_out,
            &slot_buf,
            &starts_buf,
            &lens_buf,
            num_active,
            total_rows,
        )
        .expect("packed gdn_conv1d");
        ple_conv1d_packed(
            &mut rec_packed,
            &ple_normed,
            &ple_w,
            &ple_states_packed,
            &ple_conv,
            &slot_buf,
            &starts_buf,
            &lens_buf,
            num_active,
            total_rows,
        )
        .expect("packed ple_conv1d");
        rec_packed.commit_and_wait().expect("wait packed");

        // --- Sequential 1-token dispatches: slot 3 rows 0..3, then slot 0 rows 3..5 ---
        let mut gdn_states_seq = arena
            .alloc_f32(num_slots * GDN_CONV_STATE_LEN)
            .expect("gss");
        gdn_states_seq
            .as_f32_mut()
            .copy_from_slice(&gdn_states_init);
        let mut ple_states_seq = arena
            .alloc_f32(num_slots * PLE_CONV_BUFFER_LEN)
            .expect("pss");
        ple_states_seq
            .as_f32_mut()
            .copy_from_slice(&ple_states_init);

        let mut rec_seq = Recorder::new(&ctx, &cache);
        rec_seq.begin_step().expect("begin seq");
        let mut gdn_rows: Vec<crate::arena::BufView> = Vec::new();
        let mut ple_rows: Vec<crate::arena::BufView> = Vec::new();
        for (s, &slot) in active_slots.iter().enumerate() {
            for k in 0..row_lens[s] {
                let row = row_starts[s] as usize + k as usize;
                let mut qkv_row = arena.alloc_f32(GDN_CONV_DIM).expect("qrow");
                qkv_row.as_f32_mut().copy_from_slice(
                    &gdn_qkv.as_f32()[row * GDN_CONV_DIM..(row + 1) * GDN_CONV_DIM],
                );
                let mut normed_row = arena.alloc_f32(PLE_FLAT).expect("nrow");
                normed_row
                    .as_f32_mut()
                    .copy_from_slice(&ple_normed.as_f32()[row * PLE_FLAT..(row + 1) * PLE_FLAT]);
                let out_row = arena.alloc_f32(GDN_CONV_DIM).expect("orow");
                let conv_row = arena.alloc_f32(PLE_FLAT).expect("crow");
                let mut slot1 = arena.alloc_f32(1).expect("slot1");
                write_u32_slice(&mut slot1, &[slot]);

                gdn_conv1d(
                    &mut rec_seq,
                    &qkv_row,
                    &gdn_w,
                    &gdn_states_seq,
                    &out_row,
                    &slot1,
                    1,
                )
                .expect("seq gdn_conv1d");
                ple_conv1d(
                    &mut rec_seq,
                    &normed_row,
                    &ple_w,
                    &ple_states_seq,
                    &conv_row,
                    &slot1,
                    1,
                )
                .expect("seq ple_conv1d");
                gdn_rows.push(out_row);
                ple_rows.push(conv_row);
            }
        }
        rec_seq.commit_and_wait().expect("wait seq");

        // --- Bit-exact parity on outputs ---
        assert_eq!(gdn_rows.len(), total_rows);
        assert_eq!(ple_rows.len(), total_rows);
        for row in 0..total_rows {
            for ch in 0..GDN_CONV_DIM {
                assert_eq!(
                    gdn_out.as_f32()[row * GDN_CONV_DIM + ch],
                    gdn_rows[row].as_f32()[ch],
                    "gdn_conv1d packed vs sequential output mismatch at row={row} ch={ch}"
                );
            }
            for ch in 0..PLE_FLAT {
                assert_eq!(
                    ple_conv.as_f32()[row * PLE_FLAT + ch],
                    ple_rows[row].as_f32()[ch],
                    "ple_conv1d packed vs sequential output mismatch at row={row} ch={ch}"
                );
            }
        }

        // --- Bit-exact parity on mutated slot states (and progress is real) ---
        let gdn_p = gdn_states_packed.as_f32();
        let gdn_s = gdn_states_seq.as_f32();
        let ple_p = ple_states_packed.as_f32();
        let ple_s = ple_states_seq.as_f32();
        fn gdn_range<'a>(v: &'a [f32], s: usize) -> &'a [f32] {
            &v[s * GDN_CONV_STATE_LEN..(s + 1) * GDN_CONV_STATE_LEN]
        }
        fn ple_range<'a>(v: &'a [f32], s: usize) -> &'a [f32] {
            &v[s * PLE_CONV_BUFFER_LEN..(s + 1) * PLE_CONV_BUFFER_LEN]
        }
        for &slot in &active_slots {
            let s = slot as usize;
            assert_eq!(
                gdn_range(gdn_p, s),
                gdn_range(gdn_s, s),
                "gdn state mismatch at slot={slot}"
            );
            assert_ne!(
                gdn_range(gdn_p, s),
                gdn_range(&gdn_states_init, s),
                "gdn slot {slot} state should have advanced"
            );
            assert_eq!(
                ple_range(ple_p, s),
                ple_range(ple_s, s),
                "ple state mismatch at slot={slot}"
            );
            assert_ne!(
                ple_range(ple_p, s),
                ple_range(&ple_states_init, s),
                "ple slot {slot} state should have advanced"
            );
        }

        // --- Inactive slots 1 and 2 completely untouched in both runs ---
        for &slot in &[1u32, 2u32] {
            let s = slot as usize;
            assert_eq!(
                gdn_range(gdn_p, s),
                gdn_range(&gdn_states_init, s),
                "gdn inactive slot {slot} mutated (packed)"
            );
            assert_eq!(
                gdn_range(gdn_s, s),
                gdn_range(&gdn_states_init, s),
                "gdn inactive slot {slot} mutated (sequential)"
            );
            assert_eq!(
                ple_range(ple_p, s),
                ple_range(&ple_states_init, s),
                "ple inactive slot {slot} mutated (packed)"
            );
            assert_eq!(
                ple_range(ple_s, s),
                ple_range(&ple_states_init, s),
                "ple inactive slot {slot} mutated (sequential)"
            );
        }
    }

    #[test]
    fn splitk_gqa_flag_parsing_defaults_on() {
        assert_eq!(parse_splitk_gqa(None), SPLITK_GQA_DEFAULT);
        assert_eq!(parse_splitk_gqa(Some("garbage")), SPLITK_GQA_DEFAULT);
        for off in ["0", "false", " OFF ", "no"] {
            assert!(!parse_splitk_gqa(Some(off)), "{off:?} must disable");
        }
        for on in ["1", "true", "On", "yes"] {
            assert!(parse_splitk_gqa(Some(on)), "{on:?} must enable");
        }
    }

    #[test]
    fn splitk_partials_cover_max_rows_and_caps() {
        // Caps > 2048 always use split-K; partials scale with rows, not slots.
        let (o, ml) = splitk_partial_elems(16, 16, 16384).expect("cap 16384 uses split-K");
        assert_eq!(o, 16 * 16 * 64 * QSA_HEAD_DIM);
        assert_eq!(ml, 16 * 16 * 64 * 2);
        let max_cap = QSA_SPLIT_MAX_CHUNKS * QSA_SPLIT_CHUNK;
        assert!(splitk_partial_elems(1, 16, max_cap).is_some());
    }

    /// Deterministic pseudo-random in [-1, 1).
    fn lcg_unit(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn bf16_bits_to_f32(bits: u32) -> f32 {
        f32::from_bits(bits << 16)
    }

    /// Fill packed bf16 K/V caches `[slot][token][kv_head][dim/2]` with
    /// deterministic values; returns the decoded f32 caches for the oracle.
    fn fill_kv_cache(
        kcache: &mut crate::arena::BufView,
        vcache: &mut crate::arena::BufView,
        words: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut st = seed;
        let mut kf = vec![0.0f32; words * 2];
        let mut vf = vec![0.0f32; words * 2];
        let mut kw = vec![0u32; words];
        let mut vw = vec![0u32; words];
        for w in 0..words {
            let (k0, k1) = (
                f32_to_bf16_bits(lcg_unit(&mut st)),
                f32_to_bf16_bits(lcg_unit(&mut st)),
            );
            let (v0, v1) = (
                f32_to_bf16_bits(lcg_unit(&mut st)),
                f32_to_bf16_bits(lcg_unit(&mut st)),
            );
            kw[w] = u32::from(k0) | (u32::from(k1) << 16);
            vw[w] = u32::from(v0) | (u32::from(v1) << 16);
            kf[2 * w] = bf16_bits_to_f32(u32::from(k0));
            kf[2 * w + 1] = bf16_bits_to_f32(u32::from(k1));
            vf[2 * w] = bf16_bits_to_f32(u32::from(v0));
            vf[2 * w + 1] = bf16_bits_to_f32(u32::from(v1));
        }
        write_u32_slice(kcache, &kw);
        write_u32_slice(vcache, &vw);
        (kf, vf)
    }

    /// f64 oracle of the slot-indexed causal SDPA (GQA, visible = pos + 1).
    fn sdpa_oracle(b: &SdpaBufs, case: &SdpaCase, scale: f32) -> Vec<f32> {
        let (q, kf, vf) = (&b.q_host, &b.kf, &b.vf);
        let (slots, positions, cap_tokens) = (&case.slots, &case.positions, case.cap_tokens);
        let (heads, kv_heads) = (T_HEADS, T_KV_HEADS);
        let per_token = kv_heads * QSA_HEAD_DIM;
        let mut out = vec![0.0f32; slots.len() * heads * QSA_HEAD_DIM];
        for (row, (&slot, &pos)) in slots.iter().zip(positions).enumerate() {
            let visible = pos as usize + 1;
            for h in 0..heads {
                let kvh = h * kv_heads / heads;
                let qb = (row * heads + h) * QSA_HEAD_DIM;
                let base =
                    |t: usize| (slot as usize * cap_tokens + t) * per_token + kvh * QSA_HEAD_DIM;
                let scores: Vec<f64> = (0..visible)
                    .map(|t| {
                        let kb = base(t);
                        let dot: f64 = (0..QSA_HEAD_DIM)
                            .map(|d| f64::from(q[qb + d]) * f64::from(kf[kb + d]))
                            .sum();
                        dot * f64::from(scale)
                    })
                    .collect();
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                let l: f64 = e.iter().sum();
                for d in 0..QSA_HEAD_DIM {
                    let acc: f64 = (0..visible)
                        .map(|t| e[t] * f64::from(vf[base(t) + d]))
                        .sum();
                    out[qb + d] = (acc / l) as f32;
                }
            }
        }
        out
    }

    /// Distance in bf16 ulps between two bf16-representable f32 values.
    fn bf16_ulps(a: f32, b: f32) -> u32 {
        let key = |x: f32| {
            let bits = (x.to_bits() >> 16) as i32;
            if bits & 0x8000 != 0 {
                -(bits & 0x7FFF)
            } else {
                bits
            }
        };
        (key(a) - key(b)).unsigned_abs()
    }

    struct SdpaCase {
        num_slots: usize,
        cap_tokens: usize,
        slots: Vec<u32>,
        positions: Vec<u32>,
    }

    struct SdpaBufs {
        q: crate::arena::BufView,
        kcache: crate::arena::BufView,
        vcache: crate::arena::BufView,
        out: crate::arena::BufView,
        part_o: crate::arena::BufView,
        part_ml: crate::arena::BufView,
        slot_buf: crate::arena::BufView,
        pos_buf: crate::arena::BufView,
        q_host: Vec<f32>,
        kf: Vec<f32>,
        vf: Vec<f32>,
    }

    const T_HEADS: usize = 16;
    const T_KV_HEADS: usize = 2;

    fn sdpa_bufs(arena: &mut Arena, case: &SdpaCase, seed: u64) -> SdpaBufs {
        let rows = case.slots.len();
        let per_token_w = T_KV_HEADS * QSA_HEAD_DIM / 2;
        let words = case.num_slots * case.cap_tokens * per_token_w;
        let mut q = arena.alloc_f32(rows * T_HEADS * QSA_HEAD_DIM).expect("q");
        let mut kcache = arena.alloc_f32(words).expect("kcache");
        let mut vcache = arena.alloc_f32(words).expect("vcache");
        let out = arena.alloc_f32(rows * T_HEADS * QSA_HEAD_DIM).expect("out");
        let chunks = case.cap_tokens.div_ceil(QSA_SPLIT_CHUNK);
        let part_o = arena
            .alloc_f32(rows * T_HEADS * chunks * QSA_HEAD_DIM)
            .expect("part_o");
        let part_ml = arena
            .alloc_f32(rows * T_HEADS * chunks * 2)
            .expect("part_ml");
        let mut slot_buf = arena.alloc_f32(rows).expect("slots");
        let mut pos_buf = arena.alloc_f32(rows).expect("pos");
        write_u32_slice(&mut slot_buf, &case.slots);
        write_u32_slice(&mut pos_buf, &case.positions);
        let (kf, vf) = fill_kv_cache(&mut kcache, &mut vcache, words, seed);
        // q * 8 => score std ~2.7 after scale: a peaked, non-uniform softmax.
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let q_host: Vec<f32> = (0..rows * T_HEADS * QSA_HEAD_DIM)
            .map(|_| lcg_unit(&mut st) * 8.0)
            .collect();
        q.as_f32_mut().copy_from_slice(&q_host);
        SdpaBufs {
            q,
            kcache,
            vcache,
            out,
            part_o,
            part_ml,
            slot_buf,
            pos_buf,
            q_host,
            kf,
            vf,
        }
    }

    fn run_splitk(
        ctx: &MetalContext,
        cache: &PipelineCache,
        b: &SdpaBufs,
        case: &SdpaCase,
        scale: f32,
        gqa_fused: bool,
    ) -> Vec<f32> {
        let max_visible = case
            .positions
            .iter()
            .map(|&p| p as usize + 1)
            .max()
            .expect("rows");
        let mut rec = Recorder::new(ctx, cache);
        rec.begin_step().expect("begin");
        sdpa_vector_splitk(
            &mut rec,
            &b.q,
            &b.kcache,
            &b.vcache,
            &b.out,
            &b.part_o,
            &b.part_ml,
            &b.slot_buf,
            &b.pos_buf,
            T_HEADS,
            T_KV_HEADS,
            case.cap_tokens,
            max_visible,
            scale,
            case.slots.len(),
            gqa_fused,
        )
        .expect("splitk");
        rec.commit_and_wait().expect("wait");
        b.out.as_f32().to_vec()
    }

    fn run_fast(
        ctx: &MetalContext,
        cache: &PipelineCache,
        b: &SdpaBufs,
        case: &SdpaCase,
        scale: f32,
    ) -> Vec<f32> {
        let mut rec = Recorder::new(ctx, cache);
        rec.begin_step().expect("begin");
        sdpa_vector(
            &mut rec,
            &b.q,
            &b.kcache,
            &b.vcache,
            &b.out,
            &b.slot_buf,
            &b.pos_buf,
            T_HEADS,
            T_KV_HEADS,
            case.cap_tokens,
            scale,
            case.slots.len(),
        )
        .expect("sdpa_vector");
        rec.commit_and_wait().expect("wait");
        b.out.as_f32().to_vec()
    }

    /// Returns (max |got-ref| / max(|ref|, 2^-8), count of bf16 ulps > 1).
    fn compare_to_oracle(got: &[f32], oracle: &[f32]) -> (f32, usize) {
        let mut worst = 0.0f32;
        let mut over = 0usize;
        for (&g, &r) in got.iter().zip(oracle) {
            assert!(g.is_finite(), "non-finite output {g}");
            worst = worst.max((g - r).abs() / r.abs().max(1.0 / 256.0));
            if bf16_ulps(g, round_bf16(r)) > 1 {
                over += 1;
            }
        }
        (worst, over)
    }

    /// Split-K (`k_batch_sdpa_split_1/2`, and the GQA-fused pass 1) parity:
    /// (a) cap 2048 vs the original fast path `k_batch_sdpa_vector` (<= 1 bf16 ulp);
    /// (b) cap 16384 vs an f64 oracle with rows > num_slots (packed/spec shape),
    ///     chunk-boundary positions (255/256/257, cap-1) and a 1-key row.
    #[test]
    fn batch_sdpa_splitk_matches_fast_path_and_oracle() {
        let ctx = MetalContext::new().expect("MetalContext");
        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");
        let scale = 1.0f32 / (QSA_HEAD_DIM as f32).sqrt();

        // (a) cap 2048: split-K vs original fast path and oracle.
        let case_a = SdpaCase {
            num_slots: 3,
            cap_tokens: QSA_MAX_KEYS,
            slots: vec![2, 0, 1, 0],
            positions: vec![2047, 0, 700, 1],
        };
        let mut arena = Arena::new(&ctx.device);
        let b = sdpa_bufs(&mut arena, &case_a, 0xA11CE);
        let fast = run_fast(&ctx, &cache, &b, &case_a, scale);
        let split = run_splitk(&ctx, &cache, &b, &case_a, scale, false);
        let split_gqa = run_splitk(&ctx, &cache, &b, &case_a, scale, true);
        assert_eq!(
            split, split_gqa,
            "GQA-fused split-K must be bit-identical to per-head split-K (cap 2048)"
        );
        let max_ulps = fast
            .iter()
            .zip(&split)
            .map(|(&f, &s)| bf16_ulps(f, s))
            .max()
            .unwrap_or(0);
        let exact = fast.iter().zip(&split).filter(|(f, s)| f == s).count();
        eprintln!(
            "splitk cap2048 vs fast path: exact {exact}/{} max_ulps {max_ulps}",
            fast.len()
        );
        assert!(
            max_ulps <= 1,
            "split-K vs fast path differs by {max_ulps} bf16 ulps"
        );
        let oracle_a = sdpa_oracle(&b, &case_a, scale);
        let (rel_fast, over_fast) = compare_to_oracle(&fast, &oracle_a);
        let (rel_split, over_split) = compare_to_oracle(&split, &oracle_a);
        eprintln!(
            "cap2048 vs oracle: fast rel {rel_fast:.3e} (>1ulp {over_fast}), split rel {rel_split:.3e} (>1ulp {over_split})"
        );
        assert_eq!(
            over_split, 0,
            "split-K exceeds 1 bf16 ulp vs oracle at cap 2048"
        );

        // (b) cap 16384, rows (6) > num_slots (2): the shape packed/spec steps use.
        let case_b = SdpaCase {
            num_slots: 2,
            cap_tokens: 16384,
            slots: vec![0, 0, 1, 1, 1, 0],
            positions: vec![10148, 10149, 255, 256, 0, 16383],
        };
        let mut arena = Arena::new(&ctx.device);
        let b = sdpa_bufs(&mut arena, &case_b, 0xB0B);
        let split = run_splitk(&ctx, &cache, &b, &case_b, scale, false);
        let split_gqa = run_splitk(&ctx, &cache, &b, &case_b, scale, true);
        assert_eq!(
            split, split_gqa,
            "GQA-fused split-K must be bit-identical to per-head split-K (cap 16384)"
        );
        let oracle_b = sdpa_oracle(&b, &case_b, scale);
        let (rel, over) = compare_to_oracle(&split, &oracle_b);
        eprintln!("cap16384 split vs oracle: rel {rel:.3e} (>1ulp {over})");
        assert_eq!(over, 0, "split-K exceeds 1 bf16 ulp vs oracle at cap 16384");
        // Row 4 (slot 1, pos 0) sees exactly one key: output == V[slot1, t0].
        let per_token = T_KV_HEADS * QSA_HEAD_DIM;
        for h in 0..T_HEADS {
            let kvh = h * T_KV_HEADS / T_HEADS;
            for d in 0..QSA_HEAD_DIM {
                let want = b.vf[case_b.cap_tokens * per_token + kvh * QSA_HEAD_DIM + d];
                assert_eq!(
                    split[(4 * T_HEADS + h) * QSA_HEAD_DIM + d],
                    want,
                    "1-key row h={h} d={d}"
                );
            }
        }
    }

    #[test]
    fn batch_sdpa_splitk_gqa_r2_matches_gqa_bit_exact() {
        let ctx = MetalContext::new().expect("MetalContext");
        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");
        let scale = 1.0f32 / (QSA_HEAD_DIM as f32).sqrt();

        let cases = [
            // B4xK2 with chunk boundaries (255/256, 511/512)
            SdpaCase {
                num_slots: 4,
                cap_tokens: 4096,
                slots: vec![0, 0, 1, 1, 2, 2, 3, 3],
                positions: vec![255, 256, 511, 512, 1023, 1024, 0, 1],
            },
            // B2xK4
            SdpaCase {
                num_slots: 2,
                cap_tokens: 4096,
                slots: vec![0, 0, 0, 0, 1, 1, 1, 1],
                positions: vec![1024, 1025, 1026, 1027, 254, 255, 256, 257],
            },
            // Mixed [2, 1, 3] across chunk boundary
            SdpaCase {
                num_slots: 3,
                cap_tokens: 4096,
                slots: vec![2, 2, 0, 1, 1, 1],
                positions: vec![255, 256, 512, 511, 512, 513],
            },
        ];

        for (ci, case) in cases.iter().enumerate() {
            let mut arena = Arena::new(&ctx.device);
            let b = sdpa_bufs(&mut arena, case, 0x9A00 + ci as u64);
            let ref_gqa = run_splitk(&ctx, &cache, &b, case, scale, true);

            let mut pairs = Vec::new();
            let mut i = 0usize;
            while i < case.slots.len() {
                if i + 1 < case.slots.len() && case.slots[i] == case.slots[i + 1] {
                    pairs.push(i as u32);
                    pairs.push((i + 1) as u32);
                    i += 2;
                } else {
                    pairs.push(i as u32);
                    pairs.push(u32::MAX);
                    i += 1;
                }
            }
            let n_pairs = pairs.len() / 2;
            let mut pair_buf = arena.alloc_f32(pairs.len()).expect("pair_buf");
            write_u32_slice(&mut pair_buf, &pairs);
            let max_visible = case
                .positions
                .iter()
                .map(|&p| p as usize + 1)
                .max()
                .expect("rows");

            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step().expect("begin");
            sdpa_vector_splitk_r2(
                &mut rec,
                &b.q,
                &b.kcache,
                &b.vcache,
                &b.out,
                &b.part_o,
                &b.part_ml,
                &b.slot_buf,
                &b.pos_buf,
                &pair_buf,
                n_pairs,
                T_HEADS,
                T_KV_HEADS,
                case.cap_tokens,
                max_visible,
                scale,
                case.slots.len(),
            )
            .expect("splitk_r2");
            rec.commit_and_wait().expect("wait");
            let got = b.out.as_f32();
            assert_eq!(got.len(), ref_gqa.len());
            for (idx, (&g, &r)) in got.iter().zip(&ref_gqa).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    r.to_bits(),
                    "case {ci} idx {idx}: r2={g} ({:#x}) != gqa={r} ({:#x})",
                    g.to_bits(),
                    r.to_bits()
                );
            }
        }
    }

    /// Kernel micro-bench (GPU): original fast path vs split-K at cap 2048, and
    /// split-K at ~10k context, 8 rows (4 slots x 2 packed rows). Prints
    /// us/call and effective KV GB/s. Run:
    /// `lockf -k /tmp/llmh-pack.lock cargo test -p gpu --release --lib
    ///  batch_sdpa_splitk_microbench -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "GPU micro-bench: requires idle AC machine and pack lock"]
    fn batch_sdpa_splitk_microbench() {
        let ctx = MetalContext::new().expect("MetalContext");
        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");
        let scale = 1.0f32 / (QSA_HEAD_DIM as f32).sqrt();
        const ITERS: usize = 200;
        let kv_bytes = |case: &SdpaCase| -> f64 {
            // Unique K+V bytes read per call (bf16, all kv heads of each row).
            case.positions
                .iter()
                .map(|&p| (p as f64 + 1.0) * (T_KV_HEADS * QSA_HEAD_DIM * 2 * 2) as f64)
                .sum()
        };
        // variant: 0 = original fast path, 1 = split-K per head, 2 = split-K GQA-fused, 3 = split-K GQA-fused r2.
        let time = |b: &SdpaBufs, case: &SdpaCase, variant: u8| -> f64 {
            let max_visible = case
                .positions
                .iter()
                .map(|&p| p as usize + 1)
                .max()
                .expect("rows");
            let mut pairs = Vec::new();
            let mut i = 0usize;
            while i < case.slots.len() {
                if i + 1 < case.slots.len() && case.slots[i] == case.slots[i + 1] {
                    pairs.push(i as u32);
                    pairs.push((i + 1) as u32);
                    i += 2;
                } else {
                    pairs.push(i as u32);
                    pairs.push(u32::MAX);
                    i += 1;
                }
            }
            let n_pairs = pairs.len() / 2;
            let mut p_arena = Arena::new(&ctx.device);
            let mut pair_buf = p_arena.alloc_f32(pairs.len()).expect("pair_buf");
            write_u32_slice(&mut pair_buf, &pairs);
            let run = |iters: usize| {
                let mut rec = Recorder::new(&ctx, &cache);
                rec.begin_step().expect("begin");
                for _ in 0..iters {
                    if variant == 3 {
                        sdpa_vector_splitk_r2(
                            &mut rec,
                            &b.q,
                            &b.kcache,
                            &b.vcache,
                            &b.out,
                            &b.part_o,
                            &b.part_ml,
                            &b.slot_buf,
                            &b.pos_buf,
                            &pair_buf,
                            n_pairs,
                            T_HEADS,
                            T_KV_HEADS,
                            case.cap_tokens,
                            max_visible,
                            scale,
                            case.slots.len(),
                        )
                        .expect("splitk_r2");
                    } else if variant > 0 {
                        sdpa_vector_splitk(
                            &mut rec,
                            &b.q,
                            &b.kcache,
                            &b.vcache,
                            &b.out,
                            &b.part_o,
                            &b.part_ml,
                            &b.slot_buf,
                            &b.pos_buf,
                            T_HEADS,
                            T_KV_HEADS,
                            case.cap_tokens,
                            max_visible,
                            scale,
                            case.slots.len(),
                            variant == 2,
                        )
                        .expect("splitk");
                    } else {
                        sdpa_vector(
                            &mut rec,
                            &b.q,
                            &b.kcache,
                            &b.vcache,
                            &b.out,
                            &b.slot_buf,
                            &b.pos_buf,
                            T_HEADS,
                            T_KV_HEADS,
                            case.cap_tokens,
                            scale,
                            case.slots.len(),
                        )
                        .expect("fast");
                    }
                }
                let t0 = std::time::Instant::now();
                rec.commit_and_wait().expect("wait");
                t0.elapsed().as_secs_f64()
            };
            run(10);
            run(ITERS) / ITERS as f64
        };
        let report = |name: &str, case: &SdpaCase, secs: f64| {
            eprintln!(
                "{name}: {:.1} us/call, KV {:.1} GB/s (rows={} max_visible={})",
                secs * 1e6,
                kv_bytes(case) / secs / 1e9,
                case.slots.len(),
                case.positions.iter().max().expect("rows") + 1
            );
        };
        for rows_per_slot in [1usize, 2] {
            let slots: Vec<u32> = (0..4u32)
                .flat_map(|s| std::iter::repeat_n(s, rows_per_slot))
                .collect();
            let case = SdpaCase {
                num_slots: 4,
                cap_tokens: QSA_MAX_KEYS,
                positions: slots
                    .iter()
                    .enumerate()
                    .map(|(i, _)| 2000 + (i % rows_per_slot) as u32)
                    .collect(),
                slots,
            };
            let mut arena = Arena::new(&ctx.device);
            let b = sdpa_bufs(&mut arena, &case, 7);
            report("fast       cap2048", &case, time(&b, &case, 0));
            report("splitk     cap2048", &case, time(&b, &case, 1));
            report("splitk_gqa cap2048", &case, time(&b, &case, 2));
            if rows_per_slot == 2 {
                report("splitk_r2  cap2048", &case, time(&b, &case, 3));
            }
        }
        for (cap, pos) in [
            (16384usize, 10148u32),
            (32768, 20000),
            (32768, 30000),
            (65536, 60000),
        ] {
            let slots: Vec<u32> = (0..4u32).flat_map(|s| [s, s]).collect();
            let case = SdpaCase {
                num_slots: 4,
                cap_tokens: cap,
                positions: slots
                    .iter()
                    .enumerate()
                    .map(|(i, _)| pos + (i % 2) as u32)
                    .collect(),
                slots,
            };
            let mut arena = Arena::new(&ctx.device);
            let b = sdpa_bufs(&mut arena, &case, 11);
            report(
                &format!("splitk     cap{cap} pos{pos}"),
                &case,
                time(&b, &case, 1),
            );
            report(
                &format!("splitk_gqa cap{cap} pos{pos}"),
                &case,
                time(&b, &case, 2),
            );
            report(
                &format!("splitk_r2  cap{cap} pos{pos}"),
                &case,
                time(&b, &case, 3),
            );
        }
    }

    /// Bit-exact GPU test for the 3 checkpoint-writing packed kernels
    /// (`gdn_conv1d_packed_ckpt`, `gdn_recurrence_packed_ckpt`,
    /// `ple_conv1d_packed_ckpt`): outputs, final states, AND every intermediate
    /// checkpoint `ckpt[(row_start - s) + k]` must match sequential 1-token
    /// dispatches bit-for-bit for mixed `row_lens = [3, 1, 2]`.
    #[test]
    #[ignore]
    fn batch_packed_ckpt_matches_sequential_intermediate_states() {
        let ctx = MetalContext::new().expect("MetalContext");
        let mut arena = Arena::new(&ctx.device);
        let num_slots = 4usize;
        let active_slots = [3u32, 1u32, 0u32];
        let row_starts = [0u32, 3u32, 4u32];
        let row_lens = [3u32, 1u32, 2u32];
        let total_rows = 6usize;
        let num_active = active_slots.len();
        let num_ckpts = total_rows - num_active; // 3

        let mut gdn_qkv = arena.alloc_f32(total_rows * GDN_CONV_DIM).expect("qkv");
        let mut ple_normed = arena.alloc_f32(total_rows * PLE_FLAT).expect("normed");
        let mut g_q = arena.alloc_f32(total_rows * GDN_KEY_DIM).expect("q");
        let mut g_k = arena.alloc_f32(total_rows * GDN_KEY_DIM).expect("k");
        let mut g_v = arena.alloc_f32(total_rows * GDN_VALUE_DIM).expect("v");
        let mut g_g = arena.alloc_f32(total_rows * GDN_VALUE_HEADS).expect("g");
        let mut g_b = arena.alloc_f32(total_rows * GDN_VALUE_HEADS).expect("b");
        for r in 0..total_rows {
            for i in 0..GDN_CONV_DIM {
                gdn_qkv.as_f32_mut()[r * GDN_CONV_DIM + i] =
                    round_bf16(((r * 31 + i) % 17) as f32 * 0.08 - 0.6);
            }
            for i in 0..PLE_FLAT {
                ple_normed.as_f32_mut()[r * PLE_FLAT + i] =
                    round_bf16(((r * 13 + i) % 23) as f32 * 0.04 - 0.4);
            }
            for i in 0..GDN_KEY_DIM {
                g_q.as_f32_mut()[r * GDN_KEY_DIM + i] =
                    round_bf16(((r * 19 + i) % 11) as f32 * 0.05 - 0.25);
                g_k.as_f32_mut()[r * GDN_KEY_DIM + i] =
                    round_bf16(((r * 23 + i) % 13) as f32 * 0.04 - 0.2);
            }
            for i in 0..GDN_VALUE_DIM {
                g_v.as_f32_mut()[r * GDN_VALUE_DIM + i] =
                    round_bf16(((r * 29 + i) % 19) as f32 * 0.03 - 0.27);
            }
            for h in 0..GDN_VALUE_HEADS {
                g_g.as_f32_mut()[r * GDN_VALUE_HEADS + h] = 0.85 + ((r + h) % 5) as f32 * 0.02;
                g_b.as_f32_mut()[r * GDN_VALUE_HEADS + h] = 0.1 + ((r * 3 + h) % 7) as f32 * 0.05;
            }
        }
        let gdn_w_f32: Vec<f32> = (0..GDN_CONV_DIM * GDN_CONV_KERNEL)
            .map(|i| round_bf16(((i % 11) as f32 - 5.0) * 0.06))
            .collect();
        let mut gdn_w = arena
            .alloc_bf16(GDN_CONV_DIM * GDN_CONV_KERNEL)
            .expect("gw");
        gdn_w.as_bytes_mut().copy_from_slice(
            &gdn_w_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let ple_w_f32: Vec<f32> = (0..PLE_FLAT * PLE_CONV_KERNEL)
            .map(|i| round_bf16(((i % 7) as f32 - 3.0) * 0.08))
            .collect();
        let mut ple_w = arena.alloc_bf16(PLE_FLAT * PLE_CONV_KERNEL).expect("pw");
        ple_w.as_bytes_mut().copy_from_slice(
            &ple_w_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect::<Vec<_>>(),
        );

        let gc_init: Vec<f32> = (0..num_slots * GDN_CONV_STATE_LEN)
            .map(|i| round_bf16(((i * 7) % 19) as f32 * 0.03 - 0.25))
            .collect();
        let gr_init: Vec<f32> = (0..num_slots * GDN_REC_STATE_LEN)
            .map(|i| round_bf16(((i * 3) % 17) as f32 * 0.01 - 0.08))
            .collect();
        let pc_init: Vec<f32> = (0..num_slots * PLE_CONV_BUFFER_LEN)
            .map(|i| round_bf16(((i * 5) % 29) as f32 * 0.02 - 0.15))
            .collect();

        let mut slot_buf = arena.alloc_f32(num_active).expect("slots");
        let mut starts_buf = arena.alloc_f32(num_active).expect("starts");
        let mut lens_buf = arena.alloc_f32(num_active).expect("lens");
        write_u32_slice(&mut slot_buf, &active_slots);
        write_u32_slice(&mut starts_buf, &row_starts);
        write_u32_slice(&mut lens_buf, &row_lens);

        let cache = PipelineCache::new(&ctx, KERNEL_SOURCE).expect("cache");

        let mut gc_p = arena
            .alloc_f32(num_slots * GDN_CONV_STATE_LEN)
            .expect("gcp");
        gc_p.as_f32_mut().copy_from_slice(&gc_init);
        let mut gr_p = arena.alloc_f32(num_slots * GDN_REC_STATE_LEN).expect("grp");
        gr_p.as_f32_mut().copy_from_slice(&gr_init);
        let mut pc_p = arena
            .alloc_f32(num_slots * PLE_CONV_BUFFER_LEN)
            .expect("pcp");
        pc_p.as_f32_mut().copy_from_slice(&pc_init);

        let gc_out_p = arena.alloc_f32(total_rows * GDN_CONV_DIM).expect("gcout");
        let gr_out_p = arena.alloc_f32(total_rows * GDN_VALUE_DIM).expect("grout");
        let pc_out_p = arena.alloc_f32(total_rows * PLE_FLAT).expect("pcout");

        let gc_ckpt = arena
            .alloc_f32(num_ckpts * GDN_CONV_STATE_LEN)
            .expect("gc_ckpt");
        let gr_ckpt = arena
            .alloc_f32(num_ckpts * GDN_REC_STATE_LEN)
            .expect("gr_ckpt");
        let pc_ckpt = arena
            .alloc_f32(num_ckpts * PLE_CONV_BUFFER_LEN)
            .expect("pc_ckpt");

        let mut rec = Recorder::new(&ctx, &cache);
        rec.begin_step().expect("begin");
        gdn_conv1d_packed_ckpt(
            &mut rec,
            &gdn_qkv,
            &gdn_w,
            &gc_p,
            &gc_out_p,
            &slot_buf,
            &starts_buf,
            &lens_buf,
            gc_ckpt.buffer(),
            gc_ckpt.offset(),
            num_active,
            total_rows,
        )
        .expect("gc ckpt");
        gdn_recurrence_packed_ckpt(
            &mut rec,
            &g_q,
            &g_k,
            &g_v,
            &g_g,
            &g_b,
            &gr_p,
            &gr_out_p,
            &slot_buf,
            &starts_buf,
            &lens_buf,
            gr_ckpt.buffer(),
            gr_ckpt.offset(),
            num_active,
            total_rows,
        )
        .expect("gr ckpt");
        ple_conv1d_packed_ckpt(
            &mut rec,
            &ple_normed,
            &ple_w,
            &pc_p,
            &pc_out_p,
            &slot_buf,
            &starts_buf,
            &lens_buf,
            pc_ckpt.buffer(),
            pc_ckpt.offset(),
            num_active,
            total_rows,
        )
        .expect("pc ckpt");
        rec.commit_and_wait().expect("wait packed");

        // Compare every intermediate checkpoint + final state + outputs against sequential 1-tok!
        let mut gc_s = arena
            .alloc_f32(num_slots * GDN_CONV_STATE_LEN)
            .expect("gcs");
        gc_s.as_f32_mut().copy_from_slice(&gc_init);
        let mut gr_s = arena.alloc_f32(num_slots * GDN_REC_STATE_LEN).expect("grs");
        gr_s.as_f32_mut().copy_from_slice(&gr_init);
        let mut pc_s = arena
            .alloc_f32(num_slots * PLE_CONV_BUFFER_LEN)
            .expect("pcs");
        pc_s.as_f32_mut().copy_from_slice(&pc_init);

        for (s, &slot_u32) in active_slots.iter().enumerate() {
            let slot = slot_u32 as usize;
            let r0 = row_starts[s] as usize;
            let rl = row_lens[s] as usize;
            let ckpt_base = r0 - s;
            for k in 0..rl {
                let row = r0 + k;
                let mut sb = arena.alloc_f32(1).expect("sb");
                write_u32_slice(&mut sb, &[slot_u32]);
                let mut qkv_r = arena.alloc_f32(GDN_CONV_DIM).expect("qkv_r");
                qkv_r.as_f32_mut().copy_from_slice(
                    &gdn_qkv.as_f32()[row * GDN_CONV_DIM..(row + 1) * GDN_CONV_DIM],
                );
                let mut pn_r = arena.alloc_f32(PLE_FLAT).expect("pn_r");
                pn_r.as_f32_mut()
                    .copy_from_slice(&ple_normed.as_f32()[row * PLE_FLAT..(row + 1) * PLE_FLAT]);
                let mut q_r = arena.alloc_f32(GDN_KEY_DIM).expect("q_r");
                q_r.as_f32_mut()
                    .copy_from_slice(&g_q.as_f32()[row * GDN_KEY_DIM..(row + 1) * GDN_KEY_DIM]);
                let mut k_r = arena.alloc_f32(GDN_KEY_DIM).expect("k_r");
                k_r.as_f32_mut()
                    .copy_from_slice(&g_k.as_f32()[row * GDN_KEY_DIM..(row + 1) * GDN_KEY_DIM]);
                let mut v_r = arena.alloc_f32(GDN_VALUE_DIM).expect("v_r");
                v_r.as_f32_mut()
                    .copy_from_slice(&g_v.as_f32()[row * GDN_VALUE_DIM..(row + 1) * GDN_VALUE_DIM]);
                let mut g_r = arena.alloc_f32(GDN_VALUE_HEADS).expect("g_r");
                g_r.as_f32_mut().copy_from_slice(
                    &g_g.as_f32()[row * GDN_VALUE_HEADS..(row + 1) * GDN_VALUE_HEADS],
                );
                let mut b_r = arena.alloc_f32(GDN_VALUE_HEADS).expect("b_r");
                b_r.as_f32_mut().copy_from_slice(
                    &g_b.as_f32()[row * GDN_VALUE_HEADS..(row + 1) * GDN_VALUE_HEADS],
                );
                let gc_o = arena.alloc_f32(GDN_CONV_DIM).expect("gc_o");
                let gr_o = arena.alloc_f32(GDN_VALUE_DIM).expect("gr_o");
                let pc_o = arena.alloc_f32(PLE_FLAT).expect("pc_o");

                let mut rs = Recorder::new(&ctx, &cache);
                rs.begin_step().expect("bs");
                gdn_conv1d(&mut rs, &qkv_r, &gdn_w, &gc_s, &gc_o, &sb, 1).expect("s gc");
                gdn_recurrence(&mut rs, &q_r, &k_r, &v_r, &g_r, &b_r, &gr_s, &gr_o, &sb, 1)
                    .expect("s gr");
                ple_conv1d(&mut rs, &pn_r, &ple_w, &pc_s, &pc_o, &sb, 1).expect("s pc");
                rs.commit_and_wait().expect("ws");

                assert_eq!(
                    gc_o.as_f32(),
                    &gc_out_p.as_f32()[row * GDN_CONV_DIM..(row + 1) * GDN_CONV_DIM],
                    "gdn_conv out row={row}"
                );
                assert_eq!(
                    gr_o.as_f32(),
                    &gr_out_p.as_f32()[row * GDN_VALUE_DIM..(row + 1) * GDN_VALUE_DIM],
                    "gdn_rec out row={row}"
                );
                assert_eq!(
                    pc_o.as_f32(),
                    &pc_out_p.as_f32()[row * PLE_FLAT..(row + 1) * PLE_FLAT],
                    "ple_conv out row={row}"
                );
                if k + 1 < rl {
                    let ci = ckpt_base + k;
                    assert_eq!(
                        &gc_ckpt.as_f32()[ci * GDN_CONV_STATE_LEN..(ci + 1) * GDN_CONV_STATE_LEN],
                        &gc_s.as_f32()[slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN],
                        "gdn_conv ckpt slot={slot} k={k}"
                    );
                    assert_eq!(
                        &gr_ckpt.as_f32()[ci * GDN_REC_STATE_LEN..(ci + 1) * GDN_REC_STATE_LEN],
                        &gr_s.as_f32()[slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN],
                        "gdn_rec ckpt slot={slot} k={k}"
                    );
                    assert_eq!(
                        &pc_ckpt.as_f32()[ci * PLE_CONV_BUFFER_LEN..(ci + 1) * PLE_CONV_BUFFER_LEN],
                        &pc_s.as_f32()
                            [slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN],
                        "ple_conv ckpt slot={slot} k={k}"
                    );
                }
            }
            assert_eq!(
                &gc_p.as_f32()[slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN],
                &gc_s.as_f32()[slot * GDN_CONV_STATE_LEN..(slot + 1) * GDN_CONV_STATE_LEN],
                "gdn_conv final slot={slot}"
            );
            assert_eq!(
                &gr_p.as_f32()[slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN],
                &gr_s.as_f32()[slot * GDN_REC_STATE_LEN..(slot + 1) * GDN_REC_STATE_LEN],
                "gdn_rec final slot={slot}"
            );
            assert_eq!(
                &pc_p.as_f32()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN],
                &pc_s.as_f32()[slot * PLE_CONV_BUFFER_LEN..(slot + 1) * PLE_CONV_BUFFER_LEN],
                "ple_conv final slot={slot}"
            );
        }
        // Inactive slot 2 untouched
        assert_eq!(
            &gc_p.as_f32()[2 * GDN_CONV_STATE_LEN..3 * GDN_CONV_STATE_LEN],
            &gc_init[2 * GDN_CONV_STATE_LEN..3 * GDN_CONV_STATE_LEN]
        );
        assert_eq!(
            &gr_p.as_f32()[2 * GDN_REC_STATE_LEN..3 * GDN_REC_STATE_LEN],
            &gr_init[2 * GDN_REC_STATE_LEN..3 * GDN_REC_STATE_LEN]
        );
        assert_eq!(
            &pc_p.as_f32()[2 * PLE_CONV_BUFFER_LEN..3 * PLE_CONV_BUFFER_LEN],
            &pc_init[2 * PLE_CONV_BUFFER_LEN..3 * PLE_CONV_BUFFER_LEN]
        );
    }
}
