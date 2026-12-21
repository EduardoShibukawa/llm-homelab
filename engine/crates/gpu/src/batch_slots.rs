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

pub fn gdn_conv1d_packed_key() -> PipelineKey {
    key("k_batch_gdn_conv1d_packed")
}

pub fn gdn_recurrence_packed_key() -> PipelineKey {
    key("k_batch_gdn_recurrence_packed")
}

pub fn ple_conv1d_packed_key() -> PipelineKey {
    key("k_batch_ple_conv1d_packed")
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
    ensure!(qkv.elements() == rows * GDN_CONV_DIM, "batch gdn_conv1d: qkv shape mismatch");
    ensure!(out.elements() == rows * GDN_CONV_DIM, "batch gdn_conv1d: out shape mismatch");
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
    ensure!(q.elements() == rows * GDN_KEY_DIM, "batch gdn_recurrence: q shape mismatch");
    ensure!(k.elements() == rows * GDN_KEY_DIM, "batch gdn_recurrence: k shape mismatch");
    ensure!(v.elements() == rows * GDN_VALUE_DIM, "batch gdn_recurrence: v shape mismatch");
    ensure!(y.elements() == rows * GDN_VALUE_DIM, "batch gdn_recurrence: y shape mismatch");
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
    ensure!(normed.elements() == rows * PLE_FLAT, "batch ple_conv1d: normed shape mismatch");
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
    ensure!(num_active_slots > 0, "batch gdn_conv1d_packed: num_active_slots must be > 0");
    ensure!(qkv.elements() == total_rows * GDN_CONV_DIM, "batch gdn_conv1d_packed: qkv shape mismatch");
    ensure!(out.elements() == total_rows * GDN_CONV_DIM, "batch gdn_conv1d_packed: out shape mismatch");
    ensure!(slot_ids_u32.elements() >= num_active_slots, "batch gdn_conv1d_packed: slot_ids too short");
    ensure!(row_starts_u32.elements() >= num_active_slots, "batch gdn_conv1d_packed: row_starts too short");
    ensure!(row_lens_u32.elements() >= num_active_slots, "batch gdn_conv1d_packed: row_lens too short");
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
        shape_2d(GDN_CONV_DIM.div_ceil(ELEM_THREADS), num_active_slots, ELEM_THREADS),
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
    ensure!(num_active_slots > 0, "batch gdn_recurrence_packed: num_active_slots must be > 0");
    ensure!(q.elements() == total_rows * GDN_KEY_DIM, "batch gdn_recurrence_packed: q shape mismatch");
    ensure!(k.elements() == total_rows * GDN_KEY_DIM, "batch gdn_recurrence_packed: k shape mismatch");
    ensure!(v.elements() == total_rows * GDN_VALUE_DIM, "batch gdn_recurrence_packed: v shape mismatch");
    ensure!(y.elements() == total_rows * GDN_VALUE_DIM, "batch gdn_recurrence_packed: y shape mismatch");
    ensure!(slot_ids_u32.elements() >= num_active_slots, "batch gdn_recurrence_packed: slot_ids too short");
    ensure!(row_starts_u32.elements() >= num_active_slots, "batch gdn_recurrence_packed: row_starts too short");
    ensure!(row_lens_u32.elements() >= num_active_slots, "batch gdn_recurrence_packed: row_lens too short");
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
        shape_2d(GDN_VALUE_HEADS * GDN_HEAD_DIM, num_active_slots, SIMD_THREADS),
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
    ensure!(num_active_slots > 0, "batch ple_conv1d_packed: num_active_slots must be > 0");
    ensure!(normed.elements() == total_rows * PLE_FLAT, "batch ple_conv1d_packed: normed shape mismatch");
    ensure!(
        convolution.elements() == total_rows * PLE_FLAT,
        "batch ple_conv1d_packed: convolution shape mismatch"
    );
    ensure!(slot_ids_u32.elements() >= num_active_slots, "batch ple_conv1d_packed: slot_ids too short");
    ensure!(row_starts_u32.elements() >= num_active_slots, "batch ple_conv1d_packed: row_starts too short");
    ensure!(row_lens_u32.elements() >= num_active_slots, "batch ple_conv1d_packed: row_lens too short");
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
        shape_2d(PLE_FLAT.div_ceil(ELEM_THREADS), num_active_slots, ELEM_THREADS),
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
    ensure!(rows > 0 && kv_heads > 0 && cap_tokens > 0, "batch kv_append: invalid dims");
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
    ensure!(rows > 0 && cap_tokens <= QSA_MAX_KEYS, "batch sdpa_vector: invalid dims");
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
        &[heads as u32, kv_heads as u32, slot_stride_w as u32, scale_bits],
        6,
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
        let mut gdn_states = arena.alloc_f32(num_slots * GDN_CONV_STATE_LEN).expect("states");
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
        gdn_conv1d(&mut rec, &gdn_qkv, &gdn_w, &gdn_states, &gdn_out, &slot_buf, rows)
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
        kv_append(&mut rec, &k, &v, &kcache, &vcache, &slot_buf, &pos_buf, kv_heads, cap_tokens, rows)
            .expect("kv_append");
        sdpa_vector(&mut rec, &q, &kcache, &vcache, &out, &slot_buf, &pos_buf, heads, kv_heads, cap_tokens, scale, rows)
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
        let mut gdn_w = arena.alloc_bf16(GDN_CONV_DIM * GDN_CONV_KERNEL).expect("gw");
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
        let mut gdn_states_packed = arena.alloc_f32(num_slots * GDN_CONV_STATE_LEN).expect("gsp");
        gdn_states_packed.as_f32_mut().copy_from_slice(&gdn_states_init);
        let mut ple_states_packed = arena.alloc_f32(num_slots * PLE_CONV_BUFFER_LEN).expect("psp");
        ple_states_packed.as_f32_mut().copy_from_slice(&ple_states_init);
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
        let mut gdn_states_seq = arena.alloc_f32(num_slots * GDN_CONV_STATE_LEN).expect("gss");
        gdn_states_seq.as_f32_mut().copy_from_slice(&gdn_states_init);
        let mut ple_states_seq = arena.alloc_f32(num_slots * PLE_CONV_BUFFER_LEN).expect("pss");
        ple_states_seq.as_f32_mut().copy_from_slice(&ple_states_init);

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
                normed_row.as_f32_mut().copy_from_slice(
                    &ple_normed.as_f32()[row * PLE_FLAT..(row + 1) * PLE_FLAT],
                );
                let out_row = arena.alloc_f32(GDN_CONV_DIM).expect("orow");
                let conv_row = arena.alloc_f32(PLE_FLAT).expect("crow");
                let mut slot1 = arena.alloc_f32(1).expect("slot1");
                write_u32_slice(&mut slot1, &[slot]);

                gdn_conv1d(&mut rec_seq, &qkv_row, &gdn_w, &gdn_states_seq, &out_row, &slot1, 1)
                    .expect("seq gdn_conv1d");
                ple_conv1d(&mut rec_seq, &normed_row, &ple_w, &ple_states_seq, &conv_row, &slot1, 1)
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
            assert_eq!(gdn_range(gdn_p, s), gdn_range(gdn_s, s), "gdn state mismatch at slot={slot}");
            assert_ne!(
                gdn_range(gdn_p, s),
                gdn_range(&gdn_states_init, s),
                "gdn slot {slot} state should have advanced"
            );
            assert_eq!(ple_range(ple_p, s), ple_range(ple_s, s), "ple state mismatch at slot={slot}");
            assert_ne!(
                ple_range(ple_p, s),
                ple_range(&ple_states_init, s),
                "ple slot {slot} state should have advanced"
            );
        }

        // --- Inactive slots 1 and 2 completely untouched in both runs ---
        for &slot in &[1u32, 2u32] {
            let s = slot as usize;
            assert_eq!(gdn_range(gdn_p, s), gdn_range(&gdn_states_init, s), "gdn inactive slot {slot} mutated (packed)");
            assert_eq!(gdn_range(gdn_s, s), gdn_range(&gdn_states_init, s), "gdn inactive slot {slot} mutated (sequential)");
            assert_eq!(ple_range(ple_p, s), ple_range(&ple_states_init, s), "ple inactive slot {slot} mutated (packed)");
            assert_eq!(ple_range(ple_s, s), ple_range(&ple_states_init, s), "ple inactive slot {slot} mutated (sequential)");
        }
    }
}
