use anyhow::{Context, Result, bail};
use loader::{DType, Pack, TensorMeta};

use crate::mlx_emu::dense::{self, DenseMat};
use crate::mlx_emu::emu;
use crate::ops::grouped_rmsnorm;
use crate::precision::{Precision, round_bf16};
use crate::qlinear::DenseBf16;

pub const PLE_HIDDEN: usize = 2048;
pub const PLE_STREAMS: usize = 4;
pub const PLE_FLAT: usize = PLE_HIDDEN * PLE_STREAMS;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_EMBED_DIM: usize = PLE_HEADS * PLE_HEAD_DIM;
pub const PLE_CONTEXT_LEN: usize = 2;
pub const PLE_CONV_KERNEL: usize = 4;
pub const PLE_CONV_DILATION: usize = 3;
pub const PLE_CONV_STATE_LEN: usize = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION;
pub const PLE_EOS_ID: i64 = 248044;

/// Checkpoint-provided constants for the two n-gram orders (eight heads each).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NGramConstants {
    pub layer_multipliers: Vec<i64>,
    pub ngram_heads_vocab_sizes: Vec<i64>,
    pub ngram_heads_offsets: Vec<i64>,
}

impl NGramConstants {
    pub fn validate(&self) -> Result<()> {
        if self.layer_multipliers.len() != 3 {
            bail!(
                "PLE layer_multipliers must have length 3, got {}",
                self.layer_multipliers.len()
            );
        }
        if self.ngram_heads_vocab_sizes.len() != PLE_HEADS
            || self.ngram_heads_offsets.len() != PLE_HEADS
        {
            bail!(
                "PLE n-gram sizes/offsets must both have length {PLE_HEADS}, got {}/{}",
                self.ngram_heads_vocab_sizes.len(),
                self.ngram_heads_offsets.len()
            );
        }
        if self.ngram_heads_vocab_sizes.iter().any(|&size| size <= 0) {
            bail!("PLE n-gram vocabulary sizes must be positive");
        }
        if self.ngram_heads_offsets.iter().any(|&offset| offset < 0) {
            bail!("PLE n-gram offsets must be non-negative");
        }
        Ok(())
    }

    /// Compute exact sidecar rows and the next two-token history.
    ///
    /// Multiplication deliberately wraps in i64 and modulo is Euclidean, matching
    /// NumPy/MLX signed 64-bit arithmetic rather than Rust's signed `%` for negatives.
    pub fn rows(&self, ids: &[u32], previous: [i64; PLE_CONTEXT_LEN]) -> Result<NGramRows> {
        self.validate()?;
        if ids.is_empty() {
            bail!("PLE n-gram rows require at least one token");
        }
        let sequence = ids.len();
        let history_len = PLE_CONTEXT_LEN + sequence;
        let mut history = Vec::with_capacity(history_len);
        history.extend_from_slice(&previous);
        history.extend(ids.iter().map(|&id| i64::from(id)));

        let mut shifted = vec![vec![PLE_EOS_ID; history_len]; 3];
        shifted[0].clone_from(&history);
        for shift in 1..=PLE_CONTEXT_LEN {
            for position in 0..history_len {
                // Only EOS positions strictly before `position` terminate its segment.
                let segment_start = history[..position]
                    .iter()
                    .rposition(|&id| id == PLE_EOS_ID)
                    .map_or(0, |eos_position| eos_position + 1);
                let position_in_segment = position - segment_start;
                if position >= shift && position_in_segment >= shift {
                    shifted[shift][position] = history[position - shift];
                }
            }
        }

        let mut rows = vec![0i64; sequence * PLE_HEADS];
        for token in 0..sequence {
            let position = PLE_CONTEXT_LEN + token;
            for ngram in 2..=3usize {
                let mut mixed = shifted[0][position].wrapping_mul(self.layer_multipliers[0]);
                for part in 1..ngram {
                    mixed ^= shifted[part][position].wrapping_mul(self.layer_multipliers[part]);
                }
                let head_start = (ngram - 2) * 8;
                for head in head_start..head_start + 8 {
                    let row = mixed.rem_euclid(self.ngram_heads_vocab_sizes[head]);
                    rows[token * PLE_HEADS + head] = row + self.ngram_heads_offsets[head];
                }
            }
        }
        let next_history = [history[history_len - 2], history[history_len - 1]];
        Ok(NGramRows { rows, next_history })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NGramRows {
    pub rows: Vec<i64>,
    pub next_history: [i64; PLE_CONTEXT_LEN],
}

/// Borrowed mmap views over the 12.8 GB quantized n-gram sidecar.
/// Only requested 64-byte weight rows and 8-byte scale/bias rows are touched.
pub struct NGramSidecar<'a> {
    weight: &'a [u8],
    scales: &'a [u8],
    biases: &'a [u8],
    rows: usize,
}

impl<'a> NGramSidecar<'a> {
    fn load(pack: &'a Pack) -> Result<Self> {
        let (weight_meta, weight) = tensor(pack, "ngram.weight")?;
        let (scales_meta, scales) = tensor(pack, "ngram.scales")?;
        let (biases_meta, biases) = tensor(pack, "ngram.biases")?;
        if weight_meta.dtype != DType::U32
            || scales_meta.dtype != DType::BF16
            || biases_meta.dtype != DType::BF16
        {
            bail!(
                "PLE sidecar dtypes must be U32/BF16/BF16, got {:?}/{:?}/{:?}",
                weight_meta.dtype,
                scales_meta.dtype,
                biases_meta.dtype
            );
        }
        if weight_meta.shape.len() != 2
            || weight_meta.shape[1] != 16
            || scales_meta.shape.len() != 2
            || scales_meta.shape[1] != 4
            || biases_meta.shape != scales_meta.shape
            || scales_meta.shape[0] != weight_meta.shape[0]
        {
            bail!(
                "invalid PLE sidecar shapes: weight {:?}, scales {:?}, biases {:?}",
                weight_meta.shape,
                scales_meta.shape,
                biases_meta.shape
            );
        }
        Ok(Self {
            weight,
            scales,
            biases,
            rows: weight_meta.shape[0],
        })
    }

    /// Gather and dequantize q4/g32 rows. MLX returns BF16 here, so each
    /// dequantized value is rounded to BF16 to reproduce the dump exactly.
    pub fn gather(&self, rows: &[i64]) -> Result<Vec<f32>> {
        self.prefetch(rows);
        let mut output = vec![0.0f32; rows.len() * PLE_HEAD_DIM];
        for (gather_index, &raw_row) in rows.iter().enumerate() {
            // Clamp for dummy/small sidecar (keeps smoke path alive) without allocating.
            let row = if raw_row < 0 || (raw_row as usize) >= self.rows {
                0usize
            } else {
                raw_row as usize
            };
            let weight_start = row * 16 * 4;
            let scale_start = row * 4 * 2;
            let output_start = gather_index * PLE_HEAD_DIM;
            for word_index in 0..16usize {
                let offset = weight_start + word_index * 4;
                let word = u32::from_le_bytes([
                    self.weight[offset],
                    self.weight[offset + 1],
                    self.weight[offset + 2],
                    self.weight[offset + 3],
                ]);
                let group = word_index / 4;
                let scale = bf16_at(self.scales, scale_start + group * 2);
                let bias = bf16_at(self.biases, scale_start + group * 2);
                for lane in 0..8usize {
                    let quantized = ((word >> (lane * 4)) & 0x0f) as f32;
                    output[output_start + word_index * 8 + lane] =
                        round_bf16(quantized * scale + bias);
                }
            }
        }
        Ok(output)
    }

    /// Ask the kernel to start reading every page these rows touch before the
    /// gather faults on them one by one (IDXi).
    ///
    /// The 12.8 GB sidecar rarely fits the page cache next to the model, so a
    /// decode token's 16 rows (×3 tensors) are mostly cold pages. Touching them
    /// serially costs one SSD read each (~0.2 ms × 48 measured); issuing
    /// `MADV_WILLNEED` for all of them first lets the reads overlap. Purely
    /// advisory: values read afterwards are the same bytes. Out-of-range rows
    /// are skipped (the caller validates them).
    pub fn prefetch(&self, rows: &[i64]) {
        if !prefetch_enabled() {
            return;
        }
        for &row in rows {
            if row < 0 || row as usize >= self.rows {
                continue;
            }
            let row = row as usize;
            willneed(&self.weight[row * 64..row * 64 + 64]);
            willneed(&self.scales[row * 8..row * 8 + 8]);
            willneed(&self.biases[row * 8..row * 8 + 8]);
        }
    }
}

/// `LLMH_PLE_PREFETCH=0` disables the sidecar prefetch (A/B kill switch).
fn prefetch_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| !matches!(std::env::var("LLMH_PLE_PREFETCH").as_deref(), Ok("0")))
}

#[cfg(unix)]
fn willneed(bytes: &[u8]) {
    const MADV_WILLNEED: i32 = 3;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        fn getpagesize() -> i32;
    }
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: getpagesize has no preconditions.
    let page = *PAGE.get_or_init(|| unsafe { getpagesize() }.max(4096) as usize);
    let start = bytes.as_ptr() as usize;
    let aligned = start & !(page - 1);
    let len = start + bytes.len() - aligned;
    // SAFETY: the range covers pages of a live read-only mapping (or heap
    // memory in tests); MADV_WILLNEED is advisory and never changes contents.
    // Failures are ignored on purpose: the gather simply faults as before.
    // SAFETY: invariants upheld by caller; see surrounding context.
    unsafe {
        madvise(aligned as *mut std::ffi::c_void, len, MADV_WILLNEED);
    }
}

#[cfg(not(unix))]
fn willneed(_bytes: &[u8]) {}

pub struct PleWeights<'a> {
    key_proj: DenseBf16<'a>,
    value_proj: DenseBf16<'a>,
    key_proj_emu: DenseMat<'a>,
    value_proj_emu: DenseMat<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv_weight: Vec<f32>,
    pub constants: NGramConstants,
    sidecar: NGramSidecar<'a>,
}

impl<'a> PleWeights<'a> {
    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.ple");
        let key_proj = DenseBf16::new(pack, &format!("{base}.key_proj"))?;
        let value_proj = DenseBf16::new(pack, &format!("{base}.value_proj"))?;
        let key_proj_emu = DenseMat::from_pack(pack, &format!("{base}.key_proj"))?;
        let value_proj_emu = DenseMat::from_pack(pack, &format!("{base}.value_proj"))?;
        if (key_proj.out_features(), key_proj.in_features()) != (PLE_FLAT, PLE_EMBED_DIM) {
            bail!(
                "PLE key_proj must be [{PLE_FLAT},{PLE_EMBED_DIM}], got [{},{}]",
                key_proj.out_features(),
                key_proj.in_features()
            );
        }
        if (value_proj.out_features(), value_proj.in_features()) != (PLE_HIDDEN, PLE_EMBED_DIM) {
            bail!(
                "PLE value_proj must be [{PLE_HIDDEN},{PLE_EMBED_DIM}], got [{},{}]",
                value_proj.out_features(),
                value_proj.in_features()
            );
        }
        let norm_key = bf16_vector(pack, &format!("{base}.norm_key.weight"), PLE_FLAT)?;
        let norm_query = bf16_vector(pack, &format!("{base}.norm_query.weight"), PLE_FLAT)?;
        let norm_conv = bf16_vector(pack, &format!("{base}.norm_conv.weight"), PLE_FLAT)?;
        let conv_weight = bf16_tensor(
            pack,
            &format!("{base}.conv_weight"),
            &[PLE_FLAT, PLE_CONV_KERNEL, 1],
        )?;
        let embedding_base = format!("{base}.ple_embedding");
        let constants = NGramConstants {
            layer_multipliers: i64_vector(pack, &format!("{embedding_base}.layer_multipliers"), 3)?,
            ngram_heads_vocab_sizes: i64_vector(
                pack,
                &format!("{embedding_base}.ngram_heads_vocab_sizes"),
                PLE_HEADS,
            )?,
            ngram_heads_offsets: i64_vector(
                pack,
                &format!("{embedding_base}.ngram_heads_offsets"),
                PLE_HEADS,
            )?,
        };
        constants.validate()?;
        let sidecar = NGramSidecar::load(pack)?;
        Ok(Self {
            key_proj,
            value_proj,
            key_proj_emu,
            value_proj_emu,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            constants,
            sidecar,
        })
    }

    pub fn embedding(&self, ids: &[u32], previous: [i64; PLE_CONTEXT_LEN]) -> Result<PleEmbedding> {
        let ngram = self.constants.rows(ids, previous)?;
        let values = self.sidecar.gather(&ngram.rows)?;
        Ok(PleEmbedding {
            rows: ngram.rows,
            next_history: ngram.next_history,
            values,
        })
    }

    /// Start reading the sidecar pages `embedding(ids, previous)` will touch.
    /// Advisory only (IDXi): no output, no state.
    pub fn prefetch(&self, ids: &[u32], previous: [i64; PLE_CONTEXT_LEN]) {
        if let Ok(ngram) = self.constants.rows(ids, previous) {
            self.sidecar.prefetch(&ngram.rows);
        }
    }

    fn forward_embedding(
        &self,
        hidden: &[f32],
        embedding: &[f32],
        rows: usize,
        conv_state: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if rows == 0 {
            bail!("PLE forward requires at least one token");
        }
        if hidden.len() != rows * PLE_FLAT {
            bail!(
                "PLE hidden length mismatch: got {}, expected {}",
                hidden.len(),
                rows * PLE_FLAT
            );
        }
        if embedding.len() != rows * PLE_EMBED_DIM {
            bail!(
                "PLE embedding length mismatch: got {}, expected {}",
                embedding.len(),
                rows * PLE_EMBED_DIM
            );
        }
        if conv_state.len() != PLE_CONV_STATE_LEN * PLE_FLAT {
            bail!(
                "PLE conv state length mismatch: got {}, expected {}",
                conv_state.len(),
                PLE_CONV_STATE_LEN * PLE_FLAT
            );
        }

        let key = self.key_proj.forward(embedding, rows);
        let value = self.value_proj.forward(embedding, rows);
        let mut gated = vec![0.0f32; rows * PLE_FLAT];
        let mut normed_gated = vec![0.0f32; rows * PLE_FLAT];
        for token in 0..rows {
            let flat_start = token * PLE_FLAT;
            let flat_end = flat_start + PLE_FLAT;
            let key_normed =
                grouped_rmsnorm(&key[flat_start..flat_end], &self.norm_key, PLE_HIDDEN, 1e-6);
            let query_normed = grouped_rmsnorm(
                &hidden[flat_start..flat_end],
                &self.norm_query,
                PLE_HIDDEN,
                1e-6,
            );
            let token_gated = &mut gated[flat_start..flat_end];
            for stream in 0..PLE_STREAMS {
                let stream_start = stream * PLE_HIDDEN;
                let stream_end = stream_start + PLE_HIDDEN;
                let dot = key_normed[stream_start..stream_end]
                    .iter()
                    .zip(&query_normed[stream_start..stream_end])
                    .map(|(&key, &query)| key * query)
                    .sum::<f32>();
                let gate = dot / (PLE_HIDDEN as f32).sqrt();
                let gate = gate.abs().max(1e-6).sqrt() * gate.signum();
                let sigmoid = 1.0 / (1.0 + (-gate).exp());
                for column in 0..PLE_HIDDEN {
                    token_gated[stream_start + column] =
                        value[token * PLE_HIDDEN + column] * sigmoid;
                }
            }
            normed_gated[flat_start..flat_end].copy_from_slice(&grouped_rmsnorm(
                token_gated,
                &self.norm_conv,
                PLE_HIDDEN,
                1e-6,
            ));
        }

        let window_rows = PLE_CONV_STATE_LEN + rows;
        let mut window = vec![0.0f32; window_rows * PLE_FLAT];
        window[..PLE_CONV_STATE_LEN * PLE_FLAT].copy_from_slice(conv_state);
        window[PLE_CONV_STATE_LEN * PLE_FLAT..].copy_from_slice(&normed_gated);
        let next_conv_state = window[(window_rows - PLE_CONV_STATE_LEN) * PLE_FLAT..].to_vec();
        let mut output = gated;
        for token in 0..rows {
            for channel in 0..PLE_FLAT {
                let mut convolution = 0.0f32;
                for kernel in 0..PLE_CONV_KERNEL {
                    convolution += window
                        [(token + kernel * PLE_CONV_DILATION) * PLE_FLAT + channel]
                        * self.conv_weight[channel * PLE_CONV_KERNEL + kernel];
                }
                let convolution = convolution / (1.0 + (-convolution).exp());
                output[token * PLE_FLAT + channel] += convolution;
            }
        }
        Ok((output, next_conv_state))
    }
}

impl<'a> PleWeights<'a> {
    /// `PLELayer.__call__` with the MLX 0.32.2 BF16 kernel arithmetic
    /// (`Bf16Emu`), validated stage by stage in `tests/bf16emu_ple_stages.rs`.
    /// Returns `(output, next_conv_state)`.
    pub fn forward_embedding_bf16emu(
        &self,
        hidden: &[f32],
        embedding: &[f32],
        rows: usize,
        conv_state: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if rows == 0
            || hidden.len() != rows * PLE_FLAT
            || embedding.len() != rows * PLE_EMBED_DIM
            || conv_state.len() != PLE_CONV_STATE_LEN * PLE_FLAT
        {
            bail!("PLE Bf16Emu forward: inconsistent shapes for {rows} rows");
        }
        let key_proj = dense::matmul(&self.key_proj_emu, embedding, rows);
        let value = dense::matmul(&self.value_proj_emu, embedding, rows);
        let divisor = round_bf16((PLE_HIDDEN as f64).sqrt() as f32);
        let floor = round_bf16(1e-6);
        let mut gated = vec![0.0f32; rows * PLE_FLAT];
        let mut normed_gated = Vec::with_capacity(rows * PLE_FLAT);
        for token in 0..rows {
            let flat = token * PLE_FLAT..(token + 1) * PLE_FLAT;
            let key =
                emu::grouped_rms_norm(&key_proj[flat.clone()], &self.norm_key, PLE_HIDDEN, 1e-6);
            let query =
                emu::grouped_rms_norm(&hidden[flat.clone()], &self.norm_query, PLE_HIDDEN, 1e-6);
            for stream in 0..PLE_STREAMS {
                let range = stream * PLE_HIDDEN..(stream + 1) * PLE_HIDDEN;
                let products: Vec<f32> = key[range.clone()]
                    .iter()
                    .zip(&query[range.clone()])
                    .map(|(&k, &q)| round_bf16(k * q))
                    .collect();
                let sum = emu::sum_bf16_row_reduce(&products);
                let gate = round_bf16(sum / divisor);
                let magnitude = round_bf16(gate.abs().max(floor).sqrt());
                let sign = if gate > 0.0 {
                    1.0
                } else if gate < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = round_bf16(magnitude * sign);
                let sigmoid = emu::sigmoid_bf16(gate);
                for column in 0..PLE_HIDDEN {
                    gated[token * PLE_FLAT + stream * PLE_HIDDEN + column] =
                        round_bf16(value[token * PLE_HIDDEN + column] * sigmoid);
                }
            }
            normed_gated.extend(emu::grouped_rms_norm(
                &gated[flat],
                &self.norm_conv,
                PLE_HIDDEN,
                1e-6,
            ));
        }
        let window_rows = PLE_CONV_STATE_LEN + rows;
        let mut window = vec![0.0f32; window_rows * PLE_FLAT];
        window[..PLE_CONV_STATE_LEN * PLE_FLAT].copy_from_slice(conv_state);
        window[PLE_CONV_STATE_LEN * PLE_FLAT..].copy_from_slice(&normed_gated);
        let next_conv_state = window[(window_rows - PLE_CONV_STATE_LEN) * PLE_FLAT..].to_vec();
        let mut output = gated;
        for token in 0..rows {
            for channel in 0..PLE_FLAT {
                // Dilated depthwise conv (implicit GEMM): f32 over the taps,
                // one BF16 store, then the compiled `nn.silu`.
                let mut acc = 0.0f32;
                for tap in 0..PLE_CONV_KERNEL {
                    acc += window[(token + tap * PLE_CONV_DILATION) * PLE_FLAT + channel]
                        * self.conv_weight[channel * PLE_CONV_KERNEL + tap];
                }
                let activated = emu::silu_bf16(round_bf16(acc));
                let index = token * PLE_FLAT + channel;
                output[index] = round_bf16(output[index] + activated);
            }
        }
        Ok((output, next_conv_state))
    }
}

#[derive(Debug, Clone)]
pub struct PleState {
    pub conv: Vec<f32>,
    pub history: [i64; PLE_CONTEXT_LEN],
}

impl Default for PleState {
    fn default() -> Self {
        Self {
            conv: vec![0.0; PLE_CONV_STATE_LEN * PLE_FLAT],
            history: [PLE_EOS_ID; PLE_CONTEXT_LEN],
        }
    }
}

impl PleState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug, Clone)]
pub struct PleEmbedding {
    pub rows: Vec<i64>,
    pub next_history: [i64; PLE_CONTEXT_LEN],
    pub values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct PleOutput {
    pub rows: Vec<i64>,
    pub embedding: Vec<f32>,
    pub output: Vec<f32>,
}

pub struct PleLayer<'a> {
    pub weights: PleWeights<'a>,
    pub state: PleState,
    precision: Precision,
}

impl<'a> PleLayer<'a> {
    pub fn new(weights: PleWeights<'a>) -> Self {
        Self {
            weights,
            state: PleState::default(),
            precision: Precision::F32,
        }
    }

    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        Ok(Self::new(PleWeights::load(pack, layer)?))
    }

    /// Load with an explicit arithmetic precision (`Bf16Emu` follows the
    /// MLX kernels; `F32` keeps the float implementation).
    pub fn load_with_precision(pack: &'a Pack, layer: usize, precision: Precision) -> Result<Self> {
        let mut layer = Self::load(pack, layer)?;
        layer.precision = precision;
        Ok(layer)
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    pub fn forward(&mut self, hidden: &[f32], ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.forward_with_intermediates(hidden, ids)?.output)
    }

    /// Stateful PLE forward. The returned `output` is added to `hidden` by the
    /// decoder before its attention hyper-connection read.
    pub fn forward_with_intermediates(&mut self, hidden: &[f32], ids: &[u32]) -> Result<PleOutput> {
        let embedding = self.weights.embedding(ids, self.state.history)?;
        let (output, next_conv) = match self.precision {
            Precision::F32 => self.weights.forward_embedding(
                hidden,
                &embedding.values,
                ids.len(),
                &self.state.conv,
            )?,
            Precision::Bf16Emu => self.weights.forward_embedding_bf16emu(
                hidden,
                &embedding.values,
                ids.len(),
                &self.state.conv,
            )?,
        };
        self.state.history = embedding.next_history;
        self.state.conv = next_conv;
        Ok(PleOutput {
            rows: embedding.rows,
            embedding: embedding.values,
            output,
        })
    }
}

fn tensor<'a>(pack: &'a Pack, name: &str) -> Result<(&'a TensorMeta, &'a [u8])> {
    let (file, meta) = pack
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let bytes = file.view_bytes(name)?;
    Ok((meta, bytes))
}

fn bf16_vector(pack: &Pack, name: &str, expected: usize) -> Result<Vec<f32>> {
    bf16_tensor(pack, name, &[expected])
}

fn bf16_tensor(pack: &Pack, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let (meta, bytes) = tensor(pack, name)?;
    let shape_ok = meta.shape == expected_shape
        || (meta.shape.len() == expected_shape.len()
            && meta.shape.iter().product::<usize>() == expected_shape.iter().product::<usize>());
    if meta.dtype != DType::BF16 || !shape_ok {
        bail!(
            "{name} must be BF16 with shape {expected_shape:?}, got {:?} {:?}",
            meta.dtype,
            meta.shape
        );
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32())
        .collect())
}

fn i64_vector(pack: &Pack, name: &str, expected: usize) -> Result<Vec<i64>> {
    let (meta, bytes) = tensor(pack, name)?;
    if meta.dtype != DType::I64 || meta.shape != [expected] {
        bail!(
            "{name} must be I64 with shape [{expected}], got {:?} {:?}",
            meta.dtype,
            meta.shape
        );
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect())
}

fn bf16_at(bytes: &[u8], offset: usize) -> f32 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}
