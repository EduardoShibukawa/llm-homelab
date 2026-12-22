use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use loader::{DType, Pack};

use crate::config::ModelConfig;
use crate::decoder::{DecoderLayer, LayerState, tile_embed};
use crate::gdn::GDN_HIDDEN;
use crate::ple::PleState;
use crate::precision::{Precision, round_bf16, rp};
use crate::top_head::{lm_head_with_precision, top_mixer_with_precision};

pub const NUM_LAYERS: usize = 40;
pub const MAX_CONTEXT: usize = 2048;
const EMBED_BASE: &str = "language_model.model.embed_tokens";

/// Errors which callers can match without parsing an `anyhow` message.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("prefill requires at least one token")]
    EmptyPrefill,
    #[error("token id {id} is outside model vocabulary {vocab_size}")]
    TokenOutOfVocabulary { id: u32, vocab_size: usize },
    #[error("{operation} would reach {new_len} tokens, above maximum context {max_context}")]
    ContextOverflow {
        operation: &'static str,
        new_len: usize,
        max_context: usize,
    },
    #[error("decode requires a prior prefill or reset followed by prefill")]
    DecodeWithoutPrefill,
}

/// Complete Qwen4 model with persistent decoder weights and per-layer state.
/// Quantized weights remain borrowed from the pack's stable `Arc` allocation;
/// no large f32 weight tensor is materialized.
pub struct Qwen4Model {
    // These layers borrow `pack`. The Arc allocation never moves, and `Drop`
    // clears layers/states before releasing the final Arc strong reference.
    layers: Vec<DecoderLayer<'static>>,
    states: Vec<LayerState>,
    pack: Arc<Pack>,
    precision: Precision,
    vocab_size: usize,
    history: Vec<u32>,
}

impl Qwen4Model {
    /// Open the real pack with reference-compatible BF16 emulation.
    pub fn open(pack: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_precision(pack, Precision::Bf16Emu)
    }

    /// Open the pack with an explicit arithmetic precision mode.
    pub fn open_with_precision(pack: impl AsRef<Path>, precision: Precision) -> Result<Self> {
        let pack = Arc::new(Pack::open(pack)?);
        let config_path = pack.root.join("config.json");
        let config = ModelConfig::from_file(&config_path)
            .with_context(|| format!("read model config {}", config_path.display()))?;
        let text = config
            .text_config()
            .context("model config is missing text_config")?;
        ensure!(
            text.num_hidden_layers == NUM_LAYERS,
            "Qwen4Model requires {NUM_LAYERS} decoder layers, got {}",
            text.num_hidden_layers
        );
        ensure!(
            text.hidden_size == GDN_HIDDEN,
            "Qwen4Model requires hidden size {GDN_HIDDEN}, got {}",
            text.hidden_size
        );
        ensure!(
            text.layer_types.len() == NUM_LAYERS,
            "Qwen4Model requires {NUM_LAYERS} layer types, got {}",
            text.layer_types.len()
        );
        ensure!(text.vocab_size > 0, "model vocabulary must be non-empty");
        // SAFETY: `Arc::as_ptr` points to a stable heap allocation. The model
        // owns the only strong reference for at least as long as every layer,
        // and its `Drop` implementation destroys all borrowed layers before
        // the Arc is released. No method exposes a longer-lived pack borrow.
        let pack_ref: &'static Pack = unsafe { &*Arc::as_ptr(&pack) };
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for layer in 0..NUM_LAYERS {
            layers.push(
                DecoderLayer::load_with_text_config(pack_ref, layer, precision, text)
                    .with_context(|| format!("load decoder layer {layer}"))?,
            );
        }
        let states = layers
            .iter()
            .map(DecoderLayer::initial_state)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            states,
            pack,
            precision,
            vocab_size: text.vocab_size,
            history: Vec::new(),
        })
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn vocab(&self) -> usize {
        self.vocab_size
    }

    pub fn max_context(&self) -> usize {
        MAX_CONTEXT
    }

    /// Run embed -> tile(x4) -> 40 decoder layers -> top mixer -> lm_head.
    /// The returned row-major tensor has shape `[ids.len(), vocab_size]`.
    /// Every prefill starts a fresh sequence and resets GDN, PLE and QSA state.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        let logits = self.forward_persistent(ids)?;
        self.history.extend_from_slice(ids);
        Ok(logits)
    }

    /// Append one token and return only the new last-position logits.
    pub fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        validate_decode_id(id, self.history.len(), self.vocab_size)?;
        let logits = self.forward_persistent(&[id])?;
        self.history.push(id);
        Ok(last_logits(&logits, 1, self.vocab_size)?.to_vec())
    }

    /// Clear sequence state without rebuilding or remapping model weights.
    pub fn reset(&mut self) {
        self.history.clear();
        for (layer, state) in self.layers.iter_mut().zip(&mut self.states) {
            layer.reset_state(state);
        }
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn layer_states(&self) -> &[LayerState] {
        &self.states
    }

    pub fn ple_state(&self, layer: usize) -> Option<&PleState> {
        self.layers.get(layer)?.ple_state()
    }

    fn forward_persistent(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let rows = ids.len();
        let current = if self.precision == Precision::F32 && rows > 1 {
            // The F32 engine contract is chunk-invariant cache arithmetic.
            // Running the decoder one token at a time avoids switching QSA
            // between its width-dependent physical MLX kernels. Bf16Emu keeps
            // the reference's batched dispatch (which, like MLX itself, is not
            // required to be chunk-invariant).
            let mut widened = Vec::with_capacity(rows * crate::decoder::DECODER_FLAT_HIDDEN);
            for &id in ids {
                widened.extend(self.forward_decoder_chunk(&[id])?);
            }
            widened
        } else {
            self.forward_decoder_chunk(ids)?
        };
        let mut mixed =
            top_mixer_with_precision(self.pack.as_ref(), &current, rows, self.precision)?;
        // The mixer and quantized head materialize BF16 tensors in MLX. The
        // individual blocks retain their validated arithmetic; these are the
        // tensor boundaries between them.
        rp(&mut mixed, self.precision);
        let mut logits = lm_head_with_precision(self.pack.as_ref(), &mixed, rows, self.precision)?;
        rp(&mut logits, self.precision);
        Ok(logits)
    }

    fn forward_decoder_chunk(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let embedded = embed_tokens(self.pack.as_ref(), ids)?;
        let mut current = tile_embed(&embedded)?;
        for (index, (layer, state)) in self.layers.iter_mut().zip(&mut self.states).enumerate() {
            current = layer
                .forward(&current, ids, state)
                .with_context(|| format!("forward decoder layer {index}"))?;
        }
        Ok(current)
    }
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        // End every `'static` borrow before `pack` can release its mmap owner.
        self.states.clear();
        self.layers.clear();
    }
}

fn last_logits(logits: &[f32], rows: usize, vocab_size: usize) -> Result<&[f32]> {
    let expected = rows
        .checked_mul(vocab_size)
        .context("logits tensor length overflow")?;
    ensure!(
        rows > 0 && logits.len() == expected,
        "logits length {} does not match [{rows}, {vocab_size}]",
        logits.len()
    );
    Ok(&logits[(rows - 1) * vocab_size..rows * vocab_size])
}

fn validate_decode_id(id: u32, history_len: usize, vocab_size: usize) -> Result<()> {
    if history_len == 0 {
        return Err(EngineError::DecodeWithoutPrefill.into());
    }
    if id as usize >= vocab_size {
        return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
    }
    let new_len = history_len
        .checked_add(1)
        .context("context length overflow")?;
    if new_len > MAX_CONTEXT {
        return Err(EngineError::ContextOverflow {
            operation: "decode",
            new_len,
            max_context: MAX_CONTEXT,
        }
        .into());
    }
    Ok(())
}

fn validate_prefill_ids(ids: &[u32], vocab_size: usize) -> Result<()> {
    if ids.is_empty() {
        return Err(EngineError::EmptyPrefill.into());
    }
    if ids.len() > MAX_CONTEXT {
        return Err(EngineError::ContextOverflow {
            operation: "prefill",
            new_len: ids.len(),
            max_context: MAX_CONTEXT,
        }
        .into());
    }
    for &id in ids {
        if id as usize >= vocab_size {
            return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
        }
    }
    Ok(())
}

/// Gather and dequantize rows from the 8-bit/group-64 quantized embedding.
/// `mx.dequantize` returns BF16 because the pack's scales are BF16, so every
/// gathered value is rounded at that physical output boundary in both modes.
pub fn embed_tokens(pack: &Pack, ids: &[u32]) -> Result<Vec<f32>> {
    ensure!(!ids.is_empty(), "embedding input ids must be non-empty");
    let weight_name = format!("{EMBED_BASE}.weight");
    let scales_name = format!("{EMBED_BASE}.scales");
    let biases_name = format!("{EMBED_BASE}.biases");
    let (weight_file, weight_meta) = pack
        .tensor(&weight_name)
        .with_context(|| format!("missing tensor {weight_name}"))?;
    let (scales_file, scales_meta) = pack
        .tensor(&scales_name)
        .with_context(|| format!("missing tensor {scales_name}"))?;
    let (biases_file, biases_meta) = pack
        .tensor(&biases_name)
        .with_context(|| format!("missing tensor {biases_name}"))?;
    ensure!(
        weight_meta.dtype == DType::U32
            && scales_meta.dtype == DType::BF16
            && biases_meta.dtype == DType::BF16,
        "embedding must have U32 weights and BF16 scales/biases, got {:?}/{:?}/{:?}",
        weight_meta.dtype,
        scales_meta.dtype,
        biases_meta.dtype
    );
    ensure!(
        weight_meta.shape.len() == 2
            && scales_meta.shape.len() == 2
            && biases_meta.shape == scales_meta.shape,
        "embedding shape mismatch: weight={:?}, scales={:?}, biases={:?}",
        weight_meta.shape,
        scales_meta.shape,
        biases_meta.shape
    );
    let vocab = weight_meta.shape[0];
    let kpacked = weight_meta.shape[1];
    let groups = scales_meta.shape[1];
    ensure!(
        scales_meta.shape[0] == vocab && groups > 0 && kpacked > 0,
        "embedding rows/groups are inconsistent: weight={weight_meta:?}, scales={scales_meta:?}"
    );
    let total_bits = kpacked
        .checked_mul(32)
        .context("embedding packed bit count overflow")?;
    ensure!(
        total_bits == GDN_HIDDEN * 8,
        "embedding is not 8-bit with hidden {GDN_HIDDEN}: packed shape {:?}",
        weight_meta.shape
    );
    ensure!(
        GDN_HIDDEN % groups == 0,
        "embedding hidden/group geometry mismatch: hidden={GDN_HIDDEN}, groups={groups}"
    );
    let group_size = GDN_HIDDEN / groups;
    ensure!(
        group_size == 64,
        "embedding group size must be 64, inferred {group_size}"
    );
    let weight = weight_file.view_bytes(&weight_name)?;
    let scales = scales_file.view_bytes(&scales_name)?;
    let biases = biases_file.view_bytes(&biases_name)?;
    let row_bytes = kpacked
        .checked_mul(4)
        .context("embedding row byte length overflow")?;
    let scale_row_bytes = groups
        .checked_mul(2)
        .context("embedding scale row byte length overflow")?;
    ensure!(
        weight.len() == vocab * row_bytes
            && scales.len() == vocab * scale_row_bytes
            && biases.len() == vocab * scale_row_bytes,
        "embedding byte lengths do not match tensor shapes"
    );

    let mut output = Vec::with_capacity(ids.len() * GDN_HIDDEN);
    for &id in ids {
        let token = id as usize;
        ensure!(
            token < vocab,
            "token id {id} is outside embedding vocabulary {vocab}"
        );
        let weight_row = &weight[token * row_bytes..(token + 1) * row_bytes];
        let scale_row = &scales[token * scale_row_bytes..(token + 1) * scale_row_bytes];
        let bias_row = &biases[token * scale_row_bytes..(token + 1) * scale_row_bytes];
        for column in 0..GDN_HIDDEN {
            let word_index = column / 4;
            let offset = word_index * 4;
            let word = u32::from_le_bytes([
                weight_row[offset],
                weight_row[offset + 1],
                weight_row[offset + 2],
                weight_row[offset + 3],
            ]);
            let quantized = ((word >> ((column % 4) * 8)) & 0xff) as f32;
            let group = column / group_size;
            let scale = bf16_at(scale_row, group * 2);
            let bias = bf16_at(bias_row, group * 2);
            output.push(round_bf16(quantized * scale + bias));
        }
    }
    Ok(output)
}

fn bf16_at(bytes: &[u8], offset: usize) -> f32 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

/// Run a non-empty decoder layer range over one sequence.
///
/// Each layer receives fresh state, so this entry point is intended for
/// prefill/teacher-forced parity. Incremental decode will reuse a persistent
/// model and its per-layer states in S5b.
pub fn forward_layers(
    pack: &Pack,
    layers: Range<usize>,
    h: &[f32],
    ids: &[u32],
    precision: Precision,
) -> Result<Vec<f32>> {
    let mut trace = forward_layers_impl(pack, layers, h, ids, precision, None, false)?;
    trace
        .pop()
        .context("non-empty decoder layer range produced no output")
}

/// Run a layer range and retain each output in range order. The trace makes
/// free-running per-layer parity checks possible without rerunning prefixes.
pub fn forward_layers_with_trace(
    pack: &Pack,
    layers: Range<usize>,
    h: &[f32],
    ids: &[u32],
    precision: Precision,
) -> Result<Vec<Vec<f32>>> {
    forward_layers_impl(pack, layers, h, ids, precision, None, true)
}

/// Parity-only free-running activation trace with teacher-forced MoE indices.
/// Each routing slice corresponds to one layer in `layers` and has `[S, 8]`
/// flattened indices. Normal model execution uses `forward_layers` instead.
pub fn forward_layers_with_trace_and_routing(
    pack: &Pack,
    layers: Range<usize>,
    h: &[f32],
    ids: &[u32],
    precision: Precision,
    routing: &[&[usize]],
) -> Result<Vec<Vec<f32>>> {
    forward_layers_impl(pack, layers, h, ids, precision, Some(routing), true)
}

fn forward_layers_impl(
    pack: &Pack,
    layers: Range<usize>,
    h: &[f32],
    ids: &[u32],
    precision: Precision,
    routing: Option<&[&[usize]]>,
    retain_trace: bool,
) -> Result<Vec<Vec<f32>>> {
    validate_layer_range(&layers)?;
    let layer_count = layers.end - layers.start;
    if let Some(routing) = routing {
        ensure!(
            routing.len() == layer_count,
            "teacher-forced routing has {} layers, expected {layer_count}",
            routing.len()
        );
    }

    // `config.json` is parsed once per forward instead of once per layer.
    let config_path = pack.root.join("config.json");
    let config = ModelConfig::from_file(&config_path)
        .with_context(|| format!("read model config {}", config_path.display()))?;
    let text = config
        .text_config()
        .context("model config is missing text_config")?;
    let mut current = h.to_vec();
    let mut trace = Vec::with_capacity(layer_count);
    for (offset, layer_index) in layers.enumerate() {
        let mut layer = DecoderLayer::load_with_text_config(pack, layer_index, precision, text)
            .with_context(|| format!("load decoder layer {layer_index}"))?;
        let mut state = layer.initial_state()?;
        current = if let Some(routing) = routing {
            layer.forward_with_moe_indices(&current, ids, &mut state, routing[offset])
        } else {
            layer.forward(&current, ids, &mut state)
        }
        .with_context(|| format!("forward decoder layer {layer_index}"))?;
        if retain_trace {
            trace.push(current.clone());
        }
    }
    if retain_trace {
        Ok(trace)
    } else {
        Ok(vec![current])
    }
}

fn validate_layer_range(layers: &Range<usize>) -> Result<()> {
    ensure!(
        layers.start < layers.end,
        "decoder layer range must be non-empty, got {}..{}",
        layers.start,
        layers.end
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_layer_range_is_rejected() {
        assert!(validate_layer_range(&(0..0)).is_err());
        assert!(validate_layer_range(&(4..4)).is_err());
        #[allow(
            clippy::reversed_empty_ranges,
            reason = "an inverted range is the input under test"
        )]
        let inverted = 4..3;
        assert!(validate_layer_range(&inverted).is_err());
        assert!(validate_layer_range(&(0..5)).is_ok());
    }

    #[test]
    fn prefill_validation_rejects_empty_invalid_and_overlong_inputs() {
        assert!(validate_prefill_ids(&[], 8).is_err());
        assert!(validate_prefill_ids(&[8], 8).is_err());
        assert!(validate_prefill_ids(&[0, 7], 8).is_ok());
        assert!(validate_decode_id(0, 0, 8).is_err());
        assert!(validate_decode_id(8, 1, 8).is_err());
        let overflow = validate_decode_id(0, MAX_CONTEXT, 8).unwrap_err();
        assert!(matches!(
            overflow.downcast_ref::<EngineError>(),
            Some(EngineError::ContextOverflow {
                operation: "decode",
                new_len: 2049,
                max_context: MAX_CONTEXT,
            })
        ));
        assert!(validate_decode_id(0, MAX_CONTEXT - 1, 8).is_ok());
        let overlong = vec![0u32; MAX_CONTEXT + 1];
        let error = validate_prefill_ids(&overlong, 8).unwrap_err();
        assert!(error.to_string().contains("2048"));
        let at_cap = vec![0u32; MAX_CONTEXT];
        assert!(validate_prefill_ids(&at_cap, 8).is_ok());
    }
}
