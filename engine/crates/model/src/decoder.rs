use anyhow::{Context, Result, bail, ensure};
use loader::Pack;

use crate::config::{LayerType, ModelConfig};
use crate::gdn::{GDN_HIDDEN, GdnState, GdnWeights};
use crate::hc::{HcWeights, hc_read, hc_write};
use crate::kvcache::KvCache;
use crate::moe_block::MoeWeights;
use crate::moe_block::{NUM_EXPERTS, TOP_K};
use crate::mtp::{MtpLayer, MTP_GROUP_SIZE};
use crate::ple::PleLayer;
use crate::precision::{Precision, rp};
use crate::qsa::{HEAD_DIM, NUM_KV_HEADS, Qsa};

pub const HC_STREAMS: usize = 4;
pub const DECODER_FLAT_HIDDEN: usize = HC_STREAMS * GDN_HIDDEN;

/// Per-layer mutable attention state. PLE state is owned by `PleLayer` and
/// advances in the same forward call, before the attention state is consumed.
#[derive(Debug, Clone)]
pub enum LayerState {
    Gdn(GdnState),
    Qsa(KvCache),
}

impl LayerState {
    pub fn gdn() -> Self {
        Self::Gdn(GdnState::new())
    }

    pub fn qsa() -> Result<Self> {
        Ok(Self::Qsa(KvCache::new(NUM_KV_HEADS, HEAD_DIM)?))
    }
}

enum AttentionWeights<'a> {
    Gdn(GdnWeights<'a>),
    Qsa(Qsa<'a>),
}

/// One complete decoder layer: optional PLE, attention HC, GDN/QSA, MLP HC,
/// and MoE. Weights and the n-gram sidecar remain borrowed memory maps.
pub struct DecoderLayer<'a> {
    layer: usize,
    precision: Precision,
    attn_hc: HcWeights<'a>,
    attention: AttentionWeights<'a>,
    ple: Option<PleLayer<'a>>,
    mlp_hc: HcWeights<'a>,
    moe: MoeWeights<'a>,
}

impl<'a> DecoderLayer<'a> {
    /// Load a GDN or dense-QSA layer with explicit arithmetic precision.
    pub fn load(pack: &'a Pack, layer: usize, precision: Precision) -> Result<Self> {
        let config_path = pack.root.join("config.json");
        let config = ModelConfig::from_file(&config_path)
            .with_context(|| format!("read decoder config {}", config_path.display()))?;
        let text = config
            .text_config()
            .context("decoder config is missing text_config")?;
        Self::load_with_text_config(pack, layer, precision, text)
    }

    /// Like `load`, with an already parsed `text_config` (avoids re-reading
    /// `config.json` for every layer of a forward).
    pub fn load_with_text_config(
        pack: &'a Pack,
        layer: usize,
        precision: Precision,
        text: &crate::config::TextConfig,
    ) -> Result<Self> {
        let layer_type = text
            .layer_types
            .get(layer)
            .with_context(|| format!("decoder layer {layer} is absent from layer_types"))?;
        // config.json stores PLE layer ids as 1-based; DecoderLayer uses
        // the pack's 0-based tensor indices (raw [2] therefore means layer 1).
        let has_ple = text.ple_layer_ids.iter().any(|&ple| ple == layer + 1);

        let attn_hc = HcWeights::load(pack, layer, "attn")
            .with_context(|| format!("load layer {layer} attention hyper-connection"))?;
        let attention = match layer_type {
            LayerType::LinearAttention => AttentionWeights::Gdn(
                GdnWeights::load_with_precision(pack, layer, precision)
                    .with_context(|| format!("load layer {layer} GDN"))?,
            ),
            LayerType::FullAttention => {
                ensure!(
                    !has_ple,
                    "decoder layer {layer} unexpectedly combines QSA and PLE"
                );
                AttentionWeights::Qsa(
                    Qsa::new(pack, layer).with_context(|| format!("load layer {layer} QSA"))?,
                )
            }
            LayerType::Other(kind) => {
                bail!("decoder layer {layer} has unsupported attention type {kind}")
            }
        };
        let ple = if has_ple {
            Some(
                PleLayer::load_with_precision(pack, layer, precision)
                    .with_context(|| format!("load layer {layer} PLE"))?,
            )
        } else {
            None
        };
        let mlp_hc = HcWeights::load(pack, layer, "mlp")
            .with_context(|| format!("load layer {layer} MLP hyper-connection"))?;
        let moe = MoeWeights::open_with_precision(pack, layer, precision)
            .with_context(|| format!("load layer {layer} MoE"))?;

        let attn_config = attn_hc.config();
        let mlp_config = mlp_hc.config();
        ensure!(
            attn_config.hidden == GDN_HIDDEN
                && attn_config.n_streams == HC_STREAMS
                && attn_config.flat() == DECODER_FLAT_HIDDEN,
            "layer {layer} attention HC geometry mismatch: {:?}",
            attn_config
        );
        ensure!(
            mlp_config.hidden == attn_config.hidden
                && mlp_config.n_streams == attn_config.n_streams,
            "layer {layer} attention/MLP HC geometry mismatch: {:?} vs {:?}",
            attn_config,
            mlp_config
        );

        Ok(Self {
            layer,
            precision,
            attn_hc,
            attention,
            ple,
            mlp_hc,
            moe,
        })
    }

    /// Load a supported layer using the reference-compatible BF16 emulation.
    pub fn open(pack: &'a Pack, layer: usize) -> Result<Self> {
        Self::load(pack, layer, Precision::Bf16Emu)
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Construct the empty attention state appropriate for this layer.
    pub fn initial_state(&self) -> Result<LayerState> {
        match self.attention {
            AttentionWeights::Gdn(_) => Ok(LayerState::gdn()),
            AttentionWeights::Qsa(_) => LayerState::qsa(),
        }
    }

    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub fn ple_state(&self) -> Option<&crate::ple::PleState> {
        self.ple.as_ref().map(|ple| &ple.state)
    }

    /// Reset all mutable state while retaining mmap-backed weights and the
    /// allocations owned by recurrent caches.
    pub fn reset_state(&mut self, state: &mut LayerState) {
        if let Some(ple) = self.ple.as_mut() {
            ple.reset();
        }
        match state {
            LayerState::Gdn(state) => {
                state.conv.fill(0.0);
                state.rec.fill(0.0);
            }
            LayerState::Qsa(cache) => cache.clear(),
        }
    }

    /// Forward `h[S, 8192]`, advancing PLE (when present) and GDN/QSA state.
    pub fn forward(&mut self, h: &[f32], ids: &[u32], state: &mut LayerState) -> Result<Vec<f32>> {
        self.forward_inner(h, ids, state, None)
    }

    /// Parity-only variant that teacher-forces MoE expert indices while still
    /// computing router probabilities and normalized weights from `mixed`.
    /// Production callers should use `forward`.
    pub fn forward_with_moe_indices(
        &mut self,
        h: &[f32],
        ids: &[u32],
        state: &mut LayerState,
        forced_indices: &[usize],
    ) -> Result<Vec<f32>> {
        self.forward_inner(h, ids, state, Some(forced_indices))
    }

    fn forward_inner(
        &mut self,
        h: &[f32],
        ids: &[u32],
        state: &mut LayerState,
        forced_indices: Option<&[usize]>,
    ) -> Result<Vec<f32>> {
        let rows = validate_decoder_input(h, ids)?;
        match (&self.attention, &*state) {
            (AttentionWeights::Gdn(_), LayerState::Gdn(_))
            | (AttentionWeights::Qsa(_), LayerState::Qsa(_)) => {}
            (AttentionWeights::Gdn(_), _) => {
                bail!("decoder layer {} requires GDN state", self.layer)
            }
            (AttentionWeights::Qsa(_), _) => {
                bail!("decoder layer {} requires QSA state", self.layer)
            }
        }

        // All tensors crossing these public block boundaries are BF16 in the
        // reference. In Bf16Emu, rounding the f32 implementation at the same
        // boundaries reproduces those materializations without changing the
        // already validated block implementations.
        let mut hyper = h.to_vec();
        rp(&mut hyper, self.precision);

        // PLE reads the original hidden stream and its output is added before
        // the attention hyper-connection, exactly as in DecoderLayer.__call__.
        if let Some(ple) = self.ple.as_mut() {
            let mut ple_out = ple.forward(&hyper, ids)?;
            rp(&mut ple_out, self.precision);
            for (hidden, ple) in hyper.iter_mut().zip(&ple_out) {
                *hidden += ple;
            }
            rp(&mut hyper, self.precision);
        }

        let (mut mixed, mut inject) = hc_read(&self.attn_hc, &hyper, rows)?;
        rp(&mut mixed, self.precision);
        rp(&mut inject, self.precision);

        let mut block_out = match (&self.attention, state) {
            (AttentionWeights::Gdn(gdn), LayerState::Gdn(state)) => gdn.forward(&mixed, state)?,
            (AttentionWeights::Qsa(qsa), LayerState::Qsa(cache)) => {
                qsa.forward_with_precision(&mixed, rows, cache, self.precision)?
                    .output
            }
            // The state variant was checked before PLE could mutate any state.
            _ => unreachable!("decoder attention/state mismatch was validated above"),
        };
        rp(&mut block_out, self.precision);

        let attn_config = self.attn_hc.config();
        let mut hyper = hc_write(
            &hyper,
            &block_out,
            &inject,
            attn_config.n_streams,
            attn_config.hidden,
        )?;
        rp(&mut hyper, self.precision);

        let (mut mixed, mut inject) = hc_read(&self.mlp_hc, &hyper, rows)?;
        rp(&mut mixed, self.precision);
        rp(&mut inject, self.precision);

        let mut block_out = self.moe_forward_mlx_order(&mixed, rows, forced_indices)?;
        rp(&mut block_out, self.precision);

        let mlp_config = self.mlp_hc.config();
        let mut output = hc_write(
            &hyper,
            &block_out,
            &inject,
            mlp_config.n_streams,
            mlp_config.hidden,
        )?;
        rp(&mut output, self.precision);
        Ok(output)
    }

    fn moe_forward_mlx_order(
        &self,
        mixed: &[f32],
        rows: usize,
        forced_indices: Option<&[usize]>,
    ) -> Result<Vec<f32>> {
        let indices = if let Some(forced) = forced_indices {
            ensure!(
                forced.len() == rows * TOP_K,
                "teacher-forced MoE indices need {TOP_K} entries per row, got {} for {rows} rows",
                forced.len()
            );
            forced.to_vec()
        } else {
            let probabilities = self.moe.router_probs(mixed, rows)?;
            let mut indices = Vec::with_capacity(rows * TOP_K);
            for row in probabilities.chunks_exact(NUM_EXPERTS) {
                indices.extend(mlx_topk_order(row)?);
            }
            indices
        };
        // This public entry point combines the supplied indices with weights
        // normalized from our own router probabilities in Bf16Emu order. The
        // normal forward path never reads reference indices or activations.
        self.moe.forward_forced(mixed, rows, &indices)
    }
}

/// Load the MTP head's single decoder layer (`mtp.layers.0.*`, fatia V13a).
///
/// The head reuses the trunk's `DecoderLayer` wiring — QSA + MoE + both
/// hyper-connections, no PLE — but ships its own tensors in **group-32**
/// quantized projections and experts, while its router and shared expert
/// stay group-64. Positions come from the head's own QSA cache offset
/// (`mtp_position_mode="cache"`), so no token ids are needed.
pub fn load_mtp<'a>(pack: &'a Pack, precision: Precision) -> Result<MtpLayer<'a>> {
    let layer_prefix = "mtp.layers.0";
    let attn_hc = HcWeights::load_with_prefix(pack, layer_prefix, "attn")
        .with_context(|| format!("load {layer_prefix} attention hyper-connection"))?;
    let qsa = Qsa::new_with_prefix(
        pack,
        &format!("{layer_prefix}.self_attn"),
        MTP_GROUP_SIZE,
    )
    .with_context(|| format!("load {layer_prefix} QSA"))?;
    let mlp_hc = HcWeights::load_with_prefix(pack, layer_prefix, "mlp")
        .with_context(|| format!("load {layer_prefix} MLP hyper-connection"))?;
    let moe = MoeWeights::open_with_prefix(
        pack,
        &format!("{layer_prefix}.mlp"),
        MTP_GROUP_SIZE,
        crate::mtp::MTP_DENSE_GROUP_SIZE,
        precision,
    )
    .with_context(|| format!("load {layer_prefix} MoE"))?;
    Ok(MtpLayer::new(precision, attn_hc, qsa, mlp_hc, moe))
}

/// Match `mx.argpartition(probs, kth=-8)[..., -8:]` on the reference backend:
/// ascending `(probability, expert index)`, retaining the last eight entries.
/// Consequently a tie at the top-8 boundary selects the higher expert index,
/// while ties inside the selected slice retain ascending expert-index order.
fn mlx_topk_order(probabilities: &[f32]) -> Result<Vec<usize>> {
    ensure!(
        probabilities.len() == NUM_EXPERTS,
        "router probabilities must have {NUM_EXPERTS} entries, got {}",
        probabilities.len()
    );
    let mut order: Vec<usize> = (0..NUM_EXPERTS).collect();
    order.sort_by(|&left, &right| {
        probabilities[left]
            .total_cmp(&probabilities[right])
            .then_with(|| left.cmp(&right))
    });
    Ok(order[NUM_EXPERTS - TOP_K..].to_vec())
}

/// Replicate each `[S, 2048]` embedding row as `[e, e, e, e]`, matching
/// `mx.tile(embed(ids), (1, 1, hc_count))` at the model input.
pub fn tile_embed(embed: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        !embed.is_empty() && embed.len() % GDN_HIDDEN == 0,
        "embedding length {} is not a non-zero multiple of {GDN_HIDDEN}",
        embed.len()
    );
    let capacity = embed
        .len()
        .checked_mul(HC_STREAMS)
        .context("tiled embedding length overflow")?;
    let mut tiled = Vec::with_capacity(capacity);
    for row in embed.chunks_exact(GDN_HIDDEN) {
        for _ in 0..HC_STREAMS {
            tiled.extend_from_slice(row);
        }
    }
    Ok(tiled)
}

fn validate_decoder_input(h: &[f32], ids: &[u32]) -> Result<usize> {
    ensure!(!ids.is_empty(), "decoder input ids must be non-empty");
    let expected = ids
        .len()
        .checked_mul(DECODER_FLAT_HIDDEN)
        .context("decoder input length overflow")?;
    ensure!(
        h.len() == expected,
        "decoder input has {} values, expected {expected} for [S={}, {DECODER_FLAT_HIDDEN}]",
        h.len(),
        ids.len()
    );
    if h.len() % DECODER_FLAT_HIDDEN != 0 {
        bail!("decoder input is not row-major [S, {DECODER_FLAT_HIDDEN}]");
    }
    Ok(ids.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_embed_repeats_each_row_consecutively() {
        let mut embed = vec![0.0f32; 2 * GDN_HIDDEN];
        embed[0] = 1.0;
        embed[GDN_HIDDEN] = 2.0;
        let tiled = tile_embed(&embed).unwrap();
        assert_eq!(tiled.len(), 2 * DECODER_FLAT_HIDDEN);
        for stream in 0..HC_STREAMS {
            assert_eq!(tiled[stream * GDN_HIDDEN], 1.0);
            assert_eq!(tiled[DECODER_FLAT_HIDDEN + stream * GDN_HIDDEN], 2.0);
        }
        assert!(tile_embed(&[]).is_err());
        assert!(tile_embed(&embed[..embed.len() - 1]).is_err());
    }

    #[test]
    fn decoder_input_validation_checks_rows_and_flat_width() {
        let ids = [9419u32, 11];
        let h = vec![0.0f32; 2 * DECODER_FLAT_HIDDEN];
        assert_eq!(validate_decoder_input(&h, &ids).unwrap(), 2);
        assert!(validate_decoder_input(&h[..h.len() - 1], &ids).is_err());
        assert!(validate_decoder_input(&h, &ids[..1]).is_err());
        assert!(validate_decoder_input(&[], &[]).is_err());
    }

    #[test]
    fn mlx_topk_order_selects_higher_indices_at_a_tied_boundary() {
        let mut probabilities = vec![0.0f32; NUM_EXPERTS];
        for (expert, probability) in probabilities.iter_mut().enumerate() {
            *probability = expert as f32;
        }
        // Experts 248..=255 already are the unambiguous top eight.
        assert_eq!(
            mlx_topk_order(&probabilities).unwrap(),
            (NUM_EXPERTS - TOP_K..NUM_EXPERTS).collect::<Vec<_>>()
        );

        probabilities.fill(0.0);
        for expert in [2, 5, 9, 11, 17, 23, 42, 99, 140, 200, 250] {
            probabilities[expert] = 1.0;
        }
        // Eleven equal maxima: the selected slice contains the highest eight
        // indices in ascending order, not the lowest eight.
        assert_eq!(
            mlx_topk_order(&probabilities).unwrap(),
            vec![11, 17, 23, 42, 99, 140, 200, 250]
        );
        assert!(mlx_topk_order(&probabilities[..NUM_EXPERTS - 1]).is_err());
    }
}
