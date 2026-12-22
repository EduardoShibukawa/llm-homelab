use super::dequant::Linear64;
use super::gdn::{Gdn64, GdnState64};
use super::hc::{self, FLAT, HIDDEN, Hc64, Mixer64, STREAMS};
use super::moe::Moe64;
use super::ple::{Ple64, PleState64};
use super::qsa::{Qsa64, QsaState64};
use crate::config::{LayerType, ModelConfig};
use anyhow::{Context, Result, ensure};
use loader::Pack;
use std::path::Path;
use std::sync::Arc;

pub const LAYERS: usize = 40;
pub const VOCAB: usize = 248320;
const EMBED: &str = "language_model.model.embed_tokens";
const HEAD: &str = "language_model.lm_head";

enum Attention64<'a> {
    Gdn(Gdn64<'a>),
    Qsa(Qsa64<'a>),
}
pub enum LayerState64 {
    Gdn(GdnState64),
    Qsa(QsaState64),
}

struct Layer64<'a> {
    attn_hc: Hc64<'a>,
    attention: Attention64<'a>,
    ple: Option<(Ple64<'a>, PleState64)>,
    mlp_hc: Hc64<'a>,
    moe: Moe64<'a>,
}
impl<'a> Layer64<'a> {
    fn load(pack: &'a Pack, index: usize, text: &crate::config::TextConfig) -> Result<Self> {
        let attn_hc = Hc64::load(pack, index, "attn")?;
        let attention = match text.layer_types.get(index).context("missing layer type")? {
            LayerType::LinearAttention => Attention64::Gdn(Gdn64::load(pack, index)?),
            LayerType::FullAttention => Attention64::Qsa(Qsa64::load(pack, index)?),
            LayerType::Other(kind) => anyhow::bail!("unsupported layer type {kind}"),
        };
        let ple = if text.ple_layer_ids.contains(&(index + 1)) {
            Some((Ple64::load(pack, index)?, PleState64::default()))
        } else {
            None
        };
        let mlp_hc = Hc64::load(pack, index, "mlp")?;
        let moe = Moe64::load(pack, index)?;
        Ok(Self {
            attn_hc,
            attention,
            ple,
            mlp_hc,
            moe,
        })
    }
    fn state(&self) -> LayerState64 {
        match self.attention {
            Attention64::Gdn(_) => LayerState64::Gdn(GdnState64::default()),
            Attention64::Qsa(_) => LayerState64::Qsa(QsaState64::default()),
        }
    }
    fn reset(&mut self, state: &mut LayerState64) {
        if let Some((_, ple)) = &mut self.ple {
            ple.reset();
        }
        match state {
            LayerState64::Gdn(s) => s.reset(),
            LayerState64::Qsa(s) => s.reset(),
        }
    }
    fn forward(&mut self, input: &[f64], id: u32, state: &mut LayerState64) -> Result<Vec<f64>> {
        ensure!(input.len() == FLAT, "decoder input must have {FLAT} values");
        let mut hyper = input.to_vec();
        if let Some((ple, ple_state)) = &mut self.ple {
            let update = ple.forward(&hyper, id, ple_state)?;
            for (h, p) in hyper.iter_mut().zip(update) {
                *h += p;
            }
        }
        let (mixed, inject) = self.attn_hc.read(&hyper)?;
        let block = match (&self.attention, state) {
            (Attention64::Gdn(gdn), LayerState64::Gdn(state)) => gdn.forward(&mixed, state)?,
            (Attention64::Qsa(qsa), LayerState64::Qsa(state)) => qsa.forward(&mixed, state)?,
            _ => anyhow::bail!("decoder attention/state mismatch"),
        };
        hyper = hc::write(&hyper, &block, &inject)?;
        let (mixed, inject) = self.mlp_hc.read(&hyper)?;
        let block = self.moe.forward(&mixed)?;
        hc::write(&hyper, &block, &inject)
    }
}

/// Full f64 oracle. Weights remain mmap-backed and every decode is independent
/// of the f32/Bf16Emu implementations.
pub struct Oracle64Model {
    layers: Vec<Layer64<'static>>,
    states: Vec<LayerState64>,
    embed: Linear64<'static>,
    mixer: Mixer64<'static>,
    head: Linear64<'static>,
    pack: Arc<Pack>,
}
impl Oracle64Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let pack = Arc::new(Pack::open(path)?);
        let config = ModelConfig::from_file(pack.root.join("config.json"))?;
        let text = config.text_config().context("missing text_config")?;
        ensure!(
            text.num_hidden_layers == LAYERS
                && text.vocab_size == VOCAB
                && text.hidden_size == HIDDEN
                && text.layer_types.len() == LAYERS,
            "oracle expects the 40-layer Qwen4 text configuration"
        );
        // SAFETY: Arc's allocation is stable. All borrowing fields are declared
        // before `pack` and are therefore destroyed before the final Arc drop.
        let borrowed: &'static Pack = unsafe { &*Arc::as_ptr(&pack) };
        let embed = Linear64::new(borrowed, EMBED, 64)?;
        ensure!(
            embed.dims() == (VOCAB, HIDDEN, 8),
            "invalid embedding shape"
        );
        let mixer = Mixer64::load(borrowed)?;
        let head = Linear64::new(borrowed, HEAD, 64)?;
        ensure!(head.dims() == (VOCAB, HIDDEN, 8), "invalid lm_head shape");
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            layers.push(
                Layer64::load(borrowed, index, text)
                    .with_context(|| format!("load oracle layer {index}"))?,
            );
        }
        let states = layers.iter().map(Layer64::state).collect();
        Ok(Self {
            layers,
            states,
            embed,
            mixer,
            head,
            pack,
        })
    }
    pub fn reset(&mut self) {
        for (layer, state) in self.layers.iter_mut().zip(&mut self.states) {
            layer.reset(state);
        }
    }
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f64>> {
        ensure!(
            !ids.is_empty() && ids.len() <= 2048,
            "oracle prefill needs 1..=2048 tokens"
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < VOCAB),
            "token id outside vocabulary"
        );
        self.reset();
        let mut logits = Vec::with_capacity(ids.len() * VOCAB);
        for (position, &id) in ids.iter().enumerate() {
            let started = std::time::Instant::now();
            logits.extend(self.forward_token(id)?);
            eprintln!(
                "oracle64 token {}/{} id={} elapsed={:.3}s",
                position + 1,
                ids.len(),
                id,
                started.elapsed().as_secs_f64()
            );
        }
        Ok(logits)
    }
    fn forward_token(&mut self, id: u32) -> Result<Vec<f64>> {
        let embedding = self.embed.row(id as usize)?;
        let mut hyper = Vec::with_capacity(FLAT);
        for _ in 0..STREAMS {
            hyper.extend_from_slice(&embedding);
        }
        for (index, (layer, state)) in self.layers.iter_mut().zip(&mut self.states).enumerate() {
            hyper = layer
                .forward(&hyper, id, state)
                .with_context(|| format!("oracle forward layer {index}"))?;
        }
        let mixed = self.mixer.forward(&hyper)?;
        self.head.forward(&mixed)
    }
    pub fn pack(&self) -> &Pack {
        self.pack.as_ref()
    }
}
impl Drop for Oracle64Model {
    fn drop(&mut self) {
        self.states.clear();
        self.layers.clear();
    }
}
