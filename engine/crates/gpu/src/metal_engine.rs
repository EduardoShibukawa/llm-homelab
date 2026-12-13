//! End-to-end Qwen4 decode on Metal (V-M1).
//!
//! The engine composes the validated V2b/V4b/V5b/V6/V7 blocks. Weights stay
//! in the aligned no-copy pack, recurrent state and activation workspaces are
//! allocated once, and every token is encoded into exactly one command buffer.
//! The only synchronization in production is the final wait required by
//! `LmEngine`, whose API returns logits to the host.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use backend::{MetalContext, PipelineCache, Recorder, RecorderStats};
use loader::Pack;
use model::config::{LayerType, ModelConfig};
use model::decoder::DECODER_FLAT_HIDDEN;
use model::engine_api::LmEngine;
use model::gdn::GDN_HIDDEN;
use model::model40::{EngineError, MAX_CONTEXT, NUM_LAYERS};
use model::moe_block::MOE_GROUP_SIZE;

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_gdn::{BlkGdn, GdnStateGpu, GdnWorkspace};
use crate::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use crate::blk_moe::{MoeBlock, MoeWorkspace, TOP_K};
use crate::blk_ple::PleBlock;
use crate::blk_qsa::{BlkQsa, QsaWorkspace};
use crate::blk_top::{ArgmaxScratch, TopHead, TopOutputs};
use crate::k_elem;
use crate::pack::{GpuPack, GpuTensor};

const EMBED_BASE: &str = "language_model.model.embed_tokens";
const TRUNK_GROUP_SIZE: usize = MOE_GROUP_SIZE;

/// One decoder layer and its persistent attention/PLE state.
enum Attention {
    Gdn { block: BlkGdn, state: GdnStateGpu },
    Qsa(BlkQsa),
}

struct MetalLayer<'a> {
    attn_hc: HcBlock,
    attention: Attention,
    ple: Option<PleBlock<'a>>,
    mlp_hc: HcBlock,
    moe: MoeBlock,
}

impl MetalLayer<'_> {
    fn reset(&mut self) {
        if let Some(ple) = self.ple.as_mut() {
            ple.reset();
        }
        match &mut self.attention {
            Attention::Gdn { state, .. } => state.reset(),
            Attention::Qsa(block) => block.reset(),
        }
    }
}

/// Complete Metal language-model engine.
///
/// The `'static` PLE borrow follows the same ownership pattern as
/// `model::model40::Qwen4Model`: `cpu_pack` is an `Arc` allocation whose address
/// never changes, and `Drop` destroys every borrower before releasing it.
// MTL objects are moved, never shared: every operation requires `&mut self`
// and each command buffer is complete before the engine can be used again.
// This is the threading contract required by `LmEngine: Send`.
unsafe impl Send for MetalEngine {}

pub struct MetalEngine {
    // Borrowed layers must be dropped before `cpu_pack` (see `Drop`).
    layers: Vec<MetalLayer<'static>>,
    #[allow(dead_code)]
    cpu_pack: Arc<Pack>,
    #[allow(dead_code)]
    gpu_pack: GpuPack,
    ctx: MetalContext,
    pipelines: PipelineCache,
    #[allow(dead_code)]
    pack_path: PathBuf,

    // Persistent activation/state arena. `scratch_arena` is rewound per token
    // and is used only by PLE's dynamically returned activation views.
    #[allow(dead_code)]
    arena: Arena,
    scratch_arena: Arena,
    token: BufView,
    embedded: BufView,
    hyper: BufView,
    block_out: BufView,
    hc_workspace: HcWorkspace,
    hc_outputs: HcOutputs,
    gdn_workspace: GdnWorkspace,
    qsa_workspace: QsaWorkspace,
    moe_workspace: MoeWorkspace,

    embed_weight: GpuTensor,
    embed_scales: GpuTensor,
    embed_biases: GpuTensor,
    top: TopHead,
    top_outputs: TopOutputs,
    argmax: ArgmaxScratch,

    vocab_size: usize,
    history: Vec<u32>,
    last_stats: RecorderStats,
    last_gpu_seconds: Option<f64>,
}

impl MetalEngine {
    /// Open the aligned pack and preallocate all decode state/workspaces.
    pub fn open(pack: impl AsRef<Path>) -> Result<Self> {
        let pack_path = pack.as_ref().to_path_buf();
        let ctx = MetalContext::new().context("create Metal context")?;
        let gpu_pack = GpuPack::open(&ctx, &pack_path)
            .with_context(|| format!("open aligned GPU pack {}", pack_path.display()))?;
        let cpu_pack = Arc::new(
            Pack::open(&pack_path)
                .with_context(|| format!("open CPU pack for PLE {}", pack_path.display()))?,
        );
        let config_path = cpu_pack.root.join("config.json");
        let config = ModelConfig::from_file(&config_path)
            .with_context(|| format!("read model config {}", config_path.display()))?;
        let text = config
            .text_config()
            .context("model config is missing text_config")?;
        validate_config(text)?;

        // SAFETY: the Arc allocation is stable. `Drop` clears `layers` before
        // the Arc is released, and no method exposes this borrowed reference.
        let cpu_pack_ref: &'static Pack = unsafe { &*Arc::as_ptr(&cpu_pack) };
        let mut arena = Arena::new(&ctx.device);
        let scratch_arena = Arena::new(&ctx.device);
        let token = arena.alloc(1, ElementType::U32)?;
        let embedded = arena.alloc_f32(GDN_HIDDEN)?;
        let hyper = arena.alloc_f32(DECODER_FLAT_HIDDEN)?;
        let block_out = arena.alloc_f32(GDN_HIDDEN)?;
        let hc_workspace = HcWorkspace::new(&mut arena, 1, GDN_HIDDEN, 4, 256)?;
        let hc_outputs = HcOutputs::new(&mut arena, 1, GDN_HIDDEN, 4)?;
        let gdn_workspace = GdnWorkspace::new(&mut arena, 1)?;
        let qsa_workspace = QsaWorkspace::new(&mut arena, 1)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for layer in 0..NUM_LAYERS {
            let base = format!("language_model.model.layers.{layer}");
            let attn_hc = HcBlock::open(&gpu_pack, &format!("{base}.attn_hyper_connection"), true)
                .with_context(|| format!("open layer {layer} attention HC"))?;
            let mlp_hc = HcBlock::open(&gpu_pack, &format!("{base}.mlp_hyper_connection"), true)
                .with_context(|| format!("open layer {layer} MLP HC"))?;
            let moe = MoeBlock::open(&gpu_pack, layer, TRUNK_GROUP_SIZE)
                .with_context(|| format!("open layer {layer} MoE"))?;
            let has_ple = text.ple_layer_ids.contains(&(layer + 1));
            let attention = match &text.layer_types[layer] {
                LayerType::LinearAttention => Attention::Gdn {
                    block: BlkGdn::open(&gpu_pack, layer)
                        .with_context(|| format!("open layer {layer} GDN"))?,
                    state: GdnStateGpu::new(&mut arena)?,
                },
                LayerType::FullAttention => {
                    ensure!(!has_ple, "layer {layer} unexpectedly combines QSA and PLE");
                    Attention::Qsa(
                        BlkQsa::open(&ctx, &gpu_pack, layer, MAX_CONTEXT)
                            .with_context(|| format!("open layer {layer} QSA"))?,
                    )
                }
                LayerType::Other(kind) => bail!("layer {layer} has unsupported type {kind}"),
            };
            let ple = if has_ple {
                Some(
                    PleBlock::load(&ctx, &gpu_pack, cpu_pack_ref, layer)
                        .with_context(|| format!("open layer {layer} PLE"))?,
                )
            } else {
                None
            };
            layers.push(MetalLayer {
                attn_hc,
                attention,
                ple,
                mlp_hc,
                moe,
            });
        }

        let first_moe = layers.first().context("model has no decoder layers")?;
        let moe_workspace = first_moe.moe.workspace(&mut arena, TOP_K)?;
        let top = TopHead::open(&gpu_pack).context("open top mixer and lm_head")?;
        ensure!(
            top.vocab() == text.vocab_size,
            "lm_head vocabulary {} differs from config {}",
            top.vocab(),
            text.vocab_size
        );
        let top_outputs = TopOutputs::new(&mut arena, 1, GDN_HIDDEN, top.vocab())?;
        let argmax = ArgmaxScratch::new(&mut arena, 1, top.vocab())?;
        let embed_weight = tensor(&gpu_pack, &format!("{EMBED_BASE}.weight"))?;
        let embed_scales = tensor(&gpu_pack, &format!("{EMBED_BASE}.scales"))?;
        let embed_biases = tensor(&gpu_pack, &format!("{EMBED_BASE}.biases"))?;
        ensure!(
            embed_weight.shape.first().copied() == Some(text.vocab_size),
            "embedding vocabulary differs from config"
        );
        let pipelines = pipeline_cache(&ctx).context("compile combined MetalEngine library")?;

        Ok(Self {
            layers,
            cpu_pack,
            gpu_pack,
            ctx,
            pipelines,
            pack_path,
            arena,
            scratch_arena,
            token,
            embedded,
            hyper,
            block_out,
            hc_workspace,
            hc_outputs,
            gdn_workspace,
            qsa_workspace,
            moe_workspace,
            embed_weight,
            embed_scales,
            embed_biases,
            top,
            top_outputs,
            argmax,
            vocab_size: text.vocab_size,
            history: Vec::new(),
            last_stats: RecorderStats::default(),
            last_gpu_seconds: None,
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab_size
    }

    pub fn max_context(&self) -> usize {
        MAX_CONTEXT
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Host/GPU accounting for the latest token (one command buffer).
    pub fn last_stats(&self) -> RecorderStats {
        self.last_stats
    }

    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.last_gpu_seconds
    }

    /// Inherent prefill retaining logits for every position, used by E2E
    /// parity. The `LmEngine` trait intentionally returns only the last row.
    pub fn prefill_all(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_impl(ids, true)
    }

    /// Run one layer with fresh state and teacher-forced input rows. This is a
    /// parity/diagnostic entry point; normal generation uses `prefill/decode`.
    pub fn teacher_forced_layer(
        &mut self,
        layer_index: usize,
        input: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        self.teacher_forced_layer_impl(layer_index, input, ids)
    }

    /// Continue the state left by `teacher_forced_layer` with one decode row.
    /// Used to compare against the P2+decode MLX dumps in the native M=1 mode.
    pub fn teacher_forced_layer_continue(
        &mut self,
        layer_index: usize,
        input: &[f32],
        id: u32,
    ) -> Result<Vec<f32>> {
        validate_decode_id(id, self.history.len(), self.vocab_size)?;
        self.teacher_forced_layer_impl(layer_index, input, &[id])
    }

    fn teacher_forced_layer_impl(
        &mut self,
        layer_index: usize,
        input: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        ensure!(
            layer_index < self.layers.len(),
            "layer index {layer_index} is out of range"
        );
        ensure!(
            input.len() == ids.len() * DECODER_FLAT_HIDDEN,
            "teacher-forced input has {} values, expected [{}, {DECODER_FLAT_HIDDEN}]",
            input.len(),
            ids.len()
        );
        let mut output = Vec::with_capacity(input.len());
        for (row, &id) in ids.iter().enumerate() {
            let source = &input[row * DECODER_FLAT_HIDDEN..(row + 1) * DECODER_FLAT_HIDDEN];
            self.hyper.as_f32_mut().copy_from_slice(source);
            self.scratch_arena.reset();
            let mut rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
            encode_layer(
                &mut self.layers[layer_index],
                &mut rec,
                &mut self.scratch_arena,
                &self.hyper,
                &self.block_out,
                &self.hc_workspace,
                &self.hc_outputs,
                &self.gdn_workspace,
                &self.qsa_workspace,
                &mut self.moe_workspace,
                id,
            )?;
            rec.commit_and_wait()?;
            self.last_stats = rec.stats();
            self.last_gpu_seconds = rec.gpu_seconds();
            ensure!(
                self.last_stats.command_buffers == 1,
                "layer used more than one command buffer"
            );
            output.extend_from_slice(self.hyper.as_f32());
            self.history.push(id);
        }
        Ok(output)
    }

    fn prefill_impl(&mut self, ids: &[u32], all_logits: bool) -> Result<Vec<f32>> {
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        let mut result = Vec::with_capacity(if all_logits {
            ids.len() * self.vocab_size
        } else {
            self.vocab_size
        });
        for &id in ids {
            let logits = self.forward_token(id)?;
            if all_logits {
                result.extend_from_slice(&logits);
            } else {
                result = logits;
            }
            self.history.push(id);
        }
        Ok(result)
    }

    fn forward_token(&mut self, id: u32) -> Result<Vec<f32>> {
        debug_assert!((id as usize) < self.vocab_size);
        self.scratch_arena.reset();
        self.token.as_bytes_mut()[..4].copy_from_slice(&id.to_le_bytes());
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        k_elem::embed_rows(
            &mut rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &self.token,
            &self.embedded,
            GDN_HIDDEN,
        )?;
        k_elem::tile_embed(&mut rec, &self.embedded, &self.hyper, GDN_HIDDEN, 4)?;

        for layer in &mut self.layers {
            encode_layer(
                layer,
                &mut rec,
                &mut self.scratch_arena,
                &self.hyper,
                &self.block_out,
                &self.hc_workspace,
                &self.hc_outputs,
                &self.gdn_workspace,
                &self.qsa_workspace,
                &mut self.moe_workspace,
                id,
            )?;
        }
        self.top.step(
            &mut rec,
            &self.hyper,
            &self.hc_workspace,
            &self.top_outputs,
            &self.argmax,
            1,
        )?;
        rec.commit_and_wait()?;
        self.last_stats = rec.stats();
        self.last_gpu_seconds = rec.gpu_seconds();
        ensure!(
            self.last_stats.command_buffers == 1,
            "token used {} command buffers instead of one",
            self.last_stats.command_buffers
        );
        Ok(self.top_outputs.logits.as_f32().to_vec())
    }

    /// Clear sequence state while retaining all weights and allocations.
    pub fn reset(&mut self) {
        self.history.clear();
        self.scratch_arena.reset();
        for layer in &mut self.layers {
            layer.reset();
        }
        self.last_stats = RecorderStats::default();
        self.last_gpu_seconds = None;
    }
}

impl LmEngine for MetalEngine {
    fn reset(&mut self) {
        MetalEngine::reset(self);
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_impl(ids, false)
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        validate_decode_id(id, self.history.len(), self.vocab_size)?;
        let logits = self.forward_token(id)?;
        self.history.push(id);
        Ok(logits)
    }

    fn vocab(&self) -> usize {
        self.vocab()
    }

    fn max_context(&self) -> usize {
        self.max_context()
    }
}

impl Drop for MetalEngine {
    fn drop(&mut self) {
        // End every `'static` PLE borrow before `cpu_pack` can release its map.
        self.layers.clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_layer(
    layer: &mut MetalLayer<'_>,
    rec: &mut Recorder<'_>,
    scratch_arena: &mut Arena,
    hyper: &BufView,
    block_out: &BufView,
    hc_workspace: &HcWorkspace,
    hc_outputs: &HcOutputs,
    gdn_workspace: &GdnWorkspace,
    qsa_workspace: &QsaWorkspace,
    moe_workspace: &mut MoeWorkspace,
    id: u32,
) -> Result<()> {
    if let Some(ple) = layer.ple.as_mut() {
        let ple_output = ple.forward(rec, scratch_arena, hyper, &[id])?;
        k_elem::add_rp(rec, hyper, &ple_output.output, hyper)?;
    }
    layer
        .attn_hc
        .read(rec, hyper, hc_workspace, hc_outputs, 1)?;
    match &mut layer.attention {
        Attention::Gdn { block, state } => {
            block.decode(rec, &hc_outputs.mixed, block_out, state, gdn_workspace)?;
        }
        Attention::Qsa(block) => {
            block.forward(rec, &hc_outputs.mixed, block_out, qsa_workspace, 1)?;
        }
    }
    layer
        .attn_hc
        .write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
    layer.mlp_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
    layer
        .moe
        .decode(rec, moe_workspace, &hc_outputs.mixed, block_out)?;
    layer
        .mlp_hc
        .write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
    Ok(())
}

fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("missing tensor {name}"))
}

fn validate_config(text: &model::config::TextConfig) -> Result<()> {
    ensure!(
        text.num_hidden_layers == NUM_LAYERS,
        "expected {NUM_LAYERS} layers"
    );
    ensure!(
        text.hidden_size == GDN_HIDDEN,
        "expected hidden size {GDN_HIDDEN}"
    );
    ensure!(
        text.layer_types.len() == NUM_LAYERS,
        "layer_types length mismatch"
    );
    ensure!(text.hc_count == 4, "MetalEngine requires four HC streams");
    ensure!(
        text.hc_lowrank == 256,
        "MetalEngine requires HC low-rank 256"
    );
    ensure!(text.vocab_size > 0, "vocabulary must be non-empty");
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

/// One MTLLibrary for every kernel used by the engine. The MoE source already
/// performs the required file-scope renames for V1/V2a/V3; the remaining V4a,
/// V4b, V5a/V5b, V6, V7 and V8a helpers have region-specific names.
pub fn kernel_source() -> String {
    let mut source = blk_moe_source();
    for text in [
        crate::k_dense::KERNEL_SOURCE,
        crate::blk_hc::KERNEL_SOURCE,
        crate::k_gdn::KERNEL_SOURCE,
        crate::blk_gdn::REC_KERNEL_SOURCE,
        crate::k_attn::KERNEL_SOURCE,
        crate::k_qmv_wide::KERNEL_SOURCE,
        crate::blk_ple::KERNEL_SOURCE,
        crate::blk_top::KERNEL_SOURCE,
    ] {
        source.push('\n');
        source.push_str(text);
    }
    source
}

fn blk_moe_source() -> String {
    crate::blk_moe::kernel_source()
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_rejects_bad_sequences_without_gpu() {
        assert!(validate_prefill_ids(&[], 16).is_err());
        assert!(validate_prefill_ids(&[16], 16).is_err());
        assert!(validate_prefill_ids(&vec![0; MAX_CONTEXT + 1], 16).is_err());
        assert!(validate_decode_id(0, 0, 16).is_err());
        assert!(validate_decode_id(16, 1, 16).is_err());
        assert!(validate_decode_id(0, MAX_CONTEXT, 16).is_err());
        assert!(validate_decode_id(15, 1, 16).is_ok());
    }

    #[test]
    fn combined_source_has_every_decode_kernel_once() {
        let source = kernel_source();
        for name in [
            k_elem::KERNEL_EMBED_ROWS,
            k_elem::KERNEL_TILE_EMBED,
            crate::blk_hc::KERNEL_WRITE,
            crate::blk_gdn::KERNEL_RECURRENCE,
            crate::k_attn::KERNEL_SDPA_VECTOR,
            crate::blk_ple::KERNEL_CONV1D,
            crate::blk_moe::KERNEL_COMBINE,
            crate::blk_top::KERNEL_ARGMAX_REDUCE,
            crate::k_qmv::KERNEL_FAST_Q8,
        ] {
            assert_eq!(
                source.matches(&format!("kernel void {name}(")).count(),
                1,
                "kernel {name} must occur exactly once"
            );
        }
    }

    #[test]
    fn combined_library_compiles() -> Result<()> {
        let ctx = MetalContext::new()?;
        let cache = pipeline_cache(&ctx)?;
        cache.get(&k_elem::embed_rows_key())?;
        cache.get(&crate::blk_gdn::recurrence_key())?;
        cache.get(&crate::blk_top::argmax_reduce_key())?;
        Ok(())
    }
}
