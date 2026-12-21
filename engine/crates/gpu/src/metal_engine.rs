//! End-to-end Qwen4 decode on Metal (V-M1 + V11a sync/encode).
//!
//! The engine composes the validated V2b/V4b/V5b/V6/V7 blocks. Weights stay
//! in the aligned no-copy pack, recurrent state and activation workspaces are
//! allocated once, and every token is encoded into exactly one command buffer.
//!
//! V11a adds [`plan::DecodePlan`]: at load time, all ~2,052 dispatches are
//! captured once, scheduled into concurrent waves (`MTLDispatchType::Concurrent`
//! with `memoryBarrierWithScope(Buffers)` only across real RAW/WAW/WAR edges),
//! and replayed per token without pipeline-cache lookups, heap allocations, or
//! kernel/arithmetic changes (bit-identical to V9). During `prefill`, a 2-slot
//! double buffer overlaps CPU preparation and encoding of token `n+1` with GPU
//! execution of token `n`.

// plan module is declared at crate root (`crate::plan`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use backend::recorder::InFlightCommandBuffer;
use backend::{MetalContext, PipelineCache, Recorder, RecorderStats};
use loader::Pack;
use model::config::{LayerType, ModelConfig};
use model::decoder::DECODER_FLAT_HIDDEN;
use model::engine_api::LmEngine;
use model::gdn::GDN_HIDDEN;
use model::model40::{EngineError, NUM_LAYERS};
use model::moe_block::MOE_GROUP_SIZE;
use model::ple::PLE_EMBED_DIM;
use objc2::rc::autoreleasepool;

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_gdn::{BlkGdn, GdnStateGpu, GdnWorkspace};
use crate::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use crate::blk_moe::{MoeBlock, MoeWorkspace, TOP_K};
use crate::blk_ple::PleBlock;
use crate::blk_qsa::{BlkQsa, QsaWorkspace};
use crate::blk_top::{ArgmaxScratch, TopHead, TopOutputs};
use crate::k_attn;
use crate::k_elem;
use crate::k_fused::{self, FusionConfig};
use crate::pack::{GpuPack, GpuTensor};

use crate::plan::{DecodePlan, FusionScratch, FusionStats, PlePlanSlot};

const EMBED_BASE: &str = "language_model.model.embed_tokens";
const TRUNK_GROUP_SIZE: usize = MOE_GROUP_SIZE;

/// Encode strategy used by [`MetalEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeMode {
    /// V11a default: pre-resolved `DecodePlan`, `MTLDispatchType::Concurrent`
    /// with minimal DAG memory barriers, `commandBufferWithUnretainedReferences`,
    /// precomputed RoPE tables, and double-buffered `prefill`.
    PlanConcurrent,
    /// Pre-resolved `DecodePlan` replayed on a serial encoder (for A/B analysis).
    PlanSerial,
    /// V9 baseline: dynamic per-block encoding on a serial encoder.
    LegacySerial,
}

/// Static summary of the compiled decode plan (diagnostic/benchmark metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanSummary {
    pub dispatches_1pass: usize,
    pub waves_1pass: usize,
    pub barriers_1pass: usize,
    pub dispatches_2pass: usize,
    pub qsa_layers: usize,
}

pub use crate::plan::{DENSE_CONTEXT, LONG_CONTEXT};

/// IDXm: `LLMH_IDXM_LEGACY_QSA=1` volta o prefill em lote com indexer ao
/// caminho pré-IDXm (`BlkQsa::forward_rows`, projeções do MLX), para A/B.
/// Lido na abertura do motor (decide também o tamanho do scratch do indexer
/// por camada), para que testes de A/B possam abrir os dois no mesmo processo.
pub fn idxm_legacy_qsa_prefill() -> bool {
    crate::config::idxm_legacy_qsa()
}

/// IDXm: linhas do scratch do indexer por camada fora do prefill em lote
/// (decode = 1; o verify usa o próprio scratch).
const INDEXER_STEP_ROWS: usize = 4;

/// IDXm2 (só diagnóstico/A-B): `LLMH_IDXM2_INDEXER_STEP_ROWS=<n>` muda as
/// linhas do scratch do indexer por camada no caminho novo (padrão 4), para
/// isolar o efeito de layout da arena (o legado usa 1024). Lido na abertura.
fn indexer_step_rows() -> usize {
    std::env::var("LLMH_IDXM2_INDEXER_STEP_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| (1..=4096).contains(&n))
        .unwrap_or(INDEXER_STEP_ROWS)
}

pub use crate::plan::{qsa_indexer_enabled, qsa_context_cap};

/// IDXi: host-side stage timers for the server decode path.
///
/// Enabled with `LLMH_HOST_PROF=1`; otherwise every call is a relaxed load of
/// a cached flag. Counters accumulate nanoseconds per stage and are printed
/// (and cleared) by [`host_prof::report`], called by the server per request.
pub use crate::host_prof;

/// Snapshot do estado híbrido usado pelo gate V12 (GDN e cache KV).
#[derive(Debug, Clone)]
pub struct V12StateSnapshot {
    pub layer: usize,
    pub kind: &'static str,
    pub tensors: Vec<Vec<f32>>,
}

/// Snapshot para prefix cache (GDN+QSA len+PLE+history+last_hidden, opcionalmente com KV/indexer).
#[derive(Debug, Clone)]
pub struct PrefixSnapshot {
    pub prompt_len: usize,
    pub history: Vec<u32>,
    pub last_hidden: Vec<f32>,
    pub gdn: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub qsa_lens: Vec<(usize, usize)>,
    pub qsa_kv: Vec<(usize, Vec<u8>)>,
    pub qsa_indexer: Vec<(usize, crate::k_index::IndexerCacheSnapshot)>,
    pub ple: Vec<(usize, Vec<f32>, [i64; model::ple::PLE_CONTEXT_LEN])>,
}

impl PrefixSnapshot {
    /// Estimated heap footprint in bytes.
    pub fn byte_size(&self) -> usize {
        let gdn_bytes: usize = self
            .gdn
            .iter()
            .map(|(_, c, r)| (c.len() + r.len()) * std::mem::size_of::<f32>())
            .sum();
        let ple_bytes: usize = self
            .ple
            .iter()
            .map(|(_, c, h)| c.len() * std::mem::size_of::<f32>() + std::mem::size_of_val(h))
            .sum();
        let kv_bytes: usize = self.qsa_kv.iter().map(|(_, b)| b.len()).sum();
        let idx_bytes: usize = self.qsa_indexer.iter().map(|(_, s)| s.byte_size()).sum();
        gdn_bytes
            + ple_bytes
            + kv_bytes
            + idx_bytes
            + self.last_hidden.len() * std::mem::size_of::<f32>()
            + self.history.len() * std::mem::size_of::<u32>()
    }

    /// True if every QSA layer's KV bytes are stored (safe to restore across divergent prompts).
    pub fn has_full_kv(&self) -> bool {
        self.qsa_lens.is_empty() || self.qsa_kv.len() == self.qsa_lens.len()
    }
}

/// One decoder layer and its persistent attention/PLE state.
enum Attention {
    Gdn { block: BlkGdn, state: GdnStateGpu },
    Qsa(BlkQsa),
}

struct MetalLayer<'a> {
    attn_hc: Option<HcBlock>,
    attention: Attention,
    ple: Option<PleBlock<'a>>,
    mlp_hc: Option<HcBlock>,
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
/// never changes, and `Drop` destroys every borrower (`plan` and `layers`)
/// before releasing it.
// MTL objects are moved, never shared: every operation requires `&mut self`
// and each command buffer is complete before the engine can be used again.
// This is the threading contract required by `LmEngine: Send`.
unsafe impl Send for MetalEngine {}

/// IDXp: an encoded, not yet committed batched prefill chunk.
struct EncodedChunk {
    buffer: backend::recorder::UncommittedCommandBuffer,
    stats: RecorderStats,
    started: Instant,
    encode_s: f64,
}

/// Pesos de prefill de todas as camadas, abertos uma vez e reutilizados em
/// todos os chunks do prefill em lote (audit #2/#6). A abertura só clona
/// handles `GpuTensor`/`Qmat` (sem trabalho de GPU), então é seguro cachear;
/// o cache evita `format!` + B-tree por camada a cada chunk do TTFT frio.
struct PrefillLayerWeights {
    /// (atenção, MLP) por camada; `None` quando o modelo não tem hiper-conexões.
    hc: Vec<Option<(crate::prefill::HcWeights, crate::prefill::HcWeights)>>,
    gdn: Vec<Option<crate::prefill::GdnWeights>>,
    qsa: Vec<Option<crate::prefill::QsaWeights>>,
    moe: Vec<crate::prefill::MoeWeights>,
}

impl PrefillLayerWeights {
    fn open(gpu_pack: &GpuPack, layers: &[MetalLayer<'_>]) -> Result<Self> {
        let has_hc = layers.first().map(|l| l.attn_hc.is_some()).unwrap_or(false);
        let mut hc = Vec::with_capacity(layers.len());
        let mut gdn = Vec::with_capacity(layers.len());
        let mut qsa = Vec::with_capacity(layers.len());
        let mut moe = Vec::with_capacity(layers.len());
        for (layer, l) in layers.iter().enumerate() {
            hc.push(if has_hc {
                Some((
                    crate::prefill::HcWeights::open(gpu_pack, layer, true)?,
                    crate::prefill::HcWeights::open(gpu_pack, layer, false)?,
                ))
            } else {
                None
            });
            match &l.attention {
                Attention::Gdn { .. } => {
                    gdn.push(Some(crate::prefill::GdnWeights::open(gpu_pack, layer)?));
                    qsa.push(None);
                }
                Attention::Qsa(_) => {
                    gdn.push(None);
                    qsa.push(Some(crate::prefill::QsaWeights::open(gpu_pack, layer)?));
                }
            }
            moe.push(crate::prefill::MoeWeights::open(gpu_pack, layer)?);
        }
        Ok(Self { hc, gdn, qsa, moe })
    }
}

/// IDXp: pipelined batched prefill, bit-identical to the serial one: chunk
/// `i + 1` is encoded, and committed, while chunk `i` runs on the GPU.
/// Default on since IDXv (server A/B in the same window, N=5 alternated:
/// TTFT 8K 0.978x wall with A/A 1.002; 32K 0.958x in cycles with A/A
/// 1.003/1.004; lower memory peak). `LLMH_IDXP_PREFILL_PIPE=0` turns it off.
fn idxp_prefill_pipe_default() -> bool {
    crate::config::idxp_prefill_pipe_default()
}

pub struct MetalEngine {
    // Borrowed `DecodePlan` (PleWeights) and `layers` (PleBlock) MUST be
    // dropped before `cpu_pack` (see `Drop`).
    pub(crate) plan: Option<DecodePlan>,
    layers: Vec<MetalLayer<'static>>,
    #[allow(dead_code)]
    cpu_pack: Arc<Pack>,
    #[allow(dead_code)]
    gpu_pack: GpuPack,
    pub(crate) ctx: MetalContext,
    pub(crate) pipelines: PipelineCache,
    #[allow(dead_code)]
    pack_path: PathBuf,

    // Persistent activation/state arena. `scratch_arena` holds PLE's static
    // captured activation views (for `DecodePlan`) and is rewound only by
    // `LegacySerial` / `teacher_forced_layer`.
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

    encode_mode: EncodeMode,
    vocab_size: usize,
    history: Vec<u32>,
    last_stats: RecorderStats,
    last_gpu_seconds: Option<f64>,
    last_host_prep_ns: u128,

    // V14 speculative verification state (lazily initialized on first `verify`).
    verify_state: Option<Box<crate::verify::VerifyState>>,
    /// IDXj: the next verify may skip the GDN slot-0 checkpoint (one-shot).
    verify_skip_slot0_once: bool,
    /// IDXo: event the chained verify waits on before its PLE-gated suffix
    /// (created lazily) and the last value used.
    idxo_event: Option<backend::SharedEvent>,
    idxo_event_value: u64,
    /// IDXo: chained verify on (default; `LLMH_IDXO_CHAIN=0` off; read at open).
    idxo_chain: bool,
    /// IDXo: runtime switch (A/B in one engine); only effective with `idxo_chain`.
    idxo_chain_active: bool,
    /// IDXp: pipelined batched prefill on/off (`LLMH_IDXP_PREFILL_PIPE`, runtime switch).
    idxp_prefill_pipe: bool,
    /// Config de prefill injetada na abertura (sem from_env no hot path).
    prefill_cfg: crate::prefill::PrefillConfig,
    /// IDXk: GDN rollback command buffer committed by `commit_deferred` and
    /// not yet waited on. Every entry point that touches trunk state settles
    /// it first (GPU work is ordered on the single queue; host reads are not).
    pending_restore: std::sync::Mutex<Option<InFlightCommandBuffer>>,
    pending_verify: Option<crate::verify::PendingVerify>,
    /// IDXm: `LLMH_IDXM_LEGACY_QSA=1` na abertura — prefill em lote com
    /// indexer pelo caminho pré-IDXm (`BlkQsa::forward_rows`, scratch do
    /// indexer de 1024 linhas por camada). Só para A/B.
    legacy_indexer_prefill: bool,
    /// Vision: when set, next legacy forward uses this embedding instead of embed_rows.
    vision_embed_next: Option<Vec<f32>>,
    batch_rt: Option<(crate::batch_engine::BatchEngine, crate::batch_engine::BatchSlotPool)>,
    /// Audit #2: lazily initialized per-pool batched speculative state
    /// (per-slot draft histories, suffix automata, stats). Only used by
    /// `batch_step_spec_verify`.
    batch_spec_state: Option<crate::batch_spec::BatchSpecState>,
    /// Audit #2/#6: pesos de prefill por camada, abertos preguiçosamente no
    /// primeiro prefill em lote e reutilizados em todos os chunks.
    prefill_layer_weights: Option<PrefillLayerWeights>,
}

impl MetalEngine {
    /// Open the aligned pack, preallocate all decode state/workspaces, and
    /// build the pre-resolved [`DecodePlan`].
    pub fn open(pack: impl AsRef<Path>) -> Result<Self> {
        let ctx = MetalContext::new().context("create Metal context")?;
        Self::open_with_context(ctx, pack)
    }

    /// IDXv2: same as [`MetalEngine::open`], but takes an already created
    /// [`MetalContext`] so `V9.metal.open_excl_ctx_s` can time the open
    /// without the driver-bound `MetalContext::new`. `open` is exactly
    /// `MetalContext::new` followed by this call.
    pub fn open_with_context(ctx: MetalContext, pack: impl AsRef<Path>) -> Result<Self> {
        let pack_path = pack.as_ref().to_path_buf();
        let mut legacy_indexer_prefill = idxm_legacy_qsa_prefill();
        let gpu_pack = GpuPack::open(&ctx, &pack_path)
            .with_context(|| format!("open aligned GPU pack {}", pack_path.display()))?;
        let cpu_pack = Arc::new(
            Pack::open(&pack_path)
                .with_context(|| format!("open CPU pack for PLE {}", pack_path.display()))?,
        );
        let config_path = cpu_pack.root.join("config.json");
        let config = ModelConfig::from_file(&config_path)
            .with_context(|| format!("read model config {}", config_path.display()))?;
        // Config de prefill lida uma vez na abertura: o sizing de workspace e o
        // scratch do indexer usam sempre `chunk.max_rows()`, nunca o pick do
        // momento (ver `next_chunk_rows`).
        let prefill_cfg = crate::prefill::PrefillConfig::from_env();
        let kv_dtype = crate::config::kv_dtype();
        if kv_dtype == crate::config::KvDtype::Int8 {
            eprintln!("info: LLMH_KV_DTYPE=int8 enabled for single-request BlkQsa (KvCacheInt8 + sdpa_sparse_2pass_i8/sdpa_vector; DecodePlan enabled).");
        }
        let is_hf_qwen35 = is_hf_qwen35_moe(&config);
        let text = config
            .resolved_text_config()
            .with_context(|| format!("resolve text config from {}", config_path.display()))?;
        validate_config(&text)?;
        if is_hf_qwen35 {
            // HF snapshot has no MTPLX indexer tensors.
            legacy_indexer_prefill = false;
        }

        // SAFETY: the Arc allocation is stable. `Drop` clears `plan` and
        // `layers` before the Arc is released, and no method exposes this
        // borrowed reference.
        // SAFETY: `cpu_pack` is stored in `Self` and dropped last (Drop order). The Arc keeps the Pack alive
        // for the engine's lifetime, so the borrowed reference remains valid.
        let cpu_pack_ref: &'static Pack = unsafe { &*Arc::as_ptr(&cpu_pack) };
        let mut arena = Arena::new(&ctx.device);
        let mut scratch_arena = Arena::new(&ctx.device);
        let token = arena.alloc(1, ElementType::U32)?;
        let token_slot1 = arena.alloc(1, ElementType::U32)?;
        let embedded = arena.alloc_f32(GDN_HIDDEN)?;
        let hyper = arena.alloc_f32(DECODER_FLAT_HIDDEN)?;
        let block_out = arena.alloc_f32(GDN_HIDDEN)?;
        let hc_workspace = HcWorkspace::new(&mut arena, 1, GDN_HIDDEN, 4, 256)?;
        let hc_outputs = HcOutputs::new(&mut arena, 1, GDN_HIDDEN, 4)?;
        let gdn_workspace = GdnWorkspace::new(&mut arena, 1)?;
        let qsa_workspace = QsaWorkspace::new(&mut arena, 1)?;
        let rope_slot1 = arena.alloc_f32(k_attn::QSA_ROTARY_DIM)?;
        let num_qsa_layers = text
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::FullAttention))
            .count();
        let model_max_pos = if text.max_position_embeddings > 0 {
            text.max_position_embeddings
        } else {
            LONG_CONTEXT
        };
        let qsa_cap = crate::plan::qsa_context_cap_for_model(model_max_pos, num_qsa_layers);

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let has_hc = text.has_hyper_connections();
        for layer in 0..NUM_LAYERS {
            let base = format!("language_model.model.layers.{layer}");
            let attn_hc = if has_hc {
                Some(HcBlock::open(&gpu_pack, &format!("{base}.attn_hyper_connection"), true)
                    .with_context(|| format!("open layer {layer} attention HC"))?)
            } else { None };
            let mlp_hc = if has_hc {
                Some(HcBlock::open(&gpu_pack, &format!("{base}.mlp_hyper_connection"), true)
                    .with_context(|| format!("open layer {layer} MLP HC"))?)
            } else { None };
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
                    Attention::Qsa({
                        let mut block = BlkQsa::open(&ctx, &gpu_pack, layer, qsa_cap)
                            .with_context(|| format!("open layer {layer} QSA"))?;
                        let has_indexer = gpu_pack
                            .tensor(&format!(
                                "language_model.model.layers.{layer}.self_attn.indexer.index_qk_proj.weight"
                            ))
                            .is_some();
                        if qsa_indexer_enabled() && has_indexer {
                            let top_k = model::qsa_indexer::IndexerConfig::default().block_topk();
                            if legacy_indexer_prefill {
                                block.attach_indexer(
                                    &gpu_pack,
                                    &mut arena,
                                    qsa_cap,
                                    top_k,
                                    prefill_cfg.chunk.max_rows(),
                                )
                            } else {
                                // Decode (1 linha) e verify; o prefill em lote
                                // traz o próprio scratch (IDXm).
                                block.attach_indexer_with_capacity(
                                    &gpu_pack,
                                    &mut arena,
                                    qsa_cap,
                                    top_k,
                                    indexer_step_rows(),
                                )
                            }
                            .with_context(|| format!("indexer da camada {layer}"))?;
                        }
                        block
                    })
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
        let mut moe_workspace = first_moe.moe.workspace(&mut arena, TOP_K)?;
        let top = TopHead::open(&gpu_pack).context("open top mixer and lm_head")?;
        ensure!(
            top.vocab() == text.vocab_size,
            "lm_head vocabulary {} differs from config {}",
            top.vocab(),
            text.vocab_size
        );
        let top_outputs = TopOutputs::new(&mut arena, 1, GDN_HIDDEN, top.vocab())?;
        let argmax = ArgmaxScratch::new(&mut arena, 1, top.vocab())?;
        let embed = crate::k_qmv::Qmat::open(&gpu_pack, EMBED_BASE, 64)
            .context("open embed_tokens (quantized or dense BF16 fallback)")?;
        ensure!(
            embed.out == text.vocab_size,
            "embedding vocabulary {} differs from config {}",
            embed.out,
            text.vocab_size
        );
        let embed_weight = embed.weight.clone();
        let embed_scales = embed.scales.clone();
        let embed_biases = embed.biases.clone();
        let pipelines = pipeline_cache(&ctx).context("compile combined MetalEngine library")?;
        let fused_chunks = k_fused::lm_head_fused_chunks(top.vocab());
        let fusion_scratch = FusionScratch {
            hc_rms: arena.alloc_f32(4)?,
            top_cand_val: arena.alloc_f32(fused_chunks)?,
            top_cand_idx: arena.alloc(fused_chunks, ElementType::U32)?,
        };

        // `LLMH_KV_DTYPE=int8` também passa pelo `DecodePlan`: os kernels int8
        // têm máscara RW e patch de posição em `plan::kernel_rw_mask`.
        let plan = {
            Some(
                build_decode_plan(
                    &ctx,
                    &pipelines,
                    cpu_pack_ref,
                    &mut layers,
                    &mut arena,
                    &mut scratch_arena,
                    &token,
                    &token_slot1,
                    &embedded,
                    &hyper,
                    &block_out,
                    &hc_workspace,
                    &hc_outputs,
                    &gdn_workspace,
                    &qsa_workspace,
                    &rope_slot1,
                    &mut moe_workspace,
                    &embed_weight,
                    &embed_scales,
                    &embed_biases,
                    &top,
                    &top_outputs,
                    &argmax,
                    FusionConfig::all_enabled(),
                    fusion_scratch,
                )
                .context("build pre-resolved DecodePlan")?,
            )
        };

        crate::prefill::idxr::apply_config(&prefill_cfg);
        crate::prefill::idxn::apply_config();

        Ok(Self {
            plan,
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
            encode_mode: if llmh_debug_enabled() {
                EncodeMode::LegacySerial
            } else {
                EncodeMode::PlanConcurrent
            },
            vocab_size: text.vocab_size,
            history: Vec::new(),
            last_stats: RecorderStats::default(),
            last_gpu_seconds: None,
            last_host_prep_ns: 0,
            verify_state: None,
            verify_skip_slot0_once: false,
            idxo_event: None,
            idxo_event_value: 0,
            idxo_chain: crate::verify::idxo_chain_enabled(),
            idxo_chain_active: true,
            idxp_prefill_pipe: idxp_prefill_pipe_default(),
            prefill_cfg,
            pending_restore: std::sync::Mutex::new(None),
            pending_verify: None,
            legacy_indexer_prefill,
            vision_embed_next: None,
            batch_rt: None,
            batch_spec_state: None,
            prefill_layer_weights: None,
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab_size
    }

    pub fn max_context(&self) -> usize {
        qsa_context_cap()
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn encode_mode(&self) -> EncodeMode {
        self.encode_mode
    }

    /// Switch encode strategy (call before `prefill`/`reset`).
    pub fn set_encode_mode(&mut self, mode: EncodeMode) {
        self.encode_mode = mode;
        if let Some(plan) = self.plan.as_mut() {
            plan.set_concurrent(matches!(mode, EncodeMode::PlanConcurrent));
        }
    }

    /// Reconfigure active V11b kernel fusions in place (for A/B benchmarking
    /// and per-fusion parity tests).
    pub fn set_fusion_config(&mut self, config: FusionConfig) -> Result<()> {
        let plan = self
            .plan
            .as_mut()
            .context("DecodePlan unavailable for fusion reconfiguration")?;
        plan.rebuild_with_fusions(&self.pipelines, config)
    }

    /// Active V11b fusion flags.
    pub fn fusion_config(&self) -> Option<FusionConfig> {
        self.plan.as_ref().map(DecodePlan::fusion_config)
    }

    /// Rewrite statistics from the last fusion pass.
    pub fn fusion_stats(&self) -> Option<&FusionStats> {
        self.plan.as_ref().map(DecodePlan::fusion_stats)
    }

    /// Static counts from the pre-resolved decode plan.
    pub fn plan_summary(&self) -> Option<PlanSummary> {
        let plan = self.plan.as_ref()?;
        Some(PlanSummary {
            dispatches_1pass: plan.dispatches_1pass(),
            waves_1pass: plan.waves_1pass(),
            barriers_1pass: plan.barriers_1pass(),
            dispatches_2pass: plan.dispatches_2pass(),
            qsa_layers: plan.qsa_layer_count(),
        })
    }

    /// Profile every kernel in the decode plan at `pos0` using GPU timestamps.
    pub fn profile_decode_kernels(&mut self, pos0: usize) -> Result<Vec<(String, usize, f64)>> {
        self.settle_restore()?;
        let plan = self.plan.as_mut().context("decode plan missing")?;
        plan.profile_by_kernel(&self.ctx, &self.pipelines, pos0)
    }

    /// IDXj diagnostic: critical-path ablation of the decode plan at `pos0`.
    pub fn ablation_decode(&mut self, pos0: usize, reps: usize) -> Result<(f64, Vec<(String, usize, f64)>)> {
        self.settle_restore()?;
        let plan = self.plan.as_mut().context("decode plan missing")?;
        plan.ablation_profile_at(&self.ctx, &self.pipelines, pos0, reps)
    }

    /// IDXj diagnostic: critical-path ablation of the width-`rows` verify plan.
    pub fn ablation_verify(
        &mut self,
        rows: usize,
        pos0: usize,
        reps: usize,
    ) -> Result<(f64, Vec<(String, usize, f64)>)> {
        self.settle_restore()?;
        self.prepare_verify()?;
        let state = self.verify_state.as_mut().context("verify state unavailable")?;
        state.ablation_profile(&self.ctx, rows, pos0, reps)
    }

    /// Host/GPU accounting for the latest token (one command buffer).
    pub fn last_stats(&self) -> RecorderStats {
        self.last_stats
    }

    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.last_gpu_seconds
    }

    /// Host-side input preparation nanoseconds (token write, RoPE copy, PLE
    /// sidecar gather) for the latest token.
    pub fn last_host_prep_ns(&self) -> u128 {
        self.last_host_prep_ns
    }

    /// Prefill with vision embeddings injected at image_token_id positions.
    ///
    /// S10b: chunks de até `MIN_BATCH_ROWS` tokens seguem pelo caminho em
    /// lote (`M=rows`, mesmo workspace de [`Self::prefill_batched`]) com as
    /// linhas de visão injetadas no buffer de embeddings compartilhado após
    /// materializar o embedding de texto; a cauda curta (< `MIN_BATCH_ROWS`)
    /// permanece no decode `M=1` já validado via `vision_embed_next`.
    pub fn prefill_vision(&mut self, ids: &[u32], image_token_id: u32, image_embeds: &[f32]) -> Result<Vec<f32>> {
        self.settle_restore()?;
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        let saved_mode = self.encode_mode;
        self.encode_mode = EncodeMode::LegacySerial;
        let mut img_offset = 0usize;
        let mut result = Vec::new();
        let mut offset = 0usize;
        if ids.len() >= crate::prefill::MIN_BATCH_ROWS {
            let mut arena = Arena::new(&self.ctx.device);
            let mut scratch_arena = Arena::new(&self.ctx.device);
            let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;
            while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
                let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
                let chunk = &ids[offset..offset + rows];
                let mut patches: Vec<(usize, &[f32])> = Vec::new();
                for (row, &id) in chunk.iter().enumerate() {
                    if id == image_token_id {
                        let end = img_offset + GDN_HIDDEN;
                        ensure!(end <= image_embeds.len(), "vision embeddings too short: need {} have {}", end, image_embeds.len());
                        patches.push((row, &image_embeds[img_offset..end]));
                        img_offset = end;
                    }
                }
                result = self.prefill_batched_chunk_vision(
                    chunk,
                    &mut workspace,
                    &mut scratch_arena,
                    &patches,
                )?;
                self.history.extend_from_slice(chunk);
                offset += rows;
            }
        }
        // Cauda curta no regime M=1 aprovado.
        for &id in &ids[offset..] {
            if id == image_token_id {
                let end = img_offset + GDN_HIDDEN;
                ensure!(end <= image_embeds.len(), "vision embeddings too short: need {} have {}", end, image_embeds.len());
                self.vision_embed_next = Some(image_embeds[img_offset..end].to_vec());
                img_offset = end;
            }
            let logits = self.forward_token(id)?;
            result = logits;
            self.history.push(id);
        }
        self.encode_mode = saved_mode;
        self.sync_qsa_cache_lengths();
        ensure!(img_offset == image_embeds.len(), "unused vision embeddings: used {} of {}", img_offset, image_embeds.len());
        Ok(result)
    }

    /// Inherent prefill retaining logits for every position, used by E2E
    /// parity. The `LmEngine` trait intentionally returns only the last row.
    pub fn prefill_all(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let logits = self.prefill_impl(ids, true)?;
        self.sync_qsa_cache_lengths();
        Ok(logits)
    }

    /// Prefill em lote na GPU (V12, marco V-M2.5).
    ///
    /// O caminho padrão de [`LmEngine::prefill`] continua sendo M=1 para não
    /// alterar a paridade bit-exata aprovada pela V9/V11a.  Este entry point
    /// explícito usa `M=T` nos chunks de até `PREFILL_CHUNK` tokens (1024 na
    /// V17; era 512): projeções `qmm`,
    /// MoE por `gather_qmm_rhs`, GDN com scan sequencial no mesmo dispatch e
    /// atenção não fundida.  Uma cauda menor que 128 linhas cai no decode M=1
    /// já validado.
    pub fn prefill_batched(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        if ids.is_empty() {
            return Err(EngineError::EmptyPrefill.into());
        }

        let mut arena = Arena::new(&self.ctx.device);
        let mut scratch_arena = Arena::new(&self.ctx.device);
        let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;

        let mut offset = 0usize;
        let mut logits = Vec::new();
        while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
            let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
            let chunk = &ids[offset..offset + rows];
            logits = self.prefill_batched_chunk(
                chunk,
                &mut workspace,
                &mut scratch_arena,
            )?;
            self.history.extend_from_slice(chunk);
            offset += rows;
        }

        // Cauda curta no regime M=1 aprovado.
        for &id in &ids[offset..] {
            logits = self.forward_token(id)?;
            self.history.push(id);
        }
        ensure!(!logits.is_empty(), "prefill batched produziu logits vazios");
        Ok(logits)
    }

    /// O caminho IDXm (indexer ligado, sem o modo legado) está ativo?
    fn idxm_sparse_prefill(&self) -> bool {
        !self.legacy_indexer_prefill
            && self.layers.iter().any(|layer| {
                matches!(&layer.attention, Attention::Qsa(block) if block.indexer_enabled())
            })
    }

    /// Workspace do prefill em lote para um prompt de `prompt_rows` tokens.
    ///
    /// Com o indexer (IDXm), um prompt de até `chunk + MIN_BATCH_ROWS - 1`
    /// linhas vira um único chunk (sem o chunk de cauda de 128 linhas, que
    /// custa ~2x por linha), e o scratch do indexer vem junto.
    fn new_prefill_workspace(
        &self,
        arena: &mut Arena,
        prompt_rows: usize,
    ) -> Result<crate::prefill::PrefillWorkspace> {
        let single = self.prefill_cfg.chunk.max_rows() + crate::prefill::MIN_BATCH_ROWS - 1;
        if !self.idxm_sparse_prefill() {
            return crate::prefill::PrefillWorkspace::new(
                arena,
                crate::prefill::workspace_capacity(prompt_rows),
            );
        }
        let capacity = if prompt_rows <= single {
            prompt_rows.max(crate::prefill::MIN_BATCH_ROWS)
        } else {
            crate::prefill::workspace_capacity(prompt_rows)
        };
        let (cap_tokens, ratio, top_k) = self
            .layers
            .iter()
            .find_map(|layer| match &layer.attention {
                Attention::Qsa(block) => block
                    .indexer_refs()
                    .map(|refs| (refs.cache.cap_tokens(), refs.dims.ratio, refs.top_k)),
                Attention::Gdn { .. } => None,
            })
            .context("prefill IDXm sem camada QSA com indexer")?;
        crate::prefill::PrefillWorkspace::with_indexer(
            arena,
            capacity,
            cap_tokens.div_ceil(ratio).max(1),
            top_k,
        )
    }

    /// Linhas do próximo chunk do prefill em lote, dado o que falta.
    ///
    /// Nunca deixa uma cauda de 1..127 linhas: ou o restante cabe inteiro no
    /// workspace (IDXm, prompt curto), ou o chunk anterior cede linhas para
    /// a cauda ficar com `MIN_BATCH_ROWS`.
    ///
    /// Com `PrefillChunkStrategy::MemoryAdaptive` o pick também consulta o
    /// dispositivo e reduz o chunk quando o working set se aproxima do
    /// orçamento sugerido pelo OS; `Fixed` mantém exatamente o comportamento
    /// atual. O sizing de workspace continua no teto (`max_rows`), nunca no
    /// pick do momento.
    fn next_chunk_rows(&self, remaining: usize, capacity: usize) -> usize {
        if remaining <= capacity {
            return remaining;
        }
        if matches!(self.prefill_cfg.chunk, crate::prefill::PrefillChunkStrategy::MemoryAdaptive { .. }) {
            use objc2_metal::MTLDevice as _;
            let allocated = self.ctx.device.currentAllocatedSize() as u64;
            let recommended = self.ctx.device.recommendedMaxWorkingSetSize() as u64;
            let rows = self
                .prefill_cfg
                .chunk
                .pick_with_headroom(remaining, capacity, allocated, recommended);
            eprintln!(
                "prefill_chunk_adaptive: rows={} remaining={} cap={} alloc_mb={:.0} rec_mb={:.0}",
                rows,
                remaining,
                capacity,
                allocated as f64 / (1024.0 * 1024.0),
                recommended as f64 / (1024.0 * 1024.0),
            );
            return rows;
        }
        self.prefill_cfg.chunk.pick(remaining, capacity)
    }

    /// Snapshot somente-leitura do stream final para diagnóstico da V12.
    pub fn v12_last_hidden(&self) -> Vec<f32> {
        self.hyper.as_f32().to_vec()
    }

    /// Pre-mixer widened hidden state (`[8192]`) of the most recent committed
    /// trunk position (V15 minimal wiring for `SpecMetalEngine`).
    pub fn last_pre_mixer_hidden(&self) -> &[f32] {
        self.hyper.as_f32()
    }

    /// Path of the aligned pack opened by this engine (V15 minimal wiring).
    pub fn pack_path(&self) -> &Path {
        &self.pack_path
    }

    /// Borrow the underlying Metal context (V15 minimal wiring).
    pub fn metal_context(&self) -> &MetalContext {
        &self.ctx
    }

    /// Borrow the loaded aligned GPU pack (V15 minimal wiring).
    pub fn gpu_pack(&self) -> &GpuPack {
        &self.gpu_pack
    }

    /// M=1 prefill returning `(last_logits, all_pre_mixer_hiddens)` so V15 can
    /// seed the persistent MTP KV cache with `(h[0..P-1], ids[1..P])`.
    pub fn prefill_with_hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prefill_with_hidden_from(ids, 0)
    }

    /// Como [`Self::prefill_with_hidden`], retendo só os hiddens das posições
    /// `hidden_from..P` (IDXg: semeadura da janela da cabeça MTP).
    pub fn prefill_with_hidden_from(
        &mut self,
        ids: &[u32],
        hidden_from: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        let kept = ids.len().saturating_sub(hidden_from);
        let mut hiddens = Vec::with_capacity(kept * DECODER_FLAT_HIDDEN);
        let mut last_logits = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            last_logits = self.forward_token(id)?;
            if pos >= hidden_from {
                hiddens.extend_from_slice(self.hyper.as_f32());
            }
            self.history.push(id);
        }
        self.sync_qsa_cache_lengths();
        Ok((last_logits, hiddens))
    }

    /// Batched prefill (V12) returning `(last_logits, all_pre_mixer_hiddens)`
    /// and syncing PLE/QSA state so decode/verify/MTP can immediately follow
    /// (V15 minimal wiring per Emenda E9).
    pub fn prefill_batched_with_hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prefill_batched_with_hidden_from(ids, 0)
    }

    /// Como [`Self::prefill_batched_with_hidden`], retendo só os hiddens das
    /// posições `hidden_from..P` (IDXg: semeadura da janela da cabeça MTP em
    /// contexto longo sem alocar `P * 32 KiB` no host).
    pub fn prefill_batched_with_hidden_from(
        &mut self,
        ids: &[u32],
        hidden_from: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        if ids.is_empty() {
            return Err(EngineError::EmptyPrefill.into());
        }
        if ids.len() < crate::prefill::MIN_BATCH_ROWS {
            return self.prefill_with_hidden_from(ids, hidden_from);
        }

        let mut arena = Arena::new(&self.ctx.device);
        let mut scratch_arena = Arena::new(&self.ctx.device);
        let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;
        let mut hiddens =
            Vec::with_capacity(ids.len().saturating_sub(hidden_from) * DECODER_FLAT_HIDDEN);
        let mut offset = 0usize;
        let mut logits = Vec::new();
        let prefill_cfg = self.prefill_cfg;
        let pipelined = prefill_cfg.pipe.enabled()
            && self.idxp_prefill_pipe
            && !self.legacy_indexer_prefill
            && !crate::blk_qsa::idxm_profile_enabled()
            && crate::config::v12_profile_layers_none()
            && ids.len() >= 2 * crate::prefill::MIN_BATCH_ROWS;
        if pipelined {
            logits = self.prefill_batched_pipelined(
                ids,
                hidden_from,
                &mut arena,
                &mut workspace,
                &mut scratch_arena,
                &mut hiddens,
                &mut offset,
            )?;
        }
        while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
            let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
            let chunk = &ids[offset..offset + rows];
            logits = self.prefill_batched_chunk(chunk, &mut workspace, &mut scratch_arena)?;
            if offset + rows > hidden_from {
                let skip = hidden_from.saturating_sub(offset);
                hiddens.extend_from_slice(
                    &workspace.hyper.as_f32()
                        [skip * DECODER_FLAT_HIDDEN..rows * DECODER_FLAT_HIDDEN],
                );
            }
            self.history.extend_from_slice(chunk);
            offset += rows;
        }

        // Sync PLE conv_state and n-gram history from the batched workspace back
        // into the live decode/verify layer and DecodePlan before any tail or decode.
        if offset > 0 {
            let ple_hist = workspace.ple_workspace.history;
            let ple_conv = workspace.ple_workspace.conv_state.as_f32();
            for layer in &mut self.layers {
                if let Some(ple) = layer.ple.as_mut() {
                    ple.conv_state_mut().as_f32_mut().copy_from_slice(ple_conv);
                    ple.set_history(ple_hist);
                }
            }
            if let Some(plan) = self.plan.as_mut() {
                plan.set_ple_history(ple_hist);
            }
            self.sync_qsa_cache_lengths();
        }

        for (i, &id) in ids[offset..].iter().enumerate() {
            logits = self.forward_token(id)?;
            if offset + i >= hidden_from {
                hiddens.extend_from_slice(self.hyper.as_f32());
            }
            self.history.push(id);
        }
        self.sync_qsa_cache_lengths();
        ensure!(!logits.is_empty(), "prefill batched produziu logits vazios");
        Ok((logits, hiddens))
    }

    /// IDXm: cursor e conteúdo do cache do indexer de cada camada QSA
    /// (`(camada, tokens, blocos, raw[tokens*128], pooled[blocos*128])`).
    pub fn idxm_indexer_snapshot(&self) -> Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)> {
        self.settle_restore().expect("pending GDN rollback failed");
        let mut out = Vec::new();
        for (layer, item) in self.layers.iter().enumerate() {
            if let Attention::Qsa(block) = &item.attention
                && let Some(cache) = block.indexer_cache()
            {
                let dim = cache.head_dim();
                out.push((
                    layer,
                    cache.tokens(),
                    cache.blocks(),
                    cache.raw().as_f32()[..cache.tokens() * dim].to_vec(),
                    cache.pooled().as_f32()[..cache.blocks() * dim].to_vec(),
                ));
            }
        }
        out
    }

    /// Snapshot somente-leitura do estado GDN/KV para o gate V12.
    pub fn v12_state_snapshot(&self) -> Vec<V12StateSnapshot> {
        self.settle_restore().expect("pending GDN rollback failed");
        let mut snapshots = Vec::new();
        for (layer, item) in self.layers.iter().enumerate() {
            match &item.attention {
                Attention::Gdn { state, .. } => snapshots.push(V12StateSnapshot {
                    layer,
                    kind: "gdn",
                    tensors: vec![state.conv.as_f32().to_vec(), state.rec.as_f32().to_vec()],
                }),
                Attention::Qsa(block) => {
                    let cache = block.cache();
                    snapshots.push(V12StateSnapshot {
                        layer,
                        kind: "qsa_kv",
                        tensors: vec![cache.keys_f32(), cache.values_f32()],
                    });
                }
            }
        }
        snapshots
    }

    /// Open a zero-copy 40-layer row-batched continuous batching engine and slot pool
    /// sharing this engine's `GpuPack` weights (zero extra weight memory).
    pub fn open_batch_engine(
        &self,
        num_slots: usize,
        cap_tokens: usize,
    ) -> Result<(crate::batch_engine::BatchEngine, crate::batch_engine::BatchSlotPool)> {
        let ple_layer_id = self
            .layers
            .iter()
            .position(|l| l.ple.is_some());
        let engine = crate::batch_engine::BatchEngine::open(
            MetalContext::new()?,
            &self.gpu_pack,
            self.layers.len(),
            ple_layer_id,
            self.vocab(),
        )?;
        let pool = crate::batch_engine::BatchSlotPool::new(
            &self.ctx,
            &self.gpu_pack,
            self.layers.len(),
            ple_layer_id,
            num_slots,
            cap_tokens,
        )?;
        Ok((engine, pool))
    }

    /// Gather per-slot PLE n-gram embeddings for a row-batched decode step.
    pub fn gather_ple_for_batch(
        &self,
        token_ids: &[u32],
        histories: &[[i64; model::ple::PLE_CONTEXT_LEN]],
    ) -> Result<Option<Vec<f32>>> {
        let Some(ple_blk) = self.layers.iter().find_map(|l| l.ple.as_ref()) else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(token_ids.len() * model::ple::PLE_EMBED_DIM);
        for (&tok, &hist) in token_ids.iter().zip(histories.iter()) {
            let emb = ple_blk.embedding_with_history(&[tok], hist)?;
            out.extend_from_slice(&emb.values);
        }
        Ok(Some(out))
    }

    /// Snapshot mínimo para prefix cache 1-slot (GDN+QSA len+PLE+history).
    pub fn prefix_snapshot(&self) -> PrefixSnapshot {
        self.capture_prefix_snapshot(false)
    }

    /// Full portable snapshot including QSA KV and indexer bytes (safe across divergent prompts).
    pub fn prefix_snapshot_full(&self) -> PrefixSnapshot {
        self.capture_prefix_snapshot(true)
    }

    fn capture_prefix_snapshot(&self, include_kv: bool) -> PrefixSnapshot {
        self.settle_restore().expect("pending GDN rollback failed");
        let mut gdn = Vec::new();
        let mut qsa_lens = Vec::new();
        let mut qsa_kv = Vec::new();
        let mut qsa_indexer = Vec::new();
        let mut ple = Vec::new();
        let authoritative_ple_history = self.current_ple_history();
        for (layer, item) in self.layers.iter().enumerate() {
            match &item.attention {
                Attention::Gdn { state, .. } => {
                    gdn.push((layer, state.conv.as_f32().to_vec(), state.rec.as_f32().to_vec()));
                }
                Attention::Qsa(block) => {
                    let len = block.cache().len();
                    qsa_lens.push((layer, len));
                    if include_kv {
                        let bytes = block
                            .cache()
                            .snapshot_kv_bytes(len)
                            .expect("snapshot_kv_bytes failed");
                        qsa_kv.push((layer, bytes));
                        if let Some(idx_cache) = block.indexer_cache() {
                            qsa_indexer.push((layer, idx_cache.snapshot(len)));
                        }
                    }
                }
            }
            if let Some(p) = &item.ple {
                ple.push((layer, p.conv_state().as_f32().to_vec(), authoritative_ple_history));
            }
        }
        PrefixSnapshot {
            prompt_len: self.history.len(),
            history: self.history.clone(),
            last_hidden: self.hyper.as_f32().to_vec(),
            gdn,
            qsa_lens,
            qsa_kv,
            qsa_indexer,
            ple,
        }
    }

    /// Restaura snapshot de prefixo (KV+indexer completos se presentes; senão só ajusta len).
    pub fn restore_prefix_snapshot(&mut self, snap: &PrefixSnapshot) -> Result<()> {
        self.settle_restore()?;
        for (layer, conv, rec) in &snap.gdn {
            let item = self.layers.get_mut(*layer).context("gdn layer")?;
            if let Attention::Gdn { state, .. } = &mut item.attention {
                state.conv.fill_f32(conv);
                state.rec.fill_f32(rec);
            }
        }
        // Prefixo já residente na GPU: o KV BF16/int8 e o indexer das posições
        // `< snap.history.len()` são bit a bit os mesmos do snapshot. Nesse caso
        // a cópia host→GPU (centenas de MB por turno quente) é desperdício: só
        // acertamos os cursores de comprimento. `sync_indexer(len)` apenas move o
        // cursor de volta (`IndexerCache::truncate`); o append seguinte reescreve
        // `>= len` e `pool_span` recompõe o bloco parcial, então é exato mesmo com
        // `self.history.len() > snap.history.len()`.
        let resident_prefix_matches = resident_prefix_matches(&self.history, &snap.history);
        if !snap.qsa_kv.is_empty() && !resident_prefix_matches {
            // Prompt divergente: restauração completa (KV + indexer) para não
            // misturar posições de prompts diferentes. `qsa_kv` e `qsa_lens` são
            // construídos em lockstep por camada, então o zip dispensa o scan O(n²).
            for ((layer, bytes), (len_layer, len)) in
                snap.qsa_kv.iter().zip(snap.qsa_lens.iter())
            {
                debug_assert_eq!(layer, len_layer);
                let item = self.layers.get_mut(*layer).context("qsa layer")?;
                if let Attention::Qsa(block) = &mut item.attention {
                    block.cache_mut().restore_kv_bytes(*len, bytes)?;
                    if let Some(ci8) = block.cache_i8_mut() {
                        ci8.restore_from_bf16_bytes(*len, bytes)?;
                    }
                    block.sync_indexer(*len);
                }
            }
            for (layer, idx_snap) in &snap.qsa_indexer {
                let item = self.layers.get_mut(*layer).context("qsa indexer layer")?;
                if let Attention::Qsa(block) = &mut item.attention {
                    if let Some(idx_cache) = block.indexer_cache_mut() {
                        idx_cache.restore(idx_snap)?;
                    }
                }
            }
        } else {
            // Prefixo residente (ou snapshot sem bytes KV): só ajusta os
            // comprimentos lógicos — O(1) por camada, sem cópia host→GPU.
            if resident_prefix_matches && crate::config::v17_trace() {
                eprintln!(
                    "V17 restore_prefix_snapshot: skip KV/indexer restore (resident prefix, {} tokens)",
                    snap.history.len()
                );
            }
            for (layer, len) in &snap.qsa_lens {
                let item = self.layers.get_mut(*layer).context("qsa layer")?;
                if let Attention::Qsa(block) = &mut item.attention {
                    let _ = block.cache_mut().set_len(*len);
                    if let Some(ci8) = block.cache_i8_mut() {
                        let _ = ci8.set_len(*len);
                    }
                    block.sync_indexer(*len);
                }
            }
        }
        for (layer, conv, hist) in &snap.ple {
            let item = self.layers.get_mut(*layer).context("ple layer")?;
            if let Some(p) = item.ple.as_mut() {
                p.conv_state_mut().as_f32_mut().copy_from_slice(conv);
                p.set_history(*hist);
            }
        }
        if snap.last_hidden.len() == self.hyper.elements() {
            self.hyper.as_f32_mut().copy_from_slice(&snap.last_hidden);
        }
        self.history.clear();
        self.history.extend_from_slice(&snap.history);
        if let Some(plan) = self.plan.as_mut() {
            // sync plan PLE history from the last PLE layer snapshot if any
            if let Some((_, _, hist)) = snap.ple.last() {
                plan.set_ple_history(*hist);
            }
        }
        Ok(())
    }

    /// Executa uma camada isolada no regime de prefill em lote.
    ///
    /// Auxiliar de diagnóstico da V12: usa as mesmas larguras e kernels do
    /// prefill, mas parte de uma entrada fornecida pelo teste.
    pub fn teacher_forced_layer_batched(
        &mut self,
        layer_index: usize,
        input: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.settle_restore()?;
        let rows = ids.len();
        ensure!(
            (crate::prefill::MIN_BATCH_ROWS..=crate::prefill::PREFILL_CHUNK).contains(&rows)
                && input.len() == rows * DECODER_FLAT_HIDDEN,
            "teacher forced batched: shape inválido"
        );
        self.reset();
        let mut arena = Arena::new(&self.ctx.device);
        let mut scratch_arena = Arena::new(&self.ctx.device);
        let mut workspace = crate::prefill::PrefillWorkspace::new(
            &mut arena,
            crate::prefill::workspace_capacity(rows),
        )?;
        let mut hyper = crate::prefill::slice_f32(
            &workspace.hyper,
            0,
            rows * DECODER_FLAT_HIDDEN,
        )?;
        hyper.fill_f32(input);
        let block_out = crate::prefill::slice_f32(&workspace.block_out, 0, rows * GDN_HIDDEN)?;
        let has_hc = layer_has_hc(&self.gpu_pack, layer_index);
        let attn_hc_weights = if has_hc {
            Some(crate::prefill::HcWeights::open(&self.gpu_pack, layer_index, true)?)
        } else {
            None
        };
        let mlp_hc_weights = if has_hc {
            Some(crate::prefill::HcWeights::open(&self.gpu_pack, layer_index, false)?)
        } else {
            None
        };
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        let layer = self.layers.get_mut(layer_index).context("camada V12 inválida")?;
        if layer.ple.is_some() {
            let ple_output = crate::prefill::ple_layer(
                &mut rec,
                &mut scratch_arena,
                &self.cpu_pack,
                &self.gpu_pack,
                layer_index,
                &hyper,
                ids,
                &mut workspace.ple_workspace,
            )?;
            k_elem::add_rp(&mut rec, &hyper, &ple_output, &hyper)?;
        }
        let hc_outputs = HcOutputs {
            mixed: crate::prefill::slice_f32(
                &workspace.hc_outputs.mixed,
                0,
                rows * GDN_HIDDEN,
            )?,
            inject: crate::prefill::slice_f32(&workspace.hc_outputs.inject, 0, rows * 4)?,
        };
        let attn_in = if let Some(attn_hc_weights) = attn_hc_weights.as_ref() {
            crate::prefill::hc_read(
                &mut rec,
                attn_hc_weights,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        match &mut layer.attention {
            Attention::Gdn { block: _, state } => {
                let weights = crate::prefill::GdnWeights::open(&self.gpu_pack, layer_index)?;
                crate::prefill::gdn_layer(
                    &mut rec,
                    &weights,
                    &attn_in,
                    &block_out,
                    state,
                    &workspace.gdn_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
            Attention::Qsa(block) => {
                let weights = crate::prefill::QsaWeights::open(&self.gpu_pack, layer_index)?;
                crate::prefill::qsa_layer(
                    &mut rec,
                    &weights,
                    block.cache_mut(),
                    &attn_in,
                    &block_out,
                    &workspace.qsa_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
        }
        if let Some(attn_hc) = layer.attn_hc.as_ref() {
            attn_hc.write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                rows,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        let mlp_in = if let Some(mlp_hc_weights) = mlp_hc_weights.as_ref() {
            crate::prefill::hc_read(
                &mut rec,
                mlp_hc_weights,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        let weights = crate::prefill::MoeWeights::open(&self.gpu_pack, layer_index)?;
        crate::prefill::moe_layer(
            &mut rec,
            &weights,
            &mlp_in,
            &block_out,
            &workspace.moe_workspace,
            &workspace.qmm_partials,
            rows,
        )?;
        if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
            mlp_hc.write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                rows,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        rec.commit_and_wait()?;
        Ok(hyper.as_f32().to_vec())
    }

    fn prefill_batched_chunk(
        &mut self,
        ids: &[u32],
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
    ) -> Result<Vec<f32>> {
        let encoded = self.prefill_batched_chunk_encode(ids, workspace, scratch_arena, None)?;
        let in_flight = encoded.buffer.commit();
        let logits = self.prefill_batched_chunk_finish(
            ids.len(),
            workspace,
            in_flight,
            encoded.stats,
            encoded.started,
            encoded.encode_s,
            true,
        )?;
        scratch_arena.reset();
        Ok(logits)
    }

    /// S10b: chunk em lote com injeção de embeddings de visão. Mesmo fluxo de
    /// [`Self::prefill_batched_chunk`]; os pares `(linha_do_chunk, patch)`
    /// sobrescrevem as linhas correspondentes no buffer de embeddings após
    /// o `embed_rows` de texto materializar (lista vazia = caminho de texto
    /// idêntico, um único command buffer).
    fn prefill_batched_chunk_vision(
        &mut self,
        ids: &[u32],
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
        vision_patches: &[(usize, &[f32])],
    ) -> Result<Vec<f32>> {
        let encoded = self.prefill_batched_chunk_encode(
            ids,
            workspace,
            scratch_arena,
            Some(vision_patches),
        )?;
        let in_flight = encoded.buffer.commit();
        let logits = self.prefill_batched_chunk_finish(
            ids.len(),
            workspace,
            in_flight,
            encoded.stats,
            encoded.started,
            encoded.encode_s,
            true,
        )?;
        scratch_arena.reset();
        Ok(logits)
    }

    /// IDXp: the batched chunk loop with chunk `i + 1` encoded while chunk
    /// `i` runs on the GPU, and committed right behind it unless chunk `i`'s
    /// hidden rows must be read first (MTP seed window; chunk `i + 1` would
    /// overwrite `workspace.hyper`). The host-written inputs (tokens, QSA
    /// RoPE rows, PLE scratch) alternate between two copies. Every kernel
    /// reads the same bytes as in the serial loop. Consumes every full chunk;
    /// returns the last chunk's logits.
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched_pipelined(
        &mut self,
        ids: &[u32],
        hidden_from: usize,
        arena: &mut Arena,
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
        hiddens: &mut Vec<f32>,
        offset: &mut usize,
    ) -> Result<Vec<f32>> {
        let tokens = [
            workspace.tokens.clone(),
            arena.alloc(workspace.tokens.elements(), ElementType::U32)?,
        ];
        let rope = [
            workspace.qsa_workspace.rope_tables.clone(),
            arena.alloc_f32(workspace.qsa_workspace.rope_tables.elements())?,
        ];
        let mut scratch_b = Arena::new(&self.ctx.device);
        struct Running {
            in_flight: InFlightCommandBuffer,
            stats: RecorderStats,
            started: Instant,
            encode_s: f64,
            rows: usize,
            offset: usize,
            parity: usize,
        }
        let mut running: Option<Running> = None;
        let mut logits = Vec::new();
        let mut parity = 0usize;
        let result = (|| -> Result<()> {
            while ids.len() - *offset >= crate::prefill::MIN_BATCH_ROWS {
                let rows = self.next_chunk_rows(ids.len() - *offset, workspace.capacity);
                let chunk = &ids[*offset..*offset + rows];
                workspace.tokens = tokens[parity].clone();
                workspace.qsa_workspace.rope_tables = rope[parity].clone();
                let scratch = if parity == 0 { &mut *scratch_arena } else { &mut scratch_b };
                let encoded = self.prefill_batched_chunk_encode(chunk, workspace, scratch, None)?;
                let mut pending = Some(encoded.buffer);
                if let Some(prev) = running.take() {
                    let prev_last = false;
                    let needs_rows = prev.offset + prev.rows > hidden_from;
                    if !needs_rows {
                        // Nothing to read from `prev`: queue this chunk behind it.
                        let in_flight = pending.take().expect("pending chunk").commit();
                        self.prefill_batched_chunk_finish(
                            prev.rows, workspace, prev.in_flight, prev.stats, prev.started,
                            prev.encode_s, prev_last,
                        )?;
                        running = Some(Running {
                            in_flight,
                            stats: encoded.stats,
                            started: encoded.started,
                            encode_s: encoded.encode_s,
                            rows,
                            offset: *offset,
                            parity,
                        });
                    } else {
                        self.prefill_batched_chunk_finish(
                            prev.rows, workspace, prev.in_flight, prev.stats, prev.started,
                            prev.encode_s, prev_last,
                        )?;
                        let skip = hidden_from.saturating_sub(prev.offset);
                        hiddens.extend_from_slice(
                            &workspace.hyper.as_f32()
                                [skip * DECODER_FLAT_HIDDEN..prev.rows * DECODER_FLAT_HIDDEN],
                        );
                    }
                    if prev.parity == 0 {
                        scratch_arena.reset();
                    } else {
                        scratch_b.reset();
                    }
                }
                if let Some(buffer) = pending.take() {
                    running = Some(Running {
                        in_flight: buffer.commit(),
                        stats: encoded.stats,
                        started: encoded.started,
                        encode_s: encoded.encode_s,
                        rows,
                        offset: *offset,
                        parity,
                    });
                }
                self.history.extend_from_slice(chunk);
                *offset += rows;
                parity ^= 1;
            }
            if let Some(prev) = running.take() {
                logits = self.prefill_batched_chunk_finish(
                    prev.rows, workspace, prev.in_flight, prev.stats, prev.started,
                    prev.encode_s, true,
                )?;
                if prev.offset + prev.rows > hidden_from {
                    let skip = hidden_from.saturating_sub(prev.offset);
                    hiddens.extend_from_slice(
                        &workspace.hyper.as_f32()
                            [skip * DECODER_FLAT_HIDDEN..prev.rows * DECODER_FLAT_HIDDEN],
                    );
                }
            }
            Ok(())
        })();
        // Never leave a chunk running on error (its buffers are freed below).
        if let Some(prev) = running.take() {
            let _ = prev.in_flight.wait();
        }
        workspace.tokens = tokens[0].clone();
        workspace.qsa_workspace.rope_tables = rope[0].clone();
        scratch_arena.reset();
        result?;
        Ok(logits)
    }

    /// IDXp: encode one batched prefill chunk into a command buffer that is
    /// not committed yet. Host writes go to `workspace.tokens`,
    /// `workspace.qsa_workspace.rope_tables` and `scratch_arena` (PLE): the
    /// pipelined loop double-buffers exactly those.
    fn prefill_batched_chunk_encode(
        &mut self,
        ids: &[u32],
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
        vision_patches: Option<&[(usize, &[f32])]>,
    ) -> Result<EncodedChunk> {
        self.settle_restore()?;
        let rows = ids.len();
        ensure!(
            rows >= crate::prefill::MIN_BATCH_ROWS && rows <= workspace.capacity,
            "prefill batched: chunk inválido ({rows})"
        );

        let mut tokens = crate::prefill::slice_f32(&workspace.tokens, 0, rows)?;
        crate::prefill::fill_u32(&mut tokens, ids)?;
        let mut embedded = crate::prefill::slice_f32(&workspace.embedded, 0, rows * GDN_HIDDEN)?;
        let hyper = crate::prefill::slice_f32(&workspace.hyper, 0, rows * DECODER_FLAT_HIDDEN)?;
        let block_out = crate::prefill::slice_f32(&workspace.block_out, 0, rows * GDN_HIDDEN)?;

        let chunk_started = std::time::Instant::now();
        crate::prefill::idxn::refresh_flags();
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        k_elem::embed_rows(
            &mut rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &tokens,
            &embedded,
            GDN_HIDDEN,
        )?;
        // S10b: injeção de visão — materializa o embedding de texto num
        // commit curto (buffer `StorageModeShared`), sobrescreve as linhas de
        // imagem no host e continua as 40 camadas num recorder novo. Sem
        // patches, o fluxo é idêntico ao atual (um único command buffer).
        if let Some(patches) = vision_patches.filter(|patches| !patches.is_empty()) {
            rec.commit_and_wait()?;
            for &(row, patch) in patches {
                let start = row * GDN_HIDDEN;
                ensure!(
                    patch.len() == GDN_HIDDEN && start + GDN_HIDDEN <= embedded.elements(),
                    "vision patch inválido no chunk (row {row}, patch {} floats)",
                    patch.len()
                );
                embedded.as_f32_mut()[start..start + GDN_HIDDEN].copy_from_slice(patch);
            }
            rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
        }
        k_elem::tile_embed(&mut rec, &embedded, &hyper, GDN_HIDDEN, 4)?;

        let debug_layers = crate::config::v12_debug_layers()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(self.layers.len());
        let profile_layers = crate::config::v12_profile_layers();
        let legacy_indexer_prefill = self.legacy_indexer_prefill;
        if self.prefill_layer_weights.is_none() {
            self.prefill_layer_weights =
                Some(PrefillLayerWeights::open(&self.gpu_pack, &self.layers)?);
        }
        let prefill_weights = self
            .prefill_layer_weights
            .as_ref()
            .expect("prefill layer weights just initialized");
        for (layer_index, layer) in self.layers.iter_mut().enumerate().take(debug_layers) {
            let stage_started = std::time::Instant::now();
            if layer.ple.is_some() {
                let ple_output = crate::prefill::ple_layer(
                    &mut rec,
                    scratch_arena,
                    &self.cpu_pack,
                    &self.gpu_pack,
                    layer_index,
                    &hyper,
                    ids,
                    &mut workspace.ple_workspace,
                )?;
                k_elem::add_rp(&mut rec, &hyper, &ple_output, &hyper)?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "ple")?;
            }

            let hc_outputs = HcOutputs {
                mixed: crate::prefill::slice_f32(
                    &workspace.hc_outputs.mixed,
                    0,
                    rows * GDN_HIDDEN,
                )?,
                inject: crate::prefill::slice_f32(
                    &workspace.hc_outputs.inject,
                    0,
                    rows * 4,
                )?,
            };
            let attn_in = if let Some(hc) = prefill_weights.hc[layer_index].as_ref() {
                crate::prefill::hc_read(
                    &mut rec,
                    &hc.0,
                    &hyper,
                    &workspace.hc_workspace,
                    &hc_outputs,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_read")?;
                hc_outputs.mixed.clone()
            } else {
                hyper.clone()
            };
            match &mut layer.attention {
                Attention::Gdn { block: _, state } => {
                    let weights = prefill_weights.gdn[layer_index]
                        .as_ref()
                        .expect("prefill: gdn weights ausente");
                    crate::prefill::gdn_layer(
                        &mut rec,
                        weights,
                        &attn_in,
                        &block_out,
                        state,
                        &workspace.gdn_workspace,
                        &workspace.qmm_partials,
                        rows,
                    )?;
                }
                Attention::Qsa(block) => {
                    if block.indexer_enabled() && !legacy_indexer_prefill {
                        // IDXm: projeções `qmm` da V12 + indexer + atenção
                        // esparsa (blocos escolhidos e cauda incompleta).
                        let weights = prefill_weights.qsa[layer_index]
                            .as_ref()
                            .expect("prefill: qsa weights ausente");
                        let indexer_ws = workspace
                            .indexer
                            .as_ref()
                            .context("prefill em lote: workspace sem scratch do indexer")?;
                        crate::prefill::qsa_layer_sparse(
                            &mut rec,
                            weights,
                            block,
                            &attn_in,
                            &block_out,
                            &workspace.qsa_workspace,
                            indexer_ws,
                            &workspace.qmm_partials,
                            rows,
                        )?;
                    } else if block.indexer_enabled() {
                        // Caminho pré-IDXm (A/B: `LLMH_IDXM_LEGACY_QSA=1`):
                        // `BlkQsa::forward_rows` com as projeções do MLX.
                        block.forward_rows(
                            &mut rec,
                            &attn_in,
                            &block_out,
                            &workspace.qsa_workspace,
                            rows,
                            crate::blk_qsa::AttnMode::Unfused,
                        )?;
                    } else {
                        let weights = prefill_weights.qsa[layer_index]
                            .as_ref()
                            .expect("prefill: qsa weights ausente");
                        crate::prefill::qsa_layer(
                            &mut rec,
                            weights,
                            block.cache_mut(),
                            &attn_in,
                            &block_out,
                            &workspace.qsa_workspace,
                            &workspace.qmm_partials,
                            rows,
                        )?;
                    }
                }
            }
            if let Some(attn_hc) = layer.attn_hc.as_ref() {
                attn_hc.write(
                    &mut rec,
                    &hyper,
                    &block_out,
                    &hc_outputs.inject,
                    &hyper,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_write")?;
            } else {
                k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
            }
            if profile_layers {
                rec.commit_and_wait()?;
                eprintln!("V12 layer {layer_index} attn: {:.3}s", stage_started.elapsed().as_secs_f64());
                rec = Recorder::new(&self.ctx, &self.pipelines);
                rec.begin_step()?;
            }

            let mlp_in = if let Some(hc) = prefill_weights.hc[layer_index].as_ref() {
                crate::prefill::hc_read(
                    &mut rec,
                    &hc.1,
                    &hyper,
                    &workspace.hc_workspace,
                    &hc_outputs,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_read")?;
                hc_outputs.mixed.clone()
            } else {
                hyper.clone()
            };
            let weights = &prefill_weights.moe[layer_index];
            crate::prefill::moe_layer(
                &mut rec,
                weights,
                &mlp_in,
                &block_out,
                &workspace.moe_workspace,
                &workspace.qmm_partials,
                rows,
            )?;
            if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
                mlp_hc.write(
                    &mut rec,
                    &hyper,
                    &block_out,
                    &hc_outputs.inject,
                    &hyper,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_write")?;
            } else {
                k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
            }
            if profile_layers {
                rec.commit_and_wait()?;
                eprintln!("V12 layer {layer_index} moe: {:.3}s", stage_started.elapsed().as_secs_f64());
                rec = Recorder::new(&self.ctx, &self.pipelines);
                rec.begin_step()?;
            }
        }

        // O lm_head é avaliado só na última linha do chunk: é o único ponto
        // observável do prefill e evita materializar T x vocab logits.
        let last = crate::prefill::slice_f32(
            &workspace.hyper,
            (rows - 1) * DECODER_FLAT_HIDDEN,
            DECODER_FLAT_HIDDEN,
        )?;
        self.top.step(
            &mut rec,
            &last,
            &self.hc_workspace,
            &self.top_outputs,
            &self.argmax,
            1,
        )?;
        let encode_s = chunk_started.elapsed().as_secs_f64();
        let buffer = rec.take_uncommitted()?;
        Ok(EncodedChunk {
            buffer,
            stats: rec.stats(),
            started: chunk_started,
            encode_s,
        })
    }

    /// IDXp: wait for a committed prefill chunk and record its stats. With
    /// `read_outputs`, copy its last hidden row and return its logits (only
    /// valid while no later chunk is running on the GPU).
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched_chunk_finish(
        &mut self,
        rows: usize,
        workspace: &crate::prefill::PrefillWorkspace,
        in_flight: InFlightCommandBuffer,
        stats: RecorderStats,
        chunk_started: Instant,
        encode_s: f64,
        read_outputs: bool,
    ) -> Result<Vec<f32>> {
        let trace = crate::config::v17_trace();
        let (gpu_s, wait_ns) = in_flight.wait()?;
        let mut stats = stats;
        stats.commit_wait_ns += wait_ns;
        if trace {
            // IDXr: pico de memória por chunk (diagnóstico do chunk 1024 em 32K).
            let (fp, fp_peak) = crate::prefill::idxr::phys_footprint().unwrap_or((0, 0));
            eprintln!(
                "V17 chunk rows={rows} encode={:.1}ms wall={:.1}ms gpu={:.1}ms footprint={:.3}GiB peak={:.3}GiB",
                encode_s * 1e3,
                chunk_started.elapsed().as_secs_f64() * 1e3,
                gpu_s.unwrap_or(0.0) * 1e3,
                fp as f64 / (1u64 << 30) as f64,
                fp_peak as f64 / (1u64 << 30) as f64
            );
        }
        self.last_stats = stats;
        self.last_gpu_seconds = gpu_s;
        crate::prefill::idxn::record_chunk_gpu(gpu_s.unwrap_or(0.0));
        self.last_host_prep_ns = 0;
        ensure!(
            self.last_stats.command_buffers == 1 || crate::blk_qsa::idxm_profile_enabled(),
            "prefill batched usou {} command buffers",
            self.last_stats.command_buffers
        );
        if !read_outputs {
            return Ok(Vec::new());
        }
        let last_hidden = crate::prefill::slice_f32(
            &workspace.hyper,
            (rows - 1) * DECODER_FLAT_HIDDEN,
            DECODER_FLAT_HIDDEN,
        )?;
        self.hyper
            .as_f32_mut()
            .copy_from_slice(last_hidden.as_f32());
        Ok(self.top_outputs.logits.as_f32().to_vec())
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
        self.settle_restore()?;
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
        self.settle_restore()?;
        validate_prefill_ids(ids, self.vocab_size)?;
        self.reset();
        // A/B: batched prefill (V12) por config/env; default conserva token-a-token.
        if !all_logits
            && ids.len() >= crate::prefill::MIN_BATCH_ROWS
            && self.prefill_cfg.path == crate::prefill::PrefillPathStrategy::Batched
        {
            let (logits, _hiddens) = self.prefill_batched_with_hidden_from(ids, usize::MAX)?;
            return Ok(logits);
        }
        if !all_logits && ids.len() > 1 && self.encode_mode == EncodeMode::PlanConcurrent {
            return self.prefill_double_buffered(ids);
        }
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

    /// Double-buffered prefill: while the GPU executes token `n`, the CPU
    /// prepares host inputs (`token`, RoPE, PLE sidecar gather) and encodes
    /// token `n + 1` into the opposite buffer slot, eliminating the host-encode
    /// bubble between consecutive tokens.
    fn prefill_double_buffered(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.settle_restore()?;
        let mut in_flight: [Option<(InFlightCommandBuffer, RecorderStats, u128)>; 2] = [None, None];
        let mut last_slot = 0usize;

        for (pos0, &id) in ids.iter().enumerate() {
            let slot = pos0 & 1;
            if let Some((cb, _stats, _prep)) = in_flight[slot].take() {
                let _ = cb.wait()?;
            }
            let (cb, stats, prep_ns) = autoreleasepool(|_| -> Result<_> {
                let prep_started = Instant::now();
                let plan = self.plan.as_mut().context("decode plan missing")?;
                plan.prepare_inputs(id, pos0, slot)?;
                let prep_ns = prep_started.elapsed().as_nanos();

                let mut rec = Recorder::new_concurrent(&self.ctx, &self.pipelines);
                rec.set_unretained_references(true);
                rec.begin_step()?;
                plan.encode_step(&mut rec, pos0, slot)?;
                let cb = rec.commit_in_flight()?;
                let stats = rec.stats();
                ensure!(
                    stats.command_buffers == 1,
                    "token used {} command buffers instead of one",
                    stats.command_buffers
                );
                Ok((cb, stats, prep_ns))
            })?;
            in_flight[slot] = Some((cb, stats, prep_ns));
            last_slot = slot;
            self.history.push(id);
        }

        // Wait for the older in-flight token first, then the final token whose
        // logits and stats are returned.
        let prev_slot = 1 - last_slot;
        if let Some((cb, _, _)) = in_flight[prev_slot].take() {
            let _ = cb.wait()?;
        }
        if let Some((cb, mut stats, prep_ns)) = in_flight[last_slot].take() {
            let (gpu_s, wait_ns) = cb.wait()?;
            stats.commit_wait_ns += wait_ns;
            self.last_stats = stats;
            self.last_gpu_seconds = gpu_s;
            self.last_host_prep_ns = prep_ns;
        }
        Ok(self.top_outputs.logits.as_f32().to_vec())
    }

    fn forward_token(&mut self, id: u32) -> Result<Vec<f32>> {
        self.settle_restore()?;
        debug_assert!((id as usize) < self.vocab_size);
        ensure!(
            self.pending_verify.is_none(),
            "decode called while a verify window is still uncommitted; call commit() first"
        );
        match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => {
                self.forward_token_planned(id, crate::verify::CopyLogits::Yes)
            }
            EncodeMode::LegacySerial => self.forward_token_legacy(id, crate::verify::CopyLogits::Yes),
        }
    }

    /// Greedy AR/fallback decode: same forward pass and state transitions as
    /// [`Self::forward_token`], but skips the `[vocab]` host logits copy and
    /// returns only the GPU argmax already written to `top_outputs.tokens[0]`.
    fn forward_token_greedy(&mut self, id: u32) -> Result<u32> {
        self.settle_restore()?;
        debug_assert!((id as usize) < self.vocab_size);
        ensure!(
            self.pending_verify.is_none(),
            "decode called while a verify window is still uncommitted; call commit() first"
        );
        match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => {
                self.forward_token_planned(id, crate::verify::CopyLogits::No)?;
            }
            EncodeMode::LegacySerial => {
                self.forward_token_legacy(id, crate::verify::CopyLogits::No)?;
            }
        }
        Ok(self.top_outputs.tokens.as_u32()[0])
    }

    fn forward_token_planned(&mut self, id: u32, copy_logits: crate::verify::CopyLogits) -> Result<Vec<f32>> {
        let pos0 = self.history.len();
        let concurrent = self.encode_mode == EncodeMode::PlanConcurrent;
        autoreleasepool(|_| {
            let prep_started = Instant::now();
            let plan = self.plan.as_mut().context("decode plan missing")?;
            plan.prepare_inputs(id, pos0, 0)?;
            let prep_ns = prep_started.elapsed().as_nanos();
            host_prof::add_ns(host_prof::AR_PLE_PREP, prep_ns as u64);

            let encode_started = Instant::now();
            let mut rec = if concurrent {
                Recorder::new_concurrent(&self.ctx, &self.pipelines)
            } else {
                Recorder::new(&self.ctx, &self.pipelines)
            };
            rec.set_unretained_references(true);
            rec.begin_step()?;
            plan.encode_step(&mut rec, pos0, 0)?;
            host_prof::add_since(host_prof::AR_ENCODE, encode_started);
            let wait_started = Instant::now();
            rec.commit_and_wait()?;
            host_prof::add_since(host_prof::AR_COMMIT_WAIT, wait_started);
            self.last_stats = rec.stats();
            self.last_gpu_seconds = rec.gpu_seconds();
            if let Some(gpu) = self.last_gpu_seconds {
                host_prof::add_ns(host_prof::AR_GPU, (gpu * 1e9) as u64);
            }
            self.last_host_prep_ns = prep_ns;
            ensure!(
                self.last_stats.command_buffers == 1,
                "token used {} command buffers instead of one",
                self.last_stats.command_buffers
            );
            if copy_logits.yes() {
                let copy_started = Instant::now();
                let logits = self.top_outputs.logits.as_f32().to_vec();
                host_prof::add_since(host_prof::AR_LOGITS_COPY, copy_started);
                Ok(logits)
            } else {
                Ok(Vec::new())
            }
        })
    }

    fn forward_token_legacy(&mut self, id: u32, copy_logits: crate::verify::CopyLogits) -> Result<Vec<f32>> {
        autoreleasepool(|_| {
            self.scratch_arena.reset();
            self.token.as_bytes_mut()[..4].copy_from_slice(&id.to_le_bytes());
            let debug = llmh_debug_enabled() && self.history.is_empty();
            if debug {
                eprintln!(
                    "[LLMH_DEBUG] === forward_token_legacy token_id={} pos0={} ===",
                    id,
                    self.history.len()
                );
            }
            let mut rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
            if let Some(emb) = self.vision_embed_next.take() {
                ensure!(emb.len() == GDN_HIDDEN, "vision embed len {} != {GDN_HIDDEN}", emb.len());
                self.embedded.as_f32_mut()[..GDN_HIDDEN].copy_from_slice(&emb);
            } else {
                k_elem::embed_rows(
                    &mut rec,
                    &self.embed_weight,
                    &self.embed_scales,
                    &self.embed_biases,
                    &self.token,
                    &self.embedded,
                    GDN_HIDDEN,
                )?;
            }
            if debug {
                k_elem::tile_embed(&mut rec, &self.embedded, &self.hyper, GDN_HIDDEN, 4)?;
                rec.commit_and_wait()?;
                dump_f32_stats("embedding (embedded)", self.embedded.as_f32());
                let hyper0 = self.hyper.as_f32();
                let n = GDN_HIDDEN.min(hyper0.len());
                dump_f32_stats("embedding_tiled (hyper first block)", &hyper0[..n]);

                let mut rec2 = Recorder::new(&self.ctx, &self.pipelines);
                rec2.begin_step()?;
                let n_layers = self.layers.len();
                for li in 0..n_layers {
                    let layer = &mut self.layers[li];
                    encode_layer(
                        layer,
                        &mut rec2,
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
                    if li <= 3 {
                        rec2.commit_and_wait()?;
                        let h = self.hyper.as_f32();
                        let hn = GDN_HIDDEN.min(h.len());
                        dump_f32_stats(&format!("after layer {li} hyper[0..{hn}]"), &h[..hn]);
                        let kind = match &self.layers[li].attention {
                            Attention::Gdn { .. } => "gdn",
                            Attention::Qsa(_) => "qsa",
                        };
                        eprintln!("[LLMH_DEBUG] layer {li} kind={kind}");
                        dump_f32_stats(&format!("layer {li} hc_mixed_in"), self.hc_outputs.mixed.as_f32());
                        dump_f32_stats(&format!("layer {li} hc_inject"), self.hc_outputs.inject.as_f32());
                        if matches!(self.layers[li].attention, Attention::Gdn { .. }) {
                            dump_f32_stats(&format!("layer {li} gdn.q"), self.gdn_workspace.q.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.k"), self.gdn_workspace.k.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.v"), self.gdn_workspace.v.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.z"), self.gdn_workspace.z.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.a"), self.gdn_workspace.a.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.b"), self.gdn_workspace.b.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.g"), self.gdn_workspace.g.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.y"), self.gdn_workspace.y.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.normed"), self.gdn_workspace.normed.as_f32());
                            dump_f32_stats(&format!("layer {li} gdn.gated"), self.gdn_workspace.gated.as_f32());
                        } else {
                            dump_f32_stats(&format!("layer {li} qsa.q_post"), self.qsa_workspace.q_post.as_f32());
                            dump_f32_stats(&format!("layer {li} qsa.k_post"), self.qsa_workspace.k_post.as_f32());
                            dump_f32_stats(&format!("layer {li} qsa.v"), self.qsa_workspace.v.as_f32());
                            dump_f32_stats(&format!("layer {li} qsa.q_raw"), self.qsa_workspace.q_raw.as_f32());
                            dump_f32_stats(&format!("layer {li} qsa.k_raw"), self.qsa_workspace.k_raw.as_f32());
                            dump_f32_stats(&format!("layer {li} qsa.attended"), self.qsa_workspace.attended.as_f32());
                            dump_f32_stats(&format!("layer {li} qsa.gate"), self.qsa_workspace.gate.as_f32());
                        }
                        dump_f32_stats(&format!("layer {li} block_out"), self.block_out.as_f32());
                        rec2 = Recorder::new(&self.ctx, &self.pipelines);
                        rec2.begin_step()?;
                    }
                }
                self.top.step(
                    &mut rec2,
                    &self.hyper,
                    &self.hc_workspace,
                    &self.top_outputs,
                    &self.argmax,
                    1,
                )?;
                rec2.commit_and_wait()?;
                self.last_stats = RecorderStats::default();
                self.last_gpu_seconds = None;
                self.last_host_prep_ns = 0;
                let logits = self.top_outputs.logits.as_f32().to_vec();
                dump_f32_stats("logits", &logits);
                return Ok(logits);
            }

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
            self.last_host_prep_ns = 0;
            ensure!(
                self.last_stats.command_buffers == 1,
                "token used {} command buffers instead of one",
                self.last_stats.command_buffers
            );
            if copy_logits.yes() {
                Ok(self.top_outputs.logits.as_f32().to_vec())
            } else {
                Ok(Vec::new())
            }
        })
    }

    /// Greedy decode of `id` returning only the argmax token, without the
    /// `[vocab]` host logits copy that [`Self::forward_token`] performs (the
    /// GPU already wrote the argmax to `self.top_outputs.tokens[0]`). Mirrors
    /// [`LmEngine::decode`]'s history/cache bookkeeping for the same token.
    pub fn decode_greedy(&mut self, id: u32) -> Result<u32> {
        validate_decode_id(id, self.history.len(), self.vocab_size)?;
        let token = self.forward_token_greedy(id)?;
        self.history.push(id);
        if self.plan.is_some() {
            self.sync_qsa_cache_lengths_after_decode();
        } else {
            self.sync_qsa_cache_lengths();
        }
        Ok(token)
    }

    /// Clear sequence state while retaining all weights, allocations, and the
    /// pre-resolved decode plan.
    pub fn reset(&mut self) {
        if let Err(error) = self.settle_restore() {
            eprintln!("MetalEngine::reset: pending GDN rollback failed: {error:#}");
        }
        self.history.clear();
        self.pending_verify = None;
        for layer in &mut self.layers {
            layer.reset();
        }
        if let Some(plan) = self.plan.as_mut() {
            plan.reset();
        }
        self.last_stats = RecorderStats::default();
        self.last_gpu_seconds = None;
        self.last_host_prep_ns = 0;
    }

    /// Lazily compile and pre-allocate V14 speculative verify plans (`r ∈ {2,3,4}`).
    pub fn prepare_verify(&mut self) -> Result<()> {
        if self.verify_state.is_some() {
            return Ok(());
        }
        let layer_refs: Vec<crate::verify::LayerStateRef<'_>> = self
            .layers
            .iter()
            .map(|layer| match &layer.attention {
                Attention::Gdn { state, .. } => crate::verify::LayerStateRef::Gdn {
                    state,
                    ple: layer.ple.as_ref(),
                },
                Attention::Qsa(block) => crate::verify::LayerStateRef::Qsa { block },
            })
            .collect();
        let state = crate::verify::VerifyState::build_opts(
            &self.ctx,
            &self.gpu_pack,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            self.vocab_size,
            &layer_refs,
            self.idxo_chain,
        )?;
        self.verify_state = Some(Box::new(state));
        Ok(())
    }

    /// IDXj: promise that the next `verify*` will be committed with
    /// `n_accept >= 1`, so it may skip the 2 MiB/layer GDN checkpoint of the
    /// pre-verify state. `commit(0)` after such a verify is an error. Applies
    /// to the next verify only. `LLMH_VERIFY_SLOT0=1` keeps the checkpoint.
    pub fn skip_slot0_checkpoint_once(&mut self) {
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| crate::config::verify_slot0());
        self.verify_skip_slot0_once = !keep;
    }

    /// IDXk: wait for a rollback committed by `commit_deferred`, if any.
    pub fn settle_restore(&self) -> Result<()> {
        let pending = self
            .pending_restore
            .lock()
            .map_err(|_| anyhow::anyhow!("pending_restore mutex poisoned"))?
            .take();
        if let Some(buffer) = pending {
            buffer.wait()?;
        }
        Ok(())
    }

    /// IDXj (A/B diagnostics): swap the compiled verify state with `other`
    /// (`None` forces a rebuild on the next verify, re-reading env switches).
    /// Only valid between `commit` and the next `verify`.
    pub fn swap_verify_state(
        &mut self,
        other: Option<Box<crate::verify::VerifyState>>,
    ) -> Result<Option<Box<crate::verify::VerifyState>>> {
        self.settle_restore()?;
        ensure!(self.pending_verify.is_none(), "swap_verify_state with a pending verify");
        Ok(std::mem::replace(&mut self.verify_state, other))
    }

    /// Plan summary `(dispatches_1pass, waves_1pass, barriers_1pass)` for verify width `r`.
    pub fn verify_plan_stats(&self, rows: usize) -> Option<(usize, usize, usize)> {
        self.verify_state
            .as_ref()
            .and_then(|v| v.plan_stats(rows))
    }

    /// Profile every kernel in the verify plan for `rows` at `pos0` using GPU timestamps.
    pub fn profile_verify_kernels(
        &mut self,
        rows: usize,
        pos0: usize,
    ) -> Result<Vec<(String, usize, f64)>> {
        self.settle_restore()?;
        self.prepare_verify()?;
        let state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;
        state.profile_kernels(&self.ctx, rows, pos0)
    }

    /// Speculative trunk verification of width `r ∈ {2, 3, 4}` (V14).
    ///
    /// Returns row-major logits `[r * vocab]`. Must be followed by [`commit`]
    /// (or [`commit_with_mtp`]) before the next `decode` or `verify`.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self.verify_tokens(tokens)?.logits)
    }

    /// Speculative trunk verification returning logits, GPU argmax tokens,
    /// pre-mixer hidden states (for V15 MTP history), and GPU timing stats.
    pub fn verify_tokens(&mut self, tokens: &[u32]) -> Result<crate::verify::VerifyResult> {
        self.verify_tokens_impl(tokens, crate::verify::CopyLogits::Yes)
    }

    /// Greedy speculative trunk verification skipping the `[r * vocab]` host
    /// logits copy (returns `argmax_tokens` + `pre_mixer_hidden` bit-identical
    /// to [`verify_tokens`]; V15 minimal wiring per Emenda E9).
    pub fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<crate::verify::VerifyResult> {
        self.verify_tokens_impl(tokens, crate::verify::CopyLogits::No)
    }

    /// Non-greedy speculative trunk verification returning only the GPU top-`k`
    /// `(token_id, logit)` candidates per row (`160 B/row` for `k = 20`),
    /// skipping the `[r * vocab]` host logits copy (S8c).
    pub fn verify_tokens_topk(
        &mut self,
        tokens: &[u32],
        k: usize,
    ) -> Result<crate::verify::VerifyResult> {
        self.verify_tokens_impl(tokens, crate::verify::CopyLogits::TopK(k))
    }

    fn verify_tokens_impl(
        &mut self,
        tokens: &[u32],
        copy_logits: crate::verify::CopyLogits,
    ) -> Result<crate::verify::VerifyResult> {
        self.verify_rows_impl(tokens.len(), copy_logits, &mut || Ok(tokens.to_vec()))
    }

    /// IDXi: greedy verify of width `rows` whose tokens come from `tokens`,
    /// called only after the verify command buffer has been encoded.
    ///
    /// The speculative loop passes a closure that waits for the in-flight MTP
    /// draft, so encoding the verify overlaps the draft on the GPU. Same GPU
    /// work, inputs and state transitions as [`Self::verify_tokens_greedy`].
    pub fn verify_tokens_greedy_with(
        &mut self,
        rows: usize,
        tokens: &mut dyn FnMut() -> Result<Vec<u32>>,
    ) -> Result<crate::verify::VerifyResult> {
        self.verify_rows_impl(rows, crate::verify::CopyLogits::No, tokens)
    }

    /// IDXp: `(argmax tokens, pre-mixer hidden)` GPU views of the verify
    /// workspace (see [`crate::verify::VerifyState::idxp_outputs`]).
    pub fn verify_output_views(&self) -> Option<(crate::arena::BufView, crate::arena::BufView)> {
        let state = self.verify_state.as_ref()?;
        let (tokens, hyper) = state.idxp_outputs();
        Some((tokens.clone(), hyper.clone()))
    }

    /// IDXp (A/B in one process): pipelined batched prefill on/off.
    pub fn set_prefill_pipeline(&mut self, on: bool) {
        self.idxp_prefill_pipe = on;
        self.prefill_cfg.pipe = if on {
            crate::prefill::PrefillPipeStrategy::On
        } else {
            crate::prefill::PrefillPipeStrategy::Off
        };
    }

    pub fn prefill_pipeline(&self) -> bool {
        self.idxp_prefill_pipe && self.prefill_cfg.pipe.enabled()
    }

    /// Config de prefill efetiva (selecionada na abertura; sem env no hot path).
    pub fn prefill_config(&self) -> crate::prefill::PrefillConfig {
        self.prefill_cfg
    }

    /// A/B em processo: troca a config de prefill (chunk/pipe/gdn/moe).
    pub fn set_prefill_config(&mut self, cfg: crate::prefill::PrefillConfig) {
        self.prefill_cfg = cfg;
        self.idxp_prefill_pipe = cfg.pipe.enabled();
    }

    /// IDXo: whether the chained verify is on.
    pub fn chained_verify_enabled(&self) -> bool {
        self.idxo_chain && self.idxo_chain_active
    }

    /// IDXo (A/B in one process): switch the chained verify off/on between
    /// steps. Turning it on requires the plans built at open (not `LLMH_IDXO_CHAIN=0`).
    pub fn set_chained_verify(&mut self, on: bool) -> Result<()> {
        ensure!(!on || self.idxo_chain, "chained verify plans not built (LLMH_IDXO_CHAIN=0 at open)");
        self.idxo_chain_active = on;
        Ok(())
    }

    /// IDXo: greedy verify of `[last, drafts...]` sent to the GPU before the
    /// draft finishes. The `rows - 1` draft tokens are copied on the GPU from
    /// `draft_srcs` (`(buffer, offset)` of one u32 each); `tokens` waits for
    /// the draft and returns all `rows` tokens (row 0 must be `last`). Same
    /// result and state as [`Self::verify_tokens_greedy_with`]. If `tokens`
    /// fails after the command buffer was sent, the verify ran with stale PLE
    /// rows: the engine is reset (a new prefill is required) and the error
    /// is returned.
    pub fn verify_tokens_greedy_chained(
        &mut self,
        rows: usize,
        last: u32,
        draft_srcs: &[(&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>, usize)],
        tokens_fn: &mut dyn FnMut() -> Result<Vec<u32>>,
    ) -> Result<crate::verify::VerifyResult> {
        self.settle_restore()?;
        ensure!(
            self.pending_verify.is_none(),
            "verify called while a previous verify window is still uncommitted; call commit() first"
        );
        ensure!(
            (crate::verify::MIN_VERIFY_ROWS..=crate::verify::MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {}..={}, got {rows}",
            crate::verify::MIN_VERIFY_ROWS,
            crate::verify::MAX_VERIFY_ROWS
        );
        let base_pos = self.history.len();
        if base_pos == 0 {
            return Err(EngineError::DecodeWithoutPrefill.into());
        }
        if base_pos + rows > self.max_context() {
            return Err(EngineError::ContextOverflow {
                operation: "verify",
                new_len: base_pos + rows,
                max_context: self.max_context(),
            }
            .into());
        }
        if (last as usize) >= self.vocab_size {
            return Err(EngineError::TokenOutOfVocabulary { id: last, vocab_size: self.vocab_size }.into());
        }
        self.prepare_verify()?;
        if self.idxo_event.is_none() {
            self.idxo_event = Some(backend::SharedEvent::new(&self.ctx)?);
        }
        self.idxo_event_value += 1;
        let value = self.idxo_event_value;

        let initial_ple_history = self.current_ple_history();
        let vocab_size = self.vocab_size;
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref());
        let rope_cache = self
            .plan
            .as_ref()
            .context("decode plan missing for RoPE table")?
            .rope_cache();
        let verify_state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;
        let event = self.idxo_event.as_ref().context("IDXo event missing")?;
        let mut inputs = || -> Result<(Vec<u32>, Option<Vec<f32>>)> {
            let tokens = tokens_fn()?;
            ensure!(
                tokens.len() == rows,
                "verify token source produced {} tokens, expected {rows}",
                tokens.len()
            );
            for &id in &tokens {
                if id as usize >= vocab_size {
                    return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
                }
            }
            let gather_started = Instant::now();
            let values = match ple {
                Some(ple) => Some(ple.embedding_with_history(&tokens, initial_ple_history)?.values),
                None => None,
            };
            host_prof::add_since(host_prof::VF_PLE_GATHER, gather_started);
            Ok((tokens, values))
        };
        let keep_slot0 = !std::mem::take(&mut self.verify_skip_slot0_once);
        let executed = verify_state.execute_chained(
            &self.ctx,
            rows,
            base_pos,
            rope_cache,
            crate::verify::KeepSlot0::from(keep_slot0),
            last,
            draft_srcs,
            event,
            value,
            &mut inputs,
        );
        let (result, tokens) = match executed {
            Ok(v) => v,
            Err(e) => {
                // The command buffer may have run with stale PLE rows.
                self.reset();
                return Err(e);
            }
        };
        self.finish_verify_window(base_pos, result, tokens, initial_ple_history)
    }

    /// Start reading the PLE sidecar pages for `ids` (continuing the current
    /// n-gram history) so a later gather does not fault on cold pages.
    /// Advisory only (IDXi); no state changes.
    pub fn prefetch_ple(&self, ids: &[u32]) {
        let history = self.current_ple_history();
        if let Some(ple) = self.layers.iter().find_map(|l| l.ple.as_ref()) {
            ple.prefetch_with_history(ids, history);
        }
    }

    /// Authoritative PLE n-gram history (kept in DecodePlan when planned, or
    /// in MetalLayer::ple when LegacySerial).
    fn current_ple_history(&self) -> [i64; model::ple::PLE_CONTEXT_LEN] {
        match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => self
                .plan
                .as_ref()
                .and_then(DecodePlan::ple_history)
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
            EncodeMode::LegacySerial => self
                .layers
                .iter()
                .find_map(|l| l.ple.as_ref().map(PleBlock::history))
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
        }
    }

    fn verify_rows_impl(
        &mut self,
        rows: usize,
        copy_logits: crate::verify::CopyLogits,
        tokens_fn: &mut dyn FnMut() -> Result<Vec<u32>>,
    ) -> Result<crate::verify::VerifyResult> {
        self.settle_restore()?;
        ensure!(
            self.pending_verify.is_none(),
            "verify called while a previous verify window is still uncommitted; call commit() first"
        );
        ensure!(
            (crate::verify::MIN_VERIFY_ROWS..=crate::verify::MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {}..={}, got {rows}",
            crate::verify::MIN_VERIFY_ROWS,
            crate::verify::MAX_VERIFY_ROWS
        );
        let base_pos = self.history.len();
        if base_pos == 0 {
            return Err(EngineError::DecodeWithoutPrefill.into());
        }
        if base_pos + rows > self.max_context() {
            return Err(EngineError::ContextOverflow {
                operation: "verify",
                new_len: base_pos + rows,
                max_context: self.max_context(),
            }
            .into());
        }

        self.prepare_verify()?;

        let initial_ple_history = self.current_ple_history();
        let vocab_size = self.vocab_size;
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref());
        let rope_cache = self
            .plan
            .as_ref()
            .context("decode plan missing for RoPE table")?
            .rope_cache();
        let verify_state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;

        // Runs after the verify command buffer is encoded, before commit.
        let mut inputs = || -> Result<(Vec<u32>, Option<Vec<f32>>)> {
            let tokens = tokens_fn()?;
            ensure!(
                tokens.len() == rows,
                "verify token source produced {} tokens, expected {rows}",
                tokens.len()
            );
            for &id in &tokens {
                if id as usize >= vocab_size {
                    return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
                }
            }
            let gather_started = Instant::now();
            let values = match ple {
                Some(ple) => Some(ple.embedding_with_history(&tokens, initial_ple_history)?.values),
                None => None,
            };
            host_prof::add_since(host_prof::VF_PLE_GATHER, gather_started);
            Ok((tokens, values))
        };
        let keep_slot0 = !std::mem::take(&mut self.verify_skip_slot0_once);
        let (result, tokens) = verify_state.execute_encode_first_opts(
            &self.ctx,
            rows,
            base_pos,
            rope_cache,
            copy_logits,
            crate::verify::KeepSlot0::from(keep_slot0),
            &mut inputs,
        )?;
        self.finish_verify_window(base_pos, result, tokens, initial_ple_history)
    }

    /// Host bookkeeping after a verify command buffer completed (shared by
    /// the plain and the IDXo chained verify).
    fn finish_verify_window(
        &mut self,
        base_pos: usize,
        result: crate::verify::VerifyResult,
        tokens: Vec<u32>,
        initial_ple_history: [i64; model::ple::PLE_CONTEXT_LEN],
    ) -> Result<crate::verify::VerifyResult> {
        let rows = tokens.len();
        let ple_histories = crate::verify::ple_prefix_histories(initial_ple_history, &tokens);

        let post_started = Instant::now();
        // Advance logical QSA cache lengths to `base_pos + rows` so `commit()`
        // performs an exact O(1) `truncate(base_pos + n_accept)`.
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                block.cache_mut().set_len(base_pos + rows)?;
                if let Some(ci8) = block.cache_i8_mut() {
                    ci8.set_len(base_pos + rows)?;
                }
                // IDXg: o verify esparso gravou as chaves cruas do indexer
                // nas linhas `base_pos..base_pos+rows`; o `commit` recua.
                block.sync_indexer(base_pos + rows);
            }
        }
        // Advance host PLE history to post-row `r-1` (rolled back by `commit`).
        let final_ple_history = *ple_histories.last().expect("ple_histories non-empty after verify");
        for layer in &mut self.layers {
            if let Some(ple) = layer.ple.as_mut() {
                ple.set_history(final_ple_history);
            }
        }
        if let Some(plan) = self.plan.as_mut() {
            plan.set_ple_history(final_ple_history);
        }

        self.last_stats = result.stats;
        self.last_gpu_seconds = result.gpu_seconds;
        self.pending_verify = Some(crate::verify::PendingVerify {
            base_pos,
            tokens: tokens.to_vec(),
            ple_histories,
        });
        host_prof::add_since(host_prof::VF_POST, post_started);
        Ok(result)
    }

    /// Commit `n_accept ∈ 0..=r` accepted tokens from the pending `verify()`
    /// window, rolling back GDN checkpoints, QSA KV caches, and PLE state for
    /// all rejected suffix tokens.
    pub fn commit(&mut self, n_accept: usize) -> Result<()> {
        self.commit_impl(n_accept, false)
    }

    /// IDXk: like [`Self::commit`], but a GDN rollback is committed to the
    /// GPU queue without waiting. The next trunk command buffer runs after it
    /// on the same queue; host-side state reads settle it first. Results are
    /// identical to `commit`. `LLMH_IDXK_SYNC_ROLLBACK=1` restores the wait.
    pub fn commit_deferred(&mut self, n_accept: usize) -> Result<()> {
        static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sync = *SYNC.get_or_init(|| {
            crate::config::idxk_sync_rollback()
        });
        self.commit_impl(n_accept, !sync)
    }

    fn commit_impl(&mut self, n_accept: usize, defer: bool) -> Result<()> {
        self.settle_restore()?;
        let pending = self
            .pending_verify
            .take()
            .context("commit called without a pending verify window")?;
        let rows = pending.tokens.len();
        ensure!(
            n_accept <= rows,
            "commit(n_accept={n_accept}) exceeds verified width r={rows}"
        );

        let target_len = pending.base_pos + n_accept;

        // 1. Truncate QSA KV caches (O(1) on host).
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                block.truncate(target_len)?;
            }
        }

        // 2. Restore GDN checkpoints + PLE conv state when any verified token is rejected.
        if n_accept < rows {
            let verify_state = self
                .verify_state
                .as_mut()
                .context("verify state missing during commit rollback")?;
            let mut gdn_states: Vec<&GdnStateGpu> = Vec::with_capacity(30);
            let mut ple_conv: Option<&mut BufView> = None;
            for layer in &mut self.layers {
                if let Some(ple) = layer.ple.as_mut() {
                    ple_conv = Some(ple.conv_state_mut());
                }
                if let Attention::Gdn { state, .. } = &layer.attention {
                    gdn_states.push(state);
                }
            }
            let in_flight =
                verify_state.restore_gdn_and_ple(&self.ctx, n_accept, &gdn_states, ple_conv, defer)?;
            if let Some(buffer) = in_flight {
                *self
                    .pending_restore
                    .lock()
                    .map_err(|_| anyhow::anyhow!("pending_restore mutex poisoned"))? = Some(buffer);
            }
        }

        // 3. Restore PLE n-gram history on both `PleBlock` and `DecodePlan`.
        let accepted_ple_history = pending.ple_histories[n_accept];
        for layer in &mut self.layers {
            if let Some(ple) = layer.ple.as_mut() {
                ple.set_history(accepted_ple_history);
            }
        }
        if let Some(plan) = self.plan.as_mut() {
            plan.set_ple_history(accepted_ple_history);
        }

        // 4. Advance logical token history by `n_accept`.
        self.history
            .extend_from_slice(&pending.tokens[..n_accept]);
        Ok(())
    }

    /// Commit `n_accept` trunk tokens and truncate an attached MTP draft head's
    /// KV cache to `mtp_keep_len` (contract: V14 §3 + SPEC-002).
    pub fn commit_with_mtp(
        &mut self,
        n_accept: usize,
        mtp: &mut crate::mtp::MtpHead,
        mtp_keep_len: usize,
    ) -> Result<()> {
        self.commit(n_accept)?;
        mtp.truncate_history(mtp_keep_len)
    }

    /// Read back the 40 layers' routed expert indices `[rows * 8]` from the latest
    /// `verify()` call (for measuring `U(r)`).
    pub fn last_verify_experts(&self) -> Result<Vec<Vec<u32>>> {
        let state = self
            .verify_state
            .as_ref()
            .context("verify has not been called yet")?;
        state.last_routed_experts()
    }

    /// Wall time (ms) of the latest rollback (`commit(n_accept < r)`).
    pub fn last_rollback_ms(&self) -> Option<f64> {
        self.verify_state
            .as_deref()
            .and_then(crate::verify::VerifyState::last_rollback_ms)
    }

    /// Snapshot of PLE conv state and n-gram history (for V14 state parity tests).
    pub fn ple_state_snapshot(&self) -> Option<(Vec<f32>, [i64; model::ple::PLE_CONTEXT_LEN])> {
        let conv = self
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref().map(|p| p.conv_state().as_f32().to_vec()))?;
        let history = match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => self
                .plan
                .as_ref()
                .and_then(DecodePlan::ple_history)
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
            EncodeMode::LegacySerial => self
                .layers
                .iter()
                .find_map(|l| l.ple.as_ref().map(PleBlock::history))
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
        };
        Some((conv, history))
    }

    /// Synchronize `BlkQsa::cache.len()` and its indexer cursor with
    /// `self.history.len()` (used after planned M=1 prefill/decode so state
    /// snapshots and verify/truncate agree).
    fn sync_qsa_cache_lengths(&mut self) {
        let len = self.history.len();
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                let _ = block.cache_mut().set_len(len);
                if block.cache_i8().is_some_and(|ci8| ci8.len() != len) {
                    if let Ok(bytes) = block.cache().snapshot_kv_bytes(len) {
                        if let Some(ci8) = block.cache_i8_mut() {
                            let _ = ci8.restore_from_bf16_bytes(len, &bytes);
                        }
                    }
                }
                block.sync_indexer(len);
            }
        }
    }

    /// O(1) cursor sync after planned `M=1` decode: `k_kv_append_i8` already
    /// wrote the new token into the GPU `int8` buffer, so re-quantizing the
    /// entire prefix from BF16 on every token would be O(n²).
    fn sync_qsa_cache_lengths_after_decode(&mut self) {
        let len = self.history.len();
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                let _ = block.cache_mut().set_len(len);
                if let Some(ci8) = block.cache_i8_mut() {
                    let _ = ci8.set_len(len);
                }
                block.sync_indexer(len);
            }
        }
    }
}

impl LmEngine for MetalEngine {
    fn reset(&mut self) {
        MetalEngine::reset(self);
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let logits = self.prefill_impl(ids, false)?;
        self.sync_qsa_cache_lengths();
        Ok(logits)
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        validate_decode_id(id, self.history.len(), self.vocab_size)?;
        let logits = self.forward_token(id)?;
        self.history.push(id);
        if self.plan.is_some() {
            self.sync_qsa_cache_lengths_after_decode();
        } else {
            self.sync_qsa_cache_lengths();
        }
        Ok(logits)
    }

    fn vocab(&self) -> usize {
        self.vocab()
    }

    fn max_context(&self) -> usize {
        self.max_context()
    }

    fn take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        Some(Box::new(self.prefix_snapshot()))
    }

    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        Some(Box::new(self.prefix_snapshot_full()))
    }

    fn prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        snap.downcast_ref::<PrefixSnapshot>()
            .map(PrefixSnapshot::byte_size)
            .unwrap_or(0)
    }

    fn prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        snap.downcast_ref::<PrefixSnapshot>()
            .map(PrefixSnapshot::has_full_kv)
            .unwrap_or(false)
    }

    fn ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        if self.batch_rt.is_some() {
            return Ok(true);
        }
        let (be, pool) = self.open_batch_engine(num_slots, cap_tokens)?;
        eprintln!(
            "batch_rt: initialized BatchSlotPool slots={num_slots} cap={cap_tokens} mem={:.1}MB",
            pool.memory_bytes() as f64 / (1024.0 * 1024.0)
        );
        self.batch_rt = Some((be, pool));
        Ok(true)
    }

    fn batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        let snap = snap
            .downcast_ref::<PrefixSnapshot>()
            .context("batch_import_snapshot: invalid snapshot type")?;
        let (_, pool) = self
            .batch_rt
            .as_mut()
            .context("batch_import_snapshot: batch pool not initialized")?;
        pool.import_snapshot(slot, snap)
    }

    fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        // Audit #2: re-seed the slot's suffix-automaton drafter from the new
        // request's prompt so stale lookup histories never carry over across
        // reused slots. Guarded by the packed flag so a disabled feature adds
        // no per-admission CPU work.
        if !crate::batch_spec::batch_spec_packed_enabled() {
            return;
        }
        let Some((_, pool)) = self.batch_rt.as_ref() else {
            return;
        };
        if slot >= pool.num_slots {
            return;
        }
        let spec_state = self
            .batch_spec_state
            .get_or_insert_with(|| crate::batch_spec::BatchSpecState::new(pool.num_slots));
        spec_state.reset_slot(slot, prompt_tokens);
    }

    fn batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        let (_, pool) = self.batch_rt.as_ref()?;
        pool.export_snapshot(slot)
            .ok()
            .map(|s| Box::new(s) as Box<dyn std::any::Any + Send>)
    }

    fn batch_step_logits(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_logits: batch pool not initialized");
        };
        let hists: Vec<_> = slot_ids
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple = self.gather_ple_for_batch(token_ids, &hists);
        let res = ple.and_then(|p| be.step(&mut pool, slot_ids, token_ids, p.as_deref()));
        self.batch_rt = Some((be, pool));
        res
    }

    fn batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_argmax: batch pool not initialized");
        };
        let hists: Vec<_> = slot_ids
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple = self.gather_ple_for_batch(token_ids, &hists);
        let res = ple.and_then(|p| be.step_argmax(&mut pool, slot_ids, token_ids, p.as_deref()));
        self.batch_rt = Some((be, pool));
        res
    }

    fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_spec_verify: batch pool not initialized");
        };

        // Lazily create the per-pool speculative state (audit #2): per-slot
        // draft histories, suffix automata and stats. `BatchSpecState` is
        // structurally slot-isolated; a fresh prompt on a reused slot simply
        // stops drafting until the slot's own generated tokens repeat a
        // >= `BATCH_SPEC_MIN_MATCH` suffix (`reset_slot` is a clean follow-up).
        if self.batch_spec_state.is_none() {
            self.batch_spec_state =
                Some(crate::batch_spec::BatchSpecState::new(pool.num_slots));
        }
        let pre_pos: Vec<u32> = slot_ids
            .iter()
            .map(|&s| pool.position(s as usize))
            .collect();

        let result: Result<Vec<Vec<u32>>> = (|| {
            let spec_state = self
                .batch_spec_state
                .as_mut()
                .expect("batch_spec_state initialized above");
            let outcomes =
                be.step_spec_verify(&mut pool, spec_state, slot_ids, last_tokens, max_depth)?;

            // A slot the engine rolled back sits at its exact pre-wave
            // position: replay must re-consume the pre-wave pending token
            // (`last_tokens[i]`) plus every emitted token except the final
            // one. Slots with `rollback == 0` advanced in place and need no
            // replay.
            let mut need_replay: Vec<Option<Vec<u32>>> = Vec::with_capacity(slot_ids.len());
            for (i, out) in outcomes.iter().enumerate() {
                if pool.position(slot_ids[i] as usize) == pre_pos[i] {
                    let mut queue = Vec::with_capacity(out.emitted.len());
                    queue.push(last_tokens[i]);
                    queue.extend_from_slice(&out.emitted[..out.emitted.len() - 1]);
                    need_replay.push(Some(queue));
                } else {
                    need_replay.push(None);
                }
            }

            if let Some(max_replay) = need_replay
                .iter()
                .filter_map(|q| q.as_ref())
                .map(|q| q.len())
                .max()
            {
                // Peers whose replay queue is shorter than `max_replay`
                // receive dummy feeds in the tail rounds: snapshot them so
                // those dummies never corrupt their evolved state.
                let rows = slot_ids.len();
                let mut saves: Vec<Option<crate::batch_engine::SlotStateSnapshot>> =
                    Vec::with_capacity(rows);
                for i in 0..rows {
                    let qlen = need_replay[i].as_ref().map_or(0, |q| q.len());
                    saves.push(if qlen < max_replay {
                        Some(pool.snapshot_slot_state(slot_ids[i] as usize)?)
                    } else {
                        None
                    });
                }
                for r in 0..max_replay {
                    let feed: Vec<u32> = (0..rows)
                        .map(|i| {
                            need_replay[i]
                                .as_ref()
                                .and_then(|q| q.get(r).copied())
                                .unwrap_or(0)
                        })
                        .collect();
                    be.step_argmax(&mut pool, slot_ids, &feed, None)?;
                }
                for snap in saves.iter().flatten() {
                    pool.restore_slot_state(snap)?;
                }
            }

            Ok(outcomes.into_iter().map(|o| o.emitted).collect())
        })();

        self.batch_rt = Some((be, pool));
        result
    }

    fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        let snap = snap
            .downcast_ref::<PrefixSnapshot>()
            .context("prefix snapshot type mismatch")?;
        self.restore_prefix_snapshot(snap)
    }

    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.settle_restore()?;
        validate_prefill_ids(ids, self.vocab_size)?;
        if ids.is_empty() {
            return Err(EngineError::EmptyPrefill.into());
        }
        if self.prefill_cfg.path == crate::prefill::PrefillPathStrategy::Batched
            && ids.len() >= crate::prefill::MIN_BATCH_ROWS
        {
            let mut arena = Arena::new(&self.ctx.device);
            let mut scratch_arena = Arena::new(&self.ctx.device);
            let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;
            // Seed workspace PLE state from live engine state so the continuation matches fresh prefill.
            let ple_hist = self.current_ple_history();
            workspace.ple_workspace.history = ple_hist;
            if let Some(ple) = self.layers.iter().find_map(|l| l.ple.as_ref()) {
                workspace
                    .ple_workspace
                    .conv_state
                    .as_f32_mut()
                    .copy_from_slice(ple.conv_state().as_f32());
            }
            let mut offset = 0usize;
            let mut result = Vec::new();
            while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
                let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
                let chunk = &ids[offset..offset + rows];
                result = self.prefill_batched_chunk(chunk, &mut workspace, &mut scratch_arena)?;
                let last_start = (rows - 1) * DECODER_FLAT_HIDDEN;
                let last_end = rows * DECODER_FLAT_HIDDEN;
                self.hyper
                    .as_f32_mut()
                    .copy_from_slice(&workspace.hyper.as_f32()[last_start..last_end]);
                self.history.extend_from_slice(chunk);
                offset += rows;
            }
            // Sync PLE state back into live layer + DecodePlan before any tail or decode.
            let ple_hist = workspace.ple_workspace.history;
            let ple_conv = workspace.ple_workspace.conv_state.as_f32();
            for layer in &mut self.layers {
                if let Some(ple) = layer.ple.as_mut() {
                    ple.conv_state_mut().as_f32_mut().copy_from_slice(ple_conv);
                    ple.set_history(ple_hist);
                }
            }
            if let Some(plan) = self.plan.as_mut() {
                plan.set_ple_history(ple_hist);
            }
            self.sync_qsa_cache_lengths();
            for &id in &ids[offset..] {
                result = self.forward_token(id)?;
                self.history.push(id);
            }
            self.sync_qsa_cache_lengths();
            return Ok(result);
        }
        let mut result = Vec::new();
        for &id in ids {
            result = self.forward_token(id)?;
            self.history.push(id);
        }
        self.sync_qsa_cache_lengths();
        Ok(result)
    }

    fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        MetalEngine::prefill_vision(self, ids, image_token_id, image_embeds)
    }
}

impl Drop for MetalEngine {
    fn drop(&mut self) {
        if let Err(error) = self.settle_restore() {
            eprintln!("MetalEngine::drop: pending GDN rollback failed: {error:#}");
        }
        // End every `'static` PLE borrow before `cpu_pack` can release its map.
        self.verify_state = None;
        self.plan = None;
        self.layers.clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn build_decode_plan(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    cpu_pack_ref: &'static Pack,
    layers: &mut [MetalLayer<'static>],
    arena: &mut Arena,
    scratch_arena: &mut Arena,
    token_slot0: &BufView,
    token_slot1: &BufView,
    embedded: &BufView,
    hyper: &BufView,
    block_out: &BufView,
    hc_workspace: &HcWorkspace,
    hc_outputs: &HcOutputs,
    gdn_workspace: &GdnWorkspace,
    qsa_workspace: &QsaWorkspace,
    rope_slot1: &BufView,
    moe_workspace: &mut MoeWorkspace,
    embed_weight: &GpuTensor,
    embed_scales: &GpuTensor,
    embed_biases: &GpuTensor,
    top: &TopHead,
    top_outputs: &TopOutputs,
    argmax: &ArgmaxScratch,
    fusion_config: FusionConfig,
    fusion_scratch: FusionScratch,
) -> Result<DecodePlan> {
    scratch_arena.reset();
    let mut cap = Recorder::new_capture(ctx, pipelines);
    cap.begin_step()?;
    k_elem::embed_rows(
        &mut cap,
        embed_weight,
        embed_scales,
        embed_biases,
        token_slot0,
        embedded,
        GDN_HIDDEN,
    )?;
    k_elem::tile_embed(&mut cap, embedded, hyper, GDN_HIDDEN, 4)?;

    let mut ple_slots = Vec::new();
    let mut two_pass_pairs = Vec::new();
    let mut qsa_layer_count = 0usize;
    for (layer_idx, layer) in layers.iter_mut().enumerate() {
        if let Some(ple) = layer.ple.as_mut() {
            let ple_output = ple.forward(&mut cap, scratch_arena, hyper, &[0])?;
            k_elem::add_rp(&mut cap, hyper, &ple_output.output, hyper)?;
            let slot1_emb = arena.alloc_f32(PLE_EMBED_DIM)?;
            ple_slots.push(PlePlanSlot::open(
                cpu_pack_ref,
                layer_idx,
                ple_output.embedding,
                slot1_emb,
            )?);
        }
        let attn_in = if let Some(attn_hc) = layer.attn_hc.as_ref() {
            attn_hc.read(&mut cap, hyper, hc_workspace, hc_outputs, 1)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        match &mut layer.attention {
            Attention::Gdn { block, state } => {
                block.decode(&mut cap, &attn_in, block_out, state, gdn_workspace)?;
            }
            Attention::Qsa(block) => {
                qsa_layer_count += 1;
                let keys = block.cache().keys().clone();
                let values = block.cache().values().clone();
                if !qsa_indexer_enabled() {
                    two_pass_pairs.push(DecodePlan::capture_qsa_two_pass(
                        ctx,
                        pipelines,
                        qsa_workspace,
                        &keys,
                        &values,
                    )?);
                }
                block.forward(&mut cap, &attn_in, block_out, qsa_workspace, 1)?;
            }
        }
        if let Some(attn_hc) = layer.attn_hc.as_ref() {
            attn_hc.write(&mut cap, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
        } else {
            k_elem::add_rp(&mut cap, hyper, block_out, hyper)?;
        }
        let mlp_in = if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
            mlp_hc.read(&mut cap, hyper, hc_workspace, hc_outputs, 1)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        layer
            .moe
            .decode(&mut cap, moe_workspace, &mlp_in, block_out)?;
        if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
            mlp_hc.write(&mut cap, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
        } else {
            k_elem::add_rp(&mut cap, hyper, block_out, hyper)?;
        }
    }
    top.step(&mut cap, hyper, hc_workspace, top_outputs, argmax, 1)?;

    // Reset any host-side sequence state mutated during capture (QSA cache len,
    // PLE history).
    for layer in layers.iter_mut() {
        layer.reset();
    }

    let captured_1pass = cap.take_captured();
    DecodePlan::build(
        captured_1pass,
        two_pass_pairs,
        [token_slot0.clone(), token_slot1.clone()],
        [qsa_workspace.rope_tables.clone(), rope_slot1.clone()],
        ple_slots,
        pipelines,
        fusion_config,
        fusion_scratch,
        Some(qsa_layer_count),
        qsa_context_cap(),
    )
}

#[allow(clippy::too_many_arguments)]
fn llmh_debug_enabled() -> bool {
    std::env::var_os("LLMH_DEBUG").is_some_and(|v| v == "1")
}

/// True when `history` already starts with the exact `snap_history` prefix, i.e.
/// the KV/indexer state for those tokens is still resident on GPU and a prefix
/// restore can skip the host→GPU byte copies and only rewind the cursors.
fn resident_prefix_matches(history: &[u32], snap_history: &[u32]) -> bool {
    !snap_history.is_empty()
        && history.len() >= snap_history.len()
        && history[..snap_history.len()] == snap_history[..]
}

fn dump_f32_stats(label: &str, data: &[f32]) {
    if data.is_empty() {
        eprintln!("[LLMH_DEBUG] {label}: empty");
        return;
    }
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut sum = 0.0f64;
    let mut sumsq = 0.0f64;
    let mut maxabs = 0.0f32;
    let mut maxabs_idx = 0usize;
    for (i, &v) in data.iter().enumerate() {
        if v.is_nan() {
            nan += 1;
            continue;
        }
        if v.is_infinite() {
            inf += 1;
            continue;
        }
        let a = v.abs();
        if a > maxabs {
            maxabs = a;
            maxabs_idx = i;
        }
        sum += v as f64;
        sumsq += (v as f64) * (v as f64);
    }
    let n = (data.len() - nan - inf) as f64;
    let mean = if n > 0.0 { sum / n } else { f64::NAN };
    let rms = if n > 0.0 { (sumsq / n).sqrt() } else { f64::NAN };
    let first8: Vec<f32> = data.iter().copied().take(8).collect();
    eprintln!(
        "[LLMH_DEBUG] {label}: n={} nan={} inf={} mean={:.6} rms={:.6} maxabs={:.6}@{} first8={:?}",
        data.len(), nan, inf, mean, rms, maxabs, maxabs_idx, first8
    );
}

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
    let attn_in = if let Some(attn_hc) = layer.attn_hc.as_ref() {
        attn_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
        hc_outputs.mixed.clone()
    } else {
        hyper.clone()
    };
    match &mut layer.attention {
        Attention::Gdn { block, state } => {
            block.decode(rec, &attn_in, block_out, state, gdn_workspace)?;
        }
        Attention::Qsa(block) => {
            block.forward(rec, &attn_in, block_out, qsa_workspace, 1)?;
        }
    }
    if let Some(attn_hc) = layer.attn_hc.as_ref() {
        attn_hc.write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
    } else {
        k_elem::add_rp(rec, hyper, block_out, hyper)?;
    }
    let mlp_in = if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
        mlp_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
        hc_outputs.mixed.clone()
    } else {
        hyper.clone()
    };
    layer
        .moe
        .decode(rec, moe_workspace, &mlp_in, block_out)?;
    if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
        mlp_hc.write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
    } else {
        k_elem::add_rp(rec, hyper, block_out, hyper)?;
    }
    Ok(())
}

fn layer_has_hc(pack: &GpuPack, layer: usize) -> bool {
    pack.tensor(&format!(
        "language_model.model.layers.{layer}.attn_hyper_connection.hc_norm.weight"
    ))
    .is_some()
}

fn is_hf_qwen35_moe(config: &model::config::ModelConfig) -> bool {
    if matches!(config.model_type.as_deref(), Some("qwen3_5_moe" | "qwen4_moe")) {
        return true;
    }
    config.architectures.as_ref().is_some_and(|archs| {
        archs.iter().any(|a| {
            matches!(
                a.as_str(),
                "Qwen3_5MoeForConditionalGeneration" | "Qwen4MoeForCausalLM" | "Qwen3MoeForCausalLM"
            )
        })
    })
}

fn validate_config(text: &model::config::TextConfig) -> Result<()> {
    // MTPLX keeps strict invariants; non-MTPLX models are allowed through so
    // tolerant loading can reach model-specific blockers (top/head/etc.).
    let mtplx = text.num_hidden_layers == NUM_LAYERS && text.hidden_size == GDN_HIDDEN;
    if mtplx {
        ensure!(
            text.layer_types.len() == NUM_LAYERS,
            "layer_types length mismatch"
        );
        if text.has_hyper_connections() {
            ensure!(text.hc_count == 4, "MetalEngine requires four HC streams");
            ensure!(text.hc_lowrank == 256, "MetalEngine requires HC low-rank 256");
        }
    } else {
        ensure!(text.num_hidden_layers > 0, "model must have at least one layer");
        ensure!(text.hidden_size > 0, "hidden_size must be non-empty");
    }
    ensure!(text.vocab_size > 0, "vocabulary must be non-empty");
    Ok(())
}

fn validate_prefill_ids(ids: &[u32], vocab_size: usize) -> Result<()> {
    if ids.is_empty() {
        return Err(EngineError::EmptyPrefill.into());
    }
    if ids.len() > qsa_context_cap() {
        return Err(EngineError::ContextOverflow {
            operation: "prefill",
            new_len: ids.len(),
            max_context: qsa_context_cap(),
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
    if new_len > qsa_context_cap() {
        return Err(EngineError::ContextOverflow {
            operation: "decode",
            new_len,
            max_context: qsa_context_cap(),
        }
        .into());
    }
    Ok(())
}

/// One MTLLibrary for every kernel used by the engine. The MoE source already
/// performs the required file-scope renames for V1/V2a/V3; the remaining V4a,
/// V4b, V5a/V5b, V6, V7 and V8a helpers have region-specific names.
pub fn kernel_source() -> String {
    crate::kernel_source::combined()
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_prefix_matches_detects_equal_and_divergent_prefixes() {
        // Empty snapshot history never matches (nothing resident to trust).
        assert!(!resident_prefix_matches(&[1, 2, 3], &[]));
        // Shorter live history can't contain the snapshot prefix.
        assert!(!resident_prefix_matches(&[1, 2], &[1, 2, 3]));
        // Divergent prefix does not match.
        assert!(!resident_prefix_matches(&[1, 2, 9], &[1, 2, 3]));
        // Exact resident prefix matches.
        assert!(resident_prefix_matches(&[1, 2, 3], &[1, 2, 3]));
        // Resident prefix with extra tokens (warm decode beyond the snapshot) matches.
        assert!(resident_prefix_matches(&[1, 2, 3, 4, 5], &[1, 2, 3]));
    }

    #[test]
    fn detects_hf_qwen35_moe_profile() {
        let mut cfg = model::config::ModelConfig::default();
        assert!(!is_hf_qwen35_moe(&cfg));
        cfg.model_type = Some("qwen3_5_moe".to_string());
        assert!(is_hf_qwen35_moe(&cfg));
        let mut cfg2 = model::config::ModelConfig::default();
        cfg2.architectures = Some(vec!["Qwen3_5MoeForConditionalGeneration".to_string()]);
        assert!(is_hf_qwen35_moe(&cfg2));
    }

    #[test]
    fn detects_hf_qwen4_moe_profile() {
        let mut cfg = model::config::ModelConfig::default();
        assert!(!is_hf_qwen35_moe(&cfg));
        cfg.model_type = Some("qwen4_moe".to_string());
        assert!(is_hf_qwen35_moe(&cfg));
        let mut cfg2 = model::config::ModelConfig::default();
        cfg2.architectures = Some(vec!["Qwen4MoeForCausalLM".to_string()]);
        assert!(is_hf_qwen35_moe(&cfg2));
    }

    #[test]
    fn validation_rejects_bad_sequences_without_gpu() {
        assert!(validate_prefill_ids(&[], 16).is_err());
        assert!(validate_prefill_ids(&[16], 16).is_err());
        assert!(validate_prefill_ids(&vec![0; LONG_CONTEXT + 1], 16).is_err());
        assert!(validate_decode_id(0, 0, 16).is_err());
        assert!(validate_decode_id(16, 1, 16).is_err());
        assert!(validate_decode_id(0, LONG_CONTEXT, 16).is_err());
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
            crate::k_index::KERNEL_POOL,
            crate::k_index::KERNEL_SCORE,
            crate::k_index::KERNEL_TOPK,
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
