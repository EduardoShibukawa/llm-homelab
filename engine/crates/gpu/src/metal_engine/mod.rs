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
//!
//! Legacy paths kept on purpose: `legacy_indexer_prefill
//! (`LLMH_IDXM_LEGACY_QSA=1`) and [`EncodeMode::LegacySerial`] are
//! retained for vision prefill and parity/A-B tests — they are not
//! dead code.

mod forward;
mod lm_impl;
mod prefill_api;
mod snapshot;

pub use snapshot::{PrefixSnapshot, V12StateSnapshot};

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use backend::recorder::InFlightCommandBuffer;
use backend::{MetalContext, PipelineCache, Recorder, RecorderStats};
use loader::Pack;
use model::config::{LayerType, ModelConfig};
use model::decoder::DECODER_FLAT_HIDDEN;
use model::gdn::GDN_HIDDEN;
use model::model40::{EngineError, NUM_LAYERS};
use model::moe_block::MOE_GROUP_SIZE;
use model::ple::PLE_EMBED_DIM;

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

pub use crate::plan::{qsa_context_cap, qsa_indexer_enabled};

/// IDXi: host-side stage timers for the server decode path.
///
/// Enabled with `LLMH_HOST_PROF=1`; otherwise every call is a relaxed load of
/// a cached flag. Counters accumulate nanoseconds per stage and are printed
/// (and cleared) by [`host_prof::report`], called by the server per request.
pub use crate::host_prof;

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
    qsa_cap: usize,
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
    batch_rt: Option<(
        crate::batch_engine::BatchEngine,
        crate::batch_engine::BatchSlotPool,
    )>,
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
        Self::open_inner(ctx, pack, None)
    }

    /// Same as [`MetalEngine::open`], enforcing at least `min_context` QSA
    /// capacity (clamped to `model_max_pos`) so long-context pack gates work
    /// even when `LLMH_QSA_INDEXER=1` is not set in the environment.
    pub fn open_with_min_context(pack: impl AsRef<Path>, min_context: usize) -> Result<Self> {
        let ctx = MetalContext::new().context("create Metal context")?;
        Self::open_inner(ctx, pack, Some(min_context))
    }

    /// IDXv2: same as [`MetalEngine::open`], but takes an already created
    /// [`MetalContext`] so `V9.metal.open_excl_ctx_s` can time the open
    /// without the driver-bound `MetalContext::new`. `open` is exactly
    /// `MetalContext::new` followed by this call.
    pub fn open_with_context(ctx: MetalContext, pack: impl AsRef<Path>) -> Result<Self> {
        Self::open_inner(ctx, pack, None)
    }

    fn open_inner(
        ctx: MetalContext,
        pack: impl AsRef<Path>,
        min_context: Option<usize>,
    ) -> Result<Self> {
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
            eprintln!(
                "info: LLMH_KV_DTYPE=int8 enabled for single-request BlkQsa (KvCacheInt8 + sdpa_sparse_2pass_i8/sdpa_vector; DecodePlan enabled)."
            );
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
        let mut qsa_cap = crate::plan::qsa_context_cap_for_model(model_max_pos, num_qsa_layers);
        if let Some(min_ctx) = min_context {
            qsa_cap = qsa_cap.max(min_ctx).min(model_max_pos);
        }

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let has_hc = text.has_hyper_connections();
        for layer in 0..NUM_LAYERS {
            let base = format!("language_model.model.layers.{layer}");
            let attn_hc = if has_hc {
                Some(
                    HcBlock::open(&gpu_pack, &format!("{base}.attn_hyper_connection"), true)
                        .with_context(|| format!("open layer {layer} attention HC"))?,
                )
            } else {
                None
            };
            let mlp_hc = if has_hc {
                Some(
                    HcBlock::open(&gpu_pack, &format!("{base}.mlp_hyper_connection"), true)
                        .with_context(|| format!("open layer {layer} MLP HC"))?,
                )
            } else {
                None
            };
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
                    qsa_cap,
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
            qsa_cap,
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
        self.qsa_cap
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
    pub fn ablation_decode(
        &mut self,
        pos0: usize,
        reps: usize,
    ) -> Result<(f64, Vec<(String, usize, f64)>)> {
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
        let state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;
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
        ensure!(
            !on || self.idxo_chain,
            "chained verify plans not built (LLMH_IDXO_CHAIN=0 at open)"
        );
        self.idxo_chain_active = on;
        Ok(())
    }

    /// Device capabilities detected once at open (R2/OCP: zero env/branching
    /// in the hot path).
    pub fn caps(&self) -> &backend::DeviceCaps {
        self.ctx.caps()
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
    qsa_cap: usize,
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
        qsa_cap,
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
    let rms = if n > 0.0 {
        (sumsq / n).sqrt()
    } else {
        f64::NAN
    };
    let first8: Vec<f32> = data.iter().copied().take(8).collect();
    eprintln!(
        "[LLMH_DEBUG] {label}: n={} nan={} inf={} mean={:.6} rms={:.6} maxabs={:.6}@{} first8={:?}",
        data.len(),
        nan,
        inf,
        mean,
        rms,
        maxabs,
        maxabs_idx,
        first8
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
    layer.moe.decode(rec, moe_workspace, &mlp_in, block_out)?;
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
    if matches!(
        config.model_type.as_deref(),
        Some("qwen3_5_moe" | "qwen4_moe")
    ) {
        return true;
    }
    config.architectures.as_ref().is_some_and(|archs| {
        archs.iter().any(|a| {
            matches!(
                a.as_str(),
                "Qwen3_5MoeForConditionalGeneration"
                    | "Qwen4MoeForCausalLM"
                    | "Qwen3MoeForCausalLM"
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
            ensure!(
                text.hc_lowrank == 256,
                "MetalEngine requires HC low-rank 256"
            );
        }
    } else {
        ensure!(
            text.num_hidden_layers > 0,
            "model must have at least one layer"
        );
        ensure!(text.hidden_size > 0, "hidden_size must be non-empty");
    }
    ensure!(text.vocab_size > 0, "vocabulary must be non-empty");
    Ok(())
}

fn validate_prefill_ids_with_cap(ids: &[u32], vocab_size: usize, max_context: usize) -> Result<()> {
    if ids.is_empty() {
        return Err(EngineError::EmptyPrefill.into());
    }
    if ids.len() > max_context {
        return Err(EngineError::ContextOverflow {
            operation: "prefill",
            new_len: ids.len(),
            max_context,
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

#[cfg(test)]
fn validate_prefill_ids(ids: &[u32], vocab_size: usize) -> Result<()> {
    validate_prefill_ids_with_cap(ids, vocab_size, qsa_context_cap())
}

fn validate_decode_id_with_cap(
    id: u32,
    history_len: usize,
    vocab_size: usize,
    max_context: usize,
) -> Result<()> {
    if history_len == 0 {
        return Err(EngineError::DecodeWithoutPrefill.into());
    }
    if id as usize >= vocab_size {
        return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
    }
    let new_len = history_len
        .checked_add(1)
        .context("context length overflow")?;
    if new_len > max_context {
        return Err(EngineError::ContextOverflow {
            operation: "decode",
            new_len,
            max_context,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
fn validate_decode_id(id: u32, history_len: usize, vocab_size: usize) -> Result<()> {
    validate_decode_id_with_cap(id, history_len, vocab_size, qsa_context_cap())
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
