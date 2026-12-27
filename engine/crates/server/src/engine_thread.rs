use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread;

use anyhow::{Result, anyhow, ensure};
use gpu::metal_engine::host_prof;
use gpu::spec::{SamplerTokenPolicy, SpecLmEngine};
use model::engine_api::LmEngine;
use model::sampler::{Sampler, SamplerConfig};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc as tokio_mpsc;

use crate::ChatCodec;
use crate::batch_rt::{batch_decode_enabled, max_batch_slots, run_batch_wave};
use crate::detok::IncrementalDetok;
use crate::prefix_cache::{
    PrefixCache, PrefixCachePolicy, PrefixCacheSlot, capture_spec_snapshot, choose_checkpoint_len,
    prefill_with_cache, try_spec_prefix_cache_hit,
};

pub(crate) fn exceeds_session_limit(
    active_slots: u64,
    queued_before: u64,
    session_limit: u64,
) -> bool {
    session_limit > 0 && active_slots.saturating_add(queued_before) >= session_limit
}

pub const SERVER_CONTEXT_LIMIT: usize = 2048;

/// Teto do kernel de atenção atual (`LONG_CONTEXT`; a IDXb já existe em `k_index.rs`).
/// O cap efetivo é limitado por [`KERNEL_CONTEXT_LIMIT`].
/// IDXg: a thread do motor faz trabalho de host no caminho crítico de cada
/// passo (verify/commit/PLE). Sem QoS explícita o macOS pode escaloná-la nos
/// E-cores; medido: ~12 ms de host por verify no servidor contra ~1,5 ms no
/// teste in-process. Pede `QOS_CLASS_USER_INTERACTIVE` (best-effort).
fn raise_engine_thread_qos() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        // SAFETY: syscall sem ponteiros, só afeta a thread atual.
        let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
        if rc != 0 {
            eprintln!("aviso: pthread_set_qos_class_self_np falhou ({rc})");
        }
    }
}

pub const KERNEL_CONTEXT_LIMIT: usize = gpu::metal_engine::LONG_CONTEXT;

/// Cap de contexto do servidor (IDXa): configurável por ambiente.
///
/// `LLMH_KV_CAP` pede o teto desejado. Um teto acima de [`SERVER_CONTEXT_LIMIT`]
/// só é aceito com o indexer ligado (`LLMH_QSA_INDEXER=1`); sem ele o processo
/// recusa no arranque com erro claro, em vez de aceitar o pedido e falhar
/// depois dentro do kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCap {
    pub requested: usize,
    pub indexer: bool,
}

impl Default for ContextCap {
    fn default() -> Self {
        Self {
            requested: SERVER_CONTEXT_LIMIT,
            indexer: false,
        }
    }
}

impl ContextCap {
    /// Lê `LLMH_KV_CAP` e `LLMH_QSA_INDEXER` do ambiente.
    pub fn from_env() -> Result<Self, String> {
        let cap = std::env::var("LLMH_KV_CAP").ok();
        let indexer = std::env::var("LLMH_QSA_INDEXER").ok();
        Self::parse(cap.as_deref(), indexer.as_deref())
    }

    /// Validação pura, sem ambiente (usada pelos testes).
    pub fn parse(cap: Option<&str>, indexer: Option<&str>) -> Result<Self, String> {
        let indexer = match indexer {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => {
                return Err(format!(
                    "LLMH_QSA_INDEXER inválido: {other:?} (use 1 para ligar)"
                ));
            }
        };
        let requested = match cap {
            None | Some("") => {
                if indexer {
                    KERNEL_CONTEXT_LIMIT
                } else {
                    SERVER_CONTEXT_LIMIT
                }
            }
            Some(raw) => {
                let value: usize = raw
                    .trim()
                    .parse()
                    .map_err(|_| format!("LLMH_KV_CAP inválido: {raw:?} não é um número"))?;
                if value == 0 {
                    return Err("LLMH_KV_CAP=0 não faz sentido: use pelo menos 1".to_string());
                }
                value
            }
        };
        if requested > SERVER_CONTEXT_LIMIT && !indexer {
            return Err(format!(
                "LLMH_KV_CAP={requested} passa do teto atual de {SERVER_CONTEXT_LIMIT} tokens e o indexer QSA está desligado. Ligue com LLMH_QSA_INDEXER=1 (trilha T-IDX) ou reduza o cap."
            ));
        }
        Ok(Self { requested, indexer })
    }

    /// Teto efetivo: o pedido, o que o motor suporta e o teto do kernel.
    ///
    /// Com o indexer ligado o pedido pode ir além do kernel, mas o efetivo
    /// continua preso a [`KERNEL_CONTEXT_LIMIT`].
    /// `/health` mostra os dois valores para a diferença ficar visível.
    pub fn effective_limit(&self, engine_max: usize) -> usize {
        engine_max.min(self.requested).min(KERNEL_CONTEXT_LIMIT)
    }
}

type SpecBoxSlot = Arc<Mutex<Option<Box<dyn SpecLmEngine>>>>;

fn spec_registry() -> &'static Mutex<HashMap<usize, SpecBoxSlot>> {
    static REGISTRY: OnceLock<Mutex<HashMap<usize, SpecBoxSlot>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

struct SpecLmBridge {
    slot: SpecBoxSlot,
    vocab: usize,
    max_context: usize,
}

impl Drop for SpecLmBridge {
    fn drop(&mut self) {
        let ptr = (self as *const Self) as usize;
        if let Ok(mut reg) = spec_registry().lock() {
            reg.remove(&ptr);
        }
    }
}

impl LmEngine for SpecLmBridge {
    fn reset(&mut self) {
        if let Some(engine) = self.slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            engine.reset();
        }
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.prefill(ids)
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.decode(id)
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard.as_ref()?;
        engine.spec_take_prefix_snapshot()
    }

    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard.as_ref()?;
        engine.spec_take_full_prefix_snapshot()
    }

    fn prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(|engine| engine.spec_prefix_snapshot_bytes(snap))
            .unwrap_or(0)
    }

    fn prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(|engine| engine.spec_prefix_snapshot_has_kv(snap))
            .unwrap_or(false)
    }

    fn ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_ensure_batch_pool(num_slots, cap_tokens)
    }

    fn batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_batch_import_snapshot(slot, snap)
    }

    fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        if let Some(engine) = self.slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            engine.spec_batch_reset_spec_slot(slot, prompt_tokens)
        }
    }

    fn batch_spec_stats_summary(&mut self) -> Option<String> {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|engine| engine.spec_batch_spec_stats_summary())
    }

    fn batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref()?.spec_batch_export_snapshot(slot)
    }

    fn batch_step_logits(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_batch_step_logits(slot_ids, token_ids)
    }

    fn batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_batch_step_argmax(slot_ids, token_ids)
    }

    fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_batch_step_spec_verify(slot_ids, last_tokens, max_depth)
    }

    fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_restore_prefix_snapshot(snap)
    }

    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_prefill_continue(ids)
    }

    fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow!("speculative engine was already moved"))?;
        engine.spec_prefill_vision(ids, image_token_id, image_embeds)
    }
}

/// Box a [`SpecLmEngine`] as `Box<dyn LmEngine>` while preserving its
/// speculative capability across [`crate::app_with_config`] and
/// [`EngineHandle::start`].
pub fn into_lm_engine(engine: Box<dyn SpecLmEngine>) -> Box<dyn LmEngine> {
    let vocab = engine.vocab();
    let max_context = engine.max_context();
    let slot: SpecBoxSlot = Arc::new(Mutex::new(Some(engine)));
    let boxed: Box<dyn LmEngine> = Box::new(SpecLmBridge {
        slot: Arc::clone(&slot),
        vocab,
        max_context,
    });
    let ptr = (&*boxed as *const dyn LmEngine as *const ()) as usize;
    spec_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ptr, slot);
    boxed
}

pub(crate) fn take_spec_engine(engine: &dyn LmEngine) -> Option<Box<dyn SpecLmEngine>> {
    let ptr = (engine as *const dyn LmEngine as *const ()) as usize;
    let slot = spec_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ptr)?;
    slot.lock().unwrap_or_else(|e| e.into_inner()).take()
}

pub(crate) enum EngineSlot {
    Plain(Box<dyn LmEngine>),
    Spec(Box<dyn SpecLmEngine>),
}

impl EngineSlot {
    fn max_context(&self) -> usize {
        match self {
            Self::Plain(engine) => engine.max_context(),
            Self::Spec(engine) => engine.max_context(),
        }
    }

    fn ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        match self {
            Self::Plain(e) => e.ensure_batch_pool(num_slots, cap_tokens),
            Self::Spec(e) => e.spec_ensure_batch_pool(num_slots, cap_tokens),
        }
    }

    fn batch_pool_cap_tokens(&self) -> Option<usize> {
        match self {
            Self::Plain(e) => e.batch_pool_cap_tokens(),
            Self::Spec(e) => e.spec_batch_pool_cap_tokens(),
        }
    }

    fn batch_pool_num_slots(&self) -> Option<usize> {
        match self {
            Self::Plain(e) => e.batch_pool_num_slots(),
            Self::Spec(e) => e.spec_batch_pool_num_slots(),
        }
    }

    pub(crate) fn batch_import_snapshot(
        &mut self,
        slot: usize,
        snap: &dyn std::any::Any,
    ) -> Result<()> {
        match self {
            Self::Plain(e) => e.batch_import_snapshot(slot, snap),
            Self::Spec(e) => e.spec_batch_import_snapshot(slot, snap),
        }
    }

    pub(crate) fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        match self {
            Self::Plain(e) => e.batch_reset_spec_slot(slot, prompt_tokens),
            Self::Spec(e) => e.spec_batch_reset_spec_slot(slot, prompt_tokens),
        }
    }

    pub(crate) fn batch_release_slot(&mut self, slot: usize) {
        match self {
            Self::Plain(e) => e.batch_release_slot(slot),
            Self::Spec(e) => e.spec_batch_release_slot(slot),
        }
    }

    pub(crate) fn batch_spec_stats_summary(&mut self) -> Option<String> {
        match self {
            Self::Plain(e) => e.batch_spec_stats_summary(),
            Self::Spec(e) => e.spec_batch_spec_stats_summary(),
        }
    }

    pub(crate) fn batch_export_snapshot(
        &self,
        slot: usize,
    ) -> Option<Box<dyn std::any::Any + Send>> {
        match self {
            Self::Plain(e) => e.batch_export_snapshot(slot),
            Self::Spec(e) => e.spec_batch_export_snapshot(slot),
        }
    }

    pub(crate) fn batch_step_logits(
        &mut self,
        slot_ids: &[u32],
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Plain(e) => e.batch_step_logits(slot_ids, token_ids),
            Self::Spec(e) => e.spec_batch_step_logits(slot_ids, token_ids),
        }
    }

    pub(crate) fn batch_step_argmax(
        &mut self,
        slot_ids: &[u32],
        token_ids: &[u32],
    ) -> Result<Vec<u32>> {
        match self {
            Self::Plain(e) => e.batch_step_argmax(slot_ids, token_ids),
            Self::Spec(e) => e.spec_batch_step_argmax(slot_ids, token_ids),
        }
    }

    pub(crate) fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::Plain(e) => e.batch_step_spec_verify(slot_ids, last_tokens, max_depth),
            Self::Spec(e) => e.spec_batch_step_spec_verify(slot_ids, last_tokens, max_depth),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedToken {
    pub id: u32,
    /// Empty when this token ends inside a multi-byte UTF-8 code point.
    pub text: String,
    /// Per-token logprob record; `Some` only when the request asked for
    /// `logprobs` (audit #4). `None` otherwise — zero overhead when unset.
    pub logprob: Option<TokenLogprob>,
}

/// One alternative token with its logprob, OpenAI-compatible shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopLogprob {
    pub id: u32,
    pub token: String,
    pub logprob: f32,
}

/// Logprob record for one emitted token: its own logprob plus the top-k
/// alternatives. Only attached when the request set `logprobs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub id: u32,
    pub token: String,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationOutput {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Includes a terminal stop/EOS token, matching MTPLX usage accounting.
    pub generated_ids: Vec<u32>,
    pub finish_reason: FinishReason,
    /// Prompt tokens served from the prefix cache (0 on a cold prefill).
    pub cached_tokens: usize,
    /// Prompt prefill wall time in microseconds (0 when unmeasured).
    pub prompt_us: u64,
    /// Decode wall time in microseconds (0 when unmeasured).
    pub decode_us: u64,
}

#[derive(Debug)]
pub enum EngineEvent {
    Token(GeneratedToken),
    Finished(GenerationOutput),
    Error(String),
}

pub struct VisionInput {
    pub image_token_id: u32,
    pub embeds: Vec<f32>,
}

pub struct GenerationRequest {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop_token_ids: BTreeSet<u32>,
    pub codec: Arc<dyn ChatCodec>,
    pub vision: Option<VisionInput>,
    pub prefix_checkpoint_len: Option<usize>,
    /// Exclusive token offset at the end of the shared multi-turn history
    /// (second-to-last `<|im_end|>`), used to checkpoint shared context before
    /// the final worker-specific user message.
    pub history_checkpoint_len: Option<usize>,
    /// Record per-token logprobs (audit #4). Default `false`: no overhead.
    pub logprobs: bool,
    /// Top-k alternatives recorded per token when `logprobs` is set.
    pub top_logprobs: usize,
}

#[derive(Debug, Error)]
pub enum SubmitError {
    #[error("prompt must contain at least one token")]
    EmptyPrompt,
    #[error(
        "prompt tokens ({prompt_tokens}) + max_tokens ({max_tokens}) exceeds context limit {context_limit}"
    )]
    ContextExceeded {
        prompt_tokens: usize,
        max_tokens: usize,
        context_limit: usize,
    },
    #[error("invalid sampling configuration: {0}")]
    InvalidSampler(String),
    #[error("an engine request is already in flight")]
    Busy,
    #[error("engine thread is not available")]
    Shutdown,
}

struct BusyPermit {
    busy: Arc<AtomicBool>,
}

impl Drop for BusyPermit {
    fn drop(&mut self) {
        self.busy.store(false, Ordering::Release);
    }
}

pub(crate) struct EngineJob {
    pub(crate) request: GenerationRequest,
    pub(crate) events: tokio_mpsc::Sender<EngineEvent>,
    enqueued_at: std::time::Instant,
    _busy: BusyPermit,
}

#[cfg(test)]
impl EngineJob {
    /// Test-only job around `prompt_ids`. The event receiver is dropped, so
    /// events sent to the job are discarded.
    pub(crate) fn for_test(prompt_ids: Vec<u32>) -> Self {
        struct NoCodec;
        impl ChatCodec for NoCodec {
            fn encode_chat(&self, _request: &crate::ChatCompletionRequest) -> Result<Vec<u32>> {
                Ok(Vec::new())
            }
            fn decode_token(&self, _token: u32) -> Result<Vec<u8>> {
                Ok(Vec::new())
            }
        }
        let (events, _receiver) = tokio_mpsc::channel(1);
        Self {
            request: GenerationRequest {
                prompt_ids,
                max_tokens: 1,
                sampler: SamplerConfig::default(),
                stop_token_ids: BTreeSet::new(),
                codec: Arc::new(NoCodec),
                vision: None,
                prefix_checkpoint_len: None,
                history_checkpoint_len: None,
                logprobs: false,
                top_logprobs: 0,
            },
            events,
            enqueued_at: std::time::Instant::now(),
            _busy: BusyPermit {
                busy: Arc::new(AtomicBool::new(true)),
            },
        }
    }
}

fn max_queue_from_env() -> usize {
    std::env::var("LLMH_MAX_QUEUE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0)
}

/// Cloneable submitter for the single thread that exclusively owns the engine.
///
/// With `LLMH_MAX_QUEUE=0` (default), at most one request may be in flight and
/// concurrent submissions fail immediately with [`SubmitError::Busy`] (HTTP 429).
/// With `LLMH_MAX_QUEUE=N` (`N > 0`), up to `N` additional requests wait in a
/// FIFO fair queue before returning HTTP 429.
#[derive(Clone)]
pub struct EngineHandle {
    sender: mpsc::SyncSender<EngineJob>,
    busy: Arc<AtomicBool>,
    queued: Arc<AtomicUsize>,
    max_queue: usize,
    context_limit: usize,
    context_cap: ContextCap,
}

impl EngineHandle {
    pub fn start(engine: Box<dyn LmEngine>) -> std::io::Result<Self> {
        let slot = if let Some(spec) =
            take_spec_engine(&*engine).or_else(crate::thinking::take_pending_thinking_spec)
        {
            EngineSlot::Spec(spec)
        } else {
            EngineSlot::Plain(engine)
        };
        Self::start_slot(slot)
    }

    fn ensure_pool_for_requested_slots(
        engine: &mut EngineSlot,
        requested_slots: usize,
        batch_cap: usize,
    ) -> Result<Option<(usize, usize)>> {
        if !engine.ensure_batch_pool(requested_slots, batch_cap)? {
            return Ok(None);
        }
        let actual_cap = engine.batch_pool_cap_tokens().unwrap_or(batch_cap);
        let actual_slots = engine.batch_pool_num_slots().unwrap_or(requested_slots);
        Ok(Some((actual_slots, actual_cap)))
    }

    pub fn start_spec(engine: Box<dyn SpecLmEngine>) -> std::io::Result<Self> {
        Self::start_slot(EngineSlot::Spec(engine))
    }

    fn start_slot(engine: EngineSlot) -> std::io::Result<Self> {
        Self::start_slot_with_queue(engine, max_queue_from_env())
    }

    fn start_slot_with_queue(mut engine: EngineSlot, max_queue: usize) -> std::io::Result<Self> {
        let context_cap = ContextCap::from_env()
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
        let context_limit = context_cap.effective_limit(engine.max_context());
        if context_cap.requested > context_limit {
            eprintln!(
                "aviso: LLMH_KV_CAP={} limitado a {context_limit} tokens (teto do kernel)",
                context_cap.requested
            );
        }
        let channel_cap = if max_queue == 0 { 1 } else { max_queue };
        let (sender, receiver) = mpsc::sync_channel::<EngineJob>(channel_cap);
        let busy = Arc::new(AtomicBool::new(false));
        let queued = Arc::new(AtomicUsize::new(0));
        let worker_queued = Arc::clone(&queued);
        thread::Builder::new()
            .name("qwen4-engine".to_string())
            .spawn(move || {
                raise_engine_thread_qos();
                let mut prefix_cache = PrefixCache::from_env();
                let batch_enabled = batch_decode_enabled();
                let cap_cfg = crate::batch_rt::resolve_batch_cap();
                let mut batch_cap = cap_cfg.effective;
                let mut batch_ready = false;
                let requested_batch_slots = max_batch_slots();
                let mut batch_slots_effective = requested_batch_slots;
                if batch_enabled {
                    match Self::ensure_pool_for_requested_slots(
                        &mut engine,
                        requested_batch_slots,
                        batch_cap,
                    ) {
                        Ok(Some((actual_slots, actual_cap))) => {
                            if actual_cap != batch_cap {
                                eprintln!(
                                    "batch_rt: cap_clamped_by_budget_runtime requested={} actual={} (budget selection in pool)",
                                    batch_cap, actual_cap
                                );
                                crate::metrics::RuntimeMetrics::global().record_cap_config(cap_cfg.requested, actual_cap, true);
                            }
                            batch_cap = actual_cap;
                            batch_slots_effective = actual_slots.min(requested_batch_slots);
                            batch_ready = true;
                            crate::metrics::RuntimeMetrics::global().set_slots(
                                0,
                                batch_slots_effective as u64,
                                batch_slots_effective as u64,
                            );
                            let kernel_variant = match (
                                gpu::batch_slots::splitk_used_for_cap(batch_cap),
                                gpu::batch_slots::splitk_gqa_enabled(),
                            ) {
                                (false, _) => "sdpa_vector",
                                (true, true) => "sdpa_split_k_gqa",
                                (true, false) => "sdpa_split_k",
                            };
                            let trunk_cap = engine.max_context();
                            let trunk_kv_bytes = trunk_cap.saturating_mul(
                                gpu::paged_kv::qwen4_kv_bytes_per_token(10, 2, 256, 128, 4),
                            ) as u64;
                            let (pool_contig_bytes, pages_reserved_bytes) =
                                if gpu::paged_kv::kv_ondemand_enabled() {
                                    let pages_per =
                                        batch_cap.div_ceil(gpu::paged_kv::PAGE_TOKENS);
                                    let per_page_bytes = 10
                                        * 2
                                        * gpu::paged_kv::PAGE_TOKENS
                                        * 2
                                        * 256
                                        * 2;
                                    let full_pages = actual_slots * pages_per;
                                    let budget =
                                        gpu::batch_engine::BatchSlotPool::budget_bytes_from_env();
                                    let budget_pages =
                                        (budget / per_page_bytes.max(1)).max(pages_per);
                                    let reserved =
                                        (full_pages.min(budget_pages) * per_page_bytes) as u64;
                                    (0u64, reserved)
                                } else {
                                    let contig =
                                        gpu::batch_engine::BatchSlotPool::estimate_memory_bytes(
                                            actual_slots,
                                            batch_cap,
                                            30,
                                            10,
                                            true,
                                            false,
                                            false,
                                        )
                                        .unwrap_or(0) as u64;
                                    (contig, 0u64)
                                };
                            crate::metrics::RuntimeMetrics::global().record_memory_ledger_stores(
                                trunk_kv_bytes,
                                pool_contig_bytes,
                                pages_reserved_bytes,
                                0,
                                0,
                            );
                            eprintln!(
                                "batch_rt: enabled LLMH_BATCH_DECODE=1 slots_pool={} slots_effective={} cap_requested={} cap_effective={} cap_clamped={} kernel_variant={}",
                                actual_slots, batch_slots_effective, cap_cfg.requested, batch_cap, batch_cap != cap_cfg.requested, kernel_variant
                            );
                        }
                        Ok(None) => {
                            eprintln!("batch_rt: engine does not support batch decode; falling back to queue");
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            if msg.contains("BATCH_POOL_BUDGET_MB") || msg.contains("budget") {
                                crate::metrics::RuntimeMetrics::global().record_reject_budget();
                            }
                            eprintln!("batch_rt: failed to init batch pool ({msg}); falling back to queue");
                        }
                    }
                }
                while let Ok(first_job) = receiver.recv() {
                    let depth = if max_queue > 0 {
                        worker_queued.fetch_sub(1, Ordering::AcqRel).saturating_sub(1)
                    } else {
                        0
                    };
                    let wait_ms = first_job.enqueued_at.elapsed().as_secs_f64() * 1000.0;
                    eprintln!("ttft_prof: queue_wait_ms={wait_ms:.2} queue_depth={depth}");
                    crate::metrics::RuntimeMetrics::global().record_queue_wait_ms(wait_ms);
                    crate::metrics::RuntimeMetrics::global().set_queue_depth(depth as u64);
                    if !batch_ready || first_job.request.vision.is_some() {
                        // P1 invariant: over-cap prompt is ALWAYS rejected explicitly (never silent run_job),
                        // even when batch pool is unavailable (budget/init failure fallback).
                        let mut first_job = first_job;
                        match crate::batch_rt::reject_or_clamp_for_cap(&mut first_job, batch_cap) {
                            crate::batch_rt::CapDecision::RejectedPromptTooLarge
                            | crate::batch_rt::CapDecision::RejectedBudgetTooSmall { .. } => continue,
                            crate::batch_rt::CapDecision::Clamped { .. } => {
                                crate::metrics::RuntimeMetrics::global().record_max_tokens_clamped();
                            }
                            crate::batch_rt::CapDecision::Ok => {}
                        }
                        run_job(&mut engine, first_job, &mut prefix_cache);
                        continue;
                    }
                    // Brief coalescing drain: pick up immediately waiting text jobs for row-batching.
                    let mut jobs = vec![first_job];
                    let max_slots = if batch_ready { batch_slots_effective } else { max_batch_slots() };
                    let mut handle_coalesced = |mut next: EngineJob, jobs: &mut Vec<EngineJob>| {
                        if max_queue > 0 {
                            worker_queued.fetch_sub(1, Ordering::AcqRel);
                        }
                        let nw = next.enqueued_at.elapsed().as_secs_f64() * 1000.0;
                        eprintln!("ttft_prof: queue_wait_ms={nw:.2} batch_coalesce=1");
                        crate::metrics::RuntimeMetrics::global().record_queue_wait_ms(nw);
                        if next.request.vision.is_some() {
                            let mut rejected = false;
                            match crate::batch_rt::reject_or_clamp_for_cap(&mut next, batch_cap) {
                                crate::batch_rt::CapDecision::RejectedPromptTooLarge
                                | crate::batch_rt::CapDecision::RejectedBudgetTooSmall { .. } => { rejected = true; }
                                crate::batch_rt::CapDecision::Clamped { .. } => {
                                    crate::metrics::RuntimeMetrics::global().record_max_tokens_clamped();
                                }
                                crate::batch_rt::CapDecision::Ok => {}
                            }
                            if !rejected {
                                run_job(&mut engine, next, &mut prefix_cache);
                            }
                        } else {
                            // clamp/prompt-check for batch text jobs too (before coalescing)
                            match crate::batch_rt::reject_or_clamp_for_cap(&mut next, batch_cap) {
                                crate::batch_rt::CapDecision::RejectedPromptTooLarge
                                | crate::batch_rt::CapDecision::RejectedBudgetTooSmall { .. } => { return; }
                                crate::batch_rt::CapDecision::Clamped { .. } => {
                                    crate::metrics::RuntimeMetrics::global().record_max_tokens_clamped();
                                }
                                crate::batch_rt::CapDecision::Ok => {}
                            }
                            jobs.push(next);
                        }
                    };
                    while jobs.len() < max_slots {
                        match receiver.try_recv() {
                            Ok(next) => handle_coalesced(next, &mut jobs),
                            Err(_) => break,
                        }
                    }
                    if batch_ready && jobs.len() == 1 {
                        let coalesce_ms = crate::batch_rt::batch_coalesce_ms();
                        if coalesce_ms > 0 {
                            let deadline = std::time::Instant::now()
                                + std::time::Duration::from_millis(coalesce_ms);
                            while jobs.len() < max_slots {
                                let rem = deadline.saturating_duration_since(std::time::Instant::now());
                                if rem.is_zero() {
                                    break;
                                }
                                match receiver.recv_timeout(rem) {
                                    Ok(next) => handle_coalesced(next, &mut jobs),
                                    Err(_) => break,
                                }
                            }
                        }
                    }
                    if jobs.len() == 1 {
                        let mut job = jobs.pop().expect("len==1");
                        let mut rejected = false;
                        match crate::batch_rt::reject_or_clamp_for_cap(&mut job, batch_cap) {
                            crate::batch_rt::CapDecision::RejectedPromptTooLarge
                            | crate::batch_rt::CapDecision::RejectedBudgetTooSmall { .. } => { rejected = true; }
                            crate::batch_rt::CapDecision::Clamped { .. } => {
                                crate::metrics::RuntimeMetrics::global().record_max_tokens_clamped();
                            }
                            crate::batch_rt::CapDecision::Ok => {}
                        }
                        if !rejected {
                            run_job(&mut engine, job, &mut prefix_cache);
                        }
                    } else {
                        run_batch_wave(&mut engine, jobs, &receiver, &worker_queued, max_queue, batch_cap, batch_slots_effective, &mut prefix_cache);
                    }
                }
            })?;
        Ok(Self {
            sender,
            busy,
            queued,
            max_queue,
            context_limit,
            context_cap,
        })
    }

    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    pub fn context_cap(&self) -> ContextCap {
        self.context_cap
    }

    pub fn try_generate(
        &self,
        request: GenerationRequest,
    ) -> Result<tokio_mpsc::Receiver<EngineEvent>, SubmitError> {
        if request.prompt_ids.is_empty() {
            return Err(SubmitError::EmptyPrompt);
        }
        let prompt_tokens = request.prompt_ids.len();
        let available = self.context_limit.saturating_sub(prompt_tokens);
        if available == 0 {
            return Err(SubmitError::ContextExceeded {
                prompt_tokens,
                max_tokens: request.max_tokens,
                context_limit: self.context_limit,
            });
        }
        let mut request = request;
        if request.max_tokens > available {
            eprintln!(
                "aviso: max_tokens={} clamped to {} (prompt={}, context_limit={})",
                request.max_tokens, available, prompt_tokens, self.context_limit
            );
            request.max_tokens = available;
        }
        // Validate at admission so client errors remain HTTP 400 rather than
        // becoming an asynchronous engine failure.
        Sampler::new(request.sampler.clone(), &[])
            .map_err(|error| SubmitError::InvalidSampler(error.to_string()))?;

        let (permit, prev_q) = if self.max_queue == 0 {
            self.busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .map_err(|_| SubmitError::Busy)?;
            (
                BusyPermit {
                    busy: Arc::clone(&self.busy),
                },
                0usize,
            )
        } else {
            let prev_q = self.queued.fetch_add(1, Ordering::AcqRel);
            let q = prev_q + 1;
            crate::metrics::RuntimeMetrics::global().set_queue_depth(q as u64);
            (
                BusyPermit {
                    busy: Arc::clone(&self.busy),
                },
                prev_q,
            )
        };
        let (event_sender, event_receiver) = tokio_mpsc::channel(16);
        let job = EngineJob {
            request,
            events: event_sender,
            enqueued_at: std::time::Instant::now(),
            _busy: permit,
        };
        match self.sender.try_send(job) {
            Ok(()) => {
                if self.max_queue > 0 {
                    let m = crate::metrics::RuntimeMetrics::global();
                    let limit = if m.max_batch_slots() > 0 {
                        m.max_batch_slots()
                    } else {
                        max_batch_slots() as u64
                    };
                    if exceeds_session_limit(m.active_slots(), prev_q as u64, limit) {
                        m.record_queued();
                    }
                }
                Ok(event_receiver)
            }
            Err(mpsc::TrySendError::Full(job)) => {
                if self.max_queue > 0 {
                    let q = self.queued.fetch_sub(1, Ordering::AcqRel).saturating_sub(1);
                    crate::metrics::RuntimeMetrics::global().set_queue_depth(q as u64);
                }
                drop(job);
                Err(SubmitError::Busy)
            }
            Err(mpsc::TrySendError::Disconnected(job)) => {
                if self.max_queue > 0 {
                    let q = self.queued.fetch_sub(1, Ordering::AcqRel).saturating_sub(1);
                    crate::metrics::RuntimeMetrics::global().set_queue_depth(q as u64);
                }
                drop(job);
                Err(SubmitError::Shutdown)
            }
        }
    }
}

/// Runs one job through the legacy single-job path (trunk prefill + decode).
///
/// Returns the completion-token count produced (0 on error — the error event
/// is already sent to the job) so callers such as `run_batch_wave` can count
/// work done outside the batch pool without inflating `batch_toks`.
pub(crate) fn run_job(
    engine: &mut EngineSlot,
    job: EngineJob,
    prefix_cache: &mut PrefixCache,
) -> usize {
    let EngineJob {
        request,
        events,
        enqueued_at: _,
        _busy,
    } = job;
    let result = match engine {
        EngineSlot::Plain(lm) => {
            eprintln!("ttft_prof: engine_slot=plain");
            generate(&mut **lm, &request, &events, prefix_cache)
        }
        EngineSlot::Spec(spec) => {
            eprintln!("ttft_prof: engine_slot=spec");
            generate_spec(&mut **spec, &request, &events, prefix_cache)
        }
    };
    match result {
        Ok(tokens) => tokens,
        Err(error) => {
            // If the receiver disconnected, generation has already been cancelled
            // by backpressure/send failure and this second send is harmless.
            let _ = events.blocking_send(EngineEvent::Error(error.to_string()));
            0
        }
    }
}

/// IDXi: with `LLMH_HOST_PROF=1`, print the host stage timers of this request.
fn report_host_prof(label: &str, tokens: usize, decode_started: std::time::Instant) {
    if host_prof::enabled() {
        let wall = decode_started.elapsed().as_secs_f64() * 1e3;
        host_prof::report(&format!("{label} decode_wall={wall:.2}ms"), tokens);
    }
}

pub(crate) fn emit_token(
    token: u32,
    request: &GenerationRequest,
    detok: &mut IncrementalDetok,
    events: &tokio_mpsc::Sender<EngineEvent>,
    logprob: Option<TokenLogprob>,
) -> Result<()> {
    let started = std::time::Instant::now();
    let bytes = request.codec.decode_token(token)?;
    let text = detok.push(&bytes)?.unwrap_or_default();
    let sent = events
        .blocking_send(EngineEvent::Token(GeneratedToken {
            id: token,
            text,
            logprob,
        }))
        .map_err(|_| anyhow!("stream receiver disconnected"));
    host_prof::add_since(host_prof::SRV_EMIT, started);
    sent
}

/// Convert a gpu-side logprob record into the wire shape, decoding token ids
/// through the codec (undecodable ids fall back to an empty string).
fn convert_logprob(
    rec: gpu::spec::policy::TokenLogprobRecord,
    codec: &dyn ChatCodec,
) -> TokenLogprob {
    TokenLogprob {
        id: rec.id,
        token: codec.decode_tokens(&[rec.id]).unwrap_or_default(),
        logprob: rec.logprob,
        top_logprobs: rec
            .top_logprobs
            .into_iter()
            .map(|(id, logprob)| TopLogprob {
                token: codec.decode_tokens(&[id]).unwrap_or_default(),
                id,
                logprob,
            })
            .collect(),
    }
}

fn generate(
    engine: &mut dyn LmEngine,
    request: &GenerationRequest,
    events: &tokio_mpsc::Sender<EngineEvent>,
    prefix_cache: &mut PrefixCache,
) -> Result<usize> {
    let request_started = std::time::Instant::now();
    let (mut logits, cached_tokens) = if let Some(vision) = request.vision.as_ref() {
        prefix_cache.clear();
        engine.reset();
        let prefill_started = std::time::Instant::now();
        let l =
            engine.prefill_vision(&request.prompt_ids, vision.image_token_id, &vision.embeds)?;
        let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "ttft_prof: vision_prefill_ms={:.2} prompt_tokens={}",
            prefill_ms,
            request.prompt_ids.len()
        );
        crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
        (l, 0)
    } else {
        prefill_with_cache(
            engine,
            &request.prompt_ids,
            request.prefix_checkpoint_len,
            request.history_checkpoint_len,
            prefix_cache,
        )?
    };
    let cached_tokens = cached_tokens.min(request.prompt_ids.len());
    let prompt_us = request_started.elapsed().as_micros() as u64;
    let prompt_tokens: Vec<usize> = request
        .prompt_ids
        .iter()
        .map(|&token| token as usize)
        .collect();
    let mut sampler = Sampler::new(request.sampler.clone(), &prompt_tokens)?;
    let mut detok = IncrementalDetok::new();
    let mut generated_ids = Vec::with_capacity(request.max_tokens);
    let mut finish_reason = FinishReason::Length;

    let decode_started = std::time::Instant::now();
    for _ in 0..request.max_tokens {
        let sample_started = std::time::Instant::now();
        let token = sampler.sample(&logits)? as u32;
        host_prof::add_since(host_prof::SRV_SAMPLE, sample_started);
        generated_ids.push(token);

        if request.stop_token_ids.contains(&token) {
            // Stop ids count towards usage but are neither detokenized nor fed
            // back into the engine. This is the MTPLX terminal-stop behavior.
            finish_reason = FinishReason::Stop;
            break;
        }

        let logprob = if request.logprobs {
            Some(convert_logprob(
                gpu::spec::policy::compute_logprob_record(&logits, token, request.top_logprobs),
                request.codec.as_ref(),
            ))
        } else {
            None
        };
        emit_token(token, request, &mut detok, events, logprob)?;

        if generated_ids.len() < request.max_tokens {
            logits = engine.decode(token)?;
        }
    }

    detok.finish()?;
    let decode_us = decode_started.elapsed().as_micros() as u64;
    report_host_prof("ar", generated_ids.len(), decode_started);
    let completion_tokens = generated_ids.len();
    let output = GenerationOutput {
        prompt_tokens: request.prompt_ids.len(),
        completion_tokens,
        generated_ids,
        finish_reason,
        cached_tokens,
        prompt_us,
        decode_us,
    };
    events
        .blocking_send(EngineEvent::Finished(output))
        .map_err(|_| anyhow!("stream receiver disconnected"))?;
    Ok(completion_tokens)
}

fn generate_spec(
    engine: &mut dyn SpecLmEngine,
    request: &GenerationRequest,
    events: &tokio_mpsc::Sender<EngineEvent>,
    prefix_cache: &mut PrefixCache,
) -> Result<usize> {
    if request.vision.is_some() {
        // Vision prefill seeds trunk hidden/KV via legacy serial path without
        // populating the MTP draft window; decode safely via AR on the trunk.
        return generate(engine, request, events, prefix_cache);
    }
    let request_started = std::time::Instant::now();
    let policy_cache = PrefixCachePolicy::from_env();
    eprintln!(
        "ttft_prof: prefix_cache_policy={:?} slots={} cache_mb={:.1} cp_len={:?}",
        policy_cache,
        prefix_cache.slots.len(),
        prefix_cache.total_bytes as f64 / (1024.0 * 1024.0),
        request.prefix_checkpoint_len
    );

    let (logits, cached_tokens) = match try_spec_prefix_cache_hit(
        engine,
        &request.prompt_ids,
        request.history_checkpoint_len,
        prefix_cache,
        policy_cache,
    )? {
        Some((l, cached_tokens)) => (l, cached_tokens),
        None => {
            engine.reset();
            let prefill_started = std::time::Instant::now();
            let l = if policy_cache == PrefixCachePolicy::Exact
                && prefix_cache.use_full_snapshots()
                && let Some(cp_len) = choose_checkpoint_len(
                    &request.prompt_ids,
                    request.prefix_checkpoint_len,
                    prefix_cache,
                ) {
                let sys_logits = engine.prefill(&request.prompt_ids[..cp_len])?;
                if let Some((snapshot, byte_size, has_kv)) =
                    capture_spec_snapshot(engine, prefix_cache)
                    && has_kv
                {
                    prefix_cache.store_after_reset(PrefixCacheSlot {
                        prompt_ids: request.prompt_ids[..cp_len].to_vec(),
                        logits: sys_logits,
                        snapshot,
                        byte_size,
                        has_kv,
                        last_used: 0,
                    });
                    eprintln!(
                        "ttft_prof: prefix_cache=store_system prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                        prefix_cache.slots.len(),
                        prefix_cache.total_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
                engine.spec_prefill_continue(&request.prompt_ids[cp_len..])?
            } else {
                engine.prefill(&request.prompt_ids)?
            };
            let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "ttft_prof: prefill_ms={:.2} prompt_tokens={}",
                prefill_ms,
                request.prompt_ids.len()
            );
            crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
            if policy_cache == PrefixCachePolicy::Exact {
                if let Some((snapshot, byte_size, has_kv)) =
                    capture_spec_snapshot(engine, prefix_cache)
                {
                    prefix_cache.store_after_reset(PrefixCacheSlot {
                        prompt_ids: request.prompt_ids.clone(),
                        logits: l.clone(),
                        snapshot,
                        byte_size,
                        has_kv,
                        last_used: 0,
                    });
                    eprintln!(
                        "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
                        request.prompt_ids.len(),
                        prefix_cache.slots.len(),
                        has_kv,
                        prefix_cache.total_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
            } else {
                prefix_cache.clear();
            }
            (l, 0)
        }
    };
    let cached_tokens = cached_tokens.min(request.prompt_ids.len());
    let prompt_us = request_started.elapsed().as_micros() as u64;
    if std::env::var_os("LLMH_V17_TRACE").is_some() {
        eprintln!(
            "IDXm server reset+prefill={:.1}ms",
            request_started.elapsed().as_secs_f64() * 1e3
        );
    }
    let mut policy = SamplerTokenPolicy::new(
        request.sampler.clone(),
        &request.prompt_ids,
        request.stop_token_ids.clone(),
    )?;
    if request.logprobs {
        policy.enable_logprobs(request.top_logprobs);
    }
    let mut detok = IncrementalDetok::new();
    let mut generated_ids = Vec::with_capacity(request.max_tokens);
    let mut finish_reason = FinishReason::Length;

    let decode_started = std::time::Instant::now();
    if request.max_tokens > 0 {
        let first_token = policy.sample_initial(&logits)?;
        let first_logprob = if request.logprobs {
            policy
                .take_logprobs()
                .into_iter()
                .next()
                .map(|rec| convert_logprob(rec, request.codec.as_ref()))
        } else {
            None
        };
        generated_ids.push(first_token);

        if request.stop_token_ids.contains(&first_token) {
            finish_reason = FinishReason::Stop;
        } else {
            emit_token(first_token, request, &mut detok, events, first_logprob)?;
            let mut last = first_token;

            engine.spec_reset_stats();
            'outer: while generated_ids.len() < request.max_tokens {
                let remaining = request.max_tokens - generated_ids.len();
                policy.set_max_new_tokens(Some(remaining));
                let step_tokens = engine.spec_step(last, &mut policy)?;
                ensure!(
                    !step_tokens.is_empty(),
                    "spec_step returned zero tokens with {remaining} tokens remaining"
                );
                let mut step_logprobs = if request.logprobs {
                    policy
                        .take_logprobs()
                        .into_iter()
                        .map(|rec| convert_logprob(rec, request.codec.as_ref()))
                        .collect::<Vec<_>>()
                        .into_iter()
                } else {
                    Vec::new().into_iter()
                };
                for token in step_tokens {
                    let logprob = step_logprobs.next();
                    generated_ids.push(token);
                    if request.stop_token_ids.contains(&token) {
                        finish_reason = FinishReason::Stop;
                        break 'outer;
                    }
                    emit_token(token, request, &mut detok, events, logprob)?;
                    last = token;
                    if generated_ids.len() >= request.max_tokens {
                        break 'outer;
                    }
                }
            }
        }
    }

    detok.finish()?;
    let decode_us = decode_started.elapsed().as_micros() as u64;
    report_host_prof("spec", generated_ids.len(), decode_started);
    if let Some(st) = engine.spec_stats()
        && st.steps > 0
    {
        eprintln!(
            "spec_prof: steps={} emitted={} drafted={} accepted={} accept_rate={:.3} tok_per_step={:.3} draft_ms={:.2} verify_ms={:.2} accept_host_ms={:.2} commit_ms={:.2} total_step_ms={:.2} decode_tok_s={:.2} rollbacks={} fallback_ar={}",
            st.steps,
            st.emitted_tokens,
            st.drafted,
            st.accepted_drafts,
            st.acceptance_rate(),
            st.tokens_per_step(),
            st.draft_s * 1000.0,
            st.verify_s * 1000.0,
            st.accept_host_s * 1000.0,
            st.commit_rollback_s * 1000.0,
            st.total_step_s * 1000.0,
            st.decode_tok_s(),
            st.rollbacks,
            st.fallback_ar_steps,
        );
        crate::metrics::RuntimeMetrics::global().record_spec_stats(
            st.acceptance_rate() as f64,
            st.rollbacks as u64,
            st.steps as u64,
        );
        crate::metrics::RuntimeMetrics::global().record_decode_tok_s(st.decode_tok_s() as f64);
    }
    let completion_tokens = generated_ids.len();
    let output = GenerationOutput {
        prompt_tokens: request.prompt_ids.len(),
        completion_tokens,
        generated_ids,
        finish_reason,
        cached_tokens,
        prompt_us,
        decode_us,
    };
    events
        .blocking_send(EngineEvent::Finished(output))
        .map_err(|_| anyhow!("stream receiver disconnected"))?;
    Ok(completion_tokens)
}

#[cfg(test)]
mod context_cap_tests {
    use super::{ContextCap, KERNEL_CONTEXT_LIMIT, SERVER_CONTEXT_LIMIT};

    #[test]
    fn default_is_the_kernel_limit_without_indexer() {
        let cap = ContextCap::parse(None, None).expect("padrão");
        assert_eq!(cap.requested, SERVER_CONTEXT_LIMIT);
        assert!(!cap.indexer);
        assert_eq!(cap.effective_limit(65_536), SERVER_CONTEXT_LIMIT);
    }

    #[test]
    fn a_larger_cap_requires_the_indexer() {
        let error = ContextCap::parse(Some("8192"), None).expect_err("sem indexer deve recusar");
        assert!(
            error.contains("LLMH_QSA_INDEXER=1"),
            "mensagem precisa dizer o que ligar: {error}"
        );
        let error = ContextCap::parse(Some("8192"), Some("0")).expect_err("desligado recusa");
        assert!(
            error.contains("LLMH_QSA_INDEXER=1"),
            "mensagem clara: {error}"
        );
    }

    #[test]
    fn a_larger_cap_is_held_at_the_kernel_limit() {
        // 8192 com indexer: dentro do teto do kernel (LONG_CONTEXT=32768).
        let cap = ContextCap::parse(Some("8192"), Some("1")).expect("indexer ligado");
        assert_eq!(cap.requested, 8192);
        assert!(cap.indexer);
        assert_eq!(cap.effective_limit(65_536), 8192);
        // Acima do teto do kernel: o efetivo fica preso a LONG_CONTEXT.
        let over_cap = (KERNEL_CONTEXT_LIMIT * 2).to_string();
        assert_eq!(
            ContextCap::parse(Some(&over_cap), Some("1"))
                .unwrap()
                .effective_limit(KERNEL_CONTEXT_LIMIT * 2),
            KERNEL_CONTEXT_LIMIT
        );
        assert_eq!(
            ContextCap::parse(Some("1024"), Some("1"))
                .unwrap()
                .effective_limit(65_536),
            1024
        );
        // O motor também limita: o menor vence.
        assert_eq!(
            ContextCap::parse(Some("1024"), None)
                .unwrap()
                .effective_limit(512),
            512
        );
    }

    #[test]
    fn invalid_values_are_refused() {
        assert!(ContextCap::parse(Some("abc"), None).is_err());
        assert!(ContextCap::parse(Some("0"), None).is_err());
        assert!(ContextCap::parse(None, Some("sim")).is_err());
    }

    struct EchoEngine;
    impl model::engine_api::LmEngine for EchoEngine {
        fn reset(&mut self) {}
        fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
            std::thread::sleep(std::time::Duration::from_millis(5));
            let mut logits = vec![-10.0f32; 8];
            let target = (ids[0] as usize) % 7;
            logits[target] = 10.0;
            Ok(logits)
        }
        fn decode(&mut self, id: u32) -> anyhow::Result<Vec<f32>> {
            let mut logits = vec![-10.0f32; 8];
            logits[(id as usize) % 7] = 10.0;
            Ok(logits)
        }
        fn vocab(&self) -> usize {
            8
        }
        fn max_context(&self) -> usize {
            64
        }
    }

    struct EchoCodec;
    impl crate::ChatCodec for EchoCodec {
        fn encode_chat(&self, _request: &crate::ChatCompletionRequest) -> anyhow::Result<Vec<u32>> {
            Ok(vec![1])
        }
        fn decode_token(&self, token: u32) -> anyhow::Result<Vec<u8>> {
            Ok(vec![b'0' + (token as u8 % 10)])
        }
    }

    #[tokio::test]
    async fn bounded_queue_accepts_concurrent_agent_burst_without_429() {
        let handle = super::EngineHandle::start_slot_with_queue(
            super::EngineSlot::Plain(Box::new(EchoEngine)),
            8,
        )
        .expect("start queued engine");
        let codec: std::sync::Arc<dyn crate::ChatCodec> = std::sync::Arc::new(EchoCodec);
        let mut rxs = Vec::new();
        for i in 0..4u32 {
            let req = super::GenerationRequest {
                prompt_ids: vec![i + 1],
                max_tokens: 2,
                sampler: model::sampler::SamplerConfig {
                    temperature: 0.0,
                    ..model::sampler::SamplerConfig::default()
                },
                stop_token_ids: std::collections::BTreeSet::new(),
                codec: std::sync::Arc::clone(&codec),
                vision: None,
                prefix_checkpoint_len: None,
                history_checkpoint_len: None,
                logprobs: false,
                top_logprobs: 0,
            };
            let rx = handle
                .try_generate(req)
                .expect("queued request should be accepted");
            rxs.push((i, rx));
        }
        for (i, mut rx) in rxs {
            let mut got = None;
            while let Some(ev) = rx.recv().await {
                if let super::EngineEvent::Finished(out) = ev {
                    got = Some(out.generated_ids);
                }
            }
            let ids = got.expect("request must finish");
            let expected = (i + 1) % 7;
            assert_eq!(
                ids,
                vec![expected, expected],
                "agent {i} output must match its prompt"
            );
        }
    }

    #[test]
    fn ensure_batch_pool_requests_effective_slots() {
        struct RecordingEngine {
            seen: std::sync::Arc<std::sync::Mutex<Option<(usize, usize)>>>,
            pool_slots: Option<usize>,
        }
        impl model::engine_api::LmEngine for RecordingEngine {
            fn reset(&mut self) {}
            fn prefill(&mut self, _ids: &[u32]) -> anyhow::Result<Vec<f32>> {
                Ok(vec![0.0; 8])
            }
            fn decode(&mut self, _id: u32) -> anyhow::Result<Vec<f32>> {
                Ok(vec![0.0; 8])
            }
            fn vocab(&self) -> usize {
                8
            }
            fn max_context(&self) -> usize {
                64
            }
            fn ensure_batch_pool(
                &mut self,
                num_slots: usize,
                cap_tokens: usize,
            ) -> anyhow::Result<bool> {
                *self.seen.lock().unwrap() = Some((num_slots, cap_tokens));
                self.pool_slots = Some(num_slots);
                Ok(true)
            }
            fn batch_pool_num_slots(&self) -> Option<usize> {
                self.pool_slots
            }
            fn batch_pool_cap_tokens(&self) -> Option<usize> {
                Some(65536)
            }
        }
        let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut slot = super::EngineSlot::Plain(Box::new(RecordingEngine {
            seen: std::sync::Arc::clone(&seen),
            pool_slots: None,
        }));
        let res = super::EngineHandle::ensure_pool_for_requested_slots(&mut slot, 4, 65536)
            .expect("ensure_batch_pool ok");
        assert_eq!(*seen.lock().unwrap(), Some((4, 65536)));
        assert_eq!(res, Some((4, 65536)));
    }

    #[tokio::test]
    async fn session_limit_queues_new_sessions() {
        use super::exceeds_session_limit;
        assert!(!exceeds_session_limit(0, 3, 4));
        assert!(exceeds_session_limit(0, 4, 4));
        assert!(exceeds_session_limit(4, 0, 4));
        assert!(exceeds_session_limit(3, 1, 4));
        assert!(!exceeds_session_limit(4, 4, 0));

        let m = crate::metrics::RuntimeMetrics::default();
        assert_eq!(m.snapshot().admission.queued_total, 0);
        m.record_queued();
        assert_eq!(m.snapshot().admission.queued_total, 1);

        let limit = 4usize;
        let handle = super::EngineHandle::start_slot_with_queue(
            super::EngineSlot::Plain(Box::new(EchoEngine)),
            limit + 4,
        )
        .expect("start queued engine");
        let codec: std::sync::Arc<dyn crate::ChatCodec> = std::sync::Arc::new(EchoCodec);
        let mut rxs = Vec::new();
        for i in 0..(limit as u32 + 1) {
            let req = super::GenerationRequest {
                prompt_ids: vec![i + 1],
                max_tokens: 2,
                sampler: model::sampler::SamplerConfig {
                    temperature: 0.0,
                    ..model::sampler::SamplerConfig::default()
                },
                stop_token_ids: std::collections::BTreeSet::new(),
                codec: std::sync::Arc::clone(&codec),
                vision: None,
                prefix_checkpoint_len: None,
                history_checkpoint_len: None,
                logprobs: false,
                top_logprobs: 0,
            };
            let rx = handle
                .try_generate(req)
                .expect("request beyond session limit must queue instead of failing");
            rxs.push((i, rx));
        }
        for (i, mut rx) in rxs {
            let mut got = None;
            while let Some(ev) = rx.recv().await {
                if let super::EngineEvent::Finished(out) = ev {
                    got = Some(out.generated_ids);
                }
            }
            let expected = (i + 1) % 7;
            assert_eq!(got, Some(vec![expected, expected]));
        }
    }
}
