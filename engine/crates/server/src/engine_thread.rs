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
use crate::detok::IncrementalDetok;

pub const SERVER_CONTEXT_LIMIT: usize = 2048;

/// Teto do kernel de atenção hoje (o cache da QSA é alocado até este valor).
/// A IDXb é quem levanta este teto; a IDXa só torna o cap configurável.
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
            None | Some("") => if indexer { KERNEL_CONTEXT_LIMIT } else { SERVER_CONTEXT_LIMIT },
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
    /// continua preso a [`KERNEL_CONTEXT_LIMIT`] até a IDXb levantar o teto.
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

enum EngineSlot {
    Plain(Box<dyn LmEngine>),
    Spec(Box<dyn SpecLmEngine>),
}

fn batch_decode_enabled() -> bool {
    matches!(
        std::env::var("LLMH_BATCH_DECODE").as_deref().map(str::trim),
        Ok("1") | Ok("true") | Ok("on")
    )
}

fn batch_decode_cap() -> usize {
    std::env::var("LLMH_BATCH_CAP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0 && n <= 2048)
        .unwrap_or(2048)
}

const MAX_BATCH_SLOTS: usize = 8;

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

    fn batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        match self {
            Self::Plain(e) => e.batch_import_snapshot(slot, snap),
            Self::Spec(e) => e.spec_batch_import_snapshot(slot, snap),
        }
    }

    fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        match self {
            Self::Plain(e) => e.batch_reset_spec_slot(slot, prompt_tokens),
            Self::Spec(e) => e.spec_batch_reset_spec_slot(slot, prompt_tokens),
        }
    }

    fn batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        match self {
            Self::Plain(e) => e.batch_export_snapshot(slot),
            Self::Spec(e) => e.spec_batch_export_snapshot(slot),
        }
    }

    fn batch_step_logits(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Plain(e) => e.batch_step_logits(slot_ids, token_ids),
            Self::Spec(e) => e.spec_batch_step_logits(slot_ids, token_ids),
        }
    }

    fn batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        match self {
            Self::Plain(e) => e.batch_step_argmax(slot_ids, token_ids),
            Self::Spec(e) => e.spec_batch_step_argmax(slot_ids, token_ids),
        }
    }

    fn batch_step_spec_verify(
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

struct EngineJob {
    request: GenerationRequest,
    events: tokio_mpsc::Sender<EngineEvent>,
    enqueued_at: std::time::Instant,
    _busy: BusyPermit,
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
                "aviso: LLMH_KV_CAP={} limitado a {context_limit} tokens (teto do kernel até a IDXb)",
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
                let batch_cap = batch_decode_cap();
                let mut batch_ready = false;
                if batch_enabled {
                    match engine.ensure_batch_pool(MAX_BATCH_SLOTS, batch_cap) {
                        Ok(true) => {
                            batch_ready = true;
                            eprintln!("batch_rt: enabled LLMH_BATCH_DECODE=1 slots={MAX_BATCH_SLOTS} cap={batch_cap}");
                        }
                        Ok(false) => {
                            eprintln!("batch_rt: engine does not support batch decode; falling back to queue");
                        }
                        Err(e) => {
                            eprintln!("batch_rt: failed to init batch pool ({e}); falling back to queue");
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
                    if !batch_ready || first_job.request.vision.is_some() {
                        run_job(&mut engine, first_job, &mut prefix_cache);
                        continue;
                    }
                    // Brief coalescing drain: pick up immediately waiting text jobs for row-batching.
                    let mut jobs = vec![first_job];
                    while jobs.len() < MAX_BATCH_SLOTS {
                        match receiver.try_recv() {
                            Ok(next) => {
                                if max_queue > 0 {
                                    worker_queued.fetch_sub(1, Ordering::AcqRel);
                                }
                                let nw = next.enqueued_at.elapsed().as_secs_f64() * 1000.0;
                                eprintln!("ttft_prof: queue_wait_ms={nw:.2} batch_coalesce=1");
                                if next.request.vision.is_some() {
                                    run_job(&mut engine, next, &mut prefix_cache);
                                } else {
                                    jobs.push(next);
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    if jobs.len() == 1 {
                        run_job(&mut engine, jobs.pop().expect("len==1"), &mut prefix_cache);
                    } else {
                        run_batch_wave(&mut engine, jobs, &receiver, &worker_queued, max_queue, batch_cap, &mut prefix_cache);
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
            eprintln!("aviso: max_tokens={} clamped to {} (prompt={}, context_limit={})", request.max_tokens, available, prompt_tokens, self.context_limit);
            request.max_tokens = available;
        }
        // Validate at admission so client errors remain HTTP 400 rather than
        // becoming an asynchronous engine failure.
        Sampler::new(request.sampler.clone(), &[])
            .map_err(|error| SubmitError::InvalidSampler(error.to_string()))?;

        let permit = if self.max_queue == 0 {
            self.busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .map_err(|_| SubmitError::Busy)?;
            BusyPermit {
                busy: Arc::clone(&self.busy),
            }
        } else {
            self.queued.fetch_add(1, Ordering::AcqRel);
            BusyPermit {
                busy: Arc::clone(&self.busy),
            }
        };
        let (event_sender, event_receiver) = tokio_mpsc::channel(16);
        let job = EngineJob {
            request,
            events: event_sender,
            enqueued_at: std::time::Instant::now(),
            _busy: permit,
        };
        match self.sender.try_send(job) {
            Ok(()) => Ok(event_receiver),
            Err(mpsc::TrySendError::Full(job)) => {
                if self.max_queue > 0 {
                    self.queued.fetch_sub(1, Ordering::AcqRel);
                }
                drop(job);
                Err(SubmitError::Busy)
            }
            Err(mpsc::TrySendError::Disconnected(job)) => {
                if self.max_queue > 0 {
                    self.queued.fetch_sub(1, Ordering::AcqRel);
                }
                drop(job);
                Err(SubmitError::Shutdown)
            }
        }
    }
}

fn run_job(engine: &mut EngineSlot, job: EngineJob, prefix_cache: &mut PrefixCache) {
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
    if let Err(error) = result {
        // If the receiver disconnected, generation has already been cancelled
        // by backpressure/send failure and this second send is harmless.
        let _ = events.blocking_send(EngineEvent::Error(error.to_string()));
    }
}

struct ActiveBatchSlot {
    slot: u32,
    job: EngineJob,
    sampler: Sampler,
    detok: IncrementalDetok,
    generated_ids: Vec<u32>,
    last_token: u32,
    greedy: bool,
    finish_reason: FinishReason,
    done: bool,
    cached_tokens: usize,
}

fn admit_batch_slot(
    engine: &mut EngineSlot,
    slot: u32,
    job: EngineJob,
    prefix_cache: &mut PrefixCache,
    batch_cap: usize,
) -> Option<ActiveBatchSlot> {
    if job.request.prompt_ids.len() + job.request.max_tokens > batch_cap {
        run_job(engine, job, prefix_cache);
        return None;
    }
    let logits_res = match engine {
        EngineSlot::Plain(lm) => prefill_with_cache(
            &mut **lm,
            &job.request.prompt_ids,
            job.request.prefix_checkpoint_len,
            prefix_cache,
        ),
        EngineSlot::Spec(spec) => {
            let policy = PrefixCachePolicy::from_env();
            match try_spec_prefix_cache_hit(&mut **spec, &job.request.prompt_ids, prefix_cache, policy) {
                Ok(Some((l, cached_tokens))) => Ok((l, cached_tokens)),
                Ok(None) => {
                    spec.reset();
                    let t0 = std::time::Instant::now();
                    let l = if policy == PrefixCachePolicy::Exact
                        && prefix_cache.use_full_snapshots()
                        && let Some(cp_len) = job.request.prefix_checkpoint_len
                        && (MIN_SYSTEM_CHECKPOINT_TOKENS..job.request.prompt_ids.len()).contains(&cp_len)
                    {
                        match spec.prefill(&job.request.prompt_ids[..cp_len]) {
                            Ok(sys_logits) => {
                                if let Some((snapshot, byte_size, has_kv)) =
                                    capture_spec_snapshot(&**spec, prefix_cache)
                                    && has_kv
                                {
                                    prefix_cache.store_after_reset(PrefixCacheSlot {
                                        prompt_ids: job.request.prompt_ids[..cp_len].to_vec(),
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
                                spec.spec_prefill_continue(&job.request.prompt_ids[cp_len..])
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        spec.prefill(&job.request.prompt_ids)
                    };
                    if let Ok(ref ok_l) = l {
                        eprintln!(
                            "ttft_prof: prefill_ms={:.2} prompt_tokens={}",
                            t0.elapsed().as_secs_f64() * 1000.0,
                            job.request.prompt_ids.len()
                        );
                        if policy == PrefixCachePolicy::Exact
                            && let Some((snapshot, byte_size, has_kv)) =
                                capture_spec_snapshot(&**spec, prefix_cache)
                        {
                            prefix_cache.store_after_reset(PrefixCacheSlot {
                                prompt_ids: job.request.prompt_ids.clone(),
                                logits: ok_l.clone(),
                                snapshot,
                                byte_size,
                                has_kv,
                                last_used: 0,
                            });
                        }
                    }
                    l.map(|l| (l, 0))
                }
                Err(e) => Err(e),
            }
        }
    };
    let (logits, cached_tokens) = match logits_res {
        Ok(v) => v,
        Err(e) => {
            let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
            return None;
        }
    };
    let cached_tokens = cached_tokens.min(job.request.prompt_ids.len());
    let snap = match engine {
        EngineSlot::Plain(lm) => lm.take_full_prefix_snapshot(),
        EngineSlot::Spec(spec) => spec.spec_take_full_prefix_snapshot(),
    };
    let Some(snap) = snap else {
        let _ = job.events.blocking_send(EngineEvent::Error("missing full prefix snapshot".into()));
        return None;
    };
    if let Err(e) = engine.batch_import_snapshot(slot as usize, snap.as_ref()) {
        let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
        return None;
    }
    // Audit #2: re-seed the slot's speculative lookup state from the new
    // request's prompt so stale draft histories never carry over into the
    // first batch wave on a reused slot (no-op when the packed flag is off).
    engine.batch_reset_spec_slot(slot as usize, &job.request.prompt_ids);

    let prompt_usize: Vec<usize> = job.request.prompt_ids.iter().map(|&id| id as usize).collect();
    let mut sampler = match Sampler::new(job.request.sampler.clone(), &prompt_usize) {
        Ok(s) => s,
        Err(e) => {
            let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
            return None;
        }
    };
    let mut detok = IncrementalDetok::new();
    let mut generated_ids = Vec::with_capacity(job.request.max_tokens);
    let mut finish_reason = FinishReason::Length;
    let mut done = job.request.max_tokens == 0;
    let mut last_token = 0u32;

    if !done {
        match sampler.sample(&logits) {
            Ok(tok_usize) => {
                let tok = tok_usize as u32;
                last_token = tok;
                generated_ids.push(tok);
                if job.request.stop_token_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                    done = true;
                } else if emit_token(tok, &job.request, &mut detok, &job.events, None).is_err() {
                    done = true;
                } else if generated_ids.len() >= job.request.max_tokens {
                    done = true;
                }
            }
            Err(e) => {
                let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
                return None;
            }
        }
    }

    let greedy = job.request.sampler.temperature <= 0.0;
    Some(ActiveBatchSlot {
        slot,
        job,
        sampler,
        detok,
        generated_ids,
        last_token,
        greedy,
        finish_reason,
        done,
        cached_tokens,
    })
}

fn finish_batch_slot(s: ActiveBatchSlot) {
    let _ = s.job.events.blocking_send(EngineEvent::Finished(GenerationOutput {
        prompt_tokens: s.job.request.prompt_ids.len(),
        completion_tokens: s.generated_ids.len(),
        generated_ids: s.generated_ids,
        finish_reason: s.finish_reason,
        cached_tokens: s.cached_tokens,
    }));
}

fn run_batch_wave(
    engine: &mut EngineSlot,
    initial_jobs: Vec<EngineJob>,
    receiver: &mpsc::Receiver<EngineJob>,
    worker_queued: &Arc<AtomicUsize>,
    max_queue: usize,
    batch_cap: usize,
    prefix_cache: &mut PrefixCache,
) {
    let mut free_slots: Vec<u32> = (0..MAX_BATCH_SLOTS as u32).rev().collect();
    let mut active: Vec<ActiveBatchSlot> = Vec::with_capacity(MAX_BATCH_SLOTS);
    let wave_started = std::time::Instant::now();
    let mut total_batch_steps = 0usize;
    let mut total_batch_toks = 0usize;

    for job in initial_jobs {
        if let Some(slot_id) = free_slots.pop() {
            if let Some(slot_state) = admit_batch_slot(engine, slot_id, job, prefix_cache, batch_cap) {
                if slot_state.done {
                    finish_batch_slot(slot_state);
                    free_slots.push(slot_id);
                } else {
                    active.push(slot_state);
                }
            } else {
                free_slots.push(slot_id);
            }
        }
    }

    eprintln!("batch_rt: wave_start active={}", active.len());

    while !active.is_empty() {
        // Continuously admit waiting text jobs into any free slots.
        while !free_slots.is_empty() {
            match receiver.try_recv() {
                Ok(next) => {
                    if max_queue > 0 {
                        worker_queued.fetch_sub(1, Ordering::AcqRel);
                    }
                    if next.request.vision.is_some() {
                        run_job(engine, next, prefix_cache);
                        continue;
                    }
                    let slot_id = free_slots.pop().expect("non-empty");
                    if let Some(slot_state) = admit_batch_slot(engine, slot_id, next, prefix_cache, batch_cap) {
                        if slot_state.done {
                            finish_batch_slot(slot_state);
                            free_slots.push(slot_id);
                        } else {
                            active.push(slot_state);
                        }
                    } else {
                        free_slots.push(slot_id);
                    }
                }
                Err(_) => break,
            }
        }

        if active.len() == 1 {
            // Drain final remaining slot using single-slot decode on trunk.
            let mut s = active.pop().expect("len==1");
            if let Some(snap) = engine.batch_export_snapshot(s.slot as usize) {
                let restore_res = match engine {
                    EngineSlot::Plain(lm) => lm.restore_prefix_snapshot(snap.as_ref()),
                    EngineSlot::Spec(spec) => spec.spec_restore_prefix_snapshot(snap.as_ref()),
                };
                if restore_res.is_ok() {
                    while !s.done {
                        let logits_res = match engine {
                            EngineSlot::Plain(lm) => lm.decode(s.last_token),
                            EngineSlot::Spec(spec) => spec.decode(s.last_token),
                        };
                        let Ok(logits) = logits_res else { break };
                        let Ok(tok_usize) = s.sampler.sample(&logits) else { break };
                        let tok = tok_usize as u32;
                        s.last_token = tok;
                        s.generated_ids.push(tok);
                        if s.job.request.stop_token_ids.contains(&tok) {
                            s.finish_reason = FinishReason::Stop;
                            s.done = true;
                        } else if emit_token(tok, &s.job.request, &mut s.detok, &s.job.events, None).is_err()
                            || s.generated_ids.len() >= s.job.request.max_tokens
                        {
                            s.done = true;
                        }
                    }
                }
            }
            finish_batch_slot(s);
            break;
        }

        let slot_ids: Vec<u32> = active.iter().map(|s| s.slot).collect();
        let token_ids: Vec<u32> = active.iter().map(|s| s.last_token).collect();
        let all_greedy = active.iter().all(|s| s.greedy);

        // Audit #2: when every slot is greedy and `LLMH_BATCH_SPEC_PACKED=1`,
        // run the single-pass packed speculative verify wave (may emit more
        // than one token per slot). Default (flag unset or `0`) keeps the
        // exact existing `batch_step_argmax` / `batch_step_logits` path with
        // 1 token per slot.
        let next_waves: Result<Vec<Vec<u32>>> = if all_greedy
            && gpu::batch_spec::batch_spec_packed_enabled()
        {
            engine.batch_step_spec_verify(&slot_ids, &token_ids, 2)
        } else if all_greedy {
            engine
                .batch_step_argmax(&slot_ids, &token_ids)
                .map(|toks| toks.into_iter().map(|t| vec![t]).collect())
        } else {
            engine
                .batch_step_logits(&slot_ids, &token_ids)
                .and_then(|all_logits| {
                    active
                        .iter_mut()
                        .zip(all_logits.iter())
                        .map(|(s, l)| s.sampler.sample(l).map(|t| vec![t as u32]).map_err(|e| anyhow!(e)))
                        .collect()
                })
        };

        let next_waves = match next_waves {
            Ok(t) => t,
            Err(e) => {
                let msg = e.to_string();
                for s in active.drain(..) {
                    let _ = s.job.events.blocking_send(EngineEvent::Error(msg.clone()));
                }
                break;
            }
        };

        total_batch_steps += 1;
        total_batch_toks += next_waves.iter().map(|w| w.len()).sum::<usize>();

        let mut remaining = Vec::with_capacity(active.len());
        for (mut s, emitted) in active.drain(..).zip(next_waves.into_iter()) {
            for tok in emitted {
                s.last_token = tok;
                s.generated_ids.push(tok);
                if s.job.request.stop_token_ids.contains(&tok) {
                    s.finish_reason = FinishReason::Stop;
                    s.done = true;
                } else if emit_token(tok, &s.job.request, &mut s.detok, &s.job.events, None).is_err()
                    || s.generated_ids.len() >= s.job.request.max_tokens
                {
                    s.done = true;
                }
                if s.done {
                    break;
                }
            }
            if s.done {
                free_slots.push(s.slot);
                finish_batch_slot(s);
            } else {
                remaining.push(s);
            }
        }
        active = remaining;
    }

    let wall_ms = wave_started.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "batch_rt: wave_done steps={total_batch_steps} batch_toks={total_batch_toks} wall_ms={wall_ms:.1}"
    );
}

/// IDXi: with `LLMH_HOST_PROF=1`, print the host stage timers of this request.
fn report_host_prof(label: &str, tokens: usize, decode_started: std::time::Instant) {
    if host_prof::enabled() {
        let wall = decode_started.elapsed().as_secs_f64() * 1e3;
        host_prof::report(&format!("{label} decode_wall={wall:.2}ms"), tokens);
    }
}

fn emit_token(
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
        .blocking_send(EngineEvent::Token(GeneratedToken { id: token, text, logprob }))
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixCachePolicy { Off, Exact }
impl PrefixCachePolicy {
    fn from_env() -> Self {
        match std::env::var("LLMH_PREFIX_CACHE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0") | Some("off") | Some("none") | Some("false") => Self::Off,
            _ => Self::Exact,
        }
    }
}

struct PrefixCacheSlot {
    prompt_ids: Vec<u32>,
    logits: Vec<f32>,
    snapshot: Box<dyn std::any::Any + Send>,
    byte_size: usize,
    has_kv: bool,
    last_used: u64,
}

/// Multi-slot prefix cache supporting two modes:
/// - **Portable LRU pool** (`LLMH_PREFIX_CACHE_MAX_MB > 0` and engine returns
///   full KV+indexer snapshots): divergent agent conversations coexist cleanly
///   within the byte budget and `LLMH_PREFIX_CACHE_SLOTS`.
/// - **Monotonic zero-copy chain** (fallback when `max_bytes == 0` or snapshot
///   has no KV bytes): only prefixes of the live GPU KV buffer are retained.
struct PrefixCache {
    slots: Vec<PrefixCacheSlot>,
    max_slots: usize,
    max_bytes: usize,
    total_bytes: usize,
    clock: u64,
}

impl PrefixCache {
    fn from_env() -> Self {
        let max_slots = std::env::var("LLMH_PREFIX_CACHE_SLOTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(4);
        let max_mb = std::env::var("LLMH_PREFIX_CACHE_MAX_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2048);
        Self {
            slots: Vec::with_capacity(max_slots),
            max_slots,
            max_bytes: max_mb.saturating_mul(1024 * 1024),
            total_bytes: 0,
            clock: 0,
        }
    }

    fn use_full_snapshots(&self) -> bool {
        self.max_bytes > 0
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn find_exact_idx(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .rposition(|s| s.prompt_ids.as_slice() == prompt_ids)
    }

    /// Longest block-aligned common prefix length with any cached slot strictly
    /// shorter than `prompt_ids.len()` and at least `MIN_SYSTEM_CHECKPOINT_TOKENS`.
    fn find_best_partial_prefix_len(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .filter_map(|s| {
                let lcp = s
                    .prompt_ids
                    .iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let aligned = (lcp / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
                if aligned >= MIN_SYSTEM_CHECKPOINT_TOKENS && aligned < prompt_ids.len() {
                    Some(aligned)
                } else {
                    None
                }
            })
            .max()
    }

    fn find_longest_prefix_idx(&self, prompt_ids: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                prompt_ids.len() > s.prompt_ids.len() && prompt_ids.starts_with(&s.prompt_ids)
            })
            .max_by_key(|(_, s)| s.prompt_ids.len())
            .map(|(i, _)| i)
    }

    fn touch(&mut self, idx: usize) {
        let tick = self.next_tick();
        if let Some(slot) = self.slots.get_mut(idx) {
            slot.last_used = tick;
        }
    }

    fn evict_lru_until(&mut self, incoming_bytes: usize) {
        while !self.slots.is_empty()
            && (self.slots.len() >= self.max_slots
                || self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes)
        {
            let evict_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let removed = self.slots.remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
        }
    }

    fn store_after_reset(&mut self, mut slot: PrefixCacheSlot) {
        slot.last_used = self.next_tick();
        if slot.has_kv && self.max_bytes > 0 {
            if slot.byte_size > self.max_bytes {
                return;
            }
            // Drop any non-portable slots since the GPU KV buffer was reset.
            self.retain_portable();
            // Deduplicate identical prompt before inserting.
            self.remove_exact(&slot.prompt_ids);
            self.evict_lru_until(slot.byte_size);
            self.total_bytes = self.total_bytes.saturating_add(slot.byte_size);
            self.slots.push(slot);
        } else {
            self.slots.clear();
            self.total_bytes = slot.byte_size;
            self.slots.push(slot);
        }
    }

    fn store_checkpoint(&mut self, mut slot: PrefixCacheSlot) {
        slot.last_used = self.next_tick();
        if slot.has_kv && self.max_bytes > 0 {
            if slot.byte_size > self.max_bytes {
                return;
            }
            self.retain_portable();
            self.remove_exact(&slot.prompt_ids);
            self.evict_lru_until(slot.byte_size);
            self.total_bytes = self.total_bytes.saturating_add(slot.byte_size);
            self.slots.push(slot);
        } else {
            // Retain only checkpoints that remain valid prefixes of the extended KV cache.
            self.slots.retain(|s| {
                s.prompt_ids.len() < slot.prompt_ids.len()
                    && slot.prompt_ids.starts_with(&s.prompt_ids)
            });
            if self.slots.len() >= self.max_slots {
                // Keep slot 0 (usually system/root prompt) and evict oldest intermediate turn.
                let evict_idx = if self.slots.len() > 1 { 1 } else { 0 };
                self.slots.remove(evict_idx);
            }
            self.total_bytes = self.slots.iter().map(|s| s.byte_size).sum::<usize>() + slot.byte_size;
            self.slots.push(slot);
        }
    }

    fn retain_portable(&mut self) {
        let mut kept = 0usize;
        self.slots.retain(|s| {
            if s.has_kv {
                kept = kept.saturating_add(s.byte_size);
                true
            } else {
                false
            }
        });
        self.total_bytes = kept;
    }

    fn remove_exact(&mut self, prompt_ids: &[u32]) {
        if let Some(idx) = self.find_exact_idx(prompt_ids) {
            let removed = self.slots.remove(idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
        }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.total_bytes = 0;
    }
}

fn capture_lm_snapshot<E: LmEngine + ?Sized>(
    engine: &E,
    cache: &PrefixCache,
) -> Option<(Box<dyn std::any::Any + Send>, usize, bool)> {
    let snap = if cache.use_full_snapshots() {
        engine
            .take_full_prefix_snapshot()
            .or_else(|| engine.take_prefix_snapshot())?
    } else {
        engine.take_prefix_snapshot()?
    };
    let bytes = engine.prefix_snapshot_bytes(snap.as_ref());
    let has_kv = engine.prefix_snapshot_has_kv(snap.as_ref());
    Some((snap, bytes, has_kv))
}

fn capture_spec_snapshot(
    engine: &dyn SpecLmEngine,
    cache: &PrefixCache,
) -> Option<(Box<dyn std::any::Any + Send>, usize, bool)> {
    let snap = if cache.use_full_snapshots() {
        engine
            .spec_take_full_prefix_snapshot()
            .or_else(|| engine.spec_take_prefix_snapshot())?
    } else {
        engine.spec_take_prefix_snapshot()?
    };
    let bytes = engine.spec_prefix_snapshot_bytes(snap.as_ref());
    let has_kv = engine.spec_prefix_snapshot_has_kv(snap.as_ref());
    Some((snap, bytes, has_kv))
}

const MIN_SYSTEM_CHECKPOINT_TOKENS: usize = 64;
/// Align prefix checkpoints to block boundaries so shared prefixes are reusable
/// across divergent conversations (paged-KV block size = 64).
const PREFIX_BLOCK_TOKENS: usize = 64;

fn align_prefix_checkpoint(cp_len: usize) -> usize {
    let aligned = (cp_len / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    if aligned >= MIN_SYSTEM_CHECKPOINT_TOKENS { aligned } else { cp_len }
}

/// Chooses the checkpoint length for a cold prefill: the codec-supplied
/// system checkpoint (aligned), a block-aligned partial prefix discovered
/// against existing `PrefixCache` slots, or whichever of the two is longer.
fn choose_checkpoint_len(
    prompt_ids: &[u32],
    prefix_checkpoint_len: Option<usize>,
    cache: &PrefixCache,
) -> Option<usize> {
    let explicit = prefix_checkpoint_len
        .map(align_prefix_checkpoint)
        .filter(|&len| len >= MIN_SYSTEM_CHECKPOINT_TOKENS && len < prompt_ids.len());
    let partial = cache.find_best_partial_prefix_len(prompt_ids);
    match (explicit, partial) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn prefill_with_cache<E: LmEngine + ?Sized>(
    engine: &mut E,
    prompt_ids: &[u32],
    prefix_checkpoint_len: Option<usize>,
    cache: &mut PrefixCache,
) -> Result<(Vec<f32>, usize)> {
    let policy = PrefixCachePolicy::from_env();
    eprintln!(
        "ttft_prof: prefix_cache_policy={:?} slots={} cache_mb={:.1}",
        policy,
        cache.slots.len(),
        cache.total_bytes as f64 / (1024.0 * 1024.0)
    );
    if policy == PrefixCachePolicy::Exact {
        if let Some(idx) = cache.find_exact_idx(prompt_ids) {
            cache.touch(idx);
            let s = &cache.slots[idx];
            engine.restore_prefix_snapshot(s.snapshot.as_ref())?;
            eprintln!("ttft_prof: prefix_cache=exact_hit prefix_tokens={}", s.prompt_ids.len());
            return Ok((s.logits.clone(), s.prompt_ids.len().min(prompt_ids.len())));
        }
        if let Some(idx) = cache.find_longest_prefix_idx(prompt_ids) {
            cache.touch(idx);
            let prefix_len = cache.slots[idx].prompt_ids.len();
            engine.restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
            let delta = &prompt_ids[prefix_len..];
            let prefill_started = std::time::Instant::now();
            let logits = engine.prefill_continue(delta)?;
            eprintln!(
                "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
                prefix_len,
                delta.len(),
                prefill_started.elapsed().as_secs_f64() * 1000.0
            );
            if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache) {
                cache.store_checkpoint(PrefixCacheSlot {
                    prompt_ids: prompt_ids.to_vec(),
                    logits: logits.clone(),
                    snapshot,
                    byte_size,
                    has_kv,
                    last_used: 0,
                });
                eprintln!(
                    "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
                    prompt_ids.len(),
                    cache.slots.len(),
                    has_kv,
                    cache.total_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            return Ok((logits, prefix_len.min(prompt_ids.len())));
        }
    }
    engine.reset();
    let prefill_started = std::time::Instant::now();
    let logits = if policy == PrefixCachePolicy::Exact
        && cache.use_full_snapshots()
        && let Some(cp_len) = choose_checkpoint_len(prompt_ids, prefix_checkpoint_len, cache)
    {
        let sys_logits = engine.prefill(&prompt_ids[..cp_len])?;
        if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache)
            && has_kv
        {
            cache.store_after_reset(PrefixCacheSlot {
                prompt_ids: prompt_ids[..cp_len].to_vec(),
                logits: sys_logits,
                snapshot,
                byte_size,
                has_kv,
                last_used: 0,
            });
            eprintln!(
                "ttft_prof: prefix_cache=store_system prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                cache.slots.len(),
                cache.total_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        engine.prefill_continue(&prompt_ids[cp_len..])?
    } else {
        engine.prefill(prompt_ids)?
    };
    eprintln!("ttft_prof: prefill_ms={:.2} prompt_tokens={}", prefill_started.elapsed().as_secs_f64()*1000.0, prompt_ids.len());
    if policy == PrefixCachePolicy::Exact {
        if let Some((snapshot, byte_size, has_kv)) = capture_lm_snapshot(engine, cache) {
            cache.store_after_reset(PrefixCacheSlot {
                prompt_ids: prompt_ids.to_vec(),
                logits: logits.clone(),
                snapshot,
                byte_size,
                has_kv,
                last_used: 0,
            });
            eprintln!(
                "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
                prompt_ids.len(),
                cache.slots.len(),
                has_kv,
                cache.total_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    } else {
        cache.clear();
    }
    Ok((logits, 0))
}

fn generate(
    engine: &mut dyn LmEngine,
    request: &GenerationRequest,
    events: &tokio_mpsc::Sender<EngineEvent>,
    prefix_cache: &mut PrefixCache,
) -> Result<()> {
    let (mut logits, cached_tokens) = if let Some(vision) = request.vision.as_ref() {
        prefix_cache.clear();
        engine.reset();
        let prefill_started = std::time::Instant::now();
        let l = engine.prefill_vision(
            &request.prompt_ids,
            vision.image_token_id,
            &vision.embeds,
        )?;
        eprintln!(
            "ttft_prof: vision_prefill_ms={:.2} prompt_tokens={}",
            prefill_started.elapsed().as_secs_f64() * 1000.0,
            request.prompt_ids.len()
        );
        (l, 0)
    } else {
        prefill_with_cache(engine, &request.prompt_ids, request.prefix_checkpoint_len, prefix_cache)?
    };
    let cached_tokens = cached_tokens.min(request.prompt_ids.len());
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
    report_host_prof("ar", generated_ids.len(), decode_started);
    let output = GenerationOutput {
        prompt_tokens: request.prompt_ids.len(),
        completion_tokens: generated_ids.len(),
        generated_ids,
        finish_reason,
        cached_tokens,
    };
    events
        .blocking_send(EngineEvent::Finished(output))
        .map_err(|_| anyhow!("stream receiver disconnected"))?;
    Ok(())
}

fn try_spec_prefix_cache_hit(
    engine: &mut dyn SpecLmEngine,
    prompt_ids: &[u32],
    cache: &mut PrefixCache,
    policy: PrefixCachePolicy,
) -> Result<Option<(Vec<f32>, usize)>> {
    if policy != PrefixCachePolicy::Exact {
        return Ok(None);
    }
    if let Some(idx) = cache.find_exact_idx(prompt_ids) {
        cache.touch(idx);
        let s = &cache.slots[idx];
        engine.spec_restore_prefix_snapshot(s.snapshot.as_ref())?;
        eprintln!("ttft_prof: prefix_cache=exact_hit prefix_tokens={}", s.prompt_ids.len());
        return Ok(Some((s.logits.clone(), s.prompt_ids.len().min(prompt_ids.len()))));
    }

    let Some(idx) = cache.find_longest_prefix_idx(prompt_ids) else {
        return Ok(None);
    };
    cache.touch(idx);
    let prefix_len = cache.slots[idx].prompt_ids.len();
    engine.spec_restore_prefix_snapshot(cache.slots[idx].snapshot.as_ref())?;
    let delta = &prompt_ids[prefix_len..];
    let t0 = std::time::Instant::now();
    let logits = engine.spec_prefill_continue(delta)?;
    eprintln!(
        "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
        prefix_len,
        delta.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    if let Some((snapshot, byte_size, has_kv)) = capture_spec_snapshot(engine, cache) {
        cache.store_checkpoint(PrefixCacheSlot {
            prompt_ids: prompt_ids.to_vec(),
            logits: logits.clone(),
            snapshot,
            byte_size,
            has_kv,
            last_used: 0,
        });
        eprintln!(
            "ttft_prof: prefix_cache=store prefix_tokens={} slots={} has_kv={} cache_mb={:.1}",
            prompt_ids.len(),
            cache.slots.len(),
            has_kv,
            cache.total_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(Some((logits, prefix_len.min(prompt_ids.len()))))
}

fn generate_spec(
    engine: &mut dyn SpecLmEngine,
    request: &GenerationRequest,
    events: &tokio_mpsc::Sender<EngineEvent>,
    prefix_cache: &mut PrefixCache,
) -> Result<()> {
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

    let (logits, cached_tokens) = match try_spec_prefix_cache_hit(engine, &request.prompt_ids, prefix_cache, policy_cache)? {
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
                )
            {
                let sys_logits = engine.prefill(&request.prompt_ids[..cp_len])?;
                if let Some((snapshot, byte_size, has_kv)) = capture_spec_snapshot(engine, prefix_cache)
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
            eprintln!("ttft_prof: prefill_ms={:.2} prompt_tokens={}", prefill_started.elapsed().as_secs_f64()*1000.0, request.prompt_ids.len());
            if policy_cache == PrefixCachePolicy::Exact {
                if let Some((snapshot, byte_size, has_kv)) = capture_spec_snapshot(engine, prefix_cache) {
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
    }
    let output = GenerationOutput {
        prompt_tokens: request.prompt_ids.len(),
        completion_tokens: generated_ids.len(),
        generated_ids,
        finish_reason,
        cached_tokens,
    };
    events
        .blocking_send(EngineEvent::Finished(output))
        .map_err(|_| anyhow!("stream receiver disconnected"))?;
    Ok(())
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::align_prefix_checkpoint;

    #[test]
    fn align_prefix_checkpoint_rounds_down_to_block() {
        assert_eq!(align_prefix_checkpoint(64), 64);
        assert_eq!(align_prefix_checkpoint(65), 64);
        assert_eq!(align_prefix_checkpoint(127), 64);
        assert_eq!(align_prefix_checkpoint(128), 128);
        assert_eq!(align_prefix_checkpoint(200), 192);
        // below min block keeps original
        assert_eq!(align_prefix_checkpoint(32), 32);
    }

    fn cache_with_slots(slot_seqs: &[Vec<u32>]) -> super::PrefixCache {
        super::PrefixCache {
            slots: slot_seqs
                .iter()
                .enumerate()
                .map(|(i, ids)| super::PrefixCacheSlot {
                    prompt_ids: ids.clone(),
                    logits: vec![],
                    snapshot: Box::new(()),
                    byte_size: 0,
                    has_kv: false,
                    last_used: i as u64,
                })
                .collect(),
            max_slots: 8,
            max_bytes: 0,
            total_bytes: 0,
            clock: 0,
        }
    }

    #[test]
    fn partial_prefix_finds_block_aligned_lcp() {
        // Slot shares 150 tokens with the prompt; aligned LCP is 128.
        let slot_ids: Vec<u32> = (0..150).collect();
        let prompt: Vec<u32> = (0..200).collect();
        let cache = cache_with_slots(&[slot_ids]);
        assert_eq!(cache.find_best_partial_prefix_len(&prompt), Some(128));
    }

    #[test]
    fn partial_prefix_ignores_short_and_full_matches() {
        // Shared prefix of only 32 tokens aligns to 0 blocks -> ignored.
        let prompt_short_share: Vec<u32> = (0..100).collect();
        let cache_short = cache_with_slots(&[(0..32).collect::<Vec<u32>>()]);
        assert_eq!(
            cache_short.find_best_partial_prefix_len(&prompt_short_share),
            None
        );

        // Full match (slot == prompt, len multiple of block): not strictly shorter aligned.
        let prompt_full: Vec<u32> = (0..192).collect();
        let cache_full = cache_with_slots(&[prompt_full.clone()]);
        assert_eq!(cache_full.find_best_partial_prefix_len(&prompt_full), None);
    }

    #[test]
    fn choose_checkpoint_len_prefers_longer_of_explicit_and_partial() {
        let prompt: Vec<u32> = (0..300).collect();
        // explicit Some(70) aligns to 64, partial from a 200-token slot aligns to 192
        // -> the longer partial wins.
        let cache = cache_with_slots(&[(0..200).collect::<Vec<u32>>()]);
        assert_eq!(
            super::choose_checkpoint_len(&prompt, Some(70), &cache),
            Some(192)
        );

        // explicit longer than partial: explicit wins.
        let cache_short = cache_with_slots(&[(0..128).collect::<Vec<u32>>()]);
        assert_eq!(
            super::choose_checkpoint_len(&prompt, Some(256), &cache_short),
            Some(256)
        );

        // explicit only / partial only / none.
        let empty = cache_with_slots(&[]);
        assert_eq!(super::choose_checkpoint_len(&prompt, Some(129), &empty), Some(128));
        assert_eq!(
            super::choose_checkpoint_len(&prompt, None, &cache),
            Some(192)
        );
        assert_eq!(super::choose_checkpoint_len(&prompt, None, &empty), None);
    }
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
        assert!(error.contains("LLMH_QSA_INDEXER=1"), "mensagem clara: {error}");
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
        assert_eq!(ContextCap::parse(Some("1024"), Some("1")).unwrap().effective_limit(65_536), 1024);
        // O motor também limita: o menor vence.
        assert_eq!(ContextCap::parse(Some("1024"), None).unwrap().effective_limit(512), 512);
    }

    #[test]
    fn invalid_values_are_refused() {
        assert!(ContextCap::parse(Some("abc"), None).is_err());
        assert!(ContextCap::parse(Some("0"), None).is_err());
        assert!(ContextCap::parse(None, Some("sim")).is_err());
    }

    fn dummy_slot(ids: &[u32], byte_size: usize, has_kv: bool) -> super::PrefixCacheSlot {
        super::PrefixCacheSlot {
            prompt_ids: ids.to_vec(),
            logits: vec![1.0],
            snapshot: Box::new(()),
            byte_size,
            has_kv,
            last_used: 0,
        }
    }

    #[test]
    fn portable_prefix_cache_retains_divergent_prompts_with_lru_eviction() {
        let mut cache = super::PrefixCache {
            slots: Vec::new(),
            max_slots: 3,
            max_bytes: 250,
            total_bytes: 0,
            clock: 0,
        };
        cache.store_after_reset(dummy_slot(&[1, 2, 3], 100, true));
        cache.store_after_reset(dummy_slot(&[4, 5, 6], 100, true));
        assert_eq!(cache.slots.len(), 2);
        assert_eq!(cache.total_bytes, 200);

        let idx = cache.find_exact_idx(&[1, 2, 3]).expect("find [1,2,3]");
        cache.touch(idx);

        cache.store_after_reset(dummy_slot(&[7, 8, 9], 100, true));
        assert_eq!(cache.slots.len(), 2);
        assert_eq!(cache.total_bytes, 200);
        assert!(cache.find_exact_idx(&[1, 2, 3]).is_some());
        assert!(cache.find_exact_idx(&[7, 8, 9]).is_some());
        assert!(cache.find_exact_idx(&[4, 5, 6]).is_none());
    }

    #[test]
    fn monotonic_prefix_cache_clears_on_reset_when_no_kv() {
        let mut cache = super::PrefixCache {
            slots: Vec::new(),
            max_slots: 4,
            max_bytes: 0,
            total_bytes: 0,
            clock: 0,
        };
        cache.store_after_reset(dummy_slot(&[1, 2], 10, false));
        cache.store_checkpoint(dummy_slot(&[1, 2, 3], 10, false));
        assert_eq!(cache.slots.len(), 2);
        cache.store_after_reset(dummy_slot(&[9, 9], 10, false));
        assert_eq!(cache.slots.len(), 1);
        assert_eq!(cache.slots[0].prompt_ids, vec![9, 9]);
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
        fn vocab(&self) -> usize { 8 }
        fn max_context(&self) -> usize { 64 }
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
                logprobs: false,
                top_logprobs: 0,
            };
            let rx = handle.try_generate(req).expect("queued request should be accepted");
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
            assert_eq!(ids, vec![expected, expected], "agent {i} output must match its prompt");
        }
    }
}
