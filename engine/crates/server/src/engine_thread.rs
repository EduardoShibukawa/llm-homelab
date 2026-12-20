use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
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

impl EngineSlot {
    fn max_context(&self) -> usize {
        match self {
            Self::Plain(engine) => engine.max_context(),
            Self::Spec(engine) => engine.max_context(),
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedToken {
    pub id: u32,
    /// Empty when this token ends inside a multi-byte UTF-8 code point.
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationOutput {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Includes a terminal stop/EOS token, matching MTPLX usage accounting.
    pub generated_ids: Vec<u32>,
    pub finish_reason: FinishReason,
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
    _busy: BusyPermit,
}

/// Cloneable submitter for the single thread that exclusively owns the engine.
///
/// There is no waiting queue: at most one request may be in flight. Concurrent
/// submissions fail with [`SubmitError::Busy`] and are exposed as HTTP 429.
#[derive(Clone)]
pub struct EngineHandle {
    sender: mpsc::SyncSender<EngineJob>,
    busy: Arc<AtomicBool>,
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

    fn start_slot(mut engine: EngineSlot) -> std::io::Result<Self> {
        let context_cap = ContextCap::from_env()
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
        let context_limit = context_cap.effective_limit(engine.max_context());
        if context_cap.requested > context_limit {
            eprintln!(
                "aviso: LLMH_KV_CAP={} limitado a {context_limit} tokens (teto do kernel até a IDXb)",
                context_cap.requested
            );
        }
        // A channel slot prevents an unbounded queue. The atomic permit is the
        // actual admission control, including while the worker owns a request.
        let (sender, receiver) = mpsc::sync_channel::<EngineJob>(1);
        let busy = Arc::new(AtomicBool::new(false));
        thread::Builder::new()
            .name("qwen4-engine".to_string())
            .spawn(move || {
                raise_engine_thread_qos();
                let mut prefix_cache = PrefixCache::from_env();
                while let Ok(job) = receiver.recv() {
                    run_job(&mut engine, job, &mut prefix_cache);
                }
            })?;
        Ok(Self {
            sender,
            busy,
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

        self.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| SubmitError::Busy)?;
        let permit = BusyPermit {
            busy: Arc::clone(&self.busy),
        };
        let (event_sender, event_receiver) = tokio_mpsc::channel(16);
        let job = EngineJob {
            request,
            events: event_sender,
            _busy: permit,
        };
        match self.sender.try_send(job) {
            Ok(()) => Ok(event_receiver),
            Err(mpsc::TrySendError::Full(job)) => {
                drop(job);
                Err(SubmitError::Busy)
            }
            Err(mpsc::TrySendError::Disconnected(job)) => {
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
) -> Result<()> {
    let started = std::time::Instant::now();
    let bytes = request.codec.decode_token(token)?;
    let text = detok.push(&bytes)?.unwrap_or_default();
    let sent = events
        .blocking_send(EngineEvent::Token(GeneratedToken { id: token, text }))
        .map_err(|_| anyhow!("stream receiver disconnected"));
    host_prof::add_since(host_prof::SRV_EMIT, started);
    sent
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixCachePolicy { Off, Exact }
impl PrefixCachePolicy {
    fn from_env() -> Self {
        match std::env::var("LLMH_PREFIX_CACHE").as_deref().map(str::trim) {
            Ok("1") | Ok("exact") | Ok("on") => Self::Exact,
            _ => Self::Off,
        }
    }
}

struct PrefixCacheSlot {
    prompt_ids: Vec<u32>,
    logits: Vec<f32>,
    snapshot: Box<dyn std::any::Any + Send>,
}

/// Multi-slot monotonic prefix checkpoint cache over the shared GPU KV buffer.
///
/// Every retained slot is guaranteed to be a prefix of the KV cache currently
/// resident on the GPU, so exact hits, extensions, and turn rewinds are all
/// valid with zero extra KV memory. Divergent full prefills clear the chain.
struct PrefixCache {
    slots: Vec<PrefixCacheSlot>,
    max_slots: usize,
}

impl PrefixCache {
    fn from_env() -> Self {
        let max_slots = std::env::var("LLMH_PREFIX_CACHE_SLOTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(4);
        Self {
            slots: Vec::with_capacity(max_slots),
            max_slots,
        }
    }

    fn find_exact(&self, prompt_ids: &[u32]) -> Option<&PrefixCacheSlot> {
        self.slots
            .iter()
            .rev()
            .find(|s| s.prompt_ids.as_slice() == prompt_ids)
    }

    fn find_longest_prefix(&self, prompt_ids: &[u32]) -> Option<&PrefixCacheSlot> {
        self.slots
            .iter()
            .filter(|s| prompt_ids.len() > s.prompt_ids.len() && prompt_ids.starts_with(&s.prompt_ids))
            .max_by_key(|s| s.prompt_ids.len())
    }

    fn store_after_reset(&mut self, slot: PrefixCacheSlot) {
        self.slots.clear();
        self.slots.push(slot);
    }

    fn store_checkpoint(&mut self, slot: PrefixCacheSlot) {
        // Retain only checkpoints that remain valid prefixes of the extended KV cache.
        self.slots
            .retain(|s| s.prompt_ids.len() < slot.prompt_ids.len() && slot.prompt_ids.starts_with(&s.prompt_ids));
        if self.slots.len() >= self.max_slots {
            // Keep slot 0 (usually system/root prompt) and evict oldest intermediate turn.
            let evict_idx = if self.slots.len() > 1 { 1 } else { 0 };
            self.slots.remove(evict_idx);
        }
        self.slots.push(slot);
    }

    fn clear(&mut self) {
        self.slots.clear();
    }
}

fn prefill_with_cache<E: LmEngine + ?Sized>(
    engine: &mut E,
    prompt_ids: &[u32],
    cache: &mut PrefixCache,
) -> Result<Vec<f32>> {
    let policy = PrefixCachePolicy::from_env();
    eprintln!("ttft_prof: prefix_cache_policy={:?} slots={}", policy, cache.slots.len());
    if policy == PrefixCachePolicy::Exact {
        if let Some(s) = cache.find_exact(prompt_ids) {
            engine.restore_prefix_snapshot(s.snapshot.as_ref())?;
            eprintln!("ttft_prof: prefix_cache=exact_hit prefix_tokens={}", s.prompt_ids.len());
            return Ok(s.logits.clone());
        }
        if let Some(s) = cache.find_longest_prefix(prompt_ids) {
            let prefix_len = s.prompt_ids.len();
            engine.restore_prefix_snapshot(s.snapshot.as_ref())?;
            let delta = &prompt_ids[prefix_len..];
            let prefill_started = std::time::Instant::now();
            let logits = engine.prefill_continue(delta)?;
            eprintln!(
                "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
                prefix_len,
                delta.len(),
                prefill_started.elapsed().as_secs_f64() * 1000.0
            );
            if let Some(snapshot) = engine.take_prefix_snapshot() {
                cache.store_checkpoint(PrefixCacheSlot { prompt_ids: prompt_ids.to_vec(), logits: logits.clone(), snapshot });
                eprintln!("ttft_prof: prefix_cache=store prefix_tokens={} slots={}", prompt_ids.len(), cache.slots.len());
            }
            return Ok(logits);
        }
    }
    engine.reset();
    let prefill_started = std::time::Instant::now();
    let logits = engine.prefill(prompt_ids)?;
    eprintln!("ttft_prof: prefill_ms={:.2} prompt_tokens={}", prefill_started.elapsed().as_secs_f64()*1000.0, prompt_ids.len());
    if policy == PrefixCachePolicy::Exact {
        if let Some(snapshot) = engine.take_prefix_snapshot() {
            cache.store_after_reset(PrefixCacheSlot { prompt_ids: prompt_ids.to_vec(), logits: logits.clone(), snapshot });
            eprintln!("ttft_prof: prefix_cache=store prefix_tokens={} slots={}", prompt_ids.len(), cache.slots.len());
        }
    } else {
        cache.clear();
    }
    Ok(logits)
}

fn generate(
    engine: &mut dyn LmEngine,
    request: &GenerationRequest,
    events: &tokio_mpsc::Sender<EngineEvent>,
    prefix_cache: &mut PrefixCache,
) -> Result<()> {
    let mut logits = if let Some(vision) = request.vision.as_ref() {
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
        l
    } else {
        prefill_with_cache(engine, &request.prompt_ids, prefix_cache)?
    };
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

        emit_token(token, request, &mut detok, events)?;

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
) -> Result<Option<Vec<f32>>> {
    if policy != PrefixCachePolicy::Exact {
        return Ok(None);
    }
    if let Some(s) = cache.find_exact(prompt_ids) {
        engine.spec_restore_prefix_snapshot(s.snapshot.as_ref())?;
        eprintln!("ttft_prof: prefix_cache=exact_hit prefix_tokens={}", s.prompt_ids.len());
        return Ok(Some(s.logits.clone()));
    }

    let Some(s) = cache.find_longest_prefix(prompt_ids) else {
        return Ok(None);
    };
    let prefix_len = s.prompt_ids.len();
    engine.spec_restore_prefix_snapshot(s.snapshot.as_ref())?;
    let delta = &prompt_ids[prefix_len..];
    let t0 = std::time::Instant::now();
    let logits = engine.spec_prefill_continue(delta)?;
    eprintln!(
        "ttft_prof: prefix_cache=extend_hit prefix_tokens={} delta_tokens={} prefill_ms={:.2}",
        prefix_len,
        delta.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    if let Some(snapshot) = engine.spec_take_prefix_snapshot() {
        cache.store_checkpoint(PrefixCacheSlot { prompt_ids: prompt_ids.to_vec(), logits: logits.clone(), snapshot });
        eprintln!("ttft_prof: prefix_cache=store prefix_tokens={} slots={}", prompt_ids.len(), cache.slots.len());
    }
    Ok(Some(logits))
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
    eprintln!("ttft_prof: prefix_cache_policy={:?} slots={}", policy_cache, prefix_cache.slots.len());

    let logits = match try_spec_prefix_cache_hit(engine, &request.prompt_ids, prefix_cache, policy_cache)? {
        Some(l) => l,
        None => {
            engine.reset();
            let prefill_started = std::time::Instant::now();
            let l = engine.prefill(&request.prompt_ids)?;
            eprintln!("ttft_prof: prefill_ms={:.2} prompt_tokens={}", prefill_started.elapsed().as_secs_f64()*1000.0, request.prompt_ids.len());
            if policy_cache == PrefixCachePolicy::Exact {
                if let Some(snapshot) = engine.spec_take_prefix_snapshot() {
                    prefix_cache.store_after_reset(PrefixCacheSlot { prompt_ids: request.prompt_ids.clone(), logits: l.clone(), snapshot });
                    eprintln!("ttft_prof: prefix_cache=store prefix_tokens={} slots={}", request.prompt_ids.len(), prefix_cache.slots.len());
                }
            } else {
                prefix_cache.clear();
            }
            l
        }
    };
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
    let mut detok = IncrementalDetok::new();
    let mut generated_ids = Vec::with_capacity(request.max_tokens);
    let mut finish_reason = FinishReason::Length;

    let decode_started = std::time::Instant::now();
    if request.max_tokens > 0 {
        let first_token = policy.sample_initial(&logits)?;
        generated_ids.push(first_token);

        if request.stop_token_ids.contains(&first_token) {
            finish_reason = FinishReason::Stop;
        } else {
            emit_token(first_token, request, &mut detok, events)?;
            let mut last = first_token;

            'outer: while generated_ids.len() < request.max_tokens {
                let remaining = request.max_tokens - generated_ids.len();
                policy.set_max_new_tokens(Some(remaining));
                let step_tokens = engine.spec_step(last, &mut policy)?;
                ensure!(
                    !step_tokens.is_empty(),
                    "spec_step returned zero tokens with {remaining} tokens remaining"
                );
                for token in step_tokens {
                    generated_ids.push(token);
                    if request.stop_token_ids.contains(&token) {
                        finish_reason = FinishReason::Stop;
                        break 'outer;
                    }
                    emit_token(token, request, &mut detok, events)?;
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
    let output = GenerationOutput {
        prompt_tokens: request.prompt_ids.len(),
        completion_tokens: generated_ids.len(),
        generated_ids,
        finish_reason,
    };
    events
        .blocking_send(EngineEvent::Finished(output))
        .map_err(|_| anyhow!("stream receiver disconnected"))?;
    Ok(())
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
        assert_eq!(
            ContextCap::parse(Some("65536"), Some("1")).unwrap().effective_limit(65_536),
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
}
