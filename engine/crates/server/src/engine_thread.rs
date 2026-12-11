use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

use anyhow::{Result, anyhow};
use model::engine_api::LmEngine;
use model::sampler::{Sampler, SamplerConfig};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc as tokio_mpsc;

use crate::ChatCodec;
use crate::detok::IncrementalDetok;

pub const SERVER_CONTEXT_LIMIT: usize = 2048;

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

pub struct GenerationRequest {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop_token_ids: BTreeSet<u32>,
    pub codec: Arc<dyn ChatCodec>,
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
}

impl EngineHandle {
    pub fn start(engine: Box<dyn LmEngine>) -> std::io::Result<Self> {
        let context_limit = engine.max_context().min(SERVER_CONTEXT_LIMIT);
        // A channel slot prevents an unbounded queue. The atomic permit is the
        // actual admission control, including while the worker owns a request.
        let (sender, receiver) = mpsc::sync_channel::<EngineJob>(1);
        let busy = Arc::new(AtomicBool::new(false));
        thread::Builder::new()
            .name("qwen4-engine".to_string())
            .spawn(move || {
                let mut engine = engine;
                while let Ok(job) = receiver.recv() {
                    run_job(&mut *engine, job);
                }
            })?;
        Ok(Self {
            sender,
            busy,
            context_limit,
        })
    }

    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    pub fn try_generate(
        &self,
        request: GenerationRequest,
    ) -> Result<tokio_mpsc::Receiver<EngineEvent>, SubmitError> {
        if request.prompt_ids.is_empty() {
            return Err(SubmitError::EmptyPrompt);
        }
        let total = request.prompt_ids.len().saturating_add(request.max_tokens);
        if total > self.context_limit {
            return Err(SubmitError::ContextExceeded {
                prompt_tokens: request.prompt_ids.len(),
                max_tokens: request.max_tokens,
                context_limit: self.context_limit,
            });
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

fn run_job(engine: &mut dyn LmEngine, job: EngineJob) {
    let EngineJob {
        request,
        events,
        _busy,
    } = job;
    if let Err(error) = generate(engine, &request, &events) {
        // If the receiver disconnected, generation has already been cancelled
        // by backpressure/send failure and this second send is harmless.
        let _ = events.blocking_send(EngineEvent::Error(error.to_string()));
    }
}

fn generate(
    engine: &mut dyn LmEngine,
    request: &GenerationRequest,
    events: &tokio_mpsc::Sender<EngineEvent>,
) -> Result<()> {
    engine.reset();
    let mut logits = engine.prefill(&request.prompt_ids)?;
    let prompt_tokens: Vec<usize> = request
        .prompt_ids
        .iter()
        .map(|&token| token as usize)
        .collect();
    let mut sampler = Sampler::new(request.sampler.clone(), &prompt_tokens)?;
    let mut detok = IncrementalDetok::new();
    let mut generated_ids = Vec::with_capacity(request.max_tokens);
    let mut finish_reason = FinishReason::Length;

    for _ in 0..request.max_tokens {
        let token = sampler.sample(&logits)? as u32;
        generated_ids.push(token);

        if request.stop_token_ids.contains(&token) {
            // Stop ids count towards usage but are neither detokenized nor fed
            // back into the engine. This is the MTPLX terminal-stop behavior.
            finish_reason = FinishReason::Stop;
            break;
        }

        let bytes = request.codec.decode_token(token)?;
        let text = detok.push(&bytes)?.unwrap_or_default();
        events
            .blocking_send(EngineEvent::Token(GeneratedToken { id: token, text }))
            .map_err(|_| anyhow!("stream receiver disconnected"))?;

        if generated_ids.len() < request.max_tokens {
            logits = engine.decode(token)?;
        }
    }

    detok.finish()?;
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
