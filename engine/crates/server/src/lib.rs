use std::collections::BTreeSet;
use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use model::engine_api::LmEngine;
use model::sampler::SamplerConfig;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokenizer::Tokenizer;
use tokenizer::chat::encode_messages;

use crate::engine_thread::{
    EngineEvent, EngineHandle, GenerationOutput, GenerationRequest, SubmitError,
};
use crate::thinking::{
    ThinkingEngine, ThinkingPolicy, ThinkingRegistry, ThinkingSplitter, TokenChannel,
};
use crate::toolcalls::{
    StreamItem, StreamingToolCalls, TOOL_CALLS_FINISH_REASON, non_stream_response,
    prepare_tool_request,
};

pub mod detok;
pub mod engine_thread;
pub mod thinking;
pub mod toolcalls;

pub const DEFAULT_MODEL_ID: &str = "qwen4-mtplx";
pub const DEFAULT_MAX_TOKENS: usize = 256;
/// `<|endoftext|>` and `<|im_end|>`; generation_config lists both EOS ids.
pub const DEFAULT_STOP_TOKEN_IDS: &[u32] = &[248_044, 248_046];

#[derive(Clone)]
struct AppState {
    engine: EngineHandle,
    codec: Arc<dyn ChatCodec>,
    model: String,
    stop_token_ids: BTreeSet<u32>,
    thinking: ThinkingRegistry,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model: String,
    pub stop_token_ids: BTreeSet<u32>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL_ID.to_string(),
            stop_token_ids: DEFAULT_STOP_TOKEN_IDS.iter().copied().collect(),
        }
    }
}

/// Chat-template encoding plus single-token byte decoding used by the worker.
pub trait ChatCodec: Send + Sync {
    fn encode_chat(&self, request: &ChatCompletionRequest) -> Result<Vec<u32>>;
    fn decode_token(&self, token: u32) -> Result<Vec<u8>>;

    /// Tokenization hook used by the S7a parser at control-token boundaries.
    /// Codecs serving requests without tools do not need to implement it.
    fn tokenize_segment(&self, _text: &str, _allow_special: bool) -> Result<Vec<u32>> {
        bail!("this chat codec does not support tool-call parsing")
    }

    /// Decode a complete ID span, joining split UTF-8 bytes before validation.
    fn decode_tokens(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend(self.decode_token(id)?);
        }
        String::from_utf8(bytes).context("tokenizer produced invalid UTF-8 in assistant response")
    }
}

/// Adapter around the tokenizer crate's Qwen4 chat encoder and BPE decoder.
pub struct Qwen4ChatEncoder {
    tokenizer: Tokenizer,
}

impl Qwen4ChatEncoder {
    pub fn new(tokenizer: Tokenizer) -> Self {
        Self { tokenizer }
    }

    pub fn from_manifest(pack_dir: &Path, manifest_path: &Path) -> Result<Self> {
        Ok(Self::new(Tokenizer::from_manifest(
            pack_dir,
            manifest_path,
        )?))
    }
}

impl ChatCodec for Qwen4ChatEncoder {
    fn encode_chat(&self, request: &ChatCompletionRequest) -> Result<Vec<u32>> {
        let messages = request
            .messages
            .iter()
            .map(serde_json::to_value)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let policy = ThinkingPolicy::from_request(request)?;
        let (enable_thinking, reasoning_effort) = policy.encoder_controls();
        let segments = encode_messages(
            &messages,
            request.tools.as_deref(),
            true,
            Some(enable_thinking),
            Some(reasoning_effort),
            None,
        )?;
        let mut ids = Vec::new();
        for segment in segments {
            ids.extend(
                self.tokenizer
                    .encode(&segment.text, segment.allow_special)?,
            );
        }
        Ok(ids)
    }

    fn decode_token(&self, token: u32) -> Result<Vec<u8>> {
        self.tokenizer.decode_bytes(&[token])
    }

    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        self.tokenizer.encode(text, allow_special)
    }

    fn decode_tokens(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids)
    }
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub model: String,
    /// Teto efetivo de prompt + geração aceito agora.
    pub context_limit: usize,
    /// O que foi pedido em `LLMH_KV_CAP` (pode ser maior que o efetivo).
    pub kv_cap_requested: usize,
    /// Indexer QSA ligado (`LLMH_QSA_INDEXER=1`).
    pub indexer: bool,
    /// Blocos que a seleção pode escolher por consulta (`budget / ratio`).
    pub indexer_block_topk: Option<usize>,
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let cap = state.engine.context_cap();
    Json(HealthResponse {
        ok: true,
        model: state.model,
        context_limit: state.engine.context_limit(),
        kv_cap_requested: cap.requested,
        indexer: cap.indexer,
        indexer_block_topk: if cap.indexer {
            Some(model::qsa_indexer::IndexerConfig::default().block_topk())
        } else {
            None
        },
    })
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{"id": state.model, "object": "model"}]
    }))
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<Value>,
}

#[derive(Debug, Deserialize, Serialize, Clone, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    pub reasoning_effort: Option<Value>,
    pub enable_thinking: Option<bool>,
    pub thinking: Option<String>,
    pub thinking_budget: Option<Value>,
    pub thinking_token_budget: Option<Value>,
    pub reasoning: Option<Value>,
    pub chat_template_kwargs: Option<Value>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

impl Usage {
    fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            completion_tokens_details: None,
        }
    }

    fn from_output(output: &GenerationOutput, reasoning_tokens: Option<usize>) -> Self {
        let mut usage = Self::new(output.prompt_tokens, output.completion_tokens);
        usage.completion_tokens_details =
            reasoning_tokens.map(|reasoning_tokens| CompletionTokensDetails { reasoning_tokens });
        usage
    }
}

#[derive(Debug, Clone)]
struct ResponseMeta {
    id: String,
    created: u64,
    model: String,
}

impl ResponseMeta {
    fn new(model: String) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            id: format!("chatcmpl-{id}"),
            created,
            model,
        }
    }
}

fn error_response(
    status: axum::http::StatusCode,
    message: impl Into<String>,
    error_type: &'static str,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": error_type,
                "param": null,
                "code": null
            }
        })),
    )
        .into_response()
}

fn chunk(meta: &ResponseMeta, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
}

fn usage_chunk(meta: &ResponseMeta, usage: &Usage) -> Value {
    json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [],
        "usage": usage
    })
}

fn non_stream_chunk(
    meta: &ResponseMeta,
    content: String,
    reasoning_content: Option<String>,
    output: &GenerationOutput,
    reasoning_tokens: Option<usize>,
    tool_calls: Vec<Value>,
) -> Value {
    let has_tool_calls = !tool_calls.is_empty();
    let content = if has_tool_calls && content.is_empty() {
        Value::Null
    } else {
        Value::String(content)
    };
    let mut message = json!({"role": "assistant", "content": content});
    if let Some(reasoning_content) = reasoning_content {
        message["reasoning_content"] = Value::String(reasoning_content);
    }
    if has_tool_calls {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    let finish_reason = if has_tool_calls {
        TOOL_CALLS_FINISH_REASON
    } else {
        output.finish_reason.as_str()
    };
    json!({
        "id": meta.id,
        "object": "chat.completion",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": Usage::from_output(output, reasoning_tokens)
    })
}

fn usage_reasoning_tokens(requested: bool, reasoning_tokens: usize) -> Option<usize> {
    (requested || reasoning_tokens > 0).then_some(reasoning_tokens)
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(mut request): Json<ChatCompletionRequest>,
) -> Response {
    let tools_active = prepare_tool_request(&mut request);
    let policy = match ThinkingPolicy::from_request(&request) {
        Ok(policy) => policy,
        Err(error) => {
            return error_response(
                axum::http::StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
            );
        }
    };
    let prompt_ids = match state.codec.encode_chat(&request) {
        Ok(ids) => ids,
        Err(error) => {
            return error_response(
                axum::http::StatusCode::BAD_REQUEST,
                format!("failed to encode chat messages: {error}"),
                "invalid_request_error",
            );
        }
    };
    let mut sampler = SamplerConfig::default();
    if let Some(value) = request.temperature {
        sampler.temperature = value;
    }
    if let Some(value) = request.top_p {
        sampler.top_p = value;
    }
    if let Some(value) = request.top_k {
        sampler.top_k = value;
    }
    if let Some(value) = request.min_p {
        sampler.min_p = value;
    }
    if let Some(value) = request.presence_penalty {
        sampler.presence_penalty = value;
    }
    if let Some(value) = request.frequency_penalty {
        sampler.frequency_penalty = value;
    }
    if let Some(value) = request.repetition_penalty {
        sampler.repetition_penalty = value;
    }
    sampler.seed = request.seed;

    let model = request.model.clone().unwrap_or_else(|| state.model.clone());
    let meta = ResponseMeta::new(model);
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let usage_details_requested = policy.usage_details_requested;
    let reasoning_content_enabled = policy.enabled;
    let mut splitter = ThinkingSplitter::new(&policy, &prompt_ids);
    let registration = state.thinking.register(prompt_ids.clone(), &policy);
    let mut receiver = match state.engine.try_generate(GenerationRequest {
        prompt_ids,
        max_tokens: {
            // Default: fill remaining context (engine_thread clamps to context_limit-prompt).
            // Avoid artificial low ceiling (256) that breaks reasoning/xhigh.
            let base = request.max_tokens.unwrap_or(state.engine.context_limit());
            if tools_active { base.max(4096) } else { base }
        },
        sampler,
        stop_token_ids: state.stop_token_ids.clone(),
        codec: Arc::clone(&state.codec),
    }) {
        Ok(receiver) => receiver,
        Err(error) => {
            registration.cancel();
            let (status, error_type) = match error {
                SubmitError::Busy => (
                    axum::http::StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                ),
                SubmitError::Shutdown => {
                    (axum::http::StatusCode::SERVICE_UNAVAILABLE, "server_error")
                }
                SubmitError::EmptyPrompt
                | SubmitError::ContextExceeded { .. }
                | SubmitError::InvalidSampler(_) => {
                    (axum::http::StatusCode::BAD_REQUEST, "invalid_request_error")
                }
            };
            return error_response(status, error.to_string(), error_type);
        }
    };

    if !request.stream {
        let mut content = String::new();
        let mut content_ids = Vec::new();
        let mut reasoning_content = String::new();
        while let Some(event) = receiver.recv().await {
            match event {
                EngineEvent::Token(token) => match splitter.observe(token.id) {
                    TokenChannel::Reasoning => reasoning_content.push_str(&token.text),
                    TokenChannel::Content if tools_active => content_ids.push(token.id),
                    TokenChannel::Content => content.push_str(&token.text),
                    TokenChannel::Marker => {}
                },
                EngineEvent::Finished(output) => {
                    let (content, tool_calls) = if tools_active {
                        match non_stream_response(state.codec.as_ref(), &meta.id, &content_ids) {
                            Ok((content, calls)) => (content.unwrap_or_default(), calls),
                            Err(error) => {
                                return error_response(
                                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("failed to parse assistant tool calls: {error}"),
                                    "server_error",
                                );
                            }
                        }
                    } else {
                        (content, Vec::new())
                    };
                    let reasoning_tokens = usage_reasoning_tokens(
                        usage_details_requested,
                        splitter.reasoning_tokens(),
                    );
                    return Json(non_stream_chunk(
                        &meta,
                        content,
                        reasoning_content_enabled.then_some(reasoning_content),
                        &output,
                        reasoning_tokens,
                        tool_calls,
                    ))
                    .into_response();
                }
                EngineEvent::Error(message) => {
                    return error_response(
                        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                        message,
                        "server_error",
                    );
                }
            }
        }
        return error_response(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            "engine thread ended without a completion response",
            "server_error",
        );
    }

    let mut tool_call_stream =
        match StreamingToolCalls::new(Arc::clone(&state.codec), &meta.id, tools_active) {
            Ok(stream) => stream,
            Err(error) => {
                return error_response(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to initialize tool-call streaming: {error}"),
                    "server_error",
                );
            }
        };
    let stream = async_stream::stream! {
        yield Ok::<Event, Infallible>(Event::default().data(
            chunk(&meta, json!({"role": "assistant"}), None).to_string()
        ));
        let mut terminated = false;
        while let Some(event) = receiver.recv().await {
            match event {
                EngineEvent::Token(token) => {
                    let delta = match splitter.observe(token.id) {
                        TokenChannel::Reasoning => json!({"reasoning_content": token.text}),
                        TokenChannel::Content => match tool_call_stream.observe(token) {
                            Ok(Some(StreamItem::Content(text))) => json!({"content": text}),
                            Ok(Some(StreamItem::ToolCall(call))) => json!({"tool_calls": [call]}),
                            Ok(None) => continue,
                            Err(error) => {
                                yield Ok(Event::default().data(json!({
                                    "error": {"message": error.to_string(), "type": "server_error"}
                                }).to_string()));
                                yield Ok(Event::default().data("[DONE]"));
                                terminated = true;
                                break;
                            }
                        },
                        TokenChannel::Marker => continue,
                    };
                    yield Ok(Event::default().data(
                        chunk(&meta, delta, None).to_string()
                    ));
                }
                EngineEvent::Finished(output) => {
                    let emitted = match tool_call_stream.finish() {
                        Ok(emitted) => emitted,
                        Err(error) => {
                            yield Ok(Event::default().data(json!({
                                "error": {"message": error.to_string(), "type": "server_error"}
                            }).to_string()));
                            yield Ok(Event::default().data("[DONE]"));
                            terminated = true;
                            break;
                        }
                    };
                    let finish_reason = if emitted > 0 {
                        TOOL_CALLS_FINISH_REASON
                    } else {
                        output.finish_reason.as_str()
                    };
                    yield Ok(Event::default().data(
                        chunk(&meta, json!({}), Some(finish_reason)).to_string()
                    ));
                    if include_usage {
                        let reasoning_tokens = usage_reasoning_tokens(
                            usage_details_requested,
                            splitter.reasoning_tokens(),
                        );
                        yield Ok(Event::default().data(
                            usage_chunk(&meta, &Usage::from_output(&output, reasoning_tokens)).to_string()
                        ));
                    }
                    yield Ok(Event::default().data("[DONE]"));
                    terminated = true;
                    break;
                }
                EngineEvent::Error(message) => {
                    yield Ok(Event::default().data(json!({
                        "error": {"message": message, "type": "server_error"}
                    }).to_string()));
                    yield Ok(Event::default().data("[DONE]"));
                    terminated = true;
                    break;
                }
            }
        }
        if !terminated {
            yield Ok(Event::default().data(json!({
                "error": {
                    "message": "engine thread ended without a completion response",
                    "type": "server_error"
                }
            }).to_string()));
            yield Ok(Event::default().data("[DONE]"));
        }
    };
    Sse::new(stream).into_response()
}

pub fn app(engine: Box<dyn LmEngine>, codec: Arc<dyn ChatCodec>) -> std::io::Result<Router> {
    app_with_config(engine, codec, ServerConfig::default())
}

pub fn app_with_config(
    engine: Box<dyn LmEngine>,
    codec: Arc<dyn ChatCodec>,
    config: ServerConfig,
) -> std::io::Result<Router> {
    let thinking = ThinkingRegistry::default();
    let engine = ThinkingEngine::new(engine, thinking.clone());
    let state = AppState {
        engine: EngineHandle::start(Box::new(engine))?,
        codec,
        model: config.model,
        stop_token_ids: config.stop_token_ids,
        thinking,
    };
    Ok(Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state))
}

/// Read every EOS id from the pack while retaining the required chat stop ids.
pub fn stop_token_ids_from_generation_config(path: &Path) -> Result<BTreeSet<u32>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("read generation config {}", path.display()))?;
    let config: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse generation config {}", path.display()))?;
    let mut ids: BTreeSet<u32> = DEFAULT_STOP_TOKEN_IDS.iter().copied().collect();
    if let Some(eos) = config.get("eos_token_id") {
        match eos {
            Value::Number(_) => add_eos_id(&mut ids, eos)?,
            Value::Array(values) => {
                for value in values {
                    add_eos_id(&mut ids, value)?;
                }
            }
            _ => bail!("generation config eos_token_id must be an integer or an array"),
        }
    }
    Ok(ids)
}

fn add_eos_id(ids: &mut BTreeSet<u32>, value: &Value) -> Result<()> {
    let id = value
        .as_u64()
        .filter(|&id| id <= u64::from(u32::MAX))
        .context("generation config eos_token_id contains an invalid token id")?;
    ids.insert(id as u32);
    Ok(())
}
