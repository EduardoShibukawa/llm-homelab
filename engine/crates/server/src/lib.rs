// Só macOS (Metal): fora dele o crate compila vazio. Ver a fase C0 de
// docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md.
#![cfg(target_os = "macos")]
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use model::engine_api::LmEngine;
use model::sampler::SamplerConfig;
use model::vision::{
    DEFAULT_LONGEST_EDGE, DEFAULT_SHORTEST_EDGE, VisionConfig, VisionEncoder, decode_image_url,
    preprocess_rgb8,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokenizer::Tokenizer;
use tokenizer::chat::encode_messages;

use crate::engine_thread::{
    EngineEvent, EngineHandle, GenerationOutput, GenerationRequest, SubmitError, VisionInput,
};
use crate::thinking::{
    ThinkingEngine, ThinkingPolicy, ThinkingRegistry, ThinkingSplitter, TokenChannel,
};
use crate::toolcalls::{
    StreamItem, StreamingToolCalls, TOOL_CALLS_FINISH_REASON, non_stream_response,
    prepare_tool_request,
};

pub(crate) mod batch_rt;
pub mod detok;
pub mod engine_thread;
pub mod metrics;
pub(crate) mod prefix_cache;
pub mod prefix_disk_tier;
pub mod radix_cache;
pub mod session_metrics;
pub mod thinking;
pub mod toolcalls;

pub const DEFAULT_MODEL_ID: &str = "qwen4-mtplx";
pub const DEFAULT_MAX_TOKENS: usize = 256;
/// `<|endoftext|>` and `<|im_end|>`; generation_config lists both EOS ids.
pub const DEFAULT_STOP_TOKEN_IDS: &[u32] = &[248_044, 248_046];

/// Lazy-loaded vision tower metadata and encoder cache.
pub struct VisionState {
    pub hf_dir: PathBuf,
    pub cfg: VisionConfig,
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub min_pixels: usize,
    pub max_pixels: usize,
    encoder: Mutex<Option<VisionEncoder>>,
}

impl std::fmt::Debug for VisionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionState")
            .field("hf_dir", &self.hf_dir)
            .field("image_token_id", &self.image_token_id)
            .field(
                "loaded",
                &self.encoder.lock().ok().is_some_and(|g| g.is_some()),
            )
            .finish()
    }
}

impl VisionState {
    pub fn new(
        hf_dir: PathBuf,
        cfg: VisionConfig,
        image_token_id: u32,
        vision_start_token_id: u32,
        vision_end_token_id: u32,
    ) -> Self {
        Self {
            hf_dir,
            cfg,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
            min_pixels: DEFAULT_SHORTEST_EDGE,
            max_pixels: DEFAULT_LONGEST_EDGE,
            encoder: Mutex::new(None),
        }
    }

    pub fn encode_urls(&self, urls: &[String]) -> Result<Vec<(Vec<f32>, usize)>> {
        let mut prepared = Vec::with_capacity(urls.len());
        for url in urls {
            let (rgb, h, w) = decode_image_url(url)?;
            let prep = preprocess_rgb8(&rgb, h, w, &self.cfg, self.min_pixels, self.max_pixels)?;
            prepared.push(prep);
        }
        let mut guard = self.encoder.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            eprintln!(
                "vision: lazy-loading encoder from {}",
                self.hf_dir.display()
            );
            let t0 = std::time::Instant::now();
            *guard = Some(VisionEncoder::load(&self.hf_dir, &self.cfg)?);
            eprintln!(
                "vision: encoder loaded in {:.3}s",
                t0.elapsed().as_secs_f64()
            );
        }
        let enc = guard.as_ref().expect("vision encoder initialized");
        let mut outs = Vec::with_capacity(prepared.len());
        for prep in &prepared {
            let encoded = enc.encode_preprocessed(prep)?;
            outs.push((encoded.embeds, encoded.merged_tokens));
        }
        Ok(outs)
    }
}

#[derive(Clone)]
struct AppState {
    engine: EngineHandle,
    codec: Arc<dyn ChatCodec>,
    model: String,
    stop_token_ids: BTreeSet<u32>,
    thinking: ThinkingRegistry,
    vision: Option<Arc<VisionState>>,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model: String,
    pub stop_token_ids: BTreeSet<u32>,
    pub vision: Option<Arc<VisionState>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL_ID.to_string(),
            stop_token_ids: DEFAULT_STOP_TOKEN_IDS.iter().copied().collect(),
            vision: None,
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

    /// Optional end offset (exclusive) of a leading `system` prompt block inside
    /// `prompt_ids`, used to checkpoint shared multi-agent prefixes automatically.
    fn system_prefix_end(
        &self,
        _request: &ChatCompletionRequest,
        _prompt_ids: &[u32],
    ) -> Option<usize> {
        None
    }

    fn history_prefix_end(
        &self,
        _request: &ChatCompletionRequest,
        _prompt_ids: &[u32],
    ) -> Option<usize> {
        None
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

/// HF tokenizer.json adapter (Qwen3/4 chat template minimal).
pub struct HfChatEncoder {
    tok: tokenizers::Tokenizer,
    eos: Option<u32>,
}

impl HfChatEncoder {
    pub fn from_pack(pack_dir: &Path) -> Result<Self> {
        let path = pack_dir.join("tokenizer.json");
        let tok = tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let eos = tok
            .token_to_id("<|im_end|>")
            .or_else(|| tok.token_to_id("<|endoftext|>"));
        Ok(Self { tok, eos })
    }
}

impl ChatCodec for HfChatEncoder {
    fn encode_chat(&self, request: &ChatCompletionRequest) -> Result<Vec<u32>> {
        let mut prompt = String::new();
        for msg in &request.messages {
            let role = msg.role.as_str();
            let content = match &msg.content {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Array(parts) => {
                    let mut out = String::new();
                    for part in parts {
                        if part.get("type").and_then(Value::as_str) == Some("text")
                            && let Some(t) = part.get("text").and_then(Value::as_str)
                        {
                            out.push_str(t);
                        }
                    }
                    out
                }
                serde_json::Value::Null => String::new(),
                other => other.to_string(),
            };
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(&content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
        let enc = self
            .tok
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn decode_token(&self, id: u32) -> Result<Vec<u8>> {
        let s = self
            .tok
            .decode(&[id], true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(s.into_bytes())
    }
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(text, allow_special)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn system_prefix_end(
        &self,
        request: &ChatCompletionRequest,
        prompt_ids: &[u32],
    ) -> Option<usize> {
        detect_system_prefix_end(request, prompt_ids, self.eos?)
    }
    fn history_prefix_end(
        &self,
        request: &ChatCompletionRequest,
        prompt_ids: &[u32],
    ) -> Option<usize> {
        detect_history_prefix_end(request, prompt_ids, self.eos?)
    }
}

/// Returns the exclusive token index right after the leading `<|im_end|>` token
/// of the first non-trivial `system` block when followed by more messages.
fn detect_system_prefix_end(
    request: &ChatCompletionRequest,
    prompt_ids: &[u32],
    im_end_id: u32,
) -> Option<usize> {
    if request.messages.len() < 2 || request.messages[0].role != "system" {
        return None;
    }
    let mut ends = prompt_ids
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id == im_end_id)
        .map(|(pos, _)| pos + 1);
    let first = ends.next()?;
    let end = if first < 64 {
        // Qwen4 chat template may prepend a short control/thinking preamble block.
        ends.next().unwrap_or(first)
    } else {
        first
    };
    if end < prompt_ids.len() {
        Some(end)
    } else {
        None
    }
}

/// Returns the exclusive token index right after the second-to-last `<|im_end|>`
/// token for multi-turn prompts (`messages.len() >= 3`), enabling shared-history
/// prefix checkpoints (e.g. `system + shared context` across parallel agents).
fn detect_history_prefix_end(
    request: &ChatCompletionRequest,
    prompt_ids: &[u32],
    im_end_id: u32,
) -> Option<usize> {
    if request.messages.len() < 3 {
        return None;
    }
    let ends: Vec<usize> = prompt_ids
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id == im_end_id)
        .map(|(pos, _)| pos + 1)
        .collect();
    if ends.len() < 2 {
        return None;
    }
    let end = ends[ends.len() - 2];
    if end < prompt_ids.len() {
        Some(end)
    } else {
        None
    }
}

pub fn chat_codec_from_pack(
    pack_dir: &Path,
    manifest_path: &Path,
) -> Result<std::sync::Arc<dyn ChatCodec>> {
    let hf = pack_dir.join("tokenizer.json");
    if hf.exists() {
        return Ok(std::sync::Arc::new(HfChatEncoder::from_pack(pack_dir)?));
    }
    Ok(std::sync::Arc::new(Qwen4ChatEncoder::from_manifest(
        pack_dir,
        manifest_path,
    )?))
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

    fn system_prefix_end(
        &self,
        request: &ChatCompletionRequest,
        prompt_ids: &[u32],
    ) -> Option<usize> {
        detect_system_prefix_end(request, prompt_ids, 248_046)
    }

    fn history_prefix_end(
        &self,
        request: &ChatCompletionRequest,
        prompt_ids: &[u32],
    ) -> Option<usize> {
        detect_history_prefix_end(request, prompt_ids, 248_046)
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

async fn metrics_handler() -> Json<metrics::MetricsSnapshot> {
    Json(metrics::MetricsRegistry::global().snapshot())
}

async fn metrics_sessions_handler() -> Json<session_metrics::SessionMetricsSnapshot> {
    Json(session_metrics::SessionMetricsRegistry::global().snapshot())
}

/// Whitelisted `LLMH_*` environment variables exposed by `GET /config`.
/// Only these keys are returned; secrets and unrelated env vars are omitted.
const CONFIG_ENV_KEYS: &[&str] = &[
    "LLMH_BACKEND",
    "LLMH_QSA_INDEXER",
    "LLMH_PREFIX_CACHE",
    "LLMH_PREFIX_CACHE_MAX_MB",
    "LLMH_PREFIX_DISK_DIR",
    "LLMH_PREFIX_DISK_MAX_MB",
    "LLMH_BATCH_DECODE",
    "LLMH_VERIFY_GDN_FUSE",
    "LLMH_MTP_DEPTH",
    "LLMH_MTP_ADAPTIVE",
    "LLMH_LOOKUP_DRAFT",
    "LLMH_PREFILL_PATH",
    "LLMH_KV_DTYPE",
];

async fn config_handler() -> Json<Value> {
    let map = CONFIG_ENV_KEYS
        .iter()
        .map(|&key| {
            let value = std::env::var(key)
                .ok()
                .map(Value::String)
                .unwrap_or(Value::Null);
            (key.to_string(), value)
        })
        .collect::<serde_json::Map<_, _>>();
    Json(Value::Object(map))
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    let supports_vision = state.vision.is_some();
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model,
            "object": "model",
            "supports_vision": supports_vision,
            "modalities": {
                "input": if supports_vision { json!(["text", "image"]) } else { json!(["text"]) },
                "output": ["text"],
            }
        }]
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
    /// Audit #4: optional per-token logprobs on `/v1/chat/completions`.
    /// Absent or `false` keeps the default (no logging, zero overhead).
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Top-k alternatives per token; clamped to 64 server-side.
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// Optional OpenAI response format constraint (`json_object` or `json_schema`).
    #[serde(default)]
    pub response_format: Option<Value>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

impl Usage {
    fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            completion_tokens_details: None,
            prompt_tokens_details: None,
        }
    }

    fn from_output(output: &GenerationOutput, reasoning_tokens: Option<usize>) -> Self {
        let mut usage = Self::new(output.prompt_tokens, output.completion_tokens);
        usage.completion_tokens_details =
            reasoning_tokens.map(|reasoning_tokens| CompletionTokensDetails { reasoning_tokens });
        usage.prompt_tokens_details = (output.cached_tokens > 0).then_some(PromptTokensDetails {
            cached_tokens: output.cached_tokens,
        });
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

const BATCH_ERR_PREFIX: &str = "__BATCH_ERR__:";

/// Maps structured batch-admission errors (encoded as JSON with prefix in EngineEvent::Error)
/// to explicit HTTP responses (400/429) with stable code/type and optional Retry-After.
fn structured_engine_error_response(message: &str) -> Option<Response> {
    let payload = message.strip_prefix(BATCH_ERR_PREFIX)?;
    let v: serde_json::Value = serde_json::from_str(payload).ok()?;
    let status_code = v.get("status").and_then(|x| x.as_u64()).unwrap_or(500) as u16;
    let status = axum::http::StatusCode::from_u16(status_code)
        .unwrap_or(axum::http::StatusCode::INTERNAL_SERVER_ERROR);
    let retry_after_s = v.get("retry_after_s").and_then(|x| x.as_u64());
    let mut err = serde_json::Map::new();
    err.insert(
        "message".to_string(),
        v.get("message").cloned().unwrap_or_else(|| json!(message)),
    );
    err.insert(
        "type".to_string(),
        v.get("type")
            .cloned()
            .unwrap_or_else(|| json!("server_error")),
    );
    err.insert(
        "code".to_string(),
        v.get("code").cloned().unwrap_or(serde_json::Value::Null),
    );
    if let Some(cap) = v.get("cap_effective") {
        err.insert("cap_effective".to_string(), cap.clone());
    }
    if let Some(needed) = v.get("needed") {
        err.insert("needed".to_string(), needed.clone());
    }
    if let Some(caps) = v.get("supported_caps") {
        err.insert("supported_caps".to_string(), caps.clone());
    }
    if let Some(ra) = retry_after_s {
        err.insert("retry_after_s".to_string(), json!(ra));
    }
    let body = Json(json!({"error": err}));
    if let Some(ra) = retry_after_s {
        let mut resp = (status, body).into_response();
        if let Ok(hv) = axum::http::HeaderValue::from_str(&ra.to_string()) {
            resp.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, hv);
        }
        Some(resp)
    } else {
        Some((status, body).into_response())
    }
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
    logprobs_content: Option<Vec<Value>>,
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
    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": finish_reason
    });
    if let Some(logprobs_content) = logprobs_content {
        choice["logprobs"] = json!({"content": logprobs_content});
    }
    let mut resp = json!({
        "id": meta.id,
        "object": "chat.completion",
        "created": meta.created,
        "model": meta.model,
        "choices": [choice],
        "usage": Usage::from_output(output, reasoning_tokens)
    });
    if output.prompt_us > 0 || output.decode_us > 0 {
        let prompt_ms = output.prompt_us as f64 / 1000.0;
        let predicted_ms = output.decode_us as f64 / 1000.0;
        let prompt_per_second = if output.prompt_us > 0 {
            let eff_pt = output.prompt_tokens.saturating_sub(output.cached_tokens);
            (eff_pt.max(1) as f64) / (output.prompt_us as f64 / 1_000_000.0)
        } else {
            0.0
        };
        let predicted_per_second = if output.decode_us > 0 && output.completion_tokens > 0 {
            (output.completion_tokens as f64) / (output.decode_us as f64 / 1_000_000.0)
        } else {
            0.0
        };
        resp["timings"] = json!({
            "cached_tokens": output.cached_tokens,
            "prompt_ms": (prompt_ms * 100.0).round() / 100.0,
            "predicted_ms": (predicted_ms * 100.0).round() / 100.0,
            "prompt_per_second": (prompt_per_second * 100.0).round() / 100.0,
            "predicted_per_second": (predicted_per_second * 100.0).round() / 100.0,
        });
    }
    resp
}

fn usage_reasoning_tokens(requested: bool, reasoning_tokens: usize) -> Option<usize> {
    (requested || reasoning_tokens > 0).then_some(reasoning_tokens)
}

/// Extract `image_url` parts from OpenAI multimodal `messages[].content` arrays
/// and replace them with sentinel text markers so we can splice exact
/// `[vision_start, image_pad * N, vision_end]` token spans after tokenization.
fn extract_image_urls(request: &mut ChatCompletionRequest) -> Vec<String> {
    let mut urls = Vec::new();
    for msg in &mut request.messages {
        if let Value::Array(parts) = &mut msg.content {
            let mut text_out = String::new();
            let mut saw_image = false;
            for part in parts.iter() {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            text_out.push_str(t);
                        }
                    }
                    Some("image_url") => {
                        let url = part.get("image_url").and_then(|u| match u {
                            Value::String(s) => Some(s.as_str()),
                            Value::Object(obj) => obj.get("url").and_then(Value::as_str),
                            _ => None,
                        });
                        if let Some(u) = url {
                            let idx = urls.len();
                            urls.push(u.to_string());
                            text_out.push_str(&format!("\n<<<LLMH_IMG_{idx}>>>\n"));
                            saw_image = true;
                        }
                    }
                    _ => {}
                }
            }
            if saw_image {
                msg.content = Value::String(text_out);
            }
        }
    }
    urls
}

/// Expand each `<<<LLMH_IMG_i>>>` sentinel token sequence into
/// `[vision_start_id, image_token_id * counts[i], vision_end_id]`.
fn expand_vision_placeholders(
    mut ids: Vec<u32>,
    codec: &dyn ChatCodec,
    image_token_id: u32,
    vision_start_id: u32,
    vision_end_id: u32,
    counts: &[usize],
) -> Result<Vec<u32>> {
    for (img_idx, &count) in counts.iter().enumerate() {
        let marker = format!("<<<LLMH_IMG_{img_idx}>>>");
        let pattern = codec.tokenize_segment(&marker, false)?;
        if pattern.is_empty() {
            bail!("vision placeholder marker tokenized to empty sequence");
        }
        let pos = ids
            .windows(pattern.len())
            .position(|w| w == pattern.as_slice())
            .with_context(|| format!("vision placeholder {marker} not found in encoded prompt"))?;
        let mut expanded = Vec::with_capacity(ids.len() + count + 2);
        expanded.extend_from_slice(&ids[..pos]);
        expanded.push(vision_start_id);
        expanded.extend(std::iter::repeat_n(image_token_id, count));
        expanded.push(vision_end_id);
        expanded.extend_from_slice(&ids[pos + pattern.len()..]);
        ids = expanded;
    }
    Ok(ids)
}

/// Returns `true` when `rf["type"]` requests JSON output (`json_object` or `json_schema`).
fn response_format_is_json(rf: Option<&Value>) -> bool {
    rf.and_then(|rf| rf.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "json_object" | "json_schema"))
}

/// Injects a JSON-only instruction into the prompt when `response_format` requests
/// JSON output. Returns `true` when the instruction was injected.
fn prepare_response_format(request: &mut ChatCompletionRequest) -> bool {
    let rf = match request.response_format.as_ref() {
        Some(rf) if response_format_is_json(Some(rf)) => rf,
        _ => return false,
    };
    let mut instruction = String::from(
        "Respond ONLY with a single valid JSON object. Do not wrap it in markdown code fences or add any prose before or after the JSON.",
    );
    if rf.get("type").and_then(Value::as_str) == Some("json_schema")
        && let Some(schema) = rf.get("json_schema").and_then(|js| js.get("schema"))
        && let Ok(compact) = serde_json::to_string(schema)
    {
        instruction.push_str("\nRequired JSON Schema:\n");
        instruction.push_str(&compact);
    }
    if let Some(msg) = request.messages.iter_mut().find(|msg| msg.role == "system")
        && let Value::String(existing) = &mut msg.content
    {
        existing.push('\n');
        existing.push_str(&instruction);
        return true;
    }
    request.messages.insert(
        0,
        ChatMessage {
            role: "system".to_string(),
            content: Value::String(instruction),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
    );
    true
}

/// Recovers a JSON payload from raw model output: valid JSON as-is, fenced code
/// block, or the first `{...}` / `[...]` slice embedded in prose. Returns `None`
/// when nothing parses, so callers can keep the original content untouched.
fn extract_json_content(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return Some(trimmed.to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        let body = match rest.find('\n') {
            Some(end) => &rest[end + 1..],
            None => "",
        };
        let body = match body.rfind("```") {
            Some(pos) => &body[..pos],
            None => body,
        };
        let candidate = body.trim();
        if serde_json::from_str::<Value>(candidate).is_ok() {
            return Some(candidate.to_string());
        }
    }
    for (open, close) in [('{', '}'), ('[', ']')] {
        if let Some(start) = trimmed.find(open)
            && let Some(end) = trimmed.rfind(close)
            && end > start
        {
            let slice = &trimmed[start..=end];
            if serde_json::from_str::<Value>(slice).is_ok() {
                return Some(slice.to_string());
            }
        }
    }
    None
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut request): Json<ChatCompletionRequest>,
) -> Response {
    let metrics = metrics::MetricsRegistry::global();
    metrics.record_request();
    let session_id = headers
        .get("x-llmh-session")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            static ANON: AtomicU64 = AtomicU64::new(1);
            format!("anon-{}", ANON.fetch_add(1, Ordering::Relaxed))
        });
    let request_started = std::time::Instant::now();
    let image_urls = extract_image_urls(&mut request);
    let mut vision_input: Option<VisionInput> = None;
    let mut vision_counts: Vec<usize> = Vec::new();
    if !image_urls.is_empty() {
        let Some(vision_state) = state.vision.as_ref() else {
            let msg = "this server instance does not have vision enabled";
            metrics.record_err(msg);
            return error_response(
                axum::http::StatusCode::BAD_REQUEST,
                msg.to_string(),
                "invalid_request_error",
            );
        };
        let encoded = match vision_state.encode_urls(&image_urls) {
            Ok(v) => v,
            Err(error) => {
                let msg = format!("failed to process image input: {error}");
                metrics.record_err(&msg);
                return error_response(
                    axum::http::StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                );
            }
        };
        let mut flat_embeds = Vec::new();
        for (embeds, count) in encoded {
            flat_embeds.extend_from_slice(&embeds);
            vision_counts.push(count);
        }
        vision_input = Some(VisionInput {
            image_token_id: vision_state.image_token_id,
            embeds: flat_embeds,
        });
    }
    let tools_active = prepare_tool_request(&mut request);
    let json_response_active = prepare_response_format(&mut request);
    let policy = match ThinkingPolicy::from_request(&request) {
        Ok(policy) => policy,
        Err(error) => {
            let msg = error.to_string();
            metrics.record_err(&msg);
            return error_response(
                axum::http::StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
            );
        }
    };
    let mut prompt_ids = match state.codec.encode_chat(&request) {
        Ok(ids) => ids,
        Err(error) => {
            let msg = format!("failed to encode chat messages: {error}");
            metrics.record_err(&msg);
            return error_response(
                axum::http::StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
            );
        }
    };
    if !vision_counts.is_empty() {
        let vs = state.vision.as_ref().expect("checked above");
        prompt_ids = match expand_vision_placeholders(
            prompt_ids,
            state.codec.as_ref(),
            vs.image_token_id,
            vs.vision_start_token_id,
            vs.vision_end_token_id,
            &vision_counts,
        ) {
            Ok(ids) => ids,
            Err(error) => {
                let msg = format!("failed to expand vision placeholders: {error}");
                metrics.record_err(&msg);
                return error_response(
                    axum::http::StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                );
            }
        };
    }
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
    let is_stream = request.stream;
    session_metrics::SessionMetricsRegistry::global().start_request(&session_id, &model, is_stream);
    let meta = ResponseMeta::new(model);
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let usage_details_requested = policy.usage_details_requested;
    let reasoning_content_enabled = policy.enabled;
    let logprobs_requested = request.logprobs.unwrap_or(false);
    let top_logprobs = request.top_logprobs.unwrap_or(0).min(64);
    let mut splitter = ThinkingSplitter::new(&policy, &prompt_ids);
    let registration = state.thinking.register(prompt_ids.clone(), &policy);
    let prefix_checkpoint_len = if vision_input.is_none() {
        state.codec.system_prefix_end(&request, &prompt_ids)
    } else {
        None
    };
    let history_checkpoint_len = if vision_input.is_none() {
        state.codec.history_prefix_end(&request, &prompt_ids)
    } else {
        None
    };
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
        vision: vision_input,
        prefix_checkpoint_len,
        history_checkpoint_len,
        logprobs: logprobs_requested,
        top_logprobs,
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
            let msg = error.to_string();
            metrics.record_err(&msg);
            session_metrics::SessionMetricsRegistry::global().finish_error(
                &session_id,
                &msg,
                request_started.elapsed().as_secs_f64() * 1000.0,
            );
            return error_response(status, msg, error_type);
        }
    };

    if !request.stream {
        let mut content = String::new();
        let mut content_ids = Vec::new();
        let mut reasoning_content = String::new();
        let mut logprob_entries: Vec<Value> = Vec::new();
        let mut first_token_seen = false;
        let sess_reg = session_metrics::SessionMetricsRegistry::global();
        while let Some(event) = receiver.recv().await {
            match event {
                EngineEvent::Token(token) => {
                    if !first_token_seen {
                        first_token_seen = true;
                        sess_reg.record_first_token(
                            &session_id,
                            request_started.elapsed().as_secs_f64() * 1000.0,
                        );
                    } else {
                        sess_reg.record_token(&session_id);
                    }
                    if logprobs_requested
                        && let Some(logprob) = token.logprob.as_ref()
                        && let Ok(entry) = serde_json::to_value(logprob)
                    {
                        logprob_entries.push(entry);
                    }
                    match splitter.observe(token.id) {
                        TokenChannel::Reasoning => reasoning_content.push_str(&token.text),
                        TokenChannel::Content if tools_active => content_ids.push(token.id),
                        TokenChannel::Content => content.push_str(&token.text),
                        TokenChannel::Marker => {}
                    }
                }
                EngineEvent::Finished(output) => {
                    let (content, tool_calls) = if tools_active {
                        match non_stream_response(state.codec.as_ref(), &meta.id, &content_ids) {
                            Ok((content, calls)) => (content.unwrap_or_default(), calls),
                            Err(error) => {
                                let msg = format!("failed to parse assistant tool calls: {error}");
                                metrics.record_err(&msg);
                                sess_reg.finish_error(
                                    &session_id,
                                    &msg,
                                    request_started.elapsed().as_secs_f64() * 1000.0,
                                );
                                return error_response(
                                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                                    msg,
                                    "server_error",
                                );
                            }
                        }
                    } else {
                        (content, Vec::new())
                    };
                    let content = if json_response_active && tool_calls.is_empty() {
                        extract_json_content(&content).unwrap_or(content)
                    } else {
                        content
                    };
                    let reasoning_tokens = usage_reasoning_tokens(
                        usage_details_requested,
                        splitter.reasoning_tokens(),
                    );
                    let finish_reason = if !tool_calls.is_empty() {
                        TOOL_CALLS_FINISH_REASON
                    } else {
                        output.finish_reason.as_str()
                    };
                    metrics.record_ok();
                    sess_reg.finish_request(
                        &session_id,
                        output.prompt_tokens,
                        output.completion_tokens,
                        output.cached_tokens,
                        finish_reason,
                        request_started.elapsed().as_secs_f64() * 1000.0,
                    );
                    return Json(non_stream_chunk(
                        &meta,
                        content,
                        reasoning_content_enabled.then_some(reasoning_content),
                        &output,
                        reasoning_tokens,
                        tool_calls,
                        logprobs_requested.then(|| std::mem::take(&mut logprob_entries)),
                    ))
                    .into_response();
                }
                EngineEvent::Error(message) => {
                    metrics.record_err(&message);
                    sess_reg.finish_error(
                        &session_id,
                        &message,
                        request_started.elapsed().as_secs_f64() * 1000.0,
                    );
                    if let Some(resp) = structured_engine_error_response(&message) {
                        return resp;
                    }
                    return error_response(
                        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                        message,
                        "server_error",
                    );
                }
            }
        }
        let msg = "engine thread ended without a completion response";
        metrics.record_err(msg);
        sess_reg.finish_error(
            &session_id,
            msg,
            request_started.elapsed().as_secs_f64() * 1000.0,
        );
        return error_response(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            msg,
            "server_error",
        );
    }

    let mut tool_call_stream =
        match StreamingToolCalls::new(Arc::clone(&state.codec), &meta.id, tools_active) {
            Ok(stream) => stream,
            Err(error) => {
                let msg = format!("failed to initialize tool-call streaming: {error}");
                metrics.record_err(&msg);
                return error_response(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    msg,
                    "server_error",
                );
            }
        };
    let stream = async_stream::stream! {
        yield Ok::<Event, Infallible>(Event::default().data(
            chunk(&meta, json!({"role": "assistant"}), None).to_string()
        ));
        let mut terminated = false;
        let mut first_token_seen = false;
        let sess_reg = session_metrics::SessionMetricsRegistry::global();
        while let Some(event) = receiver.recv().await {
            match event {
                EngineEvent::Token(token) => {
                    if !first_token_seen {
                        first_token_seen = true;
                        sess_reg.record_first_token(&session_id, request_started.elapsed().as_secs_f64() * 1000.0);
                    } else {
                        sess_reg.record_token(&session_id);
                    }
                    let logprob_entry = if logprobs_requested {
                        token
                            .logprob
                            .as_ref()
                            .and_then(|logprob| serde_json::to_value(logprob).ok())
                    } else {
                        None
                    };
                    let delta = match splitter.observe(token.id) {
                        TokenChannel::Reasoning => json!({"reasoning_content": token.text}),
                        TokenChannel::Content => match tool_call_stream.observe(token) {
                            Ok(Some(StreamItem::Content(text))) => json!({"content": text}),
                            Ok(Some(StreamItem::ToolCall(call))) => json!({"tool_calls": [call]}),
                            Ok(None) => continue,
                            Err(error) => {
                                let msg = error.to_string();
                                metrics.record_err(&msg);
                                yield Ok(Event::default().data(json!({
                                    "error": {"message": msg, "type": "server_error"}
                                }).to_string()));
                                yield Ok(Event::default().data("[DONE]"));
                                terminated = true;
                                break;
                            }
                        },
                        TokenChannel::Marker => continue,
                    };
                    let mut chunk_value = chunk(&meta, delta, None);
                    if let Some(entry) = logprob_entry {
                        chunk_value["choices"][0]["logprobs"] = json!({"content": [entry]});
                    }
                    yield Ok(Event::default().data(
                        chunk_value.to_string()
                    ));
                }
                EngineEvent::Finished(output) => {
                    let emitted = match tool_call_stream.finish() {
                        Ok(emitted) => emitted,
                        Err(error) => {
                            let msg = error.to_string();
                            metrics.record_err(&msg);
                            yield Ok(Event::default().data(json!({
                                "error": {"message": msg, "type": "server_error"}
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
                    metrics.record_ok();
                    sess_reg.finish_request(
                        &session_id,
                        output.prompt_tokens,
                        output.completion_tokens,
                        output.cached_tokens,
                        finish_reason,
                        request_started.elapsed().as_secs_f64() * 1000.0,
                    );
                    terminated = true;
                    break;
                }
                EngineEvent::Error(message) => {
                    metrics.record_err(&message);
                    sess_reg.finish_error(&session_id, &message, request_started.elapsed().as_secs_f64() * 1000.0);
                    if let Some(payload) = message.strip_prefix(BATCH_ERR_PREFIX) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(payload) {
                            let mut err = serde_json::Map::new();
                            err.insert("message".to_string(), v.get("message").cloned().unwrap_or_else(|| json!(message)));
                            err.insert("type".to_string(), v.get("type").cloned().unwrap_or_else(|| json!("server_error")));
                            err.insert("code".to_string(), v.get("code").cloned().unwrap_or(serde_json::Value::Null));
                            for k in ["cap_effective","needed","supported_caps","retry_after_s"] {
                                if let Some(val) = v.get(k) { err.insert(k.to_string(), val.clone()); }
                            }
                            yield Ok(Event::default().data(json!({"error": err}).to_string()));
                            yield Ok(Event::default().data("[DONE]"));
                            terminated = true;
                            break;
                        }
                    }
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
            let msg = "engine thread ended without a completion response";
            metrics.record_err(msg);
            sess_reg.finish_error(&session_id, msg, request_started.elapsed().as_secs_f64() * 1000.0);
            yield Ok(Event::default().data(json!({
                "error": {
                    "message": msg,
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
        vision: config.vision,
    };
    Ok(Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_handler))
        .route("/metrics/sessions", get(metrics_sessions_handler))
        .route("/config", get(config_handler))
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

#[cfg(test)]
mod usage_cache_tests {
    use super::*;
    use crate::engine_thread::FinishReason;

    fn usage_with_cached(cached_tokens: usize) -> Usage {
        let output = GenerationOutput {
            prompt_tokens: 8192,
            completion_tokens: 16,
            generated_ids: Vec::new(),
            finish_reason: FinishReason::Stop,
            cached_tokens,
            prompt_us: 0,
            decode_us: 0,
        };
        Usage::from_output(&output, None)
    }

    #[test]
    fn usage_serializes_prompt_tokens_details_only_when_cached() {
        let uncached = serde_json::to_value(usage_with_cached(0)).unwrap();
        assert!(uncached.get("prompt_tokens_details").is_none());

        let cached = serde_json::to_value(usage_with_cached(4096)).unwrap();
        assert_eq!(
            cached["prompt_tokens_details"],
            json!({"cached_tokens": 4096})
        );
    }

    #[test]
    fn detect_history_prefix_end_returns_second_to_last_im_end() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "shared"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "task"}
            ]
        }))
        .unwrap();
        let ids = vec![1, 2, 99, 3, 4, 99, 5, 99, 6, 99, 7];
        assert_eq!(detect_history_prefix_end(&req, &ids, 99), Some(8));
        assert_eq!(detect_history_prefix_end(&req, &[1, 2, 99, 3], 99), None);
    }
}

#[cfg(test)]
mod vision_http_tests {
    use super::*;

    #[test]
    fn extract_and_expand_multimodal_placeholders() {
        struct StubCodec;
        impl ChatCodec for StubCodec {
            fn encode_chat(&self, _request: &ChatCompletionRequest) -> Result<Vec<u32>> {
                Ok(vec![])
            }
            fn decode_token(&self, _token: u32) -> Result<Vec<u8>> {
                Ok(vec![])
            }
            fn tokenize_segment(&self, text: &str, _allow_special: bool) -> Result<Vec<u32>> {
                assert_eq!(text, "<<<LLMH_IMG_0>>>");
                Ok(vec![777, 778])
            }
        }
        let mut req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe: "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": " briefly."}
                ]
            }]
        }))
        .unwrap();
        let urls = extract_image_urls(&mut req);
        assert_eq!(urls, vec!["data:image/png;base64,AAAA"]);
        let text = req.messages[0].content.as_str().unwrap();
        assert!(text.contains("Describe: "));
        assert!(text.contains("<<<LLMH_IMG_0>>>"));
        assert!(text.contains(" briefly."));

        let ids = vec![10, 777, 778, 11];
        let expanded =
            expand_vision_placeholders(ids, &StubCodec, 248056, 248053, 248054, &[4]).unwrap();
        assert_eq!(
            expanded,
            vec![10, 248053, 248056, 248056, 248056, 248056, 248054, 11]
        );
    }
}

#[cfg(test)]
mod response_format_tests {
    use super::*;

    fn request_with_rf(rf: Option<Value>, messages: Value) -> ChatCompletionRequest {
        let mut value = json!({"messages": messages});
        if let Some(rf) = rf {
            value["response_format"] = rf;
        }
        serde_json::from_value(value).expect("deserialize request")
    }

    #[test]
    fn response_format_absent_or_text_is_noop() {
        let user = json!([{"role": "user", "content": "hi"}]);
        let mut req = request_with_rf(None, user.clone());
        assert!(!prepare_response_format(&mut req));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].content, json!("hi"));

        let mut req = request_with_rf(Some(json!({"type": "text"})), user);
        assert!(!prepare_response_format(&mut req));
        assert_eq!(req.messages.len(), 1);
    }

    #[test]
    fn response_format_json_object_injects_instruction() {
        let user = json!([{"role": "user", "content": "hi"}]);
        let mut req = request_with_rf(Some(json!({"type": "json_object"})), user);
        assert!(prepare_response_format(&mut req));
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "system");
        let content = req.messages[0].content.as_str().unwrap();
        assert!(content.starts_with("Respond ONLY with a single valid JSON object."));
        assert!(content.contains("Do not wrap it in markdown code fences"));

        let messages = json!([
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"}
        ]);
        let mut req = request_with_rf(Some(json!({"type": "json_object"})), messages);
        assert!(prepare_response_format(&mut req));
        assert_eq!(req.messages.len(), 2);
        let content = req.messages[0].content.as_str().unwrap();
        assert!(content.starts_with("You are helpful."));
        assert!(content.contains("Respond ONLY with a single valid JSON object."));
    }

    #[test]
    fn response_format_json_schema_includes_schema() {
        let user = json!([{"role": "user", "content": "hi"}]);
        let rf = json!({
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object", "properties": {"answer": {"type": "string"}}}}
        });
        let mut req = request_with_rf(Some(rf), user);
        assert!(prepare_response_format(&mut req));
        let content = req.messages[0].content.as_str().unwrap();
        assert!(content.contains("Respond ONLY with a single valid JSON object."));
        assert!(content.contains("\nRequired JSON Schema:\n"));
        assert!(content.contains(r#"{"type":"object","properties":{"answer":{"type":"string"}}"#));
    }

    #[test]
    fn extract_json_content_handles_raw_fenced_and_prose() {
        assert_eq!(
            extract_json_content(r#"{"a": 1}"#).as_deref(),
            Some(r#"{"a": 1}"#)
        );
        assert_eq!(
            extract_json_content("```json\n{\"a\": 1}\n```").as_deref(),
            Some("{\"a\": 1}")
        );
        assert_eq!(
            extract_json_content("Here you go:\n{\"a\": 1}\nHope that helps!").as_deref(),
            Some("{\"a\": 1}")
        );
        assert_eq!(
            extract_json_content("items: [1, 2, 3] done").as_deref(),
            Some("[1, 2, 3]")
        );
    }

    #[test]
    fn extract_json_content_returns_none_for_invalid() {
        assert_eq!(extract_json_content("not json at all"), None);
        assert_eq!(extract_json_content(""), None);
        assert_eq!(extract_json_content("{broken"), None);
        assert_eq!(extract_json_content("```"), None);
    }
}
