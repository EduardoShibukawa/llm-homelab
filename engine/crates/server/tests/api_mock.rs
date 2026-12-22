#![cfg(target_os = "macos")]
use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, anyhow};
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use model::engine_api::{LmEngine, MockEngine};
use model::sampler::{Sampler, SamplerConfig};
use serde_json::{Value, json};
use server::{
    ChatCodec, ChatCompletionRequest, DEFAULT_STOP_TOKEN_IDS, ServerConfig, app_with_config,
};
use tower::ServiceExt;

#[derive(Clone, Default)]
struct MockCodec {
    chunks: Arc<Mutex<VecDeque<Vec<u8>>>>,
}

impl MockCodec {
    fn with_chunks(chunks: impl IntoIterator<Item = Vec<u8>>) -> Self {
        Self {
            chunks: Arc::new(Mutex::new(chunks.into_iter().collect())),
        }
    }
}

impl ChatCodec for MockCodec {
    fn encode_chat(&self, request: &ChatCompletionRequest) -> Result<Vec<u32>> {
        let text = request
            .messages
            .iter()
            .rev()
            .find(|message| message.role == "user")
            .and_then(|message| message.content.as_str())
            .unwrap_or_default();
        if let Some(length) = text.strip_prefix("prompt_len:") {
            return Ok(vec![1; length.parse()?]);
        }
        Ok(vec![1, 2, 3])
    }

    fn decode_token(&self, _token: u32) -> Result<Vec<u8>> {
        let mut chunks = self
            .chunks
            .lock()
            .map_err(|_| anyhow!("mock codec mutex poisoned"))?;
        Ok(chunks.pop_front().unwrap_or_else(|| b"x".to_vec()))
    }
}

fn sampler() -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_k: 1,
        seed: Some(7),
        ..SamplerConfig::default()
    }
}

fn expected_tokens(vocab: usize, prompt: &[u32], count: usize) -> Vec<u32> {
    let mut engine = MockEngine::new(vocab, 2048);
    let mut logits = engine.prefill(prompt).expect("mock prefill");
    let prompt: Vec<usize> = prompt.iter().map(|&token| token as usize).collect();
    let mut sampler = Sampler::new(sampler(), &prompt).expect("mock sampler");
    let mut output = Vec::new();
    for index in 0..count {
        let token = sampler.sample(&logits).expect("mock draw") as u32;
        output.push(token);
        if index + 1 < count {
            logits = engine.decode(token).expect("mock decode");
        }
    }
    output
}

fn config(stop_token_ids: &[u32]) -> ServerConfig {
    ServerConfig {
        model: "mock-qwen4".to_string(),
        stop_token_ids: stop_token_ids.iter().copied().collect(),
        vision: None,
    }
}

fn mock_app(stop_token_ids: &[u32], codec: MockCodec) -> Router {
    app_with_config(
        Box::new(MockEngine::new(64, 2048)),
        Arc::new(codec),
        config(stop_token_ids),
    )
    .expect("start mock engine thread")
}

fn completion_request(stream: bool, max_tokens: usize) -> Value {
    json!({
        "model": "mock-qwen4",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": max_tokens,
        "stream": stream
    })
}

async fn post(app: Router, body: Value) -> (StatusCode, axum::response::Response) {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");
    (response.status(), response)
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("JSON response")
}

#[tokio::test]
async fn health_and_models_report_the_configured_model() {
    let app = mock_app(&[], MockCodec::default());
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("health");
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["ok"], json!(true));
    assert_eq!(body["model"], json!("mock-qwen4"));
    // IDXa: o cap de contexto é visível no /health, com o pedido e o efetivo.
    let limit = body["context_limit"].as_u64().expect("context_limit");
    let requested = body["kv_cap_requested"].as_u64().expect("kv_cap_requested");
    assert!(
        limit <= 2048,
        "efetivo não passa do teto do kernel: {limit}"
    );
    assert!(
        limit <= requested,
        "efetivo {limit} acima do pedido {requested}"
    );
    let indexer = body["indexer"].as_bool().expect("indexer");
    assert_eq!(
        body["indexer_block_topk"].is_null(),
        !indexer,
        "block_topk só aparece com o indexer ligado"
    );

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("models");
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["data"][0]["id"], "mock-qwen4");
    assert_eq!(DEFAULT_STOP_TOKEN_IDS, &[248_044, 248_046]);
}

#[tokio::test]
async fn config_reports_only_whitelisted_llmh_env_vars() {
    let app = mock_app(&[], MockCodec::default());
    let response = app
        .oneshot(
            Request::builder()
                .uri("/config")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("config");
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    let obj = body.as_object().expect("config must be a JSON object");
    // No secret leakage: only the whitelisted keys are present.
    assert_eq!(
        obj.keys().filter(|key| key.starts_with("LLMH_")).count(),
        obj.len(),
        "unexpected non-LLMH keys leaked: {obj:?}"
    );
    let expected: &[&str] = &[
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
    assert_eq!(obj.len(), expected.len());
    for key in expected {
        assert!(obj.contains_key(*key), "missing key: {key}");
        assert!(
            obj[*key].is_string() || obj[*key].is_null(),
            "{key} must be a string or null"
        );
    }
}

#[tokio::test]
async fn non_stream_reaches_length_and_reports_exact_usage() {
    let app = mock_app(&[], MockCodec::default());
    let (status, response) = post(app, completion_request(false, 3)).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], "xxx");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6})
    );
}

#[tokio::test]
async fn eos_stops_before_length_is_not_detokenized_and_counts_in_usage() {
    let prompt = [1, 2, 3];
    let eos = expected_tokens(64, &prompt, 1)[0];
    let app = mock_app(&[eos], MockCodec::default());
    let (status, response) = post(app, completion_request(false, 8)).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})
    );
}

#[tokio::test]
async fn stream_preserves_split_utf8_usage_finish_and_done_sentinel() {
    // "é" is deliberately split between two generated token byte strings.
    let codec = MockCodec::with_chunks([b"A".to_vec(), vec![0xc3], vec![0xa9], b"!".to_vec()]);
    let app = mock_app(&[], codec);
    let mut request = completion_request(true, 4);
    request["stream_options"] = json!({"include_usage": true});
    let (status, response) = post(app, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").expect("SSE header"),
        "text/event-stream"
    );
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("SSE body")
        .to_bytes();
    let text = std::str::from_utf8(&bytes).expect("valid SSE UTF-8");
    let frames: Vec<&str> = text
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .collect();
    assert_eq!(frames.last(), Some(&"[DONE]"));
    assert_eq!(frames.iter().filter(|&&frame| frame == "[DONE]").count(), 1);

    let payloads: Vec<Value> = frames
        .iter()
        .filter(|&&frame| frame != "[DONE]")
        .map(|frame| serde_json::from_str(frame).expect("SSE JSON"))
        .collect();
    let content: String = payloads
        .iter()
        .filter_map(|payload| payload["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "Aé!");
    assert!(!content.contains('\u{fffd}'));
    assert!(payloads.iter().any(|payload| {
        payload["choices"][0]["finish_reason"] == Value::String("length".to_string())
    }));
    assert!(payloads.iter().any(|payload| {
        payload["usage"] == json!({"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7})
    }));
    assert!(text.ends_with("data: [DONE]\n\n"), "raw SSE: {text}");
}

#[tokio::test]
async fn prompt_plus_max_tokens_over_2048_clamps_to_available_context() {
    let app = mock_app(&[], MockCodec::default());
    let mut request = completion_request(false, 3);
    request["messages"][0]["content"] = Value::String("prompt_len:2046".to_string());
    let (status, response) = post(app, request).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["usage"]["prompt_tokens"], 2046);
    assert_eq!(body["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn prompt_at_or_over_2048_is_a_400() {
    let app = mock_app(&[], MockCodec::default());
    let mut request = completion_request(false, 1);
    request["messages"][0]["content"] = Value::String("prompt_len:2048".to_string());
    let (status, response) = post(app, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body = json_body(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("message")
            .contains("2048")
    );
}

struct BlockingEngine {
    started: tokio::sync::watch::Sender<bool>,
    release: Option<std::sync::mpsc::Receiver<()>>,
}

impl LmEngine for BlockingEngine {
    fn reset(&mut self) {}

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        assert!(!ids.is_empty());
        let _ = self.started.send(true);
        self.release
            .take()
            .expect("release receiver")
            .recv()
            .expect("release prefill");
        Ok(vec![0.0, 10.0, 0.0, 0.0])
    }

    fn decode(&mut self, _id: u32) -> Result<Vec<f32>> {
        Ok(vec![0.0, 10.0, 0.0, 0.0])
    }

    fn vocab(&self) -> usize {
        4
    }

    fn max_context(&self) -> usize {
        2048
    }
}

#[tokio::test]
async fn second_request_is_429_while_the_engine_is_occupied() {
    let (started_tx, mut started_rx) = tokio::sync::watch::channel(false);
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let app = app_with_config(
        Box::new(BlockingEngine {
            started: started_tx,
            release: Some(release_rx),
        }),
        Arc::new(MockCodec::default()),
        config(&[]),
    )
    .expect("start blocking engine");

    let first_app = app.clone();
    let first = tokio::spawn(async move { post(first_app, completion_request(false, 1)).await });
    tokio::time::timeout(Duration::from_secs(2), started_rx.changed())
        .await
        .expect("prefill start timeout")
        .expect("prefill start signal");

    let (second_status, _) = post(app, completion_request(false, 1)).await;
    release_tx.send(()).expect("release engine");
    let (first_status, _) = tokio::time::timeout(Duration::from_secs(2), first)
        .await
        .expect("first request timeout")
        .expect("join first request");
    assert_eq!(second_status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(first_status, StatusCode::OK);
}

#[test]
fn default_stop_set_is_a_set_of_both_generation_config_eos_ids() {
    let ids: BTreeSet<u32> = DEFAULT_STOP_TOKEN_IDS.iter().copied().collect();
    assert_eq!(ids, BTreeSet::from([248_044, 248_046]));
}
