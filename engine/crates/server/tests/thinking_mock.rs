#![cfg(target_os = "macos")]
use std::collections::{BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use model::engine_api::LmEngine;
use serde_json::{Value, json};
use server::thinking::{THINK_CLOSE_ID, THINK_OPEN_ID, ThinkingPolicy};
use server::{ChatCodec, ChatCompletionRequest, Qwen4ChatEncoder, ServerConfig, app_with_config};
use tokenizer::Tokenizer;
use tower::ServiceExt;

const REASONING_TOKEN: u32 = 21;
const SECOND_REASONING_TOKEN: u32 = 22;
const ANSWER_TOKEN: u32 = 31;
const SECOND_ANSWER_TOKEN: u32 = 32;
const VOCAB: usize = THINK_CLOSE_ID as usize + 1;

#[derive(Debug, Default)]
struct EngineHistory {
    prompt: Vec<u32>,
    decoded: Vec<u32>,
}

struct ScriptedEngine {
    script: VecDeque<u32>,
    fallback: u32,
    history: Arc<Mutex<EngineHistory>>,
}

impl ScriptedEngine {
    fn new(script: impl IntoIterator<Item = u32>, fallback: u32) -> Self {
        Self {
            script: script.into_iter().collect(),
            fallback,
            history: Arc::new(Mutex::new(EngineHistory::default())),
        }
    }

    fn history(&self) -> Arc<Mutex<EngineHistory>> {
        Arc::clone(&self.history)
    }

    fn next_logits(&mut self) -> Vec<f32> {
        let token = self.script.pop_front().unwrap_or(self.fallback);
        let mut logits = vec![-100.0; VOCAB];
        logits[token as usize] = 0.0;
        logits
    }
}

impl LmEngine for ScriptedEngine {
    fn reset(&mut self) {}

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.history.lock().expect("engine history lock").prompt = ids.to_vec();
        Ok(self.next_logits())
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        self.history
            .lock()
            .expect("engine history lock")
            .decoded
            .push(id);
        Ok(self.next_logits())
    }

    fn vocab(&self) -> usize {
        VOCAB
    }

    fn max_context(&self) -> usize {
        2048
    }
}

struct TestCodec {
    prompt_ids: Vec<u32>,
    generated: Arc<Mutex<Vec<u32>>>,
}

impl TestCodec {
    fn new(prompt_ids: Vec<u32>) -> Self {
        Self {
            prompt_ids,
            generated: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl ChatCodec for TestCodec {
    fn encode_chat(&self, _request: &ChatCompletionRequest) -> Result<Vec<u32>> {
        Ok(self.prompt_ids.clone())
    }

    fn decode_token(&self, token: u32) -> Result<Vec<u8>> {
        self.generated
            .lock()
            .expect("generated token lock")
            .push(token);
        let bytes = match token {
            THINK_OPEN_ID => b"<think>".to_vec(),
            THINK_CLOSE_ID => b"</think>".to_vec(),
            REASONING_TOKEN => b"r".to_vec(),
            SECOND_REASONING_TOKEN => b"s".to_vec(),
            ANSWER_TOKEN => b"a".to_vec(),
            SECOND_ANSWER_TOKEN => b"b".to_vec(),
            _ => b"x".to_vec(),
        };
        Ok(bytes)
    }
}

struct MockApp {
    app: Router,
    engine_history: Arc<Mutex<EngineHistory>>,
    generated: Arc<Mutex<Vec<u32>>>,
}

fn mock_app(engine: ScriptedEngine, prompt_ids: Vec<u32>) -> MockApp {
    let engine_history = engine.history();
    let codec = Arc::new(TestCodec::new(prompt_ids));
    let generated = Arc::clone(&codec.generated);
    let config = ServerConfig {
        model: "mock-qwen4".to_string(),
        stop_token_ids: BTreeSet::new(),
        vision: None,
    };
    let app = app_with_config(Box::new(engine), codec, config).expect("start mock engine");
    MockApp {
        app,
        engine_history,
        generated,
    }
}

fn completion_request(max_tokens: usize) -> Value {
    json!({
        "model": "mock-qwen4",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": max_tokens,
        "enable_thinking": true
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

async fn body_bytes(response: axum::response::Response) -> Vec<u8> {
    response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes()
        .to_vec()
}

async fn json_body(response: axum::response::Response) -> Value {
    serde_json::from_slice(&body_bytes(response).await).expect("JSON response")
}

fn request_with(value: Value) -> ChatCompletionRequest {
    serde_json::from_value(value).expect("deserialize chat request")
}

#[test]
fn precedence_covers_fourteen_request_combinations() {
    let cases = [
        (json!({}), true, "high"),
        (json!({"enable_thinking": false}), false, "off"),
        (
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            false,
            "off",
        ),
        (
            json!({
                "enable_thinking": false,
                "chat_template_kwargs": {"enable_thinking": true}
            }),
            false,
            "off",
        ),
        (
            json!({"thinking": "off", "enable_thinking": true}),
            false,
            "off",
        ),
        (
            json!({"thinking": "xhigh", "enable_thinking": false}),
            true,
            "xhigh",
        ),
        (
            json!({
                "reasoning_effort": "high",
                "thinking": "off",
                "enable_thinking": false
            }),
            true,
            "high",
        ),
        (
            json!({
                "reasoning_effort": "off",
                "thinking": "high",
                "enable_thinking": true
            }),
            false,
            "off",
        ),
        (
            json!({
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "enable_thinking": true
            }),
            false,
            "off",
        ),
        (
            json!({
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "thinking": "xhigh"
            }),
            true,
            "high",
        ),
        (json!({"reasoning_effort": "medium"}), true, "low"),
        (
            json!({"reasoning_effort": "minimal", "enable_thinking": true}),
            false,
            "off",
        ),
        (
            json!({
                "reasoning_effort": "high",
                "chat_template_kwargs": {"reasoning_effort": "off"}
            }),
            true,
            "high",
        ),
        (
            json!({
                "enable_thinking": true,
                "chat_template_kwargs": {"enable_thinking": false}
            }),
            true,
            "high",
        ),
    ];
    assert!(cases.len() >= 8);
    for (index, (body, enabled, effort)) in cases.into_iter().enumerate() {
        let policy = ThinkingPolicy::from_request(&request_with(body))
            .unwrap_or_else(|error| panic!("case {index}: {error}"));
        assert_eq!(policy.enabled, enabled, "case {index}");
        assert_eq!(policy.effort, effort, "case {index}");
    }
}

#[test]
fn budget_precedence_skips_non_positive_and_non_integer_values() {
    let policy = ThinkingPolicy::from_request(&request_with(json!({
        "thinking_budget": 0,
        "thinking_token_budget": -4,
        "reasoning": {"max_tokens": 7},
        "chat_template_kwargs": {"thinking_budget": 9}
    })))
    .expect("budget policy");
    assert_eq!(policy.budget_tokens, Some(7));

    let policy = ThinkingPolicy::from_request(&request_with(json!({
        "thinking_budget": 3,
        "thinking_token_budget": 5,
        "reasoning": {"max_tokens": 7}
    })))
    .expect("budget policy");
    assert_eq!(policy.budget_tokens, Some(3));

    let policy = ThinkingPolicy::from_request(&request_with(json!({
        "thinking_budget": true,
        "thinking_token_budget": 2.5,
        "reasoning": {"max_tokens": 0},
        "chat_template_kwargs": {"thinking_budget": -1}
    })))
    .expect("budget policy");
    assert_eq!(policy.budget_tokens, None);

    let policy = ThinkingPolicy::from_request(&request_with(json!({
        "enable_thinking": false,
        "thinking_budget": 3
    })))
    .expect("off policy");
    assert_eq!(policy.budget_tokens, None);
}

#[tokio::test]
async fn invalid_reasoning_effort_is_an_http_400() {
    let mock = mock_app(
        ScriptedEngine::new([], ANSWER_TOKEN),
        vec![1, THINK_OPEN_ID, THINK_CLOSE_ID],
    );
    let mut request = completion_request(1);
    request["reasoning_effort"] = json!("banana");
    let (status, response) = post(mock.app, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body = json_body(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("reasoning_effort")
    );
    assert!(mock.generated.lock().expect("generated lock").is_empty());
}

#[tokio::test]
async fn non_stream_routes_by_ids_and_counts_reasoning_tokens() {
    let script = [
        REASONING_TOKEN,
        SECOND_REASONING_TOKEN,
        THINK_CLOSE_ID,
        ANSWER_TOKEN,
        SECOND_ANSWER_TOKEN,
    ];
    let mock = mock_app(
        ScriptedEngine::new(script, ANSWER_TOKEN),
        vec![1, THINK_OPEN_ID],
    );
    let mut request = completion_request(5);
    request["thinking_budget"] = json!(20);
    let (status, response) = post(mock.app, request).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "ab");
    assert_eq!(message["reasoning_content"], "rs");
    assert!(!message.to_string().contains("<think>"));
    assert!(!message.to_string().contains("</think>"));
    assert_eq!(body["usage"]["completion_tokens"], 5);
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        2
    );
    assert_eq!(*mock.generated.lock().expect("generated lock"), script);
    assert_eq!(
        mock.engine_history.lock().expect("engine history").decoded,
        [
            REASONING_TOKEN,
            SECOND_REASONING_TOKEN,
            THINK_CLOSE_ID,
            ANSWER_TOKEN
        ]
    );
}

#[tokio::test]
async fn sse_has_separate_reasoning_deltas_and_detailed_usage() {
    let mock = mock_app(
        ScriptedEngine::new(
            [REASONING_TOKEN, THINK_CLOSE_ID, ANSWER_TOKEN],
            ANSWER_TOKEN,
        ),
        vec![1, THINK_OPEN_ID],
    );
    let mut request = completion_request(3);
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage": true});
    let (status, response) = post(mock.app, request).await;
    assert_eq!(status, StatusCode::OK);
    let bytes = body_bytes(response).await;
    let text = std::str::from_utf8(&bytes).expect("SSE UTF-8");
    assert!(text.ends_with("data: [DONE]\n\n"));
    let frames: Vec<&str> = text
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .collect();
    assert_eq!(frames.last(), Some(&"[DONE]"));
    let payloads: Vec<Value> = frames
        .iter()
        .filter(|&&frame| frame != "[DONE]")
        .map(|frame| serde_json::from_str(frame).expect("SSE JSON"))
        .collect();
    let reasoning: String = payloads
        .iter()
        .filter_map(|payload| payload["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    let content: String = payloads
        .iter()
        .filter_map(|payload| payload["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(reasoning, "r");
    assert_eq!(content, "a");
    assert!(!text.contains("<think>"));
    assert!(!text.contains("</think>"));
    let usage = payloads
        .iter()
        .find_map(|payload| payload.get("usage"))
        .expect("usage frame");
    assert_eq!(usage["completion_tokens"], 3);
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 1);
}

#[tokio::test]
async fn budget_forces_close_after_exact_cap_and_feeds_it_back() {
    const BUDGET: usize = 3;
    let mock = mock_app(
        ScriptedEngine::new([], REASONING_TOKEN),
        vec![1, THINK_OPEN_ID],
    );
    let mut request = completion_request(6);
    request["thinking_budget"] = json!(BUDGET);
    let (status, response) = post(mock.app, request).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "rrr");
    assert_eq!(body["choices"][0]["message"]["content"], "rr");
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        BUDGET
    );
    let expected = [
        REASONING_TOKEN,
        REASONING_TOKEN,
        REASONING_TOKEN,
        THINK_CLOSE_ID,
        REASONING_TOKEN,
        REASONING_TOKEN,
    ];
    assert_eq!(*mock.generated.lock().expect("generated lock"), expected);
    assert_eq!(
        mock.engine_history.lock().expect("engine history").decoded,
        [
            REASONING_TOKEN,
            REASONING_TOKEN,
            REASONING_TOKEN,
            THINK_CLOSE_ID,
            REASONING_TOKEN
        ],
        "the forced close must be fed back as the next committed token"
    );
}

#[tokio::test]
async fn below_budget_decode_is_bit_exact() {
    let baseline = mock_app(
        ScriptedEngine::new([], REASONING_TOKEN),
        vec![1, THINK_OPEN_ID],
    );
    let (baseline_status, baseline_response) = post(baseline.app, completion_request(5)).await;
    assert_eq!(baseline_status, StatusCode::OK);
    let baseline_body = json_body(baseline_response).await;

    let capped = mock_app(
        ScriptedEngine::new([], REASONING_TOKEN),
        vec![1, THINK_OPEN_ID],
    );
    let mut request = completion_request(5);
    request["thinking_budget"] = json!(32);
    let (capped_status, capped_response) = post(capped.app, request).await;
    assert_eq!(capped_status, StatusCode::OK);
    let capped_body = json_body(capped_response).await;

    assert_eq!(
        *baseline.generated.lock().expect("baseline generated"),
        *capped.generated.lock().expect("capped generated")
    );
    assert_eq!(
        baseline_body["choices"][0]["message"]["reasoning_content"],
        capped_body["choices"][0]["message"]["reasoning_content"]
    );
    assert_eq!(
        baseline
            .generated
            .lock()
            .expect("baseline generated")
            .as_slice(),
        &[REASONING_TOKEN; 5]
    );
}

#[tokio::test]
async fn thinking_off_has_zero_reasoning_tokens() {
    let mock = mock_app(
        ScriptedEngine::new([], ANSWER_TOKEN),
        vec![1, THINK_OPEN_ID, THINK_CLOSE_ID],
    );
    let mut request = completion_request(3);
    request["enable_thinking"] = json!(false);
    let (status, response) = post(mock.app, request).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "aaa");
    assert!(message.get("reasoning_content").is_none());
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        0
    );
}

#[test]
fn qwen4_encoder_reuses_the_off_golden_prompts() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let pack = std::env::var_os("QWEN4_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME for Qwen4 pack");
            PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
        });
    let manifest = root.join("docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json");
    let goldens_path = root.join("docs/tasks/TASK-002-artifacts/goldens/encoder_goldens.json");
    let tokenizer = Tokenizer::from_manifest(&pack, &manifest).expect("load golden tokenizer");
    let encoder = Qwen4ChatEncoder::new(tokenizer);
    let goldens: Vec<Value> =
        serde_json::from_slice(&std::fs::read(&goldens_path).expect("read encoder goldens"))
            .expect("parse encoder goldens");

    let cases = [
        (
            "reasoning=off|tools=False|add_generation_prompt=True",
            json!({"reasoning_effort": "off"}),
        ),
        (
            "enable_thinking=False|tools=False|add_generation_prompt=True",
            json!({"enable_thinking": false}),
        ),
        (
            "reasoning=off|tools=False|add_generation_prompt=True",
            json!({"reasoning_effort": "off", "enable_thinking": true}),
        ),
    ];
    for (case_name, controls) in cases {
        let golden = goldens
            .iter()
            .find(|case| case["case"] == case_name)
            .unwrap_or_else(|| panic!("missing golden {case_name}"));
        let mut body = json!({
            "model": "qwen4-mtplx",
            "messages": golden["messages"],
        });
        body.as_object_mut()
            .expect("request object")
            .extend(controls.as_object().expect("controls object").clone());
        let request = request_with(body);
        let ids = encoder
            .encode_chat(&request)
            .unwrap_or_else(|error| panic!("encode {case_name}: {error}"));
        let expected: Vec<u32> = golden["ids"]
            .as_array()
            .expect("golden ids")
            .iter()
            .map(|id| id.as_u64().expect("golden id") as u32)
            .collect();
        assert_eq!(ids, expected, "golden {case_name} with {controls}");
        assert_eq!(&ids[ids.len() - 2..], &[THINK_OPEN_ID, THINK_CLOSE_ID]);
    }
}
