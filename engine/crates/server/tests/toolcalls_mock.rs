#![cfg(target_os = "macos")]
use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use model::engine_api::LmEngine;
use serde_json::{Value, json};
use server::{ChatCodec, ChatCompletionRequest, ServerConfig, app_with_config};
use tower::ServiceExt;

const THINK_OPEN: u32 = 256;
const THINK_CLOSE: u32 = 257;
const TOOL_OPEN: u32 = 258;
const TOOL_CLOSE: u32 = 259;
const IM_END: u32 = 260;
const VOCAB: usize = 261;

struct ScriptedEngine {
    script: VecDeque<u32>,
}

impl ScriptedEngine {
    fn new(script: Vec<u32>) -> Self {
        Self {
            script: script.into(),
        }
    }

    fn next_logits(&mut self) -> Vec<f32> {
        let token = self.script.pop_front().unwrap_or(IM_END);
        let mut logits = vec![-100.0; VOCAB];
        logits[token as usize] = 0.0;
        logits
    }
}

impl LmEngine for ScriptedEngine {
    fn reset(&mut self) {}

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        assert_eq!(ids, [1, 2, 3]);
        Ok(self.next_logits())
    }

    fn decode(&mut self, _id: u32) -> Result<Vec<f32>> {
        Ok(self.next_logits())
    }

    fn vocab(&self) -> usize {
        VOCAB
    }

    fn max_context(&self) -> usize {
        2048
    }
}

#[derive(Default)]
struct FixtureCodec {
    requests: Mutex<Vec<ChatCompletionRequest>>,
}

impl FixtureCodec {
    fn requests(&self) -> Vec<ChatCompletionRequest> {
        self.requests.lock().expect("request history lock").clone()
    }
}

impl ChatCodec for FixtureCodec {
    fn encode_chat(&self, request: &ChatCompletionRequest) -> Result<Vec<u32>> {
        self.requests
            .lock()
            .map_err(|_| anyhow!("request history lock poisoned"))?
            .push(request.clone());
        Ok(vec![1, 2, 3])
    }

    fn decode_token(&self, token: u32) -> Result<Vec<u8>> {
        let control = match token {
            THINK_OPEN => Some("<think>"),
            THINK_CLOSE => Some("</think>"),
            TOOL_OPEN => Some("<tool_call>"),
            TOOL_CLOSE => Some("</tool_call>"),
            IM_END => Some("<|im_end|>"),
            _ => None,
        };
        if let Some(control) = control {
            return Ok(control.as_bytes().to_vec());
        }
        let byte = u8::try_from(token).map_err(|_| anyhow!("unknown fixture token {token}"))?;
        Ok(vec![byte])
    }

    fn tokenize_segment(&self, text: &str, _allow_special: bool) -> Result<Vec<u32>> {
        let control = match text {
            "<think>" => Some(THINK_OPEN),
            "</think>" => Some(THINK_CLOSE),
            "<tool_call>" => Some(TOOL_OPEN),
            "</tool_call>" => Some(TOOL_CLOSE),
            "<|im_end|>" => Some(IM_END),
            _ => None,
        };
        if let Some(control) = control {
            return Ok(vec![control]);
        }
        Ok(text.bytes().map(u32::from).collect())
    }
}

struct MockApp {
    app: Router,
    codec: Arc<FixtureCodec>,
    script_len: usize,
}

fn mock_app(script: Vec<u32>) -> MockApp {
    let script_len = script.len();
    let codec = Arc::new(FixtureCodec::default());
    let config = ServerConfig {
        model: "mock-qwen4".to_string(),
        stop_token_ids: BTreeSet::from([IM_END]),
        vision: None,
    };
    let app = app_with_config(Box::new(ScriptedEngine::new(script)), codec.clone(), config)
        .expect("start scripted engine");
    MockApp {
        app,
        codec,
        script_len,
    }
}

fn text_ids(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn push_tool_call(script: &mut Vec<u32>, name: &str, parameters: &[(&str, &str)]) {
    script.push(TOOL_OPEN);
    script.extend(text_ids(&format!("\n<function={name}>\n")));
    for (key, value) in parameters {
        script.extend(text_ids(&format!(
            "<parameter={key}>\n{value}\n</parameter>\n"
        )));
    }
    script.extend(text_ids("</function>\n"));
    script.push(TOOL_CLOSE);
}

fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city"]
            }
        }
    })
}

fn request(stream: bool, max_tokens: usize) -> Value {
    json!({
        "model": "mock-qwen4",
        "messages": [{"role": "user", "content": "Use get_weather for Paris."}],
        "tools": [weather_tool()],
        "tool_choice": "auto",
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": max_tokens,
        "enable_thinking": false,
        "stream": stream,
        "stream_options": {"include_usage": true}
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
        .expect("response body")
        .to_bytes()
        .to_vec()
}

async fn json_body(response: axum::response::Response) -> Value {
    serde_json::from_slice(&body_bytes(response).await).expect("JSON response")
}

fn sse_frames(bytes: &[u8]) -> Vec<&str> {
    std::str::from_utf8(bytes)
        .expect("SSE UTF-8")
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .collect()
}

#[tokio::test]
async fn non_stream_uses_s7a_parser_and_openai_tool_call_shape() {
    let mut script = text_ids("Vou consultar.\n");
    push_tool_call(
        &mut script,
        "get_weather",
        &[("city", "\"Paris\""), ("units", "\"celsius\"")],
    );
    script.push(IM_END);
    let mock = mock_app(script);

    let (status, response) = post(mock.app, request(false, mock.script_len + 4)).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["content"], "Vou consultar.\n");
    assert_eq!(choice["finish_reason"], "tool_calls");
    let calls = choice["message"]["tool_calls"]
        .as_array()
        .expect("structured tool calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert!(
        calls[0]["id"]
            .as_str()
            .expect("tool call id")
            .starts_with("call_chatcmpl-")
    );
    let arguments: Value = serde_json::from_str(
        calls[0]["function"]["arguments"]
            .as_str()
            .expect("arguments JSON string"),
    )
    .expect("parse arguments");
    assert_eq!(arguments, json!({"city": "Paris", "units": "celsius"}));
    assert_eq!(
        body["usage"],
        json!({
            "prompt_tokens": 3,
            "completion_tokens": mock.script_len,
            "total_tokens": mock.script_len + 3,
            "completion_tokens_details": {"reasoning_tokens": 0}
        })
    );
    let requests = mock.codec.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].tools.as_ref().map(Vec::len), Some(1));
}

#[tokio::test]
async fn stream_emits_complete_indexed_calls_only_at_block_close() {
    let mut script = text_ids("Checking.");
    push_tool_call(&mut script, "get_weather", &[("city", "\"São Paulo\"")]);
    push_tool_call(&mut script, "get_time", &[("timezone", "\"UTC\"")]);
    script.push(IM_END);
    let mock = mock_app(script);

    let (status, response) = post(mock.app, request(true, mock.script_len + 4)).await;
    assert_eq!(status, StatusCode::OK);
    let bytes = body_bytes(response).await;
    let raw = std::str::from_utf8(&bytes).expect("raw SSE");
    assert!(raw.ends_with("data: [DONE]\n\n"));
    assert!(!raw.contains("<function="));
    assert!(!raw.contains("<parameter="));
    assert!(!raw.contains("<tool_call>"));

    let frames = sse_frames(&bytes);
    assert_eq!(frames.last(), Some(&"[DONE]"));
    let payloads: Vec<Value> = frames
        .iter()
        .filter(|&&frame| frame != "[DONE]")
        .map(|frame| serde_json::from_str(frame).expect("SSE JSON"))
        .collect();
    let content: String = payloads
        .iter()
        .filter_map(|payload| payload["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "Checking.");

    let calls: Vec<Value> = payloads
        .iter()
        .filter_map(|payload| payload["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .cloned()
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["index"], 0);
    assert_eq!(calls[1]["index"], 1);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[1]["function"]["name"], "get_time");
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    for call in &calls {
        assert_eq!(call["type"], "function");
        let arguments = call["function"]["arguments"]
            .as_str()
            .expect("complete arguments in one close-boundary delta");
        serde_json::from_str::<Value>(arguments).expect("valid delta arguments");
    }
    assert_eq!(
        serde_json::from_str::<Value>(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap()
            ["city"],
        "São Paulo"
    );
    assert!(payloads.iter().any(|payload| {
        payload["choices"][0]["finish_reason"] == Value::String("tool_calls".to_string())
    }));
    assert!(
        payloads
            .iter()
            .any(|payload| { payload["usage"]["completion_tokens"] == mock.script_len })
    );
}

#[tokio::test]
async fn tool_choice_none_removes_tools_before_encoding_and_never_emits_calls() {
    let mut script = Vec::new();
    push_tool_call(&mut script, "get_weather", &[("city", "\"Paris\"")]);
    script.push(IM_END);
    let mock = mock_app(script);
    let mut request = request(false, mock.script_len + 4);
    request["tool_choice"] = json!("none");

    let (status, response) = post(mock.app, request).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["tool_calls"], Value::Null);
    assert_eq!(choice["finish_reason"], "stop");
    assert!(
        choice["message"]["content"]
            .as_str()
            .expect("unparsed content")
            .contains("<tool_call>")
    );
    let requests = mock.codec.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].tools, None);
    assert_eq!(requests[0].tool_choice, Some(json!("none")));
}

#[tokio::test]
async fn tools_with_plain_text_keep_content_and_original_finish_reason() {
    let mut script = text_ids("Weather is unavailable.");
    script.push(IM_END);
    let mock = mock_app(script);

    let (status, response) = post(mock.app, request(false, mock.script_len + 4)).await;
    assert_eq!(status, StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Weather is unavailable."
    );
    assert_eq!(body["choices"][0]["message"]["tool_calls"], Value::Null);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}
