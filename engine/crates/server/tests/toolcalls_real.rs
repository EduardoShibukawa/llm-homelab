#![cfg(target_os = "macos")]
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use model::model40::Qwen4Model;
use serde_json::{Value, json};
use server::{
    DEFAULT_MODEL_ID, Qwen4ChatEncoder, ServerConfig, app_with_config,
    stop_token_ids_from_generation_config,
};
use tower::ServiceExt;

const MAX_TOKENS: usize = 128;

fn pack_dir() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("QWEN4_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required when QWEN4_PACK is unset")?;
    Ok(PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"))
}

fn tokenizer_manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json")
}

fn comparison_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S7b.json")
}

fn weather_request() -> Value {
    json!({
        "model": DEFAULT_MODEL_ID,
        "messages": [{
            "role": "user",
            "content": "What is the weather in Paris right now? Use the get_weather tool exactly once, with city set to \"Paris\". Do not answer from your own knowledge."
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "City name, for example Paris"
                        }
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": "auto",
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": MAX_TOKENS,
        "enable_thinking": false,
        "stream": false
    })
}

#[tokio::test]
#[ignore = "requires the real model pack; run with --release --ignored"]
async fn real_weather_tool_call_smoke() -> Result<()> {
    let pack = pack_dir()?;
    let codec = Arc::new(
        Qwen4ChatEncoder::from_manifest(&pack, &tokenizer_manifest())
            .with_context(|| format!("load Qwen4 tokenizer from {}", pack.display()))?,
    );
    let config = ServerConfig {
        stop_token_ids: stop_token_ids_from_generation_config(
            &pack.join("generation_config.json"),
        )?,
        ..ServerConfig::default()
    };
    let engine = Box::new(
        Qwen4Model::open(&pack)
            .with_context(|| format!("load Qwen4 engine from {}", pack.display()))?,
    );
    let app = app_with_config(engine, codec, config)?;
    let request = weather_request();
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(request.to_string()))?,
        )
        .await?;
    let status = response.status();
    let bytes = response.into_body().collect().await?.to_bytes();
    let body: Value = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "decode real API response as JSON: {}",
            String::from_utf8_lossy(&bytes)
        )
    })?;

    let message = body.pointer("/choices/0/message");
    let calls = message
        .and_then(|message| message.get("tool_calls"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let name = calls
        .first()
        .and_then(|call| call.pointer("/function/name"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let arguments_text = calls
        .first()
        .and_then(|call| call.pointer("/function/arguments"))
        .and_then(Value::as_str);
    let arguments = arguments_text.and_then(|text| serde_json::from_str::<Value>(text).ok());
    let arguments_parseable = arguments.as_ref().is_some_and(Value::is_object);
    let finish_reason = body
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let content = message.and_then(|message| message.get("content"));
    let markup_hidden =
        content.is_none_or(|content| !content.as_str().unwrap_or_default().contains("<tool_call>"));
    let matched = usize::from(
        status == StatusCode::OK
            && calls.len() == 1
            && name == "get_weather"
            && arguments_parseable
            && finish_reason == "tool_calls"
            && markup_hidden,
    );
    let pass = matched == 1;
    let artifact = json!({
        "test": "S7b.toolcalls_real",
        "kind": "behavioral_tool_call_smoke_not_tensor_parity",
        "thinking": "off",
        "sampling": {"temperature": 0.0, "top_k": 1, "seed": 7},
        "request": request,
        "http_status": status.as_u16(),
        "response": body,
        "smoke": {
            "tool_call_count": calls.len(),
            "name": name,
            "arguments": arguments,
            "arguments_parseable": arguments_parseable,
            "finish_reason": finish_reason,
            "raw_tool_markup_hidden": markup_hidden,
            "matched": matched
        },
        "pass": pass
    });
    let path = comparison_path();
    std::fs::write(&path, serde_json::to_vec_pretty(&artifact)?)
        .with_context(|| format!("write {}", path.display()))?;
    println!("{artifact}");
    ensure!(pass, "S7b real weather tool-call smoke failed: {artifact}");
    Ok(())
}
