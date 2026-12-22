#![cfg(target_os = "macos")]
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use model::engine_api::LmEngine;
use model::model40::Qwen4Model;
use model::sampler::{Sampler, SamplerConfig};
use serde_json::{Value, json};
use server::thinking::{THINK_CLOSE_ID, THINK_OPEN_ID};
use server::{
    ChatCodec, ChatCompletionRequest, DEFAULT_MODEL_ID, Qwen4ChatEncoder, ServerConfig,
    app_with_config, stop_token_ids_from_generation_config,
};

const MAX_TOKENS: usize = 16;
const STARTUP_LIMIT_SECONDS: f64 = 30.0;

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
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S6d.json")
}

fn matched_prefix(expected: &[u32], actual: &[u32]) -> usize {
    expected
        .iter()
        .zip(actual)
        .take_while(|(expected, actual)| expected == actual)
        .count()
}

fn completion_request(stream: bool) -> Value {
    json!({
        "model": DEFAULT_MODEL_ID,
        "messages": [{
            "role": "user",
            "content": "Count from one to twenty, separated by commas."
        }],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": MAX_TOKENS,
        "enable_thinking": false,
        "stream": stream,
        "stream_options": {"include_usage": true}
    })
}

fn sampler_config() -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_k: 1,
        seed: Some(7),
        ..SamplerConfig::default()
    }
}

/// Direct S5b-style generation, independently of HTTP and the engine thread.
fn direct_greedy(
    model: &mut Qwen4Model,
    prompt_ids: &[u32],
    stop_token_ids: &BTreeSet<u32>,
) -> Result<Vec<u32>> {
    let mut logits = LmEngine::prefill(model, prompt_ids)?;
    let prompt: Vec<usize> = prompt_ids.iter().map(|&token| token as usize).collect();
    let mut sampler = Sampler::new(sampler_config(), &prompt)?;
    let mut generated = Vec::with_capacity(MAX_TOKENS);
    for step in 0..MAX_TOKENS {
        let token = sampler.sample(&logits)? as u32;
        generated.push(token);
        if stop_token_ids.contains(&token) {
            break;
        }
        if step + 1 < MAX_TOKENS {
            logits = LmEngine::decode(model, token)?;
        }
    }
    Ok(generated)
}

#[derive(Debug, Default)]
struct Observations {
    prompts: Vec<Vec<u32>>,
    decoded_tokens: Vec<Vec<u32>>,
}

/// Records ids at the codec boundary without changing production server code.
/// Stop ids are not detokenized, so this test deliberately uses a prompt whose
/// sixteen-token greedy continuation has no terminal stop.
struct RecordingCodec {
    inner: Qwen4ChatEncoder,
    observations: Arc<Mutex<Observations>>,
}

impl RecordingCodec {
    fn new(inner: Qwen4ChatEncoder) -> Self {
        Self {
            inner,
            observations: Arc::new(Mutex::new(Observations::default())),
        }
    }

    fn observations(&self) -> Arc<Mutex<Observations>> {
        Arc::clone(&self.observations)
    }
}

impl ChatCodec for RecordingCodec {
    fn encode_chat(&self, request: &ChatCompletionRequest) -> Result<Vec<u32>> {
        let ids = self.inner.encode_chat(request)?;
        let mut observations = self
            .observations
            .lock()
            .map_err(|_| anyhow::anyhow!("recording codec mutex poisoned"))?;
        observations.prompts.push(ids.clone());
        observations.decoded_tokens.push(Vec::new());
        Ok(ids)
    }

    fn decode_token(&self, token: u32) -> Result<Vec<u8>> {
        let mut observations = self
            .observations
            .lock()
            .map_err(|_| anyhow::anyhow!("recording codec mutex poisoned"))?;
        let current = observations
            .decoded_tokens
            .last_mut()
            .context("token decoded before chat encoding")?;
        current.push(token);
        drop(observations);
        self.inner.decode_token(token)
    }
}

#[derive(Debug)]
struct HttpResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn decode_chunked(mut input: &[u8]) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    loop {
        let line_end = find_bytes(input, b"\r\n").context("truncated chunk size")?;
        let size_text = std::str::from_utf8(&input[..line_end])?
            .split(';')
            .next()
            .context("empty chunk size")?
            .trim();
        let size = usize::from_str_radix(size_text, 16)
            .with_context(|| format!("invalid HTTP chunk size {size_text:?}"))?;
        input = &input[line_end + 2..];
        if size == 0 {
            // A zero chunk terminates the body; optional trailers do not affect
            // the SSE data validated by this test.
            return Ok(output);
        }
        ensure!(
            input.len() >= size + 2 && &input[size..size + 2] == b"\r\n",
            "truncated HTTP chunk payload"
        );
        output.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
}

/// Minimal HTTP/1.1 client using only the server's existing dependencies.
/// `Connection: close` gives streamed responses an unambiguous end of body.
fn http_request(
    address: SocketAddr,
    method: &'static str,
    path: &'static str,
    json_body: Option<Value>,
) -> Result<HttpResponse> {
    let mut stream = TcpStream::connect(address)
        .with_context(|| format!("connect to test server at {address}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(300)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;

    let body = json_body
        .as_ref()
        .map(serde_json::to_vec)
        .transpose()?
        .unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nAccept: application/json, text/event-stream\r\nConnection: close\r\n"
    )?;
    if json_body.is_some() {
        write!(
            stream,
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        )?;
    }
    stream.write_all(b"\r\n")?;
    stream.write_all(&body)?;
    stream.flush()?;

    let mut response = Vec::new();
    stream.read_to_end(&mut response)?;
    let header_end = find_bytes(&response, b"\r\n\r\n").with_context(|| {
        format!(
            "HTTP headers not terminated ({} bytes): {:?}",
            response.len(),
            String::from_utf8_lossy(&response)
        )
    })?;
    let header_text = std::str::from_utf8(&response[..header_end])?;
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().context("missing HTTP status line")?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .context("missing HTTP status code")?
        .parse::<u16>()
        .context("invalid HTTP status code")?;
    let mut headers = BTreeMap::new();
    for line in lines {
        let (name, value) = line.split_once(':').context("malformed HTTP header")?;
        headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
    }

    let raw_body = &response[header_end + 4..];
    let chunked = headers
        .get("transfer-encoding")
        .is_some_and(|value| value.to_ascii_lowercase().contains("chunked"));
    let body = if chunked {
        decode_chunked(raw_body)?
    } else {
        if let Some(length) = headers.get("content-length") {
            let expected = length.parse::<usize>().context("invalid Content-Length")?;
            ensure!(
                raw_body.len() == expected,
                "HTTP body length {} does not match Content-Length {expected}",
                raw_body.len()
            );
        }
        raw_body.to_vec()
    };
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

async fn http_request_async(
    address: SocketAddr,
    method: &'static str,
    path: &'static str,
    body: Option<Value>,
) -> Result<HttpResponse> {
    tokio::task::spawn_blocking(move || http_request(address, method, path, body))
        .await
        .context("HTTP client task panicked")?
}

async fn wait_for_health(address: SocketAddr, startup_started: Instant) -> Result<Value> {
    loop {
        match http_request_async(address, "GET", "/health", None).await {
            Ok(response) if response.status == 200 => {
                let body: Value = serde_json::from_slice(&response.body)?;
                ensure!(body["ok"] == true, "health returned not-ok: {body}");
                ensure!(
                    body["model"] == DEFAULT_MODEL_ID,
                    "wrong health model: {body}"
                );
                return Ok(body);
            }
            Ok(response) => bail!(
                "health returned HTTP {}: {}",
                response.status,
                String::from_utf8_lossy(&response.body)
            ),
            Err(error) => {
                ensure!(
                    startup_started.elapsed().as_secs_f64() < STARTUP_LIMIT_SECONDS,
                    "server did not become healthy within {STARTUP_LIMIT_SECONDS}s: {error:#}"
                );
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

fn assert_usage(usage: &Value, prompt_tokens: usize) {
    assert_eq!(usage["prompt_tokens"], prompt_tokens);
    assert_eq!(usage["completion_tokens"], MAX_TOKENS);
    assert_eq!(usage["total_tokens"], prompt_tokens + MAX_TOKENS);
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires the real model pack; run with --release --ignored"]
async fn real_server_matches_s5b_greedy_stream_and_non_stream() -> Result<()> {
    let pack = pack_dir()?;
    let manifest = tokenizer_manifest();
    let reference_codec = Qwen4ChatEncoder::from_manifest(&pack, &manifest)?;
    let typed_request: ChatCompletionRequest = serde_json::from_value(completion_request(false))?;
    let prompt_ids = reference_codec.encode_chat(&typed_request)?;
    ensure!(!prompt_ids.is_empty(), "chat prompt encoded to zero tokens");
    ensure!(
        prompt_ids.ends_with(&[THINK_OPEN_ID, THINK_CLOSE_ID]),
        "thinking-off prompt does not end with the empty think markers"
    );
    let stop_token_ids =
        stop_token_ids_from_generation_config(&pack.join("generation_config.json"))?;

    // Build the independent S5b reference first, then release its model before
    // opening the production engine so peak memory remains a single model.
    let mut reference_model = Qwen4Model::open(&pack)?;
    let expected_ids = direct_greedy(&mut reference_model, &prompt_ids, &stop_token_ids)?;
    drop(reference_model);
    ensure!(
        expected_ids.len() == MAX_TOKENS,
        "test prompt ended at a stop token after {} tokens; expected {MAX_TOKENS}",
        expected_ids.len()
    );
    ensure!(
        expected_ids
            .iter()
            .all(|token| !stop_token_ids.contains(token)),
        "test continuation unexpectedly contains a stop id"
    );
    let expected_bytes = expected_ids.iter().try_fold(Vec::new(), |mut bytes, &id| {
        bytes.extend(reference_codec.decode_token(id)?);
        Ok::<_, anyhow::Error>(bytes)
    })?;
    let expected_text = String::from_utf8(expected_bytes)?;

    // This timer covers the same production initialization as serve.rs:
    // tokenizer, stop config, real model, engine thread, TCP bind and /health.
    let startup_started = Instant::now();
    let production_codec = Qwen4ChatEncoder::from_manifest(&pack, &manifest)?;
    let production_stops =
        stop_token_ids_from_generation_config(&pack.join("generation_config.json"))?;
    let production_model = Qwen4Model::open(&pack)?;
    let recording_codec = RecordingCodec::new(production_codec);
    let observations = recording_codec.observations();
    let app = app_with_config(
        Box::new(production_model),
        Arc::new(recording_codec),
        ServerConfig {
            model: DEFAULT_MODEL_ID.to_string(),
            stop_token_ids: production_stops,
            vision: None,
        },
    )?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    ensure!(address.port() != 0, "ephemeral port was not assigned");
    let server_task = tokio::spawn(async move { axum::serve(listener, app).await });
    wait_for_health(address, startup_started).await?;
    let startup_seconds = startup_started.elapsed().as_secs_f64();
    ensure!(
        startup_seconds < STARTUP_LIMIT_SECONDS,
        "startup took {startup_seconds:.3}s, above {STARTUP_LIMIT_SECONDS:.3}s"
    );
    eprintln!("S6d startup: {startup_seconds:.3}s (limit {STARTUP_LIMIT_SECONDS:.3}s)");

    let non_stream = http_request_async(
        address,
        "POST",
        "/v1/chat/completions",
        Some(completion_request(false)),
    )
    .await
    .context("non-stream HTTP request")?;
    ensure!(
        non_stream.status == 200,
        "non-stream returned HTTP {}: {}",
        non_stream.status,
        String::from_utf8_lossy(&non_stream.body)
    );
    let non_stream_body: Value = serde_json::from_slice(&non_stream.body)?;
    assert_eq!(non_stream_body["object"], "chat.completion");
    assert_eq!(
        non_stream_body["choices"][0]["message"]["role"],
        "assistant"
    );
    assert_eq!(
        non_stream_body["choices"][0]["message"]["content"].as_str(),
        Some(expected_text.as_str())
    );
    assert!(
        non_stream_body["choices"][0]["message"]
            .get("reasoning_content")
            .is_none(),
        "thinking off emitted reasoning_content"
    );
    assert_eq!(non_stream_body["choices"][0]["finish_reason"], "length");
    assert_usage(&non_stream_body["usage"], prompt_ids.len());
    let non_stream_ids = {
        let observed = observations
            .lock()
            .map_err(|_| anyhow::anyhow!("observation mutex poisoned"))?;
        ensure!(
            observed.prompts.len() == 1,
            "unexpected non-stream request count"
        );
        assert_eq!(observed.prompts[0], prompt_ids);
        observed.decoded_tokens[0].clone()
    };
    assert_eq!(
        non_stream_ids, expected_ids,
        "non-stream greedy ids diverged"
    );

    let streamed = http_request_async(
        address,
        "POST",
        "/v1/chat/completions",
        Some(completion_request(true)),
    )
    .await
    .context("stream HTTP request")?;
    ensure!(
        streamed.status == 200,
        "stream returned HTTP {}: {}",
        streamed.status,
        String::from_utf8_lossy(&streamed.body)
    );
    ensure!(
        streamed
            .headers
            .get("content-type")
            .is_some_and(|value| value.starts_with("text/event-stream")),
        "stream Content-Type is not SSE: {:?}",
        streamed.headers.get("content-type")
    );
    let sse = String::from_utf8(streamed.body)?;
    ensure!(
        sse.ends_with("data: [DONE]\n\n"),
        "SSE does not end in [DONE]: {sse}"
    );
    let frames = sse
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            frame
                .strip_prefix("data: ")
                .context("SSE frame lacks data prefix")
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(frames.last(), Some(&"[DONE]"));
    assert_eq!(frames.iter().filter(|&&frame| frame == "[DONE]").count(), 1);
    let payloads = frames
        .iter()
        .filter(|&&frame| frame != "[DONE]")
        .map(|frame| serde_json::from_str::<Value>(frame).context("invalid SSE JSON"))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        payloads
            .iter()
            .all(|payload| payload.get("error").is_none()),
        "SSE contains an error event: {payloads:?}"
    );
    assert_eq!(payloads[0]["choices"][0]["delta"]["role"], "assistant");
    let stream_text = payloads
        .iter()
        .filter_map(|payload| {
            payload["choices"]
                .as_array()?
                .first()?
                .get("delta")?
                .get("content")?
                .as_str()
        })
        .collect::<String>();
    assert_eq!(stream_text, expected_text);
    ensure!(
        payloads.iter().all(|payload| {
            payload["choices"]
                .as_array()
                .and_then(|choices| choices.first())
                .and_then(|choice| choice.get("delta"))
                .and_then(|delta| delta.get("reasoning_content"))
                .is_none()
        }),
        "thinking off emitted reasoning SSE deltas"
    );
    ensure!(
        payloads.iter().any(|payload| {
            payload["choices"][0]["finish_reason"] == Value::String("length".to_string())
        }),
        "SSE lacks length finish_reason"
    );
    let stream_usage = payloads
        .iter()
        .find_map(|payload| payload.get("usage"))
        .context("SSE lacks requested usage event")?;
    assert_usage(stream_usage, prompt_ids.len());
    let stream_ids = {
        let observed = observations
            .lock()
            .map_err(|_| anyhow::anyhow!("observation mutex poisoned"))?;
        ensure!(
            observed.prompts.len() == 2,
            "unexpected stream request count"
        );
        assert_eq!(observed.prompts[1], prompt_ids);
        observed.decoded_tokens[1].clone()
    };
    assert_eq!(stream_ids, expected_ids, "stream greedy ids diverged");

    let non_stream_matched = matched_prefix(&expected_ids, &non_stream_ids);
    let stream_matched = matched_prefix(&expected_ids, &stream_ids);
    let matched_tokens = non_stream_matched.min(stream_matched);
    assert_eq!(matched_tokens, MAX_TOKENS);

    server_task.abort();
    let _ = server_task.await;
    let report = json!({
        "test": "S6d.api_real",
        "kind": "behavioral_token_parity_not_tensor_parity",
        "startup": {
            "seconds": startup_seconds,
            "limit_seconds": STARTUP_LIMIT_SECONDS
        },
        "prompt_tokens": prompt_ids.len(),
        "max_tokens": MAX_TOKENS,
        "greedy": {
            "expected_ids": expected_ids,
            "non_stream_ids": non_stream_ids,
            "stream_ids": stream_ids,
            "non_stream_matched_prefix": non_stream_matched,
            "stream_matched_prefix": stream_matched,
            "matched_tokens": matched_tokens
        },
        "content": expected_text,
        "sse_done": true,
        "thinking": "off",
        "pass": true
    });
    let output = comparison_path();
    std::fs::write(&output, serde_json::to_vec_pretty(&report)?)
        .with_context(|| format!("write S6d comparison {}", output.display()))?;
    println!("{report}");
    Ok(())
}
