#![cfg(target_os = "macos")]
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use gpu::metal_engine::MetalEngine;
use model::engine_api::LmEngine;
use model::sampler::{Sampler, SamplerConfig};
use serde_json::{Value, json};
use server::{
    ChatCodec, ChatCompletionRequest, DEFAULT_MODEL_ID, Qwen4ChatEncoder,
    stop_token_ids_from_generation_config,
};

const MAX_TOKENS: usize = 16;
const THINKING_MAX_TOKENS: usize = 32;
const TOOL_MAX_TOKENS: usize = 96;
const STARTUP_LIMIT_SECONDS: f64 = 20.0;

fn aligned_pack_dir() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("QWEN4_PACK").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    if let Some(path) = std::env::var_os("LLMH_PACK").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required when pack env is unset")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn tokenizer_manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json")
}

fn artifact_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts/compare_V10.json")
}

struct ChildGuard {
    child: Child,
}

impl ChildGuard {
    fn spawn(mut cmd: Command) -> Result<Self> {
        let child = cmd.spawn().context("spawn serve binary")?;
        Ok(Self { child })
    }

    fn shutdown(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.shutdown();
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

fn parse_listening_address(banner: &str) -> Result<SocketAddr> {
    let after = banner
        .split("listening on ")
        .nth(1)
        .with_context(|| format!("missing listening address in banner: {banner:?}"))?;
    let addr_token = after
        .split_whitespace()
        .next()
        .with_context(|| format!("empty listening address in banner: {banner:?}"))?;
    addr_token
        .parse::<SocketAddr>()
        .with_context(|| format!("invalid socket address {addr_token:?} in banner: {banner:?}"))
}

fn parse_sse_payloads(body: &[u8]) -> Result<Vec<Value>> {
    let sse = std::str::from_utf8(body).context("SSE body is not valid UTF-8")?;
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
                .with_context(|| format!("SSE frame lacks data prefix: {frame:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        frames.last() == Some(&"[DONE]"),
        "SSE lacks terminal [DONE]"
    );
    ensure!(
        frames.iter().filter(|&&frame| frame == "[DONE]").count() == 1,
        "SSE emitted multiple [DONE] frames"
    );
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
    Ok(payloads)
}

fn greedy_request(stream: bool) -> Value {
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

fn thinking_request() -> Value {
    json!({
        "model": DEFAULT_MODEL_ID,
        "messages": [{
            "role": "user",
            "content": "What is 17 * 23? Show brief reasoning and give the final integer."
        }],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": THINKING_MAX_TOKENS,
        "enable_thinking": true,
        "reasoning_effort": "low",
        "stream": true,
        "stream_options": {"include_usage": true}
    })
}

fn weather_tool_request() -> Value {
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
        "max_tokens": TOOL_MAX_TOKENS,
        "enable_thinking": false,
        "stream": false
    })
}

fn direct_metal_greedy(
    engine: &mut MetalEngine,
    prompt_ids: &[u32],
    stop_token_ids: &BTreeSet<u32>,
) -> Result<Vec<u32>> {
    let mut logits = LmEngine::prefill(engine, prompt_ids)?;
    let prompt: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();
    let config = SamplerConfig {
        temperature: 0.0,
        top_k: 1,
        seed: Some(7),
        ..SamplerConfig::default()
    };
    let mut sampler = Sampler::new(config, &prompt)?;
    let mut generated = Vec::with_capacity(MAX_TOKENS);
    for step in 0..MAX_TOKENS {
        let token = sampler.sample(&logits)? as u32;
        generated.push(token);
        if stop_token_ids.contains(&token) {
            break;
        }
        if step + 1 < MAX_TOKENS {
            logits = LmEngine::decode(engine, token)?;
        }
    }
    Ok(generated)
}

#[test]
fn serve_rejects_unknown_backend_without_loading_pack() -> Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_serve"))
        .env("LLMH_BACKEND", "invalid_backend")
        .output()
        .context("run serve with invalid LLMH_BACKEND")?;
    ensure!(
        !output.status.success(),
        "serve unexpectedly succeeded with LLMH_BACKEND=invalid_backend"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        stderr.contains("unsupported LLMH_BACKEND"),
        "expected unsupported backend error in stderr, got: {stderr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires aligned pack and Metal GPU; run under lockf with --release --ignored"]
fn v10_metal_smoke() -> Result<()> {
    let pack = aligned_pack_dir()?;
    let manifest = tokenizer_manifest();
    let codec = Qwen4ChatEncoder::from_manifest(&pack, &manifest)
        .with_context(|| format!("load tokenizer from {}", pack.display()))?;
    let stop_token_ids =
        stop_token_ids_from_generation_config(&pack.join("generation_config.json"))?;

    let typed_req: ChatCompletionRequest = serde_json::from_value(greedy_request(false))?;
    let prompt_ids = codec.encode_chat(&typed_req)?;
    ensure!(!prompt_ids.is_empty(), "prompt encoded to zero tokens");

    // Direct MetalEngine reference first, then drop so only one engine stays resident.
    let mut ref_engine = MetalEngine::open(&pack)
        .with_context(|| format!("open reference MetalEngine from {}", pack.display()))?;
    let expected_ids = direct_metal_greedy(&mut ref_engine, &prompt_ids, &stop_token_ids)?;
    drop(ref_engine);
    let expected_visible: Vec<u32> = expected_ids
        .iter()
        .copied()
        .filter(|id| !stop_token_ids.contains(id))
        .collect();
    let expected_text = codec.decode_tokens(&expected_visible)?;
    ensure!(
        !expected_text.is_empty(),
        "reference MetalEngine generated empty text"
    );

    // Spawn the real `serve` binary with LLMH_BACKEND=metal on an ephemeral port.
    let startup_started = Instant::now();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_serve"));
    cmd.env("LLMH_BACKEND", "metal")
        .env("QWEN4_PACK", &pack)
        .env("LLMH_BIND", "127.0.0.1:0")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut guard = ChildGuard::spawn(cmd)?;

    let stdout = guard.child.stdout.take().context("capture serve stdout")?;
    let mut reader = BufReader::new(stdout);
    let mut banner = String::new();
    let read_bytes = reader.read_line(&mut banner).context("read serve banner")?;
    ensure!(
        read_bytes > 0,
        "serve exited before printing listening banner"
    );
    ensure!(
        banner.contains("(metal)"),
        "expected Metal backend marker in banner, got: {banner:?}"
    );
    let address = parse_listening_address(&banner)?;

    let health = loop {
        match http_request(address, "GET", "/health", None) {
            Ok(resp) if resp.status == 200 => {
                let body: Value = serde_json::from_slice(&resp.body)?;
                ensure!(body["ok"] == true, "health not ok: {body}");
                ensure!(
                    body["model"] == DEFAULT_MODEL_ID,
                    "wrong health model: {body}"
                );
                break body;
            }
            Ok(resp) => bail!(
                "/health returned HTTP {}: {}",
                resp.status,
                String::from_utf8_lossy(&resp.body)
            ),
            Err(err) => {
                ensure!(
                    startup_started.elapsed().as_secs_f64() < STARTUP_LIMIT_SECONDS,
                    "serve did not become healthy within {STARTUP_LIMIT_SECONDS}s: {err:#}"
                );
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    };
    let startup_seconds = startup_started.elapsed().as_secs_f64();
    eprintln!("V10 Metal server healthy at {address} in {startup_seconds:.3}s");

    let models_resp = http_request(address, "GET", "/v1/models", None)?;
    ensure!(
        models_resp.status == 200,
        "/v1/models returned {}",
        models_resp.status
    );
    let models_body: Value = serde_json::from_slice(&models_resp.body)?;
    ensure!(
        models_body["data"][0]["id"] == DEFAULT_MODEL_ID,
        "unexpected /v1/models payload: {models_body}"
    );

    // 1. Non-stream greedy chat completion
    let non_stream_resp = http_request(
        address,
        "POST",
        "/v1/chat/completions",
        Some(greedy_request(false)),
    )?;
    ensure!(
        non_stream_resp.status == 200,
        "non-stream chat returned HTTP {}: {}",
        non_stream_resp.status,
        String::from_utf8_lossy(&non_stream_resp.body)
    );
    let non_stream_body: Value = serde_json::from_slice(&non_stream_resp.body)?;
    ensure!(
        non_stream_body["object"] == "chat.completion",
        "wrong object: {non_stream_body}"
    );
    ensure!(
        non_stream_body["choices"][0]["message"]["role"] == "assistant",
        "wrong role: {non_stream_body}"
    );
    let non_stream_content = non_stream_body["choices"][0]["message"]["content"]
        .as_str()
        .context("missing non-stream content")?;
    ensure!(
        non_stream_content == expected_text,
        "non-stream content diverged from direct MetalEngine:\n  expected: {expected_text:?}\n  actual:   {non_stream_content:?}"
    );
    ensure!(
        non_stream_body["choices"][0]["message"]
            .get("reasoning_content")
            .is_none(),
        "thinking-off emitted reasoning_content"
    );
    ensure!(
        non_stream_body["usage"]["prompt_tokens"] == prompt_ids.len(),
        "prompt_tokens mismatch: {non_stream_body}"
    );
    ensure!(
        non_stream_body["usage"]["completion_tokens"] == expected_ids.len(),
        "completion_tokens mismatch: {non_stream_body}"
    );

    // 2. Streaming SSE greedy chat completion (must match non-stream and direct MetalEngine)
    let stream_resp = http_request(
        address,
        "POST",
        "/v1/chat/completions",
        Some(greedy_request(true)),
    )?;
    ensure!(
        stream_resp.status == 200,
        "stream chat returned HTTP {}: {}",
        stream_resp.status,
        String::from_utf8_lossy(&stream_resp.body)
    );
    ensure!(
        stream_resp
            .headers
            .get("content-type")
            .is_some_and(|v| v.starts_with("text/event-stream")),
        "stream Content-Type is not text/event-stream: {:?}",
        stream_resp.headers.get("content-type")
    );
    let stream_payloads = parse_sse_payloads(&stream_resp.body)?;
    ensure!(
        stream_payloads[0]["choices"][0]["delta"]["role"] == "assistant",
        "first SSE delta lacks assistant role"
    );
    let stream_content: String = stream_payloads
        .iter()
        .filter_map(|p| {
            p["choices"]
                .as_array()?
                .first()?
                .get("delta")?
                .get("content")?
                .as_str()
        })
        .collect();
    ensure!(
        stream_content == expected_text,
        "SSE stream content diverged from direct MetalEngine:\n  expected: {expected_text:?}\n  actual:   {stream_content:?}"
    );
    let stream_usage = stream_payloads
        .iter()
        .find_map(|p| p.get("usage"))
        .context("SSE stream missing usage event")?;
    ensure!(
        stream_usage["prompt_tokens"] == prompt_ids.len()
            && stream_usage["completion_tokens"] == expected_ids.len(),
        "SSE usage mismatch: {stream_usage}"
    );

    // 3. Streaming thinking mode smoke
    let thinking_resp = http_request(
        address,
        "POST",
        "/v1/chat/completions",
        Some(thinking_request()),
    )?;
    ensure!(
        thinking_resp.status == 200,
        "thinking chat returned HTTP {}: {}",
        thinking_resp.status,
        String::from_utf8_lossy(&thinking_resp.body)
    );
    let thinking_payloads = parse_sse_payloads(&thinking_resp.body)?;
    let reasoning_text: String = thinking_payloads
        .iter()
        .filter_map(|p| {
            p["choices"]
                .as_array()?
                .first()?
                .get("delta")?
                .get("reasoning_content")?
                .as_str()
        })
        .collect();
    let thinking_usage = thinking_payloads
        .iter()
        .find_map(|p| p.get("usage"))
        .context("thinking SSE missing usage event")?;
    let reasoning_tokens = thinking_usage
        .pointer("/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    ensure!(
        !reasoning_text.is_empty() && reasoning_tokens > 0,
        "thinking mode produced no reasoning deltas/tokens: usage={thinking_usage}"
    );

    // 4. Tool-call smoke on Metal backend
    let tool_resp = http_request(
        address,
        "POST",
        "/v1/chat/completions",
        Some(weather_tool_request()),
    )?;
    ensure!(
        tool_resp.status == 200,
        "tool-call request returned HTTP {}: {}",
        tool_resp.status,
        String::from_utf8_lossy(&tool_resp.body)
    );
    let tool_body: Value = serde_json::from_slice(&tool_resp.body)?;
    let tool_calls = tool_body
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tool_name = tool_calls
        .first()
        .and_then(|c| c.pointer("/function/name"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let tool_args = tool_calls
        .first()
        .and_then(|c| c.pointer("/function/arguments"))
        .and_then(Value::as_str)
        .and_then(|s| serde_json::from_str::<Value>(s).ok());
    let tool_finish = tool_body
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or_default();
    ensure!(
        tool_calls.len() == 1
            && tool_name == "get_weather"
            && tool_args.as_ref().is_some_and(Value::is_object)
            && tool_finish == "tool_calls",
        "Metal tool-call smoke failed: {tool_body}"
    );

    // Cleanly stop server subprocess before reporting.
    guard.shutdown();

    let report = json!({
        "test": "V10.metal_smoke",
        "kind": "server_metal_smoke_and_parity",
        "backend": "metal",
        "pack": pack.display().to_string(),
        "startup_seconds": startup_seconds,
        "startup_limit_seconds": STARTUP_LIMIT_SECONDS,
        "health": health,
        "greedy_parity": {
            "prompt_tokens": prompt_ids.len(),
            "expected_ids": expected_ids,
            "expected_text": expected_text,
            "non_stream_matches_direct_metal": true,
            "stream_matches_direct_metal": true,
            "sse_done": true
        },
        "thinking_stream": {
            "prompt_tokens": thinking_usage["prompt_tokens"],
            "completion_tokens": thinking_usage["completion_tokens"],
            "reasoning_tokens": reasoning_tokens,
            "reasoning_chars": reasoning_text.len(),
            "sse_done": true
        },
        "tool_call_smoke": {
            "finish_reason": tool_finish,
            "tool_call_count": tool_calls.len(),
            "name": tool_name,
            "arguments": tool_args
        },
        "pass": true
    });
    let out_path = artifact_path();
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out_path, serde_json::to_vec_pretty(&report)?)
        .with_context(|| format!("write {}", out_path.display()))?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
