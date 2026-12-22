#![cfg(target_os = "macos")]
use std::collections::BTreeSet;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use gpu::spec::{SpecLmEngine, TokenPolicy};
use http_body_util::BodyExt;
use model::engine_api::LmEngine;
use serde_json::{Value, json};
use server::engine_thread::into_lm_engine;
use server::thinking::{THINK_CLOSE_ID, THINK_OPEN_ID};
use server::{ChatCodec, ChatCompletionRequest, DEFAULT_MODEL_ID, ServerConfig, app_with_config};
use tower::ServiceExt;

const REASONING_TOKEN: u32 = 21;
const SECOND_REASONING_TOKEN: u32 = 22;
const ANSWER_TOKEN: u32 = 31;
const SECOND_ANSWER_TOKEN: u32 = 32;
const STOP_TOKEN: u32 = 248_046;
const VOCAB: usize = THINK_CLOSE_ID as usize + 1;

// ---------------------------------------------------------------------------
// Deterministic scripted engine supporting both LmEngine (AR) and SpecLmEngine
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct EngineTrace {
    prompt: Vec<u32>,
    committed: Vec<u32>,
    spec_steps: usize,
}

/// Deterministic scripted engine whose logits depend purely on sequence length
/// and committed history (exact same target logits in AR and Spec), while
/// proposing configurable draft tokens to exercise accept, reject, bonus,
/// thinking budget, penalties, and stop tokens.
struct ScriptedSpecEngine {
    target_script: Vec<u32>,
    draft_overrides: Vec<Option<u32>>,
    fallback: u32,
    depth: usize,
    history: Vec<u32>,
    trace: Arc<Mutex<EngineTrace>>,
    spec_calls: Arc<AtomicUsize>,
}

impl ScriptedSpecEngine {
    fn new(
        target_script: Vec<u32>,
        draft_overrides: Vec<Option<u32>>,
        fallback: u32,
        depth: usize,
    ) -> Self {
        Self {
            target_script,
            draft_overrides,
            fallback,
            depth,
            history: Vec::new(),
            trace: Arc::new(Mutex::new(EngineTrace::default())),
            spec_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn trace(&self) -> Arc<Mutex<EngineTrace>> {
        Arc::clone(&self.trace)
    }

    fn spec_calls(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.spec_calls)
    }

    fn logits_for_gen_index(&self, gen_idx: usize) -> Vec<f32> {
        let preferred = self
            .target_script
            .get(gen_idx)
            .copied()
            .unwrap_or(self.fallback);
        let mut logits = vec![-20.0f32; VOCAB];
        // Give several finite runner-up tokens so penalties/sampling have real choices.
        logits[ANSWER_TOKEN as usize] = 1.0;
        logits[SECOND_ANSWER_TOKEN as usize] = 0.8;
        logits[REASONING_TOKEN as usize] = 0.9;
        logits[SECOND_REASONING_TOKEN as usize] = 0.7;
        logits[preferred as usize] = 3.0;
        logits
    }

    fn draft_logits_for_gen_index(&self, gen_idx: usize) -> Vec<f32> {
        let mut logits = self.logits_for_gen_index(gen_idx);
        if let Some(Some(override_tok)) = self.draft_overrides.get(gen_idx) {
            logits[*override_tok as usize] = 6.0;
        }
        logits
    }
}

impl LmEngine for ScriptedSpecEngine {
    fn reset(&mut self) {
        self.history.clear();
        let mut tr = self.trace.lock().expect("trace lock");
        tr.prompt.clear();
        tr.committed.clear();
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.history = ids.to_vec();
        self.trace.lock().expect("trace lock").prompt = ids.to_vec();
        Ok(self.logits_for_gen_index(0))
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        self.history.push(id);
        let mut tr = self.trace.lock().expect("trace lock");
        tr.committed.push(id);
        let gen_idx = tr.committed.len();
        drop(tr);
        Ok(self.logits_for_gen_index(gen_idx))
    }

    fn vocab(&self) -> usize {
        VOCAB
    }

    fn max_context(&self) -> usize {
        2048
    }
}

impl SpecLmEngine for ScriptedSpecEngine {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>> {
        self.spec_calls.fetch_add(1, Ordering::Relaxed);
        self.trace.lock().expect("trace lock").spec_steps += 1;

        let max_new = policy.max_new_tokens().unwrap_or(self.depth + 1);
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let k = self.depth.min(max_new.saturating_sub(1));
        let base_gen_idx = self.trace.lock().expect("trace lock").committed.len() + 1;

        if k == 0 {
            let mut logits = LmEngine::decode(self, last)?;
            let tok = policy.sample_bonus(&mut logits, None)?;
            return Ok(vec![tok]);
        }

        // Draft k tokens
        let mut drafts = Vec::with_capacity(k);
        let mut draft_probs = Vec::with_capacity(k);
        for i in 0..k {
            let d_logits = self.draft_logits_for_gen_index(base_gen_idx + i);
            let (d_tok, d_q) = policy.sample_draft(&d_logits)?;
            drafts.push(d_tok);
            draft_probs.push(d_q);
        }

        // Verify r = k + 1 positions
        let mut verify_tokens = Vec::with_capacity(k + 1);
        verify_tokens.push(last);
        verify_tokens.extend_from_slice(&drafts);

        let mut emitted = Vec::with_capacity(k + 1);
        let mut stopped_or_rejected = false;
        for i in 0..k {
            let mut row_logits = self.logits_for_gen_index(base_gen_idx + i);
            let raw_argmax = model::sampler::argmax(&row_logits) as u32;
            let gpu_argmax = policy.can_use_raw_argmax().then_some(raw_argmax);
            let outcome = policy.verify_draft(
                &mut row_logits,
                gpu_argmax,
                drafts[i],
                draft_probs[i].as_deref(),
            )?;
            emitted.push(outcome.token);
            if outcome.accepted {
                if policy.is_stop_token(outcome.token)
                    || policy
                        .max_new_tokens()
                        .is_some_and(|lim| emitted.len() >= lim)
                {
                    stopped_or_rejected = true;
                    break;
                }
            } else {
                stopped_or_rejected = true;
                break;
            }
        }
        if !stopped_or_rejected {
            let mut bonus_logits = self.logits_for_gen_index(base_gen_idx + k);
            let raw_argmax = model::sampler::argmax(&bonus_logits) as u32;
            let gpu_argmax = policy.can_use_raw_argmax().then_some(raw_argmax);
            let bonus = policy.sample_bonus(&mut bonus_logits, gpu_argmax)?;
            emitted.push(bonus);
        }

        // Commit the exact prefix [last, d_0, ..., d_{n_commit - 2}]
        let n_commit = emitted.len();
        self.history.extend_from_slice(&verify_tokens[..n_commit]);
        self.trace
            .lock()
            .expect("trace lock")
            .committed
            .extend_from_slice(&verify_tokens[..n_commit]);
        Ok(emitted)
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
        self.generated.lock().expect("generated lock").push(token);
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

struct Harness {
    app: Router,
    trace: Arc<Mutex<EngineTrace>>,
    spec_calls: Arc<AtomicUsize>,
    generated: Arc<Mutex<Vec<u32>>>,
}

fn build_app(
    engine: ScriptedSpecEngine,
    prompt_ids: Vec<u32>,
    spec_enabled: bool,
    stops: BTreeSet<u32>,
) -> Harness {
    let trace = engine.trace();
    let spec_calls = engine.spec_calls();
    let codec = Arc::new(TestCodec::new(prompt_ids));
    let generated = Arc::clone(&codec.generated);
    let config = ServerConfig {
        model: "mock-qwen4-v15".to_string(),
        stop_token_ids: stops,
        vision: None,
    };
    let boxed: Box<dyn LmEngine> = if spec_enabled {
        into_lm_engine(Box::new(engine))
    } else {
        Box::new(engine)
    };
    let app = app_with_config(boxed, codec, config).expect("start app");
    Harness {
        app,
        trace,
        spec_calls,
        generated,
    }
}

async fn post_json(app: Router, body: Value) -> (StatusCode, Value) {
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
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    (status, serde_json::from_slice(&bytes).expect("json body"))
}

async fn post_sse(app: Router, body: Value) -> (StatusCode, String) {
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
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("valid utf-8 sse"),
    )
}

#[test]
fn serve_rejects_invalid_mtp_depth_without_loading_pack() -> Result<()> {
    for bad in ["4", "99", "-1", "banana"] {
        let output = Command::new(env!("CARGO_BIN_EXE_serve"))
            .env("LLMH_BACKEND", "metal")
            .env("LLMH_MTP_DEPTH", bad)
            .output()
            .with_context(|| format!("run serve with LLMH_MTP_DEPTH={bad}"))?;
        ensure!(
            !output.status.success(),
            "serve unexpectedly succeeded with LLMH_MTP_DEPTH={bad}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        ensure!(
            stderr.contains("LLMH_MTP_DEPTH"),
            "expected LLMH_MTP_DEPTH error for {bad:?}, got: {stderr}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn spec_engine_matches_ar_for_non_stream_and_sse() {
    let script = vec![
        ANSWER_TOKEN,
        SECOND_ANSWER_TOKEN,
        ANSWER_TOKEN,
        SECOND_ANSWER_TOKEN,
        ANSWER_TOKEN,
        ANSWER_TOKEN,
        SECOND_ANSWER_TOKEN,
        ANSWER_TOKEN,
    ];
    // Force a mix of draft acceptances and rejections across positions.
    let overrides = vec![
        None,
        None,                      // accept draft 0
        Some(SECOND_ANSWER_TOKEN), // reject draft 1
        Some(ANSWER_TOKEN),        // reject draft 0
        None,                      // accept draft 0
        None,                      // accept draft 1 + bonus
    ];
    let prompt = vec![1, THINK_OPEN_ID, THINK_CLOSE_ID];
    let req = json!({
        "model": "mock-qwen4-v15",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": 8,
        "enable_thinking": false
    });

    let ar = build_app(
        ScriptedSpecEngine::new(script.clone(), overrides.clone(), ANSWER_TOKEN, 2),
        prompt.clone(),
        false,
        BTreeSet::new(),
    );
    let spec = build_app(
        ScriptedSpecEngine::new(script.clone(), overrides.clone(), ANSWER_TOKEN, 2),
        prompt.clone(),
        true,
        BTreeSet::new(),
    );

    let (ar_status, ar_body) = post_json(ar.app, req.clone()).await;
    let (spec_status, spec_body) = post_json(spec.app, req.clone()).await;
    assert_eq!(ar_status, StatusCode::OK);
    assert_eq!(spec_status, StatusCode::OK);
    assert_eq!(
        ar_body["choices"][0]["message"],
        spec_body["choices"][0]["message"]
    );
    assert_eq!(ar_body["usage"], spec_body["usage"]);
    assert_eq!(
        *ar.generated.lock().unwrap(),
        *spec.generated.lock().unwrap()
    );
    assert_eq!(ar.spec_calls.load(Ordering::Relaxed), 0);
    assert!(
        spec.spec_calls.load(Ordering::Relaxed) > 0,
        "expected spec_step to be invoked"
    );
    assert_eq!(
        ar.trace.lock().unwrap().committed,
        spec.trace.lock().unwrap().committed
    );

    // SSE stream check
    let mut sse_req = req;
    sse_req["stream"] = json!(true);
    sse_req["stream_options"] = json!({"include_usage": true});
    let spec_sse = build_app(
        ScriptedSpecEngine::new(script, overrides, ANSWER_TOKEN, 2),
        prompt,
        true,
        BTreeSet::new(),
    );
    let (sse_status, sse_text) = post_sse(spec_sse.app, sse_req).await;
    assert_eq!(sse_status, StatusCode::OK);
    assert!(sse_text.ends_with("data: [DONE]\n\n"));
    let content: String = sse_text
        .split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|&f| f != "[DONE]")
        .filter_map(|f| {
            let v: Value = serde_json::from_str(f).ok()?;
            v["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_string)
        })
        .collect();
    assert_eq!(content, ar_body["choices"][0]["message"]["content"]);
    assert!(spec_sse.spec_calls.load(Ordering::Relaxed) > 0);
}

#[tokio::test]
async fn spec_thinking_budget_is_identical_to_ar_across_positions_and_depths() {
    // Exercise hitting the thinking budget on draft[0], draft[1], draft[2], and
    // bonus positions, for both depth 2 and depth 3.
    for depth in [2usize, 3] {
        for budget in [1usize, 2, 3, 4, 5] {
            let prompt = vec![1, THINK_OPEN_ID];
            let req = json!({
                "model": "mock-qwen4-v15",
                "messages": [{"role": "user", "content": "reason"}],
                "temperature": 0,
                "top_k": 1,
                "seed": 11,
                "max_tokens": 9,
                "enable_thinking": true,
                "thinking_budget": budget
            });
            let ar = build_app(
                ScriptedSpecEngine::new(vec![], vec![], REASONING_TOKEN, depth),
                prompt.clone(),
                false,
                BTreeSet::new(),
            );
            let spec = build_app(
                ScriptedSpecEngine::new(vec![], vec![], REASONING_TOKEN, depth),
                prompt,
                true,
                BTreeSet::new(),
            );
            let (s1, ar_body) = post_json(ar.app, req.clone()).await;
            let (s2, spec_body) = post_json(spec.app, req).await;
            assert_eq!(s1, StatusCode::OK);
            assert_eq!(s2, StatusCode::OK);
            assert_eq!(
                ar_body["choices"][0]["message"], spec_body["choices"][0]["message"],
                "depth={depth} budget={budget}"
            );
            assert_eq!(
                ar_body["usage"], spec_body["usage"],
                "depth={depth} budget={budget}"
            );
            assert_eq!(
                spec_body["usage"]["completion_tokens_details"]["reasoning_tokens"], budget,
                "depth={depth} budget={budget}"
            );
            assert_eq!(
                *ar.generated.lock().unwrap(),
                *spec.generated.lock().unwrap(),
                "depth={depth} budget={budget}"
            );
            assert_eq!(
                ar.trace.lock().unwrap().committed,
                spec.trace.lock().unwrap().committed,
                "committed tokens fed back to engine must match AR (depth={depth} budget={budget})"
            );
            assert!(spec.spec_calls.load(Ordering::Relaxed) > 0);
        }
    }
}

#[tokio::test]
async fn spec_penalties_are_never_skipped_and_match_ar() {
    // With presence_penalty = 5.0 and frequency_penalty = 1.0, repeating the
    // preferred token (logit 3.0) immediately drops it below runner-ups (1.0, 0.9, 0.8, 0.7).
    let prompt = vec![1, THINK_OPEN_ID, THINK_CLOSE_ID];
    let req = json!({
        "model": "mock-qwen4-v15",
        "messages": [{"role": "user", "content": "penalties"}],
        "temperature": 0,
        "top_k": 1,
        "presence_penalty": 2.0,
        "frequency_penalty": 1.0,
        "repetition_penalty": 1.5,
        "seed": 19,
        "max_tokens": 8,
        "enable_thinking": false
    });

    let ar = build_app(
        ScriptedSpecEngine::new(vec![], vec![], ANSWER_TOKEN, 2),
        prompt.clone(),
        false,
        BTreeSet::new(),
    );
    let spec = build_app(
        ScriptedSpecEngine::new(vec![], vec![], ANSWER_TOKEN, 2),
        prompt,
        true,
        BTreeSet::new(),
    );
    let (s1, ar_body) = post_json(ar.app, req.clone()).await;
    let (s2, spec_body) = post_json(spec.app, req).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(
        *ar.generated.lock().unwrap(),
        *spec.generated.lock().unwrap()
    );
    assert_eq!(
        ar_body["choices"][0]["message"],
        spec_body["choices"][0]["message"]
    );
    assert!(spec.spec_calls.load(Ordering::Relaxed) > 0);
}

#[tokio::test]
async fn spec_stop_token_at_every_position_matches_ar() {
    for stop_pos in 0..5usize {
        let mut script = vec![ANSWER_TOKEN; 8];
        script[stop_pos] = STOP_TOKEN;
        let prompt = vec![1, THINK_OPEN_ID, THINK_CLOSE_ID];
        let stops: BTreeSet<u32> = [STOP_TOKEN].into_iter().collect();
        let req = json!({
            "model": "mock-qwen4-v15",
            "messages": [{"role": "user", "content": "stop"}],
            "temperature": 0,
            "top_k": 1,
            "seed": 3,
            "max_tokens": 8,
            "enable_thinking": false
        });
        let ar = build_app(
            ScriptedSpecEngine::new(script.clone(), vec![], ANSWER_TOKEN, 2),
            prompt.clone(),
            false,
            stops.clone(),
        );
        let spec = build_app(
            ScriptedSpecEngine::new(script, vec![], ANSWER_TOKEN, 2),
            prompt,
            true,
            stops,
        );
        let (s1, ar_body) = post_json(ar.app, req.clone()).await;
        let (s2, spec_body) = post_json(spec.app, req).await;
        assert_eq!(s1, StatusCode::OK);
        assert_eq!(s2, StatusCode::OK);
        assert_eq!(ar_body["choices"][0]["finish_reason"], "stop");
        assert_eq!(spec_body["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            ar_body["choices"][0]["message"], spec_body["choices"][0]["message"],
            "stop_pos={stop_pos}"
        );
        assert_eq!(ar_body["usage"], spec_body["usage"], "stop_pos={stop_pos}");
        assert_eq!(
            *ar.generated.lock().unwrap(),
            *spec.generated.lock().unwrap(),
            "stop_pos={stop_pos}"
        );
    }
}

// ---------------------------------------------------------------------------
// Optional real-pack server E2E test (spec ON vs OFF over HTTP)
// ---------------------------------------------------------------------------

struct ChildGuard {
    child: Child,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_serve(pack: &PathBuf, mtp_depth: usize) -> Result<(ChildGuard, SocketAddr, String)> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_serve"));
    cmd.env("LLMH_BACKEND", "metal")
        .env("LLMH_MTP_DEPTH", mtp_depth.to_string())
        .env("QWEN4_PACK", pack)
        .env("LLMH_BIND", "127.0.0.1:0")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut guard = ChildGuard {
        child: cmd.spawn().context("spawn serve")?,
    };
    let stdout = guard.child.stdout.take().context("serve stdout")?;
    let mut reader = BufReader::new(stdout);
    let mut banner = String::new();
    let n = reader.read_line(&mut banner)?;
    ensure!(n > 0, "serve exited before banner");
    let addr: SocketAddr = banner
        .split("listening on ")
        .nth(1)
        .context("missing listening addr")?
        .split_whitespace()
        .next()
        .context("empty listening addr")?
        .parse()?;
    Ok((guard, addr, banner))
}

fn http_post(addr: SocketAddr, body: &Value) -> Result<Value> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(300)))?;
    let payload = serde_json::to_vec(body)?;
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    )?;
    stream.write_all(&payload)?;
    stream.flush()?;
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp)?;
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("missing HTTP header end")?;
    let header = std::str::from_utf8(&resp[..split])?;
    if !header.starts_with("HTTP/1.1 200") {
        bail!("unexpected HTTP status: {header}");
    }
    Ok(serde_json::from_slice(&resp[split + 4..])?)
}

#[test]
#[ignore = "requires aligned pack and Metal GPU; run under lockf with --release --ignored"]
fn v15_spec_server_metal_budget_and_greedy_parity() -> Result<()> {
    let pack = std::env::var_os("LLMH_PACK")
        .or_else(|| std::env::var_os("QWEN4_PACK"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".cache/llm-homelab/pack-aligned")
        });

    let greedy_req = json!({
        "model": DEFAULT_MODEL_ID,
        "messages": [{"role": "user", "content": "Count from one to twenty, separated by commas."}],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": 32,
        "enable_thinking": false,
        "stream": false
    });
    let budget_req = json!({
        "model": DEFAULT_MODEL_ID,
        "messages": [{"role": "user", "content": "What is 17 * 23? Show brief reasoning and give the final integer."}],
        "temperature": 0,
        "top_k": 1,
        "seed": 7,
        "max_tokens": 48,
        "enable_thinking": true,
        "reasoning_effort": "low",
        "thinking_budget": 16,
        "stream": false
    });
    let stochastic_req = json!({
        "model": DEFAULT_MODEL_ID,
        "messages": [{"role": "user", "content": "Name three primary colors."}],
        "temperature": 1.0,
        "top_k": 50,
        "seed": 7,
        "max_tokens": 24,
        "enable_thinking": false,
        "stream": false
    });

    // Run AR server (LLMH_MTP_DEPTH=0)
    let started = Instant::now();
    let (guard_ar, addr_ar, banner_ar) = spawn_serve(&pack, 0)?;
    ensure!(banner_ar.contains("(metal)") && banner_ar.contains("mtp_depth=0"));
    let ar_greedy = http_post(addr_ar, &greedy_req)?;
    let ar_budget = http_post(addr_ar, &budget_req)?;
    drop(guard_ar);

    // Run Spec server (LLMH_MTP_DEPTH=2)
    let (guard_spec, addr_spec, banner_spec) = spawn_serve(&pack, 2)?;
    ensure!(banner_spec.contains("(metal)") && banner_spec.contains("mtp_depth=2"));
    let spec_greedy = http_post(addr_spec, &greedy_req)?;
    let spec_budget = http_post(addr_spec, &budget_req)?;
    let spec_stochastic = http_post(addr_spec, &stochastic_req)?;
    drop(guard_spec);

    ensure!(
        ar_greedy["choices"][0]["message"] == spec_greedy["choices"][0]["message"],
        "server greedy diverged:\nAR={ar_greedy}\nSPEC={spec_greedy}"
    );
    ensure!(
        ar_budget["choices"][0]["message"] == spec_budget["choices"][0]["message"]
            && ar_budget["usage"] == spec_budget["usage"],
        "server thinking budget diverged:\nAR={ar_budget}\nSPEC={spec_budget}"
    );
    ensure!(
        spec_budget["usage"]["completion_tokens_details"]["reasoning_tokens"] == 16,
        "expected exactly 16 reasoning tokens, got: {}",
        spec_budget["usage"]
    );
    let stochastic_text = spec_stochastic["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    ensure!(
        !stochastic_text.is_empty(),
        "real Metal stochastic speculative request returned no text: {spec_stochastic}"
    );
    ensure!(
        spec_stochastic["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or_default()
            > 0,
        "real Metal stochastic speculative request consumed no completion tokens: {spec_stochastic}"
    );
    println!(
        "V15 server Metal parity + thinking budget + stochastic path PASS in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
