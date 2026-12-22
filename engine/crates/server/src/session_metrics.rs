//! Per-session request metrics for `/metrics/sessions` (M2).
//!
//! Tracks request lifecycle by `x-llmh-session` (or a generated fallback id)
//! so operators can attribute TTFT/TPOT/cache hits to a specific agent/session.
//! This is intentionally lightweight: no heap churn on the decode hot path,
//! only updates at request start / first token / finish.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

const MAX_SESSIONS: usize = 256;

#[derive(Debug, Clone, Serialize)]
pub struct SessionMetricsSnapshot {
    pub sessions: Vec<SessionSnapshot>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionSnapshot {
    pub session_id: String,
    pub requests_total: u64,
    pub requests_active: u64,
    pub requests_ok: u64,
    pub requests_err: u64,
    pub last_model: Option<String>,
    pub last_stream: Option<bool>,
    pub last_prompt_tokens: Option<usize>,
    pub last_completion_tokens: Option<usize>,
    pub last_cached_tokens: Option<usize>,
    pub last_finish_reason: Option<String>,
    pub last_ttft_ms: Option<f64>,
    pub last_total_ms: Option<f64>,
    pub last_decode_tok_s: Option<f64>,
    pub last_status: String,
    pub last_error: Option<String>,
    pub last_started_at_unix_ms: u64,
    pub last_updated_at_unix_ms: u64,
    /// Milliseconds since the last token/event update (None if never seen).
    pub ms_since_last_token: Option<u64>,
}

#[derive(Debug, Clone)]
struct SessionState {
    session_id: String,
    requests_total: u64,
    requests_active: u64,
    requests_ok: u64,
    requests_err: u64,
    last_model: Option<String>,
    last_stream: Option<bool>,
    last_prompt_tokens: Option<usize>,
    last_completion_tokens: Option<usize>,
    last_cached_tokens: Option<usize>,
    last_finish_reason: Option<String>,
    last_ttft_ms: Option<f64>,
    last_total_ms: Option<f64>,
    last_decode_tok_s: Option<f64>,
    last_status: String,
    last_error: Option<String>,
    last_started_at_unix_ms: u64,
    last_updated_at_unix_ms: u64,
    last_token_at: Option<Instant>,
}

impl SessionState {
    fn new(session_id: String, now_ms: u64) -> Self {
        Self {
            session_id,
            requests_total: 0,
            requests_active: 0,
            requests_ok: 0,
            requests_err: 0,
            last_model: None,
            last_stream: None,
            last_prompt_tokens: None,
            last_completion_tokens: None,
            last_cached_tokens: None,
            last_finish_reason: None,
            last_ttft_ms: None,
            last_total_ms: None,
            last_decode_tok_s: None,
            last_status: "idle".to_string(),
            last_error: None,
            last_started_at_unix_ms: now_ms,
            last_updated_at_unix_ms: now_ms,
            last_token_at: None,
        }
    }

    fn to_snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            session_id: self.session_id.clone(),
            requests_total: self.requests_total,
            requests_active: self.requests_active,
            requests_ok: self.requests_ok,
            requests_err: self.requests_err,
            last_model: self.last_model.clone(),
            last_stream: self.last_stream,
            last_prompt_tokens: self.last_prompt_tokens,
            last_completion_tokens: self.last_completion_tokens,
            last_cached_tokens: self.last_cached_tokens,
            last_finish_reason: self.last_finish_reason.clone(),
            last_ttft_ms: self.last_ttft_ms,
            last_total_ms: self.last_total_ms,
            last_decode_tok_s: self.last_decode_tok_s,
            last_status: self.last_status.clone(),
            last_error: self.last_error.clone(),
            last_started_at_unix_ms: self.last_started_at_unix_ms,
            last_updated_at_unix_ms: self.last_updated_at_unix_ms,
            ms_since_last_token: self
                .last_token_at
                .map(|t| t.elapsed().as_millis() as u64),
        }
    }
}

pub struct SessionMetricsRegistry {
    inner: Mutex<HashMap<String, SessionState>>,
}

impl Default for SessionMetricsRegistry {
    fn default() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }
}

impl SessionMetricsRegistry {
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<SessionMetricsRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::default)
    }

    pub fn start_request(&self, session_id: &str, model: &str, stream: bool) {
        let now_ms = now_unix_ms();
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.evict_if_needed(&mut map, session_id);
        let st = map
            .entry(session_id.to_string())
            .or_insert_with(|| SessionState::new(session_id.to_string(), now_ms));
        st.requests_total += 1;
        st.requests_active += 1;
        st.last_model = Some(model.to_string());
        st.last_stream = Some(stream);
        st.last_status = "running".to_string();
        st.last_error = None;
        st.last_ttft_ms = None;
        st.last_total_ms = None;
        st.last_decode_tok_s = None;
        st.last_prompt_tokens = None;
        st.last_completion_tokens = None;
        st.last_cached_tokens = None;
        st.last_finish_reason = None;
        st.last_started_at_unix_ms = now_ms;
        st.last_updated_at_unix_ms = now_ms;
        st.last_token_at = None;
    }

    pub fn record_first_token(&self, session_id: &str, ttft_ms: f64) {
        let now_ms = now_unix_ms();
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = map.get_mut(session_id) {
            if st.last_ttft_ms.is_none() {
                st.last_ttft_ms = Some(ttft_ms);
            }
            st.last_status = "decoding".to_string();
            st.last_updated_at_unix_ms = now_ms;
            st.last_token_at = Some(Instant::now());
        }
    }

    pub fn record_token(&self, session_id: &str) {
        let now_ms = now_unix_ms();
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = map.get_mut(session_id) {
            st.last_updated_at_unix_ms = now_ms;
            st.last_token_at = Some(Instant::now());
            if st.last_status == "running" {
                st.last_status = "decoding".to_string();
            }
        }
    }

    pub fn finish_request(
        &self,
        session_id: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        finish_reason: &str,
        total_ms: f64,
    ) {
        let now_ms = now_unix_ms();
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = map.get_mut(session_id) {
            st.requests_active = st.requests_active.saturating_sub(1);
            st.requests_ok += 1;
            st.last_prompt_tokens = Some(prompt_tokens);
            st.last_completion_tokens = Some(completion_tokens);
            st.last_cached_tokens = Some(cached_tokens);
            st.last_finish_reason = Some(finish_reason.to_string());
            st.last_total_ms = Some(total_ms);
            // Decode tok/s: completion tokens over decode window (total - ttft when known).
            let decode_ms = match st.last_ttft_ms {
                Some(ttft) if total_ms > ttft => total_ms - ttft,
                _ => total_ms,
            };
            st.last_decode_tok_s = if decode_ms > 0.0 {
                Some((completion_tokens as f64) / (decode_ms / 1000.0))
            } else {
                None
            };
            st.last_status = "ok".to_string();
            st.last_error = None;
            st.last_updated_at_unix_ms = now_ms;
            st.last_token_at = Some(Instant::now());
        }
    }

    pub fn finish_error(&self, session_id: &str, error: &str, total_ms: f64) {
        let now_ms = now_unix_ms();
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = map.get_mut(session_id) {
            st.requests_active = st.requests_active.saturating_sub(1);
            st.requests_err += 1;
            st.last_total_ms = Some(total_ms);
            st.last_status = "error".to_string();
            st.last_error = Some(truncate_error(error));
            st.last_updated_at_unix_ms = now_ms;
        }
    }

    pub fn snapshot(&self) -> SessionMetricsSnapshot {
        let map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut sessions: Vec<SessionSnapshot> = map.values().map(|s| s.to_snapshot()).collect();
        // Most recently updated first.
        sessions.sort_by(|a, b| b.last_updated_at_unix_ms.cmp(&a.last_updated_at_unix_ms));
        SessionMetricsSnapshot { sessions }
    }

    fn evict_if_needed(&self, map: &mut HashMap<String, SessionState>, incoming: &str) {
        if map.len() < MAX_SESSIONS || map.contains_key(incoming) {
            return;
        }
        // Evict the oldest idle session (no active requests), else oldest overall.
        let victim = map
            .values()
            .filter(|s| s.requests_active == 0)
            .min_by_key(|s| s.last_updated_at_unix_ms)
            .or_else(|| map.values().min_by_key(|s| s.last_updated_at_unix_ms))
            .map(|s| s.session_id.clone());
        if let Some(v) = victim {
            map.remove(&v);
        }
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn truncate_error(msg: &str) -> String {
    const MAX: usize = 240;
    if msg.len() <= MAX {
        return msg.to_string();
    }
    let mut end = MAX;
    while !msg.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &msg[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_records_ttft_and_decode_rate() {
        let reg = SessionMetricsRegistry::default();
        reg.start_request("s1", "qwen4-mtplx", false);
        reg.record_first_token("s1", 120.0);
        reg.record_token("s1");
        reg.finish_request("s1", 100, 50, 80, "stop", 1120.0);
        let snap = reg.snapshot();
        assert_eq!(snap.sessions.len(), 1);
        let s = &snap.sessions[0];
        assert_eq!(s.session_id, "s1");
        assert_eq!(s.requests_total, 1);
        assert_eq!(s.requests_ok, 1);
        assert_eq!(s.last_prompt_tokens, Some(100));
        assert_eq!(s.last_completion_tokens, Some(50));
        assert_eq!(s.last_cached_tokens, Some(80));
        assert_eq!(s.last_ttft_ms, Some(120.0));
        assert_eq!(s.last_finish_reason.as_deref(), Some("stop"));
        // decode window = 1120-120 = 1000ms => 50 tok/s
        let tps = s.last_decode_tok_s.unwrap();
        assert!((tps - 50.0).abs() < 0.01, "tps={tps}");
        assert_eq!(s.last_status, "ok");
    }

    #[test]
    fn error_is_recorded() {
        let reg = SessionMetricsRegistry::default();
        reg.start_request("s2", "qwen4-mtplx", true);
        reg.finish_error("s2", "boom", 10.0);
        let s = &reg.snapshot().sessions[0];
        assert_eq!(s.requests_err, 1);
        assert_eq!(s.last_status, "error");
        assert_eq!(s.last_error.as_deref(), Some("boom"));
    }
}
