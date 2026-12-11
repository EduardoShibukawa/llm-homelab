use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Result, bail};
use model::engine_api::LmEngine;
use serde_json::Value;

use crate::ChatCompletionRequest;

/// Qwen4's single-token reasoning markers from the encoder golden manifest.
pub const THINK_OPEN_ID: u32 = 248_068;
pub const THINK_CLOSE_ID: u32 = 248_069;
pub const DEFAULT_REASONING_EFFORT: &str = "high";

// The reference ThinkingGuard uses the same finite raw-logit boost. It is
// applied before sampling, so top-k cannot discard the forced close token.
const FORCE_CLOSE_BOOST: f32 = 10_000.0;
const OFF_EFFORTS: &[&str] = &["", "minimal", "none", "off", "disable", "disabled"];

/// Request-scoped thinking controls after applying SPEC-001 precedence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingPolicy {
    pub enabled: bool,
    pub effort: String,
    pub budget_tokens: Option<usize>,
    pub(crate) usage_details_requested: bool,
}

impl ThinkingPolicy {
    pub fn from_request(request: &ChatCompletionRequest) -> Result<Self> {
        let kwargs = request
            .chat_template_kwargs
            .as_ref()
            .and_then(Value::as_object);
        let top_effort = request.reasoning_effort.as_ref().and_then(effort_value);
        let template_effort = kwargs
            .and_then(|values| values.get("reasoning_effort"))
            .and_then(effort_value);
        let requested_effort = top_effort.as_ref().or(template_effort.as_ref());

        let enabled = if let Some(effort) = requested_effort {
            !OFF_EFFORTS.contains(&effort.as_str())
        } else if let Some(thinking) = request.thinking.as_deref() {
            let thinking = thinking.trim().to_ascii_lowercase();
            if !matches!(thinking.as_str(), "off" | "low" | "high" | "xhigh") {
                bail!("thinking must be one of: off, low, high, xhigh");
            }
            thinking != "off"
        } else if let Some(enabled) = request.enable_thinking {
            enabled
        } else {
            // The Qwen4 encoder's existing server default is enabled/high.
            kwargs
                .and_then(|values| values.get("enable_thinking"))
                .and_then(Value::as_bool)
                .unwrap_or(true)
        };

        let effort = if !enabled {
            "off".to_string()
        } else if let Some(raw) = top_effort {
            normalize_top_effort(&raw)?
        } else if requested_effort.is_some() {
            // chat_template_kwargs.reasoning_effort owns on/off when the top
            // level is absent, but the level itself is read only at the top.
            DEFAULT_REASONING_EFFORT.to_string()
        } else if let Some(thinking) = request.thinking.as_deref() {
            thinking.trim().to_ascii_lowercase()
        } else {
            DEFAULT_REASONING_EFFORT.to_string()
        };

        let budget_tokens = if enabled {
            client_budget(request)
        } else {
            None
        };
        Ok(Self {
            enabled,
            effort,
            budget_tokens,
            usage_details_requested: has_explicit_thinking_controls(request),
        })
    }

    pub(crate) fn encoder_controls(&self) -> (bool, &str) {
        (self.enabled, self.effort.as_str())
    }
}

fn effort_value(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.trim().to_ascii_lowercase()),
        other => Some(other.to_string()),
    }
}

fn normalize_top_effort(raw: &str) -> Result<String> {
    match raw {
        "medium" => Ok("low".to_string()),
        "low" | "high" | "xhigh" => Ok(raw.to_string()),
        "auto" => Ok(DEFAULT_REASONING_EFFORT.to_string()),
        _ => bail!("reasoning_effort must be one of: auto, low, medium, high, xhigh"),
    }
}

fn positive_integer(value: Option<&Value>) -> Option<usize> {
    let value = value?;
    if value.is_boolean() {
        return None;
    }
    value
        .as_u64()
        .filter(|value| *value > 0)
        .map(|value| usize::try_from(value).unwrap_or(usize::MAX))
}

fn client_budget(request: &ChatCompletionRequest) -> Option<usize> {
    let kwargs = request
        .chat_template_kwargs
        .as_ref()
        .and_then(Value::as_object);
    let reasoning_budget = request
        .reasoning
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|values| values.get("max_tokens"));
    let candidates = [
        request.thinking_budget.as_ref(),
        request.thinking_token_budget.as_ref(),
        reasoning_budget,
        kwargs.and_then(|values| values.get("thinking_budget")),
    ];
    candidates
        .into_iter()
        .find_map(|value| positive_integer(value))
}

fn has_explicit_thinking_controls(request: &ChatCompletionRequest) -> bool {
    let kwargs = request
        .chat_template_kwargs
        .as_ref()
        .and_then(Value::as_object);
    request.reasoning_effort.is_some()
        || request.thinking.is_some()
        || request.enable_thinking.is_some()
        || request.thinking_budget.is_some()
        || request.thinking_token_budget.is_some()
        || request
            .reasoning
            .as_ref()
            .and_then(Value::as_object)
            .is_some_and(|values| values.contains_key("max_tokens"))
        || kwargs.is_some_and(|values| {
            values.contains_key("reasoning_effort")
                || values.contains_key("enable_thinking")
                || values.contains_key("thinking_budget")
        })
}

#[derive(Debug, Clone, Copy)]
struct GenerationPlan {
    enabled: bool,
    budget_tokens: Option<usize>,
}

#[derive(Debug)]
struct PendingPlan {
    prompt_ids: Vec<u32>,
    plan: GenerationPlan,
}

#[derive(Debug, Default)]
struct RegistryInner {
    next_id: AtomicU64,
    pending: Mutex<BTreeMap<u64, PendingPlan>>,
}

/// Associates request policy with the engine thread without changing S6b's
/// generation request API. Single-flight admission means the oldest matching
/// prompt is the submitted request; rejected concurrent requests cancel their
/// own entries and cannot consume or replace the active request's policy.
#[derive(Debug, Clone, Default)]
pub(crate) struct ThinkingRegistry {
    inner: Arc<RegistryInner>,
}

impl ThinkingRegistry {
    fn lock(&self) -> MutexGuard<'_, BTreeMap<u64, PendingPlan>> {
        self.inner
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn register(
        &self,
        prompt_ids: Vec<u32>,
        policy: &ThinkingPolicy,
    ) -> ThinkingRegistration {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        self.lock().insert(
            id,
            PendingPlan {
                prompt_ids,
                plan: GenerationPlan {
                    enabled: policy.enabled,
                    budget_tokens: policy.budget_tokens,
                },
            },
        );
        ThinkingRegistration {
            id,
            registry: self.clone(),
        }
    }

    fn take(&self, prompt_ids: &[u32]) -> Option<GenerationPlan> {
        let mut pending = self.lock();
        let id = pending
            .iter()
            .find_map(|(&id, pending)| (pending.prompt_ids == prompt_ids).then_some(id));
        id.and_then(|id| pending.remove(&id).map(|pending| pending.plan))
    }

    fn cancel(&self, id: u64) {
        self.lock().remove(&id);
    }
}

pub(crate) struct ThinkingRegistration {
    id: u64,
    registry: ThinkingRegistry,
}

impl ThinkingRegistration {
    pub(crate) fn cancel(self) {
        self.registry.cancel(self.id);
    }
}

#[derive(Debug)]
struct BudgetState {
    in_think: bool,
    reasoning_tokens: usize,
    budget_tokens: usize,
}

impl BudgetState {
    fn new(plan: GenerationPlan, prompt_ids: &[u32]) -> Option<Self> {
        let budget_tokens = plan.budget_tokens.filter(|_| plan.enabled)?;
        Some(Self {
            in_think: prompt_ends_inside_think(prompt_ids),
            reasoning_tokens: 0,
            budget_tokens,
        })
    }

    fn observe(&mut self, token: u32) {
        match token {
            THINK_OPEN_ID => self.in_think = true,
            THINK_CLOSE_ID => self.in_think = false,
            _ if self.in_think => self.reasoning_tokens += 1,
            _ => {}
        }
    }

    fn apply(&self, logits: &mut [f32]) -> Result<()> {
        if !self.in_think || self.reasoning_tokens < self.budget_tokens {
            return Ok(());
        }
        let vocab = logits.len();
        let close = logits.get_mut(THINK_CLOSE_ID as usize).ok_or_else(|| {
            anyhow::anyhow!(
                "thinking budget close token {THINK_CLOSE_ID} is outside engine vocabulary {vocab}"
            )
        })?;
        *close += FORCE_CLOSE_BOOST;
        Ok(())
    }
}

/// Engine decorator that forces only the close-token logit after the committed
/// reasoning count reaches its cap. Every other prefill/decode vector is
/// returned untouched.
pub(crate) struct ThinkingEngine {
    inner: Box<dyn LmEngine>,
    registry: ThinkingRegistry,
    budget: Option<BudgetState>,
}

impl ThinkingEngine {
    pub(crate) fn new(inner: Box<dyn LmEngine>, registry: ThinkingRegistry) -> Self {
        Self {
            inner,
            registry,
            budget: None,
        }
    }
}

impl LmEngine for ThinkingEngine {
    fn reset(&mut self) {
        self.budget = None;
        self.inner.reset();
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let plan = self.registry.take(ids).unwrap_or(GenerationPlan {
            enabled: false,
            budget_tokens: None,
        });
        self.budget = BudgetState::new(plan, ids);
        let mut logits = self.inner.prefill(ids)?;
        if let Some(budget) = &self.budget {
            budget.apply(&mut logits)?;
        }
        Ok(logits)
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        let mut logits = self.inner.decode(id)?;
        if let Some(budget) = &mut self.budget {
            budget.observe(id);
            budget.apply(&mut logits)?;
        }
        Ok(logits)
    }

    fn vocab(&self) -> usize {
        self.inner.vocab()
    }

    fn max_context(&self) -> usize {
        self.inner.max_context()
    }
}

pub(crate) fn prompt_ends_inside_think(prompt_ids: &[u32]) -> bool {
    for &token in prompt_ids.iter().rev() {
        if token == THINK_OPEN_ID {
            return true;
        }
        if token == THINK_CLOSE_ID {
            return false;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenChannel {
    Reasoning,
    Content,
    Marker,
}

/// Routes decoded text according to token ids. Marker text is always hidden;
/// reasoning tokens exclude both marker ids and terminal stop ids.
#[derive(Debug)]
pub(crate) struct ThinkingSplitter {
    enabled: bool,
    in_think: bool,
    reasoning_tokens: usize,
}

impl ThinkingSplitter {
    pub(crate) fn new(policy: &ThinkingPolicy, prompt_ids: &[u32]) -> Self {
        Self {
            enabled: policy.enabled,
            in_think: policy.enabled && prompt_ends_inside_think(prompt_ids),
            reasoning_tokens: 0,
        }
    }

    pub(crate) fn observe(&mut self, token: u32) -> TokenChannel {
        match token {
            THINK_OPEN_ID => {
                self.in_think = self.enabled;
                TokenChannel::Marker
            }
            THINK_CLOSE_ID => {
                self.in_think = false;
                TokenChannel::Marker
            }
            _ if self.enabled && self.in_think => {
                self.reasoning_tokens += 1;
                TokenChannel::Reasoning
            }
            _ => TokenChannel::Content,
        }
    }

    pub(crate) fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
}
