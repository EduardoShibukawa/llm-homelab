use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Result, bail};
use gpu::spec::{SpecLmEngine, TokenPolicy, VerifyStepOutcome};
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
            let explicit = client_budget(request);
            if explicit.is_none() && response_format_is_json(request.response_format.as_ref()) {
                default_budget_reserve(request.max_tokens)
            } else {
                explicit
            }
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

/// Conservative reserve for visible output when a JSON response format is
/// requested but no explicit thinking budget was set. Prevents `<think>` from
/// consuming the entire `max_tokens` budget and yielding empty JSON content.
fn default_budget_reserve(max_tokens: Option<usize>) -> Option<usize> {
    let max = max_tokens?;
    if max < 512 {
        return None;
    }
    let reserve = (max / 4).clamp(256, 1024);
    Some(max.saturating_sub(reserve))
}

fn response_format_is_json(value: Option<&Value>) -> bool {
    value
        .and_then(|rf| rf.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "json_object" | "json_schema"))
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

#[derive(Debug, Clone, Copy)]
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

    fn would_apply(&self) -> bool {
        self.in_think && self.reasoning_tokens >= self.budget_tokens
    }

    fn apply(&self, logits: &mut [f32]) -> Result<()> {
        if !self.would_apply() {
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

/// Per-position thinking logit processor exposed by [`ThinkingEngine`] for
/// speculative verification (V15).
#[derive(Debug, Clone, Copy, Default)]
pub struct ThinkingLogitProcessor {
    budget: Option<BudgetState>,
}

impl ThinkingLogitProcessor {
    /// Create a standalone processor for a known prompt and optional budget.
    pub fn for_prompt(enabled: bool, budget_tokens: Option<usize>, prompt_ids: &[u32]) -> Self {
        Self {
            budget: BudgetState::new(
                GenerationPlan {
                    enabled,
                    budget_tokens,
                },
                prompt_ids,
            ),
        }
    }

    /// Advance the reasoning token counter with one committed token.
    pub fn observe(&mut self, token: u32) {
        if let Some(budget) = &mut self.budget {
            budget.observe(token);
        }
    }

    /// True if the next position must force-close `</think>`.
    pub fn would_apply(&self) -> bool {
        self.budget.is_some_and(|b| b.would_apply())
    }

    /// True if any of the next `positions` verified/bonus tokens could reach
    /// the thinking budget cap (conservative: covers `<think>` opening mid-step).
    pub fn may_apply_within(&self, positions: usize) -> bool {
        self.budget
            .is_some_and(|b| b.reasoning_tokens.saturating_add(positions) > b.budget_tokens)
    }

    /// Apply the thinking budget logit boost for the current position.
    pub fn apply(&self, logits: &mut [f32]) -> Result<()> {
        if let Some(budget) = &self.budget {
            budget.apply(logits)?;
        }
        Ok(())
    }

    /// Number of reasoning tokens observed so far under the active budget.
    pub fn reasoning_tokens(&self) -> usize {
        self.budget.map_or(0, |b| b.reasoning_tokens)
    }

    /// Whether the active budget tracker is currently inside `<think>...</think>`.
    pub fn in_think(&self) -> bool {
        self.budget.is_some_and(|b| b.in_think)
    }
}

/// Wraps a [`TokenPolicy`] so every verified and bonus position receives
/// [`ThinkingLogitProcessor`] in lockstep with accepted tokens.
struct ThinkingTokenPolicy<'a> {
    inner: &'a mut dyn TokenPolicy,
    processor: ThinkingLogitProcessor,
}

impl TokenPolicy for ThinkingTokenPolicy<'_> {
    fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }

    fn can_use_raw_argmax(&self) -> bool {
        self.inner.can_use_raw_argmax() && !self.processor.would_apply()
    }

    fn needs_target_logits(&self, positions: usize) -> bool {
        self.inner.needs_target_logits(positions) || self.processor.may_apply_within(positions)
    }

    fn max_new_tokens(&self) -> Option<usize> {
        self.inner.max_new_tokens()
    }

    fn is_stop_token(&self, token: u32) -> bool {
        self.inner.is_stop_token(token)
    }

    fn process_logits(&mut self, logits: &mut [f32]) -> Result<()> {
        self.processor.apply(logits)?;
        self.inner.process_logits(logits)
    }

    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)> {
        self.inner.sample_draft(draft_logits)
    }

    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        let effective_argmax = if self.processor.would_apply() {
            self.processor.apply(target_logits)?;
            None
        } else {
            gpu_argmax
        };
        let outcome =
            self.inner
                .verify_draft(target_logits, effective_argmax, draft_token, draft_probs)?;
        self.processor.observe(outcome.token);
        Ok(outcome)
    }

    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32> {
        let effective_argmax = if self.processor.would_apply() {
            self.processor.apply(target_logits)?;
            None
        } else {
            gpu_argmax
        };
        let token = self.inner.sample_bonus(target_logits, effective_argmax)?;
        self.processor.observe(token);
        Ok(token)
    }

    fn topk_verify_k(&self) -> Option<usize> {
        if self
            .processor
            .may_apply_within(gpu::spec::MAX_MTP_DEPTH + 1)
        {
            None
        } else {
            self.inner.topk_verify_k()
        }
    }

    fn verify_draft_topk(
        &mut self,
        topk: &[(u32, f32)],
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        let outcome = self
            .inner
            .verify_draft_topk(topk, draft_token, draft_probs)?;
        self.processor.observe(outcome.token);
        Ok(outcome)
    }

    fn sample_bonus_topk(&mut self, topk: &[(u32, f32)]) -> Result<u32> {
        let token = self.inner.sample_bonus_topk(topk)?;
        self.processor.observe(token);
        Ok(token)
    }

    fn sample_draft_topk(&mut self, topk: &[(u32, f32)]) -> Result<(u32, Vec<(usize, f64)>)> {
        // Draft tokens are proposals, not emitted tokens: no `observe` here,
        // exactly like `sample_draft`.
        self.inner.sample_draft_topk(topk)
    }

    fn verify_draft_topk_sparse(
        &mut self,
        topk: &[(u32, f32)],
        draft_token: u32,
        draft_probs: &[(usize, f64)],
    ) -> Result<VerifyStepOutcome> {
        let outcome = self
            .inner
            .verify_draft_topk_sparse(topk, draft_token, draft_probs)?;
        self.processor.observe(outcome.token);
        Ok(outcome)
    }
}

struct ThinkingSpecCore {
    inner: Box<dyn SpecLmEngine>,
    registry: ThinkingRegistry,
    budget: Option<BudgetState>,
}

impl ThinkingSpecCore {
    fn logit_processor(&self) -> ThinkingLogitProcessor {
        ThinkingLogitProcessor {
            budget: self.budget,
        }
    }
}

impl LmEngine for ThinkingSpecCore {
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

    fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        let plan = self.registry.take(ids).unwrap_or(GenerationPlan {
            enabled: false,
            budget_tokens: None,
        });
        self.budget = BudgetState::new(plan, ids);
        let mut logits = self
            .inner
            .prefill_vision(ids, image_token_id, image_embeds)?;
        if let Some(budget) = &self.budget {
            budget.apply(&mut logits)?;
        }
        Ok(logits)
    }

    fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        self.inner.batch_reset_spec_slot(slot, prompt_tokens);
    }
    fn batch_spec_stats_summary(&mut self) -> Option<String> {
        self.inner.batch_spec_stats_summary()
    }
}

impl SpecLmEngine for ThinkingSpecCore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn spec_take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.inner.spec_take_prefix_snapshot()
    }
    fn spec_take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.inner.spec_take_full_prefix_snapshot()
    }
    fn spec_prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        self.inner.spec_prefix_snapshot_bytes(snap)
    }
    fn spec_prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        self.inner.spec_prefix_snapshot_has_kv(snap)
    }
    fn spec_ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        self.inner.spec_ensure_batch_pool(num_slots, cap_tokens)
    }
    fn spec_batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        self.inner.spec_batch_import_snapshot(slot, snap)
    }
    fn spec_batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        self.inner.spec_batch_export_snapshot(slot)
    }
    fn spec_batch_step_logits(
        &mut self,
        slot_ids: &[u32],
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        self.inner.spec_batch_step_logits(slot_ids, token_ids)
    }
    fn spec_batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        self.inner.spec_batch_step_argmax(slot_ids, token_ids)
    }
    fn spec_batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        self.inner
            .spec_batch_step_spec_verify(slot_ids, last_tokens, max_depth)
    }
    fn spec_batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        self.inner.spec_batch_reset_spec_slot(slot, prompt_tokens)
    }
    fn spec_batch_spec_stats_summary(&mut self) -> Option<String> {
        self.inner.spec_batch_spec_stats_summary()
    }
    fn spec_reset_stats(&mut self) {
        self.inner.spec_reset_stats();
    }
    fn spec_stats(&self) -> Option<gpu::spec::SpecStats> {
        self.inner.spec_stats()
    }
    fn spec_restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        self.inner.spec_restore_prefix_snapshot(snap)
    }
    fn spec_prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let plan = self.registry.take(ids).unwrap_or(GenerationPlan {
            enabled: false,
            budget_tokens: None,
        });
        self.budget = BudgetState::new(plan, ids);
        let mut logits = self.inner.spec_prefill_continue(ids)?;
        if let Some(budget) = &self.budget {
            budget.apply(&mut logits)?;
        }
        Ok(logits)
    }
    fn spec_prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        let plan = self.registry.take(ids).unwrap_or(GenerationPlan {
            enabled: false,
            budget_tokens: None,
        });
        self.budget = BudgetState::new(plan, ids);
        let mut logits = self
            .inner
            .spec_prefill_vision(ids, image_token_id, image_embeds)?;
        if let Some(budget) = &self.budget {
            budget.apply(&mut logits)?;
        }
        Ok(logits)
    }

    fn spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>> {
        let mut processor = self.logit_processor();
        processor.observe(last);
        let mut wrapped = ThinkingTokenPolicy {
            inner: policy,
            processor,
        };
        let emitted = self.inner.spec_step(last, &mut wrapped)?;
        if !emitted.is_empty()
            && let Some(budget) = &mut self.budget
        {
            budget.observe(last);
            for &token in &emitted[..emitted.len() - 1] {
                budget.observe(token);
            }
        }
        Ok(emitted)
    }
}

type PendingSpecSlot = Arc<Mutex<Option<Box<dyn SpecLmEngine>>>>;

static NEXT_THINKING_SPEC_TAG: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static PENDING_THINKING_SPEC: RefCell<Option<(u64, PendingSpecSlot)>> = const { RefCell::new(None) };
}

pub(crate) fn take_pending_thinking_spec() -> Option<Box<dyn SpecLmEngine>> {
    PENDING_THINKING_SPEC.with(|cell| {
        let (_, slot) = cell.borrow_mut().take()?;
        slot.lock().unwrap_or_else(|e| e.into_inner()).take()
    })
}

enum ThinkingBackend {
    Plain {
        inner: Box<dyn LmEngine>,
        registry: ThinkingRegistry,
        budget: Option<BudgetState>,
    },
    Spec {
        slot: PendingSpecSlot,
        tag: u64,
        vocab: usize,
        max_context: usize,
    },
}

/// Engine decorator that forces only the close-token logit after the committed
/// reasoning count reaches its cap. Every other prefill/decode vector is
/// returned untouched.
///
/// When the wrapped engine supports [`SpecLmEngine`], `ThinkingEngine` exposes
/// the per-position logit processor ([`ThinkingLogitProcessor`]) and applies it
/// to every verified and bonus position inside `spec_step`.
pub(crate) struct ThinkingEngine {
    backend: ThinkingBackend,
}

impl ThinkingEngine {
    pub(crate) fn new(inner: Box<dyn LmEngine>, registry: ThinkingRegistry) -> Self {
        if let Some(spec) = crate::engine_thread::take_spec_engine(&*inner) {
            let vocab = spec.vocab();
            let max_context = spec.max_context();
            let core: Box<dyn SpecLmEngine> = Box::new(ThinkingSpecCore {
                inner: spec,
                registry,
                budget: None,
            });
            let slot: PendingSpecSlot = Arc::new(Mutex::new(Some(core)));
            let tag = NEXT_THINKING_SPEC_TAG.fetch_add(1, Ordering::Relaxed);
            PENDING_THINKING_SPEC.with(|cell| {
                *cell.borrow_mut() = Some((tag, Arc::clone(&slot)));
            });
            return Self {
                backend: ThinkingBackend::Spec {
                    slot,
                    tag,
                    vocab,
                    max_context,
                },
            };
        }
        Self {
            backend: ThinkingBackend::Plain {
                inner,
                registry,
                budget: None,
            },
        }
    }

    #[allow(dead_code)]
    pub(crate) fn logit_processor(&self) -> ThinkingLogitProcessor {
        match &self.backend {
            ThinkingBackend::Plain { budget, .. } => ThinkingLogitProcessor { budget: *budget },
            ThinkingBackend::Spec { .. } => ThinkingLogitProcessor::default(),
        }
    }
}

impl Drop for ThinkingEngine {
    fn drop(&mut self) {
        if let ThinkingBackend::Spec { tag, .. } = &self.backend {
            let my_tag = *tag;
            PENDING_THINKING_SPEC.with(|cell| {
                let mut guard = cell.borrow_mut();
                if guard.as_ref().is_some_and(|(t, _)| *t == my_tag) {
                    *guard = None;
                }
            });
        }
    }
}

impl LmEngine for ThinkingEngine {
    fn reset(&mut self) {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, budget, .. } => {
                *budget = None;
                inner.reset();
            }
            ThinkingBackend::Spec { slot, .. } => {
                if let Some(engine) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    engine.reset();
                }
            }
        }
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match &mut self.backend {
            ThinkingBackend::Plain {
                inner,
                registry,
                budget,
            } => {
                let plan = registry.take(ids).unwrap_or(GenerationPlan {
                    enabled: false,
                    budget_tokens: None,
                });
                *budget = BudgetState::new(plan, ids);
                let mut logits = inner.prefill(ids)?;
                if let Some(b) = budget {
                    b.apply(&mut logits)?;
                }
                Ok(logits)
            }
            ThinkingBackend::Spec { slot, .. } => {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let engine = guard
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?;
                engine.prefill(ids)
            }
        }
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, budget, .. } => {
                let mut logits = inner.decode(id)?;
                if let Some(b) = budget {
                    b.observe(id);
                    b.apply(&mut logits)?;
                }
                Ok(logits)
            }
            ThinkingBackend::Spec { slot, .. } => {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let engine = guard
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?;
                engine.decode(id)
            }
        }
    }

    fn vocab(&self) -> usize {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.vocab(),
            ThinkingBackend::Spec { vocab, .. } => *vocab,
        }
    }

    fn max_context(&self) -> usize {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.max_context(),
            ThinkingBackend::Spec { max_context, .. } => *max_context,
        }
    }

    fn take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.take_prefix_snapshot(),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(|engine| engine.spec_take_prefix_snapshot()),
        }
    }

    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.take_full_prefix_snapshot(),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(|engine| engine.spec_take_full_prefix_snapshot()),
        }
    }

    fn prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.prefix_snapshot_bytes(snap),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|engine| engine.spec_prefix_snapshot_bytes(snap))
                .unwrap_or(0),
        }
    }

    fn prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.prefix_snapshot_has_kv(snap),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|engine| engine.spec_prefix_snapshot_has_kv(snap))
                .unwrap_or(false),
        }
    }

    fn ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.ensure_batch_pool(num_slots, cap_tokens),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .map(|engine| engine.spec_ensure_batch_pool(num_slots, cap_tokens))
                .unwrap_or(Ok(false)),
        }
    }

    fn batch_import_snapshot(&mut self, s: usize, snap: &dyn std::any::Any) -> Result<()> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.batch_import_snapshot(s, snap),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?
                .spec_batch_import_snapshot(s, snap),
        }
    }

    fn batch_reset_spec_slot(&mut self, s: usize, prompt_tokens: &[u32]) {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.batch_reset_spec_slot(s, prompt_tokens),
            ThinkingBackend::Spec { slot, .. } => {
                if let Some(engine) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    engine.spec_batch_reset_spec_slot(s, prompt_tokens)
                }
            }
        }
    }

    fn batch_spec_stats_summary(&mut self) -> Option<String> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.batch_spec_stats_summary(),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .and_then(|engine| engine.spec_batch_spec_stats_summary()),
        }
    }

    fn batch_export_snapshot(&self, s: usize) -> Option<Box<dyn std::any::Any + Send>> {
        match &self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.batch_export_snapshot(s),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(|engine| engine.spec_batch_export_snapshot(s)),
        }
    }

    fn batch_step_logits(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.batch_step_logits(slot_ids, token_ids),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?
                .spec_batch_step_logits(slot_ids, token_ids),
        }
    }

    fn batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.batch_step_argmax(slot_ids, token_ids),
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?
                .spec_batch_step_argmax(slot_ids, token_ids),
        }
    }

    fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => {
                inner.batch_step_spec_verify(slot_ids, last_tokens, max_depth)
            }
            ThinkingBackend::Spec { slot, .. } => slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?
                .spec_batch_step_spec_verify(slot_ids, last_tokens, max_depth),
        }
    }

    fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        match &mut self.backend {
            ThinkingBackend::Plain { inner, .. } => inner.restore_prefix_snapshot(snap),
            ThinkingBackend::Spec { slot, .. } => {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let engine = guard
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?;
                engine.spec_restore_prefix_snapshot(snap)
            }
        }
    }

    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match &mut self.backend {
            ThinkingBackend::Plain {
                inner,
                registry,
                budget,
            } => {
                let plan = registry.take(ids).unwrap_or(GenerationPlan {
                    enabled: false,
                    budget_tokens: None,
                });
                *budget = BudgetState::new(plan, ids);
                let mut logits = inner.prefill_continue(ids)?;
                if let Some(b) = budget {
                    b.apply(&mut logits)?;
                }
                Ok(logits)
            }
            ThinkingBackend::Spec { slot, .. } => {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let engine = guard
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?;
                engine.spec_prefill_continue(ids)
            }
        }
    }

    fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        match &mut self.backend {
            ThinkingBackend::Plain {
                inner,
                registry,
                budget,
            } => {
                let plan = registry.take(ids).unwrap_or(GenerationPlan {
                    enabled: false,
                    budget_tokens: None,
                });
                *budget = BudgetState::new(plan, ids);
                let mut logits = inner.prefill_vision(ids, image_token_id, image_embeds)?;
                if let Some(b) = budget {
                    b.apply(&mut logits)?;
                }
                Ok(logits)
            }
            ThinkingBackend::Spec { slot, .. } => {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let engine = guard
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("spec engine moved to worker thread"))?;
                engine.spec_prefill_vision(ids, image_token_id, image_embeds)
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChatCompletionRequest;

    fn base_request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: None,
            messages: vec![],
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            repetition_penalty: None,
            seed: None,
            max_tokens: None,
            stream_options: None,
            tools: None,
            tool_choice: None,
            reasoning_effort: None,
            enable_thinking: None,
            thinking: None,
            thinking_budget: None,
            thinking_token_budget: None,
            reasoning: None,
            chat_template_kwargs: None,
            logprobs: None,
            top_logprobs: None,
            response_format: None,
        }
    }

    #[test]
    fn default_budget_reserve_reserves_output_for_json_requests() {
        // 2048/4 = 512 reserve -> budget 1536
        assert_eq!(default_budget_reserve(Some(2048)), Some(1536));
        // clamp reserve to 256 minimum (max/4 < 256 when max is small but >=512)
        assert_eq!(default_budget_reserve(Some(512)), Some(256));
        // clamp reserve to 1024 maximum
        assert_eq!(default_budget_reserve(Some(8192)), Some(7168));

        let mut req = base_request();
        req.max_tokens = Some(2048);
        req.response_format = Some(serde_json::json!({"type":"json_object"}));
        let policy = ThinkingPolicy::from_request(&req).expect("policy");
        assert!(policy.enabled);
        assert_eq!(policy.budget_tokens, Some(1536));
    }

    #[test]
    fn explicit_thinking_budget_overrides_default_reserve() {
        let mut req = base_request();
        req.max_tokens = Some(2048);
        req.response_format =
            Some(serde_json::json!({"type":"json_schema","json_schema":{"name":"x","schema":{}}}));
        req.thinking_budget = Some(serde_json::json!(300));
        let policy = ThinkingPolicy::from_request(&req).expect("policy");
        assert_eq!(policy.budget_tokens, Some(300));
    }

    #[test]
    fn non_json_request_without_budget_stays_unbounded() {
        let mut req = base_request();
        req.max_tokens = Some(2048);
        req.response_format = Some(serde_json::json!({"type":"text"}));
        let policy = ThinkingPolicy::from_request(&req).expect("policy");
        assert!(policy.enabled);
        assert_eq!(policy.budget_tokens, None);

        let mut req2 = base_request();
        req2.max_tokens = Some(2048);
        let policy2 = ThinkingPolicy::from_request(&req2).expect("policy");
        assert_eq!(policy2.budget_tokens, None);
    }

    #[test]
    fn tiny_max_tokens_under_512_returns_none() {
        assert_eq!(default_budget_reserve(Some(511)), None);
        assert_eq!(default_budget_reserve(Some(128)), None);
        assert_eq!(default_budget_reserve(None), None);

        let mut req = base_request();
        req.max_tokens = Some(128);
        req.response_format = Some(serde_json::json!({"type":"json_object"}));
        let policy = ThinkingPolicy::from_request(&req).expect("policy");
        assert_eq!(policy.budget_tokens, None);
    }
}
