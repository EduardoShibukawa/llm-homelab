use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use tokenizer::toolcall::{
    AssistantResponse, ParsedToolCall, TOOL_CALL_C, TOOL_CALL_O, ToolCallTokenizer,
    parse_assistant_response_ids,
};

use crate::engine_thread::GeneratedToken;
use crate::{ChatCodec, ChatCompletionRequest};

pub const TOOL_CALLS_FINISH_REASON: &str = "tool_calls";

struct CodecTokenizer<'a>(&'a dyn ChatCodec);

impl ToolCallTokenizer for CodecTokenizer<'_> {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        self.0.tokenize_segment(text, allow_special)
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.0.decode_tokens(ids)
    }
}

fn control_id(codec: &dyn ChatCodec, tag: &str) -> Result<u32> {
    let ids = codec.tokenize_segment(tag, true)?;
    let [id] = ids.as_slice() else {
        anyhow::bail!("{tag:?} must encode to one control token ID");
    };
    Ok(*id)
}

fn parse_response(codec: &dyn ChatCodec, ids: &[u32]) -> Result<AssistantResponse> {
    parse_assistant_response_ids(ids, &CodecTokenizer(codec))
        .context("parse assistant tool-call response")
}

fn call_id(response_id: &str, index: usize) -> String {
    format!("call_{response_id}_{index}")
}

fn arguments_json(call: &ParsedToolCall) -> Result<String> {
    serde_json::to_string(&call.arguments).context("serialize tool-call arguments as JSON")
}

fn message_tool_call(call: &ParsedToolCall, response_id: &str, index: usize) -> Result<Value> {
    Ok(json!({
        "id": call_id(response_id, index),
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": arguments_json(call)?,
        }
    }))
}

fn stream_tool_call(call: &ParsedToolCall, response_id: &str, index: usize) -> Result<Value> {
    Ok(json!({
        "index": index,
        "id": call_id(response_id, index),
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": arguments_json(call)?,
        }
    }))
}

/// Apply the OpenAI `tool_choice: "none"` contract before chat encoding.
///
/// Other choices remain untouched on the request so the chat codec can use
/// them. The return value controls whether response tool markup is parsed.
pub fn prepare_tool_request(request: &mut ChatCompletionRequest) -> bool {
    let disabled = match request.tool_choice.as_ref() {
        Some(Value::String(choice)) => choice.trim().eq_ignore_ascii_case("none"),
        Some(Value::Object(choice)) => choice
            .get("type")
            .or_else(|| choice.get("mode"))
            .and_then(Value::as_str)
            .is_some_and(|choice| choice.trim().eq_ignore_ascii_case("none")),
        _ => false,
    };
    if disabled {
        request.tools = None;
    }
    request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
}

/// Parse a complete non-streaming assistant body through the S7a ID parser.
pub fn non_stream_response(
    codec: &dyn ChatCodec,
    response_id: &str,
    ids: &[u32],
) -> Result<(Option<String>, Vec<Value>)> {
    let parsed = parse_response(codec, ids)?;
    let calls = parsed
        .tool_calls
        .iter()
        .enumerate()
        .map(|(index, call)| message_tool_call(call, response_id, index))
        .collect::<Result<Vec<_>>>()?;
    Ok((parsed.content, calls))
}

#[derive(Debug)]
pub enum StreamItem {
    Content(String),
    ToolCall(Value),
}

/// Buffers tool markup by control-token boundaries and emits a complete
/// OpenAI delta only when its closing `</tool_call>` control arrives.
pub struct StreamingToolCalls {
    codec: Arc<dyn ChatCodec>,
    response_id: String,
    tool_open: Option<u32>,
    tool_close: Option<u32>,
    pending: Vec<u32>,
    emitted: usize,
}

impl StreamingToolCalls {
    pub fn new(codec: Arc<dyn ChatCodec>, response_id: &str, enabled: bool) -> Result<Self> {
        let (tool_open, tool_close) = if enabled {
            (
                Some(control_id(codec.as_ref(), TOOL_CALL_O)?),
                Some(control_id(codec.as_ref(), TOOL_CALL_C)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            codec,
            response_id: response_id.to_string(),
            tool_open,
            tool_close,
            pending: Vec::new(),
            emitted: 0,
        })
    }

    pub fn observe(&mut self, token: GeneratedToken) -> Result<Option<StreamItem>> {
        let Some(tool_open) = self.tool_open else {
            return Ok((!token.text.is_empty()).then_some(StreamItem::Content(token.text)));
        };

        if !self.pending.is_empty() {
            self.pending.push(token.id);
            if self.tool_close != Some(token.id) {
                return Ok(None);
            }

            let parsed = parse_response(self.codec.as_ref(), &self.pending)?;
            ensure!(
                parsed.tool_calls.len() == 1,
                "one closed tool-call block produced {} calls",
                parsed.tool_calls.len()
            );
            let call = parsed
                .tool_calls
                .into_iter()
                .next()
                .context("closed tool-call block is missing its parsed call")?;
            let delta = stream_tool_call(&call, &self.response_id, self.emitted)?;
            self.pending.clear();
            self.emitted += 1;
            return Ok(Some(StreamItem::ToolCall(delta)));
        }

        if token.id == tool_open {
            self.pending.push(token.id);
            return Ok(None);
        }
        Ok((!token.text.is_empty()).then_some(StreamItem::Content(token.text)))
    }

    pub fn finish(&self) -> Result<usize> {
        ensure!(
            self.pending.is_empty(),
            "generation ended inside an incomplete tool-call block"
        );
        Ok(self.emitted)
    }
}
