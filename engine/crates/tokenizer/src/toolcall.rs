use std::collections::HashSet;

use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use crate::chat::{IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O};

/// Tokenizer operations required by the assistant-response parser.
///
/// Control boundaries are represented by token IDs, never by re-encoding decoded text.
pub trait ToolCallTokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32]) -> Result<String>;
}

impl ToolCallTokenizer for crate::Tokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        self.encode(text, allow_special)
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        crate::Tokenizer::decode(self, ids)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
}

fn parse_parameters(body: &str) -> Result<Value> {
    let parameter_re =
        Regex::new(r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>")
            .context("compile tool-call parameter regex")?;
    let mut arguments = Map::new();
    for parameter in parameter_re.captures_iter(body) {
        let parameter = parameter.context("match tool-call parameter")?;
        let key = parameter
            .name("key")
            .context("tool-call parameter regex missing key capture")?
            .as_str();
        let value = parameter
            .name("value")
            .context("tool-call parameter regex missing value capture")?
            .as_str();
        let value = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()));
        arguments.insert(key.to_owned(), value);
    }
    Ok(Value::Object(arguments))
}

/// Parse an assistant body without a ChatML header.
///
/// This ports `encoding_qwen4.py::parse_assistant_response_ids`: the optional
/// terminal `<|im_end|>` truncates the input, think/tool boundaries are control
/// token IDs, and incomplete or malformed blocks are errors.
pub fn parse_assistant_response_ids<T: ToolCallTokenizer + ?Sized>(
    token_ids: &[u32],
    tokenizer: &T,
) -> Result<AssistantResponse> {
    let tags = [THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END];
    let mut controls = Vec::with_capacity(tags.len());
    for tag in tags {
        let encoded = tokenizer.tokenize_segment(tag, true)?;
        let [id] = encoded.as_slice() else {
            bail!("{tag:?} must encode to one control token ID");
        };
        controls.push(*id);
    }
    let distinct = controls.iter().copied().collect::<HashSet<_>>();
    if distinct.len() != controls.len() {
        bail!("protocol control token IDs must be distinct");
    }
    let [think_open, think_close, tool_open, tool_close, im_end] = controls
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid protocol control set"))?;

    let ids = match token_ids.iter().position(|id| *id == im_end) {
        Some(end) => &token_ids[..end],
        None => token_ids,
    };
    let decode = |start: usize, end: usize| tokenizer.decode(&ids[start..end]);
    let close_after = |tag: &str, control: u32, start: usize| -> Result<usize> {
        ids[start..]
            .iter()
            .position(|id| *id == control)
            .map(|offset| start + offset)
            .ok_or_else(|| anyhow::anyhow!("incomplete assistant block: missing {tag} control ID"))
    };
    let next_tool_open = |start: usize| {
        ids[start..]
            .iter()
            .position(|id| *id == tool_open)
            .map_or(ids.len(), |offset| start + offset)
    };

    let mut reasoning_content = None;
    let mut start = 0;
    if ids.first() == Some(&think_open) {
        let close = close_after(THINK_C, think_close, 1)?;
        reasoning_content = Some(decode(1, close)?);
        start = close + 1;
    }

    let first = next_tool_open(start);
    let prefix = decode(start, first)?;
    let content = if prefix.is_empty() {
        None
    } else {
        Some(prefix)
    };
    let mut response = AssistantResponse {
        reasoning_content,
        content,
        tool_calls: Vec::new(),
    };
    if first == ids.len() {
        return Ok(response);
    }

    let toolcall_re = Regex::new(
        r"\A(?s:<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>)\z",
    )
    .context("compile tool-call envelope regex")?;

    let mut pos = first;
    while pos < ids.len() {
        let close = close_after(TOOL_CALL_C, tool_close, pos + 1)?;
        let enclosed = format!("{TOOL_CALL_O}{}{TOOL_CALL_C}", decode(pos + 1, close)?);
        let captures = toolcall_re
            .captures(&enclosed)
            .context("match tool-call envelope")?
            .ok_or_else(|| anyhow::anyhow!("invalid tool-call function/parameter markup"))?;
        let name = captures
            .name("name")
            .context("tool-call regex missing name capture")?
            .as_str()
            .to_owned();
        let body = captures
            .name("body")
            .context("tool-call regex missing body capture")?
            .as_str();
        response.tool_calls.push(ParsedToolCall {
            name,
            arguments: parse_parameters(body)?,
        });
        pos = next_tool_open(close + 1);
    }
    Ok(response)
}
