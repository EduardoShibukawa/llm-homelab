use anyhow::{Result, bail};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";

fn sp(segs: &mut Vec<Segment>, text: impl Into<String>, tag: &'static str, trainable: bool) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    segs.push(Segment {
        text,
        allow_special: true,
        trainable,
        tag,
    });
}
fn dt(segs: &mut Vec<Segment>, text: impl Into<String>, tag: &'static str, trainable: bool) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    segs.push(Segment {
        text,
        allow_special: false,
        trainable,
        tag,
    });
}

fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => serde_json::to_string(v).unwrap_or_else(|_| v.to_string()),
    }
}

fn reasoning_to_text(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for part in arr {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) => {
                        let t = o.get("type").and_then(|x| x.as_str());
                        if t.is_none() || t == Some("text") {
                            if let Some(txt) = o.get("text").and_then(|x| x.as_str()) {
                                out.push_str(txt);
                            }
                        } else {
                            out.push_str(&as_text(part));
                        }
                    }
                    _ => out.push_str(&as_text(part)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    }
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let Some(tools) = tools else {
        return Ok(vec![]);
    };
    let mut out = Vec::new();
    for t in tools {
        let obj = t
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("unsupported tool spec"))?;
        if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.contains_key("function")
        {
            out.push(t.clone());
        } else if obj.contains_key("function") {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), Value::String("function".into()));
            m.insert("function".into(), obj["function"].clone());
            out.push(Value::Object(m));
        } else {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), Value::String("function".into()));
            m.insert("function".into(), t.clone());
            out.push(Value::Object(m));
        }
    }
    Ok(out)
}

fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let Some(arguments) = arguments else {
        return Ok(vec![]);
    };
    match arguments {
        Value::Null => Ok(vec![]),
        Value::String(s) => {
            let st = s.trim();
            if st.is_empty() {
                return Ok(vec![]);
            }
            let parsed: Value = serde_json::from_str(st)
                .map_err(|e| anyhow::anyhow!("tool arguments not valid JSON: {e}"))?;
            normalize_arguments(Some(&parsed))
        }
        Value::Object(map) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(arr) => {
            let mut out = Vec::new();
            for item in arr {
                let obj = item
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("list argument element must be dict"))?;
                for (k, v) in obj {
                    out.push((k.clone(), v.clone()));
                }
            }
            Ok(out)
        }
        _ => bail!("unsupported arguments type"),
    }
}

fn tool_call_segments(tc: &Value) -> Result<Vec<Segment>> {
    let (name, arguments) = if let Some(f) = tc.get("function").and_then(|v| v.as_object()) {
        (
            f.get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            f.get("arguments"),
        )
    } else {
        (
            tc.get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            tc.get("arguments"),
        )
    };
    let pairs = normalize_arguments(arguments)?;
    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(&name);
    body.push_str(">\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    Ok(vec![
        Segment {
            text: format!("{TOOL_CALL_O}\n"),
            allow_special: true,
            trainable: true,
            tag: "tc/open",
        },
        Segment {
            text: body,
            allow_special: false,
            trainable: true,
            tag: "tc/body",
        },
        Segment {
            text: TOOL_CALL_C.to_string(),
            allow_special: true,
            trainable: true,
            tag: "tc/close",
        },
    ])
}

fn render_content(
    segs: &mut Vec<Segment>,
    content: Option<&Value>,
    tag: &'static str,
    trainable: bool,
) -> Result<()> {
    let Some(content) = content else {
        return Ok(());
    };
    match content {
        Value::Null => Ok(()),
        Value::String(s) => {
            dt(segs, s.clone(), tag, trainable);
            Ok(())
        }
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(s) => dt(segs, s.clone(), tag, trainable),
                    Value::Object(o) => match o.get("type").and_then(|v| v.as_str()) {
                        Some("text") | None => dt(
                            segs,
                            o.get("text")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            tag,
                            trainable,
                        ),
                        Some("image") | Some("image_url") => sp(
                            segs,
                            "<|vision_start|><|image_pad|><|vision_end|>",
                            "content/image",
                            false,
                        ),
                        Some("video") | Some("video_url") => sp(
                            segs,
                            "<|vision_start|><|video_pad|><|vision_end|>",
                            "content/video",
                            false,
                        ),
                        Some("audio") | Some("audio_url") => sp(
                            segs,
                            "<|audio_start|><|audio_pad|><|audio_end|>",
                            "content/audio",
                            false,
                        ),
                        Some(other) => bail!("unsupported content part type: {other}"),
                    },
                    _ => dt(segs, as_text(part), tag, trainable),
                }
            }
            Ok(())
        }
        _ => {
            dt(segs, as_text(content), tag, trainable);
            Ok(())
        }
    }
}

fn render_tools_block(segs: &mut Vec<Segment>, tools_norm: &[Value]) {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        "tools/prose",
        false,
    );
    for t in tools_norm {
        dt(segs, crate::pyjson::dumps(t), "tools/schema", false);
        sp(segs, "\n", "tools/sep", false);
    }
    sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        "tools/prose2",
        false,
    );
    sp(segs, format!("{TOOL_CALL_O}\n"), "tools/ex", false);
    dt(
        segs,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        "tools/ex",
        false,
    );
    sp(segs, TOOL_CALL_C.to_string(), "tools/ex", false);
}

fn render_system(segs: &mut Vec<Segment>, m: &Value, tools_norm: Option<&[Value]>) -> Result<()> {
    sp(segs, format!("{IM_START}system\n"), "sys/role", false);
    let content = m.get("content");
    let mut content_segs: Vec<Segment> = Vec::new();
    render_content(&mut content_segs, content, "sys/content", false)?;
    let has_text = content_segs.iter().any(|s| !s.text.is_empty());
    segs.extend(content_segs);
    if let Some(tools_norm) = tools_norm {
        if has_text {
            sp(segs, "\n\n", "sys/sep", false);
        }
        render_tools_block(segs, tools_norm);
    }
    sp(segs, format!("{IM_END}\n"), "sys/role", false);
    Ok(())
}

fn render_user(segs: &mut Vec<Segment>, m: &Value) -> Result<()> {
    sp(segs, format!("{IM_START}user\n"), "user/role", false);
    render_content(segs, m.get("content"), "user/content", false)?;
    sp(segs, format!("{IM_END}\n"), "user/role", false);
    Ok(())
}

fn render_tool(segs: &mut Vec<Segment>, m: &Value) -> Result<()> {
    sp(segs, format!("{IM_START}tool\n"), "tool/role", false);
    render_content(segs, m.get("content"), "tool/content", false)?;
    sp(segs, format!("\n{IM_END}\n"), "tool/role", false);
    Ok(())
}

fn trim_outer_text_boundaries(content_block: &mut [Segment]) {
    for seg in content_block.iter_mut() {
        if !seg.text.is_empty() {
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_start().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }
    }
    for seg in content_block.iter_mut().rev() {
        if !seg.text.is_empty() {
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_end().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }
    }
}

fn render_assistant(segs: &mut Vec<Segment>, m: &Value, thinking_off: bool) -> Result<()> {
    sp(segs, format!("{IM_START}assistant\n"), "asst/role", false);
    let content = m.get("content");
    let reasoning = m.get("reasoning_content");
    let tool_calls = m
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut content_block: Vec<Segment> = Vec::new();
    render_content(&mut content_block, content, "asst/content", true)?;
    trim_outer_text_boundaries(&mut content_block);

    let reasoning_text = reasoning_to_text(reasoning).trim().to_string();
    sp(segs, THINK_O, "asst/think", false);
    dt(segs, reasoning_text.clone(), "asst/think", true);
    // trainable if not (thinking_off and reasoning empty)
    let think_close_trainable = !(thinking_off && reasoning_text.is_empty());
    sp(segs, THINK_C, "asst/think", think_close_trainable);

    if !content_block.is_empty() {
        segs.extend(content_block);
    }
    for tc in &tool_calls {
        segs.extend(tool_call_segments(tc)?);
    }

    sp(segs, IM_END.to_string(), "asst/role", true);
    sp(segs, "\n".to_string(), "asst/role", false);
    Ok(())
}

fn reasoning_instructions(effort: &str) -> Option<String> {
    match effort {
        "xhigh" | "high" | "low" | "off" => Some(format!("Reasoning effort is set to {effort}.")),
        _ => None,
    }
}

fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<String> {
    let eff = reasoning_effort;
    let valid = ["xhigh", "high", "low", "off"];
    if let Some(e) = eff {
        if !valid.contains(&e) {
            bail!("unsupported reasoning_effort value: {e}");
        }
    }
    if let Some(et) = enable_thinking {
        let _ = et;
    }
    let out = match (enable_thinking, eff) {
        (None, None) => "high",
        (None, Some("off")) => "off",
        (None, Some("low")) => "low",
        (None, Some("high")) => "high",
        (None, Some("xhigh")) => "xhigh",
        (Some(false), None) => "off",
        (Some(false), Some("off")) => "off",
        (Some(false), Some(_)) => bail!("conflict thinking settings"),
        (Some(true), None) => "high",
        (Some(true), Some("off")) => bail!("conflict thinking settings"),
        (Some(true), Some("low")) => "low",
        (Some(true), Some("high")) => "high",
        (Some(true), Some("xhigh")) => "xhigh",
        _ => bail!("conflict thinking settings"),
    };
    Ok(out.to_string())
}

pub fn encode_messages(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: Option<bool>,
) -> Result<Vec<Segment>> {
    let reasoning_effort = normalize_thinking_controls(enable_thinking, reasoning_effort)?;
    let mut msgs: Vec<Value> = messages.to_vec();
    // normalize messages (lightweight)
    for m in msgs.iter_mut() {
        if let Some(obj) = m.as_object_mut() {
            if obj.get("role").and_then(|v| v.as_str()) == Some("developer") {
                obj.insert("role".into(), Value::String("system".into()));
            }
            if obj.get("reasoning_content").is_none() {
                if let Some(r) = obj.get("reasoning").cloned() {
                    obj.insert("reasoning_content".into(), r);
                    obj.remove("reasoning");
                }
            }
        }
    }
    let preserve = preserve_thinking.unwrap_or(true);
    if !preserve {
        let last_user = msgs
            .iter()
            .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
        if let Some(last_user) = last_user {
            for (i, m) in msgs.iter_mut().enumerate() {
                if i < last_user && m.get("role").and_then(|v| v.as_str()) == Some("assistant") {
                    if let Some(obj) = m.as_object_mut() {
                        obj.insert("reasoning_content".into(), Value::Array(vec![]));
                    }
                }
            }
        }
    }

    let mut segs: Vec<Segment> = Vec::new();
    let tools_norm = normalize_tools(tools)?;

    if let Some(instr) = reasoning_instructions(&reasoning_effort) {
        msgs.insert(0, serde_json::json!({"role":"system","content": instr}));
    }
    let mut tools_target: Option<usize> = None;
    if !tools_norm.is_empty() {
        if msgs
            .first()
            .and_then(|m| m.get("role"))
            .and_then(|v| v.as_str())
            == Some("system")
        {
            tools_target = Some(0);
        } else {
            msgs.insert(0, serde_json::json!({"role":"system","content": ""}));
            tools_target = Some(0);
        }
    }

    for (i, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "system" => {
                let tn = if Some(i) == tools_target {
                    Some(tools_norm.as_slice())
                } else {
                    None
                };
                render_system(&mut segs, m, tn)?;
            }
            "user" => render_user(&mut segs, m)?,
            "assistant" => render_assistant(&mut segs, m, reasoning_effort == "off")?,
            "tool" => render_tool(&mut segs, m)?,
            _ => bail!("unsupported message role: {role}"),
        }
    }

    if add_generation_prompt {
        sp(&mut segs, format!("{IM_START}assistant\n"), "gen", false);
        sp(&mut segs, THINK_O.to_string(), "gen", false);
        if reasoning_effort == "off" {
            sp(&mut segs, THINK_C.to_string(), "gen", false);
        }
    }
    Ok(segs)
}
