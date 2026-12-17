use std::path::PathBuf;

use anyhow::{Result, bail};
use serde_json::Value;
use tokenizer::toolcall::{
    AssistantResponse, IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O, ToolCallTokenizer,
    parse_assistant_response_ids,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("..")
}

struct FixtureTokenizer;

impl FixtureTokenizer {
    fn control_id(tag: &str) -> Option<u32> {
        match tag {
            THINK_O => Some(256),
            THINK_C => Some(257),
            TOOL_CALL_O => Some(258),
            TOOL_CALL_C => Some(259),
            IM_END => Some(260),
            _ => None,
        }
    }

    fn control_tag(id: u32) -> Option<&'static str> {
        match id {
            256 => Some(THINK_O),
            257 => Some(THINK_C),
            258 => Some(TOOL_CALL_O),
            259 => Some(TOOL_CALL_C),
            260 => Some(IM_END),
            _ => None,
        }
    }

    fn flush_bytes(bytes: &mut Vec<u8>, output: &mut String) -> Result<()> {
        if !bytes.is_empty() {
            output.push_str(std::str::from_utf8(bytes)?);
            bytes.clear();
        }
        Ok(())
    }
}

impl ToolCallTokenizer for FixtureTokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if allow_special && let Some(id) = Self::control_id(text) {
            return Ok(vec![id]);
        }
        Ok(text.bytes().map(u32::from).collect())
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut output = String::new();
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tag) = Self::control_tag(id) {
                Self::flush_bytes(&mut bytes, &mut output)?;
                output.push_str(tag);
            } else if let Ok(byte) = u8::try_from(id) {
                bytes.push(byte);
            } else {
                bail!("unknown fixture token ID: {id}");
            }
        }
        Self::flush_bytes(&mut bytes, &mut output)?;
        Ok(output)
    }
}

#[test]
#[ignore = "golden corpus compatibility gate; run explicitly with --ignored"]
fn golden_toolcall_parser() {
    let goldens = repo_root().join("docs/tasks/TASK-002-artifacts/goldens/toolcall_parser.json");
    let data: Vec<Value> = serde_json::from_slice(
        &std::fs::read(&goldens)
            .unwrap_or_else(|error| panic!("read {}: {error}", goldens.display())),
    )
    .expect("parse tool-call goldens");
    assert!(data.len() >= 30, "golden corpus has fewer than 30 cases");

    let tokenizer = FixtureTokenizer;
    let mut passed = 0;
    let mut expected_errors = 0;
    for (index, case) in data.iter().enumerate() {
        let name = case["case"].as_str().expect("case name");
        let ids: Vec<u32> = case["ids"]
            .as_array()
            .expect("case IDs")
            .iter()
            .map(|id| u32::try_from(id.as_u64().expect("numeric ID")).expect("u32 ID"))
            .collect();
        let got = parse_assistant_response_ids(&ids, &tokenizer);
        match (case.get("expected"), case.get("error")) {
            (Some(expected), None) => {
                let expected: AssistantResponse = serde_json::from_value(expected.clone())
                    .unwrap_or_else(|error| {
                        panic!("case {index} ({name}) invalid expectation: {error}")
                    });
                let got = got.unwrap_or_else(|error| {
                    panic!("case {index} ({name}) unexpected error: {error:#}")
                });
                assert_eq!(got, expected, "case {index} ({name}) parser mismatch");
            }
            (None, Some(_)) => {
                expected_errors += 1;
                assert!(
                    got.is_err(),
                    "case {index} ({name}) should fail, got {got:?}"
                );
            }
            _ => panic!("case {index} ({name}) must have exactly one of expected/error"),
        }
        passed += 1;
    }
    eprintln!(
        "tool-call goldens passed: {passed}/{} ({expected_errors} expected errors)",
        data.len()
    );
}
