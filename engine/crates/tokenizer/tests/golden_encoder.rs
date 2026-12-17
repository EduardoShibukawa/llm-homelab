use serde_json::Value;
use std::path::PathBuf;
use tokenizer::Tokenizer;
use tokenizer::chat::encode_messages;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("..")
}

#[test]
#[ignore = "requires the real QWEN4 pack"]
fn golden_encoder_ids() {
    let pack = std::env::var("QWEN4_PACK").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
    });
    let pack = PathBuf::from(pack);
    if !pack.exists() {
        eprintln!("skip: pack not found");
        return;
    }
    let root = repo_root();
    let manifest = root.join("docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json");
    let goldens = root.join("docs/tasks/TASK-002-artifacts/goldens/encoder_goldens.json");
    let tok = Tokenizer::from_manifest(&pack, &manifest).expect("load tokenizer");

    let data: Vec<Value> = serde_json::from_slice(&std::fs::read(&goldens).unwrap()).unwrap();
    let mut ok = 0;
    for (i, case) in data.iter().enumerate() {
        if case.get("error").is_some() {
            eprintln!("skip error case {}", case["case"].as_str().unwrap_or("?"));
            continue;
        }
        let messages: Vec<Value> = case["messages"].as_array().unwrap().clone();
        let kwargs = case["kwargs"].as_object().unwrap();
        let add_generation_prompt = kwargs
            .get("add_generation_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let enable_thinking = kwargs.get("enable_thinking").and_then(|v| v.as_bool());
        let reasoning_effort = kwargs.get("reasoning_effort").and_then(|v| v.as_str());
        let preserve_thinking = kwargs.get("preserve_thinking").and_then(|v| v.as_bool());
        let tools: Option<Vec<Value>> = match kwargs.get("tools").and_then(|v| v.as_str()) {
            Some("TOOLS") => {
                // reconstruct tools from case: we know the fixture uses get_weather
                Some(vec![serde_json::json!({
                    "type":"function",
                    "function":{
                        "name":"get_weather",
                        "description":"Get weather",
                        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
                    }
                })])
            }
            Some("TOOLS2") => {
                // two tools: get_weather and get_time
                Some(vec![
                    serde_json::json!({
                        "type":"function",
                        "function":{
                            "name":"get_weather",
                            "description":"Get weather",
                            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
                        }
                    }),
                    serde_json::json!({
                        "type":"function",
                        "function":{
                            "name":"get_time",
                            "description":"Get time",
                            "parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}
                        }
                    }),
                ])
            }
            _ => None,
        };

        let segs = encode_messages(
            &messages,
            tools.as_deref(),
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
        )
        .unwrap_or_else(|e| panic!("case {i} encode_messages error: {e}"));

        let mut got: Vec<u32> = Vec::new();
        for seg in &segs {
            let ids = tok
                .encode(&seg.text, seg.allow_special)
                .unwrap_or_else(|e| panic!("case {i} tokenize error: {e}"));
            got.extend(ids);
        }
        let expected: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            got,
            expected,
            "case {i} {}",
            case["case"].as_str().unwrap_or("?")
        );
        ok += 1;
    }
    eprintln!("encoder goldens passed: {ok}/{}", data.len());
}
