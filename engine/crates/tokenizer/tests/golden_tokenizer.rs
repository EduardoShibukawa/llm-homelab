use std::path::PathBuf;
use tokenizer::Tokenizer;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("..")
}

#[test]
#[ignore = "requires the real QWEN4 pack"]
fn golden_tokenizer_encode_decode() {
    let pack = std::env::var("QWEN4_PACK").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
    });
    let pack = PathBuf::from(pack);
    if !pack.exists() {
        eprintln!("skip: pack not found at {}", pack.display());
        return;
    }
    let root = repo_root();
    let manifest = root.join("docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json");
    let goldens = root.join("docs/tasks/TASK-002-artifacts/goldens/tokenizer_goldens.json");
    let tok = Tokenizer::from_manifest(&pack, &manifest).expect("load tokenizer");

    let data: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(&goldens).unwrap()).unwrap();
    let mut ok = 0;
    for (i, case) in data.iter().enumerate() {
        let text = case["text"].as_str().unwrap();
        let expected: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = tok
            .encode(text, true)
            .unwrap_or_else(|e| panic!("case {i} encode error: {e}"));
        assert_eq!(got, expected, "case {i} text={:?}", text);
        let decoded = tok.decode(&got).unwrap();
        let expected_decoded = case["decoded"].as_str().unwrap();
        assert_eq!(
            decoded, expected_decoded,
            "case {i} decode mismatch text={:?}",
            text
        );
        ok += 1;
    }
    eprintln!("tokenizer goldens passed: {ok}/{}", data.len());
}
