#![cfg(target_os = "macos")]
use std::path::PathBuf;

#[test]
fn hf_config_and_pack_load_smoke() {
    let home = std::env::var("HOME").unwrap();
    let snap = PathBuf::from(format!(
        "{home}/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/2508b2437e382c605eb0fc52b83f5545960f6b4a"
    ));
    if !snap.exists() {
        eprintln!("skip: HF snapshot missing");
        return;
    }

    // 1) config adapter: nested text_config parses
    let cfg =
        model::config::ModelConfig::from_file(snap.join("config.json")).expect("parse HF config");
    let text = cfg.text_config().expect("nested text_config");
    assert_eq!(text.hidden_size, 2048);
    assert_eq!(text.num_hidden_layers, 40);
    assert_eq!(text.num_experts, 256);
    assert_eq!(text.num_experts_per_tok, 8);
    assert!(!text.has_hyper_connections(), "HF model should have no HC");
    assert!(!text.has_ple(), "HF model should have no PLE");
    assert_eq!(text.layer_types.len(), 40);
    eprintln!(
        "config ok: model_type={} layers={} hidden={}",
        text.model_type, text.num_hidden_layers, text.hidden_size
    );

    // 2) loader::Pack opens HF snapshot (name fallback works)
    let pack = loader::Pack::open(&snap).expect("open HF pack");
    let names = pack.tensor_names();
    assert!(
        names.len() > 100,
        "expected many tensors, got {}",
        names.len()
    );
    // HF name fallback: asking for pack-style name should resolve
    let (_f, m) = pack
        .tensor("language_model.model.layers.0.linear_attn.in_proj_qkv.weight")
        .expect("layer0 in_proj_qkv weight via fallback name");
    eprintln!("tensor found: dtype={:?} shape={:?}", m.dtype, m.shape);
    assert_eq!(m.shape, vec![8192, 2048]);

    // 3) BF16 weight readable
    let (file, meta) = pack
        .tensor("model.language_model.layers.0.mlp.gate.weight")
        .expect("gate weight");
    let raw = file
        .view_bytes("model.language_model.layers.0.mlp.gate.weight")
        .expect("read bf16 bytes");
    assert_eq!(meta.dtype, loader::DType::BF16);
    assert_eq!(raw.len(), 256 * 2048 * 2);
    eprintln!("bf16 read ok: {} bytes", raw.len());

    // 4) minimal "generate" smoke: pick argmax of a tiny BF16 matvec on CPU (no full model)
    // Read one row of lm_head-like projection: use embed_tokens row for token 0 as a vector,
    // dot with gate weight first row as a toy score -> deterministic "next token" selection.
    let (ef, _em) = pack
        .tensor("model.language_model.embed_tokens.weight")
        .expect("embed_tokens");
    let emb = ef
        .view_bytes("model.language_model.embed_tokens.weight")
        .expect("embed bytes");
    // BF16 decode first hidden vector
    let mut v = vec![0f32; 2048];
    for i in 0..2048 {
        let b = u16::from_le_bytes([emb[i * 2], emb[i * 2 + 1]]);
        v[i] = f32::from_bits((b as u32) << 16);
    }
    // dot with gate weight rows to produce 256 logits, argmax = "generated token"
    let (gf, _gm) = pack
        .tensor("model.language_model.layers.0.mlp.gate.weight")
        .unwrap();
    let gw = gf
        .view_bytes("model.language_model.layers.0.mlp.gate.weight")
        .unwrap();
    let mut best = (0usize, f32::NEG_INFINITY);
    for r in 0..256usize {
        let mut dot = 0f32;
        for c in 0..2048usize {
            let off = (r * 2048 + c) * 2;
            let b = u16::from_le_bytes([gw[off], gw[off + 1]]);
            let w = f32::from_bits((b as u32) << 16);
            dot += v[c] * w;
        }
        if dot > best.1 {
            best = (r, dot);
        }
    }
    eprintln!("toy generate argmax token={} score={}", best.0, best.1);
    assert!(best.1.is_finite());

    eprintln!("HF load smoke PASS");
}
