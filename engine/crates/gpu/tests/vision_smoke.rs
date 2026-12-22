#![cfg(target_os = "macos")]
use anyhow::{Context, Result};
use gpu::metal_engine::MetalEngine;
use model::engine_api::LmEngine;
use model::vision::{VisionConfig, VisionEncoder};

#[test]
#[ignore]
fn qwen4_vision_smoke() -> Result<()> {
    let pack = std::path::PathBuf::from(
        std::env::var("SMOKE_PACK").unwrap_or_else(|_| "/tmp/qwen4-q4pack".into()),
    );
    let hf_dir = std::path::PathBuf::from(std::env::var("HF_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap();
        format!("{home}/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8")
    }));
    let prompt_path = std::path::PathBuf::from(
        std::env::var("PROMPT_JSON").unwrap_or_else(|_| "/tmp/vision_prompt.json".into()),
    );
    let img_path = std::path::PathBuf::from(
        std::env::var("IMG_RAW").unwrap_or_else(|_| "/tmp/test_img_224x224.rgbf32".into()),
    );

    let prompt: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&prompt_path)?)?;
    let ids: Vec<u32> = prompt["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let image_token_id = prompt["image_token_id"].as_u64().unwrap() as u32;

    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(hf_dir.join("config.json"))?)?;
    let vcfg = VisionConfig::from_json(&cfg_json["vision_config"])?;
    eprintln!("vision cfg: {:?}", vcfg);

    let encoder = VisionEncoder::load(&hf_dir, &vcfg).context("load vision encoder")?;
    let img_bytes = std::fs::read(&img_path)?;
    let img: Vec<f32> = img_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let h = 224usize;
    let w = 224usize;
    let embeds = encoder
        .encode_image_rgb(&img, h, w)
        .context("encode image")?;
    eprintln!(
        "vision embeds: {} floats ({} tokens x {})",
        embeds.len(),
        embeds.len() / vcfg.out_hidden_size,
        vcfg.out_hidden_size
    );

    let mut engine = MetalEngine::open(&pack).context("open engine")?;
    eprintln!("engine opened");
    let logits = engine
        .prefill_vision(&ids, image_token_id, &embeds)
        .context("prefill_vision")?;
    let mut v: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("top5: {:?}", &v[..5]);
    let mut next = v[0].0 as u32;
    let mut out = vec![next];
    for _ in 0..32 {
        let logits = engine.decode(next)?;
        next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        out.push(next);
        if next == 248046 {
            break;
        } // <|im_end|> heuristic
    }
    eprintln!("generated ids: {:?}", out);
    Ok(())
}
