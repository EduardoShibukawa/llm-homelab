use std::path::PathBuf;
use anyhow::{Context, Result, bail};
use serde_json::Value;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut hf = None;
    let mut out = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--hf" => hf = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            _ if hf.is_none() => hf = Some(PathBuf::from(a)),
            _ if out.is_none() => out = Some(PathBuf::from(a)),
            _ => {}
        }
    }
    let hf = hf.context("usage: hf2pack --hf <hf_dir> --out <pack_dir>")?;
    let out = out.context("usage: hf2pack --hf <hf_dir> --out <pack_dir>")?;
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(hf.join("config.json")).context("read config.json")?)?;
    std::fs::create_dir_all(&out)?;
    let model_id = cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("qwen4");
    let profile = serde_json::json!({
        "schema_version": 1,
        "model_id": model_id,
        "pack_format": "hf-import",
        "mtp_depth_default": cfg.get("num_nextn_predict_layers").and_then(|v| v.as_u64()),
        "source": "hf",
    });
    std::fs::write(out.join("model_profile.json"), serde_json::to_string_pretty(&profile)? + "\n")?;
    println!("ok: wrote {}", out.join("model_profile.json").display());
    println!("note: tensor import/quant not implemented yet (see ARQ9b-mapping.md)");
    Ok(())
}
