use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::model40::Qwen4Model;
use model::oracle64::model::{Oracle64Model, LAYERS, VOCAB};
use model::precision::Precision;

fn root() -> Result<PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?)
}
fn home() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME is required")
}
fn pack_path() -> PathBuf {
    std::env::var_os("LLMH_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            home()
                .expect("HOME")
                .join(".cache/llm-homelab/pack-aligned")
        })
}
fn dumps_path() -> PathBuf {
    std::env::var_os("LLMH_DUMPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().expect("HOME").join(".cache/llm-homelab/dumps/v2"))
}
fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path)?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{}: invalid id shape {shape:?}",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).context("id does not fit u32"))
        .collect()
}
fn read_logits(path: &Path, rows: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path)?;
    ensure!(
        values.len() == rows * VOCAB && (shape == [VOCAB] || shape == [rows, VOCAB]),
        "{}: shape {shape:?}, expected [{rows}, {VOCAB}]",
        path.display()
    );
    Ok(values)
}
fn write_npy_f64(path: &Path, values: &[f64], rows: usize) -> Result<()> {
    ensure!(
        values.len() == rows * VOCAB,
        "oracle output length does not match shape"
    );
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut header =
        format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({rows}, {VOCAB}), }}");
    let padding = (16 - (10 + header.len() + 1) % 16) % 16;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    let mut file = File::create(path)?;
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header.len() as u16).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}
fn logsumexp(row: &[f64]) -> f64 {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + row.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
}
fn kl(oracle: &[f64], candidate: &[f32]) -> f64 {
    let reference: Vec<f64> = oracle.to_vec();
    let candidate: Vec<f64> = candidate.iter().map(|&x| x as f64).collect();
    let log_z_ref = logsumexp(&reference);
    let log_z_candidate = logsumexp(&candidate);
    reference
        .iter()
        .zip(&candidate)
        .map(|(&r, &c)| {
            let log_p = r - log_z_ref;
            let log_q = c - log_z_candidate;
            log_p.exp() * (log_p - log_q)
        })
        .sum()
}
fn top1_f64(row: &[f64]) -> usize {
    let mut best = 0;
    for index in 1..row.len() {
        if row[index].total_cmp(&row[best]).is_gt() {
            best = index;
        }
    }
    best
}
fn top1_f32(row: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..row.len() {
        if row[index].total_cmp(&row[best]).is_gt() {
            best = index;
        }
    }
    best
}
fn compare(oracle: &[f64], candidate: &[f32], rows: usize) -> Result<serde_json::Value> {
    ensure!(
        oracle.len() == rows * VOCAB && candidate.len() == rows * VOCAB,
        "comparison shape mismatch"
    );
    let mut total_kl = 0.0;
    let mut matches = 0;
    let mut oracle_ids = Vec::with_capacity(rows);
    let mut candidate_ids = Vec::with_capacity(rows);
    let mut per_position = Vec::with_capacity(rows);
    for position in 0..rows {
        let start = position * VOCAB;
        let o = &oracle[start..start + VOCAB];
        let c = &candidate[start..start + VOCAB];
        ensure!(
            o.iter().all(|x| x.is_finite()) && c.iter().all(|x| x.is_finite()),
            "non-finite logits at position {position}"
        );
        let value = kl(o, c);
        ensure!(
            value.is_finite() && value >= -1e-12,
            "invalid KL {value} at {position}"
        );
        total_kl += value;
        let oi = top1_f64(o);
        let ci = top1_f32(c);
        matches += usize::from(oi == ci);
        oracle_ids.push(oi);
        candidate_ids.push(ci);
        per_position.push(serde_json::json!({"position": position, "kl": value,
            "oracle_top1": oi, "candidate_top1": ci, "top1_match": oi == ci}));
    }
    Ok(serde_json::json!({
        "kl_oracle": total_kl / rows as f64,
        "top1_matches": matches, "positions": rows,
        "top1_accuracy_vs_oracle": matches as f64 / rows as f64,
        "oracle_top1_ids": oracle_ids, "candidate_top1_ids": candidate_ids,
        "per_position": per_position,
    }))
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn s9_oracle64_logits_and_metrics() -> Result<()> {
    let selected = std::env::var("LLMH_S9_PROMPTS").unwrap_or_else(|_| "P1,P2,P3".into());
    let prompts: Vec<&str> = selected.split(',').filter(|p| !p.is_empty()).collect();
    ensure!(
        prompts.iter().all(|p| ["P1", "P2", "P3"].contains(p)),
        "invalid prompt selection"
    );
    let root = root()?;
    let dumps = dumps_path();
    let cache = home()?.join(".cache/llm-homelab/oracle64");
    std::fs::create_dir_all(&cache)?;
    let output = root.join("docs/tasks/TASK-002-artifacts/dumps/v2/compare_S9.json");
    let started = Instant::now();
    let mut oracle = Oracle64Model::open(pack_path())?;
    let mut f32_model = Qwen4Model::open_with_precision(pack_path(), Precision::F32)?;
    let mut bf16_model = Qwen4Model::open_with_precision(pack_path(), Precision::Bf16Emu)?;
    let mut document = serde_json::json!({
        "slice": "S9", "oracle": "independent sequential f64 forward",
        "num_layers": LAYERS, "vocab": VOCAB,
        "weight_policy": "scale*q+bias in f64, on-the-fly per output row; no BF16 rounding",
        "metric_policy": "mean KL(oracle||candidate) and top-1 over all positions",
        "pack": pack_path(), "prompts": {}, "pass": false,
    });
    for prompt in prompts {
        let ids = read_ids(&dumps.join(prompt).join("ids.npy"))?;
        let mlx = read_logits(
            &dumps.join(prompt).join("global_prefill_logits.npy"),
            ids.len(),
        )?;
        eprintln!("S9 {prompt}: running f64 oracle over {} tokens", ids.len());
        let oracle_started = Instant::now();
        let oracle_logits = oracle.prefill(&ids)?;
        let oracle_seconds = oracle_started.elapsed().as_secs_f64();
        let oracle_path = cache.join(format!("{prompt}_logits.npy"));
        write_npy_f64(&oracle_path, &oracle_logits, ids.len())?;
        let f32_started = Instant::now();
        let f32_logits = f32_model.prefill(&ids)?;
        let f32_seconds = f32_started.elapsed().as_secs_f64();
        let bf16_started = Instant::now();
        let bf16_logits = bf16_model.prefill(&ids)?;
        let bf16_seconds = bf16_started.elapsed().as_secs_f64();
        let f32_metrics = compare(&oracle_logits, &f32_logits, ids.len())?;
        let bf16_metrics = compare(&oracle_logits, &bf16_logits, ids.len())?;
        let mlx_metrics = compare(&oracle_logits, &mlx, ids.len())?;
        let f32_kl = f32_metrics["kl_oracle"].as_f64().context("F32 KL")?;
        let bf16_kl = bf16_metrics["kl_oracle"].as_f64().context("Bf16Emu KL")?;
        let mlx_kl = mlx_metrics["kl_oracle"].as_f64().context("MLX KL")?;
        document["prompts"][prompt] = serde_json::json!({
            "tokens": ids.len(), "oracle_logits": oracle_path,
            "oracle_seconds": oracle_seconds, "engine_f32_seconds": f32_seconds,
            "engine_bf16emu_seconds": bf16_seconds,
            "kl_oracle_engine_f32": f32_kl, "kl_oracle_engine_bf16emu": bf16_kl,
            "kl_oracle_mlx": mlx_kl, "engine_f32_not_worse_than_mlx": f32_kl <= mlx_kl,
            "engine_f32": f32_metrics, "engine_bf16emu": bf16_metrics, "mlx": mlx_metrics,
        });
        document["elapsed_seconds"] = serde_json::json!(started.elapsed().as_secs_f64());
        std::fs::write(&output, serde_json::to_vec_pretty(&document)?)?;
        println!(
            "{}",
            serde_json::json!({"test": format!("S9.{prompt}"),
            "tokens": ids.len(), "kl_oracle_engine_f32": f32_kl,
            "kl_oracle_engine_bf16emu": bf16_kl, "kl_oracle_mlx": mlx_kl,
            "engine_f32_top1": document["prompts"][prompt]["engine_f32"]["top1_accuracy_vs_oracle"],
            "engine_bf16emu_top1": document["prompts"][prompt]["engine_bf16emu"]["top1_accuracy_vs_oracle"],
            "mlx_top1": document["prompts"][prompt]["mlx"]["top1_accuracy_vs_oracle"],
            "oracle_seconds": oracle_seconds, "output": output})
        );
    }
    document["pass"] = serde_json::Value::Bool(true);
    document["elapsed_seconds"] = serde_json::json!(started.elapsed().as_secs_f64());
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)?;
    Ok(())
}
