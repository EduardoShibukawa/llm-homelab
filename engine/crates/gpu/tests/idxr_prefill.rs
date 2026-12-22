//! IDXr — prefill experimental fora do bit a bit (bf16 no MoE, scan GDN,
//! chunk 2048): sondas de memória.
//!
//! `idxr_mem_probe`: prefill em lote de `LLMH_IDXR_PROMPTS` (padrão
//! `prefill_32k`) e `/usr/bin/footprint -p <self>` por categoria no fim (o
//! mesmo número do protocolo V16a), para explicar o pico do chunk 1024.
//!
//! ```text
//! LLMH_PREFILL_CHUNK=1024 LLMH_KV_CAP=32768 lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu \
//!     --test idxr_prefill idxr_mem_probe -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(target_os = "macos")]
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::metal_engine::MetalEngine;

const THINK_OPEN_ID: u32 = 248_068;
const THINK_CLOSE_ID: u32 = 248_069;
const IM_START_ID: u32 = 248_045;
const IM_END_ID: u32 = 248_046;

fn set_env(key: &str, value: &str) {
    // SAFETY: testes rodam com --test-threads=1; ninguém lê o ambiente em paralelo.
    unsafe { std::env::set_var(key, value) };
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Result<u8> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => anyhow::bail!("invalid base64 byte {b}"),
        }
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    ensure!(bytes.len() % 4 == 0, "base64 length must be multiple of 4");
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn load_tiktoken_ranks(path: &Path) -> Result<HashMap<Vec<u8>, u32>> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut ranks = HashMap::with_capacity(250_000);
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let b64 = parts.next().context("missing token in tiktoken.model")?;
        let rank: u32 = parts
            .next()
            .context("missing rank in tiktoken.model")?
            .parse()?;
        ranks.insert(decode_base64(b64)?, rank);
    }
    Ok(ranks)
}

fn split_ascii_pieces(text: &str) -> Vec<&[u8]> {
    let b = text.as_bytes();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    let is_letter = |c: u8| c.is_ascii_alphabetic();
    let is_digit = |c: u8| c.is_ascii_digit();
    let is_nl = |c: u8| c == b'\r' || c == b'\n';
    while i < b.len() {
        if b[i] == b'\'' && i + 1 < b.len() {
            let rem = &b[i + 1..];
            let m = if rem.len() >= 2
                && (rem[..2].eq_ignore_ascii_case(b"re")
                    || rem[..2].eq_ignore_ascii_case(b"ve")
                    || rem[..2].eq_ignore_ascii_case(b"ll"))
            {
                Some(3)
            } else if matches!(rem[0].to_ascii_lowercase(), b's' | b't' | b'm' | b'd') {
                Some(2)
            } else {
                None
            };
            if let Some(len) = m {
                pieces.push(&b[i..i + len]);
                i += len;
                continue;
            }
        }
        if is_letter(b[i]) {
            let start = i;
            while i < b.len() && is_letter(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if !is_nl(b[i]) && !is_digit(b[i]) && i + 1 < b.len() && is_letter(b[i + 1]) {
            let start = i;
            i += 1;
            while i < b.len() && is_letter(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if is_digit(b[i]) {
            pieces.push(&b[i..i + 1]);
            i += 1;
            continue;
        }
        if b[i] == b' '
            && i + 1 < b.len()
            && !b[i + 1].is_ascii_whitespace()
            && !is_letter(b[i + 1])
            && !is_digit(b[i + 1])
        {
            let start = i;
            i += 1;
            while i < b.len() && !b[i].is_ascii_whitespace() && !is_letter(b[i]) && !is_digit(b[i])
            {
                i += 1;
            }
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if !b[i].is_ascii_whitespace() {
            let start = i;
            while i < b.len() && !b[i].is_ascii_whitespace() && !is_letter(b[i]) && !is_digit(b[i])
            {
                i += 1;
            }
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_whitespace() && !is_nl(b[i]) {
            i += 1;
        }
        if i < b.len() && is_nl(b[i]) {
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if i < b.len() && i - start > 1 {
            i -= 1;
        }
        pieces.push(&b[start..i]);
    }
    pieces
}

fn bpe_encode_piece(piece: &[u8], ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    if let Some(&rank) = ranks.get(piece) {
        return Ok(vec![rank]);
    }
    let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
    while parts.len() > 1 {
        let mut best_rank = u32::MAX;
        let mut best_idx = usize::MAX;
        for i in 0..parts.len() - 1 {
            let merged = &piece[parts[i].0..parts[i + 1].1];
            if let Some(&r) = ranks.get(merged)
                && r < best_rank
            {
                best_rank = r;
                best_idx = i;
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        parts[best_idx].1 = parts[best_idx + 1].1;
        parts.remove(best_idx + 1);
    }
    parts
        .into_iter()
        .map(|(s, e)| {
            ranks
                .get(&piece[s..e])
                .copied()
                .with_context(|| format!("missing BPE token for {:?}", &piece[s..e]))
        })
        .collect()
}

fn encode_text(text: &str, ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for piece in split_ascii_pieces(text) {
        ids.extend(bpe_encode_piece(piece, ranks)?);
    }
    Ok(ids)
}

/// Encode a single user prompt with Qwen4's exact chat template matching

fn encode_qwen4_chat_prompt(
    user_text: &str,
    effort: &str,
    ranks: &HashMap<Vec<u8>, u32>,
) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    ids.push(IM_START_ID);
    ids.extend(encode_text("system\n", ranks)?);
    ids.extend(encode_text(
        &format!("Reasoning effort is set to {effort}."),
        ranks,
    )?);
    ids.push(IM_END_ID);
    ids.extend(encode_text("\n", ranks)?);
    ids.push(IM_START_ID);
    ids.extend(encode_text("user\n", ranks)?);
    ids.extend(encode_text(user_text, ranks)?);
    ids.push(IM_END_ID);
    ids.extend(encode_text("\n", ranks)?);
    ids.push(IM_START_ID);
    ids.extend(encode_text("assistant\n", ranks)?);
    ids.push(THINK_OPEN_ID);
    if effort == "off" {
        ids.push(THINK_CLOSE_ID);
    }
    Ok(ids)
}

fn load_prompt(name: &str, ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    let text =
        fs::read_to_string(repo_root().join(format!("bench/decode_bench/prompts/{name}.txt")))
            .with_context(|| format!("prompt {name}"))?;
    encode_qwen4_chat_prompt(text.trim_end(), "off", ranks)
}

fn fnv(hash: &mut u64, values: &[f32]) {
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            *hash ^= u64::from(b);
            *hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
}

/// Impressão digital de tudo o que o prefill deixa: logits, hidden final,
/// estado GDN/KV de cada camada e cache do indexer.

fn fingerprint(engine: &MetalEngine, logits: &[f32]) -> (u64, u64) {
    let mut h_logits = 0xcbf2_9ce4_8422_2325u64;
    fnv(&mut h_logits, logits);
    let mut h = h_logits;
    fnv(&mut h, &engine.v12_last_hidden());
    for snap in engine.v12_state_snapshot() {
        for t in &snap.tensors {
            fnv(&mut h, t);
        }
    }
    for (layer, tokens, blocks, raw, pooled) in engine.idxm_indexer_snapshot() {
        h ^= (layer as u64) << 32 | (tokens as u64) << 8 | blocks as u64;
        fnv(&mut h, &raw);
        fnv(&mut h, &pooled);
    }
    (h_logits, h)
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxr_mem_probe() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let names: Vec<String> = std::env::var("LLMH_IDXR_PROMPTS")
        .unwrap_or_else(|_| "prefill_32k".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = MetalEngine::open(&pack)?;
    let footprint = |tag: &str| {
        let out = std::process::Command::new("/usr/bin/footprint")
            .args(["-p", &std::process::id().to_string()])
            .output();
        match out {
            Ok(o) => println!(
                "IDXr footprint [{tag}]\n{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            ),
            Err(e) => println!("IDXr footprint [{tag}] erro: {e}"),
        }
    };
    footprint("open");
    // Amostra no meio do prefill (`LLMH_IDXR_FP_AT` = segundos depois do início).
    if let Some(at) = std::env::var("LLMH_IDXR_FP_AT")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs_f64(at));
            let out = std::process::Command::new("/usr/bin/footprint")
                .args(["-p", &std::process::id().to_string()])
                .output();
            if let Ok(o) = out {
                println!(
                    "IDXr footprint [t={at}s]\n{}",
                    String::from_utf8_lossy(&o.stdout)
                );
            }
        });
    }
    for name in &names {
        let ids = load_prompt(name, &ranks)?;
        let started = Instant::now();
        let (logits, _) = engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
        println!(
            "IDXr mem prompt={name} tokens={} chunk={} wall={:.3}s fp={:?}",
            ids.len(),
            gpu::prefill::prefill_chunk(),
            started.elapsed().as_secs_f64(),
            fingerprint(&engine, &logits)
        );
        footprint(name);
    }
    Ok(())
}

/// Tokens de prompt para a comparação com o oráculo f64: os primeiros
/// `LLMH_IDXR_ORACLE_TOKENS` (padrão 2048, o teto do `Oracle64Model`) de
/// `LLMH_IDXR_ORACLE_PROMPT` (padrão `prefill_8k`). Com 2048 tokens o chunk
/// 1024 faz 1024 + 1024 e o chunk 2048 faz um chunk só.
fn oracle_ids() -> Result<(String, Vec<u32>)> {
    let name = std::env::var("LLMH_IDXR_ORACLE_PROMPT").unwrap_or_else(|_| "prefill_8k".into());
    let n: usize = std::env::var("LLMH_IDXR_ORACLE_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let ids = load_prompt(&name, &ranks)?;
    ensure!(ids.len() >= n, "{name}: {} < {n} tokens", ids.len());
    Ok((name, ids[..n].to_vec()))
}

fn oracle_file(name: &str, n: usize) -> PathBuf {
    let dir = std::env::var("LLMH_IDXR_ORACLE_DIR").unwrap_or_else(|_| "/tmp/idxr/oracle".into());
    PathBuf::from(dir).join(format!("{name}_{n}_last.f64"))
}

/// Oráculo f64 (`model::oracle64`, CPU, sem GPU nem lock): logits do último
/// token do prefixo, gravados em `LLMH_IDXR_ORACLE_DIR`.
#[test]
#[ignore = "CPU f64 oracle over 2048 tokens (~15 min); needs the aligned pack"]
fn idxr_oracle_compute() -> Result<()> {
    let (name, ids) = oracle_ids()?;
    let mut oracle = model::oracle64::model::Oracle64Model::open(pack_path()?)?;
    let started = Instant::now();
    let logits = oracle.prefill(&ids)?;
    let vocab = model::oracle64::model::VOCAB;
    let last = &logits[(ids.len() - 1) * vocab..ids.len() * vocab];
    let path = oracle_file(&name, ids.len());
    fs::create_dir_all(path.parent().unwrap())?;
    let bytes: Vec<u8> = last.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&path, bytes)?;
    println!(
        "IDXr oracle prompt={name} tokens={} seconds={:.1} -> {}",
        ids.len(),
        started.elapsed().as_secs_f64(),
        path.display()
    );
    Ok(())
}

/// GPU (prefill em lote com o chunk e as flags do processo) contra o oráculo
/// f64: rel_l2, max_abs e top-1 dos logits do último token.
#[test]
#[ignore = "requires the aligned pack, Metal GPU, pack lock and idxr_oracle_compute"]
fn idxr_oracle_compare() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let (name, ids) = oracle_ids()?;
    let path = oracle_file(&name, ids.len());
    let raw = fs::read(&path)
        .with_context(|| format!("rode idxr_oracle_compute antes ({})", path.display()))?;
    let oracle: Vec<f64> = raw
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut engine = MetalEngine::open(&pack_path()?)?;
    let (logits, _) = engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
    ensure!(
        logits.len() == oracle.len(),
        "vocab {} != {}",
        logits.len(),
        oracle.len()
    );
    let (mut num, mut den, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
    for (&g, &o) in logits.iter().zip(&oracle) {
        let d = g as f64 - o;
        num += d * d;
        den += o * o;
        max_abs = max_abs.max(d.abs());
    }
    let argmax = |v: &dyn Fn(usize) -> f64| {
        (0..oracle.len())
            .max_by(|&a, &b| v(a).partial_cmp(&v(b)).unwrap())
            .unwrap()
    };
    let top_gpu = argmax(&|i| logits[i] as f64);
    let top_oracle = argmax(&|i| oracle[i]);
    let row = serde_json::json!({
        "prompt": name,
        "tokens": ids.len(),
        "chunk": gpu::prefill::prefill_chunk(),
        "idxr_moe_bf16": std::env::var("LLMH_IDXR_MOE_BF16").ok(),
        "idxr_gdn_scan": std::env::var("LLMH_IDXR_GDN_SCAN").ok(),
        "rel_l2_vs_f64": (num / den).sqrt(),
        "max_abs_vs_f64": max_abs,
        "top1_gpu": top_gpu,
        "top1_f64": top_oracle,
        "fingerprint": format!("{:?}", fingerprint(&engine, &logits)),
    });
    println!("IDXr oracle compare {row}");
    if let Ok(out) = std::env::var("LLMH_IDXR_OUT") {
        fs::write(out, serde_json::to_string_pretty(&row)?)?;
    }
    Ok(())
}

fn bf16_ulp(v: f64) -> f64 {
    let a = v.abs().max(f64::MIN_POSITIVE);
    2f64.powi(a.log2().floor() as i32 - 7)
}

/// Teacher-forced por camada contra o oráculo f64, sobre a trajetória do
/// próprio oráculo: a entrada da camada `l` é a saída f64 da camada `l - 1`
/// (embedding na camada 0), convertida para f32. A GPU roda a camada inteira
/// (`gpu::prefill::idxr_layer_chunked`) em quatro braços: chunk 1024 e 2048,
/// cada um com as flags IDXr de kernel (`MOE_BF16`, `GDN_SCAN`) desligadas e
/// ligadas. Métricas por camada: rel_l2 e erro médio em ULP bf16 contra o f64.
/// `LLMH_IDXR_TF_TOKENS` (padrão 2048), `LLMH_IDXR_TF_LAYERS` (padrão 0..40),
/// `LLMH_IDXR_OUT` (JSON).
#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock; f64 oracle on CPU (~15 min)"]
fn idxr_layer_teacher_forced() -> Result<()> {
    use model::oracle64::{dequant::Linear64, gdn, hc, moe, ple, qsa};
    let n: usize = std::env::var("LLMH_IDXR_TF_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let max_layer: usize = std::env::var("LLMH_IDXR_TF_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    set_env("LLMH_IDXR_OUT_UNUSED", "1");
    let (name, ids) = {
        set_env("LLMH_IDXR_ORACLE_TOKENS", &n.to_string());
        oracle_ids()?
    };
    let pack_dir = pack_path()?;
    let cpu_pack = loader::Pack::open(&pack_dir)?;
    let ctx = backend::MetalContext::new()?;
    let gpu_pack = gpu::pack::GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = gpu::metal_engine::pipeline_cache(&ctx)?;
    const FLAT: usize = 8192;
    const HIDDEN: usize = 2048;
    let embed = Linear64::new(&cpu_pack, "language_model.model.embed_tokens", 64)?;
    let mut x: Vec<f64> = Vec::with_capacity(n * FLAT);
    for &id in &ids {
        let e = embed.row(id as usize)?;
        for _ in 0..4 {
            x.extend_from_slice(&e);
        }
    }
    ensure!(x.len() == n * FLAT && HIDDEN * 4 == FLAT, "embedding");
    let arms: [(&str, usize, bool); 4] = [
        ("c1024", 1024, false),
        ("c1024_l12", 1024, true),
        ("c2048", 2048, false),
        ("c2048_l12", 2048, true),
    ];
    let mut layers_out = Vec::new();
    for layer in 0..max_layer {
        let started = Instant::now();
        // Oráculo f64 (mesma composição do `Layer64::forward`).
        let has_ple = gpu_pack
            .tensor(&format!(
                "language_model.model.layers.{layer}.ple.key_proj.weight"
            ))
            .is_some();
        let is_qsa = gpu_pack
            .tensor(&format!(
                "language_model.model.layers.{layer}.self_attn.q_proj.weight"
            ))
            .is_some();
        let attn_hc = hc::Hc64::load(&cpu_pack, layer, "attn")?;
        let mlp_hc = hc::Hc64::load(&cpu_pack, layer, "mlp")?;
        let moe64 = moe::Moe64::load(&cpu_pack, layer)?;
        let ple64 = if has_ple {
            Some(ple::Ple64::load(&cpu_pack, layer)?)
        } else {
            None
        };
        let mut ple_state = ple::PleState64::default();
        let gdn64 = if is_qsa {
            None
        } else {
            Some(gdn::Gdn64::load(&cpu_pack, layer)?)
        };
        let qsa64 = if is_qsa {
            Some(qsa::Qsa64::load(&cpu_pack, layer)?)
        } else {
            None
        };
        let mut gdn_state = gdn::GdnState64::default();
        let mut qsa_state = qsa::QsaState64::default();
        let mut y: Vec<f64> = Vec::with_capacity(n * FLAT);
        for (r, &id) in ids.iter().enumerate() {
            let mut hyper = x[r * FLAT..(r + 1) * FLAT].to_vec();
            if let Some(p) = &ple64 {
                let upd = p.forward(&hyper, id, &mut ple_state)?;
                for (h, u) in hyper.iter_mut().zip(upd) {
                    *h += u;
                }
            }
            let (mixed, inject) = attn_hc.read(&hyper)?;
            let block = match (&gdn64, &qsa64) {
                (Some(g), _) => g.forward(&mixed, &mut gdn_state)?,
                (_, Some(q)) => q.forward(&mixed, &mut qsa_state)?,
                _ => unreachable!(),
            };
            hyper = hc::write(&hyper, &block, &inject)?;
            let (mixed, inject) = mlp_hc.read(&hyper)?;
            let block = moe64.forward(&mixed)?;
            y.extend(hc::write(&hyper, &block, &inject)?);
        }
        let oracle_s = started.elapsed().as_secs_f64();
        let input32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut row = serde_json::json!({"layer": layer, "qsa": is_qsa, "ple": has_ple, "oracle_s": oracle_s});
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for (arm, chunk, flags) in arms {
            set_env("LLMH_IDXR_MOE_BF16", if flags { "1" } else { "0" });
            set_env("LLMH_IDXR_GDN_SCAN", if flags { "1" } else { "0" });
            let g = gpu::prefill::idxr_layer_chunked(
                &ctx, &pipelines, &cpu_pack, &gpu_pack, layer, &input32, &ids, chunk,
            )?;
            let (mut num, mut den, mut ulp_sum) = (0.0f64, 0.0f64, 0.0f64);
            for (&gv, &ov) in g.iter().zip(&y) {
                let d = gv as f64 - ov;
                num += d * d;
                den += ov * ov;
                ulp_sum += d.abs() / bf16_ulp(ov);
            }
            row[format!("{arm}_rel_l2")] = serde_json::json!((num / den).sqrt());
            row[format!("{arm}_mean_ulp")] = serde_json::json!(ulp_sum / y.len() as f64);
            outs.push(g);
        }
        row["l12_bit_identical_1024"] = serde_json::json!(outs[0] == outs[1]);
        row["l12_bit_identical_2048"] = serde_json::json!(outs[2] == outs[3]);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (a, b) in outs[0].iter().zip(&outs[2]) {
            num += ((a - b) as f64).powi(2);
            den += (*a as f64).powi(2);
        }
        row["c2048_vs_c1024_rel_l2"] = serde_json::json!((num / den).sqrt());
        println!("IDXr tf {row}");
        layers_out.push(row);
        x = y;
    }
    set_env("LLMH_IDXR_MOE_BF16", "0");
    set_env("LLMH_IDXR_GDN_SCAN", "0");
    let farther: Vec<usize> = layers_out
        .iter()
        .filter(|r| r["c2048_rel_l2"].as_f64() > r["c1024_rel_l2"].as_f64())
        .map(|r| r["layer"].as_u64().unwrap() as usize)
        .collect();
    println!(
        "IDXr tf prompt={name} tokens={n} layers={} c2048_farther_than_c1024={farther:?}",
        layers_out.len()
    );
    if let Ok(out) = std::env::var("LLMH_IDXR_OUT") {
        fs::write(
            out,
            serde_json::to_string_pretty(&serde_json::json!({
            "test": "IDXr.layer_teacher_forced", "prompt": name, "tokens": n,
            "c2048_farther_layers": farther, "layers": layers_out}))?,
        )?;
    }
    Ok(())
}
