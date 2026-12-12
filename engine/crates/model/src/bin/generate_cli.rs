use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use model::engine_api::LmEngine;
use model::model40::Qwen4Model;

#[derive(Default)]
struct Args {
    pack: Option<PathBuf>,
    ids: Option<String>,
    dump_ids: Option<PathBuf>,
    prompt: Option<String>,
    n: Option<usize>,
    greedy: bool,
}

fn usage() {
    println!(
        "generate_cli --pack PATH (--ids '1,2,3' | --dump-ids ids.npy | --prompt 'text') --n N --greedy\n\
         Set LLMH_PYTHON to a Python with transformers/tiktoken when using --prompt."
    );
}

fn parse_args() -> Result<Option<Args>> {
    let mut parsed = Args::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pack" => parsed.pack = Some(PathBuf::from(args.next().context("--pack value")?)),
            "--ids" => parsed.ids = Some(args.next().context("--ids value")?),
            "--dump-ids" => {
                parsed.dump_ids = Some(PathBuf::from(args.next().context("--dump-ids value")?))
            }
            "--prompt" => parsed.prompt = Some(args.next().context("--prompt value")?),
            "--n" => {
                parsed.n = Some(
                    args.next()
                        .context("--n value")?
                        .parse()
                        .context("--n must be a positive integer")?,
                )
            }
            "--greedy" => parsed.greedy = true,
            "--help" | "-h" => {
                usage();
                return Ok(None);
            }
            _ => bail!("unknown argument {arg}"),
        }
    }
    Ok(Some(parsed))
}

fn parse_ids(text: &str) -> Result<Vec<u32>> {
    let ids = text
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(|part| {
            part.parse::<u32>()
                .with_context(|| format!("invalid token id {part:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(!ids.is_empty(), "--ids must contain at least one token");
    Ok(ids)
}

fn read_npy_i64(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "invalid NPY file"
    );
    let major = bytes[6];
    let (header_len, payload) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 => {
            ensure!(bytes.len() >= 12, "truncated NPY v2 header");
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => bail!("unsupported NPY version {}.{}", major, bytes[7]),
    };
    let header_end = payload
        .checked_add(header_len)
        .context("NPY header length overflow")?;
    ensure!(header_end <= bytes.len(), "truncated NPY header");
    let header =
        std::str::from_utf8(&bytes[payload..header_end]).context("NPY header is not UTF-8")?;
    ensure!(
        header.contains("<i8"),
        "--dump-ids requires little-endian int64 ids"
    );
    ensure!(
        !header.contains("fortran_order': True") && !header.contains("fortran_order\": True"),
        "Fortran-order ids are unsupported"
    );
    let shape = header
        .split("shape")
        .nth(1)
        .context("NPY header lacks shape")?;
    let open = shape
        .find('(')
        .context("NPY shape lacks opening parenthesis")?;
    let close = shape[open + 1..]
        .find(')')
        .context("NPY shape lacks closing parenthesis")?
        + open
        + 1;
    let dimensions = shape[open + 1..close]
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.parse::<usize>().context("invalid NPY dimension"))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        dimensions.len() == 1 && dimensions[0] > 0,
        "ids NPY must be non-empty and one-dimensional"
    );
    let count = dimensions[0];
    let payload_len = count
        .checked_mul(8)
        .context("NPY payload length overflow")?;
    let expected = header_end
        .checked_add(payload_len)
        .context("NPY file length overflow")?;
    ensure!(
        bytes.len() == expected,
        "NPY payload length does not match shape [{count}]"
    );
    bytes[header_end..]
        .chunks_exact(8)
        .map(|chunk| {
            let id = i64::from_le_bytes(chunk.try_into().context("truncated int64 id")?);
            u32::try_from(id).with_context(|| format!("token id {id} does not fit u32"))
        })
        .collect()
}

fn encode_prompt(pack: &Path, prompt: &str) -> Result<Vec<u32>> {
    // Raw prompt encoding, equivalent to the P1/P2 capture path. Chat message
    // rendering belongs to the server, not this low-level generation utility.
    let python = std::env::var_os("LLMH_PYTHON").unwrap_or_else(|| "python3".into());
    let output = Command::new(python)
        .arg("-c")
        .arg(
            "import json,sys; from transformers import AutoTokenizer; ".to_owned()
                + "t=AutoTokenizer.from_pretrained(sys.argv[1],trust_remote_code=True); "
                + "print(json.dumps(t.encode(sys.argv[2])))",
        )
        .arg(pack)
        .arg(prompt)
        .output()
        .context("run Python tokenizer for --prompt (set LLMH_PYTHON if needed)")?;
    ensure!(
        output.status.success(),
        "Python tokenizer failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    let ids: Vec<u32> =
        serde_json::from_slice(&output.stdout).context("tokenizer returned invalid JSON ids")?;
    ensure!(!ids.is_empty(), "prompt produced no token ids");
    Ok(ids)
}

fn greedy(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "cannot sample empty logits");
    let mut best = 0usize;
    for (index, &value) in logits.iter().enumerate().skip(1) {
        // Strict comparison preserves the lowest index on a tie, as np.argmax.
        if value > logits[best] {
            best = index;
        }
    }
    u32::try_from(best).context("greedy token id does not fit u32")
}

fn main() -> Result<()> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    let pack = args.pack.context("--pack is required")?;
    ensure!(
        args.greedy,
        "only --greedy generation is supported by this CLI"
    );
    let n = args.n.context("--n is required")?;
    ensure!(n > 0, "--n must be positive");
    let sources = usize::from(args.ids.is_some())
        + usize::from(args.dump_ids.is_some())
        + usize::from(args.prompt.is_some());
    ensure!(
        sources == 1,
        "choose exactly one of --ids, --dump-ids or --prompt"
    );
    let ids = if let Some(ids) = args.ids {
        parse_ids(&ids)?
    } else if let Some(path) = args.dump_ids {
        read_npy_i64(&path)?
    } else {
        encode_prompt(&pack, args.prompt.as_deref().context("missing --prompt")?)?
    };

    let mut model = Qwen4Model::open(&pack)?;
    ensure!(model.vocab() > 0, "model vocabulary must be non-empty");
    let final_len = ids
        .len()
        .checked_add(n)
        .context("generation context length overflow")?;
    ensure!(
        final_len <= model.max_context(),
        "prompt plus {n} decode steps would reach {final_len} tokens, above maximum context {}",
        model.max_context()
    );
    let prefill_started = Instant::now();
    let mut logits = LmEngine::prefill(&mut model, &ids)?;
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();
    ensure!(
        logits.len() == model.vocab(),
        "engine returned invalid prefill logits"
    );

    let mut tokens = Vec::with_capacity(n);
    let mut decode_time = Duration::ZERO;
    for step in 0..n {
        let token = greedy(&logits)?;
        tokens.push(token);
        // Run one decode per reported step, including after the final emitted
        // token, so decode_seconds_per_token is always an average of exactly N.
        let started = Instant::now();
        logits = LmEngine::decode(&mut model, token)?;
        decode_time += started.elapsed();
        if step + 1 == n {
            break;
        }
    }
    let decode_seconds = decode_time.as_secs_f64();
    println!(
        "{}",
        serde_json::json!({
            "greedy": true,
            "prompt_tokens": ids.len(),
            "generated_tokens": tokens,
            "decode_steps": n,
            "prefill_seconds": prefill_seconds,
            "decode_seconds_total": decode_seconds,
            "decode_seconds_per_token": decode_seconds / n as f64,
            "tokens_per_second": n as f64 / decode_seconds,
        })
    );
    Ok(())
}
