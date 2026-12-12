use anyhow::{Context, Result, bail};
use loader::align::{AlignReport, align_pack};
use std::path::PathBuf;

struct Config {
    source: PathBuf,
    destination: PathBuf,
    manifest: PathBuf,
    bench: PathBuf,
}

fn artifact_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts")
        .join(name)
}

fn take_value(args: &mut impl Iterator<Item = String>, option: &str) -> Result<PathBuf> {
    args.next()
        .map(PathBuf::from)
        .with_context(|| format!("{option} requires a path"))
}

fn parse_args() -> Result<Option<Config>> {
    let mut source = None;
    let mut destination = None;
    let mut manifest = None;
    let mut bench = None;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--src" => source = Some(take_value(&mut args, "--src")?),
            "--dst" => destination = Some(take_value(&mut args, "--dst")?),
            "--manifest" => manifest = Some(take_value(&mut args, "--manifest")?),
            "--bench" => bench = Some(take_value(&mut args, "--bench")?),
            "-h" | "--help" => {
                println!(
                    "Usage: pack_align --src SOURCE_PACK --dst ALIGNED_PACK \\\n                     [--manifest pack_aligned_manifest.json] [--bench bench_V0a.json]"
                );
                return Ok(None);
            }
            _ => bail!("unknown argument: {argument}"),
        }
    }
    Ok(Some(Config {
        source: source.context("--src is required")?,
        destination: destination.context("--dst is required")?,
        manifest: manifest.unwrap_or_else(|| artifact_path("pack_aligned_manifest.json")),
        bench: bench.unwrap_or_else(|| artifact_path("bench_V0a.json")),
    }))
}

fn write_bench(path: &PathBuf, report: &AlignReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create artifact directory {}", parent.display()))?;
    }
    let document = serde_json::json!({
        "test": "V0a.pack_align",
        "pass": true,
        "report": report,
    });
    let mut bytes = serde_json::to_vec_pretty(&document)?;
    bytes.push(b'\n');
    std::fs::write(path, bytes).with_context(|| format!("write benchmark {}", path.display()))?;
    Ok(())
}

fn main() -> Result<()> {
    let Some(config) = parse_args()? else {
        return Ok(());
    };
    let report = align_pack(&config.source, &config.destination, &config.manifest)?;
    write_bench(&config.bench, &report)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
