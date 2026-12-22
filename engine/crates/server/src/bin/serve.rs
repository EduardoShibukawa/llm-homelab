use std::ffi::OsString;
use std::io::Write as _;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use gpu::metal_engine::MetalEngine;
use gpu::spec::{SpecMetalEngine, mtp_depth_from_env};
use model::engine_api::LmEngine;
use model::model40::Qwen4Model;
use server::engine_thread::into_lm_engine;
use server::{
    ServerConfig, VisionState, app_with_config, chat_codec_from_pack,
    stop_token_ids_from_generation_config,
};

const DEFAULT_CPU_PACK_REL: &str = ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed";
const DEFAULT_METAL_PACK_REL: &str = ".cache/llm-homelab/pack-aligned";
const DEFAULT_MODEL_ID: &str = "qwen4-mtplx";

#[derive(Debug, Clone, serde::Deserialize)]
struct ModelProfile {
    #[serde(rename = "schema_version", default = "default_schema_version")]
    _schema_version: u32,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    mtp_depth_default: Option<usize>,
    #[serde(default)]
    tokenizer_manifest: Option<String>,
}
fn default_schema_version() -> u32 {
    1
}

impl ModelProfile {
    fn mtplx_default() -> Self {
        Self {
            _schema_version: 1,
            model_id: Some(DEFAULT_MODEL_ID.to_string()),
            mtp_depth_default: None,
            tokenizer_manifest: None,
        }
    }
    fn load_or_default(pack: &std::path::Path) -> Self {
        let path = pack.join("model_profile.json");
        match std::fs::read_to_string(&path) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| {
                eprintln!(
                    "warning: invalid {}: {e}; using mtplx defaults",
                    path.display()
                );
                Self::mtplx_default()
            }),
            Err(_) => Self::mtplx_default(),
        }
    }
    fn model_id(&self) -> String {
        self.model_id
            .clone()
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string())
    }
    fn tokenizer_manifest_path(&self, pack: &std::path::Path) -> PathBuf {
        match &self.tokenizer_manifest {
            Some(p) => {
                let pb = PathBuf::from(p);
                if pb.is_absolute() { pb } else { pack.join(pb) }
            }
            None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Metal,
}

impl Backend {
    fn from_env() -> Result<Self> {
        match std::env::var("LLMH_BACKEND") {
            Ok(raw) => Self::parse(&raw),
            Err(std::env::VarError::NotPresent) => Ok(Self::Metal),
            Err(std::env::VarError::NotUnicode(_)) => {
                bail!("LLMH_BACKEND must be valid UTF-8 (`cpu` or `metal`)")
            }
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            other => bail!("unsupported LLMH_BACKEND={other:?}; expected `cpu` or `metal`"),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
        }
    }
}

fn non_empty_env(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|value| !value.is_empty())
}

fn resolve_pack_dir(
    backend: Backend,
    model_arg: Option<OsString>,
    llmh_model: Option<OsString>,
    qwen4_pack: Option<OsString>,
    llmh_pack: Option<OsString>,
    home: Option<OsString>,
) -> Result<PathBuf> {
    for path in [model_arg, llmh_model, qwen4_pack, llmh_pack] {
        if let Some(path) = path.filter(|value| !value.is_empty()) {
            return Ok(PathBuf::from(path));
        }
    }
    let home = home
        .filter(|value| !value.is_empty())
        .context("HOME is required when model/pack env is unset")?;
    let rel = match backend {
        Backend::Cpu => DEFAULT_CPU_PACK_REL,
        Backend::Metal => DEFAULT_METAL_PACK_REL,
    };
    Ok(PathBuf::from(home).join(rel))
}

fn cli_model_arg() -> Option<OsString> {
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        let s = a.to_string_lossy();
        if s == "--model" || s == "--pack" {
            return args.next();
        }
        if let Some(v) = s.strip_prefix("--model=") {
            return Some(OsString::from(v));
        }
        if let Some(v) = s.strip_prefix("--pack=") {
            return Some(OsString::from(v));
        }
        if !s.starts_with('-') {
            return Some(a);
        } // positional
    }
    None
}

fn pack_dir(backend: Backend) -> Result<PathBuf> {
    resolve_pack_dir(
        backend,
        cli_model_arg(),
        non_empty_env("LLMH_MODEL"),
        non_empty_env("QWEN4_PACK"),
        non_empty_env("LLMH_PACK"),
        non_empty_env("HOME"),
    )
}

fn open_engine(
    backend: Backend,
    pack: &std::path::Path,
    mtp_depth: usize,
) -> Result<Box<dyn LmEngine>> {
    match backend {
        Backend::Cpu => Ok(Box::new(Qwen4Model::open(pack).with_context(|| {
            format!("load Qwen4 CPU engine from {}", pack.display())
        })?)),
        Backend::Metal if mtp_depth > 0 => match SpecMetalEngine::open(pack, mtp_depth) {
            Ok(engine) => Ok(into_lm_engine(Box::new(engine))),
            Err(e) => {
                eprintln!(
                    "warn: spec engine unavailable ({e:#}); falling back to plain Metal engine"
                );
                Ok(Box::new(MetalEngine::open(pack).with_context(|| {
                    format!("load Qwen4 Metal engine from {}", pack.display())
                })?))
            }
        },
        Backend::Metal => Ok(Box::new(MetalEngine::open(pack).with_context(|| {
            format!("load Qwen4 Metal engine from {}", pack.display())
        })?)),
    }
}

fn detect_vision_state(pack: &std::path::Path) -> Option<Arc<VisionState>> {
    let cfg_path = pack.join("config.json");
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&cfg_path).ok()?).ok()?;
    let vcfg_json = cfg.get("vision_config")?;
    let vcfg = model::vision::VisionConfig::from_json(vcfg_json).ok()?;
    let image_token_id = cfg
        .get("image_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(248_056) as u32;
    let vision_start_id = cfg
        .get("vision_start_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(248_053) as u32;
    let vision_end_id = cfg
        .get("vision_end_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(248_054) as u32;

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = non_empty_env("LLMH_VISION_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(pack.to_path_buf());
    if let Some(home) = non_empty_env("HOME") {
        let hub = PathBuf::from(home)
            .join(".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots");
        if let Ok(rd) = std::fs::read_dir(hub) {
            for entry in rd.flatten() {
                candidates.push(entry.path());
            }
        }
    }
    for dir in candidates {
        let idx = dir.join("model.safetensors.index.json");
        if let Ok(text) = std::fs::read_to_string(&idx)
            && text.contains("model.visual.patch_embed.proj.weight")
        {
            eprintln!("vision: configured lazy encoder from {}", dir.display());
            return Some(Arc::new(VisionState::new(
                dir,
                vcfg,
                image_token_id,
                vision_start_id,
                vision_end_id,
            )));
        }
    }
    None
}

#[tokio::main]
async fn main() -> Result<()> {
    // Default to QSA indexer on for 32k context (dense cap is 2048).
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: set before engine threads start.
        unsafe {
            std::env::set_var("LLMH_QSA_INDEXER", "1");
        }
    }
    let startup_started = Instant::now();
    let backend = Backend::from_env()?;
    let pack = pack_dir(backend)?;
    let profile = ModelProfile::load_or_default(&pack);
    let mtp_depth = if non_empty_env("LLMH_MTP_DEPTH").is_some() {
        mtp_depth_from_env()?
    } else {
        profile.mtp_depth_default.unwrap_or(mtp_depth_from_env()?)
    };
    let manifest = profile.tokenizer_manifest_path(&pack);
    let codec = chat_codec_from_pack(&pack, &manifest)
        .with_context(|| format!("load tokenizer from pack {}", pack.display()))?;
    let mut config = ServerConfig {
        stop_token_ids: stop_token_ids_from_generation_config(
            &pack.join("generation_config.json"),
        )?,
        vision: detect_vision_state(&pack),
        ..ServerConfig::default()
    };
    config.model = profile.model_id();

    let mut engine = open_engine(backend, &pack, mtp_depth)?;
    // Warmup: compile hot PSOs / fault pages before serving (reduces cold TTFT).
    if std::env::var_os("LLMH_NO_WARMUP").is_none() {
        eprintln!("warmup: starting");
        let t0 = Instant::now();
        let warm_ids: Vec<u32> = vec![1u32; 1024];
        if let Ok(_) = engine.prefill(&warm_ids) {
            // one decode step to prime decode path
            let _ = engine.decode(1);
        }
        eprintln!("warmup: done in {:.3}s", t0.elapsed().as_secs_f64());
        engine.reset();
    }
    let app = app_with_config(engine, codec, config)?;
    let address: SocketAddr = std::env::var("LLMH_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8000".to_string())
        .parse()
        .context("LLMH_BIND must be a socket address")?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    let listening_address = listener.local_addr()?;
    match backend {
        Backend::Metal => println!(
            "Qwen4 real-engine server ({}) listening on {listening_address} (startup {:.3}s, mtp_depth={mtp_depth})",
            backend.as_str(),
            startup_started.elapsed().as_secs_f64()
        ),
        Backend::Cpu => println!(
            "Qwen4 real-engine server ({}) listening on {listening_address} (startup {:.3}s)",
            backend.as_str(),
            startup_started.elapsed().as_secs_f64()
        ),
    }
    let _ = std::io::stdout().flush();
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(sig) = terminate.as_mut() {
                    let _ = sig.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_parsing_defaults_to_cpu_and_rejects_unknown() {
        assert_eq!(Backend::parse("").unwrap(), Backend::Cpu);
        assert_eq!(Backend::parse("cpu").unwrap(), Backend::Cpu);
        assert_eq!(Backend::parse("  CPU ").unwrap(), Backend::Cpu);
        assert_eq!(Backend::parse("metal").unwrap(), Backend::Metal);
        assert_eq!(Backend::parse("  MeTaL\n").unwrap(), Backend::Metal);
        assert!(Backend::parse("cuda").is_err());
        assert!(Backend::parse("mlx").is_err());
    }

    #[test]
    fn pack_dir_precedence_and_backend_defaults() {
        let model_arg = Some(OsString::from("/custom/arg"));
        let llmh_model = Some(OsString::from("/custom/model"));
        let q = Some(OsString::from("/custom/qwen4"));
        let l = Some(OsString::from("/custom/llmh"));
        let h = Some(OsString::from("/home/tester"));

        assert_eq!(
            resolve_pack_dir(
                Backend::Cpu,
                model_arg.clone(),
                llmh_model.clone(),
                q.clone(),
                l.clone(),
                h.clone()
            )
            .unwrap(),
            PathBuf::from("/custom/arg")
        );
        assert_eq!(
            resolve_pack_dir(
                Backend::Cpu,
                None,
                llmh_model.clone(),
                q.clone(),
                l.clone(),
                h.clone()
            )
            .unwrap(),
            PathBuf::from("/custom/model")
        );
        assert_eq!(
            resolve_pack_dir(Backend::Cpu, None, None, q.clone(), l.clone(), h.clone()).unwrap(),
            PathBuf::from("/custom/qwen4")
        );
        assert_eq!(
            resolve_pack_dir(Backend::Metal, None, None, None, l.clone(), h.clone()).unwrap(),
            PathBuf::from("/custom/llmh")
        );
        assert_eq!(
            resolve_pack_dir(Backend::Cpu, None, None, None, None, h.clone()).unwrap(),
            PathBuf::from("/home/tester").join(DEFAULT_CPU_PACK_REL)
        );
        assert_eq!(
            resolve_pack_dir(Backend::Metal, None, None, None, None, h).unwrap(),
            PathBuf::from("/home/tester").join(DEFAULT_METAL_PACK_REL)
        );
        assert!(resolve_pack_dir(Backend::Cpu, None, None, None, None, None).is_err());
    }
}
