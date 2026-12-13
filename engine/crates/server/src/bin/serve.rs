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
    Qwen4ChatEncoder, ServerConfig, app_with_config, stop_token_ids_from_generation_config,
};

const DEFAULT_CPU_PACK_REL: &str = ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed";
const DEFAULT_METAL_PACK_REL: &str = ".cache/llm-homelab/pack-aligned";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Metal,
}

impl Backend {
    fn from_env() -> Result<Self> {
        match std::env::var("LLMH_BACKEND") {
            Ok(raw) => Self::parse(&raw),
            Err(std::env::VarError::NotPresent) => Ok(Self::Cpu),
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
    qwen4_pack: Option<OsString>,
    llmh_pack: Option<OsString>,
    home: Option<OsString>,
) -> Result<PathBuf> {
    if let Some(path) = qwen4_pack.filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    if let Some(path) = llmh_pack.filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    let home = home
        .filter(|value| !value.is_empty())
        .context("HOME is required when QWEN4_PACK and LLMH_PACK are unset")?;
    let rel = match backend {
        Backend::Cpu => DEFAULT_CPU_PACK_REL,
        Backend::Metal => DEFAULT_METAL_PACK_REL,
    };
    Ok(PathBuf::from(home).join(rel))
}

fn pack_dir(backend: Backend) -> Result<PathBuf> {
    resolve_pack_dir(
        backend,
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
        Backend::Cpu => Ok(Box::new(
            Qwen4Model::open(pack)
                .with_context(|| format!("load Qwen4 CPU engine from {}", pack.display()))?,
        )),
        Backend::Metal if mtp_depth > 0 => {
            let engine = SpecMetalEngine::open(pack, mtp_depth).with_context(|| {
                format!(
                    "load Qwen4 Metal speculative engine (depth={mtp_depth}) from {}",
                    pack.display()
                )
            })?;
            Ok(into_lm_engine(Box::new(engine)))
        }
        Backend::Metal => Ok(Box::new(
            MetalEngine::open(pack)
                .with_context(|| format!("load Qwen4 Metal engine from {}", pack.display()))?,
        )),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let startup_started = Instant::now();
    let backend = Backend::from_env()?;
    let mtp_depth = mtp_depth_from_env()?;
    let pack = pack_dir(backend)?;
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/goldens/tokenizer_manifest.json");
    let codec = Arc::new(
        Qwen4ChatEncoder::from_manifest(&pack, &manifest)
            .with_context(|| format!("load Qwen4 tokenizer from {}", pack.display()))?,
    );
    let config = ServerConfig {
        stop_token_ids: stop_token_ids_from_generation_config(
            &pack.join("generation_config.json"),
        )?,
        ..ServerConfig::default()
    };

    let engine = open_engine(backend, &pack, mtp_depth)?;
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
        let q = Some(OsString::from("/custom/qwen4"));
        let l = Some(OsString::from("/custom/llmh"));
        let h = Some(OsString::from("/home/tester"));

        assert_eq!(
            resolve_pack_dir(Backend::Cpu, q.clone(), l.clone(), h.clone()).unwrap(),
            PathBuf::from("/custom/qwen4")
        );
        assert_eq!(
            resolve_pack_dir(Backend::Metal, q, l.clone(), h.clone()).unwrap(),
            PathBuf::from("/custom/qwen4")
        );
        assert_eq!(
            resolve_pack_dir(Backend::Metal, None, l, h.clone()).unwrap(),
            PathBuf::from("/custom/llmh")
        );
        assert_eq!(
            resolve_pack_dir(Backend::Cpu, None, None, h.clone()).unwrap(),
            PathBuf::from("/home/tester").join(DEFAULT_CPU_PACK_REL)
        );
        assert_eq!(
            resolve_pack_dir(Backend::Metal, None, None, h).unwrap(),
            PathBuf::from("/home/tester").join(DEFAULT_METAL_PACK_REL)
        );
        assert!(resolve_pack_dir(Backend::Cpu, None, None, None).is_err());
    }
}
