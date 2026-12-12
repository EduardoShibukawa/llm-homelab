use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result};
use model::model40::Qwen4Model;
use server::{
    Qwen4ChatEncoder, ServerConfig, app_with_config, stop_token_ids_from_generation_config,
};

fn pack_dir() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("QWEN4_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required when QWEN4_PACK is unset")?;
    Ok(PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"))
}

#[tokio::main]
async fn main() -> Result<()> {
    let startup_started = Instant::now();
    let pack = pack_dir()?;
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

    let engine = Box::new(
        Qwen4Model::open(&pack)
            .with_context(|| format!("load Qwen4 engine from {}", pack.display()))?,
    );
    let app = app_with_config(engine, codec, config)?;
    let address: SocketAddr = std::env::var("LLMH_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8000".to_string())
        .parse()
        .context("LLMH_BIND must be a socket address")?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    let listening_address = listener.local_addr()?;
    println!(
        "Qwen4 real-engine server listening on {listening_address} (startup {:.3}s)",
        startup_started.elapsed().as_secs_f64()
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
