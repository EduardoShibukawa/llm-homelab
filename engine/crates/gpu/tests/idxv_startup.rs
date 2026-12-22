//! IDXv: breakdown of `MetalEngine::open` (V9 `startup_s`) in a fresh process.
//! Times the stages that `open` runs first (Metal context, GPU pack, CPU
//! pack) and then the whole `open`, each in the same process; run it several
//! times as separate processes (the V9 protocol uses fresh processes).
#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use gpu::metal_engine::MetalEngine;

fn pack_path() -> PathBuf {
    std::env::var_os("LLMH_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/llm-homelab/pack-aligned")
        })
}

#[test]
#[ignore = "GPU + pack; IDXv startup breakdown (lockf, release)"]
fn idxv_startup_breakdown() -> Result<()> {
    let pack = pack_path();
    let mode = std::env::var("LLMH_IDXV_STARTUP_MODE").unwrap_or_else(|_| "full".into());
    if mode == "stages" {
        let t = Instant::now();
        let ctx = gpu::MetalContext::new()?;
        let ctx_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let gp = gpu::GpuPack::open(&ctx, &pack)?;
        let gpack_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let cp = loader::Pack::open(&pack)?;
        let cpack_s = t.elapsed().as_secs_f64();
        drop((gp, cp));
        let t = Instant::now();
        let e = MetalEngine::open(&pack)?;
        let open2_s = t.elapsed().as_secs_f64();
        drop(e);
        // IDXv2: the V9 blocking metric's region (`open_with_context`).
        let t = Instant::now();
        let e = MetalEngine::open_with_context(ctx, &pack)?;
        let open_excl_s = t.elapsed().as_secs_f64();
        drop(e);
        println!(
            "IDXV_STARTUP stages ctx={ctx_s:.4} gpu_pack={gpack_s:.4} cpu_pack={cpack_s:.4} open_after={open2_s:.4} open_excl_ctx_after={open_excl_s:.4}"
        );
    } else if mode == "split" {
        // IDXv2: fresh-process split identical to `v9_bench` (ctx, then
        // `open_with_context`).
        let t = Instant::now();
        let ctx = gpu::MetalContext::new()?;
        let ctx_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let e = MetalEngine::open_with_context(ctx, &pack)?;
        let open_excl_s = t.elapsed().as_secs_f64();
        drop(e);
        println!(
            "IDXV_STARTUP split ctx={ctx_s:.4} open_excl_ctx={open_excl_s:.4} total={:.4}",
            ctx_s + open_excl_s
        );
    } else {
        let t = Instant::now();
        let e = MetalEngine::open(&pack)?;
        let open_s = t.elapsed().as_secs_f64();
        drop(e);
        println!("IDXV_STARTUP full open={open_s:.4}");
    }
    Ok(())
}
