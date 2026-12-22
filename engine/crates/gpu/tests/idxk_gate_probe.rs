//! IDXk — sonda do "portão" GPU: um command buffer já enviado espera, num
//! kernel de 1 threadgroup, uma flag escrita pela CPU, copia as entradas com
//! loads atômicos e libera o resto do buffer. Mede a latência
//! (CPU escreve → GPU termina) contra commit+wait comum e confere a
//! coerência (cópias idênticas, sem timeout). Só GPU, sem pack.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxk_gate_probe -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use std::time::{Duration, Instant};

use anyhow::Result;
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use gpu::arena::Arena;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void k_probe_gate(
    device atomic_uint* flag    [[buffer(0)]],
    device atomic_uint* staging [[buffer(1)]],
    device uint*        dst     [[buffer(2)]],
    constant uint&      seq     [[buffer(3)]],
    constant uint&      n       [[buffer(4)]],
    constant uint&      max_it  [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    if (tid == 0) {
        uint it = 0;
        while (atomic_load_explicit(&flag[0], memory_order_relaxed) != seq && it < max_it) {
            it++;
        }
        atomic_store_explicit(&flag[1], it >= max_it ? 1u : 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i = tid; i < n; i += tgs) {
        dst[i] = atomic_load_explicit(&staging[i], memory_order_relaxed);
    }
}

kernel void k_probe_work(
    device const uint* src [[buffer(0)]],
    device uint*       out [[buffer(1)]],
    constant uint&     n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) { out[gid] = src[gid] * 3u + 1u; }
}
"#;

fn dmb_sy() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: invariants upheld by caller; see surrounding context.
    unsafe {
        std::arch::asm!("dmb sy");
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

fn spin(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

#[test]
#[ignore = "GPU; IDXk gate probe (lockf)"]
fn gate_probe() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipelines = PipelineCache::new(&ctx, SRC)?;
    let mut arena = Arena::new(&ctx.device);
    let n: usize = 4096;
    let mut flag = arena.alloc(4, gpu::arena::ElementType::U32)?;
    let mut staging = arena.alloc(n, gpu::arena::ElementType::U32)?;
    let dst = arena.alloc(n, gpu::arena::ElementType::U32)?;
    let out = arena.alloc(n, gpu::arena::ElementType::U32)?;
    let gate = PipelineKey::new("k_probe_gate");
    let work = PipelineKey::new("k_probe_work");
    let iters: usize = std::env::var("LLMH_IDXK_PROBE_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let pre = Duration::from_micros(800);

    let mut base = Vec::new();
    let mut gated = Vec::new();
    let mut bad = 0usize;
    let mut timeouts = 0usize;
    for it in 0..iters {
        let seq = (it as u32) + 1;
        // A: commit+wait after the CPU writes (current scheme).
        spin(pre);
        {
            let s = staging.as_bytes_mut();
            for i in 0..n {
                s[i * 4..i * 4 + 4].copy_from_slice(&(seq ^ i as u32).to_le_bytes());
            }
        }
        let t = Instant::now();
        let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
        rec.begin_step()?;
        rec.dispatch(
            &work,
            &[
                (staging.buffer(), staging.offset()),
                (out.buffer(), out.offset()),
            ],
            &[n as u32],
            2,
            DispatchShape::linear(n.div_ceil(256), 256),
        )?;
        rec.commit_and_wait()?;
        base.push(t.elapsed().as_secs_f64() * 1e6);

        // B: gate committed first; CPU writes inputs + flag later.
        let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
        rec.begin_step()?;
        rec.dispatch(
            &gate,
            &[
                (flag.buffer(), flag.offset()),
                (staging.buffer(), staging.offset()),
                (dst.buffer(), dst.offset()),
            ],
            &[seq, n as u32, 50_000_000],
            3,
            DispatchShape::linear(1, 256),
        )?;
        rec.memory_barrier()?;
        rec.dispatch(
            &work,
            &[(dst.buffer(), dst.offset()), (out.buffer(), out.offset())],
            &[n as u32],
            2,
            DispatchShape::linear(n.div_ceil(256), 256),
        )?;
        let inflight = rec.commit_in_flight()?;
        spin(pre);
        {
            let s = staging.as_bytes_mut();
            for i in 0..n {
                s[i * 4..i * 4 + 4]
                    .copy_from_slice(&(seq.wrapping_mul(7) ^ i as u32).to_le_bytes());
            }
        }
        dmb_sy();
        let t = Instant::now();
        // SAFETY: invariants upheld by caller; see surrounding context.
        unsafe {
            std::ptr::write_volatile(flag.as_bytes_mut().as_mut_ptr().cast::<u32>(), seq);
        }
        dmb_sy();
        inflight.wait()?;
        gated.push(t.elapsed().as_secs_f64() * 1e6);
        let f = flag.as_u32();
        if f[1] != 0 {
            timeouts += 1;
        }
        let d = dst.as_u32();
        if (0..n).any(|i| d[i] != seq.wrapping_mul(7) ^ i as u32) {
            bad += 1;
        }
        let o = out.as_u32();
        if (0..n).any(|i| {
            o[i] != (seq.wrapping_mul(7) ^ i as u32)
                .wrapping_mul(3)
                .wrapping_add(1)
        }) {
            bad += 1;
        }
    }
    base.sort_by(f64::total_cmp);
    gated.sort_by(f64::total_cmp);
    let med = |v: &[f64]| v[v.len() / 2];
    let p90 = |v: &[f64]| v[v.len() * 9 / 10];
    println!(
        "IDXk gate probe iters={iters} commit+wait median={:.1}us p90={:.1}us | gated release->done median={:.1}us p90={:.1}us | bad={bad} timeouts={timeouts}",
        med(&base),
        p90(&base),
        med(&gated),
        p90(&gated)
    );
    Ok(())
}

#[test]
#[ignore = "GPU; IDXk idle-gap latency probe (lockf)"]
fn idle_gap_probe() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipelines = PipelineCache::new(&ctx, SRC)?;
    let mut arena = Arena::new(&ctx.device);
    let n: usize = 1 << 20;
    let src = arena.alloc(n, gpu::arena::ElementType::U32)?;
    let out = arena.alloc(n, gpu::arena::ElementType::U32)?;
    let work = PipelineKey::new("k_probe_work");
    for &gap in &[0u64, 100, 300, 800, 2000] {
        let mut wall = Vec::new();
        let mut gpu_t = Vec::new();
        for _ in 0..200 {
            spin(Duration::from_micros(gap));
            let t = Instant::now();
            let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
            rec.begin_step()?;
            for _ in 0..8 {
                rec.dispatch(
                    &work,
                    &[(src.buffer(), src.offset()), (out.buffer(), out.offset())],
                    &[n as u32],
                    2,
                    DispatchShape::linear(n.div_ceil(256), 256),
                )?;
                rec.memory_barrier()?;
            }
            rec.commit_and_wait()?;
            wall.push(t.elapsed().as_secs_f64() * 1e6);
            gpu_t.push(rec.gpu_seconds().unwrap_or(0.0) * 1e6);
        }
        wall.sort_by(f64::total_cmp);
        gpu_t.sort_by(f64::total_cmp);
        println!(
            "IDXk idle gap={gap}us wall median={:.1}us gpu median={:.1}us overhead={:.1}us",
            wall[100],
            gpu_t[100],
            wall[100] - gpu_t[100]
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU; IDXk wait-mode probe (lockf)"]
fn wait_mode_probe() -> Result<()> {
    use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};
    let ctx = MetalContext::new()?;
    for mode in ["block", "spin", "block", "spin"] {
        let mut wall = Vec::new();
        for _ in 0..300 {
            spin(Duration::from_micros(300));
            let cb = ctx.queue.commandBuffer().expect("cb");
            let t = Instant::now();
            cb.commit();
            if mode == "block" {
                cb.waitUntilCompleted();
            } else {
                while cb.status() != MTLCommandBufferStatus::Completed
                    && cb.status() != MTLCommandBufferStatus::Error
                {
                    std::hint::spin_loop();
                }
            }
            wall.push(t.elapsed().as_secs_f64() * 1e6);
        }
        wall.sort_by(f64::total_cmp);
        println!(
            "IDXk wait mode={mode} empty-CB commit->done median={:.1}us p10={:.1} p90={:.1}",
            wall[150], wall[30], wall[270]
        );
    }
    Ok(())
}
