//! IDXo — sonda do `MTLSharedEvent` (sem pack): um command buffer já
//! enviado espera, no meio, um evento que a CPU sinaliza depois de escrever
//! entradas num buffer shared. Confere (1) coerência: o que roda depois da
//! espera vê os bytes escritos pela CPU antes do sinal; (2) latência contra
//! o caminho atual (CB1 commit+wait, trabalho de CPU, CB2 commit+wait);
//! (3) que um sinal de "abortar" (valor maior) libera o CB sem pendurar.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxo_event_probe -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder, SharedEvent};
use gpu::arena::{Arena, ElementType};

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Burns ~iters dependent FMAs per thread (GPU "work" of tunable length).
kernel void k_probe_busy(
    device float*  out   [[buffer(0)]],
    constant uint& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    float x = float(gid) * 1e-6f;
    for (uint i = 0; i < iters; i++) { x = fma(x, 0.999999f, 1e-7f); }
    out[gid] = x;
}

kernel void k_probe_copy(
    device const uint* src [[buffer(0)]],
    device uint*       dst [[buffer(1)]],
    constant uint&     n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) { dst[gid] = src[gid] * 3u + 1u; }
}
"#;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn spin_us(us: u64) {
    let t = Instant::now();
    while t.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

#[test]
#[ignore = "GPU; IDXo event probe (lockf, release)"]
fn shared_event_probe() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipelines = PipelineCache::new(&ctx, SRC)?;
    let mut arena = Arena::new(&ctx.device);
    let threads = 64 * 1024;
    let n = 4096usize;
    let busy_out = arena.alloc(threads, ElementType::F32)?;
    let mut src = arena.alloc(n, ElementType::U32)?;
    let dst = arena.alloc(n, ElementType::U32)?;
    let busy = PipelineKey::new("k_probe_busy");
    let copy = PipelineKey::new("k_probe_copy");
    let event = SharedEvent::new(&ctx)?;
    let mut value = event.value();
    let iters_a: u32 = std::env::var("LLMH_IDXO_PROBE_ITERS_A")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000);
    let iters_b: u32 = std::env::var("LLMH_IDXO_PROBE_ITERS_B")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1500);
    let cpu_us: u64 = std::env::var("LLMH_IDXO_PROBE_CPU_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let reps = 200;

    let busy_dispatch = |rec: &mut Recorder, iters: u32| -> Result<()> {
        rec.dispatch(
            &busy,
            &[(busy_out.buffer(), busy_out.offset())],
            &[iters],
            1,
            DispatchShape::linear(threads / 256, 256),
        )
    };

    let mut serial = Vec::new();
    let mut chained = Vec::new();
    let mut gpu_a = Vec::new();
    let mut gpu_b = Vec::new();
    let mut mismatches = 0usize;
    for rep in 0..reps {
        let seq = rep as u32 * 7919;
        // A: current path. CB1 (draft-like) commit+wait, CPU work + input write,
        // CB2 (verify-like: copy + busy) commit+wait.
        let t = Instant::now();
        let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
        rec.begin_step()?;
        busy_dispatch(&mut rec, iters_a / 4)?;
        rec.commit_and_wait()?;
        spin_us(cpu_us);
        for (i, w) in src.as_bytes_mut().chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&(seq ^ i as u32).to_le_bytes());
        }
        let mut rec2 = Recorder::new_concurrent(&ctx, &pipelines);
        rec2.begin_step()?;
        busy_dispatch(&mut rec2, iters_b)?;
        rec2.memory_barrier()?;
        rec2.dispatch(
            &copy,
            &[(src.buffer(), src.offset()), (dst.buffer(), dst.offset())],
            &[n as u32],
            2,
            DispatchShape::linear(n / 256, 256),
        )?;
        rec2.memory_barrier()?;
        busy_dispatch(&mut rec2, iters_a)?;
        rec2.commit_and_wait()?;
        serial.push(t.elapsed().as_secs_f64() * 1e6);
        gpu_a.push(rec2.gpu_seconds().unwrap_or(0.0) * 1e6);

        // B: chained. CB1 commit; CB2 = busy_b | wait(event) | copy | busy_a,
        // committed at once; CPU waits CB1, works, writes inputs, signals.
        let seq = seq.wrapping_add(1);
        let t = Instant::now();
        let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
        rec.begin_step()?;
        busy_dispatch(&mut rec, iters_a / 4)?;
        let in_flight = rec.commit_in_flight()?;
        value += 1;
        let mut rec2 = Recorder::new_concurrent(&ctx, &pipelines);
        rec2.begin_step()?;
        busy_dispatch(&mut rec2, iters_b)?;
        rec2.encode_wait_event(&event, value)?;
        rec2.dispatch(
            &copy,
            &[(src.buffer(), src.offset()), (dst.buffer(), dst.offset())],
            &[n as u32],
            2,
            DispatchShape::linear(n / 256, 256),
        )?;
        rec2.memory_barrier()?;
        busy_dispatch(&mut rec2, iters_a)?;
        rec2.commit()?;
        in_flight.wait()?;
        spin_us(cpu_us);
        for (i, w) in src.as_bytes_mut().chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&(seq ^ i as u32).to_le_bytes());
        }
        event.signal(value);
        rec2.wait_committed()?;
        chained.push(t.elapsed().as_secs_f64() * 1e6);
        gpu_b.push(rec2.gpu_seconds().unwrap_or(0.0) * 1e6);
        for (i, w) in dst.as_bytes().chunks_exact(4).enumerate() {
            let got = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            if got != (seq ^ i as u32).wrapping_mul(3).wrapping_add(1) {
                mismatches += 1;
                break;
            }
        }
    }
    let s = median(&mut serial);
    let c = median(&mut chained);
    println!(
        "IDXo event probe: cpu_us={cpu_us} serial wall p50={s:.1} us (cb2 gpu {:.1}) chained wall p50={c:.1} us (cb2 gpu incl. wait {:.1}) saved={:.1} us mismatched_reps={mismatches}/{reps}",
        median(&mut gpu_a),
        median(&mut gpu_b),
        s - c
    );
    ensure!(
        mismatches == 0,
        "GPU read stale host inputs after the event in {mismatches} reps"
    );

    // Abort path: a waiting CB must complete when the host signals a larger
    // value without writing inputs (error recovery never leaves it hanging).
    value += 1;
    let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
    rec.begin_step()?;
    rec.encode_wait_event(&event, value)?;
    busy_dispatch(&mut rec, 10)?;
    rec.commit()?;
    value += 5;
    event.signal(value);
    let t = Instant::now();
    rec.wait_committed()?;
    ensure!(
        t.elapsed() < Duration::from_secs(2),
        "aborted CB took too long"
    );
    println!("IDXo event probe: abort release ok");
    Ok(())
}
