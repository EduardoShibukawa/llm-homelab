//! IDXq — micro-bench da atenção esparsa de prefill.
//!
//! Compara as variantes `k_prefill_idxq_sparse_*` com
//! `k_attn_sparse_gqa_shared` (bit a bit) num chunk de 1024 linhas com listas
//! de blocos crescentes, como as do indexer.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_sparse \
//!     -- --ignored --nocapture --test-threads=1
//! ```

use anyhow::{Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::k_attn::{self, KvCacheGpu, SparseArgs};
use objc2_metal::MTLBuffer;

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

fn gpu_us(
    ctx: &MetalContext,
    pipelines: &backend::PipelineCache,
    reps: usize,
    mut f: impl FnMut(&mut Recorder<'_>) -> Result<()>,
) -> Result<f64> {
    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    f(&mut rec)?;
    rec.commit_and_wait()?;
    let mut samples = Vec::new();
    for _ in 0..5 {
        rec.begin_step()?;
        for _ in 0..reps {
            f(&mut rec)?;
        }
        rec.commit_and_wait()?;
        samples.push(rec.gpu_seconds().unwrap_or(0.0) * 1e6 / reps as f64);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[2])
}

#[test]
#[ignore = "requires Metal GPU and pack lock"]
fn idxq_sparse_bench() -> Result<()> {
    const ROWS: usize = 1024;
    const TOP_K: usize = 512;
    let heads = k_attn::QSA_HEADS;
    let kv_heads = k_attn::QSA_KV_HEADS;
    let hd = k_attn::QSA_HEAD_DIM;
    let ctx = MetalContext::new()?;
    let pipelines = gpu::metal_engine::pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let lens: Vec<usize> = std::env::var("LLMH_IDXQ_KV_LENS")
        .unwrap_or_else(|_| "8192,32768".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let reps: usize = std::env::var("LLMH_IDXQ_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut rng = Lcg(0x1234_5678);
    for &kv_len in &lens {
        let mut kv = KvCacheGpu::new(&ctx, kv_heads, hd, kv_len)?;
        {
            let total = kv_len * kv_heads * hd;
            let kp = kv.keys().buffer().contents().as_ptr() as *mut u16;
            let vp = kv.values().buffer().contents().as_ptr() as *mut u16;
            for i in 0..total {
                // SAFETY: os buffers têm `total` elementos bf16 e ninguém os usa em paralelo.
                unsafe {
                    *kp.add(i) = bf16_bits(rng.unit() * 2.0);
                    *vp.add(i) = bf16_bits(rng.unit());
                }
            }
        }
        kv.set_len(kv_len)?;
        let mut q = arena.alloc_f32(ROWS * heads * hd)?;
        let qd: Vec<f32> = (0..q.elements()).map(|_| rng.unit() * 1.5).collect();
        q.fill_f32(&qd);
        let mut ids = arena.alloc(ROWS * TOP_K, ElementType::U32)?;
        let mut valid = arena.alloc(ROWS * TOP_K, ElementType::U32)?;
        {
            let id_b = ids.as_bytes_mut();
            let mut sel = Vec::new();
            let same = std::env::var("LLMH_IDXQ_LISTS").map(|v| v == "same").unwrap_or(false);
            let mut rng_rows = Lcg(0x77);
            for r in 0..ROWS {
                if same {
                    rng_rows = Lcg(0x77);
                }
                let rng = &mut rng_rows;
                let visible = kv_len - ROWS + r + 1;
                let complete = if same { (kv_len - ROWS + 1) / 4 } else { visible / 4 };
                // Listas crescentes: os 16 blocos mais recentes + sorteio do resto.
                sel.clear();
                let mut mark = vec![false; complete];
                for b in complete.saturating_sub(16)..complete {
                    mark[b] = true;
                }
                let mut n = mark.iter().filter(|m| **m).count();
                while n < TOP_K.min(complete) {
                    let b = (rng.next() as usize) % complete;
                    if !mark[b] {
                        mark[b] = true;
                        n += 1;
                    }
                }
                sel.extend((0..complete).filter(|&b| mark[b]).map(|b| b as u32));
                for s in 0..TOP_K {
                    let idx = r * TOP_K + s;
                    id_b[idx * 4..idx * 4 + 4].copy_from_slice(&sel[s].to_le_bytes());
                }
            }
            let va_b = valid.as_bytes_mut();
            for i in 0..ROWS * TOP_K {
                va_b[i * 4..i * 4 + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        let keys = kv.keys().clone();
        let values = kv.values().clone();
        let out_ref = arena.alloc_f32(ROWS * heads * hd)?;
        let base = SparseArgs {
            q: &q,
            keys: &keys,
            values: &values,
            out: &out_ref,
            block_ids: &ids,
            block_valid: &valid,
            heads,
            kv_heads,
            kv_len,
            rows: ROWS,
            top_k: TOP_K,
            ratio: 4,
        };
        let ref_us = gpu_us(&ctx, &pipelines, reps, |rec| k_attn::sdpa_sparse_gqa_shared(rec, &base))?;
        println!("IDXq sparse kv_len={kv_len} gqa_shared={:.1} us", ref_us);
        for (v, (name, _)) in gpu::prefill::idxq::SPARSE_KERNELS.iter().enumerate() {
            let out = arena.alloc_f32(ROWS * heads * hd)?;
            let args = SparseArgs { out: &out, ..base };
            let us = gpu_us(&ctx, &pipelines, reps, |rec| gpu::prefill::idxq::sdpa_sparse_shared(rec, &args, Some(v)))?;
            let diffs = out
                .as_f32()
                .iter()
                .zip(out_ref.as_f32())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "IDXq sparse kv_len={kv_len} {name}={us:.1} us ratio={:.3} bit_diffs={diffs}",
                us / ref_us
            );
            ensure!(diffs == 0 || name.contains("abl"), "{name} divergiu de k_attn_sparse_gqa_shared ({diffs} valores)");
        }
    }
    Ok(())
}

const PROBE_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void probe_simd_sum(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const float v = x[gid];
    const float hw = simd_sum(v);
    float a = v;
    a += simd_shuffle_xor(a, 16u); a += simd_shuffle_xor(a, 8u); a += simd_shuffle_xor(a, 4u);
    a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u);
    float b = v;
    b += simd_shuffle_xor(b, 1u); b += simd_shuffle_xor(b, 2u); b += simd_shuffle_xor(b, 4u);
    b += simd_shuffle_xor(b, 8u); b += simd_shuffle_xor(b, 16u);
    float c = v;
    c = c + simd_shuffle_down(c, 16u); c = c + simd_shuffle_down(c, 8u); c = c + simd_shuffle_down(c, 4u);
    c = c + simd_shuffle_down(c, 2u); c = c + simd_shuffle_down(c, 1u);
    c = simd_broadcast(c, 0u);
    out[gid * 4u + 0u] = hw;
    out[gid * 4u + 1u] = a;
    out[gid * 4u + 2u] = b;
    out[gid * 4u + 3u] = c;
}
"#;

/// Descobre a ordem da árvore do `simd_sum` do hardware (para reproduzir
/// bit a bit com shuffles).
#[test]
#[ignore = "requires Metal GPU"]
fn idxq_simd_sum_order_probe() -> Result<()> {
    use backend::{DispatchShape, PipelineCache, PipelineKey};
    let ctx = MetalContext::new()?;
    let pipelines = PipelineCache::new(&ctx, PROBE_SRC)?;
    let mut arena = Arena::new(&ctx.device);
    const N: usize = 32 * 65536;
    let mut x = arena.alloc_f32(N)?;
    let out = arena.alloc_f32(N * 4)?;
    let mut rng = Lcg(0xdead_beef);
    let xs: Vec<f32> = (0..N)
        .map(|_| {
            let e = (rng.next() % 40) as i32 - 20;
            rng.unit() * 2f32.powi(e)
        })
        .collect();
    x.fill_f32(&xs);
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    rec.dispatch(
        &PipelineKey::new("probe_simd_sum"),
        &[(x.buffer(), x.offset()), (out.buffer(), out.offset())],
        &[],
        2,
        DispatchShape::linear(N / 256, 256),
    )?;
    rec.commit_and_wait()?;
    let o = out.as_f32();
    let mut diff = [0usize; 3];
    for i in 0..N {
        for k in 0..3 {
            if o[i * 4].to_bits() != o[i * 4 + 1 + k].to_bits() {
                diff[k] += 1;
            }
        }
    }
    println!("IDXq simd_sum probe: N={N} diffs xor16..1={} xor1..16={} down16..1={}", diff[0], diff[1], diff[2]);
    Ok(())
}
