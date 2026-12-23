//! IDXq — ordem da redução do `simd_sum` do hardware.
//!
//! `idxq_simd_sum_order_probe` compara `simd_sum(x)` com três árvores
//! explícitas de shuffles. No M3 Max o `simd_sum` é bit a bit igual à
//! borboleta `x += simd_shuffle_xor(x, d)` com d = 1, 2, 4, 8, 16 (0 diferenças
//! em 2M amostras; as outras ordens diferem em ~59%). Isso permite reescrever
//! reduções (por exemplo, a redução transposta de 8 scores com 9 shuffles)
//! sem mudar um bit. As 16 variantes bit a bit (mais 7 ablações) da atenção esparsa de prefill que usaram
//! esse fato ficaram mais lentas que a original (relatório IDXq).
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_sparse \
//!     -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(target_os = "macos")]

use anyhow::Result;
use backend::{MetalContext, Recorder};
use gpu::arena::Arena;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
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
    println!(
        "IDXq simd_sum probe: N={N} diffs xor16..1={} xor1..16={} down16..1={}",
        diff[0], diff[1], diff[2]
    );
    Ok(())
}
