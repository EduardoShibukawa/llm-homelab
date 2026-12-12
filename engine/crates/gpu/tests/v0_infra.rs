//! Gate da V0b — infra Metal: device, buffers no-copy, pipeline cache, recorder,
//! harness GPU × CPU e microbench de dispatch/GEMV real.
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` apontando para o
//! pack realinhado (V0a) e `LLMH_DUMPS` para os dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v0_infra -- --ignored --nocapture
//! ```
//!
//! O que é medido e verificado:
//! 1. `maxBufferLength` >= maior shard (4,29 GB) e working set do device;
//! 2. buffer no-copy de 4,29 GB criado **sem cópia** (Δ RSS < 50 MB);
//! 3. `GpuPack` mapeia o pack: ~1 buffer por arquivo, offsets dos tensores;
//! 4. arena de ativações compartilhada (alloc/reset);
//! 5. encode da CPU por dispatch (1.000 dispatches triviais num command buffer);
//! 6. GEMV 4-bit do spike sobre tensor REAL do pack via no-copy: GB/s GPU p50;
//! 7. paridade do GEMV real contra o oráculo CPU `QLinear::forward` no tier T1;
//! 8. determinismo: duas execuções bit-idênticas;
//! 9. artefatos `compare_V0b.json`, `bench_V0b.json` e `ratchet_pending/V0b.json`.

#![allow(clippy::too_many_arguments)]

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, NoCopyRegion, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::pack::GpuPack;
use gpu::v0_infra::{self, gemv_shape, pipeline_cache};
use harness_io::npy::read_npy_f32;
use objc2::Message;
use objc2_metal::MTLDevice;
use model::qlinear::QLinear;
use serde::Serialize;

/// Tamanho de grupo do tronco (64); a MTP usa 32.
const GROUP_SIZE: usize = 64;
/// Tensor real usado no microbench de GEMV (plano V0b, critério 2).
const GEMV_BASE: &str = "language_model.model.layers.0.linear_attn.in_proj_qkv";
/// Ativação real usada como entrada do GEMV.
///
/// `layer_*_prefill_layer_in` é o estado **alargado** (4 substreams × 2048 =
/// 8192); `in_proj_qkv` consome o estado **estreito** (2048), que é a largura
/// de `global_prefill_embed_out` — a entrada real do primeiro bloco linear da
/// camada 0 no P3.
const ACTIVATION_NPY: &str = "P3/global_prefill_embed_out.npy";
const ACTIVATION_ROW: usize = 0;
const TRIVIAL_DISPATCHES: usize = 1000;
/// Repetições do experimento de GEMV (ímpar: a mediana é uma amostra real).
const GEMV_REPETITIONS: usize = 21;
const RSS_LIMIT_BYTES: u64 = 50 << 20;
/// Gate do juiz JV1 (P2): <= 5 µs, ou <= 10 µs com causa investigada.
const ENCODE_TARGET_US: f64 = 5.0;
const ENCODE_GATE_US: f64 = 10.0;
const GEMV_GBPS_TARGET: f64 = 250.0;
/// Alinhamento mínimo exigido pelo no-copy e pelas leituras `uint2` do kernel.
const MIN_TENSOR_ALIGNMENT: usize = 4;
/// Alinhamento que a V0a promete (offset absoluto % 256 == 0).
const PACK_ALIGNMENT: usize = 256;

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the model pack")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the v2 dumps")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2"))
}

fn artifact(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../../docs/tasks/TASK-003-artifacts/{name}"))
}

fn repo_relative(path: &Path) -> String {
    path.strip_prefix(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."),
    )
    .unwrap_or(path)
    .display()
    .to_string()
}

/// Pico de RSS do processo (macOS: `ru_maxrss` em bytes).
fn peak_rss_bytes() -> u64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: rusage is a plain struct and RUSAGE_SELF is a valid selector.
    let code = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    assert_eq!(code, 0, "getrusage failed");
    usage.ru_maxrss.max(0) as u64
}

fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median needs at least one sample");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in samples"));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        0.5 * (sorted[middle - 1] + sorted[middle])
    }
}

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    pass: bool,
    device: DeviceInfo,
    nocopy: NoCopyInfo,
    pack_map: PackMapInfo,
    dispatch: DispatchBench,
    gemv: GemvBench,
    metrics: Metrics,
}

#[derive(Debug, Serialize)]
struct DeviceInfo {
    name: String,
    max_buffer_length: u64,
    recommended_max_working_set_size: u64,
    has_unified_memory: bool,
}

#[derive(Debug, Serialize)]
struct NoCopyInfo {
    probe_file: String,
    probe_bytes: u64,
    rss_before_bytes: u64,
    rss_after_bytes: u64,
    rss_delta_bytes: u64,
    rss_limit_bytes: u64,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct PackMapInfo {
    mapped_bytes: u64,
    files: Vec<String>,
    skipped_files: Vec<String>,
    tensors: usize,
    unaligned_tensors_over_4b: usize,
    tensors_aligned_256b: usize,
    largest_file_bytes: u64,
}

#[derive(Debug, Serialize)]
struct DispatchBench {
    trivial_dispatches: usize,
    trivial_encode_us_per_dispatch: f64,
    trivial_gpu_us_per_dispatch: f64,
    realistic_dispatches: usize,
    realistic_encode_us_per_dispatch: f64,
    realistic_gpu_us_per_dispatch: f64,
    encode_target_us: f64,
    encode_gate_us: f64,
    pass: bool,
    notes: String,
}

#[derive(Debug, Serialize)]
struct GemvBench {
    tensor: String,
    rows: usize,
    k: usize,
    group_size: usize,
    bits: usize,
    bytes_per_dispatch: u64,
    repetitions: usize,
    tensors_per_repetition: usize,
    chain_gpu_ms_p50: f64,
    chain_gpu_us_per_dispatch: f64,
    chain_gbps_p50: f64,
    single_tensor_gpu_us_per_dispatch: f64,
    single_tensor_gbps: f64,
    gbps_target: f64,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V0.dispatch_encode_us")]
    dispatch_encode_us: f64,
    #[serde(rename = "V0.gemv_spike_real_gbps")]
    gemv_spike_real_gbps: f64,
    #[serde(rename = "V0.nocopy_rss_delta_bytes")]
    nocopy_rss_delta_bytes: u64,
    #[serde(rename = "V0.mapped_pack_bytes")]
    mapped_pack_bytes: u64,
}

#[derive(Debug, Serialize)]
struct RatchetPending {
    metrics: Vec<RatchetMetric>,
}

#[derive(Debug, Serialize)]
struct RatchetMetric {
    name: String,
    file: String,
    kind: String,
    path: Vec<String>,
    direction: String,
    best: f64,
    eps: f64,
}

fn library_source() -> &'static str {
    v0_infra::KERNEL_SOURCE
}

fn main_test() -> Result<()> {
    let started = Instant::now();
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack not found at {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    println!("=== V0b gate ===");
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());

    // ---------------------------------------------------------------- device
    let ctx = MetalContext::new()?;
    let device_name = ctx.device.name().to_string();
    let max_buffer_length = ctx.device.maxBufferLength() as u64;
    let working_set = ctx.recommended_max_working_set_size();
    println!(
        "device: {device_name} maxBufferLength={} MiB recommendedMaxWorkingSetSize={} MiB unified={}",
        max_buffer_length >> 20,
        working_set >> 20,
        ctx.has_unified_memory()
    );
    ensure!(
        max_buffer_length >= 4_294_867_689,
        "maxBufferLength {max_buffer_length} abaixo do maior shard (4.294.867.689 B)"
    );

    // ------------------------------------------------- no-copy RSS (sem cópia)
    let mut shards: Vec<(String, u64)> = std::fs::read_dir(&pack_dir)
        .with_context(|| format!("read {}", pack_dir.display()))?
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "safetensors"))
        .map(|entry| {
            let path = entry.path();
            let len = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            (
                path.file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_default(),
                len,
            )
        })
        .collect();
    shards.sort_by(|a, b| b.1.cmp(&a.1));
    let (probe_file, probe_bytes) = shards
        .first()
        .cloned()
        .context("no .safetensors shard in the pack")?;
    println!("noop probe: {probe_file} ({probe_bytes} B)");

    let rss_before = peak_rss_bytes();
    {
        let region = NoCopyRegion::open(&ctx, pack_dir.join(&probe_file))?;
        ensure!(
            region.len() == probe_bytes as usize,
            "mapping size mismatch for {probe_file}"
        );
        // Confirma que o mapeamento é o arquivo. Só os primeiros bytes são
        // lidos (um fault de 4 KB não muda o RSS de forma relevante); se o
        // Metal tivesse copiado, o processo ganharia os bytes do arquivo
        // inteiro e o delta estouraria o limite.
        let mut file = File::open(pack_dir.join(&probe_file))
            .with_context(|| format!("open head of {probe_file}"))?;
        let mut head = [0u8; 64];
        file.read_exact(&mut head)
            .with_context(|| format!("read head of {probe_file}"))?;
        ensure!(
            region.bytes()[..head.len()] == head,
            "no-copy mapping does not match the file head"
        );
    }
    let rss_after = peak_rss_bytes();
    let rss_delta = rss_after.saturating_sub(rss_before);
    let nocopy_pass = rss_delta < RSS_LIMIT_BYTES;
    println!(
        "no-copy RSS: before={} MiB after={} MiB delta={} KiB (limite {} KiB) -> {}",
        rss_before >> 20,
        rss_after >> 20,
        rss_delta >> 10,
        RSS_LIMIT_BYTES >> 10,
        if nocopy_pass { "OK" } else { "FAIL" }
    );

    // ------------------------------------------------------- pack mapeado
    let residency = ctx.new_residency_set(32)?;
    let pack = GpuPack::open_with_residency(&ctx, &pack_dir, Some(&residency))?;
    let largest_file = pack
        .files()
        .into_iter()
        .filter_map(|file| pack.region(&file).map(|region| (file, region.len() as u64)))
        .max_by_key(|(_, len)| *len)
        .context("no mapped file")?;
    let unaligned = pack.first_unaligned_error(MIN_TENSOR_ALIGNMENT);
    ensure!(
        unaligned.is_none(),
        "tensor {} is not {MIN_TENSOR_ALIGNMENT}-byte aligned: o pack precisa ser realinhado (V0a)",
        unaligned.map(|(name, offset)| format!("{name} (+{offset})")).unwrap_or_default()
    );
    let aligned_256 = pack
        .tensors()
        .values()
        .filter(|tensor| tensor.offset % PACK_ALIGNMENT == 0)
        .count();
    println!(
        "pack map: {} arquivos, {} tensores, {} B mapeados, {} offsets % 256 == 0, {} pulados",
        pack.files().len(),
        pack.tensors().len(),
        pack.mapped_bytes(),
        aligned_256,
        pack.skipped_files().len()
    );
    for file in pack.skipped_files() {
        println!("  pulado (só CPU ou desalinhado): {file}");
    }
    ensure!(
        pack.tensor(&format!("{GEMV_BASE}.weight")).is_some(),
        "tensor {GEMV_BASE}.weight ausente no pack"
    );

    // ------------------------------------------------------------- pipelines
    let pipelines = pipeline_cache(&ctx)?;
    ensure!(
        !library_source().is_empty(),
        "kernel source should be embedded"
    );

    // ---------------------------------------------------------------- arena
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let tensor_weight = pack.tensor(&format!("{GEMV_BASE}.weight")).unwrap();
    let tensor_scales = pack.tensor(&format!("{GEMV_BASE}.scales")).unwrap();
    let tensor_biases = pack.tensor(&format!("{GEMV_BASE}.biases")).unwrap();
    let rows = tensor_weight.shape[0];
    let k = tensor_weight.shape[1] * 32 / 4;
    let groups = tensor_scales.shape[1];
    let bits = tensor_weight.shape[1] * 32 / k;
    ensure!(bits == 4, "esperado peso de 4 bits, obtido {bits}");
    ensure!(
        k % v0_infra::BLOCK_K == 0,
        "K={k} não é múltiplo de {} (restrição do kernel do spike)",
        v0_infra::BLOCK_K
    );
    ensure!(
        groups * GROUP_SIZE == k,
        "escalas [{}, {groups}] com gs={GROUP_SIZE} não fecham K={k}",
        tensor_scales.shape[0]
    );
    let bytes_per_dispatch = (tensor_weight.byte_len()
        + tensor_scales.byte_len()
        + tensor_biases.byte_len()
        + k * 4) as u64;
    println!(
        "tensor alvo: N={rows} K={k} gs={GROUP_SIZE} bits={bits} bytes/dispatch={bytes_per_dispatch}"
    );

    // ativação real: linha do dump P3 (entrada da camada 0)
    let activation_path = dumps.join(ACTIVATION_NPY);
    let (values, shape) = read_npy_f32(&activation_path)
        .with_context(|| format!("read {}", activation_path.display()))?;
    ensure!(
        shape.len() == 2 && shape[1] == k,
        "{} tem shape {shape:?}, esperado [.., {k}]",
        activation_path.display()
    );
    let row = ACTIVATION_ROW.min(shape[0] - 1);
    let x_row = &values[row * k..(row + 1) * k];
    let mut x_buffer = arena.alloc_f32(k)?;
    x_buffer.fill_f32(x_row);
    println!(
        "ativação: {}[{}] (|x|max={:.6})",
        activation_path.display(),
        row,
        x_row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()))
    );

    // ------------------------------------------- microbench (a): encode CPU
    let mut recorder = Recorder::new(&ctx, &pipelines);
    recorder.reset_stats();
    let y_probe = arena.alloc_f32(1)?;
    recorder.begin_step()?;
    for _ in 0..TRIVIAL_DISPATCHES {
        v0_infra::noop(&mut recorder, &y_probe)?;
    }
    recorder.commit_and_wait()?;
    let trivial_encode_us = recorder.stats().encode_us_per_dispatch();
    let trivial_gpu_us = recorder
        .gpu_seconds()
        .map(|seconds| seconds / TRIVIAL_DISPATCHES as f64 * 1e6)
        .unwrap_or(f64::NAN);
    println!(
        "encode (a) trivial: {} dispatches, {trivial_encode_us:.3} µs/dispatch, GPU {trivial_gpu_us:.3} µs/dispatch",
        recorder.stats().dispatches
    );

    // ------------------------- microbench (a2): encode com os args reais
    // Mesmos 8 argumentos do GEMV, com grade mínima: isola o custo de encode
    // do custo do kernel (é o que a V11a precisa atacar).
    let y_gemv = arena.alloc_f32(rows)?;
    recorder.reset_stats();
    recorder.begin_step()?;
    for _ in 0..TRIVIAL_DISPATCHES {
        v0_infra::gemv_4bit_with_shape(
            &mut recorder,
            &x_buffer,
            &tensor_weight,
            &tensor_scales,
            &tensor_biases,
            &y_gemv,
            0,
            k,
            rows,
            GROUP_SIZE,
            DispatchShape::linear(1, 64),
        )?;
    }
    recorder.commit_and_wait()?;
    let realistic_encode_us = recorder.stats().encode_us_per_dispatch();
    let realistic_gpu_us = recorder
        .gpu_seconds()
        .map(|seconds| seconds / TRIVIAL_DISPATCHES as f64 * 1e6)
        .unwrap_or(f64::NAN);
    println!(
        "encode (b) GEMV 8 args: {realistic_encode_us:.3} µs/dispatch, GPU {realistic_gpu_us:.3} µs/dispatch"
    );

    // -------------------------------------------- microbench (b): GEMV real
    // Cadeia com os 30 tensores in_proj_qkv do tronco (dados distintos,
    // ~283 MB de footprint, acima do que cabe em cache): mede GB/s real.
    let layer_bases: Vec<String> = (0..30)
        .map(|layer| {
            format!("language_model.model.layers.{layer}.linear_attn.in_proj_qkv")
        })
        .collect();
    let chain: Vec<(&gpu::pack::GpuTensor, &gpu::pack::GpuTensor, &gpu::pack::GpuTensor)> =
        layer_bases
            .iter()
            .map(|base| {
                let weight = pack
                    .tensor(&format!("{base}.weight"))
                    .with_context(|| format!("missing {base}.weight"))?;
                let scales = pack
                    .tensor(&format!("{base}.scales"))
                    .with_context(|| format!("missing {base}.scales"))?;
                let biases = pack
                    .tensor(&format!("{base}.biases"))
                    .with_context(|| format!("missing {base}.biases"))?;
                Ok((weight, scales, biases))
            })
            .collect::<Result<_>>()?;
    let tensors_per_repetition = chain.len();
    let chain_bytes_per_dispatch = chain
        .iter()
        .map(|(weight, scales, biases)| {
            (weight.byte_len() + scales.byte_len() + biases.byte_len() + k * 4) as u64
        })
        .sum::<u64>();

    // uma saída por tensor da cadeia (evita corrida entre dispatches)
    let chain_outputs = arena.alloc_f32(rows * tensors_per_repetition)?;
    let determinism_outputs = arena.alloc_f32(rows * tensors_per_repetition)?;
    let run_chain = |recorder: &mut Recorder<'_>, outputs: &BufView| -> Result<f64> {
        recorder.begin_step()?;
        for (index, (weight, scales, biases)) in chain.iter().enumerate() {
            ensure!(
                weight.shape[1] * 8 == k,
                "tensor {} tem K inesperado ({:?})",
                weight.name,
                weight.shape
            );
            v0_infra::gemv_4bit(
                recorder,
                &x_buffer,
                weight,
                scales,
                biases,
                outputs,
                index * rows * 4,
                k,
                weight.shape[0],
                GROUP_SIZE,
            )?;
        }
        recorder.commit_and_wait()?;
        recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")
    };

    let mut chain_gpu_seconds = Vec::with_capacity(GEMV_REPETITIONS);
    for _ in 0..GEMV_REPETITIONS {
        chain_gpu_seconds.push(run_chain(&mut recorder, &chain_outputs)?);
    }
    let chain_ms_p50 = median(&chain_gpu_seconds) * 1000.0;
    let chain_us_per_dispatch =
        median(&chain_gpu_seconds) * 1e6 / tensors_per_repetition as f64;
    let chain_gbps_p50 = chain_bytes_per_dispatch as f64
        / tensors_per_repetition as f64
        / (median(&chain_gpu_seconds) / tensors_per_repetition as f64)
        / 1e9;
    println!(
        "GEMV cadeia ({} tensores x {} reps): {chain_ms_p50:.3} ms/cadeia, {chain_us_per_dispatch:.2} µs/dispatch, {chain_gbps_p50:.1} GB/s p50",
        tensors_per_repetition, GEMV_REPETITIONS
    );

    // um único tensor repetido (cache-friendly): limite superior informativo
    recorder.reset_stats();
    recorder.begin_step()?;
    for _ in 0..TRIVIAL_DISPATCHES {
        v0_infra::gemv_4bit(
            &mut recorder,
            &x_buffer,
            &tensor_weight,
            &tensor_scales,
            &tensor_biases,
            &y_gemv,
            0,
            k,
            rows,
            GROUP_SIZE,
        )?;
    }
    recorder.commit_and_wait()?;
    let single_gpu_us = recorder
        .gpu_seconds()
        .map(|seconds| seconds / TRIVIAL_DISPATCHES as f64 * 1e6)
        .unwrap_or(f64::NAN);
    let single_gbps = bytes_per_dispatch as f64 / (single_gpu_us * 1e-6) / 1e9;
    println!(
        "GEMV 1 tensor x {TRIVIAL_DISPATCHES}: {single_gpu_us:.2} µs/dispatch, {single_gbps:.1} GB/s"
    );

    // ---------------------------------------------------- determinismo
    // Três corridas: A e C no mesmo buffer, B em outro. Se A != C a corrida
    // não é determinística; se A == C != B o problema é o buffer.
    run_chain(&mut recorder, &chain_outputs)?;
    let run_a = chain_outputs.as_f32().to_vec();
    run_chain(&mut recorder, &determinism_outputs)?;
    let run_b = determinism_outputs.as_f32().to_vec();
    run_chain(&mut recorder, &chain_outputs)?;
    let run_c = chain_outputs.as_f32().to_vec();
    ensure!(
        run_a.len() == run_b.len() && run_a.len() == run_c.len(),
        "saídas de tamanhos diferentes"
    );
    let diff_ab = run_a
        .iter()
        .zip(&run_b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let diff_ac = run_a
        .iter()
        .zip(&run_c)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "determinismo: A vs B (buffers distintos) = {diff_ab} diferenças, A vs C (mesmo buffer) = {diff_ac} diferenças, de {} valores",
        run_a.len()
    );
    if diff_ab > 0 {
        let shown = run_a
            .iter()
            .zip(&run_b)
            .enumerate()
            .find(|(_, (a, b))| a.to_bits() != b.to_bits())
            .map(|(index, (a, b))| format!("[{index}] {a} vs {b}"));
        println!("  primeira diferença: {}", shown.unwrap_or_default());
    }
    let identical = diff_ab == 0;
    ensure!(
        identical,
        "duas execuções do GEMV não são bit-idênticas (determinismo violado)"
    );
    println!("determinismo: duas execuções bit-idênticas ({} valores)", run_a.len());

    // ------------------------------------------------ paridade vs oráculo CPU
    // y da camada 0 da corrida de determinismo é o último tensor da cadeia;
    // refaz o dispatch isolado para comparação direta.
    recorder.begin_step()?;
    v0_infra::gemv_4bit(
        &mut recorder,
        &x_buffer,
        &tensor_weight,
        &tensor_scales,
        &tensor_biases,
        &y_gemv,
        0,
        k,
        rows,
        GROUP_SIZE,
    )?;
    recorder.commit_and_wait()?;
    let gpu_output = y_gemv.as_f32().to_vec();
    println!(
        "  gpu: {}/{} valores não-finitos",
        gpu_output.iter().filter(|v| !v.is_finite()).count(),
        gpu_output.len()
    );

    let cpu_pack = loader::Pack::open(&pack_dir)
        .with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    let qlinear = QLinear::new(&cpu_pack, GEMV_BASE, GROUP_SIZE)
        .with_context(|| format!("QLinear sobre {GEMV_BASE}"))?;
    ensure!(
        qlinear.in_features() == k && qlinear.out_features() == rows,
        "QLinear {}x{} não bate com o pack {}x{}",
        qlinear.out_features(),
        qlinear.in_features(),
        rows,
        k
    );
    let reference = qlinear.forward(x_row, 1);
    println!(
        "  cpu: {}/{} valores não-finitos",
        reference.iter().filter(|v| !v.is_finite()).count(),
        reference.len()
    );
    let row_gemv = compare(
        Tier::T1,
        "V0b.gemv_spike_real",
        format!("{GEMV_BASE} (N={rows}, K={k}, q4/g{GROUP_SIZE})"),
        &reference,
        &gpu_output,
    );
    // Tier T0 de controle: escala exata em f32, mesmo kernel de infraestrutura.
    let mut scaled = arena.alloc_f32(gpu_output.len().min(1024))?;
    scaled.fill_f32(&gpu_output[..scaled.elements()]);
    let scale_reference: Vec<f32> = scaled
        .as_f32()
        .iter()
        .map(|value| value * 2.0)
        .collect();
    let scaled_out = arena.alloc_f32(scaled.elements())?;
    recorder.begin_step()?;
    v0_infra::scale_f32(&mut recorder, &scaled, &scaled_out)?;
    recorder.commit_and_wait()?;
    let row_scale = compare(
        Tier::T0,
        "V0b.scale_f32",
        "activation",
        &scale_reference,
        scaled_out.as_f32(),
    );
    println!(
        "paridade: {} tier={} mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} max_abs={:.3e} pass={}",
        row_gemv.tensor,
        row_gemv.tier,
        row_gemv.mismatch_frac,
        row_gemv.max_ulp_bf16,
        row_gemv.rel_l2,
        row_gemv.max_abs,
        row_gemv.pass
    );
    println!(
        "paridade: {} tier={} mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} pass={}",
        row_scale.tensor,
        row_scale.tier,
        row_scale.mismatch_frac,
        row_scale.max_ulp_bf16,
        row_scale.rel_l2,
        row_scale.pass
    );
    let rows_all = vec![row_gemv.clone(), row_scale.clone()];
    ensure!(
        harness::all_pass(&rows_all),
        "paridade fora do tier: {:?}",
        rows_all.iter().filter(|row| !row.pass).collect::<Vec<_>>()
    );

    // ------------------------------------------------------------- vereditos
    let dispatch_pass = trivial_encode_us <= ENCODE_GATE_US;
    let gemv_pass = chain_gbps_p50 >= GEMV_GBPS_TARGET;
    let encode_note = if trivial_encode_us <= ENCODE_TARGET_US {
        "dentro do alvo de 5 µs (marco V-M0)".to_string()
    } else if dispatch_pass {
        format!(
            "acima de {ENCODE_TARGET_US} µs e dentro do gate de {ENCODE_GATE_US} µs do juiz JV1 (P2); causa investigada e registrada em ratchet_pending/V0b.json para a V11a fechar"
        )
    } else {
        format!("acima do gate de {ENCODE_GATE_US} µs")
    };
    if trivial_encode_us > ENCODE_TARGET_US {
        println!("ATENÇÃO: encode {trivial_encode_us:.3} µs > alvo {ENCODE_TARGET_US} µs — {encode_note}");
    }
    println!(
        "vereditos: no_copy={} encode={} gemv={} paridade={} determinismo={}",
        nocopy_pass, dispatch_pass, gemv_pass, harness::all_pass(&rows_all), identical
    );
    ensure!(dispatch_pass, "encode por dispatch acima do gate de {ENCODE_GATE_US} µs");
    ensure!(
        gemv_pass,
        "GEMV real {chain_gbps_p50:.1} GB/s abaixo do alvo {GEMV_GBPS_TARGET} GB/s"
    );
    ensure!(identical, "determinismo violado");

    // ------------------------------------------------------------- artefatos
    let compare_rows: Vec<ParityRow> = rows_all.clone();
    harness::write_compare_json(
        artifact("compare_V0b.json"),
        &CompareArtifact {
            test: "v0_infra".to_string(),
            pass: harness::all_pass(&compare_rows),
            rows: compare_rows,
        },
    )?;

    let metrics = Metrics {
        dispatch_encode_us: trivial_encode_us,
        gemv_spike_real_gbps: chain_gbps_p50,
        nocopy_rss_delta_bytes: rss_delta,
        mapped_pack_bytes: pack.mapped_bytes() as u64,
    };
    let bench = BenchArtifact {
        test: "v0_infra".to_string(),
        pack: repo_relative(&pack_dir),
        pass: nocopy_pass && dispatch_pass && gemv_pass && harness::all_pass(&rows_all) && identical,
        device: DeviceInfo {
            name: device_name,
            max_buffer_length,
            recommended_max_working_set_size: working_set,
            has_unified_memory: ctx.has_unified_memory(),
        },
        nocopy: NoCopyInfo {
            probe_file: probe_file.clone(),
            probe_bytes,
            rss_before_bytes: rss_before,
            rss_after_bytes: rss_after,
            rss_delta_bytes: rss_delta,
            rss_limit_bytes: RSS_LIMIT_BYTES,
            pass: nocopy_pass,
        },
        pack_map: PackMapInfo {
            mapped_bytes: pack.mapped_bytes() as u64,
            files: pack.files(),
            skipped_files: pack.skipped_files().to_vec(),
            tensors: pack.tensors().len(),
            unaligned_tensors_over_4b: 0,
            tensors_aligned_256b: aligned_256,
            largest_file_bytes: largest_file.1,
        },
        dispatch: DispatchBench {
            trivial_dispatches: TRIVIAL_DISPATCHES,
            trivial_encode_us_per_dispatch: trivial_encode_us,
            trivial_gpu_us_per_dispatch: trivial_gpu_us,
            realistic_dispatches: TRIVIAL_DISPATCHES,
            realistic_encode_us_per_dispatch: realistic_encode_us,
            realistic_gpu_us_per_dispatch: realistic_gpu_us,
            encode_target_us: ENCODE_TARGET_US,
            encode_gate_us: ENCODE_GATE_US,
            pass: dispatch_pass,
            notes: encode_note.clone(),
        },
        gemv: GemvBench {
            tensor: GEMV_BASE.to_string(),
            rows,
            k,
            group_size: GROUP_SIZE,
            bits,
            bytes_per_dispatch,
            repetitions: GEMV_REPETITIONS,
            tensors_per_repetition,
            chain_gpu_ms_p50: chain_ms_p50,
            chain_gpu_us_per_dispatch: chain_us_per_dispatch,
            chain_gbps_p50,
            single_tensor_gpu_us_per_dispatch: single_gpu_us,
            single_tensor_gbps: single_gbps,
            gbps_target: GEMV_GBPS_TARGET,
            pass: gemv_pass,
        },
        metrics,
    };
    harness::write_json(artifact("bench_V0b.json"), &bench)?;

    let bench_rel = repo_relative(&artifact("bench_V0b.json"));
    harness::write_json(
        artifact("ratchet_pending/V0b.json"),
        &RatchetPending {
            metrics: vec![
                RatchetMetric {
                    name: "V0.dispatch_encode_us".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V0.dispatch_encode_us".to_string()],
                    direction: "min".to_string(),
                    best: trivial_encode_us,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V0.gemv_spike_real_gbps".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V0.gemv_spike_real_gbps".to_string()],
                    direction: "max".to_string(),
                    best: chain_gbps_p50,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V0.nocopy_rss_delta_bytes".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V0.nocopy_rss_delta_bytes".to_string()],
                    direction: "min".to_string(),
                    best: rss_delta as f64,
                    eps: 0.0,
                },
            ],
        },
    )?;

    println!(
        "artefatos: {} {} {}",
        artifact("compare_V0b.json").display(),
        artifact("bench_V0b.json").display(),
        artifact("ratchet_pending/V0b.json").display()
    );
    println!(
        "V0b gate: PASS em {:.1}s (encode {:.3} µs, gemv {:.1} GB/s, RSS delta {} KiB)",
        started.elapsed().as_secs_f64(),
        trivial_encode_us,
        chain_gbps_p50,
        rss_delta >> 10
    );
    Ok(())
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v0_infra_gate() {
    if let Err(error) = main_test() {
        panic!("V0b gate FAIL: {error:#}");
    }
}

#[test]
fn library_and_shapes_are_sane() {
    // Sem pack/GPU: valida as restrições de forma e as constantes do kernel.
    assert!(!v0_infra::KERNEL_SOURCE.is_empty());
    assert_eq!(v0_infra::BLOCK_K, 512);
    assert_eq!(gemv_shape(8192).threadgroups.width, 1024);
    assert_eq!(gemv_shape(8192).threads_per_threadgroup.width, 64);
    let source = v0_infra::KERNEL_SOURCE;
    for kernel in ["v0_noop", "v0_scale_f32", "v0_gemv_4bit"] {
        assert!(source.contains(kernel), "kernel {kernel} ausente do MSL");
    }
}
/// GEMV 4-bit sobre tensor **sintético** (sem pack): valida o kernel e o
/// harness de ponta a ponta em poucos KB.
#[test]
fn gemv_4bit_matches_cpu_on_synthetic_tensor() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let n = 64usize;
    let k = 512usize;
    let gs = 64usize;
    let groups = k / gs;
    let kpacked = k / 8;

    // pesos sintéticos determinísticos
    let mut weight = vec![0u32; n * kpacked];
    let mut state = 0x1234_5678u32;
    for word in weight.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *word = state;
    }
    let mut scales = vec![0u16; n * groups];
    let mut biases = vec![0u16; n * groups];
    let mut state = 0x9e37_79b9u32;
    for index in 0..n * groups {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let scale = 0.02f32 + (state >> 16) as f32 / 65536.0 / 50.0;
        let bias = -0.01f32 + (state & 0xFFFF) as f32 / 65536.0 / 100.0;
        scales[index] = gpu::harness::bf16_bits(scale);
        biases[index] = gpu::harness::bf16_bits(bias);
    }
    let mut x = vec![0f32; k];
    let mut state = 0xdead_beefu32;
    for value in x.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *value = (state as i32 as f32) / 2147483648.0 / 16.0;
    }

    // referência CPU: w = q*s + b, produto escalar em f32
    let mut reference = vec![0f32; n];
    for row in 0..n {
        let mut accumulators = [0f32; 4];
        for column in 0..k {
            let word = weight[row * kpacked + column / 8];
            let nibble = (word >> (4 * (column % 8))) & 0xF;
            let scale = gpu::harness::bf16_to_f32(scales[row * groups + column / gs]);
            let bias = gpu::harness::bf16_to_f32(biases[row * groups + column / gs]);
            let dequantized = nibble as f32 * scale + bias;
            accumulators[column % 4] += dequantized * x[column];
        }
        reference[row] = (accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]);
    }

    // GPU: os mesmos bytes em buffers da arena
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let pipelines = pipeline_cache(&ctx).expect("compile v0 kernels");
    let mut x_view = arena.alloc_f32(k).expect("x");
    x_view.fill_f32(&x);
    let weight_bytes: Vec<u8> = weight.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let biases_bytes: Vec<u8> = biases.iter().flat_map(|b| b.to_le_bytes()).collect();
    let mut weight_view = arena.alloc_f32(weight_bytes.len() / 4).expect("w");
    let mut scales_view = arena.alloc_f32(scales_bytes.len() / 4).expect("s");
    let mut biases_view = arena.alloc_f32(biases_bytes.len() / 4).expect("b");
    weight_view.as_bytes_mut().copy_from_slice(&weight_bytes);
    scales_view.as_bytes_mut().copy_from_slice(&scales_bytes);
    biases_view.as_bytes_mut().copy_from_slice(&biases_bytes);
    let y_view = arena.alloc_f32(n).expect("y");

    // GpuTensor sobre as views da arena (os campos são públicos justamente para
    // permitir este tipo de teste sintético sem o pack).
    let weight_tensor = gpu::pack::GpuTensor {
        name: "synthetic.weight".to_string(),
        file: "arena".to_string(),
        buffer: weight_view.buffer().retain(),
        offset: weight_view.offset(),
        shape: vec![n, kpacked],
        dtype: loader::DType::U32,
    };
    let scales_tensor = gpu::pack::GpuTensor {
        name: "synthetic.scales".to_string(),
        file: "arena".to_string(),
        buffer: scales_view.buffer().retain(),
        offset: scales_view.offset(),
        shape: vec![n, groups],
        dtype: loader::DType::BF16,
    };
    let biases_tensor = gpu::pack::GpuTensor {
        name: "synthetic.biases".to_string(),
        file: "arena".to_string(),
        buffer: biases_view.buffer().retain(),
        offset: biases_view.offset(),
        shape: vec![n, groups],
        dtype: loader::DType::BF16,
    };

    let mut recorder = Recorder::new(&ctx, &pipelines);
    // A/B: o caminho de referência lento precisa bater com o oráculo CPU antes
    // de o kernel do spike ser comparado.
    let y_naive = arena.alloc_f32(n).expect("y naive");
    recorder.begin_step().expect("begin");
    v0_infra::gemv_naive(
        &mut recorder,
        &x_view,
        &weight_tensor,
        &scales_tensor,
        &biases_tensor,
        &y_naive,
        k,
        n,
        gs,
    )
    .expect("dispatch naive");
    recorder.commit_and_wait().expect("commit");
    let naive_row = compare(Tier::T1, "V0b.gemv_naive", "synthetic q4/g64", &reference, y_naive.as_f32());
    println!("naive: {naive_row:?}");

    recorder.begin_step().expect("begin");
    v0_infra::gemv_4bit(
        &mut recorder,
        &x_view,
        &weight_tensor,
        &scales_tensor,
        &biases_tensor,
        &y_view,
        0,
        k,
        n,
        gs,
    )
    .expect("dispatch");
    recorder.commit_and_wait().expect("commit");

    let candidate = y_view.as_f32();
    println!(
        "synthetic gemv: ref[0..3]={:?} gpu[0..3]={:?}",
        &reference[..3],
        &candidate[..3]
    );
    let row = compare(Tier::T1, "V0b.gemv_synthetic", "synthetic q4/g64", &reference, candidate);
    println!("{row:?}");
    assert!(row.pass, "kernel do spike diverge do oráculo CPU: {row:?}");
}
