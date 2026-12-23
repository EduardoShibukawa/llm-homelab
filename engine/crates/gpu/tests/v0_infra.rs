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
//! 3. `GpuPack` mapeia o pack: um buffer por arquivo, offsets dos tensores;
//! 4. arena de ativações compartilhada (alloc/offset/reset);
//! 5. encode da CPU por dispatch (1.000 dispatches triviais num command buffer);
//! 6. GEMV 4-bit do spike sobre tensor REAL do pack via no-copy: GB/s GPU p50;
//! 7. paridade do GEMV real contra o oráculo CPU `QLinear::forward` (T1) e do
//!    caminho lento de referência (T0);
//! 8. determinismo: duas execuções bit-idênticas;
//! 9. artefatos `compare_V0b.json`, `bench_V0b.json` e `ratchet_pending/V0b.json`.
//!
//! Protocolo de tempo (plano V1 §2): **N = 3 processos, mediana**. O processo
//! pai sobe 3 filhos (`LLMH_V0B_CHILD=1`), cada um com aquecimento próprio e
//! `GEMV_REPETITIONS` amostras encadeadas; a mediana é o que vale para o gate.
//! Esse protocolo não é decoração: a primeira medição, com o pack frio no page
//! cache, deu 246 GB/s contra 335 GB/s com o pack quente.

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, NoCopyRegion, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::pack::{GpuPack, GpuTensor};
use gpu::v0_infra::{self, gemv_shape, pipeline_cache};
use harness_io::npy::read_npy_f32;
use model::qlinear::QLinear;
use objc2::Message;
use objc2_metal::{MTLDevice, MTLResidencySet};
use serde::Serialize;

/// Tamanho de grupo do tronco (64); a MTP usa 32.
const GROUP_SIZE: usize = 64;
/// Tensor real usado no microbench de GEMV (plano V0b, critério 2).
const GEMV_BASE: &str = "language_model.model.layers.0.linear_attn.in_proj_qkv";
/// Tensor da MTP (g32) usado na prova de lifetime: o handle escapa do pack e
/// continua legível pela CPU e pela GPU depois de o dono do mmap cair.
const ESCAPED_BASE: &str = "mtp.layers.0.self_attn.q_proj";
/// Group size da MTP (`mtplx_runtime.json -> mtp_quant_group_size`).
const MTP_GROUP_SIZE: usize = 32;
/// Ativação real usada como entrada do GEMV.
///
/// `layer_*_prefill_layer_in` é o estado **alargado** (4 substreams × 2048 =
/// 8192); `in_proj_qkv` consome o estado **estreito** (2048), que é a largura
/// de `global_prefill_embed_out` — a entrada real do primeiro bloco linear da
/// camada 0 no P3.
const ACTIVATION_NPY: &str = "P3/global_prefill_embed_out.npy";
const ACTIVATION_ROW: usize = 0;
const TRIVIAL_DISPATCHES: usize = 1000;
/// Amostras encadeadas de GEMV dentro de um processo (ímpar: a mediana é uma
/// amostra real).
const GEMV_REPETITIONS: usize = 21;
/// Cadeias de aquecimento antes de cronometrar (o pack esquenta no page cache).
const GEMV_WARMUP_CHAINS: usize = 2;
/// Processos independentes do protocolo de tempo do plano V1 §2.
const RUN_REPETITIONS: usize = 3;
const RSS_LIMIT_BYTES: u64 = 50 << 20;
/// Gate do juiz JV1 (P2): <= 5 µs, ou <= 10 µs com causa investigada.
const ENCODE_TARGET_US: f64 = 5.0;
const ENCODE_GATE_US: f64 = 10.0;
const GEMV_GBPS_TARGET: f64 = 250.0;
/// Alinhamento mínimo exigido pelo no-copy e pelas leituras `uint2` do kernel.
const MIN_TENSOR_ALIGNMENT: usize = 4;
/// Alinhamento que a V0a promete (offset absoluto % 256 == 0).
const PACK_ALIGNMENT: usize = 256;
/// Únicos arquivos que podem falhar o mapeamento sem derrubar o gate (P2).
const CPU_ONLY_TEST_FILES: [&str; 1] = ["ngram-table.safetensors"];
const CHILD_ENV: &str = "LLMH_V0B_CHILD";
const REPETITION_ENV: &str = "LLMH_V0B_REPETITION";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V0B_CHILD_ARTIFACT";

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
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../../docs/tasks/TASK-003-artifacts/{name}"))
}

fn repo_relative(path: &Path) -> String {
    path.strip_prefix(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Pico de RSS do processo (macOS: `ru_maxrss` em bytes).
fn peak_rss_bytes() -> u64 {
    // SAFETY: invariants upheld by caller; see surrounding context.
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

// ------------------------------------------------------------ artefatos
#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    pass: bool,
    protocol: ProtocolInfo,
    device: DeviceInfo,
    nocopy: NoCopyInfo,
    pack_map: PackMapInfo,
    dispatch: DispatchBench,
    gemv: GemvBench,
    metrics: Metrics,
    runs: Vec<RunMeasurement>,
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    chains_per_process: usize,
    median_of: Vec<String>,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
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
    skipped_non_cpu_only: Vec<String>,
    tensors: usize,
    index_tensors: usize,
    missing_index_tensors: usize,
    tensors_aligned_256b: usize,
    largest_file_bytes: u64,
}

/// Prova de lifetime (P1 do juiz): tensor clonado sobrevive ao dono do mmap.
#[derive(Debug, Serialize, serde::Deserialize)]
struct LifetimeInfo {
    escaped_tensor: String,
    escaped_bytes: usize,
    bytes_match_file_after_owner_drop: bool,
    gpu_read_after_owner_drop: String,
    owner_dropped_before_dispatch: bool,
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
    tensors_per_chain: usize,
    repetitions: usize,
    chain_gpu_ms_p50: f64,
    chain_gpu_us_per_dispatch: f64,
    chain_gbps_p50: f64,
    chain_gbps_min: f64,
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

/// Medição de um processo (filho): tudo que precisa de GPU/pack.
#[derive(Debug, Serialize, serde::Deserialize)]
struct RunMeasurement {
    repetition: usize,
    device: DeviceInfo,
    pass: bool,
    rss_before_bytes: u64,
    rss_after_bytes: u64,
    rss_delta_bytes: u64,
    mapped_bytes: u64,
    mapped_files: Vec<String>,
    mapped_tensors: usize,
    index_tensors: usize,
    missing_index_tensors: usize,
    tensors_aligned_256b: usize,
    skipped_files: Vec<String>,
    skipped_non_cpu_only: Vec<String>,
    largest_file_bytes: u64,
    lifetime: LifetimeInfo,
    gemv_rows: usize,
    gemv_k: usize,
    gemv_bytes_per_dispatch: u64,
    gemv_tensors_per_chain: usize,
    dispatch_encode_us: f64,
    dispatch_encode_us_realistic: f64,
    dispatch_gpu_us_trivial: f64,
    dispatch_gpu_us_realistic: f64,
    gemv_chain_gpu_ms_p50: f64,
    gemv_us_per_dispatch: f64,
    gemv_gbps_p50: f64,
    gemv_gbps_min: f64,
    gemv_gbps_single: f64,
    gemv_single_us_per_dispatch: f64,
    determinism_bit_identical: bool,
    parity_rows: Vec<ParityRow>,
}

fn main_test(repetition: usize) -> Result<RunMeasurement> {
    let started = Instant::now();
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack not found at {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    println!("=== V0b processo {repetition} ===");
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
    let (probe_file, probe_bytes) = GpuPack::largest_mappable_shard(&pack_dir)
        .context("nenhum shard mapeável no-copy no pack")?;
    println!("no-copy probe: {probe_file} ({probe_bytes} B)");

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
    // MTLResidencySet com todos os buffers de peso: o pack inteiro fica
    // residente enquanto o engine roda (plano V0b, item 1).
    let residency = ctx.new_residency_set(pack_file_count(&pack_dir)? + 1)?;
    let pack = GpuPack::open_with_residency(&ctx, &pack_dir, Some(&residency))?;
    let largest_file_bytes = pack
        .regions()
        .map(|region| region.len() as u64)
        .max()
        .unwrap_or(0);
    println!(
        "maior arquivo mapeado: {largest_file_bytes} B ({:.2} GiB)",
        largest_file_bytes as f64 / (1 << 30) as f64
    );
    // As adições só valem depois de `requestResidency` + `commit`.
    residency.requestResidency();
    residency.commit();
    let residency_bytes = residency.allocatedSize();
    ensure!(
        residency_bytes >= pack.mapped_bytes() as u64,
        "residency set tem {residency_bytes} B alocados para {} B de pack mapeado: os buffers de peso não foram adicionados",
        pack.mapped_bytes()
    );
    println!(
        "residency set: {residency_bytes} B alocados ({:.2} GiB de pack residente)",
        residency_bytes as f64 / (1 << 30) as f64
    );
    let unaligned = pack.first_unaligned_error(MIN_TENSOR_ALIGNMENT);
    ensure!(
        unaligned.is_none(),
        "tensor {} is not {MIN_TENSOR_ALIGNMENT}-byte aligned: o pack precisa ser realinhado (V0a)",
        unaligned
            .map(|(name, offset)| format!("{name} (+{offset})"))
            .unwrap_or_default()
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
    // Nenhum tensor do índice pode faltar e nenhum shard de peso pode ter sido
    // pulado: só os arquivos explicitamente só de CPU são skipáveis.
    let index_path = pack_dir.join("model.safetensors.index.json");
    let mut index_tensors = 0usize;
    let mut missing_index_tensors = 0usize;
    if index_path.exists() {
        let index: loader::IndexJson = loader::load_index(&index_path)
            .with_context(|| format!("read index {}", index_path.display()))?;
        for (tensor_name, file) in &index.weight_map {
            index_tensors += 1;
            ensure!(
                pack.files().iter().any(|mapped| mapped == file),
                "shard {file} do índice não foi mapeado no-copy"
            );
            if pack.tensor(tensor_name).is_none() {
                missing_index_tensors += 1;
            }
        }
    }
    ensure!(
        missing_index_tensors == 0,
        "{missing_index_tensors} de {index_tensors} tensores do índice estão ausentes do pack mapeado"
    );
    ensure!(
        pack.files().iter().any(|file| file == "mtp.safetensors"),
        "mtp.safetensors não foi mapeado no-copy (a cabeça MTP ficaria inacessível)"
    );
    let skipped_non_cpu_only: Vec<String> = pack
        .skipped_files()
        .iter()
        .filter(|file| !CPU_ONLY_TEST_FILES.contains(&file.as_str()))
        .cloned()
        .collect();
    ensure!(
        skipped_non_cpu_only.is_empty(),
        "arquivos de peso pulados sem erro explícito: {skipped_non_cpu_only:?}"
    );
    ensure!(
        aligned_256 == pack.tensors().len(),
        "apenas {aligned_256} de {} tensores estão alinhados em {PACK_ALIGNMENT} B",
        pack.tensors().len()
    );
    println!(
        "pack completo: {index_tensors} tensores no índice, {} mapeados, {} faltando, {} pulado(s) só de CPU",
        pack.tensors().len(),
        missing_index_tensors,
        pack.skipped_files().len()
    );
    ensure!(
        pack.tensor(&format!("{GEMV_BASE}.weight")).is_some(),
        "tensor {GEMV_BASE}.weight ausente no pack"
    );

    // ------------------------------------------------------------- pipelines
    let pipelines = pipeline_cache(&ctx)?;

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
    let bytes_per_dispatch =
        (tensor_weight.byte_len() + tensor_scales.byte_len() + tensor_biases.byte_len() + k * 4)
            as u64;
    println!(
        "tensor alvo: N={rows} K={k} gs={GROUP_SIZE} bits={bits} bytes/dispatch={bytes_per_dispatch}"
    );

    // ativação real: linha do dump P3 (estado estreito na entrada da camada 0)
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

    // ------------------------------------------------------------- recorder
    let mut recorder = Recorder::new(&ctx, &pipelines);

    // ------------------------------- P1 do juiz: lifetime do buffer no-copy
    // Um tensor clonado continua legível — CPU **e** GPU — depois de o dono do
    // mapeamento ser destruído. Sem o `BufferHandle` (Arc do mmap dentro do
    // tensor), a leitura abaixo seria um access-after-unmap.
    let cpu_pack = loader::Pack::open(&pack_dir)
        .with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    let escaped_pack = GpuPack::open(&ctx, &pack_dir)?;
    let escaped_weight = escaped_pack
        .tensor(&format!("{ESCAPED_BASE}.weight"))
        .context("tensor da MTP ausente")?
        .clone();
    let escaped_scales = escaped_pack
        .tensor(&format!("{ESCAPED_BASE}.scales"))
        .context("scales da MTP ausentes")?
        .clone();
    let escaped_biases = escaped_pack
        .tensor(&format!("{ESCAPED_BASE}.biases"))
        .context("biases da MTP ausentes")?
        .clone();
    drop(escaped_pack); // dono do mmap destruído: só os handles sobrevivem
    ensure!(
        escaped_weight.is_no_copy(),
        "o tensor escapado deveria apontar para o mmap do pack"
    );
    let escaped_rows = escaped_weight.shape[0];
    let escaped_k = escaped_weight.shape[1] * 8;
    ensure!(
        escaped_k == k,
        "K do tensor escapado ({escaped_k}) != K da ativação ({k})"
    );
    ensure!(
        escaped_scales.shape[1] * MTP_GROUP_SIZE == escaped_k,
        "scales [{}, {}] com gs={MTP_GROUP_SIZE} não fecham K={escaped_k}",
        escaped_scales.shape[0],
        escaped_scales.shape[1]
    );
    // (a) os bytes continuam sendo os do arquivo, sem o pack dono
    let mut escaped_file = File::open(pack_dir.join(&escaped_weight.file))
        .with_context(|| format!("open {}", escaped_weight.file))?;
    escaped_file
        .seek(SeekFrom::Start(escaped_weight.offset as u64))
        .context("seek no shard da MTP")?;
    let mut escaped_bytes = vec![0u8; escaped_weight.byte_len()];
    escaped_file
        .read_exact(&mut escaped_bytes)
        .context("read do shard da MTP")?;
    let escaped_bytes_match = escaped_weight.bytes() == escaped_bytes.as_slice();
    println!(
        "lifetime: tensor {} sobreviveu ao drop do pack (bytes == arquivo: {escaped_bytes_match}, {} B)",
        escaped_weight.name,
        escaped_bytes.len()
    );
    ensure!(
        escaped_bytes_match,
        "tensor escapado não corresponde mais ao arquivo: o mmap foi desmontado cedo demais"
    );
    // (b) a GPU ainda consegue ler: GEMV real sobre o tensor escapado
    let y_escaped = arena.alloc_f32(escaped_rows)?;
    recorder.begin_step()?;
    v0_infra::gemv_4bit(
        &mut recorder,
        &x_buffer,
        &escaped_weight,
        &escaped_scales,
        &escaped_biases,
        &y_escaped,
        0,
        escaped_k,
        escaped_rows,
        MTP_GROUP_SIZE,
    )?;
    recorder.commit_and_wait()?;
    let escaped_reference = QLinear::new(&cpu_pack, ESCAPED_BASE, MTP_GROUP_SIZE)
        .with_context(|| format!("QLinear sobre {ESCAPED_BASE}"))?
        .forward(x_row, 1);
    let escaped_row = compare(
        Tier::T1,
        "V0b.gemv_escaped_after_pack_drop",
        format!("{ESCAPED_BASE} (g{MTP_GROUP_SIZE}, dono do mmap destruído antes do dispatch)"),
        &escaped_reference,
        y_escaped.as_f32(),
    );
    println!(
        "paridade: {} tier={} mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} pass={}",
        escaped_row.tensor,
        escaped_row.tier,
        escaped_row.mismatch_frac,
        escaped_row.max_ulp_bf16,
        escaped_row.rel_l2,
        escaped_row.pass
    );
    ensure!(escaped_row.pass, "leitura do tensor escapado falhou");
    let lifetime_gpu_read = format!(
        "mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} pass={}",
        escaped_row.mismatch_frac, escaped_row.max_ulp_bf16, escaped_row.rel_l2, escaped_row.pass
    );
    let lifetime = LifetimeInfo {
        escaped_tensor: escaped_weight.name.clone(),
        escaped_bytes: escaped_bytes.len(),
        bytes_match_file_after_owner_drop: escaped_bytes_match,
        gpu_read_after_owner_drop: lifetime_gpu_read,
        owner_dropped_before_dispatch: true,
    };

    // ------------------------------------------- microbench (a): encode CPU
    let y_gemv = arena.alloc_f32(rows)?;
    let y_probe = arena.alloc_f32(1)?;
    // Aquecimento: a primeira chamada de cada kernel paga a compilação do
    // MTLComputePipelineState, e o pack ainda não está no page cache.
    recorder.begin_step()?;
    v0_infra::noop(&mut recorder, &y_probe)?;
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
    recorder.reset_stats();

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
    // A cadeia usa os tensores que existem de fato no pack: só as camadas GDN
    // têm `linear_attn.in_proj_qkv` (as camadas QSA não têm). Dados distintos,
    // ~283 MB de footprint, acima do que cabe em cache: mede GB/s real.
    let layer_bases: Vec<String> = pack
        .tensor_names()
        .into_iter()
        .filter(|name| name.ends_with(".linear_attn.in_proj_qkv.weight"))
        .map(|name| name.trim_end_matches(".weight").to_string())
        .collect();
    let chain: Vec<(&GpuTensor, &GpuTensor, &GpuTensor)> = layer_bases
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
    let tensors_per_chain = chain.len();
    // Bytes lidos por cadeia inteira (peso + escalas + viés + ativação).
    let chain_bytes_per_chain = chain
        .iter()
        .map(|(weight, scales, biases)| {
            (weight.byte_len() + scales.byte_len() + biases.byte_len() + k * 4) as u64
        })
        .sum::<u64>();

    // uma saída por tensor da cadeia (evita corrida entre dispatches)
    let chain_outputs = arena.alloc_f32(rows * tensors_per_chain)?;
    let determinism_outputs = arena.alloc_f32(rows * tensors_per_chain)?;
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

    for _ in 0..GEMV_WARMUP_CHAINS {
        run_chain(&mut recorder, &chain_outputs)?;
    }
    let mut chain_gpu_seconds = Vec::with_capacity(GEMV_REPETITIONS);
    for _ in 0..GEMV_REPETITIONS {
        chain_gpu_seconds.push(run_chain(&mut recorder, &chain_outputs)?);
    }
    let chain_ms_p50 = median(&chain_gpu_seconds) * 1000.0;
    let chain_us_per_dispatch = median(&chain_gpu_seconds) * 1e6 / tensors_per_chain as f64;
    let chain_gbps_samples: Vec<f64> = chain_gpu_seconds
        .iter()
        .map(|seconds| chain_bytes_per_chain as f64 / *seconds / 1e9)
        .collect();
    let chain_gbps_p50 = median(&chain_gbps_samples);
    let chain_gbps_min = chain_gbps_samples
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    println!(
        "GEMV cadeia ({} tensores x {} reps): {chain_ms_p50:.3} ms/cadeia, {chain_us_per_dispatch:.2} µs/dispatch, {chain_gbps_p50:.1} GB/s p50 ({chain_gbps_min:.1} mín.)",
        tensors_per_chain, GEMV_REPETITIONS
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
    let identical = diff_ab == 0;
    ensure!(
        identical,
        "duas execuções do GEMV não são bit-idênticas (determinismo violado)"
    );
    println!(
        "determinismo: duas execuções bit-idênticas ({} valores)",
        run_a.len()
    );

    // ------------------------------------------------ paridade vs oráculo CPU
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

    // `cpu_pack` foi aberto antes da prova de lifetime (o tensor escapado
    // precisa do oráculo CPU depois de o pack dono ser destruído).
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

    // A/B: o caminho de referência lento sobre os mesmos tensores (T0).
    let y_naive_pack = arena.alloc_f32(rows)?;
    recorder.begin_step()?;
    v0_infra::gemv_naive(
        &mut recorder,
        &x_buffer,
        &tensor_weight,
        &tensor_scales,
        &tensor_biases,
        &y_naive_pack,
        k,
        rows,
        GROUP_SIZE,
    )?;
    recorder.commit_and_wait()?;

    // Tier T0 de controle: escala exata em f32.
    let scaled = arena.alloc_f32(gpu_output.len().min(1024))?;
    let scaled_out = arena.alloc_f32(scaled.elements())?;
    let scale_reference: Vec<f32> = scaled.as_f32().iter().map(|value| value * 2.0).collect();
    recorder.begin_step()?;
    v0_infra::scale_f32(&mut recorder, &scaled, &scaled_out)?;
    recorder.commit_and_wait()?;

    let tensor_label = format!("{GEMV_BASE} (N={rows}, K={k}, q4/g{GROUP_SIZE})");
    let mut rows_all = vec![
        compare(
            Tier::T1,
            "V0b.gemv_spike_real",
            &tensor_label,
            &reference,
            &gpu_output,
        ),
        compare(
            Tier::T0,
            "V0b.gemv_naive_pack",
            format!("{tensor_label} — caminho lento"),
            &reference,
            y_naive_pack.as_f32(),
        ),
        compare(
            Tier::T0,
            "V0b.scale_f32",
            "activation",
            &scale_reference,
            scaled_out.as_f32(),
        ),
    ];
    rows_all.push(escaped_row);
    for row in &rows_all {
        println!(
            "paridade: {} tier={} mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} max_abs={:.3e} pass={}",
            row.tensor,
            row.tier,
            row.mismatch_frac,
            row.max_ulp_bf16,
            row.rel_l2,
            row.max_abs,
            row.pass
        );
    }
    ensure!(
        harness::all_pass(&rows_all),
        "paridade fora do tier: {:?}",
        rows_all.iter().filter(|row| !row.pass).collect::<Vec<_>>()
    );

    // ------------------------------------------------------------- vereditos
    let dispatch_pass = trivial_encode_us <= ENCODE_GATE_US;
    let gemv_pass = chain_gbps_p50 >= GEMV_GBPS_TARGET;
    if trivial_encode_us > ENCODE_TARGET_US {
        let note = if dispatch_pass {
            format!(
                "acima do alvo de {ENCODE_TARGET_US} µs e dentro do gate de {ENCODE_GATE_US} µs do juiz JV1 (P2): o custo é de host/encode (encoder único, setBytes), a ser fechado na V11a"
            )
        } else {
            format!("acima do gate de {ENCODE_GATE_US} µs")
        };
        println!("ATENÇÃO: encode {trivial_encode_us:.3} µs/dispatch — {note}");
    }
    println!(
        "vereditos: no_copy={} encode={} gemv={} paridade={} determinismo={}",
        nocopy_pass,
        dispatch_pass,
        gemv_pass,
        harness::all_pass(&rows_all),
        identical
    );
    ensure!(
        dispatch_pass,
        "encode por dispatch acima do gate de {ENCODE_GATE_US} µs"
    );
    ensure!(
        gemv_pass,
        "GEMV real {chain_gbps_p50:.1} GB/s abaixo do alvo {GEMV_GBPS_TARGET} GB/s"
    );
    ensure!(identical, "determinismo violado");

    println!(
        "processo {repetition}: PASS em {:.1}s (encode {:.3} µs, gemv {:.1} GB/s p50, Δ RSS {} KiB)",
        started.elapsed().as_secs_f64(),
        trivial_encode_us,
        chain_gbps_p50,
        rss_delta >> 10
    );
    Ok(RunMeasurement {
        repetition,
        device: DeviceInfo {
            name: device_name,
            max_buffer_length,
            recommended_max_working_set_size: working_set,
            has_unified_memory: ctx.has_unified_memory(),
        },
        pass: nocopy_pass
            && dispatch_pass
            && gemv_pass
            && harness::all_pass(&rows_all)
            && identical,
        rss_before_bytes: rss_before,
        rss_after_bytes: rss_after,
        rss_delta_bytes: rss_delta,
        mapped_bytes: pack.mapped_bytes() as u64,
        mapped_files: pack.files(),
        mapped_tensors: pack.tensors().len(),
        index_tensors,
        missing_index_tensors,
        tensors_aligned_256b: aligned_256,
        skipped_files: pack.skipped_files().to_vec(),
        skipped_non_cpu_only,
        largest_file_bytes: largest_file_bytes,
        lifetime,
        gemv_rows: rows,
        gemv_k: k,
        gemv_bytes_per_dispatch: bytes_per_dispatch,
        gemv_tensors_per_chain: tensors_per_chain,
        dispatch_encode_us: trivial_encode_us,
        dispatch_encode_us_realistic: realistic_encode_us,
        dispatch_gpu_us_trivial: trivial_gpu_us,
        dispatch_gpu_us_realistic: realistic_gpu_us,
        gemv_chain_gpu_ms_p50: chain_ms_p50,
        gemv_us_per_dispatch: chain_us_per_dispatch,
        gemv_gbps_p50: chain_gbps_p50,
        gemv_gbps_min: chain_gbps_min,
        gemv_gbps_single: single_gbps,
        gemv_single_us_per_dispatch: single_gpu_us,
        determinism_bit_identical: identical,
        parity_rows: rows_all,
    })
}

/// Processo filho: mede e devolve o resultado ao pai por JSON em /tmp.
fn run_child() -> Result<()> {
    let repetition = std::env::var(REPETITION_ENV)
        .context("repetição do filho ausente")?
        .parse::<usize>()
        .context("repetição do filho não é inteira")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("caminho do artefato do filho ausente")?,
    );
    let measurement = main_test(repetition)?;
    harness::write_json(&output, &measurement)?;
    println!("filho {repetition}: {}", output.display());
    Ok(())
}

/// Processo pai: N = 3 filhos, mediana do protocolo, e só então os artefatos.
fn run_parent() -> Result<()> {
    let executable = std::env::current_exe().context("localizar o executável do teste")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let run_path = temporary.join(format!("llmh-v0b-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg("v0_infra_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env(REPETITION_ENV, repetition.to_string())
            .env(CHILD_ARTIFACT_ENV, &run_path)
            .output()
            .with_context(|| format!("spawn V0b repetição {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V0b repetição {repetition} falhou com {}",
            output.status
        );
        let bytes = std::fs::read(&run_path)
            .with_context(|| format!("ler medição {}", run_path.display()))?;
        let measurement: RunMeasurement = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsear medição {}", run_path.display()))?;
        std::fs::remove_file(&run_path)
            .with_context(|| format!("remover medição temporária {}", run_path.display()))?;
        ensure!(measurement.repetition == repetition);
        ensure!(measurement.pass, "medição {repetition} reportou falha");
        runs.push(measurement);
    }

    let pick = |select: &dyn Fn(&RunMeasurement) -> f64| -> f64 {
        median(&runs.iter().map(select).collect::<Vec<f64>>())
    };
    let dispatch_encode_us = pick(&|run| run.dispatch_encode_us);
    let gemv_gbps_p50 = pick(&|run| run.gemv_gbps_p50);
    let gemv_us_per_dispatch = pick(&|run| run.gemv_us_per_dispatch);
    let chain_gpu_ms_p50 = pick(&|run| run.gemv_chain_gpu_ms_p50);
    // O pior caso entre processos é o honesto para um limite de RSS.
    let rss_delta = runs
        .iter()
        .map(|run| run.rss_delta_bytes)
        .max()
        .unwrap_or(0);
    let determinism = runs.iter().all(|run| run.determinism_bit_identical);
    let last = runs.last().context("sem medições")?;
    let parity_rows = last.parity_rows.clone();
    let device = last.device.clone();
    let dispatch_pass = dispatch_encode_us <= ENCODE_GATE_US;
    let gemv_pass = gemv_gbps_p50 >= GEMV_GBPS_TARGET;
    let nocopy_pass = rss_delta < RSS_LIMIT_BYTES;
    println!(
        "=== V0b gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         encode  {dispatch_encode_us:.3} µs/dispatch (alvo {ENCODE_TARGET_US} µs, gate {ENCODE_GATE_US} µs)\n\
         GEMV    {gemv_gbps_p50:.1} GB/s p50 ({gemv_us_per_dispatch:.2} µs/dispatch, alvo {GEMV_GBPS_TARGET} GB/s)\n\
         no-copy Δ RSS {rss_delta} B (limite {RSS_LIMIT_BYTES} B)\n\
         determinismo bit-idêntico: {determinism}\n\
         lifetime: tensor {} sobrevive ao drop do dono do mmap ({} B, bytes == arquivo, leitura GPU ok)",
        last.lifetime.escaped_tensor, last.lifetime.escaped_bytes
    );
    ensure!(
        dispatch_pass,
        "encode {dispatch_encode_us:.3} µs acima do gate {ENCODE_GATE_US} µs"
    );
    ensure!(
        gemv_pass,
        "GEMV {gemv_gbps_p50:.1} GB/s abaixo do alvo {GEMV_GBPS_TARGET} GB/s"
    );
    ensure!(
        nocopy_pass,
        "no-copy Δ RSS {rss_delta} B acima do limite {RSS_LIMIT_BYTES}"
    );
    ensure!(determinism, "determinismo violado em algum processo");

    let pack_dir = pack_path()?;
    let bench = BenchArtifact {
        test: "v0_infra".to_string(),
        pack: repo_relative(&pack_dir),
        pass: dispatch_pass
            && gemv_pass
            && nocopy_pass
            && determinism
            && harness::all_pass(&parity_rows),
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            chains_per_process: GEMV_REPETITIONS + GEMV_WARMUP_CHAINS,
            median_of: vec![
                "dispatch_encode_us".to_string(),
                "gemv_gbps_p50".to_string(),
                "gemv_us_per_dispatch".to_string(),
                "gemv_chain_gpu_ms_p50".to_string(),
            ],
        },
        device,
        nocopy: NoCopyInfo {
            probe_file: probe_file_of(&pack_dir)?,
            probe_bytes: probe_bytes_of(&pack_dir)?,
            rss_before_bytes: last.rss_before_bytes,
            rss_after_bytes: last.rss_after_bytes,
            rss_delta_bytes: rss_delta,
            rss_limit_bytes: RSS_LIMIT_BYTES,
            pass: nocopy_pass,
        },
        pack_map: PackMapInfo {
            mapped_bytes: last.mapped_bytes,
            files: last.mapped_files.clone(),
            skipped_files: last.skipped_files.clone(),
            skipped_non_cpu_only: last.skipped_non_cpu_only.clone(),
            tensors: last.mapped_tensors,
            index_tensors: last.index_tensors,
            missing_index_tensors: last.missing_index_tensors,
            tensors_aligned_256b: last.tensors_aligned_256b,
            largest_file_bytes: last.largest_file_bytes,
        },
        dispatch: DispatchBench {
            trivial_dispatches: TRIVIAL_DISPATCHES,
            trivial_encode_us_per_dispatch: dispatch_encode_us,
            trivial_gpu_us_per_dispatch: pick(&|run| run.dispatch_gpu_us_trivial),
            realistic_dispatches: TRIVIAL_DISPATCHES,
            realistic_encode_us_per_dispatch: pick(&|run| run.dispatch_encode_us_realistic),
            realistic_gpu_us_per_dispatch: pick(&|run| run.dispatch_gpu_us_realistic),
            encode_target_us: ENCODE_TARGET_US,
            encode_gate_us: ENCODE_GATE_US,
            pass: dispatch_pass,
            notes: if dispatch_encode_us <= ENCODE_TARGET_US {
                "dentro do alvo de 5 µs (marco V-M0)".to_string()
            } else {
                format!(
                    "dentro do gate de {ENCODE_GATE_US} µs do juiz JV1 (P2); custo de host/encode a fechar na V11a"
                )
            },
        },
        gemv: GemvBench {
            tensor: GEMV_BASE.to_string(),
            rows: last.gemv_rows,
            k: last.gemv_k,
            group_size: GROUP_SIZE,
            bits: 4,
            bytes_per_dispatch: last.gemv_bytes_per_dispatch,
            tensors_per_chain: last.gemv_tensors_per_chain,
            repetitions: GEMV_REPETITIONS,
            chain_gpu_ms_p50,
            chain_gpu_us_per_dispatch: gemv_us_per_dispatch,
            chain_gbps_p50: gemv_gbps_p50,
            chain_gbps_min: pick(&|run| run.gemv_gbps_min),
            single_tensor_gpu_us_per_dispatch: pick(&|run| run.gemv_single_us_per_dispatch),
            single_tensor_gbps: pick(&|run| run.gemv_gbps_single),
            gbps_target: GEMV_GBPS_TARGET,
            pass: gemv_pass,
        },
        metrics: Metrics {
            dispatch_encode_us,
            gemv_spike_real_gbps: gemv_gbps_p50,
            nocopy_rss_delta_bytes: rss_delta,
            mapped_pack_bytes: last.mapped_bytes,
        },
        runs,
    };
    harness::write_json(artifact("bench_V0b.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V0b.json"),
        &CompareArtifact {
            test: "v0_infra".to_string(),
            pass: harness::all_pass(&parity_rows),
            rows: parity_rows,
        },
    )?;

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
                    best: dispatch_encode_us,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V0.gemv_spike_real_gbps".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V0.gemv_spike_real_gbps".to_string()],
                    direction: "max".to_string(),
                    best: gemv_gbps_p50,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V0.nocopy_rss_delta_bytes".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V0.nocopy_rss_delta_bytes".to_string(),
                    ],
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
        "V0b gate: PASS (encode {dispatch_encode_us:.3} µs/dispatch, GEMV {gemv_gbps_p50:.1} GB/s p50, Δ RSS {rss_delta} B)"
    );
    Ok(())
}

/// Número de shards `.safetensors` no diretório (para dimensionar o residency set).
fn pack_file_count(pack_dir: &Path) -> Result<usize> {
    let count = std::fs::read_dir(pack_dir)
        .with_context(|| format!("read {}", pack_dir.display()))?
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|ext| ext == "safetensors")
        })
        .count();
    ensure!(count > 0, "nenhum shard em {}", pack_dir.display());
    Ok(count)
}

fn probe_file_of(pack_dir: &Path) -> Result<String> {
    GpuPack::largest_mappable_shard(pack_dir)
        .map(|(name, _)| name)
        .context("nenhum shard mapeável no pack")
}

fn probe_bytes_of(pack_dir: &Path) -> Result<u64> {
    GpuPack::largest_mappable_shard(pack_dir)
        .map(|(_, len)| len)
        .context("nenhum shard mapeável no pack")
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v0_infra_gate() {
    if std::env::var_os(CHILD_ENV).is_some() {
        if let Err(error) = run_child() {
            panic!("V0b gate FAIL: {error:#}");
        }
        return;
    }
    if let Err(error) = run_parent() {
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
    for kernel in ["v0_noop", "v0_scale_f32", "v0_gemv_4bit", "v0_gemv_naive"] {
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

    // GpuTensor sintético sobre as views da arena (`detached`: a arena é dona da
    // memória do buffer, não há mmap a manter vivo).
    let weight_tensor = gpu::pack::GpuTensor::detached(
        "synthetic.weight",
        "arena",
        weight_view.buffer().retain(),
        weight_view.offset(),
        vec![n, kpacked],
        loader::DType::U32,
    );
    let scales_tensor = gpu::pack::GpuTensor::detached(
        "synthetic.scales",
        "arena",
        scales_view.buffer().retain(),
        scales_view.offset(),
        vec![n, groups],
        loader::DType::BF16,
    );
    let biases_tensor = gpu::pack::GpuTensor::detached(
        "synthetic.biases",
        "arena",
        biases_view.buffer().retain(),
        biases_view.offset(),
        vec![n, groups],
        loader::DType::BF16,
    );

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
    let naive_row = compare(
        Tier::T1,
        "V0b.gemv_naive",
        "synthetic q4/g64",
        &reference,
        y_naive.as_f32(),
    );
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
    let row = compare(
        Tier::T1,
        "V0b.gemv_synthetic",
        "synthetic q4/g64",
        &reference,
        candidate,
    );
    println!("{row:?}");
    assert!(row.pass, "kernel do spike diverge do oráculo CPU: {row:?}");
}
