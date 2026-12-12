use anyhow::{Context, Result, ensure};
use loader::align::{
    PAGE_ALIGNMENT, PackManifest, TENSOR_ALIGNMENT, align_pack, read_manifest, sha256_bytes,
    sha256_file,
};
use loader::{Pack, SafeTensorsFile, load_index};
use serde_json::Value;
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

const VISION_FILE: &str = "model-vision.safetensors";
const INDEX_FILE: &str = "model.safetensors.index.json";
const NGRAM_FILE: &str = "ngram-table.safetensors";
const MTP_FILE: &str = "mtp.safetensors";
const EXPECTED_ALIGNED_FILES: usize = 6;
const EXPECTED_TEXT_TENSORS: usize = 2_119;

fn source_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_SOURCE_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the source pack")?;
    Ok(PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"))
}

fn destination_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the aligned pack")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn artifact_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts")
        .join(name)
}

fn data_start(file: &SafeTensorsFile) -> Result<usize> {
    let mut input = std::fs::File::open(file.path())?;
    let mut length = [0_u8; 8];
    input.read_exact(&mut length)?;
    let header_len = usize::try_from(u64::from_le_bytes(length))?;
    8_usize
        .checked_add(header_len)
        .context("overflow computing destination data_start")
}

fn modified_ns(path: &Path) -> Result<u128> {
    Ok(std::fs::metadata(path)?
        .modified()?
        .duration_since(UNIX_EPOCH)?
        .as_nanos())
}

fn manifest_file<'a>(
    manifest: &'a PackManifest,
    name: &str,
) -> Result<&'a loader::align::FileManifest> {
    manifest
        .files
        .iter()
        .find(|file| file.name == name)
        .with_context(|| format!("manifest file missing: {name}"))
}

#[test]
#[ignore = "requires the real source/aligned packs, release mode and the pack lock"]
fn real_pack_alignment_is_complete_and_idempotent() -> Result<()> {
    let started = Instant::now();
    let source = source_path()?.canonicalize()?;
    let destination = destination_path()?;
    let manifest_path = artifact_path("pack_aligned_manifest.json");
    let comparison_path = artifact_path("compare_V0a.json");

    // Normally the CLI has already generated the pack. Calling twice here also
    // makes this test self-contained and verifies that the second call is a no-op.
    let _ = align_pack(&source, &destination, &manifest_path)?;
    let mtp_mtime = modified_ns(&destination.join(MTP_FILE))?;
    let reused = align_pack(&source, &destination, &manifest_path)?;
    ensure!(
        reused.reused,
        "second pack_align invocation rewrote the pack"
    );
    ensure!(reused.bytes_written == 0, "idempotent run reported writes");
    ensure!(
        mtp_mtime == modified_ns(&destination.join(MTP_FILE))?,
        "idempotent run changed the MTP output mtime"
    );
    let manifest = read_manifest(&manifest_path)?;
    ensure!(manifest.total_tensors == EXPECTED_TEXT_TENSORS);

    let index = load_index(source.join(INDEX_FILE))?;
    let mut aligned_names = index
        .weight_map
        .values()
        .filter(|name| name.as_str() != VISION_FILE)
        .cloned()
        .collect::<BTreeSet<_>>();
    aligned_names.insert(MTP_FILE.to_string());
    ensure!(aligned_names.len() == EXPECTED_ALIGNED_FILES);

    let mut failures = Vec::<String>::new();
    let mut file_results = Vec::new();
    let mut tensor_results = Vec::new();
    let mut expected_tensor_names = BTreeSet::new();

    for name in &aligned_names {
        let source_file = SafeTensorsFile::open(source.join(name))?;
        let destination_file = SafeTensorsFile::open(destination.join(name))?;
        let destination_data_start = data_start(&destination_file)?;
        let file_manifest = manifest_file(&manifest, name)?;
        let source_file_sha256 = sha256_file(source_file.path())?;
        let destination_file_sha256 = sha256_file(destination_file.path())?;
        let destination_len = std::fs::metadata(destination_file.path())?.len();
        let file_hash_pass = file_manifest.source_sha256 == source_file_sha256
            && file_manifest.sha256 == destination_file_sha256;
        let layout_pass = destination_data_start % PAGE_ALIGNMENT == 0
            && destination_len as usize % PAGE_ALIGNMENT == 0;
        if !file_hash_pass {
            failures.push(format!("{name}: source/destination file sha256 mismatch"));
        }
        if !layout_pass {
            failures.push(format!(
                "{name}: data_start={destination_data_start}, len={destination_len}, invalid page alignment"
            ));
        }
        if source_file.tensors().len() != destination_file.tensors().len() {
            failures.push(format!("{name}: tensor count mismatch"));
        }

        let mut tensors_pass = true;
        for (tensor_name, source_meta) in source_file.tensors() {
            expected_tensor_names.insert(tensor_name.clone());
            let Some(destination_meta) = destination_file.tensor(tensor_name) else {
                failures.push(format!("{name}/{tensor_name}: missing destination tensor"));
                tensors_pass = false;
                continue;
            };
            let source_bytes = source_file.view_bytes(tensor_name)?;
            let destination_bytes = destination_file.view_bytes(tensor_name)?;
            let source_sha256 = sha256_bytes(source_bytes);
            let destination_sha256 = sha256_bytes(destination_bytes);
            let absolute_start = destination_data_start + destination_meta.data_offsets[0];
            let aligned = absolute_start % TENSOR_ALIGNMENT == 0;
            let tensor_manifest = file_manifest
                .tensors
                .iter()
                .find(|tensor| tensor.name == *tensor_name);
            let manifest_pass = tensor_manifest.is_some_and(|tensor| {
                tensor.source_sha256 == source_sha256
                    && tensor.sha256 == destination_sha256
                    && tensor.absolute_data_offsets[0] == absolute_start
            });
            let metadata_pass = source_meta.dtype == destination_meta.dtype
                && source_meta.shape == destination_meta.shape
                && source_bytes.len() == destination_bytes.len();
            let pass =
                source_sha256 == destination_sha256 && aligned && manifest_pass && metadata_pass;
            if !pass {
                tensors_pass = false;
                failures.push(format!(
                    "{name}/{tensor_name}: sha_equal={} aligned={aligned} manifest={manifest_pass} metadata={metadata_pass}",
                    source_sha256 == destination_sha256
                ));
            }
            tensor_results.push(serde_json::json!({
                "file": name,
                "tensor": tensor_name,
                "source_sha256": source_sha256,
                "destination_sha256": destination_sha256,
                "absolute_offset": absolute_start,
                "offset_mod_256": absolute_start % TENSOR_ALIGNMENT,
                "manifest_pass": manifest_pass,
                "metadata_pass": metadata_pass,
                "pass": pass,
            }));
        }
        file_results.push(serde_json::json!({
            "file": name,
            "action": file_manifest.action,
            "source_sha256": source_file_sha256,
            "destination_sha256": destination_file_sha256,
            "data_start": destination_data_start,
            "data_start_mod_16384": destination_data_start % PAGE_ALIGNMENT,
            "destination_len": destination_len,
            "len_mod_16384": destination_len as usize % PAGE_ALIGNMENT,
            "tensors": source_file.tensors().len(),
            "file_hash_pass": file_hash_pass,
            "layout_pass": layout_pass,
            "tensors_pass": tensors_pass,
        }));
    }

    // The n-gram sidecar is shared, not copied. Hash each byte once because the
    // source and destination canonicalize to the same file.
    let ngram_source = source.join(NGRAM_FILE);
    let ngram_destination = destination.join(NGRAM_FILE);
    let ngram_symlink = std::fs::symlink_metadata(&ngram_destination)?
        .file_type()
        .is_symlink();
    if !ngram_symlink || ngram_source.canonicalize()? != ngram_destination.canonicalize()? {
        failures.push("ngram sidecar is not a symlink to the source".to_string());
    }
    let ngram_file = SafeTensorsFile::open(&ngram_source)?;
    let ngram_manifest = manifest_file(&manifest, NGRAM_FILE)?;
    let ngram_file_sha256 = sha256_file(&ngram_source)?;
    if ngram_manifest.source_sha256 != ngram_file_sha256
        || ngram_manifest.sha256 != ngram_file_sha256
    {
        failures.push("ngram file sha256 mismatch".to_string());
    }
    for (tensor_name, _) in ngram_file.tensors() {
        expected_tensor_names.insert(tensor_name.clone());
        let source_sha256 = sha256_bytes(ngram_file.view_bytes(tensor_name)?);
        let manifest_pass = ngram_manifest.tensors.iter().any(|tensor| {
            tensor.name == *tensor_name
                && tensor.source_sha256 == source_sha256
                && tensor.sha256 == source_sha256
        });
        if !manifest_pass {
            failures.push(format!("ngram/{tensor_name}: sha256 mismatch"));
        }
        tensor_results.push(serde_json::json!({
            "file": NGRAM_FILE,
            "tensor": tensor_name,
            "source_sha256": source_sha256,
            "destination_sha256": source_sha256,
            "shared_symlink": ngram_symlink,
            "manifest_pass": manifest_pass,
            "pass": manifest_pass && ngram_symlink,
        }));
    }
    file_results.push(serde_json::json!({
        "file": NGRAM_FILE,
        "action": "symlink",
        "source_sha256": ngram_file_sha256,
        "destination_sha256": ngram_file_sha256,
        "tensors": ngram_file.tensors().len(),
        "pass": ngram_symlink,
    }));

    for file in manifest
        .files
        .iter()
        .filter(|file| file.action == "copied" || file.action == "index_filtered")
    {
        let source_sha256 = sha256_file(&source.join(&file.name))?;
        let destination_sha256 = sha256_file(&destination.join(&file.name))?;
        let hashes_match_manifest =
            file.source_sha256 == source_sha256 && file.sha256 == destination_sha256;
        let copy_pass = file.action != "copied" || source_sha256 == destination_sha256;
        if !hashes_match_manifest || !copy_pass {
            failures.push(format!("{}: auxiliary file hash mismatch", file.name));
        }
        file_results.push(serde_json::json!({
            "file": file.name,
            "action": file.action,
            "source_sha256": source_sha256,
            "destination_sha256": destination_sha256,
            "pass": hashes_match_manifest && copy_pass,
        }));
    }

    let filtered_index: Value =
        serde_json::from_slice(&std::fs::read(destination.join(INDEX_FILE))?)?;
    let vision_in_index = filtered_index["weight_map"].as_object().is_some_and(|map| {
        map.values()
            .any(|shard| shard.as_str() == Some(VISION_FILE))
    });
    if vision_in_index || destination.join(VISION_FILE).exists() {
        failures.push("vision was not fully omitted".to_string());
    }

    let pack = Pack::open(&destination)?;
    let actual_tensor_names = pack.tensor_names().into_iter().collect::<BTreeSet<_>>();
    let pack_open_pass = actual_tensor_names == expected_tensor_names
        && actual_tensor_names.len() == EXPECTED_TEXT_TENSORS
        && !pack.files.contains_key(VISION_FILE);
    if !pack_open_pass {
        failures.push(format!(
            "Pack::open tensor set mismatch: actual={}, expected={}",
            actual_tensor_names.len(),
            expected_tensor_names.len()
        ));
    }

    let pass = failures.is_empty();
    let document = serde_json::json!({
        "test": "V0a",
        "pass": pass,
        "source": source,
        "destination": destination,
        "manifest": manifest_path,
        "idempotent": {
            "reused": reused.reused,
            "bytes_written": reused.bytes_written,
            "mtime_unchanged": true,
            "pass": true,
        },
        "pack_open": {
            "files": pack.files.len(),
            "tensors": actual_tensor_names.len(),
            "vision_omitted": !pack.files.contains_key(VISION_FILE) && !vision_in_index,
            "ngram_symlink": ngram_symlink,
            "pass": pack_open_pass,
        },
        "totals": {
            "aligned_files": aligned_names.len(),
            "tensor_comparisons": tensor_results.len(),
            "manifest_files": manifest.files.len(),
        },
        "files": file_results,
        "tensors": tensor_results,
        "failures": failures,
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    if let Some(parent) = comparison_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&comparison_path, serde_json::to_vec_pretty(&document)?)?;
    println!(
        "{}",
        serde_json::json!({
            "test": "V0a",
            "pass": pass,
            "aligned_files": aligned_names.len(),
            "tensor_comparisons": document["totals"]["tensor_comparisons"],
            "pack_tensors": actual_tensor_names.len(),
            "idempotent": reused.reused,
            "output": comparison_path,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
        })
    );
    ensure!(pass, "V0a alignment failures: {failures:?}");
    Ok(())
}
