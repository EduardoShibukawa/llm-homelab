//! Rewrite text safetensors files for page-aligned, no-copy Metal mappings.
//!
//! Tensor payloads are never converted. Only JSON offsets and zero/space padding
//! change. The original pack is always opened read-only.

use crate::{DType, SafeTensorsFile, load_index};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, UNIX_EPOCH};

pub const PAGE_ALIGNMENT: usize = 16_384;
pub const TENSOR_ALIGNMENT: usize = 256;
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;
const VISION_FILE: &str = "model-vision.safetensors";
const INDEX_FILE: &str = "model.safetensors.index.json";
const NGRAM_FILE: &str = "ngram-table.safetensors";
const MTP_FILE: &str = "mtp.safetensors";
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorManifest {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub source_data_offsets: [usize; 2],
    pub data_offsets: [usize; 2],
    pub absolute_data_offsets: [usize; 2],
    pub source_sha256: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileManifest {
    pub name: String,
    /// `aligned`, `copied`, `index_filtered`, or `symlink`.
    pub action: String,
    pub source_len: u64,
    pub destination_len: u64,
    pub source_mtime_ns: u64,
    pub destination_mtime_ns: u64,
    pub source_sha256: String,
    pub sha256: String,
    pub data_start: Option<usize>,
    pub tensors: Vec<TensorManifest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackManifest {
    pub schema_version: u32,
    pub source: String,
    pub destination: String,
    pub page_alignment: usize,
    pub tensor_alignment: usize,
    pub total_tensors: usize,
    pub files: Vec<FileManifest>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AlignReport {
    pub source: String,
    pub destination: String,
    pub manifest: String,
    pub reused: bool,
    pub files: usize,
    pub aligned_files: usize,
    pub tensors: usize,
    pub bytes_written: u64,
    pub generation_seconds: f64,
}

struct Discovered {
    aligned: Vec<String>,
    copied: Vec<PathBuf>,
}

struct TensorPlan {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    source_offsets: [usize; 2],
    destination_offsets: [usize; 2],
}

fn checked_add(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_add(b)
        .with_context(|| format!("overflow computing {what}"))
}

fn align_up(value: usize, alignment: usize) -> Result<usize> {
    ensure!(
        alignment.is_power_of_two(),
        "alignment must be a power of two"
    );
    let with_padding = checked_add(value, alignment - 1, "aligned offset")?;
    Ok(with_padding & !(alignment - 1))
}

/// A path as the manifest and the report record it: under the user's home it is written as
/// `$HOME/...`, so the committed artifacts carry no home path; the reuse check compares
/// paths in this same form, so it behaves as before.
fn path_string(path: &Path) -> String {
    home_relative(
        &path.to_string_lossy(),
        std::env::var("HOME").ok().as_deref(),
    )
}

fn home_relative(text: &str, home: Option<&str>) -> String {
    let home = home.map(|h| h.trim_end_matches('/')).unwrap_or("");
    if home.is_empty() {
        return text.to_string();
    }
    match text.strip_prefix(home) {
        Some("") => "$HOME".to_string(),
        Some(rest) if rest.starts_with('/') => format!("$HOME{rest}"),
        _ => text.to_string(),
    }
}

fn relative_name(path: &Path) -> Result<String> {
    let text = path_string(path);
    ensure!(!text.is_empty(), "empty relative path");
    Ok(text)
}

fn mtime_ns(metadata: &std::fs::Metadata) -> Result<u64> {
    let modified = metadata.modified().context("read file modification time")?;
    let duration = modified
        .duration_since(UNIX_EPOCH)
        .context("file modification time predates Unix epoch")?;
    Ok(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX))
}

fn fingerprint(path: &Path) -> Result<(u64, u64)> {
    let metadata =
        std::fs::metadata(path).with_context(|| format!("read metadata for {}", path.display()))?;
    Ok((metadata.len(), mtime_ns(&metadata)?))
}

fn temp_path(destination: &Path) -> PathBuf {
    let sequence = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = destination
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_else(|| "pack-align".into());
    destination.with_file_name(format!(
        ".{name}.pack-align-{}-{sequence}.tmp",
        std::process::id()
    ))
}

fn atomic_write(destination: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create directory {}", parent.display()))?;
    }
    let temporary = temp_path(destination);
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .with_context(|| format!("create temporary file {}", temporary.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("write temporary file {}", temporary.display()))?;
        file.flush()
            .with_context(|| format!("flush temporary file {}", temporary.display()))?;
        drop(file);
        std::fs::rename(&temporary, destination).with_context(|| {
            format!(
                "rename {} to {}",
                temporary.display(),
                destination.display()
            )
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Compute the SHA-256 of a file without materializing it in memory.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("open {} for sha256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .with_context(|| format!("read {} for sha256", path.display()))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize_hex())
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize_hex()
}

pub fn read_manifest(path: &Path) -> Result<PackManifest> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("read alignment manifest {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("parse alignment manifest {}", path.display()))
}

fn discover(source: &Path) -> Result<Discovered> {
    let index = load_index(source.join(INDEX_FILE))?;
    let mut aligned = index
        .weight_map
        .values()
        .filter(|name| name.as_str() != VISION_FILE)
        .cloned()
        .collect::<Vec<_>>();
    aligned.sort();
    aligned.dedup();
    ensure!(!aligned.is_empty(), "source index has no text shards");
    ensure!(source.join(MTP_FILE).is_file(), "missing {MTP_FILE}");
    ensure!(source.join(NGRAM_FILE).is_file(), "missing {NGRAM_FILE}");
    aligned.push(MTP_FILE.to_string());
    aligned.sort();
    aligned.dedup();

    let mut allowed_safetensors = aligned.iter().cloned().collect::<BTreeSet<_>>();
    allowed_safetensors.insert(NGRAM_FILE.to_string());
    allowed_safetensors.insert(VISION_FILE.to_string());
    let mut copied = Vec::new();
    discover_auxiliary(source, source, &allowed_safetensors, &mut copied)?;
    copied.sort();
    Ok(Discovered { aligned, copied })
}

fn discover_auxiliary(
    root: &Path,
    directory: &Path,
    allowed_safetensors: &BTreeSet<String>,
    copied: &mut Vec<PathBuf>,
) -> Result<()> {
    let entries = std::fs::read_dir(directory)
        .with_context(|| format!("read directory {}", directory.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("read entry in {}", directory.display()))?;
        let path = entry.path();
        let relative = path
            .strip_prefix(root)
            .with_context(|| format!("{} escaped source root", path.display()))?
            .to_path_buf();
        let file_type = entry
            .file_type()
            .with_context(|| format!("read file type for {}", path.display()))?;
        if file_type.is_dir() {
            if entry.file_name() == "__pycache__" {
                continue;
            }
            discover_auxiliary(root, &path, allowed_safetensors, copied)?;
            continue;
        }
        ensure!(
            file_type.is_file(),
            "unsupported non-regular auxiliary file: {}",
            path.display()
        );
        if relative.components().count() == 1 {
            let name = relative_name(&relative)?;
            if path
                .extension()
                .is_some_and(|extension| extension == "safetensors")
            {
                ensure!(
                    allowed_safetensors.contains(&name),
                    "unhandled safetensors file in source: {name}"
                );
                continue;
            }
            if name == INDEX_FILE {
                continue;
            }
        }
        copied.push(relative);
    }
    Ok(())
}

fn expected_actions(discovered: &Discovered) -> BTreeMap<String, &'static str> {
    let mut expected = BTreeMap::new();
    for name in &discovered.aligned {
        expected.insert(name.clone(), "aligned");
    }
    for path in &discovered.copied {
        if let Ok(name) = relative_name(path) {
            expected.insert(name, "copied");
        }
    }
    expected.insert(INDEX_FILE.to_string(), "index_filtered");
    expected.insert(NGRAM_FILE.to_string(), "symlink");
    expected
}

fn manifest_is_current(
    manifest: &PackManifest,
    source: &Path,
    destination: &Path,
    expected: &BTreeMap<String, &'static str>,
) -> bool {
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION
        || manifest.source != path_string(source)
        || manifest.destination != path_string(destination)
        || manifest.page_alignment != PAGE_ALIGNMENT
        || manifest.tensor_alignment != TENSOR_ALIGNMENT
        || manifest.files.len() != expected.len()
    {
        return false;
    }
    for file in &manifest.files {
        let Some(expected_action) = expected.get(&file.name) else {
            return false;
        };
        if file.action != *expected_action {
            return false;
        }
        let source_path = source.join(&file.name);
        let destination_path = destination.join(&file.name);
        let Ok((source_len, source_mtime)) = fingerprint(&source_path) else {
            return false;
        };
        let Ok((destination_len, destination_mtime)) = fingerprint(&destination_path) else {
            return false;
        };
        if source_len != file.source_len
            || destination_len != file.destination_len
            || source_mtime != file.source_mtime_ns
            || destination_mtime != file.destination_mtime_ns
        {
            return false;
        }
        if file.action == "symlink" {
            let (Ok(source_target), Ok(destination_target)) =
                (source_path.canonicalize(), destination_path.canonicalize())
            else {
                return false;
            };
            if source_target != destination_target {
                return false;
            }
        }
    }
    true
}

fn filtered_index(source: &Path) -> Result<Vec<u8>> {
    let path = source.join(INDEX_FILE);
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let mut value: Value = serde_json::from_slice(&bytes).context("parse source index")?;
    let root = value
        .as_object_mut()
        .context("index root must be an object")?;
    let weight_map = root
        .get_mut("weight_map")
        .and_then(Value::as_object_mut)
        .context("index weight_map must be an object")?;
    weight_map.retain(|_, shard| shard.as_str() != Some(VISION_FILE));

    let mut total_size = 0_u64;
    let mut shards = BTreeMap::<String, SafeTensorsFile>::new();
    for (tensor, shard) in weight_map.iter() {
        let shard_name = shard
            .as_str()
            .context("weight_map shard must be a string")?;
        if !shards.contains_key(shard_name) {
            let shard_path = source.join(shard_name);
            shards.insert(shard_name.to_string(), SafeTensorsFile::open(&shard_path)?);
        }
        let shard = shards
            .get(shard_name)
            .context("text shard disappeared while filtering index")?;
        let size = shard.view_bytes(tensor)?.len();
        total_size = total_size
            .checked_add(size as u64)
            .context("overflow computing text index total_size")?;
    }
    let metadata = root
        .entry("metadata")
        .or_insert_with(|| Value::Object(Default::default()))
        .as_object_mut()
        .context("index metadata must be an object")?;
    metadata.insert("total_size".to_string(), Value::from(total_size));
    serde_json::to_vec_pretty(&value).context("serialize filtered index")
}

fn copy_entry(source: &Path, destination: &Path, name: &Path) -> Result<FileManifest> {
    let source_path = source.join(name);
    let destination_path = destination.join(name);
    let source_sha256 = sha256_file(&source_path)?;
    if let Some(parent) = destination_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create directory {}", parent.display()))?;
    }
    let temporary = temp_path(&destination_path);
    let result = (|| -> Result<()> {
        let mut input = File::open(&source_path)?;
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .with_context(|| format!("create {}", temporary.display()))?;
        std::io::copy(&mut input, &mut output).with_context(|| {
            format!("copy {} to {}", source_path.display(), temporary.display())
        })?;
        output.flush()?;
        let permissions = std::fs::metadata(&source_path)?.permissions();
        std::fs::set_permissions(&temporary, permissions)?;
        drop(output);
        std::fs::rename(&temporary, &destination_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result?;
    let destination_sha256 = sha256_file(&destination_path)?;
    ensure!(
        source_sha256 == destination_sha256,
        "copied file hash mismatch: {}",
        destination_path.display()
    );
    let (source_len, source_mtime_ns) = fingerprint(&source_path)?;
    let (destination_len, destination_mtime_ns) = fingerprint(&destination_path)?;
    Ok(FileManifest {
        name: relative_name(name)?,
        action: "copied".to_string(),
        source_len,
        destination_len,
        source_mtime_ns,
        destination_mtime_ns,
        source_sha256,
        sha256: destination_sha256,
        data_start: None,
        tensors: Vec::new(),
    })
}

fn index_entry(source: &Path, destination: &Path) -> Result<FileManifest> {
    let source_path = source.join(INDEX_FILE);
    let destination_path = destination.join(INDEX_FILE);
    let source_sha256 = sha256_file(&source_path)?;
    let filtered = filtered_index(source)?;
    atomic_write(&destination_path, &filtered)?;
    let destination_sha256 = sha256_file(&destination_path)?;
    let (source_len, source_mtime_ns) = fingerprint(&source_path)?;
    let (destination_len, destination_mtime_ns) = fingerprint(&destination_path)?;
    Ok(FileManifest {
        name: INDEX_FILE.to_string(),
        action: "index_filtered".to_string(),
        source_len,
        destination_len,
        source_mtime_ns,
        destination_mtime_ns,
        source_sha256,
        sha256: destination_sha256,
        data_start: None,
        tensors: Vec::new(),
    })
}

fn aligned_entry(source: &Path, destination: &Path, name: &str) -> Result<FileManifest> {
    let source_path = source.join(name);
    let destination_path = destination.join(name);
    let source_file = SafeTensorsFile::open(&source_path)?;
    let source_sha256 = sha256_file(&source_path)?;
    let mut header: BTreeMap<String, Value> =
        serde_json::from_slice(&source_file.mmap[8..source_file.data_start])
            .with_context(|| format!("parse source header {}", source_path.display()))?;
    let mut ordered = source_file
        .tensors()
        .iter()
        .map(|(name, meta)| (name.clone(), meta.clone()))
        .collect::<Vec<_>>();
    ordered.sort_by(|(name_a, meta_a), (name_b, meta_b)| {
        meta_a.data_offsets[0]
            .cmp(&meta_b.data_offsets[0])
            .then_with(|| name_a.cmp(name_b))
    });

    let mut cursor = 0_usize;
    let mut plans = Vec::with_capacity(ordered.len());
    for (tensor_name, meta) in ordered {
        let bytes = source_file.view_bytes(&tensor_name)?;
        let start = align_up(cursor, TENSOR_ALIGNMENT)?;
        let end = checked_add(start, bytes.len(), "tensor end offset")?;
        let object = header
            .get_mut(&tensor_name)
            .and_then(Value::as_object_mut)
            .with_context(|| format!("tensor header missing: {tensor_name}"))?;
        object.insert("data_offsets".to_string(), serde_json::json!([start, end]));
        plans.push(TensorPlan {
            name: tensor_name,
            dtype: meta.dtype,
            shape: meta.shape.clone(),
            source_offsets: meta.data_offsets,
            destination_offsets: [start, end],
        });
        cursor = end;
    }

    let mut header_bytes = serde_json::to_vec(&header).context("serialize aligned header")?;
    let data_start = align_up(
        checked_add(8, header_bytes.len(), "safetensors header end")?,
        PAGE_ALIGNMENT,
    )?;
    header_bytes.resize(data_start - 8, b' ');
    let destination_len = align_up(
        checked_add(data_start, cursor, "aligned file data end")?,
        PAGE_ALIGNMENT,
    )?;

    if let Some(parent) = destination_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = temp_path(&destination_path);
    let result = (|| -> Result<Vec<TensorManifest>> {
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .with_context(|| format!("create {}", temporary.display()))?;
        output.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        output.write_all(&header_bytes)?;
        let mut tensors = Vec::with_capacity(plans.len());
        for plan in &plans {
            let absolute_start = checked_add(
                data_start,
                plan.destination_offsets[0],
                "absolute tensor offset",
            )?;
            let absolute_end = checked_add(
                data_start,
                plan.destination_offsets[1],
                "absolute tensor end",
            )?;
            ensure!(
                absolute_start % TENSOR_ALIGNMENT == 0,
                "internal alignment error for {}",
                plan.name
            );
            output.seek(SeekFrom::Start(absolute_start as u64))?;
            let bytes = source_file.view_bytes(&plan.name)?;
            output.write_all(bytes)?;
            let tensor_sha256 = sha256_bytes(bytes);
            tensors.push(TensorManifest {
                name: plan.name.clone(),
                dtype: plan.dtype,
                shape: plan.shape.clone(),
                source_data_offsets: plan.source_offsets,
                data_offsets: plan.destination_offsets,
                absolute_data_offsets: [absolute_start, absolute_end],
                source_sha256: tensor_sha256.clone(),
                sha256: tensor_sha256,
            });
        }
        output.set_len(destination_len as u64)?;
        output.flush()?;
        drop(output);
        std::fs::rename(&temporary, &destination_path).with_context(|| {
            format!(
                "rename {} to {}",
                temporary.display(),
                destination_path.display()
            )
        })?;
        Ok(tensors)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    let tensors = result?;
    let destination_sha256 = sha256_file(&destination_path)?;
    let (source_len, source_mtime_ns) = fingerprint(&source_path)?;
    let (destination_len_actual, destination_mtime_ns) = fingerprint(&destination_path)?;
    ensure!(
        destination_len_actual == destination_len as u64,
        "aligned file length mismatch for {name}"
    );
    Ok(FileManifest {
        name: name.to_string(),
        action: "aligned".to_string(),
        source_len,
        destination_len: destination_len_actual,
        source_mtime_ns,
        destination_mtime_ns,
        source_sha256,
        sha256: destination_sha256,
        data_start: Some(data_start),
        tensors,
    })
}

#[cfg(unix)]
fn create_symlink(source: &Path, destination: &Path) -> Result<()> {
    let temporary = temp_path(destination);
    let result = (|| -> Result<()> {
        std::os::unix::fs::symlink(source, &temporary).with_context(|| {
            format!(
                "create symlink {} -> {}",
                temporary.display(),
                source.display()
            )
        })?;
        std::fs::rename(&temporary, destination)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

fn ngram_entry(source: &Path, destination: &Path) -> Result<FileManifest> {
    let source_path = source.join(NGRAM_FILE).canonicalize()?;
    let destination_path = destination.join(NGRAM_FILE);
    let source_file = SafeTensorsFile::open(&source_path)?;
    let source_sha256 = sha256_file(&source_path)?;
    create_symlink(&source_path, &destination_path)?;
    ensure!(
        destination_path.canonicalize()? == source_path,
        "ngram symlink points to the wrong file"
    );
    let mut tensors = Vec::with_capacity(source_file.tensors().len());
    for (name, meta) in source_file.tensors() {
        let tensor_sha256 = sha256_bytes(source_file.view_bytes(name)?);
        let absolute = [
            checked_add(source_file.data_start, meta.data_offsets[0], "ngram offset")?,
            checked_add(source_file.data_start, meta.data_offsets[1], "ngram end")?,
        ];
        tensors.push(TensorManifest {
            name: name.clone(),
            dtype: meta.dtype,
            shape: meta.shape.clone(),
            source_data_offsets: meta.data_offsets,
            data_offsets: meta.data_offsets,
            absolute_data_offsets: absolute,
            source_sha256: tensor_sha256.clone(),
            sha256: tensor_sha256,
        });
    }
    let (source_len, source_mtime_ns) = fingerprint(&source_path)?;
    let (destination_len, destination_mtime_ns) = fingerprint(&destination_path)?;
    Ok(FileManifest {
        name: NGRAM_FILE.to_string(),
        action: "symlink".to_string(),
        source_len,
        destination_len,
        source_mtime_ns,
        destination_mtime_ns,
        source_sha256: source_sha256.clone(),
        sha256: source_sha256,
        data_start: Some(source_file.data_start),
        tensors,
    })
}

/// Align a complete text pack and atomically publish its manifest last.
///
/// A second invocation is a no-op when every source/output size and mtime still
/// matches the manifest (whose hashes were computed during generation).
pub fn align_pack(source: &Path, destination: &Path, manifest_path: &Path) -> Result<AlignReport> {
    let started = Instant::now();
    let source = source
        .canonicalize()
        .with_context(|| format!("canonicalize source pack {}", source.display()))?;
    ensure!(source.is_dir(), "source pack is not a directory");
    std::fs::create_dir_all(destination)
        .with_context(|| format!("create destination pack {}", destination.display()))?;
    let destination = destination.canonicalize()?;
    ensure!(
        destination != source && !destination.starts_with(&source),
        "destination must be outside the source pack"
    );
    ensure!(
        !destination.join(VISION_FILE).exists(),
        "destination contains omitted {VISION_FILE}; use a clean text-pack destination"
    );

    let discovered = discover(&source)?;
    let expected = expected_actions(&discovered);
    if let Ok(manifest) = read_manifest(manifest_path) {
        if manifest_is_current(&manifest, &source, &destination, &expected) {
            return Ok(AlignReport {
                source: path_string(&source),
                destination: path_string(&destination),
                manifest: path_string(manifest_path),
                reused: true,
                files: manifest.files.len(),
                aligned_files: discovered.aligned.len(),
                tensors: manifest.total_tensors,
                bytes_written: 0,
                generation_seconds: started.elapsed().as_secs_f64(),
            });
        }
    }

    let mut files = Vec::with_capacity(expected.len());
    for name in &discovered.aligned {
        files.push(aligned_entry(&source, &destination, name)?);
    }
    files.push(index_entry(&source, &destination)?);
    for name in &discovered.copied {
        files.push(copy_entry(&source, &destination, name)?);
    }
    files.push(ngram_entry(&source, &destination)?);
    files.sort_by(|a, b| a.name.cmp(&b.name));
    let total_tensors = files.iter().map(|file| file.tensors.len()).sum();
    let bytes_written = files
        .iter()
        .filter(|file| file.action != "symlink")
        .map(|file| file.destination_len)
        .sum();
    let manifest = PackManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        source: path_string(&source),
        destination: path_string(&destination),
        page_alignment: PAGE_ALIGNMENT,
        tensor_alignment: TENSOR_ALIGNMENT,
        total_tensors,
        files,
    };
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    manifest_bytes.push(b'\n');
    atomic_write(manifest_path, &manifest_bytes)?;

    Ok(AlignReport {
        source: path_string(&source),
        destination: path_string(&destination),
        manifest: path_string(manifest_path),
        reused: false,
        files: manifest.files.len(),
        aligned_files: discovered.aligned.len(),
        tensors: total_tensors,
        bytes_written,
        generation_seconds: started.elapsed().as_secs_f64(),
    })
}

// Small, dependency-free SHA-256. Keeping hashing here avoids changing the
// workspace lockfile, which is owned by the coordinator in this work slice.
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    length_bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0; 64],
            buffer_len: 0,
            length_bytes: 0,
        }
    }

    fn update(&mut self, mut bytes: &[u8]) {
        self.length_bytes = self.length_bytes.wrapping_add(bytes.len() as u64);
        if self.buffer_len != 0 {
            let take = (64 - self.buffer_len).min(bytes.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&bytes[..take]);
            self.buffer_len += take;
            bytes = &bytes[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while bytes.len() >= 64 {
            self.compress(&bytes[..64]);
            bytes = &bytes[64..];
        }
        if !bytes.is_empty() {
            self.buffer[..bytes.len()].copy_from_slice(bytes);
            self.buffer_len = bytes.len();
        }
    }

    fn compress(&mut self, block: &[u8]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        debug_assert_eq!(block.len(), 64);
        let mut schedule = [0_u32; 64];
        for (index, chunk) in block.chunks_exact(4).enumerate() {
            let mut word = [0_u8; 4];
            word.copy_from_slice(chunk);
            schedule[index] = u32::from_be_bytes(word);
        }
        for index in 16..64 {
            let s0 = schedule[index - 15].rotate_right(7)
                ^ schedule[index - 15].rotate_right(18)
                ^ (schedule[index - 15] >> 3);
            let s1 = schedule[index - 2].rotate_right(17)
                ^ schedule[index - 2].rotate_right(19)
                ^ (schedule[index - 2] >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for index in 0..64 {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(sum1)
                .wrapping_add(choose)
                .wrapping_add(K[index])
                .wrapping_add(schedule[index]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = sum0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (state, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *state = state.wrapping_add(value);
        }
    }

    fn finalize_hex(mut self) -> String {
        let length_bits = self.length_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        self.update(&length_bits.to_be_bytes());
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut output = String::with_capacity(64);
        for word in self.state {
            for byte in word.to_be_bytes() {
                output.push(HEX[(byte >> 4) as usize] as char);
                output.push(HEX[(byte & 0x0f) as usize] as char);
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pack;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn home_paths_are_written_relative_to_home() {
        let home = Some("/home/someone");
        assert_eq!(
            home_relative("/home/someone/.cache/x", home),
            "$HOME/.cache/x"
        );
        assert_eq!(home_relative("/home/someone", home), "$HOME");
        assert_eq!(
            home_relative("/home/someone/", Some("/home/someone/")),
            "$HOME/"
        );
        assert_eq!(
            home_relative("/home/someoneelse/x", home),
            "/home/someoneelse/x"
        );
        assert_eq!(home_relative("/tmp/x", home), "/tmp/x");
        assert_eq!(home_relative("relative/name", home), "relative/name");
        assert_eq!(home_relative("/tmp/x", None), "/tmp/x");
        assert_eq!(home_relative("/x", Some("/")), "/x");
    }

    fn temporary_directory(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "loader-align-{label}-{}-{nonce}",
            std::process::id()
        ))
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &[u8])]) {
        let mut payload = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(*bytes);
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "U32",
                    "shape": [bytes.len() / 4],
                    "data_offsets": [start, payload.len()],
                }),
            );
        }
        header.insert(
            "__metadata__".to_string(),
            serde_json::json!({"format": "mlx", "preserved": "yes"}),
        );
        let mut json = serde_json::to_vec(&header).expect("header");
        json.extend_from_slice(b"   ");
        let mut file = File::create(path).expect("create synthetic safetensors");
        file.write_all(&(json.len() as u64).to_le_bytes())
            .expect("length");
        file.write_all(&json).expect("header");
        file.write_all(&payload).expect("payload");
    }

    fn create_synthetic_pack(root: &Path) {
        std::fs::create_dir_all(root.join("tokenizer-compat")).expect("directories");
        let a = 11_u32.to_le_bytes();
        let b = 22_u32.to_le_bytes();
        let m = 33_u32.to_le_bytes();
        let n = 44_u32.to_le_bytes();
        let v = 55_u32.to_le_bytes();
        write_safetensors(
            &root.join("model-00001-of-00001.safetensors"),
            &[("a", &a), ("b", &b)],
        );
        write_safetensors(&root.join(MTP_FILE), &[("mtp", &m)]);
        write_safetensors(&root.join(NGRAM_FILE), &[("ngram", &n)]);
        write_safetensors(&root.join(VISION_FILE), &[("vision", &v)]);
        std::fs::write(root.join("config.json"), b"{\"model\":\"tiny\"}").expect("config");
        std::fs::write(root.join("tokenizer-compat/tokenizer.json"), b"{}").expect("tokenizer");
        std::fs::write(
            root.join(INDEX_FILE),
            serde_json::to_vec(&serde_json::json!({
                "metadata": {"total_size": 20, "other": true},
                "weight_map": {
                    "a": "model-00001-of-00001.safetensors",
                    "b": "model-00001-of-00001.safetensors",
                    "vision": VISION_FILE,
                }
            }))
            .expect("index"),
        )
        .expect("write index");
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let mut hasher = Sha256::new();
        for chunk in b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".chunks(7) {
            hasher.update(chunk);
        }
        assert_eq!(
            hasher.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn synthetic_pack_is_aligned_complete_and_idempotent() {
        let root = temporary_directory("synthetic");
        let source = root.join("source");
        let destination = root.join("destination");
        let manifest_path = root.join("manifest.json");
        create_synthetic_pack(&source);

        let first = align_pack(&source, &destination, &manifest_path).expect("first alignment");
        assert!(!first.reused);
        assert_eq!(first.aligned_files, 2);
        assert_eq!(first.tensors, 4);
        assert!(!destination.join(VISION_FILE).exists());
        assert!(
            destination
                .join("tokenizer-compat/tokenizer.json")
                .is_file()
        );
        let destination_metadata =
            std::fs::symlink_metadata(destination.join(NGRAM_FILE)).expect("symlink");
        assert!(destination_metadata.file_type().is_symlink());
        assert_eq!(
            source.join(NGRAM_FILE).canonicalize().expect("source"),
            destination
                .join(NGRAM_FILE)
                .canonicalize()
                .expect("destination")
        );

        let pack = Pack::open(&destination).expect("open aligned pack");
        assert_eq!(pack.tensor_names(), vec!["a", "b", "mtp", "ngram"]);
        assert_eq!(
            pack.tensor("a")
                .expect("a")
                .0
                .view_bytes("a")
                .expect("bytes"),
            11_u32.to_le_bytes()
        );
        assert_eq!(
            pack.tensor("b")
                .expect("b")
                .0
                .view_bytes("b")
                .expect("bytes"),
            22_u32.to_le_bytes()
        );
        let index: Value = serde_json::from_slice(
            &std::fs::read(destination.join(INDEX_FILE)).expect("read filtered index"),
        )
        .expect("parse filtered index");
        assert!(index["weight_map"].get("vision").is_none());
        assert_eq!(index["metadata"]["total_size"], 8);
        assert_eq!(index["metadata"]["other"], true);

        let manifest = read_manifest(&manifest_path).expect("manifest");
        for file in manifest
            .files
            .iter()
            .filter(|file| file.action == "aligned")
        {
            assert_eq!(file.destination_len as usize % PAGE_ALIGNMENT, 0);
            let data_start = file.data_start.expect("data start");
            assert_eq!(data_start % PAGE_ALIGNMENT, 0);
            for tensor in &file.tensors {
                assert_eq!(tensor.absolute_data_offsets[0] % TENSOR_ALIGNMENT, 0);
                assert_eq!(tensor.source_sha256, tensor.sha256);
            }
        }

        let modified = mtime_ns(&std::fs::metadata(destination.join(MTP_FILE)).expect("mtime"))
            .expect("mtime");
        let second =
            align_pack(&source, &destination, &manifest_path).expect("idempotent alignment");
        assert!(second.reused);
        assert_eq!(second.bytes_written, 0);
        assert_eq!(
            modified,
            mtime_ns(&std::fs::metadata(destination.join(MTP_FILE)).expect("mtime"))
                .expect("mtime")
        );

        std::fs::write(destination.join("config.json"), b"changed").expect("modify output");
        let third =
            align_pack(&source, &destination, &manifest_path).expect("rebuild changed output");
        assert!(!third.reused);
        assert_eq!(
            std::fs::read(source.join("config.json")).expect("source config"),
            std::fs::read(destination.join("config.json")).expect("destination config")
        );
        std::fs::remove_dir_all(root).expect("cleanup");
    }
}
