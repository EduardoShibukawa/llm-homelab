use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub mod align;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum DType {
    U32,
    BF16,
    I64,
    F32,
    F16,
    I32,
    U8,
}

impl DType {
    pub fn element_size(self) -> Option<usize> {
        match self {
            DType::U32 | DType::F32 | DType::I32 => Some(4),
            DType::BF16 | DType::F16 => Some(2),
            DType::I64 => Some(8),
            DType::U8 => Some(1),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Debug)]
pub struct SafeTensorsFile {
    path: PathBuf,
    mmap: Mmap,
    tensors: BTreeMap<String, TensorMeta>,
    data_start: usize,
}

impl SafeTensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mmap =
            // SAFETY: invariants upheld by caller; see surrounding context.
            unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        if mmap.len() < 8 {
            bail!("safetensors file too small: {}", path.display());
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let header_end = 8 + header_len;
        if header_end > mmap.len() {
            bail!("invalid safetensors header length in {}", path.display());
        }
        let header: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..header_end])
                .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let mut tensors = BTreeMap::new();
        for (k, v) in header {
            if k == "__metadata__" {
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(v)
                .with_context(|| format!("parse tensor meta {k} in {}", path.display()))?;
            tensors.insert(k, meta);
        }
        Ok(Self {
            path,
            mmap,
            tensors,
            data_start: header_end,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorMeta> {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn view_bytes(&self, name: &str) -> Result<&[u8]> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("tensor not found: {name}"))?;
        let start = self.data_start + meta.data_offsets[0];
        let end = self.data_start + meta.data_offsets[1];
        if end > self.mmap.len() || start > end {
            bail!("tensor out of bounds: {name}");
        }
        let bytes = &self.mmap[start..end];
        if let Some(el) = meta.dtype.element_size() {
            let expected = meta.shape.iter().product::<usize>() * el;
            if bytes.len() != expected {
                bail!(
                    "tensor size mismatch for {name}: got {} expected {} (dtype {:?} shape {:?})",
                    bytes.len(),
                    expected,
                    meta.dtype,
                    meta.shape
                );
            }
        }
        Ok(bytes)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct IndexJson {
    pub weight_map: BTreeMap<String, String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

pub fn load_index(path: impl AsRef<Path>) -> Result<IndexJson> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("read {}", path.as_ref().display()))?;
    let idx: IndexJson =
        serde_json::from_slice(&bytes).context("parse model.safetensors.index.json")?;
    Ok(idx)
}

#[derive(Debug)]
pub struct Pack {
    pub root: PathBuf,
    pub files: BTreeMap<String, SafeTensorsFile>,
}

fn hf_name_alternatives_owned(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(rest) = name.strip_prefix("language_model.model.") {
        out.push(format!("model.language_model.{}", rest)); // HF VL
        out.push(format!("model.{}", rest)); // HF classic
    } else if let Some(rest) = name.strip_prefix("language_model.lm_head.") {
        out.push(format!("lm_head.{}", rest));
    } else if let Some(rest) = name.strip_prefix("language_model.mtp.") {
        out.push(format!("mtp.{}", rest));
    }
    out
}

impl Pack {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let mut files = BTreeMap::new();

        let index_path = root.join("model.safetensors.index.json");
        if index_path.exists() {
            let idx = load_index(&index_path)?;
            let mut shard_names: Vec<String> = idx.weight_map.values().cloned().collect();
            shard_names.sort();
            shard_names.dedup();
            for name in shard_names {
                let p = root.join(&name);
                files.insert(name, SafeTensorsFile::open(&p)?);
            }
        } else {
            // single-file fallback
            let single = root.join("model.safetensors");
            if single.exists() {
                files.insert(
                    "model.safetensors".to_string(),
                    SafeTensorsFile::open(&single)?,
                );
            }
        }

        // Check config.json so we skip mmapping the 12.8 GB ngram sidecar when PLE is explicitly disabled.
        let ple_disabled = std::fs::read_to_string(root.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| {
                v.get("text_config")
                    .and_then(|tc| tc.get("ple_layer_ids"))
                    .or_else(|| v.get("ple_layer_ids"))
                    .and_then(|ids| ids.as_array())
                    .map(|ids| ids.is_empty())
            })
            .unwrap_or(false);

        // extra tensors outside index
        for name in ["mtp.safetensors", "ngram-table.safetensors"] {
            if name == "ngram-table.safetensors" && ple_disabled {
                continue;
            }
            let p = root.join(name);
            if p.exists() && !files.contains_key(name) {
                files.insert(name.to_string(), SafeTensorsFile::open(&p)?);
            }
        }
        // vision is optional; include header if present (manifest may ignore tensors)
        let vision = root.join("model-vision.safetensors");
        if vision.exists() && !files.contains_key("model-vision.safetensors") {
            files.insert(
                "model-vision.safetensors".to_string(),
                SafeTensorsFile::open(&vision)?,
            );
        }

        Ok(Self { root, files })
    }

    pub fn tensor(&self, name: &str) -> Option<(&SafeTensorsFile, &TensorMeta)> {
        for f in self.files.values() {
            if let Some(meta) = f.tensor(name) {
                return Some((f, meta));
            }
        }
        // Fallback: aceitar nomes HF (VL e clássico) além do layout do pack.
        for alt in hf_name_alternatives_owned(name) {
            for f in self.files.values() {
                if let Some(meta) = f.tensor(&alt) {
                    return Some((f, meta));
                }
            }
        }
        None
    }

    pub fn tensor_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for f in self.files.values() {
            names.extend(f.tensors().keys().cloned());
        }
        names.sort();
        names
    }
}

pub fn scaffold_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_safetensors(path: &Path, tensors: serde_json::Value, payload: &[u8]) {
        let header = serde_json::to_vec(&tensors).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(payload).unwrap();
    }

    #[test]
    fn opens_and_reads_u32_and_i64() {
        let dir = std::env::temp_dir().join(format!("loader-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.safetensors");
        // tensor a: U32 [2] values 1,2 ; tensor b: I64 [2] values 3,4
        let mut payload = Vec::new();
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&2u32.to_le_bytes());
        let off_b = payload.len();
        payload.extend_from_slice(&3i64.to_le_bytes());
        payload.extend_from_slice(&4i64.to_le_bytes());
        let header = serde_json::json!({
            "a": {"dtype":"U32","shape":[2],"data_offsets":[0,off_b]},
            "b": {"dtype":"I64","shape":[2],"data_offsets":[off_b,payload.len()]},
            "__metadata__": {"format":"mlx"}
        });
        write_safetensors(&path, header, &payload);

        let st = SafeTensorsFile::open(&path).unwrap();
        assert_eq!(st.tensors().len(), 2);
        let a = st.view_bytes("a").unwrap();
        assert_eq!(
            a,
            &1u32
                .to_le_bytes()
                .into_iter()
                .chain(2u32.to_le_bytes())
                .collect::<Vec<u8>>()[..]
        );
        let b = st.tensor("b").unwrap();
        assert_eq!(b.dtype, DType::I64);
        assert_eq!(b.shape, vec![2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod pack_tests {
    use super::*;
    #[test]
    #[ignore = "requires the real model pack"]
    fn smoke_load_real_pack() {
        let home = std::env::var("HOME").unwrap();
        let pack = PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if !pack.exists() {
            eprintln!("skip: pack missing");
            return;
        }
        let p = Pack::open(&pack).expect("open pack");
        let names = p.tensor_names();
        eprintln!("files={} tensors={}", p.files.len(), names.len());
        assert!(
            names.len() >= 2452,
            "expected >=2452 tensors, got {}",
            names.len()
        );
        // spot check I64 PLE tensors
        let (_, m) = p
            .tensor("language_model.model.layers.1.ple.ple_embedding.layer_multipliers")
            .expect("ple i64");
        assert_eq!(m.dtype, DType::I64);
    }
}

#[cfg(test)]
mod manifest_validation_tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    #[derive(Debug, Deserialize)]
    struct ManifestEntry {
        name: String,
        file: String,
        kind: String,
        role: String,
        #[serde(default)]
        layer: Option<usize>,
        dtype: DType,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
        bits: u8,
        group_size: usize,
        #[serde(default)]
        load_transform: String,
        source_container: String,
    }

    #[derive(Debug, Deserialize)]
    struct Manifest {
        pack: String,
        resolved_sha: String,
        total_tensors: usize,
        by_kind: HashMap<String, usize>,
        by_role: HashMap<String, usize>,
        entries: Vec<ManifestEntry>,
    }

    #[test]
    #[ignore = "requires the real model pack and reference manifest"]
    fn validate_manifest_vs_pack_real() {
        // Load manifest
        let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../docs/tasks/TASK-002-artifacts/manifest/manifest.json");
        if !manifest_path.exists() {
            eprintln!("skip: manifest not found at {}", manifest_path.display());
            return;
        }
        let manifest_bytes = std::fs::read(&manifest_path).expect("read manifest");
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes).expect("parse manifest");

        // Load pack
        let home = std::env::var("HOME").unwrap();
        let pack_path = PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if !pack_path.exists() {
            eprintln!("skip: pack not found at {}", pack_path.display());
            return;
        }
        let pack = Pack::open(&pack_path).expect("open pack");

        // Validate counts by kind
        let mut kind_counts: HashMap<String, usize> = HashMap::new();
        for entry in &manifest.entries {
            *kind_counts.entry(entry.kind.clone()).or_insert(0) += 1;
        }

        let expected_kinds = [
            ("trunk_text", 2058),
            ("vision", 333),
            ("mtp", 58),
            ("ngram", 3),
        ];
        for (kind, expected) in expected_kinds {
            let actual = kind_counts.get(kind).copied().unwrap_or(0);
            assert_eq!(
                actual, expected,
                "kind count mismatch for {}: expected {}, got {}",
                kind, expected, actual
            );
        }
        eprintln!("Kind counts validated: {:?}", kind_counts);

        // Validate each manifest entry exists in pack and matches
        let mut missing = Vec::new();
        let mut mismatches = Vec::new();
        for entry in &manifest.entries {
            // Skip vision tensors (explicitly ignored per task)
            if entry.kind == "vision" {
                continue;
            }
            let (file, meta) = match pack.tensor(&entry.name) {
                Some(t) => t,
                None => {
                    missing.push(entry.name.clone());
                    continue;
                }
            };

            // Validate dtype
            if meta.dtype != entry.dtype {
                mismatches.push(format!(
                    "{}: dtype mismatch: manifest={:?} pack={:?}",
                    entry.name, entry.dtype, meta.dtype
                ));
            }

            // Validate shape
            if meta.shape != entry.shape {
                mismatches.push(format!(
                    "{}: shape mismatch: manifest={:?} pack={:?}",
                    entry.name, entry.shape, meta.shape
                ));
            }

            // Validate data_offsets
            if meta.data_offsets != entry.data_offsets {
                mismatches.push(format!(
                    "{}: data_offsets mismatch: manifest={:?} pack={:?}",
                    entry.name, entry.data_offsets, meta.data_offsets
                ));
            }
        }

        if !missing.is_empty() {
            eprintln!("Missing tensors in pack ({})", missing.len());
            for m in &missing[..missing.len().min(20)] {
                eprintln!("  {}", m);
            }
            panic!("{} tensors from manifest not found in pack", missing.len());
        }
        if !mismatches.is_empty() {
            eprintln!("Metadata mismatches ({})", mismatches.len());
            for m in &mismatches[..mismatches.len().min(20)] {
                eprintln!("  {}", m);
            }
            panic!("{} tensor metadata mismatches", mismatches.len());
        }

        // Validate MTP and ngram files are accessible
        for extra in ["mtp.safetensors", "ngram-table.safetensors"] {
            if pack.files.contains_key(extra) {
                let file = &pack.files[extra];
                eprintln!("Extra file {} has {} tensors", extra, file.tensors().len());
                // Validate MTP count (58 tensors expected)
                if extra == "mtp.safetensors" {
                    assert_eq!(
                        file.tensors().len(),
                        58,
                        "mtp.safetensors should have 58 tensors"
                    );
                }
                // Validate ngram count (3 tensors expected)
                if extra == "ngram-table.safetensors" {
                    assert_eq!(
                        file.tensors().len(),
                        3,
                        "ngram-table.safetensors should have 3 tensors"
                    );
                }
            } else {
                panic!("Expected extra file {} not found in pack", extra);
            }
        }

        eprintln!("Manifest vs Pack validation PASSED");
    }
}
