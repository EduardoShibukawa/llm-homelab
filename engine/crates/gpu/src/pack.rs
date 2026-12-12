//! Pack mapped no-copy: tensor name -> (buffer, offset, shape, dtype).
//!
//! The aligned pack (V0a) pads every shard to a page multiple, so one
//! `MTLBuffer` per *file* wraps the whole mmap and every tensor is a
//! `(buffer, offset, length)` view. Nothing is copied: the CPU reference
//! (`model`) and the kernels share the same page cache.
//!
//! Headers are parsed with `pread` instead of `loader::Pack::open` so the pack
//! is mapped exactly once.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use loader::{DType, IndexJson};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLResidencySet};

use backend::{MetalContext, NoCopyRegion};

/// Extra files that live outside the safetensors index.
const EXTRA_FILES: [&str; 1] = ["mtp.safetensors"];
/// Files read only by the CPU (PLE sidecar): mapped by the pack original, lido
/// pela CPU e, por não ser múltiplo da página, nunca vai para a GPU.
const CPU_ONLY_FILES: [&str; 1] = ["ngram-table.safetensors"];

fn is_cpu_only(name: &str) -> bool {
    CPU_ONLY_FILES.contains(&name)
}

#[derive(Debug, Clone)]
pub struct GpuTensor {
    pub name: String,
    pub file: String,
    pub buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Byte offset inside `buffer` (equals the offset inside the file).
    pub offset: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl GpuTensor {
    /// Handle do buffer (o campo `buffer` continua público para construção).
    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn element_size(&self) -> usize {
        self.dtype
            .element_size()
            .unwrap_or_else(|| panic!("unsupported dtype {:?} for {}", self.dtype, self.name))
    }

    pub fn byte_len(&self) -> usize {
        self.elements() * self.element_size()
    }

    /// CPU-visible bytes (the buffer is shared storage over the pack mmap).
    pub fn bytes(&self) -> &[u8] {
        let pointer = self.buffer.contents().as_ptr() as *const u8;
        debug_assert!(self.buffer.length() >= self.offset + self.byte_len());
        unsafe { std::slice::from_raw_parts(pointer.add(self.offset), self.byte_len()) }
    }

    pub fn as_u32(&self) -> &[u32] {
        assert_eq!(
            self.dtype,
            DType::U32,
            "tensor {} is {:?}, expected U32",
            self.name,
            self.dtype
        );
        let pointer = self.buffer.contents().as_ptr() as *const u32;
        unsafe { std::slice::from_raw_parts(pointer.add(self.offset / 4), self.elements()) }
    }

    pub fn as_bf16_u16(&self) -> &[u16] {
        assert_eq!(
            self.dtype,
            DType::BF16,
            "tensor {} is {:?}, expected BF16",
            self.name,
            self.dtype
        );
        let pointer = self.buffer.contents().as_ptr() as *const u16;
        unsafe { std::slice::from_raw_parts(pointer.add(self.offset / 2), self.elements()) }
    }
}

pub struct GpuPack {
    root: PathBuf,
    regions: BTreeMap<String, NoCopyRegion>,
    tensors: BTreeMap<String, GpuTensor>,
    skipped_files: Vec<String>,
}

impl GpuPack {
    /// Map every shard listed in the index (plus `mtp.safetensors`).
    ///
    /// Files that are not page aligned are skipped with a note in
    /// [`Self::skipped_files`]; the aligned pack never triggers this, the
    /// original pack triggers it everywhere.
    pub fn open(ctx: &MetalContext, root: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_residency(ctx, root, None)
    }

    pub fn open_with_residency(
        ctx: &MetalContext,
        root: impl AsRef<Path>,
        residency: Option<&ProtocolObject<dyn MTLResidencySet>>,
    ) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let index_path = root.join("model.safetensors.index.json");
        let mut files: Vec<String> = Vec::new();
        if index_path.exists() {
            let index: IndexJson = loader::load_index(&index_path)
                .with_context(|| format!("read index {}", index_path.display()))?;
            let mut names: Vec<String> = index.weight_map.values().cloned().collect();
            names.sort();
            names.dedup();
            files.extend(names);
        } else {
            let single = root.join("model.safetensors");
            if single.exists() {
                files.push("model.safetensors".to_string());
            }
        }
        for name in EXTRA_FILES {
            let path = root.join(name);
            if path.exists() && !files.iter().any(|entry| entry == name) {
                files.push(name.to_string());
            }
        }

        let mut regions = BTreeMap::new();
        let mut skipped_files = Vec::new();
        for name in &files {
            let path = root.join(name);
            if !path.exists() {
                bail!("pack shard {} is listed but missing", path.display());
            }
            match NoCopyRegion::open_with_residency(ctx, &path, residency) {
                Ok(region) => {
                    regions.insert(name.clone(), region);
                }
                Err(error) => {
                    skipped_files.push(name.clone());
                    eprintln!("gpu pack: skipping {}: {error}", path.display());
                }
            }
        }
        for name in CPU_ONLY_FILES {
            let path = root.join(name);
            if !path.exists() {
                continue;
            }
            match NoCopyRegion::open(ctx, &path) {
                Ok(region) => {
                    regions.insert(name.to_string(), region);
                }
                Err(error) => {
                    skipped_files.push(name.to_string());
                    eprintln!("gpu pack: skipping {}: {error}", path.display());
                }
            }
        }
        if regions.is_empty() {
            bail!(
                "no shard of {} could be mapped no-copy; is the pack aligned (V0a)?",
                root.display()
            );
        }

        let mut tensors = BTreeMap::new();
        for (file, region) in &regions {
            let path = region.path().to_path_buf();
            for (name, dtype, shape, offset, len) in read_header(&path)? {
                if offset + len > region.len() {
                    bail!(
                        "tensor {name} in {} exceeds the mapping ({} + {} > {})",
                        path.display(),
                        offset,
                        len,
                        region.len()
                    );
                }
                tensors.insert(
                    name.clone(),
                    GpuTensor {
                        name,
                        file: file.clone(),
                        buffer: region.retained(),
                        offset,
                        shape,
                        dtype,
                    },
                );
            }
        }

        Ok(Self {
            root,
            regions,
            tensors,
            skipped_files,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Maior shard de `root` que pode ser mapeado no-copy (ignora arquivos só de
    /// CPU, como o sidecar n-gram, e arquivos que não são múltiplos da página).
    /// Usado pelo teste da V0b para medir o RSS da criação do buffer.
    pub fn largest_mappable_shard(root: impl AsRef<Path>) -> Option<(String, u64)> {
        let root = root.as_ref();
        let page = backend::page_size();
        let mut best: Option<(String, u64)> = None;
        let entries = std::fs::read_dir(root).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
                continue;
            }
            let name = match path.file_name().and_then(|name| name.to_str()) {
                Some(name) => name.to_string(),
                None => continue,
            };
            if is_cpu_only(&name) {
                continue;
            }
            let len = match std::fs::metadata(&path) {
                Ok(meta) => meta.len(),
                Err(_) => continue,
            };
            if len == 0 || len % page as u64 != 0 {
                continue;
            }
            if best.as_ref().is_none_or(|(_, current)| len > *current) {
                best = Some((name, len));
            }
        }
        best
    }

    pub fn tensor(&self, name: &str) -> Option<&GpuTensor> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    pub fn tensors(&self) -> &BTreeMap<String, GpuTensor> {
        &self.tensors
    }

    pub fn region(&self, file: &str) -> Option<&NoCopyRegion> {
        self.regions.get(file)
    }

    pub fn files(&self) -> Vec<String> {
        self.regions.keys().cloned().collect()
    }

    /// Iterador sobre as regiões mapeadas (uma por arquivo).
    pub fn regions(&self) -> impl Iterator<Item = &NoCopyRegion> {
        self.regions.values()
    }

    pub fn skipped_files(&self) -> &[String] {
        &self.skipped_files
    }

    pub fn mapped_bytes(&self) -> usize {
        self.regions.values().map(|region| region.len()).sum()
    }

    /// Largest byte offset of any tensor that is not aligned to `alignment`.
    pub fn first_unaligned_error(&self, alignment: usize) -> Option<(String, usize)> {
        self.tensors
            .values()
            .map(|tensor| (tensor.name.clone(), tensor.offset))
            .find(|(_, offset)| offset % alignment != 0)
    }

    /// Bytes read by a GEMV over a quantized 2-D tensor (`base.weight`, ...).
    pub fn quantized_bytes(&self, base: &str) -> Option<usize> {
        let weight = self.tensor(&format!("{base}.weight"))?;
        let scales = self.tensor(&format!("{base}.scales"))?;
        let biases = self.tensor(&format!("{base}.biases"))?;
        Some(weight.byte_len() + scales.byte_len() + biases.byte_len())
    }
}

/// Read the safetensors header of `path` without mapping it.
///
/// Returns `(name, dtype, shape, offset, byte_len)` with `offset` **absolute**
/// (from the first byte of the file): `8 + len(header) + data_offsets[0]`, which
/// is exactly what a no-copy buffer needs.
fn read_header(path: &Path) -> Result<Vec<(String, DType, Vec<usize>, usize, usize)>> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut length_bytes = [0u8; 8];
    file.read_exact(&mut length_bytes)
        .with_context(|| format!("read header length of {}", path.display()))?;
    let header_len = u64::from_le_bytes(length_bytes) as usize;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .with_context(|| format!("read header of {}", path.display()))?;
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header_bytes)
            .with_context(|| format!("parse header of {}", path.display()))?;
    let data_start = 8 + header_len;
    let mut out = Vec::with_capacity(header.len());
    for (name, value) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype: DType = value
            .get("dtype")
            .and_then(|dtype| serde_json::from_value(dtype.clone()).ok())
            .ok_or_else(|| anyhow!("tensor {name} has no readable dtype"))?;
        let shape: Vec<usize> = value
            .get("shape")
            .and_then(|shape| serde_json::from_value(shape.clone()).ok())
            .unwrap_or_default();
        let data_offsets: [usize; 2] = value
            .get("data_offsets")
            .and_then(|offsets| serde_json::from_value(offsets.clone()).ok())
            .ok_or_else(|| anyhow!("tensor {name} has no readable data_offsets"))?;
        let elements: usize = shape
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| anyhow!("tensor {name} overflows"))?;
        let element_size = dtype.element_size();
        let byte_len = match element_size {
            Some(size) => elements * size,
            None => data_offsets[1] - data_offsets[0],
        };
        out.push((name, dtype, shape, data_start + data_offsets[0], byte_len));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_reader_parses_a_tiny_safetensors() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("gpu-pack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.safetensors");
        let mut payload = Vec::new();
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&2u32.to_le_bytes());
        let header = serde_json::json!({
            "a": {"dtype":"U32","shape":[2],"data_offsets":[0, payload.len()]},
            "__metadata__": {"format":"mlx"}
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let header_len = header_bytes.len();
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header_len as u64).to_le_bytes()).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        drop(file);

        let entries = read_header(&path).unwrap();
        assert_eq!(entries.len(), 1);
        let (name, dtype, shape, offset, len) = &entries[0];
        assert_eq!(name, "a");
        assert_eq!(*dtype, DType::U32);
        assert_eq!(shape, &vec![2usize]);
        // offset absoluto = 8 (len do header) + data_offsets[0]
        assert_eq!(*offset, 8 + header_bytes.len() as u64 as usize);
        assert_eq!(*len, 8);
        let _ = std::fs::remove_dir_all(&dir);
    }
}