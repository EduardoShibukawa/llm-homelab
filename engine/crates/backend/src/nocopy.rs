//! No-copy buffers over memory-mapped pack shards.
//!
//! `MTLDevice::newBufferWithBytesNoCopy` hands the existing mapping to Metal
//! instead of allocating and copying: the pack (~22 GB) is read directly from
//! the page cache shared with the CPU reference (plano V1, R2). Requirements
//! (V0a): pointer and length aligned to the OS page size, and length <=
//! `maxBufferLength`.
//!
//! **Lifetime contract (correção P1 do juiz da V0b).** With a null deallocator
//! Metal does *not* own the memory: the mapping must stay alive until the last
//! `MTLBuffer` that points into it is released. Cloning a `Retained<MTLBuffer>`
//! keeps the object alive but says nothing about the mapping, so every
//! published handle is a [`BufferHandle`]: the buffer **plus** an `Arc` of the
//! region that owns the `Mmap`. Field order in [`RegionInner`] and in
//! [`BufferHandle`] (buffer declared first) makes Rust release the Metal buffer
//! *before* the mapping is unmapped, so a handle can never outlive its memory.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use memmap2::Mmap;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLAllocation, MTLBuffer, MTLDevice, MTLResidencySet, MTLResourceOptions};

use crate::MetalContext;

/// macOS report page size; also the alignment `mmap` returns.
pub const MACOS_PAGE_SIZE: usize = 16_384;

pub fn page_size() -> usize {
    // SC_PAGESIZE is 16 KiB on every supported macOS release; query it anyway
    // so a future change cannot silently break the no-copy alignment.
    // SAFETY: invariants upheld by caller; see surrounding context.
    let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if value > 0 {
        value as usize
    } else {
        MACOS_PAGE_SIZE
    }
}

/// Memory behind a no-copy buffer, shared by every handle published for it.
///
/// Field order is the contract: Rust drops fields in declaration order, so
/// `buffer` is released **before** `mmap` is unmapped.
struct RegionInner {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    mmap: Mmap,
}

impl RegionInner {
    fn len(&self) -> usize {
        self.mmap.len()
    }

    fn bytes(&self) -> &[u8] {
        &self.mmap
    }
}

/// A `MTLBuffer` together with the owner of the memory it points at.
///
/// This is the only way a no-copy buffer leaves [`NoCopyRegion`]/[`crate::gpu`]:
/// cloning the handle keeps both the Metal object and the mapping alive, so a
/// tensor/handle can safely outlive the pack that created it. When the last
/// handle is dropped, `buffer` (declared first) is released before the `Arc`
/// that unmaps the mapping.
#[derive(Clone)]
pub struct BufferHandle {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// `None` when the buffer owns its memory (arena activations, copies made
    /// with `newBufferWithBytes`, synthetic tensors in tests).
    owner: Option<Arc<RegionInner>>,
}

impl BufferHandle {
    /// Handle for a buffer that owns its own memory (arena, copies, tests).
    pub fn detached(buffer: Retained<ProtocolObject<dyn MTLBuffer>>) -> Self {
        Self {
            buffer,
            owner: None,
        }
    }

    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    /// Length the Metal object reports.
    pub fn length(&self) -> usize {
        self.buffer.length()
    }

    /// CPU-visible start of the buffer (shared storage).
    pub fn contents(&self) -> std::ptr::NonNull<std::ffi::c_void> {
        self.buffer.contents()
    }

    /// Bytes of the backing mapping, when the buffer is a no-copy region.
    pub fn mapping_bytes(&self) -> Option<&[u8]> {
        self.owner.as_ref().map(|owner| owner.bytes())
    }

    /// True when the memory behind the buffer is owned by a mapping held here.
    pub fn is_no_copy(&self) -> bool {
        self.owner.is_some()
    }
}

impl std::ops::Deref for BufferHandle {
    type Target = ProtocolObject<dyn MTLBuffer>;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl std::fmt::Debug for BufferHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferHandle")
            .field("length", &self.buffer.length())
            .field("no_copy", &self.is_no_copy())
            .finish()
    }
}

/// One mapped shard exposed as a single `MTLBuffer`.
pub struct NoCopyRegion {
    path: PathBuf,
    inner: Arc<RegionInner>,
}

impl NoCopyRegion {
    /// Map `path` and wrap the whole mapping in one buffer (no copy).
    pub fn open(ctx: &MetalContext, path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_residency(ctx, path, None)
    }

    /// Same as [`Self::open`], optionally adding the buffer to a residency set.
    pub fn open_with_residency(
        ctx: &MetalContext,
        path: impl AsRef<Path>,
        residency: Option<&ProtocolObject<dyn MTLResidencySet>>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err(anyhow!("cannot map empty file {}", path.display()));
        }
        let page = page_size();
        if !len.is_multiple_of(page) {
            return Err(anyhow!(
                "{} has {} bytes, not a multiple of the {page} B page size: \
                 pad the pack before using no-copy buffers",
                path.display(),
                len
            ));
        }
        // SAFETY: invariants upheld by caller; see surrounding context.
        let mmap =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        let ptr = std::ptr::NonNull::new(mmap.as_ptr() as *mut std::ffi::c_void)
            .ok_or_else(|| anyhow!("null mapping for {}", path.display()))?;
        if !(ptr.as_ptr() as usize).is_multiple_of(page) {
            return Err(anyhow!("mapping of {} is not page aligned", path.display()));
        }
        // The buffer comes first: it is released before `mmap` is unmapped
        // (declaration order of `RegionInner`).
        // SAFETY: invariants upheld by caller; see surrounding context.
        let buffer = unsafe {
            ctx.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or_else(|| anyhow!("newBufferWithBytesNoCopy failed for {}", path.display()))?;
        if let Some(set) = residency {
            add_allocation(set, &buffer);
        }
        Ok(Self {
            path: path.to_path_buf(),
            inner: Arc::new(RegionInner { buffer, mmap }),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.inner.buffer
    }

    /// Handle that keeps the mapping alive as long as it (or a clone) exists.
    ///
    /// This — and not a bare `Retained<MTLBuffer>` — is what callers may store
    /// and let escape the region (ver `gpu::pack::GpuTensor`).
    pub fn retained(&self) -> BufferHandle {
        BufferHandle {
            buffer: self.inner.buffer.clone(),
            owner: Some(Arc::clone(&self.inner)),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }

    /// CPU-visible bytes of the mapping (shared storage).
    pub fn bytes(&self) -> &[u8] {
        self.inner.bytes()
    }

    /// Keep the whole mapping resident for the residency set's lifetime.
    pub fn make_resident(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        add_allocation(set, &self.inner.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// safetensors minúsculo: header JSON curto + 16 B de payload, preenchido
    /// com espaços até 16 KiB (a V0a faz o mesmo no pack real), portanto um
    /// arquivo múltiplo da página que o no-copy aceita.
    fn page_multiple(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let mut header = br#"{"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}}"#.to_vec();
        while (8 + header.len()) % 4 != 0 {
            header.push(b' ');
        }
        let payload: Vec<u8> = (0..4u32).flat_map(|v| v.to_le_bytes()).collect();
        assert!(8 + header.len() + payload.len() <= 16_384);
        let mut file = Vec::with_capacity(16_384);
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(&header);
        file.extend_from_slice(&payload);
        file.resize(16_384, b' ');
        std::fs::write(&path, &file).unwrap();
        path
    }

    #[test]
    fn page_size_is_16kib() {
        assert_eq!(page_size(), 16_384);
    }

    /// Regressão P1 do juiz: um handle publicado sobrevive ao dono do
    /// mapeamento e a memória continua legível (se o mmap tivesse sido
    /// desmontado, esta leitura seria um access-after-unmap).
    #[test]
    fn published_handle_outlives_the_region() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let dir = std::env::temp_dir().join(format!("llmh-nocopy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = page_multiple(&dir, "tiny.safetensors");
        let expected: Vec<u8> = std::fs::read(&path).unwrap();

        let handle = {
            let region = NoCopyRegion::open(&ctx, &path).unwrap();
            assert_eq!(region.len(), 16_384);
            assert_eq!(region.bytes(), expected.as_slice());
            let handle = region.retained();
            drop(region); // dono do mmap destruído antes do handle
            handle
        };
        // clone também sobrevive (é o que `GpuTensor` faz)
        let clone = handle.clone();
        assert_eq!(handle.length(), 16_384);
        assert!(handle.is_no_copy());
        assert_eq!(handle.mapping_bytes(), Some(expected.as_slice()));
        let contents = handle.contents().as_ptr() as *const u8;
        // SAFETY: the mapping is alive (the handle holds the `Arc`); 16 KiB.
        let visible = unsafe { std::slice::from_raw_parts(contents, 16_384) };
        assert_eq!(visible, expected.as_slice());
        drop(clone);
        drop(handle); // último buffer liberado antes do munmap
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Um buffer que não é múltiplo da página (o sidecar n-gram) é recusado com
    /// erro descritivo, nunca mapeado pela metade.
    #[test]
    fn unaligned_file_is_rejected() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let dir = std::env::temp_dir().join(format!("llmh-nocopy-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("odd.safetensors");
        std::fs::write(&path, vec![0u8; 123]).unwrap();
        let error = NoCopyRegion::open(&ctx, &path)
            .err()
            .expect("arquivo desalinhado não pode virar buffer no-copy");
        assert!(format!("{error:#}").contains("not a multiple of"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// O handle de um buffer copiado (arena) não carrega mapping algum.
    #[test]
    fn detached_handle_owns_its_memory() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let buffer = ctx.buffer_from_bytes(&[1u8, 2, 3, 4]).unwrap();
        let handle = BufferHandle::detached(buffer);
        assert!(!handle.is_no_copy());
        assert_eq!(handle.mapping_bytes(), None);
        assert_eq!(handle.length(), 4);
    }
}

fn add_allocation(
    set: &ProtocolObject<dyn MTLResidencySet>,
    buffer: &ProtocolObject<dyn MTLBuffer>,
) {
    // `MTLBuffer: MTLResource: MTLAllocation`: the same Objective-C object,
    // reinterpreted as the allocation protocol.
    let allocation: Retained<ProtocolObject<dyn MTLAllocation>> =
        // SAFETY: invariants upheld by caller; see surrounding context.
        unsafe { Retained::cast_unchecked(buffer.retain()) };
    set.addAllocation(&allocation);
}
