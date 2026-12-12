//! No-copy buffers over memory-mapped pack shards.
//!
//! `MTLDevice::newBufferWithBytesNoCopy` hands the existing mapping to Metal
//! instead of allocating and copying: the pack (~22 GB) is read directly from
//! the page cache shared with the CPU reference (plano V1, R2). Requirements
//! (V0a): pointer and length aligned to the OS page size, and length <=
//! `maxBufferLength`. The mmap is kept alive by this struct and is dropped
//! *after* the buffer (field order), so Metal never touches unmapped memory.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use objc2::Message;
use memmap2::Mmap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLDevice, MTLResidencySet, MTLResourceOptions,
};

use crate::MetalContext;

/// macOS report page size; also the alignment `mmap` returns.
pub const MACOS_PAGE_SIZE: usize = 16_384;

pub fn page_size() -> usize {
    // SC_PAGESIZE is 16 KiB on every supported macOS release; query it anyway
    // so a future change cannot silently break the no-copy alignment.
    let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if value > 0 {
        value as usize
    } else {
        MACOS_PAGE_SIZE
    }
}

/// One mapped shard exposed as a single `MTLBuffer`.
pub struct NoCopyRegion {
    path: PathBuf,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    mmap: Mmap,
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
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap {}", path.display()))?;
        let ptr = std::ptr::NonNull::new(mmap.as_ptr() as *mut std::ffi::c_void)
            .ok_or_else(|| anyhow!("null mapping for {}", path.display()))?;
        if !(ptr.as_ptr() as usize).is_multiple_of(page) {
            return Err(anyhow!(
                "mapping of {} is not page aligned",
                path.display()
            ));
        }
        ctx.ensure_buffer_capacity(len)
            .with_context(|| format!("no-copy buffer for {}", path.display()))?;
        // No deallocator: `mmap` outlives the buffer (declared after it, and
        // Rust drops fields in declaration order).
        let buffer = unsafe {
            ctx.device.newBufferWithBytesNoCopy_length_options_deallocator(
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
            buffer,
            mmap,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    /// Cloned handle to the buffer, for views that outlive this borrow.
    pub fn retained(&self) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        self.buffer.clone()
    }

    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// CPU-visible bytes of the mapping (shared storage).
    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Keep the whole mapping resident for the residency set's lifetime.
    pub fn make_resident(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        add_allocation(set, &self.buffer);
    }
}

fn add_allocation(
    set: &ProtocolObject<dyn MTLResidencySet>,
    buffer: &ProtocolObject<dyn MTLBuffer>,
) {
    // `MTLBuffer: MTLResource: MTLAllocation`: the same Objective-C object,
    // reinterpreted as the allocation protocol.
    let allocation: Retained<ProtocolObject<dyn MTLAllocation>> =
        unsafe { Retained::cast_unchecked(buffer.retain()) };
    set.addAllocation(&allocation);
}