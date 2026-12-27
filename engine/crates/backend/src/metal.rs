//! Thin, explicit wrappers over the Metal objects the engine needs.
//!
//! Conventions used by every crate of the engine (plano V1, §2):
//! - weights are never copied into a `MTLBuffer`; they are mapped no-copy
//!   (`crate::nocopy::NoCopyRegion`) from the aligned pack;
//! - activations use `StorageModeShared`;
//! - the context only creates long-lived objects (device, queue, libraries).

use crate::caps::DeviceCaps;
use anyhow::{Result, anyhow};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResidencySet, MTLResourceOptions, MTLSize,
};

/// Device plus a single command queue. One per process.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Capabilities probed once at open; immutable for the process lifetime.
    pub caps: DeviceCaps,
}

impl MetalContext {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| anyhow!("no command queue"))?;
        let caps = DeviceCaps::from_metal_info(
            device.name().to_string(),
            device.hasUnifiedMemory(),
            device.maxBufferLength(),
            device.recommendedMaxWorkingSetSize(),
            crate::nocopy::page_size(),
        );
        Ok(Self {
            device,
            queue,
            caps,
        })
    }

    /// Immutable hardware capability snapshot (OCP: downstream branches on
    /// this data, never on env vars or `cfg!`).
    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    pub fn compile_library(
        &self,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let ns = NSString::from_str(source);
        self.device
            .newLibraryWithSource_options_error(&ns, None)
            .map_err(|e| anyhow!("compile metallib: {e}"))
    }

    /// Largest single buffer the device accepts (V0b must be >= 4.3 GB).
    pub fn max_buffer_length(&self) -> usize {
        self.device.maxBufferLength()
    }

    /// Budget the OS suggests for GPU-resident memory; reported in artifacts.
    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    pub fn has_unified_memory(&self) -> bool {
        self.device.hasUnifiedMemory()
    }

    /// Fail early and loudly instead of crashing inside Metal.
    pub fn ensure_buffer_capacity(&self, needed: usize) -> Result<()> {
        let limit = self.max_buffer_length();
        if limit < needed {
            return Err(anyhow!(
                "MTLBuffer of {needed} bytes exceeds maxBufferLength {limit}"
            ));
        }
        Ok(())
    }

    /// Residency set used to keep the mapped pack resident (best effort:
    /// `MTLResidencySet` is not available on every macOS release).
    pub fn new_residency_set(
        &self,
        capacity: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        let descriptor = objc2_metal::MTLResidencySetDescriptor::new();
        // SAFETY: invariants upheld by caller; see surrounding context.
        unsafe { descriptor.setInitialCapacity(capacity) };
        self.device
            .newResidencySetWithDescriptor_error(&descriptor)
            .map_err(|e| anyhow!("newResidencySetWithDescriptor: {e}"))
    }

    pub fn command_buffer(&self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("no command buffer"))
    }

    pub fn buffer_from_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let ptr = std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
            .ok_or_else(|| anyhow!("null bytes"))?;
        // SAFETY: invariants upheld by caller; see surrounding context.
        let buf = unsafe {
            self.device.newBufferWithBytes_length_options(
                ptr,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        };
        buf.ok_or_else(|| anyhow!("newBufferWithBytes failed"))
    }

    pub fn buffer_zeros(&self, len: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        self.device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("newBufferWithLength failed"))
    }

    pub fn buffer_zeros_private(
        &self,
        len: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        self.device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| anyhow!("newBufferWithLength failed"))
    }

    /// GPU-side buffer-to-buffer copies in ONE command buffer with a single
    /// `MTLBlitCommandEncoder`. `copies` are
    /// `(source, source_offset, destination, destination_offset, size_bytes)`;
    /// each maps to `copyFromBuffer:toBuffer:` and runs at GPU memory
    /// bandwidth without touching the CPU cache hierarchy.
    ///
    /// When `wait` is set the command buffer is committed and awaited
    /// (synchronous). When `wait` is false it is committed only; because Metal
    /// executes command buffers on this queue in commit order, the copies still
    /// complete before any later command buffer enqueued on `self.queue`.
    pub fn copy_buffers(
        &self,
        copies: &[(
            &ProtocolObject<dyn MTLBuffer>,
            usize,
            &ProtocolObject<dyn MTLBuffer>,
            usize,
            usize,
        )],
        wait: bool,
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let command_buffer = self.command_buffer()?;
        let encoder = command_buffer
            .blitCommandEncoder()
            .ok_or_else(|| anyhow!("no blit command encoder"))?;
        for &(source, source_offset, destination, destination_offset, size) in copies {
            // SAFETY: callers pass live `MTLBuffer`s whose `[offset, offset +
            // size)` sub-ranges are valid (backed by the fixed `BatchSlotPool`
            // layout); Metal does not bounds-check these arguments.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    size,
                );
            }
        }
        encoder.endEncoding();
        command_buffer.commit();
        if wait {
            command_buffer.waitUntilCompleted();
            if command_buffer.status() == MTLCommandBufferStatus::Error {
                let detail = command_buffer
                    .error()
                    .as_ref()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "unknown Metal error".to_string());
                return Err(anyhow!("copy_buffers command buffer failed: {detail}"));
            }
        }
        Ok(())
    }

    /// Submit a GPU-to-GPU blit command buffer on `self.queue` and return its
    /// [`crate::recorder::InFlightCommandBuffer`] handle without waiting.
    ///
    /// Metal executes command buffers on `self.queue` in FIFO commit order, so
    /// subsequent GPU passes see the copied bytes immediately; the host only
    /// needs to call `wait()` before reading/freeing those buffers on the CPU.
    pub fn copy_buffers_in_flight(
        &self,
        copies: &[(
            &ProtocolObject<dyn MTLBuffer>,
            usize,
            &ProtocolObject<dyn MTLBuffer>,
            usize,
            usize,
        )],
    ) -> Result<Option<crate::recorder::InFlightCommandBuffer>> {
        if copies.is_empty() {
            return Ok(None);
        }
        let command_buffer = self.command_buffer()?;
        let encoder = command_buffer
            .blitCommandEncoder()
            .ok_or_else(|| anyhow!("no blit command encoder"))?;
        for &(source, source_offset, destination, destination_offset, size) in copies {
            // SAFETY: callers pass live `MTLBuffer`s whose `[offset, offset +
            // size)` sub-ranges are valid (backed by the fixed `BatchSlotPool`
            // layout); Metal does not bounds-check these arguments.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    size,
                );
            }
        }
        encoder.endEncoding();
        command_buffer.commit();
        Ok(Some(crate::recorder::InFlightCommandBuffer::from_buffer(
            command_buffer,
        )))
    }
}

pub struct Pipeline {
    pub state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub max_threads: usize,
}

impl Pipeline {
    pub fn new(
        ctx: &MetalContext,
        lib: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> Result<Self> {
        let ns = NSString::from_str(name);
        let func = lib
            .newFunctionWithName(&ns)
            .ok_or_else(|| anyhow!("function not found: {name}"))?;
        let state = ctx
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| anyhow!("pipeline {name}: {e}"))?;
        let max_threads = state.maxTotalThreadsPerThreadgroup();
        Ok(Self { state, max_threads })
    }
}

/// Grid/threadgroup pair, kept explicit to avoid silent magic in call sites.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispatchShape {
    pub threadgroups: MTLSize,
    pub threads_per_threadgroup: MTLSize,
}

impl DispatchShape {
    pub fn linear(threadgroups: usize, threads_per_threadgroup: usize) -> Self {
        Self {
            threadgroups: MTLSize {
                width: threadgroups,
                height: 1,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: threads_per_threadgroup,
                height: 1,
                depth: 1,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_reports_a_usable_device() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        assert!(
            ctx.max_buffer_length() >= 1 << 30,
            "maxBufferLength too small"
        );
        assert!(ctx.has_unified_memory(), "engine assumes unified memory");
        let buf = ctx.buffer_zeros(4096).expect("buffer_zeros");
        assert_eq!(buf.length(), 4096);
        let residency = ctx.new_residency_set(4);
        assert!(residency.is_ok(), "residency set should build");
    }
}
