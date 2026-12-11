use anyhow::{Result, anyhow};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLSize,
};

pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl MetalContext {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| anyhow!("no command queue"))?;
        Ok(Self { device, queue })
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

    pub fn buffer_from_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let ptr = std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
            .ok_or_else(|| anyhow!("null bytes"))?;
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
