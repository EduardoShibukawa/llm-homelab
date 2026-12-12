//! Recorder: one command buffer per decode step, one reused compute encoder.
//!
//! The spike created a fresh `MTLComputeCommandEncoder` for every dispatch and
//! paid 21.6 µs/dispatch (`rust_metal_chained_v2.json`). This module keeps a
//! single encoder alive for the whole step, sends small parameters with
//! `setBytes` instead of extra buffers, and timestamps the command buffer so
//! the host cost (encode) can be separated from the GPU cost.

use anyhow::{Result, anyhow};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLComputeCommandEncoder,
};

use crate::{DispatchShape, MetalContext, PipelineCache, PipelineKey};

/// Host/GPU accounting for a set of steps.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RecorderStats {
    pub command_buffers: usize,
    pub dispatches: usize,
    pub set_buffer_calls: usize,
    pub set_bytes_calls: usize,
    /// Nanoseconds spent inside `Recorder::dispatch` (encode only).
    pub encode_ns: u128,
    /// Nanoseconds spent committing plus waiting (includes the GPU work).
    pub commit_wait_ns: u128,
    /// Nanoseconds spent in `endEncoding`.
    pub end_encoding_ns: u128,
}

impl RecorderStats {
    pub fn encode_us_per_dispatch(&self) -> f64 {
        if self.dispatches == 0 {
            0.0
        } else {
            self.encode_ns as f64 / self.dispatches as f64 / 1000.0
        }
    }
}

pub struct Recorder<'a> {
    ctx: &'a MetalContext,
    pipelines: &'a PipelineCache,
    buffer: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    stats: RecorderStats,
}

impl<'a> Recorder<'a> {
    pub fn new(ctx: &'a MetalContext, pipelines: &'a PipelineCache) -> Self {
        Self {
            ctx,
            pipelines,
            buffer: None,
            encoder: None,
            stats: RecorderStats::default(),
        }
    }

    pub fn stats(&self) -> RecorderStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = RecorderStats::default();
    }

    /// Start a fresh command buffer (and encoder) for the next step.
    pub fn begin_step(&mut self) -> Result<()> {
        self.finish_encoding()?;
        if let Some(previous) = self.buffer.take() {
            if previous.status() != MTLCommandBufferStatus::Completed {
                return Err(anyhow!(
                    "previous command buffer was neither waited nor completed"
                ));
            }
        }
        self.buffer = Some(self.ctx.command_buffer()?);
        Ok(())
    }

    /// Encode one dispatch.
    ///
    /// `buffers` are `(buffer, offset)` pairs bound to consecutive indices
    /// starting at 0; `params` are uploaded with `setBytes` starting at
    /// `first_param_index` (they must be `u32`, little-endian, as the kernels
    /// declare `constant uint32_t&`).
    pub fn dispatch(
        &mut self,
        key: &PipelineKey,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        params: &[u32],
        first_param_index: usize,
        shape: DispatchShape,
    ) -> Result<()> {
        let started = std::time::Instant::now();
        let pipeline = self.pipelines.get(key)?;
        let encoder = self.ensure_encoder()?.clone();
        self.stats.set_buffer_calls += buffers.len();
        self.stats.set_bytes_calls += params.len();
        encoder.setComputePipelineState(&pipeline.state);
        for (index, (buffer, offset)) in buffers.iter().enumerate() {
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), *offset, index) };
        }
        for (offset, value) in params.iter().enumerate() {
            let bytes = value.to_le_bytes();
            let pointer = std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
                .ok_or_else(|| anyhow!("null parameter pointer"))?;
            unsafe {
                encoder.setBytes_length_atIndex(pointer, bytes.len(), first_param_index + offset)
            };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            shape.threadgroups,
            shape.threads_per_threadgroup,
        );
        self.stats.dispatches += 1;
        self.stats.encode_ns += started.elapsed().as_nanos();
        Ok(())
    }

    /// `endEncoding` for the current step.
    pub fn finish_encoding(&mut self) -> Result<()> {
        let started = std::time::Instant::now();
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
            self.stats.end_encoding_ns += started.elapsed().as_nanos();
        }
        Ok(())
    }

    /// `endEncoding` + `commit`. The command buffer is kept until the next
    /// `begin_step` so `gpu_seconds` can read the timestamps.
    pub fn commit(&mut self) -> Result<()> {
        self.finish_encoding()?;
        if let Some(buffer) = self.buffer.as_ref() {
            buffer.commit();
            self.stats.command_buffers += 1;
        }
        Ok(())
    }

    /// Commit and wait for completion.
    pub fn commit_and_wait(&mut self) -> Result<()> {
        self.commit()?;
        if let Some(buffer) = self.buffer.as_ref() {
            let started = std::time::Instant::now();
            buffer.waitUntilCompleted();
            self.stats.commit_wait_ns += started.elapsed().as_nanos();
            let status = buffer.status();
            if status == MTLCommandBufferStatus::Error {
                let detail = buffer
                    .error()
                    .as_ref()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "unknown Metal error".to_string());
                return Err(anyhow!("command buffer failed: {detail}"));
            }
        }
        Ok(())
    }

    /// GPU time of the current command buffer, in seconds (timestamps).
    pub fn gpu_seconds(&self) -> Option<f64> {
        let buffer = self.buffer.as_ref()?;
        let start = buffer.GPUStartTime();
        let end = buffer.GPUEndTime();
        if start > 0.0 && end > start {
            Some(end - start)
        } else {
            None
        }
    }

    fn ensure_encoder(
        &mut self,
    ) -> Result<&Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> {
        if self.encoder.is_none() {
            if self.buffer.is_none() {
                self.begin_step()?;
            }
            let buffer = self
                .buffer
                .as_ref()
                .ok_or_else(|| anyhow!("recorder has no command buffer"))?;
            let encoder = buffer
                .computeCommandEncoder()
                .ok_or_else(|| anyhow!("no compute encoder"))?;
            self.encoder = Some(encoder);
        }
        Ok(self
            .encoder
            .as_ref()
            .ok_or_else(|| anyhow!("recorder lost its encoder"))?)
    }
}

#[allow(dead_code)]
fn assert_command_buffer_status_import(status: MTLCommandBufferStatus) -> bool {
    status == MTLCommandBufferStatus::Completed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_encode_per_dispatch_is_zero_without_work() {
        let stats = RecorderStats::default();
        assert_eq!(stats.encode_us_per_dispatch(), 0.0);
    }
}