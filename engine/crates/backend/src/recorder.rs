//! Recorder: one command buffer per decode step, one reused compute encoder.
//!
//! V0b kept a single serial `MTLComputeCommandEncoder` alive for the whole step
//! and sent small parameters with `setBytes`. V11a extends `Recorder` with:
//! - `MTLDispatchType::Concurrent` and explicit `memoryBarrierWithScope(Buffers)`;
//! - capture mode (`new_capture`) so `gpu::plan` can resolve pipelines and
//!   buffer bindings once at load time without touching sibling block modules;
//! - fast replay (`replay_resolved` / `dispatch_resolved`) with batched
//!   `setBuffers:offsets:withRange:`, redundant pipeline-state elision,
//!   optional `commandBufferWithUnretainedReferences`, and whole-step timing;
//! - async `commit_in_flight` for double-buffered CPU/GPU overlap.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

use anyhow::{Result, anyhow};
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLDispatchType, MTLEvent, MTLSharedEvent,
};

use crate::{DispatchShape, MetalContext, PipelineCache, PipelineKey};

/// Maximum buffers batched onto the stack in `Recorder::dispatch`.
const STACK_BUFFER_BATCH: usize = 16;

/// Host/GPU accounting for a set of steps.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RecorderStats {
    pub command_buffers: usize,
    pub dispatches: usize,
    pub set_buffer_calls: usize,
    pub set_bytes_calls: usize,
    /// Number of `memoryBarrierWithScope` calls emitted (concurrent mode).
    pub barriers: usize,
    /// Nanoseconds spent encoding dispatches on the CPU.
    pub encode_ns: u128,
    /// Nanoseconds spent waiting for GPU completion (`waitUntilCompleted`).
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

    pub fn encode_ms(&self) -> f64 {
        self.encode_ns as f64 / 1_000_000.0
    }
}

/// One dispatch recorded in capture mode (load-time plan construction).
#[derive(Debug, Clone)]
pub struct CapturedDispatch {
    pub kernel_name: String,
    pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub buffers: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
    pub params: Vec<u32>,
    pub first_param_index: usize,
    pub shape: DispatchShape,
}

/// Pre-resolved dispatch ready for tight replay with zero allocations.
///
/// Owns `Retained` handles to the pipeline state and every bound `MTLBuffer`
/// so the raw `buffer_ptrs` passed to `setBuffers:offsets:withRange:` remain
/// valid for the entire lifetime of this struct (even when moved).
#[derive(Debug)]
pub struct ResolvedDispatch {
    pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub pipeline_ptr: usize,
    pub buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub buffer_ptrs: Vec<*const ProtocolObject<dyn MTLBuffer>>,
    pub buffer_offsets: Vec<usize>,
    pub params: Vec<u32>,
    pub first_param_index: usize,
    pub shape: DispatchShape,
    /// When `true` and the encoder uses `MTLDispatchType::Concurrent`, emit
    /// `memoryBarrierWithScope(Buffers)` immediately before this dispatch.
    pub barrier_before: bool,
}

// SAFETY: `Retained<ProtocolObject<dyn MTLBuffer>>` and
// `Retained<ProtocolObject<dyn MTLComputePipelineState>>` are immutable Metal
// handles; `buffer_ptrs` point to the owned ObjC objects inside `buffers`,
// which stay at stable heap addresses when `ResolvedDispatch` is moved.
unsafe impl Send for ResolvedDispatch {}

impl Clone for ResolvedDispatch {
    fn clone(&self) -> Self {
        let buffers = self.buffers.clone();
        let buffer_ptrs = buffers.iter().map(Retained::as_ptr).collect();
        Self {
            pipeline: self.pipeline.clone(),
            pipeline_ptr: self.pipeline_ptr,
            buffers,
            buffer_ptrs,
            buffer_offsets: self.buffer_offsets.clone(),
            params: self.params.clone(),
            first_param_index: self.first_param_index,
            shape: self.shape,
            barrier_before: self.barrier_before,
        }
    }
}

impl ResolvedDispatch {
    pub fn from_captured(captured: CapturedDispatch, barrier_before: bool) -> Self {
        let pipeline_ptr = Retained::as_ptr(&captured.pipeline) as usize;
        let mut buffers = Vec::with_capacity(captured.buffers.len());
        let mut buffer_ptrs = Vec::with_capacity(captured.buffers.len());
        let mut buffer_offsets = Vec::with_capacity(captured.buffers.len());
        for (buffer, offset) in captured.buffers {
            buffer_ptrs.push(Retained::as_ptr(&buffer));
            buffers.push(buffer);
            buffer_offsets.push(offset);
        }
        Self {
            pipeline: captured.pipeline,
            pipeline_ptr,
            buffers,
            buffer_ptrs,
            buffer_offsets,
            params: captured.params,
            first_param_index: captured.first_param_index,
            shape: captured.shape,
            barrier_before,
        }
    }

    /// Replace buffer binding `slot` (used when building double-buffered plan
    /// variants for slot 0 and slot 1).
    pub fn replace_buffer(
        &mut self,
        slot: usize,
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        offset: usize,
    ) {
        let ptr = Retained::as_ptr(&buffer);
        self.buffers[slot] = buffer;
        self.buffer_ptrs[slot] = ptr;
        self.buffer_offsets[slot] = offset;
    }
}

/// IDXo: a CPU-signalable GPU event (`MTLSharedEvent`). A command buffer
/// can wait on it mid-stream ([`Recorder::encode_wait_event`]) and the host
/// releases it with [`SharedEvent::signal`]. Values must only grow.
pub struct SharedEvent {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

// SAFETY: MTLSharedEvent is thread-safe (Send + Sync per the protocol).
unsafe impl Send for SharedEvent {}

impl SharedEvent {
    pub fn new(ctx: &MetalContext) -> Result<Self> {
        let event = ctx
            .device
            .newSharedEvent()
            .ok_or_else(|| anyhow!("no shared event"))?;
        Ok(Self { event })
    }

    /// Set the event's value (releases GPU waits for values `<= value`).
    pub fn signal(&self, value: u64) {
        self.event.setSignaledValue(value);
    }

    pub fn value(&self) -> u64 {
        self.event.signaledValue()
    }
}

/// IDXp: a fully encoded command buffer not yet committed
/// ([`Recorder::take_uncommitted`]).
pub struct UncommittedCommandBuffer {
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

// SAFETY: as for `InFlightCommandBuffer`; used only by the owning engine thread.
unsafe impl Send for UncommittedCommandBuffer {}

impl UncommittedCommandBuffer {
    /// Commit it to its queue (after every buffer committed before).
    pub fn commit(self) -> InFlightCommandBuffer {
        self.buffer.commit();
        InFlightCommandBuffer { buffer: self.buffer }
    }
}

/// Handle to a committed command buffer still executing on the GPU.
pub struct InFlightCommandBuffer {
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

// SAFETY: Metal command buffers can be waited on from the owning engine thread
// after being moved across threads when no concurrent mutable access exists.
unsafe impl Send for InFlightCommandBuffer {}

impl InFlightCommandBuffer {
    pub(crate) fn from_buffer(buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>) -> Self {
        Self { buffer }
    }

    /// Block until the GPU finishes executing this command buffer and return
    /// `(gpu_seconds, wait_ns)`.
    pub fn wait(self) -> Result<(Option<f64>, u128)> {
        let started = Instant::now();
        self.buffer.waitUntilCompleted();
        let wait_ns = started.elapsed().as_nanos();
        let status = self.buffer.status();
        if status == MTLCommandBufferStatus::Error {
            let detail = self
                .buffer
                .error()
                .as_ref()
                .map(|error| error.to_string())
                .unwrap_or_else(|| "unknown Metal error".to_string());
            return Err(anyhow!("command buffer failed: {detail}"));
        }
        let start = self.buffer.GPUStartTime();
        let end = self.buffer.GPUEndTime();
        let gpu_seconds = if start > 0.0 && end > start {
            Some(end - start)
        } else {
            None
        };
        Ok((gpu_seconds, wait_ns))
    }
}

pub struct Recorder<'a> {
    ctx: &'a MetalContext,
    pipelines: &'a PipelineCache,
    dispatch_type: MTLDispatchType,
    unretained_references: bool,
    capture_mode: bool,
    captured: Vec<CapturedDispatch>,
    buffer: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    last_pipeline_ptr: usize,
    stats: RecorderStats,
}

impl<'a> Recorder<'a> {
    /// Default serial recorder (100% compatible with all existing blocks/tests).
    pub fn new(ctx: &'a MetalContext, pipelines: &'a PipelineCache) -> Self {
        Self::with_dispatch_type(ctx, pipelines, MTLDispatchType::Serial)
    }

    /// Concurrent compute encoder (`MTLDispatchType::Concurrent`). Callers
    /// must emit [`Recorder::memory_barrier`] wherever a data dependency exists.
    pub fn new_concurrent(ctx: &'a MetalContext, pipelines: &'a PipelineCache) -> Self {
        Self::with_dispatch_type(ctx, pipelines, MTLDispatchType::Concurrent)
    }

    /// Capture-only recorder: resolves pipelines and records every `dispatch`
    /// call without touching the command queue or GPU.
    pub fn new_capture(ctx: &'a MetalContext, pipelines: &'a PipelineCache) -> Self {
        Self {
            ctx,
            pipelines,
            dispatch_type: MTLDispatchType::Serial,
            unretained_references: false,
            capture_mode: true,
            captured: Vec::new(),
            buffer: None,
            encoder: None,
            last_pipeline_ptr: 0,
            stats: RecorderStats::default(),
        }
    }

    fn with_dispatch_type(
        ctx: &'a MetalContext,
        pipelines: &'a PipelineCache,
        dispatch_type: MTLDispatchType,
    ) -> Self {
        Self {
            ctx,
            pipelines,
            dispatch_type,
            unretained_references: false,
            capture_mode: false,
            captured: Vec::new(),
            buffer: None,
            encoder: None,
            last_pipeline_ptr: 0,
            stats: RecorderStats::default(),
        }
    }

    pub fn dispatch_type(&self) -> MTLDispatchType {
        self.dispatch_type
    }

    /// Opt in to `commandBufferWithUnretainedReferences`.
    ///
    /// # Safety contract
    /// Every `MTLBuffer` and `MTLComputePipelineState` bound into subsequent
    /// command buffers MUST remain alive until after the command buffer
    /// completes on the GPU.
    pub fn set_unretained_references(&mut self, enabled: bool) {
        self.unretained_references = enabled;
    }

    /// Drain dispatches recorded in capture mode.
    pub fn take_captured(&mut self) -> Vec<CapturedDispatch> {
        std::mem::take(&mut self.captured)
    }

    pub fn stats(&self) -> RecorderStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = RecorderStats::default();
    }

    /// Start a fresh command buffer (and encoder) for the next step.
    pub fn begin_step(&mut self) -> Result<()> {
        if self.capture_mode {
            return Ok(());
        }
        self.finish_encoding()?;
        if let Some(previous) = self.buffer.take()
            && previous.status() != MTLCommandBufferStatus::Completed
        {
            return Err(anyhow!(
                "previous command buffer was neither waited nor completed"
            ));
        }
        let command_buffer = if self.unretained_references {
            self.ctx
                .queue
                .commandBufferWithUnretainedReferences()
                .ok_or_else(|| anyhow!("no unretained command buffer"))?
        } else {
            self.ctx.command_buffer()?
        };
        self.buffer = Some(command_buffer);
        self.last_pipeline_ptr = 0;
        Ok(())
    }

    /// Emit a buffer memory barrier on a concurrent compute encoder.
    /// No-op on serial encoders and in capture mode.
    pub fn memory_barrier(&mut self) -> Result<()> {
        if self.capture_mode || self.dispatch_type != MTLDispatchType::Concurrent {
            return Ok(());
        }
        let encoder = self.ensure_encoder()?;
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.stats.barriers += 1;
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
        let started = Instant::now();
        let pipeline = self.pipelines.get(key)?;
        if self.capture_mode {
            let owned_buffers = buffers
                .iter()
                .map(|&(buffer, offset)| (buffer.retain(), offset))
                .collect();
            self.captured.push(CapturedDispatch {
                kernel_name: key.name.clone(),
                pipeline: pipeline.state,
                buffers: owned_buffers,
                params: params.to_vec(),
                first_param_index,
                shape,
            });
            self.stats.dispatches += 1;
            self.stats.set_buffer_calls += buffers.len();
            self.stats.set_bytes_calls += params.len();
            return Ok(());
        }

        let pipeline_ptr = Retained::as_ptr(&pipeline.state) as usize;
        let last_pipeline = self.last_pipeline_ptr;
        let encoder = self.ensure_encoder()?;
        if pipeline_ptr != last_pipeline {
            encoder.setComputePipelineState(&pipeline.state);
        }
        if !buffers.is_empty() {
            if buffers.len() <= STACK_BUFFER_BATCH {
                let mut ptrs = [std::ptr::null::<ProtocolObject<dyn MTLBuffer>>(); STACK_BUFFER_BATCH];
                let mut offsets = [0usize; STACK_BUFFER_BATCH];
                for (index, &(buffer, offset)) in buffers.iter().enumerate() {
                    ptrs[index] = buffer as *const ProtocolObject<dyn MTLBuffer>;
                    offsets[index] = offset;
                }
                // SAFETY: invariants upheld by caller; see surrounding context.
                unsafe {
                    encoder.setBuffers_offsets_withRange(
                        NonNull::new_unchecked(ptrs.as_mut_ptr()),
                        NonNull::new_unchecked(offsets.as_mut_ptr()),
                        NSRange::new(0, buffers.len()),
                    );
                }
            } else {
                for (index, &(buffer, offset)) in buffers.iter().enumerate() {
                    // SAFETY: invariants upheld by caller; see surrounding context.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), offset, index) };
                }
            }
        }
        for (offset, value) in params.iter().enumerate() {
            let le = value.to_le();
            let pointer = NonNull::from(&le).cast::<c_void>();
            // SAFETY: invariants upheld by caller; see surrounding context.
            unsafe {
                encoder.setBytes_length_atIndex(pointer, 4, first_param_index + offset);
            }
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            shape.threadgroups,
            shape.threads_per_threadgroup,
        );
        self.last_pipeline_ptr = pipeline_ptr;
        self.stats.set_buffer_calls += buffers.len();
        self.stats.set_bytes_calls += params.len();
        self.stats.dispatches += 1;
        self.stats.encode_ns += started.elapsed().as_nanos();
        Ok(())
    }

    /// Fast replay of a slice of pre-resolved dispatches on the single active
    /// compute encoder. Takes a single timestamp around the whole slice,
    /// batches buffer bindings with `setBuffers:offsets:withRange:`, skips
    /// redundant `setComputePipelineState` calls, and emits memory barriers
    /// only where marked.
    pub fn replay_resolved(&mut self, dispatches: &[ResolvedDispatch]) -> Result<()> {
        if dispatches.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let concurrent = self.dispatch_type == MTLDispatchType::Concurrent;
        let mut last_pipeline = self.last_pipeline_ptr;
        let mut set_buffer_calls = 0usize;
        let mut set_bytes_calls = 0usize;
        let mut barriers = 0usize;

        {
            let encoder = self.ensure_encoder()?;
            for dispatch in dispatches {
                if concurrent && dispatch.barrier_before {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    barriers += 1;
                }
                if dispatch.pipeline_ptr != last_pipeline {
                    encoder.setComputePipelineState(&dispatch.pipeline);
                    last_pipeline = dispatch.pipeline_ptr;
                }
                let n_bufs = dispatch.buffer_ptrs.len();
                if n_bufs > 0 {
                    // SAFETY: invariants upheld by caller; see surrounding context.
                    unsafe {
                        encoder.setBuffers_offsets_withRange(
                            NonNull::new_unchecked(
                                dispatch.buffer_ptrs.as_ptr()
                                    as *mut *const ProtocolObject<dyn MTLBuffer>,
                            ),
                            NonNull::new_unchecked(dispatch.buffer_offsets.as_ptr() as *mut usize),
                            NSRange::new(0, n_bufs),
                        );
                    }
                    set_buffer_calls += n_bufs;
                }
                let first_param = dispatch.first_param_index;
                for (offset, value) in dispatch.params.iter().enumerate() {
                    let le = value.to_le();
                    let pointer = NonNull::from(&le).cast::<c_void>();
                    // SAFETY: invariants upheld by caller; see surrounding context.
                    unsafe {
                        encoder.setBytes_length_atIndex(pointer, 4, first_param + offset);
                    }
                }
                set_bytes_calls += dispatch.params.len();
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    dispatch.shape.threadgroups,
                    dispatch.shape.threads_per_threadgroup,
                );
            }
        }

        self.last_pipeline_ptr = last_pipeline;
        self.stats.set_buffer_calls += set_buffer_calls;
        self.stats.set_bytes_calls += set_bytes_calls;
        self.stats.barriers += barriers;
        self.stats.dispatches += dispatches.len();
        self.stats.encode_ns += started.elapsed().as_nanos();
        Ok(())
    }

    /// IDXp: [`Self::replay_resolved`], but some scalar params are bound from a
    /// GPU buffer instead of `setBytes`. Each override is
    /// `(dispatch_idx, param_idx, buffer, offset)`: param `param_idx` of
    /// dispatch `dispatch_idx` is read from `buffer + offset` (a kernel's
    /// `constant uint&` argument accepts either binding). The value can thus
    /// be written by an earlier kernel of the same command buffer.
    pub fn replay_resolved_param_buffers(
        &mut self,
        dispatches: &[ResolvedDispatch],
        overrides: &[(usize, usize, &ProtocolObject<dyn MTLBuffer>, usize)],
    ) -> Result<()> {
        if dispatches.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let concurrent = self.dispatch_type == MTLDispatchType::Concurrent;
        let mut last_pipeline = self.last_pipeline_ptr;
        let mut set_buffer_calls = 0usize;
        let mut set_bytes_calls = 0usize;
        let mut barriers = 0usize;
        {
            let encoder = self.ensure_encoder()?;
            for (idx, dispatch) in dispatches.iter().enumerate() {
                if concurrent && dispatch.barrier_before {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    barriers += 1;
                }
                if dispatch.pipeline_ptr != last_pipeline {
                    encoder.setComputePipelineState(&dispatch.pipeline);
                    last_pipeline = dispatch.pipeline_ptr;
                }
                let n_bufs = dispatch.buffer_ptrs.len();
                if n_bufs > 0 {
                    // SAFETY: invariants upheld by caller; see surrounding context.
                    unsafe {
                        encoder.setBuffers_offsets_withRange(
                            NonNull::new_unchecked(
                                dispatch.buffer_ptrs.as_ptr()
                                    as *mut *const ProtocolObject<dyn MTLBuffer>,
                            ),
                            NonNull::new_unchecked(dispatch.buffer_offsets.as_ptr() as *mut usize),
                            NSRange::new(0, n_bufs),
                        );
                    }
                    set_buffer_calls += n_bufs;
                }
                let first_param = dispatch.first_param_index;
                for (offset, value) in dispatch.params.iter().enumerate() {
                    if let Some(&(_, _, buffer, buf_offset)) = overrides
                        .iter()
                        .find(|o| o.0 == idx && o.1 == offset)
                    {
                        // SAFETY: invariants upheld by caller; see surrounding context.
                        unsafe {
                            encoder.setBuffer_offset_atIndex(
                                Some(buffer),
                                buf_offset,
                                first_param + offset,
                            );
                        }
                        set_buffer_calls += 1;
                        continue;
                    }
                    let le = value.to_le();
                    let pointer = NonNull::from(&le).cast::<c_void>();
                    // SAFETY: invariants upheld by caller; see surrounding context.
                    unsafe {
                        encoder.setBytes_length_atIndex(pointer, 4, first_param + offset);
                    }
                    set_bytes_calls += 1;
                }
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    dispatch.shape.threadgroups,
                    dispatch.shape.threads_per_threadgroup,
                );
            }
        }
        self.last_pipeline_ptr = last_pipeline;
        self.stats.set_buffer_calls += set_buffer_calls;
        self.stats.set_bytes_calls += set_bytes_calls;
        self.stats.barriers += barriers;
        self.stats.dispatches += dispatches.len();
        self.stats.encode_ns += started.elapsed().as_nanos();
        Ok(())
    }

    /// Encode a single pre-resolved dispatch with custom `params` (used for
    /// position-dependent QSA kernels such as `kv_append` and `sdpa`).
    pub fn replay_one_with_params(
        &mut self,
        dispatch: &ResolvedDispatch,
        params: &[u32],
    ) -> Result<()> {
        let started = Instant::now();
        let concurrent = self.dispatch_type == MTLDispatchType::Concurrent;
        let mut last_pipeline = self.last_pipeline_ptr;
        let mut barriers = 0usize;
        {
            let encoder = self.ensure_encoder()?;
            if concurrent && dispatch.barrier_before {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                barriers = 1;
            }
            if dispatch.pipeline_ptr != last_pipeline {
                encoder.setComputePipelineState(&dispatch.pipeline);
                last_pipeline = dispatch.pipeline_ptr;
            }
            let n_bufs = dispatch.buffer_ptrs.len();
            if n_bufs > 0 {
                // SAFETY: invariants upheld by caller; see surrounding context.
                unsafe {
                    encoder.setBuffers_offsets_withRange(
                        NonNull::new_unchecked(
                            dispatch.buffer_ptrs.as_ptr()
                                as *mut *const ProtocolObject<dyn MTLBuffer>,
                        ),
                        NonNull::new_unchecked(dispatch.buffer_offsets.as_ptr() as *mut usize),
                        NSRange::new(0, n_bufs),
                    );
                }
            }
            let first_param = dispatch.first_param_index;
            for (offset, value) in params.iter().enumerate() {
                let le = value.to_le();
                let pointer = NonNull::from(&le).cast::<c_void>();
                // SAFETY: invariants upheld by caller; see surrounding context.
                unsafe {
                    encoder.setBytes_length_atIndex(pointer, 4, first_param + offset);
                }
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                dispatch.shape.threadgroups,
                dispatch.shape.threads_per_threadgroup,
            );
        }
        self.last_pipeline_ptr = last_pipeline;
        self.stats.set_buffer_calls += dispatch.buffer_ptrs.len();
        self.stats.set_bytes_calls += params.len();
        self.stats.barriers += barriers;
        self.stats.dispatches += 1;
        self.stats.encode_ns += started.elapsed().as_nanos();
        Ok(())
    }

    /// IDXp: end encoding and hand over the command buffer without
    /// committing it, so it can be committed later (after another one).
    pub fn take_uncommitted(&mut self) -> Result<UncommittedCommandBuffer> {
        self.finish_encoding()?;
        let buffer = self
            .buffer
            .take()
            .ok_or_else(|| anyhow!("take_uncommitted called without an active command buffer"))?;
        self.stats.command_buffers += 1;
        Ok(UncommittedCommandBuffer { buffer })
    }

    /// `endEncoding` for the current step.
    pub fn finish_encoding(&mut self) -> Result<()> {
        if self.capture_mode {
            return Ok(());
        }
        if let Some(encoder) = self.encoder.take() {
            let started = Instant::now();
            encoder.endEncoding();
            self.stats.end_encoding_ns += started.elapsed().as_nanos();
            self.last_pipeline_ptr = 0;
        }
        Ok(())
    }

    /// IDXo: end the current compute encoder and make the GPU wait, at this
    /// point of the command buffer, until `event` reaches `value`. Later
    /// dispatches go to a new encoder of the same command buffer. The host
    /// must eventually signal `value`, or the command buffer never completes.
    pub fn encode_wait_event(&mut self, event: &SharedEvent, value: u64) -> Result<()> {
        if self.capture_mode {
            return Ok(());
        }
        self.finish_encoding()?;
        if self.buffer.is_none() {
            self.begin_step()?;
        }
        let buffer = self
            .buffer
            .as_ref()
            .ok_or_else(|| anyhow!("recorder has no command buffer"))?;
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*event.event);
        buffer.encodeWaitForEvent_value(ev, value);
        Ok(())
    }

    /// IDXo: wait for a command buffer already sent with [`Self::commit`].
    pub fn wait_committed(&mut self) -> Result<()> {
        if self.capture_mode {
            return Ok(());
        }
        if let Some(buffer) = self.buffer.as_ref() {
            let started = Instant::now();
            buffer.waitUntilCompleted();
            self.stats.commit_wait_ns += started.elapsed().as_nanos();
            if buffer.status() == MTLCommandBufferStatus::Error {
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

    /// `endEncoding` + `commit`. The command buffer is kept until the next
    /// `begin_step` so `gpu_seconds` can read the timestamps.
    pub fn commit(&mut self) -> Result<()> {
        if self.capture_mode {
            return Ok(());
        }
        self.finish_encoding()?;
        if let Some(buffer) = self.buffer.as_ref() {
            buffer.commit();
            self.stats.command_buffers += 1;
        }
        Ok(())
    }

    /// `endEncoding` + `commit`, detaching the command buffer as an
    /// [`InFlightCommandBuffer`] so the recorder can immediately start
    /// encoding the next step (double buffering).
    pub fn commit_in_flight(&mut self) -> Result<InFlightCommandBuffer> {
        self.finish_encoding()?;
        let buffer = self
            .buffer
            .take()
            .ok_or_else(|| anyhow!("commit_in_flight called without an active command buffer"))?;
        buffer.commit();
        self.stats.command_buffers += 1;
        Ok(InFlightCommandBuffer { buffer })
    }

    /// Commit and wait for completion.
    pub fn commit_and_wait(&mut self) -> Result<()> {
        if self.capture_mode {
            return Ok(());
        }
        self.commit()?;
        if let Some(buffer) = self.buffer.as_ref() {
            let started = Instant::now();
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

    fn ensure_encoder(&mut self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        if self.encoder.is_none() {
            if self.buffer.is_none() {
                self.begin_step()?;
            }
            let buffer = self
                .buffer
                .as_ref()
                .ok_or_else(|| anyhow!("recorder has no command buffer"))?;
            let encoder = buffer
                .computeCommandEncoderWithDispatchType(self.dispatch_type)
                .ok_or_else(|| anyhow!("no compute encoder"))?;
            self.encoder = Some(encoder);
            self.last_pipeline_ptr = 0;
        }
        self.encoder
            .as_deref()
            .ok_or_else(|| anyhow!("recorder lost its encoder"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNIT_SOURCE: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void add_const(device const float* x [[buffer(0)]],
                              device float* y [[buffer(1)]],
                              constant uint& n [[buffer(2)]],
                              constant uint& add_bits [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
            if (tid < n) {
                y[tid] = x[tid] + as_type<float>(add_bits);
            }
        }
        kernel void add_two(device const float* a [[buffer(0)]],
                            device const float* b [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
            if (tid < n) {
                out[tid] = a[tid] + b[tid];
            }
        }
    "#;

    #[test]
    fn stats_encode_per_dispatch_is_zero_without_work() {
        let stats = RecorderStats::default();
        assert_eq!(stats.encode_us_per_dispatch(), 0.0);
        assert_eq!(stats.encode_ms(), 0.0);
    }

    #[test]
    fn capture_concurrent_replay_and_in_flight_work_on_metal() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let pipelines = PipelineCache::new(&ctx, UNIT_SOURCE).expect("compile unit source");
        let n = 1024usize;
        let bytes = n * 4;
        let buf_x = ctx.buffer_zeros(bytes).expect("x");
        let buf_a = ctx.buffer_zeros(bytes).expect("a");
        let buf_b = ctx.buffer_zeros(bytes).expect("b");
        let buf_out = ctx.buffer_zeros(bytes).expect("out");
        // SAFETY: invariants upheld by caller; see surrounding context.
        unsafe {
            let x_slice = std::slice::from_raw_parts_mut(buf_x.contents().as_ptr() as *mut f32, n);
            for (i, slot) in x_slice.iter_mut().enumerate() {
                *slot = i as f32;
            }
        }

        // Capture a 3-dispatch diamond: a = x + 1, b = x + 2 (concurrent), then barrier, out = a + b.
        let mut cap = Recorder::new_capture(&ctx, &pipelines);
        cap.begin_step().expect("cap begin");
        let shape = DispatchShape::linear(n.div_ceil(256), 256);
        cap.dispatch(
            &PipelineKey::new("add_const"),
            &[(&*buf_x, 0), (&*buf_a, 0)],
            &[n as u32, 1.0f32.to_bits()],
            2,
            shape,
        )
        .expect("cap 0");
        cap.dispatch(
            &PipelineKey::new("add_const"),
            &[(&*buf_x, 0), (&*buf_b, 0)],
            &[n as u32, 2.0f32.to_bits()],
            2,
            shape,
        )
        .expect("cap 1");
        cap.dispatch(
            &PipelineKey::new("add_two"),
            &[(&*buf_a, 0), (&*buf_b, 0), (&*buf_out, 0)],
            &[n as u32],
            3,
            shape,
        )
        .expect("cap 2");
        let captured = cap.take_captured();
        assert_eq!(captured.len(), 3);

        let resolved: Vec<ResolvedDispatch> = captured
            .into_iter()
            .enumerate()
            .map(|(i, item)| ResolvedDispatch::from_captured(item, i == 2))
            .collect();

        // Replay concurrently with unretained references and commit_in_flight.
        let mut rec = Recorder::new_concurrent(&ctx, &pipelines);
        rec.set_unretained_references(true);
        rec.begin_step().expect("begin");
        rec.replay_resolved(&resolved).expect("replay");
        let inflight = rec.commit_in_flight().expect("commit_in_flight");
        let (gpu_s, _wait_ns) = inflight.wait().expect("wait");
        assert!(gpu_s.is_some());
        assert_eq!(rec.stats().dispatches, 3);
        assert_eq!(rec.stats().barriers, 1);
        assert_eq!(rec.stats().command_buffers, 1);

        let out_slice =
            // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
            unsafe { std::slice::from_raw_parts(buf_out.contents().as_ptr() as *const f32, n) };
        for (i, &val) in out_slice.iter().enumerate() {
            let expected = (i as f32 + 1.0) + (i as f32 + 2.0);
            assert_eq!(val.to_bits(), expected.to_bits(), "mismatch at {i}");
        }
    }
}
