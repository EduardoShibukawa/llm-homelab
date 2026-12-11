---
id: REF-RUST-METAL
title: "Rust + objc2-metal + tokio Architecture Reference"
type: reference
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Rust + objc2-metal + tokio Architecture Reference

Engineering reference for orchestrating high-performance inference on Apple Silicon using Rust, `objc2-metal`, `tokio`, and `memmap2`.

---

## 1. Safe Objective-C FFI & ARC Semantics (`objc2`)

Modern Rust interop with Metal avoids handwritten `extern "C"` bindings by using `objc2` and official Apple framework crates (`objc2-metal`, `objc2-foundation`).

- **Memory Management**: Objective-C reference counting is handled automatically via `objc2::rc::Retained<T>` (equivalent to ARC `id<T>`).
- **Autorelease Pools**: Wrap repetitive encoding loops in `objc2::rc::autoreleasepool` to prevent transient Objective-C objects from ballooning memory across thousands of decoded tokens:
  ```rust
  use objc2::rc::autoreleasepool;

  // Run each forward pass inside an autoreleasepool block
  autoreleasepool(|_pool| {
      let command_buffer = command_queue.commandBuffer().expect("cmd buf");
      // encode kernels...
      command_buffer.commit();
      command_buffer.waitUntilCompleted(); // or register handler
  });
  ```
- **Error Handling**: Bridge `NSError` cleanly using `Result<Retained<T>, Retained<NSError>>`.

---

## 2. Separate Tokio Async Server from Dedicated GPU Worker Thread

**Rule**: NEVER perform Metal command buffer encoding or synchronization directly inside `tokio` asynchronous worker threads. Metal driver calls can block OS threads and cause Tokio runtime starvation.

```mermaid
flowchart LR
    Client([HTTP / SSE Client]) <-->|Axum / Tokio| AsyncSrv[Async HTTP Server]
    AsyncSrv -->|tokio::sync::mpsc::channel| GpuThread[Dedicated OS Thread\nMetal Worker Loop]
    GpuThread -->|tokio::sync::mpsc::channel| AsyncSrv
    GpuThread <-->|MTLCommandQueue| AppleGPU[Apple GPU M3 Max]
```

### Pattern:
1. **Async Front-end**: Tokio handles network I/O (Axum), SSE streaming, JSON deserialization, and token sampling buffers.
2. **Dedicated Metal Actor**: Spawn a pinned OS thread (`std::thread::Builder::new().name("metal-worker")`).
3. **Channel Decoupling**:
   - `req_rx`: Receives inference requests or next-token continuation tokens.
   - `token_tx`: Sends generated token IDs back to the async SSE stream handler.
4. **Latency Benefit**: Thread remains hot in L1/L2 cache, eliminates Tokio task switching overhead on the hot forward-pass loop.

---

## 3. `MTLBuffer` Lifetime Management & GPU In-Flight Hazards

A common Rust bug is dropping an `MTLBuffer` or backing memory while the GPU is still reading it.

- **GPU Lifetimes**: `MTLCommandBuffer` retains buffers passed via `setComputePipelineState` / `setBuffer` during execution until completion.
- **Backing Host Memory**: If using zero-copy pointers (`newBufferWithBytesNoCopy`), the underlying memory allocation MUST NOT be deallocated or moved while the GPU command buffer is in flight.
- **Retained Pattern**: Store model weights in a long-lived struct (`Arc<ModelWeights>`) that owns both the memory maps and `Retained<ProtocolObject<dyn MTLBuffer>>`.

---

## 4. Zero-Copy `safetensors` Loading with `memmap2`

Avoid duplicating model weights (which would waste 18–20 GB of unified memory). Map safetensors files directly and share the virtual address with Metal.

```rust
use std::fs::File;
use std::sync::Arc;
use memmap2::{Mmap, MmapOptions};
use objc2_metal::{MTLDevice, MTLResourceOptions, MTLBuffer};
use objc2::rc::Retained;

pub struct SafeTensorBuffer {
    _mmap: Arc<Mmap>, // Keeps virtual memory valid
    pub metal_buffer: Retained<objc2_metal::MTLBuffer>,
}

pub fn mmap_tensor_to_metal(
    device: &objc2_metal::MTLDevice,
    file: &File,
    offset: usize,
    length: usize,
) -> Result<SafeTensorBuffer, String> {
    // macOS Apple Silicon page size is 16384 bytes (16 KB)
    const PAGE_SIZE: usize = 16384;
    let page_aligned_offset = (offset / PAGE_SIZE) * PAGE_SIZE;
    let intra_page_offset = offset - page_aligned_offset;
    let total_map_size = intra_page_offset + length;

    let mmap = Arc::new(unsafe {
        MmapOptions::new()
            .offset(page_aligned_offset as u64)
            .len(total_map_size)
            .map(file)
            .map_err(|e| e.to_string())?
    });

    // Zero-copy share with Metal
    let base_ptr = unsafe { mmap.as_ptr().add(intra_page_offset) };
    let buffer = unsafe {
        device.newBufferWithBytesNoCopy_length_options_deallocator(
            base_ptr as *mut _,
            length,
            MTLResourceOptions::StorageModeShared,
            None, // Deallocator handled by Rust Arc<Mmap>
        ).ok_or("Failed to create zero-copy MTLBuffer")?
    };

    Ok(SafeTensorBuffer { _mmap: mmap, metal_buffer: buffer })
}
```

- **Alignment Invariant**: For `newBufferWithBytesNoCopy`, the base pointer must be aligned to the system page boundary (`16384` on macOS ARM64). If slicing sub-tensors within a page, adjust the pointer offset in the shader kernel rather than unaligned buffer creation.
