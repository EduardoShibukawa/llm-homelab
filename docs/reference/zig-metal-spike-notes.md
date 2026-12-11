---
id: REF-ZIG-METAL
title: "Zig + Metal Spike Implementation Notes"
type: reference
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Zig + Metal Spike Implementation Notes

Engineering reference for the Phase −1 decision spike (GEMV 4-bit benchmark) using Zig (0.13+), `zig-objc`, and precompiled Metal libraries.

---

## 1. Explicit Memory Allocation & Buffer Lifetimes

Zig has no hidden runtime allocations or hidden copies. All allocations require an explicit `Allocator`:

- **Host Scratches & Request Lifecycles**: Use `std.heap.ArenaAllocator` initialized over `page_allocator` for per-token or per-request scratch states. Resetting the arena at the end of a request is an $O(1)$ pointer reset.
- **Persistent State (Model & KV)**: Use `std.heap.page_allocator` for page-aligned allocations (`std.mem.page_size = 16384` on Apple Silicon).
- **Zero-Copy Metal Interop**:
  ```zig
  const std = @import("std");
  const objc = @import("objc");

  // Allocate page-aligned memory for unified sharing
  const size = 1024 * 1024 * 64; // 64 MB
  const raw_slice = try std.posix.mmap(
      null,
      size,
      std.posix.PROT.READ | std.posix.PROT.WRITE,
      .{ .TYPE = .ANONYMOUS, .SHARED = true },
      -1,
      0,
  );
  // Pass raw_slice.ptr to Metal via newBufferWithBytesNoCopy:length:options:deallocator:
  ```

---

## 2. Objective-C Runtime Dispatch (`objc_msgSend`) Overhead

Metal is an Objective-C API. In Zig, calls go through the dynamic runtime (`objc_msgSend` via `zig-objc` or direct C externs).

- **Cost Profile**: An un-cached `objc_msgSend` takes $\sim 8\text{--}15\text{ ns}$ per invocation. If encoding 40 layers $\times$ 10 dispatches per token = 400 dispatches, total CPU dispatch time is $< 6\ \mu\text{s}$ (negligible compared to a $1000\ \mu\text{s}$ GPU decode step).
- **Selector Caching**: Never call `sel_registerName` in hot loops. Cache `SEL` handles and Class pointers at startup:
  ```zig
  const ObjC = struct {
      var sel_setComputePipelineState: objc.Sel = undefined;
      var sel_dispatchThreadgroups: objc.Sel = undefined;

      pub fn init() void {
          sel_setComputePipelineState = objc.Sel.registerName("setComputePipelineState:");
          sel_dispatchThreadgroups = objc.Sel.registerName("dispatchThreadgroups:threadsPerThreadgroup:");
      }
  };
  ```
- **Batching**: Group encoder state calls to minimize FFI crossings.

---

## 3. Shader Pipeline Compilation (`xcrun metal`)

Zig does not compile MSL directly into AIR (Apple Intermediate Representation). Keep build times and startup instant by compiling shaders in `build.zig`:

```bash
# 1. Compile MSL source to AIR
xcrun -sdk macosx metal -c -O3 -frecord-sources kernels/gemv_q4.metal -o build/gemv_q4.air

# 2. Package AIR into metallib
xcrun -sdk macosx metallib build/gemv_q4.air -o build/default.metallib
```

In `build.zig`, add a custom step using `b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", ... })`.

In Zig runtime:
```zig
// Load precompiled metallib instantaneously without MSL runtime compiler overhead
const lib_path = objc.Object.fromId(try createNSString("build/default.metallib"));
const url = objc.getClass("NSURL").?.msgSend(objc.Object, "fileURLWithPath:", .{lib_path});
const library = device.msgSend(objc.Object, "newLibraryWithURL:error:", .{ url, null });
const fn_name = objc.Object.fromId(try createNSString("gemv_q4_kernel"));
const pipeline = device.msgSend(objc.Object, "newComputePipelineStateWithFunction:error:", .{
    library.msgSend(objc.Object, "newFunctionWithName:", .{fn_name}),
    null,
});
```

---

## 4. Concurrency Architecture (Threads + kqueue)

`async`/`await` was removed in Zig 0.11. For high-performance networking and background GPU dispatch:

1. **Dedicated Worker Thread**: Spawn a persistent GPU worker thread with `std.Thread.spawn`.
2. **Synchronization Channel**: Use a wait-free ring buffer or lock-free SPSC queue (`std.atomic.Value`) for handing next-token tasks to the Metal worker.
3. **HTTP Server (Phase 0+)**: Use Darwin native `std.posix.kqueue` or a lightweight C library wrapper (e.g. `libxev`) for non-blocking socket handling, completely isolated from the synchronous GPU loop.

---

## 5. Spike Comparison Rubric (Zig vs Rust)

To guarantee a fair evaluation in Phase −1:
- Both implementations must execute the exact same compiled `default.metallib` binary.
- Measure cold dispatch latency (first 5 tokens) vs warm steady-state throughput (500 tokens).
- Measure CPU encoding overhead (µs per token) vs GPU kernel wall-clock time.
- Verify identical output activations ($L_\infty = 0.0$ parity against reference weights).
