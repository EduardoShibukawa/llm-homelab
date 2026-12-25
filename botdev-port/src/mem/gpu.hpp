// Objective-C++ Metal wrapper: no-copy weight buffers + MTLResidencySet.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace botdev {

struct GpuBuffer {
  void* mtl_buffer = nullptr;  // retained id<MTLBuffer>
  void* contents = nullptr;    // CPU pointer
  uint64_t gpu_address = 0;
  size_t length = 0;
  bool no_copy = false;
};

class MetalContext {
 public:
  MetalContext();
  ~MetalContext();
  MetalContext(const MetalContext&) = delete;
  MetalContext& operator=(const MetalContext&) = delete;

  bool ok() const { return impl_ != nullptr; }
  const std::string& device_name() const;

  // Returns NSProcessInfo.thermalState (0 nominal, 1 fair, 2 serious, 3 critical).
  static int thermal_state();

  // Wraps a page-aligned, page-sized host mapping (like newBufferWithBytesNoCopy).
  bool new_buffer_no_copy(void* ptr, size_t length, GpuBuffer* out);
  // Allocates a new shared MTLBuffer (scratch/state/outputs).
  bool new_buffer_shared(size_t length, GpuBuffer* out);
  void release(GpuBuffer* b);

  // MTLResidencySet (macOS 15+): begin(), add every buffer, commit(request).
  bool residency_supported() const;
  bool begin_residency(size_t capacity);
  bool add_residency(const GpuBuffer& b);
  bool commit_residency(bool request);

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace botdev
