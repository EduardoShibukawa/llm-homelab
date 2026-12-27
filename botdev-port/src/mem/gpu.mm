// Objective-C++ Metal bindings for the port.
#include "mem/gpu.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <vector>

namespace botdev {

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLResidencySet> residency = nil;
  std::vector<id<MTLAllocation>> pending;
  std::string name;
};

MetalContext::MetalContext() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return;
    Impl* impl = new Impl();
    impl->device = dev;
    impl->name = dev.name.UTF8String ? dev.name.UTF8String : "unknown";
    impl->queue = [dev newCommandQueue];
    if (!impl->queue) {
      delete impl;
      return;
    }
    impl_ = impl;
  }
}

MetalContext::~MetalContext() {
  if (!impl_) return;
  @autoreleasepool {
    impl_->pending.clear();
    impl_->residency = nil;
    impl_->queue = nil;
    impl_->device = nil;
    delete impl_;
    impl_ = nullptr;
  }
}

const std::string& MetalContext::device_name() const {
  static const std::string kNone;
  return impl_ ? impl_->name : kNone;
}

bool MetalContext::new_buffer_no_copy(void* ptr, size_t length, GpuBuffer* out) {
  if (!impl_ || !ptr || !length || !out) return false;
  *out = GpuBuffer{};
  @autoreleasepool {
    id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:ptr
                                                         length:length
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    if (!buf) {
      std::fprintf(stderr, "[botdev-metal] newBufferWithBytesNoCopy failed for %llu bytes\n",
                   static_cast<unsigned long long>(length));
      return false;
    }
    out->mtl_buffer = (__bridge_retained void*)buf;
    out->contents = ptr;
    out->length = length;
    out->no_copy = true;
    if ([buf respondsToSelector:@selector(gpuAddress)])
      out->gpu_address = static_cast<uint64_t>(buf.gpuAddress);
    return true;
  }
}

bool MetalContext::new_buffer_shared(size_t length, GpuBuffer* out) {
  if (!impl_ || !length || !out) return false;
  *out = GpuBuffer{};
  @autoreleasepool {
    const size_t alloc = length < 0x100 ? 0x100 : length;
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:alloc
                                                   options:MTLResourceStorageModeShared];
    if (!buf) {
      std::fprintf(stderr, "[botdev-metal] Failed to allocate %llu bytes MTLBuffer\n",
                   static_cast<unsigned long long>(alloc));
      return false;
    }
    out->mtl_buffer = (__bridge_retained void*)buf;
    out->contents = buf.contents;
    out->length = alloc;
    out->no_copy = false;
    if ([buf respondsToSelector:@selector(gpuAddress)])
      out->gpu_address = static_cast<uint64_t>(buf.gpuAddress);
    return true;
  }
}

void MetalContext::release(GpuBuffer* b) {
  if (!b || !b->mtl_buffer) return;
  CFRelease(b->mtl_buffer);
  *b = GpuBuffer{};
}

bool MetalContext::residency_supported() const {
  if (!impl_ || !impl_->residency) return false;
  return true;
}

bool MetalContext::begin_residency(size_t capacity) {
  if (!impl_) return false;
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      if (![impl_->device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)])
        return false;
      if (impl_->residency) {
        impl_->residency = nil;
      }
      MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
      desc.label = @"botdev-port";
      desc.initialCapacity = capacity;
      NSError* err = nil;
      impl_->residency = [impl_->device newResidencySetWithDescriptor:desc error:&err];
      if (!impl_->residency) {
        std::fprintf(stderr, "[botdev-metal] newResidencySet failed: %s\n",
                     err ? err.localizedDescription.UTF8String : "unknown");
        return false;
      }
      impl_->pending.clear();
      [impl_->residency removeAllAllocations];
      // The residency set itself is also an allocation (same as the original).
      if ([impl_->residency conformsToProtocol:@protocol(MTLAllocation)]) {
        id<MTLAllocation> alloc = (id<MTLAllocation>)impl_->residency;
        if (alloc) [impl_->residency addAllocation:alloc];
      }
      return true;
    }
    return false;
  }
}

bool MetalContext::add_residency(const GpuBuffer& b) {
  if (!impl_ || !impl_->residency || !b.mtl_buffer) return false;
  @autoreleasepool {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)b.mtl_buffer;
    [impl_->residency addAllocation:buf];
    return true;
  }
}

bool MetalContext::commit_residency(bool request) {
  if (!impl_ || !impl_->residency) return false;
  @autoreleasepool {
    [impl_->residency commit];
    if (request && [impl_->residency respondsToSelector:@selector(requestResidency)])
      [impl_->residency requestResidency];
    if (![impl_->queue respondsToSelector:@selector(addResidencySet:)]) return false;
    [impl_->queue addResidencySet:impl_->residency];
    return true;
  }
}

int MetalContext::thermal_state() {
  @autoreleasepool {
    NSProcessInfo* pi = [NSProcessInfo processInfo];
    if ([pi respondsToSelector:@selector(thermalState)]) {
      return static_cast<int>(pi.thermalState);
    }
    return 0;
  }
}

}  // namespace botdev
