#include "cache/crc32c.hpp"

#if defined(__aarch64__) && defined(__APPLE__)
#include <arm_acle.h>
#endif

namespace botdev {
namespace {

struct Table {
  uint32_t v[256];
  constexpr Table() : v{} {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k)
        c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
      v[i] = c;
    }
  }
};

constexpr Table kTable{};

uint32_t raw_update(uint32_t crc, const uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    crc = kTable.v[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  return crc;
}

}  // namespace

uint32_t crc32c_update(uint32_t crc, const void* data, size_t size) {
  // `crc` here is the public (already finished) CRC. Invert to raw state, update,
  // and finish again.
  uint32_t raw = ~crc;
  const auto* p = static_cast<const uint8_t*>(data);
  size_t n = size;
#if defined(__aarch64__) && defined(__APPLE__) && defined(__ARM_FEATURE_CRC32)
  while (n >= 8) {
    uint64_t w;
    __builtin_memcpy(&w, p, 8);
    raw = __crc32cd(raw, w);
    p += 8;
    n -= 8;
  }
#endif
  raw = raw_update(raw, p, n);
  return ~raw;
}

uint32_t crc32c(const void* data, size_t size) {
  return crc32c_update(0u, data, size);
}

}  // namespace botdev
