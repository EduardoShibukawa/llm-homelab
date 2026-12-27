// CRC32C (Castagnoli), the same variant used by botdev-metal for SSD cache entries.
// Decompiled reference: sub_100012bd0 / sub_100014... use crc32x/crc32b with polynomial
// 0x1edc6f41, init 0xffffffff, and store ~crc (the check is `stored ^ crc == 0xffffffff`).
#pragma once

#include <cstddef>
#include <cstdint>

namespace botdev {

// Standard CRC-32C over `data` (init 0xFFFFFFFF, reflected polynomial 0x82F63B78,
// final XOR 0xFFFFFFFF). On arm64 this matches crc32x/crc32b with 0x1edc6f41.
uint32_t crc32c(const void* data, size_t size);

// Running variant: pass the previous return value to continue, starting from 0.
uint32_t crc32c_update(uint32_t crc, const void* data, size_t size);

}  // namespace botdev
