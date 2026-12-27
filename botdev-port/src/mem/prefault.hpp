// User-space pre-fault of cold mmap weight pages (from sub_10000d698).
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace botdev {

struct WeightShardView {
  const void* base = nullptr;
  size_t length = 0;
};

struct PrefaultStats {
  bool ran = false;
  uint64_t total_bytes = 0;      // sum of all shard lengths
  uint64_t estimated_cold = 0;   // estimated cold bytes (sampled)
  size_t cold_shards = 0;
  size_t threads = 0;
  double seconds = 0.0;
};

// Scans the first 4 MiB of every shard with mincore, then touches at most two
// shards in parallel in 8 MiB chunks (MADV_SEQUENTIAL -> MADV_WILLNEED ->
// one byte per page -> MADV_NORMAL).
PrefaultStats prefault_shards(const std::vector<WeightShardView>& shards);

}  // namespace botdev
