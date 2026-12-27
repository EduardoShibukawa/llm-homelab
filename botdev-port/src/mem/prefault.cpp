#include "mem/prefault.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace botdev {

namespace {

constexpr size_t kSampleBytes = 0x400000;   // 4 MiB mincore sample window
constexpr size_t kChunkBytes = 0x800000;    // 8 MiB pre-fault chunk
constexpr uint64_t kMinTotalBytes = 4ULL << 30;   // >= 4 GiB
constexpr uint64_t kMinColdBytes = 512ULL << 20;  // >= 512 MiB
constexpr uint64_t kMinShardBytes = 0x1000000ULL; // len >> 24 != 0 -> >= 16 MiB

struct ColdShard {
  const uint8_t* base;
  size_t length;
};

}  // namespace

PrefaultStats prefault_shards(const std::vector<WeightShardView>& shards) {
  PrefaultStats stats;
  const size_t page = static_cast<size_t>(::getpagesize());
  if (page == 0) return stats;
  const size_t sample_pages = kSampleBytes / page;
  std::vector<char> vec(sample_pages + 4, 0);

  std::vector<ColdShard> cold;
  for (const WeightShardView& s : shards) {
    if (!s.base) continue;
    stats.total_bytes += s.length;
    if (s.length < kMinShardBytes) continue;
    if (::mincore(const_cast<void*>(s.base), kSampleBytes, vec.data()) != 0) continue;
    size_t cold_pages = 0;
    for (size_t i = 0; i < sample_pages; ++i) {
      if ((vec[i] & 1) == 0) ++cold_pages;
    }
    // Same test as the original: at least 5% of the sampled pages are cold.
    if (cold_pages && sample_pages * 5 <= cold_pages * 100) {
      const uint64_t est =
          static_cast<uint64_t>((static_cast<double>(cold_pages) / sample_pages) * s.length);
      cold.push_back({static_cast<const uint8_t*>(s.base), s.length});
      stats.estimated_cold += est;
    }
  }

  if (!((stats.total_bytes >= kMinTotalBytes) && (stats.estimated_cold >= kMinColdBytes) &&
        !cold.empty())) {
    return stats;
  }

  stats.cold_shards = cold.size();
  stats.ran = true;
  std::printf(
      "[botdev-metal] Pre-faulting %.1f / %.1f GiB cold mmap pages across %zu shards in user "
      "space (AGX guard)...\n",
      static_cast<double>(stats.estimated_cold) / 1073741824.0,
      static_cast<double>(stats.total_bytes) / 1073741824.0, cold.size());
  std::fflush(stdout);

  const auto t0 = std::chrono::steady_clock::now();
  const size_t nthreads = cold.size() >= 2 ? 2 : cold.size();
  stats.threads = nthreads;
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> checksum{0};

  auto worker = [&]() {
    for (;;) {
      const size_t idx = next.fetch_add(1);
      if (idx >= cold.size()) break;
      const uint8_t* ptr = cold[idx].base;
      const size_t len = cold[idx].length;
      uint64_t sum = 0;
      ::madvise(const_cast<uint8_t*>(ptr), len, MADV_SEQUENTIAL);
      for (size_t off = 0; off < len; off += kChunkBytes) {
        size_t chunk = len - off;
        if (chunk > kChunkBytes) chunk = kChunkBytes;
        ::madvise(const_cast<uint8_t*>(ptr + off), chunk, MADV_WILLNEED);
        if (off + kChunkBytes < len) {
          size_t next_chunk = len - (off + kChunkBytes);
          if (next_chunk > kChunkBytes) next_chunk = kChunkBytes;
          ::madvise(const_cast<uint8_t*>(ptr + off + kChunkBytes), next_chunk, MADV_WILLNEED);
        }
        for (size_t p = off; p < off + chunk; p += page) sum += ptr[p];
      }
      ::madvise(const_cast<uint8_t*>(ptr), len, MADV_NORMAL);
      checksum.fetch_add(sum);
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(nthreads);
  for (size_t i = 0; i < nthreads; ++i) threads.emplace_back(worker);
  for (auto& t : threads) t.join();

  const auto t1 = std::chrono::steady_clock::now();
  stats.seconds = std::chrono::duration<double>(t1 - t0).count();
  const double secs = stats.seconds < 1e-6 ? 1e-6 : stats.seconds;
  std::printf("[botdev-metal] Pre-fault complete: %.1f GiB in %.2f s (%.2f GB/s)\n",
              static_cast<double>(stats.estimated_cold) / 1073741824.0, secs,
              (static_cast<double>(stats.estimated_cold) / 1000000000.0) / secs);
  std::fflush(stdout);
  return stats;
}

}  // namespace botdev
