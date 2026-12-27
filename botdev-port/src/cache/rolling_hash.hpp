// Rolling hash of a 64-token window, as decompiled from sub_1000124f0
// (botdev-metal v0.12.0 SSD prefix lookup).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace botdev {

inline constexpr size_t kLookupWindowTokens = 64;
inline constexpr uint64_t kHashSeed = 0x243f6a8885a308d3ULL;
inline constexpr uint64_t kGolden = 0x9e3779b97f4a7c15ULL;
inline constexpr uint64_t kMix1 = 0xbf58476d1ce4e5b9ULL;
inline constexpr uint64_t kMix2 = 0x94d049bb133111ebULL;

// Hash one token step: h = ((tok * G + G) ^ h) + G; splitmix-like finalizer.
inline uint64_t hash_step(uint64_t h, uint32_t tok) {
  h = ((static_cast<uint64_t>(tok) * kGolden + kGolden) ^ h) + kGolden;
  h = (h ^ (h >> 30)) * kMix1;
  h = (h ^ (h >> 27)) * kMix2;
  h ^= h >> 31;
  return h;
}

// Hash a 64-token window starting at `tokens[0]`.
uint64_t rolling_hash64(const uint32_t* tokens);

// Hash every 64-token window of `tokens` (Windows[i] = hash of tokens[i..i+64)).
template <size_t N>
std::array<uint64_t, N - kLookupWindowTokens + 1> rolling_hash_all(
    const std::array<uint32_t, N>& tokens) {
  static_assert(N >= kLookupWindowTokens);
  std::array<uint64_t, N - kLookupWindowTokens + 1> out{};
  for (size_t i = 0; i + kLookupWindowTokens <= N; ++i)
    out[i] = rolling_hash64(tokens.data() + i);
  return out;
}

}  // namespace botdev
