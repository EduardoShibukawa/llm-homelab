#include "cache/rolling_hash.hpp"

namespace botdev {

uint64_t rolling_hash64(const uint32_t* tokens) {
  uint64_t h = kHashSeed;
  for (size_t i = 0; i < kLookupWindowTokens; ++i)
    h = hash_step(h, tokens[i]);
  return h;
}

}  // namespace botdev
