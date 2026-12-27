// Persistent SSD prefix cache, compatible with botdev-metal v0.12.0 on-disk format.
//
// Files (inside the cache directory, created by --prefix-cache-dir):
//   <dir>/botdev_kv_store.bin   entries, 16 KiB aligned blocks
//   <dir>/botdev_kv_index.bin   "CSEA" v2 index
//
// Store entry ("CREA"):
//   0x38-byte header (14 little-endian u32) + body:
//     u64[s4] u32[s10=token_count] u16[s5] u16[s6] u8[s7] u8[s8] u8[s9]
//     u16[s0xc] u16[s0xd]
//   size n = 0x38 + s4*8 + s5*2 + s6*2 + s7 + s8 + s9 + s10*4 + s0xc*2 + s0xd*2
//   alloc block = round_up(n, 16 KiB)
//
// Index ("CSEA" v2):
//   0x30-byte header: magic, version=2, generation, capacity, used,
//                      index_count, hash_count
//   index_count * 0x30-byte records (key, offset, sizes, crc, flags)
//   hash_count  * 0x20-byte records (key hash table flattening; optional)
//
// Decompiled references: sub_1000114d0 (open), sub_100011860 (reload),
// sub_100011204 (persist index), sub_100012bd0 (read/validate), sub_100014...
// (write entry).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace botdev {

inline constexpr uint32_t kCseaMagic = 0x41455343u;  // "CSEA"
inline constexpr uint32_t kCseaVersion = 2u;
inline constexpr uint32_t kCreaMagic = 0x41455243u;  // "CREA"
inline constexpr uint64_t kBlockBytes = 0x4000u;     // 16 KiB
inline constexpr size_t kCseaHeaderBytes = 0x30u;
inline constexpr size_t kIndexRecordBytes = 0x30u;
inline constexpr size_t kHashRecordBytes = 0x20u;
inline constexpr size_t kCreaHeaderBytes = 0x38u;

struct CseaHeader {
  uint32_t magic = kCseaMagic;
  uint32_t version = kCseaVersion;
  uint64_t generation = 0;
  uint64_t capacity = 0;
  uint64_t used = 0;
  uint64_t index_count = 0;
  uint64_t hash_count = 0;
};
static_assert(sizeof(CseaHeader) == kCseaHeaderBytes);

struct IndexRecord {
  uint64_t key_lo = 0;    // token_count | field2 << 32
  uint64_t key_hi = 0;    // flags
  uint64_t offset = 0;    // byte offset in botdev_kv_store.bin
  uint32_t size = 0;      // entry bytes n
  uint32_t alloc = 0;     // 16 KiB-rounded block size
  uint32_t token_count = 0;
  uint32_t field2 = 0;
  uint32_t crc = 0;       // crc32c of the whole entry (header + body)
  uint32_t flags = 0;
};
static_assert(sizeof(IndexRecord) == kIndexRecordBytes);

struct HashRecord {
  uint64_t a = 0, b = 0, c = 0;
  uint32_t d = 0, e = 0;
};
static_assert(sizeof(HashRecord) == kHashRecordBytes);

// State saved in one cache entry. Mirrors the 0x10/0x28/0x40/0x58/0x70/0x88/
// 0xa0/0xb8/0xc0/0xd8 fields of the decompiled state object.
struct Entry {
  uint32_t field2 = 0;
  uint32_t flags = 0;
  std::vector<uint32_t> tokens;    // count = token_count (s[10] and s[1])
  std::vector<uint64_t> f_u64;     // s[4]  -> field_0x28
  std::vector<uint16_t> f_u16_a;   // s[5]  -> field_0x40
  std::vector<uint16_t> f_u16_b;   // s[6]  -> field_0x58
  std::vector<uint8_t> f_u8_a;     // s[7]  -> field_0x70
  std::vector<uint8_t> f_u8_b;     // s[8]  -> field_0x88
  std::vector<uint8_t> f_u8_c;     // s[9]  -> field_0xa0
  uint32_t field_b = 0;            // s[0xb]-> field_0xb8
  std::vector<uint16_t> f_u16_c;   // s[0xc]-> field_0xc0
  std::vector<uint16_t> f_u16_d;   // s[0xd]-> field_0xd8
};

std::string kv_store_path(const std::string& dir);
std::string kv_index_path(const std::string& dir);

// Fibonacci-style table mix used by the original hash table:
// hash = key_hi * 0x61c8864680b583eb ^ key_lo.
uint64_t cache_key_hash(uint64_t key_lo, uint64_t key_hi);

// Entry serialized size and 16 KiB block size.
size_t entry_size(const Entry& e);
uint32_t entry_alloc(size_t size);

// Serialize into the on-disk "CREA" layout.
std::vector<uint8_t> encode_entry(const Entry& e);
// Parse and validate structure (magic, token_count, size formula). No CRC check.
bool decode_entry(const uint8_t* data, size_t len, Entry* out);

class SsdCache {
 public:
  SsdCache() = default;
  ~SsdCache();
  SsdCache(const SsdCache&) = delete;
  SsdCache& operator=(const SsdCache&) = delete;

  // Mirrors sub_1000114d0: mkdir(dir), open store O_RDWR|O_CREAT 0644 with
  // F_NOCACHE, then reload the index (sub_100011860).
  bool open(const std::string& dir, uint64_t capacity_bytes, uint64_t generation);
  void close();

  // Persist index atomically (tmp file + rename), mirroring sub_100011204.
  bool flush_index();

  bool put(const Entry& e, uint64_t* out_offset = nullptr);
  bool get(uint64_t offset, Entry* out);

  // Lookup entries that share the same key (token_count, field2, flags) and
  // return the longest common prefix of stored tokens vs `tokens`.
  struct LookupHit {
    uint64_t offset = 0;
    uint32_t prefix_tokens = 0;
    uint32_t token_count = 0;
  };
  bool find_best_prefix(const std::vector<uint32_t>& tokens, uint32_t field2,
                        uint32_t flags, LookupHit* out);

  bool is_open() const { return fd_ >= 0; }
  int fd() const { return fd_; }
  const std::vector<IndexRecord>& records() const { return records_; }
  const CseaHeader& header() const { return header_; }

  // Reload index from <dir>/botdev_kv_index.bin (sub_100011860).
  bool reload_index(const std::string& dir);

 private:
  bool load_store_size();

  int fd_ = -1;
  std::string dir_;
  CseaHeader header_{};
  std::vector<IndexRecord> records_;
};

}  // namespace botdev
