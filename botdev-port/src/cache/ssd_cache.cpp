#include "cache/ssd_cache.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cache/crc32c.hpp"

#if defined(__APPLE__)
#include <sys/fcntl.h>
#endif

namespace botdev {
namespace {

constexpr uint64_t kRoundMask = kBlockBytes - 1u;

uint64_t round_up_block(uint64_t v) { return (v + kRoundMask) & ~kRoundMask; }

void put_u32(std::vector<uint8_t>& b, uint32_t v) {
  const size_t p = b.size();
  b.resize(p + 4);
  b[p + 0] = static_cast<uint8_t>(v);
  b[p + 1] = static_cast<uint8_t>(v >> 8);
  b[p + 2] = static_cast<uint8_t>(v >> 16);
  b[p + 3] = static_cast<uint8_t>(v >> 24);
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
uint32_t get_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t get_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

template <class T>
void append_raw(std::vector<uint8_t>& b, const std::vector<T>& v) {
  const size_t n = v.size() * sizeof(T);
  if (!n) return;
  const size_t p = b.size();
  b.resize(p + n);
  std::memcpy(b.data() + p, v.data(), n);
}

template <class T>
bool read_raw(const uint8_t* data, size_t len, size_t* pos, uint32_t count,
              std::vector<T>* out) {
  const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);
  if (bytes > len - *pos) return false;
  out->resize(count);
  if (bytes) std::memcpy(out->data(), data + *pos, bytes);
  *pos += static_cast<size_t>(bytes);
  return true;
}

bool write_all(int fd, const uint8_t* p, size_t n, uint64_t off) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool pread_all(int fd, uint8_t* p, size_t n, uint64_t off) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

std::string join_path(const std::string& dir, const char* file) {
  if (!dir.empty() && dir.back() == '/') return dir + file;
  return dir + "/" + file;
}

}  // namespace

std::string kv_store_path(const std::string& dir) { return join_path(dir, "botdev_kv_store.bin"); }
std::string kv_index_path(const std::string& dir) { return join_path(dir, "botdev_kv_index.bin"); }

uint64_t cache_key_hash(uint64_t key_lo, uint64_t key_hi) {
  // Decompiled: (key_hi * -0x61c8864680b583eb) ^ key_lo.
  return (key_hi * 0x61c8864680b583ebULL) ^ key_lo;
}

size_t entry_size(const Entry& e) {
  return kCreaHeaderBytes + e.f_u64.size() * 8 + e.f_u16_a.size() * 2 +
         e.f_u16_b.size() * 2 + e.f_u8_a.size() + e.f_u8_b.size() +
         e.f_u8_c.size() + e.tokens.size() * 4 + e.f_u16_c.size() * 2 +
         e.f_u16_d.size() * 2;
}

uint32_t entry_alloc(size_t size) {
  return static_cast<uint32_t>(round_up_block(size));
}

std::vector<uint8_t> encode_entry(const Entry& e) {
  std::vector<uint8_t> b;
  b.reserve(entry_size(e));
  put_u32(b, kCreaMagic);
  put_u32(b, static_cast<uint32_t>(e.tokens.size()));
  put_u32(b, e.field2);
  put_u32(b, e.flags);
  put_u32(b, static_cast<uint32_t>(e.f_u64.size()));
  put_u32(b, static_cast<uint32_t>(e.f_u16_a.size()));
  put_u32(b, static_cast<uint32_t>(e.f_u16_b.size()));
  put_u32(b, static_cast<uint32_t>(e.f_u8_a.size()));
  put_u32(b, static_cast<uint32_t>(e.f_u8_b.size()));
  put_u32(b, static_cast<uint32_t>(e.f_u8_c.size()));
  put_u32(b, static_cast<uint32_t>(e.tokens.size()));
  put_u32(b, e.field_b);
  put_u32(b, static_cast<uint32_t>(e.f_u16_c.size()));
  put_u32(b, static_cast<uint32_t>(e.f_u16_d.size()));
  append_raw(b, e.f_u64);
  append_raw(b, e.tokens);
  append_raw(b, e.f_u16_a);
  append_raw(b, e.f_u16_b);
  append_raw(b, e.f_u8_a);
  append_raw(b, e.f_u8_b);
  append_raw(b, e.f_u8_c);
  append_raw(b, e.f_u16_c);
  append_raw(b, e.f_u16_d);
  return b;
}

bool decode_entry(const uint8_t* data, size_t len, Entry* out) {
  if (len < kCreaHeaderBytes) return false;
  if (get_u32(data) != kCreaMagic) return false;
  const uint32_t token_count = get_u32(data + 4);
  const uint32_t s4 = get_u32(data + 16);
  const uint32_t s5 = get_u32(data + 20);
  const uint32_t s6 = get_u32(data + 24);
  const uint32_t s7 = get_u32(data + 28);
  const uint32_t s8 = get_u32(data + 32);
  const uint32_t s9 = get_u32(data + 36);
  const uint32_t s10 = get_u32(data + 40);
  const uint32_t s12 = get_u32(data + 48);
  const uint32_t s13 = get_u32(data + 52);
  const uint64_t expected = kCreaHeaderBytes + static_cast<uint64_t>(s4) * 8 +
                            static_cast<uint64_t>(s5) * 2 + static_cast<uint64_t>(s6) * 2 +
                            s7 + s8 + s9 + static_cast<uint64_t>(s10) * 4 +
                            static_cast<uint64_t>(s12) * 2 + static_cast<uint64_t>(s13) * 2;
  if (expected != len) return false;

  Entry e;
  e.field2 = get_u32(data + 8);
  e.flags = get_u32(data + 12);
  e.field_b = get_u32(data + 44);
  size_t pos = kCreaHeaderBytes;
  bool ok = read_raw(data, len, &pos, s4, &e.f_u64) &&
            read_raw(data, len, &pos, s10, &e.tokens) &&
            read_raw(data, len, &pos, s5, &e.f_u16_a) &&
            read_raw(data, len, &pos, s6, &e.f_u16_b) &&
            read_raw(data, len, &pos, s7, &e.f_u8_a) &&
            read_raw(data, len, &pos, s8, &e.f_u8_b) &&
            read_raw(data, len, &pos, s9, &e.f_u8_c) &&
            read_raw(data, len, &pos, s12, &e.f_u16_c) &&
            read_raw(data, len, &pos, s13, &e.f_u16_d);
  if (!ok || e.tokens.size() != token_count) return false;
  *out = std::move(e);
  return true;
}

SsdCache::~SsdCache() { close(); }

void SsdCache::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool SsdCache::load_store_size() { return fd_ >= 0; }

bool SsdCache::open(const std::string& dir, uint64_t capacity_bytes, uint64_t generation) {
  close();
  ::mkdir(dir.c_str(), 0755);
  const uint64_t capacity = round_up_block(capacity_bytes);
  if (capacity == 0) return false;
  const std::string store = kv_store_path(dir);
  const int fd = ::open(store.c_str(), O_RDWR | O_CREAT, 0644);
  if (fd < 0) return false;
#if defined(F_NOCACHE)
  ::fcntl(fd, F_NOCACHE, 1);  // do not keep the cache in the page cache
#endif
  fd_ = fd;
  dir_ = dir;
  header_ = CseaHeader{};
  header_.generation = generation;
  header_.capacity = capacity;
  header_.used = 0;
  reload_index(dir);
  return true;
}

bool SsdCache::reload_index(const std::string& dir) {
  records_.clear();
  header_.used = 0;
  header_.index_count = 0;
  header_.hash_count = 0;
  if (fd_ < 0) return false;

  FILE* fp = std::fopen(kv_index_path(dir).c_str(), "rb");
  if (!fp) return true;  // fresh cache: empty index is valid

  uint8_t raw[kCseaHeaderBytes];
  if (std::fread(raw, kCseaHeaderBytes, 1, fp) != 1) {
    std::fclose(fp);
    return false;
  }
  const uint64_t magic = get_u32(raw);
  const uint64_t version = get_u32(raw + 4);
  const uint64_t generation = get_u64(raw + 8);
  const uint64_t capacity = get_u64(raw + 16);
  const uint64_t used = get_u64(raw + 24);
  const uint64_t index_count = get_u64(raw + 32);
  const uint64_t hash_count = get_u64(raw + 40);
  if (magic != kCseaMagic || version != kCseaVersion || generation != header_.generation ||
      capacity != header_.capacity) {
    std::fclose(fp);
    return false;
  }
  // Decompiled reload sets used to the rounded value when sane, else 0.
  header_.used = (used <= header_.capacity) ? round_up_block(used) : 0;
  header_.index_count = index_count;
  header_.hash_count = hash_count;

  struct stat st{};
  const uint64_t file_size = (fstat(fd_, &st) == 0) ? static_cast<uint64_t>(st.st_size) : 0;
  uint8_t rec[kIndexRecordBytes];
  for (uint64_t i = 0; i < index_count; ++i) {
    if (std::fread(rec, kIndexRecordBytes, 1, fp) != 1) break;
    IndexRecord r;
    r.key_lo = get_u64(rec + 0);
    r.key_hi = get_u64(rec + 8);
    r.offset = get_u64(rec + 16);
    const uint64_t sz = get_u64(rec + 24);
    r.size = static_cast<uint32_t>(sz);
    r.alloc = static_cast<uint32_t>(sz >> 32);
    const uint64_t tk = get_u64(rec + 32);
    r.token_count = static_cast<uint32_t>(tk);
    r.field2 = static_cast<uint32_t>(tk >> 32);
    const uint64_t cr = get_u64(rec + 40);
    r.crc = static_cast<uint32_t>(cr);
    r.flags = static_cast<uint32_t>(cr >> 32);
    // Sanity (decompiled check): offset + size <= file size and offset + alloc <= capacity.
    if (file_size && r.offset + r.size > file_size) continue;
    if (r.offset + r.alloc > header_.capacity) continue;
    records_.push_back(r);
  }
  std::fclose(fp);
  return true;
}

bool SsdCache::flush_index() {
  if (fd_ < 0) return false;
  const std::string path = kv_index_path(dir_);
  const std::string tmp = path + ".tmp";
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) return false;

  std::vector<uint8_t> buf;
  buf.reserve(kCseaHeaderBytes + records_.size() * kIndexRecordBytes);
  put_u32(buf, kCseaMagic);
  put_u32(buf, kCseaVersion);
  put_u64(buf, header_.generation);
  put_u64(buf, header_.capacity);
  put_u64(buf, header_.used);
  put_u64(buf, records_.size());
  put_u64(buf, 0);  // hash_count
  for (const auto& r : records_) {
    put_u64(buf, r.key_lo);
    put_u64(buf, r.key_hi);
    put_u64(buf, r.offset);
    put_u64(buf, static_cast<uint64_t>(r.size) | (static_cast<uint64_t>(r.alloc) << 32));
    put_u64(buf, static_cast<uint64_t>(r.token_count) | (static_cast<uint64_t>(r.field2) << 32));
    put_u64(buf, static_cast<uint64_t>(r.crc) | (static_cast<uint64_t>(r.flags) << 32));
  }
  const bool ok = std::fwrite(buf.data(), buf.size(), 1, fp) == 1;
  std::fflush(fp);
  std::fclose(fp);
  if (!ok) {
    ::unlink(tmp.c_str());
    return false;
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  header_.index_count = records_.size();
  return true;
}

bool SsdCache::put(const Entry& e, uint64_t* out_offset) {
  if (fd_ < 0) return false;
  const std::vector<uint8_t> data = encode_entry(e);
  const size_t n = data.size();
  const uint32_t alloc = entry_alloc(n);
  if (alloc > header_.capacity) return false;

  uint64_t offset = header_.used;
  if (header_.capacity < offset + alloc) {
    offset = 0;  // ring: wrap to the start when it does not fit
    header_.used = 0;
  }
  if (!write_all(fd_, data.data(), n, offset)) return false;
  // Zero the tail of the block so the file layout stays deterministic.
  if (alloc > n) {
    std::vector<uint8_t> zeros(alloc - n, 0);
    if (!write_all(fd_, zeros.data(), zeros.size(), offset + n)) return false;
  }

  IndexRecord r;
  r.key_lo = static_cast<uint64_t>(e.tokens.size()) |
             (static_cast<uint64_t>(e.field2) << 32);
  r.key_hi = e.flags;
  r.offset = offset;
  r.size = static_cast<uint32_t>(n);
  r.alloc = alloc;
  r.token_count = static_cast<uint32_t>(e.tokens.size());
  r.field2 = e.field2;
  r.flags = e.flags;
  r.crc = crc32c(data.data(), data.size());
  records_.push_back(r);
  header_.used = offset + alloc;
  if (out_offset) *out_offset = offset;
  return flush_index();
}

bool SsdCache::get(uint64_t offset, Entry* out) {
  if (fd_ < 0) return false;
  const IndexRecord* rec = nullptr;
  for (const auto& r : records_) {
    if (r.offset == offset) {
      rec = &r;
      break;
    }
  }
  if (!rec) return false;
  if (rec->size < kCreaHeaderBytes) return false;
  std::vector<uint8_t> data(rec->size);
  if (!pread_all(fd_, data.data(), data.size(), offset)) return false;
  const uint32_t crc = crc32c(data.data(), data.size());
  if (crc != rec->crc) {
    std::fprintf(stderr, "[ssd-cache] CRC32 mismatch on entry (tokens=%u, off=%llu)\n",
                 rec->token_count, static_cast<unsigned long long>(offset));
    return false;
  }
  Entry e;
  if (!decode_entry(data.data(), data.size(), &e)) return false;
  if (e.tokens.size() != rec->token_count) return false;
  *out = std::move(e);
  return true;
}

bool SsdCache::find_best_prefix(const std::vector<uint32_t>& tokens, uint32_t field2,
                                uint32_t flags, LookupHit* out) {
  if (fd_ < 0 || !out) return false;
  bool found = false;
  LookupHit best{};
  for (const auto& r : records_) {
    if (r.field2 != field2 || r.flags != flags) continue;
    Entry e;
    if (!get(r.offset, &e)) continue;
    uint32_t prefix = 0;
    const size_t lim = std::min(tokens.size(), e.tokens.size());
    while (prefix < lim && tokens[prefix] == e.tokens[prefix]) ++prefix;
    if (!found || prefix > best.prefix_tokens) {
      best.offset = r.offset;
      best.prefix_tokens = prefix;
      best.token_count = static_cast<uint32_t>(e.tokens.size());
      found = true;
    }
  }
  if (found) *out = best;
  return found;
}

}  // namespace botdev
