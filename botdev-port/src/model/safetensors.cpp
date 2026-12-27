#include "model/safetensors.hpp"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "util/json.hpp"

namespace botdev {
namespace {

uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

}  // namespace

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      base_(other.base_),
      file_size_(other.file_size_),
      map_length_(other.map_length_),
      data_offset_(other.data_offset_),
      tensors_(std::move(other.tensors_)) {
  other.fd_ = -1;
  other.base_ = nullptr;
  other.file_size_ = 0;
  other.map_length_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    fd_ = other.fd_;
    base_ = other.base_;
    file_size_ = other.file_size_;
    data_offset_ = other.data_offset_;
    tensors_ = std::move(other.tensors_);
    other.fd_ = -1;
    other.base_ = nullptr;
    other.file_size_ = 0;
  }
  return *this;
}

void SafetensorsFile::close() {
  tensors_.clear();
  if (base_ && base_ != MAP_FAILED) ::munmap(base_, map_length_);
  base_ = nullptr;
  file_size_ = 0;
  map_length_ = 0;
  data_offset_ = 0;
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
  path_.clear();
}

bool SafetensorsFile::open(const std::string& path, std::string* error) {
  close();
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (error) *error = "cannot open " + path;
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    if (error) *error = "bad file size: " + path;
    return false;
  }
  const size_t size = static_cast<size_t>(st.st_size);
  const size_t page = static_cast<size_t>(::getpagesize());
  const size_t map_len = (size + page - 1) & ~(page - 1);
  void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    ::close(fd);
    if (error) *error = "mmap failed: " + path;
    return false;
  }
  const auto* base = static_cast<const uint8_t*>(p);
  const uint64_t header_len = read_u64_le(base);
  if (header_len > size - 8) {
    ::munmap(p, map_len);
    ::close(fd);
    if (error) *error = "header_len exceeds file size: " + path;
    return false;
  }
  const std::string header(reinterpret_cast<const char*>(base + 8),
                           static_cast<size_t>(header_len));
  Json j;
  std::string jerr;
  if (!Json::parse(header, &j, &jerr) || !j.is_object()) {
    ::munmap(p, map_len);
    ::close(fd);
    if (error) *error = "bad header JSON in " + path + ": " + jerr;
    return false;
  }
  const uint64_t payload = size - 8 - header_len;
  std::map<std::string, Tensor> tensors;
  for (const auto& [name, value] : j.as_object()) {
    if (name == "__metadata__") continue;
    if (!value.is_object()) continue;
    Tensor t;
    const Json* dtype = value.get("dtype");
    const Json* shape = value.get("shape");
    const Json* offsets = value.get("data_offsets");
    if (!dtype || !dtype->is_string() || !shape || !shape->is_array() || !offsets ||
        !offsets->is_array() || offsets->as_array().size() != 2)
      continue;
    t.dtype = dtype->as_string();
    for (const auto& s : shape->as_array()) t.shape.push_back(s.as_u64());
    t.begin = offsets->as_array()[0].as_u64();
    t.end = offsets->as_array()[1].as_u64();
    if (t.end < t.begin || t.end > payload) {
      ::munmap(p, map_len);
      ::close(fd);
      if (error) *error = "tensor offsets out of range: " + name;
      return false;
    }
    tensors.emplace(name, std::move(t));
  }
  fd_ = fd;
  base_ = static_cast<uint8_t*>(p);
  file_size_ = size;
  map_length_ = map_len;
  data_offset_ = 8 + header_len;
  path_ = path;
  tensors_ = std::move(tensors);
  return true;
}

const Tensor* SafetensorsFile::find(const std::string& name) const {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const uint8_t* SafetensorsFile::tensor_data(const Tensor& t) const {
  return base_ ? base_ + data_offset_ + t.begin : nullptr;
}

}  // namespace botdev
