// Zero-copy safetensors reader (mmap). The original loads shards with mmap and
// wraps weight pages in MTLResidencySet; this is the host-side half of M1.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace botdev {

struct Tensor {
  std::string dtype;            // "BF16", "U32", "F16", ...
  std::vector<uint64_t> shape;  // row-major shape
  uint64_t begin = 0;           // data_offsets[0]
  uint64_t end = 0;             // data_offsets[1]
};

class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

  bool open(const std::string& path, std::string* error = nullptr);
  void close();

  const Tensor* find(const std::string& name) const;
  const std::map<std::string, Tensor>& tensors() const { return tensors_; }
  const uint8_t* tensor_data(const Tensor& t) const;
  uint64_t tensor_bytes(const Tensor& t) const { return t.end - t.begin; }

  const uint8_t* base() const { return base_; }
  size_t file_size() const { return file_size_; }
  // mmap length rounded up to the page size (same as the original loader).
  size_t map_length() const { return map_length_; }
  uint64_t data_offset() const { return data_offset_; }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
  int fd_ = -1;
  uint8_t* base_ = nullptr;
  size_t file_size_ = 0;
  size_t map_length_ = 0;
  uint64_t data_offset_ = 0;
  std::map<std::string, Tensor> tensors_;
};

}  // namespace botdev
