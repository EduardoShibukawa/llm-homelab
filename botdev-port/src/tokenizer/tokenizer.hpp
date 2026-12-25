// Byte-level BPE tokenizer loaded from tokenizer.json (same layout as the original).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace botdev {

class Tokenizer {
 public:
  bool load(const std::string& model_dir, std::string* error = nullptr);

  std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;
  std::string decode(const std::vector<uint32_t>& ids, bool skip_special = true) const;

  size_t vocab_size() const { return id_to_token_.size() + added_by_id_.size(); }
  uint32_t eos_id() const { return eos_id_; }
  uint32_t pad_id() const { return pad_id_; }
  bool is_special(uint32_t id) const;
  const std::string& token_text(uint32_t id) const;
  // Finds a special token id by content (e.g. "<|im_start|>"), or UINT32_MAX.
  uint32_t find_token(const std::string& content) const;

 private:
  struct Added {
    std::string content;
    uint32_t id = 0;
    bool special = false;
  };

  std::vector<std::string> pretokenize(const std::string& text,
                                       const std::vector<size_t>& byte_offsets) const;
  void bpe(const std::string& word, std::vector<uint32_t>* out) const;

  // byte-level (GPT-2) encoded token string -> id
  std::unordered_map<std::string, uint32_t> vocab_;
  // id -> byte-level encoded token string
  std::unordered_map<uint32_t, std::string> id_to_token_;
  // merge rank: a + '\0' + b -> rank
  std::unordered_map<std::string, uint32_t> ranks_;
  // added/special tokens, sorted by length (longest first)
  std::vector<Added> added_;
  std::unordered_map<uint32_t, Added> added_by_id_;
  std::unordered_map<std::string, uint32_t> added_by_content_;
  uint32_t eos_id_ = UINT32_MAX;
  uint32_t pad_id_ = UINT32_MAX;
};

}  // namespace botdev
