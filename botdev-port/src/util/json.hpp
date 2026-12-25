// Minimal JSON parser for config.json / tokenizer.json / safetensors headers.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace botdev {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json>;

  Json() = default;
  static bool parse(const std::string& text, Json* out, std::string* error = nullptr);
  static bool parse_file(const std::string& path, Json* out, std::string* error = nullptr);

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  bool as_bool(bool fallback = false) const { return type_ == Type::Bool ? bool_ : fallback; }
  double as_double(double fallback = 0.0) const { return type_ == Type::Number ? num_ : fallback; }
  int64_t as_int(int64_t fallback = 0) const {
    return type_ == Type::Number ? static_cast<int64_t>(num_) : fallback;
  }
  uint64_t as_u64(uint64_t fallback = 0) const {
    return type_ == Type::Number ? static_cast<uint64_t>(num_) : fallback;
  }
  const std::string& as_string() const { return str_; }
  const Array& as_array() const { return arr_; }
  const Object& as_object() const { return obj_; }

  const Json* get(const std::string& key) const;
  // Walks nested objects: get_path({"a","b"}) == obj["a"]["b"] or nullptr.
  const Json* get_path(std::initializer_list<const char*> keys) const;
  bool has(const std::string& key) const { return get(key) != nullptr; }

 private:
  friend class JsonParser;
  Type type_ = Type::Null;
  bool bool_ = false;
  double num_ = 0.0;
  std::string str_;
  Array arr_;
  Object obj_;
};

}  // namespace botdev
