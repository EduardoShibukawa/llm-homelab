// MLX affine quantization (bits 2/3/4/5/6/8, group 32/64/128) and BF16 helpers.
// Packing verified against mlx.core.quantize/dequantize: value i sits at bit i*bits
// of the little-endian bitstream of the U32 rows; value = scale * q + bias per group.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace botdev {

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  // round to nearest even
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) {
  // log(1 + exp(x)) stable
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

struct TensorRef {
  const uint8_t* data = nullptr;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t bytes = 0;
  int shard = -1;
  uint64_t shard_off = 0;  // byte offset of data inside the shard mapping
};

using TensorMap = std::unordered_map<std::string, TensorRef>;

struct AffineWeight {
  const uint32_t* w = nullptr;       // [rows, words]
  const uint16_t* scales = nullptr;  // [rows, groups] bf16
  const uint16_t* biases = nullptr;  // [rows, groups] bf16
  int rows = 0;
  int in = 0;
  int words = 0;
  int groups = 0;
  int bits = 0;
  int group = 0;
  const char* name = "";
  // GPU binding: shard index and byte offsets of weight/scales/biases.
  int w_shard = -1, s_shard = -1, b_shard = -1;
  uint64_t w_off = 0, s_off = 0, b_off = 0;

  bool init(const TensorMap& tm, const std::string& base, int in_dim, int want_rows,
            std::string* error) {
    auto ew = tm.find(base + ".weight");
    auto es = tm.find(base + ".scales");
    auto eb = tm.find(base + ".biases");
    if (ew == tm.end() || es == tm.end() || eb == tm.end()) {
      if (error) *error = "missing quantized tensor: " + base;
      return false;
    }
    const TensorRef& tw = ew->second;
    const TensorRef& ts = es->second;
    const TensorRef& tb = eb->second;
    if (tw.dtype != "U32" || ts.dtype != "BF16" || tb.dtype != "BF16") {
      if (error) *error = "bad dtypes for " + base;
      return false;
    }
    if (tw.shape.size() != 2 || ts.shape.size() != 2 || tb.shape.size() != 2) {
      if (error) *error = "bad rank for " + base;
      return false;
    }
    rows = static_cast<int>(tw.shape[0]);
    words = static_cast<int>(tw.shape[1]);
    groups = static_cast<int>(ts.shape[1]);
    if (rows != static_cast<int>(ts.shape[0]) || rows != static_cast<int>(tb.shape[0])) {
      if (error) *error = "row mismatch for " + base;
      return false;
    }
    if (want_rows > 0 && rows != want_rows) {
      if (error) *error = "unexpected rows for " + base + ": " + std::to_string(rows);
      return false;
    }
    if (in_dim <= 0) {
      if (error) *error = "in_dim required for " + base;
      return false;
    }
    in = in_dim;
    if (in_dim % groups != 0) {
      if (error) *error = "groups do not divide in_dim for " + base;
      return false;
    }
    group = in_dim / groups;
    if ((words * 32) % in_dim != 0) {
      if (error) *error = "words not aligned for " + base;
      return false;
    }
    bits = (words * 32) / in_dim;
    if (bits < 2 || bits > 8 || (in_dim * bits) % 32 != 0) {
      if (error) *error = "bad bits for " + base + ": " + std::to_string(bits);
      return false;
    }
    w = reinterpret_cast<const uint32_t*>(tw.data);
    scales = reinterpret_cast<const uint16_t*>(ts.data);
    biases = reinterpret_cast<const uint16_t*>(tb.data);
    w_shard = tw.shard;
    s_shard = ts.shard;
    b_shard = tb.shard;
    w_off = tw.shard_off;
    s_off = ts.shard_off;
    b_off = tb.shard_off;
    return true;
  }

  // View of expert e of a [E, out, words] stack; caller slices scales/biases too.
  AffineWeight expert(uint64_t e, const TensorMap& tm, const std::string& base, int in_dim,
                      int out_dim, int num_experts, std::string* error) {
    AffineWeight r;
    auto ew = tm.find(base + ".weight");
    auto es = tm.find(base + ".scales");
    auto eb = tm.find(base + ".biases");
    if (ew == tm.end() || es == tm.end() || eb == tm.end()) {
      if (error) *error = "missing expert tensor: " + base;
      return r;
    }
    const TensorRef& tw = ew->second;
    const TensorRef& ts = es->second;
    const TensorRef& tb = eb->second;
    if (tw.shape.size() != 3 || ts.shape.size() != 3 || tb.shape.size() != 3) {
      if (error) *error = "bad expert rank for " + base;
      return r;
    }
    if (static_cast<int>(tw.shape[0]) != num_experts ||
        static_cast<int>(ts.shape[0]) != num_experts ||
        static_cast<int>(tb.shape[0]) != num_experts) {
      if (error) *error = "expert count mismatch for " + base;
      return r;
    }
    r.rows = static_cast<int>(tw.shape[1]);
    r.words = static_cast<int>(tw.shape[2]);
    r.groups = static_cast<int>(ts.shape[2]);
    r.in = in_dim;
    r.group = in_dim / r.groups;
    r.bits = (r.words * 32) / in_dim;
    if (out_dim > 0 && r.rows != out_dim) {
      if (error) *error = "expert rows mismatch for " + base;
      return r;
    }
    r.w = reinterpret_cast<const uint32_t*>(tw.data) +
          e * static_cast<uint64_t>(r.rows) * r.words;
    r.scales = reinterpret_cast<const uint16_t*>(ts.data) +
               e * static_cast<uint64_t>(r.rows) * r.groups;
    r.biases = reinterpret_cast<const uint16_t*>(tb.data) +
               e * static_cast<uint64_t>(r.rows) * r.groups;
    r.w_shard = tw.shard;
    r.s_shard = ts.shard;
    r.b_shard = tb.shard;
    r.w_off = tw.shard_off + e * static_cast<uint64_t>(r.rows) * r.words * 4;
    r.s_off = ts.shard_off + e * static_cast<uint64_t>(r.rows) * r.groups * 2;
    r.b_off = tb.shard_off + e * static_cast<uint64_t>(r.rows) * r.groups * 2;
    return r;
  }
};

// Dequantizes one row (for embeddings / ngram tables).
inline void affine_row(const AffineWeight& w, int row, float* out) {
  const uint32_t* r = w.w + static_cast<size_t>(row) * w.words;
  const uint16_t* sr = w.scales + static_cast<size_t>(row) * w.groups;
  const uint16_t* br = w.biases + static_cast<size_t>(row) * w.groups;
  const uint32_t mask = (1u << w.bits) - 1u;
  int c = 0;
  for (int g = 0; g < w.groups; ++g) {
    const float scale = bf16_to_f32(sr[g]);
    const float bias = bf16_to_f32(br[g]);
    for (int i = 0; i < w.group; ++i, ++c) {
      const int pos = c * w.bits;
      const int wi = pos >> 5;
      const int sh = pos & 31;
      uint64_t v = r[wi];
      if (sh + w.bits > 32) v |= static_cast<uint64_t>(r[wi + 1]) << 32;
      const uint32_t q = static_cast<uint32_t>((v >> sh) & mask);
      out[c] = scale * static_cast<float>(q) + bias;
    }
  }
}

// y[rows] = W * x (f32 accumulate; dequantized affine weights).
inline void affine_matvec(const AffineWeight& w, const float* x, float* y) {
  const int groups = w.groups;
  const int group = w.group;
  const int bits = w.bits;
  const uint32_t mask = (1u << bits) - 1u;
  std::vector<float> xg(groups);
  for (int g = 0; g < groups; ++g) {
    float s = 0;
    const float* xp = x + static_cast<size_t>(g) * group;
    for (int i = 0; i < group; ++i) s += xp[i];
    xg[g] = s;
  }
  for (int m = 0; m < w.rows; ++m) {
    const uint32_t* r = w.w + static_cast<size_t>(m) * w.words;
    const uint16_t* sr = w.scales + static_cast<size_t>(m) * groups;
    const uint16_t* br = w.biases + static_cast<size_t>(m) * groups;
    float acc = 0;
    int c = 0;
    for (int g = 0; g < groups; ++g) {
      float s = 0;
      for (int i = 0; i < group; ++i, ++c) {
        const int pos = c * bits;
        const int wi = pos >> 5;
        const int sh = pos & 31;
        uint64_t v = r[wi];
        if (sh + bits > 32) v |= static_cast<uint64_t>(r[wi + 1]) << 32;
        const uint32_t q = static_cast<uint32_t>((v >> sh) & mask);
        s += x[c] * static_cast<float>(q);
      }
      acc += bf16_to_f32(sr[g]) * s + bf16_to_f32(br[g]) * xg[g];
    }
    y[m] = acc;
  }
}

// y[rows] = W * x for a BF16 matrix [rows, in].
inline void bf16_matvec(const uint16_t* w, int rows, int in, const float* x, float* y) {
  for (int m = 0; m < rows; ++m) {
    const uint16_t* r = w + static_cast<size_t>(m) * in;
    float acc = 0;
    for (int c = 0; c < in; ++c) acc += bf16_to_f32(r[c]) * x[c];
    y[m] = acc;
  }
}

// RMSNorm over `n` elements; weight (optional) is applied per element in `groups`
// (group_size = group). out[i] = x[i] * rsqrt(mean(x_g^2)+eps) * w[i].
inline void rmsnorm_group(const float* x, const float* w, int n, int group, float eps,
                          float* out) {
  for (int g0 = 0; g0 < n; g0 += group) {
    float ss = 0;
    for (int i = 0; i < group; ++i) {
      const float v = x[g0 + i];
      ss += v * v;
    }
    const float r = 1.0f / std::sqrt(ss / static_cast<float>(group) + eps);
    for (int i = 0; i < group; ++i) {
      float v = x[g0 + i] * r;
      if (w) v *= w[g0 + i];
      out[g0 + i] = v;
    }
  }
}

}  // namespace botdev
