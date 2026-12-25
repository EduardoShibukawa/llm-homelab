#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "vision/vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>

#include "model/safetensors.hpp"
#include "util/json.hpp"

namespace botdev {
namespace {

constexpr int kDefaultMinPixels = 65536;
constexpr int kDefaultMaxPixels = 1048576;
constexpr float kImageMean[3] = {0.5f, 0.5f, 0.5f};
constexpr float kImageStd[3] = {0.5f, 0.5f, 0.5f};

int env_max_pixels() {
  if (const char* s = std::getenv("BOTDEV_VISION_MAX_PIXELS")) {
    const int v = std::atoi(s);
    if (v >= 1024) return v;
  }
  return kDefaultMaxPixels;
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// IEEE-754 half -> float (no __fp16 portability headaches with -Wpedantic).
float fp16_to_f32(uint16_t h) {
  const uint32_t s = (h >> 15) & 1u;
  const uint32_t e = (h >> 10) & 0x1fu;
  const uint32_t m = h & 0x3ffu;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) {
      u = s << 31;
    } else {
      uint32_t mm = m;
      int ee = -14;
      while ((mm & 0x400u) == 0u) {
        mm <<= 1;
        --ee;
      }
      mm &= 0x3ffu;
      u = (s << 31) | (static_cast<uint32_t>(ee + 127) << 23) | (mm << 13);
    }
  } else if (e == 31) {
    u = (s << 31) | 0x7f800000u | (m << 13);
  } else {
    u = (s << 31) | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

int base64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

void linear_gemm(const float* x, const float* w, const float* bias,
                 int m, int k, int n, float* out) {
  if (m <= 0 || k <= 0 || n <= 0) return;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
              m, n, k, 1.0f, x, k, w, k, 0.0f, out, n);
  if (bias) {
    for (int r = 0; r < m; ++r) {
      float* row = out + static_cast<size_t>(r) * n;
      for (int c = 0; c < n; ++c) row[c] += bias[c];
    }
  }
}

void layernorm_f32(const float* x, const float* w, const float* b,
                   int rows, int dim, float eps, float* out) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = out + static_cast<size_t>(r) * dim;
    double sum = 0.0;
    for (int j = 0; j < dim; ++j) sum += xr[j];
    const float mean = static_cast<float>(sum / dim);
    double var = 0.0;
    for (int j = 0; j < dim; ++j) {
      const float d = xr[j] - mean;
      var += static_cast<double>(d) * d;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
    for (int j = 0; j < dim; ++j) yr[j] = (xr[j] - mean) * inv * w[j] + b[j];
  }
}

void gelu_tanh(float* x, size_t n) {
  const float c = std::sqrt(2.0f / 3.14159265358979323846f);
  for (size_t i = 0; i < n; ++i) {
    const float z = x[i];
    x[i] = 0.5f * z * (1.0f + std::tanh(c * (z + 0.044715f * z * z * z)));
  }
}

void gelu_exact(float* x, size_t n) {
  const float inv_sqrt2 = 0.70710678118654752440f;
  for (size_t i = 0; i < n; ++i) {
    const float z = x[i];
    x[i] = 0.5f * z * (1.0f + std::erff(z * inv_sqrt2));
  }
}

void interpolate_pos_embed(const std::vector<float>& table, int num_pos, int hidden,
                           int gh, int gw, std::vector<float>* out) {
  const int old_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(num_pos))));
  out->assign(static_cast<size_t>(gh) * gw * hidden, 0.0f);
  for (int i = 0; i < gh; ++i) {
    const float oy = (gh == 1) ? 0.0f
                               : static_cast<float>(i) * (old_side - 1) / (gh - 1);
    const int y0 = static_cast<int>(std::floor(oy));
    const int y1 = std::min(y0 + 1, old_side - 1);
    const float dy = oy - y0;
    for (int j = 0; j < gw; ++j) {
      const float ox = (gw == 1) ? 0.0f
                                 : static_cast<float>(j) * (old_side - 1) / (gw - 1);
      const int x0 = static_cast<int>(std::floor(ox));
      const int x1 = std::min(x0 + 1, old_side - 1);
      const float dx = ox - x0;
      const float w00 = (1.0f - dy) * (1.0f - dx);
      const float w01 = (1.0f - dy) * dx;
      const float w10 = dy * (1.0f - dx);
      const float w11 = dy * dx;
      const float* p00 = table.data() + static_cast<size_t>(y0 * old_side + x0) * hidden;
      const float* p01 = table.data() + static_cast<size_t>(y0 * old_side + x1) * hidden;
      const float* p10 = table.data() + static_cast<size_t>(y1 * old_side + x0) * hidden;
      const float* p11 = table.data() + static_cast<size_t>(y1 * old_side + x1) * hidden;
      float* dst = out->data() + static_cast<size_t>(i * gw + j) * hidden;
      for (int d = 0; d < hidden; ++d) {
        dst[d] = p00[d] * w00 + p01[d] * w01 + p10[d] * w10 + p11[d] * w11;
      }
    }
  }
}

struct ShardCache {
  std::string dir;
  std::map<std::string, std::string> weight_map;
  std::map<std::string, SafetensorsFile> shards;

  bool open(const std::string& d, std::string* error) {
    dir = d;
    Json idx;
    std::string jerr;
    if (!Json::parse_file(dir + "/model.safetensors.index.json", &idx, &jerr)) {
      if (error) *error = "vision index: " + jerr;
      return false;
    }
    const Json* wm = idx.get("weight_map");
    if (!wm || !wm->is_object()) {
      if (error) *error = "vision index missing weight_map";
      return false;
    }
    for (const auto& [k, v] : wm->as_object()) {
      if (v.is_string()) weight_map[k] = v.as_string();
    }
    return true;
  }

  bool has(const std::string& name) const {
    return weight_map.find(name) != weight_map.end();
  }

  bool load_f32(const std::string& name, std::vector<float>* out,
                std::vector<uint64_t>* shape_out, std::string* error) {
    auto it = weight_map.find(name);
    if (it == weight_map.end()) {
      if (error) *error = "missing vision tensor: " + name;
      return false;
    }
    const std::string& shard_name = it->second;
    auto sit = shards.find(shard_name);
    if (sit == shards.end()) {
      SafetensorsFile sf;
      if (!sf.open(dir + "/" + shard_name, error)) return false;
      sit = shards.emplace(shard_name, std::move(sf)).first;
    }
    SafetensorsFile& sf = sit->second;
    const Tensor* t = sf.find(name);
    if (!t) {
      if (error) *error = "tensor not in shard: " + name;
      return false;
    }
    const uint8_t* ptr = sf.tensor_data(*t);
    const uint64_t bytes = sf.tensor_bytes(*t);
    if (!ptr) {
      if (error) *error = "null tensor data: " + name;
      return false;
    }
    if (shape_out) *shape_out = t->shape;
    if (t->dtype == "BF16") {
      const size_t n = static_cast<size_t>(bytes / 2);
      out->resize(n);
      for (size_t i = 0; i < n; ++i) {
        uint16_t b = 0;
        std::memcpy(&b, ptr + i * 2, 2);
        (*out)[i] = bf16_to_f32(b);
      }
      return true;
    }
    if (t->dtype == "F16") {
      const size_t n = static_cast<size_t>(bytes / 2);
      out->resize(n);
      for (size_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, ptr + i * 2, 2);
        (*out)[i] = fp16_to_f32(h);
      }
      return true;
    }
    if (t->dtype == "F32") {
      const size_t n = static_cast<size_t>(bytes / 4);
      out->resize(n);
      std::memcpy(out->data(), ptr, n * 4);
      return true;
    }
    if (error) *error = "unsupported vision tensor dtype: " + t->dtype;
    return false;
  }
};

}  // namespace

bool decode_base64(const std::string& input, std::vector<uint8_t>* out, std::string* error) {
  std::string clean;
  clean.reserve(input.size());
  for (char ch : input) {
    if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') clean.push_back(ch);
  }
  if (clean.empty() || (clean.size() % 4) != 0) {
    if (error) *error = "invalid base64 length";
    return false;
  }
  out->clear();
  out->reserve((clean.size() / 4) * 3);
  for (size_t i = 0; i < clean.size(); i += 4) {
    const int a = base64_val(static_cast<unsigned char>(clean[i]));
    const int b = base64_val(static_cast<unsigned char>(clean[i + 1]));
    if (a < 0 || b < 0) {
      if (error) *error = "invalid base64 character";
      return false;
    }
    out->push_back(static_cast<uint8_t>((a << 2) | (b >> 4)));
    if (clean[i + 2] != '=') {
      const int c = base64_val(static_cast<unsigned char>(clean[i + 2]));
      if (c < 0) {
        if (error) *error = "invalid base64 character";
        return false;
      }
      out->push_back(static_cast<uint8_t>(((b & 0x0f) << 4) | (c >> 2)));
      if (clean[i + 3] != '=') {
        const int d = base64_val(static_cast<unsigned char>(clean[i + 3]));
        if (d < 0) {
          if (error) *error = "invalid base64 character";
          return false;
        }
        out->push_back(static_cast<uint8_t>(((c & 0x03) << 6) | d));
      }
    }
  }
  return true;
}

bool decode_image_bytes(const uint8_t* data, size_t len, DecodedImage* out, std::string* error) {
  if (!data || len == 0) {
    if (error) *error = "empty image data";
    return false;
  }
  @autoreleasepool {
    CFDataRef cf_data = CFDataCreate(nullptr, data, static_cast<CFIndex>(len));
    if (!cf_data) {
      if (error) *error = "CFDataCreate failed";
      return false;
    }
    CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
    CFRelease(cf_data);
    if (!src) {
      if (error) *error = "CGImageSourceCreateWithData failed";
      return false;
    }
    if (CGImageSourceGetCount(src) == 0) {
      CFRelease(src);
      if (error) *error = "image source has no frames";
      return false;
    }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) {
      if (error) *error = "failed to decode image";
      return false;
    }
    const size_t w = CGImageGetWidth(img);
    const size_t h = CGImageGetHeight(img);
    if (w == 0 || h == 0) {
      CGImageRelease(img);
      if (error) *error = "decoded image has zero dimensions";
      return false;
    }
    std::vector<uint8_t> rgba(w * h * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo info = static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) |
                        static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big);
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs, info);
    CGColorSpaceRelease(cs);
    if (!ctx) {
      CGImageRelease(img);
      if (error) *error = "CGBitmapContextCreate failed";
      return false;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), img);
    CGContextRelease(ctx);
    CGImageRelease(img);
    out->width = static_cast<int>(w);
    out->height = static_cast<int>(h);
    out->rgb.resize(w * h * 3);
    for (size_t i = 0; i < w * h; ++i) {
      out->rgb[i * 3 + 0] = rgba[i * 4 + 0];
      out->rgb[i * 3 + 1] = rgba[i * 4 + 1];
      out->rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return true;
  }
}

bool decode_image_file(const std::string& path, DecodedImage* out, std::string* error) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (error) *error = "cannot open image file: " + path;
    return false;
  }
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
  return decode_image_bytes(bytes.data(), bytes.size(), out, error);
}

bool decode_image_url(const std::string& url, DecodedImage* out, std::string* error) {
  if (url.rfind("data:", 0) == 0) {
    const size_t pos = url.find(";base64,");
    if (pos == std::string::npos) {
      if (error) *error = "data URL must use ;base64,";
      return false;
    }
    std::vector<uint8_t> bytes;
    if (!decode_base64(url.substr(pos + 8), &bytes, error)) return false;
    return decode_image_bytes(bytes.data(), bytes.size(), out, error);
  }
  if (url.rfind("file://", 0) == 0) {
    return decode_image_file(url.substr(7), out, error);
  }
  if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
    if (error) *error = "remote image URLs are not supported; pass base64 data URL or file://";
    return false;
  }
  return decode_image_file(url, out, error);
}

bool smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int* out_h, int* out_w, std::string* error) {
  if (height <= 0 || width <= 0 || factor <= 0) {
    if (error) *error = "invalid image dimensions for smart_resize";
    return false;
  }
  const double aspect = static_cast<double>(std::max(height, width)) /
                        static_cast<double>(std::min(height, width));
  if (aspect > 200.0) {
    if (error) *error = "image aspect ratio exceeds 200";
    return false;
  }
  const double f = static_cast<double>(factor);
  int hb = std::max(1, static_cast<int>(std::llround(height / f))) * factor;
  int wb = std::max(1, static_cast<int>(std::llround(width / f))) * factor;
  const double px = static_cast<double>(hb) * wb;
  if (px > max_pixels) {
    const double beta = std::sqrt((static_cast<double>(height) * width) / max_pixels);
    hb = std::max(1, static_cast<int>(std::floor(height / beta / f))) * factor;
    wb = std::max(1, static_cast<int>(std::floor(width / beta / f))) * factor;
  } else if (px < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
    hb = std::max(1, static_cast<int>(std::ceil(height * beta / f))) * factor;
    wb = std::max(1, static_cast<int>(std::ceil(width * beta / f))) * factor;
  }
  *out_h = hb;
  *out_w = wb;
  return true;
}

bool preprocess_rgb8(const DecodedImage& img, const Qwen4Config::VisionParams& cfg,
                     int min_pixels, int max_pixels, PreprocessedImage* out,
                     std::string* error) {
  const int factor = cfg.patch_size * cfg.spatial_merge_size;
  int dst_h = 0, dst_w = 0;
  if (!smart_resize(img.height, img.width, factor, min_pixels, max_pixels,
                    &dst_h, &dst_w, error))
    return false;
  const int sh = img.height, sw = img.width;
  out->height = dst_h;
  out->width = dst_w;
  out->grid_h = dst_h / cfg.patch_size;
  out->grid_w = dst_w / cfg.patch_size;
  out->merged_h = out->grid_h / cfg.spatial_merge_size;
  out->merged_w = out->grid_w / cfg.spatial_merge_size;
  out->merged_tokens = out->merged_h * out->merged_w;
  out->rgb.resize(static_cast<size_t>(dst_h) * dst_w * 3);
  const float ys = static_cast<float>(sh) / dst_h;
  const float xs = static_cast<float>(sw) / dst_w;
  for (int y = 0; y < dst_h; ++y) {
    const float sy = std::clamp((y + 0.5f) * ys - 0.5f, 0.0f, static_cast<float>(sh - 1));
    const int y0 = static_cast<int>(std::floor(sy));
    const int y1 = std::min(y0 + 1, sh - 1);
    const float dy = sy - y0;
    for (int x = 0; x < dst_w; ++x) {
      const float sx = std::clamp((x + 0.5f) * xs - 0.5f, 0.0f, static_cast<float>(sw - 1));
      const int x0 = static_cast<int>(std::floor(sx));
      const int x1 = std::min(x0 + 1, sw - 1);
      const float dx = sx - x0;
      const float w00 = (1.0f - dy) * (1.0f - dx);
      const float w01 = (1.0f - dy) * dx;
      const float w10 = dy * (1.0f - dx);
      const float w11 = dy * dx;
      for (int c = 0; c < 3; ++c) {
        const float p00 = img.rgb[(static_cast<size_t>(y0) * sw + x0) * 3 + c];
        const float p01 = img.rgb[(static_cast<size_t>(y0) * sw + x1) * 3 + c];
        const float p10 = img.rgb[(static_cast<size_t>(y1) * sw + x0) * 3 + c];
        const float p11 = img.rgb[(static_cast<size_t>(y1) * sw + x1) * 3 + c];
        const float v = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11) / 255.0f;
        out->rgb[(static_cast<size_t>(y) * dst_w + x) * 3 + c] =
            (v - kImageMean[c]) / kImageStd[c];
      }
    }
  }
  return true;
}

void compute_axial_rope_2d(int gh, int gw, int head_dim, float rope_theta,
                           std::vector<float>* cos_out, std::vector<float>* sin_out) {
  const int spatial_dim = head_dim / 2;
  const int half_s = spatial_dim / 2;
  std::vector<float> inv_freq(static_cast<size_t>(half_s));
  for (int k = 0; k < half_s; ++k) {
    inv_freq[k] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * k) / spatial_dim);
  }
  const int n = gh * gw;
  cos_out->assign(static_cast<size_t>(n) * head_dim, 0.0f);
  sin_out->assign(static_cast<size_t>(n) * head_dim, 0.0f);
  for (int r = 0; r < gh; ++r) {
    for (int c = 0; c < gw; ++c) {
      const size_t base = static_cast<size_t>(r * gw + c) * head_dim;
      for (int k = 0; k < half_s; ++k) {
        const float ah = r * inv_freq[k];
        const float aw = c * inv_freq[k];
        const float ch = std::cos(ah), sh = std::sin(ah);
        const float cw = std::cos(aw), sw = std::sin(aw);
        (*cos_out)[base + k] = ch;
        (*cos_out)[base + half_s + k] = cw;
        (*cos_out)[base + spatial_dim + k] = ch;
        (*cos_out)[base + spatial_dim + half_s + k] = cw;
        (*sin_out)[base + k] = sh;
        (*sin_out)[base + half_s + k] = sw;
        (*sin_out)[base + spatial_dim + k] = sh;
        (*sin_out)[base + spatial_dim + half_s + k] = sw;
      }
    }
  }
}

void apply_axial_rope_vec(float* x, const float* cos_p, const float* sin_p, int head_dim) {
  const int half = head_dim / 2;
  for (int d = 0; d < half; ++d) {
    const float x1 = x[d];
    const float x2 = x[d + half];
    x[d] = x1 * cos_p[d] - x2 * sin_p[d];
    x[d + half] = x2 * cos_p[d + half] + x1 * sin_p[d + half];
  }
}

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() = default;

void VisionEncoder::configure(const std::string& model_dir, const Qwen4Config::VisionParams& cfg) {
  model_dir_ = model_dir;
  cfg_ = cfg;
}

bool VisionEncoder::loaded() const { return is_loaded_; }

void VisionEncoder::release() {
  is_loaded_ = false;
  patch_w_.clear(); patch_w_.shrink_to_fit();
  patch_b_.clear(); patch_b_.shrink_to_fit();
  pos_embed_.clear(); pos_embed_.shrink_to_fit();
  blocks_.clear(); blocks_.shrink_to_fit();
  merger_norm_w_.clear(); merger_norm_b_.clear();
  merger_fc1_w_.clear(); merger_fc1_b_.clear();
  merger_fc2_w_.clear(); merger_fc2_b_.clear();
}

bool VisionEncoder::ensure_loaded(std::string* error) {
  if (is_loaded_) return true;
  if (model_dir_.empty()) {
    if (error) *error = "vision encoder not configured";
    return false;
  }
  auto t0 = std::chrono::steady_clock::now();
  ShardCache sc;
  if (!sc.open(model_dir_, error)) return false;
  const std::string prefix = sc.has("vision_tower.patch_embed.proj.weight")
                                 ? "vision_tower."
                                 : "model.visual.";
  std::vector<uint64_t> pshape;
  if (!sc.load_f32(prefix + "patch_embed.proj.weight", &patch_w_, &pshape, error) ||
      !sc.load_f32(prefix + "patch_embed.proj.bias", &patch_b_, nullptr, error) ||
      !sc.load_f32(prefix + "pos_embed.weight", &pos_embed_, nullptr, error)) {
    release();
    return false;
  }
  // MLX Conv3d stores [O, T, H, W, C]; HuggingFace stores [O, C, T, H, W].
  patch_mlx_layout_ = (pshape.size() == 5 && static_cast<int>(pshape[4]) == cfg_.in_channels);
  blocks_.resize(static_cast<size_t>(cfg_.depth));
  for (int i = 0; i < cfg_.depth; ++i) {
    const std::string bp = prefix + "blocks." + std::to_string(i) + ".";
    Block& b = blocks_[i];
    if (!sc.load_f32(bp + "norm1.weight", &b.norm1_w, nullptr, error) ||
        !sc.load_f32(bp + "norm1.bias", &b.norm1_b, nullptr, error) ||
        !sc.load_f32(bp + "norm2.weight", &b.norm2_w, nullptr, error) ||
        !sc.load_f32(bp + "norm2.bias", &b.norm2_b, nullptr, error) ||
        !sc.load_f32(bp + "attn.qkv.weight", &b.qkv_w, nullptr, error) ||
        !sc.load_f32(bp + "attn.qkv.bias", &b.qkv_b, nullptr, error) ||
        !sc.load_f32(bp + "attn.proj.weight", &b.proj_w, nullptr, error) ||
        !sc.load_f32(bp + "attn.proj.bias", &b.proj_b, nullptr, error) ||
        !sc.load_f32(bp + "mlp.linear_fc1.weight", &b.fc1_w, nullptr, error) ||
        !sc.load_f32(bp + "mlp.linear_fc1.bias", &b.fc1_b, nullptr, error) ||
        !sc.load_f32(bp + "mlp.linear_fc2.weight", &b.fc2_w, nullptr, error) ||
        !sc.load_f32(bp + "mlp.linear_fc2.bias", &b.fc2_b, nullptr, error)) {
      release();
      return false;
    }
  }
  if (!sc.load_f32(prefix + "merger.norm.weight", &merger_norm_w_, nullptr, error) ||
      !sc.load_f32(prefix + "merger.norm.bias", &merger_norm_b_, nullptr, error) ||
      !sc.load_f32(prefix + "merger.linear_fc1.weight", &merger_fc1_w_, nullptr, error) ||
      !sc.load_f32(prefix + "merger.linear_fc1.bias", &merger_fc1_b_, nullptr, error) ||
      !sc.load_f32(prefix + "merger.linear_fc2.weight", &merger_fc2_w_, nullptr, error) ||
      !sc.load_f32(prefix + "merger.linear_fc2.bias", &merger_fc2_b_, nullptr, error)) {
    release();
    return false;
  }
  is_loaded_ = true;
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[botdev-port] vision encoder loaded (%s, %dL, conv3d=%s) in %.1f ms\n",
               prefix.c_str(), cfg_.depth, patch_mlx_layout_ ? "OTHWC" : "OCTHW", ms);
  return true;
}

bool VisionEncoder::encode_image(const DecodedImage& img, VisionEncoded* out, std::string* error) {
  if (!ensure_loaded(error)) return false;
  auto t0 = std::chrono::steady_clock::now();
  PreprocessedImage prep;
  if (!preprocess_rgb8(img, cfg_, kDefaultMinPixels, env_max_pixels(), &prep, error))
    return false;
  const int gh = prep.grid_h, gw = prep.grid_w;
  const int n = gh * gw;
  const int p = cfg_.patch_size;
  const int t = cfg_.temporal_patch_size;
  const int c = cfg_.in_channels;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int nh = cfg_.num_heads;
  const int hd = hidden / nh;
  const int patch_dim = c * t * p * p;

  std::vector<float> patch_mat(static_cast<size_t>(n) * patch_dim, 0.0f);
  for (int idx = 0; idx < n; ++idx) {
    const int i = idx / gw;
    const int j = idx % gw;
    float* dst = patch_mat.data() + static_cast<size_t>(idx) * patch_dim;
    for (int tt = 0; tt < t; ++tt) {
      for (int py = 0; py < p; ++py) {
        const int y = i * p + py;
        for (int px = 0; px < p; ++px) {
          const int x = j * p + px;
          for (int cc = 0; cc < c; ++cc) {
            const float val = prep.rgb[(static_cast<size_t>(y) * prep.width + x) * 3 + cc];
            if (patch_mlx_layout_) {
              dst[((tt * p + py) * p + px) * c + cc] = val;
            } else {
              dst[((cc * t + tt) * p + py) * p + px] = val;
            }
          }
        }
      }
    }
  }

  std::vector<float> x(static_cast<size_t>(n) * hidden);
  linear_gemm(patch_mat.data(), patch_w_.data(), patch_b_.data(), n, patch_dim, hidden, x.data());
  std::vector<float> pos;
  interpolate_pos_embed(pos_embed_, cfg_.num_position_embeddings, hidden, gh, gw, &pos);
  for (size_t i = 0; i < x.size(); ++i) x[i] += pos[i];

  std::vector<float> rope_cos, rope_sin;
  compute_axial_rope_2d(gh, gw, hd, cfg_.rope_theta, &rope_cos, &rope_sin);

  std::vector<float> xn(x.size());
  std::vector<float> qkv(static_cast<size_t>(n) * hidden * 3);
  std::vector<float> q(static_cast<size_t>(nh) * n * hd);
  std::vector<float> k(static_cast<size_t>(nh) * n * hd);
  std::vector<float> v(static_cast<size_t>(nh) * n * hd);
  std::vector<float> scores(static_cast<size_t>(n) * n);
  std::vector<float> out_h(static_cast<size_t>(nh) * n * hd);
  std::vector<float> merged_attn(x.size());
  std::vector<float> proj_out(x.size());
  std::vector<float> mlp_h(static_cast<size_t>(n) * inter);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  for (const Block& blk : blocks_) {
    layernorm_f32(x.data(), blk.norm1_w.data(), blk.norm1_b.data(), n, hidden, 1e-6f, xn.data());
    linear_gemm(xn.data(), blk.qkv_w.data(), blk.qkv_b.data(), n, hidden, hidden * 3, qkv.data());
    for (int i = 0; i < n; ++i) {
      const float* src = qkv.data() + static_cast<size_t>(i) * hidden * 3;
      const float* rc = rope_cos.data() + static_cast<size_t>(i) * hd;
      const float* rs = rope_sin.data() + static_cast<size_t>(i) * hd;
      for (int hh = 0; hh < nh; ++hh) {
        const size_t dst = (static_cast<size_t>(hh) * n + i) * hd;
        std::memcpy(q.data() + dst, src + hh * hd, hd * sizeof(float));
        std::memcpy(k.data() + dst, src + hidden + hh * hd, hd * sizeof(float));
        std::memcpy(v.data() + dst, src + hidden * 2 + hh * hd, hd * sizeof(float));
        apply_axial_rope_vec(q.data() + dst, rc, rs, hd);
        apply_axial_rope_vec(k.data() + dst, rc, rs, hd);
      }
    }
    for (int hh = 0; hh < nh; ++hh) {
      const float* qh = q.data() + static_cast<size_t>(hh) * n * hd;
      const float* kh = k.data() + static_cast<size_t>(hh) * n * hd;
      const float* vh = v.data() + static_cast<size_t>(hh) * n * hd;
      float* oh = out_h.data() + static_cast<size_t>(hh) * n * hd;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  n, n, hd, scale, qh, hd, kh, hd, 0.0f, scores.data(), n);
      for (int r = 0; r < n; ++r) {
        float* row = scores.data() + static_cast<size_t>(r) * n;
        float mx = row[0];
        for (int j = 1; j < n; ++j) if (row[j] > mx) mx = row[j];
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
          row[j] = std::exp(row[j] - mx);
          sum += row[j];
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < n; ++j) row[j] *= inv;
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  n, hd, n, 1.0f, scores.data(), n, vh, hd, 0.0f, oh, hd);
    }
    for (int i = 0; i < n; ++i) {
      for (int hh = 0; hh < nh; ++hh) {
        std::memcpy(merged_attn.data() + static_cast<size_t>(i) * hidden + hh * hd,
                    out_h.data() + (static_cast<size_t>(hh) * n + i) * hd,
                    hd * sizeof(float));
      }
    }
    linear_gemm(merged_attn.data(), blk.proj_w.data(), blk.proj_b.data(),
                n, hidden, hidden, proj_out.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

    layernorm_f32(x.data(), blk.norm2_w.data(), blk.norm2_b.data(), n, hidden, 1e-6f, xn.data());
    linear_gemm(xn.data(), blk.fc1_w.data(), blk.fc1_b.data(), n, hidden, inter, mlp_h.data());
    gelu_tanh(mlp_h.data(), mlp_h.size());
    linear_gemm(mlp_h.data(), blk.fc2_w.data(), blk.fc2_b.data(), n, inter, hidden, proj_out.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
  }

  // Spatial m x m patch merger with exact GELU.
  layernorm_f32(x.data(), merger_norm_w_.data(), merger_norm_b_.data(),
                n, hidden, 1e-6f, xn.data());
  const int m = cfg_.spatial_merge_size;
  const int mh = prep.merged_h, mw = prep.merged_w;
  const int mn = prep.merged_tokens;
  const int mdim = hidden * m * m;
  std::vector<float> merged(static_cast<size_t>(mn) * mdim);
  for (int i = 0; i < mh; ++i) {
    for (int j = 0; j < mw; ++j) {
      float* dst = merged.data() + static_cast<size_t>(i * mw + j) * mdim;
      size_t off = 0;
      for (int di = 0; di < m; ++di) {
        for (int dj = 0; dj < m; ++dj) {
          const int src = (i * m + di) * gw + (j * m + dj);
          std::memcpy(dst + off, xn.data() + static_cast<size_t>(src) * hidden,
                      hidden * sizeof(float));
          off += static_cast<size_t>(hidden);
        }
      }
    }
  }
  std::vector<float> h1(static_cast<size_t>(mn) * mdim);
  linear_gemm(merged.data(), merger_fc1_w_.data(), merger_fc1_b_.data(), mn, mdim, mdim, h1.data());
  gelu_exact(h1.data(), h1.size());
  out->embeds.resize(static_cast<size_t>(mn) * cfg_.out_hidden_size);
  linear_gemm(h1.data(), merger_fc2_w_.data(), merger_fc2_b_.data(),
              mn, mdim, cfg_.out_hidden_size, out->embeds.data());
  out->grid_h = gh;
  out->grid_w = gw;
  out->merged_h = mh;
  out->merged_w = mw;
  out->merged_tokens = mn;
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[botdev-port] vision encoded %dx%d -> %dx%d (%d img toks) in %.1f ms\n",
               img.width, img.height, prep.width, prep.height, mn, ms);
  return true;
}

bool VisionEncoder::encode_file(const std::string& path, VisionEncoded* out, std::string* error) {
  DecodedImage img;
  if (!decode_image_file(path, &img, error)) return false;
  return encode_image(img, out, error);
}

bool VisionEncoder::encode_url(const std::string& url, VisionEncoded* out, std::string* error) {
  DecodedImage img;
  if (!decode_image_url(url, &img, error)) return false;
  return encode_image(img, out, error);
}

}  // namespace botdev
