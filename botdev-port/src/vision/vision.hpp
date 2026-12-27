// Qwen4-VL vision encoder (lazy safetensors loader + Accelerate GEMM + ImageIO decode).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "model/config.hpp"

namespace botdev {

struct DecodedImage {
  std::vector<uint8_t> rgb;  // [height * width * 3] interleaved RGB8
  int height = 0;
  int width = 0;
};

struct PreprocessedImage {
  std::vector<float> rgb;  // normalized [height * width * 3]
  int height = 0;
  int width = 0;
  int grid_h = 0;
  int grid_w = 0;
  int merged_h = 0;
  int merged_w = 0;
  int merged_tokens = 0;
};

struct VisionEncoded {
  std::vector<float> embeds;  // [merged_tokens * out_hidden_size]
  int grid_h = 0;
  int grid_w = 0;
  int merged_h = 0;
  int merged_w = 0;
  int merged_tokens = 0;
};

bool decode_base64(const std::string& input, std::vector<uint8_t>* out, std::string* error = nullptr);
bool decode_image_bytes(const uint8_t* data, size_t len, DecodedImage* out, std::string* error = nullptr);
bool decode_image_file(const std::string& path, DecodedImage* out, std::string* error = nullptr);
bool decode_image_url(const std::string& url, DecodedImage* out, std::string* error = nullptr);

bool smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int* out_h, int* out_w, std::string* error = nullptr);
bool preprocess_rgb8(const DecodedImage& img, const Qwen4Config::VisionParams& cfg,
                     int min_pixels, int max_pixels, PreprocessedImage* out,
                     std::string* error = nullptr);

void compute_axial_rope_2d(int gh, int gw, int head_dim, float rope_theta,
                           std::vector<float>* cos_out, std::vector<float>* sin_out);
void apply_axial_rope_vec(float* x, const float* cos_p, const float* sin_p, int head_dim);

class VisionEncoder {
 public:
  VisionEncoder();
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  void configure(const std::string& model_dir, const Qwen4Config::VisionParams& cfg);
  bool loaded() const;
  bool ensure_loaded(std::string* error = nullptr);
  void release();

  bool encode_image(const DecodedImage& img, VisionEncoded* out, std::string* error = nullptr);
  bool encode_file(const std::string& path, VisionEncoded* out, std::string* error = nullptr);
  bool encode_url(const std::string& url, VisionEncoded* out, std::string* error = nullptr);

 private:
  struct Block {
    std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b;
    std::vector<float> qkv_w, qkv_b, proj_w, proj_b;
    std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
  };
  bool is_loaded_ = false;
  bool patch_mlx_layout_ = true;  // true: [O, T, H, W, C], false: [O, C, T, H, W]
  std::string model_dir_;
  Qwen4Config::VisionParams cfg_;
  std::vector<float> patch_w_, patch_b_, pos_embed_;
  std::vector<Block> blocks_;
  std::vector<float> merger_norm_w_, merger_norm_b_;
  std::vector<float> merger_fc1_w_, merger_fc1_b_;
  std::vector<float> merger_fc2_w_, merger_fc2_b_;
};

}  // namespace botdev
