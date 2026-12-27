// Qwen4 model config (config.json). Values follow the MLX checkpoint shipped by bot.dev.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace botdev {

struct Qwen4Config {
  std::string model_type;
  std::string architectures;

  int64_t hidden_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;
  int64_t vocab_size = 0;
  int64_t moe_intermediate_size = 0;
  int64_t shared_expert_intermediate_size = 0;
  int64_t num_experts = 0;
  int64_t num_experts_per_tok = 0;
  int64_t max_position_embeddings = 0;

  // Qwen4 specifics
  int64_t linear_conv_kernel_dim = 0;
  int64_t linear_num_key_heads = 0;
  int64_t linear_num_value_heads = 0;
  int64_t linear_key_head_dim = 0;
  int64_t linear_value_head_dim = 0;
  int64_t hc_count = 0;      // hyper-connection count (mHC)
  int64_t hc_lowrank = 0;
  int64_t ple_embed_dim = 0;
  int64_t ngram_size = 0;
  int64_t ngram_vocab_size_base = 0;
  int64_t indexer_n_heads = 0;
  int64_t indexer_head_dim = 0;
  int64_t indexer_budget = 0;
  int64_t indexer_compress_ratio = 0;
  int64_t indexer_kv_heads = 0;
  int64_t heads_per_ngram = 0;
  int64_t ple_conv_kernel_size = 4;
  int64_t ngram_seed = 1234;
  std::string output_gate_type = "sigmoid";
  std::vector<int64_t> ple_layer_ids;  // one-based layer ids
  int64_t full_attention_interval = 0;
  int64_t mtp_num_hidden_layers = 0;
  bool mtp_hybrid = false;

  double rms_norm_eps = 0.0;
  double rope_theta = 0.0;
  double partial_rotary_factor = 0.0;
  std::vector<int64_t> mrope_section;
  bool mrope_interleaved = false;

  std::vector<std::string> layer_types;  // "linear_attention" | "full_attention" | ...
  std::vector<int64_t> eos_token_id;
  int64_t bos_token_id = -1;
  int64_t pad_token_id = -1;
  bool tie_word_embeddings = false;
  bool has_vision = false;
  int64_t vision_start_token_id = 248053;
  int64_t vision_end_token_id = 248054;
  int64_t image_token_id = 248056;
  struct VisionParams {
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int depth = 27;
    int num_heads = 16;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int in_channels = 3;
    int spatial_merge_size = 2;
    int out_hidden_size = 2048;
    int num_position_embeddings = 2304;
    float rope_theta = 10000.0f;
  } vision;

  // Reads <dir>/config.json. Returns false only if the file is missing or invalid.
  bool load(const std::string& model_dir, std::string* error = nullptr);
};

}  // namespace botdev
