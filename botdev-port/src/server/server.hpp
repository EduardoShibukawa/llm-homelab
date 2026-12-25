// OpenAI/Anthropic-compatible HTTP server for the Qwen4 engine (M4).
#pragma once

#include <string>

namespace botdev {

struct ServerConfig {
  std::string model_dir;
  std::string prefix_cache_dir;
  std::string dflash2_dir;
  std::string kv_quant;  // "" (auto/f32) or "tq4"
  std::string host = "127.0.0.1";
  int port = 8099;
  int ctx_size = 4096;
  int max_concurrent = 64;
  int batch_slots = 4;
  std::string model_name = "Qwen4-35B-A3B";
  std::string engine_name = "botdev-port";
  bool use_metal = true;
  bool dspark = true;
  bool enable_vision = true;
};

// Runs the blocking server loop. Returns 0 after a clean stop request.
int serve(const ServerConfig& cfg, std::string* error = nullptr);

}  // namespace botdev
