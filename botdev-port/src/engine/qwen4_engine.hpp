// Qwen4-MoE (Qwen4-35B-A3B MLX) engine, CPU reference path.
// Architecture mirrors the open mlx-lm qwen4_exp reference: hyper-connection
// streams (mHC), GatedDeltaNet (GDN), QSA indexer (dense under 2048 tokens),
// grouped-query attention, 256-expert MoE (top-8), shared expert, n-gram PLE.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace botdev {

struct Qwen4Config;

class Qwen4Engine {
 public:
  Qwen4Engine();
  ~Qwen4Engine();
  Qwen4Engine(const Qwen4Engine&) = delete;
  Qwen4Engine& operator=(const Qwen4Engine&) = delete;

  bool load(const std::string& model_dir, std::string* error = nullptr);
  void reset();
  // KV-cache capacity for the Metal path; call before set_metal(true).
  void set_ctx(int ctx_size);
  // Enables the Metal path: the whole token forward runs on the GPU in one
  // command buffer per token (taken on first use or at this call).
  bool set_metal(bool enabled, std::string* error = nullptr);
  // Enables capture of MTP cache/state during forward (needed for --mtp-draft).
  void set_mtp_cache(bool enabled);
  // Forces dense attention even above 2048 tokens (disables QSA sparse selection).
  void set_no_qsa(bool enabled);
  bool no_qsa() const;
  // Sets KV quantization mode: "" (f16, default) or "tq4" (TurboQuant 4-bit).
  void set_kv_quant(const std::string& mode);
  std::string kv_quant() const;
  // SSD prefix cache: export/import a pool slot's GPU state (bytes).
  std::vector<uint8_t> export_slot_state(int slot);
  int import_slot_state(int slot, const std::vector<uint8_t>& data);

  // Runs one token at position `pos` (0-based) and returns the logits.
  const std::vector<float>& forward_token(uint32_t token, int pos);
  std::vector<float> mtp_forward();
  // Batched forward (GPU path, 1..4 tokens): returns logits per token (all_logits)
  // or only the last token's logits in out.back().
  std::vector<std::vector<float>> forward_tokens(const std::vector<uint32_t>& tokens, int pos,
                                                 bool all_logits, bool compute_logits = true);
  // Speculative greedy decode (GPU path): prefill prompt and then run verify
  // rounds with MTP drafts up to `depth` (1..4).
  bool spec_prefill(const std::vector<uint32_t>& prompt);
  std::vector<uint32_t> spec_step(int depth);
  void set_spec_depth(int depth);
  bool has_mtp() const;
  void set_mtp_track_slot(int slot);
  int mtp_tracked_slot() const;
  std::vector<uint32_t> slot_spec_step(int slot, const std::vector<float>& cur_logits, int depth,
                                       std::vector<float>& out_next_logits);
  // Continuous batch pool (GPU path): up to 64 independent lazy sequence slots.
  void set_pool_slots(int slots);
  int batch_slots() const;
  int slot_context() const;
  int slot_position(int slot) const;
  void slot_reset(int slot);
  void release_idle_slots();
  std::vector<float> slot_prefill(int slot, const std::vector<uint32_t>& tokens,
                                  bool need_logits = true, bool* ok_out = nullptr);
  std::vector<std::vector<float>> slot_step(const std::vector<int>& slots,
                                            const std::vector<uint32_t>& tokens);
  // Multimodal prefill: 3D interleaved mRoPE positions + optional per-token embedding overrides.
  void set_rope_delta(int delta);
  void set_slot_rope_delta(int slot, int delta);
  std::vector<float> forward_multimodal(const std::vector<uint32_t>& tokens,
                                        const std::vector<std::array<int, 3>>& pos3d,
                                        const std::vector<const float*>& embed_overrides,
                                        int kv_pos);
  std::vector<float> slot_prefill_multimodal(int slot, const std::vector<uint32_t>& tokens,
                                             const std::vector<std::array<int, 3>>& pos3d,
                                             const std::vector<const float*>& embed_overrides,
                                             bool need_logits = true, bool* ok_out = nullptr);

  const std::vector<float>& logits() const;
  int vocab_size() const;
  int layer_count() const;
  const Qwen4Config& config() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace botdev
