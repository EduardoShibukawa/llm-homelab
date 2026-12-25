// Metal compute kernels for the Qwen4 engine. MSL source is compiled at runtime.
// Modes:
//  - one-shot helpers (affine_matvec, bf16_matvec, rmsnorm) for tests;
//  - batched encoding: begin() opens a command buffer, enc_* appends dispatches,
//    end() commits and waits; activations stay in shared device buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/quant.hpp"

namespace botdev {

struct ShardView {
  const uint8_t* base = nullptr;
  size_t length = 0;
};

class MetalOps {
 public:
  MetalOps();
  ~MetalOps();
  MetalOps(const MetalOps&) = delete;
  MetalOps& operator=(const MetalOps&) = delete;

  bool init(const std::vector<ShardView>& shards, std::string* error = nullptr);
  bool ok() const;

  // One-shot helpers (y[rows] = W * x; grouped RMSNorm).
  bool affine_matvec(int w_shard, uint64_t w_off_bytes, int s_shard, uint64_t s_off_bytes,
                     int b_shard, uint64_t b_off_bytes, int rows, int in_dim, int words,
                     int groups, int bits, int group, const float* x, float* y);
  bool bf16_matvec(int w_shard, uint64_t w_off_bytes, int rows, int in_dim, const float* x,
                   float* y);
  bool rmsnorm(const float* x, const float* w, int n, int group, float eps, float* out);

  // Buffers (shared storage; contents visible to CPU and GPU).
  void* new_buffer(size_t bytes);
  void free_buffer(void* buf);
  void write_buffer(void* buf, const void* src, size_t offset_bytes, size_t bytes);
  void read_buffer(void* buf, void* dst, size_t offset_bytes, size_t bytes);
  void copy_buffer(void* dst, const void* src, size_t bytes);

  // Batched encoding: one command buffer per token/turn.
  bool begin();
  bool end();
  bool aborted() const;

  bool enc_affine(int w_shard, uint64_t w_off, int s_shard, uint64_t s_off, int b_shard,
                  uint64_t b_off, int rows, int in_dim, int words, int groups, int bits,
                  int group, void* x, void* y, size_t x_off = 0, size_t y_off = 0);
  bool enc_bf16(int w_shard, uint64_t w_off, int rows, int in_dim, void* x, void* y);
  bool enc_affine_batch(int w_shard, uint64_t w_off, int s_shard, uint64_t s_off, int b_shard,
                        uint64_t b_off, int rows, int in_dim, int words, int groups, int bits,
                        int group, void* const* x, void* const* y, int T);
  bool enc_bf16_batch(int w_shard, uint64_t w_off, int rows, int in_dim, void* const* x,
                      void* const* y, int T);
  bool enc_copy_f32(void* dst, const void* src, int n);
  bool enc_add_bcast4(void* h, void* e, int d, int hc);
  bool enc_rmsnorm(void* x, void* w, int has_w, int n, int group, float eps, void* out,
                   void* inj_y = nullptr, void* inj_w = nullptr, int has_inject = 0);
  bool enc_silu_mul(void* gate, void* up, int n, void* out);
  bool enc_silu_scale(void* in, int n, float scale, void* out);
  bool enc_hc_mix(void* up, void* normed, int d, int hc, void* out);
  bool enc_hc_inject(void* down, int lowrank, int hc, void* out);
  // Fused: hc_mix + hc_inject in one dispatch (saves one kernel launch per block).
  bool enc_hc_combine(void* down, void* up, void* normed, int d, int hc, int lowrank,
                      int has_inject, void* x, void* inject, void* inject_raw = nullptr);
  bool enc_inject_add(void* h, void* y, void* inject, int d, int hc);
  // Fused: 3 independent affine GEMVs sharing the same input x.
  bool enc_affine_fused3(const AffineWeight& a, const AffineWeight& b, const AffineWeight& c,
                         void* x, void* ya, void* yb, void* yc);
  bool enc_gdn_conv(void* qkv, void* state, void* conv_w, int conv_dim, int k, void* out);
  bool enc_gdn_norm_qk(void* conv_out, int nk, int dk, float inv_scale, float rms_eps,
                       void* q_out, void* k_out);
  bool enc_gdn_gates(void* a, void* b, void* a_log, void* dt_bias, int nv, void* g_out,
                     void* beta_out);
  bool enc_gdn_step(void* q, void* k, void* v, void* g, void* beta, void* state,
                    int nk, int nv, int dk, int dv, void* y_out);
  bool enc_gdn_out_norm(void* y, void* z, void* norm_w, int nv, int dv, float eps,
                        void* out);
  bool enc_attn_q_prep(void* qg, void* q_norm, int n_heads, int head_dim, int rotary_dims,
                       int pos, double rope_theta, float rms_eps, void* q_out,
                       void* gate_out, int pos_h = -1, int pos_w = -1, int mrope = 0);
  bool enc_attn_k_prep(void* kraw, void* vraw, void* k_norm, int n_kv, int head_dim,
                       int rotary_dims, int pos, double rope_theta, float rms_eps,
                       void* kcache, void* vcache, int rope_t = -1, int rope_h = -1,
                       int rope_w = -1, int mrope = 0);
  bool enc_attn_decode(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                       int n_kv, int head_dim, int seq, float scale, void* scratch,
                       int scratch_stride, void* out);
  bool enc_attn_decode_masked(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                              int n_kv, int head_dim, int seq, float scale, void* scratch,
                              int scratch_stride, void* out, void* mask);
  bool enc_attn_k_prep_tq4(void* kraw, void* vraw, void* k_norm, int n_kv, int head_dim,
                           int rotary_dims, int pos, double rope_theta, float rms_eps,
                           void* kcache, void* vcache, int rope_t = -1, int rope_h = -1,
                           int rope_w = -1, int mrope = 0);
  bool enc_attn_decode_tq4(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                           int n_kv, int head_dim, int seq, float scale, void* scratch,
                           int scratch_stride, void* out);
  bool enc_attn_decode_masked_tq4(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                                  int n_kv, int head_dim, int seq, float scale, void* scratch,
                                  int scratch_stride, void* out, void* mask);
  bool enc_attn_decode_sparse(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                              int n_kv, int head_dim, float scale, void* scratch,
                              int scratch_stride, void* out, void* idx_list, void* idx_cnt);
  bool enc_attn_decode_sparse_tq4(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                                  int n_kv, int head_dim, float scale, void* scratch,
                                  int scratch_stride, void* out, void* idx_list, void* idx_cnt);
  bool enc_qsa_q_prep(void* qk, void* qnorm_w, void* qout, int n_heads, int hd, int rd,
                      int pos, double rope_theta, float eps, int pos_h = -1, int pos_w = -1,
                      int mrope = 0);
  bool enc_qsa_k_update(void* qk, void* ring, void* knorm_w, void* blocks, int hd, int rd,
                        int pos, double rope_theta, float eps, int rope_t = -1, int rope_h = -1,
                        int rope_w = -1, int mrope = 0);
  bool enc_qsa_score(void* q, void* blocks, void* scores, int n_heads, int hd, int n_blocks,
                     float scale);
  bool enc_qsa_select(void* scores, void* mask, int n_blocks, int k, int pos);
  bool enc_qsa_select_list(void* scores, void* out_idx, void* out_cnt, int n_blocks, int k,
                           int pos);
  bool enc_affine_expert(int w_shard, uint64_t w_off, int s_shard, uint64_t s_off,
                         int b_shard, uint64_t b_off, int slots, int rows, int in_dim,
                         int words, int groups, int bits, int group, int x_slot_stride,
                         void* ids, void* x, void* y);
  bool enc_moe_top8(void* logits, int experts, int topk, void* ids, void* weights);
  bool enc_moe_reduce(void* tmp, void* weights, void* shared_out, void* shared_gate,
                      int d, int topk, void* out);
  bool enc_ple_gate(void* key, void* query, int d, int hc, void* out);
  bool enc_ple_apply_conv(void* pgate, void* value, void* state, void* conv_w, int d,
                          int hc, int k, int dilation, void* h, void* gated_out);

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace botdev
