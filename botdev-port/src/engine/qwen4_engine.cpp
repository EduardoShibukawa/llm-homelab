#include "engine/qwen4_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <unordered_set>

#include "engine/metal_ops.hpp"
#include "engine/quant.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "util/json.hpp"

namespace botdev {
namespace {

constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kMix1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kMix2 = 0x94D049BB133111EBULL;
constexpr int64_t kPrime1 = 10007;

uint64_t splitmix64(uint64_t v) {
  v += kGamma;
  v = (v ^ (v >> 30)) * kMix1;
  v = (v ^ (v >> 27)) * kMix2;
  return v ^ (v >> 31);
}

struct HcWeights {
  std::vector<float> norm;
  AffineWeight down, up;
  AffineWeight inject;  // separate block_inject_weight (MTP layers)
  bool use_combine = false;
  bool separate_inject = false;
  int lowrank = 0, hc = 0, d = 0;
};

struct AttnWeights {
  AffineWeight q, k, v, o;
  std::vector<float> q_norm, k_norm;
  bool has_indexer = false;
  AffineWeight indexer_qk;
  std::vector<float> indexer_qnorm, indexer_knorm;
};

struct LinearWeights {
  AffineWeight in_qkv, in_z, in_b, in_a, out;
  std::vector<float> conv;    // [conv_dim * 4]
  std::vector<float> a_log;   // [n_v]
  std::vector<float> dt_bias; // [n_v]
  std::vector<float> norm;    // [dv]
};

struct MoeWeights {
  const uint16_t* gate = nullptr;  // [experts, d] bf16
  int gate_shard = -1;
  uint64_t gate_off = 0;
  std::vector<AffineWeight> sw_gate, sw_up, sw_down;
  AffineWeight sh_gate, sh_up, sh_down, sh_scalar;
};

struct MtpWeights {
  // Norms (BF16 -> f32).
  std::vector<float> pre_fc_norm_embedding, pre_fc_norm_hidden;
  AffineWeight fc_embedding, fc_hidden;
  HcWeights hc;          // hyper_connection_mixer
  // One transformer layer (full attention + MoE), same shape as a main layer.
  HcWeights attn_hc, mlp_hc;
  AttnWeights attn;
  MoeWeights moe;
  bool has_indexer = false;
  // indexer (full attention layers only)
  AffineWeight indexer_qk;
  std::vector<float> indexer_qnorm, indexer_knorm;
};

struct PleWeights {
  AffineWeight key_proj, value_proj;
  std::vector<float> norm_key, norm_query, norm_conv, conv;
  std::vector<AffineWeight> ngram;
  std::vector<int64_t> sizes;
  int64_t mults[3] = {0, 0, 0};
  int ngram_heads = 0, head_dim = 0;
  int64_t prev1 = 0, prev2 = 0;
  std::vector<float> conv_state;  // [9 * hc_dim]
};

struct Layer {
  bool linear = false;
  bool has_ple = false;
  HcWeights attn_hc, mlp_hc;
  LinearWeights lin;
  AttnWeights attn;
  MoeWeights moe;
  PleWeights ple;
  // caches
  std::vector<float> conv_state;  // [3 * conv_dim]
  std::vector<float> ssm;         // [n_v * dv * dk]
  std::vector<float> kcache, vcache;  // [pos+1][kv_heads*head_dim]
};

struct GpuLayerState {
  void* conv_w = nullptr;
  void* a_log = nullptr;
  void* dt_bias = nullptr;
  void* lin_norm = nullptr;
  void* qnorm = nullptr;
  void* knorm = nullptr;
  void* ple_keynorm = nullptr;
  void* ple_qnorm = nullptr;
  void* ple_conv = nullptr;
  // QSA indexer state (full-attention layers only).
  void* idx_ring = nullptr;   // 4 * idx_hd
  void* idx_blocks = nullptr; // (ctx/4+1) * idx_hd
  void* idx_qnorm = nullptr, *idx_knorm = nullptr;
  // runtime state
  void* conv_state = nullptr;
  void* ssm = nullptr;
  void* kcache = nullptr;
  void* vcache = nullptr;
  void* ple_state = nullptr;
};

struct GpuBatchSlot {
  void *h = nullptr, *normed = nullptr, *down = nullptr, *t = nullptr, *up = nullptr;
  void *x = nullptr, *y = nullptr, *inject = nullptr;
  void *qg = nullptr, *kraw = nullptr, *vraw = nullptr, *q = nullptr, *gate = nullptr,
       *o = nullptr;
  void *qkv = nullptr, *z = nullptr, *b = nullptr, *a = nullptr, *conv_out = nullptr;
  void *qn = nullptr, *kn = nullptr, *gg = nullptr, *beta = nullptr, *y2 = nullptr;
  void *moe_logits = nullptr, *moe_ids = nullptr, *moe_w = nullptr, *moe_hg = nullptr,
       *moe_hu = nullptr, *moe_tmp = nullptr, *sh_out = nullptr, *sh_gate = nullptr;
  void *ple_emb = nullptr, *ple_klin = nullptr, *ple_key = nullptr, *ple_value = nullptr,
       *ple_query = nullptr, *ple_pgate = nullptr, *ple_gated = nullptr;
  // QSA indexer scratch.
  void *idx_qk = nullptr, *idx_q = nullptr, *idx_scores = nullptr;
  void *idx_list = nullptr, *idx_cnt = nullptr;
  void *mixed = nullptr, *logits_dev = nullptr;
};

// One independent sequence-state set for the continuous batch pool
// (KV cache of the full-attention layers, GDN conv/ssm and PLE state).
struct GpuStateSet {
  int ctx = 0;
  int kv_cap = 0;
  bool state_alloc = false;
  std::vector<GpuLayerState> layers;
  std::vector<int64_t> ple_prev1, ple_prev2;
};

struct GpuState {
  bool ready = false;
  int ctx = 0;
  int main_kv_cap = 0;
  int mtp_kv_cap = 0;
  std::unordered_set<void*> owned;
  std::vector<GpuLayerState> layers;
  std::vector<GpuBatchSlot> slots;
  std::vector<GpuStateSet> pool;
  // MTP GPU path.
  void *mtp_h = nullptr, *mtp_normed = nullptr, *mtp_ne = nullptr, *mtp_fce = nullptr;
  void *mtp_x = nullptr, *mtp_y = nullptr, *mtp_inject = nullptr, *mtp_down = nullptr;
  void *mtp_t = nullptr, *mtp_up = nullptr, *mtp_injraw = nullptr;
  void *mtp_qg = nullptr, *mtp_kraw = nullptr, *mtp_vraw = nullptr, *mtp_q = nullptr,
       *mtp_gate = nullptr, *mtp_o = nullptr, *mtp_kcache = nullptr, *mtp_vcache = nullptr;
  void *mtp_emb = nullptr, *mtp_norm_embed = nullptr, *mtp_norm_hidden = nullptr;
  void *mtp_idx_qk = nullptr, *mtp_idx_q = nullptr, *mtp_idx_scores = nullptr,
       *mtp_idx_list = nullptr, *mtp_idx_cnt = nullptr, *mtp_idx_ring = nullptr,
       *mtp_idx_blocks = nullptr;
  void *mtp_idx_qnorm = nullptr, *mtp_idx_knorm = nullptr;
  void *mtp_qnorm = nullptr, *mtp_knorm = nullptr, *mtp_attn_norm = nullptr,
       *mtp_mlp_norm = nullptr, *mtp_final_norm = nullptr;
  // State snapshots for speculative verify rollback.
  std::vector<void*> snap_conv, snap_ssm, snap_ple;
  bool snap_valid = false;
  void *h = nullptr, *normed = nullptr, *down = nullptr, *t = nullptr, *up = nullptr;
  void *x = nullptr, *y = nullptr, *inject = nullptr;
  void *qg = nullptr, *kraw = nullptr, *vraw = nullptr, *q = nullptr, *gate = nullptr,
       *o = nullptr;
  void *qkv = nullptr, *z = nullptr, *b = nullptr, *a = nullptr, *conv_out = nullptr;
  void *qn = nullptr, *kn = nullptr, *gg = nullptr, *beta = nullptr, *y2 = nullptr;
  void *moe_logits = nullptr, *moe_ids = nullptr, *moe_w = nullptr, *moe_hg = nullptr,
       *moe_hu = nullptr, *moe_tmp = nullptr, *sh_out = nullptr, *sh_gate = nullptr;
  void *ple_emb = nullptr, *ple_klin = nullptr, *ple_key = nullptr, *ple_value = nullptr,
       *ple_query = nullptr, *ple_pgate = nullptr, *ple_gated = nullptr;
  void *mixed = nullptr, *logits_dev = nullptr, *attn_scratch = nullptr;
  // QSA indexer scratch (single sequence).
  void *idx_qk = nullptr, *idx_q = nullptr, *idx_scores = nullptr;
  void *idx_list = nullptr, *idx_cnt = nullptr;
  int attn_scratch_stride = 0;
  void* final_norm = nullptr;
};

}  // namespace

struct Qwen4Engine::Impl {
  Qwen4Config cfg;
  std::vector<SafetensorsFile> files;
  TensorMap tm;
  std::vector<Layer> layers;
  HcWeights final_hc;
  AffineWeight embed, lm_head;
  std::vector<float> logits;
  std::vector<float> d_buf;

  int d = 0, hc = 0, hc_dim = 0, lowrank = 0, vocab = 0, eos = 0;
  int n_heads = 0, n_kv = 0, head_dim = 0, kv_dim = 0;
  int idx_nh = 0, idx_nkv = 0, idx_hd = 0, idx_budget = 0, idx_ratio = 0, idx_rd = 0;
  int nk = 0, nv = 0, dk = 0, dv = 0, key_dim = 0, value_dim = 0, conv_dim = 0;
  float eps = 1e-6f;
  double rope_theta = 1e7;

  std::unique_ptr<MetalOps> metal;
  bool use_metal = false;
  long gpu_ops = 0, cpu_ops = 0;
  int ctx_size = 4096;
  int pool_slots = 4;
  std::vector<int> slot_pos;
  std::vector<int> slot_rope_delta;
  int main_rope_delta = 0;
  GpuState gs;
  std::vector<float> gpu_emb;
  MtpWeights mtp;
  bool has_mtp = false;
  bool mtp_cache_active = false;
  bool no_qsa = false;
  std::string kv_quant;
  std::vector<float> last_h; // hc streams (hc_dim) after last forward (CPU path)
  uint32_t last_token = 0;
  int last_pos = -1;
  // MTP KV cache (populated during main forward).
  std::vector<float> mtp_kcache, mtp_vcache;
  // Speculative decode state (GPU).
  int spec_depth = 2;
  int spec_pos = 0;
  uint32_t spec_last_token = 0;
  std::vector<float> spec_logits, spec_mtp_logits;
  int mtp_track_slot = -1;
  std::vector<float> slot_mtp_logits;
  std::vector<std::pair<int64_t, int64_t>> snap_ple_prev;
  long spec_drafted = 0, spec_accepted = 0;

  void set_mtp_cache(bool enabled) { mtp_cache_active = enabled; }
  void set_no_qsa(bool enabled) { no_qsa = enabled; }
  bool no_qsa_val() const { return no_qsa; }
  void set_kv_quant(const std::string& m) {
    if (m == kv_quant) return;
    kv_quant = m;
    if (gs.ready) free_gpu();
  }
  std::string kv_quant_val() const { return kv_quant; }
  bool use_tq4() const {
    const char* env = std::getenv("BOTDEV_KV_QUANT");
    const std::string m = !kv_quant.empty() ? kv_quant : (env ? env : "");
    if (m == "tq4" || m == "TQ4" || m == "tq4-h32" || m == "TQ4-H32") return true;
    if (m == "f32" || m == "fp32" || m == "bf16" || m == "f16" || m == "off" || m == "0")
      return false;
    return ctx_size > 65536;
  }
  size_t kv_token_bytes() const {
    return use_tq4() ? static_cast<size_t>(kv_dim / 32) * 20
                     : static_cast<size_t>(kv_dim) * sizeof(float);
  }

  void set_pool_slots(int n) {
    n = n < 1 ? 1 : (n > 64 ? 64 : n);
    if (n == pool_slots) return;
    pool_slots = n;
    if (gs.ready) free_gpu();
  }

  void* own_alloc(size_t bytes) {
    if (!metal) return nullptr;
    void* b = metal->new_buffer(bytes);
    if (b) gs.owned.insert(b);
    return b;
  }
  void* own_allocf(size_t floats) { return own_alloc(floats * sizeof(float)); }
  void own_free(void*& p) {
    if (p && metal) {
      metal->free_buffer(p);
      gs.owned.erase(p);
    }
    p = nullptr;
  }

  bool ensure_attn_scratch(int needed_tokens) {
    if (!no_qsa || needed_tokens <= gs.attn_scratch_stride) return true;
    int ns = gs.attn_scratch_stride > 0 ? gs.attn_scratch_stride : (idx_budget + 16);
    while (ns < needed_tokens) ns *= 2;
    void* nb = own_allocf(static_cast<size_t>(n_heads) * ns);
    if (!nb) return false;
    own_free(gs.attn_scratch);
    gs.attn_scratch = nb;
    gs.attn_scratch_stride = ns;
    return true;
  }

  bool ensure_kv_cap(std::vector<GpuLayerState>& lyr, int* cur_cap, int needed_tokens,
                     int max_ctx) {
    if (needed_tokens <= *cur_cap) return true;
    if (needed_tokens > max_ctx) return false;
    int new_cap = (*cur_cap > 0) ? *cur_cap : std::min(max_ctx, 4096);
    while (new_cap < needed_tokens) {
      const int doubled = (new_cap > max_ctx / 2) ? max_ctx : (new_cap * 2);
      new_cap = doubled;
    }
    const size_t kv_tok_bytes = kv_token_bytes();
    const int old_cap = *cur_cap;
    const size_t old_kv_bytes = static_cast<size_t>(old_cap) * kv_tok_bytes;
    const size_t new_kv_bytes = static_cast<size_t>(new_cap) * kv_tok_bytes;
    const size_t old_blk_bytes = static_cast<size_t>(old_cap / idx_ratio + 2) * idx_hd * sizeof(float);
    const size_t new_blk_bytes = static_cast<size_t>(new_cap / idx_ratio + 2) * idx_hd * sizeof(float);
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      if (L.linear) continue;
      GpuLayerState& S = lyr[li];
      void* nk = own_alloc(new_kv_bytes);
      void* nv_b = own_alloc(new_kv_bytes);
      if (!nk || !nv_b) {
        if (nk) own_free(nk);
        if (nv_b) own_free(nv_b);
        return false;
      }
      if (old_cap > 0 && S.kcache) metal->copy_buffer(nk, S.kcache, old_kv_bytes);
      if (old_cap > 0 && S.vcache) metal->copy_buffer(nv_b, S.vcache, old_kv_bytes);
      own_free(S.kcache);
      own_free(S.vcache);
      S.kcache = nk;
      S.vcache = nv_b;
      if (L.attn.has_indexer) {
        if (!S.idx_ring) {
          S.idx_ring = own_allocf(static_cast<size_t>(4) * idx_hd);
          if (!S.idx_ring) return false;
        }
        void* nb = own_alloc(new_blk_bytes);
        if (!nb) return false;
        if (old_cap > 0 && S.idx_blocks) metal->copy_buffer(nb, S.idx_blocks, old_blk_bytes);
        own_free(S.idx_blocks);
        S.idx_blocks = nb;
      }
    }
    *cur_cap = new_cap;
    return true;
  }

  bool ensure_mtp_kv_cap(int needed_tokens) {
    if (!has_mtp) return false;
    if (needed_tokens <= gs.mtp_kv_cap) return true;
    if (needed_tokens > gs.ctx) return false;
    int new_cap = (gs.mtp_kv_cap > 0) ? gs.mtp_kv_cap : std::min(gs.ctx, 4096);
    while (new_cap < needed_tokens) {
      new_cap = (new_cap > gs.ctx / 2) ? gs.ctx : (new_cap * 2);
    }
    const size_t kv_tok_bytes = kv_token_bytes();
    const int old_cap = gs.mtp_kv_cap;
    void* nk = own_alloc(static_cast<size_t>(new_cap) * kv_tok_bytes);
    void* nv_b = own_alloc(static_cast<size_t>(new_cap) * kv_tok_bytes);
    if (!nk || !nv_b) {
      if (nk) own_free(nk);
      if (nv_b) own_free(nv_b);
      return false;
    }
    if (old_cap > 0 && gs.mtp_kcache)
      metal->copy_buffer(nk, gs.mtp_kcache, static_cast<size_t>(old_cap) * kv_tok_bytes);
    if (old_cap > 0 && gs.mtp_vcache)
      metal->copy_buffer(nv_b, gs.mtp_vcache, static_cast<size_t>(old_cap) * kv_tok_bytes);
    own_free(gs.mtp_kcache);
    own_free(gs.mtp_vcache);
    gs.mtp_kcache = nk;
    gs.mtp_vcache = nv_b;
    if (mtp.attn.has_indexer) {
      if (!gs.mtp_idx_ring) {
        gs.mtp_idx_ring = own_allocf(static_cast<size_t>(4) * idx_hd);
        if (!gs.mtp_idx_ring) return false;
      }
      const size_t old_blk = static_cast<size_t>(old_cap / idx_ratio + 2) * idx_hd * sizeof(float);
      const size_t new_blk = static_cast<size_t>(new_cap / idx_ratio + 2) * idx_hd * sizeof(float);
      void* nb = own_alloc(new_blk);
      if (!nb) return false;
      if (old_cap > 0 && gs.mtp_idx_blocks) metal->copy_buffer(nb, gs.mtp_idx_blocks, old_blk);
      own_free(gs.mtp_idx_blocks);
      gs.mtp_idx_blocks = nb;
    }
    gs.mtp_kv_cap = new_cap;
    return true;
  }

  bool ensure_slot_state(int s) {
    if (s < 0 || s >= static_cast<int>(gs.pool.size())) return false;
    GpuStateSet& ps = gs.pool[s];
    if (ps.state_alloc) return true;
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = ps.layers[li];
      if (L.linear) {
        S.conv_state = own_allocf(static_cast<size_t>(3) * conv_dim);
        S.ssm = own_allocf(static_cast<size_t>(nv) * dv * dk);
        if (!S.conv_state || !S.ssm) return false;
      }
      if (L.has_ple) {
        const int slen = static_cast<int>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
        S.ple_state = own_allocf(static_cast<size_t>(slen) * hc_dim);
        if (!S.ple_state) return false;
      }
    }
    ps.state_alloc = true;
    return true;
  }

  void release_slot_kv(int s, bool release_all) {
    if (s < 0 || s >= static_cast<int>(gs.pool.size())) return;
    GpuStateSet& ps = gs.pool[s];
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = ps.layers[li];
      if (!L.linear) {
        own_free(S.kcache);
        own_free(S.vcache);
        if (L.attn.has_indexer) {
          own_free(S.idx_ring);
          own_free(S.idx_blocks);
        }
      }
      if (release_all) {
        if (L.linear) {
          own_free(S.conv_state);
          own_free(S.ssm);
        }
        if (L.has_ple) own_free(S.ple_state);
      }
    }
    ps.kv_cap = 0;
    if (release_all) ps.state_alloc = false;
  }

  void release_idle_slots() {
    if (!gs.ready || !metal) return;
    for (int s = 0; s < static_cast<int>(gs.pool.size()); ++s) {
      release_slot_kv(s, true);
      if (s < static_cast<int>(slot_pos.size())) slot_pos[s] = 0;
    }
    for (size_t li = 0; li < layers.size(); ++li) {
      if (!layers[li].linear) {
        own_free(gs.layers[li].kcache);
        own_free(gs.layers[li].vcache);
        if (layers[li].attn.has_indexer) {
          own_free(gs.layers[li].idx_ring);
          own_free(gs.layers[li].idx_blocks);
        }
      }
    }
    gs.main_kv_cap = 0;
    own_free(gs.mtp_kcache);
    own_free(gs.mtp_vcache);
    own_free(gs.mtp_idx_ring);
    own_free(gs.mtp_idx_blocks);
    gs.mtp_kv_cap = 0;
  }

  void set_ctx(int n) {
    ctx_size = n > 0 ? n : 4096;
    if (gs.ready && metal) {
      for (void* b : gs.owned) metal->free_buffer(b);
      gs = GpuState();
    }
  }

  void free_gpu() {
    if (metal)
      for (void* b : gs.owned) metal->free_buffer(b);
    gs = GpuState();
  }

  bool setup_gpu() {
    if (gs.ready) return true;
    if (!metal || !metal->ok()) {
      err = "metal not initialised";
      return false;
    }
    MetalOps& M = *metal;
    GpuState& G = gs;
    G.ctx = ctx_size > 0 ? ctx_size : 4096;
    const bool tq4 = use_tq4();
    if (tq4 && kv_quant.empty() && !std::getenv("BOTDEV_KV_QUANT")) {
      std::fprintf(stderr, "[botdev-port] auto-enabling tq4-h32 for ctx=%d\n", G.ctx);
    }
    if (tq4 && (head_dim <= 0 || (head_dim % 32) != 0 || head_dim > 256)) {
      err = "tq4 requires head_dim to be a multiple of 32 and <= 256";
      return false;
    }
    auto alloc = [&](size_t bytes) -> void* {
      void* b = M.new_buffer(bytes);
      if (b) G.owned.insert(b);
      return b;
    };
    auto allocf = [&](size_t floats) -> void* { return alloc(floats * sizeof(float)); };
    auto upload = [&](const std::vector<float>& v) -> void* {
      void* b = allocf(v.size());
      if (b) M.write_buffer(b, v.data(), 0, v.size() * sizeof(float));
      return b;
    };
    G.layers.resize(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = G.layers[li];
      if (L.linear) {
        S.conv_w = upload(L.lin.conv);
        S.a_log = upload(L.lin.a_log);
        S.dt_bias = upload(L.lin.dt_bias);
        S.lin_norm = upload(L.lin.norm);
        S.conv_state = allocf(static_cast<size_t>(3) * conv_dim);
        S.ssm = allocf(static_cast<size_t>(nv) * dv * dk);
      } else {
        S.qnorm = upload(L.attn.q_norm);
        S.knorm = upload(L.attn.k_norm);
        // kcache/vcache/idx_blocks are lazily allocated and grown on demand.
        if (L.attn.has_indexer) {
          S.idx_qnorm = upload(L.attn.indexer_qnorm);
          S.idx_knorm = upload(L.attn.indexer_knorm);
        }
      }
      if (L.has_ple) {
        S.ple_keynorm = upload(L.ple.norm_key);
        S.ple_qnorm = upload(L.ple.norm_query);
        S.ple_conv = upload(L.ple.conv);
        const int slen = static_cast<int>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
        S.ple_state = allocf(static_cast<size_t>(slen) * hc_dim);
      }
      if (L.attn_hc.use_combine || true) {
        // hc norm weights are uploaded below via scratch pointers stored in owned map.
      }
    }
    // Per-block hc norms: keep pointers in parallel arrays.
    hc_norm_attn.resize(layers.size());
    hc_norm_mlp.resize(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
      hc_norm_attn[li] = upload(layers[li].attn_hc.norm);
      hc_norm_mlp[li] = upload(layers[li].mlp_hc.norm);
    }
    G.final_norm = upload(final_hc.norm);

    G.h = allocf(hc_dim);
    G.normed = allocf(hc_dim);
    G.down = allocf(lowrank + hc);
    G.t = allocf(lowrank);
    G.up = allocf(hc_dim);
    G.x = allocf(d);
    G.y = allocf(std::max(d, value_dim));
    G.inject = allocf(hc);
    G.qg = allocf(static_cast<size_t>(n_heads) * head_dim * 2);
    G.kraw = allocf(kv_dim);
    G.vraw = allocf(kv_dim);
    G.q = allocf(static_cast<size_t>(n_heads) * head_dim);
    G.gate = allocf(static_cast<size_t>(n_heads) * head_dim);
    G.o = allocf(static_cast<size_t>(n_heads) * head_dim);
    G.qkv = allocf(conv_dim);
    G.z = allocf(value_dim);
    G.b = allocf(nv);
    G.a = allocf(nv);
    G.conv_out = allocf(conv_dim);
    G.qn = allocf(static_cast<size_t>(nk) * dk);
    G.kn = allocf(static_cast<size_t>(nk) * dk);
    G.gg = allocf(nv);
    G.beta = allocf(nv);
    G.y2 = allocf(value_dim);
    const int E = static_cast<int>(cfg.num_experts);
    const int topk = static_cast<int>(cfg.num_experts_per_tok);
    const int inter = static_cast<int>(cfg.moe_intermediate_size);
    const int sinter = static_cast<int>(cfg.shared_expert_intermediate_size);
    const int ple_dim = static_cast<int>(cfg.ple_embed_dim);
    G.moe_logits = allocf(E);
    G.moe_ids = alloc(64);
    G.moe_w = alloc(64);
    G.moe_hg = allocf(static_cast<size_t>(std::max(topk * inter, sinter)));
    G.moe_hu = allocf(static_cast<size_t>(std::max(topk * inter, sinter)));
    G.moe_tmp = allocf(static_cast<size_t>(topk) * d);
    G.sh_out = allocf(d);
    G.sh_gate = allocf(16);
    G.ple_emb = allocf(ple_dim);
    G.ple_klin = allocf(hc_dim);
    G.ple_key = allocf(hc_dim);
    G.ple_value = allocf(d);
    G.ple_query = allocf(hc_dim);
    G.ple_pgate = allocf(64);
    G.ple_gated = allocf(hc_dim);
    G.mixed = allocf(d);
    G.logits_dev = allocf(vocab);
    G.attn_scratch_stride = idx_budget + 16;
    G.attn_scratch = allocf(static_cast<size_t>(n_heads) * G.attn_scratch_stride);
    G.idx_qk = allocf(static_cast<size_t>((idx_nh + idx_nkv) * idx_hd));
    G.idx_q = allocf(static_cast<size_t>(idx_nh * idx_hd));
    G.idx_scores = allocf(static_cast<size_t>(G.ctx / idx_ratio + 2));
    G.idx_list = alloc(static_cast<size_t>(idx_budget + 16) * sizeof(int));
    G.idx_cnt = alloc(16);
    // Batch activation slots (up to 8 tokens in one pass).
    auto make_slot = [&]() -> GpuBatchSlot {
      GpuBatchSlot b;
      b.h = allocf(hc_dim);
      b.normed = allocf(hc_dim);
      b.down = allocf(lowrank + hc);
      b.t = allocf(lowrank);
      b.up = allocf(hc_dim);
      b.x = allocf(d);
      b.y = allocf(std::max(d, value_dim));
      b.inject = allocf(hc);
      b.qg = allocf(static_cast<size_t>(n_heads) * head_dim * 2);
      b.kraw = allocf(kv_dim);
      b.vraw = allocf(kv_dim);
      b.q = allocf(static_cast<size_t>(n_heads) * head_dim);
      b.gate = allocf(static_cast<size_t>(n_heads) * head_dim);
      b.o = allocf(static_cast<size_t>(n_heads) * head_dim);
      b.qkv = allocf(conv_dim);
      b.z = allocf(value_dim);
      b.b = allocf(nv);
      b.a = allocf(nv);
      b.conv_out = allocf(conv_dim);
      b.qn = allocf(static_cast<size_t>(nk) * dk);
      b.kn = allocf(static_cast<size_t>(nk) * dk);
      b.gg = allocf(nv);
      b.beta = allocf(nv);
      b.y2 = allocf(value_dim);
      b.moe_logits = allocf(E);
      b.moe_ids = alloc(64);
      b.moe_w = alloc(64);
      b.moe_hg = allocf(static_cast<size_t>(std::max(topk * inter, sinter)));
      b.moe_hu = allocf(static_cast<size_t>(std::max(topk * inter, sinter)));
      b.moe_tmp = allocf(static_cast<size_t>(topk) * d);
      b.sh_out = allocf(d);
      b.sh_gate = allocf(16);
      b.ple_emb = allocf(ple_dim);
      b.ple_klin = allocf(hc_dim);
      b.ple_key = allocf(hc_dim);
      b.ple_value = allocf(d);
      b.ple_query = allocf(hc_dim);
      b.ple_pgate = allocf(64);
      b.ple_gated = allocf(hc_dim);
      b.mixed = allocf(d);
      b.logits_dev = allocf(vocab);
      b.idx_qk = allocf(static_cast<size_t>((idx_nh + idx_nkv) * idx_hd));
      b.idx_q = allocf(static_cast<size_t>(idx_nh * idx_hd));
      b.idx_scores = allocf(static_cast<size_t>(G.ctx / idx_ratio + 2));
      b.idx_list = alloc(static_cast<size_t>(idx_budget + 16) * sizeof(int));
      b.idx_cnt = alloc(16);
      return b;
    };
    G.slots.resize(8);
    for (int s = 0; s < 8; ++s) G.slots[s] = make_slot();
    if (has_mtp) {
      G.mtp_h = allocf(hc_dim);
      G.mtp_normed = allocf(hc_dim);
      G.mtp_ne = allocf(d);
      G.mtp_fce = allocf(d);
      G.mtp_emb = allocf(d);
      G.mtp_x = allocf(d);
      G.mtp_y = allocf(std::max(d, value_dim));
      G.mtp_inject = allocf(hc);
      G.mtp_down = allocf(lowrank + hc);
      G.mtp_t = allocf(lowrank);
      G.mtp_up = allocf(hc_dim);
      G.mtp_injraw = allocf(hc);
      G.mtp_qg = allocf(static_cast<size_t>(n_heads) * head_dim * 2);
      G.mtp_kraw = allocf(kv_dim);
      G.mtp_vraw = allocf(kv_dim);
      G.mtp_q = allocf(static_cast<size_t>(n_heads) * head_dim);
      G.mtp_gate = allocf(static_cast<size_t>(n_heads) * head_dim);
      G.mtp_o = allocf(static_cast<size_t>(n_heads) * head_dim);
      // mtp_kcache/mtp_vcache/mtp_idx_blocks are lazily allocated on demand.
      if (mtp.attn.has_indexer) {
        G.mtp_idx_qk = allocf(static_cast<size_t>((idx_nh + idx_nkv) * idx_hd));
        G.mtp_idx_q = allocf(static_cast<size_t>(idx_nh * idx_hd));
        G.mtp_idx_scores = allocf(static_cast<size_t>(G.ctx / idx_ratio + 2));
        G.mtp_idx_list = alloc(static_cast<size_t>(idx_budget + 16) * sizeof(int));
        G.mtp_idx_cnt = alloc(16);
      }
      G.mtp_norm_embed = upload(mtp.pre_fc_norm_embedding);
      G.mtp_norm_hidden = upload(mtp.pre_fc_norm_hidden);
      G.mtp_qnorm = upload(mtp.attn.q_norm);
      G.mtp_knorm = upload(mtp.attn.k_norm);
      if (mtp.attn.has_indexer) {
        G.mtp_idx_qnorm = upload(mtp.attn.indexer_qnorm);
        G.mtp_idx_knorm = upload(mtp.attn.indexer_knorm);
      }
      G.mtp_attn_norm = upload(mtp.attn_hc.norm);
      G.mtp_mlp_norm = upload(mtp.mlp_hc.norm);
      G.mtp_final_norm = upload(mtp.hc.norm);
      // State snapshots for speculative verify rollback.
      G.snap_conv.assign(layers.size(), nullptr);
      G.snap_ssm.assign(layers.size(), nullptr);
      G.snap_ple.assign(layers.size(), nullptr);
      for (size_t li = 0; li < layers.size(); ++li) {
        Layer& L = layers[li];
        if (L.linear) {
          G.snap_conv[li] = allocf(static_cast<size_t>(3) * conv_dim);
          G.snap_ssm[li] = allocf(static_cast<size_t>(nv) * dv * dk);
        }
        if (L.has_ple) {
          const size_t slen = static_cast<size_t>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
          G.snap_ple[li] = allocf(slen * hc_dim);
        }
      }
    }
    // Continuous batch pool: lazy dynamic state sets (0 MiB while idle).
    {
      int pslots = pool_slots > 0 ? pool_slots : 1;
      if (pslots > 64) pslots = 64;
      int pctx = G.ctx < 64 ? 64 : G.ctx;
      G.pool.clear();
      G.pool.reserve(static_cast<size_t>(pslots));
      for (int s = 0; s < pslots; ++s) {
        GpuStateSet ps;
        ps.ctx = pctx;
        ps.kv_cap = 0;
        ps.state_alloc = false;
        ps.layers = G.layers;
        ps.ple_prev1.assign(layers.size(), eos);
        ps.ple_prev2.assign(layers.size(), eos);
        for (size_t li = 0; li < layers.size(); ++li) {
          GpuLayerState& S = ps.layers[li];
          S.conv_state = nullptr;
          S.ssm = nullptr;
          S.kcache = nullptr;
          S.vcache = nullptr;
          S.idx_ring = nullptr;
          S.idx_blocks = nullptr;
          S.ple_state = nullptr;
        }
        G.pool.push_back(std::move(ps));
      }
      slot_pos.assign(static_cast<size_t>(pslots), 0);
      slot_rope_delta.assign(static_cast<size_t>(pslots), 0);
    }
    gpu_emb.resize(ple_dim);
    for (void* b : G.owned) {
      if (!b) {
        err = "metal buffer allocation failed";
        free_gpu();
        return false;
      }
    }
    G.ready = true;
    std::fprintf(stderr,
                 "[botdev-port] gpu ready: kv=%s ctx=%d pool_slots=%zu dynamic_kv=1 (init_kv_mib=0.0)\n",
                 tq4 ? "tq4-h32" : "f32", G.ctx, G.pool.size());
    return true;
  }
  std::vector<void*> hc_norm_attn, hc_norm_mlp;

  bool set_metal(bool enabled) {
    if (!enabled) {
      use_metal = false;
      return true;
    }
    if (!metal || !metal->ok()) {
      std::vector<ShardView> views;
      views.reserve(files.size());
      for (const SafetensorsFile& sf : files) views.push_back({sf.base(), sf.map_length()});
      std::string merr;
      metal = std::make_unique<MetalOps>();
      if (!metal->init(views, &merr)) {
        metal.reset();
        err = merr;
        return false;
      }
    }
    if (!setup_gpu()) {
      use_metal = false;
      return false;
    }
    use_metal = true;
    return true;
  }

  void mv_affine(const AffineWeight& w, const float* x, float* y) {
    if (use_metal && metal &&
        metal->affine_matvec(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off,
                             w.rows, w.in, w.words, w.groups, w.bits, w.group, x, y)) {
      ++gpu_ops;
      return;
    }
    ++cpu_ops;
    botdev::affine_matvec(w, x, y);
  }

  void mv_bf16(const MoeWeights& m, int rows, int in, const float* x, float* y) {
    if (use_metal && metal && metal->bf16_matvec(m.gate_shard, m.gate_off, rows, in, x, y)) {
      ++gpu_ops;
      return;
    }
    ++cpu_ops;
    botdev::bf16_matvec(m.gate, rows, in, x, y);
  }

  void norm(const float* x, const float* w, int n, int group, float eps, float* out) {
    if (use_metal && metal && metal->rmsnorm(x, w, n, group, eps, out)) {
      ++gpu_ops;
      return;
    }
    ++cpu_ops;
    botdev::rmsnorm_group(x, w, n, group, eps, out);
  }

  std::string dump_prefix;
  void dump_vec(const std::string& tag, const float* v, size_t n) {
    FILE* fp = std::fopen((dump_prefix + tag + ".bin").c_str(), "wb");
    if (fp) {
      std::fwrite(v, sizeof(float), n, fp);
      std::fclose(fp);
    }
  }
  void dump_init() {
    if (!dump_prefix.empty()) return;
    if (const char* p = std::getenv("BOTDEV_DUMP")) dump_prefix = p;
  }

  std::string err;
  bool fail(const std::string& m) {
    if (err.empty()) err = m;
    return false;
  }

  const TensorRef* find(const std::string& name) const {
    auto it = tm.find(name);
    return it == tm.end() ? nullptr : &it->second;
  }

  bool affine(const std::string& base, int in, int rows, AffineWeight* out) {
    std::string e;
    if (!out->init(tm, base, in, rows, &e)) return fail(e);
    return true;
  }

  bool expert_affine(const std::string& base, int in, int rows, int E, int e,
                     AffineWeight* out) {
    std::string err2;
    *out = out->expert(static_cast<uint64_t>(e), tm, base, in, rows, E, &err2);
    if (!err2.empty()) return fail(err2);
    return true;
  }

  bool vec_bf16(const std::string& name, int64_t len, std::vector<float>* out) {
    const TensorRef* t = find(name);
    if (!t) return fail("missing tensor: " + name);
    if (t->dtype != "BF16") return fail("expected BF16 for " + name);
    uint64_t total = 1;
    for (uint64_t s : t->shape) total *= s;
    if (total != static_cast<uint64_t>(len)) return fail("bad size for " + name);
    const auto* p = reinterpret_cast<const uint16_t*>(t->data);
    out->resize(len);
    for (int64_t i = 0; i < len; ++i) (*out)[i] = bf16_to_f32(p[i]);
    return true;
  }

  bool raw_bf16(const std::string& name, std::initializer_list<int64_t> shape,
                const uint16_t** out, int* shard = nullptr, uint64_t* off = nullptr) {
    const TensorRef* t = find(name);
    if (!t) return fail("missing tensor: " + name);
    if (t->dtype != "BF16") return fail("expected BF16 for " + name);
    if (t->shape.size() != shape.size()) return fail("bad shape for " + name);
    size_t i = 0;
    for (int64_t s : shape) {
      if (t->shape[i] != static_cast<uint64_t>(s)) return fail("bad dim for " + name);
      ++i;
    }
    *out = reinterpret_cast<const uint16_t*>(t->data);
    if (shard) *shard = t->shard;
    if (off) *off = t->shard_off;
    return true;
  }

  bool bind_hc(const std::string& base, bool use_combine, HcWeights* w) {
    w->hc = hc;
    w->d = d;
    w->lowrank = lowrank;
    w->use_combine = use_combine;
    w->separate_inject = false;
    const bool sep = use_combine && find(base + ".block_inject_weight.weight") != nullptr;
    const int rows = lowrank + ((use_combine && !sep) ? hc : 0);
    if (!vec_bf16(base + ".hc_norm.weight", hc_dim, &w->norm)) return false;
    if (!affine(base + ".input_mix_weight_down", hc_dim, rows, &w->down)) return false;
    if (!affine(base + ".input_mix_weight_up", lowrank, hc_dim, &w->up)) return false;
    if (sep) {
      if (!affine(base + ".block_inject_weight", hc_dim, hc, &w->inject)) return false;
      w->separate_inject = true;
    }
    return true;
  }

  bool bind_moe(const std::string& base, MoeWeights* m) {
    const int E = static_cast<int>(cfg.num_experts);
    const int inter = static_cast<int>(cfg.moe_intermediate_size);
    const int sinter = static_cast<int>(cfg.shared_expert_intermediate_size);
    if (!raw_bf16(base + ".gate.weight", {E, d}, &m->gate, &m->gate_shard, &m->gate_off))
      return false;
    m->sw_gate.resize(E);
    m->sw_up.resize(E);
    m->sw_down.resize(E);
    for (int e = 0; e < E; ++e) {
      if (!expert_affine(base + ".switch_mlp.gate_proj", d, inter, E, e, &m->sw_gate[e]))
        return false;
      if (!expert_affine(base + ".switch_mlp.up_proj", d, inter, E, e, &m->sw_up[e]))
        return false;
      if (!expert_affine(base + ".switch_mlp.down_proj", inter, d, E, e, &m->sw_down[e]))
        return false;
    }
    if (!affine(base + ".shared_expert.gate_proj", d, sinter, &m->sh_gate)) return false;
    if (!affine(base + ".shared_expert.up_proj", d, sinter, &m->sh_up)) return false;
    if (!affine(base + ".shared_expert.down_proj", sinter, d, &m->sh_down)) return false;
    if (!affine(base + ".shared_expert_gate", d, 1, &m->sh_scalar)) return false;
    return true;
  }

  bool bind_ple(const std::string& base, int ple_index, PleWeights* p) {
    if (!affine(base + ".key_proj", static_cast<int>(cfg.ple_embed_dim), hc_dim, &p->key_proj))
      return false;
    if (!affine(base + ".value_proj", static_cast<int>(cfg.ple_embed_dim), d, &p->value_proj))
      return false;
    if (!vec_bf16(base + ".norm_key.weight", hc_dim, &p->norm_key)) return false;
    if (!vec_bf16(base + ".norm_query.weight", hc_dim, &p->norm_query)) return false;
    if (!vec_bf16(base + ".norm_conv.weight", hc_dim, &p->norm_conv)) return false;
    const uint16_t* convp = nullptr;
    if (!raw_bf16(base + ".conv1d.weight", {hc_dim, cfg.ple_conv_kernel_size, 1}, &convp))
      return false;
    p->conv.resize(hc_dim * cfg.ple_conv_kernel_size);
    for (size_t i = 0; i < p->conv.size(); ++i) p->conv[i] = bf16_to_f32(convp[i]);

    p->ngram_heads = static_cast<int>((cfg.ngram_size - 1) * cfg.heads_per_ngram);
    p->head_dim = static_cast<int>(cfg.ple_embed_dim) / p->ngram_heads;
    p->ngram.resize(p->ngram_heads);
    p->sizes.resize(p->ngram_heads);
    for (int h = 0; h < p->ngram_heads; ++h) {
      const std::string tname =
          base + ".ple_embedding.ngram_embedding." + std::to_string(h);
      std::string e;
      if (!p->ngram[h].init(tm, tname, p->head_dim, 0, &e)) return fail(e);
      p->sizes[h] = p->ngram[h].rows;
    }
    const uint64_t half =
        std::max<uint64_t>(1, ((1ULL << 63) - 1) / std::max<uint64_t>(cfg.vocab_size, 1) / 2);
    const uint64_t seed =
        static_cast<uint64_t>(cfg.ngram_seed + kPrime1 * ple_index);
    for (int s = 0; s < cfg.ngram_size; ++s) {
      uint64_t m = splitmix64((seed + kGamma * static_cast<uint64_t>(s + 1)) & ~0ULL);
      p->mults[s] = static_cast<int64_t>(2 * (m % half) + 1);
    }
    p->prev1 = eos;
    p->prev2 = eos;
    const int state_len = static_cast<int>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
    p->conv_state.assign(static_cast<size_t>(state_len) * hc_dim, 0.0f);
    return true;
  }

  bool load(const std::string& model_dir) {
    if (!cfg.load(model_dir, &err)) return false;
    d = static_cast<int>(cfg.hidden_size);
    hc = static_cast<int>(cfg.hc_count);
    hc_dim = hc * d;
    lowrank = static_cast<int>(cfg.hc_lowrank);
    vocab = static_cast<int>(cfg.vocab_size);
    eos = cfg.eos_token_id.empty() ? 248046 : static_cast<int>(cfg.eos_token_id[0]);
    n_heads = static_cast<int>(cfg.num_attention_heads);
    n_kv = static_cast<int>(cfg.num_key_value_heads);
    head_dim = static_cast<int>(cfg.head_dim);
    idx_nh = static_cast<int>(cfg.indexer_n_heads);
    idx_nkv = static_cast<int>(cfg.indexer_kv_heads);
    idx_hd = static_cast<int>(cfg.indexer_head_dim);
    idx_budget = static_cast<int>(cfg.indexer_budget);
    if (std::getenv("BOTDEV_NO_QSA")) no_qsa = true;
    idx_ratio = static_cast<int>(cfg.indexer_compress_ratio);
    idx_rd = static_cast<int>(std::lround(idx_hd * cfg.partial_rotary_factor));
    kv_dim = n_kv * head_dim;
    nk = static_cast<int>(cfg.linear_num_key_heads);
    nv = static_cast<int>(cfg.linear_num_value_heads);
    dk = static_cast<int>(cfg.linear_key_head_dim);
    dv = static_cast<int>(cfg.linear_value_head_dim);
    key_dim = nk * dk;
    value_dim = nv * dv;
    conv_dim = key_dim * 2 + value_dim;
    eps = static_cast<float>(cfg.rms_norm_eps);
    rope_theta = cfg.rope_theta;

    // Open all shards (mmap, zero-copy) and index tensors by normalized name.
    Json idx;
    if (!Json::parse_file(model_dir + "/model.safetensors.index.json", &idx, &err))
      return fail(err);
    const Json* wm = idx.get("weight_map");
    if (!wm || !wm->is_object()) return fail("index has no weight_map");
    std::map<std::string, bool> shard_files;
    for (const auto& [name, shard] : wm->as_object()) {
      (void)name;
      if (shard.is_string()) shard_files[shard.as_string()] = true;
    }
    files.reserve(shard_files.size());
    for (const auto& [file, unused] : shard_files) {
      (void)unused;
      SafetensorsFile sf;
      if (!sf.open(model_dir + "/" + file, &err)) return false;
      const int shard_index = static_cast<int>(files.size());
      for (const auto& [name, t] : sf.tensors()) {
        std::string key = name;
        const std::string prefix = "language_model.";
        if (key.rfind(prefix, 0) == 0) key.erase(0, prefix.size());
        tm[key] = TensorRef{sf.tensor_data(t), t.dtype, t.shape, sf.tensor_bytes(t),
                            shard_index, sf.data_offset() + t.begin};
      }
      files.push_back(std::move(sf));
    }

    // Embedding + LM head.
    if (!affine("model.embed_tokens", d, vocab, &embed)) return false;
    if (find("lm_head.weight")) {
      if (!affine("lm_head", d, vocab, &lm_head)) return false;
    } else {
      lm_head = embed;
    }

    // Final mixer (no block inject).
    if (!bind_hc("model.hyper_connection_mixer", false, &final_hc)) return false;

    layers.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
      Layer& L = layers[i];
      const std::string p = "model.layers." + std::to_string(i) + ".";
      const std::string type =
          i < static_cast<int>(cfg.layer_types.size()) ? cfg.layer_types[i] : "full_attention";
      L.linear = (type == "linear_attention");
      L.has_ple = find(p + "ple.key_proj.weight") != nullptr;
      if (!bind_hc(p + "attn_hyper_connection", true, &L.attn_hc)) return false;
      if (!bind_hc(p + "mlp_hyper_connection", true, &L.mlp_hc)) return false;
      if (!bind_moe(p + "mlp", &L.moe)) return false;
      if (L.linear) {
        LinearWeights& w = L.lin;
        if (!affine(p + "linear_attn.in_proj_qkv", d, conv_dim, &w.in_qkv)) return false;
        if (!affine(p + "linear_attn.in_proj_z", d, value_dim, &w.in_z)) return false;
        if (!affine(p + "linear_attn.in_proj_b", d, nv, &w.in_b)) return false;
        if (!affine(p + "linear_attn.in_proj_a", d, nv, &w.in_a)) return false;
        if (!affine(p + "linear_attn.out_proj", value_dim, d, &w.out)) return false;
        const uint16_t* convp = nullptr;
        if (!raw_bf16(p + "linear_attn.conv1d.weight",
                      {conv_dim, cfg.linear_conv_kernel_dim, 1}, &convp))
          return false;
        w.conv.resize(conv_dim * cfg.linear_conv_kernel_dim);
        for (size_t k = 0; k < w.conv.size(); ++k) w.conv[k] = bf16_to_f32(convp[k]);
        if (!vec_bf16(p + "linear_attn.A_log", nv, &w.a_log)) return false;
        if (!vec_bf16(p + "linear_attn.dt_bias", nv, &w.dt_bias)) return false;
        if (!vec_bf16(p + "linear_attn.norm.weight", dv, &w.norm)) return false;
        L.conv_state.assign(static_cast<size_t>(3) * conv_dim, 0.0f);
        L.ssm.assign(static_cast<size_t>(nv) * dv * dk, 0.0f);
      } else {
        AttnWeights& w = L.attn;
        if (!affine(p + "self_attn.q_proj", d, n_heads * head_dim * 2, &w.q)) return false;
        if (!affine(p + "self_attn.k_proj", d, kv_dim, &w.k)) return false;
        if (!affine(p + "self_attn.v_proj", d, kv_dim, &w.v)) return false;
        if (!affine(p + "self_attn.o_proj", n_heads * head_dim, d, &w.o)) return false;
        if (!vec_bf16(p + "self_attn.q_norm.weight", head_dim, &w.q_norm)) return false;
        if (!vec_bf16(p + "self_attn.k_norm.weight", head_dim, &w.k_norm)) return false;
        // optional QSA indexer (full-attention layers only).
        if (find(p + "self_attn.indexer.index_qk_proj.weight")) {
          w.has_indexer = true;
          if (!affine(p + "self_attn.indexer.index_qk_proj", d,
                      (idx_nh + idx_nkv) * idx_hd, &w.indexer_qk))
            return false;
          if (!vec_bf16(p + "self_attn.indexer.q_layernorm.weight", idx_hd, &w.indexer_qnorm))
            return false;
          if (!vec_bf16(p + "self_attn.indexer.k_layernorm.weight", idx_hd, &w.indexer_knorm))
            return false;
        }
      }
      if (L.has_ple) {
        int ple_index = 0;
        const int one_based = i + 1;
        for (size_t k = 0; k < cfg.ple_layer_ids.size(); ++k)
          if (cfg.ple_layer_ids[k] == one_based) ple_index = static_cast<int>(k);
        if (!bind_ple(p + "ple", ple_index, &L.ple)) return false;
      }
    }
    // MTP (1 layer) — best-effort loading for spec decode (M5).
    if (cfg.mtp_num_hidden_layers > 0) {
      const std::string mb = "mtp.";
      if (find(mb + "pre_fc_norm_embedding.weight")) {
        if (!vec_bf16(mb + "pre_fc_norm_embedding.weight", d, &mtp.pre_fc_norm_embedding)) return false;
      } else {
        mtp.pre_fc_norm_embedding.assign(d, 1.0f);
      }
      if (find(mb + "pre_fc_norm_hidden.weight")) {
        if (!vec_bf16(mb + "pre_fc_norm_hidden.weight", hc_dim, &mtp.pre_fc_norm_hidden)) return false;
      } else {
        mtp.pre_fc_norm_hidden.assign(hc_dim, 1.0f);
      }
      if (!affine(mb + "fc_embedding", d, d, &mtp.fc_embedding)) return false;
      if (!affine(mb + "fc_hidden", d, d, &mtp.fc_hidden)) return false;
      if (!bind_hc(mb + "hyper_connection_mixer", false, &mtp.hc)) return false;
      const std::string lb = mb + "layers.0.";
      if (!bind_hc(lb + "attn_hyper_connection", true, &mtp.attn_hc)) return false;
      if (!bind_hc(lb + "mlp_hyper_connection", true, &mtp.mlp_hc)) return false;
      if (!bind_moe(lb + "mlp", &mtp.moe)) return false;
      AttnWeights& w = mtp.attn;
      if (!affine(lb + "self_attn.q_proj", d, n_heads * head_dim * 2, &w.q)) return false;
      if (!affine(lb + "self_attn.k_proj", d, kv_dim, &w.k)) return false;
      if (!affine(lb + "self_attn.v_proj", d, kv_dim, &w.v)) return false;
      if (!affine(lb + "self_attn.o_proj", n_heads * head_dim, d, &w.o)) return false;
      if (!vec_bf16(lb + "self_attn.q_norm.weight", head_dim, &w.q_norm)) return false;
      if (!vec_bf16(lb + "self_attn.k_norm.weight", head_dim, &w.k_norm)) return false;
      // optional indexer
      if (find(lb + "self_attn.indexer.index_qk_proj.weight")) {
        mtp.has_indexer = true;
        if (!affine(lb + "self_attn.indexer.index_qk_proj", d, 0, &mtp.indexer_qk)) return false;
        if (!vec_bf16(lb + "self_attn.indexer.q_layernorm.weight", 128, &mtp.indexer_qnorm)) return false;
        if (!vec_bf16(lb + "self_attn.indexer.k_layernorm.weight", 128, &mtp.indexer_knorm)) return false;
      }
      has_mtp = true;
    }
    return true;
  }

  // ---- SSD prefix cache: export/import of a pool slot's GPU state ----
  std::vector<uint8_t> export_slot_state(int slot) {
    if (!gs.ready || !metal) return {};
    if (slot < 0 || slot >= (int)gs.pool.size()) return {};
    MetalOps& M = *metal;
    GpuStateSet& ps = gs.pool[slot];
    const int pos = (slot < (int)slot_pos.size()) ? slot_pos[slot] : 0;
    if (!ps.state_alloc || pos <= 0 || ps.kv_cap < pos) return {};
    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) { for (int i = 0; i < 4; i++) buf.push_back((uint8_t)((v >> (8 * i)) & 0xff)); };
    auto push_i64 = [&](int64_t v) { for (int i = 0; i < 8; i++) buf.push_back((uint8_t)((v >> (8 * i)) & 0xff)); };
    auto push_floats = [&](void* b, size_t n) {
      std::vector<float> tmp(n);
      M.read_buffer(b, tmp.data(), 0, n * sizeof(float));
      const uint8_t* p = reinterpret_cast<const uint8_t*>(tmp.data());
      buf.insert(buf.end(), p, p + n * sizeof(float));
    };
    auto push_bytes = [&](void* b, size_t nbytes) {
      std::vector<uint8_t> tmp(nbytes);
      M.read_buffer(b, tmp.data(), 0, nbytes);
      buf.insert(buf.end(), tmp.begin(), tmp.end());
    };
    const size_t kv_tok_bytes = kv_token_bytes();
    push_u32(0x5453564Bu);  // 'KVST'
    push_u32(use_tq4() ? 2u : 1u);
    push_u32((uint32_t)ps.ctx);
    push_u32((uint32_t)layers.size());
    push_u32((uint32_t)(pos < 0 ? 0 : pos));
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = ps.layers[li];
      push_u32(L.linear ? 1u : 0u);
      if (L.linear) {
        push_u32((uint32_t)(3 * conv_dim));
        push_floats(S.conv_state, (size_t)3 * conv_dim);
        push_u32((uint32_t)((size_t)nv * dv * dk));
        push_floats(S.ssm, (size_t)nv * dv * dk);
      } else {
        const int pp = pos < 0 ? 0 : pos;
        push_u32((uint32_t)pp);
        push_bytes(S.kcache, (size_t)pp * kv_tok_bytes);
        push_bytes(S.vcache, (size_t)pp * kv_tok_bytes);
        if (L.attn.has_indexer) {
          push_u32(1);
          push_floats(S.idx_ring, (size_t)4 * idx_hd);
          const int nblocks = pp / idx_ratio + 2;
          push_u32((uint32_t)nblocks);
          push_floats(S.idx_blocks, (size_t)nblocks * idx_hd);
        } else {
          push_u32(0);
        }
      }
      if (L.has_ple) {
        push_u32(1);
        const int slen = (int)((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
        push_u32((uint32_t)slen);
        push_floats(S.ple_state, (size_t)slen * hc_dim);
        push_i64(ps.ple_prev1[li]);
        push_i64(ps.ple_prev2[li]);
      } else {
        push_u32(0);
      }
    }
    return buf;
  }

  int import_slot_state(int slot, const std::vector<uint8_t>& data) {
    if (!gs.ready || !metal || data.empty()) return -1;
    if (slot < 0 || slot >= (int)gs.pool.size()) return -1;
    size_t off = 0;
    auto rd_u32 = [&](uint32_t* v) -> bool {
      if (off + 4 > data.size()) return false;
      uint32_t x = 0;
      for (int i = 0; i < 4; i++) x |= (uint32_t)data[off + i] << (8 * i);
      *v = x; off += 4; return true;
    };
    auto rd_i64 = [&](int64_t* v) -> bool {
      if (off + 8 > data.size()) return false;
      int64_t x = 0;
      for (int i = 0; i < 8; i++) x |= (int64_t)data[off + i] << (8 * i);
      *v = x; off += 8; return true;
    };
    auto rd_floats = [&](void* dst, size_t n) -> bool {
      if (off + n * sizeof(float) > data.size()) return false;
      metal->write_buffer(dst, data.data() + off, 0, n * sizeof(float));
      off += n * sizeof(float);
      return true;
    };
    auto rd_bytes = [&](void* dst, size_t nbytes) -> bool {
      if (off + nbytes > data.size()) return false;
      metal->write_buffer(dst, data.data() + off, 0, nbytes);
      off += nbytes;
      return true;
    };
    const uint32_t expected_version = use_tq4() ? 2u : 1u;
    const size_t kv_tok_bytes = kv_token_bytes();
    uint32_t magic = 0, version = 0, ctx = 0, nlayers = 0, pos = 0;
    if (!rd_u32(&magic) || magic != 0x5453564Bu) return -1;
    if (!rd_u32(&version) || version != expected_version) return -1;
    if (!rd_u32(&ctx)) return -1;
    if (!rd_u32(&nlayers)) return -1;
    if (!rd_u32(&pos)) return -1;
    if (nlayers != layers.size()) return -1;
    GpuStateSet& ps = gs.pool[slot];
    if (pos > (uint32_t)ps.ctx) return -1;
    if (!ensure_slot_state(slot)) return -1;
    if (pos > 0 && !ensure_kv_cap(ps.layers, &ps.kv_cap, (int)pos, ps.ctx)) return -1;
    (void)ctx;
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = ps.layers[li];
      uint32_t is_linear = 0;
      if (!rd_u32(&is_linear)) return -1;
      if ((is_linear ? 1 : 0) != (L.linear ? 1 : 0)) return -1;
      if (L.linear) {
        uint32_t n = 0;
        if (!rd_u32(&n)) return -1;
        if (!rd_floats(S.conv_state, n)) return -1;
        if (!rd_u32(&n)) return -1;
        if (!rd_floats(S.ssm, n)) return -1;
      } else {
        uint32_t pp = 0;
        if (!rd_u32(&pp)) return -1;
        if (pp != pos) return -1;
        if (!rd_bytes(S.kcache, (size_t)pp * kv_tok_bytes)) return -1;
        if (!rd_bytes(S.vcache, (size_t)pp * kv_tok_bytes)) return -1;
        uint32_t has_idx = 0;
        if (!rd_u32(&has_idx)) return -1;
        if (has_idx) {
          if (!L.attn.has_indexer) return -1;
          if (!rd_floats(S.idx_ring, (size_t)4 * idx_hd)) return -1;
          uint32_t nb = 0;
          if (!rd_u32(&nb)) return -1;
          if (!rd_floats(S.idx_blocks, (size_t)nb * idx_hd)) return -1;
        } else {
          if (L.attn.has_indexer) return -1;
        }
      }
      uint32_t has_ple = 0;
      if (!rd_u32(&has_ple)) return -1;
      if (has_ple) {
        if (!L.has_ple) return -1;
        uint32_t slen = 0;
        if (!rd_u32(&slen)) return -1;
        if (!rd_floats(S.ple_state, (size_t)slen * hc_dim)) return -1;
        int64_t p1 = 0, p2 = 0;
        if (!rd_i64(&p1)) return -1;
        if (!rd_i64(&p2)) return -1;
        ps.ple_prev1[li] = p1;
        ps.ple_prev2[li] = p2;
      } else {
        if (L.has_ple) return -1;
      }
    }
    if (slot < (int)slot_pos.size()) slot_pos[slot] = (int)pos;
    return (int)pos;
  }

  void reset() {
    for (Layer& L : layers) {
      if (L.linear) {
        std::fill(L.conv_state.begin(), L.conv_state.end(), 0.0f);
        std::fill(L.ssm.begin(), L.ssm.end(), 0.0f);
      } else {
        L.kcache.clear();
        L.vcache.clear();
      }
      if (L.has_ple) {
        std::fill(L.ple.conv_state.begin(), L.ple.conv_state.end(), 0.0f);
        L.ple.prev1 = eos;
        L.ple.prev2 = eos;
      }
    }
    last_pos = -1;
    main_rope_delta = 0;
    mtp_kcache.clear();
    mtp_vcache.clear();
    spec_pos = 0;
    spec_logits.clear();
    spec_mtp_logits.clear();
    spec_drafted = spec_accepted = 0;
    if (gs.ready && metal) {
      std::vector<float> zeros(static_cast<size_t>(nv) * dv * dk, 0.0f);
      for (size_t li = 0; li < layers.size(); ++li) {
        Layer& L = layers[li];
        GpuLayerState& S = gs.layers[li];
        if (L.linear) {
          std::vector<float> cz(static_cast<size_t>(3) * conv_dim, 0.0f);
          metal->write_buffer(S.conv_state, cz.data(), 0, cz.size() * sizeof(float));
          metal->write_buffer(S.ssm, zeros.data(), 0, zeros.size() * sizeof(float));
        }
        if (L.has_ple) {
          const size_t slen = static_cast<size_t>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
          std::vector<float> pz(slen * hc_dim, 0.0f);
          metal->write_buffer(S.ple_state, pz.data(), 0, pz.size() * sizeof(float));
        }
      }
    }
    logits.assign(vocab, 0.0f);
  }

  // h -> block input x and per-stream inject weights (if use_combine).
  void hc_forward(const HcWeights& w, const std::vector<float>& h, std::vector<float>& x,
                  std::vector<float>& inject) {
    std::vector<float> normed(hc_dim);
    norm(h.data(), w.norm.data(), hc_dim, d, eps, normed.data());
    std::vector<float> down(w.down.rows);
    mv_affine(w.down, normed.data(), down.data());
    std::vector<float> t(lowrank);
    for (int i = 0; i < lowrank; ++i) t[i] = silu(down[i] / static_cast<float>(hc));
    std::vector<float> up(hc_dim);
    mv_affine(w.up, t.data(), up.data());
    x.assign(d, 0.0f);
    for (int c = 0; c < hc; ++c) {
      for (int i = 0; i < d; ++i) {
        const float wgt = sigmoid(up[c * d + i]);
        x[i] += wgt * normed[c * d + i];
      }
    }
    for (int i = 0; i < d; ++i) x[i] /= static_cast<float>(hc);
    if (w.use_combine) {
      inject.resize(hc);
      if (w.separate_inject) {
        std::vector<float> raw(hc);
        mv_affine(w.inject, normed.data(), raw.data());
        for (int c = 0; c < hc; ++c)
          inject[c] = 2.0f * sigmoid(raw[c] / static_cast<float>(hc));
      } else {
        for (int c = 0; c < hc; ++c) {
          inject[c] = 2.0f * sigmoid(down[lowrank + c] / static_cast<float>(hc));
        }
      }
    } else {
      inject.clear();
    }
  }

  void apply_rope(float* v, int dims, int pos) {
    const int half = dims / 2;
    for (int i = 0; i < half; ++i) {
      const double inv = std::pow(rope_theta, -(2.0 * i) / static_cast<double>(dims));
      const double ang = static_cast<double>(pos) * inv;
      const float c = static_cast<float>(std::cos(ang));
      const float s = static_cast<float>(std::sin(ang));
      const float x1 = v[i];
      const float x2 = v[i + half];
      v[i] = x1 * c - x2 * s;
      v[i + half] = x1 * s + x2 * c;
    }
  }

  void ple_embedding_prev(PleWeights& p, uint32_t token, int64_t& p1, int64_t& p2,
                          std::vector<float>& emb) {
    const int ple_dim = static_cast<int>(cfg.ple_embed_dim);
    emb.assign(ple_dim, 0.0f);
    const int64_t tok[3] = {static_cast<int64_t>(token), p1, p1 == eos ? eos : p2};
    const int hpn = static_cast<int>(cfg.heads_per_ngram);
    int64_t mixed = tok[0] * p.mults[0];
    for (int s = 1; s < cfg.ngram_size; ++s) {
      mixed = mixed ^ (tok[s] * p.mults[s]);
      const int head0 = (s - 1) * hpn;
      for (int k = 0; k < hpn; ++k) {
        const int head = head0 + k;
        const int64_t row = mixed % p.sizes[head];
        affine_row(p.ngram[head], static_cast<int>(row), emb.data() + head * p.head_dim);
      }
    }
    p2 = p1;
    p1 = static_cast<int64_t>(token);
  }

  void ple_embedding(PleWeights& p, uint32_t token, std::vector<float>& emb) {
    ple_embedding_prev(p, token, p.prev1, p.prev2, emb);
  }

  void ple_forward(PleWeights& p, const std::vector<float>& h, uint32_t token,
                   std::vector<float>& out) {
    std::vector<float> emb;
    ple_embedding(p, token, emb);

    std::vector<float> klin(hc_dim), key(hc_dim);
    mv_affine(p.key_proj, emb.data(), klin.data());
    norm(klin.data(), p.norm_key.data(), hc_dim, d, eps, key.data());
    std::vector<float> value(d), query(hc_dim);
    mv_affine(p.value_proj, emb.data(), value.data());
    norm(h.data(), p.norm_query.data(), hc_dim, d, eps, query.data());
    std::vector<float> gated(hc_dim);
    for (int c = 0; c < hc; ++c) {
      float g = 0;
      for (int i = 0; i < d; ++i) g += key[c * d + i] * query[c * d + i];
      g /= std::sqrt(static_cast<float>(d));
      const float sg = (g >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::abs(g), 1e-6f));
      const float sig = sigmoid(sg);
      for (int i = 0; i < d; ++i) gated[c * d + i] = sig * value[i];
    }
    const int state_len = static_cast<int>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
    const int K = static_cast<int>(cfg.ple_conv_kernel_size);
    const int dil = static_cast<int>(cfg.ngram_size);
    std::vector<float> conv_out(hc_dim);
    for (int ch = 0; ch < hc_dim; ++ch) {
      float sum = 0;
      for (int j = 0; j < K; ++j) {
        // full rows are state rows [0..state_len-1] then current at state_len.
        const int idx = state_len - (K - 1 - j) * dil;
        const float xv = (idx < state_len) ? p.conv_state[idx * hc_dim + ch] : gated[ch];
        sum += p.conv[ch * K + j] * xv;
      }
      conv_out[ch] = silu(sum);
    }
    // state = last state_len rows of [state, current].
    if (state_len > 1) {
      std::memmove(p.conv_state.data(), p.conv_state.data() + hc_dim,
                   static_cast<size_t>(state_len - 1) * hc_dim * sizeof(float));
    }
    std::memcpy(p.conv_state.data() + static_cast<size_t>(state_len - 1) * hc_dim,
                gated.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    out.resize(hc_dim);
    for (int i = 0; i < hc_dim; ++i) out[i] = gated[i] + conv_out[i];
  }

  void linear_attn_forward(Layer& L, const std::vector<float>& x, std::vector<float>& out) {
    LinearWeights& w = L.lin;
    std::vector<float> qkv(conv_dim), z(value_dim), b(nv), a(nv);
    mv_affine(w.in_qkv, x.data(), qkv.data());
    mv_affine(w.in_z, x.data(), z.data());
    mv_affine(w.in_b, x.data(), b.data());
    mv_affine(w.in_a, x.data(), a.data());
    // causal depthwise conv (K=4) over [state(3), qkv].
    const int K = static_cast<int>(cfg.linear_conv_kernel_dim);
    std::vector<float> conv_out(conv_dim);
    for (int ch = 0; ch < conv_dim; ++ch) {
      float sum = 0;
      for (int j = 0; j < K; ++j) {
        const float xv = (j < K - 1) ? L.conv_state[static_cast<size_t>(j) * conv_dim + ch]
                                     : qkv[ch];
        sum += w.conv[ch * K + j] * xv;
      }
      conv_out[ch] = silu(sum);
    }
    for (int j = 0; j < K - 2; ++j) {
      std::memcpy(L.conv_state.data() + static_cast<size_t>(j) * conv_dim,
                  L.conv_state.data() + static_cast<size_t>(j + 1) * conv_dim,
                  static_cast<size_t>(conv_dim) * sizeof(float));
    }
    std::memcpy(L.conv_state.data() + static_cast<size_t>(K - 2) * conv_dim, qkv.data(),
                static_cast<size_t>(conv_dim) * sizeof(float));

    const float* cv = conv_out.data();
    const float* v = cv + 2 * key_dim;
    std::vector<float> q(static_cast<size_t>(nk) * dk), k(static_cast<size_t>(nk) * dk);
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    const float rms_eps = 1e-6f * inv_scale * inv_scale;
    for (int h = 0; h < nk; ++h) {
      const float* qsrc = cv + h * dk;
      const float* ksrc = cv + key_dim + h * dk;
      float qss = 0, kss = 0;
      for (int i = 0; i < dk; ++i) {
        qss += qsrc[i] * qsrc[i];
        kss += ksrc[i] * ksrc[i];
      }
      const float qr = (inv_scale * inv_scale) / std::sqrt(qss / dk + rms_eps);
      const float kr = inv_scale / std::sqrt(kss / dk + rms_eps);
      for (int i = 0; i < dk; ++i) {
        q[h * dk + i] = qsrc[i] * qr;
        k[h * dk + i] = ksrc[i] * kr;
      }
    }
    std::vector<float> beta(nv), g(nv);
    for (int h = 0; h < nv; ++h) {
      beta[h] = sigmoid(b[h]);
      const float alog = w.a_log[h];
      const float dtb = w.dt_bias[h];
      g[h] = std::exp(-std::exp(alog) * softplus(a[h] + dtb));
    }
    std::vector<float> y(static_cast<size_t>(nv) * dv);
    const int repeat = nv / nk;
    for (int hv = 0; hv < nv; ++hv) {
      const int kh = hv / repeat;
      const float* kp = k.data() + kh * dk;
      const float* qp = q.data() + kh * dk;
      const float gs = g[hv];
      const float bt = beta[hv];
      const float* vp = v + hv * dv;
      float* sp = L.ssm.data() + static_cast<size_t>(hv) * dv * dk;
      for (int dvv = 0; dvv < dv; ++dvv) {
        float* row = sp + static_cast<size_t>(dvv) * dk;
        float kv_mem = 0;
        for (int i = 0; i < dk; ++i) {
          row[i] *= gs;
          kv_mem += row[i] * kp[i];
        }
        const float delta = (vp[dvv] - kv_mem) * bt;
        float yy = 0;
        for (int i = 0; i < dk; ++i) {
          row[i] += kp[i] * delta;
          yy += row[i] * qp[i];
        }
        y[hv * dv + dvv] = yy;
      }
    }
    // RMSNormGated (sigmoid gate z).
    std::vector<float> y2(static_cast<size_t>(nv) * dv);
    for (int h = 0; h < nv; ++h) {
      const float* yp = y.data() + h * dv;
      const float* zp = z.data() + h * dv;
      float ss = 0;
      for (int i = 0; i < dv; ++i) ss += yp[i] * yp[i];
      const float r = 1.0f / std::sqrt(ss / dv + eps);
      for (int i = 0; i < dv; ++i)
        y2[h * dv + i] = yp[i] * r * w.norm[i] * sigmoid(zp[i]);
    }
    out.resize(d);
    mv_affine(w.out, y2.data(), out.data());
  }

  void attn_forward(Layer& L, const std::vector<float>& x, int pos,
                    std::vector<float>& out) {
    AttnWeights& w = L.attn;
    const int qg_dim = n_heads * head_dim * 2;
    std::vector<float> qg(qg_dim), kraw(kv_dim), vraw(kv_dim);
    mv_affine(w.q, x.data(), qg.data());
    mv_affine(w.k, x.data(), kraw.data());
    mv_affine(w.v, x.data(), vraw.data());
    std::vector<float> q(static_cast<size_t>(n_heads) * head_dim);
    std::vector<float> gate(static_cast<size_t>(n_heads) * head_dim);
    for (int h = 0; h < n_heads; ++h) {
      for (int i = 0; i < head_dim; ++i) {
        q[h * head_dim + i] = qg[h * 2 * head_dim + i];
        gate[h * head_dim + i] = qg[h * 2 * head_dim + head_dim + i];
      }
    }
    for (int h = 0; h < n_heads; ++h)
      norm(q.data() + h * head_dim, w.q_norm.data(), head_dim, head_dim, eps,
                    q.data() + h * head_dim);
    std::vector<float> k(kv_dim);
    for (int h = 0; h < n_kv; ++h)
      norm(kraw.data() + h * head_dim, w.k_norm.data(), head_dim, head_dim, eps,
                    k.data() + h * head_dim);
    const int dims = static_cast<int>(std::lround(head_dim * cfg.partial_rotary_factor));
    for (int h = 0; h < n_heads; ++h) apply_rope(q.data() + h * head_dim, dims, pos);
    for (int h = 0; h < n_kv; ++h) apply_rope(k.data() + h * head_dim, dims, pos);
    L.kcache.insert(L.kcache.end(), k.begin(), k.end());
    L.vcache.insert(L.vcache.end(), vraw.begin(), vraw.end());
    const int seq = pos + 1;
    if (static_cast<int>(L.kcache.size()) != seq * kv_dim ||
        static_cast<int>(L.vcache.size()) != seq * kv_dim) {
      // Fresh cache mismatch (e.g. caller reset pos): keep only current step.
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int group = n_heads / n_kv;
    std::vector<float> o(static_cast<size_t>(n_heads) * head_dim);
    std::vector<float> scores(seq);
    for (int h = 0; h < n_heads; ++h) {
      const int kvh = h / group;
      const float* qp = q.data() + h * head_dim;
      float maxs = -1e30f;
      for (int t = 0; t < seq; ++t) {
        const float* kp = L.kcache.data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
        float s = 0;
        for (int i = 0; i < head_dim; ++i) s += qp[i] * kp[i];
        scores[t] = s * scale;
        maxs = std::max(maxs, scores[t]);
      }
      float sum = 0;
      for (int t = 0; t < seq; ++t) {
        scores[t] = std::exp(scores[t] - maxs);
        sum += scores[t];
      }
      float* op = o.data() + h * head_dim;
      for (int i = 0; i < head_dim; ++i) op[i] = 0;
      for (int t = 0; t < seq; ++t) {
        const float pr = scores[t] / sum;
        const float* vp = L.vcache.data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
        for (int i = 0; i < head_dim; ++i) op[i] += pr * vp[i];
      }
    }
    for (size_t i = 0; i < o.size(); ++i) o[i] *= sigmoid(gate[i]);
    out.resize(d);
    mv_affine(w.o, o.data(), out.data());
  }

  void moe_forward(MoeWeights& m, const std::vector<float>& x, std::vector<float>& out) {
    const int E = static_cast<int>(cfg.num_experts);
    const int topk = static_cast<int>(cfg.num_experts_per_tok);
    const int inter = static_cast<int>(cfg.moe_intermediate_size);
    const int sinter = static_cast<int>(cfg.shared_expert_intermediate_size);
    std::vector<float> logits_e(E);
    mv_bf16(m, E, d, x.data(), logits_e.data());
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) {
      if (logits_e[a] != logits_e[b]) return logits_e[a] > logits_e[b];
      return a < b;
    });
    idx.resize(topk);
    float mx = -1e30f;
    for (int j = 0; j < topk; ++j) mx = std::max(mx, logits_e[idx[j]]);
    std::vector<float> wj(topk);
    float sum = 0;
    for (int j = 0; j < topk; ++j) {
      wj[j] = std::exp(logits_e[idx[j]] - mx);
      sum += wj[j];
    }
    for (int j = 0; j < topk; ++j) wj[j] /= sum;
    out.assign(d, 0.0f);
    std::vector<float> hg(inter), hu(inter), oe(d);
    for (int j = 0; j < topk; ++j) {
      const int e = idx[j];
      mv_affine(m.sw_gate[e], x.data(), hg.data());
      mv_affine(m.sw_up[e], x.data(), hu.data());
      for (int i = 0; i < inter; ++i) hg[i] = silu(hg[i]) * hu[i];
      mv_affine(m.sw_down[e], hg.data(), oe.data());
      for (int i = 0; i < d; ++i) out[i] += wj[j] * oe[i];
    }
    // shared expert + sigmoid gate
    mv_affine(m.sh_gate, x.data(), hg.data());
    mv_affine(m.sh_up, x.data(), hu.data());
    for (int i = 0; i < sinter; ++i) hg[i] = silu(hg[i]) * hu[i];
    mv_affine(m.sh_down, hg.data(), oe.data());
    float gs = 0;
    mv_affine(m.sh_scalar, x.data(), &gs);
    const float sg = sigmoid(gs);
    for (int i = 0; i < d; ++i) out[i] += sg * oe[i];
  }

  const std::vector<float>& forward_token_gpu(uint32_t token, int pos) {
    dump_init();
    const bool prof = std::getenv("BOTDEV_PROF") != nullptr;
    auto tp_now = []() { return std::chrono::steady_clock::now(); };
    auto t_start = prof ? tp_now() : std::chrono::steady_clock::time_point{};
    GpuState& G = gs;
    MetalOps& M = *metal;
    if (pos >= G.ctx) {
      std::fprintf(stderr, "[gpu] pos %d >= ctx %d (truncated)\n", pos, G.ctx);
      return logits;
    }
    if (!ensure_kv_cap(G.layers, &G.main_kv_cap, pos + 1, G.ctx) ||
        !ensure_attn_scratch(pos + 1)) {
      err = "kv buffer growth failed";
      return logits;
    }
    affine_row(embed, static_cast<int>(token), d_buf.data());
    std::vector<float> hbuf(static_cast<size_t>(hc_dim));
    for (int c = 0; c < hc; ++c)
      std::memcpy(hbuf.data() + static_cast<size_t>(c) * d, d_buf.data(),
                  static_cast<size_t>(d) * sizeof(float));
    M.write_buffer(G.h, hbuf.data(), 0, hbuf.size() * sizeof(float));
    bool ok = M.begin();
    auto enc = [&](bool r) {
      if (!r) ok = false;
    };
    auto aff = [&](const AffineWeight& w, void* xb, void* yb) {
      enc(M.enc_affine(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off, w.rows,
                       w.in, w.words, w.groups, w.bits, w.group, xb, yb));
    };
    const int E = static_cast<int>(cfg.num_experts);
    const int topk = static_cast<int>(cfg.num_experts_per_tok);
    const int inter = static_cast<int>(cfg.moe_intermediate_size);
    const int sinter = static_cast<int>(cfg.shared_expert_intermediate_size);
    auto expert = [&](const AffineWeight& w, void* xb, void* yb, int x_stride) {
      enc(M.enc_affine_expert(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off,
                              topk, w.rows, w.in, w.words, w.groups, w.bits, w.group, x_stride,
                              G.moe_ids, xb, yb));
    };
    bool pending = false;
    auto hc_gpu = [&](const HcWeights& w, void* hb, void* normw, void* xb, void* injb, bool apply_pending) {
      enc(M.enc_rmsnorm(hb, normw, 1, hc_dim, d, eps, G.normed,
                        apply_pending ? G.y : nullptr,
                        apply_pending ? G.inject : nullptr,
                        apply_pending ? 1 : 0));
      if (apply_pending) pending = false;
      aff(w.down, G.normed, G.down);
      enc(M.enc_silu_scale(G.down, lowrank, static_cast<float>(hc), G.t));
      aff(w.up, G.t, G.up);
      enc(M.enc_hc_combine(G.down, G.up, G.normed, d, hc, lowrank,
                           w.use_combine ? 1 : 0, xb, injb));
    };
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    const float gdn_rms_eps = 1e-6f * inv_scale * inv_scale;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int rotary_dims = static_cast<int>(std::lround(head_dim * cfg.partial_rotary_factor));
    const int ple_k = static_cast<int>(cfg.ple_conv_kernel_size);
    const int ple_dil = static_cast<int>(cfg.ngram_size);
    const int lin_k = static_cast<int>(cfg.linear_conv_kernel_dim);

    const bool dbg = !dump_prefix.empty();
    auto gpu_dump = [&](const std::string& tag, void* buf, size_t n) {
      if (!dbg) return;
      M.end();
      std::vector<float> tmp(n);
      M.read_buffer(buf, tmp.data(), 0, n * sizeof(float));
      dump_vec(tag, tmp.data(), n);
      ok = ok && M.begin();
    };
    for (size_t li = 0; li < layers.size() && ok; ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = G.layers[li];
      const std::string lt = "l" + std::to_string(li);
      if (L.has_ple) {
        ple_embedding(L.ple, token, gpu_emb);
        M.write_buffer(G.ple_emb, gpu_emb.data(), 0, gpu_emb.size() * sizeof(float));
        aff(L.ple.key_proj, G.ple_emb, G.ple_klin);
        enc(M.enc_rmsnorm(G.ple_klin, S.ple_keynorm, 1, hc_dim, d, eps, G.ple_key));
        aff(L.ple.value_proj, G.ple_emb, G.ple_value);
        enc(M.enc_rmsnorm(G.h, S.ple_qnorm, 1, hc_dim, d, eps, G.ple_query,
                          pending ? G.y : nullptr, pending ? G.inject : nullptr, pending ? 1 : 0));
        if (pending) pending = false;
        enc(M.enc_ple_gate(G.ple_key, G.ple_query, d, hc, G.ple_pgate));
        enc(M.enc_ple_apply_conv(G.ple_pgate, G.ple_value, S.ple_state, S.ple_conv, d, hc,
                                 ple_k, ple_dil, G.h, G.ple_gated));
        gpu_dump(lt + "_ple_h", G.h, hc_dim);
      }
      // Attention block.
      hc_gpu(L.attn_hc, G.h, hc_norm_attn[li], G.x, G.inject, pending);
      gpu_dump(lt + "_attn_x", G.x, d);
      gpu_dump(lt + "_attn_inj", G.inject, hc);
      if (L.linear) {
        LinearWeights& w = L.lin;
        aff(w.in_qkv, G.x, G.qkv);
        aff(w.in_z, G.x, G.z);
        aff(w.in_b, G.x, G.b);
        aff(w.in_a, G.x, G.a);
        enc(M.enc_gdn_conv(G.qkv, S.conv_state, S.conv_w, conv_dim, lin_k, G.conv_out));
        enc(M.enc_gdn_norm_qk(G.conv_out, nk, dk, inv_scale, gdn_rms_eps, G.qn, G.kn));
        enc(M.enc_gdn_gates(G.a, G.b, S.a_log, S.dt_bias, nv, G.gg, G.beta));
        enc(M.enc_gdn_step(G.qn, G.kn, G.conv_out, G.gg, G.beta, S.ssm, nk, nv, dk, dv, G.y));
        enc(M.enc_gdn_out_norm(G.y, G.z, S.lin_norm, nv, dv, eps, G.y2));
        aff(w.out, G.y2, G.y);
      } else {
        AttnWeights& w = L.attn;
        enc(M.enc_affine_fused3(w.q, w.k, w.v, G.x, G.qg, G.kraw, G.vraw));
        const bool tq4 = use_tq4();
        const int rp = pos + main_rope_delta;
        enc(M.enc_attn_q_prep(G.qg, S.qnorm, n_heads, head_dim, rotary_dims, rp, rope_theta,
                              eps, G.q, G.gate));
        if (tq4)
          enc(M.enc_attn_k_prep_tq4(G.kraw, G.vraw, S.knorm, n_kv, head_dim, rotary_dims, pos,
                                    rope_theta, eps, S.kcache, S.vcache, rp, rp, rp, 0));
        else
          enc(M.enc_attn_k_prep(G.kraw, G.vraw, S.knorm, n_kv, head_dim, rotary_dims, pos,
                                rope_theta, eps, S.kcache, S.vcache, rp, rp, rp, 0));
        if (w.has_indexer) {
          aff(w.indexer_qk, G.x, G.idx_qk);
          enc(M.enc_qsa_q_prep(G.idx_qk, S.idx_qnorm, G.idx_q, idx_nh, idx_hd, idx_rd, rp,
                               rope_theta, eps));
          enc(M.enc_qsa_k_update(G.idx_qk, S.idx_ring, S.idx_knorm, S.idx_blocks, idx_hd,
                                 idx_rd, pos, rope_theta, eps, rp, rp, rp, 0));
          if (!no_qsa && pos + 1 > idx_budget) {
            const int n_blocks = (pos + 1) / idx_ratio;
            const int k = std::min(idx_budget / idx_ratio, n_blocks);
            enc(M.enc_qsa_score(G.idx_q, S.idx_blocks, G.idx_scores, idx_nh, idx_hd, n_blocks,
                                1.0f / std::sqrt(static_cast<float>(idx_hd))));
            enc(M.enc_qsa_select_list(G.idx_scores, G.idx_list, G.idx_cnt, n_blocks, k, pos));
            if (tq4)
              enc(M.enc_attn_decode_sparse_tq4(G.q, G.gate, S.kcache, S.vcache, n_heads, n_kv,
                                               head_dim, attn_scale, G.attn_scratch,
                                               G.attn_scratch_stride, G.o, G.idx_list, G.idx_cnt));
            else
              enc(M.enc_attn_decode_sparse(G.q, G.gate, S.kcache, S.vcache, n_heads, n_kv,
                                           head_dim, attn_scale, G.attn_scratch,
                                           G.attn_scratch_stride, G.o, G.idx_list, G.idx_cnt));
          } else {
            if (tq4)
              enc(M.enc_attn_decode_tq4(G.q, G.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                        pos + 1, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                        G.o));
            else
              enc(M.enc_attn_decode(G.q, G.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                    pos + 1, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                    G.o));
          }
        } else {
          if (tq4)
            enc(M.enc_attn_decode_tq4(G.q, G.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                      pos + 1, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                      G.o));
          else
            enc(M.enc_attn_decode(G.q, G.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                  pos + 1, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                  G.o));
        }
        aff(w.o, G.o, G.y);
      }
      gpu_dump(lt + "_attn_y", G.y, d);
      if (dbg) {
        enc(M.enc_inject_add(G.h, G.y, G.inject, d, hc));
        gpu_dump(lt + "_h_attn", G.h, hc_dim);
      } else {
        pending = true;
      }
      // MLP block.
      hc_gpu(L.mlp_hc, G.h, hc_norm_mlp[li], G.x, G.inject, pending);
      gpu_dump(lt + "_mlp_x", G.x, d);
      gpu_dump(lt + "_mlp_inj", G.inject, hc);
      MoeWeights& m = L.moe;
      enc(M.enc_bf16(m.gate_shard, m.gate_off, E, d, G.x, G.moe_logits));
      enc(M.enc_moe_top8(G.moe_logits, E, topk, G.moe_ids, G.moe_w));
      expert(m.sw_gate[0], G.x, G.moe_hg, 0);
      expert(m.sw_up[0], G.x, G.moe_hu, 0);
      enc(M.enc_silu_mul(G.moe_hg, G.moe_hu, topk * inter, G.moe_hg));
      expert(m.sw_down[0], G.moe_hg, G.moe_tmp, inter);
      enc(M.enc_affine_fused3(m.sh_gate, m.sh_up, m.sh_scalar, G.x, G.moe_hg, G.moe_hu, G.sh_gate));
      enc(M.enc_silu_mul(G.moe_hg, G.moe_hu, sinter, G.moe_hg));
      aff(m.sh_down, G.moe_hg, G.sh_out);
      enc(M.enc_moe_reduce(G.moe_tmp, G.moe_w, G.sh_out, G.sh_gate, d, topk, G.y));
      gpu_dump(lt + "_mlp_y", G.y, d);
      if (dbg) {
        enc(M.enc_inject_add(G.h, G.y, G.inject, d, hc));
        gpu_dump(lt + "_h_mlp", G.h, hc_dim);
      } else {
        pending = true;
      }
    }
    if (ok) {
      last_token = token;
      last_pos = pos;
      hc_gpu(final_hc, G.h, G.final_norm, G.mixed, G.inject, pending);
      aff(lm_head, G.mixed, G.logits_dev);
    }
    // Capture hc streams for MTP (GPU path) after submit.
    auto t_enc = prof ? tp_now() : std::chrono::steady_clock::time_point{};
    if (!M.end() || !ok) {
      std::fprintf(stderr, "[gpu] forward failed at token %u pos %d\n", token, pos);
    }
    auto t_gpu = prof ? tp_now() : std::chrono::steady_clock::time_point{};
    if (has_mtp && mtp_cache_active && ok) {
      last_h.assign(static_cast<size_t>(hc_dim), 0.0f);
      M.read_buffer(G.h, last_h.data(), 0, static_cast<size_t>(hc_dim) * sizeof(float));
      mtp_populate_cache(last_h, pos);
    }
    logits.resize(vocab);
    M.read_buffer(G.logits_dev, logits.data(), 0, static_cast<size_t>(vocab) * sizeof(float));
    if (prof) {
      auto t_end = tp_now();
      auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr, "[prof] pos=%d encode=%.2fms gpu_wait=%.2fms readback=%.2fms\n",
                   pos, ms(t_start, t_enc), ms(t_enc, t_gpu), ms(t_gpu, t_end));
    }
    return logits;
  }

  static uint32_t argmax_vec(const std::vector<float>& v) {
    uint32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i)
      if (v[i] > v[best]) best = static_cast<uint32_t>(i);
    return best;
  }

  // Batched GPU forward for T items (1..4). Each item has its own token, position,
  // sequence state set and scratch slot. A null state set means the main state
  // (G.layers + L.ple prev tokens). `ctx_cap` is the KV capacity of the state.
  std::vector<std::vector<float>> forward_batch_impl(
      const std::vector<uint32_t>& tokens, const std::vector<int>& positions,
      const std::vector<GpuStateSet*>& states, const std::vector<GpuBatchSlot*>& scratch,
      int ctx_cap, bool all_logits,
      const std::vector<std::array<int, 3>>* pos3d_opt = nullptr,
      const std::vector<const float*>* embed_ovr = nullptr,
      bool compute_logits = true, bool* ok_out = nullptr) {
    if (ok_out) *ok_out = false;
    const int T = static_cast<int>(tokens.size());
    std::vector<std::vector<float>> out(T);
    if (T < 1 || T > 8) return out;
    GpuState& G = gs;
    MetalOps& M = *metal;
    for (int t = 0; t < T; ++t) {
      if (positions[t] < 0 || positions[t] >= ctx_cap) return out;
      if (states[t]) {
        const int sidx = static_cast<int>(states[t] - gs.pool.data());
        if (!ensure_slot_state(sidx)) return out;
        if (!ensure_kv_cap(states[t]->layers, &states[t]->kv_cap, positions[t] + 1,
                           states[t]->ctx))
          return out;
      } else {
        if (!ensure_kv_cap(G.layers, &G.main_kv_cap, positions[t] + 1, G.ctx)) return out;
      }
      if (!ensure_attn_scratch(positions[t] + 1)) return out;
      if (embed_ovr && (*embed_ovr)[t] != nullptr) {
        std::memcpy(d_buf.data(), (*embed_ovr)[t], static_cast<size_t>(d) * sizeof(float));
      } else {
        affine_row(embed, static_cast<int>(tokens[t]), d_buf.data());
      }
      std::vector<float> hb(static_cast<size_t>(hc_dim));
      for (int c = 0; c < hc; ++c)
        std::memcpy(hb.data() + static_cast<size_t>(c) * d, d_buf.data(),
                    static_cast<size_t>(d) * sizeof(float));
      M.write_buffer(scratch[t]->h, hb.data(), 0, hb.size() * sizeof(float));
    }
    bool ok = M.begin();
    auto enc = [&](bool r) {
      if (!r) ok = false;
    };
    auto affw = [&](const AffineWeight& w, void* xb, void* yb) {
      enc(M.enc_affine(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off, w.rows,
                       w.in, w.words, w.groups, w.bits, w.group, xb, yb));
    };
    auto affb_m = [&](const AffineWeight& w, void* GpuBatchSlot::*xm, void* GpuBatchSlot::*ym) {
      void* xs[8];
      void* ys[8];
      for (int i = 0; i < 8; ++i) {
        const int j = i < T ? i : 0;
        xs[i] = scratch[j]->*xm;
        ys[i] = scratch[j]->*ym;
      }
      enc(M.enc_affine_batch(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off,
                             w.rows, w.in, w.words, w.groups, w.bits, w.group, xs, ys, T));
    };
    const int E = static_cast<int>(cfg.num_experts);
    const int topk = static_cast<int>(cfg.num_experts_per_tok);
    const int inter = static_cast<int>(cfg.moe_intermediate_size);
    const int sinter = static_cast<int>(cfg.shared_expert_intermediate_size);
    auto expert = [&](void* ids, const AffineWeight& w, void* xb, void* yb, int xs) {
      enc(M.enc_affine_expert(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off,
                              topk, w.rows, w.in, w.words, w.groups, w.bits, w.group, xs, ids,
                              xb, yb));
    };
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    const float gdn_rms_eps = 1e-6f * inv_scale * inv_scale;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int rotary_dims = static_cast<int>(std::lround(head_dim * cfg.partial_rotary_factor));
    const int ple_k = static_cast<int>(cfg.ple_conv_kernel_size);
    const int ple_dil = static_cast<int>(cfg.ngram_size);
    const int lin_k = static_cast<int>(cfg.linear_conv_kernel_dim);
    for (size_t li = 0; li < layers.size() && ok; ++li) {
      Layer& L = layers[li];
      GpuLayerState& SW = G.layers[li];
      if (L.has_ple) {
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          if (states[t]) {
            ple_embedding_prev(L.ple, tokens[t], states[t]->ple_prev1[li],
                               states[t]->ple_prev2[li], gpu_emb);
          } else {
            ple_embedding(L.ple, tokens[t], gpu_emb);
          }
          M.write_buffer(b.ple_emb, gpu_emb.data(), 0, gpu_emb.size() * sizeof(float));
        }
        affb_m(L.ple.key_proj, &GpuBatchSlot::ple_emb, &GpuBatchSlot::ple_klin);
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          enc(M.enc_rmsnorm(b.ple_klin, SW.ple_keynorm, 1, hc_dim, d, eps, b.ple_key));
        }
        affb_m(L.ple.value_proj, &GpuBatchSlot::ple_emb, &GpuBatchSlot::ple_value);
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          GpuLayerState& S = states[t] ? states[t]->layers[li] : SW;
          enc(M.enc_rmsnorm(b.h, SW.ple_qnorm, 1, hc_dim, d, eps, b.ple_query));
          enc(M.enc_ple_gate(b.ple_key, b.ple_query, d, hc, b.ple_pgate));
          enc(M.enc_ple_apply_conv(b.ple_pgate, b.ple_value, S.ple_state, SW.ple_conv, d, hc,
                                   ple_k, ple_dil, b.h, b.ple_gated));
        }
      }
      // Attention block.
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_rmsnorm(b.h, hc_norm_attn[li], 1, hc_dim, d, eps, b.normed));
      }
      affb_m(L.attn_hc.down, &GpuBatchSlot::normed, &GpuBatchSlot::down);
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_silu_scale(b.down, lowrank, static_cast<float>(hc), b.t));
      }
      affb_m(L.attn_hc.up, &GpuBatchSlot::t, &GpuBatchSlot::up);
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_hc_combine(b.down, b.up, b.normed, d, hc, lowrank,
                             L.attn_hc.use_combine ? 1 : 0, b.x, b.inject));
      }
      if (L.linear) {
        LinearWeights& w = L.lin;
        affb_m(w.in_qkv, &GpuBatchSlot::x, &GpuBatchSlot::qkv);
        affb_m(w.in_z, &GpuBatchSlot::x, &GpuBatchSlot::z);
        affb_m(w.in_b, &GpuBatchSlot::x, &GpuBatchSlot::b);
        affb_m(w.in_a, &GpuBatchSlot::x, &GpuBatchSlot::a);
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          GpuLayerState& S = states[t] ? states[t]->layers[li] : SW;
          enc(M.enc_gdn_conv(b.qkv, S.conv_state, SW.conv_w, conv_dim, lin_k, b.conv_out));
          enc(M.enc_gdn_norm_qk(b.conv_out, nk, dk, inv_scale, gdn_rms_eps, b.qn, b.kn));
          enc(M.enc_gdn_gates(b.a, b.b, SW.a_log, SW.dt_bias, nv, b.gg, b.beta));
          enc(M.enc_gdn_step(b.qn, b.kn, b.conv_out, b.gg, b.beta, S.ssm, nk, nv, dk, dv,
                             b.y));
          enc(M.enc_gdn_out_norm(b.y, b.z, SW.lin_norm, nv, dv, eps, b.y2));
        }
        affb_m(w.out, &GpuBatchSlot::y2, &GpuBatchSlot::y);
      } else {
        AttnWeights& w = L.attn;
        affb_m(w.q, &GpuBatchSlot::x, &GpuBatchSlot::qg);
        affb_m(w.k, &GpuBatchSlot::x, &GpuBatchSlot::kraw);
        affb_m(w.v, &GpuBatchSlot::x, &GpuBatchSlot::vraw);
        if (w.has_indexer) {
          affb_m(w.indexer_qk, &GpuBatchSlot::x, &GpuBatchSlot::idx_qk);
        }
        const bool tq4 = use_tq4();
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          GpuLayerState& S = states[t] ? states[t]->layers[li] : SW;
          const int p = positions[t];
          const int seq = p + 1;
          int rt = p, rh = p, rw = p, mr = 0;
          if (pos3d_opt) {
            rt = (*pos3d_opt)[t][0];
            rh = (*pos3d_opt)[t][1];
            rw = (*pos3d_opt)[t][2];
            mr = (rt != rh || rt != rw) ? 1 : 0;
          } else {
            const int sidx = states[t] ? static_cast<int>(states[t] - gs.pool.data()) : -1;
            const int delta = (sidx >= 0 && sidx < static_cast<int>(slot_rope_delta.size()))
                                  ? slot_rope_delta[sidx]
                                  : main_rope_delta;
            rt = rh = rw = p + delta;
            mr = 0;
          }
          enc(M.enc_attn_q_prep(b.qg, SW.qnorm, n_heads, head_dim, rotary_dims, rt, rope_theta,
                                eps, b.q, b.gate, rh, rw, mr));
          if (tq4)
            enc(M.enc_attn_k_prep_tq4(b.kraw, b.vraw, SW.knorm, n_kv, head_dim, rotary_dims, p,
                                      rope_theta, eps, S.kcache, S.vcache, rt, rh, rw, mr));
          else
            enc(M.enc_attn_k_prep(b.kraw, b.vraw, SW.knorm, n_kv, head_dim, rotary_dims, p,
                                  rope_theta, eps, S.kcache, S.vcache, rt, rh, rw, mr));
          if (w.has_indexer) {
            enc(M.enc_qsa_q_prep(b.idx_qk, SW.idx_qnorm, b.idx_q, idx_nh, idx_hd, idx_rd, rt,
                                 rope_theta, eps, rh, rw, mr));
            enc(M.enc_qsa_k_update(b.idx_qk, S.idx_ring, SW.idx_knorm, S.idx_blocks, idx_hd,
                                   idx_rd, p, rope_theta, eps, rt, rh, rw, mr));
            if (!no_qsa && seq > idx_budget) {
              const int n_blocks = seq / idx_ratio;
              const int k = std::min(idx_budget / idx_ratio, n_blocks);
              enc(M.enc_qsa_score(b.idx_q, S.idx_blocks, b.idx_scores, idx_nh, idx_hd, n_blocks,
                                  1.0f / std::sqrt(static_cast<float>(idx_hd))));
              enc(M.enc_qsa_select_list(b.idx_scores, b.idx_list, b.idx_cnt, n_blocks, k, p));
              if (tq4)
                enc(M.enc_attn_decode_sparse_tq4(b.q, b.gate, S.kcache, S.vcache, n_heads, n_kv,
                                                 head_dim, attn_scale, G.attn_scratch,
                                                 G.attn_scratch_stride, b.o, b.idx_list,
                                                 b.idx_cnt));
              else
                enc(M.enc_attn_decode_sparse(b.q, b.gate, S.kcache, S.vcache, n_heads, n_kv,
                                             head_dim, attn_scale, G.attn_scratch,
                                             G.attn_scratch_stride, b.o, b.idx_list, b.idx_cnt));
            } else {
              if (tq4)
                enc(M.enc_attn_decode_tq4(b.q, b.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                          seq, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                          b.o));
              else
                enc(M.enc_attn_decode(b.q, b.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                      seq, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                      b.o));
            }
          } else {
            if (tq4)
              enc(M.enc_attn_decode_tq4(b.q, b.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                        seq, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                        b.o));
            else
              enc(M.enc_attn_decode(b.q, b.gate, S.kcache, S.vcache, n_heads, n_kv, head_dim,
                                    seq, attn_scale, G.attn_scratch, G.attn_scratch_stride,
                                    b.o));
          }
        }
        affb_m(w.o, &GpuBatchSlot::o, &GpuBatchSlot::y);
      }
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_inject_add(b.h, b.y, b.inject, d, hc));
      }
      // MLP block.
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_rmsnorm(b.h, hc_norm_mlp[li], 1, hc_dim, d, eps, b.normed));
      }
      affb_m(L.mlp_hc.down, &GpuBatchSlot::normed, &GpuBatchSlot::down);
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_silu_scale(b.down, lowrank, static_cast<float>(hc), b.t));
      }
      affb_m(L.mlp_hc.up, &GpuBatchSlot::t, &GpuBatchSlot::up);
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_hc_combine(b.down, b.up, b.normed, d, hc, lowrank,
                             L.mlp_hc.use_combine ? 1 : 0, b.x, b.inject));
      }
      MoeWeights& m = L.moe;
      {
        void* xs[8];
        void* ys[8];
        for (int i = 0; i < 8; ++i) {
          const int j = i < T ? i : 0;
          xs[i] = scratch[j]->x;
          ys[i] = scratch[j]->moe_logits;
        }
        enc(M.enc_bf16_batch(m.gate_shard, m.gate_off, E, d, xs, ys, T));
      }
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_moe_top8(b.moe_logits, E, topk, b.moe_ids, b.moe_w));
        expert(b.moe_ids, m.sw_gate[0], b.x, b.moe_hg, 0);
        expert(b.moe_ids, m.sw_up[0], b.x, b.moe_hu, 0);
        enc(M.enc_silu_mul(b.moe_hg, b.moe_hu, topk * inter, b.moe_hg));
        expert(b.moe_ids, m.sw_down[0], b.moe_hg, b.moe_tmp, inter);
      }
      affb_m(m.sh_gate, &GpuBatchSlot::x, &GpuBatchSlot::moe_hg);
      affb_m(m.sh_up, &GpuBatchSlot::x, &GpuBatchSlot::moe_hu);
      affb_m(m.sh_scalar, &GpuBatchSlot::x, &GpuBatchSlot::sh_gate);
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_silu_mul(b.moe_hg, b.moe_hu, sinter, b.moe_hg));
      }
      affb_m(m.sh_down, &GpuBatchSlot::moe_hg, &GpuBatchSlot::sh_out);
      for (int t = 0; t < T; ++t) {
        GpuBatchSlot& b = *scratch[t];
        enc(M.enc_moe_reduce(b.moe_tmp, b.moe_w, b.sh_out, b.sh_gate, d, topk, b.y));
        enc(M.enc_inject_add(b.h, b.y, b.inject, d, hc));
      }
    }
    if (ok && compute_logits) {
      if (!all_logits) {
        GpuBatchSlot& b = *scratch[T - 1];
        enc(M.enc_rmsnorm(b.h, G.final_norm, 1, hc_dim, d, eps, b.normed));
        affw(final_hc.down, b.normed, b.down);
        enc(M.enc_silu_scale(b.down, lowrank, static_cast<float>(hc), b.t));
        affw(final_hc.up, b.t, b.up);
        enc(M.enc_hc_combine(b.down, b.up, b.normed, d, hc, lowrank, 0, b.x, b.inject));
        affw(lm_head, b.x, b.logits_dev);
      } else {
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          enc(M.enc_rmsnorm(b.h, G.final_norm, 1, hc_dim, d, eps, b.normed));
        }
        affb_m(final_hc.down, &GpuBatchSlot::normed, &GpuBatchSlot::down);
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          enc(M.enc_silu_scale(b.down, lowrank, static_cast<float>(hc), b.t));
        }
        affb_m(final_hc.up, &GpuBatchSlot::t, &GpuBatchSlot::up);
        for (int t = 0; t < T; ++t) {
          GpuBatchSlot& b = *scratch[t];
          enc(M.enc_hc_combine(b.down, b.up, b.normed, d, hc, lowrank, 0, b.x, b.inject));
        }
        affb_m(lm_head, &GpuBatchSlot::x, &GpuBatchSlot::logits_dev);
      }
    }
    if (!M.end() || !ok) {
      std::fprintf(stderr, "[gpu] batch forward failed (T=%d)\n", T);
      return out;
    }
    if (ok_out) *ok_out = true;
    if (!compute_logits) return out;
    if (!all_logits) {
      out[T - 1].resize(vocab);
      M.read_buffer(scratch[T - 1]->logits_dev, out[T - 1].data(), 0,
                    static_cast<size_t>(vocab) * 4);
    } else {
      for (int t = 0; t < T; ++t) {
        out[t].resize(vocab);
        M.read_buffer(scratch[t]->logits_dev, out[t].data(), 0,
                      static_cast<size_t>(vocab) * 4);
      }
    }
    return out;
  }

  // Batched GPU forward for T tokens (1..8) of one sequence at pos..pos+T-1.
  std::vector<std::vector<float>> forward_batch_gpu(const std::vector<uint32_t>& tokens,
                                                    int pos, bool all_logits,
                                                    bool compute_logits = true,
                                                    bool* ok_out = nullptr) {
    const int T = static_cast<int>(tokens.size());
    std::vector<int> positions(static_cast<size_t>(T));
    std::vector<GpuStateSet*> states(static_cast<size_t>(T), nullptr);
    std::vector<GpuBatchSlot*> scratch(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      positions[t] = pos + t;
      scratch[t] = &gs.slots[t];
    }
    return forward_batch_impl(tokens, positions, states, scratch, gs.ctx, all_logits, nullptr,
                              nullptr, compute_logits, ok_out);
  }

  // ---- Continuous batch pool (independent sequence states) ----
  int pool_slot_count() const { return gs.ready ? static_cast<int>(gs.pool.size()) : 0; }
  int pool_slot_ctx() const { return gs.ready && !gs.pool.empty() ? gs.pool[0].ctx : 0; }

  void slot_reset(int s) {
    if (!gs.ready || s < 0 || s >= static_cast<int>(gs.pool.size())) return;
    GpuStateSet& ps = gs.pool[s];
    if (ps.kv_cap > 16384) release_slot_kv(s, false);
    if (ps.state_alloc) {
      std::vector<float> zeros(static_cast<size_t>(nv) * dv * dk, 0.0f);
      std::vector<float> cz(static_cast<size_t>(3) * conv_dim, 0.0f);
      for (size_t li = 0; li < layers.size(); ++li) {
        Layer& L = layers[li];
        GpuLayerState& S = ps.layers[li];
        if (L.linear) {
          metal->write_buffer(S.conv_state, cz.data(), 0, cz.size() * sizeof(float));
          metal->write_buffer(S.ssm, zeros.data(), 0, zeros.size() * sizeof(float));
        }
        if (L.has_ple) {
          const size_t slen = static_cast<size_t>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
          std::vector<float> pz(slen * hc_dim, 0.0f);
          metal->write_buffer(S.ple_state, pz.data(), 0, pz.size() * sizeof(float));
          ps.ple_prev1[li] = eos;
          ps.ple_prev2[li] = eos;
        }
      }
    }
    if (slot_pos[s] == 0 && mtp_track_slot == s) slot_mtp_logits.clear();
    slot_pos[s] = 0;
    if (s < static_cast<int>(slot_rope_delta.size())) slot_rope_delta[s] = 0;
    if (mtp_track_slot == s) mtp_track_slot = -1;
  }

  // Prefill up to 8 tokens of one sequence on a pool slot.
  // When need_logits=false, skips final norm/lm_head and logits readback.
  std::vector<float> slot_prefill(int s, const std::vector<uint32_t>& tokens,
                                  bool need_logits = true, bool* ok_out = nullptr) {
    if (ok_out) *ok_out = false;
    std::vector<float> none;
    if (!use_metal || !gs.ready || s < 0 || s >= static_cast<int>(gs.pool.size())) return none;
    const int T = static_cast<int>(tokens.size());
    if (T < 1 || T > 8) return none;
    GpuStateSet* ps = &gs.pool[s];
    const int p0 = slot_pos[s];
    if (p0 + T > ps->ctx) return none;
    std::vector<int> positions(static_cast<size_t>(T));
    std::vector<GpuStateSet*> states(static_cast<size_t>(T), ps);
    std::vector<GpuBatchSlot*> scratch(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      positions[t] = p0 + t;
      scratch[t] = &gs.slots[t];
    }
    bool fwd_ok = false;
    auto res = forward_batch_impl(tokens, positions, states, scratch, ps->ctx, false, nullptr,
                                  nullptr, need_logits, &fwd_ok);
    if (!fwd_ok || (need_logits && res[T - 1].empty())) return none;
    if (has_mtp && mtp_track_slot == s) {
      if (p0 + T > 4096) {
        // Avoid O(N^2) dense MTP attention and oversized MTP KV on long contexts.
        mtp_track_slot = -1;
      } else {
        std::vector<float> ml;
        bool mtp_ok = true;
        for (int i = 0; i < T; ++i) {
          const bool want_ml = need_logits && (i == T - 1);
          if (!mtp_step_gpu(tokens[i], p0 + i, gs.slots[i].h, ml, want_ml)) {
            mtp_ok = false;
            break;
          }
        }
        if (mtp_ok) {
          if (need_logits) slot_mtp_logits = std::move(ml);
        } else {
          mtp_track_slot = -1;
        }
      }
    }
    slot_pos[s] = p0 + T;
    if (ok_out) *ok_out = true;
    if (!need_logits) return none;
    logits = res[T - 1];
    return res[T - 1];
  }

  // One decode token for each given pool slot (1..4 independent sequences).
  std::vector<float> forward_multimodal(const std::vector<uint32_t>& tokens,
                                        const std::vector<std::array<int, 3>>& pos3d,
                                        const std::vector<const float*>& embed_overrides,
                                        int kv_pos) {
    std::vector<float> none;
    if (!use_metal || !gs.ready || tokens.empty() || pos3d.size() != tokens.size() ||
        embed_overrides.size() != tokens.size())
      return none;
    int off = 0;
    std::vector<float> last_lg;
    while (off < static_cast<int>(tokens.size())) {
      const int T = std::min(8, static_cast<int>(tokens.size()) - off);
      std::vector<uint32_t> ct(tokens.begin() + off, tokens.begin() + off + T);
      std::vector<std::array<int, 3>> cp(pos3d.begin() + off, pos3d.begin() + off + T);
      std::vector<const float*> ce(embed_overrides.begin() + off, embed_overrides.begin() + off + T);
      std::vector<int> positions(static_cast<size_t>(T));
      std::vector<GpuStateSet*> states(static_cast<size_t>(T), nullptr);
      std::vector<GpuBatchSlot*> scratch(static_cast<size_t>(T));
      for (int t = 0; t < T; ++t) {
        positions[t] = kv_pos + off + t;
        scratch[t] = &gs.slots[t];
      }
      const bool want_lg = (off + T >= static_cast<int>(tokens.size()));
      bool fwd_ok = false;
      auto res = forward_batch_impl(ct, positions, states, scratch, gs.ctx, false, &cp, &ce,
                                    want_lg, &fwd_ok);
      if (!fwd_ok || (want_lg && res[T - 1].empty())) return none;
      if (want_lg) last_lg = std::move(res[T - 1]);
      off += T;
    }
    logits = last_lg;
    return last_lg;
  }

  std::vector<float> slot_prefill_multimodal(int s, const std::vector<uint32_t>& tokens,
                                             const std::vector<std::array<int, 3>>& pos3d,
                                             const std::vector<const float*>& embed_overrides,
                                             bool need_logits = true, bool* ok_out = nullptr) {
    if (ok_out) *ok_out = false;
    std::vector<float> none;
    if (!use_metal || !gs.ready || s < 0 || s >= static_cast<int>(gs.pool.size())) return none;
    if (tokens.empty() || pos3d.size() != tokens.size() || embed_overrides.size() != tokens.size())
      return none;
    GpuStateSet* ps = &gs.pool[s];
    const int p0 = slot_pos[s];
    if (p0 + static_cast<int>(tokens.size()) > ps->ctx) return none;
    int off = 0;
    std::vector<float> last_lg;
    while (off < static_cast<int>(tokens.size())) {
      const int T = std::min(8, static_cast<int>(tokens.size()) - off);
      std::vector<uint32_t> ct(tokens.begin() + off, tokens.begin() + off + T);
      std::vector<std::array<int, 3>> cp(pos3d.begin() + off, pos3d.begin() + off + T);
      std::vector<const float*> ce(embed_overrides.begin() + off, embed_overrides.begin() + off + T);
      std::vector<int> positions(static_cast<size_t>(T));
      std::vector<GpuStateSet*> states(static_cast<size_t>(T), ps);
      std::vector<GpuBatchSlot*> scratch(static_cast<size_t>(T));
      for (int t = 0; t < T; ++t) {
        positions[t] = p0 + off + t;
        scratch[t] = &gs.slots[t];
      }
      const bool want_lg = need_logits && (off + T >= static_cast<int>(tokens.size()));
      bool fwd_ok = false;
      auto res = forward_batch_impl(ct, positions, states, scratch, ps->ctx, false, &cp, &ce,
                                    want_lg, &fwd_ok);
      if (!fwd_ok || (want_lg && res[T - 1].empty())) return none;
      if (want_lg) last_lg = std::move(res[T - 1]);
      off += T;
    }
    slot_pos[s] = p0 + static_cast<int>(tokens.size());
    if (ok_out) *ok_out = true;
    if (!need_logits) return none;
    logits = last_lg;
    return last_lg;
  }

  std::vector<std::vector<float>> slot_step(const std::vector<int>& slots,
                                            const std::vector<uint32_t>& tokens) {
    const int T = static_cast<int>(slots.size());
    std::vector<std::vector<float>> out(static_cast<size_t>(T));
    if (!use_metal || !gs.ready || T < 1 || T > 8 || tokens.size() != slots.size()) return out;
    std::vector<int> positions(static_cast<size_t>(T));
    std::vector<GpuStateSet*> states(static_cast<size_t>(T));
    std::vector<GpuBatchSlot*> scratch(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      const int s = slots[t];
      if (s < 0 || s >= static_cast<int>(gs.pool.size())) return out;
      if (slot_pos[s] >= gs.pool[s].ctx) return out;
      positions[t] = slot_pos[s];
      states[t] = &gs.pool[s];
      scratch[t] = &gs.slots[t];
    }
    out = forward_batch_impl(tokens, positions, states, scratch, gs.pool[slots[0]].ctx, true);
    if (!out[0].empty()) {
      for (int t = 0; t < T; ++t) slot_pos[slots[t]] = positions[t] + 1;
    }
    return out;
  }

  int slot_position(int s) const {
    if (s < 0 || s >= static_cast<int>(slot_pos.size())) return 0;
    return slot_pos[s];
  }

  // One MTP layer step on the GPU: consumes token + hidden hsrc at position pos,
  // appends to the MTP KV cache, leaves its layer hidden in G.mtp_h and returns logits.
  bool mtp_step_gpu(uint32_t token, int pos, void* hsrc, std::vector<float>& out_logits,
                    bool compute_logits = true) {
    out_logits.clear();
    if (!has_mtp) return false;
    GpuState& G = gs;
    MetalOps& M = *metal;
    if (pos < 0 || pos >= G.ctx) return false;
    if (!ensure_mtp_kv_cap(pos + 1) || !ensure_attn_scratch(pos + 1)) return false;
    MtpWeights& m = mtp;
    affine_row(embed, static_cast<int>(token), d_buf.data());
    M.write_buffer(G.mtp_emb, d_buf.data(), 0, static_cast<size_t>(d) * 4);
    bool ok = M.begin();
    auto enc = [&](bool r) {
      if (!r) ok = false;
    };
    auto aff = [&](const AffineWeight& w, void* xb, void* yb, size_t xo = 0, size_t yo = 0) {
      enc(M.enc_affine(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off, w.rows,
                       w.in, w.words, w.groups, w.bits, w.group, xb, yb, xo, yo));
    };
    const int E = static_cast<int>(cfg.num_experts);
    const int topk = static_cast<int>(cfg.num_experts_per_tok);
    const int inter = static_cast<int>(cfg.moe_intermediate_size);
    const int sinter = static_cast<int>(cfg.shared_expert_intermediate_size);
    enc(M.enc_rmsnorm(G.mtp_emb, G.mtp_norm_embed, 1, d, d, eps, G.mtp_ne));
    aff(m.fc_embedding, G.mtp_ne, G.mtp_fce);
    enc(M.enc_rmsnorm(hsrc, G.mtp_norm_hidden, 1, hc_dim, d, eps, G.mtp_normed));
    for (int c = 0; c < hc; ++c) {
      const size_t off = static_cast<size_t>(c) * d * 4;
      aff(m.fc_hidden, G.mtp_normed, G.mtp_h, off, off);
    }
    enc(M.enc_add_bcast4(G.mtp_h, G.mtp_fce, d, hc));
    auto mtp_hc = [&](const HcWeights& w, void* normw, void* xb, void* injb) {
      enc(M.enc_rmsnorm(G.mtp_h, normw, 1, hc_dim, d, eps, G.mtp_normed));
      aff(w.down, G.mtp_normed, G.mtp_down);
      enc(M.enc_silu_scale(G.mtp_down, lowrank, static_cast<float>(hc), G.mtp_t));
      aff(w.up, G.mtp_t, G.mtp_up);
      const int has = w.use_combine ? (w.separate_inject ? 2 : 1) : 0;
      if (w.separate_inject) aff(w.inject, G.mtp_normed, G.mtp_injraw);
      enc(M.enc_hc_combine(G.mtp_down, G.mtp_up, G.mtp_normed, d, hc, lowrank, has, xb, injb,
                           w.separate_inject ? G.mtp_injraw : nullptr));
    };
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int rotary_dims = static_cast<int>(std::lround(head_dim * cfg.partial_rotary_factor));
    // Attention block.
    mtp_hc(m.attn_hc, G.mtp_attn_norm, G.mtp_x, G.mtp_inject);
    aff(m.attn.q, G.mtp_x, G.mtp_qg);
    aff(m.attn.k, G.mtp_x, G.mtp_kraw);
    aff(m.attn.v, G.mtp_x, G.mtp_vraw);
    const bool tq4 = use_tq4();
    enc(M.enc_attn_q_prep(G.mtp_qg, G.mtp_qnorm, n_heads, head_dim, rotary_dims, pos,
                          rope_theta, eps, G.mtp_q, G.mtp_gate));
    if (tq4)
      enc(M.enc_attn_k_prep_tq4(G.mtp_kraw, G.mtp_vraw, G.mtp_knorm, n_kv, head_dim, rotary_dims,
                                pos, rope_theta, eps, G.mtp_kcache, G.mtp_vcache));
    else
      enc(M.enc_attn_k_prep(G.mtp_kraw, G.mtp_vraw, G.mtp_knorm, n_kv, head_dim, rotary_dims,
                            pos, rope_theta, eps, G.mtp_kcache, G.mtp_vcache));
    if (m.attn.has_indexer) {
      aff(m.attn.indexer_qk, G.mtp_x, G.mtp_idx_qk);
      enc(M.enc_qsa_q_prep(G.mtp_idx_qk, G.mtp_idx_qnorm, G.mtp_idx_q, idx_nh, idx_hd, idx_rd,
                           pos, rope_theta, eps));
      enc(M.enc_qsa_k_update(G.mtp_idx_qk, G.mtp_idx_ring, G.mtp_idx_knorm, G.mtp_idx_blocks,
                             idx_hd, idx_rd, pos, rope_theta, eps));
      if (!no_qsa && pos + 1 > idx_budget) {
        const int n_blocks = (pos + 1) / idx_ratio;
        const int k = std::min(idx_budget / idx_ratio, n_blocks);
        enc(M.enc_qsa_score(G.mtp_idx_q, G.mtp_idx_blocks, G.mtp_idx_scores, idx_nh, idx_hd,
                            n_blocks, 1.0f / std::sqrt(static_cast<float>(idx_hd))));
        enc(M.enc_qsa_select_list(G.mtp_idx_scores, G.mtp_idx_list, G.mtp_idx_cnt, n_blocks, k,
                                  pos));
        if (tq4)
          enc(M.enc_attn_decode_sparse_tq4(G.mtp_q, G.mtp_gate, G.mtp_kcache, G.mtp_vcache, n_heads,
                                           n_kv, head_dim, attn_scale, G.attn_scratch,
                                           G.attn_scratch_stride, G.mtp_o, G.mtp_idx_list,
                                           G.mtp_idx_cnt));
        else
          enc(M.enc_attn_decode_sparse(G.mtp_q, G.mtp_gate, G.mtp_kcache, G.mtp_vcache, n_heads,
                                       n_kv, head_dim, attn_scale, G.attn_scratch,
                                       G.attn_scratch_stride, G.mtp_o, G.mtp_idx_list,
                                       G.mtp_idx_cnt));
      } else {
        if (tq4)
          enc(M.enc_attn_decode_tq4(G.mtp_q, G.mtp_gate, G.mtp_kcache, G.mtp_vcache, n_heads, n_kv,
                                    head_dim, pos + 1, attn_scale, G.attn_scratch,
                                    G.attn_scratch_stride, G.mtp_o));
        else
          enc(M.enc_attn_decode(G.mtp_q, G.mtp_gate, G.mtp_kcache, G.mtp_vcache, n_heads, n_kv,
                                head_dim, pos + 1, attn_scale, G.attn_scratch,
                                G.attn_scratch_stride, G.mtp_o));
      }
    } else {
      if (tq4)
        enc(M.enc_attn_decode_tq4(G.mtp_q, G.mtp_gate, G.mtp_kcache, G.mtp_vcache, n_heads, n_kv,
                                  head_dim, pos + 1, attn_scale, G.attn_scratch,
                                  G.attn_scratch_stride, G.mtp_o));
      else
        enc(M.enc_attn_decode(G.mtp_q, G.mtp_gate, G.mtp_kcache, G.mtp_vcache, n_heads, n_kv,
                              head_dim, pos + 1, attn_scale, G.attn_scratch,
                              G.attn_scratch_stride, G.mtp_o));
    }
    aff(m.attn.o, G.mtp_o, G.mtp_y);
    enc(M.enc_inject_add(G.mtp_h, G.mtp_y, G.mtp_inject, d, hc));
    // MLP block.
    mtp_hc(m.mlp_hc, G.mtp_mlp_norm, G.mtp_x, G.mtp_inject);
    enc(M.enc_bf16(m.moe.gate_shard, m.moe.gate_off, E, d, G.mtp_x, G.moe_logits));
    enc(M.enc_moe_top8(G.moe_logits, E, topk, G.moe_ids, G.moe_w));
    auto mexpert = [&](const AffineWeight& w, void* xb, void* yb, int xs) {
      enc(M.enc_affine_expert(w.w_shard, w.w_off, w.s_shard, w.s_off, w.b_shard, w.b_off,
                              topk, w.rows, w.in, w.words, w.groups, w.bits, w.group, xs,
                              G.moe_ids, xb, yb));
    };
    mexpert(m.moe.sw_gate[0], G.mtp_x, G.moe_hg, 0);
    mexpert(m.moe.sw_up[0], G.mtp_x, G.moe_hu, 0);
    enc(M.enc_silu_mul(G.moe_hg, G.moe_hu, topk * inter, G.moe_hg));
    mexpert(m.moe.sw_down[0], G.moe_hg, G.moe_tmp, inter);
    enc(M.enc_affine_fused3(m.moe.sh_gate, m.moe.sh_up, m.moe.sh_scalar, G.mtp_x, G.moe_hg,
                            G.moe_hu, G.sh_gate));
    enc(M.enc_silu_mul(G.moe_hg, G.moe_hu, sinter, G.moe_hg));
    aff(m.moe.sh_down, G.moe_hg, G.sh_out);
    enc(M.enc_moe_reduce(G.moe_tmp, G.moe_w, G.sh_out, G.sh_gate, d, topk, G.mtp_y));
    enc(M.enc_inject_add(G.mtp_h, G.mtp_y, G.mtp_inject, d, hc));
    // Final mixer + lm_head.
    if (compute_logits) {
      mtp_hc(m.hc, G.mtp_final_norm, G.mtp_x, G.mtp_inject);
      aff(lm_head, G.mtp_x, G.logits_dev);
    }
    if (!M.end() || !ok) {
      std::fprintf(stderr, "[gpu] mtp step failed (pos=%d)\n", pos);
      return false;
    }
    if (compute_logits) {
      out_logits.resize(vocab);
      M.read_buffer(G.logits_dev, out_logits.data(), 0, static_cast<size_t>(vocab) * 4);
    }
    return true;
  }

  bool spec_snapshot() {
    GpuState& G = gs;
    MetalOps& M = *metal;
    bool ok = M.begin();
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = G.layers[li];
      if (L.linear) {
        if (!M.enc_copy_f32(G.snap_conv[li], S.conv_state, 3 * conv_dim)) ok = false;
        if (!M.enc_copy_f32(G.snap_ssm[li], S.ssm, nv * dv * dk)) ok = false;
      }
      if (L.has_ple) {
        if (!M.enc_copy_f32(G.snap_ple[li], S.ple_state, slen_count() * hc_dim)) ok = false;
      }
    }
    if (!M.end()) ok = false;
    snap_ple_prev.clear();
    for (Layer& L : layers)
      if (L.has_ple) snap_ple_prev.emplace_back(L.ple.prev1, L.ple.prev2);
    return ok;
  }

  int slen_count() const {
    return static_cast<int>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);
  }

  bool spec_restore() {
    GpuState& G = gs;
    MetalOps& M = *metal;
    bool ok = M.begin();
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = G.layers[li];
      if (L.linear) {
        if (!M.enc_copy_f32(S.conv_state, G.snap_conv[li], 3 * conv_dim)) ok = false;
        if (!M.enc_copy_f32(S.ssm, G.snap_ssm[li], nv * dv * dk)) ok = false;
      }
      if (L.has_ple) {
        if (!M.enc_copy_f32(S.ple_state, G.snap_ple[li], slen_count() * hc_dim)) ok = false;
      }
    }
    if (!M.end()) ok = false;
    size_t k = 0;
    for (Layer& L : layers)
      if (L.has_ple && k < snap_ple_prev.size()) {
        L.ple.prev1 = snap_ple_prev[k].first;
        L.ple.prev2 = snap_ple_prev[k].second;
        ++k;
      }
    return ok;
  }

  bool spec_prefill_gpu(const std::vector<uint32_t>& ids) {
    GpuState& G = gs;
    std::vector<float> ml;
    const int total = static_cast<int>(ids.size());
    int pos = 0;
    spec_pos = 0;
    while (pos < total) {
      const int T = std::min(8, total - pos);
      const bool is_last = (pos + T == total);
      if (T == 1) {
        const uint32_t tk = ids[pos];
        const std::vector<float>& lg = forward_token_gpu(tk, pos);
        if (lg.empty()) return false;
        spec_logits = lg;
        if (!mtp_step_gpu(tk, pos, G.h, ml, is_last)) return false;
        if (is_last) spec_mtp_logits = ml;
        pos += 1;
        continue;
      }
      std::vector<uint32_t> chunk(ids.begin() + pos, ids.begin() + pos + T);
      bool fwd_ok = false;
      auto res = forward_batch_gpu(chunk, pos, false, is_last, &fwd_ok);
      if (!fwd_ok || (is_last && res[T - 1].empty())) return false;
      if (is_last) spec_logits = res[T - 1];
      for (int i = 0; i < T; ++i) {
        const bool want_ml = is_last && (i == T - 1);
        if (!mtp_step_gpu(chunk[i], pos + i, G.slots[i].h, ml, want_ml)) return false;
      }
      if (is_last) spec_mtp_logits = ml;
      pos += T;
    }
    spec_pos = static_cast<int>(ids.size());
    if (!ids.empty()) spec_last_token = ids.back();
    logits = spec_logits;
    return true;
  }

  std::vector<uint32_t> spec_step_gpu(int depth) {
    std::vector<uint32_t> out;
    GpuState& G = gs;
    if (depth < 1) depth = 1;
    if (depth > 4) depth = 4;
    int K = std::min(depth, G.ctx - spec_pos);
    if (K < 1 || spec_mtp_logits.empty() || spec_logits.empty()) return out;
    const bool sprof = std::getenv("BOTDEV_SPEC_PROF") != nullptr;
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = sprof ? now() : std::chrono::steady_clock::time_point{};
    std::vector<uint32_t> drafts;
    drafts.push_back(argmax_vec(spec_mtp_logits));
    std::vector<float> ml;
    for (int j = 1; j < K; ++j) {
      if (!mtp_step_gpu(drafts[j - 1], spec_pos - 1 + j, G.mtp_h, ml)) break;
      drafts.push_back(argmax_vec(ml));
    }
    K = static_cast<int>(drafts.size());
    if (K < 1) return out;
    auto t1 = sprof ? now() : std::chrono::steady_clock::time_point{};
    if (!spec_snapshot()) return out;
    auto vlog = forward_batch_gpu(drafts, spec_pos, true);
    auto t2 = sprof ? now() : std::chrono::steady_clock::time_point{};
    if (static_cast<int>(vlog.size()) != K || vlog[K - 1].empty()) return out;
    int a = 0;
    uint32_t corr = 0;
    bool mismatch = false;
    for (int i = 0; i < K; ++i) {
      const std::vector<float>& lg = (i == 0) ? spec_logits : vlog[i - 1];
      const uint32_t mp = argmax_vec(lg);
      if (mp == drafts[i]) {
        ++a;
      } else {
        mismatch = true;
        corr = mp;
        break;
      }
    }
    std::vector<uint32_t> committed;
    if (!mismatch) {
      committed = drafts;
      spec_logits = vlog[K - 1];
      for (int i = 0; i < K; ++i) {
        if (!mtp_step_gpu(committed[i], spec_pos + i, G.slots[i].h, ml)) return out;
      }
      spec_mtp_logits = ml;
      spec_pos += K;
    } else {
      for (int i = 0; i < a; ++i) committed.push_back(drafts[i]);
      committed.push_back(corr);
      if (!spec_restore()) return out;
      const int nc = static_cast<int>(committed.size());
      if (nc == 1) {
        const std::vector<float>& lg = forward_token_gpu(committed[0], spec_pos);
        if (lg.empty()) return out;
        spec_logits = lg;
        if (!mtp_step_gpu(committed[0], spec_pos, G.h, ml)) return out;
      } else {
        auto rlog = forward_batch_gpu(committed, spec_pos, false);
        if (rlog[nc - 1].empty()) return out;
        spec_logits = rlog[nc - 1];
        for (int i = 0; i < nc; ++i) {
          if (!mtp_step_gpu(committed[i], spec_pos + i, G.slots[i].h, ml)) return out;
        }
      }
      spec_mtp_logits = ml;
      spec_pos += nc;
    }
    if (sprof) {
      auto t3 = now();
      std::fprintf(stderr, "[spec] K=%d a=%d draft=%.1fms verify=%.1fms commit=%.1fms\n", K, a,
                   ms(t0, t1), ms(t1, t2), ms(t2, t3));
    }
    spec_drafted += K;
    spec_accepted += a;
    spec_last_token = committed.back();
    logits = spec_logits;
    out = committed;
    return out;
  }

  bool spec_snapshot_set(std::vector<GpuLayerState>& lyr,
                         const std::vector<int64_t>& ple_p1,
                         const std::vector<int64_t>& ple_p2) {
    GpuState& G = gs;
    MetalOps& M = *metal;
    bool ok = M.begin();
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = lyr[li];
      if (L.linear) {
        if (!M.enc_copy_f32(G.snap_conv[li], S.conv_state, 3 * conv_dim)) ok = false;
        if (!M.enc_copy_f32(G.snap_ssm[li], S.ssm, nv * dv * dk)) ok = false;
      }
      if (L.has_ple) {
        if (!M.enc_copy_f32(G.snap_ple[li], S.ple_state, slen_count() * hc_dim)) ok = false;
      }
    }
    if (!M.end()) ok = false;
    snap_ple_prev.clear();
    for (size_t li = 0; li < layers.size(); ++li)
      if (layers[li].has_ple) snap_ple_prev.emplace_back(ple_p1[li], ple_p2[li]);
    return ok;
  }

  bool spec_restore_set(std::vector<GpuLayerState>& lyr,
                        std::vector<int64_t>& ple_p1,
                        std::vector<int64_t>& ple_p2) {
    GpuState& G = gs;
    MetalOps& M = *metal;
    bool ok = M.begin();
    for (size_t li = 0; li < layers.size(); ++li) {
      Layer& L = layers[li];
      GpuLayerState& S = lyr[li];
      if (L.linear) {
        if (!M.enc_copy_f32(S.conv_state, G.snap_conv[li], 3 * conv_dim)) ok = false;
        if (!M.enc_copy_f32(S.ssm, G.snap_ssm[li], nv * dv * dk)) ok = false;
      }
      if (L.has_ple) {
        if (!M.enc_copy_f32(S.ple_state, G.snap_ple[li], slen_count() * hc_dim)) ok = false;
      }
    }
    if (!M.end()) ok = false;
    size_t k = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
      if (layers[li].has_ple && k < snap_ple_prev.size()) {
        ple_p1[li] = snap_ple_prev[k].first;
        ple_p2[li] = snap_ple_prev[k].second;
        ++k;
      }
    }
    return ok;
  }

  std::vector<uint32_t> slot_spec_step(int s, const std::vector<float>& cur_logits, int depth,
                                       std::vector<float>& out_next_logits) {
    std::vector<uint32_t> out;
    out_next_logits.clear();
    if (!use_metal || !gs.ready || !has_mtp || s < 0 || s >= static_cast<int>(gs.pool.size()))
      return out;
    if (mtp_track_slot != s || slot_mtp_logits.empty() || cur_logits.empty()) return out;
    GpuState& G = gs;
    GpuStateSet& ps = G.pool[s];
    const int p0 = slot_pos[s];
    if (p0 >= 4096) return out;
    if (depth < 1) depth = 1;
    if (depth > 4) depth = 4;
    int K = std::min(depth, ps.ctx - p0);
    if (K < 1) return out;
    std::vector<uint32_t> drafts;
    drafts.push_back(argmax_vec(slot_mtp_logits));
    std::vector<float> ml;
    for (int j = 1; j < K; ++j) {
      if (!mtp_step_gpu(drafts[j - 1], p0 - 1 + j, G.mtp_h, ml)) break;
      drafts.push_back(argmax_vec(ml));
    }
    K = static_cast<int>(drafts.size());
    if (K < 1) return out;
    if (!spec_snapshot_set(ps.layers, ps.ple_prev1, ps.ple_prev2)) return out;
    std::vector<int> positions(static_cast<size_t>(K));
    std::vector<GpuStateSet*> states(static_cast<size_t>(K), &ps);
    std::vector<GpuBatchSlot*> scratch(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
      positions[i] = p0 + i;
      scratch[i] = &G.slots[i];
    }
    auto vlog = forward_batch_impl(drafts, positions, states, scratch, ps.ctx, true);
    if (static_cast<int>(vlog.size()) != K || vlog[K - 1].empty()) {
      spec_restore_set(ps.layers, ps.ple_prev1, ps.ple_prev2);
      return out;
    }
    int a = 0;
    uint32_t corr = 0;
    bool mismatch = false;
    for (int i = 0; i < K; ++i) {
      const std::vector<float>& lg = (i == 0) ? cur_logits : vlog[i - 1];
      const uint32_t mp = argmax_vec(lg);
      if (mp == drafts[i]) {
        ++a;
      } else {
        mismatch = true;
        corr = mp;
        break;
      }
    }
    std::vector<uint32_t> committed;
    if (!mismatch) {
      committed = drafts;
      out_next_logits = std::move(vlog[K - 1]);
      for (int i = 0; i < K; ++i) {
        if (!mtp_step_gpu(committed[i], p0 + i, G.slots[i].h, ml, i == K - 1)) {
          mtp_track_slot = -1;
          break;
        }
      }
      slot_mtp_logits = std::move(ml);
      slot_pos[s] = p0 + K;
    } else {
      for (int i = 0; i < a; ++i) committed.push_back(drafts[i]);
      committed.push_back(corr);
      if (!spec_restore_set(ps.layers, ps.ple_prev1, ps.ple_prev2)) return out;
      const int nc = static_cast<int>(committed.size());
      std::vector<int> cpos(static_cast<size_t>(nc));
      std::vector<GpuStateSet*> cstates(static_cast<size_t>(nc), &ps);
      std::vector<GpuBatchSlot*> cscratch(static_cast<size_t>(nc));
      for (int i = 0; i < nc; ++i) {
        cpos[i] = p0 + i;
        cscratch[i] = &G.slots[i];
      }
      auto rlog = forward_batch_impl(committed, cpos, cstates, cscratch, ps.ctx, false);
      if (rlog[nc - 1].empty()) return out;
      out_next_logits = std::move(rlog[nc - 1]);
      for (int i = 0; i < nc; ++i) {
        if (!mtp_step_gpu(committed[i], p0 + i, G.slots[i].h, ml, i == nc - 1)) {
          mtp_track_slot = -1;
          break;
        }
      }
      slot_mtp_logits = std::move(ml);
      slot_pos[s] = p0 + nc;
    }
    spec_drafted += K;
    spec_accepted += a;
    logits = out_next_logits;
    return committed;
  }

  const std::vector<float>& forward_token(uint32_t token, int pos) {
    dump_init();
    if (use_metal && gs.ready) return forward_token_gpu(token, pos);
    std::vector<float> h(hc_dim);
    affine_row(embed, static_cast<int>(token), d_buf.data());
    for (int c = 0; c < hc; ++c)
      std::memcpy(h.data() + c * d, d_buf.data(), static_cast<size_t>(d) * sizeof(float));
    std::vector<float> x, inject, y;
    const bool dbg = !dump_prefix.empty();
    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
      Layer& L = layers[li];
      const std::string lt = "l" + std::to_string(li);
      if (L.has_ple) {
        ple_forward(L.ple, h, token, y);
        for (int i = 0; i < hc_dim; ++i) h[i] += y[i];
        if (dbg) dump_vec(lt + "_ple_h", h.data(), hc_dim);
      }
      // attention block
      hc_forward(L.attn_hc, h, x, inject);
      if (dbg) {
        dump_vec(lt + "_attn_x", x.data(), d);
        dump_vec(lt + "_attn_inj", inject.data(), hc);
      }
      if (L.linear)
        linear_attn_forward(L, x, y);
      else
        attn_forward(L, x, pos, y);
      if (dbg) dump_vec(lt + "_attn_y", y.data(), d);
      for (int c = 0; c < hc; ++c)
        for (int i = 0; i < d; ++i) h[c * d + i] += y[i] * inject[c];
      if (dbg) dump_vec(lt + "_h_attn", h.data(), hc_dim);
      // mlp block
      hc_forward(L.mlp_hc, h, x, inject);
      if (dbg) {
        dump_vec(lt + "_mlp_x", x.data(), d);
        dump_vec(lt + "_mlp_inj", inject.data(), hc);
      }
      moe_forward(L.moe, x, y);
      if (dbg) dump_vec(lt + "_mlp_y", y.data(), d);
      for (int c = 0; c < hc; ++c)
        for (int i = 0; i < d; ++i) h[c * d + i] += y[i] * inject[c];
      if (dbg) dump_vec(lt + "_h_mlp", h.data(), hc_dim);
    }
    last_token = token;
    last_pos = pos;
    if (has_mtp && mtp_cache_active) {
      last_h = h;
      mtp_populate_cache(h, pos);
    }
    std::vector<float> mixed, dummy;
    hc_forward(final_hc, h, mixed, dummy);
    logits.resize(vocab);
    mv_affine(lm_head, mixed.data(), logits.data());
    return logits;
  }

  // Builds the MTP layer input x (d) from main hidden h (hc streams) + token.
  // combined = fc_hidden(mean_streams(rmsnorm(h))) + fc_embedding(rmsnorm(emb))
  void mtp_combined(const std::vector<float>& h, uint32_t token, std::vector<float>& hstreams,
                    std::vector<float>& x) {
    MtpWeights& m = mtp;
    // Normalize each hc substream with pre_fc_norm_hidden, project each stream
    // with fc_hidden, then add fc_embedding(norm(emb)) to every stream.
    std::vector<float> normed_h(hc_dim);
    rmsnorm_group(h.data(), m.pre_fc_norm_hidden.data(), hc_dim, d, eps, normed_h.data());
    std::vector<float> emb(d);
    affine_row(embed, static_cast<int>(token), emb.data());
    std::vector<float> normed_e(d);
    rmsnorm_group(emb.data(), m.pre_fc_norm_embedding.data(), d, d, eps, normed_e.data());
    std::vector<float> fc_e(d);
    mv_affine(m.fc_embedding, normed_e.data(), fc_e.data());
    hstreams.assign(hc_dim, 0.0f);
    for (int c = 0; c < hc; ++c) {
      std::vector<float> fc_h(d);
      mv_affine(m.fc_hidden, normed_h.data() + static_cast<size_t>(c) * d, fc_h.data());
      for (int i = 0; i < d; ++i)
        hstreams[static_cast<size_t>(c) * d + i] = fc_h[i] + fc_e[i];
    }
    std::vector<float> inject;
    hc_forward(m.attn_hc, hstreams, x, inject);
  }

  void mtp_populate_cache(const std::vector<float>& h, int pos) {
    if (!has_mtp) return;
    MtpWeights& m = mtp;
    std::vector<float> hs, x;
    mtp_combined(h, last_token, hs, x);
    std::vector<float> kraw(kv_dim);
    mv_affine(m.attn.k, x.data(), kraw.data());
    std::vector<float> k(kv_dim);
    for (int hh = 0; hh < n_kv; ++hh)
      norm(kraw.data() + hh * head_dim, m.attn.k_norm.data(), head_dim, head_dim, eps,
           k.data() + hh * head_dim);
    const int dims = static_cast<int>(std::lround(head_dim * cfg.partial_rotary_factor));
    for (int hh = 0; hh < n_kv; ++hh) apply_rope(k.data() + hh * head_dim, dims, pos);
    std::vector<float> vraw(kv_dim);
    mv_affine(m.attn.v, x.data(), vraw.data());
    mtp_kcache.insert(mtp_kcache.end(), k.begin(), k.end());
    mtp_vcache.insert(mtp_vcache.end(), vraw.begin(), vraw.end());
  }

  // MTP draft (CPU, best-effort): uses last_h + last_token to predict next token.
  // Single-token attention (no KV cache) — measures plumbing/quality only.
  std::vector<float> mtp_forward() {
    std::vector<float> logits;
    if (!has_mtp || last_h.empty()) return logits;
    const bool saved_metal = use_metal;
    use_metal = false;
    MtpWeights& m = mtp;
    // MTP layer (no PLE): attn_hc + attn + mlp_hc + moe, with combined input.
    std::vector<float> h, x, inject, y;
    mtp_combined(last_h, last_token, h, x);
    // attention with MTP KV cache (real attention over prefix).
    {
      // q from x
      std::vector<float> qg(static_cast<size_t>(n_heads) * head_dim * 2);
      mv_affine(m.attn.q, x.data(), qg.data());
      std::vector<float> q(static_cast<size_t>(n_heads) * head_dim);
      std::vector<float> gate(static_cast<size_t>(n_heads) * head_dim);
      for (int h = 0; h < n_heads; ++h) {
        for (int i = 0; i < head_dim; ++i) {
          q[h * head_dim + i] = qg[h * 2 * head_dim + i];
          gate[h * head_dim + i] = qg[h * 2 * head_dim + head_dim + i];
        }
      }
      for (int h = 0; h < n_heads; ++h)
        norm(q.data() + h * head_dim, m.attn.q_norm.data(), head_dim, head_dim, eps,
             q.data() + h * head_dim);
      const int dims = static_cast<int>(std::lround(head_dim * cfg.partial_rotary_factor));
      const int qpos = last_pos;
      for (int h = 0; h < n_heads; ++h) apply_rope(q.data() + h * head_dim, dims, qpos);
      const int seq = static_cast<int>(mtp_kcache.size()) / kv_dim;
      const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
      const int group = n_heads / n_kv;
      std::vector<float> o(static_cast<size_t>(n_heads) * head_dim, 0.0f);
      if (seq > 0) {
        std::vector<float> scores(seq);
        for (int h = 0; h < n_heads; ++h) {
          const int kvh = h / group;
          const float* qp = q.data() + h * head_dim;
          float maxs = -1e30f;
          for (int t = 0; t < seq; ++t) {
            const float* kp = mtp_kcache.data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
            float s = 0;
            for (int i = 0; i < head_dim; ++i) s += qp[i] * kp[i];
            scores[t] = s * scale;
            maxs = std::max(maxs, scores[t]);
          }
          float sum = 0;
          for (int t = 0; t < seq; ++t) {
            scores[t] = std::exp(scores[t] - maxs);
            sum += scores[t];
          }
          float* op = o.data() + h * head_dim;
          for (int i = 0; i < head_dim; ++i) op[i] = 0;
          for (int t = 0; t < seq; ++t) {
            const float pr = scores[t] / sum;
            const float* vp = mtp_vcache.data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
            for (int i = 0; i < head_dim; ++i) op[i] += pr * vp[i];
          }
        }
      }
      for (size_t i = 0; i < o.size(); ++i) o[i] *= sigmoid(gate[i]);
      y.assign(d, 0.0f);
      mv_affine(m.attn.o, o.data(), y.data());
    }
    if (!inject.empty())
      for (int c = 0; c < hc; ++c)
        for (int i = 0; i < d; ++i) h[c * d + i] += y[i] * inject[c];
    hc_forward(m.mlp_hc, h, x, inject);
    moe_forward(m.moe, x, y);
    if (!inject.empty())
      for (int c = 0; c < hc; ++c)
        for (int i = 0; i < d; ++i) h[c * d + i] += y[i] * inject[c];
    // final mixer
    std::vector<float> mixed, dummy;
    hc_forward(m.hc, h, mixed, dummy);
    logits.resize(vocab);
    mv_affine(lm_head, mixed.data(), logits.data());
    use_metal = saved_metal;
    return logits;
  }
};

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() {
  if (impl_) impl_->free_gpu();
}

bool Qwen4Engine::load(const std::string& model_dir, std::string* error) {
  if (!impl_->load(model_dir)) {
    if (error) *error = impl_->err;
    return false;
  }
  impl_->d_buf.resize(impl_->d);
  impl_->reset();
  return true;
}

void Qwen4Engine::reset() { impl_->reset(); }
void Qwen4Engine::set_ctx(int ctx_size) { impl_->set_ctx(ctx_size); }

bool Qwen4Engine::set_metal(bool enabled, std::string* error) {
  if (!impl_->set_metal(enabled)) {
    if (error) *error = impl_->err;
    return false;
  }
  return true;
}

void Qwen4Engine::set_mtp_cache(bool enabled) { impl_->set_mtp_cache(enabled); }
void Qwen4Engine::set_no_qsa(bool enabled) { impl_->set_no_qsa(enabled); }
bool Qwen4Engine::no_qsa() const { return impl_->no_qsa_val(); }
void Qwen4Engine::set_kv_quant(const std::string& m) { impl_->set_kv_quant(m); }
std::string Qwen4Engine::kv_quant() const { return impl_->kv_quant_val(); }
std::vector<uint8_t> Qwen4Engine::export_slot_state(int slot) { return impl_->export_slot_state(slot); }
int Qwen4Engine::import_slot_state(int slot, const std::vector<uint8_t>& data) { return impl_->import_slot_state(slot, data); }

const std::vector<float>& Qwen4Engine::forward_token(uint32_t token, int pos) {
  return impl_->forward_token(token, pos);
}

std::vector<float> Qwen4Engine::mtp_forward() { return impl_->mtp_forward(); }

std::vector<std::vector<float>> Qwen4Engine::forward_tokens(const std::vector<uint32_t>& tokens,
                                                            int pos, bool all_logits,
                                                            bool compute_logits) {
  if (impl_->use_metal && impl_->gs.ready)
    return impl_->forward_batch_gpu(tokens, pos, all_logits, compute_logits);
  std::vector<std::vector<float>> out(tokens.size());
  for (size_t i = 0; i < tokens.size(); ++i) {
    const std::vector<float>& lg = impl_->forward_token(tokens[i], pos + static_cast<int>(i));
    if (compute_logits && (all_logits || i + 1 == tokens.size())) out[i] = lg;
  }
  return out;
}

bool Qwen4Engine::spec_prefill(const std::vector<uint32_t>& prompt) {
  if (!impl_->use_metal || !impl_->gs.ready || !impl_->has_mtp) return false;
  return impl_->spec_prefill_gpu(prompt);
}

std::vector<uint32_t> Qwen4Engine::spec_step(int depth) {
  if (!impl_->use_metal || !impl_->gs.ready || !impl_->has_mtp) return {};
  return impl_->spec_step_gpu(depth);
}

void Qwen4Engine::set_spec_depth(int depth) { impl_->spec_depth = depth; }
bool Qwen4Engine::has_mtp() const { return impl_->has_mtp; }
void Qwen4Engine::set_mtp_track_slot(int slot) { impl_->mtp_track_slot = slot; }
int Qwen4Engine::mtp_tracked_slot() const { return impl_->mtp_track_slot; }
std::vector<uint32_t> Qwen4Engine::slot_spec_step(int slot, const std::vector<float>& cur_logits,
                                                  int depth,
                                                  std::vector<float>& out_next_logits) {
  return impl_->slot_spec_step(slot, cur_logits, depth, out_next_logits);
}

void Qwen4Engine::set_pool_slots(int slots) { impl_->set_pool_slots(slots); }
int Qwen4Engine::batch_slots() const { return impl_->pool_slot_count(); }
int Qwen4Engine::slot_context() const { return impl_->pool_slot_ctx(); }
int Qwen4Engine::slot_position(int slot) const { return impl_->slot_position(slot); }
void Qwen4Engine::slot_reset(int slot) { impl_->slot_reset(slot); }
void Qwen4Engine::release_idle_slots() { impl_->release_idle_slots(); }
std::vector<float> Qwen4Engine::slot_prefill(int slot, const std::vector<uint32_t>& tokens,
                                              bool need_logits, bool* ok_out) {
  return impl_->slot_prefill(slot, tokens, need_logits, ok_out);
}
std::vector<std::vector<float>> Qwen4Engine::slot_step(const std::vector<int>& slots,
                                                       const std::vector<uint32_t>& tokens) {
  return impl_->slot_step(slots, tokens);
}
void Qwen4Engine::set_rope_delta(int delta) { impl_->main_rope_delta = delta; }
void Qwen4Engine::set_slot_rope_delta(int slot, int delta) {
  if (slot >= 0 && slot < static_cast<int>(impl_->slot_rope_delta.size()))
    impl_->slot_rope_delta[slot] = delta;
}
std::vector<float> Qwen4Engine::forward_multimodal(
    const std::vector<uint32_t>& tokens, const std::vector<std::array<int, 3>>& pos3d,
    const std::vector<const float*>& embed_overrides, int kv_pos) {
  return impl_->forward_multimodal(tokens, pos3d, embed_overrides, kv_pos);
}
std::vector<float> Qwen4Engine::slot_prefill_multimodal(
    int slot, const std::vector<uint32_t>& tokens, const std::vector<std::array<int, 3>>& pos3d,
    const std::vector<const float*>& embed_overrides, bool need_logits, bool* ok_out) {
  return impl_->slot_prefill_multimodal(slot, tokens, pos3d, embed_overrides, need_logits, ok_out);
}

const std::vector<float>& Qwen4Engine::logits() const { return impl_->logits; }
int Qwen4Engine::vocab_size() const { return impl_->vocab; }
int Qwen4Engine::layer_count() const { return static_cast<int>(impl_->layers.size()); }
const Qwen4Config& Qwen4Engine::config() const { return impl_->cfg; }

}  // namespace botdev
