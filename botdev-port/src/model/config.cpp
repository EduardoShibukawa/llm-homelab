#include "model/config.hpp"

#include "util/json.hpp"

namespace botdev {
namespace {

int64_t int_field(const Json& obj, const char* key, int64_t fallback) {
  const Json* v = obj.get(key);
  return (v && v->is_number()) ? v->as_int(fallback) : fallback;
}

double double_field(const Json& obj, const char* key, double fallback) {
  const Json* v = obj.get(key);
  return (v && v->is_number()) ? v->as_double(fallback) : fallback;
}

void read_eos(const Json& v, std::vector<int64_t>* out) {
  if (v.is_array()) {
    for (const auto& e : v.as_array())
      if (e.is_number()) out->push_back(e.as_int());
  } else if (v.is_number()) {
    out->push_back(v.as_int());
  }
}

}  // namespace

bool Qwen4Config::load(const std::string& model_dir, std::string* error) {
  const std::string path = model_dir + "/config.json";
  Json root;
  std::string jerr;
  if (!Json::parse_file(path, &root, &jerr) || !root.is_object()) {
    if (error) *error = "cannot parse " + path + ": " + jerr;
    return false;
  }
  *this = Qwen4Config{};

  const Json* arch = root.get("architectures");
  if (arch && arch->is_array() && !arch->as_array().empty() &&
      arch->as_array()[0].is_string())
    architectures = arch->as_array()[0].as_string();
  const Json* mtype = root.get("model_type");
  if (mtype && mtype->is_string()) model_type = mtype->as_string();
  tie_word_embeddings =
      root.get_path({"tie_word_embeddings"}) && root.get_path({"tie_word_embeddings"})->as_bool();

  const Json* top_eos = root.get("eos_token_id");
  if (top_eos) read_eos(*top_eos, &eos_token_id);
  const Json* top_bos = root.get("bos_token_id");
  if (top_bos && top_bos->is_number()) bos_token_id = top_bos->as_int(-1);
  const Json* top_pad = root.get("pad_token_id");
  if (top_pad && top_pad->is_number()) pad_token_id = top_pad->as_int(-1);

  // Text parameters live in "text_config" on the multimodal Qwen4 checkpoint.
  const Json* tc = root.get("text_config");
  const Json& t = (tc && tc->is_object()) ? *tc : root;

  hidden_size = int_field(t, "hidden_size", hidden_size);
  num_hidden_layers = int_field(t, "num_hidden_layers", num_hidden_layers);
  num_attention_heads = int_field(t, "num_attention_heads", num_attention_heads);
  num_key_value_heads = int_field(t, "num_key_value_heads", num_key_value_heads);
  head_dim = int_field(t, "head_dim", head_dim);
  vocab_size = int_field(t, "vocab_size", vocab_size);
  moe_intermediate_size = int_field(t, "moe_intermediate_size", moe_intermediate_size);
  shared_expert_intermediate_size =
      int_field(t, "shared_expert_intermediate_size", shared_expert_intermediate_size);
  num_experts = int_field(t, "num_experts", num_experts);
  num_experts_per_tok = int_field(t, "num_experts_per_tok", num_experts_per_tok);
  max_position_embeddings = int_field(t, "max_position_embeddings", max_position_embeddings);
  linear_conv_kernel_dim = int_field(t, "linear_conv_kernel_dim", linear_conv_kernel_dim);
  linear_num_key_heads = int_field(t, "linear_num_key_heads", linear_num_key_heads);
  linear_num_value_heads = int_field(t, "linear_num_value_heads", linear_num_value_heads);
  linear_key_head_dim = int_field(t, "linear_key_head_dim", linear_key_head_dim);
  linear_value_head_dim = int_field(t, "linear_value_head_dim", linear_value_head_dim);
  hc_count = int_field(t, "hc_count", hc_count);
  hc_lowrank = int_field(t, "hc_lowrank", hc_lowrank);
  ple_embed_dim = int_field(t, "ple_embed_dim", ple_embed_dim);
  ngram_size = int_field(t, "ngram_size", ngram_size);
  ngram_vocab_size_base = int_field(t, "ngram_vocab_size_base", ngram_vocab_size_base);
  indexer_n_heads = int_field(t, "indexer_n_heads", indexer_n_heads);
  indexer_head_dim = int_field(t, "indexer_head_dim", indexer_head_dim);
  indexer_budget = int_field(t, "indexer_budget", indexer_budget);
  indexer_compress_ratio = int_field(t, "indexer_compress_ratio", indexer_compress_ratio);
  indexer_kv_heads = int_field(t, "indexer_kv_heads", indexer_kv_heads);
  heads_per_ngram = int_field(t, "heads_per_ngram", heads_per_ngram);
  ple_conv_kernel_size = int_field(t, "ple_conv_kernel_size", ple_conv_kernel_size);
  ngram_seed = int_field(t, "seed", ngram_seed);
  const Json* og = t.get("output_gate_type");
  if (og && og->is_string()) output_gate_type = og->as_string();
  const Json* pl = t.get("ple_layer_ids");
  if (pl && pl->is_array())
    for (const auto& e : pl->as_array())
      if (e.is_number()) ple_layer_ids.push_back(e.as_int());
  full_attention_interval = int_field(t, "full_attention_interval", full_attention_interval);
  mtp_num_hidden_layers = int_field(t, "mtp_num_hidden_layers", mtp_num_hidden_layers);
  const Json* mtp = t.get("mtp");
  if (mtp && mtp->is_object()) {
    const Json* hy = mtp->get("hybrid");
    if (hy && hy->is_bool()) mtp_hybrid = hy->as_bool();
    mtp_num_hidden_layers = int_field(*mtp, "num_hidden_layers", mtp_num_hidden_layers);
  }
  rms_norm_eps = double_field(t, "rms_norm_eps", rms_norm_eps);
  partial_rotary_factor = double_field(t, "partial_rotary_factor", partial_rotary_factor);

  const Json* rope = t.get("rope_parameters");
  if (rope && rope->is_object()) {
    rope_theta = double_field(*rope, "rope_theta", rope_theta);
    partial_rotary_factor = double_field(*rope, "partial_rotary_factor", partial_rotary_factor);
    const Json* mi = rope->get("mrope_interleaved");
    if (mi && mi->is_bool()) mrope_interleaved = mi->as_bool();
    const Json* sec = rope->get("mrope_section");
    if (sec && sec->is_array())
      for (const auto& e : sec->as_array())
        if (e.is_number()) mrope_section.push_back(e.as_int());
  }
  if (rope_theta == 0.0) {
    // Fallback for checkpoints that keep rope_theta at top level.
    rope_theta = double_field(t, "rope_theta", 0.0);
  }

  const Json* lt = t.get("layer_types");
  if (lt && lt->is_array())
    for (const auto& e : lt->as_array())
      if (e.is_string()) layer_types.push_back(e.as_string());

  if (tc && tc->is_object()) {
    const Json* teos = tc->get("eos_token_id");
    if (teos && eos_token_id.empty()) read_eos(*teos, &eos_token_id);
    has_vision = root.has("vision_config");
  }
  vision_start_token_id = int_field(root, "vision_start_token_id", vision_start_token_id);
  vision_end_token_id = int_field(root, "vision_end_token_id", vision_end_token_id);
  image_token_id = int_field(root, "image_token_id", image_token_id);
  if (const Json* vc = root.get("vision_config"); vc && vc->is_object()) {
    has_vision = true;
    vision.hidden_size = static_cast<int>(int_field(*vc, "hidden_size", vision.hidden_size));
    vision.intermediate_size =
        static_cast<int>(int_field(*vc, "intermediate_size", vision.intermediate_size));
    vision.depth = static_cast<int>(int_field(*vc, "depth", vision.depth));
    vision.num_heads = static_cast<int>(int_field(*vc, "num_heads", vision.num_heads));
    vision.patch_size = static_cast<int>(int_field(*vc, "patch_size", vision.patch_size));
    vision.temporal_patch_size =
        static_cast<int>(int_field(*vc, "temporal_patch_size", vision.temporal_patch_size));
    vision.in_channels = static_cast<int>(int_field(*vc, "in_channels", vision.in_channels));
    vision.spatial_merge_size =
        static_cast<int>(int_field(*vc, "spatial_merge_size", vision.spatial_merge_size));
    vision.out_hidden_size =
        static_cast<int>(int_field(*vc, "out_hidden_size", vision.out_hidden_size));
    vision.num_position_embeddings = static_cast<int>(
        int_field(*vc, "num_position_embeddings", vision.num_position_embeddings));
    if (const Json* vr = vc->get("rope_parameters"); vr && vr->is_object()) {
      vision.rope_theta = static_cast<float>(double_field(*vr, "rope_theta", vision.rope_theta));
    }
  }
  return true;
}

}  // namespace botdev
