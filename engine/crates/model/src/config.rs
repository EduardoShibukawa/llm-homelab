use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerType {
    LinearAttention,
    FullAttention,
    Other(String),
}

impl Serialize for LayerType {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            LayerType::LinearAttention => serializer.serialize_str("linear_attention"),
            LayerType::FullAttention => serializer.serialize_str("full_attention"),
            LayerType::Other(s) => serializer.serialize_str(s),
        }
    }
}

impl<'de> Deserialize<'de> for LayerType {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(match s.as_str() {
            "linear_attention" => LayerType::LinearAttention,
            "full_attention" => LayerType::FullAttention,
            other => LayerType::Other(other.to_string()),
        })
    }
}

fn default_false() -> bool {
    false
}
fn default_zero_usize() -> usize {
    0
}
fn default_zero_f64() -> f64 {
    0.0
}
fn default_one_usize() -> usize {
    1
}
fn default_true() -> bool {
    true
}
fn default_empty_usize_vec() -> Vec<usize> {
    Vec::new()
}
fn default_empty_layer_types() -> Vec<LayerType> {
    Vec::new()
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_dtype() -> String {
    "bfloat16".to_string()
}
fn default_model_type() -> String {
    String::new()
}
fn default_rope_type() -> String {
    "default".to_string()
}
fn default_mamba_ssm_dtype() -> String {
    "float32".to_string()
}
fn default_output_gate_type() -> String {
    "none".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MtpConfig {
    #[serde(default)]
    pub hybrid: bool,
    #[serde(default = "default_empty_layer_types")]
    pub layer_types: Vec<LayerType>,
    #[serde(rename = "mtp_use_hidden_state_from_layer", default)]
    pub mtp_use_hidden_state_from_layer: Option<serde_json::Value>,
    #[serde(rename = "num_hidden_layers", default = "default_zero_usize")]
    pub mtp_num_hidden_layers: usize,
    #[serde(rename = "rope_theta", default = "default_zero_f64")]
    pub mtp_rope_theta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(rename = "mrope_interleaved", default = "default_false")]
    pub mrope_interleaved: bool,
    #[serde(rename = "mrope_section", default = "default_empty_usize_vec")]
    pub mrope_section: Vec<usize>,
    #[serde(
        rename = "partial_rotary_factor",
        default = "default_partial_rotary_factor"
    )]
    pub partial_rotary_factor: f64,
    #[serde(rename = "rope_theta", default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(rename = "rope_type", default = "default_rope_type")]
    pub rope_type: String,
}

fn default_partial_rotary_factor() -> f64 {
    1.0
}
fn default_rope_theta() -> f64 {
    10000.0
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            mrope_interleaved: false,
            mrope_section: Vec::new(),
            partial_rotary_factor: 1.0,
            rope_theta: 10000.0,
            rope_type: "default".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationOverride {
    pub bits: u8,
    pub group_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub bits: u8,
    pub group_size: usize,
    #[serde(flatten)]
    pub overrides: HashMap<String, QuantizationOverride>,
    pub mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextConfig {
    #[serde(rename = "attention_bias", default = "default_false")]
    pub attention_bias: bool,
    #[serde(rename = "attention_dropout", default = "default_zero_f64")]
    pub attention_dropout: f64,
    #[serde(rename = "bos_token_id", default = "default_zero_usize")]
    pub bos_token_id: usize,
    #[serde(default = "default_dtype")]
    pub dtype: String,
    #[serde(rename = "eos_token_id", default = "default_zero_usize")]
    pub eos_token_id: usize,
    #[serde(rename = "full_attention_interval", default = "default_zero_usize")]
    pub full_attention_interval: usize,
    #[serde(rename = "hc_count", default = "default_zero_usize")]
    pub hc_count: usize,
    #[serde(rename = "hc_lowrank", default = "default_zero_usize")]
    pub hc_lowrank: usize,
    #[serde(rename = "head_dim", default = "default_zero_usize")]
    pub head_dim: usize,
    #[serde(rename = "heads_per_ngram", default = "default_zero_usize")]
    pub heads_per_ngram: usize,
    #[serde(rename = "hidden_act", default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(rename = "hidden_size", default = "default_zero_usize")]
    pub hidden_size: usize,
    #[serde(rename = "indexer_budget", default = "default_zero_usize")]
    pub indexer_budget: usize,
    #[serde(rename = "indexer_compress_ratio", default = "default_one_usize")]
    pub indexer_compress_ratio: usize,
    #[serde(rename = "indexer_head_dim", default = "default_zero_usize")]
    pub indexer_head_dim: usize,
    #[serde(rename = "indexer_kv_heads", default = "default_zero_usize")]
    pub indexer_kv_heads: usize,
    #[serde(rename = "indexer_n_heads", default = "default_zero_usize")]
    pub indexer_n_heads: usize,
    #[serde(rename = "initializer_range", default = "default_zero_f64")]
    pub initializer_range: f64,
    #[serde(rename = "layer_types", default = "default_empty_layer_types")]
    pub layer_types: Vec<LayerType>,
    #[serde(rename = "linear_conv_kernel_dim", default = "default_zero_usize")]
    pub linear_conv_kernel_dim: usize,
    #[serde(rename = "linear_key_head_dim", default = "default_zero_usize")]
    pub linear_key_head_dim: usize,
    #[serde(rename = "linear_num_key_heads", default = "default_zero_usize")]
    pub linear_num_key_heads: usize,
    #[serde(rename = "linear_num_value_heads", default = "default_zero_usize")]
    pub linear_num_value_heads: usize,
    #[serde(rename = "linear_value_head_dim", default = "default_zero_usize")]
    pub linear_value_head_dim: usize,
    #[serde(rename = "mamba_ssm_dtype", default = "default_mamba_ssm_dtype")]
    pub mamba_ssm_dtype: String,
    #[serde(rename = "max_position_embeddings", default = "default_zero_usize")]
    pub max_position_embeddings: usize,
    #[serde(rename = "model_type", default = "default_model_type")]
    pub model_type: String,
    #[serde(rename = "moe_intermediate_size", default = "default_zero_usize")]
    pub moe_intermediate_size: usize,
    #[serde(rename = "mtp", default)]
    pub mtp: MtpConfig,
    #[serde(rename = "mtp_num_hidden_layers", default = "default_zero_usize")]
    pub mtp_num_hidden_layers: usize,
    #[serde(rename = "mtp_use_dedicated_embeddings", default = "default_false")]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(rename = "ngram_sidecar", default = "default_false")]
    pub ngram_sidecar: bool,
    #[serde(rename = "ngram_size", default = "default_zero_usize")]
    pub ngram_size: usize,
    #[serde(rename = "ngram_vocab_size_base", default = "default_zero_usize")]
    pub ngram_vocab_size_base: usize,
    #[serde(rename = "num_attention_heads", default = "default_zero_usize")]
    pub num_attention_heads: usize,
    #[serde(rename = "num_experts", default = "default_zero_usize")]
    pub num_experts: usize,
    #[serde(rename = "num_experts_per_tok", default = "default_zero_usize")]
    pub num_experts_per_tok: usize,
    #[serde(rename = "num_hidden_layers", default = "default_zero_usize")]
    pub num_hidden_layers: usize,
    #[serde(rename = "num_key_value_heads", default = "default_zero_usize")]
    pub num_key_value_heads: usize,
    #[serde(rename = "output_gate_type", default = "default_output_gate_type")]
    pub output_gate_type: String,
    #[serde(rename = "output_router_logits", default = "default_false")]
    pub output_router_logits: bool,
    #[serde(rename = "pad_token_id", default)]
    pub pad_token_id: Option<usize>,
    #[serde(
        rename = "partial_rotary_factor",
        default = "default_partial_rotary_factor"
    )]
    pub partial_rotary_factor: f64,
    #[serde(rename = "ple_conv_kernel_size", default = "default_zero_usize")]
    pub ple_conv_kernel_size: usize,
    #[serde(rename = "ple_embed_dim", default = "default_zero_usize")]
    pub ple_embed_dim: usize,
    #[serde(rename = "ple_layer_ids", default = "default_empty_usize_vec")]
    pub ple_layer_ids: Vec<usize>,
    #[serde(rename = "rms_norm_eps", default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(rename = "rope_parameters", default)]
    pub rope_parameters: RopeParameters,
    #[serde(rename = "router_aux_loss_coef", default = "default_zero_f64")]
    pub router_aux_loss_coef: f64,
    #[serde(
        rename = "shared_expert_intermediate_size",
        default = "default_zero_usize"
    )]
    pub shared_expert_intermediate_size: usize,
    #[serde(rename = "split_ngram_parts", default = "default_zero_usize")]
    pub split_ngram_parts: usize,
    #[serde(rename = "tie_word_embeddings", default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(rename = "use_cache", default = "default_true")]
    pub use_cache: bool,
    #[serde(rename = "vocab_size", default = "default_zero_usize")]
    pub vocab_size: usize,
    // Additional fields
    #[serde(rename = "attn_output_gate", default)]
    pub attn_output_gate: Option<bool>,
    #[serde(rename = "hc_num_streams", default)]
    pub hc_num_streams: Option<usize>,
    #[serde(rename = "hc_num_heads", default)]
    pub hc_num_heads: Option<usize>,
    #[serde(rename = "hc_num_kv_heads", default)]
    pub hc_num_kv_heads: Option<usize>,
    #[serde(rename = "hc_head_dim", default)]
    pub hc_head_dim: Option<usize>,
    #[serde(rename = "moe_router_activation", default)]
    pub moe_router_activation: Option<String>,
    #[serde(rename = "qsa_index_n_heads", default)]
    pub qsa_index_n_heads: Option<usize>,
    #[serde(rename = "qsa_index_head_dim", default)]
    pub qsa_index_head_dim: Option<usize>,
    #[serde(rename = "qsa_indexer_n_kv_heads", default)]
    pub qsa_indexer_n_kv_heads: Option<usize>,
    /// Catch-all for HF fields we don't model explicitly.
    #[serde(flatten, default)]
    pub extra: HashMap<String, serde_json::Value>,
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}

impl TextConfig {
    pub fn has_hyper_connections(&self) -> bool {
        self.hc_count > 0 && self.hc_lowrank > 0
    }
    pub fn has_ple(&self) -> bool {
        !self.ple_layer_ids.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VisionConfig {
    #[serde(rename = "deepstack_visual_indexes", default)]
    pub deepstack_visual_indexes: Vec<serde_json::Value>,
    #[serde(default)]
    pub depth: usize,
    #[serde(rename = "hidden_act", default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(rename = "hidden_size", default)]
    pub hidden_size: usize,
    #[serde(rename = "in_channels", default)]
    pub in_channels: usize,
    #[serde(rename = "initializer_range", default)]
    pub initializer_range: f64,
    #[serde(rename = "intermediate_size", default)]
    pub intermediate_size: usize,
    #[serde(rename = "model_type", default = "default_model_type")]
    pub model_type: String,
    #[serde(rename = "num_heads", default)]
    pub num_heads: usize,
    #[serde(rename = "num_position_embeddings", default)]
    pub num_position_embeddings: usize,
    #[serde(rename = "out_hidden_size", default)]
    pub out_hidden_size: usize,
    #[serde(rename = "patch_size", default)]
    pub patch_size: usize,
    #[serde(rename = "spatial_merge_size", default)]
    pub spatial_merge_size: usize,
    #[serde(rename = "temporal_patch_size", default)]
    pub temporal_patch_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelConfig {
    #[serde(rename = "architectures", default)]
    pub architectures: Option<Vec<String>>,
    #[serde(rename = "attention_bias", default)]
    pub attention_bias: Option<bool>,
    #[serde(rename = "bos_token_id", default)]
    pub bos_token_id: Option<usize>,
    #[serde(rename = "eos_token_id", default)]
    pub eos_token_id: Option<usize>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(rename = "full_attention_interval", default)]
    pub full_attention_interval: Option<usize>,
    #[serde(rename = "hidden_size", default)]
    pub hidden_size: Option<usize>,
    #[serde(rename = "layer_types", default)]
    pub layer_types: Option<Vec<LayerType>>,
    #[serde(rename = "max_position_embeddings", default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(rename = "model_type", default)]
    pub model_type: Option<String>,
    #[serde(rename = "num_attention_heads", default)]
    pub num_attention_heads: Option<usize>,
    #[serde(rename = "num_experts", default)]
    pub num_experts: Option<usize>,
    #[serde(rename = "num_experts_per_tok", default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(rename = "num_hidden_layers", default)]
    pub num_hidden_layers: Option<usize>,
    #[serde(rename = "num_key_value_heads", default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(rename = "partial_rotary_factor", default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(rename = "ple_layer_ids", default)]
    pub ple_layer_ids: Option<Vec<usize>>,
    #[serde(rename = "rms_norm_eps", default)]
    pub rms_norm_eps: Option<f64>,
    #[serde(rename = "rope_theta", default)]
    pub rope_theta: Option<f64>,
    #[serde(rename = "shared_expert_intermediate_size", default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(rename = "tie_word_embeddings", default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(rename = "vocab_size", default)]
    pub vocab_size: Option<usize>,
    #[serde(rename = "quantization_config", default)]
    pub quantization_config: Option<QuantizationConfig>,
    #[serde(rename = "text_config", default)]
    pub text_config: Option<TextConfig>,
    #[serde(rename = "vision_config", default)]
    pub vision_config: Option<VisionConfig>,
    #[serde(rename = "video_token_id", default)]
    pub video_token_id: Option<usize>,
    #[serde(rename = "vision_start_token_id", default)]
    pub vision_start_token_id: Option<usize>,
    #[serde(rename = "vision_end_token_id", default)]
    pub vision_end_token_id: Option<usize>,
    #[serde(rename = "transformers_version", default)]
    pub transformers_version: Option<String>,
    #[serde(rename = "quantization", default)]
    pub quantization: Option<QuantizationConfig>,
    #[serde(flatten, default)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl ModelConfig {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }

    pub fn text_config(&self) -> Option<&TextConfig> {
        self.text_config.as_ref()
    }

    /// Returns nested text_config when present, otherwise interprets the flat
    /// HF config as a TextConfig (tolerant to missing optional fields).
    pub fn resolved_text_config(&self) -> anyhow::Result<TextConfig> {
        if let Some(tc) = &self.text_config {
            return Ok(tc.clone());
        }
        let v = serde_json::to_value(self)?;
        Ok(serde_json::from_value(v)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_type_deserialize() {
        let v: LayerType = serde_json::from_str(r#""linear_attention""#).unwrap();
        assert!(matches!(v, LayerType::LinearAttention));
        let v: LayerType = serde_json::from_str(r#""full_attention""#).unwrap();
        assert!(matches!(v, LayerType::FullAttention));
        let v: LayerType = serde_json::from_str(r#""unknown""#).unwrap();
        assert!(matches!(v, LayerType::Other(_)));
    }
}
