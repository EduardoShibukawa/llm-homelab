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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    #[serde(default)]
    pub hybrid: bool,
    pub layer_types: Vec<LayerType>,
    #[serde(rename = "mtp_use_hidden_state_from_layer")]
    pub mtp_use_hidden_state_from_layer: Option<serde_json::Value>,
    #[serde(rename = "num_hidden_layers")]
    pub mtp_num_hidden_layers: usize,
    #[serde(rename = "rope_theta")]
    pub mtp_rope_theta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(rename = "mrope_interleaved")]
    pub mrope_interleaved: bool,
    #[serde(rename = "mrope_section")]
    pub mrope_section: Vec<usize>,
    #[serde(rename = "partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(rename = "rope_theta")]
    pub rope_theta: f64,
    #[serde(rename = "rope_type")]
    pub rope_type: String,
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
    #[serde(rename = "attention_bias")]
    pub attention_bias: bool,
    #[serde(rename = "attention_dropout")]
    pub attention_dropout: f64,
    #[serde(rename = "bos_token_id")]
    pub bos_token_id: usize,
    pub dtype: String,
    #[serde(rename = "eos_token_id")]
    pub eos_token_id: usize,
    #[serde(rename = "full_attention_interval")]
    pub full_attention_interval: usize,
    #[serde(rename = "hc_count")]
    pub hc_count: usize,
    #[serde(rename = "hc_lowrank")]
    pub hc_lowrank: usize,
    #[serde(rename = "head_dim")]
    pub head_dim: usize,
    #[serde(rename = "heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(rename = "hidden_act")]
    pub hidden_act: String,
    #[serde(rename = "hidden_size")]
    pub hidden_size: usize,
    #[serde(rename = "indexer_budget")]
    pub indexer_budget: usize,
    #[serde(rename = "indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,
    #[serde(rename = "indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(rename = "indexer_kv_heads")]
    pub indexer_kv_heads: usize,
    #[serde(rename = "indexer_n_heads")]
    pub indexer_n_heads: usize,
    #[serde(rename = "initializer_range")]
    pub initializer_range: f64,
    #[serde(rename = "layer_types")]
    pub layer_types: Vec<LayerType>,
    #[serde(rename = "linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: usize,
    #[serde(rename = "linear_key_head_dim")]
    pub linear_key_head_dim: usize,
    #[serde(rename = "linear_num_key_heads")]
    pub linear_num_key_heads: usize,
    #[serde(rename = "linear_num_value_heads")]
    pub linear_num_value_heads: usize,
    #[serde(rename = "linear_value_head_dim")]
    pub linear_value_head_dim: usize,
    #[serde(rename = "mamba_ssm_dtype")]
    pub mamba_ssm_dtype: String,
    #[serde(rename = "max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(rename = "model_type")]
    pub model_type: String,
    #[serde(rename = "moe_intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(rename = "mtp")]
    pub mtp: MtpConfig,
    #[serde(rename = "mtp_num_hidden_layers")]
    pub mtp_num_hidden_layers: usize,
    #[serde(rename = "mtp_use_dedicated_embeddings")]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(rename = "ngram_sidecar")]
    pub ngram_sidecar: bool,
    #[serde(rename = "ngram_size")]
    pub ngram_size: usize,
    #[serde(rename = "ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(rename = "num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(rename = "num_experts")]
    pub num_experts: usize,
    #[serde(rename = "num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(rename = "num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(rename = "num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(rename = "output_gate_type")]
    pub output_gate_type: String,
    #[serde(rename = "output_router_logits")]
    pub output_router_logits: bool,
    #[serde(rename = "pad_token_id")]
    pub pad_token_id: Option<usize>,
    #[serde(rename = "partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(rename = "ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    #[serde(rename = "ple_embed_dim")]
    pub ple_embed_dim: usize,
    #[serde(rename = "ple_layer_ids")]
    pub ple_layer_ids: Vec<usize>,
    #[serde(rename = "rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(rename = "rope_parameters")]
    pub rope_parameters: RopeParameters,
    #[serde(rename = "router_aux_loss_coef")]
    pub router_aux_loss_coef: f64,
    #[serde(rename = "shared_expert_intermediate_size")]
    pub shared_expert_intermediate_size: usize,
    #[serde(rename = "split_ngram_parts")]
    pub split_ngram_parts: usize,
    #[serde(rename = "tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(rename = "use_cache")]
    pub use_cache: bool,
    #[serde(rename = "vocab_size")]
    pub vocab_size: usize,
    // Additional fields from the task description
    #[serde(rename = "attn_output_gate")]
    pub attn_output_gate: Option<bool>,
    #[serde(rename = "hc_num_streams")]
    pub hc_num_streams: Option<usize>,
    #[serde(rename = "hc_num_heads")]
    pub hc_num_heads: Option<usize>,
    #[serde(rename = "hc_num_kv_heads")]
    pub hc_num_kv_heads: Option<usize>,
    #[serde(rename = "hc_head_dim")]
    pub hc_head_dim: Option<usize>,
    #[serde(rename = "moe_router_activation")]
    pub moe_router_activation: Option<String>,
    #[serde(rename = "qsa_index_n_heads")]
    pub qsa_index_n_heads: Option<usize>,
    #[serde(rename = "qsa_index_head_dim")]
    pub qsa_index_head_dim: Option<usize>,
    #[serde(rename = "qsa_indexer_n_kv_heads")]
    pub qsa_indexer_n_kv_heads: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    #[serde(rename = "deepstack_visual_indexes")]
    pub deepstack_visual_indexes: Vec<serde_json::Value>,
    pub depth: usize,
    #[serde(rename = "hidden_act")]
    pub hidden_act: String,
    #[serde(rename = "hidden_size")]
    pub hidden_size: usize,
    #[serde(rename = "in_channels")]
    pub in_channels: usize,
    #[serde(rename = "initializer_range")]
    pub initializer_range: f64,
    #[serde(rename = "intermediate_size")]
    pub intermediate_size: usize,
    #[serde(rename = "model_type")]
    pub model_type: String,
    #[serde(rename = "num_heads")]
    pub num_heads: usize,
    #[serde(rename = "num_position_embeddings")]
    pub num_position_embeddings: usize,
    #[serde(rename = "out_hidden_size")]
    pub out_hidden_size: usize,
    #[serde(rename = "patch_size")]
    pub patch_size: usize,
    #[serde(rename = "spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(rename = "temporal_patch_size")]
    pub temporal_patch_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(rename = "architectures")]
    pub architectures: Option<Vec<String>>,
    #[serde(rename = "attention_bias")]
    pub attention_bias: Option<bool>,
    #[serde(rename = "bos_token_id")]
    pub bos_token_id: Option<usize>,
    #[serde(rename = "eos_token_id")]
    pub eos_token_id: Option<usize>,
    pub dtype: Option<String>,
    #[serde(rename = "full_attention_interval")]
    pub full_attention_interval: Option<usize>,
    #[serde(rename = "hidden_size")]
    pub hidden_size: Option<usize>,
    #[serde(rename = "layer_types")]
    pub layer_types: Option<Vec<LayerType>>,
    #[serde(rename = "max_position_embeddings")]
    pub max_position_embeddings: Option<usize>,
    #[serde(rename = "model_type")]
    pub model_type: Option<String>,
    #[serde(rename = "num_attention_heads")]
    pub num_attention_heads: Option<usize>,
    #[serde(rename = "num_experts")]
    pub num_experts: Option<usize>,
    #[serde(rename = "num_experts_per_tok")]
    pub num_experts_per_tok: Option<usize>,
    #[serde(rename = "num_hidden_layers")]
    pub num_hidden_layers: Option<usize>,
    #[serde(rename = "num_key_value_heads")]
    pub num_key_value_heads: Option<usize>,
    #[serde(rename = "partial_rotary_factor")]
    pub partial_rotary_factor: Option<f64>,
    #[serde(rename = "ple_layer_ids")]
    pub ple_layer_ids: Option<Vec<usize>>,
    #[serde(rename = "rms_norm_eps")]
    pub rms_norm_eps: Option<f64>,
    #[serde(rename = "rope_theta")]
    pub rope_theta: Option<f64>,
    #[serde(rename = "shared_expert_intermediate_size")]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(rename = "tie_word_embeddings")]
    pub tie_word_embeddings: Option<bool>,
    #[serde(rename = "vocab_size")]
    pub vocab_size: Option<usize>,
    #[serde(rename = "quantization_config")]
    pub quantization_config: Option<QuantizationConfig>,
    #[serde(rename = "text_config")]
    pub text_config: Option<TextConfig>,
    #[serde(rename = "vision_config")]
    pub vision_config: Option<VisionConfig>,
    #[serde(rename = "video_token_id")]
    pub video_token_id: Option<usize>,
    #[serde(rename = "vision_start_token_id")]
    pub vision_start_token_id: Option<usize>,
    #[serde(rename = "vision_end_token_id")]
    pub vision_end_token_id: Option<usize>,
    #[serde(rename = "transformers_version")]
    pub transformers_version: Option<String>,
    #[serde(rename = "quantization")]
    pub quantization: Option<QuantizationConfig>,
    #[serde(flatten)]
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
