pub mod attn;
pub mod config;
pub mod decoder;
pub mod dequant;
pub mod engine_api;
pub mod forward_stub;
pub mod gdn;
pub mod generate;
pub mod graph;
pub mod hc;
pub mod kvcache;
pub mod manifest;
pub mod mlx_emu;
pub mod model40;
pub mod moe;
pub mod moe_block;
pub mod mtp;
pub mod ops;
pub mod oracle64;
pub mod ple;
pub mod precision;
pub mod qlinear;
pub mod qsa;
pub mod qsa_indexer;
pub mod real_forward;
pub mod rope;
pub mod sampler;
pub mod top_head;
pub mod vision;

pub use config::{
    LayerType, ModelConfig, MtpConfig, QuantizationConfig, QuantizationOverride, RopeParameters,
    TextConfig, VisionConfig,
};
pub use manifest::{
    Manifest, ManifestEntry, PleMappingNote, QuantizationParams, QuantizationSummary,
};

pub fn scaffold_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaffold_smoke() {
        assert!(scaffold_ready());
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::path::PathBuf;

    fn pack_path() -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let path = PathBuf::from(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ));
        if path.exists() { Some(path) } else { None }
    }

    fn manifest_path() -> Option<PathBuf> {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../docs/tasks/TASK-002-artifacts/manifest/manifest.json");
        if manifest.exists() {
            Some(manifest)
        } else {
            None
        }
    }

    #[test]
    #[ignore = "requires the real model pack and reference manifest"]
    fn validate_real_config_and_manifest() {
        let pack = pack_path();
        let manifest_file = manifest_path();

        let (Some(pack), Some(manifest_file)) = (pack, manifest_file) else {
            eprintln!("skip: pack or manifest not found");
            return;
        };

        let config_path = pack.join("config.json");
        let config = ModelConfig::from_file(&config_path).expect("failed to parse config.json");

        let text_config = config.text_config().expect("text_config missing");

        // Validate key fields from text_config
        assert_eq!(text_config.hidden_size, 2048, "hidden_size");
        assert_eq!(text_config.num_hidden_layers, 40, "num_hidden_layers");
        assert_eq!(text_config.num_attention_heads, 16, "num_attention_heads");
        assert_eq!(text_config.num_key_value_heads, 2, "num_key_value_heads");
        assert_eq!(text_config.head_dim, 256, "head_dim");
        assert_eq!(text_config.vocab_size, 248320, "vocab_size");
        assert_eq!(text_config.rms_norm_eps, 1e-6, "rms_norm_eps");
        assert_eq!(
            text_config.rope_parameters.rope_theta, 10000000.0,
            "rope_theta"
        );
        assert_eq!(
            text_config.partial_rotary_factor, 0.25,
            "partial_rotary_factor"
        );
        assert_eq!(
            text_config.max_position_embeddings, 1048576,
            "max_position_embeddings"
        );
        assert_eq!(
            text_config.moe_intermediate_size, 512,
            "moe_intermediate_size"
        );
        assert_eq!(
            text_config.shared_expert_intermediate_size, 512,
            "shared_expert_intermediate_size"
        );
        assert_eq!(text_config.num_experts, 256, "num_experts");
        assert_eq!(text_config.num_experts_per_tok, 8, "num_experts_per_tok");
        assert_eq!(
            text_config.full_attention_interval, 4,
            "full_attention_interval"
        );
        assert_eq!(text_config.linear_num_key_heads, 16, "linear_num_key_heads");
        assert_eq!(
            text_config.linear_num_value_heads, 32,
            "linear_num_value_heads"
        );
        assert_eq!(text_config.linear_key_head_dim, 128, "linear_key_head_dim");
        assert_eq!(
            text_config.linear_value_head_dim, 128,
            "linear_value_head_dim"
        );
        assert_eq!(
            text_config.linear_conv_kernel_dim, 4,
            "linear_conv_kernel_dim"
        );
        assert_eq!(text_config.mamba_ssm_dtype, "float32", "mamba_ssm_dtype");
        assert_eq!(text_config.hc_lowrank, 256, "hc_lowrank");
        assert_eq!(
            text_config.mtp_num_hidden_layers, 1,
            "mtp_num_hidden_layers"
        );
        assert_eq!(
            text_config.mtp_use_dedicated_embeddings, false,
            "mtp_use_dedicated_embeddings"
        );
        assert_eq!(text_config.ple_layer_ids, vec![2], "ple_layer_ids");
        assert_eq!(text_config.indexer_budget, 2048, "indexer_budget");

        // Validate layer_types length
        assert_eq!(text_config.layer_types.len(), 40, "layer_types length");
        let full_attn_count = text_config
            .layer_types
            .iter()
            .filter(|lt| matches!(lt, LayerType::FullAttention))
            .count();
        assert_eq!(full_attn_count, 10, "full_attention layers count"); // every 4th layer starting from index 3

        // Validate manifest
        let manifest = Manifest::from_file(&manifest_file).expect("failed to parse manifest.json");

        assert_eq!(manifest.total_tensors, 2452, "total_tensors");
        assert_eq!(
            manifest.count_by_kind("trunk_text"),
            2058,
            "trunk_text count"
        );
        assert_eq!(manifest.count_by_kind("vision"), 333, "vision count");
        assert_eq!(manifest.count_by_kind("mtp"), 58, "mtp count");
        assert_eq!(manifest.count_by_kind("ngram"), 3, "ngram count");

        // Validate ple_layer_ids mapping
        let ple_entries = manifest.ple_entries();
        assert_eq!(ple_entries.len(), 9, "PLE entries count");
        let ple_layers: std::collections::HashSet<_> =
            ple_entries.iter().filter_map(|e| e.layer).collect();
        assert_eq!(
            ple_layers,
            std::collections::HashSet::from([1]),
            "PLE should be at internal layer 1 (config 1-indexed 2)"
        );

        // Validate quantization summary
        assert_eq!(manifest.quantization.default.bits, 4);
        assert_eq!(manifest.quantization.default.group_size, 64);
        assert_eq!(manifest.quantization.mtp_bits, 4);
        assert_eq!(manifest.quantization.mtp_group_size, 32);
        assert_eq!(manifest.quantization.ngram_bits, 4);
        assert_eq!(manifest.quantization.ngram_group_size, 32);

        // Validate layer_types in manifest
        assert_eq!(
            manifest.layer_types.len(),
            40,
            "manifest layer_types length"
        );

        eprintln!("All validations passed!");
    }
}
