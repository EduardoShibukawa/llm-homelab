use loader::DType;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub name: String,
    pub file: String,
    pub kind: String,
    pub role: String,
    #[serde(default)]
    pub layer: Option<usize>,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
    pub bits: u8,
    pub group_size: usize,
    #[serde(default)]
    pub load_transform: String,
    pub source_container: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub pack: String,
    pub resolved_sha: String,
    pub total_tensors: usize,
    pub by_kind: HashMap<String, usize>,
    pub by_role: HashMap<String, usize>,
    #[serde(default)]
    pub ple_mapping_note: Option<PleMappingNote>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    pub quantization: QuantizationSummary,
    pub entries: Vec<ManifestEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleMappingNote {
    #[serde(rename = "config_ple_layer_ids")]
    pub config_ple_layer_ids: Vec<usize>,
    #[serde(rename = "internal_layer_index_0_based")]
    pub internal_layer_index_0_based: Vec<usize>,
    #[serde(rename = "weights_prefix_example")]
    pub weights_prefix_example: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationSummary {
    pub default: QuantizationParams,
    #[serde(rename = "overrides_count")]
    pub overrides_count: usize,
    #[serde(rename = "mtp_bits")]
    pub mtp_bits: u8,
    #[serde(rename = "mtp_group_size")]
    pub mtp_group_size: usize,
    #[serde(rename = "ngram_bits")]
    pub ngram_bits: u8,
    #[serde(rename = "ngram_group_size")]
    pub ngram_group_size: usize,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationParams {
    pub bits: u8,
    pub group_size: usize,
}

impl Manifest {
    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }

    /// Get entry by exact tensor name
    pub fn get_by_name(&self, name: &str) -> Option<&ManifestEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Get all entries for a specific kind (e.g., "trunk_text", "mtp", "ngram", "vision")
    pub fn get_by_kind(&self, kind: &str) -> Vec<&ManifestEntry> {
        self.entries.iter().filter(|e| e.kind == kind).collect()
    }

    /// Get all entries for a specific role (e.g., "embed_tokens", "moe_router", "ple", etc.)
    pub fn get_by_role(&self, role: &str) -> Vec<&ManifestEntry> {
        self.entries.iter().filter(|e| e.role == role).collect()
    }

    /// Get all entries for a specific layer index
    pub fn get_by_layer(&self, layer: usize) -> Vec<&ManifestEntry> {
        self.entries
            .iter()
            .filter(|e| e.layer == Some(layer))
            .collect()
    }

    /// Get all entries for a specific layer and role
    pub fn get_by_layer_and_role(&self, layer: usize, role: &str) -> Vec<&ManifestEntry> {
        self.entries
            .iter()
            .filter(|e| e.layer == Some(layer) && e.role == role)
            .collect()
    }

    /// Get all unique kinds in the manifest
    pub fn kinds(&self) -> HashSet<&str> {
        self.entries.iter().map(|e| e.kind.as_str()).collect()
    }

    /// Get all unique roles in the manifest
    pub fn roles(&self) -> HashSet<&str> {
        self.entries.iter().map(|e| e.role.as_str()).collect()
    }

    /// Get all layer indices present in the manifest
    pub fn layers(&self) -> HashSet<usize> {
        self.entries.iter().filter_map(|e| e.layer).collect()
    }

    /// Get count of tensors by kind
    pub fn count_by_kind(&self, kind: &str) -> usize {
        self.entries.iter().filter(|e| e.kind == kind).count()
    }

    /// Get count of tensors by role
    pub fn count_by_role(&self, role: &str) -> usize {
        self.entries.iter().filter(|e| e.role == role).count()
    }

    /// Validate that all expected kinds are present with correct counts
    pub fn validate_kind_counts(&self, expected: &HashMap<String, usize>) -> Vec<String> {
        let mut errors = Vec::new();
        for (kind, expected_count) in expected {
            let actual = self.count_by_kind(kind);
            if actual != *expected_count {
                errors.push(format!(
                    "Kind '{}': expected {} tensors, got {}",
                    kind, expected_count, actual
                ));
            }
        }
        errors
    }

    /// Get entries for PLE tensors (role == "ple")
    pub fn ple_entries(&self) -> Vec<&ManifestEntry> {
        self.get_by_role("ple")
    }

    /// Get internal layer index for PLE (0-based, from config ple_layer_ids which is 1-indexed)
    pub fn ple_internal_layers(&self) -> Vec<usize> {
        if let Some(note) = &self.ple_mapping_note {
            note.internal_layer_index_0_based.clone()
        } else {
            self.ple_entries()
                .into_iter()
                .filter_map(|e| e.layer)
                .collect::<HashSet<_>>()
                .into_iter()
                .collect()
        }
    }

    /// Get MTP entries
    pub fn mtp_entries(&self) -> Vec<&ManifestEntry> {
        self.get_by_kind("mtp")
    }

    /// Get ngram entries
    pub fn ngram_entries(&self) -> Vec<&ManifestEntry> {
        self.get_by_kind("ngram")
    }

    /// Get trunk text entries (excluding vision)
    pub fn trunk_text_entries(&self) -> Vec<&ManifestEntry> {
        self.get_by_kind("trunk_text")
    }

    /// Get vision entries
    pub fn vision_entries(&self) -> Vec<&ManifestEntry> {
        self.get_by_kind("vision")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_manifest_entry_deserialize() {
        let json = r#"{
            "name": "test.tensor",
            "file": "model-00001.safetensors",
            "kind": "trunk_text",
            "role": "embed_tokens",
            "layer": null,
            "dtype": "BF16",
            "shape": [10, 20],
            "data_offsets": [0, 400],
            "bits": 4,
            "group_size": 64,
            "load_transform": "none",
            "source_container": "index"
        }"#;
        let entry: ManifestEntry = serde_json::from_str(json).unwrap();
        assert_eq!(entry.name, "test.tensor");
        assert_eq!(entry.kind, "trunk_text");
        assert_eq!(entry.role, "embed_tokens");
        assert_eq!(entry.layer, None);
        assert_eq!(entry.dtype, DType::BF16);
        assert_eq!(entry.shape, vec![10, 20]);
        assert_eq!(entry.bits, 4);
        assert_eq!(entry.group_size, 64);
        assert_eq!(entry.load_transform, "none");
    }

    #[test]
    fn test_manifest_lookup() {
        let entries = vec![
            ManifestEntry {
                name: "layer.0.attn.weight".into(),
                file: "f1".into(),
                kind: "trunk_text".into(),
                role: "hc_attn".into(),
                layer: Some(0),
                dtype: DType::BF16,
                shape: vec![10],
                data_offsets: [0, 10],
                bits: 4,
                group_size: 64,
                load_transform: "none".into(),
                source_container: "index".into(),
            },
            ManifestEntry {
                name: "layer.1.attn.weight".into(),
                file: "f1".into(),
                kind: "trunk_text".into(),
                role: "hc_attn".into(),
                layer: Some(1),
                dtype: DType::BF16,
                shape: vec![10],
                data_offsets: [10, 20],
                bits: 4,
                group_size: 64,
                load_transform: "none".into(),
                source_container: "index".into(),
            },
            ManifestEntry {
                name: "embed.weight".into(),
                file: "f1".into(),
                kind: "trunk_text".into(),
                role: "embed_tokens".into(),
                layer: None,
                dtype: DType::U32,
                shape: vec![100],
                data_offsets: [20, 120],
                bits: 4,
                group_size: 64,
                load_transform: "none".into(),
                source_container: "index".into(),
            },
        ];

        let manifest = Manifest {
            pack: "test".into(),
            resolved_sha: "sha".into(),
            total_tensors: 3,
            by_kind: HashMap::new(),
            by_role: HashMap::new(),
            ple_mapping_note: None,
            layer_types: vec![],
            quantization: QuantizationSummary {
                default: QuantizationParams {
                    bits: 4,
                    group_size: 64,
                },
                overrides_count: 0,
                mtp_bits: 4,
                mtp_group_size: 32,
                ngram_bits: 4,
                ngram_group_size: 32,
                note: "".into(),
            },
            entries,
        };

        // Test get_by_name
        assert!(manifest.get_by_name("layer.0.attn.weight").is_some());
        assert!(manifest.get_by_name("nonexistent").is_none());

        // Test get_by_kind
        assert_eq!(manifest.get_by_kind("trunk_text").len(), 3);

        // Test get_by_role
        assert_eq!(manifest.get_by_role("hc_attn").len(), 2);
        assert_eq!(manifest.get_by_role("embed_tokens").len(), 1);

        // Test get_by_layer
        assert_eq!(manifest.get_by_layer(0).len(), 1);
        assert_eq!(manifest.get_by_layer(1).len(), 1);
        assert_eq!(manifest.get_by_layer(99).len(), 0);

        // Test get_by_layer_and_role
        assert_eq!(manifest.get_by_layer_and_role(0, "hc_attn").len(), 1);
        assert_eq!(manifest.get_by_layer_and_role(0, "embed_tokens").len(), 0);
    }
}
