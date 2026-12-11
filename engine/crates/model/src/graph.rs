use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestTensor {
    pub name: String,
    pub file: String,
    pub kind: String,
    pub role: String,
    pub layer: Option<usize>,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
    #[serde(default)]
    pub bits: Option<u8>,
    #[serde(default)]
    pub group_size: Option<usize>,
    #[serde(default)]
    pub load_transform: String,
    pub source_container: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WeightManifest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub pack: Option<String>,
    #[serde(default)]
    pub num_tensors: Option<usize>,
    #[serde(default)]
    pub total_tensors: Option<usize>,
    pub entries: Vec<ManifestTensor>,
}

#[derive(Debug, Clone, Default)]
pub struct LayerGraph {
    pub by_name: BTreeMap<String, ManifestTensor>,
    pub by_layer: BTreeMap<usize, Vec<String>>,
    pub global: Vec<String>,
}

impl WeightManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("read manifest {}", path.display()))?;
        Ok(serde_json::from_slice(&bytes)?)
    }
}

impl LayerGraph {
    pub fn from_manifest(m: &WeightManifest) -> Self {
        let mut by_name = BTreeMap::new();
        let mut by_layer: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        let mut global = Vec::new();
        for e in &m.entries {
            by_name.insert(e.name.clone(), e.clone());
            if let Some(l) = e.layer {
                by_layer.entry(l).or_default().push(e.name.clone());
            } else {
                global.push(e.name.clone());
            }
        }
        Self {
            by_name,
            by_layer,
            global,
        }
    }

    pub fn get(&self, name: &str) -> Option<&ManifestTensor> {
        self.by_name.get(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn load_real_manifest() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join("docs/tasks/TASK-002-artifacts/manifest/manifest.json");
        if !p.exists() {
            eprintln!("skip missing manifest");
            return;
        }
        let m = WeightManifest::load(&p).unwrap();
        let g = LayerGraph::from_manifest(&m);
        assert!(g.by_name.contains_key("language_model.lm_head.weight"));
        assert!(
            g.by_name
                .contains_key("language_model.model.embed_tokens.weight")
        );
        assert!(g.by_layer.contains_key(&0));
        assert!(g.by_layer.contains_key(&39));
        // layer 0 has expected roles
        let l0 = g.by_layer.get(&0).unwrap();
        assert!(
            l0.iter()
                .any(|n| n.contains("linear_attn.in_proj_qkv.weight"))
        );
        assert!(l0.iter().any(|n| n.contains("mlp.gate.weight")));
    }
}
