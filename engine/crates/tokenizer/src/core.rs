use anyhow::{Context, Result, bail};
use rustc_hash::FxHashMap;
use std::path::Path;

use crate::bpe::byte_pair_encode;
use crate::pretok::PreTokenizer;
use crate::vocab::BpeVocab;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub vocab: BpeVocab,
    pub pretok: PreTokenizer,
    pub special_encoder: FxHashMap<String, u32>,
    pub special_decoder: FxHashMap<u32, Vec<u8>>,
    pub pat_str: String,
}

impl Tokenizer {
    pub fn from_pack(
        pack_dir: &Path,
        pat_str: &str,
        special_tokens: &FxHashMap<String, u32>,
    ) -> Result<Self> {
        let vocab = BpeVocab::load_tiktoken_bpe(&pack_dir.join("tiktoken.model"))?;
        let pretok = PreTokenizer::new(pat_str)?;
        let mut special_decoder = FxHashMap::default();
        for (s, id) in special_tokens.iter() {
            special_decoder.insert(*id, s.as_bytes().to_vec());
        }
        Ok(Self {
            vocab,
            pretok,
            special_encoder: special_tokens.clone(),
            special_decoder,
            pat_str: pat_str.to_string(),
        })
    }

    pub fn from_manifest(pack_dir: &Path, manifest_path: &Path) -> Result<Self> {
        let m: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest_path)?)?;
        let pat_str = m["pat_str"].as_str().context("manifest missing pat_str")?;
        let mut specials: FxHashMap<String, u32> = FxHashMap::default();
        if let Some(obj) = m.get("special_tokens").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                let id = v.as_u64().context("special token id")? as u32;
                specials.insert(k.clone(), id);
            }
        }
        Self::from_pack(pack_dir, pat_str, &specials)
    }

    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for piece in self.pretok.find_matches(text)? {
            out.extend(byte_pair_encode(piece.as_bytes(), &self.vocab.encoder));
        }
        Ok(out)
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if !allow_special || self.special_encoder.is_empty() {
            return self.encode_ordinary(text);
        }
        // Split by special tokens appearing in text. Greedy left-to-right.
        let mut out = Vec::new();
        let mut i = 0;
        let bytes = text.as_bytes();
        while i < bytes.len() {
            // find next special token occurrence
            let mut next: Option<(usize, usize, u32)> = None; // (pos, len, id)
            for (tok, id) in self.special_encoder.iter() {
                let tbytes = tok.as_bytes();
                if tbytes.is_empty() {
                    continue;
                }
                if let Some(pos) = text[i..].find(tok.as_str()) {
                    let abs = i + pos;
                    let cand = (abs, tbytes.len(), *id);
                    let better = match next {
                        None => true,
                        Some((best_pos, best_len, best_id)) => {
                            abs < best_pos
                                || (abs == best_pos
                                    && (tbytes.len() > best_len
                                        || (tbytes.len() == best_len && *id < best_id)))
                        }
                    };
                    if better {
                        next = Some(cand);
                    }
                }
            }
            if let Some((pos, len, id)) = next {
                if pos > i {
                    out.extend(self.encode_ordinary(&text[i..pos])?);
                }
                out.push(id);
                i = pos + len;
            } else {
                out.extend(self.encode_ordinary(&text[i..])?);
                break;
            }
        }
        if i == bytes.len() && !text.is_empty() && out.is_empty() {
            // text was empty segments only
        }
        Ok(out)
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(b) = self.special_decoder.get(&id) {
                out.extend_from_slice(b);
                continue;
            }
            let idx = id as usize;
            if idx >= self.vocab.decoder.len() {
                bail!("unknown token id {}", id);
            }
            out.extend_from_slice(&self.vocab.decoder[idx]);
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let bytes = self.decode_bytes(ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}
