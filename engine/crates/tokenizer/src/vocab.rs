use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fs;

#[derive(Debug, Clone)]
pub struct BpeVocab {
    pub encoder: FxHashMap<Vec<u8>, u32>,
    pub decoder: Vec<Vec<u8>>, // indexed by rank
}

impl BpeVocab {
    pub fn load_tiktoken_bpe(path: &std::path::Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let mut encoder: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let mut by_rank: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        for (lineno, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let token_b64 = parts
                .next()
                .with_context(|| format!("missing token at line {}", lineno + 1))?;
            let rank_str = parts
                .next()
                .with_context(|| format!("missing rank at line {}", lineno + 1))?;
            if parts.next().is_some() {
                bail!("invalid tiktoken.model line {}: extra fields", lineno + 1);
            }
            let token = STANDARD
                .decode(token_b64)
                .with_context(|| format!("invalid base64 at line {}", lineno + 1))?;
            let rank: u32 = rank_str
                .parse()
                .with_context(|| format!("invalid rank at line {}", lineno + 1))?;
            if encoder.insert(token.clone(), rank).is_some() {
                bail!("duplicate token bytes at line {}", lineno + 1);
            }
            if by_rank.insert(rank, token).is_some() {
                bail!("duplicate rank {} at line {}", rank, lineno + 1);
            }
        }
        let n = by_rank.len();
        if n == 0 {
            bail!("empty tiktoken.model");
        }
        // ranks must be contiguous 0..n-1
        let mut decoder = Vec::with_capacity(n);
        for (expected, (rank, bytes)) in by_rank.into_iter().enumerate() {
            if rank as usize != expected {
                bail!("non-contiguous ranks: expected {} got {}", expected, rank);
            }
            decoder.push(bytes);
        }
        Ok(Self { encoder, decoder })
    }

    pub fn len(&self) -> usize {
        self.decoder.len()
    }
}
