use anyhow::{Context, Result, bail};

/// Default dense-attention context limit for the MVP.
pub const DEFAULT_MAX_CONTEXT: usize = 2048;

/// Contiguous, single-sequence KV cache for one dense QSA layer.
///
/// Keys and values use row-major `[token, kv_head, head_dim]` layout. Appending
/// a chunk therefore only extends each backing vector; no per-token paging or
/// quantization is involved.
#[derive(Debug, Clone)]
pub struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    len: usize,
    kv_heads: usize,
    head_dim: usize,
    max_context: usize,
}

impl KvCache {
    pub fn new(kv_heads: usize, head_dim: usize) -> Result<Self> {
        Self::with_max_context(kv_heads, head_dim, DEFAULT_MAX_CONTEXT)
    }

    pub fn with_max_context(kv_heads: usize, head_dim: usize, max_context: usize) -> Result<Self> {
        if kv_heads == 0 || head_dim == 0 || max_context == 0 {
            bail!("KV cache heads, head_dim, and max_context must be non-zero");
        }
        Ok(Self {
            keys: Vec::new(),
            values: Vec::new(),
            len: 0,
            kv_heads,
            head_dim,
            max_context,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn offset(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.len = 0;
    }

    pub(crate) fn check_append(&self, rows: usize) -> Result<()> {
        if rows == 0 {
            bail!("KV cache append requires at least one row");
        }
        let new_len = self
            .len
            .checked_add(rows)
            .context("KV cache token count overflow")?;
        if new_len > self.max_context {
            bail!(
                "dense QSA context limit exceeded: {new_len} tokens > {} (the sparse indexer is not implemented)",
                self.max_context
            );
        }
        Ok(())
    }

    /// Append key and value chunks in `[rows, kv_heads, head_dim]` layout.
    pub fn append(&mut self, keys: &[f32], values: &[f32], rows: usize) -> Result<()> {
        self.check_append(rows)?;
        let expected = rows
            .checked_mul(self.kv_heads)
            .and_then(|size| size.checked_mul(self.head_dim))
            .context("KV cache chunk size overflow")?;
        if keys.len() != expected || values.len() != expected {
            bail!(
                "KV cache chunk length mismatch: got keys={} values={}, expected {expected} for [rows={rows}, kv_heads={}, head_dim={}]",
                keys.len(),
                values.len(),
                self.kv_heads,
                self.head_dim
            );
        }
        self.keys.extend_from_slice(keys);
        self.values.extend_from_slice(values);
        self.len += rows;
        Ok(())
    }

    /// Copy keys to `[kv_head, token, head_dim]`, the reference dump layout.
    pub fn keys_head_major(&self) -> Vec<f32> {
        to_head_major(&self.keys, self.len, self.kv_heads, self.head_dim)
    }

    /// Copy values to `[kv_head, token, head_dim]`, the reference dump layout.
    pub fn values_head_major(&self) -> Vec<f32> {
        to_head_major(&self.values, self.len, self.kv_heads, self.head_dim)
    }
}

fn to_head_major(values: &[f32], rows: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; values.len()];
    for head in 0..heads {
        for row in 0..rows {
            let source = (row * heads + head) * head_dim;
            let destination = (head * rows + row) * head_dim;
            output[destination..destination + head_dim]
                .copy_from_slice(&values[source..source + head_dim]);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_is_contiguous_and_head_major_view_matches_reference() -> Result<()> {
        let mut cache = KvCache::with_max_context(2, 2, 4)?;
        cache.append(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 1)?;
        cache.append(&[9.0, 10.0, 11.0, 12.0], &[13.0, 14.0, 15.0, 16.0], 1)?;
        assert_eq!(cache.offset(), 2);
        assert_eq!(cache.keys(), &[1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(
            cache.keys_head_major(),
            &[1.0, 2.0, 9.0, 10.0, 3.0, 4.0, 11.0, 12.0]
        );
        assert_eq!(
            cache.values_head_major(),
            &[5.0, 6.0, 13.0, 14.0, 7.0, 8.0, 15.0, 16.0]
        );
        Ok(())
    }

    #[test]
    fn append_rejects_bad_shapes_and_context_overflow() -> Result<()> {
        let mut cache = KvCache::with_max_context(2, 2, 2)?;
        assert!(cache.append(&[0.0; 3], &[0.0; 4], 1).is_err());
        assert_eq!(cache.len(), 0);
        cache.append(&[0.0; 4], &[0.0; 4], 1)?;
        assert!(cache.append(&[0.0; 4], &[0.0; 4], 2).is_err());
        assert_eq!(cache.len(), 1);
        Ok(())
    }
}
