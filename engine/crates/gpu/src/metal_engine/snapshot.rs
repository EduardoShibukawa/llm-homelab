//! State snapshots for the V12 gate and the prefix cache: GDN/KV/PLE/
//! indexer capture and restore ([`PrefixSnapshot`], [`V12StateSnapshot`]).

use super::*;

/// Magic header for the portable [`PrefixSnapshot`] binary format.
const PREFIX_SNAPSHOT_MAGIC: &[u8; 8] = b"LLMHPS01";
/// On-disk format version tag. Bump when the layout changes.
const PREFIX_SNAPSHOT_VERSION: u32 = 1;

/// Snapshot do estado híbrido usado pelo gate V12 (GDN e cache KV).
#[derive(Debug, Clone)]
pub struct V12StateSnapshot {
    pub layer: usize,
    pub kind: &'static str,
    pub tensors: Vec<Vec<f32>>,
}

/// Snapshot para prefix cache (GDN+QSA len+PLE+history+last_hidden, opcionalmente com KV/indexer).
#[derive(Debug, Clone)]
pub struct PrefixSnapshot {
    pub prompt_len: usize,
    pub history: Vec<u32>,
    pub last_hidden: Vec<f32>,
    pub gdn: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub qsa_lens: Vec<(usize, usize)>,
    pub qsa_kv: Vec<(usize, Vec<u8>)>,
    pub qsa_indexer: Vec<(usize, crate::k_index::IndexerCacheSnapshot)>,
    pub ple: Vec<(usize, Vec<f32>, [i64; model::ple::PLE_CONTEXT_LEN])>,
}

impl PrefixSnapshot {
    /// Estimated heap footprint in bytes.
    pub fn byte_size(&self) -> usize {
        let gdn_bytes: usize = self
            .gdn
            .iter()
            .map(|(_, c, r)| (c.len() + r.len()) * std::mem::size_of::<f32>())
            .sum();
        let ple_bytes: usize = self
            .ple
            .iter()
            .map(|(_, c, h)| c.len() * std::mem::size_of::<f32>() + std::mem::size_of_val(h))
            .sum();
        let kv_bytes: usize = self.qsa_kv.iter().map(|(_, b)| b.len()).sum();
        let idx_bytes: usize = self.qsa_indexer.iter().map(|(_, s)| s.byte_size()).sum();
        gdn_bytes
            + ple_bytes
            + kv_bytes
            + idx_bytes
            + self.last_hidden.len() * std::mem::size_of::<f32>()
            + self.history.len() * std::mem::size_of::<u32>()
    }

    /// True if every QSA layer's KV bytes are stored (safe to restore across divergent prompts).
    pub fn has_full_kv(&self) -> bool {
        self.qsa_lens.is_empty() || self.qsa_kv.len() == self.qsa_lens.len()
    }

    /// Serialize this snapshot into a portable, deterministic little-endian
    /// byte blob (`PREFIX_SNAPSHOT_MAGIC` + version + length-prefixed fields).
    ///
    /// Pure `std` encoding; the size matches [`PrefixSnapshot::byte_size`]
    /// plus the per-field length headers.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_size() + 64);
        out.extend_from_slice(PREFIX_SNAPSHOT_MAGIC);
        out.extend_from_slice(&PREFIX_SNAPSHOT_VERSION.to_le_bytes());
        put_u64(&mut out, self.prompt_len as u64);
        put_u32s(&mut out, &self.history);
        put_f32s(&mut out, &self.last_hidden);
        put_u64(&mut out, self.gdn.len() as u64);
        for (layer, conv, rec) in &self.gdn {
            put_u64(&mut out, *layer as u64);
            put_f32s(&mut out, conv);
            put_f32s(&mut out, rec);
        }
        put_u64(&mut out, self.qsa_lens.len() as u64);
        for (layer, len) in &self.qsa_lens {
            put_u64(&mut out, *layer as u64);
            put_u64(&mut out, *len as u64);
        }
        put_u64(&mut out, self.qsa_kv.len() as u64);
        for (layer, bytes) in &self.qsa_kv {
            put_u64(&mut out, *layer as u64);
            put_bytes(&mut out, bytes);
        }
        put_u64(&mut out, self.qsa_indexer.len() as u64);
        for (layer, snap) in &self.qsa_indexer {
            put_u64(&mut out, *layer as u64);
            put_u64(&mut out, snap.tokens as u64);
            put_u64(&mut out, snap.blocks as u64);
            put_bytes(&mut out, &snap.raw_bytes);
            put_bytes(&mut out, &snap.pooled_bytes);
            put_bytes(&mut out, &snap.pooled_bf16_bytes);
        }
        put_u64(&mut out, self.ple.len() as u64);
        for (layer, conv, hist) in &self.ple {
            put_u64(&mut out, *layer as u64);
            put_f32s(&mut out, conv);
            for &v in hist {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Decode a blob produced by [`PrefixSnapshot::to_bytes`].
    ///
    /// Bounds-checked: returns `Err` on a bad magic/version, a truncated or
    /// corrupt payload, or any length that cannot round-trip through `usize`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);
        let magic = r.take(PREFIX_SNAPSHOT_MAGIC.len())?;
        ensure!(
            magic == PREFIX_SNAPSHOT_MAGIC,
            "bad prefix snapshot magic header"
        );
        let version = r.u32()?;
        ensure!(
            version == PREFIX_SNAPSHOT_VERSION,
            "unsupported prefix snapshot version {version}"
        );
        let prompt_len = r.usize()?;
        let history = r.u32s()?;
        let last_hidden = r.f32s()?;

        let gdn_len = r.len_checked()?;
        let mut gdn = Vec::with_capacity(gdn_len);
        for _ in 0..gdn_len {
            let layer = r.usize()?;
            let conv = r.f32s()?;
            let rec = r.f32s()?;
            gdn.push((layer, conv, rec));
        }

        let qsa_lens_len = r.len_checked()?;
        let mut qsa_lens = Vec::with_capacity(qsa_lens_len);
        for _ in 0..qsa_lens_len {
            let layer = r.usize()?;
            let len = r.usize()?;
            qsa_lens.push((layer, len));
        }

        let qsa_kv_len = r.len_checked()?;
        let mut qsa_kv = Vec::with_capacity(qsa_kv_len);
        for _ in 0..qsa_kv_len {
            let layer = r.usize()?;
            let bytes = r.bytes()?;
            qsa_kv.push((layer, bytes));
        }

        let qsa_indexer_len = r.len_checked()?;
        let mut qsa_indexer = Vec::with_capacity(qsa_indexer_len);
        for _ in 0..qsa_indexer_len {
            let layer = r.usize()?;
            let tokens = r.usize()?;
            let blocks = r.usize()?;
            let raw_bytes = r.bytes()?;
            let pooled_bytes = r.bytes()?;
            let pooled_bf16_bytes = r.bytes()?;
            qsa_indexer.push((
                layer,
                crate::k_index::IndexerCacheSnapshot {
                    tokens,
                    blocks,
                    raw_bytes,
                    pooled_bytes,
                    pooled_bf16_bytes,
                },
            ));
        }

        let ple_len = r.len_checked()?;
        let mut ple = Vec::with_capacity(ple_len);
        for _ in 0..ple_len {
            let layer = r.usize()?;
            let conv = r.f32s()?;
            let mut hist = [0i64; model::ple::PLE_CONTEXT_LEN];
            for h in hist.iter_mut() {
                *h = r.i64()?;
            }
            ple.push((layer, conv, hist));
        }

        Ok(Self {
            prompt_len,
            history,
            last_hidden,
            gdn,
            qsa_lens,
            qsa_kv,
            qsa_indexer,
            ple,
        })
    }
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u64(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_u32s(out: &mut Vec<u8>, vals: &[u32]) {
    put_u64(out, vals.len() as u64);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn put_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    put_u64(out, vals.len() as u64);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Bounds-checked little-endian reader for [`PrefixSnapshot`] blobs.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let Some(end) = self.pos.checked_add(n) else {
            bail!("prefix snapshot byte offset overflow");
        };
        if end > self.buf.len() {
            bail!(
                "truncated prefix snapshot: need {n} bytes at offset {}, have {}",
                self.pos,
                self.remaining()
            );
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("take(8) yields 8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("take(4) yields 4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn i64(&mut self) -> Result<i64> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("take(8) yields 8 bytes");
        Ok(i64::from_le_bytes(b))
    }

    fn usize(&mut self) -> Result<usize> {
        let v = self.u64()?;
        let Ok(n) = usize::try_from(v) else {
            bail!("prefix snapshot usize overflow: {v}");
        };
        Ok(n)
    }

    /// Length of a counted collection, guarded so a corrupt length can never
    /// over-allocate beyond the remaining input.
    fn len_checked(&mut self) -> Result<usize> {
        let len = self.usize()?;
        if len > self.remaining() {
            bail!(
                "truncated prefix snapshot: collection length {len} exceeds remaining {} bytes",
                self.remaining()
            );
        }
        Ok(len)
    }

    fn u32s(&mut self) -> Result<Vec<u32>> {
        let len = self.usize()?;
        if len > self.remaining() / 4 {
            bail!("truncated prefix snapshot: u32 vector length {len} exceeds remaining bytes");
        }
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            let b: [u8; 4] = chunk.try_into().expect("chunks_exact(4) yields 4 bytes");
            out.push(u32::from_le_bytes(b));
        }
        Ok(out)
    }

    fn f32s(&mut self) -> Result<Vec<f32>> {
        let len = self.usize()?;
        if len > self.remaining() / 4 {
            bail!("truncated prefix snapshot: f32 vector length {len} exceeds remaining bytes");
        }
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            let b: [u8; 4] = chunk.try_into().expect("chunks_exact(4) yields 4 bytes");
            out.push(f32::from_le_bytes(b));
        }
        Ok(out)
    }

    fn bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.usize()?;
        Ok(self.take(len)?.to_vec())
    }
}

impl MetalEngine {
    /// IDXm: cursor e conteúdo do cache do indexer de cada camada QSA
    /// (`(camada, tokens, blocos, raw[tokens*128], pooled[blocos*128])`).
    pub fn idxm_indexer_snapshot(&self) -> Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)> {
        self.settle_restore().expect("pending GDN rollback failed");
        let mut out = Vec::new();
        for (layer, item) in self.layers.iter().enumerate() {
            if let Attention::Qsa(block) = &item.attention
                && let Some(cache) = block.indexer_cache()
            {
                let dim = cache.head_dim();
                out.push((
                    layer,
                    cache.tokens(),
                    cache.blocks(),
                    cache.raw().as_f32()[..cache.tokens() * dim].to_vec(),
                    cache.pooled().as_f32()[..cache.blocks() * dim].to_vec(),
                ));
            }
        }
        out
    }

    /// Snapshot somente-leitura do estado GDN/KV para o gate V12.
    pub fn v12_state_snapshot(&self) -> Vec<V12StateSnapshot> {
        self.settle_restore().expect("pending GDN rollback failed");
        let mut snapshots = Vec::new();
        for (layer, item) in self.layers.iter().enumerate() {
            match &item.attention {
                Attention::Gdn { state, .. } => snapshots.push(V12StateSnapshot {
                    layer,
                    kind: "gdn",
                    tensors: vec![state.conv.as_f32().to_vec(), state.rec.as_f32().to_vec()],
                }),
                Attention::Qsa(block) => {
                    let cache = block.cache();
                    snapshots.push(V12StateSnapshot {
                        layer,
                        kind: "qsa_kv",
                        tensors: vec![cache.keys_f32(), cache.values_f32()],
                    });
                }
            }
        }
        snapshots
    }

    /// Snapshot mínimo para prefix cache 1-slot (GDN+QSA len+PLE+history).
    pub fn prefix_snapshot(&self) -> PrefixSnapshot {
        self.capture_prefix_snapshot(false)
    }

    /// Full portable snapshot including QSA KV and indexer bytes (safe across divergent prompts).
    pub fn prefix_snapshot_full(&self) -> PrefixSnapshot {
        self.capture_prefix_snapshot(true)
    }

    fn capture_prefix_snapshot(&self, include_kv: bool) -> PrefixSnapshot {
        self.settle_restore().expect("pending GDN rollback failed");
        let mut gdn = Vec::new();
        let mut qsa_lens = Vec::new();
        let mut qsa_kv = Vec::new();
        let mut qsa_indexer = Vec::new();
        let mut ple = Vec::new();
        let authoritative_ple_history = self.current_ple_history();
        for (layer, item) in self.layers.iter().enumerate() {
            match &item.attention {
                Attention::Gdn { state, .. } => {
                    gdn.push((
                        layer,
                        state.conv.as_f32().to_vec(),
                        state.rec.as_f32().to_vec(),
                    ));
                }
                Attention::Qsa(block) => {
                    let len = block.cache().len();
                    qsa_lens.push((layer, len));
                    if include_kv {
                        let bytes = block
                            .cache()
                            .snapshot_kv_bytes(len)
                            .expect("snapshot_kv_bytes failed");
                        qsa_kv.push((layer, bytes));
                        if let Some(idx_cache) = block.indexer_cache() {
                            qsa_indexer.push((layer, idx_cache.snapshot(len)));
                        }
                    }
                }
            }
            if let Some(p) = &item.ple {
                ple.push((
                    layer,
                    p.conv_state().as_f32().to_vec(),
                    authoritative_ple_history,
                ));
            }
        }
        PrefixSnapshot {
            prompt_len: self.history.len(),
            history: self.history.clone(),
            last_hidden: self.hyper.as_f32().to_vec(),
            gdn,
            qsa_lens,
            qsa_kv,
            qsa_indexer,
            ple,
        }
    }

    /// Restaura snapshot de prefixo (KV+indexer completos se presentes; senão só ajusta len).
    pub fn restore_prefix_snapshot(&mut self, snap: &PrefixSnapshot) -> Result<()> {
        self.settle_restore()?;
        for (layer, conv, rec) in &snap.gdn {
            let item = self.layers.get_mut(*layer).context("gdn layer")?;
            if let Attention::Gdn { state, .. } = &mut item.attention {
                state.conv.fill_f32(conv);
                state.rec.fill_f32(rec);
            }
        }
        // Prefixo já residente na GPU: o KV BF16/int8 e o indexer das posições
        // `< snap.history.len()` são bit a bit os mesmos do snapshot. Nesse caso
        // a cópia host→GPU (centenas de MB por turno quente) é desperdício: só
        // acertamos os cursores de comprimento. `sync_indexer(len)` apenas move o
        // cursor de volta (`IndexerCache::truncate`); o append seguinte reescreve
        // `>= len` e `pool_span` recompõe o bloco parcial, então é exato mesmo com
        // `self.history.len() > snap.history.len()`.
        let resident_prefix_matches = resident_prefix_matches(&self.history, &snap.history);
        if !snap.qsa_kv.is_empty() && !resident_prefix_matches {
            // Prompt divergente: restauração completa (KV + indexer) para não
            // misturar posições de prompts diferentes. `qsa_kv` e `qsa_lens` são
            // construídos em lockstep por camada, então o zip dispensa o scan O(n²).
            for ((layer, bytes), (len_layer, len)) in snap.qsa_kv.iter().zip(snap.qsa_lens.iter()) {
                debug_assert_eq!(layer, len_layer);
                let item = self.layers.get_mut(*layer).context("qsa layer")?;
                if let Attention::Qsa(block) = &mut item.attention {
                    block.cache_mut().restore_kv_bytes(*len, bytes)?;
                    if let Some(ci8) = block.cache_i8_mut() {
                        ci8.restore_from_bf16_bytes(*len, bytes)?;
                    }
                    block.sync_indexer(*len);
                }
            }
            for (layer, idx_snap) in &snap.qsa_indexer {
                let item = self.layers.get_mut(*layer).context("qsa indexer layer")?;
                if let Attention::Qsa(block) = &mut item.attention {
                    if let Some(idx_cache) = block.indexer_cache_mut() {
                        idx_cache.restore(idx_snap)?;
                    }
                }
            }
        } else {
            // Prefixo residente (ou snapshot sem bytes KV): só ajusta os
            // comprimentos lógicos — O(1) por camada, sem cópia host→GPU.
            if resident_prefix_matches && crate::config::v17_trace() {
                eprintln!(
                    "V17 restore_prefix_snapshot: skip KV/indexer restore (resident prefix, {} tokens)",
                    snap.history.len()
                );
            }
            for (layer, len) in &snap.qsa_lens {
                let item = self.layers.get_mut(*layer).context("qsa layer")?;
                if let Attention::Qsa(block) = &mut item.attention {
                    let _ = block.cache_mut().set_len(*len);
                    if let Some(ci8) = block.cache_i8_mut() {
                        let _ = ci8.set_len(*len);
                    }
                    block.sync_indexer(*len);
                }
            }
        }
        for (layer, conv, hist) in &snap.ple {
            let item = self.layers.get_mut(*layer).context("ple layer")?;
            if let Some(p) = item.ple.as_mut() {
                p.conv_state_mut().as_f32_mut().copy_from_slice(conv);
                p.set_history(*hist);
            }
        }
        if snap.last_hidden.len() == self.hyper.elements() {
            self.hyper.as_f32_mut().copy_from_slice(&snap.last_hidden);
        }
        self.history.clear();
        self.history.extend_from_slice(&snap.history);
        if let Some(plan) = self.plan.as_mut() {
            // sync plan PLE history from the last PLE layer snapshot if any
            if let Some((_, _, hist)) = snap.ple.last() {
                plan.set_ple_history(*hist);
            }
        }
        Ok(())
    }

    /// Snapshot of PLE conv state and n-gram history (for V14 state parity tests).
    pub fn ple_state_snapshot(&self) -> Option<(Vec<f32>, [i64; model::ple::PLE_CONTEXT_LEN])> {
        let conv = self
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref().map(|p| p.conv_state().as_f32().to_vec()))?;
        let history = match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => self
                .plan
                .as_ref()
                .and_then(DecodePlan::ple_history)
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
            EncodeMode::LegacySerial => self
                .layers
                .iter()
                .find_map(|l| l.ple.as_ref().map(PleBlock::history))
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
        };
        Some((conv, history))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::k_index::IndexerCacheSnapshot;

    fn sample_snapshot() -> PrefixSnapshot {
        let mut ple_hist = [0i64; model::ple::PLE_CONTEXT_LEN];
        for (i, h) in ple_hist.iter_mut().enumerate() {
            *h = (i as i64).wrapping_mul(7) - 3;
        }
        PrefixSnapshot {
            prompt_len: 3,
            history: vec![7, 8, 9],
            last_hidden: vec![0.5, -1.5, 2.25],
            gdn: vec![
                (0, vec![1.0, 2.0], vec![3.0, 4.0]),
                (2, vec![0.1], vec![0.2]),
            ],
            qsa_lens: vec![(1, 5)],
            qsa_kv: vec![(1, vec![0u8, 1, 2, 3, 4, 5])],
            qsa_indexer: vec![(
                1,
                IndexerCacheSnapshot {
                    tokens: 5,
                    blocks: 1,
                    raw_bytes: vec![9, 8, 7, 6],
                    pooled_bytes: vec![5, 4, 3, 2, 1],
                    pooled_bf16_bytes: vec![0xab, 0xcd],
                },
            )],
            ple: vec![(3, vec![10.0, 20.0], ple_hist)],
        }
    }

    fn assert_snap_eq(a: &PrefixSnapshot, b: &PrefixSnapshot) {
        assert_eq!(a.prompt_len, b.prompt_len);
        assert_eq!(a.history, b.history);
        assert_eq!(a.last_hidden, b.last_hidden);
        assert_eq!(a.gdn.len(), b.gdn.len());
        for ((al, ac, ar), (bl, bc, br)) in a.gdn.iter().zip(b.gdn.iter()) {
            assert_eq!(al, bl);
            assert_eq!(ac, bc);
            assert_eq!(ar, br);
        }
        assert_eq!(a.qsa_lens, b.qsa_lens);
        assert_eq!(a.qsa_kv, b.qsa_kv);
        assert_eq!(a.qsa_indexer.len(), b.qsa_indexer.len());
        for ((al, ai), (bl, bi)) in a.qsa_indexer.iter().zip(b.qsa_indexer.iter()) {
            assert_eq!(al, bl);
            assert_eq!(ai.tokens, bi.tokens);
            assert_eq!(ai.blocks, bi.blocks);
            assert_eq!(ai.raw_bytes, bi.raw_bytes);
            assert_eq!(ai.pooled_bytes, bi.pooled_bytes);
            assert_eq!(ai.pooled_bf16_bytes, bi.pooled_bf16_bytes);
        }
        assert_eq!(a.ple, b.ple);
    }

    #[test]
    fn roundtrip_preserves_all_fields() {
        let snap = sample_snapshot();
        let bytes = snap.to_bytes();
        let decoded = PrefixSnapshot::from_bytes(&bytes).expect("roundtrip decode");
        assert_snap_eq(&snap, &decoded);
    }

    #[test]
    fn empty_snapshot_roundtrips() {
        let snap = PrefixSnapshot {
            prompt_len: 0,
            history: Vec::new(),
            last_hidden: Vec::new(),
            gdn: Vec::new(),
            qsa_lens: Vec::new(),
            qsa_kv: Vec::new(),
            qsa_indexer: Vec::new(),
            ple: Vec::new(),
        };
        let bytes = snap.to_bytes();
        let decoded = PrefixSnapshot::from_bytes(&bytes).expect("empty roundtrip decode");
        assert_snap_eq(&snap, &decoded);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = sample_snapshot().to_bytes();
        bytes[0] ^= 0xff;
        assert!(PrefixSnapshot::from_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_bad_version() {
        let mut bytes = sample_snapshot().to_bytes();
        // Version tag sits right after the 8-byte magic header.
        bytes[8..12].copy_from_slice(&(PREFIX_SNAPSHOT_VERSION + 1).to_le_bytes());
        assert!(PrefixSnapshot::from_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_truncated_bytes() {
        let bytes = sample_snapshot().to_bytes();
        // Empty input and every non-empty strict prefix must fail.
        assert!(PrefixSnapshot::from_bytes(&[]).is_err());
        for len in [1usize, 4, 7, 8, 9, 12, bytes.len() - 1] {
            assert!(
                PrefixSnapshot::from_bytes(&bytes[..len]).is_err(),
                "decode of {len}-byte prefix should fail"
            );
        }
    }

    #[test]
    fn rejects_corrupt_length_header() {
        // A history length that points past the end of the buffer must error,
        // not panic or over-allocate.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(PREFIX_SNAPSHOT_MAGIC);
        bytes.extend_from_slice(&PREFIX_SNAPSHOT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // prompt_len
        bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // history len
        assert!(PrefixSnapshot::from_bytes(&bytes).is_err());
    }
}
