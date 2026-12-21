//! State snapshots for the V12 gate and the prefix cache: GDN/KV/PLE/
//! indexer capture and restore ([`PrefixSnapshot`], [`V12StateSnapshot`]).

use super::*;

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
                    gdn.push((layer, state.conv.as_f32().to_vec(), state.rec.as_f32().to_vec()));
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
                ple.push((layer, p.conv_state().as_f32().to_vec(), authoritative_ple_history));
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
            for ((layer, bytes), (len_layer, len)) in
                snap.qsa_kv.iter().zip(snap.qsa_lens.iter())
            {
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
