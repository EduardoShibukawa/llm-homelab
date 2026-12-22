//! Camadas completas do prefill em lote (teacher-forced, chunked, all-logits).

use super::*;

/// Saída da execução teacher-forced de uma camada em lote (Emenda E7.1).
pub struct TeacherForcedLayerResult {
    /// Saída da camada com roteamento MoE próprio da GPU.
    pub output_own: Vec<f32>,
    /// Saída da camada com roteamento MoE teacher-forced (quando fornecido).
    pub output_forced: Option<Vec<f32>>,
    /// Índices MoE escolhidos pelo router da GPU (ordem ascendente, `[rows * TOP_K]`).
    pub gpu_idx_asc: Vec<u32>,
    /// Stream após PLE + atenção + `attn_hc.write` (sub-bloco pré-MoE).
    pub post_attn_hyper: Vec<f32>,
}

/// Executa uma camada isolada no caminho batched da V12 retornando tanto o
/// resultado com roteamento próprio quanto (opcionalmente) com roteamento MoE
/// teacher-forced, além do stream pós-atenção para diagnóstico de sub-blocos.
#[allow(clippy::too_many_arguments)]
pub fn teacher_forced_layer_e7(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    forced_idx_asc: Option<&[u32]>,
) -> Result<TeacherForcedLayerResult> {
    teacher_forced_layer_e7_impl(
        ctx,
        pipelines,
        cpu_pack,
        gpu_pack,
        layer_index,
        input,
        ids,
        forced_idx_asc,
        false,
    )
}

/// IDXm: como [`teacher_forced_layer_e7`], com a camada QSA pelo caminho em
/// lote com indexer ([`qsa_layer_sparse`]: `BlkQsa` com indexer anexado e o
/// scratch do indexer do workspace). Camadas GDN seguem iguais.
#[allow(clippy::too_many_arguments)]
pub fn teacher_forced_layer_e7_sparse(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    forced_idx_asc: Option<&[u32]>,
) -> Result<TeacherForcedLayerResult> {
    teacher_forced_layer_e7_impl(
        ctx,
        pipelines,
        cpu_pack,
        gpu_pack,
        layer_index,
        input,
        ids,
        forced_idx_asc,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn teacher_forced_layer_e7_impl(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    forced_idx_asc: Option<&[u32]>,
    sparse: bool,
) -> Result<TeacherForcedLayerResult> {
    let rows = ids.len();
    const FLAT: usize = HIDDEN_SIZE * 4;
    ensure!(
        (MIN_BATCH_ROWS..=PREFILL_CHUNK).contains(&rows) && input.len() == rows * FLAT,
        "teacher_forced_layer_e7: shape inválido"
    );
    let mut arena = Arena::new(&ctx.device);
    let mut scratch_arena = Arena::new(&ctx.device);
    let top_k = model::qsa_indexer::IndexerConfig::default().block_topk();
    let ratio = crate::k_index::IndexDims::default().ratio;
    let mut ws = if sparse {
        PrefillWorkspace::with_indexer(&mut arena, rows, rows.div_ceil(ratio), top_k)?
    } else {
        PrefillWorkspace::new(&mut arena, rows)?
    };
    let mut hyper = slice_f32(&ws.hyper, 0, rows * FLAT)?;
    hyper.fill_f32(input);
    let block_out = slice_f32(&ws.block_out, 0, rows * HIDDEN_SIZE)?;
    let hc_outputs = HcOutputs {
        mixed: slice_f32(&ws.hc_outputs.mixed, 0, rows * HIDDEN_SIZE)?,
        inject: slice_f32(&ws.hc_outputs.inject, 0, rows * 4)?,
    };
    let has_ple = gpu_pack
        .tensor(&format!(
            "language_model.model.layers.{layer_index}.ple.key_proj.weight"
        ))
        .is_some();
    let is_qsa = gpu_pack
        .tensor(&format!(
            "language_model.model.layers.{layer_index}.self_attn.q_proj.weight"
        ))
        .is_some();
    let attn_hc = HcWeights::try_open(gpu_pack, layer_index, true)?;
    let mlp_hc = HcWeights::try_open(gpu_pack, layer_index, false)?;
    let moe_w = MoeWeights::open(gpu_pack, layer_index)?;

    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    if has_ple {
        let ple_out = ple_layer(
            &mut rec,
            &mut scratch_arena,
            cpu_pack,
            gpu_pack,
            layer_index,
            &hyper,
            ids,
            &mut ws.ple_workspace,
        )?;
        k_elem::add_rp(&mut rec, &hyper, &ple_out, &hyper)?;
    }
    let attn_in = if let Some(attn_hc) = attn_hc.as_ref() {
        hc_read(
            &mut rec,
            attn_hc,
            &hyper,
            &ws.hc_workspace,
            &hc_outputs,
            rows,
        )?;
        hc_outputs.mixed.clone()
    } else {
        hyper.clone()
    };
    if is_qsa && sparse {
        let weights = QsaWeights::open(gpu_pack, layer_index)?;
        let mut block = crate::blk_qsa::BlkQsa::open(ctx, gpu_pack, layer_index, rows)?;
        block.attach_indexer_with_capacity(gpu_pack, &mut arena, rows, top_k, 1)?;
        let indexer_ws = ws
            .indexer
            .as_ref()
            .context("workspace sem scratch do indexer")?;
        qsa_layer_sparse(
            &mut rec,
            &weights,
            &mut block,
            &attn_in,
            &block_out,
            &ws.qsa_workspace,
            indexer_ws,
            &ws.qmm_partials,
            rows,
        )?;
    } else if is_qsa {
        let weights = QsaWeights::open(gpu_pack, layer_index)?;
        let mut cache = k_attn::KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, rows)?;
        qsa_layer(
            &mut rec,
            &weights,
            &mut cache,
            &attn_in,
            &block_out,
            &ws.qsa_workspace,
            &ws.qmm_partials,
            rows,
        )?;
    } else {
        let weights = GdnWeights::open(gpu_pack, layer_index)?;
        let state = GdnStateGpu::new(&mut arena)?;
        gdn_layer(
            &mut rec,
            &weights,
            &attn_in,
            &block_out,
            &state,
            &ws.gdn_workspace,
            &ws.qmm_partials,
            rows,
        )?;
    }
    if attn_hc.is_some() {
        hc_write(
            &mut rec,
            &hyper,
            &block_out,
            &hc_outputs.inject,
            &hyper,
            FLAT,
            HIDDEN_SIZE,
            4,
        )?;
    } else {
        k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
    }
    rec.commit_and_wait()?;
    scratch_arena.reset();
    let post_attn_hyper = hyper.as_f32().to_vec();

    // Caminho 1: roteamento próprio da GPU.
    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    let mlp_in = if let Some(mlp_hc) = mlp_hc.as_ref() {
        hc_read(
            &mut rec,
            mlp_hc,
            &hyper,
            &ws.hc_workspace,
            &hc_outputs,
            rows,
        )?;
        hc_outputs.mixed.clone()
    } else {
        hyper.clone()
    };
    moe_layer(
        &mut rec,
        &moe_w,
        &mlp_in,
        &block_out,
        &ws.moe_workspace,
        &ws.qmm_partials,
        rows,
    )?;
    if mlp_hc.is_some() {
        hc_write(
            &mut rec,
            &hyper,
            &block_out,
            &hc_outputs.inject,
            &hyper,
            FLAT,
            HIDDEN_SIZE,
            4,
        )?;
    } else {
        k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
    }
    rec.commit_and_wait()?;
    let output_own = hyper.as_f32().to_vec();
    let gpu_idx_asc: Vec<u32> = ws.moe_workspace.idx_asc.as_bytes()[..rows * TOP_K * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    // Caminho 2: roteamento MoE teacher-forced (quando fornecido).
    let output_forced = if let Some(forced) = forced_idx_asc {
        hyper.fill_f32(&post_attn_hyper);
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        let mlp_in = if let Some(mlp_hc) = mlp_hc.as_ref() {
            hc_read(
                &mut rec,
                mlp_hc,
                &hyper,
                &ws.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        moe_layer_with_forced_indices(
            &mut rec,
            &moe_w,
            &mlp_in,
            &block_out,
            &ws.moe_workspace,
            &ws.qmm_partials,
            rows,
            Some(forced),
        )?;
        if mlp_hc.is_some() {
            hc_write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                FLAT,
                HIDDEN_SIZE,
                4,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        rec.commit_and_wait()?;
        Some(hyper.as_f32().to_vec())
    } else {
        None
    };

    Ok(TeacherForcedLayerResult {
        output_own,
        output_forced,
        gpu_idx_asc,
        post_attn_hyper,
    })
}

/// IDXr: uma camada inteira (PLE, hc, atenção, hc, MoE com roteamento
/// próprio, hc) sobre `ids.len()` linhas teacher-forced, executada em chunks
/// de `chunk` linhas com o estado (GDN, KV da QSA densa, PLE) carregado entre
/// eles, como no laço do prefill em lote. Serve para medir o efeito do
/// tamanho do chunk por camada contra o oráculo f64. A QSA usa o caminho
/// denso (até [`PREFILL_DENSE_MAX_KEYS`] chaves, igual ao esparso).
#[allow(clippy::too_many_arguments)]
pub fn idxr_layer_chunked(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    chunk: usize,
) -> Result<Vec<f32>> {
    const FLAT: usize = HIDDEN_SIZE * 4;
    let total = ids.len();
    ensure!(
        input.len() == total * FLAT && chunk >= MIN_BATCH_ROWS && total <= PREFILL_DENSE_MAX_KEYS,
        "idxr_layer_chunked: shape inválido"
    );
    let mut arena = Arena::new(&ctx.device);
    let mut scratch_arena = Arena::new(&ctx.device);
    let mut ws = PrefillWorkspace::new(&mut arena, chunk.min(total))?;
    let has_ple = gpu_pack
        .tensor(&format!(
            "language_model.model.layers.{layer_index}.ple.key_proj.weight"
        ))
        .is_some();
    let is_qsa = gpu_pack
        .tensor(&format!(
            "language_model.model.layers.{layer_index}.self_attn.q_proj.weight"
        ))
        .is_some();
    let attn_hc = HcWeights::try_open(gpu_pack, layer_index, true)?;
    let mlp_hc = HcWeights::try_open(gpu_pack, layer_index, false)?;
    let moe_w = MoeWeights::open(gpu_pack, layer_index)?;
    let qsa_w = if is_qsa {
        Some(QsaWeights::open(gpu_pack, layer_index)?)
    } else {
        None
    };
    let gdn_w = if is_qsa {
        None
    } else {
        Some(GdnWeights::open(gpu_pack, layer_index)?)
    };
    let mut cache = if is_qsa {
        Some(k_attn::KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, total)?)
    } else {
        None
    };
    let state = GdnStateGpu::new(&mut arena)?;
    let mut out = Vec::with_capacity(total * FLAT);
    let mut r0 = 0usize;
    while r0 < total {
        let mut rows = chunk.min(total - r0);
        if total - r0 - rows > 0 && total - r0 - rows < MIN_BATCH_ROWS {
            rows = total - r0 - MIN_BATCH_ROWS;
        }
        let chunk_ids = &ids[r0..r0 + rows];
        let mut hyper = slice_f32(&ws.hyper, 0, rows * FLAT)?;
        hyper.fill_f32(&input[r0 * FLAT..(r0 + rows) * FLAT]);
        let block_out = slice_f32(&ws.block_out, 0, rows * HIDDEN_SIZE)?;
        let hc_outputs = HcOutputs {
            mixed: slice_f32(&ws.hc_outputs.mixed, 0, rows * HIDDEN_SIZE)?,
            inject: slice_f32(&ws.hc_outputs.inject, 0, rows * 4)?,
        };
        crate::prefill::idxn::refresh_flags();
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        if has_ple {
            let ple_out = ple_layer(
                &mut rec,
                &mut scratch_arena,
                cpu_pack,
                gpu_pack,
                layer_index,
                &hyper,
                chunk_ids,
                &mut ws.ple_workspace,
            )?;
            k_elem::add_rp(&mut rec, &hyper, &ple_out, &hyper)?;
        }
        let attn_in = if let Some(attn_hc) = attn_hc.as_ref() {
            hc_read(
                &mut rec,
                attn_hc,
                &hyper,
                &ws.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        if let (Some(w), Some(cache)) = (qsa_w.as_ref(), cache.as_mut()) {
            qsa_layer(
                &mut rec,
                w,
                cache,
                &attn_in,
                &block_out,
                &ws.qsa_workspace,
                &ws.qmm_partials,
                rows,
            )?;
        } else if let Some(w) = gdn_w.as_ref() {
            gdn_layer(
                &mut rec,
                w,
                &attn_in,
                &block_out,
                &state,
                &ws.gdn_workspace,
                &ws.qmm_partials,
                rows,
            )?;
        }
        if attn_hc.is_some() {
            hc_write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                FLAT,
                HIDDEN_SIZE,
                4,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        let mlp_in = if let Some(mlp_hc) = mlp_hc.as_ref() {
            hc_read(
                &mut rec,
                mlp_hc,
                &hyper,
                &ws.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        moe_layer(
            &mut rec,
            &moe_w,
            &mlp_in,
            &block_out,
            &ws.moe_workspace,
            &ws.qmm_partials,
            rows,
        )?;
        if mlp_hc.is_some() {
            hc_write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                FLAT,
                HIDDEN_SIZE,
                4,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        rec.commit_and_wait()?;
        scratch_arena.reset();
        out.extend_from_slice(&hyper.as_f32()[..rows * FLAT]);
        r0 += rows;
    }
    Ok(out)
}

/// Prefill em lote avaliando os logits de **todas** as posições (usado pelo
/// gate P3 da Emenda E1/E7 sobre todas as 156 posições, reutilizando exatamente
/// os mesmos blocos e kernels do `prefill_batched` do motor).
pub fn prefill_batched_all_logits(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    ids: &[u32],
) -> Result<Vec<f32>> {
    let rows = ids.len();
    ensure!(
        (MIN_BATCH_ROWS..=PREFILL_CHUNK).contains(&rows),
        "prefill_batched_all_logits: rows={rows} fora de [{MIN_BATCH_ROWS}, {PREFILL_CHUNK}]"
    );
    const NUM_LAYERS: usize = 40;
    const FLAT: usize = HIDDEN_SIZE * 4;

    let mut arena = Arena::new(&ctx.device);
    let mut scratch_arena = Arena::new(&ctx.device);
    let mut workspace = PrefillWorkspace::new(&mut arena, rows)?;

    let embed_w = tensor(gpu_pack, "language_model.model.embed_tokens.weight")?;
    let embed_s = tensor(gpu_pack, "language_model.model.embed_tokens.scales")?;
    let embed_b = tensor(gpu_pack, "language_model.model.embed_tokens.biases")?;
    let top = TopHead::open(gpu_pack)?;
    let vocab = top.vocab();

    enum LayerAttn {
        Gdn {
            weights: GdnWeights,
            state: GdnStateGpu,
        },
        Qsa {
            weights: QsaWeights,
            cache: k_attn::KvCacheGpu,
        },
    }
    struct LayerEntry {
        has_ple: bool,
        attn_hc: Option<HcWeights>,
        mlp_hc: Option<HcWeights>,
        attn: LayerAttn,
        moe: MoeWeights,
    }
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for layer in 0..NUM_LAYERS {
        let has_ple = gpu_pack
            .tensor(&format!(
                "language_model.model.layers.{layer}.ple.key_proj.weight"
            ))
            .is_some();
        let is_qsa = gpu_pack
            .tensor(&format!(
                "language_model.model.layers.{layer}.self_attn.q_proj.weight"
            ))
            .is_some();
        let attn = if is_qsa {
            LayerAttn::Qsa {
                weights: QsaWeights::open(gpu_pack, layer)?,
                cache: k_attn::KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, rows)?,
            }
        } else {
            LayerAttn::Gdn {
                weights: GdnWeights::open(gpu_pack, layer)?,
                state: GdnStateGpu::new(&mut arena)?,
            }
        };
        layers.push(LayerEntry {
            has_ple,
            attn_hc: HcWeights::try_open(gpu_pack, layer, true)?,
            mlp_hc: HcWeights::try_open(gpu_pack, layer, false)?,
            attn,
            moe: MoeWeights::open(gpu_pack, layer)?,
        });
    }

    let mut tokens = slice_f32(&workspace.tokens, 0, rows)?;
    fill_u32(&mut tokens, ids)?;
    let embedded = slice_f32(&workspace.embedded, 0, rows * HIDDEN_SIZE)?;
    let hyper = slice_f32(&workspace.hyper, 0, rows * FLAT)?;
    let block_out = slice_f32(&workspace.block_out, 0, rows * HIDDEN_SIZE)?;
    let hc_outputs = HcOutputs {
        mixed: slice_f32(&workspace.hc_outputs.mixed, 0, rows * HIDDEN_SIZE)?,
        inject: slice_f32(&workspace.hc_outputs.inject, 0, rows * 4)?,
    };

    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    k_elem::embed_rows(
        &mut rec,
        &embed_w,
        &embed_s,
        &embed_b,
        &tokens,
        &embedded,
        HIDDEN_SIZE,
    )?;
    k_elem::tile_embed(&mut rec, &embedded, &hyper, HIDDEN_SIZE, 4)?;
    for (layer_index, layer) in layers.iter_mut().enumerate() {
        if layer.has_ple {
            let ple_out = ple_layer(
                &mut rec,
                &mut scratch_arena,
                cpu_pack,
                gpu_pack,
                layer_index,
                &hyper,
                ids,
                &mut workspace.ple_workspace,
            )?;
            k_elem::add_rp(&mut rec, &hyper, &ple_out, &hyper)?;
        }
        let attn_in = if let Some(attn_hc) = layer.attn_hc.as_ref() {
            hc_read(
                &mut rec,
                attn_hc,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        match &mut layer.attn {
            LayerAttn::Gdn { weights, state } => {
                gdn_layer(
                    &mut rec,
                    weights,
                    &attn_in,
                    &block_out,
                    state,
                    &workspace.gdn_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
            LayerAttn::Qsa { weights, cache } => {
                qsa_layer(
                    &mut rec,
                    weights,
                    cache,
                    &attn_in,
                    &block_out,
                    &workspace.qsa_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
        }
        if layer.attn_hc.is_some() {
            hc_write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                FLAT,
                HIDDEN_SIZE,
                4,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        let mlp_in = if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
            hc_read(
                &mut rec,
                mlp_hc,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        moe_layer(
            &mut rec,
            &layer.moe,
            &mlp_in,
            &block_out,
            &workspace.moe_workspace,
            &workspace.qmm_partials,
            rows,
        )?;
        if layer.mlp_hc.is_some() {
            hc_write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                FLAT,
                HIDDEN_SIZE,
                4,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
    }

    // Mixer final sobre todas as `rows` posições.
    let top_mixed = slice_f32(&workspace.block_out, 0, rows * HIDDEN_SIZE)?;
    top.top_mixer(&mut rec, &hyper, &workspace.hc_workspace, &top_mixed, rows)?;
    rec.commit_and_wait()?;
    scratch_arena.reset();

    // Avalia `lm_head` em fatias de até 32 linhas (≤ 32 MiB f32 na GPU) mantendo
    // `M >= VL=13` para usar o mesmo `qmm` do prefill em lote.
    const LOGIT_SLICE: usize = 32;
    let slice_buf = arena.alloc_f32(LOGIT_SLICE * vocab)?;
    let mut all_logits = Vec::with_capacity(rows * vocab);
    let mut offset = 0usize;
    let vl = model::mlx_emu::qk::batch_limit(top.lm_head().input, top.lm_head().out);
    while offset < rows {
        let remaining = rows - offset;
        let mut take = remaining.min(LOGIT_SLICE);
        if remaining > take && remaining - take < vl {
            take = remaining - vl;
        }
        let x_slice = slice_f32(&top_mixed, offset * HIDDEN_SIZE, take * HIDDEN_SIZE)?;
        let y_slice = slice_f32(&slice_buf, 0, take * vocab)?;
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        if take >= vl {
            qmm_project(
                &mut rec,
                top.lm_head(),
                &x_slice,
                &workspace.qmm_partials,
                &y_slice,
                take,
            )?;
        } else {
            top.logits(&mut rec, &x_slice, &y_slice, take)?;
        }
        rec.commit_and_wait()?;
        all_logits.extend_from_slice(y_slice.as_f32());
        offset += take;
    }
    Ok(all_logits)
}
