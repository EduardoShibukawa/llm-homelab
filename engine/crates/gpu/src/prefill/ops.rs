//! Dispatches de kernels do prefill em lote (HC, PLE, qmm, GDN, MoE, QSA).

use super::*;

/// GEMM denso BF16 no regime em lote do MLX (`simdgroup_matrix` quando
/// `K % 32 == 0` e `N >= 32`, preservando a ordem exata de `k_dense::dense_steel`).
fn dense_matmul_rows(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    rows: usize,
    out: usize,
    input: usize,
) -> Result<()> {
    dense_matmul_rows_scratch(rec, x, weight, y, rows, out, input, None)
}

/// IDXn: split-k do Steel em duas passadas (parciais por partição em
/// threadgroups separados + soma em ordem), bit a bit igual ao split-k dentro
/// do kernel, com `partitions`× mais threadgroups (hc.down: 64 → 256).
fn idxn_dense_splitk(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    scratch: &BufView,
    rows: usize,
    out: usize,
    input: usize,
    partitions: usize,
    partition: usize,
) -> Result<()> {
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXN_DENSE_PART),
        &[
            (weight.buffer(), weight.offset),
            (x.buffer(), x.offset()),
            (scratch.buffer(), scratch.offset()),
        ],
        &[
            input as u32,
            out as u32,
            rows as u32,
            partitions as u32,
            partition as u32,
        ],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: out / 32,
                height: rows.div_ceil(64),
                depth: partitions,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn dense part {}", weight.name))?;
    let count = rows * out;
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXN_DENSE_SUM),
        &[
            (scratch.buffer(), scratch.offset()),
            (y.buffer(), y.offset()),
        ],
        &[count as u32, partitions as u32],
        2,
        DispatchShape::linear(
            count.div_ceil(PREFILL_COMBINE_THREADS),
            PREFILL_COMBINE_THREADS,
        ),
    )
    .with_context(|| format!("prefill: idxn dense sum {}", weight.name))
}

#[allow(clippy::too_many_arguments)]
fn dense_matmul_rows_scratch(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    rows: usize,
    out: usize,
    input: usize,
    idxn_scratch: Option<&BufView>,
) -> Result<()> {
    ensure!(
        weight.shape == [out, input],
        "prefill: dense {} tem shape {:?}, esperado [{out}, {input}]",
        weight.name,
        weight.shape
    );
    let kernel = k_dense::dense_kernel(rows, out, input);
    let (partitions, partition) = match kernel {
        k_dense::DenseKernel::Steel => (0usize, 0usize),
        k_dense::DenseKernel::SplitK {
            partitions,
            partition,
        } => (partitions, partition),
        k_dense::DenseKernel::Gemv { .. } => {
            k_dense::matmul(rec, x, weight, y, rows)
                .with_context(|| format!("prefill: dense matmul {}", weight.name))?;
            return Ok(());
        }
    };
    if out <= 16 && partitions > 0 && partitions <= 32 && input.is_multiple_of(4) {
        return rec
            .dispatch(
                &PipelineKey::new(KERNEL_DENSE_NARROW_SPLITK),
                &[
                    (weight.buffer(), weight.offset),
                    (x.buffer(), x.offset()),
                    (y.buffer(), y.offset()),
                ],
                &[
                    input as u32,
                    out as u32,
                    rows as u32,
                    partitions as u32,
                    partition as u32,
                ],
                3,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: out,
                        height: rows,
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                },
            )
            .with_context(|| format!("prefill: dense narrow {}", weight.name));
    }
    let fast_ok = out >= 32
        && input.is_multiple_of(32)
        && (partitions == 0
            || (partition % 32 == 0 && (input - (partitions - 1) * partition).is_multiple_of(32)));
    if fast_ok
        && partitions > 0
        && out.is_multiple_of(32)
        && idxn::on(idxn::HC)
        && let Some(scratch) = idxn_scratch
        && scratch.elements() >= partitions * rows * out
    {
        return idxn_dense_splitk(
            rec, x, weight, y, scratch, rows, out, input, partitions, partition,
        );
    }
    if !fast_ok {
        k_dense::matmul(rec, x, weight, y, rows)
            .with_context(|| format!("prefill: dense matmul {}", weight.name))?;
        return Ok(());
    }
    rec.dispatch(
        &PipelineKey::new(KERNEL_DENSE_STEEL),
        &[
            (weight.buffer(), weight.offset),
            (x.buffer(), x.offset()),
            (y.buffer(), y.offset()),
        ],
        &[
            input as u32,
            out as u32,
            rows as u32,
            partitions as u32,
            partition as u32,
        ],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: out.div_ceil(64),
                height: rows.div_ceil(64),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: dense steel {}", weight.name))
}

/// `hc_read` em largura `rows`, preservando a aritmética M=1 do decode.
pub fn hc_read(
    rec: &mut Recorder<'_>,
    weights: &HcWeights,
    hyper: &BufView,
    ws: &HcWorkspace,
    out: &HcOutputs,
    rows: usize,
) -> Result<()> {
    const HIDDEN: usize = 2048;
    const STREAMS: usize = 4;
    const LOWRANK: usize = 256;
    const EPS: f32 = 1e-6;

    let flat = HIDDEN * STREAMS;
    let normed = slice_f32(&ws.normed, 0, rows * flat)?;
    let mut mix = slice_f32(&ws.mix, 0, rows * LOWRANK)?;
    let gates = slice_f32(&ws.gates, 0, rows * flat)?;
    let mixed = slice_f32(&out.mixed, 0, rows * HIDDEN)?;

    k_elem::grouped_rms_norm(rec, hyper, &weights.norm, &normed, HIDDEN, EPS)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.norm")?;
    // IDXn: `gates` (escrito só pelo `up`, depois) serve de scratch dos
    // parciais do split-k do `down` (2 x rows x 256 << rows x 8192).
    dense_matmul_rows_scratch(
        rec,
        &normed,
        &weights.down,
        &mix,
        rows,
        LOWRANK,
        flat,
        Some(&gates),
    )?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.down")?;
    down_silu(rec, &mut mix, STREAMS)?;
    let up_fused = idxn::on(idxn::HC)
        && weights.up.shape == [flat, LOWRANK]
        && LOWRANK.is_multiple_of(32)
        && matches!(
            k_dense::dense_kernel(rows, flat, LOWRANK),
            k_dense::DenseKernel::Steel
        );
    if up_fused {
        // IDXn: up + gate_mean num kernel só (sem escrever/reler `gates`).
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_HC_UP_MEAN),
            &[
                (weights.up.buffer(), weights.up.offset),
                (mix.buffer(), mix.offset()),
                (normed.buffer(), normed.offset()),
                (mixed.buffer(), mixed.offset()),
            ],
            &[LOWRANK as u32, HIDDEN as u32, rows as u32],
            4,
            DispatchShape {
                threadgroups: MTLSize {
                    width: HIDDEN / 16,
                    height: rows.div_ceil(64),
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            },
        )
        .context("prefill: idxn hc up+mean")?;
        crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.up")?;
    } else {
        dense_matmul_rows(rec, &mix, &weights.up, &gates, rows, flat, LOWRANK)?;
        crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.up")?;
        let n_out = rows * HIDDEN;
        rec.dispatch(
            &PipelineKey::new(KERNEL_HC_GATE_MEAN),
            &[
                (gates.buffer(), gates.offset()),
                (normed.buffer(), normed.offset()),
                (mixed.buffer(), mixed.offset()),
            ],
            &[n_out as u32, STREAMS as u32, HIDDEN as u32],
            3,
            DispatchShape::linear(
                n_out.div_ceil(PREFILL_COMBINE_THREADS),
                PREFILL_COMBINE_THREADS,
            ),
        )?;
    }
    let mut inject = slice_f32(&out.inject, 0, rows * STREAMS)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.gate_mean")?;
    dense_matmul_rows(rec, &normed, &weights.inject, &inject, rows, STREAMS, flat)?;
    inject_gate(rec, &mut inject, STREAMS)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.inject")?;
    Ok(())
}

/// PLE em largura `rows`, com as projeções densas no mesmo regime M=1 do
/// decode e o estado convolucional maintained entre chunks.
pub fn ple_layer(
    rec: &mut Recorder<'_>,
    scratch_arena: &mut Arena,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer: usize,
    hidden: &BufView,
    ids: &[u32],
    ws: &mut PleWorkspace,
) -> Result<BufView> {
    let rows = ids.len();
    ensure!(rows > 0, "prefill PLE: ids vazio");
    ensure!(
        hidden.elements() == rows * PLE_FLAT,
        "prefill PLE: hidden {} != {rows}*{PLE_FLAT}",
        hidden.elements()
    );

    let weights = PleWeights::load(cpu_pack, layer)?;
    let embedding = weights.embedding(ids, ws.history)?;
    ensure!(
        embedding.values.len() == rows * PLE_EMBED_DIM,
        "prefill PLE: embedding tem {} elementos",
        embedding.values.len()
    );

    let base = format!("language_model.model.layers.{layer}.ple");
    let key_proj = tensor(gpu_pack, &format!("{base}.key_proj.weight"))?;
    let value_proj = tensor(gpu_pack, &format!("{base}.value_proj.weight"))?;
    let norm_key = tensor(gpu_pack, &format!("{base}.norm_key.weight"))?;
    let norm_query = tensor(gpu_pack, &format!("{base}.norm_query.weight"))?;
    let norm_conv = tensor(gpu_pack, &format!("{base}.norm_conv.weight"))?;
    let conv_weight = tensor(gpu_pack, &format!("{base}.conv_weight"))?;

    let mut embedding_gpu = scratch_arena.alloc_f32(rows * PLE_EMBED_DIM)?;
    embedding_gpu.fill_f32(&embedding.values);
    let value = scratch_arena.alloc_f32(rows * PLE_HIDDEN)?;
    let gates = scratch_arena.alloc_f32(rows * PLE_STREAMS)?;
    // Reutiliza três buffers de largura PLE_FLAT (3 x 16 MiB = 48 MiB em 512
    // linhas, abaixo do limite de 64 MiB de scratch f32) sem sobreposição
    // entre entrada e saída em nenhum kernel.
    let buf_a = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let buf_b = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let buf_c = scratch_arena.alloc_f32(rows * PLE_FLAT)?;

    dense_matmul_rows(
        rec,
        &embedding_gpu,
        &key_proj,
        &buf_a,
        rows,
        PLE_FLAT,
        PLE_EMBED_DIM,
    )?;
    dense_matmul_rows(
        rec,
        &embedding_gpu,
        &value_proj,
        &value,
        rows,
        PLE_HIDDEN,
        PLE_EMBED_DIM,
    )?;
    k_elem::grouped_rms_norm(rec, &buf_a, &norm_key, &buf_b, PLE_HIDDEN, blk_ple::RMS_EPS)?;
    k_elem::grouped_rms_norm(
        rec,
        hidden,
        &norm_query,
        &buf_a,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    blk_ple::gate(rec, &buf_b, &buf_a, &value, &buf_c, &gates)?;
    k_elem::grouped_rms_norm(
        rec,
        &buf_c,
        &norm_conv,
        &buf_a,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    blk_ple::conv1d(rec, &buf_a, &conv_weight, &ws.conv_state, &buf_b)?;
    k_elem::silu(rec, &buf_b, &buf_a)?;
    k_elem::add_rp(rec, &buf_c, &buf_a, &buf_b)?;
    ws.history = embedding.next_history;
    Ok(buf_b)
}

// ------------------------------------------------------------------ GDN

/// `qmm_t` em lote, com peso desquantizado para BF16 e acumulação f32 em K.
/// Matrizes estreitas usam o split-k já validado pela V8b; as demais usam o
/// tile BM=128/BN=64 da V12, que reutiliza cada peso por todas as linhas.
pub fn qmm_batch(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    let min_rows = model::mlx_emu::qk::batch_limit(mat.input, mat.out);
    ensure!(rows >= min_rows, "prefill qmm: rows {rows} < {min_rows}");
    let split_k = k_qmm::choose_split_k(rows, mat.out, mat.input, mat.group_size);
    if split_k != 1 {
        let partition = mat.input / split_k;
        if partition.is_multiple_of(32) && mat.out >= 16 {
            let kernel = match mat.bits {
                4 => KERNEL_QMM_SPLITK_Q4,
                8 => KERNEL_QMM_SPLITK_Q8,
                bits => return Err(anyhow!("prefill: bits {bits} não suportado")),
            };
            rec.dispatch(
                &PipelineKey::new(kernel),
                &[
                    (x.buffer(), x.offset()),
                    (mat.weight.buffer(), mat.weight.offset),
                    (mat.scales.buffer(), mat.scales.offset),
                    (mat.biases.buffer(), mat.biases.offset),
                    (partials.buffer(), partials.offset()),
                ],
                &[
                    mat.input as u32,
                    mat.out as u32,
                    rows as u32,
                    mat.group_size as u32,
                    partition as u32,
                ],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: mat.out.div_ceil(64),
                        height: rows.div_ceil(64),
                        depth: split_k,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                },
            )
            .with_context(|| format!("prefill: qmm splitk {}", mat.weight.name))?;
            rec.dispatch(
                &PipelineKey::new(k_qmm::QMM_SPLITK_REDUCE),
                &[
                    (partials.buffer(), partials.offset()),
                    (y.buffer(), y.offset()),
                ],
                &[rows as u32, mat.out as u32, split_k as u32],
                2,
                k_qmm::splitk_reduce_shape(rows * mat.out),
            )
            .with_context(|| format!("prefill: qmm splitk reduce {}", mat.weight.name))?;
            return Ok(());
        }
        k_qmm::quantized_matmul(rec, mat, x, partials, y, rows)
            .with_context(|| format!("prefill: qmm split-k {}", mat.weight.name))?;
        return Ok(());
    }
    if idxn::on(idxn::QMM) && idxn_qmm_v1(rec, mat, x, y, rows)? {
        return Ok(());
    }
    let kernel = match mat.bits {
        4 => KERNEL_QMM_Q4,
        8 => KERNEL_QMM_Q8,
        bits => return Err(anyhow!("prefill: bits {bits} não suportado")),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[
            mat.input as u32,
            mat.out as u32,
            rows as u32,
            mat.group_size as u32,
        ],
        5,
        DispatchShape {
            threadgroups: MTLSize {
                width: mat.out.div_ceil(64),
                height: rows.div_ceil(64),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: qmm batch {}", mat.weight.name))
}

/// IDXn: `qmm_t` sem split-k com tiles de 128 linhas (bit a bit igual ao
/// `k_prefill_qmm_*`). Devolve `false` quando o shape não serve (o chamador
/// usa o kernel V12).
pub fn idxn_qmm_v1(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<bool> {
    // Só onde o micro-bench mediu ganho (N largo, K = 2048: in_proj_qkv/z,
    // q_proj); out_proj (K = 4096) e o shared expert (N = 512) ficam no V12.
    if !mat.out.is_multiple_of(64)
        || mat.out < 4096
        || mat.input > 2048
        || !mat.input.is_multiple_of(32)
        || !mat.group_size.is_multiple_of(8)
        || rows < 256
    {
        return Ok(false);
    }
    let kernel = match mat.bits {
        4 => KERNEL_IDXN_QMM_V1_Q4,
        8 => KERNEL_IDXN_QMM_V1_Q8,
        _ => return Ok(false),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[
            mat.input as u32,
            mat.out as u32,
            rows as u32,
            mat.group_size as u32,
        ],
        5,
        DispatchShape {
            threadgroups: MTLSize {
                width: mat.out / 64,
                height: rows.div_ceil(128),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn qmm v1 {}", mat.weight.name))?;
    Ok(true)
}

pub fn qmm_project(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    qmm_batch(rec, mat, x, partials, y, rows)
}

/// Uma camada GDN em largura `rows`.
///
/// As projeções usam o `qmm` da V8b.  A convolução e o delta-rule scan usam
/// os kernels V5a/V5b, mas são despachados diretamente para remover o limite
/// de quatro linhas dos wrappers de decode: o kernel da convolução já percorre
/// T linhas e o da recorrência faz o scan sequencial por token dentro do mesmo
/// dispatch (um simdgroup por `(head, dv)`).
pub fn gdn_layer(
    rec: &mut Recorder<'_>,
    weights: &GdnWeights,
    x: &BufView,
    out: &BufView,
    state: &GdnStateGpu,
    ws: &GdnWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows >= MIN_BATCH_ROWS,
        "prefill GDN: rows {rows} < {MIN_BATCH_ROWS}"
    );
    let qkv = slice_f32(&ws.qkv, 0, rows * GDN_CONV_DIM)?;
    let z = slice_f32(&ws.z, 0, rows * GDN_VALUE_DIM)?;
    let a = slice_f32(&ws.a, 0, rows * GDN_VALUE_HEADS)?;
    let b = slice_f32(&ws.b, 0, rows * GDN_VALUE_HEADS)?;
    qmm_project(rec, &weights.in_proj_qkv, x, partials, &qkv, rows)?;
    qmm_project(rec, &weights.in_proj_z, x, partials, &z, rows)?;
    qmm_project(rec, &weights.in_proj_b, x, partials, &b, rows)?;
    qmm_project(rec, &weights.in_proj_a, x, partials, &a, rows)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.in_proj")?;

    // Conv causal sobre T linhas.  Um thread mantém o estado do canal e
    // percorre as linhas em ordem; o estado final fica pronto para o chunk
    // seguinte.
    let conv = slice_f32(&ws.conv, 0, rows * GDN_CONV_DIM)?;
    if idxn::on(idxn::SCAN) && rows >= 3 {
        // IDXn: conv paralela em (linha, canal) + atualização do estado.
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_GDN_CONV_ROWS),
            &[
                (qkv.buffer(), qkv.offset()),
                (weights.conv_weight.buffer(), weights.conv_weight.offset),
                (state.conv.buffer(), state.conv.offset()),
                (conv.buffer(), conv.offset()),
            ],
            &[rows as u32],
            4,
            DispatchShape {
                threadgroups: MTLSize {
                    width: GDN_CONV_DIM.div_ceil(GDN_ELEM_THREADS),
                    height: rows,
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: GDN_ELEM_THREADS,
                    height: 1,
                    depth: 1,
                },
            },
        )?;
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_GDN_CONV_STATE),
            &[
                (qkv.buffer(), qkv.offset()),
                (state.conv.buffer(), state.conv.offset()),
            ],
            &[rows as u32],
            2,
            DispatchShape::linear(GDN_CONV_DIM.div_ceil(GDN_ELEM_THREADS), GDN_ELEM_THREADS),
        )?;
    } else {
        rec.dispatch(
            &PipelineKey::new(k_gdn::KERNEL_CONV1D),
            &[
                (qkv.buffer(), qkv.offset()),
                (weights.conv_weight.buffer(), weights.conv_weight.offset),
                (state.conv.buffer(), state.conv.offset()),
                (conv.buffer(), conv.offset()),
            ],
            &[rows as u32],
            4,
            DispatchShape::linear(GDN_CONV_DIM.div_ceil(GDN_ELEM_THREADS), GDN_ELEM_THREADS),
        )?;
    }
    let activated = slice_f32(&ws.activated, 0, rows * GDN_CONV_DIM)?;
    k_elem::silu(rec, &conv, &activated)?;

    let q_l2 = slice_f32(&ws.q_l2, 0, rows * GDN_KEY_DIM)?;
    let q = slice_f32(&ws.q, 0, rows * GDN_KEY_DIM)?;
    let k = slice_f32(&ws.k, 0, rows * GDN_KEY_DIM)?;
    let v = slice_f32(&ws.v, 0, rows * GDN_VALUE_DIM)?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_L2NORM_PRECISE),
        &[
            (activated.buffer(), activated.offset()),
            (q_l2.buffer(), q_l2.offset()),
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
        ],
        &[k_gdn::q_scale().to_bits(), k_gdn::L2_EPS.to_bits()],
        5,
        DispatchShape::linear(rows * GDN_KEY_HEADS, 32),
    )?;

    let g = slice_f32(&ws.g, 0, rows * GDN_VALUE_HEADS)?;
    let beta = slice_f32(&ws.beta, 0, rows * GDN_VALUE_HEADS)?;
    let a_plus = slice_f32(&ws.a_plus, 0, rows * GDN_VALUE_HEADS)?;
    let softplus = slice_f32(&ws.softplus, 0, rows * GDN_VALUE_HEADS)?;
    rec.dispatch(
        &PipelineKey::new(k_gdn::KERNEL_GATES),
        &[
            (a.buffer(), a.offset()),
            (b.buffer(), b.offset()),
            (weights.a_log.buffer(), weights.a_log.offset),
            (weights.dt_bias.buffer(), weights.dt_bias.offset),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (a_plus.buffer(), a_plus.offset()),
            (softplus.buffer(), softplus.offset()),
        ],
        &[(rows * GDN_VALUE_HEADS) as u32],
        8,
        DispatchShape::linear(
            (rows * GDN_VALUE_HEADS).div_ceil(GDN_ELEM_THREADS),
            GDN_ELEM_THREADS,
        ),
    )?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_COMPUTE_G_PRECISE),
        &[
            (softplus.buffer(), softplus.offset()),
            (weights.a_log.buffer(), weights.a_log.offset),
            (g.buffer(), g.offset()),
        ],
        &[(rows * GDN_VALUE_HEADS) as u32],
        3,
        DispatchShape::linear(
            (rows * GDN_VALUE_HEADS).div_ceil(GDN_ELEM_THREADS),
            GDN_ELEM_THREADS,
        ),
    )?;

    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.conv_l2_gates")?;
    // Delta-rule scan: um dispatch, sem barreira global, sequencial em T.
    let y = slice_f32(&ws.y, 0, rows * GDN_VALUE_DIM)?;
    if idxr::on(idxr::GDN_SCAN) {
        // IDXr alavanca 2: várias colunas por simdgroup, árvore local + poucos
        // shuffles (mesma árvore de somas do `simd_sum`).
        let (kernel, lpc, sg_per_tg) = idxr::scan_kernel();
        let simdgroups = GDN_VALUE_HEADS * GDN_HEAD_DIM / (32 / lpc);
        ensure!(simdgroups.is_multiple_of(sg_per_tg), "IDXr scan: grid");
        rec.dispatch(
            &PipelineKey::new(kernel),
            &[
                (q.buffer(), q.offset()),
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (g.buffer(), g.offset()),
                (beta.buffer(), beta.offset()),
                (state.rec.buffer(), state.rec.offset()),
                (y.buffer(), y.offset()),
            ],
            &[rows as u32],
            7,
            DispatchShape::linear(simdgroups / sg_per_tg, 32 * sg_per_tg),
        )?;
    } else if idxn::on(idxn::SCAN) {
        // IDXn: estado em registradores e entradas da próxima linha
        // antecipadas; bit a bit igual ao `k_gdn_recurrence` sem checkpoint.
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_GDN_SCAN),
            &[
                (q.buffer(), q.offset()),
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (g.buffer(), g.offset()),
                (beta.buffer(), beta.offset()),
                (state.rec.buffer(), state.rec.offset()),
                (y.buffer(), y.offset()),
            ],
            &[rows as u32],
            7,
            DispatchShape::linear(
                GDN_VALUE_HEADS * GDN_HEAD_DIM / IDXN_SCAN_COLUMNS_PER_TG,
                GDN_REC_THREADS * IDXN_SCAN_COLUMNS_PER_TG,
            ),
        )?;
    } else {
        rec.dispatch(
            &PipelineKey::new(crate::blk_gdn::KERNEL_RECURRENCE),
            &[
                (q.buffer(), q.offset()),
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (g.buffer(), g.offset()),
                (beta.buffer(), beta.offset()),
                (state.rec.buffer(), state.rec.offset()),
                (y.buffer(), y.offset()),
                (state.rec.buffer(), state.rec.offset()),
            ],
            &[
                rows as u32,
                (GDN_CONV_STATE_LEN + GDN_REC_STATE_LEN) as u32,
                0,
            ],
            8,
            DispatchShape::linear(GDN_VALUE_HEADS * GDN_HEAD_DIM, GDN_REC_THREADS),
        )?;
    }

    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.scan")?;
    let normed = slice_f32(&ws.normed, 0, rows * GDN_VALUE_DIM)?;
    k_elem::rms_norm_row(
        rec,
        &y,
        Some(&weights.norm_weight),
        &normed,
        GDN_HEAD_DIM,
        crate::blk_gdn::GDN_RMS_EPS,
    )?;
    let gated = slice_f32(&ws.gated, 0, rows * GDN_VALUE_DIM)?;
    rec.dispatch(
        &PipelineKey::new(crate::blk_gdn::KERNEL_SIGMOID_GATE),
        &[
            (normed.buffer(), normed.offset()),
            (z.buffer(), z.offset()),
            (gated.buffer(), gated.offset()),
        ],
        &[gated.elements() as u32],
        3,
        DispatchShape::linear(
            gated.elements().div_ceil(GDN_ELEM_THREADS),
            GDN_ELEM_THREADS,
        ),
    )?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.norm_gate")?;
    qmm_project(rec, &weights.out_proj, &gated, partials, out, rows)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.out_proj")?;
    Ok(())
}

/// `gather_qmm_rhs` em tiles de 16 linhas por expert.
///
/// Esta é a mesma aritmética da V8b (peso BF16, x BF16, soma f32 em K
/// crescente), mas o kernel V12 reutiliza o tile de peso para até 16 tokens do
/// mesmo expert.  A API V8b fica disponível como oráculo de referência.
pub fn gather_qmm_rhs_tiled(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    offsets: &BufView,
    counts: &BufView,
    y: &BufView,
) -> Result<()> {
    ensure!(mat.bits == 4 || mat.bits == 8, "gather qmm: bits inválidos");
    let kernel = if mat.bits == 4 {
        KERNEL_GATHER_Q4
    } else {
        KERNEL_GATHER_Q8
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (offsets.buffer(), offsets.offset()),
            (counts.buffer(), counts.offset()),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        8,
        DispatchShape {
            threadgroups: MTLSize {
                width: mat.out.div_ceil(64),
                height: 1,
                depth: NUM_EXPERTS,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Gate + Up + SiLU(gate) * up de um expert em um único dispatch, reutilizando
/// o tile de x e eliminando os buffers intermediários `gate` e `up`.
pub fn gather_qmm_rhs_dual_silu_mul(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    offsets: &BufView,
    counts: &BufView,
    hidden_out: &BufView,
) -> Result<()> {
    ensure!(
        gate_mat.bits == up_mat.bits
            && gate_mat.input == up_mat.input
            && gate_mat.out == up_mat.out
            && gate_mat.group_size == up_mat.group_size,
        "prefill: gate/up incompatíveis"
    );
    let kernel = if gate_mat.bits == 4 {
        KERNEL_GATHER_DUAL_Q4
    } else if gate_mat.bits == 8 {
        KERNEL_GATHER_DUAL_Q8
    } else {
        return Err(anyhow!("prefill: bits {} não suportado", gate_mat.bits));
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (gate_mat.weight.buffer(), gate_mat.weight.offset),
            (gate_mat.scales.buffer(), gate_mat.scales.offset),
            (gate_mat.biases.buffer(), gate_mat.biases.offset),
            (up_mat.weight.buffer(), up_mat.weight.offset),
            (up_mat.scales.buffer(), up_mat.scales.offset),
            (up_mat.biases.buffer(), up_mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (offsets.buffer(), offsets.offset()),
            (counts.buffer(), counts.offset()),
            (hidden_out.buffer(), hidden_out.offset()),
        ],
        &[
            gate_mat.input as u32,
            gate_mat.out as u32,
            gate_mat.group_size as u32,
        ],
        11,
        DispatchShape {
            threadgroups: MTLSize {
                width: gate_mat.out.div_ceil(64),
                height: 1,
                depth: NUM_EXPERTS,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// IDXn: monta a lista de tiles `(expert, m0)` de até [`IDXN_V1_BM`] linhas a
/// partir de `counts` (depois da ordenação), sem readback.
pub fn idxn_build_moe_tiles(rec: &mut Recorder<'_>, ws: &MoeWorkspace) -> Result<()> {
    ensure!(
        NUM_EXPERTS == 256,
        "IDXn: lista de tiles assume 256 experts"
    );
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXN_MOE_TILES),
        &[
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.idxn_tiles.buffer(), ws.idxn_tiles.offset()),
            (ws.idxn_tile_total.buffer(), ws.idxn_tile_total.offset()),
        ],
        &[IDXN_V1_BM as u32, NUM_EXPERTS as u32],
        3,
        DispatchShape::linear(1, NUM_EXPERTS),
    )
    .context("prefill: lista de tiles MoE")
}

/// IDXn: gate + up + SiLU(gate)·up por tile `(expert, m0)` de até 64 linhas
/// (em vez de um threadgroup por expert, que serializava o expert mais
/// carregado no fim do dispatch). Bit a bit igual a
/// [`gather_qmm_rhs_dual_silu_mul`]. Precisa de [`idxn_build_moe_tiles`] antes.
pub fn idxn_gather_qmm_rhs_dual_v1(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x: &BufView,
    ws: &MoeWorkspace,
    row_indices: &BufView,
    hidden_out: &BufView,
) -> Result<()> {
    gather_dual_tiles(rec, gate_mat, up_mat, x, ws, row_indices, hidden_out, false)
}

/// IDXr: [`idxn_gather_qmm_rhs_dual_v1`] com `x` e `hidden_out` em bf16 na
/// memória (mesmos valores: o kernel arredonda `x` para bf16 na carga e a
/// saída já é bf16). Os buffers são lidos/escritos como `bfloat`.
pub fn idxr_gather_qmm_rhs_dual_bf16(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x_bf16: &BufView,
    ws: &MoeWorkspace,
    row_indices: &BufView,
    hidden_bf16: &BufView,
) -> Result<()> {
    gather_dual_tiles(
        rec,
        gate_mat,
        up_mat,
        x_bf16,
        ws,
        row_indices,
        hidden_bf16,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn gather_dual_tiles(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x: &BufView,
    ws: &MoeWorkspace,
    row_indices: &BufView,
    hidden_out: &BufView,
    bf16: bool,
) -> Result<()> {
    ensure!(
        gate_mat.bits == up_mat.bits
            && gate_mat.input == up_mat.input
            && gate_mat.out == up_mat.out
            && gate_mat.group_size == up_mat.group_size
            && gate_mat.out.is_multiple_of(64)
            && gate_mat.input.is_multiple_of(32)
            && gate_mat.group_size.is_multiple_of(8),
        "prefill: gate/up incompatíveis com o kernel IDXn v1"
    );
    let kernel = match (gate_mat.bits, bf16) {
        (4, false) => KERNEL_IDXN_GATHER_DUAL_V1_Q4,
        (8, false) => KERNEL_IDXN_GATHER_DUAL_V1_Q8,
        (4, true) => KERNEL_IDXR_GATHER_DUAL_BF16_Q4,
        (8, true) => KERNEL_IDXR_GATHER_DUAL_BF16_Q8,
        (bits, _) => return Err(anyhow!("prefill: bits {bits} não suportado")),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (gate_mat.weight.buffer(), gate_mat.weight.offset),
            (gate_mat.scales.buffer(), gate_mat.scales.offset),
            (gate_mat.biases.buffer(), gate_mat.biases.offset),
            (up_mat.weight.buffer(), up_mat.weight.offset),
            (up_mat.scales.buffer(), up_mat.scales.offset),
            (up_mat.biases.buffer(), up_mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (ws.offsets.buffer(), ws.offsets.offset()),
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.idxn_tiles.buffer(), ws.idxn_tiles.offset()),
            (ws.idxn_tile_total.buffer(), ws.idxn_tile_total.offset()),
            (hidden_out.buffer(), hidden_out.offset()),
        ],
        &[
            gate_mat.input as u32,
            gate_mat.out as u32,
            gate_mat.group_size as u32,
        ],
        13,
        DispatchShape {
            threadgroups: MTLSize {
                width: gate_mat.out / 64,
                height: ws.idxn_max_tiles,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn gather dual v1 {}", gate_mat.weight.name))
}

/// IDXn: `gather_qmm_rhs` (down) por tile `(expert, m0)` de até 64 linhas ×
/// 128 colunas. Bit a bit igual a [`gather_qmm_rhs_tiled`].
pub fn idxn_gather_qmm_rhs_v1(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    ws: &MoeWorkspace,
    y: &BufView,
) -> Result<()> {
    gather_tiles(rec, mat, x, row_indices, ws, y, false)
}

/// IDXr: [`idxn_gather_qmm_rhs_v1`] com `x` e `y` em bf16 na memória.
pub fn idxr_gather_qmm_rhs_bf16(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x_bf16: &BufView,
    row_indices: &BufView,
    ws: &MoeWorkspace,
    y_bf16: &BufView,
) -> Result<()> {
    gather_tiles(rec, mat, x_bf16, row_indices, ws, y_bf16, true)
}

fn gather_tiles(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    ws: &MoeWorkspace,
    y: &BufView,
    bf16: bool,
) -> Result<()> {
    ensure!(
        mat.out.is_multiple_of(128)
            && mat.input.is_multiple_of(32)
            && mat.group_size.is_multiple_of(8),
        "prefill: down incompatível com o kernel IDXn v1"
    );
    let kernel = match (mat.bits, bf16) {
        (4, false) => KERNEL_IDXN_GATHER_V1_Q4,
        (8, false) => KERNEL_IDXN_GATHER_V1_Q8,
        (4, true) => KERNEL_IDXR_GATHER_BF16_Q4,
        (8, true) => KERNEL_IDXR_GATHER_BF16_Q8,
        (bits, _) => return Err(anyhow!("prefill: bits {bits} não suportado")),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (ws.offsets.buffer(), ws.offsets.offset()),
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.idxn_tiles.buffer(), ws.idxn_tiles.offset()),
            (ws.idxn_tile_total.buffer(), ws.idxn_tile_total.offset()),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        10,
        DispatchShape {
            threadgroups: MTLSize {
                width: mat.out / 128,
                height: ws.idxn_max_tiles,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn gather v1 {}", mat.weight.name))
}

/// Uma camada MoE em largura `rows`, opcionalmente com índices de roteamento
/// teacher-forced (`forced_idx_asc`, `[rows * TOP_K]` na ordem ascendente do
/// MLX `argpartition`, como exige a Emenda E7.1). As probabilidades do router e
/// a normalização dos pesos continuam sendo calculadas na GPU a partir de `x`.
pub fn moe_layer_with_forced_indices(
    rec: &mut Recorder<'_>,
    weights: &MoeWeights,
    x: &BufView,
    out: &BufView,
    ws: &MoeWorkspace,
    partials: &BufView,
    rows: usize,
    forced_idx_asc: Option<&[u32]>,
) -> Result<()> {
    ensure!(
        rows >= MIN_BATCH_ROWS,
        "prefill MoE: rows {rows} < {MIN_BATCH_ROWS}"
    );
    let pairs = rows * TOP_K;
    let logits = slice_f32(&ws.router_logits, 0, rows * NUM_EXPERTS)?;
    qmm_project(rec, &weights.router, x, partials, &logits, rows)?;
    let probs = slice_f32(&ws.router_probs, 0, rows * NUM_EXPERTS)?;
    router_softmax(rec, &logits, &probs, NUM_EXPERTS)?;
    let idx_desc = slice_f32(&ws.idx_desc, 0, rows * TOP_K)?;
    let mut idx_asc = slice_f32(&ws.idx_asc, 0, rows * TOP_K)?;
    let w_desc = slice_f32(&ws.w_desc, 0, rows * TOP_K)?;
    let w_asc = slice_f32(&ws.w_asc, 0, rows * TOP_K)?;
    if let Some(forced) = forced_idx_asc {
        ensure!(
            forced.len() == pairs,
            "prefill MoE forced_idx_asc: {} != {pairs}",
            forced.len()
        );
        fill_u32(&mut idx_asc, forced)?;
        let mut desc_vec = Vec::with_capacity(pairs);
        for row in forced.as_chunks::<TOP_K>().0 {
            desc_vec.extend(row.iter().rev().copied());
        }
        let mut idx_desc_mut = slice_f32(&ws.idx_desc, 0, rows * TOP_K)?;
        fill_u32(&mut idx_desc_mut, &desc_vec)?;
    } else {
        router_topk(rec, &probs, &idx_desc, &idx_asc, NUM_EXPERTS, TOP_K)?;
    }
    router_normalize(
        rec,
        &probs,
        &idx_asc,
        &idx_desc,
        &w_asc,
        &w_desc,
        NUM_EXPERTS,
        TOP_K,
    )?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.router")?;
    // O despacho MLX para T >= 128 é gather_qmm_rhs: ordena por expert e
    // reutiliza cada tile de peso por até 16 pares, sem readback no host.
    sort_moe_pairs(rec, ws, rows)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.sort")?;
    if crate::blk_qsa::idxm_profile_enabled() && crate::config::idxn_moe_stats() {
        // Diagnóstico (só com o perfil, que já fez commit+wait acima):
        // distribuição de linhas por expert.
        let counts = slice_f32(&ws.counts, 0, NUM_EXPERTS)?;
        let counts: Vec<u32> = counts.as_f32().iter().map(|v| v.to_bits()).collect();
        eprintln!("IDXn moe_counts rows={rows} {counts:?}");
    }
    let token_indices = slice_f32(&ws.token_indices, 0, pairs)?;
    let pair_indices = slice_f32(&ws.pair_indices, 0, pairs)?;
    let offsets = slice_f32(&ws.offsets, 0, NUM_EXPERTS)?;
    let counts = slice_f32(&ws.counts, 0, NUM_EXPERTS)?;
    let hidden = slice_f32(&ws.hidden, 0, pairs * MOE_INTERMEDIATE)?;
    let idxn_gate_up = idxn::on(idxn::MOE_GATE_UP);
    let idxn_down = idxn::on(idxn::MOE_DOWN);
    // IDXr alavanca 1: ativações dos experts em bf16 (bit a bit igual).
    let bf16 = idxn_gate_up && idxn_down && idxr::on(idxr::MOE_BF16);
    if idxn_gate_up || idxn_down {
        idxn_build_moe_tiles(rec, ws)?;
    }
    if bf16 {
        // `x_pairs` (pairs * MOE_HIDDEN f32, sem uso no prefill) guarda x em bf16.
        ensure!(
            (rows * MOE_HIDDEN).is_multiple_of(4),
            "IDXr: rows * hidden % 4"
        );
        let n4 = rows * MOE_HIDDEN / 4;
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXR_F32_TO_BF16),
            &[
                (x.buffer(), x.offset()),
                (ws.x_pairs.buffer(), ws.x_pairs.offset()),
            ],
            &[n4 as u32],
            2,
            DispatchShape::linear(n4.div_ceil(256), 256),
        )?;
        idxr_gather_qmm_rhs_dual_bf16(
            rec,
            &weights.expert_gate,
            &weights.expert_up,
            &ws.x_pairs,
            ws,
            &token_indices,
            &hidden,
        )?;
    } else if idxn_gate_up {
        idxn_gather_qmm_rhs_dual_v1(
            rec,
            &weights.expert_gate,
            &weights.expert_up,
            x,
            ws,
            &token_indices,
            &hidden,
        )?;
    } else {
        gather_qmm_rhs_dual_silu_mul(
            rec,
            &weights.expert_gate,
            &weights.expert_up,
            x,
            &token_indices,
            &offsets,
            &counts,
            &hidden,
        )?;
    }
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.gate_up")?;
    // O down projeta as ativações ordenadas; os índices de token continuam
    // sendo os mesmos pares e só endereçam a saída, nunca a entrada.
    let expert_out = slice_f32(&ws.expert_out, 0, pairs * MOE_HIDDEN)?;
    if bf16 {
        idxr_gather_qmm_rhs_bf16(
            rec,
            &weights.expert_down,
            &hidden,
            &pair_indices,
            ws,
            &expert_out,
        )?;
    } else if idxn_down {
        idxn_gather_qmm_rhs_v1(
            rec,
            &weights.expert_down,
            &hidden,
            &pair_indices,
            ws,
            &expert_out,
        )?;
    } else {
        gather_qmm_rhs_tiled(
            rec,
            &weights.expert_down,
            &hidden,
            &pair_indices,
            &offsets,
            &counts,
            &expert_out,
        )?;
    }

    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.down")?;
    // Shared expert: q8, largura T.
    let shared_gate = slice_f32(&ws.shared_gate, 0, rows * MOE_INTERMEDIATE)?;
    let shared_up = slice_f32(&ws.shared_up, 0, rows * MOE_INTERMEDIATE)?;
    qmm_project(rec, &weights.shared_gate, x, partials, &shared_gate, rows)?;
    qmm_project(rec, &weights.shared_up, x, partials, &shared_up, rows)?;
    k_elem::silu(rec, &shared_gate, &shared_gate)?;
    let shared_hidden = slice_f32(&ws.shared_hidden, 0, rows * MOE_INTERMEDIATE)?;
    k_elem::mul_rp(rec, &shared_gate, &shared_up, &shared_hidden)?;
    let shared_out = slice_f32(&ws.shared_out, 0, rows * MOE_HIDDEN)?;
    qmm_project(
        rec,
        &weights.shared_down,
        &shared_hidden,
        partials,
        &shared_out,
        rows,
    )?;
    let switch = slice_f32(&ws.switch, 0, rows)?;
    qmm_project(rec, &weights.shared_switch, x, partials, &switch, rows)?;
    let gain = slice_f32(&ws.gain, 0, rows)?;
    k_elem::sigmoid(rec, &switch, &gain)?;

    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.shared")?;
    let combine_key = if bf16 {
        PipelineKey::new(KERNEL_IDXR_MOE_COMBINE_BF16)
    } else {
        moe_combine_key()
    };
    rec.dispatch(
        &combine_key,
        &[
            (expert_out.buffer(), expert_out.offset()),
            (w_asc.buffer(), w_asc.offset()),
            (ws.sorted_pos.buffer(), ws.sorted_pos.offset()),
            (shared_out.buffer(), shared_out.offset()),
            (gain.buffer(), gain.offset()),
            (out.buffer(), out.offset()),
        ],
        &[TOP_K as u32, MOE_HIDDEN as u32, rows as u32],
        6,
        DispatchShape::linear(
            (rows * MOE_HIDDEN).div_ceil(PREFILL_COMBINE_THREADS),
            PREFILL_COMBINE_THREADS,
        ),
    )?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.combine")?;
    Ok(())
}

/// Uma camada MoE em largura `rows`.
///
/// O router e o shared expert usam `qmm`; os experts usam a mesma aritmética
/// de `gather_qmm_rhs` da V8b depois da ordenação GPU por expert.
pub fn moe_layer(
    rec: &mut Recorder<'_>,
    weights: &MoeWeights,
    x: &BufView,
    out: &BufView,
    ws: &MoeWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    moe_layer_with_forced_indices(rec, weights, x, out, ws, partials, rows, None)
}

// ------------------------------------------------------------------ QSA

/// Atenção não fundida da V12 (`q_len > 8`).
pub fn prefill_attention(
    rec: &mut Recorder<'_>,
    q: &BufView,
    keys: &GpuTensor,
    values: &GpuTensor,
    out: &BufView,
    pos0: usize,
    kv_len: usize,
    rows: usize,
    scratch: &k_attn::TwoPassScratch,
) -> Result<()> {
    ensure!(rows > 8, "prefill attention: rows {rows} <= 8");
    ensure!(
        kv_len >= pos0 + rows,
        "prefill attention: kv_len {kv_len} < pos0+rows"
    );
    let _ = scratch;
    if kv_len <= 1024 && NUM_HEADS == NUM_KV_HEADS * 8 {
        return rec.dispatch(
            &PipelineKey::new(KERNEL_ATTENTION_GQA8),
            &[
                (q.buffer(), q.offset()),
                (keys.buffer(), keys.offset),
                (values.buffer(), values.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                NUM_HEADS as u32,
                NUM_KV_HEADS as u32,
                kv_len as u32,
                rows as u32,
                k_attn::QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(rows * NUM_KV_HEADS, 128),
        );
    }
    if kv_len <= IDXN_ATTN8_MAX_KV && NUM_HEADS == NUM_KV_HEADS * 8 && idxn::on(idxn::ATTN) {
        // IDXn: o kernel GQA8 com scores para até 1264 chaves (prompt de 1K
        // num chunk só); bit a bit igual.
        return rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_ATTENTION_GQA8X),
            &[
                (q.buffer(), q.offset()),
                (keys.buffer(), keys.offset),
                (values.buffer(), values.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                NUM_HEADS as u32,
                NUM_KV_HEADS as u32,
                kv_len as u32,
                rows as u32,
                k_attn::QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(rows * NUM_KV_HEADS, 128),
        );
    }
    if kv_len <= 2048 && NUM_HEADS == NUM_KV_HEADS * 8 && idxn::on(idxn::ATTN) {
        // IDXn: GQA8 com Q em registradores e K/V direto do cache (só os
        // scores em threadgroup memory); bit a bit igual ao `k_prefill_attention`.
        return rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_ATTENTION_GQA8D),
            &[
                (q.buffer(), q.offset()),
                (keys.buffer(), keys.offset),
                (values.buffer(), values.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                NUM_HEADS as u32,
                NUM_KV_HEADS as u32,
                kv_len as u32,
                rows as u32,
                k_attn::QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(rows * NUM_KV_HEADS, 128),
        );
    }
    rec.dispatch(
        &attention_key(),
        &[
            (q.buffer(), q.offset()),
            (keys.buffer(), keys.offset),
            (values.buffer(), values.offset),
            (out.buffer(), out.offset()),
        ],
        &[
            NUM_HEADS as u32,
            NUM_KV_HEADS as u32,
            kv_len as u32,
            rows as u32,
            k_attn::QSA_ATTENTION_SCALE.to_bits(),
        ],
        4,
        DispatchShape::linear(rows * NUM_HEADS, PREFILL_ATTN_THREADS),
    )
}

/// Uma camada QSA em largura `rows`.
///
/// As quatro projeções usam o `qmm` da V8b; o cache KV recebe o chunk
/// contíguo; a atenção é a composição não fundida da V12.
pub fn qsa_layer(
    rec: &mut Recorder<'_>,
    weights: &QsaWeights,
    cache: &mut k_attn::KvCacheGpu,
    x: &BufView,
    out: &BufView,
    ws: &QsaWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows >= MIN_BATCH_ROWS,
        "prefill QSA: rows {rows} < {MIN_BATCH_ROWS}"
    );
    let q_projected = slice_f32(&ws.q_projected, 0, rows * NUM_HEADS * 2 * HEAD_DIM)?;
    let q_raw = slice_f32(&ws.q_raw, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let gate = slice_f32(&ws.gate, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let q_normed = slice_f32(&ws.q_normed, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let q_post = slice_f32(&ws.q_post, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let k_raw = slice_f32(&ws.k_raw, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let k_normed = slice_f32(&ws.k_normed, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let k_post = slice_f32(&ws.k_post, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let v = slice_f32(&ws.v, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let attended = slice_f32(&ws.attended, 0, rows * NUM_HEADS * HEAD_DIM)?;

    qmm_project(rec, &weights.q_proj, x, partials, &q_projected, rows)?;
    qmm_project(rec, &weights.k_proj, x, partials, &k_raw, rows)?;
    qmm_project(rec, &weights.v_proj, x, partials, &v, rows)?;
    k_attn::split_q_gate(rec, &q_projected, &q_raw, &gate, NUM_HEADS)?;
    k_elem::rms_norm_row(
        rec,
        &q_raw,
        Some(&weights.q_norm),
        &q_normed,
        HEAD_DIM,
        k_elem::RMS_NORM_EPS,
    )?;
    k_elem::rms_norm_row(
        rec,
        &k_raw,
        Some(&weights.k_norm),
        &k_normed,
        HEAD_DIM,
        k_elem::RMS_NORM_EPS,
    )?;

    let pos0 = cache.len();
    let tables = k_attn::rope_tables_rows(&(pos0..pos0 + rows).collect::<Vec<_>>());
    let rope = slice_f32(&ws.rope_tables, 0, rows * k_attn::QSA_ROTARY_DIM)?;
    let mut rope = rope;
    rope.fill_f32(&tables);
    k_attn::rope_partial(rec, &q_normed, &q_post, &rope, NUM_HEADS)?;
    k_attn::rope_partial(rec, &k_normed, &k_post, &rope, NUM_KV_HEADS)?;
    cache.append(rec, &k_post, &v, rows)?;

    let keys = cache.keys().clone();
    let values = cache.values().clone();
    prefill_attention(
        rec,
        &q_post,
        &keys,
        &values,
        &attended,
        pos0,
        cache.len(),
        rows,
        &ws.two_pass,
    )?;
    k_attn::qsa_output_gate(rec, &attended, &gate, &attended)?;
    qmm_project(rec, &weights.o_proj, &attended, partials, out, rows)?;
    Ok(())
}

/// IDXm: interruptores de experimento (`(mlx_proj, sparse_always)`), lidos
/// uma vez por processo. Não são caminhos de produção.
fn idxm_experiment_flags() -> (bool, bool) {
    static FLAGS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| {
        let on = |key: &str| crate::config::env_eq_1(key);
        (
            on("LLMH_IDXM_EXP_MLX_PROJ"),
            on("LLMH_IDXM_EXP_SPARSE_ALWAYS"),
        )
    })
}

/// IDXm — camada QSA em largura `rows` com o indexer ligado.
///
/// Igual a [`qsa_layer`] (projeções `qmm` da V12, normas, RoPE e append do
/// chunk), trocando só a atenção: o indexer do bloco pooleia os blocos que o
/// chunk completou, pontua e escolhe o top-k por linha, e a atenção esparsa
/// lê os blocos escolhidos mais a cauda causal. A projeção `index_qk_proj`
/// também usa o `qmm` tilado. Antes da IDXm o motor desviava para
/// `BlkQsa::forward_rows`, cujas projeções caem no `qmm_t` de referência da
/// V7 (~90 % do tempo do chunk).
pub fn qsa_layer_sparse(
    rec: &mut Recorder<'_>,
    weights: &QsaWeights,
    block: &mut crate::blk_qsa::BlkQsa,
    x: &BufView,
    out: &BufView,
    ws: &QsaWorkspace,
    indexer_ws: &crate::k_index::IndexerWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows >= MIN_BATCH_ROWS,
        "prefill QSA esparso: rows {rows} < {MIN_BATCH_ROWS}"
    );
    let layer = block.layer();
    let q_projected = slice_f32(&ws.q_projected, 0, rows * NUM_HEADS * 2 * HEAD_DIM)?;
    let q_raw = slice_f32(&ws.q_raw, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let gate = slice_f32(&ws.gate, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let q_normed = slice_f32(&ws.q_normed, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let q_post = slice_f32(&ws.q_post, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let k_raw = slice_f32(&ws.k_raw, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let k_normed = slice_f32(&ws.k_normed, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let k_post = slice_f32(&ws.k_post, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let v = slice_f32(&ws.v, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let attended = slice_f32(&ws.attended, 0, rows * NUM_HEADS * HEAD_DIM)?;

    // IDXm, só para isolar a causa do E1(b) em 32K (desligados por padrão):
    // `LLMH_IDXM_EXP_MLX_PROJ=1` usa o despacho de projeção do MLX
    // (`blk_qsa::project`, o do caminho pré-IDXm) e
    // `LLMH_IDXM_EXP_SPARSE_ALWAYS=1` usa a atenção esparsa também até 2.048 chaves.
    let (mlx_proj, sparse_always) = idxm_experiment_flags();
    let proj = |rec: &mut Recorder<'_>, mat: &Qmat, x: &BufView, y: &BufView, rows: usize| {
        if mlx_proj {
            crate::blk_qsa::project(rec, mat, x, y, rows)
        } else {
            qmm_project(rec, mat, x, partials, y, rows)
        }
    };
    proj(rec, &weights.q_proj, x, &q_projected, rows)?;
    proj(rec, &weights.k_proj, x, &k_raw, rows)?;
    proj(rec, &weights.v_proj, x, &v, rows)?;
    crate::blk_qsa::idxm_stage(rec, layer, rows, "qkv_proj")?;
    k_attn::split_q_gate(rec, &q_projected, &q_raw, &gate, NUM_HEADS)?;
    k_elem::rms_norm_row(
        rec,
        &q_raw,
        Some(&weights.q_norm),
        &q_normed,
        HEAD_DIM,
        k_elem::RMS_NORM_EPS,
    )?;
    k_elem::rms_norm_row(
        rec,
        &k_raw,
        Some(&weights.k_norm),
        &k_normed,
        HEAD_DIM,
        k_elem::RMS_NORM_EPS,
    )?;

    let cache = block.cache_mut();
    let pos0 = cache.len();
    let tables = k_attn::rope_tables_rows(&(pos0..pos0 + rows).collect::<Vec<_>>());
    let mut rope = slice_f32(&ws.rope_tables, 0, rows * k_attn::QSA_ROTARY_DIM)?;
    rope.fill_f32(&tables);
    k_attn::rope_partial(rec, &q_normed, &q_post, &rope, NUM_HEADS)?;
    k_attn::rope_partial(rec, &k_normed, &k_post, &rope, NUM_KV_HEADS)?;
    cache.append(rec, &k_post, &v, rows)?;
    crate::blk_qsa::idxm_stage(rec, layer, rows, "norm_rope_append")?;

    let project = proj;
    let kv_len = block.cache().len();
    if kv_len <= PREFILL_DENSE_MAX_KEYS && !sparse_always {
        // Até 2.048 tokens visíveis cada linha tem no máximo 512 blocos
        // completos, todos dentro do top-512: a seleção não muda nada e a
        // atenção esparsa é a densa. Usa a atenção densa da V12 (a mesma
        // aritmética do MLX, validada contra o oráculo CPU) e só alimenta o
        // cache do indexer (pooling dos blocos completados).
        block.prefill_indexer_pool_only(rec, x, indexer_ws, rows, project)?;
        let keys = block.cache().keys().clone();
        let values = block.cache().values().clone();
        prefill_attention(
            rec,
            &q_post,
            &keys,
            &values,
            &attended,
            pos0,
            kv_len,
            rows,
            &ws.two_pass,
        )?;
        crate::blk_qsa::idxm_stage(rec, layer, rows, "dense_attn")?;
    } else {
        block.prefill_sparse_attention(rec, x, &q_post, &attended, indexer_ws, rows, project)?;
    }
    k_attn::qsa_output_gate(rec, &attended, &gate, &attended)?;
    proj(rec, &weights.o_proj, &attended, out, rows)?;
    crate::blk_qsa::idxm_stage(rec, layer, rows, "gate_o_proj")
}
