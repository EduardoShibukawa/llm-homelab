//! Montagem da biblioteca MSL combinada (kernels + blocos + prefill/fused).

/// Fonte MSL combinada do motor (usada pelo runtime e pela cabeça MTP).
pub fn combined() -> String {
    let mut source = crate::blk_moe::kernel_source();
    let fused_src = crate::k_fused::kernel_source();
    for text in [
        crate::k_dense::KERNEL_SOURCE,
        crate::blk_hc::KERNEL_SOURCE,
        crate::k_gdn::KERNEL_SOURCE,
        crate::blk_gdn::REC_KERNEL_SOURCE,
        crate::k_attn::KERNEL_SOURCE,
        crate::k_index::KERNEL_SOURCE,
        crate::k_qmv_wide::KERNEL_SOURCE,
        crate::blk_ple::KERNEL_SOURCE,
        crate::blk_top::KERNEL_SOURCE,
        crate::k_qmm::KERNEL_SOURCE,
        crate::prefill::KERNEL_SOURCE,
        fused_src.as_str(),
    ] {
        source.push('\n');
        source.push_str(text);
    }
    source
}
