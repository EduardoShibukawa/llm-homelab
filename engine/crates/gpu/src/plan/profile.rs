//! IDXj diagnostics: profile-by-shape grouping and critical-path ablation
//! over a scheduled plan.
//!
//! Slice R5 (movimento mecânico) de `plan.rs`: `profile_by_shape` e
//! `ablation_profile`.

use std::collections::HashMap;

use anyhow::Result;
use backend::recorder::ResolvedDispatch;
use backend::{MetalContext, PipelineCache, Recorder};

use super::*;

/// IDXj diagnostic: group kernel profiles by `(name, params)` instead of name.
pub fn profile_by_shape() -> bool {
    crate::config::profile_by_shape()
}

/// IDXj diagnostic: critical-path contribution per kernel group.
///
/// Replays the whole concurrent `plan` (median of `reps`), then once per
/// group (kernel name, or `(name, params)` with `LLMH_PROFILE_BY_SHAPE=1`)
/// with that group's dispatches removed (a removed dispatch's barrier moves to
/// the next kept one). Returns `(full_us, [(group, count, full - without)])`
/// sorted descending. Buffer contents are stale for the ablated runs, so only
/// the timing is meaningful.
pub fn ablation_profile(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    plan: &ScheduledPlan,
    reps: usize,
) -> Result<(f64, Vec<(String, usize, f64)>)> {
    let reps = reps.max(3);
    let gap_us: u64 = std::env::var("LLMH_IDXJ_GAP_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let once = |subset: &[ResolvedDispatch]| -> Result<f64> {
        if gap_us > 0 {
            std::thread::sleep(std::time::Duration::from_micros(gap_us));
        }
        let mut rec = Recorder::new_concurrent(ctx, pipelines);
        rec.begin_step()?;
        rec.replay_resolved(subset)?;
        rec.commit_and_wait()?;
        Ok(rec.gpu_seconds().unwrap_or(0.0) * 1e6)
    };
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // Full and ablated replays alternate so clock/thermal drift cancels.
    let run_pair = |subset: &[ResolvedDispatch]| -> Result<(f64, f64)> {
        once(&plan.dispatches)?;
        let (mut f, mut a) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
        for _ in 0..reps {
            f.push(once(&plan.dispatches)?);
            a.push(once(subset)?);
        }
        Ok((med(&mut f), med(&mut a)))
    };
    let (full, _) = run_pair(&plan.dispatches)?;
    if crate::config::profile_only_full() {
        return Ok((full, Vec::new()));
    }
    let mut grouped: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, name) in plan.kernel_names.iter().enumerate() {
        let key = if profile_by_shape() {
            format!("{name}{:?}", plan.dispatches[idx].params)
        } else {
            name.clone()
        };
        grouped.entry(key).or_default().push(idx);
    }
    let mut out = Vec::with_capacity(grouped.len());
    for (name, indices) in grouped {
        let removed: std::collections::HashSet<usize> = indices.iter().copied().collect();
        let mut subset = Vec::with_capacity(plan.dispatches.len());
        let mut pending_barrier = false;
        for (i, d) in plan.dispatches.iter().enumerate() {
            if removed.contains(&i) {
                pending_barrier |= d.barrier_before;
                continue;
            }
            let mut d = d.clone();
            d.barrier_before |= pending_barrier;
            pending_barrier = false;
            subset.push(d);
        }
        let (f, without) = run_pair(&subset)?;
        out.push((name, indices.len(), f - without));
    }
    out.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok((full, out))
}
