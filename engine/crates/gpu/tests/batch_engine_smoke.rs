//! Real-GPU smoke, parity, and throughput test for `BatchEngine` (`B = 2, 3, 4`).
//!
//! Run with:
//! `SMOKE_PACK=~/.cache/llm-homelab/qwen4-hf-q4pack lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test batch_engine_smoke -- --ignored --nocapture --test-threads=1`

use std::path::PathBuf;
use std::time::Instant;

use gpu::metal_engine::MetalEngine;
use model::engine_api::LmEngine;

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[test]
#[ignore]
fn batch_engine_parity_and_throughput() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(pack_dir.exists(), "pack dir not found: {}", pack_dir.display());

    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine.open_batch_engine(4, 512).expect("open_batch_engine");
    println!(
        "BatchSlotPool: slots={} cap={} mem={:.1} MB (gdn={} qsa={})",
        pool.num_slots,
        pool.cap_tokens,
        pool.memory_bytes() as f64 / (1024.0 * 1024.0),
        pool.num_gdn_layers(),
        pool.num_qsa_layers()
    );

    // 4 distinct short prompts
    let prompts: [&[u32]; 4] = [
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30],
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 6235, 30],
        &[151644, 872, 198, 9707, 11, 1246, 525, 498, 30],
        &[151644, 872, 198, 1234, 498, 2244, 448, 264, 151645],
    ];

    // 1. Collect single-slot greedy reference tokens (16 steps each) + full snapshots
    let steps = 16usize;
    let mut snapshots = Vec::new();
    let mut first_toks = Vec::new();
    let mut ref_seqs: Vec<Vec<u32>> = Vec::new();
    let t_single0 = Instant::now();
    for p in prompts {
        engine.reset();
        let logits = engine.prefill(p).expect("prefill");
        let snap = engine.prefix_snapshot_full();
        let mut next = argmax(&logits);
        let mut seq = vec![next];
        for _ in 1..steps {
            let l = engine.decode(next).expect("decode");
            next = argmax(&l);
            seq.push(next);
        }
        snapshots.push(snap);
        first_toks.push(seq[0]);
        ref_seqs.push(seq);
    }
    let single_ms = t_single0.elapsed().as_secs_f64() * 1000.0;
    println!("single_serial: 4x{steps} tok (with prefill) wall={single_ms:.1}ms");

    // 2. Import all 4 snapshots into BatchSlotPool (out-of-order slot assignment!)
    let slot_order = [3u32, 1u32, 0u32, 2u32];
    for (i, &slot) in slot_order.iter().enumerate() {
        pool.import_snapshot(slot as usize, &snapshots[i]).expect("import_snapshot");
    }

    // 3. Measure pure decode throughput for B = 2, 3, 4 and verify parity on B = 4
    let mut cur_toks = first_toks.clone();
    let mut got_seqs: Vec<Vec<u32>> = first_toks.iter().map(|&t| vec![t]).collect();
    // Check step 1 logits vs single-slot engine.decode!
    let hists: Vec<_> = slot_order.iter().map(|&s| pool.ple_histories[s as usize]).collect();
    let ple_w = engine.gather_ple_for_batch(&cur_toks, &hists).expect("ple");
    let batch_logits = batch.step(&mut pool, &slot_order, &cur_toks, ple_w.as_deref()).expect("warmup step");
    for i in 0..4 {
        let got_top = argmax(&batch_logits[i]);
        let mut ref_e_top = ref_seqs[i][1];
        let mut max_abs = 0.0f32;
        let _ = &mut ref_e_top;
        // Compare against ref[i] with fresh prefill+decode
        engine.reset();
        let _ = engine.prefill(prompts[i]).expect("ref prefill");
        let ref_l = engine.decode(first_toks[i]).expect("ref decode");
        for (a, b) in batch_logits[i].iter().zip(ref_l.iter()) {
            let d = (a - b).abs();
            if d > max_abs { max_abs = d; }
        }
        println!(
            "  step1 row={i} slot={} ref_top={} got_top={} max_abs={max_abs:.4} ref_max={:.3} got_max={:.3}",
            slot_order[i],
            argmax(&ref_l),
            got_top,
            ref_l[argmax(&ref_l) as usize],
            batch_logits[i][got_top as usize]
        );
        got_seqs[i].push(got_top);
        cur_toks[i] = got_top;
    }

    let t_batch0 = Instant::now();
    for _ in 2..steps {
        let hists: Vec<_> = slot_order.iter().map(|&s| pool.ple_histories[s as usize]).collect();
        let ple = engine.gather_ple_for_batch(&cur_toks, &hists).expect("ple");
        let nexts = batch.step_argmax(&mut pool, &slot_order, &cur_toks, ple.as_deref()).expect("batch step");
        for i in 0..4 {
            got_seqs[i].push(nexts[i]);
            cur_toks[i] = nexts[i];
        }
    }
    let batch_ms = t_batch0.elapsed().as_secs_f64() * 1000.0;
    let total_tok = (steps - 2) * 4;
    let agg_tps = total_tok as f64 / (batch_ms / 1000.0);
    let step_ms = batch_ms / (steps - 2) as f64;
    println!(
        "batch_B4: {} steps x 4 slots = {total_tok} tok in {batch_ms:.1}ms ({step_ms:.2}ms/step, {agg_tps:.1} agg tok/s)",
        steps - 2
    );

    let mut exact_slots = 0usize;
    for i in 0..4 {
        let ok = got_seqs[i] == ref_seqs[i];
        if ok { exact_slots += 1; }
        println!(
            "  slot={} match={ok}\n    ref={:?}\n    got={:?}",
            slot_order[i], ref_seqs[i], got_seqs[i]
        );
    }
    println!("parity_summary: {exact_slots}/4 exact sequences");

    // 4. Quick throughput sweep for B = 2 and B = 3
    for b in [2usize, 3usize] {
        let slots = &slot_order[..b];
        let mut toks = first_toks[..b].to_vec();
        // Reset positions to 16 so they stay valid
        for (i, &s) in slots.iter().enumerate() {
            pool.import_snapshot(s as usize, &snapshots[i]).expect("reimport");
        }
        let hists: Vec<_> = slots.iter().map(|&s| pool.ple_histories[s as usize]).collect();
        let ple_w = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
        let n = batch.step_argmax(&mut pool, slots, &toks, ple_w.as_deref()).expect("warmup");
        toks = n;
        let t0 = Instant::now();
        let nsteps = 16usize;
        for _ in 0..nsteps {
            let hists: Vec<_> = slots.iter().map(|&s| pool.ple_histories[s as usize]).collect();
            let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
            toks = batch.step_argmax(&mut pool, slots, &toks, ple.as_deref()).expect("step");
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tps = (nsteps * b) as f64 / (ms / 1000.0);
        println!(
            "batch_B{b}: {nsteps} steps x {b} slots = {} tok in {ms:.1}ms ({:.2}ms/step, {tps:.1} agg tok/s)",
            nsteps * b,
            ms / nsteps as f64
        );
    }
}

#[test]
#[ignore]
fn batch_engine_b8_scaling() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(pack_dir.exists(), "pack dir not found: {}", pack_dir.display());

    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine.open_batch_engine(8, 512).expect("open_batch_engine");
    println!(
        "BatchSlotPool(B=8): slots={} cap={} mem={:.1} MB",
        pool.num_slots,
        pool.cap_tokens,
        pool.memory_bytes() as f64 / (1024.0 * 1024.0),
    );

    let div_prompts: [&[u32]; 8] = [
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30],
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 6235, 30],
        &[151644, 872, 198, 9707, 11, 1246, 525, 498, 30],
        &[151644, 872, 198, 1234, 498, 2244, 448, 264, 151645],
        &[151644, 872, 198, 13048, 374, 279, 4438, 315, 3308, 30],
        &[151644, 872, 198, 3923, 374, 220, 17, 10, 17, 30],
        &[151644, 872, 198, 16533, 279, 1030, 315, 4581, 13],
        &[151644, 872, 198, 1995, 264, 2805, 1992, 304, 13027, 13],
    ];
    let mut div_snaps = Vec::new();
    let mut div_first = Vec::new();
    for p in div_prompts {
        engine.reset();
        let logits = engine.prefill(p).expect("prefill");
        div_snaps.push(engine.prefix_snapshot_full());
        div_first.push(argmax(&logits));
    }
    let slots8: Vec<u32> = (0..8).collect();
    for (label, use_same) in [("divergent", false), ("same_prompt_max_collision", true)] {
        println!("--- {label} ---");
        for b in [2usize, 3, 4, 6, 8] {
            for i in 0..b {
                let src = if use_same { 0 } else { i };
                pool.import_snapshot(i, &div_snaps[src]).expect("import");
            }
            let active = &slots8[..b];
            let mut toks: Vec<u32> = (0..b).map(|i| div_first[if use_same { 0 } else { i }]).collect();
            for _ in 0..2 {
                let hists: Vec<_> = active.iter().map(|&s| pool.ple_histories[s as usize]).collect();
                let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
                toks = batch.step_argmax(&mut pool, active, &toks, ple.as_deref()).expect("warmup");
            }
            let n_steps = 40usize;
            let t0 = Instant::now();
            for _ in 0..n_steps {
                let hists: Vec<_> = active.iter().map(|&s| pool.ple_histories[s as usize]).collect();
                let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
                toks = batch.step_argmax(&mut pool, active, &toks, ple.as_deref()).expect("step");
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  batch_B{b}: {n_steps} steps wall={ms:.1}ms ({:.2} ms/step, {:.1} agg tok/s, {:.1} tok/s/agent)",
                ms / n_steps as f64,
                (n_steps * b) as f64 / (ms / 1000.0),
                n_steps as f64 / (ms / 1000.0),
            );
        }
    }
}
