//! Real-GPU smoke, parity, and throughput test for `BatchEngine` (`B = 2, 3, 4`).
//!
//! Run with:
//! `SMOKE_PACK=~/.cache/llm-homelab/qwen4-hf-q4pack lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test batch_engine_smoke -- --ignored --nocapture --test-threads=1`
#![cfg(target_os = "macos")]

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
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );

    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(4, 2048)
        .expect("open_batch_engine");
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
        pool.import_snapshot(slot as usize, &snapshots[i])
            .expect("import_snapshot");
    }

    // 3. Measure pure decode throughput for B = 2, 3, 4 and verify parity on B = 4
    let mut cur_toks = first_toks.clone();
    let mut got_seqs: Vec<Vec<u32>> = first_toks.iter().map(|&t| vec![t]).collect();
    // Check step 1 logits vs single-slot engine.decode!
    let hists: Vec<_> = slot_order
        .iter()
        .map(|&s| pool.ple_histories[s as usize])
        .collect();
    let ple_w = engine.gather_ple_for_batch(&cur_toks, &hists).expect("ple");
    let batch_logits = batch
        .step(&mut pool, &slot_order, &cur_toks, ple_w.as_deref())
        .expect("warmup step");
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
            if d > max_abs {
                max_abs = d;
            }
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
        let hists: Vec<_> = slot_order
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple = engine.gather_ple_for_batch(&cur_toks, &hists).expect("ple");
        let nexts = batch
            .step_argmax(&mut pool, &slot_order, &cur_toks, ple.as_deref())
            .expect("batch step");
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
        if ok {
            exact_slots += 1;
        }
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
            pool.import_snapshot(s as usize, &snapshots[i])
                .expect("reimport");
        }
        let hists: Vec<_> = slots
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple_w = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
        let n = batch
            .step_argmax(&mut pool, slots, &toks, ple_w.as_deref())
            .expect("warmup");
        toks = n;
        let t0 = Instant::now();
        let nsteps = 16usize;
        for _ in 0..nsteps {
            let hists: Vec<_> = slots
                .iter()
                .map(|&s| pool.ple_histories[s as usize])
                .collect();
            let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
            toks = batch
                .step_argmax(&mut pool, slots, &toks, ple.as_deref())
                .expect("step");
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
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );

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
            let mut toks: Vec<u32> = (0..b)
                .map(|i| div_first[if use_same { 0 } else { i }])
                .collect();
            for _ in 0..2 {
                let hists: Vec<_> = active
                    .iter()
                    .map(|&s| pool.ple_histories[s as usize])
                    .collect();
                let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
                toks = batch
                    .step_argmax(&mut pool, active, &toks, ple.as_deref())
                    .expect("warmup");
            }
            let n_steps = 40usize;
            let t0 = Instant::now();
            for _ in 0..n_steps {
                let hists: Vec<_> = active
                    .iter()
                    .map(|&s| pool.ple_histories[s as usize])
                    .collect();
                let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
                toks = batch
                    .step_argmax(&mut pool, active, &toks, ple.as_deref())
                    .expect("step");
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

/// GPU smoke + replay test for `BatchEngine::step_spec_verify` (audit #2).
///
/// Runs a baseline AR loop (`step_argmax` with `ple_embeds = None`) against a
/// speculative verify + replay loop on the same snapshots, then asserts the
/// spec path reproduces the baseline greedy sequence exactly on all 4 slots.
///
/// Caller-side replay contract (why the loop below is shaped this way):
/// - The pool invariant is "everything consumed except the pending `last`
///   token". A slot the engine rolled back to its pre-step position must
///   therefore re-consume `last` *plus* every emitted token except the final
///   one: replay queue = `[last] ++ emitted[..emitted.len() - 1]`. Replaying
///   only `emitted[..len - 1]` would leave `last` unconsumed and desync the
///   slot's KV/GDN/PLE state from the AR baseline.
/// - `step_spec_verify` snapshots and restores every slot that ran dummy
///   tokens past its draft or rejected a draft — including an *empty*-draft
///   slot next to drafting peers in a mixed wave — so a rolled-back slot
///   always sits at its exact pre-wave position (`pool.position(i) ==
///   pre_pos[i]`). The caller only needs to replay those slots; it takes no
///   pre-wave snapshots of its own.
#[test]
#[ignore]
fn batch_engine_spec_verify_smoke() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );

    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(4, 2048)
        .expect("open_batch_engine");

    // 4 short prompts. Slot 0 carries an exact repeated >=6-token pattern:
    // "\n" + " the"x8 + "." + " the"x8 again (279 = " the", 13 = ".",
    // 198 = "\n"), so the SuffixAutomaton (BATCH_SPEC_MIN_MATCH = 4) finds a
    // >=4-token suffix match and drafts whenever the greedy continuation
    // repeats the attractor — repetitive contexts strongly induce " the"/"."
    // continuations. Slots 1-3 are deliberately divergent (no >=4-token repeat
    // for any plausible continuation), exercising the empty-draft path next to
    // the drafting peer in the same wave.
    let prompts: [&[u32]; 4] = [
        &[
            198, 279, 279, 279, 279, 279, 279, 279, 279, 13, 279, 279, 279, 279, 279, 279, 279, 279,
        ],
        &[151644, 872, 198, 13, 220, 17, 13, 220, 18, 13, 220],
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30],
        &[151644, 872, 198, 1234, 498, 2244, 448, 264, 151645],
    ];
    let slots: Vec<u32> = (0..4).collect();
    let target_len = 12usize;

    // 1. Prefill each prompt on the single-slot engine; keep full snapshots
    //    (with QSA KV bytes) and the first greedy token.
    let mut snapshots = Vec::new();
    let mut first_toks = Vec::new();
    for p in prompts {
        engine.reset();
        let logits = engine.prefill(p).expect("prefill");
        snapshots.push(engine.prefix_snapshot_full());
        first_toks.push(argmax(&logits));
    }

    // 2. Baseline AR loop on BatchEngine: 12 steps of step_argmax with
    //    ple_embeds = None, matching what step_spec_verify feeds internally.
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot");
    }
    let mut cur_toks = first_toks.clone();
    let mut ref_seqs: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t_base = Instant::now();
    for _ in 0..target_len {
        let nexts = batch
            .step_argmax(&mut pool, &slots, &cur_toks, None)
            .expect("baseline step_argmax");
        for i in 0..4 {
            ref_seqs[i].push(nexts[i]);
            cur_toks[i] = nexts[i];
        }
    }
    let baseline_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    let base_toks = 4 * target_len;
    println!(
        "batch_spec_baseline: 4x{target_len} = {base_toks} tok in {baseline_ms:.1}ms ({:.1} agg tok/s)",
        base_toks as f64 / (baseline_ms / 1000.0)
    );

    // 3. Speculative verify + replay loop on BatchEngine.
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i]).expect("reimport");
    }
    let mut spec = gpu::batch_spec::BatchSpecState::new(4);
    for i in 0..4 {
        spec.reset_slot(i, prompts[i]);
    }
    let mut cur_toks = first_toks.clone();
    let mut got_seqs: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t0 = Instant::now();
    let mut waves = 0usize;
    // Cap iterations to guard against an infinite loop; every wave emits at
    // least the bonus token per slot, so 12 tokens always fit well under 24.
    while got_seqs.iter().any(|s| s.len() < target_len) && waves < 24 {
        waves += 1;
        let pre_pos: Vec<u32> = (0..4).map(|i| pool.position(i)).collect();
        let outcomes = batch
            .step_spec_verify(&mut pool, &mut spec, &slots, &cur_toks, 2)
            .expect("step_spec_verify");

        let mut need_replay: Vec<Option<Vec<u32>>> = Vec::with_capacity(4);
        for (i, out) in outcomes.iter().enumerate() {
            got_seqs[i].extend_from_slice(&out.emitted);
            let last = *out.emitted.last().expect("emitted must not be empty");
            if pool.position(i) == pre_pos[i] {
                // The engine restored this slot to its exact pre-wave state
                // Replay must re-consume the pre-wave pending token (`cur_toks[i]`)
                // plus every emitted token except the final one.
                let mut queue = Vec::with_capacity(out.emitted.len());
                queue.push(cur_toks[i]);
                queue.extend_from_slice(&out.emitted[..out.emitted.len() - 1]);
                need_replay.push(Some(queue));
            } else {
                // Full-length draft with zero rollback: advanced in place.
                assert_eq!(
                    out.rollback, 0,
                    "slot {i} advanced in place but reported a rollback"
                );
                need_replay.push(None);
            }
            cur_toks[i] = last;
        }

        if need_replay.iter().any(|q| q.is_some()) {
            let max_replay = need_replay
                .iter()
                .filter_map(|q| q.as_ref())
                .map(|q| q.len())
                .max()
                .unwrap();
            // Slots whose replay queue is shorter than max_replay receive
            // dummy feeds in the tail rounds; snapshot them so those dummies
            // never corrupt their state.
            let mut saves = Vec::with_capacity(4);
            for i in 0..4 {
                let qlen = need_replay[i].as_ref().map_or(0, |q| q.len());
                saves.push(if qlen < max_replay {
                    Some(pool.snapshot_slot_state(i).expect("pre-replay snapshot"))
                } else {
                    None
                });
            }
            for r in 0..max_replay {
                let feed: Vec<u32> = (0..4)
                    .map(|i| {
                        need_replay[i]
                            .as_ref()
                            .and_then(|q| q.get(r).copied())
                            .unwrap_or(0)
                    })
                    .collect();
                batch
                    .step_argmax(&mut pool, &slots, &feed, None)
                    .expect("replay step_argmax");
            }
            for snap in saves.iter() {
                if let Some(snap) = snap {
                    pool.restore_slot_state(snap)
                        .expect("restore slot after replay");
                }
            }
        }

        println!(
            "  wave {waves}: emitted={} replays={} drafted={} accepted={} rollbacks={}",
            outcomes.iter().map(|o| o.emitted.len()).sum::<usize>(),
            need_replay.iter().filter(|q| q.is_some()).count(),
            outcomes.iter().map(|o| o.drafted).sum::<usize>(),
            outcomes.iter().map(|o| o.accepted).sum::<usize>(),
            outcomes.iter().map(|o| o.rollback).sum::<usize>(),
        );
    }

    let spec_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_toks: usize = got_seqs.iter().map(|s| s.len()).sum();
    let st = spec.stats();
    println!(
        "batch_spec_verify: {total_toks} tok in {spec_ms:.1}ms ({:.1} agg tok/s) steps={} drafted={} accepted={} accept_rate={:.2} rollbacks={}",
        total_toks as f64 / (spec_ms / 1000.0),
        st.steps,
        st.drafted,
        st.accepted,
        st.accept_rate(),
        st.rollbacks
    );

    // step_argmax on Metal with the same weights is deterministic, so the spec
    // path must reproduce the baseline exactly on all 4 slots.
    let mut matches = 0usize;
    for i in 0..4 {
        assert!(
            got_seqs[i].len() >= target_len,
            "slot {i} only emitted {} tokens in {waves} waves",
            got_seqs[i].len()
        );
        let ok = got_seqs[i][..target_len] == ref_seqs[i][..target_len];
        if ok {
            matches += 1;
        }
        println!(
            "slot={i} match={ok}\n  ref={:?}\n  got={:?}",
            ref_seqs[i], got_seqs[i]
        );
    }
    assert_eq!(
        matches, 4,
        "step_spec_verify must match baseline step_argmax exactly on all 4 slots (got {matches}/4)"
    );
    // The repeated-pattern prompt must actually exercise the drafting path:
    // at least one wave had to propose real draft tokens, otherwise the
    // mixed drafting/empty-draft wave this test targets never ran.
    assert!(
        st.drafted > 0,
        "expected the SuffixAutomaton to draft at least once (drafted = {}); \
         the repeated-pattern prompt is not exercising the spec path",
        st.drafted
    );
}

/// GPU parity + throughput smoke for `BatchEngine::step_spec_verify_packed`
/// (audit #2): one packed `step_packed_argmax` forward pass per wave must
/// reproduce the baseline AR `step_argmax` greedy sequence exactly on all 4
/// slots.
///
/// Determinism contract: this test calls `step_spec_verify_packed` directly,
/// so it exercises the packed verify path 100% deterministically with NO
/// `LLMH_BATCH_SPEC_PACKED` env mutation — the env flag only gates the
/// automatic branch inside `step_spec_verify`.
///
/// Replay contract is identical to `batch_engine_spec_verify_smoke`: packed
/// mode runs ZERO dummy tokens, so a slot with `rollback == 0` advanced its
/// `row_len` rows in place (no replay); a slot with `rollback > 0` was
/// restored to its pre-wave position (`pool.position(i) == pre_pos[i]`) and
/// must replay `[last] ++ emitted[..emitted.len() - 1]` through normal steps.
#[test]
#[ignore]
fn batch_engine_packed_spec_verify_e2e() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );

    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(4, 2048)
        .expect("open_batch_engine");

    // Same prompts as `batch_engine_spec_verify_smoke`: slot 0 carries an
    // exact repeated >=6-token pattern that makes the SuffixAutomaton draft;
    // slots 1-3 are deliberately divergent, exercising the empty-draft
    // (row_len = 1, no rollback) path next to the drafting peer.
    let prompts: [&[u32]; 4] = [
        &[
            198, 279, 279, 279, 279, 279, 279, 279, 279, 13, 279, 279, 279, 279, 279, 279, 279, 279,
        ],
        &[151644, 872, 198, 13, 220, 17, 13, 220, 18, 13, 220],
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30],
        &[151644, 872, 198, 1234, 498, 2244, 448, 264, 151645],
    ];
    let slots: Vec<u32> = (0..4).collect();
    let target_len = 12usize;

    // 1. Prefill each prompt on the single-slot engine; keep full snapshots
    //    (with QSA KV bytes) and the first greedy token.
    let mut snapshots = Vec::new();
    let mut first_toks = Vec::new();
    for p in prompts {
        engine.reset();
        let logits = engine.prefill(p).expect("prefill");
        snapshots.push(engine.prefix_snapshot_full());
        first_toks.push(argmax(&logits));
    }

    // 2. Baseline AR loop on BatchEngine: 12 steps of step_argmax with REAL PLE
    //    embeddings, matching what MetalEngine::batch_step_spec_verify feeds.
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot");
    }
    let mut cur_toks = first_toks.clone();
    let mut ref_seqs: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t_base = Instant::now();
    for _ in 0..target_len {
        let hists: Vec<_> = (0..4).map(|i| pool.ple_histories[i]).collect();
        let ple = engine
            .gather_ple_for_batch(&cur_toks, &hists)
            .expect("gather_ple_for_batch");
        let nexts = batch
            .step_argmax(&mut pool, &slots, &cur_toks, ple.as_deref())
            .expect("baseline step_argmax");
        for i in 0..4 {
            ref_seqs[i].push(nexts[i]);
            cur_toks[i] = nexts[i];
        }
    }
    let baseline_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    let base_toks = 4 * target_len;
    println!(
        "packed_spec_baseline: 4x{target_len} = {base_toks} tok in {baseline_ms:.1}ms ({:.1} agg tok/s)",
        base_toks as f64 / (baseline_ms / 1000.0)
    );

    // 3. Packed speculative verify + replay loop with REAL PLE embeddings and
    //    the production `replay_spec_slots_with_ple` path.
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i]).expect("reimport");
    }
    let mut spec = gpu::batch_spec::BatchSpecState::new(4);
    for i in 0..4 {
        spec.reset_slot(i, prompts[i]);
    }
    let mut cur_toks = first_toks.clone();
    let mut got_seqs: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t0 = Instant::now();
    let mut waves = 0usize;
    let gather_ple = |row_lens: &[u32],
                      packed_tokens: &[u32],
                      slot_histories: &[[i64; model::ple::PLE_CONTEXT_LEN]]| {
        engine.gather_ple_for_packed(row_lens, packed_tokens, slot_histories)
    };
    // Cap iterations to guard against an infinite loop; every wave emits at
    // least the bonus token per slot, so 12 tokens always fit well under 24.
    while got_seqs.iter().any(|s| s.len() < target_len) && waves < 24 {
        waves += 1;
        let pre_pos: Vec<u32> = (0..4).map(|i| pool.position(i)).collect();
        let outcomes = batch
            .step_spec_verify_packed_with_ple(
                &mut pool, &mut spec, &slots, &cur_toks, 2, gather_ple,
            )
            .expect("step_spec_verify_packed_with_ple");

        let replayed = batch
            .replay_spec_slots_with_ple(
                &mut pool, &slots, &pre_pos, &cur_toks, &outcomes, gather_ple,
            )
            .expect("replay_spec_slots_with_ple");

        for (i, out) in outcomes.iter().enumerate() {
            got_seqs[i].extend_from_slice(&out.emitted);
            let last = *out.emitted.last().expect("emitted must not be empty");
            let expected_pos = pre_pos[i] + out.emitted.len() as u32;
            let got_pos = pool.position(i);
            assert!(
                got_pos == expected_pos
                    || (out.rollback == 0 && got_pos == pre_pos[i] + 1 + out.drafted as u32),
                "slot {i} position mismatch after verify+replay: got={got_pos} pre={} emitted={} drafted={} rollback={}",
                pre_pos[i],
                out.emitted.len(),
                out.drafted,
                out.rollback
            );
            cur_toks[i] = last;
        }

        println!(
            "  packed wave {waves}: emitted={} replays={replayed} drafted={} accepted={} rollbacks={}",
            outcomes.iter().map(|o| o.emitted.len()).sum::<usize>(),
            outcomes.iter().map(|o| o.drafted).sum::<usize>(),
            outcomes.iter().map(|o| o.accepted).sum::<usize>(),
            outcomes.iter().map(|o| o.rollback).sum::<usize>(),
        );
    }

    let spec_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_toks: usize = got_seqs.iter().map(|s| s.len()).sum();
    let agg_tps = total_toks as f64 / (spec_ms / 1000.0);
    let st = spec.stats();
    println!(
        "batch_spec_packed_verify: {total_toks} tok in {spec_ms:.1}ms ({agg_tps:.1} agg tok/s) drafted={} accepted={} accept_rate={:.2} rollbacks={}",
        st.drafted,
        st.accepted,
        st.accept_rate(),
        st.rollbacks
    );

    // step_argmax on Metal with the same weights is deterministic, so the
    // packed spec path must reproduce the baseline exactly on all 4 slots.
    let mut matches = 0usize;
    for i in 0..4 {
        assert!(
            got_seqs[i].len() >= target_len,
            "slot {i} only emitted {} tokens in {waves} waves",
            got_seqs[i].len()
        );
        let ok = got_seqs[i][..target_len] == ref_seqs[i][..target_len];
        if ok {
            matches += 1;
        }
        println!(
            "slot={i} match={ok}\n  ref={:?}\n  got={:?}",
            ref_seqs[i], got_seqs[i]
        );
    }
    assert_eq!(
        matches, 4,
        "step_spec_verify_packed must match baseline step_argmax exactly on all 4 slots (got {matches}/4)"
    );
    // The repeated-pattern prompt must actually exercise the drafting path:
    // at least one wave had to propose real draft tokens, otherwise the
    // packed multi-row layout this test targets never ran.
    assert!(
        st.drafted > 0,
        "expected the SuffixAutomaton to draft at least once (drafted = {}); \
         the repeated-pattern prompt is not exercising the packed spec path",
        st.drafted
    );
}

/// Real-GPU parity + throughput e2e for batched neural `FastMtp` drafting +
/// zero-replay per-token checkpoint tape (`LLMH_BATCH_MTP=1` path).
#[test]
#[ignore]
fn spec_engine_batch_mtp_parity_e2e() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );

    let mut engine = gpu::spec::SpecMetalEngine::open(&pack_dir, 3).expect("SpecMetalEngine::open");
    let ok = LmEngine::ensure_batch_pool(&mut engine, 4, 2048).expect("ensure_batch_pool");
    assert!(ok, "batch pool must initialize");

    let prompts: [&[u32]; 4] = [
        &[
            151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198,
        ],
        &[
            151644, 872, 198, 13, 220, 17, 13, 220, 18, 13, 220, 19, 13, 220,
        ],
        &[
            151644, 872, 198, 785, 2244, 448, 264, 1234, 498, 374, 151645, 198,
        ],
        &[151644, 872, 198, 279, 279, 279, 279, 13, 279, 279, 279, 279],
    ];
    let slots: Vec<u32> = (0..4).collect();
    let target_len = 32usize;

    let mut snaps = Vec::new();
    let mut first_toks = Vec::new();
    let mut init_hiddens = Vec::new();
    for p in prompts {
        LmEngine::reset(&mut engine);
        let logits = LmEngine::prefill(&mut engine, p).expect("prefill");
        snaps.push(engine.trunk_mut().prefix_snapshot_full());
        first_toks.push(argmax(&logits));
        init_hiddens.push(engine.trunk_mut().last_pre_mixer_hidden().to_vec());
    }

    // 1. Baseline AR decode (32 steps x 4 slots) with real PLE embeddings.
    for i in 0..4 {
        LmEngine::batch_import_snapshot(&mut engine, i, &snaps[i]).expect("import");
    }
    let mut cur_toks = first_toks.clone();
    let mut ref_seqs: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t_base = Instant::now();
    for _ in 0..target_len {
        let nexts = LmEngine::batch_step_argmax(&mut engine, &slots, &cur_toks).expect("baseline");
        for i in 0..4 {
            ref_seqs[i].push(nexts[i]);
            cur_toks[i] = nexts[i];
        }
    }
    let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    println!(
        "batch_mtp_baseline: 4x{target_len} = {} tok in {base_ms:.1}ms ({:.1} agg tok/s)",
        4 * target_len,
        (4 * target_len) as f64 / (base_ms / 1000.0)
    );

    // 2. Neural batch MTP + zero-replay checkpoint tape.
    for i in 0..4 {
        LmEngine::batch_import_snapshot(&mut engine, i, &snaps[i]).expect("reimport");
        engine.seed_batch_mtp_slot(i, &init_hiddens[i]);
    }
    let mut cur_toks = first_toks.clone();
    let mut got_seqs: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t0 = Instant::now();
    let mut waves = 0usize;
    while got_seqs.iter().any(|s| s.len() < target_len) && waves < 48 {
        waves += 1;
        let emitted = engine
            .batch_step_spec_verify_mtp(&slots, &cur_toks, 3)
            .expect("batch_step_spec_verify_mtp");
        for i in 0..4 {
            got_seqs[i].extend_from_slice(&emitted[i]);
            cur_toks[i] = *emitted[i].last().expect("non-empty emitted");
        }
    }
    let mtp_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_emitted: usize = got_seqs.iter().map(|s| s.len()).sum();
    let summary = LmEngine::batch_spec_stats_summary(&mut engine).unwrap_or_default();
    println!(
        "batch_mtp_e2e: {total_emitted} tok in {mtp_ms:.1}ms ({:.1} agg tok/s, waves={waves}) {summary}",
        total_emitted as f64 / (mtp_ms / 1000.0)
    );

    let mut matches = 0usize;
    for i in 0..4 {
        assert!(
            got_seqs[i].len() >= target_len,
            "slot {i} short: {}",
            got_seqs[i].len()
        );
        let ok = got_seqs[i][..target_len] == ref_seqs[i][..target_len];
        if ok {
            matches += 1;
        } else {
            println!(
                "slot={i} MISMATCH\n  ref={:?}\n  got={:?}",
                ref_seqs[i],
                &got_seqs[i][..target_len]
            );
        }
    }
    assert_eq!(
        matches, 4,
        "batch_mtp must match baseline argmax 4/4 (got {matches}/4)"
    );
}

/// Real-GPU parity + throughput smoke for `BatchEngine::step_packed_argmax` (audit #2).
///
/// Verifies that one packed multi-token pass (B*K = 8 packed rows) produces the
/// exact same greedy argmax tokens as a sequential `step_argmax` AR continuation
/// fed with identical input tokens, and measures the wall-time speedup from
/// reading the 21 GB weights once per wave instead of `K` times.
///
/// - Case A: `B = 4 x K = 2` (8 packed rows), all 4 slots active.
/// - Case B: `B = 2 x K = 4` (8 packed rows), only slots 0 and 1 active.
///
/// Baseline contract: step 1 feeds `first_toks` (the greedy token from prefill),
/// step k>1 feeds the argmax output of step k-1 (exact AR continuation). The
/// packed call feeds the exact same per-slot input tokens at the same causal
/// positions (`pool.positions[slot] + k`), so its per-row output must equal the
/// sequential per-step output token-for-token.
#[test]
#[ignore]
fn batch_engine_packed_verify_smoke() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );

    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(4, 2048)
        .expect("open_batch_engine");

    // Same 4 distinct short prompts as the parity test above.
    let prompts: [&[u32]; 4] = [
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30],
        &[151644, 872, 198, 3838, 374, 279, 6722, 315, 6235, 30],
        &[151644, 872, 198, 9707, 11, 1246, 525, 498, 30],
        &[151644, 872, 198, 1234, 498, 2244, 448, 264, 151645],
    ];

    // Prefill each prompt on the single-slot engine; keep full snapshots and
    // the first greedy token.
    let mut snapshots = Vec::new();
    let mut first_toks = Vec::new();
    for p in prompts {
        engine.reset();
        let logits = engine.prefill(p).expect("prefill");
        snapshots.push(engine.prefix_snapshot_full());
        first_toks.push(argmax(&logits));
    }

    // ------------------------------------------------------------------
    // Case A: B = 4 x K = 2 = 8 packed rows (all 4 slots active).
    // ------------------------------------------------------------------
    let slots_a: Vec<u32> = (0..4).collect();
    let starts_a: Vec<u32> = vec![0, 2, 4, 6];
    let lens_a: Vec<u32> = vec![2, 2, 2, 2];

    // Warmup packed call so shader compile overhead is not counted in pk_ms.
    // Results are discarded; snapshots are re-imported afterwards.
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (warmup)");
    }
    let warm_a: Vec<u32> = vec![1; 8];
    batch
        .step_packed_argmax(&mut pool, &slots_a, &starts_a, &lens_a, &warm_a, None)
        .expect("warmup step_packed_argmax");

    // Sequential baseline: 2 steps of step_argmax, exact AR continuation
    // (step 1 feeds first_toks, step 2 feeds the step-1 argmax output).
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (baseline)");
    }
    let mut cur_a = first_toks.clone();
    let mut seq_out_a: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t_seq = Instant::now();
    for _ in 0..2 {
        let nexts = batch
            .step_argmax(&mut pool, &slots_a, &cur_a, None)
            .expect("baseline step_argmax");
        for i in 0..4 {
            seq_out_a[i].push(nexts[i]);
        }
        cur_a = nexts;
    }
    let seq_ms_a = t_seq.elapsed().as_secs_f64() * 1000.0;

    // Packed single-pass with the exact same input tokens as the baseline:
    // row 2i   feeds first_toks[i]   (step 1 token),
    // row 2i+1 feeds seq_out_a[i][0] (argmax output of step 1).
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (packed)");
    }
    let mut toks_packed_a: Vec<u32> = Vec::with_capacity(8);
    for i in 0..4 {
        toks_packed_a.push(first_toks[i]);
        toks_packed_a.push(seq_out_a[i][0]);
    }
    let pre_pos_a: Vec<u32> = (0..4).map(|i| pool.position(i)).collect();
    let t_pk = Instant::now();
    let packed_a = batch
        .step_packed_argmax(
            &mut pool,
            &slots_a,
            &starts_a,
            &lens_a,
            &toks_packed_a,
            None,
        )
        .expect("step_packed_argmax");
    let pk_ms_a = t_pk.elapsed().as_secs_f64() * 1000.0;

    let mut matches_a = 0usize;
    for r in 0..8 {
        if packed_a[r] == seq_out_a[r / 2][r % 2] {
            matches_a += 1;
        }
    }
    for i in 0..4 {
        assert_eq!(
            pool.position(i),
            pre_pos_a[i] + 2,
            "Case A: slot {i} position must advance by K=2"
        );
    }
    let seq_agg_a = 8.0 / (seq_ms_a / 1000.0);
    let pk_agg_a = 8.0 / (pk_ms_a / 1000.0);
    println!(
        "packed_B4xK2: seq={seq_ms_a:.1}ms ({seq_agg_a:.1} tok/s) packed={pk_ms_a:.1}ms ({pk_agg_a:.1} tok/s) speedup={:.2}x exact={matches_a}/8",
        seq_ms_a / pk_ms_a
    );
    assert_eq!(
        matches_a, 8,
        "Case A (B4xK2): packed must match sequential exactly on all 8 rows"
    );

    // ------------------------------------------------------------------
    // Case B: B = 2 x K = 4 = 8 packed rows (slots 0 and 1 only).
    // ------------------------------------------------------------------
    let slots_b: Vec<u32> = vec![0, 1];
    let starts_b: Vec<u32> = vec![0, 4];
    let lens_b: Vec<u32> = vec![4, 4];

    // Warmup packed call for the K=4 layout (discarded; re-import after).
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (warmup B)");
    }
    let warm_b: Vec<u32> = vec![1; 8];
    batch
        .step_packed_argmax(&mut pool, &slots_b, &starts_b, &lens_b, &warm_b, None)
        .expect("warmup step_packed_argmax (B)");

    // Sequential baseline: 4 steps of step_argmax on slots 0 and 1.
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (baseline B)");
    }
    let mut cur_b = vec![first_toks[0], first_toks[1]];
    let mut seq_out_b: Vec<Vec<u32>> = vec![Vec::new(); 2];
    let t_seq = Instant::now();
    for _ in 0..4 {
        let nexts = batch
            .step_argmax(&mut pool, &slots_b, &cur_b, None)
            .expect("baseline step_argmax (B)");
        for i in 0..2 {
            seq_out_b[i].push(nexts[i]);
        }
        cur_b = nexts;
    }
    let seq_ms_b = t_seq.elapsed().as_secs_f64() * 1000.0;

    // Packed single-pass with the exact same input tokens as the baseline:
    // row 4i+0 feeds first_toks[i], rows 4i+k (k>0) feed seq_out_b[i][k-1].
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (packed B)");
    }
    let mut toks_packed_b: Vec<u32> = Vec::with_capacity(8);
    for i in 0..2 {
        toks_packed_b.push(first_toks[i]);
        toks_packed_b.extend_from_slice(&seq_out_b[i][..3]);
    }
    let pre_pos_b: Vec<u32> = (0..2).map(|i| pool.position(i)).collect();
    let t_pk = Instant::now();
    let packed_b = batch
        .step_packed_argmax(
            &mut pool,
            &slots_b,
            &starts_b,
            &lens_b,
            &toks_packed_b,
            None,
        )
        .expect("step_packed_argmax (B)");
    let pk_ms_b = t_pk.elapsed().as_secs_f64() * 1000.0;

    let mut matches_b = 0usize;
    for r in 0..8 {
        if packed_b[r] == seq_out_b[r / 4][r % 4] {
            matches_b += 1;
        }
    }
    for i in 0..2 {
        assert_eq!(
            pool.position(i),
            pre_pos_b[i] + 4,
            "Case B: slot {i} position must advance by K=4"
        );
    }
    let seq_agg_b = 8.0 / (seq_ms_b / 1000.0);
    let pk_agg_b = 8.0 / (pk_ms_b / 1000.0);
    println!(
        "packed_B2xK4: seq={seq_ms_b:.1}ms ({seq_agg_b:.1} tok/s) packed={pk_ms_b:.1}ms ({pk_agg_b:.1} tok/s) speedup={:.2}x exact={matches_b}/8",
        seq_ms_b / pk_ms_b
    );
    assert_eq!(
        matches_b, 8,
        "Case B (B2xK4): packed must match sequential exactly on all 8 rows"
    );

    // ------------------------------------------------------------------
    // Case C: B = 4 x K = 4 = 16 packed rows (MAX_BATCH_DECODE_ROWS=16).
    // ------------------------------------------------------------------
    let slots_c: Vec<u32> = vec![0, 1, 2, 3];
    let starts_c: Vec<u32> = vec![0, 4, 8, 12];
    let lens_c: Vec<u32> = vec![4, 4, 4, 4];

    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (warmup C)");
    }
    let warm_c: Vec<u32> = vec![1; 16];
    batch
        .step_packed_argmax(&mut pool, &slots_c, &starts_c, &lens_c, &warm_c, None)
        .expect("warmup step_packed_argmax (C)");

    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (baseline C)");
    }
    let mut cur_c = first_toks.clone();
    let mut seq_out_c: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let t_seq_c = Instant::now();
    for _ in 0..4 {
        let nexts = batch
            .step_argmax(&mut pool, &slots_c, &cur_c, None)
            .expect("baseline step_argmax (C)");
        for i in 0..4 {
            seq_out_c[i].push(nexts[i]);
        }
        cur_c = nexts;
    }
    let seq_ms_c = t_seq_c.elapsed().as_secs_f64() * 1000.0;

    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (packed C)");
    }
    let mut toks_packed_c: Vec<u32> = Vec::with_capacity(16);
    for i in 0..4 {
        toks_packed_c.push(first_toks[i]);
        toks_packed_c.extend_from_slice(&seq_out_c[i][..3]);
    }
    let pre_pos_c: Vec<u32> = (0..4).map(|i| pool.position(i)).collect();
    let t_pk_c = Instant::now();
    let packed_c = batch
        .step_packed_argmax(
            &mut pool,
            &slots_c,
            &starts_c,
            &lens_c,
            &toks_packed_c,
            None,
        )
        .expect("step_packed_argmax (C)");
    let pk_ms_c = t_pk_c.elapsed().as_secs_f64() * 1000.0;

    let mut matches_c = 0usize;
    for r in 0..16 {
        let ref_tok = seq_out_c[r / 4][r % 4];
        if packed_c[r] == ref_tok {
            matches_c += 1;
        } else {
            println!(
                "  Case C mismatch slot={} k={}: ref={} got={}",
                r / 4,
                r % 4,
                ref_tok,
                packed_c[r]
            );
        }
    }
    for i in 0..4 {
        assert_eq!(
            pool.position(i),
            pre_pos_c[i] + 4,
            "Case C: slot {i} position must advance by K=4"
        );
    }
    let seq_agg_c = 16.0 / (seq_ms_c / 1000.0);
    let pk_agg_c = 16.0 / (pk_ms_c / 1000.0);
    println!(
        "packed_B4xK4: seq={seq_ms_c:.1}ms ({seq_agg_c:.1} tok/s) packed={pk_ms_c:.1}ms ({pk_agg_c:.1} tok/s) speedup={:.2}x exact={matches_c}/16",
        seq_ms_c / pk_ms_c
    );
    assert_eq!(
        matches_c, 16,
        "Case C (B4xK4): packed must match sequential exactly on all 16 rows"
    );

    // ------------------------------------------------------------------
    // Case D: B = 4 x K = 3 = 12 packed rows (MAX_BATCH_DECODE_ROWS=16).
    // ------------------------------------------------------------------
    for i in 0..4 {
        pool.import_snapshot(i, &snapshots[i])
            .expect("import_snapshot (D)");
    }
    let starts_d: Vec<u32> = vec![0, 3, 6, 9];
    let lens_d: Vec<u32> = vec![3, 3, 3, 3];
    let mut toks_packed_d: Vec<u32> = Vec::with_capacity(12);
    for i in 0..4 {
        toks_packed_d.push(first_toks[i]);
        toks_packed_d.extend_from_slice(&seq_out_c[i][..2]);
    }
    let t_pk_d = Instant::now();
    let packed_d = batch
        .step_packed_argmax(
            &mut pool,
            &slots_c,
            &starts_d,
            &lens_d,
            &toks_packed_d,
            None,
        )
        .expect("step_packed_argmax (D)");
    let pk_ms_d = t_pk_d.elapsed().as_secs_f64() * 1000.0;
    let mut matches_d = 0usize;
    for r in 0..12 {
        if packed_d[r] == seq_out_c[r / 3][r % 3] {
            matches_d += 1;
        }
    }
    let pk_agg_d = 12.0 / (pk_ms_d / 1000.0);
    println!("packed_B4xK3: packed={pk_ms_d:.1}ms ({pk_agg_d:.1} tok/s) exact={matches_d}/12");
    assert_eq!(
        matches_d, 12,
        "Case D (B4xK3): packed must match sequential exactly on all 12 rows"
    );
}

/// Deterministic synthetic prompt of `len` tokens: chat header + a natural
/// sentence repeated, interleaved with pseudo-random ordinary-vocab tokens.
fn long_prompt(len: usize, seed: u64) -> Vec<u32> {
    let sentence = [
        3838u32, 374, 279, 6722, 315, 9625, 30, 9707, 11, 1246, 525, 498, 30, 198,
    ];
    let mut st = seed;
    let mut out = vec![151644u32, 872, 198];
    while out.len() < len {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        if (st >> 60) < 4 {
            out.push(1000 + ((st >> 33) % 49000) as u32);
        } else {
            out.push(sentence[out.len() % sentence.len()]);
        }
    }
    out.truncate(len);
    out
}

fn kl_and_max_abs(reference: &[f32], got: &[f32]) -> (f64, f32) {
    let lse = |l: &[f32]| {
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lr, lg) = (lse(reference), lse(got));
    let mut kl = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&r, &g) in reference.iter().zip(got) {
        let (lpr, lpg) = (r as f64 - lr, g as f64 - lg);
        kl += lpr.exp() * (lpr - lpg);
        max_abs = max_abs.max((r - g).abs());
    }
    (kl, max_abs)
}

/// Split-K batch SDPA (caps > 2048) vs the single-stream engine (independent
/// attention path) at contexts that cross the 2048 fast-path limit, plus real
/// B=4 decode step time at ~10k context. Variant via `LLMH_BATCH_SPLITK_GQA`
/// (default on; `=0` = per-head split-K). Run:
/// `SMOKE_PACK=~/.cache/llm-homelab/qwen4-hf-q4pack lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test batch_engine_smoke batch_engine_splitk_long_ctx -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore]
fn batch_engine_splitk_long_ctx_parity_and_step_time() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );
    let mut engine =
        MetalEngine::open_with_min_context(&pack_dir, 16384).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(4, 16384)
        .expect("open_batch_engine");
    assert_eq!(
        pool.cap_tokens, 16384,
        "cap must not be clamped for this test"
    );
    println!(
        "splitk_gqa={} pool slots={} cap={} mem={:.1}MB",
        gpu::batch_slots::splitk_gqa_enabled(),
        pool.num_slots,
        pool.cap_tokens,
        pool.memory_bytes() as f64 / (1024.0 * 1024.0)
    );

    // 1. Parity, teacher-forced, 8 steps: prompts crossing 2048 (multi-chunk;
    //    single-stream reference is sparse with LLMH_QSA_INDEXER=1) and a
    //    1500-token prompt where both sides are dense. The same 1500 prompt on
    //    the original cap-2048 fast path gives the pre-existing batch-vs-single
    //    baseline that split-K must not exceed.
    let prompts = [
        long_prompt(4100, 1),
        long_prompt(2600, 2),
        long_prompt(1500, 5),
    ];
    let split = batch_parity(&mut engine, &mut batch, &mut pool, &prompts);
    let (mut batch2k, mut pool2k) = engine
        .open_batch_engine(4, 2048)
        .expect("open_batch_engine 2048");
    // Batch steps need >= 2 rows: run the 1500 prompt in two slots.
    let fast = batch_parity(
        &mut engine,
        &mut batch2k,
        &mut pool2k,
        &[prompts[2].clone(), prompts[2].clone()],
    );
    for (p, (top1, kl, ma)) in prompts.iter().zip(&split) {
        println!(
            "splitk len={}: top1 {top1}/8 kl={kl:.3e} max_abs={ma:.4}",
            p.len()
        );
    }
    let (fast_top1, fast_kl, fast_ma) = fast[0];
    println!("fast2048 len=1500: top1 {fast_top1}/8 kl={fast_kl:.3e} max_abs={fast_ma:.4}");
    for (p, &(top1, _, _)) in prompts.iter().zip(&split) {
        assert!(
            top1 >= 7,
            "split-K top1 agreement too low at len {}: {top1}/8",
            p.len()
        );
    }
    let split_dense_kl = split[2].1;
    assert!(
        split_dense_kl <= 2.0 * fast_kl + 1e-4,
        "split-K dense KL {split_dense_kl:.3e} exceeds fast-path baseline {fast_kl:.3e}"
    );

    // 2. Real B=4 decode step time at ~10k context (all 4 slots, same snapshot).
    let long = long_prompt(10149, 3);
    engine.reset();
    let logits = engine.prefill(&long).expect("prefill 10k");
    let snap = engine.prefix_snapshot_full();
    for s in 0..4 {
        pool.import_snapshot(s, &snap).expect("import 10k");
    }
    let ms_per_step = time_b4_steps(&engine, &mut batch, &mut pool, argmax(&logits));
    println!(
        "batch_B4_ctx10k_cap16384: {ms_per_step:.2}ms/step, {:.1} tok/s/slot",
        1000.0 / ms_per_step
    );

    // 3. Reference: B=4 at ~2000 context on the original cap-2048 fast path.
    let short = long_prompt(2000, 4);
    engine.reset();
    let logits = engine.prefill(&short).expect("prefill 2k");
    let snap = engine.prefix_snapshot_full();
    for s in 0..4 {
        pool2k.import_snapshot(s, &snap).expect("import 2k");
    }
    let ms_per_step = time_b4_steps(&engine, &mut batch2k, &mut pool2k, argmax(&logits));
    println!(
        "batch_B4_ctx2k_cap2048 (splitk_small={}): {ms_per_step:.2}ms/step, {:.1} tok/s/slot",
        gpu::batch_slots::splitk_small_enabled(),
        1000.0 / ms_per_step
    );
}

/// Teacher-forced parity of `batch.step` vs single-stream `engine.decode` for
/// up to 4 prompts (slots 0..n), 8 steps. Returns per prompt
/// `(top1 matches of 8, worst KL, worst max |logit diff|)`.
fn batch_parity(
    engine: &mut MetalEngine,
    batch: &mut gpu::batch_engine::BatchEngine,
    pool: &mut gpu::batch_engine::BatchSlotPool,
    prompts: &[Vec<u32>],
) -> Vec<(usize, f64, f32)> {
    let steps = 8usize;
    let slots: Vec<u32> = (0..prompts.len() as u32).collect();
    let mut ref_logits: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut ref_seqs: Vec<Vec<u32>> = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        engine.reset();
        let logits = engine.prefill(p).expect("prefill");
        pool.import_snapshot(i, &engine.prefix_snapshot_full())
            .expect("import");
        let mut next = argmax(&logits);
        let mut seq = vec![next];
        let mut ls = Vec::new();
        for _ in 0..steps {
            let l = engine.decode(next).expect("decode");
            next = argmax(&l);
            seq.push(next);
            ls.push(l);
        }
        ref_logits.push(ls);
        ref_seqs.push(seq);
    }
    let mut cur: Vec<u32> = ref_seqs.iter().map(|s| s[0]).collect();
    let mut stats = vec![(0usize, 0.0f64, 0.0f32); prompts.len()];
    for step in 0..steps {
        let hists: Vec<_> = slots
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple = engine.gather_ple_for_batch(&cur, &hists).expect("ple");
        let logits = batch
            .step(pool, &slots, &cur, ple.as_deref())
            .expect("batch step");
        for i in 0..prompts.len() {
            let (kl, ma) = kl_and_max_abs(&ref_logits[i][step], &logits[i]);
            stats[i].1 = stats[i].1.max(kl);
            stats[i].2 = stats[i].2.max(ma);
            if argmax(&logits[i]) == ref_seqs[i][step + 1] {
                stats[i].0 += 1;
            }
            // Teacher-force the reference token so every step sees the same context.
            cur[i] = ref_seqs[i][step + 1];
        }
    }
    stats
}

/// Mean ms per B=4 greedy decode step (2 warmup + 32 timed) over slots 0..4.
fn time_b4_steps(
    engine: &MetalEngine,
    batch: &mut gpu::batch_engine::BatchEngine,
    pool: &mut gpu::batch_engine::BatchSlotPool,
    first: u32,
) -> f64 {
    let slots = [0u32, 1, 2, 3];
    let mut toks = vec![first; 4];
    let mut run = |n: usize| {
        let t0 = Instant::now();
        for _ in 0..n {
            let hists: Vec<_> = slots
                .iter()
                .map(|&s| pool.ple_histories[s as usize])
                .collect();
            let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
            toks = batch
                .step_argmax(pool, &slots, &toks, ple.as_deref())
                .expect("step");
        }
        t0.elapsed().as_secs_f64() * 1000.0
    };
    run(2);
    let nsteps = 32usize;
    run(nsteps) / nsteps as f64
}

fn classify_kernel(name: &str) -> &'static str {
    if name.contains("hc_read") || name.contains("hc_write") || name.contains("hc_norm") {
        "HC"
    } else if name.contains("sdpa")
        || name.contains("kv_append")
        || name.contains("split_q_gate")
        || name.contains("norm_rope")
        || name.contains("output_gate")
    {
        "QSA_attn"
    } else if name.contains("gdn_")
        || name.contains("l2norm")
        || name.contains("compute_g")
        || name.contains("silu") && !name.contains("moe") && !name.contains("shared")
    {
        "GDN_state"
    } else if name.contains("moe_gate_up") || name.contains("moe_down") {
        "MoE_routed"
    } else if name.contains("shared_gate_up") {
        "MoE_shared"
    } else if name.contains("router_select") || name.contains("moe_combine") {
        "MoE_misc"
    } else if name.contains("qmv_q8_sgm") || name.contains("argmax") {
        "Top_lmhead_argmax"
    } else if name.contains("qmv_wide") || name.contains("qmv_q4_sgm") {
        "QMV_wide"
    } else if name.contains("ple_")
        || name.contains("dense_gemv")
        || name.contains("grouped_rms_norm")
    {
        "PLE"
    } else {
        "Other"
    }
}

#[test]
#[ignore]
fn batch_engine_profile_breakdown() {
    let pack_dir = std::env::var("SMOKE_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );
    let mut engine =
        MetalEngine::open_with_min_context(&pack_dir, 16384).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(4, 16384)
        .expect("open_batch_engine");

    let short_p = long_prompt(64, 11);
    let long_p = long_prompt(10000, 13);
    engine.reset();
    let short_l = engine.prefill(&short_p).expect("prefill short");
    let short_snap = engine.prefix_snapshot_full();
    let short_tok = argmax(&short_l);
    engine.reset();
    let long_l = engine.prefill(&long_p).expect("prefill long");
    let long_snap = engine.prefix_snapshot_full();
    let long_tok = argmax(&long_l);

    let cases: [(&str, bool, &[u32], &[u32], bool, bool); 5] = [
        (
            "rows4_B4xK1_pos64",
            false,
            &[0, 1, 2, 3],
            &[1, 1, 1, 1],
            false,
            false,
        ),
        (
            "rows4_B4xK1_pos10k",
            true,
            &[0, 1, 2, 3],
            &[1, 1, 1, 1],
            false,
            false,
        ),
        (
            "rows8_B4xK2_pos64",
            false,
            &[0, 1, 2, 3],
            &[2, 2, 2, 2],
            true,
            true,
        ),
        (
            "rows8_B4xK2_pos10k",
            true,
            &[0, 1, 2, 3],
            &[2, 2, 2, 2],
            true,
            true,
        ),
        ("rows8_B2xK4_pos10k", true, &[0, 1], &[4, 4], true, true),
    ];

    for (label, use_long, slots, lens, packed, ckpt) in cases {
        let (snap, tok) = if use_long {
            (&long_snap, long_tok)
        } else {
            (&short_snap, short_tok)
        };
        for &s in slots {
            pool.import_snapshot(s as usize, snap).expect("import");
        }
        let total_rows: usize = lens.iter().map(|&l| l as usize).sum();
        let toks: Vec<u32> = (0..total_rows)
            .map(|i| tok.wrapping_add(i as u32) % 10000)
            .collect();
        let mut hists = Vec::new();
        for (i, &s) in slots.iter().enumerate() {
            for _ in 0..lens[i] {
                hists.push(pool.ple_histories[s as usize]);
            }
        }
        let ple = engine.gather_ple_for_batch(&toks, &hists).expect("ple");
        let (summary, per_kernel) = batch
            .profile_step_breakdown(&mut pool, slots, lens, &toks, ple.as_deref(), packed, ckpt)
            .expect("profile_step_breakdown");

        let mut stages: std::collections::BTreeMap<&'static str, f64> =
            std::collections::BTreeMap::new();
        let mut sum_us = 0.0f64;
        for (k, _, us) in &per_kernel {
            *stages.entry(classify_kernel(k)).or_insert(0.0) += *us;
            sum_us += *us;
        }
        println!(
            "\n=== {label} === wall={:.2}ms gpu={:.2}ms enc={:.2}ms end_enc={:.2}ms disp={} barriers={} sum_k={:.2}ms",
            summary.wall_ms,
            summary.gpu_ms,
            summary.encode_ms,
            summary.end_encoding_ms,
            summary.dispatches,
            summary.barriers,
            sum_us / 1e3
        );
        for (st, us) in &stages {
            println!(
                "  STAGE {:18} {:7.2} ms ({:4.1}%)",
                st,
                us / 1e3,
                100.0 * us / sum_us.max(1.0)
            );
        }
        println!("  --- top 15 kernels ---");
        for (k, cnt, us) in per_kernel.iter().take(15) {
            println!("  {:40} x{:3} {:7.2} ms", k, cnt, us / 1e3);
        }
    }
}

/// BC-1 (LH-I001-S05): adaptive chunk prefill (full idle chunk + bounded
/// continuation chunks) produces the exact same greedy tokens as single-stream
/// prefill on the real pack.
#[test]
#[ignore]
fn prefill_identity_adaptive_chunk() {
    let pack_dir = std::env::var("LLMH_PACK")
        .or_else(|_| std::env::var("SMOKE_PACK"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );
    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let prompt = long_prompt(1024, 0x505_0ADA);

    let greedy_rollout = |eng: &mut MetalEngine, first_logits: Vec<f32>| -> Vec<u32> {
        let mut out = Vec::with_capacity(16);
        let mut tok = argmax(&first_logits);
        out.push(tok);
        for _ in 1..16 {
            let logits = eng.decode(tok).expect("decode");
            tok = argmax(&logits);
            out.push(tok);
        }
        out
    };

    engine.reset();
    let ref_logits = engine.prefill(&prompt).expect("single-stream prefill");
    let ref_tokens = greedy_rollout(&mut engine, ref_logits);

    // Simulate adaptive schedule: large idle chunk (512), then bounded chunks
    // while another slot decodes (256 + 192 + 64).
    engine.reset();
    let _ = engine.prefill(&prompt[..512]).expect("chunk 0");
    let _ = engine.prefill_continue(&prompt[512..768]).expect("chunk 1");
    let _ = engine.prefill_continue(&prompt[768..960]).expect("chunk 2");
    let got_logits = engine.prefill_continue(&prompt[960..]).expect("chunk 3");
    let got_tokens = greedy_rollout(&mut engine, got_logits);

    println!("prefill_identity_adaptive_chunk ref={ref_tokens:?}");
    println!("prefill_identity_adaptive_chunk got={got_tokens:?}");
    assert_eq!(
        got_tokens, ref_tokens,
        "adaptive chunk prefill must match single-stream prefill byte-for-byte"
    );
}

/// BC-1 (LH-I001-S03): restoring a cached prefix via zero-copy shared pages
/// gives the exact same greedy tokens (0 differing tokens) as host-copy restore.
#[test]
#[ignore]
fn prefix_pages_restore_identity() {
    let pack_dir = std::env::var("LLMH_PACK")
        .or_else(|_| std::env::var("SMOKE_PACK"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            PathBuf::from(home).join(".cache/llm-homelab/qwen4-hf-q4pack")
        });
    assert!(
        pack_dir.exists(),
        "pack dir not found: {}",
        pack_dir.display()
    );
    let mut engine = MetalEngine::open(&pack_dir).expect("MetalEngine::open");
    let (mut batch, mut pool) = engine
        .open_batch_engine(2, 4096)
        .expect("open_batch_engine");
    assert!(pool.kv_ondemand(), "requires LLMH_KV_ONDEMAND=1");

    let prompt = long_prompt(512, 0x503_CAFE);
    engine.reset();
    let first_logits = engine.prefill(&prompt).expect("prefill");
    let first_tok = argmax(&first_logits);
    let snap = engine.prefix_snapshot_full();

    // Seed slot 0 via host copy, retain its full pages in SharedPrefixPageStore,
    // then release slot 0 and compare host-copy (slot 0) vs shared-page (slot 1).
    pool.import_snapshot(0, &snap).expect("seed slot 0");
    let retained = pool
        .cache_slot_prefix_pages(0, prompt.clone())
        .expect("cache pages");
    assert_eq!(retained, 512 / gpu::paged_kv::PAGE_TOKENS);
    pool.import_snapshot(0, &snap).expect("host copy slot 0");
    let matched = pool
        .restore_slot_prefix_pages(1, &prompt, &snap)
        .expect("shared restore")
        .expect("cache hit");
    assert_eq!(matched, 512);

    let mut host_toks = vec![first_tok];
    let mut shared_toks = vec![first_tok];
    let mut t0 = first_tok;
    let mut t1 = first_tok;
    for _ in 1..8 {
        let hists = [pool.ple_histories[0], pool.ple_histories[1]];
        let ple = engine.gather_ple_for_batch(&[t0, t1], &hists).expect("ple");
        let logits = batch
            .step(&mut pool, &[0, 1], &[t0, t1], ple.as_deref())
            .expect("batch step");
        t0 = argmax(&logits[0]);
        t1 = argmax(&logits[1]);
        host_toks.push(t0);
        shared_toks.push(t1);
    }
    println!("prefix_pages_restore_identity host={host_toks:?}");
    println!("prefix_pages_restore_identity shared={shared_toks:?}");
    assert_eq!(
        shared_toks, host_toks,
        "shared-page restore must match host-copy restore token-for-token"
    );
}
