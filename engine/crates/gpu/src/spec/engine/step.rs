//! V15 spec — o passo especulativo `SpecLmEngine::spec_step`.
//!
//! - **Camada:** strategies (spec); `impl SpecLmEngine for SpecMetalEngine`.
//! - **Responsabilidade:** draft → verify → aceitação → commit/rollback,
//!   overlap e draft encadeado (IDXi/IDXo/IDXp).
//! - **Quem pode depender:** ninguém diretamente (trait impl).
//! - **Paridade:** `tests/v15_spec.rs`, `tests/idxk_spec_identity.rs`,
//!   `tests/idxp_draft_chain.rs`; G-ident.

use super::*;

impl SpecLmEngine for SpecMetalEngine {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn spec_take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        <Self as LmEngine>::take_prefix_snapshot(self)
    }

    fn spec_restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        <Self as LmEngine>::restore_prefix_snapshot(self, snap)
    }

    fn spec_prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        <Self as LmEngine>::prefill_continue(self, ids)
    }

    fn spec_prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        <Self as LmEngine>::prefill_vision(self, ids, image_token_id, image_embeds)
    }

    fn spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>> {
        if policy.max_new_tokens() == Some(0) {
            return Ok(Vec::new());
        }
        ensure!(
            self.last_trunk_hidden.len() == DECODER_FLAT_HIDDEN,
            "spec_step requires a prior prefill"
        );
        let mut k = self.effective_depth(policy);
        if k == 0 {
            return self.fallback_ar_step(last, policy);
        }
        // IDXj: adaptive depth only when the step is not truncated by the
        // request budget (the controller's cost/acceptance model is per `k`).
        let adaptive = self.adaptive_depth && k == self.depth.min(MAX_MTP_DEPTH);
        let k_choice = self.idxp_k_choice.take();
        if adaptive {
            // IDXp: a chained draft fixed this step's depth when it was committed.
            k = match k_choice {
                Some(c) => c,
                None => self.choose_depth(k),
            };
        }

        let step_started = Instant::now();

        // IDXi: greedy without host logits overlaps the verify encode (and the
        // PLE page prefetch for `last`) with the draft running on the GPU. The
        // greedy draft never touches the policy, so asking before it is exact.
        let overlapped =
            overlap_enabled() && policy.is_greedy() && !policy.needs_target_logits(k + 1);
        // IDXo: chained verify (default; `LLMH_IDXO_CHAIN=0` disables): the verify command
        // buffer is sent before the draft ends and copies the draft
        // tokens on the GPU; only its PLE-gated suffix waits for the host.
        let chained = overlapped && self.trunk.chained_verify_enabled();
        // IDXp: this step's draft may already be on the GPU (committed by the
        // previous step); it is used only if the host acceptance matched the
        // GPU's and nothing else changed, otherwise it is waited and dropped.
        let mut chained_draft = None;
        if let Some(nd) = self.next_draft.take() {
            let usable = nd.valid
                && chained
                && self.history_policy != MtpHistoryPolicy::Cycle
                && nd.k == k
                && nd.last == last
                && self.pending_mtp_tokens.len() == nd.h
                && self.mtp.cache_len() == nd.base_pos;
            if usable {
                chained_draft = Some(nd);
            } else {
                self.stats.idxp_discards += 1;
                nd.buffer.wait()?;
            }
        }

        if self.history_policy == MtpHistoryPolicy::Cycle {
            self.mtp.reset();
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
        }
        // IDXg: abre espaço na janela ANTES de fixar o offset do ciclo, para
        // que nenhum descarte aconteça entre o draft e o `truncate_history`.
        let dropped = self.mtp.make_room(self.pending_mtp_tokens.len() + k)?;
        if dropped > 0 {
            self.stats.mtp_window_shifts += 1;
            if let Some(nd) = chained_draft.take() {
                // Unreachable (the chained draft checked the room); stay exact.
                self.stats.idxp_discards += 1;
                nd.buffer.wait()?;
                bail!("IDXp: MTP window shift under a chained draft");
            }
        }
        let cycle_mtp_offset = self.mtp.cache_len() + self.pending_mtp_tokens.len();
        // IDXp: commit the next step's draft from this step's verify token
        // source (after the verify command buffer, before this draft ends).
        let precommit = if chained && self.idxp_on && self.history_policy != MtpHistoryPolicy::Cycle
        {
            self.idxp_next_depth(policy, k)
        } else {
            None
        };
        let verify_views = match precommit {
            Some(_) => self.trunk.verify_output_views(),
            None => None,
        };
        let next_base_pos = cycle_mtp_offset + 1;

        // 1. Draft k tokens.
        //    SamLookup fast path (LLMH_LOOKUP_DRAFT=1): when a suffix match is
        //    found in the committed history (proposing up to `MAX_MTP_DEPTH`
        //    tokens when policy budget allows), skip the MTP draft command
        //    buffer and send the lookup continuation straight to exact verify.
        let draft_started = Instant::now();
        let mut overlapped_vr = None;
        let mut next_draft_k = None;
        let lookup_cap = policy
            .max_new_tokens()
            .map_or(MAX_MTP_DEPTH, |m| m.saturating_sub(1).min(MAX_MTP_DEPTH));
        let lookup_draft = if self.lookup_on
            && policy.is_greedy()
            && lookup_cap >= k
            && !policy.needs_target_logits(lookup_cap + 1)
        {
            self.lookup
                .propose_after(self.trunk.history(), last, lookup_cap)
                .filter(|(toks, match_len)| *match_len >= 4 && toks.len() >= k)
                // Audit #4.5: suppress low-acceptance lookup drafts against
                // the measured MTP rate (re-probed every PROBE_EVERY steps).
                // `LLMH_LOOKUP_POLICY=0` disables the gate (always-on A/B).
                .filter(|(toks, _)| {
                    !self.lookup_policy_on
                        || self
                            .lookup_policy
                            .allow_lookup(toks.len(), self.depth_ctl.best_rate(self.depth))
                })
                .map(|(toks, _)| toks)
        } else {
            None
        };
        let used_lookup = lookup_draft.is_some();
        // S8e-1: sparse draft distributions (`(token_id, prob)` pairs over the
        // GPU top-k) instead of dense `[vocab]` `Vec<f64>`. `None` entries mean
        // "dense fallback" (FRSpec, lookup, greedy, or no top-k policy).
        let mut draft_probs_sparse: Vec<Option<Vec<(usize, f64)>>> = Vec::new();
        let (draft_tokens, draft_probs) = if let Some(toks) = lookup_draft {
            // If an IDXp draft was precommitted, wait & drop it cleanly so its
            // buffers are idle before our lookup verify runs.
            if let Some(nd) = chained_draft.take() {
                self.stats.idxp_discards += 1;
                nd.buffer.wait()?;
            }
            let lk = toks.len();
            self.stats.lookup_steps += 1;
            self.stats.lookup_drafted += lk;
            for depth_idx in 0..lk {
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
            }
            // Match `k` to the actual lookup window used for verify/accept.
            k = lk;
            (toks, vec![None; lk])
        } else if overlapped {
            let (in_flight, chained_hl) = if let Some(nd) = chained_draft.take() {
                self.stats.idxp_chained_steps += 1;
                let in_flight = InFlightDraft {
                    buffer: nd.buffer,
                    new_len: nd.base_pos + nd.h + k,
                    k,
                };
                (in_flight, Some((nd.h, nd.last)))
            } else {
                let ctx = self.trunk.metal_context();
                let in_flight = self.mtp.history_and_draft_greedy_commit(
                    ctx,
                    &self.pending_mtp_hiddens,
                    &self.pending_mtp_tokens,
                    &self.last_trunk_hidden,
                    last,
                    k,
                )?;
                (in_flight, None)
            };
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
            self.trunk.prefetch_ple(&[last]);
            // IDXj: `last` (row 0) is always committed, so slot 0 is never restored.
            self.trunk.skip_slot0_checkpoint_once();
            let draft_srcs: Vec<(
                objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>,
                usize,
            )> = if chained {
                (1..=k)
                    .map(|d| {
                        let v = &self.mtp.draft_tokens[d];
                        (objc2::Message::retain(v.buffer()), v.offset())
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mtp = &mut self.mtp;
            let idxp_ctx = &self.idxp_ctx;
            let mut in_flight = Some(in_flight);
            let mut drafted = None;
            let mut draft_gpu_s = None;
            let mut draft_wall_s = 0.0;
            let mut next_buffer = None;
            let mut tokens_fn = || {
                // IDXp: the verify command buffer is committed at this point;
                // the next draft goes right behind it on the queue.
                if let (Some(k_next), Some((vt, vh))) = (precommit, verify_views.as_ref()) {
                    next_buffer =
                        mtp.precommit_chained_draft(idxp_ctx, vt, vh, k, next_base_pos, k_next)?;
                }
                let in_flight = in_flight.take().context("draft already consumed")?;
                let (toks, gpu_s) = match chained_hl {
                    Some((h, l)) => mtp.finish_chained_draft(in_flight, h, l)?,
                    None => mtp.finish_draft_greedy(in_flight)?,
                };
                draft_wall_s = draft_started.elapsed().as_secs_f64();
                draft_gpu_s = gpu_s;
                drafted = Some(toks.clone());
                let mut verify_tokens = Vec::with_capacity(k + 1);
                verify_tokens.push(last);
                verify_tokens.extend_from_slice(&toks);
                Ok(verify_tokens)
            };
            let vr = if chained {
                let srcs: Vec<(
                    &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
                    usize,
                )> = draft_srcs.iter().map(|(b, o)| (&**b, *o)).collect();
                self.trunk
                    .verify_tokens_greedy_chained(k + 1, last, &srcs, &mut tokens_fn)
            } else {
                self.trunk.verify_tokens_greedy_with(k + 1, &mut tokens_fn)
            };
            // IDXp: own the next draft before any `?` (it must be waited
            // before its buffers are touched again); valid only after the
            // acceptance below.
            if let Some(buffer) = next_buffer {
                self.next_draft = Some(NextDraft {
                    buffer,
                    k: precommit.unwrap_or(0),
                    base_pos: next_base_pos,
                    valid: false,
                    h: 0,
                    last: 0,
                });
                next_draft_k = precommit;
            }
            let vr = vr?;
            let toks = drafted.context("verify did not request the draft tokens")?;
            if let Some(s) = draft_gpu_s {
                self.stats.draft_gpu_s += s;
            }
            for depth_idx in 0..k {
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
            }
            // Wall split: draft = until its tokens are read (includes the
            // overlapped verify encode); verify = the remainder.
            self.stats.draft_s += draft_wall_s;
            self.stats.verify_s += draft_started.elapsed().as_secs_f64() - draft_wall_s;
            if let Some(gpu_s) = vr.gpu_seconds {
                self.stats.verify_gpu_s += gpu_s;
            }
            overlapped_vr = Some(vr);
            (toks, vec![None; k])
        } else if policy.is_greedy() {
            let ctx = self.trunk.metal_context();
            let (toks, gpu_s) = self.mtp.history_and_draft_greedy_chained(
                ctx,
                &self.pending_mtp_hiddens,
                &self.pending_mtp_tokens,
                &self.last_trunk_hidden,
                last,
                k,
            )?;
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
            if let Some(s) = gpu_s {
                self.stats.draft_gpu_s += s;
            }
            for depth_idx in 0..k {
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
            }
            (toks, vec![None; k])
        } else {
            let mut toks = Vec::with_capacity(k);
            let mut probs: Vec<Option<Vec<f64>>> = Vec::with_capacity(k);
            draft_probs_sparse = Vec::with_capacity(k);
            let mut cur_hidden = self.last_trunk_hidden.clone();
            let mut cur_token = last;
            // S8e-1: when the policy can verify against GPU top-k, draft against
            // the top-k row too — no `[vocab]` logits copy and no `O(V log V)`
            // dense softmax on the host.
            let draft_topk_k = policy.topk_verify_k();
            if draft_topk_k.is_none() {
                // Dense path: history must be committed before the first draft.
                self.flush_pending_mtp_history()?;
            }
            for depth_idx in 0..k {
                let mut ctx = self.trunk.metal_context();
                if let Some(topk_k) = draft_topk_k {
                    // S8e-2: depth 0 fuses the pending MTP history rows and the
                    // first draft row in ONE command buffer, dropping the extra
                    // synchronous `flush_pending_mtp_history` per step.
                    let fused = depth_idx == 0;
                    let (cands, h_next, gpu_s) = if fused {
                        self.mtp.history_and_draft_one_topk(
                            ctx,
                            &self.pending_mtp_hiddens,
                            &self.pending_mtp_tokens,
                            &cur_hidden,
                            cur_token,
                            topk_k,
                        )?
                    } else {
                        self.mtp
                            .draft_one_topk(ctx, &cur_hidden, cur_token, topk_k)?
                    };
                    if let Some(s) = gpu_s {
                        self.stats.draft_gpu_s += s;
                    }
                    if let Some(cands) = cands {
                        if fused {
                            // History rows already landed in the fused CB.
                            self.pending_mtp_hiddens.clear();
                            self.pending_mtp_tokens.clear();
                        }
                        let (d_tok, d_q) = policy.sample_draft_topk(&cands)?;
                        toks.push(d_tok);
                        probs.push(None);
                        draft_probs_sparse.push(Some(d_q));
                        self.stats.drafted += 1;
                        self.stats.drafted_by_depth[depth_idx] += 1;
                        cur_hidden = h_next;
                        cur_token = d_tok;
                        continue;
                    }
                    // `None` (FRSpec): clean fallback to the dense path below.
                    if fused {
                        // The fused path left the cache and the pending rows
                        // untouched, so the dense flush is still owed.
                        self.flush_pending_mtp_history()?;
                        ctx = self.trunk.metal_context();
                    }
                }
                let (logits, h_next, gpu_s) =
                    self.mtp.draft_one_logits(ctx, &cur_hidden, cur_token)?;
                if let Some(s) = gpu_s {
                    self.stats.draft_gpu_s += s;
                }
                let (d_tok, d_q) = policy.sample_draft(&logits)?;
                toks.push(d_tok);
                probs.push(d_q);
                draft_probs_sparse.push(None);
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
                cur_hidden = h_next;
                cur_token = d_tok;
            }
            (toks, probs)
        };
        if !overlapped {
            self.stats.draft_s += draft_started.elapsed().as_secs_f64();
        }

        // 2. Verify r = k + 1 tokens [last, d_0, ..., d_{k-1}] on the trunk.
        //    Skip copying [r * vocab] logits to host when raw GPU argmax is
        //    guaranteed sufficient across all r positions (greedy, no penalties,
        //    no thinking budget triggering in this window).
        let mut vr = if let Some(vr) = overlapped_vr {
            vr
        } else {
            let need_logits = policy.needs_target_logits(k + 1);
            let verify_started = Instant::now();
            let mut verify_tokens = Vec::with_capacity(k + 1);
            verify_tokens.push(last);
            verify_tokens.extend_from_slice(&draft_tokens);
            self.trunk.skip_slot0_checkpoint_once();
            let vr = if let Some(topk_k) = policy.topk_verify_k() {
                self.trunk.verify_tokens_topk(&verify_tokens, topk_k)?
            } else if need_logits {
                self.trunk.verify_tokens(&verify_tokens)?
            } else {
                self.trunk.verify_tokens_greedy(&verify_tokens)?
            };
            self.stats.verify_s += verify_started.elapsed().as_secs_f64();
            if let Some(gpu_s) = vr.gpu_seconds {
                self.stats.verify_gpu_s += gpu_s;
            }
            vr
        };

        // 3. Position-by-position accept/reject (with thinking processor + penalties).
        let accept_started = Instant::now();
        let vocab = self.trunk.vocab();
        let mut emitted = Vec::with_capacity(k + 1);
        let mut stopped_or_rejected = false;
        let mut empty_logits: [f32; 0] = [];
        let mut n_acc = 0usize;
        let mut n_judged = 0usize;
        for i in 0..k {
            let outcome = if !vr.topk.is_empty() {
                if let Some(q) = draft_probs_sparse.get(i).and_then(|o| o.as_ref()) {
                    policy.verify_draft_topk_sparse(&vr.topk[i], draft_tokens[i], q)?
                } else {
                    policy.verify_draft_topk(
                        &vr.topk[i],
                        draft_tokens[i],
                        draft_probs[i].as_deref(),
                    )?
                }
            } else {
                let row_logits = if vr.logits.is_empty() {
                    &mut empty_logits[..]
                } else {
                    &mut vr.logits[i * vocab..(i + 1) * vocab]
                };
                let gpu_argmax = policy.can_use_raw_argmax().then_some(vr.argmax_tokens[i]);
                policy.verify_draft(
                    row_logits,
                    gpu_argmax,
                    draft_tokens[i],
                    draft_probs[i].as_deref(),
                )?
            };
            emitted.push(outcome.token);
            n_judged += 1;
            if outcome.accepted {
                n_acc += 1;
                self.stats.accepted_drafts += 1;
                self.stats.accepted_by_depth[i] += 1;
                if used_lookup {
                    self.stats.lookup_accepted += 1;
                }
                if policy.is_stop_token(outcome.token)
                    || policy
                        .max_new_tokens()
                        .is_some_and(|limit| emitted.len() >= limit)
                {
                    stopped_or_rejected = true;
                    break;
                }
            } else {
                stopped_or_rejected = true;
                break;
            }
        }
        if !stopped_or_rejected {
            let bonus = if !vr.topk.is_empty() {
                policy.sample_bonus_topk(&vr.topk[k])?
            } else {
                let row_logits = if vr.logits.is_empty() {
                    &mut empty_logits[..]
                } else {
                    &mut vr.logits[k * vocab..(k + 1) * vocab]
                };
                let gpu_argmax = policy.can_use_raw_argmax().then_some(vr.argmax_tokens[k]);
                policy.sample_bonus(row_logits, gpu_argmax)?
            };
            emitted.push(bonus);
        }
        self.stats.accept_host_s += accept_started.elapsed().as_secs_f64();

        // IDXp: the chained next draft assumed the GPU's greedy rule: `h` =
        // leading drafts equal to the argmax, next `last` = argmax[h].
        if next_draft_k.is_some()
            && let Some(nd) = self.next_draft.as_mut()
        {
            let h = (0..k)
                .take_while(|&i| vr.argmax_tokens[i] == draft_tokens[i])
                .count();
            let gpu_last = vr.argmax_tokens[h];
            nd.h = h;
            nd.last = gpu_last;
            nd.valid = h + 1 == emitted.len() && emitted.last() == Some(&gpu_last);
        }

        // 4. Commit trunk + reconcile MTP KV cache.
        let n_commit = emitted.len();
        debug_assert!((1..=k + 1).contains(&n_commit));
        if n_commit < k + 1 {
            self.stats.rollbacks += 1;
        }
        let commit_started = Instant::now();
        self.trunk.commit_deferred(n_commit)?;
        if !used_lookup {
            let mtp_keep_len = match self.history_policy {
                MtpHistoryPolicy::Cycle => 0,
                MtpHistoryPolicy::Committed | MtpHistoryPolicy::DecodeOnly => cycle_mtp_offset + 1,
            };
            self.mtp.truncate_history(mtp_keep_len)?;
        }
        self.stats.commit_rollback_s += commit_started.elapsed().as_secs_f64();

        // Update trunk pre-mixer hidden to the last committed row.
        let hidden_row = n_commit - 1;
        let hidden_start = hidden_row * DECODER_FLAT_HIDDEN;
        self.last_trunk_hidden.clear();
        self.last_trunk_hidden.extend_from_slice(
            &vr.pre_mixer_hidden[hidden_start..hidden_start + DECODER_FLAT_HIDDEN],
        );

        // Stage authoritative trunk hidden rows for the committed drafts so
        // they fuse into the start of the next step's single MTP CB (zero extra wait).
        let reappend = n_commit - 1;
        if reappend > 0 && self.history_policy != MtpHistoryPolicy::Cycle {
            let hist_started = Instant::now();
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_hiddens
                .extend_from_slice(&vr.pre_mixer_hidden[..reappend * DECODER_FLAT_HIDDEN]);
            self.pending_mtp_tokens.clear();
            self.pending_mtp_tokens
                .extend_from_slice(&draft_tokens[..reappend]);
            self.stats.mtp_update_history_s += hist_started.elapsed().as_secs_f64();
        }

        let step_s = step_started.elapsed().as_secs_f64();
        if used_lookup {
            // Audit #4.5: lookup steps feed the lookup-vs-MTP policy, not the
            // MTP depth controller's cost model. `LLMH_LOOKUP_POLICY=0`
            // freezes the policy entirely (drafts stay always-on).
            if self.lookup_policy_on {
                self.lookup_policy.observe(n_acc, n_judged, step_s);
            }
        } else if adaptive {
            // A stop token / budget cut is not a rejection: only drafts that
            // were compared count.
            self.depth_ctl.observe(k, n_acc, n_judged, step_s);
        }
        self.stats.steps += 1;
        self.stats.emitted_tokens += emitted.len();
        self.stats.total_step_s += step_s;
        Ok(emitted)
    }

    fn spec_reset_stats(&mut self) {
        self.reset_stats();
    }

    fn spec_stats(&self) -> Option<SpecStats> {
        Some(self.stats().clone())
    }
}
