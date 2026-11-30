//! An external backbone (Amendment 1): the backbone runs elsewhere (webslm in the browser, from
//! the Hugging Face llama export) and hands the engine, for every token it appends, the residual
//! stream after the reader blocks (`hidden_states[n_reader]` in the `transformers` indexing) and
//! the closed-book logits. The engine keeps the port, the store, the ledger and the day.
//!
//! The engine's forward calls happen inside its operations (an event of the day, `teach`, a
//! re-keying restore, the appends of a generation). In external mode each forward call consumes
//! the next [`Segment`] of a queue instead of running the model. Which segments an operation needs
//! depends only on the tokens and the context, never on the store, so the caller asks for the
//! plan first ([`plan_append`], [`Engine::plan_teach`](crate::Engine::plan_teach), …), computes
//! each segment with its backbone, pushes them, and then runs the operation. A context shift
//! (SPEC §9.3) is a segment of its own: the kept half recomputed from position 0.
//!
//! `ρ = RMSNorm_port(h^R)` is computed here with the port's norm, exactly as the native forward
//! does it, so the port math is the engine's whatever the backbone.

use std::collections::VecDeque;

use poucet_core::ops::rms_norm;

use crate::model::{Advanced, Context, Model};

/// What a segment is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// Tokens appended to a context; logits of every token are needed.
    Rows,
    /// The kept half of a full context, recomputed from position 0 after a shift; no logits.
    Shift,
}

/// One planned forward call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSegment {
    pub kind: SegmentKind,
    /// The segment runs in a fresh context (the backbone must start from an empty cache).
    pub fresh: bool,
    pub tokens: Vec<u32>,
}

/// Backbone outputs of one forward call.
#[derive(Clone, Debug, Default)]
pub struct Segment {
    pub tokens: Vec<u32>,
    /// Raw residual after the reader blocks, `[n][d]`.
    pub hidden: Vec<f32>,
    /// Closed-book logits, `[n][V]`; empty for a shift segment.
    pub logits: Vec<f32>,
}

/// The queue of backbone outputs, consumed by the engine's forward calls in order.
#[derive(Clone, Debug, Default)]
pub struct External {
    pub queue: VecDeque<Segment>,
    /// First inconsistency met while consuming (a missing or mismatched segment). Operations that
    /// validate their plan first never set it.
    pub error: Option<String>,
}

/// The segments that appending `toks` to a context holding `ctx_tokens` (capacity `cap`) needs:
/// the same loop as `Model::advance`, which shifts whenever the context is full before a token.
pub fn plan_append(ctx_tokens: &[u32], cap: usize, toks: &[u32]) -> Vec<PlannedSegment> {
    let mut t: Vec<u32> = ctx_tokens.to_vec();
    let mut out = Vec::new();
    let mut done = 0;
    while done < toks.len() {
        if t.len() == cap {
            let tail = t[t.len() - cap / 2..].to_vec();
            out.push(PlannedSegment {
                kind: SegmentKind::Shift,
                fresh: true,
                tokens: tail.clone(),
            });
            t = tail;
        }
        let m = (toks.len() - done).min(cap - t.len());
        out.push(PlannedSegment {
            kind: SegmentKind::Rows,
            fresh: false,
            tokens: toks[done..done + m].to_vec(),
        });
        t.extend_from_slice(&toks[done..done + m]);
        done += m;
    }
    out
}

impl External {
    /// Check that the queue holds exactly the planned segments, with the right sizes.
    pub fn matches(&self, plan: &[PlannedSegment], d: usize, v: usize) -> Result<(), String> {
        if self.queue.len() != plan.len() {
            return Err(format!(
                "{} backbone segments queued, the operation needs {}",
                self.queue.len(),
                plan.len()
            ));
        }
        for (i, (s, p)) in self.queue.iter().zip(plan).enumerate() {
            if s.tokens != p.tokens {
                return Err(format!(
                    "segment {i}: tokens differ from the plan ({} queued, {} planned)",
                    s.tokens.len(),
                    p.tokens.len()
                ));
            }
            if s.hidden.len() != s.tokens.len() * d {
                return Err(format!(
                    "segment {i}: {} hidden values for {} tokens of width {d}",
                    s.hidden.len(),
                    s.tokens.len()
                ));
            }
            let want = match p.kind {
                SegmentKind::Rows => s.tokens.len() * v,
                SegmentKind::Shift => 0,
            };
            if p.kind == SegmentKind::Rows && s.logits.len() != want {
                return Err(format!(
                    "segment {i}: {} logits for {} tokens of vocabulary {v}",
                    s.logits.len(),
                    s.tokens.len()
                ));
            }
        }
        Ok(())
    }

    fn take(&mut self, toks: &[u32], need_logits: bool, d: usize, v: usize) -> Option<Segment> {
        let ok = match self.queue.front() {
            None => {
                self.fail(format!(
                    "no backbone segment queued for {} tokens",
                    toks.len()
                ));
                false
            }
            Some(s) if s.tokens != toks => {
                self.fail(format!(
                    "the next backbone segment holds other tokens ({} queued, {} needed)",
                    s.tokens.len(),
                    toks.len()
                ));
                false
            }
            Some(s) if s.hidden.len() != toks.len() * d => {
                self.fail("a backbone segment has the wrong hidden size".into());
                false
            }
            Some(s) if need_logits && s.logits.len() != toks.len() * v => {
                self.fail("a backbone segment has no logits for every token".into());
                false
            }
            Some(_) => true,
        };
        if ok {
            self.queue.pop_front()
        } else {
            None
        }
    }

    fn fail(&mut self, m: String) {
        if self.error.is_none() {
            self.error = Some(m);
        }
    }

    /// The external counterpart of `Model::advance`: append `toks` to `ctx`, shifting whenever it
    /// is full, and fill `out` with each new token's `ρ`, pooled context and logits. A missing
    /// segment records an error and leaves zeros (callers validate their plan first).
    pub fn advance(&mut self, model: &Model, ctx: &mut Context, toks: &[u32], out: &mut Advanced) {
        let cfg = &model.cfg;
        let (d, v) = (cfg.d, cfg.vocab_size);
        let n = toks.len();
        out.n = n;
        out.shifts = 0;
        out.rho.resize(n * d, 0.0);
        out.pooled.resize(n * d, 0.0);
        out.logits.resize(n * v, 0.0);
        let mut done = 0;
        while done < n {
            if ctx.len() == ctx.cap {
                let keep = ctx.cap / 2;
                let tail: Vec<u32> = ctx.tokens[ctx.len() - keep..].to_vec();
                ctx.clear();
                let seg = self.take(&tail, false, d, v);
                self.write_rows(model, ctx, &tail, seg.as_ref().map(|s| &s.hidden[..]));
                out.shifts += 1;
            }
            let m = (n - done).min(ctx.cap - ctx.len());
            let p0 = ctx.len();
            let part = &toks[done..done + m];
            let seg = self.take(part, true, d, v);
            self.write_rows(model, ctx, part, seg.as_ref().map(|s| &s.hidden[..]));
            match &seg {
                Some(s) => out.logits[done * v..(done + m) * v].copy_from_slice(&s.logits),
                None => out.logits[done * v..(done + m) * v].fill(0.0),
            }
            for r in 0..m {
                let pos = p0 + r;
                out.rho[(done + r) * d..(done + r + 1) * d].copy_from_slice(ctx.rho_at(pos));
                ctx.pooled(
                    pos,
                    cfg.pool_window,
                    &mut out.pooled[(done + r) * d..(done + r + 1) * d],
                );
            }
            done += m;
        }
    }

    /// `ρ = RMSNorm_port(h)` of each token into the context, and the tokens themselves.
    fn write_rows(&self, model: &Model, ctx: &mut Context, toks: &[u32], hidden: Option<&[f32]>) {
        let d = model.cfg.d;
        let p0 = ctx.len();
        for (r, _) in toks.iter().enumerate() {
            let pos = p0 + r;
            let dst = &mut ctx.rho[pos * d..(pos + 1) * d];
            match hidden {
                Some(h) => rms_norm(&h[r * d..(r + 1) * d], &model.port.norm, model.cfg.eps, dst),
                None => dst.fill(0.0),
            }
        }
        ctx.tokens.extend_from_slice(toks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_shifts_like_the_model() {
        let ctx: Vec<u32> = (0..250).collect();
        let toks: Vec<u32> = (1000..1010).collect();
        let p = plan_append(&ctx, 256, &toks);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].kind, SegmentKind::Rows);
        assert_eq!(p[0].tokens, (1000..1006).collect::<Vec<_>>());
        assert_eq!(p[1].kind, SegmentKind::Shift);
        assert!(p[1].fresh);
        assert_eq!(p[1].tokens.len(), 128);
        assert_eq!(*p[1].tokens.last().unwrap(), 1005);
        assert_eq!(p[2].tokens, (1006..1010).collect::<Vec<_>>());
        assert!(plan_append(&ctx, 256, &[]).is_empty());
        let q = plan_append(&ctx[..10], 256, &toks);
        assert_eq!(q.len(), 1);
    }
}
