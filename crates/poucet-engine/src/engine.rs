//! The engine: a loaded base, its store and the running context, with the operations of the
//! JavaScript API (SPEC §9.4).

use poucet_core::ops::{argmax, softmax};
use poucet_core::sampler::{sample_tempered, Rng};
use poucet_gguf::Gguf;

use crate::config::{flags, Gates, HabitSpec, ModelConfig, Origin, Status};
use crate::conflict::{self, Cand, Shadow};
use crate::hash::{hex, sha256};
use crate::model::{Advanced, Context, Model, Scratch};
use crate::need::{confidence, readout, Readout};
use crate::port::{log_p, Mix, ReadItem, Scores};
use crate::store::{Pebble, Store};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use crate::{state, Error, Result};

/// The state of the last position of a context: everything needed to predict the next token.
#[derive(Clone, Debug, Default)]
pub struct PosState {
    pub rho: Vec<f32>,
    pub pooled: Vec<f32>,
    pub logits: Vec<f32>,
    /// `p^c` (softmax of the logits).
    pub probs: Vec<f32>,
    pub pc_argmax: u32,
    /// Address query `a_t`.
    pub a: Vec<f32>,
    /// Fine query `q_t`.
    pub q: Vec<f32>,
}

impl PosState {
    pub(crate) fn fill(&mut self, model: &Model, rho: &[f32], pooled: &[f32], logits: &[f32]) {
        let dim = model.cfg.address_dim;
        self.rho.clear();
        self.rho.extend_from_slice(rho);
        self.pooled.clear();
        self.pooled.extend_from_slice(pooled);
        self.logits.clear();
        self.logits.extend_from_slice(logits);
        self.probs.clear();
        self.probs.extend_from_slice(logits);
        softmax(&mut self.probs);
        self.pc_argmax = argmax(&self.probs).unwrap_or(0) as u32;
        self.a.resize(dim, 0.0);
        self.q.resize(dim, 0.0);
        model.port.address(pooled, &mut self.a);
        model.port.query(rho, pooled, &mut self.q);
    }
}

/// Per-position data of a teacher-forced pass over `n` tokens: position 0 is the state before
/// the first token (it predicts `gold[0]`), position `k` the state after `gold[k-1]`.
#[derive(Clone, Debug, Default)]
pub struct Pass {
    pub n: usize,
    pub gold: Vec<u32>,
    /// `ρ` of positions `0..=n`, `[n+1][d]`.
    pub rho: Vec<f32>,
    /// `a` of positions `0..=n`, `[n+1][dim]`.
    pub a: Vec<f32>,
    /// `q` of positions `0..n`, `[n][dim]`.
    pub q: Vec<f32>,
    /// `p^c` of positions `0..n`, `[n][V]`.
    pub probs: Vec<f32>,
    pub pc_argmax: Vec<u32>,
}

/// The read at one position (SPEC §2.3): read set, conflict shadows, scores and mixture.
#[derive(Clone, Debug, Default)]
pub struct PositionRead {
    pub items: Vec<Cand>,
    pub shadows: Vec<Shadow>,
    pub scores: Scores,
    pub mix: Mix,
}

/// Base metadata reported by `info()`.
#[derive(Clone, Debug, Default)]
pub struct BaseInfo {
    pub name: String,
    pub version: String,
    pub license: String,
    pub prereg_sha256: String,
    pub commit: String,
    pub seed: u64,
    pub steps: u64,
    pub n_params: usize,
    pub file_bytes: usize,
}

/// Options of [`Engine::generate`].
#[derive(Clone, Debug)]
pub struct GenOptions {
    pub max_tokens: usize,
    pub temperature: f32,
    pub stop: Vec<String>,
    pub memory: bool,
}

impl Default for GenOptions {
    fn default() -> Self {
        GenOptions {
            max_tokens: 32,
            temperature: 0.0,
            stop: Vec::new(),
            memory: true,
        }
    }
}

/// One generated token with its provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenTrace {
    pub id: u32,
    pub text: String,
    pub p_open: f32,
    pub p_closed: f32,
    pub memory_mass: f32,
    pub readout: Readout,
    /// `(pebble id, mass)` of every pebble read at this position.
    pub sources: Vec<(u64, f32)>,
}

/// Result of a generation.
#[derive(Clone, Debug, PartialEq)]
pub struct GenReport {
    pub tokens: usize,
    pub text: String,
    /// `eos`, `stop`, `max_tokens` or `callback`.
    pub stopped: &'static str,
}

/// Result of a restore.
#[derive(Clone, Debug, PartialEq)]
pub struct RestoreReport {
    pub pebbles: usize,
    pub live: usize,
    pub reserve: usize,
    pub base_match: bool,
    pub rekeyed: usize,
}

/// The engine.
pub struct Engine {
    pub model: Model,
    pub tok: Tokenizer,
    pub gates: Gates,
    pub habit_spec: HabitSpec,
    pub store: Store,
    pub base_sha256: [u8; 32],
    pub info: BaseInfo,
    pub(crate) ctx: Context,
    pub(crate) last: PosState,
    pub(crate) sc: Scratch,
    pub(crate) adv: Advanced,
    pub(crate) clock: u64,
    pub(crate) rng: Rng,
    pub(crate) buf: Vec<f32>,
    /// Original weights of the matrices a habit changed: `(block, target, weights)`.
    pub(crate) base_backup: Vec<(usize, String, Vec<f32>)>,
    /// Night and file hash of the applied habit.
    pub habit: Option<(u32, [u8; 32])>,
    /// Guard-band forcing of gate P5 (parity runs only; `None` otherwise).
    pub forcing: Option<crate::day::Forcing>,
}

impl Engine {
    /// Load a base GGUF.
    pub fn load(base: &[u8]) -> Result<Self> {
        let g = Gguf::parse(base).map_err(|e| Error::Format(e.to_string()))?;
        let cfg = ModelConfig::from_gguf(&g)?;
        let gates = Gates::from_gguf(&g)?;
        let habit_spec = HabitSpec::from_gguf(&g);
        let tok = Tokenizer::from_gguf(&g)?;
        if tok.vocab_size() != cfg.vocab_size {
            return Err(Error::Format(format!(
                "{} tokens in the vocabulary, poucet.vocab_size is {}",
                tok.vocab_size(),
                cfg.vocab_size
            )));
        }
        let model = Model::from_gguf(&g, cfg)?;
        let s = |k: &str| g.get_str(k).unwrap_or("").to_string();
        let info = BaseInfo {
            name: s("general.name"),
            version: s("general.version"),
            license: s("general.license"),
            prereg_sha256: s("neoteny.prereg_sha256"),
            commit: s("neoteny.commit"),
            seed: g.get_u64("neoteny.seed").unwrap_or(0),
            steps: g.get_u64("neoteny.steps").unwrap_or(0),
            n_params: model.n_params(),
            file_bytes: base.len(),
        };
        let sha = sha256(base);
        let mut e = Engine::from_parts(model, tok, gates, habit_spec, sha);
        e.info = info;
        Ok(e)
    }

    /// Assemble an engine from decoded parts (used by `load`, tests and benchmarks).
    pub fn from_parts(
        model: Model,
        tok: Tokenizer,
        gates: Gates,
        habit_spec: HabitSpec,
        base_sha256: [u8; 32],
    ) -> Self {
        let dim = model.cfg.address_dim;
        let ctx = Context::new(&model.cfg);
        let mut e = Engine {
            store: Store::new(base_sha256, dim),
            ctx,
            last: PosState::default(),
            sc: Scratch::default(),
            adv: Advanced::default(),
            clock: 0,
            rng: Rng::new(0),
            buf: Vec::new(),
            base_backup: Vec::new(),
            habit: None,
            forcing: None,
            info: BaseInfo {
                n_params: model.n_params(),
                ..Default::default()
            },
            model,
            tok,
            gates,
            habit_spec,
            base_sha256,
        };
        e.reset_context();
        e
    }

    pub fn cfg(&self) -> &ModelConfig {
        &self.model.cfg
    }

    pub fn base_sha256_hex(&self) -> String {
        hex(&self.base_sha256)
    }

    /// Seed of the sampler.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }

    /// Inject the clock (unix seconds). The first call on a fresh store sets its birth.
    pub fn set_clock(&mut self, unix: u64) {
        self.clock = unix;
        if self.store.birth_unix == 0 && self.store.pebbles.is_empty() && self.store.next_id == 1 {
            self.store.birth_unix = unix;
        }
        self.update_day();
    }

    pub fn clock(&self) -> u64 {
        self.clock
    }

    pub(crate) fn update_day(&mut self) {
        let day = if self.clock > self.store.birth_unix {
            ((self.clock - self.store.birth_unix) / 86_400) as u32
        } else {
            0
        };
        self.store.day = self.store.day.max(day);
    }

    /// Empty the context and put `<|bos|>` in it.
    pub fn reset_context(&mut self) {
        self.ctx.clear();
        let bos = self.tok.bos_id;
        run_tokens(
            &self.model,
            &mut self.ctx,
            &mut self.last,
            &mut self.sc,
            &mut self.adv,
            &[bos],
            None,
        );
    }

    /// Tokens of the current context.
    pub fn context_tokens(&self) -> &[u32] {
        &self.ctx.tokens
    }

    /// The last ≤ `max_cue` context tokens (a leading `<|bos|>` excluded).
    pub(crate) fn cue(&self) -> Vec<u16> {
        let t = &self.ctx.tokens;
        let start = usize::from(t.first() == Some(&self.tok.bos_id));
        let lo = t.len().saturating_sub(self.model.cfg.max_cue).max(start);
        t[lo..].iter().map(|&x| x as u16).collect()
    }

    /// Append tokens without reading the store or touching the ledger.
    pub fn append(&mut self, toks: &[u32]) {
        run_tokens(
            &self.model,
            &mut self.ctx,
            &mut self.last,
            &mut self.sc,
            &mut self.adv,
            toks,
            None,
        );
    }

    /// Append tokens and return the pass over them.
    pub(crate) fn append_pass(&mut self, toks: &[u32]) -> Pass {
        let mut pass = Pass::default();
        run_tokens(
            &self.model,
            &mut self.ctx,
            &mut self.last,
            &mut self.sc,
            &mut self.adv,
            toks,
            Some(&mut pass),
        );
        pass
    }

    /// The read at a position with queries `a`, `q`, against the live store.
    pub(crate) fn read_at(&mut self, a: &[f32], q: &[f32]) -> PositionRead {
        read_position(
            &mut self.store,
            &self.model.cfg,
            &self.gates,
            a,
            q,
            &mut self.buf,
        )
    }

    /// Closed-book distribution of the next token (temperature 1).
    pub fn closed_probs(&self) -> &[f32] {
        &self.last.probs
    }

    /// Closed-book logits of the next token.
    pub fn closed_logits(&self) -> &[f32] {
        &self.last.logits
    }

    /// Open-book distribution of the next token and the read that produced it.
    pub fn open_probs(&mut self) -> (Vec<f32>, PositionRead) {
        let (a, q) = (self.last.a.clone(), self.last.q.clone());
        let read = self.read_at(&a, &q);
        let mut dist = Vec::new();
        read.mix
            .distribution(&read.scores, &self.last.probs, &mut dist);
        (dist, read)
    }

    /// Generate from `prompt` (fed to the context without learning). `on_token` returns `false`
    /// to stop. Never updates the ledger.
    pub fn generate(
        &mut self,
        prompt: &str,
        opts: &GenOptions,
        on_token: &mut dyn FnMut(&TokenTrace) -> bool,
    ) -> GenReport {
        let ptoks = self.tok.encode(prompt);
        if !ptoks.is_empty() {
            self.append(&ptoks);
        }
        let mut dec = StreamDecoder::default();
        let mut text = String::new();
        let mut scratch = Vec::new();
        let mut conf_buf = Vec::new();
        let mut n = 0;
        let mut stopped = "max_tokens";
        while n < opts.max_tokens {
            let (dist, read) = if opts.memory {
                self.open_probs()
            } else {
                (self.last.probs.clone(), PositionRead::default())
            };
            let id = sample_tempered(&dist, opts.temperature, &mut self.rng, &mut scratch) as u32;
            let p_closed = self.last.probs[id as usize];
            let p_open = dist[id as usize];
            let conf = confidence(
                &self.last.logits,
                self.gates.need_temperature,
                &mut conf_buf,
            );
            let mass = if opts.memory { read.mix.mass } else { 0.0 };
            let masses = read.mix.item_mass(&read.scores);
            let sources = read
                .items
                .iter()
                .zip(&masses)
                .map(|(c, &m)| (self.store.pebbles[c.0].id, m))
                .collect();
            let piece = dec.push(&self.tok, id);
            text.push_str(&piece);
            let trace = TokenTrace {
                id,
                text: piece,
                p_open,
                p_closed,
                memory_mass: mass,
                readout: readout(mass, conf, &self.gates),
                sources,
            };
            n += 1;
            if id == self.tok.eos_id {
                stopped = "eos";
                on_token(&trace);
                break;
            }
            self.append(&[id]);
            if !on_token(&trace) {
                stopped = "callback";
                break;
            }
            if opts
                .stop
                .iter()
                .any(|s| !s.is_empty() && text.ends_with(s.as_str()))
            {
                stopped = "stop";
                break;
            }
        }
        GenReport {
            tokens: n,
            text,
            stopped,
        }
    }

    /// Serialise the store (PBS1).
    pub fn snapshot(&self) -> Vec<u8> {
        state::write(&self.store)
    }

    /// SHA-256 of the snapshot, hexadecimal.
    pub fn state_hash(&self) -> String {
        hex(&sha256(&self.snapshot()))
    }

    /// Replace the store with a PBS1 file; re-key it from its text when its base hash differs.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<RestoreReport> {
        let store = state::read(bytes, self.model.cfg.address_dim)?;
        let base_match = store.base_sha256 == self.base_sha256;
        self.store = store;
        let mut rekeyed = 0;
        if !base_match {
            rekeyed = self.rekey_all();
            self.store.base_sha256 = self.base_sha256;
        }
        self.update_day();
        Ok(RestoreReport {
            pebbles: self.store.pebbles.len(),
            live: self.store.n_live(),
            reserve: self.store.n_reserve(),
            base_match,
            rekeyed,
        })
    }

    /// Recompute address and keys of every pebble from `<|bos|>`, its cue and its span in a fresh
    /// context.
    pub fn rekey_all(&mut self) -> usize {
        let ids: Vec<u64> = self.store.pebbles.iter().map(|p| p.id).collect();
        for &id in &ids {
            let (cue, span) = {
                let p = self.store.get(id).unwrap();
                (p.cue.clone(), p.span.clone())
            };
            let (_, pass) = self.scratch_pass(&cue, &span);
            let (addr, keys) = self.model.port.pebble_keys(&pass.rho, span.len());
            let p = self.store.get_mut(id).unwrap();
            p.addr = addr;
            p.keys = keys;
        }
        self.store.touch();
        ids.len()
    }

    /// A pass over `span` in a fresh context holding `<|bos|>` and `cue`. Returns the scratch
    /// context's state before the span and the pass.
    pub(crate) fn scratch_pass(&mut self, cue: &[u16], span: &[u16]) -> (PosState, Pass) {
        let mut ctx = Context::new(&self.model.cfg);
        let mut last = PosState::default();
        let mut prefix = vec![self.tok.bos_id];
        prefix.extend(cue.iter().map(|&t| t as u32));
        run_tokens(
            &self.model,
            &mut ctx,
            &mut last,
            &mut self.sc,
            &mut self.adv,
            &prefix,
            None,
        );
        let before = last.clone();
        let toks: Vec<u32> = span.iter().map(|&t| t as u32).collect();
        let mut pass = Pass::default();
        run_tokens(
            &self.model,
            &mut ctx,
            &mut last,
            &mut self.sc,
            &mut self.adv,
            &toks,
            Some(&mut pass),
        );
        (before, pass)
    }

    /// Pin or unpin a pebble.
    pub fn pin(&mut self, id: u64, on: bool) -> Result<()> {
        let p = self
            .store
            .get_mut(id)
            .ok_or_else(|| Error::Input(format!("no pebble {id}")))?;
        if on {
            p.flags |= flags::PINNED;
        } else {
            p.flags &= !flags::PINNED;
        }
        Ok(())
    }

    /// Delete a pebble.
    pub fn forget(&mut self, id: u64) -> Result<()> {
        self.store
            .remove(id)
            .map(|_| ())
            .ok_or_else(|| Error::Input(format!("no pebble {id}")))
    }

    /// Pebbles matching a filter, in id order.
    pub fn pebbles(&self, filter: &PebbleFilter) -> Vec<&Pebble> {
        self.store
            .pebbles
            .iter()
            .filter(|p| filter.status.is_none_or(|s| p.status == s))
            .filter(|p| filter.origin.is_none_or(|o| p.origin == o))
            .filter(|p| !filter.live_only || p.is_live())
            .collect()
    }

    /// Text of a token sequence.
    pub fn detokenize_u16(&self, t: &[u16]) -> String {
        let ids: Vec<u32> = t.iter().map(|&x| x as u32).collect();
        self.tok.decode(&ids)
    }
}

/// Filter of [`Engine::pebbles`].
#[derive(Clone, Debug, Default)]
pub struct PebbleFilter {
    pub status: Option<Status>,
    pub origin: Option<Origin>,
    pub live_only: bool,
}

/// Run `toks` through `model`, keep `last` as the state of the last position, and fill `pass`.
pub(crate) fn run_tokens(
    model: &Model,
    ctx: &mut Context,
    last: &mut PosState,
    sc: &mut Scratch,
    adv: &mut Advanced,
    toks: &[u32],
    pass: Option<&mut Pass>,
) {
    let (d, v, dim) = (model.cfg.d, model.cfg.vocab_size, model.cfg.address_dim);
    let n = toks.len();
    if n == 0 {
        if let Some(p) = pass {
            *p = Pass::default();
        }
        return;
    }
    model.advance(ctx, toks, sc, adv);
    match pass {
        None => {
            let r = n - 1;
            last.fill(
                model,
                &adv.rho[r * d..(r + 1) * d],
                &adv.pooled[r * d..(r + 1) * d],
                &adv.logits[r * v..(r + 1) * v],
            );
        }
        Some(p) => {
            p.n = n;
            p.gold = toks.to_vec();
            p.rho.clear();
            p.a.clear();
            p.q.clear();
            p.probs.clear();
            p.pc_argmax.clear();
            p.rho.extend_from_slice(&last.rho);
            p.a.extend_from_slice(&last.a);
            p.q.extend_from_slice(&last.q);
            p.probs.extend_from_slice(&last.probs);
            p.pc_argmax.push(last.pc_argmax);
            for r in 0..n {
                last.fill(
                    model,
                    &adv.rho[r * d..(r + 1) * d],
                    &adv.pooled[r * d..(r + 1) * d],
                    &adv.logits[r * v..(r + 1) * v],
                );
                p.rho.extend_from_slice(&last.rho);
                p.a.extend_from_slice(&last.a);
                if r + 1 < n {
                    p.q.extend_from_slice(&last.q);
                    p.probs.extend_from_slice(&last.probs);
                    p.pc_argmax.push(last.pc_argmax);
                }
            }
            debug_assert_eq!(p.a.len(), (n + 1) * dim);
        }
    }
}

/// Build the read items of a read set.
pub(crate) fn items<'a>(store: &'a Store, set: &[Cand]) -> Vec<ReadItem<'a>> {
    set.iter()
        .map(|&(i, s)| {
            let p = &store.pebbles[i];
            ReadItem {
                id: p.id,
                addr_score: s,
                span: &p.span,
                keys: &p.keys,
            }
        })
        .collect()
}

/// The read at one position against the live store.
pub(crate) fn read_position(
    store: &mut Store,
    cfg: &ModelConfig,
    gates: &Gates,
    a: &[f32],
    q: &[f32],
    buf: &mut Vec<f32>,
) -> PositionRead {
    let cand = conflict::select(store, a, cfg.top_k, gates.tau_open, buf);
    read_from_cand(store, cfg, gates, &cand, q)
}

/// The read at one position from its candidates `cand_t`.
pub(crate) fn read_from_cand(
    store: &Store,
    cfg: &ModelConfig,
    gates: &Gates,
    cand: &[Cand],
    q: &[f32],
) -> PositionRead {
    if cand.is_empty() {
        return PositionRead {
            mix: Mix {
                alpha0: 1.0,
                alpha: Vec::new(),
                mass: 0.0,
            },
            ..Default::default()
        };
    }
    let (set, shadows) = conflict::resolve(store, gates, cand);
    let its = items(store, &set);
    let scores = Scores::compute(q, &its, cfg.tau, cfg.lambda);
    let mix = Mix::compute(&scores, cfg.sentinel_bias, None);
    PositionRead {
        items: set,
        shadows,
        scores,
        mix,
    }
}

/// `log p^o(gold)` and the leave-one-out `log p^{o,−i}(gold)` of each item, plus each item's
/// mass, for a read set given as candidates.
pub(crate) fn read_logs(
    store: &Store,
    cfg: &ModelConfig,
    set: &[Cand],
    q: &[f32],
    pc_gold: f32,
    gold: u32,
) -> (f32, Vec<f32>, Vec<f32>, f32) {
    if set.is_empty() {
        return (log_p(pc_gold), Vec::new(), Vec::new(), 0.0);
    }
    let its = items(store, set);
    let sc = Scores::compute(q, &its, cfg.tau, cfg.lambda);
    let mix = Mix::compute(&sc, cfg.sentinel_bias, None);
    let lpo = log_p(mix.prob(&sc, pc_gold, gold));
    let loo = (0..set.len())
        .map(|i| {
            let m = Mix::compute(&sc, cfg.sentinel_bias, Some(i));
            log_p(m.prob(&sc, pc_gold, gold))
        })
        .collect();
    (lpo, loo, mix.item_mass(&sc), mix.mass)
}
