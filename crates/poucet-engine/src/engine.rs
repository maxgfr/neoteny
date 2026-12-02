//! The engine: a loaded base, its store and the running context, with the operations of the
//! JavaScript API (SPEC §9.4).

use poucet_core::ops::{argmax, softmax};
use poucet_core::sampler::{sample_tempered, Rng};
use poucet_gguf::Gguf;

use crate::config::{flags, Gates, HabitSpec, ModelConfig, Origin, Status};
use crate::conflict::{self, Cand, Shadow};
use crate::external::{plan_append, External, PlannedSegment, Segment, SegmentKind};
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
    /// The backbone runs elsewhere and its outputs are queued here ([`crate::external`]).
    pub ext: Option<External>,
    /// Contexts kept by [`Engine::context_save`].
    pub(crate) saved: Vec<Option<(Context, PosState)>>,
    /// Decoder and text of the current generation ([`Engine::gen_begin`]).
    pub(crate) gen: GenState,
}

/// State of a step-wise generation: the incremental decoder and the text so far.
#[derive(Clone, Debug, Default)]
pub struct GenState {
    pub(crate) dec: StreamDecoder,
    pub text: String,
    pub tokens: usize,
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

    /// Load a base GGUF for an external backbone ([`crate::external`]): tokenizer, port, gates and
    /// the base hash, without the backbone weights. The context starts empty; call
    /// [`Engine::reset_context`] with its segment queued before anything else.
    pub fn load_port(base: &[u8]) -> Result<Self> {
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
        let model = Model::port_only_from_gguf(&g, cfg)?;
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
        let mut e = Engine::assemble(
            model,
            tok,
            gates,
            habit_spec,
            sha,
            Some(External::default()),
        );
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
        Engine::assemble(model, tok, gates, habit_spec, base_sha256, None)
    }

    /// [`Engine::from_parts`], with an external backbone when `ext` is `Some` (the context then
    /// starts empty instead of holding `<|bos|>`).
    pub fn assemble(
        model: Model,
        tok: Tokenizer,
        gates: Gates,
        habit_spec: HabitSpec,
        base_sha256: [u8; 32],
        ext: Option<External>,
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
            ext,
            saved: Vec::new(),
            gen: GenState::default(),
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
        if e.ext.is_none() {
            e.reset_context();
        }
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
            self.ext.as_mut(),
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
            self.ext.as_mut(),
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
            self.ext.as_mut(),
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

    /// Open-book distribution of the next token with the read set restricted to the live pebbles
    /// `ids` (chosen outside the engine, issue #38; see [`conflict::select_among`]); the conflict
    /// rule applies as usual.
    pub fn open_probs_in(&mut self, ids: &[u64]) -> (Vec<f32>, PositionRead) {
        let (a, q) = (self.last.a.clone(), self.last.q.clone());
        let cand = conflict::select_among(
            &mut self.store,
            &a,
            self.model.cfg.top_k,
            ids,
            &mut self.buf,
        );
        let read = read_from_cand(&self.store, &self.model.cfg, &self.gates, &cand, &q);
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
        self.gen_begin();
        let mut stopped = "max_tokens";
        while self.gen.tokens < opts.max_tokens {
            let trace = self.gen_next(opts.memory, opts.temperature);
            let id = trace.id;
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
            let text = &self.gen.text;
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
            tokens: self.gen.tokens,
            text: self.gen.text.clone(),
            stopped,
        }
    }

    /// Start a step-wise generation: reset the decoder and the text.
    pub fn gen_begin(&mut self) {
        self.gen = GenState::default();
    }

    /// The text generated since [`Engine::gen_begin`].
    pub fn gen_text(&self) -> &str {
        &self.gen.text
    }

    /// Pick the next token from the state of the last position (open book when `memory`), with
    /// its provenance. Does not append it: call [`Engine::append`] with its id to continue
    /// (unless it is `eos`). Never updates the ledger.
    pub fn gen_next(&mut self, memory: bool, temperature: f32) -> TokenTrace {
        self.gen_next_in(memory, temperature, None)
    }

    /// [`Engine::gen_next`] with, when `read_set` is given, the open-book read restricted to those
    /// live pebbles (chosen outside the engine, issue #38; [`Engine::open_probs_in`]).
    pub fn gen_next_in(
        &mut self,
        memory: bool,
        temperature: f32,
        read_set: Option<&[u64]>,
    ) -> TokenTrace {
        let mut scratch = Vec::new();
        let mut conf_buf = Vec::new();
        let (dist, read) = if memory {
            match read_set {
                Some(ids) => self.open_probs_in(ids),
                None => self.open_probs(),
            }
        } else {
            (self.last.probs.clone(), PositionRead::default())
        };
        let id = sample_tempered(&dist, temperature, &mut self.rng, &mut scratch) as u32;
        let p_closed = self.last.probs[id as usize];
        let p_open = dist[id as usize];
        let conf = confidence(
            &self.last.logits,
            self.gates.need_temperature,
            &mut conf_buf,
        );
        let mass = if memory { read.mix.mass } else { 0.0 };
        let masses = read.mix.item_mass(&read.scores);
        let sources = read
            .items
            .iter()
            .zip(&masses)
            .map(|(c, &m)| (self.store.pebbles[c.0].id, m))
            .collect();
        let piece = self.gen.dec.push(&self.tok, id);
        self.gen.text.push_str(&piece);
        self.gen.tokens += 1;
        TokenTrace {
            id,
            text: piece,
            p_open,
            p_closed,
            memory_mass: mass,
            readout: readout(mass, conf, &self.gates),
            sources,
        }
    }

    /// Keep a copy of the running context (tokens, caches, last state); returns its slot.
    pub fn context_save(&mut self) -> usize {
        let item = Some((self.ctx.clone(), self.last.clone()));
        if let Some(i) = self.saved.iter().position(Option::is_none) {
            self.saved[i] = item;
            i
        } else {
            self.saved.push(item);
            self.saved.len() - 1
        }
    }

    /// Make a saved context the running one again (the slot keeps its copy).
    pub fn context_restore(&mut self, slot: usize) -> Result<()> {
        let (ctx, last) = self
            .saved
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Input(format!("no saved context {slot}")))?
            .clone();
        self.ctx = ctx;
        self.last = last;
        Ok(())
    }

    /// Free a saved context.
    pub fn context_drop(&mut self, slot: usize) {
        if let Some(x) = self.saved.get_mut(slot) {
            *x = None;
        }
    }

    /// Replace the gate constants (for example by the values derived after gestation, which the
    /// base file of a gestation does not carry).
    pub fn set_gates(&mut self, g: Gates) {
        self.gates = g;
    }

    // ------------------------------------------------------------ external backbone

    /// Queue the backbone outputs of one forward call (external mode).
    pub fn push_segment(&mut self, seg: Segment) -> Result<()> {
        let ext = self
            .ext
            .as_mut()
            .ok_or_else(|| Error::Input("this engine runs its own backbone".into()))?;
        ext.queue.push_back(seg);
        Ok(())
    }

    /// Drop every queued segment and the recorded error.
    pub fn clear_segments(&mut self) {
        if let Some(x) = self.ext.as_mut() {
            x.queue.clear();
            x.error = None;
        }
    }

    /// Segments that appending `toks` to the running context needs.
    pub fn plan_append(&self, toks: &[u32]) -> Vec<PlannedSegment> {
        plan_append(&self.ctx.tokens, self.ctx.cap, toks)
    }

    /// Segments of [`Engine::reset_context`]: `<|bos|>` in a fresh context.
    pub fn plan_reset(&self) -> Vec<PlannedSegment> {
        vec![PlannedSegment {
            kind: SegmentKind::Rows,
            fresh: true,
            tokens: vec![self.tok.bos_id],
        }]
    }

    /// The two segments of a pass over `span` in a fresh context holding `<|bos|>` and `cue`.
    pub(crate) fn plan_scratch(&self, cue: &[u16], span: &[u16]) -> Vec<PlannedSegment> {
        let mut prefix = vec![self.tok.bos_id];
        prefix.extend(cue.iter().map(|&t| t as u32));
        vec![
            PlannedSegment {
                kind: SegmentKind::Rows,
                fresh: true,
                tokens: prefix,
            },
            PlannedSegment {
                kind: SegmentKind::Rows,
                fresh: false,
                tokens: span.iter().map(|&t| t as u32).collect(),
            },
        ]
    }

    /// Segments of [`Engine::teach`] (`cue` and `text` already NFC-normalised).
    pub fn plan_teach(&self, cue: &str, text: &str) -> Vec<PlannedSegment> {
        let (cue16, span16) = self.teach_tokens(cue, text);
        if span16.is_empty() {
            return Vec::new();
        }
        self.plan_scratch(&cue16, &span16)
    }

    /// Segments of [`Engine::restore`]: none when the store was keyed on this base, otherwise the
    /// re-keying pass of every pebble.
    pub fn plan_restore(&self, bytes: &[u8]) -> Result<Vec<PlannedSegment>> {
        let store = state::read(bytes, self.model.cfg.address_dim)?;
        if store.base_sha256 == self.base_sha256 {
            return Ok(Vec::new());
        }
        Ok(store
            .pebbles
            .iter()
            .flat_map(|p| self.plan_scratch(&p.cue, &p.span))
            .collect())
    }

    /// The event chunks [`Engine::feed`] would process (text already NFC-normalised).
    pub fn plan_feed(&self, text: &str) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for piece in crate::day::split_events(text) {
            let toks = self.tok.encode(piece);
            for chunk in toks.chunks(self.model.cfg.max_span) {
                out.push(chunk.to_vec());
            }
        }
        out
    }

    /// In external mode, check that the queue holds exactly `plan` (an error leaves the queue
    /// empty and nothing changed). Native engines accept any plan.
    pub fn check_plan(&mut self, plan: &[PlannedSegment]) -> Result<()> {
        let (d, v) = (self.model.cfg.d, self.model.cfg.vocab_size);
        let Some(ext) = self.ext.as_mut() else {
            return Ok(());
        };
        let r = ext.matches(plan, d, v);
        if let Err(m) = r {
            ext.queue.clear();
            ext.error = None;
            return Err(Error::Input(m));
        }
        Ok(())
    }

    /// In external mode, the error recorded while consuming segments, if any (and reset it).
    pub fn take_backbone_error(&mut self) -> Option<String> {
        self.ext.as_mut().and_then(|x| x.error.take())
    }

    /// Whether the context holds at least `<|bos|>`.
    pub fn context_ready(&self) -> bool {
        !self.ctx.is_empty()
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
            self.ext.as_mut(),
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
            self.ext.as_mut(),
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tokens(
    model: &Model,
    ext: Option<&mut External>,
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
    match ext {
        None => model.advance(ctx, toks, sc, adv),
        Some(x) => x.advance(model, ctx, toks, adv),
    }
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
