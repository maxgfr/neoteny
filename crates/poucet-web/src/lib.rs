//! `poucet-web`: the JavaScript API of the Poucet engine (SPEC §9.4).
//!
//! ```js
//! import init, { Poucet } from "./pkg/poucet_web.js";
//! await init();
//! const p = Poucet.load(baseBytes, habitBytes);           // habit optional
//! p.setClock(Date.now() / 1000);
//! const report = p.restore(storeBytes);                   // re-keys if the base hash differs
//! const events = p.feed("Some text. More text.\n", { origin: "world", learn: true });
//! const gen = p.generate("A question?", { maxTokens: 16, temperature: 0, memory: true },
//!                        (t) => { console.log(t.text, t.readout, t.sources); return true; });
//! const id = p.teach("cue", "a fact to remember", "user");  // bigint
//! const bytes = p.snapshot();                              // store.pbs
//! ```
//!
//! The page loads `poucet_web_bg.wasm`, the SIMD128 build, the only one under the parity
//! guarantee (gate P7, Amendment 6). `scripts/build_wasm.sh --with-relaxed` also writes
//! `poucet_web_relaxed_bg.wasm` (relaxed SIMD, same glue), an opt-in outside that guarantee that
//! the page never picks by default; `relaxedSimd()` tells which module is running.
//!
//! Every text goes through `String.prototype.normalize("NFC")` before tokenisation (the NFC
//! normaliser of SPEC §3.4). `onToken` returns `false` to stop the generation. Pebble ids are
//! `bigint`s. Errors are thrown as `Error`s.

use js_sys::{Array, BigInt, Function, Object, Reflect};
use wasm_bindgen::prelude::*;

use poucet_engine::bench::{self, BenchOptions};
use poucet_engine::config::{flags, Origin, Status};
use poucet_engine::{
    Engine, EventReport, GenOptions, PebbleFilter, PlannedSegment, Segment, SegmentKind, TokenTrace,
};

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// NFC normalisation through the host's `String.prototype.normalize`.
fn nfc(text: &str) -> String {
    #[cfg(target_arch = "wasm32")]
    {
        String::from(js_sys::JsString::from(text).normalize("NFC"))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        text.to_string()
    }
}

fn set(o: &Object, k: &str, v: impl Into<JsValue>) {
    Reflect::set(o, &JsValue::from_str(k), &v.into()).expect("set on a plain object");
}

fn big(id: u64) -> JsValue {
    BigInt::from(id).into()
}

fn bigs(ids: &[u64]) -> Array {
    ids.iter().map(|&i| big(i)).collect()
}

fn get(o: &JsValue, k: &str) -> Option<JsValue> {
    if o.is_undefined() || o.is_null() {
        return None;
    }
    Reflect::get(o, &JsValue::from_str(k))
        .ok()
        .filter(|v| !v.is_undefined() && !v.is_null())
}

fn get_f64(o: &JsValue, k: &str) -> Option<f64> {
    get(o, k).and_then(|v| v.as_f64())
}

fn get_str(o: &JsValue, k: &str) -> Option<String> {
    get(o, k).and_then(|v| v.as_string())
}

fn get_bool(o: &JsValue, k: &str) -> Option<bool> {
    get(o, k).and_then(|v| v.as_bool())
}

/// Pebble ids given by the page (strings, numbers or bigints).
fn ids_of(v: &JsValue) -> Result<Vec<u64>, JsError> {
    if !Array::is_array(v) {
        return Err(JsError::new("readSet is an array of pebble ids"));
    }
    Array::from(v)
        .iter()
        .map(|x| {
            let s = if x.is_bigint() {
                x.unchecked_into::<BigInt>()
                    .to_string(10)
                    .ok()
                    .map(String::from)
            } else if let Some(f) = x.as_f64() {
                Some(format!("{f}"))
            } else {
                x.as_string()
            };
            s.and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| JsError::new("a pebble id is a non-negative integer"))
        })
        .collect()
}

fn event_obj(r: &EventReport) -> Object {
    let o = Object::new();
    set(&o, "tokens", r.tokens as f64);
    set(&o, "origin", r.origin.name());
    set(&o, "learn", r.learn);
    set(&o, "surprise", r.surprise as f64);
    set(&o, "need", r.need as f64);
    if let Some(q) = r.threshold {
        set(&o, "threshold", q as f64);
    }
    if let Some(w) = r.wrote {
        set(&o, "wrote", big(w));
    }
    let credited: Array = r
        .credited
        .iter()
        .map(|c| {
            let x = Object::new();
            set(&x, "pebble", big(c.pebble));
            set(&x, "relief", c.relief as f64);
            set(&x, "distinct", c.distinct);
            set(&x, "shadow", c.shadow);
            JsValue::from(x)
        })
        .collect();
    set(&o, "credited", credited);
    if let Some(id) = r.reinstated {
        set(&o, "reinstated", big(id));
    }
    set(&o, "erased", bigs(&r.erased));
    set(&o, "toReserve", bigs(&r.to_reserve));
    set(&o, "superseded", bigs(&r.superseded));
    o
}

fn trace_obj(t: &TokenTrace) -> Object {
    let o = Object::new();
    set(&o, "id", t.id as f64);
    set(&o, "text", t.text.as_str());
    set(&o, "pOpen", t.p_open as f64);
    set(&o, "pClosed", t.p_closed as f64);
    set(&o, "memoryMass", t.memory_mass as f64);
    set(&o, "readout", t.readout.name());
    let sources: Array = t
        .sources
        .iter()
        .map(|&(id, m)| {
            let s = Object::new();
            set(&s, "pebble", big(id));
            set(&s, "mass", m as f64);
            JsValue::from(s)
        })
        .collect();
    set(&o, "sources", sources);
    o
}

fn origin(s: &str) -> Result<Origin, JsError> {
    Origin::parse(s).map_err(err)
}

fn plan_arr(plan: &[PlannedSegment]) -> Array {
    plan.iter()
        .map(|p| {
            let o = Object::new();
            set(
                &o,
                "kind",
                match p.kind {
                    SegmentKind::Rows => "rows",
                    SegmentKind::Shift => "shift",
                },
            );
            set(&o, "fresh", p.fresh);
            set(&o, "tokens", js_sys::Uint32Array::from(p.tokens.as_slice()));
            JsValue::from(o)
        })
        .collect()
}

/// The engine, owned by the page's Worker.
#[wasm_bindgen]
pub struct Poucet {
    e: Engine,
}

#[wasm_bindgen]
impl Poucet {
    /// Load a base GGUF and, optionally, the current habit file.
    pub fn load(base: &[u8], habit: Option<Box<[u8]>>) -> Result<Poucet, JsError> {
        let mut e = Engine::load(base).map_err(err)?;
        if let Some(h) = habit {
            e.apply_habit(&h).map_err(err)?;
        }
        Ok(Poucet { e })
    }

    /// Load a base GGUF for an external backbone (webslm): tokenizer, port, gates and base hash,
    /// without the backbone weights. Every operation that runs the backbone then consumes the
    /// segments pushed with `pushSegment`, which must follow the plan the matching `plan*` method
    /// returns (checked before anything changes). Call `planReset`/`resetContext` first.
    #[wasm_bindgen(js_name = loadPort)]
    pub fn load_port(base: &[u8]) -> Result<Poucet, JsError> {
        Ok(Poucet {
            e: Engine::load_port(base).map_err(err)?,
        })
    }

    /// Whether the backbone runs outside this module.
    pub fn external(&self) -> bool {
        self.e.ext.is_some()
    }

    /// Replace some gate constants: `{ tauOpen, tauSame, epsilon, jaccardMax, writePercentile,
    /// returnsRequired, reliefCap, massFloor, conflictEnabled, liveCap, reserveCap,
    /// needTemperature, thetaMemory, thetaHabit }`; absent keys keep their value.
    #[wasm_bindgen(js_name = setGates)]
    pub fn set_gates(&mut self, g: JsValue) {
        let mut x = self.e.gates.clone();
        let f = |k: &str, v: &mut f32| {
            if let Some(n) = get_f64(&g, k) {
                *v = n as f32;
            }
        };
        f("tauOpen", &mut x.tau_open);
        f("tauSame", &mut x.tau_same);
        f("epsilon", &mut x.epsilon);
        f("jaccardMax", &mut x.jaccard_max);
        f("writePercentile", &mut x.write_percentile);
        f("reliefCap", &mut x.relief_cap);
        f("massFloor", &mut x.mass_floor);
        f("needTemperature", &mut x.need_temperature);
        f("thetaMemory", &mut x.theta_memory);
        f("thetaHabit", &mut x.theta_habit);
        if let Some(n) = get_f64(&g, "returnsRequired") {
            x.returns_required = n as u32;
        }
        if let Some(n) = get_f64(&g, "liveCap") {
            x.live_cap = n.max(1.0) as usize;
        }
        if let Some(n) = get_f64(&g, "reserveCap") {
            x.reserve_cap = n.max(1.0) as usize;
        }
        if let Some(b) = get_bool(&g, "conflictEnabled") {
            x.conflict_enabled = b;
        }
        self.e.set_gates(x);
    }

    /// Tokens of the running context.
    #[wasm_bindgen(js_name = contextTokens)]
    pub fn context_tokens(&self) -> Vec<u32> {
        self.e.context_tokens().to_vec()
    }

    /// Segments of `resetContext` (external mode): `[{ kind, fresh, tokens }]`.
    #[wasm_bindgen(js_name = planReset)]
    pub fn plan_reset(&self) -> Array {
        plan_arr(&self.e.plan_reset())
    }

    /// Segments of `appendTokens(ids)` on the running context (shifts included).
    #[wasm_bindgen(js_name = planAppend)]
    pub fn plan_append(&self, ids: &[u32]) -> Array {
        plan_arr(&self.e.plan_append(ids))
    }

    /// The event chunks (token ids, ≤ 32 each) that `feed(text)` processes, in order; feed them
    /// one by one with `feedEvent`.
    #[wasm_bindgen(js_name = planFeed)]
    pub fn plan_feed(&self, text: &str) -> Array {
        self.e
            .plan_feed(&nfc(text))
            .iter()
            .map(|c| JsValue::from(js_sys::Uint32Array::from(c.as_slice())))
            .collect()
    }

    /// Segments of `teach(cue, text, …)`.
    #[wasm_bindgen(js_name = planTeach)]
    pub fn plan_teach(&self, cue: &str, text: &str) -> Array {
        plan_arr(&self.e.plan_teach(&nfc(cue), &nfc(text)))
    }

    /// Segments of `restore(state)`: empty when the store was keyed on this base.
    #[wasm_bindgen(js_name = planRestore)]
    pub fn plan_restore(&self, state: &[u8]) -> Result<Array, JsError> {
        Ok(plan_arr(&self.e.plan_restore(state).map_err(err)?))
    }

    /// Segments of `parityDump(…, tokens, stream)`: the sequences' logits and reads, then the
    /// stream in the running context.
    #[wasm_bindgen(js_name = planParity)]
    pub fn plan_parity(
        &self,
        tokens: Option<String>,
        stream: Option<String>,
    ) -> Result<Array, JsError> {
        let mut plan = Vec::new();
        if let Some(t) = &tokens {
            let seqs = poucet_engine::parity::parse_sequences(t).map_err(err)?;
            let reads = !self.e.store.pebbles.is_empty();
            plan.extend(poucet_engine::parity::plan_sequences(
                self.e.cfg().context_length,
                &seqs,
                reads,
            ));
        }
        if let Some(t) = &stream {
            let events = poucet_engine::parity::parse_stream(t).map_err(err)?;
            plan.extend(poucet_engine::parity::plan_stream(&self.e, &events));
        }
        Ok(plan_arr(&plan))
    }

    /// Queue the backbone outputs of one planned segment: its tokens, the residual stream after
    /// the reader blocks (`[n][d]`, `hidden_states[n_reader]`) and, for a `rows` segment, the
    /// closed-book logits (`[n][V]`).
    #[wasm_bindgen(js_name = pushSegment)]
    pub fn push_segment(
        &mut self,
        tokens: Vec<u32>,
        hidden: Vec<f32>,
        logits: Option<Vec<f32>>,
    ) -> Result<(), JsError> {
        self.e
            .push_segment(Segment {
                tokens,
                hidden,
                logits: logits.unwrap_or_default(),
            })
            .map_err(err)
    }

    /// Drop the queued segments.
    #[wasm_bindgen(js_name = clearSegments)]
    pub fn clear_segments(&mut self) {
        self.e.clear_segments();
    }

    /// Append tokens to the running context without reading the store or touching the ledger
    /// (a prompt, or a generated token).
    #[wasm_bindgen(js_name = appendTokens)]
    pub fn append_tokens(&mut self, ids: &[u32]) -> Result<(), JsError> {
        let plan = self.e.plan_append(ids);
        self.guard(plan, true, |e| {
            e.append(ids);
            Ok(())
        })
    }

    /// One event of the day (a chunk returned by `planFeed`). `opts = { origin, learn, write }`;
    /// `write: true` writes the event as a pebble whatever its surprise when it learns (the demo's
    /// chat mode, issue #38).
    #[wasm_bindgen(js_name = feedEvent)]
    pub fn feed_event(&mut self, ids: &[u32], opts: JsValue) -> Result<Object, JsError> {
        let o = origin(&get_str(&opts, "origin").unwrap_or_else(|| "world".into()))?;
        let learn = get_bool(&opts, "learn").unwrap_or(true);
        let write = get_bool(&opts, "write").unwrap_or(false);
        if ids.is_empty() || ids.len() > self.e.cfg().max_span {
            return Err(JsError::new("an event holds 1 to max_span tokens"));
        }
        if o == Origin::SelfGen && learn {
            return Err(JsError::new(
                "text generated by Poucet itself never earns or writes",
            ));
        }
        let plan = self.e.plan_append(ids);
        let r = self.guard(plan, true, |e| Ok(e.event_with(ids, o, learn, write)))?;
        Ok(event_obj(&r))
    }

    /// Start a step-wise generation (the prompt is appended with `appendTokens`).
    #[wasm_bindgen(js_name = genBegin)]
    pub fn gen_begin(&mut self) {
        self.e.gen_begin();
    }

    /// The next token from the last position: `{ ...TokenTrace, eos }`. Not appended: call
    /// `appendTokens([id])` to continue. `opts = { memory, temperature, readSet? }`; `readSet`
    /// (pebble ids) restricts the open-book read to those live pebbles, without τ_open (the
    /// demo's address by meaning, issue #38).
    #[wasm_bindgen(js_name = genNext)]
    pub fn gen_next(&mut self, opts: JsValue) -> Result<Object, JsError> {
        if !self.e.context_ready() {
            return Err(JsError::new(
                "the context is empty: call resetContext first",
            ));
        }
        let memory = get_bool(&opts, "memory").unwrap_or(true);
        let temperature = get_f64(&opts, "temperature").unwrap_or(0.0) as f32;
        let read_set = get(&opts, "readSet").map(|v| ids_of(&v)).transpose()?;
        let t = self.e.gen_next_in(memory, temperature, read_set.as_deref());
        let o = trace_obj(&t);
        set(&o, "eos", t.id == self.e.tok.eos_id);
        Ok(o)
    }

    /// Text generated since `genBegin`.
    #[wasm_bindgen(js_name = genText)]
    pub fn gen_text(&self) -> String {
        self.e.gen_text().to_string()
    }

    /// Keep a copy of the running context; returns its slot.
    #[wasm_bindgen(js_name = contextSave)]
    pub fn context_save(&mut self) -> u32 {
        self.e.context_save() as u32
    }

    /// Make a saved context the running one again.
    #[wasm_bindgen(js_name = contextRestore)]
    pub fn context_restore(&mut self, slot: u32) -> Result<(), JsError> {
        self.e.context_restore(slot as usize).map_err(err)
    }

    #[wasm_bindgen(js_name = contextDrop)]
    pub fn context_drop(&mut self, slot: u32) {
        self.e.context_drop(slot as usize);
    }

    /// The parity dump of SPEC §10 on this engine (state, habit and gates as they are), from the
    /// same code as the free function `parityDump`. In external mode push the segments of
    /// `planParity(tokens, stream)` first.
    #[wasm_bindgen(js_name = parityDump)]
    pub fn parity_dump_self(
        &mut self,
        strings: Option<String>,
        tokens: Option<String>,
        stream: Option<String>,
    ) -> Result<Object, JsError> {
        let inputs = poucet_engine::parity::DumpInputs {
            strings,
            tokens,
            stream,
            force: None,
        };
        let files = poucet_engine::parity::dump(&mut self.e, &inputs).map_err(err)?;
        if let Some(m) = self.e.take_backbone_error() {
            return Err(JsError::new(&format!("backbone segments: {m}")));
        }
        let o = Object::new();
        for (name, bytes) in files {
            set(&o, &name, js_sys::Uint8Array::from(bytes.as_slice()));
        }
        Ok(o)
    }

    /// Sizes, hashes and gate constants.
    pub fn info(&self) -> Object {
        let e = &self.e;
        let c = e.cfg();
        let g = &e.gates;
        let o = Object::new();
        set(&o, "name", e.info.name.as_str());
        set(&o, "version", e.info.version.as_str());
        set(&o, "baseSha256", e.base_sha256_hex());
        set(&o, "params", e.model.n_params() as f64);
        set(&o, "fileBytes", e.info.file_bytes as f64);
        set(&o, "vocabSize", c.vocab_size as f64);
        set(&o, "contextLength", c.context_length as f64);
        set(&o, "embeddingLength", c.d as f64);
        set(&o, "blocks", c.block_count as f64);
        set(&o, "readerBlocks", c.reader_block_count as f64);
        set(&o, "heads", c.heads as f64);
        set(&o, "tau", c.tau as f64);
        set(&o, "lambda", c.lambda as f64);
        set(&o, "sentinelBias", c.sentinel_bias as f64);
        set(&o, "prereg", e.info.prereg_sha256.as_str());
        set(&o, "commit", e.info.commit.as_str());
        set(&o, "external", e.ext.is_some());
        let gates = Object::new();
        set(&gates, "tauOpen", g.tau_open as f64);
        set(&gates, "tauSame", g.tau_same as f64);
        set(&gates, "epsilon", g.epsilon as f64);
        set(&gates, "jaccardMax", g.jaccard_max as f64);
        set(&gates, "writePercentile", g.write_percentile as f64);
        set(&gates, "returnsRequired", g.returns_required as f64);
        set(&gates, "massFloor", g.mass_floor as f64);
        set(&gates, "conflictEnabled", g.conflict_enabled);
        set(&gates, "liveCap", g.live_cap as f64);
        set(&gates, "reserveCap", g.reserve_cap as f64);
        set(&gates, "thetaMemory", g.theta_memory as f64);
        set(&gates, "thetaHabit", g.theta_habit as f64);
        set(&gates, "needTemperature", g.need_temperature as f64);
        set(&o, "gates", gates);
        if let Some((night, sha)) = &e.habit {
            set(&o, "habitNight", *night as f64);
            set(&o, "habitSha256", poucet_engine::hash::hex(sha));
        }
        set(&o, "livePebbles", e.store.n_live() as f64);
        set(&o, "reservePebbles", e.store.n_reserve() as f64);
        set(&o, "day", e.store.day as f64);
        o
    }

    /// Token ids of a text (NFC-normalised first).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.e.tok.encode(&nfc(text))
    }

    pub fn detokenize(&self, ids: &[u32]) -> String {
        self.e.tok.decode(ids)
    }

    /// Replace the store with `store.pbs` bytes; re-keys it when its base hash differs.
    pub fn restore(&mut self, state: &[u8]) -> Result<Object, JsError> {
        let plan = if self.e.ext.is_some() {
            self.e.plan_restore(state).map_err(err)?
        } else {
            Vec::new()
        };
        let r = self.guard(plan, false, |e| e.restore(state))?;
        let o = Object::new();
        set(&o, "pebbles", r.pebbles as f64);
        set(&o, "live", r.live as f64);
        set(&o, "reserve", r.reserve as f64);
        set(&o, "baseMatch", r.base_match);
        set(&o, "rekeyed", r.rekeyed as f64);
        Ok(o)
    }

    /// `store.pbs` bytes.
    pub fn snapshot(&self) -> Vec<u8> {
        self.e.snapshot()
    }

    /// Fill the write-gate ring of a fresh store with prior surprise values (issue #33): the
    /// threshold of the first events then comes from them instead of from nothing. Returns
    /// `false`, and changes nothing, when the ring already holds values.
    #[wasm_bindgen(js_name = seedRing)]
    pub fn seed_ring(&mut self, prior: &[f32]) -> bool {
        self.e.store.seed_ring(prior)
    }

    /// SHA-256 of the snapshot, hexadecimal.
    #[wasm_bindgen(js_name = stateHash)]
    pub fn state_hash(&self) -> String {
        self.e.state_hash()
    }

    /// Inject the clock (unix seconds).
    #[wasm_bindgen(js_name = setClock)]
    pub fn set_clock(&mut self, unix_seconds: f64) {
        self.e.set_clock(unix_seconds.max(0.0) as u64);
    }

    /// Empty the context and put `<|bos|>` in it (external mode: push the `planReset` segment).
    #[wasm_bindgen(js_name = resetContext)]
    pub fn reset_context(&mut self) -> Result<(), JsError> {
        let plan = self.e.plan_reset();
        self.guard(plan, false, |e| {
            e.reset_context();
            Ok(())
        })
    }

    /// Feed text as events. `opts = { origin: "world"|"user"|"parent", learn: boolean }`.
    pub fn feed(&mut self, text: &str, opts: JsValue) -> Result<Array, JsError> {
        let o = origin(&get_str(&opts, "origin").unwrap_or_else(|| "world".into()))?;
        let learn = get_bool(&opts, "learn").unwrap_or(true);
        let text = nfc(text);
        let plan = if self.e.ext.is_some() {
            let mut ctx = self.e.context_tokens().to_vec();
            let cap = self.e.cfg().context_length;
            let mut plan = Vec::new();
            for chunk in self.e.plan_feed(&text) {
                let p = poucet_engine::external::plan_append(&ctx, cap, &chunk);
                for x in &p {
                    match x.kind {
                        SegmentKind::Shift => ctx = x.tokens.clone(),
                        SegmentKind::Rows => ctx.extend_from_slice(&x.tokens),
                    }
                }
                plan.extend(p);
            }
            plan
        } else {
            Vec::new()
        };
        let reps = self.guard(plan, true, |e| e.feed(&text, o, learn))?;
        Ok(reps.iter().map(|r| JsValue::from(event_obj(r))).collect())
    }

    /// Generate. `opts = { maxTokens, temperature, stop?: string[], memory }`; `onToken(trace)`
    /// returns `false` to stop. Never updates the ledger.
    pub fn generate(
        &mut self,
        prompt: &str,
        opts: JsValue,
        on_token: &Function,
    ) -> Result<Object, JsError> {
        if self.e.ext.is_some() {
            return Err(JsError::new(
                "generate runs the backbone in a loop: with an external backbone use genBegin, \
                 genNext and appendTokens",
            ));
        }
        let stop = get(&opts, "stop")
            .map(|v| {
                Array::from(&v)
                    .iter()
                    .filter_map(|s| s.as_string())
                    .collect()
            })
            .unwrap_or_default();
        let g = GenOptions {
            max_tokens: get_f64(&opts, "maxTokens").unwrap_or(32.0).max(0.0) as usize,
            temperature: get_f64(&opts, "temperature").unwrap_or(0.0) as f32,
            stop,
            memory: get_bool(&opts, "memory").unwrap_or(true),
        };
        let mut failure: Option<JsValue> = None;
        let rep = self.e.generate(&nfc(prompt), &g, &mut |t| match on_token
            .call1(&JsValue::NULL, &trace_obj(t).into())
        {
            Ok(v) => !(v.as_bool() == Some(false)),
            Err(e) => {
                failure = Some(e);
                false
            }
        });
        if let Some(e) = failure {
            return Err(JsError::new(&format!("onToken threw: {e:?}")));
        }
        let o = Object::new();
        set(&o, "tokens", rep.tokens as f64);
        set(&o, "text", rep.text.as_str());
        set(&o, "stopped", rep.stopped);
        Ok(o)
    }

    /// Explicit write; returns the pebble id.
    pub fn teach(&mut self, cue: &str, text: &str, origin_name: &str) -> Result<u64, JsError> {
        let o = origin(origin_name)?;
        let (cue, text) = (nfc(cue), nfc(text));
        let plan = if self.e.ext.is_some() {
            self.e.plan_teach(&cue, &text)
        } else {
            Vec::new()
        };
        self.guard(plan, false, |e| e.teach(&cue, &text, o))
    }

    /// The ledger for the UI. `filter = { status?, origin?, liveOnly? }`.
    pub fn pebbles(&self, filter: JsValue) -> Result<Array, JsError> {
        let status = match get_str(&filter, "status").as_deref() {
            None => None,
            Some("quarantine") => Some(Status::Quarantine),
            Some("earned") => Some(Status::Earned),
            Some("reserve") => Some(Status::Reserve),
            Some("retired") => Some(Status::Retired),
            Some(s) => return Err(JsError::new(&format!("unknown status {s:?}"))),
        };
        let f = PebbleFilter {
            status,
            origin: get_str(&filter, "origin").map(|s| origin(&s)).transpose()?,
            live_only: get_bool(&filter, "liveOnly").unwrap_or(false),
        };
        let e = &self.e;
        Ok(e.pebbles(&f)
            .into_iter()
            .map(|p| {
                let o = Object::new();
                set(&o, "id", big(p.id));
                set(&o, "text", e.detokenize_u16(&p.span));
                set(&o, "cue", e.detokenize_u16(&p.cue));
                set(&o, "origin", p.origin.name());
                set(&o, "status", p.status.name());
                set(&o, "pinned", p.has(flags::PINNED));
                set(&o, "lapsed", p.has(flags::LAPSED));
                set(&o, "folded", p.has(flags::FOLDED));
                set(&o, "superseded", p.has(flags::SUPERSEDED));
                set(&o, "E", p.e as f64);
                set(&o, "r", p.r as f64);
                set(&o, "h", p.h as f64);
                set(&o, "rParent", p.r_parent as f64);
                set(&o, "hits", p.hits as f64);
                set(&o, "recur", p.recur as f64);
                set(&o, "surprise", p.g as f64);
                set(&o, "idle", p.idle as f64);
                set(&o, "createdUnix", p.created_unix as f64);
                set(&o, "day", p.day as f64);
                set(&o, "ageDays", e.store.day.saturating_sub(p.day) as f64);
                set(&o, "returns", p.returns.len() as f64);
                JsValue::from(o)
            })
            .collect())
    }

    pub fn pin(&mut self, id: u64, on: bool) -> Result<(), JsError> {
        self.e.pin(id, on).map_err(err)
    }

    pub fn forget(&mut self, id: u64) -> Result<(), JsError> {
        self.e.forget(id).map_err(err)
    }

    /// Apply a habit file (checks the base hash; folds and releases the ids it names).
    #[wasm_bindgen(js_name = applyHabit)]
    pub fn apply_habit(&mut self, habit: &[u8]) -> Result<Object, JsError> {
        let r = self.e.apply_habit(habit).map_err(err)?;
        Ok(habit_obj(&r))
    }

    /// Apply the weights of a habit file only, leaving the store as it is (its folded and released
    /// ids name the pebbles of the store it was made from). With an external backbone this only
    /// records the file: the adapter itself is merged by the backbone (a PEFT LoRA in webslm).
    #[wasm_bindgen(js_name = applyHabitWeights)]
    pub fn apply_habit_weights(&mut self, habit: &[u8]) -> Result<Object, JsError> {
        let r = self.e.apply_habit_with(habit, false).map_err(err)?;
        Ok(habit_obj(&r))
    }
}

fn habit_obj(r: &poucet_engine::HabitReport) -> Object {
    let o = Object::new();
    set(&o, "night", r.night as f64);
    set(&o, "committed", r.committed);
    set(&o, "scale", r.scale as f64);
    set(&o, "rank", r.rank as f64);
    set(&o, "matrices", r.matrices.len() as f64);
    set(&o, "folded", bigs(&r.folded));
    set(&o, "released", bigs(&r.released));
    set(&o, "unknownIds", bigs(&r.unknown_ids));
    set(&o, "sha256", r.sha256.as_str());
    o
}

#[wasm_bindgen]
impl Poucet {
    /// The day file for the night: the same bytes as `snapshot()`.
    #[wasm_bindgen(js_name = exportDay)]
    pub fn export_day(&self) -> Vec<u8> {
        self.e.snapshot()
    }

    /// Benchmarks only: fill the store with full-size random pebbles.
    #[wasm_bindgen(js_name = fillRandomPebbles)]
    pub fn fill_random_pebbles(&mut self, live: u32, reserve: u32, seed: u32) {
        self.e
            .fill_random_pebbles(live as usize, reserve as usize, seed as u64);
    }
}

impl Poucet {
    /// Run `op` after checking (external mode) that the queued segments are exactly `plan`;
    /// `needs_context` refuses to run on an empty context.
    fn guard<T>(
        &mut self,
        plan: Vec<PlannedSegment>,
        needs_context: bool,
        op: impl FnOnce(&mut Engine) -> poucet_engine::Result<T>,
    ) -> Result<T, JsError> {
        if needs_context && !self.e.context_ready() {
            return Err(JsError::new(
                "the context is empty: call resetContext first",
            ));
        }
        self.e.check_plan(&plan).map_err(err)?;
        let r = op(&mut self.e).map_err(err);
        if let Some(m) = self.e.take_backbone_error() {
            return Err(JsError::new(&format!("backbone segments: {m}")));
        }
        r
    }
}

/// Run the benchmarks of SPEC §9.6 on a base file; returns a JSON string. `now()` is
/// `performance.now()`.
#[wasm_bindgen]
pub fn bench(
    base: &[u8],
    tokens: u32,
    live: u32,
    reserve: u32,
    now: &Function,
) -> Result<String, JsError> {
    let clock = || {
        now.call0(&JsValue::NULL)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    };
    let opts = BenchOptions {
        tokens: tokens as usize,
        live_pebbles: live as usize,
        reserve_pebbles: reserve as usize,
        seed: 1,
    };
    bench::run(base, &opts, &clock)
        .map(|r| r.to_json())
        .map_err(err)
}

/// Replay a stream file (JSONL) on a base and return the digest of every event report and of
/// the final snapshot (equal digests natively and in WebAssembly mean bit-identical runs).
#[wasm_bindgen(js_name = replayDigest)]
pub fn replay_digest(base: &[u8], stream: &str) -> Result<String, JsError> {
    let events = poucet_engine::parity::parse_stream(stream).map_err(err)?;
    let mut e = Engine::load(base).map_err(err)?;
    poucet_engine::parity::replay_digest(&mut e, &events).map_err(err)
}

/// Closed-book logits of each sequence (one per line, token ids separated by spaces), every
/// position, in a fresh context: the P2 dump of SPEC §10 (`logits.f32` of `poucet parity dump`).
#[wasm_bindgen(js_name = dumpLogits)]
pub fn dump_logits(base: &[u8], sequences: &str) -> Result<Vec<f32>, JsError> {
    let mut e = Engine::load(base).map_err(err)?;
    let seqs = poucet_engine::parity::parse_sequences(sequences).map_err(err)?;
    let bytes = poucet_engine::parity::dump_logits(&mut e, &seqs);
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// The parity dump of SPEC §10 (`poucet parity dump`, docs/PARITY.md) from the same engine code:
/// load `base`, apply `habit`, restore `state`, then dump the strings (P1), sequences (P2, P3) and
/// stream (P4–P6) given as the text of their files. Returns an object mapping each file name
/// (`manifest.json`, `tokens.jsonl`, `logits.f32`, `reads.jsonl`, `events.jsonl`, `state.pbs`,
/// `pebbles.jsonl`, `restored.pbs`) to its bytes. Strings are tokenised as given (no NFC), as the
/// CLI does, so both sides see the same input.
#[wasm_bindgen(js_name = parityDump)]
pub fn parity_dump(
    base: &[u8],
    habit: Option<Box<[u8]>>,
    state: Option<Box<[u8]>>,
    strings: Option<String>,
    tokens: Option<String>,
    stream: Option<String>,
) -> Result<Object, JsError> {
    let mut e = Engine::load(base).map_err(err)?;
    if let Some(h) = habit {
        e.apply_habit(&h).map_err(err)?;
    }
    if let Some(s) = state {
        e.restore(&s).map_err(err)?;
    }
    let inputs = poucet_engine::parity::DumpInputs {
        strings,
        tokens,
        stream,
        force: None,
    };
    let files = poucet_engine::parity::dump(&mut e, &inputs).map_err(err)?;
    let o = Object::new();
    for (name, bytes) in files {
        set(&o, &name, js_sys::Uint8Array::from(bytes.as_slice()));
    }
    Ok(o)
}

/// `true` when this module was built with relaxed SIMD.
#[wasm_bindgen(js_name = relaxedSimd)]
pub fn relaxed_simd() -> bool {
    cfg!(target_feature = "relaxed-simd")
}
