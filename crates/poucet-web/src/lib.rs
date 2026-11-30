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
use poucet_engine::{Engine, EventReport, GenOptions, PebbleFilter, TokenTrace};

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
        let r = self.e.restore(state).map_err(err)?;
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

    #[wasm_bindgen(js_name = resetContext)]
    pub fn reset_context(&mut self) {
        self.e.reset_context();
    }

    /// Feed text as events. `opts = { origin: "world"|"user"|"parent", learn: boolean }`.
    pub fn feed(&mut self, text: &str, opts: JsValue) -> Result<Array, JsError> {
        let o = origin(&get_str(&opts, "origin").unwrap_or_else(|| "world".into()))?;
        let learn = get_bool(&opts, "learn").unwrap_or(true);
        let reps = self.e.feed(&nfc(text), o, learn).map_err(err)?;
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
        self.e.teach(&nfc(cue), &nfc(text), o).map_err(err)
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
        Ok(o)
    }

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
    let e = Engine::load(base).map_err(err)?;
    let seqs = poucet_engine::parity::parse_sequences(sequences).map_err(err)?;
    let bytes = poucet_engine::parity::dump_logits(&e, &seqs);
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
