//! Benchmarks of SPEC §9.6, shared by the native CLI and the WebAssembly module. The clock is
//! injected (`now()` in milliseconds) so the same code runs under `std::time` and
//! `performance.now()`.

use poucet_core::ops::{q8_vec, unit};
use poucet_core::sampler::Rng;

use crate::config::{Origin, Status};
use crate::day::empty_pebble;
use crate::engine::{Engine, GenOptions};
use crate::fixture::Words;
use crate::json::Obj;
use crate::store::{Pebble, Return};
use crate::Result;

/// Options of [`run`].
#[derive(Clone, Debug)]
pub struct BenchOptions {
    /// Generated tokens per measurement.
    pub tokens: usize,
    pub live_pebbles: usize,
    pub reserve_pebbles: usize,
    pub seed: u64,
}

impl Default for BenchOptions {
    fn default() -> Self {
        BenchOptions {
            tokens: 128,
            live_pebbles: 2048,
            reserve_pebbles: 8192,
            seed: 1,
        }
    }
}

/// Results; every time is in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct BenchResult {
    pub n_params: usize,
    pub load_ms: f64,
    pub gen_closed_tok_s: f64,
    pub gen_open_tok_s: f64,
    /// Generation time per token with 2,048 live pebbles over the time without memory, minus 1.
    pub gen_port_overhead: f64,
    /// Mean time of one port read at 2,048 live pebbles (address scan, top-4, conflicts, fine
    /// scores, mixture, open-book distribution), microseconds.
    pub port_read_us: f64,
    /// `port_read_us` over the time of a generated token without memory.
    pub port_read_share: f64,
    pub forward_tok_s: f64,
    pub feed_tok_s: f64,
    /// Feeding (read, leave-one-out, ledger, writes, eviction) at 2,048 live pebbles over the bare
    /// forward pass of the same tokens, minus 1.
    pub feed_port_ledger_overhead: f64,
    pub write_ms: f64,
    pub snapshot_live_ms: f64,
    pub snapshot_live_bytes: usize,
    pub snapshot_full_ms: f64,
    pub snapshot_full_bytes: usize,
    pub restore_full_ms: f64,
}

impl BenchResult {
    pub fn to_json(&self) -> String {
        Obj::new()
            .u64("n_params", self.n_params as u64)
            .raw("load_ms", &format!("{:.1}", self.load_ms))
            .raw("gen_closed_tok_s", &format!("{:.2}", self.gen_closed_tok_s))
            .raw("gen_open_tok_s", &format!("{:.2}", self.gen_open_tok_s))
            .raw(
                "gen_port_overhead",
                &format!("{:.4}", self.gen_port_overhead),
            )
            .raw("port_read_us", &format!("{:.1}", self.port_read_us))
            .raw("port_read_share", &format!("{:.4}", self.port_read_share))
            .raw("forward_tok_s", &format!("{:.2}", self.forward_tok_s))
            .raw("feed_tok_s", &format!("{:.2}", self.feed_tok_s))
            .raw(
                "feed_port_ledger_overhead",
                &format!("{:.4}", self.feed_port_ledger_overhead),
            )
            .raw("write_ms", &format!("{:.3}", self.write_ms))
            .raw("snapshot_live_ms", &format!("{:.2}", self.snapshot_live_ms))
            .u64("snapshot_live_bytes", self.snapshot_live_bytes as u64)
            .raw("snapshot_full_ms", &format!("{:.2}", self.snapshot_full_ms))
            .u64("snapshot_full_bytes", self.snapshot_full_bytes as u64)
            .raw("restore_full_ms", &format!("{:.2}", self.restore_full_ms))
            .finish()
    }
}

fn rand_unit_q8(rng: &mut Rng, dim: usize) -> Vec<i8> {
    let mut v: Vec<f32> = (0..dim).map(|_| rng.normal()).collect();
    unit(&mut v);
    q8_vec(&v)
}

impl Engine {
    /// Fill the store with full-size random pebbles (32-token spans, 16-token cues, 4 returns):
    /// `live` earned pebbles and `reserve` reserve pebbles. For benchmarks only.
    pub fn fill_random_pebbles(&mut self, live: usize, reserve: usize, seed: u64) {
        let mut rng = Rng::new(seed);
        let cfg = self.cfg().clone();
        let (dim, v) = (cfg.address_dim, cfg.vocab_size as u64);
        let toks = |rng: &mut Rng, n: usize| -> Vec<u16> {
            (0..n).map(|_| (8 + rng.below(v - 8)) as u16).collect()
        };
        for i in 0..live + reserve {
            let span = toks(&mut rng, cfg.max_span);
            let mut keys = Vec::with_capacity(span.len() * dim);
            for _ in 0..span.len() {
                keys.extend(rand_unit_q8(&mut rng, dim));
            }
            let returns = (0..4)
                .map(|k| Return {
                    day: k,
                    relief: 1.0 - k as f32 * 0.1,
                    origin: Origin::World,
                    cue: toks(&mut rng, cfg.max_cue),
                    toks: toks(&mut rng, cfg.max_span),
                })
                .collect();
            self.store.push(Pebble {
                created_unix: self.clock + i as u64,
                status: if i < live {
                    Status::Earned
                } else {
                    Status::Reserve
                },
                cue: toks(&mut rng, cfg.max_cue),
                addr: rand_unit_q8(&mut rng, dim),
                span,
                keys,
                e: rng.next_f32(),
                r: 2,
                returns,
                ..empty_pebble()
            });
        }
        self.store.touch();
    }

    /// Mean time of writing one pebble from a pass already computed (keys, duplicate check,
    /// insertion), in ms.
    pub fn bench_write(&mut self, text: &str, reps: usize, now: &dyn Fn() -> f64) -> f64 {
        let toks: Vec<u32> = self
            .tok
            .encode(text)
            .into_iter()
            .take(self.cfg().max_span)
            .collect();
        let pass = self.append_pass(&toks);
        let span: Vec<u16> = toks.iter().map(|&t| t as u16).collect();
        let t0 = now();
        for _ in 0..reps {
            let (addr, keys) = self.model.port.pebble_keys(&pass.rho, pass.n);
            if self.duplicate(&span, &addr).is_none() {
                let id = self.store.push(Pebble {
                    span: span.clone(),
                    addr,
                    keys,
                    ..empty_pebble()
                });
                self.store.remove(id);
            }
        }
        (now() - t0) / reps as f64
    }
}

/// Run the benchmarks on a base file.
pub fn run(base: &[u8], opts: &BenchOptions, now: &dyn Fn() -> f64) -> Result<BenchResult> {
    let mut r = BenchResult::default();
    let t0 = now();
    let mut e = Engine::load(base)?;
    r.load_ms = now() - t0;
    r.n_params = e.model.n_params();
    e.set_clock(1_780_000_000);
    let mut words = Words::new(opts.seed);
    let prompt = words.sentence(8);
    let gen = |e: &mut Engine, memory: bool| -> f64 {
        e.reset_context();
        e.append(&e.tok.encode(&prompt));
        let o = GenOptions {
            max_tokens: opts.tokens,
            temperature: 0.0,
            stop: Vec::new(),
            memory,
        };
        // no EOS stop: generate exactly `tokens` tokens
        let t = now();
        let mut n = 0usize;
        e.generate("", &o, &mut |_| {
            n += 1;
            true
        });
        let dt = now() - t;
        n as f64 / (dt / 1000.0)
    };
    // Each overhead is measured on interleaved pairs (without, with) so that a machine whose load
    // drifts affects both sides of a pair alike; the reported overhead is the median of the pair
    // ratios and the reported speeds are the best runs.
    const PAIRS: usize = 7;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };

    // events of a text, tokenised once
    let mut text = String::new();
    while e.tok.encode(&text).len() < 192 {
        text.push_str(&words.sentence(9));
        text.push(' ');
    }
    let events: Vec<Vec<u32>> = crate::day::split_events(&text)
        .iter()
        .flat_map(|p| {
            let t = e.tok.encode(p);
            t.chunks(e.cfg().max_span)
                .map(<[u32]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect();
    let n_tok: usize = events.iter().map(Vec::len).sum();

    e.fill_random_pebbles(opts.live_pebbles, 0, opts.seed);
    let _ = gen(&mut e, false); // warm-up
    let _ = gen(&mut e, true);
    let mut ratios = Vec::new();
    for _ in 0..PAIRS {
        // memory off never reads the store, so the same engine serves both sides
        let c = gen(&mut e, false);
        let o = gen(&mut e, true);
        r.gen_closed_tok_s = r.gen_closed_tok_s.max(c);
        r.gen_open_tok_s = r.gen_open_tok_s.max(o);
        ratios.push(c / o - 1.0);
    }
    r.gen_port_overhead = median(ratios);
    // the read alone, timed in isolation
    let mut reads = Vec::new();
    for _ in 0..PAIRS {
        let t = now();
        for _ in 0..100 {
            let _ = e.open_probs();
        }
        reads.push((now() - t) * 10.0);
    }
    r.port_read_us = median(reads);
    r.port_read_share = r.port_read_us / (1e6 / r.gen_closed_tok_s);

    // the bare forward pass over the events, against the day over the same events (read,
    // leave-one-out, ledger, writes, eviction) from the same full store each time
    let snap = e.snapshot();
    let mut ratios = Vec::new();
    for _ in 0..PAIRS {
        e.reset_context();
        let t = now();
        for ev in &events {
            e.append(ev);
        }
        let f = n_tok as f64 / ((now() - t) / 1000.0);
        e.restore(&snap).expect("own snapshot");
        e.reset_context();
        let t = now();
        for ev in &events {
            e.event(ev, Origin::World, true);
        }
        let d = n_tok as f64 / ((now() - t) / 1000.0);
        r.forward_tok_s = r.forward_tok_s.max(f);
        r.feed_tok_s = r.feed_tok_s.max(d);
        ratios.push(f / d - 1.0);
    }
    r.feed_port_ledger_overhead = median(ratios);

    r.write_ms = e.bench_write(&words.sentence(20), 50, now);

    // a full live store, then live + reserve
    let mut full = Engine::load(base)?;
    full.fill_random_pebbles(opts.live_pebbles, 0, opts.seed + 1);
    let t = now();
    let snap = full.snapshot();
    r.snapshot_live_ms = now() - t;
    r.snapshot_live_bytes = snap.len();
    full.fill_random_pebbles(0, opts.reserve_pebbles, opts.seed + 2);
    let t = now();
    let snap = full.snapshot();
    r.snapshot_full_ms = now() - t;
    r.snapshot_full_bytes = snap.len();
    let t = now();
    full.restore(&snap)?;
    r.restore_full_ms = now() - t;
    Ok(r)
}
