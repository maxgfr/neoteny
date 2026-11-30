//! The external backbone (webslm in the browser) against the engine's own backbone: an engine
//! loaded with `load_port` and fed the residual after the reader blocks and the logits of every
//! planned segment makes the same decisions, bit for bit, as the native engine.

use poucet_engine::config::Origin;
use poucet_engine::fixture::{build_gguf, scripted_stream, FixtureSpec};
use poucet_engine::model::{Advanced, Context, Model, Scratch};
use poucet_engine::parity::{event_json, plan_sequences, plan_stream};
use poucet_engine::{Engine, PlannedSegment, Segment, SegmentKind};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A stand-in for webslm: the fixture's backbone, with a context (a webslm session) per lane.
struct Backbone {
    model: Model,
    lanes: Vec<Context>,
    lane: usize,
    sc: Scratch,
    adv: Advanced,
}

const MAIN: usize = 0;
const SCRATCH: usize = 1;

impl Backbone {
    fn new(native: &Engine) -> Self {
        Backbone {
            model: native.model.clone(),
            lanes: vec![Context::new(native.cfg()), Context::new(native.cfg())],
            lane: MAIN,
            sc: Scratch::default(),
            adv: Advanced::default(),
        }
    }

    /// The outputs of one planned segment, as webslm's `score` returns them.
    fn run(&mut self, p: &PlannedSegment) -> Segment {
        let d = self.model.cfg.d;
        let ctx = &mut self.lanes[self.lane];
        if p.fresh {
            ctx.clear();
        }
        let p0 = ctx.len();
        self.model
            .advance(ctx, &p.tokens, &mut self.sc, &mut self.adv);
        assert_eq!(self.adv.shifts, 0, "shifts are segments of their own");
        let n = p.tokens.len();
        Segment {
            tokens: p.tokens.clone(),
            hidden: ctx.hidden[p0 * d..(p0 + n) * d].to_vec(),
            logits: match p.kind {
                SegmentKind::Rows => self.adv.logits[..n * self.model.cfg.vocab_size].to_vec(),
                SegmentKind::Shift => Vec::new(),
            },
        }
    }

    fn push(&mut self, e: &mut Engine, plan: &[PlannedSegment]) {
        self.push_on(MAIN, e, plan)
    }

    fn push_on(&mut self, lane: usize, e: &mut Engine, plan: &[PlannedSegment]) {
        self.lane = lane;
        for p in plan {
            let s = self.run(p);
            e.push_segment(s).unwrap();
        }
    }
}

fn engines() -> (Engine, Engine, Backbone) {
    let bytes = build_gguf(&FixtureSpec::test());
    let mut native = Engine::load(&bytes).unwrap();
    let mut ext = Engine::load_port(&bytes).unwrap();
    assert!(!ext.model.has_backbone());
    let mut bb = Backbone::new(&native);
    native.set_clock(1_780_000_000);
    ext.set_clock(1_780_000_000);
    let plan = ext.plan_reset();
    bb.push(&mut ext, &plan);
    ext.check_plan(&plan).unwrap();
    ext.reset_context();
    assert_eq!(ext.context_tokens(), native.context_tokens());
    (native, ext, bb)
}

#[test]
fn external_day_equals_native_bit_for_bit() {
    let (mut native, mut ext, mut bb) = engines();
    // long enough for several context shifts
    let stream = scripted_stream(7, 3, 4);
    let mut n_events = 0;
    for ev in &stream {
        native.set_clock(ev.unix);
        ext.set_clock(ev.unix);
        let a = native.feed(&ev.text, ev.origin, ev.learn).unwrap();
        let mut b = Vec::new();
        for chunk in ext.plan_feed(&ev.text) {
            let plan = ext.plan_append(&chunk);
            bb.push(&mut ext, &plan);
            ext.check_plan(&plan).unwrap();
            b.push(ext.event(&chunk, ev.origin, ev.learn));
            assert!(ext.take_backbone_error().is_none());
        }
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(event_json(i, x), event_json(i, y), "event {n_events}");
            n_events += 1;
        }
    }
    assert!(n_events >= 40, "{n_events} events");
    assert!(
        native.context_tokens().len() < n_events * 4,
        "the context shifted"
    );
    assert!(native.store.pebbles.len() > 10);
    assert_eq!(native.snapshot(), ext.snapshot());
    assert_eq!(native.context_tokens(), ext.context_tokens());

    // teach (a fresh scratch context), then a step-wise generation with and without memory
    let id_a = native
        .teach("my cue", "Tomas lives in Krakow.", Origin::User)
        .unwrap();
    let plan = ext.plan_teach("my cue", "Tomas lives in Krakow.");
    bb.push_on(SCRATCH, &mut ext, &plan);
    ext.check_plan(&plan).unwrap();
    let id_b = ext
        .teach("my cue", "Tomas lives in Krakow.", Origin::User)
        .unwrap();
    assert_eq!(id_a, id_b);
    for memory in [true, false] {
        let ptoks = native.tok.encode(" Where does Tomas live?");
        native.append(&ptoks);
        let plan = ext.plan_append(&ptoks);
        bb.push(&mut ext, &plan);
        ext.check_plan(&plan).unwrap();
        ext.append(&ptoks);
        native.gen_begin();
        ext.gen_begin();
        for _ in 0..12 {
            let x = native.gen_next(memory, 0.0);
            let y = ext.gen_next(memory, 0.0);
            assert_eq!(x, y);
            native.append(&[x.id]);
            let plan = ext.plan_append(&[y.id]);
            bb.push(&mut ext, &plan);
            ext.check_plan(&plan).unwrap();
            ext.append(&[y.id]);
        }
    }
    assert_eq!(native.snapshot(), ext.snapshot());

    // a restore on another base re-keys every pebble through scratch passes
    let snap = native.snapshot();
    let mut other = snap.clone();
    other[8] ^= 1; // base hash byte
    let crc = poucet_engine::hash::crc32(&other[..other.len() - 4]);
    let k = other.len() - 4;
    other[k..].copy_from_slice(&crc.to_le_bytes());
    let r1 = native.restore(&other).unwrap();
    let plan = ext.plan_restore(&other).unwrap();
    assert_eq!(plan.len(), 2 * r1.pebbles);
    bb.push_on(SCRATCH, &mut ext, &plan);
    ext.check_plan(&plan).unwrap();
    let r2 = ext.restore(&other).unwrap();
    assert_eq!(r1, r2);
    assert!(!r1.base_match);
    assert_eq!(native.snapshot(), ext.snapshot());
}

#[test]
fn external_parity_dump_equals_native() {
    let (mut native, mut ext, mut bb) = engines();
    let stream = poucet_engine::parity::stream_jsonl(&scripted_stream(3, 2, 3));
    let seqs: Vec<Vec<u32>> = (0..3u32)
        .map(|s| (0..90).map(|i| 3 + (s * 31 + i * 7) % 400).collect())
        .collect();
    let tokens: String = seqs
        .iter()
        .map(|s| s.iter().map(u32::to_string).collect::<Vec<_>>().join(" ") + "\n")
        .collect();
    let inputs = poucet_engine::parity::DumpInputs {
        strings: None,
        tokens: Some(tokens.clone()),
        stream: Some(stream.clone()),
        force: None,
    };
    let events = poucet_engine::parity::parse_stream(&stream).unwrap();
    let plan = plan_sequences(ext.cfg().context_length, &seqs, false);
    bb.push_on(SCRATCH, &mut ext, &plan);
    let splan = plan_stream(&ext, &events);
    bb.push(&mut ext, &splan);
    let a = poucet_engine::parity::dump(&mut native, &inputs).unwrap();
    let b = poucet_engine::parity::dump(&mut ext, &inputs).unwrap();
    assert!(ext.take_backbone_error().is_none());
    assert!(ext.ext.as_ref().unwrap().queue.is_empty());
    assert_eq!(a, b);
}

#[test]
fn a_wrong_plan_is_refused_and_changes_nothing() {
    let (_, mut ext, mut bb) = engines();
    let before = ext.snapshot();
    let chunk = ext.plan_feed("Some words here.").remove(0);
    let mut plan = ext.plan_append(&chunk);
    plan[0].tokens.pop();
    bb.push(&mut ext, &plan);
    let good = ext.plan_append(&chunk);
    assert!(ext.check_plan(&good).is_err());
    assert!(ext.ext.as_ref().unwrap().queue.is_empty());
    assert_eq!(before, ext.snapshot());
}
