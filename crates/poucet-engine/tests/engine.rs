//! Engine tests on the 0.25M-parameter fixture (no Python needed).

use poucet_engine::config::{flags, Origin, Status};
use poucet_engine::fixture::{build_gguf, build_habit, scripted_stream, FixtureSpec, Words};
use poucet_engine::hash::hex;
use poucet_engine::model::{Advanced, Context, Scratch};
use poucet_engine::{Engine, GenOptions, PebbleFilter};
use poucet_gguf::{Gguf, GgufWriter};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn fixture() -> (FixtureSpec, Vec<u8>) {
    let spec = FixtureSpec::test();
    let bytes = build_gguf(&spec);
    (spec, bytes)
}

fn engine() -> Engine {
    let (_, bytes) = fixture();
    let mut e = Engine::load(&bytes).expect("fixture loads");
    e.set_clock(1_780_000_000);
    e
}

/// Gate X0, Rust side: the fixture written by poucet-gguf parses and rewrites byte for byte.
#[test]
fn x0_fixture_gguf_round_trips_byte_identical() {
    let (spec, bytes) = fixture();
    let g = Gguf::parse(&bytes).unwrap();
    assert!(
        g.get("general.alignment").is_none(),
        "no alignment key, as gguf-py"
    );
    let again = GgufWriter::from_gguf(&g).unwrap().to_bytes().unwrap();
    assert_eq!(bytes, again);
    // deterministic generation
    assert_eq!(bytes, build_gguf(&spec));
    let e = Engine::load(&bytes).unwrap();
    let n = e.model.n_params();
    assert!(
        (240_000..300_000).contains(&n),
        "fixture has {n} parameters"
    );
    assert_eq!(e.tok.vocab_size(), 512);
    let t = g.tensor("blk.0.mlp.up.weight").unwrap();
    assert_eq!(
        t.dims,
        vec![64, 192],
        "PyTorch [192, 64] is stored as dims [64, 192]"
    );
    assert_eq!(
        g.tensor("blk.0.mlp.gate.weight").unwrap().dims,
        vec![64, 192]
    );
    assert_eq!(
        g.tensor("blk.0.mlp.down.weight").unwrap().dims,
        vec![192, 64]
    );
    assert_eq!(n, 287_744, "SwiGLU fixture (SPEC amendment 1)");
}

/// SPEC amendment 1: the MLP is llama SwiGLU; a pre-amendment `gelu_tanh` base is refused.
#[test]
fn pre_amendment_activation_is_refused() {
    let (_, bytes) = fixture();
    let g = Gguf::parse(&bytes).unwrap();
    let mut w = GgufWriter::from_gguf(&g).unwrap();
    w.add_kv("poucet.activation", "gelu_tanh");
    let old = w.to_bytes().unwrap();
    match Engine::load(&old) {
        Ok(_) => panic!("a gelu_tanh base must be refused"),
        Err(e) => assert!(e.to_string().contains("gelu_tanh"), "{e}"),
    }
}

/// Amendments 2–3: only the `line-prefix-punct-v3` tokenizer is accepted; Amendment 5: a
/// cross-attention base is refused with a message naming the note that specifies it.
#[test]
fn other_tokenizer_rules_and_the_xattn_port_are_refused() {
    let (_, bytes) = fixture();
    let g = Gguf::parse(&bytes).unwrap();
    for (key, value, needle) in [
        (
            "poucet.tokenizer.pre",
            "space-prefix-v1",
            "line-prefix-punct-v3",
        ),
        (
            "poucet.tokenizer.pre",
            "space-prefix-punct-v2",
            "line-prefix-punct-v3",
        ),
        ("poucet.port.kind", "xattn", "note 51"),
    ] {
        let mut w = GgufWriter::from_gguf(&g).unwrap();
        w.add_kv(key, value);
        match Engine::load(&w.to_bytes().unwrap()) {
            Ok(_) => panic!("{key} = {value} must be refused"),
            Err(e) => assert!(e.to_string().contains(needle), "{e}"),
        }
    }
    let mut w = GgufWriter::from_gguf(&g).unwrap();
    w.add_kv("poucet.port.kind", "pointer");
    assert!(Engine::load(&w.to_bytes().unwrap()).is_ok());
}

/// Gate P5: a forced decision replaces the engine's own and is counted.
#[test]
fn guard_band_forcing_sets_the_reference_decision() {
    use poucet_engine::day::{Forced, Forcing};
    use poucet_engine::ledger::Relief;
    let text = Words::new(3).sentence(6);
    let mut free = engine();
    let first = free.feed(&text, Origin::World, true).unwrap();
    assert!(
        first[0].wrote.is_some(),
        "the empty ring admits the first event"
    );
    let mut e = engine();
    let mut f = Forcing::default();
    f.events.insert(
        0,
        Forced {
            write: Some(false),
            credits: vec![(1, Relief::Positive)],
        },
    );
    e.forcing = Some(f);
    let rep = e.feed(&text, Origin::World, true).unwrap();
    assert_eq!(rep[0].wrote, None);
    let f = e.forcing.as_ref().unwrap();
    assert_eq!((f.next_event, f.forced_events, f.changed), (1, 1, 1));
}

#[test]
fn tokenizer_round_trips_text() {
    let e = engine();
    let mut w = Words::new(5);
    for _ in 0..50 {
        let s = w.sentence(7);
        let ids = e.tok.encode(&s);
        // decoding keeps the line prefix space of Amendment 3
        assert_eq!(e.tok.decode(&ids), format!(" {s}"));
        assert!(ids.len() < s.len(), "merges compress the text");
    }
    let mixed = "Zoé  à\tla\n\nplage — 3 × 4 ✓ 🙂";
    assert_eq!(
        e.tok.decode(&e.tok.encode(mixed)),
        " Zoé  à\tla\n\n plage — 3 × 4 ✓ 🙂"
    );
    // punctuation is its own pre-token: a word is cut the same way before any punctuation
    let word = w.word();
    let base = e.tok.encode(&format!(" {word}"));
    for p in [".", ",", "?", "!", ")", "'s", ":"] {
        let ids = e.tok.encode(&format!(" {word}{p}"));
        assert_eq!(&ids[..base.len()], &base[..], "{word}{p}");
    }
    // and a word that opens a line is cut like the same word inside a sentence
    assert_eq!(e.tok.encode(&word), base);
    let ids = e.tok.encode(&format!("x.\n{word}"));
    assert_eq!(&ids[ids.len() - base.len()..], &base[..]);
}

/// A batched forward and a token-by-token forward give the same bits.
#[test]
fn batched_and_incremental_forward_agree_bit_for_bit() {
    let e = engine();
    let toks: Vec<u32> = e.tok.encode(&Words::new(9).sentence(12));
    let (mut c1, mut c2) = (Context::new(e.cfg()), Context::new(e.cfg()));
    let (mut s1, mut s2) = (Scratch::default(), Scratch::default());
    let (mut a1, mut a2) = (Advanced::default(), Advanced::default());
    e.model.advance(&mut c1, &toks, &mut s1, &mut a1);
    let v = e.cfg().vocab_size;
    let mut logits = Vec::new();
    for &t in &toks {
        e.model.advance(&mut c2, &[t], &mut s2, &mut a2);
        logits.extend_from_slice(&a2.logits[..v]);
    }
    assert_eq!(a1.logits.len(), logits.len());
    for (x, y) in a1.logits.iter().zip(&logits) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

/// The context shift drops the oldest half and recomputes the rest from position 0.
#[test]
fn context_shift_is_a_recomputation() {
    let e = engine();
    let cap = e.cfg().context_length;
    let mut w = Words::new(3);
    let mut toks = Vec::new();
    while toks.len() < cap + 5 {
        toks.extend(e.tok.encode(&format!(" {}", w.sentence(6))));
    }
    toks.truncate(cap + 5);
    let mut ctx = Context::new(e.cfg());
    let (mut sc, mut adv) = (Scratch::default(), Advanced::default());
    e.model.advance(&mut ctx, &toks, &mut sc, &mut adv);
    assert_eq!(adv.shifts, 1);
    assert_eq!(ctx.len(), cap / 2 + 5);
    // the same as a fresh context holding the kept half then the 5 new tokens
    let mut fresh = Context::new(e.cfg());
    let mut adv2 = Advanced::default();
    e.model
        .advance(&mut fresh, &toks[cap - cap / 2..], &mut sc, &mut adv2);
    let v = e.cfg().vocab_size;
    let last = &adv.logits[(toks.len() - 1) * v..];
    let last2 = &adv2.logits[(adv2.n - 1) * v..];
    assert_eq!(last, last2);
}

fn snapshot_cycle(e: &mut Engine) {
    let snap = e.snapshot();
    let mut e2 = engine();
    let rep = e2.restore(&snap).unwrap();
    assert!(rep.base_match);
    assert_eq!(rep.rekeyed, 0);
    assert_eq!(
        e2.snapshot(),
        snap,
        "snapshot → restore → snapshot is byte-identical"
    );
    assert_eq!(e2.state_hash(), e.state_hash());
}

/// Leave-one-out equals a recomputation of the read without the pebble.
#[test]
fn leave_one_out_equals_recomputation_without_the_pebble() {
    let mut e = engine();
    let mut w = Words::new(77);
    let facts: Vec<String> = (0..3).map(|_| w.sentence(6)).collect();
    let ids: Vec<u64> = facts
        .iter()
        .map(|f| e.teach("", f, Origin::User).unwrap())
        .collect();
    assert_eq!(
        e.store.n_live(),
        3,
        "three pebbles, at most top_k = 4: all are candidates"
    );
    e.append(&e.tok.encode(&facts[1][..facts[1].len() / 2]));
    let (dist, read) = e.open_probs();
    let total: f32 = dist.iter().sum();
    assert!(
        (total - 1.0).abs() < 1e-5,
        "open-book distribution sums to {total}"
    );
    assert!(read.mix.mass > 0.0);
    // leave-one-out of each read pebble from the scores
    let probs = e.closed_probs().to_vec();
    for (slot, &(idx, _)) in read.items.iter().enumerate() {
        let id = e.store.pebbles[idx].id;
        let loo =
            poucet_engine::port::Mix::compute(&read.scores, e.cfg().sentinel_bias, Some(slot));
        let mut loo_dist = Vec::new();
        loo.distribution(&read.scores, &probs, &mut loo_dist);
        // recomputation: the same engine without that pebble
        let snap = e.snapshot();
        let ctx_toks = e.context_tokens().to_vec();
        let mut e2 = engine();
        e2.restore(&snap).unwrap();
        e2.forget(id).unwrap();
        e2.reset_context();
        e2.append(&ctx_toks[1..]);
        let (dist2, read2) = e2.open_probs();
        assert_eq!(read2.items.len(), read.items.len() - 1);
        for v in 0..dist.len() {
            assert!(
                (loo_dist[v] - dist2[v]).abs() <= 1e-7,
                "token {v}: {} vs {}",
                loo_dist[v],
                dist2[v]
            );
        }
    }
    let _ = ids;
}

/// The day loop on a scripted stream: writes, credits, returns, bounded store, persistence.
#[test]
fn day_loop_on_a_scripted_stream() {
    let mut e = engine();
    let stream = scripted_stream(11, 6, 4);
    let mut wrote = 0;
    let mut credited = 0;
    let mut positive = 0;
    let mut not_learned = 0;
    for ev in &stream {
        e.set_clock(ev.unix);
        let reps = e.feed(&ev.text, ev.origin, ev.learn).unwrap();
        for r in &reps {
            if !r.learn {
                not_learned += 1;
                assert!(r.wrote.is_none() && r.credited.is_empty());
            }
            wrote += r.wrote.is_some() as usize;
            credited += r.credited.len();
            positive += r
                .credited
                .iter()
                .filter(|c| c.relief > e.gates.epsilon)
                .count();
        }
        assert!(e.store.n_live() <= e.gates.live_cap);
        assert!(e.store.n_reserve() <= e.gates.reserve_cap);
    }
    assert!(not_learned > 0);
    assert!(wrote > 10, "wrote {wrote} pebbles");
    assert!(credited > 10, "credited {credited} times");
    assert!(positive > 0, "some relief is positive");
    let earned = e
        .pebbles(&PebbleFilter {
            status: Some(Status::Earned),
            ..Default::default()
        })
        .len();
    let with_returns = e
        .store
        .pebbles
        .iter()
        .filter(|p| !p.returns.is_empty())
        .count();
    assert!(
        earned > 0 && with_returns > 0,
        "earned {earned}, with returns {with_returns}"
    );
    for p in &e.store.pebbles {
        assert!(p.returns.len() <= 4);
        assert!(p.span.len() <= 32 && p.cue.len() <= 16);
        for w in p.returns.windows(2) {
            assert!(w[0].relief >= w[1].relief);
        }
    }
    assert_eq!(e.store.day, 5);
    snapshot_cycle(&mut e);

    // determinism: a second run gives the same state
    let mut e2 = engine();
    for ev in &stream {
        e2.set_clock(ev.unix);
        e2.feed(&ev.text, ev.origin, ev.learn).unwrap();
    }
    assert_eq!(e.state_hash(), e2.state_hash());
}

/// A verbatim repetition never counts as a return; a quarantine pebble that keeps harming is erased.
#[test]
fn verbatim_repetition_is_not_a_return() {
    let mut e = engine();
    let s = Words::new(4).sentence(8);
    let id = e.teach("", &s, Origin::User).unwrap();
    for _ in 0..3 {
        let reps = e.feed(&format!("{s}\n"), Origin::World, true).unwrap();
        for c in reps.iter().flat_map(|r| &r.credited) {
            if c.pebble == id {
                assert!(!c.distinct);
            }
        }
    }
    if let Some(p) = e.store.get(id) {
        assert_eq!(p.r, 0);
    }
}

#[test]
fn eviction_keeps_the_live_cap_and_pins_are_exempt() {
    let mut e = engine();
    e.gates.live_cap = 8;
    e.gates.reserve_cap = 4;
    let mut w = Words::new(21);
    let first = e.teach("", &w.sentence(5), Origin::User).unwrap();
    e.pin(first, true).unwrap();
    for _ in 0..20 {
        e.teach("", &w.sentence(5), Origin::User).unwrap();
        assert!(e.store.n_live() <= 8);
    }
    assert!(e.store.get(first).is_some_and(|p| p.has(flags::PINNED)));
    e.forget(first).unwrap();
    assert!(e.store.get(first).is_none());
}

#[test]
fn generation_traces_tokens_and_never_touches_the_ledger() {
    let mut e = engine();
    let mut w = Words::new(8);
    let fact = w.sentence(8);
    e.teach("", &fact, Origin::User).unwrap();
    let before = e.state_hash();
    let mut traces = Vec::new();
    let rep = e.generate(
        &fact[..10],
        &GenOptions {
            max_tokens: 12,
            temperature: 0.0,
            stop: vec![],
            memory: true,
        },
        &mut |t| {
            traces.push(t.clone());
            true
        },
    );
    assert_eq!(rep.tokens, traces.len());
    assert!(rep.tokens > 0);
    assert_eq!(e.state_hash(), before);
    for t in &traces {
        assert!(t.p_open > 0.0 && t.p_open <= 1.0 + 1e-6);
        assert!((0.0..=1.0).contains(&t.memory_mass));
        let m: f32 = t.sources.iter().map(|s| s.1).sum();
        assert!((m - t.memory_mass).abs() < 1e-5);
    }
    // the callback can stop generation
    let rep = e.generate("", &GenOptions::default(), &mut |_| false);
    assert_eq!((rep.tokens, rep.stopped), (1, "callback"));
}

#[test]
fn habit_application_changes_weights_and_marks_pebbles() {
    let (spec, bytes) = fixture();
    let mut e = Engine::load(&bytes).unwrap();
    let mut w = Words::new(31);
    let a = e.teach("", &w.sentence(6), Origin::User).unwrap();
    let b = e.teach("", &w.sentence(6), Origin::User).unwrap();
    let before = e.closed_logits().to_vec();
    let habit = build_habit(&spec, &e.base_sha256_hex(), 3, 4, &[a], &[b]);
    let rep = e.apply_habit(&habit).unwrap();
    assert_eq!(rep.night, 3);
    assert_eq!(
        rep.matrices.len(),
        6,
        "mlp.gate, mlp.up and mlp.down of the two habit blocks"
    );
    assert_eq!(rep.folded, vec![a]);
    assert_eq!(rep.released, vec![b]);
    assert_ne!(e.closed_logits(), &before[..]);
    assert!(e.store.get(a).unwrap().has(flags::FOLDED));
    assert_eq!(e.store.get(b).unwrap().status, Status::Reserve);
    assert_eq!(e.store.habit_night, 3);
    // habit files are cumulative: applying the same file twice gives the same weights
    let l1 = e.closed_logits().to_vec();
    e.apply_habit(&habit).unwrap();
    assert_eq!(e.closed_logits(), &l1[..]);
    // a habit for another base is refused
    let other = build_habit(&spec, &hex(&[7u8; 32]), 4, 4, &[], &[]);
    assert!(e.apply_habit(&other).is_err());
}

#[test]
fn restore_rekeys_when_the_base_differs() {
    let mut e = engine();
    let mut w = Words::new(41);
    for _ in 0..3 {
        e.teach("", &w.sentence(6), Origin::User).unwrap();
    }
    let snap = e.snapshot();
    let mut spec2 = FixtureSpec::test();
    spec2.seed += 1;
    let mut other = Engine::load(&build_gguf(&spec2)).unwrap();
    let rep = other.restore(&snap).unwrap();
    assert!(!rep.base_match);
    assert_eq!(rep.rekeyed, 3);
    assert_eq!(other.store.base_sha256, other.base_sha256);
    // corrupt files are refused
    let mut bad = snap.clone();
    bad[100] ^= 1;
    assert!(other.restore(&bad).is_err());
}

/// Conflict rule: two pebbles with the same address and different spans; only the winner is
/// read, the most recent loser earns a shadow relief, and a loser that comes to beat an earned
/// winner supersedes it.
#[test]
fn conflict_reads_the_winner_and_credits_the_loser_in_shadow() {
    let mut e = engine();
    e.gates.tau_same = 0.5;
    e.gates.returns_required = 1;
    let mut w = Words::new(51);
    let stem: Vec<String> = (0..3).map(|_| w.word()).collect();
    let (va, vb) = (w.word(), w.word());
    let fa = format!("{} {va}.", stem.join(" "));
    let fb = format!("{} {vb}.", stem.join(" "));
    e.set_clock(1_780_000_100);
    let a = e.teach("", &fa, Origin::User).unwrap();
    e.set_clock(1_780_000_200);
    let b = e.teach("", &fb, Origin::User).unwrap();
    let (pa, pb) = (e.store.get(a).unwrap(), e.store.get(b).unwrap());
    let cos = poucet_engine::conflict::addr_cos(pa, pb);
    assert!(cos >= 0.5, "same stem, close addresses: {cos}");
    // b is later: it wins while neither has returns
    assert!(poucet_engine::conflict::beats(pb, pa, 1));
    e.append(&e.tok.encode(&stem[..2].join(" ")));
    let (_, read) = e.open_probs();
    let ids: Vec<u64> = read.items.iter().map(|c| e.store.pebbles[c.0].id).collect();
    if ids.contains(&a) || ids.contains(&b) {
        assert!(
            !(ids.contains(&a) && ids.contains(&b)),
            "only the winner is read"
        );
        if ids.contains(&b) {
            assert_eq!(read.shadows.len(), 1);
            assert_eq!(e.store.pebbles[read.shadows[0].loser].id, a);
        }
    }
    // feed a restatement of a: a is credited in shadow
    let mut saw_shadow = false;
    for _ in 0..3 {
        let text = format!("{} {} {va}.\n", w.word(), stem.join(" "));
        for r in e.feed(&text, Origin::World, true).unwrap() {
            saw_shadow |= r.credited.iter().any(|c| c.pebble == a && c.shadow);
        }
    }
    assert!(saw_shadow, "the loser earned a shadow relief");
}

/// Reinstatement: a released pebble comes back as lapsed when its inclusion helps an event that
/// nothing in the live store explains.
#[test]
fn reserve_pebble_is_reinstated_when_needed() {
    let (spec, bytes) = fixture();
    let mut e = Engine::load(&bytes).unwrap();
    e.set_clock(1_780_000_000);
    let fact = Words::new(61).sentence(9);
    let id = e.teach("", &fact, Origin::User).unwrap();
    let habit = build_habit(&spec, &e.base_sha256_hex(), 1, 4, &[id], &[id]);
    e.apply_habit(&habit).unwrap();
    assert_eq!(e.store.get(id).unwrap().status, Status::Reserve);
    assert_eq!(e.store.n_live(), 0);
    let reps = e.feed(&format!("{fact}\n"), Origin::World, true).unwrap();
    let back: Vec<u64> = reps.iter().filter_map(|r| r.reinstated).collect();
    assert_eq!(back, vec![id]);
    let p = e.store.get(id).unwrap();
    assert_eq!(p.status, Status::Earned);
    assert!(p.has(flags::LAPSED) && p.has(flags::FOLDED));
}

/// A quarantine pebble that keeps harming is erased (h − r ≥ 2).
#[test]
fn harmful_quarantine_pebble_is_erased() {
    let mut e = engine();
    e.gates.epsilon = 1e-4;
    let mut w = Words::new(71);
    let id = e.teach("", &w.sentence(10), Origin::User).unwrap();
    let mut erased = false;
    for _ in 0..40 {
        let s = w.sentence(10);
        for r in e.feed(&format!("{s}\n"), Origin::World, true).unwrap() {
            erased |= r.erased.contains(&id);
        }
        if erased {
            break;
        }
    }
    if let Some(p) = e.store.get(id) {
        assert!(p.h as i32 - p.r as i32 <= 1 || p.status != Status::Quarantine);
    } else {
        assert!(erased);
    }
}

/// The demo's chat mode (issue #38): a forced write bypasses the write gate and nothing else, and
/// a read set chosen outside the engine is the only one read, without τ_open.
#[test]
fn forced_write_and_a_read_set_chosen_outside() {
    let mut e = engine();
    let mut w = Words::new(81);
    assert!(e.store.seed_ring(&[1e30; 8]), "the gate admits nothing");
    let toks = e.tok.encode(&format!("{}\n", w.sentence(6)));
    let r = e.event(&toks, Origin::User, true);
    assert!(r.wrote.is_none());
    let ring = e.store.ring_count;
    let toks = e.tok.encode(&format!("{}\n", w.sentence(6)));
    let r = e.event_with(&toks, Origin::User, true, true);
    assert!(r.wrote.is_some(), "a forced write writes");
    assert_eq!(e.store.ring_count, ring + 1);
    let toks = e.tok.encode(&format!("{}\n", w.sentence(6)));
    let r = e.event_with(&toks, Origin::User, false, true);
    assert!(
        r.wrote.is_none(),
        "an event that does not learn never writes"
    );

    let facts: Vec<String> = (0..3).map(|_| w.sentence(8)).collect();
    let ids: Vec<u64> = facts
        .iter()
        .map(|f| e.teach("", f, Origin::User).unwrap())
        .collect();
    e.gates.tau_open = 2.0; // the engine's own address reads nothing
    e.reset_context();
    let prompt = e.tok.encode(&facts[1][..12]);
    e.append(&prompt);
    e.gen_begin();
    let before = e.state_hash();
    let own = e.gen_next(true, 0.0);
    assert!(own.sources.is_empty() && own.memory_mass == 0.0);
    let chosen = e.gen_next_in(true, 0.0, Some(&[ids[1]]));
    assert!(chosen.memory_mass > 0.0);
    assert!(chosen.sources.iter().all(|s| s.0 == ids[1]) && !chosen.sources.is_empty());
    for none in [&[][..], &[u64::MAX][..]] {
        let t = e.gen_next_in(true, 0.0, Some(none));
        assert!(t.sources.is_empty() && t.memory_mass == 0.0);
    }
    let closed = e.gen_next_in(false, 0.0, Some(&[ids[1]]));
    assert_eq!(closed.memory_mass, 0.0);
    assert_eq!(
        e.state_hash(),
        before,
        "generation never touches the ledger"
    );
}
