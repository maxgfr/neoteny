//! Seeded random models, tokenizers, habit files and scripted streams for tests and benchmarks.
//!
//! Every string comes from a seeded program (made-up syllable words), never from a model or a
//! hand-typed sentence (SPEC conventions).

use std::collections::HashMap;

use poucet_core::sampler::Rng;
use poucet_gguf::{GgmlType, GgufWriter, OwnedValue};

use crate::config::Origin;
use crate::tokenizer::{
    bytes_to_unicode, prefix_lines, pretokenize, PRE_TOKENIZER, TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
};

/// Sizes and constants of a random Poucet.
#[derive(Clone, Debug)]
pub struct FixtureSpec {
    pub d: usize,
    pub block_count: usize,
    pub reader_block_count: usize,
    pub heads: usize,
    pub ff: usize,
    pub vocab: usize,
    pub context: usize,
    pub seed: u64,
    /// Type of the block and embedding matrices (F32, F16 or Q8_0).
    pub matrix_type: GgmlType,
    pub sentinel_bias: f32,
    /// Standard deviation of the embedding entries.
    pub emb_std: f32,
    pub gates: Vec<(String, OwnedValue)>,
}

impl FixtureSpec {
    /// The 0.25M-parameter test fixture of SPEC §2.2.
    pub fn test() -> Self {
        FixtureSpec {
            d: 64,
            block_count: 4,
            reader_block_count: 2,
            heads: 2,
            ff: 192,
            vocab: 512,
            context: 64,
            seed: 20261130,
            matrix_type: GgmlType::F32,
            sentinel_bias: 7.0,
            emb_std: 0.5,
            gates: vec![
                ("poucet.gate.tau_open".into(), OwnedValue::F32(0.0)),
                ("poucet.gate.tau_same".into(), OwnedValue::F32(0.95)),
                ("poucet.gate.epsilon".into(), OwnedValue::F32(0.05)),
                ("poucet.gate.jaccard_max".into(), OwnedValue::F32(0.5)),
                ("poucet.gate.write_percentile".into(), OwnedValue::F32(0.5)),
                ("poucet.gate.returns_required".into(), OwnedValue::U32(1)),
                ("poucet.gate.relief_cap".into(), OwnedValue::F32(10.0)),
                ("poucet.gate.mass_floor".into(), OwnedValue::F32(0.05)),
                (
                    "poucet.gate.conflict_enabled".into(),
                    OwnedValue::Bool(true),
                ),
                ("poucet.store.live_cap".into(), OwnedValue::U32(64)),
                ("poucet.store.reserve_cap".into(), OwnedValue::U32(32)),
                ("poucet.store.ring_size".into(), OwnedValue::U32(512)),
                ("poucet.need.temperature".into(), OwnedValue::F32(1.0)),
                ("poucet.need.theta_memory".into(), OwnedValue::F32(0.5)),
                ("poucet.need.theta_habit".into(), OwnedValue::F32(0.2)),
                ("poucet.parent.credit".into(), OwnedValue::F32(0.5)),
                ("poucet.parent.expiry_days".into(), OwnedValue::U32(7)),
            ],
        }
    }

    /// Poucet-30 sizes (SPEC §2.2) with the browser caps, for benchmarks.
    pub fn poucet30() -> Self {
        let mut s = FixtureSpec::test();
        s.d = 512;
        s.block_count = 8;
        s.reader_block_count = 4;
        s.heads = 8;
        s.ff = 1408;
        s.vocab = 8192;
        s.context = 256;
        s.matrix_type = GgmlType::Q8_0;
        s.sentinel_bias = 7.0;
        s.emb_std = 0.3;
        for (k, v) in s.gates.iter_mut() {
            match k.as_str() {
                "poucet.store.live_cap" => *v = OwnedValue::U32(2048),
                "poucet.store.reserve_cap" => *v = OwnedValue::U32(8192),
                _ => {}
            }
        }
        s
    }

    /// Poucet-7 sizes (SPEC §2.2).
    pub fn poucet7() -> Self {
        let mut s = FixtureSpec::poucet30();
        s.d = 256;
        s.block_count = 6;
        s.reader_block_count = 3;
        s.heads = 4;
        s.ff = 704;
        s
    }
}

/// A made-up word generator: syllables of one or two consonants and a vowel.
pub struct Words {
    rng: Rng,
    syllables: Vec<String>,
}

impl Words {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let cons: Vec<char> = "bcdfghjklmnprstvz".chars().collect();
        let vow: Vec<char> = "aeiou".chars().collect();
        let mut syllables = Vec::new();
        while syllables.len() < 48 {
            let mut s = String::new();
            s.push(cons[rng.below(cons.len() as u64) as usize]);
            if rng.below(4) == 0 {
                s.push(cons[rng.below(cons.len() as u64) as usize]);
            }
            s.push(vow[rng.below(vow.len() as u64) as usize]);
            if !syllables.contains(&s) {
                syllables.push(s);
            }
        }
        Words { rng, syllables }
    }

    pub fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }

    /// A word of 1–3 syllables.
    pub fn word(&mut self) -> String {
        let n = 1 + self.rng.below(3) as usize;
        (0..n)
            .map(|_| self.syllables[self.rng.below(self.syllables.len() as u64) as usize].as_str())
            .collect()
    }

    /// A sentence of `n` words ending with `.`, `?` or `!`.
    pub fn sentence(&mut self, n: usize) -> String {
        let mut s: Vec<String> = (0..n).map(|_| self.word()).collect();
        let end = ['.', '.', '.', '?', '!'][self.rng.below(5) as usize];
        if let Some(w) = s.last_mut() {
            w.push(end);
        }
        s.join(" ")
    }
}

/// A seeded corpus of made-up sentences.
pub fn corpus(seed: u64, n: usize) -> Vec<String> {
    let mut w = Words::new(seed);
    (0..n)
        .map(|_| {
            let k = 3 + w.rng().below(8) as usize;
            w.sentence(k)
        })
        .collect()
}

/// Train a byte-level BPE on `texts` (normalised with the line prefix space and pre-tokenised by
/// the engine's scanner, as the engine encodes them) up to `vocab`
/// tokens; 8 special tokens come first. Ties between pair counts go to the smallest pair of
/// strings. Unfilled slots get never-produced filler tokens.
pub fn train_bpe(texts: &[String], vocab: usize) -> (Vec<String>, Vec<String>, Vec<i32>) {
    let b2u = bytes_to_unicode();
    let specials = [
        "<|bos|>",
        "<|eos|>",
        "<|pad|>",
        "<|sep|>",
        "<|reserved_0|>",
        "<|reserved_1|>",
        "<|reserved_2|>",
        "<|reserved_3|>",
    ];
    let mut tokens: Vec<String> = specials.iter().map(|s| s.to_string()).collect();
    let mut types = vec![TOKEN_TYPE_CONTROL; specials.len()];
    for c in b2u {
        tokens.push(c.to_string());
        types.push(TOKEN_TYPE_NORMAL);
    }
    let mut counts: HashMap<String, u64> = HashMap::new();
    for t in texts {
        for p in pretokenize(&prefix_lines(t)) {
            *counts.entry(p.to_string()).or_default() += 1;
        }
    }
    let mut words: Vec<(Vec<String>, u64)> = counts
        .into_iter()
        .map(|(w, c)| (w.bytes().map(|b| b2u[b as usize].to_string()).collect(), c))
        .collect();
    words.sort();
    let mut merges = Vec::new();
    while tokens.len() < vocab {
        let mut pc: HashMap<(&str, &str), u64> = HashMap::new();
        for (w, c) in &words {
            for p in w.windows(2) {
                *pc.entry((p[0].as_str(), p[1].as_str())).or_default() += c;
            }
        }
        let best = pc
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|((l, r), c)| (l.to_string(), r.to_string(), c));
        let Some((l, r, c)) = best else { break };
        if c < 2 {
            break;
        }
        let m = format!("{l}{r}");
        merges.push(format!("{l} {r}"));
        if !tokens.contains(&m) {
            tokens.push(m.clone());
            types.push(TOKEN_TYPE_NORMAL);
        }
        for (w, _) in words.iter_mut() {
            let mut i = 0;
            let mut out = Vec::with_capacity(w.len());
            while i < w.len() {
                if i + 1 < w.len() && w[i] == l && w[i + 1] == r {
                    out.push(m.clone());
                    i += 2;
                } else {
                    out.push(w[i].clone());
                    i += 1;
                }
            }
            *w = out;
        }
    }
    let mut k = 0;
    while tokens.len() < vocab {
        tokens.push(format!("<|filler_{k}|>"));
        types.push(TOKEN_TYPE_NORMAL);
        k += 1;
    }
    (tokens, merges, types)
}

fn normal_vec(rng: &mut Rng, n: usize, std: f32) -> Vec<f32> {
    (0..n).map(|_| rng.normal() * std).collect()
}

/// Build a random base GGUF with the keys and tensors of SPEC §8.1 (docs/GGUF.md order).
pub fn build_gguf(spec: &FixtureSpec) -> Vec<u8> {
    let texts = corpus(
        spec.seed ^ 0x5eed,
        if spec.vocab > 2048 { 6000 } else { 1500 },
    );
    let (tokens, merges, types) = train_bpe(&texts, spec.vocab);
    build_gguf_with_tokenizer(spec, &tokens, &merges, &types)
}

/// [`build_gguf`] with a given vocabulary. The port biases are data-initialised as in SPEC §3.5:
/// a first build with small random biases is run over a seeded corpus, then `b_a`, `b_q` and `b_k`
/// are set to minus the mean pre-activation of the address, query and key projections, so that
/// addresses of different spans are not collinear.
pub fn build_gguf_with_tokenizer(
    spec: &FixtureSpec,
    tokens: &[String],
    merges: &[String],
    types: &[i32],
) -> Vec<u8> {
    let first = build_raw(spec, tokens, merges, types, None);
    let biases = centred_biases(&first, spec.seed);
    build_raw(spec, tokens, merges, types, Some(&biases))
}

/// `[b_a, b_q, b_k]` that centre the port projections over a seeded corpus.
fn centred_biases(base: &[u8], seed: u64) -> [Vec<f32>; 3] {
    use poucet_core::kernels::matmul;
    let e = crate::engine::Engine::load(base).expect("first fixture build loads");
    let cfg = e.cfg().clone();
    let (d, a) = (cfg.d, cfg.address_dim);
    let p = &e.model.port;
    let mut ctx = crate::model::Context::new(&cfg);
    let mut sc = crate::model::Scratch::default();
    let mut adv = crate::model::Advanced::default();
    let mut sums = [vec![0.0f64; a], vec![0.0f64; a], vec![0.0f64; a]];
    let mut n = 0usize;
    let (mut t1, mut t2) = (vec![0.0f32; a], vec![0.0f32; a]);
    for text in corpus(seed ^ 0xb1a5, 48) {
        let toks = e.tok.encode(&text);
        ctx.clear();
        e.model.advance(&mut ctx, &toks, &mut sc, &mut adv);
        for r in 0..adv.n {
            let rho = &adv.rho[r * d..(r + 1) * d];
            let c = &adv.pooled[r * d..(r + 1) * d];
            matmul(c, 1, d, &p.addr_w, a, &mut t1);
            for (s, &v) in sums[0].iter_mut().zip(&t1) {
                *s += v as f64;
            }
            for (k, (w, u)) in [(&p.q_w, &p.qc_w), (&p.k_w, &p.kc_w)].iter().enumerate() {
                matmul(rho, 1, d, w, a, &mut t1);
                matmul(c, 1, d, u, a, &mut t2);
                for ((s, &x), &y) in sums[k + 1].iter_mut().zip(&t1).zip(&t2) {
                    *s += (x + y) as f64;
                }
            }
            n += 1;
        }
    }
    sums.map(|s| s.iter().map(|&v| (-v / n as f64) as f32).collect())
}

fn build_raw(
    spec: &FixtureSpec,
    tokens: &[String],
    merges: &[String],
    types: &[i32],
    biases: Option<&[Vec<f32>; 3]>,
) -> Vec<u8> {
    let mut rng = Rng::new(spec.seed);
    let (d, ff, v, a) = (spec.d, spec.ff, spec.vocab, 128usize);
    let mut w = GgufWriter::new().without_alignment_key();
    w.add_kv("general.architecture", "poucet")
        .add_kv("general.name", "poucet-fixture")
        .add_kv("general.version", "0")
        .add_kv("general.license", "Apache-2.0")
        .add_kv("poucet.format_version", 1u32)
        .add_kv("poucet.vocab_size", v as u32)
        .add_kv("poucet.context_length", spec.context as u32)
        .add_kv("poucet.embedding_length", d as u32)
        .add_kv("poucet.block_count", spec.block_count as u32)
        .add_kv("poucet.reader_block_count", spec.reader_block_count as u32)
        .add_kv("poucet.attention.head_count", spec.heads as u32)
        .add_kv("poucet.feed_forward_length", ff as u32)
        .add_kv("poucet.attention.layer_norm_rms_epsilon", 1e-5f32)
        .add_kv("poucet.rope.freq_base", 10000.0f32)
        .add_kv("poucet.activation", "swiglu")
        .add_kv("poucet.tie_embeddings", true)
        .add_kv("poucet.port.address_dim", a as u32)
        .add_kv("poucet.port.key_dim", a as u32)
        .add_kv("poucet.port.pool_window", 16u32)
        .add_kv("poucet.port.top_k", 4u32)
        .add_kv("poucet.port.max_span", 32u32)
        .add_kv("poucet.port.max_cue", 16u32)
        .add_kv("poucet.port.tau", 0.1f32)
        .add_kv("poucet.port.lambda", 5.0f32)
        .add_kv("poucet.port.sentinel_bias", spec.sentinel_bias);
    for (k, val) in &spec.gates {
        w.add_kv(k.clone(), val.clone());
    }
    w.add_kv(
        "poucet.habit.targets",
        OwnedValue::strings(&["mlp.gate", "mlp.up", "mlp.down"]),
    )
    .add_kv("poucet.habit.rank", 16u32)
    .add_kv("poucet.habit.alpha", 16.0f32)
    .add_kv("tokenizer.ggml.model", "gpt2")
    .add_kv("tokenizer.ggml.tokens", OwnedValue::strings(tokens))
    .add_kv("tokenizer.ggml.merges", OwnedValue::strings(merges))
    .add_kv(
        "tokenizer.ggml.token_type",
        OwnedValue::Array(types.iter().map(|&t| OwnedValue::I32(t)).collect()),
    )
    .add_kv("tokenizer.ggml.bos_token_id", 0u32)
    .add_kv("tokenizer.ggml.eos_token_id", 1u32)
    .add_kv("tokenizer.ggml.padding_token_id", 2u32)
    .add_kv("poucet.tokenizer.pre", PRE_TOKENIZER)
    .add_kv("neoteny.prereg_sha256", "")
    .add_kv("neoteny.commit", "")
    .add_kv("neoteny.seed", spec.seed as u32)
    .add_kv("neoteny.steps", 0u32);

    let mt = spec.matrix_type;
    let mut mat =
        |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, std: f32, ty: GgmlType| {
            let vals = normal_vec(&mut rng, rows * cols, std);
            w.add_tensor_f32(name, &[cols as u64, rows as u64], ty, &vals)
                .expect("fixture tensor");
        };
    mat(&mut w, "tok_emb.weight", v, d, spec.emb_std, mt);
    let inv = |n: usize| 1.0 / (n as f32).sqrt();
    let mut norm_rng = Rng::new(spec.seed ^ 0x6e6f726d);
    let mut norm = |w: &mut GgufWriter, name: &str| {
        let vals: Vec<f32> = (0..d).map(|_| 1.0 + 0.1 * norm_rng.normal()).collect();
        w.add_tensor_f32(name, &[d as u64], GgmlType::F32, &vals)
            .expect("fixture norm");
    };
    for i in 0..spec.block_count {
        norm(&mut w, &format!("blk.{i}.attn_norm.weight"));
        for m in ["q", "k", "v", "o"] {
            mat(
                &mut w,
                &format!("blk.{i}.attn.{m}.weight"),
                d,
                d,
                inv(d),
                mt,
            );
        }
        norm(&mut w, &format!("blk.{i}.mlp_norm.weight"));
        mat(
            &mut w,
            &format!("blk.{i}.mlp.gate.weight"),
            ff,
            d,
            inv(d),
            mt,
        );
        mat(&mut w, &format!("blk.{i}.mlp.up.weight"), ff, d, inv(d), mt);
        mat(
            &mut w,
            &format!("blk.{i}.mlp.down.weight"),
            d,
            ff,
            inv(ff),
            mt,
        );
    }
    norm(&mut w, "out_norm.weight");
    norm(&mut w, "port.norm.weight");
    for m in ["addr", "q", "qc", "k", "kc"] {
        mat(
            &mut w,
            &format!("port.{m}.weight"),
            a,
            d,
            inv(d),
            GgmlType::F16,
        );
    }
    let mut brng = Rng::new(spec.seed ^ 0x62696173);
    for (i, m) in ["addr", "q", "k"].iter().enumerate() {
        let vals = match biases {
            Some(b) => b[i].clone(),
            None => normal_vec(&mut brng, a, 0.05),
        };
        w.add_tensor_f32(format!("port.{m}.bias"), &[a as u64], GgmlType::F32, &vals)
            .expect("fixture bias");
    }
    w.to_bytes().expect("fixture GGUF")
}

/// A random LoRA habit file for `spec`'s base (targets `mlp.gate`, `mlp.up`, `mlp.down` of the
/// habit blocks).
pub fn build_habit(
    spec: &FixtureSpec,
    base_sha256_hex: &str,
    night: u32,
    rank: usize,
    folded: &[u64],
    released: &[u64],
) -> Vec<u8> {
    let mut rng = Rng::new(spec.seed ^ night as u64 ^ 0x6861626974);
    let (d, ff) = (spec.d, spec.ff);
    let mut w = GgufWriter::new().without_alignment_key();
    w.add_kv("general.architecture", "poucet-habit")
        .add_kv("poucet.habit.base_sha256", base_sha256_hex)
        .add_kv("poucet.habit.night", night)
        .add_kv("poucet.habit.rank", rank as u32)
        .add_kv("poucet.habit.alpha", rank as f32)
        .add_kv("poucet.habit.committed", true)
        .add_kv("poucet.habit.scale", 1.0f32)
        .add_kv(
            "poucet.habit.folded_ids",
            OwnedValue::Array(folded.iter().map(|&x| OwnedValue::U64(x)).collect()),
        )
        .add_kv(
            "poucet.habit.released_ids",
            OwnedValue::Array(released.iter().map(|&x| OwnedValue::U64(x)).collect()),
        )
        .add_kv("poucet.habit.prereg_sha256", "");
    for i in spec.reader_block_count..spec.block_count {
        for (t, out, inp) in [("mlp.gate", ff, d), ("mlp.up", ff, d), ("mlp.down", d, ff)] {
            let a = normal_vec(&mut rng, rank * inp, 0.05);
            let b = normal_vec(&mut rng, out * rank, 0.05);
            w.add_tensor_f32(
                format!("habit.blk.{i}.{t}.A"),
                &[inp as u64, rank as u64],
                GgmlType::F16,
                &a,
            )
            .unwrap();
            w.add_tensor_f32(
                format!("habit.blk.{i}.{t}.B"),
                &[rank as u64, out as u64],
                GgmlType::F16,
                &b,
            )
            .unwrap();
        }
    }
    w.to_bytes().unwrap()
}

/// One event of a scripted stream.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptedEvent {
    pub origin: Origin,
    pub unix: u64,
    pub text: String,
    pub learn: bool,
}

/// A scripted stream over `days` days: facts stated once, returning later in other frames (made-up
/// words around the same entity and value), noise sentences, verbatim boilerplate and a few
/// parent events. Seeded and deterministic.
pub fn scripted_stream(seed: u64, days: u32, facts_per_day: usize) -> Vec<ScriptedEvent> {
    let mut w = Words::new(seed);
    let t0 = 1_780_000_000u64;
    let frames: Vec<Vec<String>> = (0..6).map(|_| (0..3).map(|_| w.word()).collect()).collect();
    let boiler = w.sentence(6);
    let mut facts: Vec<(String, String, u32)> = Vec::new();
    let mut out = Vec::new();
    for day in 0..days {
        let mut t = t0 + day as u64 * 86_400 + 3_600;
        let push = |out: &mut Vec<ScriptedEvent>, origin, text: String, t: &mut u64| {
            out.push(ScriptedEvent {
                origin,
                unix: *t,
                text,
                learn: true,
            });
            *t += 60;
        };
        for _ in 0..facts_per_day {
            let e = w.word();
            let v = w.word();
            let f = &frames[w.rng().below(3) as usize];
            push(
                &mut out,
                Origin::World,
                format!("{} {} {} {}.", e, f[0], f[1], v),
                &mut t,
            );
            facts.push((e, v, day));
        }
        // returns of earlier facts on days +1, +2, +4 in held-out frames
        for (e, v, d0) in facts.clone() {
            let age = day - d0;
            if matches!(age, 1 | 2 | 4) {
                let f = &frames[3 + w.rng().below(3) as usize];
                push(
                    &mut out,
                    Origin::World,
                    format!("{} {} {} {} {}.", f[0], e, f[1], f[2], v),
                    &mut t,
                );
            }
        }
        for _ in 0..3 {
            let k = 4 + w.rng().below(6) as usize;
            let s = w.sentence(k);
            push(&mut out, Origin::World, s, &mut t);
        }
        push(&mut out, Origin::World, boiler.clone(), &mut t);
        if day % 2 == 1 {
            let s = w.sentence(5);
            push(&mut out, Origin::Parent, s, &mut t);
        }
        if day % 3 == 2 {
            let s = w.sentence(4);
            out.push(ScriptedEvent {
                origin: Origin::User,
                unix: t,
                text: s,
                learn: false,
            });
        }
    }
    out
}
