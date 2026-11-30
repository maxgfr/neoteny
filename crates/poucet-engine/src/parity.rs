//! Replay and parity dumps (SPEC §10), shared by the native CLI and the WebAssembly tests.
//! Formats are documented in docs/PARITY.md.

use crate::config::Origin;
use crate::day::EventReport;
use crate::engine::{read_logs, run_tokens, Engine, Pass, PosState};
use crate::fixture::ScriptedEvent;
use crate::hash::{hex, sha256};
use crate::json::{push_f32, Json, Obj};
use crate::model::Context;
use crate::port::log_p;
use crate::state;
use crate::store::Pebble;
use crate::{Error, Result};

/// One line of `events.jsonl`.
pub fn event_json(i: usize, r: &EventReport) -> String {
    let reads = format!(
        "[{}]",
        r.read_sets
            .iter()
            .map(|s| format!(
                "[{}]",
                s.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
            ))
            .collect::<Vec<_>>()
            .join(",")
    );
    let credited: Vec<String> = r
        .credited
        .iter()
        .map(|c| {
            Obj::new()
                .u64("pebble", c.pebble)
                .f32("relief", c.relief)
                .bool("distinct", c.distinct)
                .bool("shadow", c.shadow)
                .finish()
        })
        .collect();
    Obj::new()
        .u64("event", i as u64)
        .u64("tokens", r.tokens as u64)
        .str("origin", r.origin.name())
        .bool("learn", r.learn)
        .f32("surprise", r.surprise)
        .f32("need", r.need)
        .opt_f32("threshold", r.threshold)
        .opt_u64("wrote", r.wrote)
        .raw("credited", &format!("[{}]", credited.join(",")))
        .opt_u64("reinstated", r.reinstated)
        .u64s("erased", &r.erased)
        .u64s("to_reserve", &r.to_reserve)
        .u64s("superseded", &r.superseded)
        .opt_f32(
            "min_margin",
            r.min_margin.is_finite().then_some(r.min_margin),
        )
        .raw("reads", &reads)
        .f32s("log_po", &r.log_po)
        .f32s("log_pc", &r.log_pc)
        .finish()
}

/// A pebble as JSON (ledger fields, token ids, no keys).
pub fn pebble_json(e: &Engine, p: &Pebble) -> String {
    let toks = |t: &[u16]| t.iter().map(|&x| x as u64).collect::<Vec<u64>>();
    Obj::new()
        .u64("id", p.id)
        .u64("created_unix", p.created_unix)
        .u64("day", p.day as u64)
        .str("origin", p.origin.name())
        .str("status", p.status.name())
        .u64("flags", p.flags as u64)
        .u64s("cue", &toks(&p.cue))
        .u64s("span", &toks(&p.span))
        .str("text", &e.detokenize_u16(&p.span))
        .f32("E", p.e)
        .u64("r", p.r as u64)
        .u64("h", p.h as u64)
        .u64("r_parent", p.r_parent as u64)
        .u64("hits", p.hits as u64)
        .u64("recur", p.recur as u64)
        .u64("succ", p.succ as u64)
        .u64("idle", p.idle as u64)
        .f32("g", p.g)
        .u64("supersedes", p.supersedes)
        .u64("last_hit_day", p.last_hit_day as u64)
        .u64("folded_night", p.folded_night as u64)
        .u64("returns", p.returns.len() as u64)
        .finish()
}

/// Parse a stream file: one JSON object per line, `{"origin", "unix", "text", "learn"}`
/// (`learn` defaults to true, `unix` to the previous event's clock).
pub fn parse_stream(jsonl: &str) -> Result<Vec<ScriptedEvent>> {
    let mut out = Vec::new();
    let mut unix = 0u64;
    for (n, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let j = Json::parse(line).map_err(|e| Error::Input(format!("line {}: {e}", n + 1)))?;
        let origin = Origin::parse(j.get("origin").and_then(Json::as_str).unwrap_or("world"))?;
        if let Some(u) = j.get("unix").and_then(Json::as_f64) {
            unix = u as u64;
        }
        let text = j
            .get("text")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Input(format!("line {}: no text", n + 1)))?
            .to_string();
        let learn = j.get("learn").and_then(Json::as_bool).unwrap_or(true);
        out.push(ScriptedEvent {
            origin,
            unix,
            text,
            learn,
        });
    }
    Ok(out)
}

/// Write a stream file.
pub fn stream_jsonl(events: &[ScriptedEvent]) -> String {
    let mut s = String::new();
    for ev in events {
        s.push_str(
            &Obj::new()
                .str("origin", ev.origin.name())
                .u64("unix", ev.unix)
                .str("text", &ev.text)
                .bool("learn", ev.learn)
                .finish(),
        );
        s.push('\n');
    }
    s
}

/// Feed a stream (clock set before each line) and return the JSONL of every event report.
pub fn replay(e: &mut Engine, events: &[ScriptedEvent]) -> Result<String> {
    replay_with_writes(e, events).map(|(lines, _)| lines)
}

/// [`replay`], plus one `written.jsonl` line per pebble written: its id with the hex of its int8
/// address and keys as they were after the stream line that wrote it (`null` if the line already
/// erased it), so that P4 compares the keys of every write, not only of the survivors.
pub fn replay_with_writes(e: &mut Engine, events: &[ScriptedEvent]) -> Result<(String, String)> {
    let (mut out, mut written) = (String::new(), String::new());
    let mut i = 0;
    for ev in events {
        e.set_clock(ev.unix);
        let reps = e.feed(&ev.text, ev.origin, ev.learn)?;
        for r in &reps {
            out.push_str(&event_json(i, r));
            out.push('\n');
            i += 1;
        }
        for id in reps.iter().filter_map(|r| r.wrote) {
            let keys = e.store.get(id).map(|p| {
                let bytes: Vec<u8> = p.addr.iter().chain(&p.keys).map(|&x| x as u8).collect();
                hex(&bytes)
            });
            let mut o = Obj::new().u64("id", id);
            o = match keys {
                Some(k) => o.str("keys", &k),
                None => o.raw("keys", "null"),
            };
            written.push_str(&o.finish());
            written.push('\n');
        }
    }
    Ok((out, written))
}

/// SHA-256 over the replay's event lines and the final snapshot: equal digests mean the same
/// decisions and the same bits of every reported float.
pub fn replay_digest(e: &mut Engine, events: &[ScriptedEvent]) -> Result<String> {
    let lines = replay(e, events)?;
    let mut all = lines.into_bytes();
    all.extend_from_slice(&e.snapshot());
    Ok(hex(&sha256(&all)))
}

/// P1: token ids of each string, one `{"ids": [...]}` line per string.
pub fn dump_tokens(e: &Engine, strings: &[String]) -> String {
    let mut s = String::new();
    for t in strings {
        let ids: Vec<u64> = e.tok.encode(t).into_iter().map(u64::from).collect();
        s.push_str(&Obj::new().u64s("ids", &ids).finish());
        s.push('\n');
    }
    s
}

/// P2: closed-book logits of every position of each sequence (fresh context, no `<|bos|>`
/// added), as little-endian f32 rows `[Σ len][V]`.
pub fn dump_logits(e: &mut Engine, seqs: &[Vec<u32>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut sc = crate::model::Scratch::default();
    let mut adv = crate::model::Advanced::default();
    for seq in seqs {
        let mut ctx = Context::new(e.cfg());
        match e.ext.as_mut() {
            None => e.model.advance(&mut ctx, seq, &mut sc, &mut adv),
            Some(x) => x.advance(&e.model, &mut ctx, seq, &mut adv),
        }
        for v in &adv.logits[..seq.len() * e.cfg().vocab_size] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Segments of [`dump_logits`] and [`dump_reads`] in external mode: each sequence in a fresh
/// context (with its shifts), and for the reads its first token, then the rest.
pub fn plan_sequences(cap: usize, seqs: &[Vec<u32>], reads: bool) -> Vec<crate::PlannedSegment> {
    let mut out = Vec::new();
    for seq in seqs {
        let mut p = crate::external::plan_append(&[], cap, seq);
        if let Some(f) = p.first_mut() {
            f.fresh = true;
        }
        out.extend(p);
    }
    if reads {
        for seq in seqs.iter().filter(|s| s.len() >= 2) {
            let mut first = crate::external::plan_append(&[], cap, &seq[..1]);
            first[0].fresh = true;
            out.extend(first);
            out.extend(crate::external::plan_append(&seq[..1], cap, &seq[1..]));
        }
    }
    out
}

/// Segments of a stream replay in external mode: one running context that starts with
/// `<|bos|>` (as [`Engine::reset_context`] leaves it), every line cut into events.
pub fn plan_stream(e: &Engine, events: &[ScriptedEvent]) -> Vec<crate::PlannedSegment> {
    let cap = e.cfg().context_length;
    let mut ctx: Vec<u32> = e.context_tokens().to_vec();
    let mut out = Vec::new();
    for ev in events {
        for chunk in e.plan_feed(&ev.text) {
            let p = crate::external::plan_append(&ctx, cap, &chunk);
            for s in &p {
                match s.kind {
                    crate::SegmentKind::Shift => ctx = s.tokens.clone(),
                    crate::SegmentKind::Rows => ctx.extend_from_slice(&s.tokens),
                }
            }
            out.extend(p);
        }
    }
    out
}

/// P3: the read at every position `t < len − 1` of each sequence against the loaded store: one
/// JSON line per position with the read set, `log p^o`, `log p^c`, each leave-one-out and the
/// memory mass of the prediction of token `t + 1`.
pub fn dump_reads(e: &mut Engine, seqs: &[Vec<u32>]) -> String {
    let cfg = e.cfg().clone();
    let (v, dim) = (cfg.vocab_size, cfg.address_dim);
    let mut s = String::new();
    for (si, seq) in seqs.iter().enumerate() {
        if seq.len() < 2 {
            continue;
        }
        let mut ctx = Context::new(&cfg);
        let mut last = PosState::default();
        run_tokens(
            &e.model,
            e.ext.as_mut(),
            &mut ctx,
            &mut last,
            &mut e.sc,
            &mut e.adv,
            &seq[..1],
            None,
        );
        let mut pass = Pass::default();
        run_tokens(
            &e.model,
            e.ext.as_mut(),
            &mut ctx,
            &mut last,
            &mut e.sc,
            &mut e.adv,
            &seq[1..],
            Some(&mut pass),
        );
        for k in 0..pass.n {
            let a = pass.a[k * dim..(k + 1) * dim].to_vec();
            let q = pass.q[k * dim..(k + 1) * dim].to_vec();
            let read = e.read_at(&a, &q);
            let gold = pass.gold[k];
            let pc_gold = pass.probs[k * v + gold as usize];
            let (lpo, loo, masses, mass) =
                read_logs(&e.store, &cfg, &read.items, &q, pc_gold, gold);
            let ids: Vec<u64> = read.items.iter().map(|c| e.store.pebbles[c.0].id).collect();
            let scores: Vec<f32> = read.items.iter().map(|c| c.1).collect();
            let mut loo_s = String::from("[");
            for (i, &x) in loo.iter().enumerate() {
                if i > 0 {
                    loo_s.push(',');
                }
                push_f32(&mut loo_s, x);
            }
            loo_s.push(']');
            s.push_str(
                &Obj::new()
                    .u64("seq", si as u64)
                    .u64("t", k as u64)
                    .u64("gold", gold as u64)
                    .u64s("read", &ids)
                    .f32s("addr", &scores)
                    .f32("log_po", lpo)
                    .f32("log_pc", log_p(pc_gold))
                    .raw("loo", &loo_s)
                    .f32s("item_mass", &masses)
                    .f32("mass", mass)
                    .finish(),
            );
            s.push('\n');
        }
    }
    s
}

/// Parse a sequence file: one sequence per line, token ids separated by spaces or commas.
pub fn parse_sequences(text: &str) -> Result<Vec<Vec<u32>>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split([' ', ',', '\t'])
                .filter(|t| !t.is_empty())
                .map(|t| {
                    t.parse::<u32>()
                        .map_err(|e| Error::Input(format!("{t:?}: {e}")))
                })
                .collect()
        })
        .collect()
}

/// Parse a strings file (P1): one JSON value per line, a string or `{"text": "..."}`.
pub fn parse_strings(text: &str) -> Result<Vec<String>> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(n, l)| {
            let j = Json::parse(l).map_err(|e| Error::Input(format!("line {}: {e}", n + 1)))?;
            j.as_str()
                .or_else(|| j.get("text").and_then(Json::as_str))
                .map(str::to_string)
                .ok_or_else(|| {
                    Error::Input(format!(
                        "line {}: expected a string or {{\"text\": ...}}",
                        n + 1
                    ))
                })
        })
        .collect()
}

/// Parse a forcing file (P5): one line per forced event, `{"event": i, "write": true|false|null,
/// "credits": [[pebble, "positive"|"harm"|"small"], ...]}`.
pub fn parse_forcing(text: &str) -> Result<crate::day::Forcing> {
    use crate::day::{Forced, Forcing};
    use crate::ledger::Relief;
    let mut f = Forcing::default();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |m: &str| Error::Input(format!("forcing line {}: {m}", n + 1));
        let j = Json::parse(line).map_err(|e| bad(&e))?;
        let i = j
            .get("event")
            .and_then(Json::as_f64)
            .ok_or_else(|| bad("no event"))? as u64;
        let write = j.get("write").and_then(Json::as_bool);
        let mut credits = Vec::new();
        for c in j.get("credits").and_then(Json::as_arr).unwrap_or(&[]) {
            let c = c
                .as_arr()
                .ok_or_else(|| bad("a credit is [pebble, class]"))?;
            let (Some(id), Some(class)) = (
                c.first().and_then(Json::as_f64),
                c.get(1).and_then(Json::as_str).and_then(Relief::parse),
            ) else {
                return Err(bad("a credit is [pebble, \"positive\"|\"harm\"|\"small\"]"));
            };
            credits.push((id as u64, class));
        }
        f.events.insert(i, Forced { write, credits });
    }
    Ok(f)
}

/// Inputs of a parity dump, as the text of the files given to `poucet parity dump`.
#[derive(Clone, Debug, Default)]
pub struct DumpInputs {
    /// `--strings` (P1).
    pub strings: Option<String>,
    /// `--tokens` (P2, P3).
    pub tokens: Option<String>,
    /// `--stream` (P4, P5, P6).
    pub stream: Option<String>,
    /// `--force` (P5): decisions forced to the reference, applied to the stream's events.
    pub force: Option<String>,
}

/// The parity dump of SPEC §10 on a loaded engine (habit applied and state restored by the
/// caller): the files of docs/PARITY.md as `(name, bytes)`, `manifest.json` last. Shared by the
/// native CLI and the WebAssembly module, so the two write the same files from the same code.
/// `restored.pbs` is the snapshot taken before anything else runs (after a restore it must equal
/// the restored file byte for byte, gate P6).
pub fn dump(e: &mut Engine, inp: &DumpInputs) -> Result<Vec<(String, Vec<u8>)>> {
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let order = if cfg!(feature = "scalar-reference") {
        "index"
    } else {
        "lane4"
    };
    let restored = e.snapshot();
    let mut manifest = Obj::new()
        .str("base_sha256", &e.base_sha256_hex())
        .u64("vocab_size", e.cfg().vocab_size as u64)
        .str("kernel_order", order)
        .str("restored_sha256", &hex(&sha256(&restored)));
    files.push(("restored.pbs".into(), restored));
    if let Some(text) = &inp.strings {
        let strings = parse_strings(text)?;
        files.push(("tokens.jsonl".into(), dump_tokens(e, &strings).into_bytes()));
        manifest = manifest.u64("strings", strings.len() as u64);
    }
    if let Some(text) = &inp.tokens {
        let seqs = parse_sequences(text)?;
        files.push(("logits.f32".into(), dump_logits(e, &seqs)));
        let lens: Vec<u64> = seqs.iter().map(|s| s.len() as u64).collect();
        manifest = manifest.u64s("sequence_lengths", &lens);
        if !e.store.pebbles.is_empty() {
            files.push(("reads.jsonl".into(), dump_reads(e, &seqs).into_bytes()));
        }
    }
    if let Some(text) = &inp.force {
        e.forcing = Some(parse_forcing(text)?);
    }
    if let Some(text) = &inp.stream {
        let events = parse_stream(text)?;
        let (lines, written) = replay_with_writes(e, &events)?;
        files.push(("events.jsonl".into(), lines.into_bytes()));
        files.push(("written.jsonl".into(), written.into_bytes()));
        let snap = state::write(&e.store);
        manifest = manifest.str("state_sha256", &hex(&sha256(&snap)));
        files.push(("state.pbs".into(), snap));
        let mut pebs = String::new();
        for p in &e.store.pebbles {
            pebs.push_str(&pebble_json(e, p));
            pebs.push('\n');
        }
        files.push(("pebbles.jsonl".into(), pebs.into_bytes()));
    }
    if let Some(f) = e.forcing.take() {
        manifest = manifest
            .u64("forced_events", f.forced_events)
            .u64("forced_changes", f.changed);
    }
    files.push(("manifest.json".into(), manifest.finish().into_bytes()));
    Ok(files)
}
