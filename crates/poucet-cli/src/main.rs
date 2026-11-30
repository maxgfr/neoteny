//! `poucet`: command line of the Poucet engine.
//!
//! ```text
//! poucet run      --model M [--habit H] [--state S] --prompt TEXT [--max-tokens N]
//!                 [--temperature T] [--no-memory] [--seed N] [--trace]
//! poucet replay   STREAM.jsonl --model M [--habit H] [--state IN.pbs] [--out-state OUT.pbs]
//!                 [--events OUT.jsonl]
//! poucet parity dump --model M [--habit H] [--state S.pbs] --out DIR
//!                 [--strings STR.jsonl] [--tokens SEQS.txt] [--stream STREAM.jsonl]
//! poucet bench    [--model M | --size poucet30|poucet7|test] [--tokens N] [--pebbles N]
//!                 [--reserve N]
//! poucet fixture  --out M.gguf [--size test|poucet7|poucet30] [--seed N] [--type f32|f16|q8_0]
//! poucet stream   --out STREAM.jsonl [--seed N] [--days N] [--facts N]
//! poucet info     --model M
//! ```

use std::collections::HashMap;
use std::process::ExitCode;
use std::time::Instant;

use poucet_engine::bench::{self, BenchOptions};
use poucet_engine::fixture::{build_gguf, scripted_stream, FixtureSpec};
use poucet_engine::json::{Json, Obj};
use poucet_engine::parity;
use poucet_engine::{Engine, GenOptions};
use poucet_gguf::GgmlType;

type Res<T> = Result<T, String>;

struct Args {
    pos: Vec<String>,
    opts: HashMap<String, String>,
    flags: Vec<String>,
}

const FLAGS: &[&str] = &["no-memory", "trace"];

fn parse_args(raw: &[String]) -> Res<Args> {
    let mut a = Args {
        pos: Vec::new(),
        opts: HashMap::new(),
        flags: Vec::new(),
    };
    let mut i = 0;
    while i < raw.len() {
        if let Some(k) = raw[i].strip_prefix("--") {
            if FLAGS.contains(&k) {
                a.flags.push(k.to_string());
            } else {
                let v = raw.get(i + 1).ok_or(format!("--{k} needs a value"))?;
                a.opts.insert(k.to_string(), v.clone());
                i += 1;
            }
        } else {
            a.pos.push(raw[i].clone());
        }
        i += 1;
    }
    Ok(a)
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.opts.get(k).map(String::as_str)
    }
    fn req(&self, k: &str) -> Res<&str> {
        self.get(k).ok_or(format!("--{k} is required"))
    }
    fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> Res<T> {
        match self.get(k) {
            None => Ok(d),
            Some(v) => v.parse().map_err(|_| format!("--{k}: bad number {v:?}")),
        }
    }
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
}

fn read(path: &str) -> Res<Vec<u8>> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn write(path: &str, bytes: &[u8]) -> Res<()> {
    std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
}

/// Load a base, then the optional habit and state.
fn load_engine(a: &Args) -> Res<Engine> {
    let mut e = Engine::load(&read(a.req("model")?)?).map_err(|e| e.to_string())?;
    if let Some(h) = a.get("habit") {
        e.apply_habit(&read(h)?).map_err(|e| e.to_string())?;
    }
    if let Some(s) = a.get("state") {
        let rep = e.restore(&read(s)?).map_err(|e| e.to_string())?;
        eprintln!(
            "restored {} pebbles ({} live, {} reserve), base match {}, re-keyed {}",
            rep.pebbles, rep.live, rep.reserve, rep.base_match, rep.rekeyed
        );
    }
    Ok(e)
}

fn spec_of(a: &Args) -> Res<FixtureSpec> {
    let mut s = match a.get("size").unwrap_or("test") {
        "test" => FixtureSpec::test(),
        "poucet7" => FixtureSpec::poucet7(),
        "poucet30" => FixtureSpec::poucet30(),
        o => return Err(format!("unknown size {o:?}")),
    };
    if let Some(seed) = a.get("seed") {
        s.seed = seed.parse().map_err(|_| "bad --seed")?;
    }
    if let Some(t) = a.get("type") {
        s.matrix_type = match t {
            "f32" => GgmlType::F32,
            "f16" => GgmlType::F16,
            "q8_0" => GgmlType::Q8_0,
            o => return Err(format!("unknown type {o:?}")),
        };
    }
    Ok(s)
}

fn cmd_run(a: &Args) -> Res<()> {
    let mut e = load_engine(a)?;
    e.set_seed(a.num("seed", 0u64)?);
    let opts = GenOptions {
        max_tokens: a.num("max-tokens", 64usize)?,
        temperature: a.num("temperature", 0.0f32)?,
        stop: a
            .get("stop")
            .map(|s| vec![s.to_string()])
            .unwrap_or_default(),
        memory: !a.flag("no-memory"),
    };
    let trace = a.flag("trace");
    let t = Instant::now();
    let rep = e.generate(a.req("prompt")?, &opts, &mut |tt| {
        if trace {
            eprintln!(
                "{:>6} {:<12?} pOpen {:.4} pClosed {:.4} mass {:.3} {} {:?}",
                tt.id,
                tt.text,
                tt.p_open,
                tt.p_closed,
                tt.memory_mass,
                tt.readout.name(),
                tt.sources
            );
        }
        true
    });
    let dt = t.elapsed().as_secs_f64();
    println!("{}", rep.text);
    eprintln!(
        "{} tokens in {:.3} s ({:.1} tokens/s), stopped by {}",
        rep.tokens,
        dt,
        rep.tokens as f64 / dt,
        rep.stopped
    );
    Ok(())
}

fn cmd_replay(a: &Args) -> Res<()> {
    let path = a.pos.get(1).ok_or("replay needs a stream file")?;
    let text = String::from_utf8(read(path)?).map_err(|e| e.to_string())?;
    let events = parity::parse_stream(&text).map_err(|e| e.to_string())?;
    let mut e = load_engine(a)?;
    let t = Instant::now();
    let lines = parity::replay(&mut e, &events).map_err(|e| e.to_string())?;
    let dt = t.elapsed().as_secs_f64();
    match a.get("events") {
        Some(p) => write(p, lines.as_bytes())?,
        None => print!("{lines}"),
    }
    if let Some(p) = a.get("out-state") {
        write(p, &e.snapshot())?;
    }
    let n = lines.lines().count();
    eprintln!(
        "{} stream lines, {n} events in {dt:.2} s; {} live, {} reserve; state {}",
        events.len(),
        e.store.n_live(),
        e.store.n_reserve(),
        e.state_hash()
    );
    Ok(())
}

fn cmd_parity(a: &Args) -> Res<()> {
    if a.pos.get(1).map(String::as_str) != Some("dump") {
        return Err("usage: poucet parity dump --model M --out DIR [...]".into());
    }
    let out = a.req("out")?;
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    let mut e = load_engine(a)?;
    let mut manifest = Obj::new()
        .str("base_sha256", &e.base_sha256_hex())
        .u64("vocab_size", e.cfg().vocab_size as u64)
        .str(
            "kernel_order",
            if cfg!(feature = "scalar-reference") {
                "index"
            } else {
                "lane4"
            },
        );
    if let Some(p) = a.get("strings") {
        let text = String::from_utf8(read(p)?).map_err(|e| e.to_string())?;
        let strings: Vec<String> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let j = Json::parse(l)?;
                let s = j.as_str().or_else(|| j.get("text").and_then(Json::as_str));
                s.map(str::to_string)
                    .ok_or("expected a string or {\"text\": ...}".into())
            })
            .collect::<Res<_>>()?;
        write(
            &format!("{out}/tokens.jsonl"),
            parity::dump_tokens(&e, &strings).as_bytes(),
        )?;
        manifest = manifest.u64("strings", strings.len() as u64);
    }
    if let Some(p) = a.get("tokens") {
        let text = String::from_utf8(read(p)?).map_err(|e| e.to_string())?;
        let seqs = parity::parse_sequences(&text).map_err(|e| e.to_string())?;
        write(
            &format!("{out}/logits.f32"),
            &parity::dump_logits(&e, &seqs),
        )?;
        let lens: Vec<u64> = seqs.iter().map(|s| s.len() as u64).collect();
        manifest = manifest.u64s("sequence_lengths", &lens);
        if !e.store.pebbles.is_empty() {
            write(
                &format!("{out}/reads.jsonl"),
                parity::dump_reads(&mut e, &seqs).as_bytes(),
            )?;
        }
    }
    if let Some(p) = a.get("stream") {
        let text = String::from_utf8(read(p)?).map_err(|e| e.to_string())?;
        let events = parity::parse_stream(&text).map_err(|e| e.to_string())?;
        let lines = parity::replay(&mut e, &events).map_err(|e| e.to_string())?;
        write(&format!("{out}/events.jsonl"), lines.as_bytes())?;
        let snap = e.snapshot();
        write(&format!("{out}/state.pbs"), &snap)?;
        let mut pebs = String::new();
        for p in &e.store.pebbles {
            pebs.push_str(&parity::pebble_json(&e, p));
            pebs.push('\n');
        }
        write(&format!("{out}/pebbles.jsonl"), pebs.as_bytes())?;
        manifest = manifest.str("state_sha256", &e.state_hash());
    }
    write(
        &format!("{out}/manifest.json"),
        manifest.finish().as_bytes(),
    )?;
    eprintln!("wrote {out}");
    Ok(())
}

fn cmd_bench(a: &Args) -> Res<()> {
    let base = match a.get("model") {
        Some(p) => read(p)?,
        None => {
            let mut s = spec_of(a)?;
            if a.get("size").is_none() {
                s = FixtureSpec::poucet30();
            }
            eprintln!("building a random {}-dim model ...", s.d);
            build_gguf(&s)
        }
    };
    let opts = BenchOptions {
        tokens: a.num("tokens", 128usize)?,
        live_pebbles: a.num("pebbles", 2048usize)?,
        reserve_pebbles: a.num("reserve", 8192usize)?,
        seed: a.num("seed", 1u64)?,
    };
    let t0 = Instant::now();
    let now = move || t0.elapsed().as_secs_f64() * 1000.0;
    let r = bench::run(&base, &opts, &now).map_err(|e| e.to_string())?;
    println!("{}", r.to_json());
    Ok(())
}

fn cmd_fixture(a: &Args) -> Res<()> {
    let s = spec_of(a)?;
    let bytes = build_gguf(&s);
    write(a.req("out")?, &bytes)?;
    eprintln!("{} bytes", bytes.len());
    Ok(())
}

fn cmd_stream(a: &Args) -> Res<()> {
    let ev = scripted_stream(
        a.num("seed", 11u64)?,
        a.num("days", 6u32)?,
        a.num("facts", 4usize)?,
    );
    write(a.req("out")?, parity::stream_jsonl(&ev).as_bytes())
}

fn cmd_info(a: &Args) -> Res<()> {
    let e = load_engine(a)?;
    let c = e.cfg();
    println!(
        "{}",
        Obj::new()
            .str("name", &e.info.name)
            .str("base_sha256", &e.base_sha256_hex())
            .u64("n_params", e.model.n_params() as u64)
            .u64("vocab_size", c.vocab_size as u64)
            .u64("d", c.d as u64)
            .u64("blocks", c.block_count as u64)
            .u64("reader_blocks", c.reader_block_count as u64)
            .u64("context", c.context_length as u64)
            .f32("tau", c.tau)
            .f32("lambda", c.lambda)
            .f32("sentinel_bias", c.sentinel_bias)
            .f32("tau_open", e.gates.tau_open)
            .f32("tau_same", e.gates.tau_same)
            .f32("epsilon", e.gates.epsilon)
            .finish()
    );
    Ok(())
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let res = parse_args(&raw).and_then(|a| match a.pos.first().map(String::as_str) {
        Some("run") => cmd_run(&a),
        Some("replay") => cmd_replay(&a),
        Some("parity") => cmd_parity(&a),
        Some("bench") => cmd_bench(&a),
        Some("fixture") => cmd_fixture(&a),
        Some("stream") => cmd_stream(&a),
        Some("info") => cmd_info(&a),
        _ => Err(
            "usage: poucet <run|replay|parity dump|bench|fixture|stream|info> [options] \
                  (see the crate documentation)"
                .into(),
        ),
    });
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(m) => {
            eprintln!("error: {m}");
            ExitCode::FAILURE
        }
    }
}
