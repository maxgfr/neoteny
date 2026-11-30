//! Native against WebAssembly, bit for bit (SPEC §10 P7 at fixture scale): the fixture base, a
//! replay of a scripted stream (every event report and the final snapshot), closed-book logits
//! and a read dump are hashed and compared with `golden/replay.txt`. The golden file is written by
//! the native run with `POUCET_GOLDEN_UPDATE=1`; the same test runs under
//! `cargo test --target wasm32-unknown-unknown` (Node), so both builds must produce it.

use poucet_engine::fixture::{build_gguf, scripted_stream, FixtureSpec, Words};
use poucet_engine::hash::{hex, sha256};
use poucet_engine::parity::{dump_logits, dump_reads, replay_digest};
use poucet_engine::Engine;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const GOLDEN: &str = include_str!("golden/replay.txt");

fn digests() -> String {
    let spec = FixtureSpec::test();
    let bytes = build_gguf(&spec);
    let events = scripted_stream(11, 6, 4);
    let mut e = Engine::load(&bytes).unwrap();
    let replay = replay_digest(&mut e, &events).unwrap();
    let mut w = Words::new(99);
    let seqs: Vec<Vec<u32>> = (0..4)
        .map(|_| {
            let mut t = vec![e.tok.bos_id];
            while t.len() < 40 {
                t.extend(e.tok.encode(&format!(" {}", w.sentence(6))));
            }
            t.truncate(40);
            t
        })
        .collect();
    let logits = hex(&sha256(&dump_logits(&mut e, &seqs)));
    let reads = hex(&sha256(dump_reads(&mut e, &seqs).as_bytes()));
    format!(
        "fixture {}\nreplay {}\nlogits {}\nreads {}\n",
        hex(&sha256(&bytes)),
        replay,
        logits,
        reads
    )
}

#[test]
fn native_and_wasm_replay_are_bit_identical() {
    if cfg!(feature = "scalar-reference") {
        return; // the golden digests are those of the 4-lane order
    }
    let got = digests();
    #[cfg(not(target_arch = "wasm32"))]
    if std::env::var("POUCET_GOLDEN_UPDATE").is_ok_and(|v| v == "1") {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/replay.txt");
        std::fs::write(path, &got).unwrap();
        return;
    }
    assert_eq!(got, GOLDEN);
}
