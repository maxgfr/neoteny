# Parity: PyTorch, the native engine and WebAssembly

The parity gate of SPEC §10, its harness, its dump formats and its results at fixture scale
(issue #14). The full gate on the real `poucet-30.f32.gguf` and `poucet-30.q8_0.gguf` runs in M4
with the same scripts.

## 1. Results at fixture scale

`scripts/parity.sh --type f32` and `--type q8_0` (the fixture of SPEC §2.2 with Amendment 1: `d`
64, 2 + 2 blocks, SwiGLU 192, vocabulary 512, context 64, built by `poucet fixture`; `q8_0` stores
the embedding and the block matrices in Q8_0, both store the port matrices in F16). The PyTorch
reference is `neoteny/parity/dump.py` on CPU in fp32 (one thread); "native" is `poucet` on
aarch64 (NEON); "WebAssembly" is the poucet-web module in Node 24 (V8), SIMD128 and relaxed-SIMD
builds. Each run takes about 25 s on an M-series Mac, the WebAssembly build excluded. Numbers are
from the runs of 2026-11-30; CI repeats them on every commit on x86-64.

Inputs: 10,000 NFC strings (P1); 64 token sequences, 56 of the context length (64) and 8 of 160
tokens that cross context shifts, half made-up text after `<|bos|>`, half uniform random ids
(P2, P3); a fixed store of 2,048 pebbles with seeded random cues and spans, keyed by the engine
from their text (P3); stream A, 500 events from an empty store (P4, P5); stream B, 120 more
events (P6). The streams are `poucet stream` lines (facts stated and returning in other frames,
noise, boilerplate, parent and `learn: false` lines) with punctuation inside sentences and line
breaks added, so that both amendments to the tokenizer are exercised by the day.

| Gate | Threshold (SPEC §10) | f32 fixture | q8_0 fixture |
|---|---|---|---|
| X0 | GGUF and PBS round trips byte-identical, Python ↔ Rust | **pass**, 5/5 | **pass**, 5/5 |
| P1 | identical ids on 10,000 strings, 100% | **pass**: 10,000/10,000 with the fixture tokenizer, 10,000/10,000 with a tokenizer trained by `tokenizers` | **pass**, same |
| P2 | max \|Δlogit\| ≤ 5e-4; same argmax where the top-2 margin > 1e-2 | **pass**: 2.43e-5 over 4,864 positions; 0 argmax differences at 4,825 decisive positions | **pass**: 2.38e-5; 0 at 4,831 |
| P3 | identical read sets ≥ 99.5%; \|Δlog p^o\|, \|Δloo\| ≤ 5e-4 | **pass**: 4,800/4,800 (100%); 1.77e-5; 1.59e-5 | **pass**: 100%; 1.57e-5; 1.97e-5 |
| P4 | same writes and tokens; int8 keys ≤ 1 unit in ≤ 0.1%; \|ΔE\| ≤ 1e-3; r, h, status identical | **FAIL** on E only: \|ΔE\| = 4.99e-3; everything else holds (below) | **pass**: \|ΔE\| = 3.05e-4 |
| P5 | ≤ 0.5% of events within 1e-3 of a threshold; same earned set without forcing | **FAIL**: 10/500 events (2.0%) in the band; earned sets identical with and without forcing | **FAIL**: 8/500 (1.6%); earned sets identical |
| P6 | byte-identical snapshots; identical decisions after a cross-implementation restore | **pass**: 8/8 byte-identical; 120/120 events identical (Python, native, WebAssembly) | **pass**, same |
| P7 | native vs WebAssembly SIMD128 ≤ 1e-5 | **pass**: 0 (bit-identical logits, reads, events, state) | **pass**: 0 |
| P7 relaxed | native vs relaxed SIMD ≤ 5e-4 | **pass**: 6.0e-5 | **FAIL**: 3.77e-3 (one int8 key entry flipped by the fused multiply-add) |
| P8, P9 | habit files; CPU vs MPS/CUDA | not run (habit files come with the night; P9 needs a GPU) | |

**On x86-64 (CI, ubuntu-latest).** PyTorch rounds differently there, so the numbers that
involve it move: f32 P2 2.72e-5, P3 100%, P4 one key flip and \|ΔE\| 1.46e-3 (FAIL);
q8_0 P2 2.38e-5, P3 4,799/4,800 (99.98%, pass), P4 three key flips and \|ΔE\| 2.87e-3 (**FAIL**
on this platform too); P5 2.0% and 1.6%; X0, P1, P6, P7 unchanged. The engine's own numbers
(native, WebAssembly) are the same bits on both platforms.

### P4 in detail

| | f32 | q8_0 |
|---|---|---|
| events with identical decisions (writes, credits and their branch, reinstatements, erasures, moves to the reserve, supersessions) | 500/500 | 500/500 |
| read sets identical, position by position, during the day | 9,338/9,338 | 9,338/9,338 |
| max \|Δlog p^o\| of a gold token during the day | 3.0e-3 | 1.8e-2 |
| pebbles written (same ids, same cue and span tokens) | 221 | 226 |
| int8 entries of the address and keys of every write that differ | 2 of 531,072 (3.8e-6), 1 unit, pebbles 67 and 130 | 2 of 493,952, 1 unit |
| pebbles at the end (same ids, tokens, returns; r, h, status, hits, recur, succ, idle identical) | 96 | 96 |
| max \|ΔE\| | **4.99e-3** (pebble 130) | 3.05e-4 |
| max \|Δg\|, \|Δsurprise\|, \|Δneed\| | 7.6e-5, 9.4e-5, 3.5e-3 | 2.3e-5, 1.1e-3, 1.7e-2 |
| earned pebbles, identical sets | 64 | 64 |

**Why E fails.** In the f32 run one entry of one key of pebble 130 is 17 in PyTorch and 18 in the
engine (a flip of `q8` where `127·k + 0.5` falls within float32 noise of an integer). That is
within P4's own key rule (one unit, 3.8e-6 of the entries), but at the initial `τ = 0.1` one unit
moves the fine score by about `|q_c| / 127 / τ ≈ 7e-3`; when pebble 130 is later read with high
mass at the token of that row, its relief differs by up to 3.5e-3 nats per event, and `E` by
5.0e-3 over the stream. The second largest difference (1.3e-3, pebble 35) comes from pebble 67,
read with it and holding the other flipped entry; at the position concerned the PyTorch value
of `log p^o` agrees with a float64 recomputation of the same read to 3e-7, the engine's differs
by 1.3e-3. No reduction order removes such flips, so the two P4
rules are not independent; docs/SPEC-NOTES.md note 55 leaves the choice to the owner (a looser
E bound, or the bound over pebbles whose keys are identical). The q8_0 run flips two entries too
(`log p^o` then differs by up to 1.8e-2 at one position), yet the largest difference of E stays
at 3.05e-4, within the bound.

### P5 in detail

All in-band events are credits whose relief is within 1e-3 of `ε = 0.05` (the fixture's
declared default, not the derived value of §2.9); the write gate is never within 1e-3 of `Q`.
On the random fixture the reliefs crowd near zero, so 2.0% (f32) and 1.6% (q8_0) of the events
hold such a credit. The guard-band hook (`poucet parity dump --force`) forces those events to the
reference decision: 10 (8) events forced, 0 decisions changed, 500/500 events identical to the
reference. Without forcing the run already ends with the same earned set (and the same decisions
at every event). The 0.5% bound is a property of the derived `ε` and of a trained model; it
cannot be judged on a random fixture and is reported, not tuned.

### P7 relaxed in detail

The relaxed-SIMD build fuses multiply-adds, so its float results differ from the SIMD128 build by
1e-5 (logits 1.6e-5 and 1.5e-5, reads 1.1e-5 and 1.2e-5). In the q8_0 run that is enough to flip
one int8 key entry of pebble 106, and the same mechanism as P4 gives relief differences of 3.8e-3
nats; every decision is still identical. The baseline SIMD128 build, the one the page loads when
relaxed SIMD is absent, is bit-identical to native.

### X0 in detail

1. `poucet fixture` → `neoteny.export.gguf.load_gguf` → `Base.export()`: identical bytes (f32 and
   q8_0 fixtures, 1,085,376 and 363,456 bytes).
2. The engine's `state.pbs` after stream A → `read_pbs` → `write_pbs`: identical bytes.
3. A fresh PyTorch `Poucet(FIXTURE)` with a tokenizer trained by `tokenizers`, exported in f32 and
   q8_0 → `poucet rewrite` (`GgufWriter::from_gguf`): identical bytes; the engine loads both.
4. The q8_0 export loaded back (the canonical base of SPEC §8.1) and exported again: identical.
5. A day run in PyTorch on that canonical base → `write_pbs` → engine restore → snapshot:
   identical bytes.

### P6 in detail

Byte-identical: WebAssembly's state after stream A restored and snapshot by the native engine,
by WebAssembly and by Python; the native and WebAssembly states after stream A and after stream
B; the fixed store of P3 restored by each implementation. The WebAssembly state after A, loaded
natively, in WebAssembly and in PyTorch, then 120 events of stream B: identical decisions at
every event in the three, max \|Δrelief\| 2.6e-5 (f32) and 6.4e-4 (q8_0) between PyTorch and the
engine.

## 2. The harness

```
scripts/parity.sh [--type f32|q8_0] [--out DIR] [--wasm-pkg DIR] [--known-failures P4,P5,...]
```

1. `poucet fixture`, `poucet stream`, `poucet store` write the base, a stream and the fixed store;
2. `python -m neoteny.parity.dump inputs` writes the strings, sequences and streams A and B;
3. `python -m neoteny.parity.dump run` (PyTorch), `poucet parity dump` (native) and
   `node scripts/parity_wasm.mjs` (WebAssembly, SIMD128 and relaxed builds of
   `scripts/build_wasm.sh`) write the dumps of §3 for A (`a/`), the reads (`read/`) and B on the
   WebAssembly state (`b/`);
4. `python -m neoteny.parity.dump force` and `poucet parity dump --force` give the forced run of P5;
5. `python -m neoteny.parity.dump x0` and `poucet rewrite` give the files of X0;
6. `python -m neoteny.parity.compare --dir DIR` checks every gate, prints one line per gate and
   writes `report.json`; its exit status is 1 if a gate fails, unless every failing gate is listed
   in `--known-failures` (CI lists P4, P5 and P7-relaxed, the failures above, so that any other
   gate turning red fails the job).

The PyTorch base is `neoteny.export.gguf.load_gguf` of the engine's file (every tensor
dequantised to fp32, the canonical base rule of SPEC §8.1), its tokenizer the `tokenizers`
pipeline of `neoteny/tokenizer.py` rebuilt from the GGUF tokenizer keys; the day is
`neoteny.day.Day`; states go through `neoteny/export/pbs.py`.

## 3. Dump formats

Formats produced by `poucet parity dump` (native), by `parityDump` of the poucet-web module
(WebAssembly; both call `poucet_engine::parity::dump`) and by `neoteny/parity/dump.py run`
(PyTorch), for `neoteny/parity/compare.py`. Floats in JSON are printed in their shortest
round-trip form, so a JSON value read back as float32 has the exact bits the engine computed;
`null` stands for a non-finite value.

```
poucet parity dump --model M.gguf [--habit H.gguf] [--state S.pbs] --out DIR
                   [--strings STR.jsonl] [--tokens SEQS.txt] [--stream STREAM.jsonl]
                   [--force FORCE.jsonl]
poucet rewrite --model M.gguf --out-model OUT.gguf [--state S.pbs --out-state OUT.pbs]
poucet store --model M.gguf --out S.pbs [--pebbles N] [--seed N] [--unix T]
node scripts/parity_wasm.mjs --pkg target/wasm-pkg/node --model M.gguf --out DIR [same inputs]
```

The habit is applied first, then the state is restored (re-keyed if its base differs).
`poucet rewrite` writes a GGUF file again from its parsed form, and a PBS1 file by restoring it on
that base and taking a snapshot (gate X0). `poucet store` fills a store with seeded random cues
and spans and keys it from their text (the fixed store of P3).

### Inputs

- **Strings** (`--strings`, P1): one JSON value per line, either a string or `{"text": "..."}`.
  The CLI does **not** apply NFC: pass NFC strings (the web module's `tokenize` normalises with
  `String.prototype.normalize("NFC")`, its `parityDump` does not, like the CLI).
- **Sequences** (`--tokens`, P2–P3): one sequence per line, token ids separated by spaces, commas or
  tabs. Each sequence runs in a fresh context; nothing is prepended (put `0` first for `<|bos|>`).
  Sequences longer than the context trigger context shifts (§9.3).
- **Stream** (`--stream`, P4–P6): JSON lines `{"origin": "world"|"user"|"parent", "unix": <int>,
  "text": "...", "learn": true|false}`. `unix` sets the clock before the line (if absent, the
  previous value is kept); `learn` defaults to true. Each line is cut into events (§2.5) and fed in
  order, in one running context that starts with `<|bos|>`. `poucet stream --out f.jsonl` writes a
  seeded example.
- **Forcing** (`--force`, P5): one line per forced event, `{"event": i, "write": true|false|null,
  "credits": [[pebble, "positive"|"harm"|"small"], ...]}`, with `i` counted from 0 over the
  stream's events. The write gate and the branch of step 2 of the listed pebbles take the given
  values instead of the engine's own.

### Outputs (in `--out DIR`)

| File | When | Content |
|---|---|---|
| `manifest.json` | always | `base_sha256`, `vocab_size`, `kernel_order` (`lane4`, `index` for the `scalar-reference` build, `torch` for PyTorch), `restored_sha256`, and `strings`, `sequence_lengths`, `state_sha256`, `forced_events`, `forced_changes` when the matching input was given; `wasm_relaxed_simd` from Node |
| `restored.pbs` | always | the snapshot taken right after loading (and restoring): equals the restored file byte for byte (P6) |
| `tokens.jsonl` | `--strings` | one `{"ids": [...]}` per input line |
| `logits.f32` | `--tokens` | little-endian f32, `[Σ len][V]`: for each sequence, for each position `t`, the closed-book logits predicting token `t+1` |
| `reads.jsonl` | `--tokens` and a non-empty store | one line per sequence and position `t < len − 1` (see below) |
| `events.jsonl` | `--stream` | one line per event (see below) |
| `written.jsonl` | `--stream` | one line per pebble written: `{"id", "keys"}`, the hex of its int8 address then keys after the stream line that wrote it (`null` if that line erased it) |
| `state.pbs` | `--stream` | the store after the stream (docs/STORE.md) |
| `pebbles.jsonl` | `--stream` | one line per pebble: ledger fields, `cue`, `span`, decoded `text` |

`reads.jsonl` line (the read that predicts token `t+1` of sequence `seq`):

```json
{"seq":0,"t":5,"gold":117,"read":[12,40],"addr":[0.61,0.58],"log_po":-3.2,"log_pc":-4.1,
 "loo":[-3.9,-3.3],"item_mass":[0.08,0.02],"mass":0.10}
```

`read` are pebble ids in read-set order (address score descending, id ascending, conflict losers
removed); `addr` their address scores; `loo[i]` is `log p^{o,−read[i]}(gold)`; `item_mass[i]` is
`Σ_j α_{i,j}`; `mass` is `m_t`. The engine floors probabilities at `f32::MIN_POSITIVE` before the
log; PyTorch works in log space (they differ only when a probability underflows float32).

`events.jsonl` line:

```json
{"event":3,"tokens":16,"origin":"world","learn":true,"surprise":74.97,"need":64.96,
 "threshold":57.81,"wrote":3,"credited":[{"pebble":1,"relief":64.96,"distinct":true,"shadow":false}],
 "reinstated":null,"erased":[],"to_reserve":[1],"superseded":[1],"min_margin":17.16,
 "reads":[[],[1],[1]],"log_po":[-5.1,-0.2,-0.3],"log_pc":[-5.1,-7.9,-6.4]}
```

`threshold` is the write threshold `Q` before the event (`null` while the ring is empty);
`min_margin` is the smallest distance of a decision statistic to its threshold in the event
(`|g − Q|` for the write gate, `| |u| − ε |` for each credit), for the guard band of P5 (`null` if
the event made no such decision). `reads`, `log_po` and `log_pc` give, for each position of the
event, its read set and `log p^o`, `log p^c` of the gold token.

## 4. Native against WebAssembly

`crates/poucet-engine/tests/replay_golden.rs` hashes the fixture, a replay of a scripted stream
(`events.jsonl` lines and the final snapshot), the logits of four sequences and their read dump,
and compares them with `tests/golden/replay.txt`. It passes natively (aarch64 NEON, x86_64 in CI)
and under `wasm32-unknown-unknown` in Node, so the three builds agree bit for bit at fixture scale.
P7 above checks the same through the dumps. `scripts/bench.sh` checks it on a random Poucet-30
(8.4M logits: SIMD128 identical to native, relaxed SIMD within the P7 bound).
