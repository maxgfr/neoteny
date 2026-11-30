# Parity dumps and streams of the engine

Formats produced by `poucet parity dump` (native) and by the same functions in WebAssembly
(`crates/poucet-engine/src/parity.rs`), for `neoteny/parity/compare.py` (SPEC §10). Floats in
JSON are printed in their shortest round-trip form, so a JSON value read back as float32 has the
exact bits the engine computed; `null` stands for a non-finite value.

```
poucet parity dump --model M.gguf [--habit H.gguf] [--state S.pbs] --out DIR
                   [--strings STR.jsonl] [--tokens SEQS.txt] [--stream STREAM.jsonl]
```

The habit is applied first, then the state is restored (re-keyed if its base differs).

## Inputs

- **Strings** (`--strings`, P1): one JSON value per line, either a string or `{"text": "..."}`.
  The CLI does **not** apply NFC: pass NFC strings (the web module normalises with
  `String.prototype.normalize("NFC")`).
- **Sequences** (`--tokens`, P2–P3): one sequence per line, token ids separated by spaces, commas or
  tabs. Each sequence runs in a fresh context; nothing is prepended (put `0` first for `<|bos|>`).
  Sequences longer than the context trigger context shifts (§9.3).
- **Stream** (`--stream`, P4–P6): JSON lines `{"origin": "world"|"user"|"parent", "unix": <int>,
  "text": "...", "learn": true|false}`. `unix` sets the clock before the line (if absent, the
  previous value is kept); `learn` defaults to true. Each line is cut into events (§2.5) and fed in
  order, in one running context that starts with `<|bos|>`. `poucet stream --out f.jsonl` writes a
  seeded example.

## Outputs (in `--out DIR`)

| File | When | Content |
|---|---|---|
| `manifest.json` | always | `base_sha256`, `vocab_size`, `kernel_order` (`lane4` or `index` for the `scalar-reference` build), and `strings`, `sequence_lengths`, `state_sha256` when the matching input was given |
| `tokens.jsonl` | `--strings` | one `{"ids": [...]}` per input line |
| `logits.f32` | `--tokens` | little-endian f32, `[Σ len][V]`: for each sequence, for each position `t`, the closed-book logits predicting token `t+1` |
| `reads.jsonl` | `--tokens` and a non-empty store | one line per sequence and position `t < len − 1` (see below) |
| `events.jsonl` | `--stream` | one line per event (see below) |
| `state.pbs` | `--stream` | the store after the stream (docs/STORE.md) |
| `pebbles.jsonl` | `--stream` | one line per pebble: ledger fields, `cue`, `span`, decoded `text` |

`reads.jsonl` line (the read that predicts token `t+1` of sequence `seq`):

```json
{"seq":0,"t":5,"gold":117,"read":[12,40],"addr":[0.61,0.58],"log_po":-3.2,"log_pc":-4.1,
 "loo":[-3.9,-3.3],"item_mass":[0.08,0.02],"mass":0.10}
```

`read` are pebble ids in read-set order (address score descending, id ascending, conflict losers
removed); `addr` their address scores; `loo[i]` is `log p^{o,−read[i]}(gold)`; `item_mass[i]` is
`Σ_j α_{i,j}`; `mass` is `m_t`. Probabilities are floored at `f32::MIN_POSITIVE` before the log.

`events.jsonl` line:

```json
{"event":3,"tokens":16,"origin":"world","learn":true,"surprise":74.97,"need":64.96,
 "threshold":57.81,"wrote":3,"credited":[{"pebble":1,"relief":64.96,"distinct":true,"shadow":false}],
 "reinstated":null,"erased":[],"to_reserve":[1],"superseded":[1],"min_margin":17.16}
```

`threshold` is the write threshold `Q` before the event (`null` while the ring is empty);
`min_margin` is the smallest distance of a decision statistic to its threshold in the event
(`|g − Q|` for the write gate, `| |u| − ε |` for each credit), for the guard band of P5 (`null` if
the event made no such decision).

## Native against WebAssembly

`crates/poucet-engine/tests/replay_golden.rs` hashes the fixture, a replay of a scripted stream
(`events.jsonl` lines and the final snapshot), the logits of four sequences and their read dump,
and compares them with `tests/golden/replay.txt`. It passes natively (aarch64 NEON, x86_64 in CI)
and under `wasm32-unknown-unknown` in Node, so the three builds agree bit for bit at fixture scale.
`scripts/bench.sh` checks the same on a random Poucet-30 (8.4M logits: SIMD128 identical to
native, relaxed SIMD within the P7 bound).
