# M0: the Rust engine, native and WebAssembly

Issue #2. What was built, how it was tested, and how fast it runs on the owner's Mac against the
targets of SPEC §9.6. Everything here is measured on a **randomly initialised** Poucet-30, so it
says nothing about what the model knows, only about the cost of running it.

## 1. What exists

| Crate | Contents |
|---|---|
| `poucet-gguf` | GGUF v3 reader and writer, vendored from skycmd (docs/REUSE.md), plus a byte-exact rewrite |
| `poucet-core` | fp32 kernels with a fixed reduction order (index order, or 4 lanes on SIMD128 / NEON / portable), deterministic `exp`/`ln`/`tanh`/`sin`/`cos`, RMSNorm, RoPE, attention over a KV cache, `silu` and the SwiGLU product, softmax, `unit`, `q8`, load-time decoding (F32, F16, BF16, Q8_0, Q4_0), sampler |
| `poucet-engine` | model with the context shift, byte-level BPE with the line prefix space and punctuation pre-tokens (`line-prefix-punct-v3`, Amendments 2–3), port (addresses, keys, top-K, sentinel mixture, exact leave-one-out), store, ledger, conflict rule, day loop (events, credit, distinctness, shadow relief, erase/retire, ring write gate, reinstatement, eviction, parent expiry), three-way readout, habit files, PBS1 state with CRC32, SHA-256, fixture builder, replay and parity dumps, benchmarks |
| `poucet-cli` | `poucet run`, `replay`, `parity dump`, `bench`, `fixture`, `stream`, `info`, `rewrite`, `store` |
| `poucet-web` | the `Poucet` class of SPEC §9.4 (wasm-bindgen), plus `bench`, `replayDigest`, `dumpLogits`, `parityDump`, `relaxedSimd` |

Scripts: `scripts/build_wasm.sh` (the SIMD128 artefact, plus the opt-in relaxed-SIMD one with
`--with-relaxed` since Amendment 6; one JS glue, Node builds),
`scripts/bench.sh` (this report's numbers), `scripts/parity.sh` (the parity gate of §10 across
PyTorch, native and WebAssembly; results in docs/PARITY.md). Formats: docs/GGUF.md, docs/STORE.md, docs/PARITY.md. Decisions on
ambiguous points: docs/SPEC-NOTES-ENGINE.md.

The only `unsafe` code is the NEON lanes module of `poucet-core/src/kernels.rs` (four register
intrinsics and one load from a `&[f32; 4]`): stable Rust exposes NEON only as `unsafe fn`s, and
without it LLVM left the 4-lane loop scalar (matrix-vector products at 12 GFLOP/s instead of
about 45 GFLOP/s natively). The WebAssembly path is safe code.

## 2. Tests (no Python involved)

`cargo test --workspace` natively, and `cargo test --target wasm32-unknown-unknown -p poucet-core
-p poucet-engine -p poucet-web` in Node 24 through `wasm-bindgen-test-runner`; both run in CI
(`.github/workflows/ci.yml`, green on the branch, including x86_64 Linux).

| Test | What it shows | Native | WASM (Node) |
|---|---|---|---|
| X0, Rust side | the fixture (SPEC §2.2 test column with amendment 1: d 64, 2 + 2 blocks, 2 heads, SwiGLU MLP 192, vocabulary 512, context 64; 287,744 parameters) written by poucet-gguf parses and is rewritten byte for byte; no `general.alignment` key (as `gguf.GGUFWriter`) | pass | pass |
| Kernels | SIMD (NEON / SIMD128) against the index-order scalar reference within 1e-5·√k; SIMD equals the 4-lane definition bit for bit; matrix products equal single dot products bit for bit; deterministic math pinned to the same bits on every target | pass | pass |
| Forward | a batched forward equals a token-by-token forward bit for bit; the context shift equals a fresh recomputation of the kept half | pass | pass |
| Port | the open-book distribution sums to 1; leave-one-out equals a recomputation with the pebble deleted from the store; batched keys equal one key at a time | pass | pass |
| Day loop | on a seeded 6-day stream (facts, returns in other frames, noise, boilerplate, parent and non-learning events): writes, credits, positive relief, earned pebbles with returns, at most 4 returns sorted by relief, live and reserve caps respected, day counter, determinism of two runs | pass | pass |
| Rules | verbatim repetition is never a distinct return; conflict reads only the winner and credits the most recent loser in shadow; a released pebble is reinstated as lapsed; a harmful quarantine pebble is erased; eviction respects the cap and pins | pass | pass |
| P6, Rust side | snapshot → restore → snapshot byte-identical; a corrupt file is refused (CRC); a store from another base is re-keyed | pass | pass |
| Habit | `W + (alpha/r)·B·A`; idempotent re-application; wrong base refused; folded and released ids applied | pass | pass |
| API | the `Poucet` class end to end (load, info, tokenize/detokenize, teach, feed, generate with a stopping callback, pebbles, pin, snapshot/restore/stateHash, exportDay, applyHabit, forget, errors) | n/a | pass |
| **Native = WASM** | digests of the fixture, a full replay (every event report and the final snapshot), logits and read dumps equal `tests/golden/replay.txt` | pass (aarch64 NEON, x86_64) | pass (SIMD128) |

On the random Poucet-30 (`scripts/bench.sh`), 4 sequences × 256 tokens, 8,388,608 logits
(SwiGLU backbone of amendment 1; the GELU backbone of M0 gave 0 / 100% and 2.6e-5 / 5%):

| P7 on Poucet-30 | max abs diff against native | bit-identical | bound |
|---|---|---|---|
| WASM SIMD128 | 0 | 100% | 1e-5 |
| WASM relaxed SIMD | 4.2e-5 | 3% | 5e-4 |

## 3. Performance against SPEC §9.6

Machine: Apple M5 MacBook, macOS, one thread. Native: `cargo build --release` (LTO, NEON).
WebAssembly: `scripts/build_wasm.sh` artefacts under **Node 24.22 (V8, Chrome's engine)**; neither
Chrome nor Safari was driven for this report. Model: random Poucet-30 with the GELU MLP of M0
(§3.1 has the re-run after amendment 1), Q8_0 file (32.1 MB),
dequantised to fp32 at load (29,697,408 parameters, 119 MB of weights). Generation is greedy, 128
tokens after a short prompt. The Mac was shared with other jobs during the runs, so each overhead
is the median ratio of 7 interleaved (without, with) pairs and each speed the best of those runs;
the table is the cleanest of four full runs of `scripts/bench.sh`. Runs made while the machine
was busiest went as low as 175–200 tokens/s for generation on every build, still six times the
target.

| Quantity | Target | Native | WASM SIMD128 | WASM relaxed SIMD | Status |
|---|---|---|---|---|---|
| Generation, Poucet-30 Q8_0, single thread | ≥ 30 tokens/s | 286 tokens/s | **299 tokens/s** | 305 tokens/s | met, ×10 (Node, not Chrome/Safari) |
| Same on a 2020-class x86 laptop | ≥ 12 tokens/s (reported) | — | — | — | not measured (no such machine) |
| Port overhead at 2,048 live pebbles, generation | ≤ 5% of token time | 1.5% (read alone: 18.5 µs, 0.5%) | 0.9% (read alone: 17.6 µs, 0.5%) | 2.5% (17.2 µs, 0.5%) | met |
| Port + ledger overhead at 2,048 live pebbles, day (teacher-forced events, against a bare forward of the same events) | ≤ 5% (stricter reading) | 11% | 14% | 18% | **not met** in this reading; 0.13 ms per token, about 4% of a generated token's time |
| Writing a pebble | ≤ 2 ms | 0.08 ms | 0.08 ms | 0.06 ms | met |
| Snapshot of a full live store (2,048 full pebbles, 9.9 MB) | ≤ 100 ms | 18 ms | 22 ms | 22 ms | met |
| Snapshot of live + full reserve (2,048 + 8,192, 49.4 MB) | — | 91 ms | 108 ms | 115 ms | reported |
| Restore of live + full reserve | — | 93 ms | 114 ms | 118 ms | reported |
| Load with a warm cache (parse, SHA-256, dequantise; bytes already in memory) | ≤ 3 s | 94 ms | 114 ms | 112 ms | met (OPFS read not included) |
| `.wasm` size, compressed | ≤ 1 MB | — | 341 KB raw, 151 KB gzip -9, 124 KB brotli | same | met |

Teacher-forced throughput (the day reading a text): 887 tokens/s bare forward and 797 tokens/s
with the full day natively; 916 and 809 in WASM SIMD128; 1,344 and 1,136 with relaxed SIMD.

Notes on the numbers:

- Generation is bound by streaming 119 MB of fp32 weights per token; WebAssembly SIMD128 runs at
  native speed here because the native path also keeps multiply and add separate (to stay
  bit-identical) and both are memory-bound. Relaxed SIMD helps batched (teacher-forced) work by
  about 45% and generation little.
- The day overhead comes from per-event work that a bare forward does not do: the leave-one-out
  softmaxes, the recurrence scan, crediting with bigram Jaccard, the write (keys of 32 positions),
  rebuilding the dequantised live-address cache after the store changes, and eviction at the cap.
  The read itself is 0.5% of a token. If the stricter reading of §9.6 is the one that counts,
  the next steps are an incremental address cache and batching the leave-one-out over positions.
- The 30 tokens/s gate (W4) must still be measured in Chrome and Safari with the real child;
  Node's V8 is the engine Chrome uses, Safari's JavaScriptCore is not.

### 3.1 After amendment 1 (SwiGLU MLP, issue #7)

The table above was measured on the GELU backbone of M0 (`f` 2048). The backbone is now llama
SwiGLU with `f` 1408: three `[1408, 512]`-sized matrices per block instead of two
`[2048, 512]` ones, so 30,221,696 parameters (+1.8%), 121 MB of fp32 weights and a 32.7 MB Q8_0
file. A short re-run (no training, random weights) on the same Mac, which was busier than for the
M0 table:

- Same session, native, three interleaved (GELU, SwiGLU) pairs of `poucet bench`: generation
  252–258 against 250–259 tokens/s (no measurable change; it is bound by streaming the weights,
  which grew by 1.8%), teacher-forced forward 786–865 against 839–929 tokens/s (+7%, probably
  because `silu` needs one `exp` where `gelu_tanh` needed a `tanh` and more multiplies), load 91–117 ms against
  93–106 ms.
- Two `scripts/bench.sh` runs on the SwiGLU model (speeds: the better of the two; overheads: the
  range):

| Quantity | Target | Native | WASM SIMD128 | WASM relaxed SIMD |
|---|---|---|---|---|
| Generation, single thread | ≥ 30 tokens/s | 259 tokens/s | 244 tokens/s | 268 tokens/s |
| Port read at 2,048 live pebbles | ≤ 5% of token time | 23 µs, 0.6% | 24 µs, 0.6% | 29 µs, 0.7% |
| Port + ledger overhead, day (stricter reading) | ≤ 5% | 12–13% | 12–13% | 19–24% |
| Teacher-forced, bare forward / full day | — | 908 / 808 tokens/s | 844 / 744 tokens/s | 1,268 / 1,063 tokens/s |
| Writing a pebble | ≤ 2 ms | 0.08 ms | 0.10 ms | 0.07 ms |
| Snapshot, full live store (9.9 MB) | ≤ 100 ms | 19 ms | 25 ms | 26 ms |
| Snapshot / restore, live + full reserve (49.4 MB) | — | 93 / 96 ms | 124 / 133 ms | 130 / 137 ms |
| Load with a warm cache | ≤ 3 s | 102 ms | 130 ms | 125 ms |
| `.wasm` size, compressed | ≤ 1 MB | — | 343 KB raw, 151 KB gzip -9, 124 KB brotli | same |

Every target met in the M0 table is still met with a wide margin (generation ×8 the target on a
busy machine); the stricter day-overhead reading is still not met, as before. Single runs on this
shared machine vary by about 15% (the first run gave 723 tokens/s for the WASM SIMD128 forward,
the second 844), so only the same-session native comparison above measures the change itself.

## 4. Not done in this issue

- Python sides of X0, P1–P6 and P8–P9 (another agent writes `neoteny/export`, `neoteny/parity`);
  `scripts/parity.sh` calls them when they exist. (Done in issue #14 for X0 and P1–P7; P8 and P9
  remain. docs/PARITY.md.)
- Guard-band forcing of P5: events report `min_margin`, but no decision-forcing hook exists yet.
  (Done in issue #14: `poucet parity dump --force`.)
- Chrome/Safari runs, the x86 laptop figure, OPFS persistence and the Worker glue (`web/`, M6).
