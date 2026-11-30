# Reuse of skycmd in the Rust engine

skycmd (`https://github.com/maxgfr/skycmd`, Apache-2.0, same owner) was read at commit
`57993c58e7b3da78e64f674b10ed230921cd647a`: `crates/sky-gguf`, `crates/sky-infer` (`kernels.rs`,
`quant.rs`, `wasm.rs`, `s2/memory.rs`, `s2/engine.rs`), `crates/sky-web` and
`scripts/build-wasm.sh`.

## Copied

| skycmd | neoteny | Changes |
|---|---|---|
| `crates/sky-gguf` (all files: `lib.rs`, `reader.rs`, `writer.rs`, `dtype.rs`, `bin/gguf-inspect.rs`, `bin/gguf-set.rs`, `tests/roundtrip.rs`) | `crates/poucet-gguf` | Crate renamed. `gguf-set` examples rewritten for Poucet keys. Added `GgufWriter::without_alignment_key()` (no `general.alignment` key, as `gguf.GGUFWriter` does for the default alignment) and `GgufWriter::from_gguf()` (byte-for-byte rewrite of a packed file, for gate X0). String-array metadata was already supported (`OwnedValue::strings`, `Array::strings`), so nothing was added for the tokenizer. Attribution in `crates/poucet-gguf/README.md` and `NOTICE`. |

## Adapted

| skycmd | neoteny | What was taken, what changed |
|---|---|---|
| `sky-infer/src/kernels.rs`: the per-target `simd` modules (`zero`, `load`, `fma`, `hsum`), the `f32x4.relaxed_madd` switch on `target_feature = "relaxed-simd"`, R × C register tiles over `[out][in]` weights | `poucet-core/src/kernels.rs` | Same structure (one lanes module per target, tiles of independent accumulators). Changed to the fixed reduction order of SPEC §9.3: one 4-lane accumulator per output, `(l0 + l1) + (l2 + l3)`, tail added in index order, multiply and add rounded separately (skycmd used 4 accumulators per dot and fused on NEON), so that the SIMD128, NEON and portable builds give the same bits and a batched forward equals a token-by-token one. No int8/Q8 products: skycmd's finding that f32 kernels beat packed kernels on small matrices in browsers is followed (Q8_0 is dequantised at load). |
| `sky-infer` `[package.metadata.wasm-pack]` wasm-opt flags and `scripts/build-wasm.sh` (two builds, SIMD128 and relaxed SIMD, one shared JS glue checked with `cmp`) | `scripts/build_wasm.sh` | Same two-artefact scheme and glue check; calls `cargo build` + `wasm-bindgen` + `wasm-opt -O3` directly instead of `wasm-pack`; adds Node builds for tests and benchmarks and prints raw / gzip / brotli sizes. |
| `sky-web/tests/parity.rs` (the same test natively and under `wasm-pack test --node`, expected values written by the native run behind an environment variable) and `sky-web/bench/parity-node.mjs` (WASM against native dumps in Node, max abs diff) | `poucet-engine/tests/replay_golden.rs`, `scripts/bench.sh` | Same pattern; the golden file holds SHA-256 digests of the replay, logits and reads instead of probabilities, because the target here is bit identity, not 1e-5. Run with `wasm-bindgen-test-runner` through `.cargo/config.toml`. |
| `sky-web/src/lib.rs`, `sky-infer/src/wasm.rs`: thin `#[wasm_bindgen]` wrappers over a native Rust API, errors as `JsError` | `poucet-web/src/lib.rs` | Same split (all logic in `poucet-engine`, usable natively; the web crate only converts). Objects are built with `js_sys::Reflect` instead of serde/JSON strings, since the web crate may depend only on `wasm-bindgen` and `js-sys`. |

## Consulted only

| skycmd | Why not reused |
|---|---|
| `sky-infer/src/s2/memory.rs` (a per-stream fast-weight state `S`, read and written at inference, serialised with the stream) | Reference for the shape of a mutable per-stream memory next to frozen weights. Its dense `S` matrix is not reused (SPEC §0.4): the pebble table is the factored, slot-wise form, with its own ledger and the PBS1 file. |
| `sky-infer/src/s2/engine.rs` (cached static stream, early exits) | Consulted for the engine/session split and the parity harness that reached 9.5e-7; Poucet has no static stream or exits. |
| `sky-infer/src/quant.rs` | Q8_0 decode at load comes from `poucet-gguf::dequantize` (the same ggml formats). |
| `sky-infer/src/kernels.rs` `fast_exp`, `erf`, `gelu`, `softmax` | Replaced by `poucet-core/src/math.rs`: deterministic f32 `exp`, `ln`, `tanh`, `sin`, `cos` (Cephes polynomials, no platform libm) because native and WebAssembly must agree bit for bit; the MLP activation is `silu` (llama SwiGLU, SPEC amendment 1) built on that `exp`. |
| `sky-infer/src/tokenizer` | Different tokenizer (Poucet is byte-level BPE with the line prefix space and the punctuation pre-tokens of SPEC §3.4 and Amendments 2–3, written from scratch). |
| `sky-web/src/session.rs`, `router.rs` | Game and router sessions; only the idea of one wasm module owning all state was kept. |
