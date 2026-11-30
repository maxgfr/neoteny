#!/usr/bin/env node
// WebAssembly parity dumps (SPEC §10): the same files as `poucet parity dump`, produced by the
// poucet-web module (`parityDump`) in Node, from the same engine code.
//
//   node scripts/parity_wasm.mjs --pkg target/wasm-pkg/node --model M.gguf --out DIR
//        [--habit H.gguf] [--state S.pbs] [--strings STR.jsonl] [--tokens SEQS.txt]
//        [--stream STREAM.jsonl]
//
// --pkg is a `wasm-bindgen --target nodejs` build (scripts/build_wasm.sh writes the SIMD128 one to
// target/wasm-pkg/node and the relaxed-SIMD one to target/wasm-pkg/node-relaxed).
import { createRequire } from "node:module";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) {
  const k = process.argv[i];
  if (!k.startsWith("--") || i + 1 >= process.argv.length) {
    console.error(`bad argument ${k}`);
    process.exit(2);
  }
  args[k.slice(2)] = process.argv[i + 1];
}
for (const k of ["pkg", "model", "out"]) {
  if (!args[k]) {
    console.error(`--${k} is required`);
    process.exit(2);
  }
}
const require = createRequire(import.meta.url);
const web = require(resolve(args.pkg, "poucet_web.js"));
const bytes = (k) => (args[k] ? new Uint8Array(readFileSync(args[k])) : undefined);
const text = (k) => (args[k] ? readFileSync(args[k], "utf8") : undefined);

const files = web.parityDump(
  bytes("model"),
  bytes("habit"),
  bytes("state"),
  text("strings"),
  text("tokens"),
  text("stream"),
);
mkdirSync(args.out, { recursive: true });
const manifest = JSON.parse(new TextDecoder().decode(files["manifest.json"]));
manifest.wasm_relaxed_simd = web.relaxedSimd();
for (const [name, data] of Object.entries(files)) {
  writeFileSync(resolve(args.out, name), name === "manifest.json" ? JSON.stringify(manifest) : data);
}
console.error(`wrote ${args.out} (relaxed SIMD: ${web.relaxedSimd()})`);
