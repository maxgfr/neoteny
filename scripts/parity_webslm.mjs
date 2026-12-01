#!/usr/bin/env node
// Parity dumps of the browser path (SPEC §10, Amendment 1): the backbone runs in webslm from the
// Hugging Face llama export, and the port, store and day run in the poucet-web module, fed with
// webslm's `hidden_states[n_reader]` and logits. Same files as `poucet parity dump`, so that
// neoteny/parity/compare.py can hold this path to the rules of SPEC §10 with Amendment 6.
//
//   node scripts/parity_webslm.mjs --pkg target/wasm-pkg/node --webslm web/node_modules/webslm
//        --model M.gguf --hf HF_DIR --out DIR [--state S.pbs] [--strings STR.jsonl]
//        [--tokens SEQS.txt] [--stream STREAM.jsonl] [--quant f32|q8] [--activations quantized|f32]
//        [--deterministic 1]
//        [--adapter PEFT_DIR --habit H.gguf]
//
// HF_DIR holds the export of M.gguf (`python -m neoteny.parity.dump hf`). webslm runs on the CPU in
// Node, on this thread (`worker: false`), with its deterministic kernels and the SIMD128 build
// unless told otherwise.
import { createRequire } from "node:module";
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) {
  const k = process.argv[i];
  if (!k.startsWith("--") || i + 1 >= process.argv.length) {
    console.error(`bad argument ${k}`);
    process.exit(2);
  }
  args[k.slice(2)] = process.argv[i + 1];
}
for (const k of ["pkg", "webslm", "model", "hf", "out"]) {
  if (!args[k]) {
    console.error(`--${k} is required`);
    process.exit(2);
  }
}
const require = createRequire(import.meta.url);
const web = require(resolve(args.pkg, "poucet_web.js"));
const webslm = await import(pathToFileURL(resolve(args.webslm, "dist/index.js")).href);
const bytes = (k) => (args[k] ? new Uint8Array(readFileSync(args[k])) : undefined);
const text = (k) => (args[k] ? readFileSync(args[k], "utf8") : undefined);

const hfFiles = {};
for (const f of ["config.json", "generation_config.json", "tokenizer.json", "model.safetensors"]) {
  const p = resolve(args.hf, f);
  if (existsSync(p)) hfFiles[f] = new Uint8Array(readFileSync(p));
}
const config = JSON.parse(new TextDecoder().decode(hfFiles["config.json"]));
const quant = args.quant ?? "f32";
const activations = args.activations ?? "quantized";
const deterministic = (args.deterministic ?? "1") === "1";
const model = await webslm.loadModel(
  { files: hfFiles },
  {
    worker: false,
    device: "cpu",
    quant,
    activations,
    deterministic,
    wasmFlavour: args.flavour ?? "simd",
    contextLength: config.max_position_embeddings,
  },
);
if (args.adapter) {
  // a habit as a PEFT LoRA, merged by webslm (Amendment 1); the habit GGUF below moves the store
  const adapter = {};
  for (const f of ["adapter_config.json", "adapter_model.safetensors"]) {
    adapter[f] = new Uint8Array(readFileSync(resolve(args.adapter, f)));
  }
  await model.applyAdapter({ files: adapter });
}
const info = model.info();
const poucet = web.Poucet.loadPort(bytes("model"));
if (args.habit) poucet.applyHabit(bytes("habit"));
const R = poucet.info().readerBlocks;
const sessions = new Map();
const session = async (lane) => {
  if (!sessions.has(lane)) sessions.set(lane, await model.session());
  return sessions.get(lane);
};
let backboneMs = 0;
async function run(plan, lane) {
  const t0 = performance.now();
  const s = await session(lane);
  for (const seg of plan) {
    const rows = seg.kind === "rows";
    if (seg.fresh) await s.reset();
    const out = await s.score(seg.tokens, { logits: rows ? "all" : "none", hiddenStates: [R] });
    poucet.pushSegment(seg.tokens, out.hidden[R], rows ? out.logits : undefined);
  }
  backboneMs += performance.now() - t0;
}

await run(poucet.planReset(), "main");
poucet.resetContext();
const state = bytes("state");
if (state) {
  await run(poucet.planRestore(state), "scratch");
  poucet.restore(state);
}
const tokens = text("tokens");
const stream = text("stream");
if (tokens) await run(poucet.planParity(tokens, undefined), "scratch");
if (stream) await run(poucet.planParity(undefined, stream), "main");
const files = poucet.parityDump(text("strings"), tokens, stream);
mkdirSync(args.out, { recursive: true });
const manifest = JSON.parse(new TextDecoder().decode(files["manifest.json"]));
manifest.backbone = {
  runtime: "webslm",
  version: JSON.parse(readFileSync(resolve(args.webslm, "package.json"), "utf8")).version,
  backend: info.backend,
  quant: info.quant,
  activations: info.activations,
  deterministic,
  cpu: info.cpu,
  lora: info.lora,
  seconds: backboneMs / 1000,
};
for (const [name, data] of Object.entries(files)) {
  writeFileSync(resolve(args.out, name), name === "manifest.json" ? JSON.stringify(manifest) : data);
}
await model.unload();
console.error(`wrote ${args.out} (webslm ${info.backend}, ${quant}, activations ${info.activations}, deterministic ${deterministic})`);
