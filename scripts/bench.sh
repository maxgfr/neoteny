#!/usr/bin/env bash
# Benchmarks of SPEC §9.6 on a randomly initialised Poucet-30 (d 512, 8 blocks, vocabulary 8192,
# Q8_0), natively and in WebAssembly under Node (SIMD128 and relaxed SIMD), plus the native/WASM
# logits comparison of P7 on that model.
#
# Usage: scripts/bench.sh [--model M.gguf] [--tokens N] [--skip-build]
# Output: one JSON line per engine, then the P7 differences.
set -euo pipefail
cd "$(dirname "$0")/.."

model=""
tokens=128
build=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model=$2; shift 2 ;;
    --tokens) tokens=$2; shift 2 ;;
    --skip-build) build=0; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

mkdir -p target/bench
if [[ $build == 1 ]]; then
  cargo build --release -p poucet-cli >&2
  scripts/build_wasm.sh --with-relaxed >&2
fi
cli=target/release/poucet
if [[ -z "$model" ]]; then
  model=target/bench/poucet30-random.q8_0.gguf
  [[ -f $model ]] || $cli fixture --size poucet30 --out "$model" >&2
fi

echo "== native ($(uname -m))"
$cli bench --model "$model" --tokens "$tokens"

# P7 on this model: the same sequences natively and in WebAssembly
seqs=target/bench/seqs.txt
node -e 'let s="";for(let k=0;k<4;k++){const a=[0];let x=12345+k;for(let i=1;i<256;i++){x=(x*1103515245+12345)%2147483648;a.push(8+(x%8000))}s+=a.join(" ")+"\n"}require("fs").writeFileSync(process.argv[1],s)' "$seqs"
rm -rf target/bench/native-dump
$cli parity dump --model "$model" --tokens "$seqs" --out target/bench/native-dump 2>/dev/null

for flavour in node node-relaxed; do
  echo "== wasm ($flavour, Node $(node --version))"
  node - "$model" "$tokens" "$seqs" "target/bench/native-dump/logits.f32" "target/wasm-pkg/$flavour/poucet_web.js" <<'JS'
const fs = require("fs");
const path = require("path");
const [model, tokens, seqs, nativeLogits, pkg] = process.argv.slice(2);
const w = require(path.resolve(pkg));
const base = new Uint8Array(fs.readFileSync(model));
console.log(w.bench(base, Number(tokens), 2048, 8192, () => performance.now()));
const got = w.dumpLogits(base, fs.readFileSync(seqs, "utf8"));
const buf = fs.readFileSync(nativeLogits);
const want = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
let maxd = 0, same = 0;
for (let i = 0; i < want.length; i++) {
  const d = Math.abs(got[i] - want[i]);
  if (d > maxd) maxd = d;
  if (Object.is(got[i], want[i])) same++;
}
console.log(JSON.stringify({ relaxed: w.relaxedSimd(), logits: want.length,
  max_abs_diff_vs_native: maxd, bit_identical_fraction: same / want.length }));
JS
done
