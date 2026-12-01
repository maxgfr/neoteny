#!/usr/bin/env bash
# Parity gate of SPEC §10 at fixture scale: PyTorch against the native engine against WebAssembly.
#
#   scripts/parity.sh [--type f32|q8_0] [--out DIR] [--wasm-pkg DIR] [--webslm DIR]
#                     [--webslm-quant f32|q8] [--webslm-activations quantized|f32]
#
# Builds the fixture base (`poucet fixture --type T`), a scripted stream and a fixed store of 2,048
# pebbles with the engine, generates the inputs (neoteny/parity/dump.py inputs), then dumps:
#   torch/    PyTorch on CPU fp32, the reference     python -m neoteny.parity.dump run
#   native/   the engine                             poucet parity dump
#   wasm/     the engine in WebAssembly (SIMD128)    node scripts/parity_wasm.mjs (poucet-web)
#   wasm-relaxed/  the opt-in relaxed-SIMD build      idem (reported by P7, not gated; skipped
#                                                    when the package has no node-relaxed build)
#   webslm/   the browser path (Amendment 1)          node scripts/parity_webslm.mjs: the backbone in
#             with --webslm DIR only                 webslm from the Hugging Face export of the
#                                                    fixture, the port in poucet-web (gate PW)
# for P1, P2, P4, P5 (a/), P3 (read/) and P6 (b/: stream B on the state WebAssembly saved after
# stream A), runs gate X0 (neoteny/parity/dump.py x0, then `poucet rewrite`), and checks every
# gate with neoteny/parity/compare.py (exit status 1 on a failure). Formats: docs/PARITY.md.
# Without --wasm-pkg the WebAssembly packages are built with scripts/build_wasm.sh --with-relaxed.
# --webslm names an installed webslm package (the npm package of web/package.json, e.g.
# web/node_modules/webslm). webslm loads the export's f32 weights as they are (--webslm-quant f32,
# the default) or quantised to Q8_0 at load (q8), multiplied by f32 activations or by activations
# quantised once per matmul (--webslm-activations; webslm's default is quantized).
# What each gate binds follows SPEC §10 with Amendment 6 (docs/AMENDMENTS.md); at fixture scale
# P5's near-threshold rate is reported only.
set -euo pipefail
cd "$(dirname "$0")/.."

type=f32
out=target/parity
pkg=""
webslm=""
wquant=f32
wact=quantized
while [[ $# -gt 0 ]]; do
  case "$1" in
    --type) type=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --wasm-pkg) pkg=$2; shift 2 ;;
    --webslm) webslm=$2; shift 2 ;;
    --webslm-quant) wquant=$2; shift 2 ;;
    --webslm-activations) wact=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
d=$out/$type
rm -rf "$d"
mkdir -p "$d"

cargo build --release -p poucet-cli >&2
cli=target/release/poucet
py=(uv run --frozen python -m)
if [[ -z "$pkg" ]]; then
  scripts/build_wasm.sh --with-relaxed >&2
  pkg=target/wasm-pkg
fi

# the base, the stream and the fixed store of P3, all written by the engine
$cli fixture --type "$type" --out "$d/fixture.gguf" >&2
$cli stream --out "$d/stream-base.jsonl" --days 40 --facts 4 >&2
$cli store --model "$d/fixture.gguf" --pebbles 2048 --out "$d/store.pbs" >&2
"${py[@]}" neoteny.parity.dump inputs --model "$d/fixture.gguf" --stream-base "$d/stream-base.jsonl" --out "$d/in"

in=$d/in
dump() { # <impl> <dir> <args...>
  local impl=$1 dir=$2
  shift 2
  case "$impl" in
    torch) "${py[@]}" neoteny.parity.dump run "$@" --out "$dir" ;;
    native) $cli parity dump "$@" --out "$dir" >&2 ;;
    wasm) node scripts/parity_wasm.mjs --pkg "$pkg/node" "$@" --out "$dir" ;;
    wasm-relaxed) node scripts/parity_wasm.mjs --pkg "$pkg/node-relaxed" "$@" --out "$dir" ;;
    webslm) node scripts/parity_webslm.mjs --pkg "$pkg/node" --webslm "$webslm" --hf "$d/hf" --quant "$wquant" \
      --activations "$wact" "$@" --out "$dir" ;;
  esac
}

m=(--model "$d/fixture.gguf")
impls=(torch native wasm)
[[ -d "$pkg/node-relaxed" ]] && impls+=(wasm-relaxed)
if [[ -n "$webslm" ]]; then
  # the Hugging Face llama export of the fixture, which webslm loads
  "${py[@]}" neoteny.parity.dump hf --model "$d/fixture.gguf" --out "$d/hf"
  impls+=(webslm)
fi
for impl in "${impls[@]}"; do
  # P1, P2, P4, P5: the strings, the sequences and stream A from an empty store
  dump $impl "$d/$impl/a" "${m[@]}" --strings "$in/strings.jsonl" --tokens "$in/sequences.txt" \
    --stream "$in/stream-a.jsonl"
  # P3: the sequences against the fixed store
  dump $impl "$d/$impl/read" "${m[@]}" --state "$d/store.pbs" --tokens "$in/sequences.txt"
done
# P5: stream A again in the engine with the reference decision forced on the guard-band events
"${py[@]}" neoteny.parity.dump force --reference "$d/torch/a/events.jsonl" --model "$d/fixture.gguf" \
  --out "$in/force.jsonl"
dump native "$d/native/a-forced" "${m[@]}" --stream "$in/stream-a.jsonl" --force "$in/force.jsonl"
# P6: a state saved under WebAssembly, loaded by each implementation, then stream B
b_impls=(torch native wasm)
[[ -n "$webslm" ]] && b_impls+=(webslm)
for impl in "${b_impls[@]}"; do
  dump $impl "$d/$impl/b" "${m[@]}" --state "$d/wasm/a/state.pbs" --stream "$in/stream-b.jsonl"
done

# PW with a habit: the same random rank-16 habit as a habit GGUF (engine) and as a PEFT LoRA
# (webslm), then the sequences' logits (P8 for the browser path)
if [[ -n "$webslm" ]]; then
  "${py[@]}" neoteny.parity.dump habit --model "$d/fixture.gguf" --out "$d/habit"
  dump native "$d/native/habit" "${m[@]}" --habit "$d/habit/habit.gguf" --tokens "$in/sequences.txt"
  dump webslm "$d/webslm/habit" "${m[@]}" --habit "$d/habit/habit.gguf" --adapter "$d/habit/peft" \
    --tokens "$in/sequences.txt"
fi

# X0: the engine's files through Python, and Python's files through the engine
x=$d/x0
"${py[@]}" neoteny.parity.dump x0 --model "$d/fixture.gguf" --state "$d/native/a/state.pbs" \
  --stream-base "$in/stream-a.jsonl" --out "$x"
$cli rewrite --model "$x/py-model.f32.gguf" --out-model "$x/py-model.f32.rust.gguf"
$cli rewrite --model "$x/py-model.q8_0.gguf" --out-model "$x/py-model.q8_0.rust.gguf" \
  --state "$x/py-state.pbs" --out-state "$x/py-state.rust.pbs"
# P1 again with the tokenizer trained by `tokenizers`
dump torch "$d/torch/p1py" --model "$x/py-model.f32.gguf" --strings "$in/strings.jsonl"
dump native "$d/native/p1py" --model "$x/py-model.f32.gguf" --strings "$in/strings.jsonl"

"${py[@]}" neoteny.parity.compare --dir "$d" --report "$d/report.json" --scale fixture
