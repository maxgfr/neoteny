#!/usr/bin/env bash
# Parity gate of SPEC §10 (stub: the Rust half is wired, the Python half is called when present).
#
#   1. reference dumps from PyTorch on CPU fp32   neoteny/parity/dump.py      (Python side)
#   2. native dumps                               poucet parity dump          (this repository)
#   3. WebAssembly against native, bit for bit    cargo test --target wasm32-unknown-unknown
#   4. comparison against the thresholds P1–P9    neoteny/parity/compare.py   (Python side)
#
# Usage: scripts/parity.sh [--model M.gguf] [--state S.pbs] [--strings STR.jsonl]
#                          [--tokens SEQS.txt] [--stream STREAM.jsonl] [--out DIR]
# Without --model the 0.25M fixture is built by the CLI, and a scripted stream is generated.
# Dump formats: docs/PARITY.md.
set -euo pipefail
cd "$(dirname "$0")/.."

out=target/parity
model="" state="" strings="" tokens="" stream=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model=$2; shift 2 ;;
    --state) state=$2; shift 2 ;;
    --strings) strings=$2; shift 2 ;;
    --tokens) tokens=$2; shift 2 ;;
    --stream) stream=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$out"
cargo build --release -p poucet-cli >&2
cli=target/release/poucet
if [[ -z "$model" ]]; then
  model=$out/fixture.gguf
  $cli fixture --out "$model" >&2
fi
if [[ -z "$stream" ]]; then
  stream=$out/stream.jsonl
  $cli stream --out "$stream" >&2
fi

args=(--model "$model" --stream "$stream")
[[ -n "$state" ]] && args+=(--state "$state")
[[ -n "$strings" ]] && args+=(--strings "$strings")
[[ -n "$tokens" ]] && args+=(--tokens "$tokens")

# 1. Python reference dumps (written by the Python side; skipped until it exists)
if [[ -f neoteny/parity/dump.py ]]; then
  uv run python -m neoteny.parity.dump "${args[@]}" --out "$out/torch"
else
  echo "neoteny/parity/dump.py not found: skipping the PyTorch reference dumps" >&2
fi

# 2. native dumps
rm -rf "$out/native"
$cli parity dump "${args[@]}" --out "$out/native"

# 3. WebAssembly = native, bit for bit, on the fixture replay (golden digests)
cargo test --release --target wasm32-unknown-unknown -p poucet-engine --test replay_golden

# 4. comparison
if [[ -f neoteny/parity/compare.py && -d "$out/torch" ]]; then
  uv run python -m neoteny.parity.compare --reference "$out/torch" --candidate "$out/native"
else
  echo "neoteny/parity/compare.py or the reference dumps missing: comparison skipped" >&2
fi
echo "native dumps in $out/native"
