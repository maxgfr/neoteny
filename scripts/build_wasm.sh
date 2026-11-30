#!/usr/bin/env bash
# Build the browser engine (crates/poucet-web) for WebAssembly (SPEC §9.1 with Amendment 6):
#   poucet_web_bg.wasm          SIMD128 + bulk memory (every current browser): the build the page
#                               loads and the only one under the parity guarantee (gate P7)
#   poucet_web_relaxed_bg.wasm  with --with-relaxed only: the same with relaxed SIMD (fused
#                               multiply-add), an opt-in outside the parity guarantee; it shares
#                               the JS glue but the page never picks it by default
# Node builds (--target nodejs) go to <out>/node (and <out>/node-relaxed) for tests, benchmarks and
# the parity dumps.
#
# Usage: scripts/build_wasm.sh [--out DIR] [--dev] [--with-relaxed]   (default DIR: target/wasm-pkg)
# Needs: rustup target wasm32-unknown-unknown, wasm-bindgen (same version as the crate's
# wasm-bindgen dependency), wasm-opt (binaryen).
set -euo pipefail
cd "$(dirname "$0")/.."

out=target/wasm-pkg
profile=release
relaxed=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) out=$2; shift 2 ;;
    --dev) profile=dev; shift ;;
    --with-relaxed) relaxed=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
cargo_profile_dir=$([[ $profile == dev ]] && echo debug || echo release)
cargo_profile_flag=$([[ $profile == dev ]] && echo "" || echo "--release")

for tool in wasm-bindgen wasm-opt; do
  command -v "$tool" >/dev/null || { echo "$tool not found" >&2; exit 1; }
done
want=$(sed -n 's/^wasm-bindgen = "=\(.*\)"/\1/p' Cargo.toml)
have=$(wasm-bindgen --version | awk '{print $2}')
if [[ -n "$want" && "$want" != "$have" ]]; then
  echo "wasm-bindgen CLI $have does not match the crate's $want: cargo install wasm-bindgen-cli --version $want" >&2
  exit 1
fi

mkdir -p "$out" "$out/node"
rm -rf "$out/node-relaxed"
base_features="+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext,+mutable-globals"
opt_flags=(-O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int
  --enable-sign-ext --enable-mutable-globals --enable-multivalue --enable-reference-types)

build() { # <target dir> <rustflags>
  RUSTFLAGS="-C target-feature=$2" cargo build $cargo_profile_flag --target wasm32-unknown-unknown \
    -p poucet-web --target-dir "$1" >&2
  echo "$1/wasm32-unknown-unknown/$cargo_profile_dir/poucet_web.wasm"
}

# 1. baseline SIMD128
wasm=$(build target/wasm-simd "$base_features")
wasm-bindgen --target web --out-dir "$out" --out-name poucet_web "$wasm"
wasm-bindgen --target nodejs --out-dir "$out/node" --out-name poucet_web "$wasm"
if [[ $profile == release ]]; then
  wasm-opt "${opt_flags[@]}" "$out/poucet_web_bg.wasm" -o "$out/poucet_web_bg.wasm"
  wasm-opt "${opt_flags[@]}" "$out/node/poucet_web_bg.wasm" -o "$out/node/poucet_web_bg.wasm"
fi

# 2. relaxed SIMD (opt-in, same glue, outside the parity guarantee: Amendment 6)
rm -f "$out/poucet_web_relaxed_bg.wasm"
if [[ $relaxed == 1 ]]; then
  wasm=$(build target/wasm-relaxed "$base_features,+relaxed-simd")
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  wasm-bindgen --target web --out-dir "$tmp" --out-name poucet_web "$wasm"
  cmp -s "$out/poucet_web.js" "$tmp/poucet_web.js" || {
    echo "the relaxed build produced a different JS glue" >&2
    exit 1
  }
  if [[ $profile == release ]]; then
    wasm-opt "${opt_flags[@]}" --enable-relaxed-simd "$tmp/poucet_web_bg.wasm" -o "$out/poucet_web_relaxed_bg.wasm"
  else
    cp "$tmp/poucet_web_bg.wasm" "$out/poucet_web_relaxed_bg.wasm"
  fi
  # Node copy of the relaxed module (the Node glue loads poucet_web_bg.wasm next to itself)
  mkdir -p "$out/node-relaxed"
  wasm-bindgen --target nodejs --out-dir "$out/node-relaxed" --out-name poucet_web "$wasm"
  cp "$out/poucet_web_relaxed_bg.wasm" "$out/node-relaxed/poucet_web_bg.wasm"
fi

# sizes, raw and compressed
for f in "$out"/poucet_web_bg.wasm "$out"/poucet_web_relaxed_bg.wasm; do
  [[ -f "$f" ]] || continue
  raw=$(wc -c <"$f" | tr -d ' ')
  gz=$(gzip -9 -c "$f" | wc -c | tr -d ' ')
  br=$(command -v brotli >/dev/null && brotli -q 11 -c "$f" | wc -c | tr -d ' ' || echo n/a)
  echo "$(basename "$f"): $raw bytes, gzip -9 $gz, brotli $br"
done
