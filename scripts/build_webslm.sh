#!/usr/bin/env bash
# Build webslm (github.com/maxgfr/webslm) at the commit pinned in web/WEBSLM_COMMIT into
# target/webslm: the WebAssembly engine (its three flavours: the package's TypeScript build needs
# all of them, and the threads flavour needs webslm's pinned nightly toolchain; the demo itself
# loads the relaxed-SIMD or SIMD128 one, since the page is not cross-origin isolated) and the
# `webslm` npm package (dist/). The demo (web/) imports it from there; nothing of webslm is
# committed to this repository. webslm is not published on npm yet; once it is, this script is
# replaced by a pinned dependency.
#
# Usage: scripts/build_webslm.sh [--jobs N]   (default 4)
# Needs: rustup (webslm pins its stable and nightly toolchains), wasm-bindgen-cli 0.2.128, Node 22+,
# corepack (pnpm).
set -euo pipefail
cd "$(dirname "$0")/.."
jobs=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs) jobs=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
commit=$(tr -d ' \n' < web/WEBSLM_COMMIT)
dir=target/webslm
if [[ -f "$dir/.built" && "$(cat "$dir/.built")" == "$commit" ]]; then
  echo "webslm $commit already built in $dir"
  exit 0
fi
if [[ ! -d "$dir/.git" ]]; then
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" remote add origin https://github.com/maxgfr/webslm.git
fi
git -C "$dir" fetch -q --depth 1 origin "$commit"
git -C "$dir" checkout -q --force FETCH_HEAD
test "$(git -C "$dir" rev-parse HEAD)" == "$commit"
(
  cd "$dir"
  export CARGO_BUILD_JOBS=$jobs
  cargo xtask build-wasm --release
  corepack pnpm install --frozen-lockfile --filter webslm...
  corepack pnpm --filter webslm build
)
echo "$commit" > "$dir/.built"
echo "webslm $commit built in $dir/packages/webslm"
