#!/usr/bin/env bash
# Publish the built demo (web/dist) as a static Hugging Face Space. Not run by CI (the repository
# holds no Hugging Face token): run it after the `pages` workflow, which deploys GitHub Pages on
# every push to main, so that the Space serves the same build (or upload that workflow's
# `github-pages` artifact the same way: its files, with web/space/README.md as README.md).
#
# Usage: scripts/deploy_space.sh <owner/space>    (after `npm run build` in web/)
set -euo pipefail
cd "$(dirname "$0")/.."
space=${1:?usage: scripts/deploy_space.sh <owner/space>}
test -f web/dist/index.html || { echo "build the page first: (cd web && npm run build)" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R web/dist/. "$tmp/"
rm "$tmp/move.html" # it brings data from the old address of the GitHub Pages site: useless on the Space
rm "$tmp/robots.txt" "$tmp/sitemap.xml" # they speak of neoteny.maxgfr.fr only
cp web/space/README.md "$tmp/README.md"
hf repo create "$space" --repo-type space --space-sdk static --exist-ok
hf upload "$space" "$tmp" . --repo-type space --commit-message "Poucet demo: web/ at $(git rev-parse --short HEAD)"
