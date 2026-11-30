---
title: Poucet
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: A 30M-parameter language model with a pebble memory, in your browser
models:
  - maxgfr/poucet
datasets:
  - maxgfr/neoteny-world
---

# Poucet

The browser demo of [neoteny](https://github.com/maxgfr/neoteny): Poucet-30, a 30M-parameter
language model with an episodic "pebble" memory, running entirely in this browser (the backbone in
[webslm](https://github.com/maxgfr/webslm), the pebble port, store and ledger in the project's own
WebAssembly engine). It is not an assistant. Everything you type stays in your browser.

This Space is the static build of `web/` (`npm run build` in that directory); see `docs/M6.md` of
the code repository for what the page does and the results of its gates.
