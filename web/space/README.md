---
title: Poucet
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: A 30M language model with a pebble memory, in the browser
models:
  - maxgfr/poucet-demo
  - maxgfr/poucet
datasets:
  - maxgfr/neoteny-world
---

# Poucet

The browser demo of [neoteny](https://github.com/maxgfr/neoteny): Poucet-30, a 30M-parameter
language model with an episodic "pebble" memory, running entirely in this browser. Its backbone
runs in [webslm](https://github.com/maxgfr/webslm); its pebble port, store and ledger run in the
project's own WebAssembly engine. Everything you type stays in your browser (its private storage);
nothing is sent anywhere. The model files are downloaded once from the Hugging Face Hub.

**What it is.** A BabyLM-level model (it learned English from child-directed text and a made-up
world) that keeps short, exact pieces of what you tell it ("pebbles") and reads them back when you
ask. Each answer is shown beside the same model with its memory switched off, and each answer word
is tinted by where it came from: memory, habit (its weights) or unknown ("does not know yet").

**Scope.** It is not an assistant: no world knowledge, no instruction following, child-level
English, English only. This version keeps pebbles only; it does not fold them into its weights at
night (the pre-registered night test failed).

**Models.**
- Default: the demo build [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo),
  exploratory and not pre-registered: the canonical model trained a little longer on lines typed
  the way visitors type them. On held-out lines of that kind it answered about 42% of the questions
  from what it was told, and much less on freer phrasing.
- In the settings: the canonical, pre-registered base [`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet).

**Data.** [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world): the
generated world, the visitor-style frames of the demo build and the visitor probe, with their
prompts and raw replies.

This Space is the static build of `web/` made by the repository's `pages` workflow (the same files
as https://maxgfr.github.io/neoteny/). Write-ups: `docs/M6.md` (the page and its gates) and
`docs/DEMO-BUILD.md` (the demo build) in the code repository. Code and weights: Apache-2.0.
