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
tags:
  - continual-learning
  - episodic-memory
  - self-distillation
  - pointer-network
  - small-language-model
  - gguf
  - wasm
  - in-browser
---

# Poucet

**How it remembers**, step by step: the interactive explainer
([maxgfr.github.io/neoteny/explain/](https://maxgfr.github.io/neoteny/explain/), also in this Space
at [`explain/index.html`](https://maxgfr-poucet.static.hf.space/explain/index.html)). **Paper**: the
technical report, DOI [10.5281/zenodo.24843308](https://doi.org/10.5281/zenodo.24843308)
([PDF](https://maxgfr.github.io/neoteny/paper/neoteny-technical-report.pdf)). **Everything in one
place**: the collection [`maxgfr/neoteny`](https://huggingface.co/collections/maxgfr/neoteny-6b12fef5515611af368a47da).

The browser demo of [neoteny](https://github.com/maxgfr/neoteny): Poucet-30, a 30M-parameter
language model with an episodic "pebble" memory, running entirely in this browser. Its backbone
runs in [webslm](https://github.com/maxgfr/webslm); its pebble port, store and ledger run in the
project's own WebAssembly engine. Everything you type stays in your browser (its private storage);
nothing is sent anywhere. The model files are downloaded once from the Hugging Face Hub.

**What it is.** A BabyLM-level model (it learned English from child-directed text and a made-up
world) that keeps short, exact pieces of what you tell it ("pebbles") and reads them back when you
ask. Each answer is shown beside the same model with its memory switched off, and each answer word
is tinted by where it came from: memory, habit (its weights) or unknown ("does not know yet").

**Quick test.** Once Poucet is awake, "Run the quick test" tells it the example facts, asks the
example questions and checks every answer, with memory and with the memory off, on a clean memory
(yours is put back afterwards); "Show everything" reveals the full ledger and what each answer read.

**Scope.** It is not an assistant: no world knowledge, no instruction following, child-level
English, English only. This version keeps pebbles only; it does not fold them into its weights at
night (the pre-registered night test failed).

**Models.**
- Default: the demo build [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo),
  exploratory and not pre-registered: the canonical model trained a little longer on lines typed
  the way visitors type them. On held-out lines of that kind it answered about 42% of the questions
  from what it was told, and much less on freer phrasing.
- In the settings: the canonical, pre-registered base [`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet).

**Data.** [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world) (revision
`47c3508f6a1986857c3056fc747aad31641496da`): the generated world, the visitor-style frames of the
demo build and the visitor probe, with their prompts and raw replies.

This Space is the static build of `web/` made by the repository's CI (the same files as
https://maxgfr.github.io/neoteny/). Code: [github.com/maxgfr/neoteny](https://github.com/maxgfr/neoteny).
Final report: [`docs/REPORT.md`](https://github.com/maxgfr/neoteny/blob/main/docs/REPORT.md); how to
redo every step: [`REPRODUCE.md`](https://github.com/maxgfr/neoteny/blob/main/REPRODUCE.md).
Write-ups: [`docs/M6.md`](https://github.com/maxgfr/neoteny/blob/main/docs/M6.md) (the page and its
gates) and [`docs/DEMO-BUILD.md`](https://github.com/maxgfr/neoteny/blob/main/docs/DEMO-BUILD.md)
(the demo build). Runs: the public bucket
[`maxgfr/neoteny`](https://huggingface.co/buckets/maxgfr/neoteny). Everything in one place: the
collection [`maxgfr/neoteny`](https://huggingface.co/collections/maxgfr/neoteny-6b12fef5515611af368a47da).
Code and weights: Apache-2.0.

**Status.** The project is closed; its last experiment, pilot v3 (issue #54), was run on
2026-12-04 and is reported in [`docs/PILOT.md`](https://github.com/maxgfr/neoteny/blob/main/docs/PILOT.md).
The page is unchanged by it.
