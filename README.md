# neoteny

Poucet is a small (about 30M parameters) decoder-only language model with an episodic memory.
By day it lays down *pebbles* (short verbatim spans with keys) and reads them through a pointer
port; it keeps, for every pebble, an exact account of how much that pebble helped on later text.
By night, the pebbles that kept helping are folded into adapter weights by self-distillation.

Scope: a BabyLM-level language model with a memory. Expect BLiMP around 70-78% and no world
knowledge. It is not an assistant.

**The project is closed.** Every result, positive and negative, is in the final report
[`docs/REPORT.md`](docs/REPORT.md); how to redo every step from zero, with every revision pinned, is
in [`REPRODUCE.md`](REPRODUCE.md).

In short: the reading gate G0 passes. Through the day path the page runs, at the registered τ_open
rule on a clean null (0.694), Poucet reads **82.8%** of questions about facts it was told (G0 as
registered, read on the top 4 pebbles with no threshold: 84.4%). The pre-registered fold gate G1
failed. One night with canon replay at a = ½ keeps canon, but canon still erodes over several
nights. Whether earned relief is the better choice of what to fold is not separated under the
registered rule, nor in pilot v3, pre-registered at equal canon spend (issue #54,
[`docs/PILOT.md`](docs/PILOT.md)). The report classes every negative as touching the idea, a setting never
explored, or a measurement artefact (issues #47 and #48).

## The paper

[![Technical report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24843308.svg)](https://doi.org/10.5281/zenodo.24843308)

**Pebbles by day, habit by night: pre-registered tests of an episodic memory and nightly
self-distillation in a 30M-parameter language model, and what failed** (technical report, not
peer-reviewed, version 1, 4 December 2026): the
[PDF](https://maxgfr.github.io/neoteny/paper/neoteny-technical-report.pdf) on the site, and the
Zenodo record [10.5281/zenodo.24843308](https://doi.org/10.5281/zenodo.24843308) with its LaTeX
source; later versions are deposited as new versions of the same record, and
[10.5281/zenodo.24843306](https://doi.org/10.5281/zenodo.24843306) cites all versions. Every
number in it is copied from the documents of this repository and links to its evidence.

Its LaTeX source is in [`paper/`](paper/) (`neoteny.tex`, `references.bib` and the TikZ figures
`figure-*.tex`; the data figures are written by `scripts/paper_figures.py` from the repository's
documents and data). Build it with [Tectonic](https://tectonic-typesetting.github.io):

```sh
scripts/build-paper.sh            # target/paper/neoteny.pdf, copied to web/public/paper/
scripts/build-paper.sh --arxiv    # also target/paper/neoteny-arxiv.tar.gz (.tex, .bib, .bbl, figures)
```

How to cite it is in [`CITATION.cff`](CITATION.cff).

## Documents

The authoritative specification is [`docs/SPEC.md`](docs/SPEC.md). Implementation notes on the
specification are in [`docs/SPEC-NOTES.md`](docs/SPEC-NOTES.md); data provenance is in
[`docs/DATA.md`](docs/DATA.md); Mac-side gate results are in [`docs/M0.md`](docs/M0.md); the
gestation of Poucet-30 and its reading gates are in [`docs/M2.md`](docs/M2.md), and the derived
thresholds and the fold gate G1 in [`docs/M3.md`](docs/M3.md). Exploratory work outside the
pre-registration, a night with canon replay and the commit line search, is in
[`docs/M3b.md`](docs/M3b.md). The base is published as
[`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet).

## Quick start

```sh
uv sync
uv run pytest
uv run python scripts/gen_world.py --out data/world
```

Training and data building run on Hugging Face Jobs (`jobs/`), launched from their PEP 723
header with a pinned commit:

```sh
uv run python scripts/launch.py jobs/build_data.py --ref <commit> --detach
uv run python scripts/launch.py jobs/k0c.py --ref <commit> --detach -- --run k0c-v1 --seeds 0
```

## Browser demo

`web/` is the browser demo of SPEC §11 (milestone M6, [`docs/M6.md`](docs/M6.md)): Poucet-30 runs in
the page, its backbone in [webslm](https://github.com/maxgfr/webslm) from the Hugging Face export of
[`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet), its pebble port, store and ledger in the
project's WebAssembly engine (`crates/poucet-web`); the store persists in the browser (OPFS) and
nothing leaves it. It is not an assistant, and this version keeps pebbles only (no night). On the
owner's Mac it generates at 330–530 tokens/s on the CPU and 400–490 tokens/s on WebGPU.

```sh
scripts/build_wasm.sh                              # poucet-web (webslm comes from npm)
cd web && npm ci && npm run build && npm run preview
npm test                                           # the browser gates W1, W3, W4, W5 (Playwright)
```

**Live:** https://maxgfr.github.io/neoteny/ (GitHub Pages) and
https://huggingface.co/spaces/maxgfr/poucet (static Hugging Face Space, the same files). Both are
built by `.github/workflows/pages.yml` (on every push to main, or by hand); the Space receives that workflow's
`github-pages` artifact with `web/space/README.md` as its card (`scripts/deploy_space.sh` does the
same from a local build). Neither host sets the cross-origin isolation headers, so webslm runs its
single-thread WebAssembly build (relaxed SIMD where available), as measured in gate W4. What the canonical base reads, and what it does not (questions typed the
way visitors type them), is in `docs/M6.md` §4. By default the page now loads the **demo build**
[`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) (issue #24,
[`docs/DEMO-BUILD.md`](docs/DEMO-BUILD.md)): the same model continued on lines typed the way visitors
type them, with its own day constants. It is exploratory and outside the pre-registration; the
canonical base stays one click away in the page's settings (`?model=canonical`). The port grafted
on a frozen pretrained host, SmolLM2-135M (issue #39, [`docs/HOST.md`](docs/HOST.md)), matches the
demo build on visitor lines and is ahead on the probe, but reads more never-stated questions from
another pebble; it is published under `exploratory/host-smollm2/` of `maxgfr/poucet` and not on
the page.

Code: Apache-2.0. Generated data: see `docs/DATA.md` and the dataset
[`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world) (revision
`47c3508f6a1986857c3056fc747aad31641496da`).

## Hugging Face

- Collection: [`maxgfr/neoteny`](https://huggingface.co/collections/maxgfr/neoteny-6b12fef5515611af368a47da),
  everything below in one place.
- Models: [`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet) (the canonical, pre-registered
  base) and [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) (the demo build).
- Dataset: [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world).
- Space: [`maxgfr/poucet`](https://huggingface.co/spaces/maxgfr/poucet) (the browser demo).
- Runs: the public bucket [`maxgfr/neoteny`](https://huggingface.co/buckets/maxgfr/neoteny)
  (`hf://buckets/maxgfr/neoteny/`), where every `runs/…` path of the docs lives.
