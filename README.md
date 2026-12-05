# neoteny

A 30M-parameter language model that keeps short, exact pieces of what it reads, measures how much each one helps, and was meant to fold the useful ones into its weights at night. Every test was pre-registered; every result, positive and negative, is published.

[![Technical report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24843308.svg)](https://doi.org/10.5281/zenodo.24843308) [![Site](https://img.shields.io/badge/site-maxgfr.github.io%2Fneoteny-blue)](https://maxgfr.github.io/neoteny/) [![Try it on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Space-try%20it-yellow)](https://huggingface.co/spaces/maxgfr/poucet) [![Hugging Face collection](https://img.shields.io/badge/%F0%9F%A4%97%20collection-neoteny-yellow)](https://huggingface.co/collections/maxgfr/neoteny-6b12fef5515611af368a47da) [![Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-maxgfr%2Fpoucet-yellow)](https://huggingface.co/maxgfr/poucet) [![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-neoteny--world-yellow)](https://huggingface.co/datasets/maxgfr/neoteny-world) [![License](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE) [![CI](https://github.com/maxgfr/neoteny/actions/workflows/ci.yml/badge.svg)](https://github.com/maxgfr/neoteny/actions/workflows/ci.yml)

The model is called **Poucet**: Le Petit Poucet finds his way home by the pebbles he laid down. Poucet is a small decoder-only language model (30.2M parameters, raised from scratch) with an episodic memory. By day it lays down *pebbles*, verbatim spans of at most 32 tokens with an address and keys, and reads them through a pointer; for every pebble it keeps an exact account, in nats, of how much that pebble helped on later text. By night, the pebbles that kept helping were to be folded into the weights by self-distillation, as a *habit*.

Scope: a BabyLM-level language model with a memory, not an assistant. Expect BLiMP around 70–78% and no world knowledge; it writes child-level English, and reads and writes English only.

## Try it

Nothing to install.

- **The page**: <https://maxgfr.github.io/neoteny/>. Poucet runs in your browser: tell it a fact about your life, ask about it, and see each answer word tinted by where it came from (memory, habit or "does not know yet"), beside the same model with its memory switched off. Everything you type stays in the browser.
- **The quick test**: on the page, once Poucet is awake, "Run the quick test" tells it every example fact, asks every example question and shows a table of the answers with memory and with the memory off, each checked by exact match, with the pebble read and the time; it runs on a clean memory and puts yours back. "Show everything" reveals the full ledger and what each answer read; "Fast mode" skips the memory-off answer.
- **The explainer**: [How Poucet remembers](https://maxgfr.github.io/neoteny/explain/), an interactive walk through a pebble, the pointer read and its relief, the ledger and the night, with toy numbers, then what was found.
- **The Space**: [huggingface.co/spaces/maxgfr/poucet](https://huggingface.co/spaces/maxgfr/poucet), the same files on Hugging Face.

The page's backbone runs in [webslm](https://github.com/maxgfr/webslm) (npm package, version 0.19.1); its pebble port, store and ledger run in the project's own Rust engine compiled to WebAssembly (`crates/poucet-web`), and the store persists in the browser (OPFS). By default it loads the demo build [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo), exploratory and outside the pre-registration; the canonical base is one click away in the settings (`?model=canonical`). The page keeps pebbles only: it has no night, because the night test failed. Neither host sets the cross-origin isolation headers, so webslm runs its single-thread WebAssembly build (relaxed SIMD where available). The port grafted on a frozen pretrained host, SmolLM2-135M (issue #39, [`docs/HOST.md`](docs/HOST.md)), does not ship: it is published under `exploratory/host-smollm2/` of `maxgfr/poucet` and not on the page. What the page reads and does not read is in [`docs/M6.md`](docs/M6.md) and [`docs/DEMO-BUILD.md`](docs/DEMO-BUILD.md).

## The state of the project

The project is finished, as of 4–5 December 2026: its last experiment, pilot v3, ran on 4 December, and the technical report was published with its DOI. There will be no more training. Every number below is copied from [`docs/REPORT.md`](docs/REPORT.md).

- **Reading works.** The pre-registered reading gate G0 passes: **84.4%** open-book exact match on held-out question frames with a store of 2,048 pebbles (bound ≥ 70%), and **82.8%** through the day path (the page's reading code, run in Python) at the clean threshold τ_open = 0.694. The page itself runs a demo build, `maxgfr/poucet-demo`, with its own constants.
- **The store-off model is worse than a twin without a store.** G0t fails: perplexity ratio 2.43 against a no-store twin (bound 1.05); 1.11 when read with raw windows, still above the bound.
- **Folding at night fails as pre-registered.** G1: one night folds facts (up to 84.0% closed-book exact match on 256 new facts), but each of the 24 configurations loses 8.5 to 70.5 points of canon (bound 3). The pre-registered pilot (M5) and experiment 1 (M7) were therefore never run.
- **One night can hold, several cannot.** The night trains on *pool views* of each selected pebble (template renderings of its fact), not on the pebble's stored text. Outside the pre-registration, one night at a = ½ with canon replay reaches 55.1% closed-book exact match for −1.5 points of canon: the best of 7 exploratory configurations, picked on the same readings it is reported on; on fresh facts M5a reads 54.3–60.9% on 2 seeds. Over several nights canon erodes in every configuration tried: −6.5 points over five nights (M5a), 4.5 to 15.0 points by night 8 in every arm of the issue #42 pilot.
- **Earned relief is not shown to choose better.** Pilot v3, pre-registered at equal canon spend: earned relief (A) against recurrence (B′) is not separated, +4.1 [+1.5, +8.5] and −0.8 [−2.6, +6.2] points on the two seeds. A-u (A's selection with a uniform dose) is ahead of recurrence (+3.9 and +5.8) and of random C (+5.6 and +7.0); every other registered pair is not separated. A hint, not a result: two seeds, one base, and on seed 0 A-u had 4 of its 8 nights rejected. Pilot v3's reruns of v2's arms did not reproduce: the night is not bitwise reproducible on the GPU (nondeterminism suspected, not verified).
- **The browser page runs.** Browser gates W1, W4 and W5 pass; W3 passes its one fixture visit but fails 26 of 30 other dev visits of the same shape, so its pass does not generalise; W2 is deferred (no night on the page). Speed: 328–526 tokens/s on the CPU and 401–489 on WebGPU (Apple M5, headless Chromium, one thread on the CPU; [`docs/M6.md`](docs/M6.md) §3).
- **Cost.** $21.34 of Hugging Face Jobs at list price (227 jobs); the budget was $20, raised to $30 before pilot v3. The synthetic data comes from GLM 5.3 flash only, an open-weights model under the MIT licence, run on the owner's machine: no training, validation or test item comes from a proprietary model.

The report classes every negative as touching the idea, a setting never explored, or a measurement artefact (issues #47 and #48).

## How it works

```mermaid
flowchart LR
  T["Text of the day"] --> D["Day: read each event, meter each pebble's relief"]
  D -->|"a surprising event"| P[("Pebbles and their ledger: E, r, h")]
  P -->|"read through the pointer"| D
  P -->|"pebbles that earned returns"| N["Night: fold by self-distillation, open book teaches closed book"]
  N -->|"commit at a = 1, 1/2 or 1/4 if canon holds"| H["Habit: the weights of blocks 5-8"]
  H --> D
```

The pointer is linear in probability, so the exact leave-one-out relief of every pebble read falls out of the forward pass: remove a pebble, renormalise the others, read again, and the log-ratio is its relief. Only relief above ε counts, so a pebble read alongside the one that supplied the answer earns nothing. The specification is [`docs/SPEC.md`](docs/SPEC.md); the explainer lets you move the numbers yourself.

## Links

- **Site**: <https://maxgfr.github.io/neoteny/>, and the explainer [/explain/](https://maxgfr.github.io/neoteny/explain/).
- **Paper**: *Pebbles by day, habit by night: pre-registered tests of an episodic memory and nightly self-distillation in a 30M-parameter language model, and what failed* (technical report, not peer-reviewed, version 1, 4 December 2026): [PDF](https://maxgfr.github.io/neoteny/paper/neoteny-technical-report.pdf), DOI [10.5281/zenodo.24843308](https://doi.org/10.5281/zenodo.24843308) (version 1, with its LaTeX source); [10.5281/zenodo.24843306](https://doi.org/10.5281/zenodo.24843306) cites all versions. Every number in it is copied from the documents of this repository.
- **Hugging Face**:
  - the collection [`maxgfr/neoteny`](https://huggingface.co/collections/maxgfr/neoteny-6b12fef5515611af368a47da), everything below in one place;
  - the Space [`maxgfr/poucet`](https://huggingface.co/spaces/maxgfr/poucet), the browser demo;
  - the models [`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet) (the canonical, pre-registered base) and [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) (the demo build);
  - the dataset [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world) (revision `47c3508f6a1986857c3056fc747aad31641496da`);
  - the runs: the public bucket [`maxgfr/neoteny`](https://huggingface.co/buckets/maxgfr/neoteny) (`hf://buckets/maxgfr/neoteny/`), where every `runs/…` path of the docs lives.
- **Documents**: the final report [`docs/REPORT.md`](docs/REPORT.md); how to redo every step [`REPRODUCE.md`](REPRODUCE.md); the specification [`docs/SPEC.md`](docs/SPEC.md) and its notes [`docs/SPEC-NOTES.md`](docs/SPEC-NOTES.md); data provenance [`docs/DATA.md`](docs/DATA.md); the pre-registration [`prereg/`](prereg/).

## Results at a glance

Pre-registered gates first, then exploratory work outside the pre-registration (marked). Details, runs and job ids are in [`docs/REPORT.md`](docs/REPORT.md).

| Gate or test | Result | Verdict | Doc |
|---|---|---|---|
| G0: open-book exact match on held-out question frames, store of 2,048 | 84.4% (bound ≥ 70%); 82.8% through the day path (the page's reading code, in Python, canonical base) at the clean τ_open 0.694 | passes | [`M2.md`](docs/M2.md) |
| K0b, G0c, G0k | recall@4 100%; canon EM 93.2%; AUC 1.000 | pass | [`M2.md`](docs/M2.md) |
| G0t: store-off perplexity against a no-store twin | ratio 2.43 (bound 1.05); 1.11 with raw windows | fails | [`M2.md`](docs/M2.md), [`M2-addendum-g0t.md`](docs/M2-addendum-g0t.md) |
| G1: one night folds facts without erasing canon | up to 84.0% closed-book EM on 256 new facts, but 8.5 to 70.5 points of canon lost (bound 3) | fails | [`M3.md`](docs/M3.md) |
| K0c smoke (before the hash) | pointer 86.7–89.3% open EM at Poucet-7 (bound 90%) | fails as written | [`M0.md`](docs/M0.md) |
| One night, canon replay, a = ½ (exploratory, M3b) | 55.1% closed-book EM, canon −1.5 points: the best of 7 configurations, picked on its own readings; M5a on fresh facts 54.3–60.9% (2 seeds) | passes issue #22's criterion | [`M3b.md`](docs/M3b.md), [`M5a.md`](docs/M5a.md) |
| Several nights (exploratory, M5a and #36) | canon 97.0% → 90.5% over five nights; best #36 variant −6.5 points after 8 nights | canon erodes | [`M5a.md`](docs/M5a.md), [`NIGHTS.md`](docs/NIGHTS.md) |
| Earned relief against recurrence, pilot v2 (exploratory) | A − B′ +2.2 [−0.2, +4.6] on seed 0 | not separated | [`PILOT.md`](docs/PILOT.md) |
| Earned relief against recurrence at equal canon spend, pilot v3 (`prereg/prereg-v3.md`) | A − B′ +4.1 [+1.5, +8.5] and −0.8 [−2.6, +6.2] at 6 points of canon; A-u ahead of B′ (+3.9, +5.8) and of random C (+5.6, +7.0), with 4 of 8 nights rejected on seed 0; reruns of v2's arms did not reproduce | not separated | [`PILOT.md`](docs/PILOT.md) |
| Browser gates W1, W3, W4, W5 (exploratory) | W4: 328–526 tokens/s on the CPU, 401–489 on WebGPU (Apple M5, headless Chromium); W3 passes its one fixture visit but fails 26 of 30 other dev visits; W2 deferred | W1, W4, W5 pass; W3 passes on its fixture only | [`M6.md`](docs/M6.md), [`DEMO-BUILD.md`](docs/DEMO-BUILD.md) §11 |
| Demo build `maxgfr/poucet-demo` (exploratory) | visitor test 41.8% (base 0.2%); `stream` mode 42.0% | ships as the page's default | [`DEMO-BUILD.md`](docs/DEMO-BUILD.md) |

## Reproduce

[`REPRODUCE.md`](REPRODUCE.md) redoes every step from zero, with every revision pinned: the environment, the synthetic data, the corpus and tokenizer, each job in order, the dataset revision, the page and the CI checks. The key commands:

```sh
uv sync && uv run pytest                                # the Python package and its tests
uv run python scripts/gen_world.py --out data/world     # the programmatic world

# training and evaluation run on Hugging Face Jobs, launched from their PEP 723 header at a pinned commit
uv run python scripts/launch.py jobs/build_data.py --ref <commit> --detach
uv run python scripts/launch.py jobs/k0c.py --ref <commit> --detach -- --run k0c-v1 --seeds 0

# the page
scripts/build_wasm.sh                                   # poucet-web (WebAssembly); webslm comes from npm
cd web && npm ci && npm run build && npm run preview
npm test                                                # browser gates W1, W3, W4, W5 (Playwright)

# the paper, with Tectonic
scripts/build-paper.sh                                  # target/paper/neoteny.pdf, copied to web/public/paper/
scripts/build-paper.sh --arxiv                          # also target/paper/neoteny-arxiv.tar.gz
```

The site and the Space are built by `.github/workflows/pages.yml` on every push to main; the Space receives that workflow's `github-pages` artifact with [`web/space/README.md`](web/space/README.md) as its card (`scripts/deploy_space.sh` does the same from a local build).

## Repository layout

| Path | What it holds |
|---|---|
| `neoteny/` | the Python package: model, port, day, ledger, night, arms, evaluation, data and world, exports |
| `jobs/` | Hugging Face Jobs scripts (PEP 723), launched by `scripts/launch.py` |
| `scripts/` | data building, thresholds, reports, figures, the paper and WebAssembly builds |
| `crates/` | the Rust engine: `poucet-core`, `poucet-engine`, `poucet-gguf`, `poucet-web` (WebAssembly), `poucet-cli` |
| `web/` | the browser page (Vite, TypeScript), the explainer in `web/public/explain/`, the Space card |
| `paper/` | the technical report's LaTeX source and TikZ figures |
| `prereg/` | the pre-registration and its gates files, with their hashes |
| `docs/` | the specification, one write-up per milestone or issue, and the final report |
| `tests/` | the Python tests |

## How to cite

[`CITATION.cff`](CITATION.cff) holds the citation; in BibTeX:

```bibtex
@techreport{golfier2026neoteny,
  author      = {Golfier, Maxime},
  title       = {Pebbles by day, habit by night: pre-registered tests of an episodic memory
                 and nightly self-distillation in a 30M-parameter language model, and what failed},
  institution = {Zenodo},
  type        = {Technical report, not peer-reviewed},
  number      = {version 1},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.24843308},
  url         = {https://doi.org/10.5281/zenodo.24843308}
}
```

To cite every version at once, use the concept DOI [10.5281/zenodo.24843306](https://doi.org/10.5281/zenodo.24843306).

## License

The code and the weights are under the Apache-2.0 licence ([`LICENSE`](LICENSE)). Generated data and models carry their own cards; data provenance and the licence of each source are in [`docs/DATA.md`](docs/DATA.md).
