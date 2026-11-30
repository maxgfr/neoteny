# neoteny

Poucet is a small (about 30M parameters) decoder-only language model with an episodic memory.
By day it lays down *pebbles* (short verbatim spans with keys) and reads them through a pointer
port; it keeps, for every pebble, an exact account of how much that pebble helped on later text.
By night, the pebbles that kept helping are folded into adapter weights by self-distillation.

Scope: a BabyLM-level language model with a memory. Expect BLiMP around 70-78% and no world
knowledge. It is not an assistant.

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

Code: Apache-2.0. Generated data: see `docs/DATA.md` and the dataset `maxgfr/neoteny-world`.
