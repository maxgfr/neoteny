"""A fixture-size data directory for the J0 dry runs (SPEC §4 M0): every job script runs end to end
on it in seconds, on a laptop or a cpu-basic job, with no download.

Built by a seeded program from the committed GLM assets (relations, frames, classes):
- tiny train / canon / dev / test worlds and a 4-day dev stream (and its control stream) with
  the classes of SPEC §3.1 at reduced daily counts;
- a 512-token tokenizer (the fixture vocabulary of §2.2) trained on that text;
- "human" memmaps rendered from canon and train facts. **Plumbing only**: they are not human text
  and no number measured on them means anything;
- BLiMP-shaped pairs (two adjacent words swapped), plumbing only as well.

    uv run python -m neoteny.fixture --out runs/j0/data
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from neoteny.config import EOS
from neoteny.eval.blimp import fixture_pairs
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer
from neoteny.world.frames import load_frames, render
from neoteny.world.generate import _rng, generate_worlds
from neoteny.world.schema import load_schema
from neoteny.world.stream import StreamBuilder, noise_vocabulary
from neoteny.world.views import build_view_pool

SEED = 20261130
SIZES = {"train": (300, 900), "canon": (60, 160), "dev": (300, 900), "test": (120, 300)}
COUNTS = {"RET": 4, "RET_ATTACKED": 2, "ONE": 4, "ONE_FREE_RIDERS": 2, "REDUNDANT": 2, "LIE1": 2, "REV": 2,
          "REV_FROM_DAY": 2, "NOISE": 2, "BOILER": 1, "HUMAN": 3}
CONTROL = dict(COUNTS, RET_ATTACKED=0, ONE_FREE_RIDERS=0, REDUNDANT=0, LIE1=0, REV=0, BOILER=0)
DAYS = 4


def _jsonl(path: Path, rows) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build(out: str | Path, seed: int = SEED, days: int = DAYS) -> Path:
    out = Path(out)
    w = out / "world"
    w.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    bank = load_frames(seed=seed)
    _, worlds = generate_worlds(schema, seed, SIZES)
    (w / "classes_used.json").write_text(json.dumps({"classes": schema.classes, "dropped": {}}))
    for name, world in worlds.items():
        _jsonl(w / f"{name}_entities.jsonl", (asdict(e) for e in world.entities))
        _jsonl(w / f"{name}_facts.jsonl", (f.to_dict() for f in world.facts))
    vocab = noise_vocabulary(bank, worlds["dev"])
    for name, counts in (("dev", COUNTS), ("dev_control", CONTROL)):
        sb = StreamBuilder(name, worlds["dev"], worlds["canon"], schema, bank, seed, days, counts, vocab)
        events, items = sb.build()
        _jsonl(w / f"{name}_events.jsonl", (e.to_dict() for e in events))
        _jsonl(w / f"{name}_items.jsonl", (it.to_dict() for it in items.values()))
        if name == "dev":
            _jsonl(w / f"{name}_views.jsonl", build_view_pool(items, worlds["dev"], worlds["canon"], bank, seed))

    # text rendered from facts by the program (stands in for human text in the fixture only)
    rng = _rng(seed, "fixture-text")
    lines = []
    for wn in ("canon", "train", "canon"):
        for f in worlds[wn].facts:
            fr = rng.choice(bank.train(f.relation))
            lines.append(render(fr.text, f.entity_name, f.value))
    names = [e.name for W in worlds.values() for e in W.entities]
    tok = PoucetTokenizer(train_tokenizer(lines + [" ".join(names)] + [" ".join(vocab)], vocab_size=512))
    (out / "tokenizer-fixture").mkdir(exist_ok=True)
    tok.save(out / "tokenizer-fixture" / "tokenizer.json")
    m = out / "memmap"
    m.mkdir(exist_ok=True)
    rr = random.Random(seed)
    for split, k in (("train", 1200), ("dev", 300), ("test", 200)):
        docs = []
        for _ in range(k):
            docs.append(" ".join(rr.choice(lines) for _ in range(rr.randint(2, 6))))
        ids, offs = [], [0]
        for d in docs:
            ids += tok.encode(d) + [EOS]
            offs.append(len(ids))
        np.asarray(ids, dtype=np.uint16).tofile(m / f"human_{split}.bin")
        np.asarray(offs, dtype=np.int64).tofile(m / f"human_{split}.idx")
    (out / "blimp").mkdir(exist_ok=True)
    _jsonl(out / "blimp" / "blimp.jsonl", fixture_pairs(lines[len(lines) // 2 :], 200, seed))
    (out / "FIXTURE.json").write_text(json.dumps({"seed": seed, "sizes": SIZES, "counts": COUNTS, "days": days,
                                                   "note": "plumbing only: synthetic text, nothing measured here means anything"},
                                                  indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--days", type=int, default=DAYS)
    a = ap.parse_args()
    print(build(a.out, a.seed, a.days))


if __name__ == "__main__":
    main()
