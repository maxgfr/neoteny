"""Generate the worlds, the day streams and the view pools (SPEC §3.1). Seeded, no model.

    uv run python scripts/gen_world.py --out data/world --seed 20261130

Outputs (all under --out, gitignored):
  syllables.json, {train,canon,dev,test}_entities.jsonl, {..}_facts.jsonl,
  frames_split.json, {dev,test,dev_control,test_control}_{events,items}.jsonl,
  {dev,test}_views.jsonl, train_text.txt (tokenizer material), manifest.json (sha256 of all).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from neoteny.world.frames import load_frames, render
from neoteny.world.generate import DEFAULT_SIZES, _rng, generate_worlds
from neoteny.world.schema import ASSETS, load_schema
from neoteny.world.stream import build_stream, noise_vocabulary
from neoteny.world.views import build_view_pool

STREAM_DAYS = {"dev": 10, "test": 30}


def write_jsonl(path: Path, rows) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/world")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--small", action="store_true", help="tiny worlds for tests")
    ap.add_argument("--assets", default=None, help="assets directory (default: neoteny/world/assets)")
    ap.add_argument("--tokenizer", default=None, help="final build: names and values at most 3 tokens")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    assets = args.assets or ASSETS
    schema = load_schema(assets)
    bank = load_frames(assets, seed=args.seed)
    sizes = DEFAULT_SIZES
    if args.small:
        sizes = {"train": (800, 2000), "canon": (200, 600), "dev": (1200, 4000), "test": (1500, 5000)}
    tok = None
    full_classes = {k: list(v) for k, v in schema.classes.items()}
    if args.tokenizer:
        from neoteny.tokenizer import PoucetTokenizer

        tok = PoucetTokenizer.from_file(args.tokenizer)
    syllables, worlds = generate_worlds(schema, args.seed, sizes, tokenizer=tok)
    dropped_values = {c: [v for v in full_classes[c] if v not in schema.classes[c]] for c in full_classes}
    if tok is not None:
        # SPEC 3.1: the build fails if any name or value is longer than 3 tokens.
        long = [s for s in [v for vs in schema.classes.values() for v in vs] + [e.name for W in worlds.values() for e in W.entities]
                if tok.n_tokens(" " + s) > 3]
        if long:
            raise SystemExit(f"{len(long)} names or values longer than 3 tokens: {long[:10]}")
    (out / "classes_used.json").write_text(json.dumps({"classes": schema.classes, "dropped": dropped_values}, indent=1))
    (out / "syllables.json").write_text(json.dumps(syllables))
    for w, world in worlds.items():
        write_jsonl(out / f"{w}_entities.jsonl", (asdict(e) for e in world.entities))
        write_jsonl(out / f"{w}_facts.jsonl", (f.to_dict() for f in world.facts))
    (out / "frames_split.json").write_text(json.dumps([asdict(f) for f in bank.frames], indent=0))

    summary = {}
    for w, days in STREAM_DAYS.items():
        vocab = noise_vocabulary(bank, worlds[w])
        for control in (False, True):
            name = f"{w}_control" if control else w
            events, items = build_stream(name, worlds[w], worlds["canon"], schema, bank, args.seed, days, control, vocab)
            write_jsonl(out / f"{name}_events.jsonl", (e.to_dict() for e in events))
            write_jsonl(out / f"{name}_items.jsonl", (it.to_dict() for it in items.values()))
            per_day = Counter(e.day for e in events)
            summary[name] = {
                "events": len(events),
                "events_per_day_mean": round(len(events) / days, 1),
                "items_per_class": dict(Counter(it.cls for it in items.values())),
                "events_per_class": dict(Counter(e.cls for e in events)),
                "max_events_per_day": max(per_day.values()),
            }
            if not control:
                write_jsonl(out / f"{name}_views.jsonl", build_view_pool(items, worlds[w], worlds["canon"], bank, args.seed))

    # Tokenizer material: every train and canon fact rendered once in a train frame, plus names.
    rng = _rng(args.seed, "train_text")
    with (out / "train_text.txt").open("w") as f:
        for w in ("train", "canon"):
            for fact in worlds[w].facts:
                fr = rng.choice(bank.train(fact.relation))
                f.write(render(fr.text, fact.entity_name, fact.value) + "\n")
        for w in worlds:
            f.write(" ".join(e.name for e in worlds[w].entities) + "\n")

    manifest = {
        "seed": args.seed,
        "sizes": {w: list(s) for w, s in sizes.items()},
        "tokenizer_sha256": hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest() if args.tokenizer else None,
        "dropped_class_values": dropped_values,
        "summary": summary,
        "files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"},
        "seconds": round(time.monotonic() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"done in {manifest['seconds']} s")


if __name__ == "__main__":
    main()
