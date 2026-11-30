"""Train the 8,192-token byte-level BPE (SPEC §3.4) on the human corpus + rendered train-world text
+ the name lists, then check that every entity name and value is at most 3 tokens (§3.1).

    uv run python scripts/build_tokenizer.py --raw data/raw --world data/world --out data/tokenizer

`--human-fraction` trains on a hash-selected fraction of the train-split human documents (the
full corpus is tokenised later by build_memmaps.py whatever the fraction).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from neoteny.data.corpus import doc_split, iter_documents
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer
from neoteny.world.schema import load_schema


def _keep(text: str, fraction: float) -> bool:
    b = int.from_bytes(hashlib.sha1(text.encode()).digest()[:4], "little") / 2**32
    return b < fraction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--world", default="data/world")
    ap.add_argument("--out", default="data/tokenizer")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--human-fraction", type=float, default=0.35)
    ap.add_argument("--limit-per-source", type=int, default=0)
    ap.add_argument("--no-length-check", action="store_true", help="report only, never fail")
    ap.add_argument("--world-repeat", type=int, default=4, help="times the rendered world text is seen")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    stats = {"human_docs": 0, "human_chars": 0, "world_lines": 0}

    def texts():
        for _, doc in iter_documents(args.raw, args.limit_per_source):
            if doc_split(doc) == "train" and _keep(doc, args.human_fraction):
                stats["human_docs"] += 1
                stats["human_chars"] += len(doc)
                yield doc
        for _ in range(args.world_repeat):
            with open(Path(args.world) / "train_text.txt") as f:
                for line in f:
                    stats["world_lines"] += 1
                    yield line.rstrip("\n")

    tok = PoucetTokenizer(train_tokenizer(texts(), vocab_size=args.vocab))
    tok.save(out / "tokenizer.json")
    stats["train_seconds"] = round(time.monotonic() - t0, 1)

    # Every name and value must be <= 3 tokens in running text (leading space).
    schema = load_schema()
    too_long = []
    lengths = {}
    world = Path(args.world)
    values = {v for vals in schema.classes.values() for v in vals}
    names = set()
    for w in ("train", "canon", "dev", "test"):
        with open(world / f"{w}_entities.jsonl") as f:
            names.update(json.loads(line)["name"] for line in f)
    for s in sorted(values | names):
        n = tok.n_tokens(" " + s)
        lengths[n] = lengths.get(n, 0) + 1
        if n > 3:
            too_long.append((s, n))
    stats.update(
        vocab_size=tok.vocab_size,
        names_and_values=len(values | names),
        token_length_histogram=lengths,
        over_three_tokens=too_long[:50],
        n_over_three_tokens=len(too_long),
        sha256=hashlib.sha256((out / "tokenizer.json").read_bytes()).hexdigest(),
    )
    (out / "build.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    if too_long and not args.no_length_check:
        raise SystemExit(f"{len(too_long)} names or values are longer than 3 tokens")


if __name__ == "__main__":
    main()
