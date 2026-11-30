"""Tokenise the human corpus into uint16 memmaps, split train/dev/test by document hash (SPEC §3.2, §3.4).

    uv run python scripts/build_memmaps.py --raw data/raw --tokenizer data/tokenizer/tokenizer.json --out data/memmap
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from neoteny.config import EOS
from neoteny.data.corpus import doc_split, iter_documents, word_count
from neoteny.data.memmap import MemmapWriter
from neoteny.tokenizer import PoucetTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--out", default="data/memmap")
    ap.add_argument("--limit-per-source", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2048)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = PoucetTokenizer.from_file(args.tokenizer)
    writers = {s: MemmapWriter(out / f"human_{s}.bin", out / f"human_{s}.idx") for s in ("train", "dev", "test")}
    stats: dict = {"docs": Counter(), "tokens": Counter(), "words": Counter(), "by_source": {}}
    t0 = time.monotonic()
    buf: list[tuple[str, str]] = []

    def flush():
        ids_list = tok.encode_batch([d for _, d in buf])
        for (src, doc), ids in zip(buf, ids_list):
            s = doc_split(doc)
            writers[s].add(ids + [EOS])
            stats["docs"][s] += 1
            stats["tokens"][s] += len(ids) + 1
            stats["words"][s] += word_count(doc)
            bs = stats["by_source"].setdefault(src, {"docs": 0, "tokens": 0, "words": 0})
            bs["docs"] += 1
            bs["tokens"] += len(ids) + 1
            bs["words"] += word_count(doc)
        buf.clear()

    for src, doc in iter_documents(args.raw, args.limit_per_source):
        buf.append((src, doc))
        if len(buf) >= args.batch:
            flush()
            n = sum(stats["tokens"].values())
            if stats["docs"]["train"] % (args.batch * 50) < args.batch:
                print(f"{time.monotonic() - t0:7.0f}s {n / 1e6:8.1f}M tokens", flush=True)
    if buf:
        flush()
    for w in writers.values():
        w.close()
    meta = {
        "tokenizer_sha256": hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest(),
        "docs": dict(stats["docs"]),
        "tokens": dict(stats["tokens"]),
        "words": dict(stats["words"]),
        "by_source": stats["by_source"],
        "seconds": round(time.monotonic() - t0, 1),
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("human_*"))},
    }
    sources = Path(args.raw) / "sources.json"
    if sources.exists():
        meta["sources"] = json.loads(sources.read_text())["sources"]
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("docs", "tokens", "words", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
