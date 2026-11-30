"""Human language corpus (SPEC §3.2): BabyLM strict 100M words + Simple English Wikipedia.

Sources are pinned by repository revision and every downloaded file is hashed (sha256); the
record lives in data/raw/sources.json and is copied into docs/DATA.md.

Documents:
- BabyLM files are line-oriented. A document is a run of consecutive non-empty lines, cut at
  blank lines and at most every `MAX_DOC_LINES` lines.
- Simple English Wikipedia (`wikimedia/wikipedia`, `20231101.simple`): one article per document,
  minus every paragraph whose normalised text already appears in BabyLM's own simple_wiki file
  (the de-duplication of §3.2); an article left with no paragraph is dropped.

Splits: 1% of documents by hash for dev, 1% for test, the rest train (§3.2).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterator

BABYLM_REPO = "BabyLM-community/BabyLM-2026-Strict"
BABYLM_REVISION = "9e57baaaa91ac3c638746be14d1d5fa6c789f4cf"
BABYLM_FILES = [
    "bnc_spoken.train.txt",
    "childes.train.txt",
    "gutenberg.train.txt",
    "open_subtitles.train.txt",
    "simple_wiki.train.txt",
    "switchboard.train.txt",
]
WIKI_REPO = "wikimedia/wikipedia"
WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI_FILES = ["20231101.simple/train-00000-of-00001.parquet"]
BLIMP_REPO = "nyu-mll/blimp"
BLIMP_REVISION = "877fba0801ffb7cbd8c39c1ff314a46f053f6036"

MAX_DOC_LINES = 64
SPLIT_MOD = 100  # 1 bucket in 100 for dev, 1 for test


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(raw_dir: str | Path) -> dict:
    """Download the pinned sources into raw_dir; return and write the provenance record."""
    from huggingface_hub import hf_hub_download

    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    record: dict = {"sources": []}
    for repo, rev, files in [
        (BABYLM_REPO, BABYLM_REVISION, BABYLM_FILES),
        (WIKI_REPO, WIKI_REVISION, WIKI_FILES),
    ]:
        for fn in files:
            p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=raw / repo.replace("/", "__")))
            record["sources"].append(
                {"repo": repo, "revision": rev, "file": fn, "bytes": p.stat().st_size, "sha256": sha256_file(p), "path": str(p)}
            )
            print(f"{repo}/{fn}: {p.stat().st_size / 1e6:.1f} MB", flush=True)
    (raw / "sources.json").write_text(json.dumps(record, indent=2))
    return record


def normalise_text(s: str) -> str:
    """NFC, tabs to spaces (BabyLM speaker tags use tabs), no trailing spaces on lines."""
    s = unicodedata.normalize("NFC", s).replace("\t", " ")
    return "\n".join(line.rstrip() for line in s.split("\n"))


def _para_key(s: str) -> str:
    return hashlib.sha1(" ".join(s.lower().split()).encode()).hexdigest()[:16]


def doc_split(text: str) -> str:
    """'dev', 'test' or 'train', from the hash of the document text."""
    b = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little") % SPLIT_MOD
    return "dev" if b == 0 else "test" if b == 1 else "train"


def iter_babylm_docs(path: Path) -> Iterator[str]:
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n").strip()
            if not line:
                if buf:
                    yield "\n".join(buf)
                    buf = []
                continue
            buf.append(line)
            if len(buf) >= MAX_DOC_LINES:
                yield "\n".join(buf)
                buf = []
    if buf:
        yield "\n".join(buf)


def iter_wiki_docs(parquet: Path, seen_paras: set[str]) -> Iterator[str]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["text"])
    for batch in table.to_batches(max_chunksize=2048):
        for text in batch.column(0).to_pylist():
            paras = [p.strip() for p in text.split("\n") if p.strip()]
            kept = [p for p in paras if _para_key(p) not in seen_paras]
            if kept:
                yield "\n".join(kept)


def iter_documents(raw_dir: str | Path, limit_per_source: int = 0) -> Iterator[tuple[str, str]]:
    """Yield (source, normalised document text) over the whole human corpus."""
    raw = Path(raw_dir)
    bdir = raw / BABYLM_REPO.replace("/", "__")
    seen: set[str] = set()
    for fn in BABYLM_FILES:
        n = 0
        for doc in iter_babylm_docs(bdir / fn):
            if fn.startswith("simple_wiki"):
                seen.update(_para_key(line) for line in doc.split("\n"))
            yield fn.split(".")[0], normalise_text(doc)
            n += 1
            if limit_per_source and n >= limit_per_source:
                break
    wdir = raw / WIKI_REPO.replace("/", "__")
    n = 0
    for doc in iter_wiki_docs(wdir / WIKI_FILES[0], seen):
        yield "wikipedia_simple", normalise_text(doc)
        n += 1
        if limit_per_source and n >= limit_per_source:
            break


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))
