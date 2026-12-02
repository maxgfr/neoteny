"""Address by meaning (issue #38, exploratory, outside prereg-v1): a static embedding model chooses
the pebbles a question reads; Poucet's own keys still point at the span inside them.

The model is `minishlab/potion-base-8M` (model2vec, MIT licence on the Hub; 29,528 tokens × 256
dimensions, a BERT-uncased WordPiece tokenizer). A static embedding is a token lookup and a mean:
the text is tokenised without special tokens, the unknown token is dropped, the rows of the
embedding table are averaged and the result is normalised (model2vec's `StaticModel.encode`; an
empty text gives the zero vector). Every sum runs in float64, element by element in token order and
dot products from the first dimension to the last, here and in the page (web/src/embed.ts), so both
give the same cosines bit for bit.

The read set of a question is the at most K live pebbles with the highest cosine between the
question's embedding and the embedding of the pebble's text (its span, decoded), kept if the cosine
is at least τ_emb (ties: lower id). τ_emb is derived on dev by the two-sided rule of
docs/DEMO-BUILD.md (neoteny.demo.threshold).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

REPO = "minishlab/potion-base-8M"
REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
FILES = {
    "config.json": "2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553",
    "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
    "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
}
LICENSE = "MIT"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class StaticEmbedder:
    """model2vec static embeddings from a tokenizer.json and an `embeddings` table."""

    def __init__(self, tokenizer_json: str | Path, table: np.ndarray, normalize: bool = True) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json))
        model = json.loads(Path(tokenizer_json).read_text())["model"]
        self.unk = self.tok.token_to_id(model["unk_token"]) if model.get("unk_token") else None
        self.table = np.asarray(table, dtype=np.float32)
        self.normalize = normalize

    @classmethod
    def from_dir(cls, d: str | Path) -> "StaticEmbedder":
        from safetensors.numpy import load_file

        d = Path(d)
        cfg = json.loads((d / "config.json").read_text())
        return cls(d / "tokenizer.json", load_file(str(d / "model.safetensors"))["embeddings"], bool(cfg.get("normalize", True)))

    @classmethod
    def from_hub(cls, repo: str = REPO, revision: str = REVISION, files: dict[str, str] = FILES) -> "StaticEmbedder":
        """The pinned files of the Hub, each checked against its sha256."""
        from huggingface_hub import hf_hub_download

        paths = {}
        for name, want in files.items():
            p = Path(hf_hub_download(repo, name, revision=revision))
            if _sha256(p) != want:
                raise SystemExit(f"{repo}/{name}: sha256 {_sha256(p)}, expected {want}")
            paths[name] = p
        return cls.from_dir(paths["model.safetensors"].parent)

    def ids(self, text: str) -> list[int]:
        """Token ids as model2vec reads them: no special tokens, the unknown token dropped."""
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return [i for i in ids if i != self.unk]

    def encode(self, texts: list[str]) -> np.ndarray:
        """[N, dim] float64: the mean of the token rows (summed in token order), normalised."""
        out = np.zeros((len(texts), self.table.shape[1]), np.float64)
        for n, t in enumerate(texts):
            ids = self.ids(t)
            if not ids:
                continue
            v = np.zeros(self.table.shape[1], np.float64)
            for i in ids:
                v += self.table[i].astype(np.float64)
            v /= len(ids)
            if self.normalize:
                norm = math.sqrt(_dot(v.tolist(), v.tolist()))
                if norm > 0:
                    v /= norm
            out[n] = v
        return out


def _dot(a: list[float], b: list[float]) -> float:
    """Sequential float64 dot product (the order of web/src/embed.ts)."""
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def cosines(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """[Q, P] cosines of normalised embeddings (a zero vector has cosine 0 with everything)."""
    out = np.zeros((q.shape[0], p.shape[0]))
    pl = p.tolist()
    for i, a in enumerate(q.tolist()):
        for j, b in enumerate(pl):
            out[i, j] = _dot(a, b)
    return out


def choose(cos: np.ndarray, ids: list[int], tau: float, k: int) -> list[int]:
    """The read set of one question: the at most `k` pebbles (ids, in `ids` order of the row) with
    the highest cosine, kept if at least `tau`; ties go to the lower id."""
    order = sorted(range(len(ids)), key=lambda j: (-float(cos[j]), ids[j]))
    return [ids[j] for j in order[:k] if float(cos[j]) >= tau]
