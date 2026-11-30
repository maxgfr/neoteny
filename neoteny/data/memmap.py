"""uint16 token memmaps with a document index (SPEC §3.4).

Layout for a split `s` in directory `d`:
  d/human_s.bin    uint16 tokens; every document is followed by EOS
  d/human_s.idx    int64 array of document start offsets (n_docs + 1 entries, last = total)
  d/meta.json      sizes, tokenizer sha256, source record
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class MemmapWriter:
    def __init__(self, path_bin: Path, path_idx: Path, buffer_tokens: int = 1 << 22) -> None:
        self.path_bin, self.path_idx = Path(path_bin), Path(path_idx)
        self.f = open(self.path_bin, "wb")
        self.offsets = [0]
        self.buf: list[np.ndarray] = []
        self.buf_n = 0
        self.buffer_tokens = buffer_tokens

    def add(self, ids: list[int]) -> None:
        a = np.asarray(ids, dtype=np.uint16)
        self.buf.append(a)
        self.buf_n += len(a)
        self.offsets.append(self.offsets[-1] + len(a))
        if self.buf_n >= self.buffer_tokens:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            np.concatenate(self.buf).tofile(self.f)
            self.buf, self.buf_n = [], 0

    def close(self) -> int:
        self.flush()
        self.f.close()
        np.asarray(self.offsets, dtype=np.int64).tofile(self.path_idx)
        return self.offsets[-1]


class TokenMemmap:
    """Read side: random windows of a fixed length over the token stream."""

    def __init__(self, path_bin: str | Path, path_idx: str | Path | None = None) -> None:
        self.tokens = np.memmap(path_bin, dtype=np.uint16, mode="r")
        self.offsets = np.fromfile(path_idx, dtype=np.int64) if path_idx else None

    def __len__(self) -> int:
        return len(self.tokens)

    def window(self, start: int, length: int) -> np.ndarray:
        return np.asarray(self.tokens[start : start + length], dtype=np.int64)

    def sample_windows(self, rng: np.random.Generator, n: int, length: int) -> np.ndarray:
        starts = rng.integers(0, len(self.tokens) - length, size=n)
        return np.stack([self.window(int(s), length) for s in starts])

    def document(self, i: int) -> np.ndarray:
        assert self.offsets is not None
        return np.asarray(self.tokens[self.offsets[i] : self.offsets[i + 1]], dtype=np.int64)

    @property
    def n_docs(self) -> int:
        return 0 if self.offsets is None else len(self.offsets) - 1
