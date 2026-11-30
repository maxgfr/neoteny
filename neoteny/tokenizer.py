"""Byte-level BPE tokenizer, 8,192 tokens (SPEC §3.4).

Normaliser NFC; pre-tokeniser `Split(Regex(SPLIT_PATTERN), behavior="isolated")` then
`ByteLevel(add_prefix_space=False, use_regex=False)`. Special tokens at ids 0-7.

Amendment 2 (docs/AMENDMENTS.md): the 32 ASCII punctuation characters form pre-tokens of their
own, so a word is cut into the same tokens whatever punctuation follows it (" Togon." is
" Togon" + "."; before the amendment it was " Tog" + "on." and the pointer could not copy "on").
Pieces, scanned left to right:
  1. an optional space, then the longest run of characters that are neither space, newline nor
     ASCII punctuation ("word");
  2. an optional space, then the longest run of ASCII punctuation;
  3. a newline;
  4. a lone space (one not followed by a word or punctuation character).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from neoteny.config import BOS, EOS, PAD, SEP, SPECIAL_TOKENS

PRE_TOKENIZER_NAME = "space-prefix-punct-v2"
ASCII_PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"  # string.punctuation, U+0021-002F, 003A-0040, 005B-0060, 007B-007E
SPLIT_PATTERN = r" ?[^ \n!-/:-@\[-`{-~]+| ?[!-/:-@\[-`{-~]+|\n| "


def pretokenize(text: str) -> list[str]:
    """Reference scanner for SPLIT_PATTERN (the pieces the Rust engine must produce)."""
    out, i, n = [], 0, len(text)
    kind = lambda c: "nl" if c == "\n" else "sp" if c == " " else "p" if c in ASCII_PUNCT else "w"  # noqa: E731
    while i < n:
        start = i
        if text[i] == " " and i + 1 < n and kind(text[i + 1]) in ("w", "p"):
            i += 1
        k = kind(text[i])
        if k in ("w", "p"):
            while i < n and kind(text[i]) == k:
                i += 1
        else:
            i += 1
        out.append(text[start:i])
    return out


def new_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(texts: Iterable[str], vocab_size: int = 8192, min_frequency: int = 2) -> Tokenizer:
    tok = new_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    return tok


class PoucetTokenizer:
    """Thin wrapper: plain lists of ints, no special tokens added implicitly."""

    bos_id, eos_id, pad_id, sep_id = BOS, EOS, PAD, SEP

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()

    @classmethod
    def from_file(cls, path: str | Path) -> "PoucetTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        self.tok.save(str(path))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: Iterable[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def n_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def iter_tokens(self, texts: Iterable[str], batch: int = 1024) -> Iterator[list[int]]:
        buf: list[str] = []
        for t in texts:
            buf.append(t)
            if len(buf) >= batch:
                yield from self.encode_batch(buf)
                buf = []
        if buf:
            yield from self.encode_batch(buf)
