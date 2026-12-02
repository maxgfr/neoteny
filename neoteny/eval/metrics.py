"""Metrics of SPEC §5.3: exact match of generated answers, perplexity, cloze, next-token accuracy,
aggregation per stream class."""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import torch

from neoteny.config import BOS, PAD
from neoteny.data.episodes import normalise_answer


def em(generated: str, answer: str) -> bool:
    """Exact string match after whitespace and case normalisation (SPEC §5.1)."""
    return normalise_answer(generated) == normalise_answer(answer)


@torch.no_grad()
def perplexity(model, tokens: np.ndarray, seq_len: int, device=None, batch: int = 16) -> float:
    """Closed-book perplexity of a token slice cut into windows of `seq_len` (BOS-prefixed)."""
    device = device or next(model.parameters()).device
    toks = np.asarray(tokens, dtype=np.int64)
    w = seq_len - 1
    chunks = [toks[i : i + w] for i in range(0, len(toks) - 1, w) if len(toks[i : i + w]) > 1]
    nll, n = 0.0, 0
    for b0 in range(0, len(chunks), batch):
        cs = chunks[b0 : b0 + batch]
        L = max(len(c) for c in cs) + 1
        x = torch.full((len(cs), L), PAD, dtype=torch.long)
        m = torch.zeros(len(cs), L - 1, dtype=torch.bool)
        for j, c in enumerate(cs):
            x[j, 0] = BOS
            x[j, 1 : len(c) + 1] = torch.from_numpy(c)
            m[j, : len(c)] = True
        x = x.to(device)
        lp = torch.log_softmax(model(x)["logits"][:, :-1].float(), -1).gather(2, x[:, 1:, None])[:, :, 0]
        m = m.to(device)
        nll -= float((lp * m).sum())
        n += int(m.sum())
    return math.exp(nll / max(1, n))


@torch.no_grad()
def token_nll(model, tokens: np.ndarray, seq_len: int, device=None, batch: int = 16) -> np.ndarray:
    """The per-token negative log-likelihoods behind `perplexity` (same windows, same BOS): entry i
    is the NLL of tokens[i], for the first N tokens that `perplexity` scores; exp(mean) is its
    value."""
    device = device or next(model.parameters()).device
    toks = np.asarray(tokens, dtype=np.int64)
    w = seq_len - 1
    chunks = [toks[i : i + w] for i in range(0, len(toks) - 1, w) if len(toks[i : i + w]) > 1]
    out = []
    for b0 in range(0, len(chunks), batch):
        cs = chunks[b0 : b0 + batch]
        L = max(len(c) for c in cs) + 1
        x = torch.full((len(cs), L), PAD, dtype=torch.long)
        for j, c in enumerate(cs):
            x[j, 0] = BOS
            x[j, 1 : len(c) + 1] = torch.from_numpy(c)
        x = x.to(device)
        lp = torch.log_softmax(model(x)["logits"][:, :-1].float(), -1).gather(2, x[:, 1:, None])[:, :, 0]
        lp = lp.cpu().numpy()
        for j, c in enumerate(cs):
            out.append(-lp[j, : len(c)].astype(np.float64))
    return np.concatenate(out) if out else np.zeros(0)


_WORD = re.compile(r"^[A-Za-z]{4,}$")


def cloze_items(tok, docs: list[np.ndarray], n: int, seed: int = 0, max_prompt_tokens: int = 48) -> list[dict]:
    """Human cloze (SPEC §5.3): held-out sentences, predict the last content word (alphabetic,
    at least 4 letters, right before the final full stop). Deterministic in `seed`. Each item names
    the index of its document in `docs` (`doc`)."""
    rng = np.random.default_rng(seed)
    items, seen = [], set()
    order = rng.permutation(len(docs))
    for i in order:
        text = tok.decode([int(t) for t in docs[i] if t > 7])
        for sent in re.split(r"(?<=[.!?])\s+", text):
            sent = " ".join(sent.split())
            m = re.match(r"^(.*\S)\s+(\S+)\.$", sent)
            if not m or not _WORD.match(m.group(2)) or len(sent.split()) < 5:
                continue
            prompt, word = m.group(1), m.group(2)
            if prompt in seen:
                continue
            ids = tok.encode(prompt)
            if len(ids) > max_prompt_tokens:
                continue
            seen.add(prompt)
            items.append({"prompt": prompt, "answer": word, "prompt_ids": [BOS] + ids,
                          "max_new": len(tok.encode(" " + word)) + 1, "doc": int(i)})
            if len(items) >= n:
                return items
    return items


def next_token_accuracy(model, seqs: list[list[int]], start: list[int], device=None) -> float:
    """Teacher-forced closed-book argmax accuracy on positions >= start[i] (noise continuations)."""
    device = device or next(model.parameters()).device
    hit = tot = 0
    with torch.no_grad():
        for s, st in zip(seqs, start):
            x = torch.tensor([s], device=device)
            pred = model(x)["logits"][0, :-1].argmax(-1).cpu().tolist()
            for t in range(max(0, st - 1), len(s) - 1):
                hit += int(pred[t] == s[t + 1])
                tot += 1
    return hit / max(1, tot)


def by_class(rows: list[dict], key: str, cls_key: str = "cls") -> dict[str, float]:
    acc: dict[str, list] = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            acc[r[cls_key]].append(float(r[key]))
    return {c: float(np.mean(v)) for c, v in sorted(acc.items())}


def mean(xs) -> float:
    xs = [float(x) for x in xs]
    return float(np.mean(xs)) if xs else float("nan")
