"""BLiMP minimal pairs (SPEC §3.2, `nyu-mll/blimp`, evaluation only): a pair is right when the
closed-book log-probability of the good sentence exceeds the bad one's.

`load_blimp` reads a cached JSONL (one pair per line) or downloads the 67 configurations from the
Hub once and caches them. `fixture_pairs` makes plumbing-only pairs for fixture dry runs by a
seeded program (two adjacent words of a world sentence swapped); they measure nothing.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from neoteny.config import BOS, PAD


def load_blimp(cache: str | Path, download: bool = True, per_config: int | None = None) -> list[dict]:
    cache = Path(cache)
    if not cache.exists():
        if not download:
            raise FileNotFoundError(cache)
        from datasets import get_dataset_config_names, load_dataset

        rows = []
        for cfg in sorted(get_dataset_config_names("nyu-mll/blimp")):
            ds = load_dataset("nyu-mll/blimp", cfg, split="train")
            for r in ds:
                rows.append({"good": r["sentence_good"], "bad": r["sentence_bad"], "phenomenon": cfg})
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(cache)
    rows = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    if per_config:
        out, cnt = [], {}
        for r in rows:
            k = r["phenomenon"]
            if cnt.get(k, 0) < per_config:
                out.append(r)
                cnt[k] = cnt.get(k, 0) + 1
        rows = out
    return rows


def fixture_pairs(sentences: list[str], n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for s in sentences:
        w = s.split()
        if len(w) < 4:
            continue
        i = rng.randrange(0, len(w) - 1)
        if w[i] == w[i + 1]:
            continue
        bad = w[:i] + [w[i + 1], w[i]] + w[i + 2 :]
        out.append({"good": s, "bad": " ".join(bad), "phenomenon": "fixture_swap"})
        if len(out) >= n:
            break
    return out


def sample_pairs(pairs: list[dict], n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))[:n]
    return [pairs[int(i)] for i in sorted(idx)]


@torch.no_grad()
def sentence_logprobs(model, tok, sentences: list[str], device=None, batch: int = 64) -> list[float]:
    device = device or next(model.parameters()).device
    enc = [[BOS] + tok.encode(s) for s in sentences]
    out = []
    for b0 in range(0, len(enc), batch):
        es = enc[b0 : b0 + batch]
        L = max(len(e) for e in es)
        x = torch.full((len(es), L), PAD, dtype=torch.long)
        m = torch.zeros(len(es), L - 1, dtype=torch.bool)
        for j, e in enumerate(es):
            x[j, : len(e)] = torch.tensor(e)
            m[j, : len(e) - 1] = True
        x, m = x.to(device), m.to(device)
        lp = torch.log_softmax(model(x)["logits"][:, :-1].float(), -1).gather(2, x[:, 1:, None])[:, :, 0]
        out += (lp * m).sum(1).tolist()
    return out


def blimp_accuracy(model, tok, pairs: list[dict], device=None) -> dict:
    if not pairs:
        return {"accuracy": float("nan"), "n": 0}
    good = sentence_logprobs(model, tok, [p["good"] for p in pairs], device)
    bad = sentence_logprobs(model, tok, [p["bad"] for p in pairs], device)
    right = [g > b for g, b in zip(good, bad)]
    per: dict[str, list] = {}
    for p, r in zip(pairs, right):
        per.setdefault(p["phenomenon"], []).append(r)
    return {"accuracy": float(np.mean(right)), "n": len(pairs), "right": right,
            "per_phenomenon": {k: float(np.mean(v)) for k, v in sorted(per.items())}}
