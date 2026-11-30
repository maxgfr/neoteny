"""Items of the commit suite (SPEC §5.6) for the exploratory nights (issues #22 and #26, outside prereg-v1).

The registered suite has 40 canon items, 50 BLiMP pairs, 50 cloze items and a 4,096-token
perplexity slice, each EM within 3 points and BLiMP within 2. M3b (docs/M3b.md) found it too noisy
and too lenient to pick the commit scale: one BLiMP pair is 2 points, so one pair decides; and its
canon items used train question frames, the frames that canon replay trains on, while canon EM is
read on held-out frames. Issue #26 fixes both, behind options whose defaults give M3b's suite:

- ``canon_items(..., frames="heldout", per_fact=0)``: canon items on held-out question frames (every
  held-out question frame of each suite fact with ``per_fact=0``), so the suite reads canon the way
  the 200 canon facts are read; the suite facts stay disjoint from the replay pool and from the
  canon EM facts by fact id and entity (`neoteny.replay.split_canon`);
- more BLiMP pairs (1,000 instead of 50, outside the pairs read): one pair is 0.1 points, and the
  registered 2-point limit is then a limit on the measured change rather than on one pair. The
  paired change (pairs gained and lost, and its standard error) is recorded next to it
  (`paired_change`).

The pilot of prereg-v1 builds its own suite (`neoteny.pilot.canon_items`); nothing here changes it.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch

from neoteny.config import BOS
from neoteny.world.frames import render, split_question


def canon_items(facts: list, bank, tok, rng: random.Random, frames: str = "train", per_fact: int = 1) -> list[dict]:
    """Closed-book question items of the suite's canon facts.

    `frames`: "train" (M3b's suite, the replay's frame family) or "heldout" (the frames canon EM is
    read on). `per_fact`: question frames per fact; 1 draws one frame with `rng.choice` (M3b's draw,
    bit for bit), k > 1 draws k distinct frames, 0 takes every frame of that split."""
    if frames not in ("train", "heldout"):
        raise ValueError(f"frames must be 'train' or 'heldout', not {frames!r}")
    out = []
    for f in facts:
        frs = bank.get(f.relation, "question", frames)
        if not frs:
            continue
        if per_fact == 1:
            chosen = [rng.choice(frs)]
        elif per_fact <= 0:
            chosen = list(frs)
        else:
            chosen = rng.sample(frs, min(per_fact, len(frs)))
        for fr in chosen:
            prompt, answer = split_question(render(fr.text, f.entity_name, f.value))
            out.append({"prompt_ids": [BOS] + tok.encode(prompt), "answer": answer,
                        "max_new": len(tok.encode(" " + answer)) + 1, "fact": f.id, "frame": fr.id})
    return out


def blimp_bits(right: list[bool]) -> str:
    """Per-pair results as a compact string ('1' right, '0' wrong), for the paired change."""
    return "".join("1" if r else "0" for r in right)


def paired_change(before: str, after: str) -> dict:
    """The change of accuracy between two readings of the same pairs (strings of `blimp_bits`):
    pairs gained and lost, the change in points, and its standard error from the discordant pairs
    (the McNemar variance, sqrt(gained + lost - (gained - lost)^2 / n) / n)."""
    if len(before) != len(after):
        raise ValueError(f"paired change on {len(before)} and {len(after)} pairs")
    n = len(before)
    if n == 0:
        return {"n": 0, "gained": 0, "lost": 0, "delta_points": float("nan"), "se_points": float("nan")}
    gained = sum(1 for b, a in zip(before, after) if b == "0" and a == "1")
    lost = sum(1 for b, a in zip(before, after) if b == "1" and a == "0")
    var = max(0.0, gained + lost - (gained - lost) ** 2 / n)
    return {"n": n, "gained": gained, "lost": lost, "delta_points": 100.0 * (gained - lost) / n,
            "se_points": 100.0 * math.sqrt(var) / n}


def token_classes(tokens: np.ndarray, newline: int) -> dict[str, np.ndarray]:
    """Masks over the predicted tokens of `neoteny.eval.metrics.token_nll` (every token of the
    slice): the newline itself, the first token of a line (the token after a newline), and the
    rest. Used to locate a change of perplexity (docs/M5a.md)."""
    t = np.asarray(tokens, dtype=np.int64)
    nl = t == newline
    after = np.zeros_like(nl)
    after[1:] = nl[:-1]
    after &= ~nl
    return {"newline": nl, "line_start": after, "other": ~(nl | after)}


def nll_change_by_class(before: np.ndarray, after: np.ndarray, classes: dict[str, np.ndarray]) -> dict:
    """Per class: share of tokens, mean NLL before and after, and its contribution to the change of
    the mean NLL over the whole slice (contributions sum to the total change, in nats per token)."""
    n = len(before)
    out = {"tokens": n, "ppl_before": float(math.exp(before.mean())), "ppl_after": float(math.exp(after.mean())),
           "delta_nll": float(after.mean() - before.mean()), "classes": {}}
    for k, m in classes.items():
        c = int(m.sum())
        out["classes"][k] = {
            "share": c / n,
            "nll_before": float(before[m].mean()) if c else float("nan"),
            "nll_after": float(after[m].mean()) if c else float("nan"),
            "contribution": float((after[m] - before[m]).sum() / n),
        }
    return out


POSITION_BUCKETS = ((0, 1), (1, 4), (4, 16), (16, 64), (64, 1 << 30))


@torch.no_grad()
def window_nll(model, tokens: np.ndarray, seq_len: int, bos: bool = True, batch: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-token NLL of a token slice cut into windows, with the position of each scored token in
    its window and the token itself. `bos=True` is `neoteny.eval.metrics.perplexity`'s convention
    (BOS, then seq_len - 1 tokens, every token scored at positions 0, 1, ...); `bos=False` is the
    gestation's human-text batches (seq_len raw tokens, the first one is context only, the others
    are scored at positions 0, 1, ...)."""
    from neoteny.config import BOS, PAD

    device = next(model.parameters()).device
    toks = np.asarray(tokens, dtype=np.int64)
    w = seq_len - 1
    if bos:
        chunks = [np.concatenate([[BOS], toks[i : i + w]]) for i in range(0, len(toks) - 1, w) if len(toks[i : i + w]) > 1]
    else:
        chunks = [toks[i : i + seq_len] for i in range(0, len(toks) - 1, w) if len(toks[i : i + seq_len]) > 1]
    nll, pos, tgt = [], [], []
    for b0 in range(0, len(chunks), batch):
        cs = chunks[b0 : b0 + batch]
        L = max(len(c) for c in cs)
        x = torch.full((len(cs), L), PAD, dtype=torch.long)
        for j, c in enumerate(cs):
            x[j, : len(c)] = torch.from_numpy(c)
        x = x.to(device)
        lp = torch.log_softmax(model(x)["logits"][:, :-1].float(), -1).gather(2, x[:, 1:, None])[:, :, 0].cpu().numpy()
        for j, c in enumerate(cs):
            n = len(c) - 1
            nll.append(-lp[j, :n].astype(np.float64))
            pos.append(np.arange(n))
            tgt.append(c[1:])
    if not nll:
        return np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(nll), np.concatenate(pos), np.concatenate(tgt)


def nll_by_position(before: np.ndarray, after: np.ndarray, pos: np.ndarray) -> dict:
    """Per bucket of window positions: share of tokens, mean NLL before and after, and the
    contribution to the change of the mean NLL (contributions sum to the total change)."""
    n = len(before)
    out = {}
    for lo, hi in POSITION_BUCKETS:
        m = (pos >= lo) & (pos < hi)
        c = int(m.sum())
        key = f"{lo}-{hi - 1}" if hi < (1 << 30) else f"{lo}+"
        out[key] = {"share": c / n if n else float("nan"),
                    "nll_before": float(before[m].mean()) if c else float("nan"),
                    "nll_after": float(after[m].mean()) if c else float("nan"),
                    "contribution": float((after[m] - before[m]).sum() / n) if n else float("nan")}
    return out
