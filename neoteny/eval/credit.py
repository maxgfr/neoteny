"""Credit signals against exact leave-one-out relief (issue #12, reported, not gated).

For every pebble that was retrieved at least once, four signals are accumulated over the stream
from the day's event reports:

- ``mass``: accumulated memory attention mass, Σ over read positions of the pebble's α mass (the
  H2O-style signal of KV eviction);
- ``reads``: number of events in which the pebble was in a read set (read count);
- ``surprise``: g at write;
- ``relief``: exact leave-one-out relief summed over every event that read it (§2.3, nats;
  below the mass floor included, unlike E).

`measure` returns the Spearman rank correlation of every pair, the top-k overlap of each signal
with relief, and the stability of a pebble's credit over later text (split-half rank correlation
of its relief, and the rank correlation of relief earned before and after each night).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

SIGNALS = ("mass", "reads", "surprise", "relief")


def rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_overlap(a, b, k: int) -> float:
    """|top-k(a) ∩ top-k(b)| / k (ties broken by index)."""
    a, b = np.asarray(a), np.asarray(b)
    k = min(k, len(a))
    if k == 0:
        return float("nan")
    ta = set(np.argsort(-a, kind="mergesort")[:k].tolist())
    tb = set(np.argsort(-b, kind="mergesort")[:k].tolist())
    return len(ta & tb) / k


class CreditTracker:
    def __init__(self) -> None:
        self.mass: dict[int, float] = defaultdict(float)
        self.reads: dict[int, int] = defaultdict(int)
        self.relief: dict[int, float] = defaultdict(float)
        self.series: dict[int, list[tuple[int, float]]] = defaultdict(list)  # (day, relief) per read event
        self.surprise: dict[int, float] = {}

    def update(self, rep, day: int) -> None:
        if rep.wrote is not None:
            self.surprise[rep.wrote] = float(rep.surprise)
        for pid, m in getattr(rep, "pebble_mass", {}).items():
            self.mass[pid] += float(m)
            self.reads[pid] += 1
        for pid, u in getattr(rep, "pebble_relief", {}).items():
            self.relief[pid] += float(u)
            self.series[pid].append((day, float(u)))

    def to_dict(self) -> dict:
        return {"mass": dict(self.mass), "reads": dict(self.reads), "relief": dict(self.relief),
                "series": {k: v for k, v in self.series.items()}, "surprise": dict(self.surprise)}

    @classmethod
    def from_dict(cls, d: dict) -> "CreditTracker":
        t = cls()
        t.mass.update({int(k): v for k, v in d["mass"].items()})
        t.reads.update({int(k): v for k, v in d["reads"].items()})
        t.relief.update({int(k): v for k, v in d["relief"].items()})
        t.series.update({int(k): [tuple(x) for x in v] for k, v in d["series"].items()})
        t.surprise.update({int(k): v for k, v in d["surprise"].items()})
        return t


def measure(tr: CreditTracker, ks=(48,), nights: list[int] | None = None) -> dict:
    ids = sorted(pid for pid in tr.reads if pid in tr.surprise)
    if len(ids) < 3:
        return {"n_pebbles": len(ids)}
    sig = {
        "mass": np.array([tr.mass[i] for i in ids]),
        "reads": np.array([tr.reads[i] for i in ids], dtype=float),
        "surprise": np.array([tr.surprise[i] for i in ids]),
        "relief": np.array([tr.relief[i] for i in ids]),
    }
    corr = {f"{a}~{b}": spearman(sig[a], sig[b]) for i, a in enumerate(SIGNALS) for b in SIGNALS[i + 1 :]}
    overlap = {}
    for k in list(ks) + [max(1, len(ids) // 10)]:
        overlap[str(k)] = {s: topk_overlap(sig[s], sig["relief"], k) for s in ("mass", "reads", "surprise")}
    # stability: split-half relief per pebble (events in order), over pebbles read at least twice
    first, second = [], []
    for i in ids:
        s = [u for _, u in tr.series.get(i, [])]
        if len(s) >= 2:
            h = len(s) // 2
            first.append(sum(s[:h]))
            second.append(sum(s[h:]))
    stab = {"split_half_spearman": spearman(first, second), "n": len(first)}
    if nights:
        per_night = {}
        for n in nights:
            before = [sum(u for d, u in tr.series.get(i, []) if d < n) for i in ids]
            after = [sum(u for d, u in tr.series.get(i, []) if d >= n) for i in ids]
            per_night[str(n)] = spearman(before, after)
        stab["before_after_spearman"] = per_night
    return {"n_pebbles": len(ids), "spearman": corr, "topk_overlap_with_relief": overlap, "stability": stab}


def merge(into: CreditTracker, delta: CreditTracker) -> None:
    """Add one day's tracker (shared day passes) into a lineage's tracker."""
    for k, v in delta.mass.items():
        into.mass[k] += v
    for k, v in delta.reads.items():
        into.reads[k] += v
    for k, v in delta.relief.items():
        into.relief[k] += v
    for k, v in delta.series.items():
        into.series[k].extend(v)
    into.surprise.update(delta.surprise)
