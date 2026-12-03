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


# ----------------------------------------------------------------- issue #12 readings (docs/KV.md)

CLASS_GROUPS = (("RET", ("RET",)), ("ONE", ("ONE",)), ("NOISE", ("NOISE",)), ("LIE", ("LIE1", "LIEREP")),
                ("HUMAN", ("HUMAN",)))


def class_group(cls: str | None) -> str:
    for g, members in CLASS_GROUPS:
        if cls in members:
            return g
    return "other"


def credit_readings(tr: CreditTracker, cls_of: dict[int, str] | None = None, fractions=(0.10, 0.25), n_days: int = 8,
                    lag: int = 2) -> dict:
    """The readings of docs/KV.md (issue #12, reported, not gated) over every pebble written and
    read at least once: Spearman of the six signal pairs and of mass and reads against |relief|;
    top-k overlap with relief at k = each fraction of the population, with its chance level k/N;
    the share of negative relief among the top 10% by mass; per class group, the count, median
    mass, median relief and share with relief > 0; and the stability of credit over later text,
    per day (relief earned on day d against day d + lag, pebbles read on both days) and cumulative
    (relief up to the end of day d against up to the end of day d + lag, pebbles read by day d)."""
    cls_of = cls_of or {}
    ids = sorted(pid for pid in tr.reads if pid in tr.surprise)
    N = len(ids)
    if N < 3:
        return {"n_pebbles": N}
    sig = {
        "mass": np.array([tr.mass[i] for i in ids], dtype=np.float64),
        "reads": np.array([tr.reads[i] for i in ids], dtype=np.float64),
        "surprise": np.array([tr.surprise[i] for i in ids], dtype=np.float64),
        "relief": np.array([tr.relief[i] for i in ids], dtype=np.float64),
    }
    rel = sig["relief"]
    corr = {f"{a}~{b}": spearman(sig[a], sig[b]) for i, a in enumerate(SIGNALS) for b in SIGNALS[i + 1 :]}
    corr["mass~|relief|"] = spearman(sig["mass"], np.abs(rel))
    corr["reads~|relief|"] = spearman(sig["reads"], np.abs(rel))
    overlap = {}
    for f in fractions:
        k = max(1, round(f * N))
        overlap[f"{round(100 * f)}%"] = {"k": k, "chance": k / N,
                                         **{s: topk_overlap(sig[s], rel, k) for s in ("mass", "reads", "surprise")}}
    k10 = max(1, round(0.10 * N))
    top_mass = np.argsort(-sig["mass"], kind="mergesort")[:k10]
    top_rel = np.argsort(-rel, kind="mergesort")[:k10]
    sign = {"negative_share_all": float((rel < 0).mean()), "negative_share_top10_mass": float((rel[top_mass] < 0).mean()),
            "positive_share_all": float((rel > 0).mean()), "positive_share_top10_mass": float((rel[top_mass] > 0).mean()),
            "top10_relief_min": float(rel[top_rel].min())}
    groups: dict[str, list[int]] = {}
    for j, i in enumerate(ids):
        groups.setdefault(class_group(cls_of.get(i)), []).append(j)
    by_class = {}
    for g, js in sorted(groups.items()):
        js_ = np.array(js)
        by_class[g] = {"n": len(js), "median_mass": float(np.median(sig["mass"][js_])),
                       "median_relief": float(np.median(rel[js_])), "positive_share": float((rel[js_] > 0).mean()),
                       "median_reads": float(np.median(sig["reads"][js_])),
                       "top10_mass_n": int(np.isin(js_, top_mass).sum()), "top10_relief_n": int(np.isin(js_, top_rel).sum())}
    daily = {i: np.zeros(n_days) for i in ids}
    read_on: dict[int, set[int]] = {i: set() for i in ids}
    for i in ids:
        for d, u in tr.series.get(i, []):
            if 0 <= int(d) < n_days:
                daily[i][int(d)] += float(u)
                read_on[i].add(int(d))
    per_day, cum = {}, {}
    for d in range(n_days - lag):
        both = [i for i in ids if d in read_on[i] and d + lag in read_on[i]]
        per_day[str(d)] = {"spearman": spearman([daily[i][d] for i in both], [daily[i][d + lag] for i in both]),
                           "n": len(both)}
        by_d = [i for i in ids if any(x <= d for x in read_on[i])]
        cum[str(d)] = {"spearman": spearman([daily[i][: d + 1].sum() for i in by_d],
                                            [daily[i][: d + lag + 1].sum() for i in by_d]), "n": len(by_d)}
    finite = [v["spearman"] for v in per_day.values() if np.isfinite(v["spearman"])]
    return {"n_pebbles": N, "spearman": corr, "topk_overlap_with_relief": overlap, "relief_sign": sign,
            "by_class": by_class,
            "stability": {"lag_days": lag, "per_day": per_day, "per_day_mean": float(np.mean(finite)) if finite else float("nan"),
                          "cumulative": cum}}
