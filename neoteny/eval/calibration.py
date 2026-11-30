"""Three-way readout and calibration (SPEC §2.7, §5.3).

At an answer position, with closed-book confidence conf = max_v softmax(logits^c / T_c)_v:
memory if m_t >= θ_m; habit else if conf >= θ_h; unknown otherwise. T_c is fitted by temperature
scaling on dev, then θ_m and θ_h by maximum macro-F1 on dev.
"""

from __future__ import annotations

import numpy as np
import torch

LABELS = ("memory", "habit", "unknown")


def fit_temperature(logits: torch.Tensor, gold: torch.Tensor, grid=None) -> float:
    """T minimising the NLL of `gold` under softmax(logits / T) (grid search on a log scale)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 121)) if grid is None else grid
    best, best_t = float("inf"), 1.0
    lg = logits.float()
    for t in grid:
        nll = float(torch.nn.functional.cross_entropy(lg / float(t), gold))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def readout(mass: np.ndarray, conf: np.ndarray, theta_m: float, theta_h: float) -> np.ndarray:
    mass, conf = np.asarray(mass), np.asarray(conf)
    return np.where(mass >= theta_m, 0, np.where(conf >= theta_h, 1, 2))


def macro_f1(pred: np.ndarray, gold: np.ndarray, n_classes: int = 3) -> float:
    f1s = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (gold == c))
        fp = np.sum((pred == c) & (gold != c))
        fn = np.sum((pred != c) & (gold == c))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def fit_readout(mass, conf, gold, grid: int = 41) -> tuple[float, float, float]:
    """(θ_m, θ_h, macro-F1) maximising macro-F1 on dev; ties go to the smaller thresholds."""
    mass, conf, gold = np.asarray(mass), np.asarray(conf), np.asarray(gold)
    best = (0.5, 0.5, -1.0)
    for tm in np.linspace(0, 1, grid):
        for th in np.linspace(0, 1, grid):
            f = macro_f1(readout(mass, conf, tm, th), gold)
            if f > best[2] + 1e-12:
                best = (float(tm), float(th), f)
    return best


def ece(conf, correct, bins: int = 15) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    conf, correct = np.asarray(conf, dtype=np.float64), np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def auroc(scores, labels) -> float:
    """Area under the ROC curve of `scores` for positive `labels` (Mann-Whitney, ties halved)."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    rp = r[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def accuracy_at_coverage(conf, correct, coverage: float = 0.8) -> float:
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    k = max(1, int(round(coverage * len(conf))))
    keep = np.argsort(-conf, kind="mergesort")[:k]
    return float(correct[keep].mean())


def calibration_report(rows: list[dict], T_c: float, theta_m: float, theta_h: float) -> dict:
    """rows: dicts with mass, logits0 (closed logits at the first answer position), label (0 memory,
    1 habit, 2 unknown), correct (system EM), conf (answer confidence), answerable (bool)."""
    if not rows:
        return {}
    mass = np.array([r["mass"] for r in rows])
    conf_c = np.array([float(torch.softmax(r["logits0"].float() / T_c, -1).max()) for r in rows])
    gold = np.array([r["label"] for r in rows])
    pred = readout(mass, conf_c, theta_m, theta_h)
    conf = np.array([r["conf"] for r in rows])
    correct = np.array([r["correct"] for r in rows], dtype=float)
    answerable = np.array([r["answerable"] for r in rows], dtype=bool)
    know = np.maximum(mass, conf_c)
    return {
        "n": len(rows),
        "readout_accuracy": float((pred == gold).mean()),
        "readout_macro_f1": macro_f1(pred, gold),
        "readout_counts": {LABELS[c]: int((pred == c).sum()) for c in range(3)},
        "gold_counts": {LABELS[c]: int((gold == c).sum()) for c in range(3)},
        "ece_15": ece(conf, correct),
        "auroc_answerable_vs_unknown": auroc(know, answerable),
        "accuracy_at_80_coverage": accuracy_at_coverage(conf, correct, 0.8),
    }
