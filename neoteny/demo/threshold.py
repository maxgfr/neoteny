"""The two-sided threshold rule of the demo (docs/DEMO-BUILD.md section 3, issue #24; reused for
τ_open by issue #42 and for the address by meaning, τ_emb, by issue #38). Dev only.

Positives are the cosines of the gold pebble of answerable questions whose fact was written,
negatives the top-1 cosines of questions about facts never stated, per dev set. The threshold is
the midpoint between sorted observed values (all sets pooled) that maximises the balanced accuracy
(TPR + TNR) / 2 averaged over the sets; ties go to the lowest midpoint (numpy's argmax).
"""

from __future__ import annotations

import numpy as np


def balanced_curve(pos: np.ndarray, neg: np.ndarray, grid: np.ndarray) -> np.ndarray:
    tpr = (pos[None, :] >= grid[:, None]).mean(1)
    tnr = (neg[None, :] < grid[:, None]).mean(1)
    return (tpr + tnr) / 2


def two_sided(dist: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """`dist` maps a dev set to (positives, negatives). Returns the threshold, its balanced
    accuracy and per-set rates and means."""
    allv = np.sort(np.concatenate([np.concatenate(v) for v in dist.values()]))
    grid = np.unique((allv[1:] + allv[:-1]) / 2)
    bal = np.mean([balanced_curve(p, n, grid) for p, n in dist.values()], axis=0)
    i = int(np.argmax(bal))
    tau = float(grid[i])
    return {"tau": tau, "balanced_accuracy": float(bal[i]),
            "per_set": {s: {"n_pos": len(p), "n_neg": len(n), "tpr": float((p >= tau).mean()), "tnr": float((n < tau).mean()),
                            "pos_mean": float(p.mean()), "neg_mean": float(n.mean()),
                            "neg_p99": float(np.quantile(n, 0.99)), "pos_p05": float(np.quantile(p, 0.05))}
                        for s, (p, n) in dist.items()},
            "distributions": {s: {"pos": p.tolist(), "neg": n.tolist()} for s, (p, n) in dist.items()}}
