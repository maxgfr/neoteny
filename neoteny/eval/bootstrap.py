"""Statistics of SPEC §5.8: paired bootstrap over facts, ratio rule, Holm correction."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean of a - b over paired items (e.g. per-fact EM of two arms), with a percentile interval
    from `n` resamples of the items. Both arrays must be aligned on the same items."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs aligned arrays")
    d = a - b
    if len(d) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "excludes_zero": False}
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for k in range(0, n, 1000):
        m = min(1000, n - k)
        idx = rng.integers(0, len(d), size=(m, len(d)))
        means[k : k + m] = d[idx].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d)),
            "excludes_zero": bool(lo > 0 or hi < 0), "p_two_sided": float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean())))}


def ratio_rule(rate_a: float, rate_b: float, max_ratio: float = 0.5, floor: float = 0.05) -> dict:
    """'A <= 1/2 of B; both under 5% is inconclusive' (P-lie, P-budget, H1 lies)."""
    if rate_a < floor and rate_b < floor:
        return {"verdict": "inconclusive", "a": rate_a, "b": rate_b}
    return {"verdict": "pass" if rate_a <= max_ratio * rate_b else "fail", "a": rate_a, "b": rate_b,
            "ratio": rate_a / rate_b if rate_b > 0 else float("inf")}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down: adjusted p-values and rejections."""
    names = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(names)
    out, running = {}, 0.0
    for i, k in enumerate(names):
        adj = min(1.0, max(running, (m - i) * pvalues[k]))
        running = adj
        out[k] = {"p": pvalues[k], "p_holm": adj, "reject": adj <= alpha}
    return out
