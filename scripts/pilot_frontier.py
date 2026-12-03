"""Pilot v3 read at a canon cost fixed in advance (issue #54, `prereg/prereg-v3.md`; exploratory,
outside prereg-v1).

Reads one file, the pilot's `report.json` (`jobs/pilot_x_report.py`). Its `frontier_data` holds,
per seed and arm and at every evaluation night, the closed-book RET outcomes per item and the canon
outcomes per fact, now and for the gestation checkpoint (`neoteny.pilotx.frontier_data`; written
when the evaluations wrote `eval_NNNN_canon.json`). For every seed and arm:
- **the frontier**: cumulative canon cost (canon EM of the gestation checkpoint minus the arm's, on
  the same canon facts, in points) against RET closed-book EM (probe-weighted, %), from night 0
  (the gestation checkpoint: cost 0, its own RET) through every evaluation night;
- **RET closed EM at canon cost c** (6 points; 4 and 8 as sensitivity): the first evaluation night
  whose cost reaches c, a straight line to the night before it, read where the line crosses c. An
  arm whose cost does not reach c by its last night has no reading at c: it is reported at its
  last night with its RET and cost, and every comparison it enters is *not separated*;
- **95% intervals** from 10,000 bootstrap draws (numpy seed 0): each draw resamples the RET items
  (probe-weighted) and the canon facts independently, rebuilds every frontier and reads it again.
  The arms of a seed are paired on the same draws. A draw where an arm does not reach c has no
  reading; intervals are over the draws where the arm (for a difference: both arms) reaches c, and
  that share is reported;
- **the rule** of `docs/PILOT.md`: an arm is ahead of another when, on both seeds, it leads by at
  least 3 points and the interval lies above 0; behind symmetrically; otherwise not separated.
  With one seed the rule gives no verdict.
- **verdicts**: on the hypothesis, A against B′ (supported if A is ahead, against if B′ is ahead);
  the dose, A against A-u; each arm against the random floor C.
Secondary readings come from the report's per-arm readings at its night (8): RET closed EM and
canon cost, RET probes gained per pebble folded, RET closed EM and RET gained per point of canon
cost, the RET share of the folds, nights rejected and the committed scale of every night; and the
night-8 comparisons under the registered pilot rule (the report's paired bootstrap over RET items).

Only numpy and the standard library.

    uv run --no-project --with numpy python scripts/pilot_frontier.py --report <runs/pilot-v3/report.json> \\
        --out docs/pilot/v3.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

COST = 6.0  # fixed in advance (issue #54, prereg/prereg-v3.md)
SENSITIVITY = (4.0, 8.0)
N_BOOT, BOOT_SEED, MARGIN = 10_000, 0, 3.0
HYPOTHESIS = ("A", "B'")  # earned relief against recurrence
DOSE = ("A", "A-u")  # the dose ∝ min(E, E_cap) against a uniform dose
FLOOR = "C"


def load_seed(fd: dict, arms: list[str]) -> dict:
    """Arrays of one seed: per arm, the evaluation nights, RET closed-book answers per item and
    canon outcomes per fact at each night (now and gestation), and the gestation model's RET per
    item. Every arm must read the same RET items (and probes) and the same canon facts."""
    S: dict = {"arms": arms, "nights": None, "cnt": None, "facts": None, "ret0": {}, "ret": {}, "canon": {}, "canon_g": {}}
    for a in arms:
        d = fd.get(a)
        if d is None:
            raise SystemExit(f"arm {a}: no frontier data (were canon per fact and the evaluation rows written?)")
        if S["nights"] is None:
            S["nights"], S["items"], S["facts"] = list(d["nights"]), list(d["ret_items"]), list(d["canon_facts"])
            S["cnt"] = np.asarray(d["ret_probes"], float)
        if list(d["nights"]) != S["nights"]:
            raise SystemExit(f"arm {a}: evaluation nights {d['nights']}, other arms {S['nights']}")
        if list(d["ret_items"]) != S["items"] or not np.array_equal(np.asarray(d["ret_probes"], float), S["cnt"]):
            raise SystemExit(f"arm {a}: other RET items or probes than {arms[0]}")
        if list(d["canon_facts"]) != S["facts"]:
            raise SystemExit(f"arm {a}: other canon facts than {arms[0]}")
        S["ret0"][a] = np.asarray(d["ret_gestation"], float)
        for n in S["nights"]:
            S["ret"][(a, n)] = np.asarray(d["ret"][str(n)], float)
            S["canon"][(a, n)] = np.array([c == "1" for c in d["canon"][str(n)]], float)
            S["canon_g"][(a, n)] = np.array([c == "1" for c in d["canon_gestation"][str(n)]], float)
    S["n_items"], S["n_canon"] = len(S["items"]), len(S["facts"])
    if not S["n_items"] or not S["n_canon"]:
        raise SystemExit("no RET items or no canon facts")
    return S


def curves(S: dict, ci: np.ndarray, ri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canon cost and RET closed EM, [draws, arms, 1 + nights] (night 0 first), for canon-fact
    indices ci [draws, facts] and RET item indices ri [draws, items]."""
    shape = ci.shape[:-1] + (len(S["arms"]), 1 + len(S["nights"]))
    cost, ret = np.zeros(shape), np.zeros(shape)
    den = S["cnt"][ri].sum(-1)
    for ai, a in enumerate(S["arms"]):
        ret[..., ai, 0] = 100.0 * S["ret0"][a][ri].sum(-1) / den
        for j, n in enumerate(S["nights"]):
            cost[..., ai, j + 1] = 100.0 * (S["canon_g"][(a, n)][ci].sum(-1) - S["canon"][(a, n)][ci].sum(-1)) / S["n_canon"]
            ret[..., ai, j + 1] = 100.0 * S["ret"][(a, n)][ri].sum(-1) / den
    return cost, ret


def at_cost(cost: np.ndarray, ret: np.ndarray, c0: float) -> np.ndarray:
    """RET at canon cost c0 along each frontier [..., points]: in the first segment whose end
    reaches c0 (its start, the night before, lies below c0), on the straight line; NaN if no night
    reaches c0."""
    out = np.full(cost.shape[:-1], np.nan)
    done = np.zeros(cost.shape[:-1], bool)
    for j in range(1, cost.shape[-1]):
        c1, c2, r1, r2 = cost[..., j - 1], cost[..., j], ret[..., j - 1], ret[..., j]
        hit = ~done & (c1 < c0) & (c2 >= c0)
        w = (c0 - c1) / np.where(c2 > c1, c2 - c1, 1.0)
        out = np.where(hit, r1 + w * (r2 - r1), out)
        done |= hit
    return out


def _interval(v: np.ndarray) -> tuple[float | None, float | None, float]:
    ok = ~np.isnan(v)
    if not ok.any():
        return None, None, 0.0
    lo, hi = np.percentile(v[ok], [2.5, 97.5])
    return float(lo), float(hi), float(ok.mean())


def _num(v: float) -> float | None:
    return None if np.isnan(v) else float(v)


def read_seed(S: dict, costs: list[float], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """The frontier, and per canon cost the reading of every arm and every pairwise difference."""
    rng = np.random.default_rng(seed)
    ci = rng.integers(0, S["n_canon"], size=(n_boot, S["n_canon"]))
    ri = rng.integers(0, S["n_items"], size=(n_boot, S["n_items"]))
    cost0, ret0 = curves(S, np.arange(S["n_canon"])[None], np.arange(S["n_items"])[None])
    cost, ret = curves(S, ci, ri)
    arms = S["arms"]
    out = {"nights": [0] + S["nights"], "ret_items": S["n_items"], "ret_probes": int(S["cnt"].sum()),
           "canon_facts": S["n_canon"],
           "frontier": {a: {"cost": [float(v) for v in cost0[0, ai]], "ret": [float(v) for v in ret0[0, ai]]}
                        for ai, a in enumerate(arms)},
           "at_cost": {}}
    for c0 in costs:
        pt, bs = at_cost(cost0, ret0, c0)[0], at_cost(cost, ret, c0)
        per_arm, pairs = {}, {}
        for ai, a in enumerate(arms):
            lo, hi, share = _interval(bs[:, ai])
            r = {"ret": _num(pt[ai]), "lo": lo, "hi": hi, "reached": share}
            if np.isnan(pt[ai]):
                r["not_reached"] = {"night": S["nights"][-1], "ret": float(ret0[0, ai, -1]), "cost": float(cost0[0, ai, -1])}
            per_arm[a] = r
        for x, y in itertools.combinations(arms, 2):
            i, j = arms.index(x), arms.index(y)
            lo, hi, share = _interval(bs[:, i] - bs[:, j])
            pairs[f"{x} - {y}"] = {"diff": _num(pt[i] - pt[j]), "lo": lo, "hi": hi, "reached": share}
        out["at_cost"][str(c0)] = {"arms": per_arm, "pairs": pairs}
    return out


def rule(by_seed: list[dict]) -> int | None:
    """The rule of docs/PILOT.md on one comparison x − y, one entry per seed: +1 (x ahead), −1
    (y ahead) or 0 (not separated, also when either arm has no reading at the cost); None with
    fewer than two seeds."""
    if len(by_seed) < 2:
        return None
    if any(c["diff"] is None or c["lo"] is None for c in by_seed):
        return 0
    if all(c["diff"] >= MARGIN and c["lo"] > 0 for c in by_seed):
        return 1
    if all(c["diff"] <= -MARGIN and c["hi"] < 0 for c in by_seed):
        return -1
    return 0


def _word(x: str, y: str, o: int | None) -> str:
    return {None: "no verdict (one seed)", 1: f"{x} ahead", -1: f"{y} ahead", 0: "not separated"}[o]


def verdicts(outcome: dict[tuple[str, str], int | None], arms: list[str]) -> dict:
    """The verdict on the hypothesis (A against B′), the dose (A against A-u) and each arm against
    the floor C, from the outcomes of the rule."""

    def get(x, y):
        if (x, y) in outcome:
            return outcome[(x, y)]
        if (y, x) in outcome:
            o = outcome[(y, x)]
            return None if o is None else -o
        return "absent"

    out = {}
    h = get(*HYPOTHESIS)
    out["hypothesis"] = ("not run (A or B' absent)" if h == "absent" else "no verdict (one seed)" if h is None else
                         "supported: A ahead of B'" if h == 1 else "against: B' ahead of A" if h == -1 else "not separated")
    d = get(*DOSE)
    out["dose"] = "not run (A or A-u absent)" if d == "absent" else _word(*DOSE, d)
    out["against_random"] = {a: "not run" if get(a, FLOOR) == "absent" else _word(a, FLOOR, get(a, FLOOR))
                             for a in arms if a != FLOOR and FLOOR in arms}
    return out


def secondary(readings: dict) -> dict:
    """Per arm, from the report's readings at its night."""
    out = {}
    for a, r in readings.items():
        if r.get("missing"):
            out[a] = {"missing": True}
            continue
        ret, gest, cost = r.get("ret_closed"), r.get("ret_gest_closed"), r.get("canon_cost_points")
        folded = r.get("folded_total") or 0
        per_point = 100.0 * ret / cost if ret is not None and cost and cost > 0 else None
        gain_point = 100.0 * (ret - gest) / cost if ret is not None and gest is not None and cost and cost > 0 else None
        out[a] = {"ret_closed": ret, "canon_cost_points": cost, "ret_probes_gained_per_fold": r.get("ret_items_gained_per_fold"),
                  "ret_em_per_canon_point": per_point, "ret_gained_per_canon_point": gain_point,
                  "ret_share_of_folds": (r.get("folded_by_class") or {}).get("RET", 0) / folded if folded else None,
                  "folded_total": folded, "nights_rejected": r.get("nights_rejected"),
                  "scales": [n.get("a") if n.get("committed") else None for n in r.get("nights", [])]}
    return out


def read_report(rep: dict, cost: float = COST, sensitivity=SENSITIVITY, n_boot: int = N_BOOT) -> dict:
    if "frontier_data" not in rep:
        raise SystemExit("the report has no frontier_data: its evaluations did not write canon per fact")
    arms, seeds = list(rep["arms"]), list(rep["seeds"])
    costs = [float(cost)] + [float(c) for c in sensitivity if float(c) != float(cost)]
    by_seed = {s: read_seed(load_seed(rep["frontier_data"][s], arms), costs, n_boot) for s in seeds}
    rules = {}
    for c0 in costs:
        k = str(c0)
        outcome = {}
        for x, y in itertools.combinations(arms, 2):
            outcome[(x, y)] = rule([by_seed[s]["at_cost"][k]["pairs"][f"{x} - {y}"] for s in seeds])
        rules[k] = {"pairs": {f"{x} - {y}": _word(x, y, o) for (x, y), o in outcome.items()}, **verdicts(outcome, arms)}
    night = {}  # the registered pilot rule at the report's night (paired bootstrap over RET items)
    outcome = {}
    for key, c in rep.get("comparisons", {}).items():
        x, y = key.split(" vs ")
        outcome[(x, y)] = c["outcome"] if len(seeds) >= 2 else None
        night[f"{x} - {y}"] = {"by_seed": c["by_seed"], "rule": _word(x, y, outcome[(x, y)])}
    return {"issue": 54, "prereg": "prereg/prereg-v3.md", "cost": float(cost), "sensitivity": costs[1:], "boot": n_boot,
            "boot_seed": BOOT_SEED, "margin_points": MARGIN, "arms": arms, "seeds": seeds,
            "one_seed": len(seeds) < 2, "readings": by_seed, "rule": rules,
            "night": {"night": rep.get("night"), "pairs": night, **verdicts(outcome, arms)},
            "secondary": {s: secondary(rep["readings"][s]) for s in seeds}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, help="the pilot's report.json (jobs/pilot_x_report.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cost", type=float, default=COST, help="canon cost of the primary reading, points (fixed: 6)")
    ap.add_argument("--sensitivity", type=float, nargs="*", default=list(SENSITIVITY))
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    res = read_report(json.loads(Path(a.report).read_text()), a.cost, a.sensitivity, a.boot)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["rule"].items():
        print(f"canon cost {k}:", json.dumps({x: v[x] for x in ("hypothesis", "dose", "against_random")}))
    print(f"night {res['night']['night']}:", json.dumps({x: res["night"][x] for x in ("hypothesis", "dose", "against_random")}))


if __name__ == "__main__":
    main()
