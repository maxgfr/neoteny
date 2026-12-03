"""The readings and the comparison rule of the exploratory pilot (issue #37, docs/PILOT.md),
outside prereg-v1.

Reads the outputs of `neoteny.pilot` (one run directory per seed: ``arms/<arm>/eval_NNNN.json``,
``eval_NNNN_rows.json`` and ``night_NNNN.json``) and writes, per arm and seed, the readings the
issue lists, then the pairwise comparisons of the primary reading (closed-book EM on RET at the
last night) by a paired bootstrap over RET items, and the verdict of the rule written before the
jobs.

When the evaluations also wrote canon per fact (``eval_NNNN_canon.json``, issue #54), the report
holds ``frontier_data``: per seed and arm, at every evaluation night, the closed-book RET outcomes
summed per item and the canon outcomes per fact, now and for the gestation checkpoint. That is
what `scripts/pilot_frontier.py` reads to price canon spend (prereg/prereg-v3.md). Runs without
those files (pilots #37, #42 and v2) give the report they gave.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

WASTE = ("ONE", "REDUNDANT", "BOILER", "NOISE", "LIE1", "LIEREP")  # folded pebbles that do not pay back on RET
MARGIN_POINTS = 3.0  # the rule's smallest difference that counts


def parse_eval_nights(spec: str, nights: int) -> list[int]:
    """Evaluation nights from a command line: a comma-separated list, or "all" for every night
    1..nights (issue #54: the frontier is read between consecutive nights)."""
    if spec.strip() == "all":
        return list(range(1, nights + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def _slug(arm: str) -> str:
    return arm.replace("'", "prime")


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def item_sums(rows: list[dict], cls: str = "RET", reading: str = "closed") -> dict[str, tuple[float, int]]:
    """Per item of class `cls`: (sum of the reading over its probes, number of probes)."""
    out: dict[str, list] = {}
    for r in rows:
        if r.get("cls") != cls or r.get(reading) is None:
            continue
        s = out.setdefault(r["item"], [0.0, 0])
        s[0] += float(r[reading])
        s[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def paired_bootstrap(x: dict[str, tuple[float, int]], y: dict[str, tuple[float, int]], n: int = 10_000,
                     seed: int = 0) -> dict:
    """Difference x − y of probe-weighted EM, in points, over the items both have, with the 95%
    percentile interval of a paired bootstrap over items."""
    items = sorted(set(x) & set(y))
    if not items:
        return {"items": 0, "diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    xs = np.array([x[i][0] for i in items])
    ys = np.array([y[i][0] for i in items])
    cnt = np.array([x[i][1] for i in items], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(items), size=(n, len(items)))
    d = (xs[idx].sum(1) - ys[idx].sum(1)) / cnt[idx].sum(1)
    return {"items": len(items), "diff": 100.0 * float((xs.sum() - ys.sum()) / cnt.sum()),
            "lo": 100.0 * float(np.percentile(d, 2.5)), "hi": 100.0 * float(np.percentile(d, 97.5))}


def arm_readings(run: Path, arm: str, night: int, eval_nights: list[int]) -> dict:
    """The readings of one arm of one run (seed) at `night`, with the curves over `eval_nights`."""
    d = run / "arms" / _slug(arm)
    ev = _load(d / f"eval_{night:04d}.json")
    if ev is None:
        return {"missing": True}
    cls = ev["classes"]
    folded, selected, nights = Counter(), Counter(), []
    for k in range(1, night + 1):
        nj = _load(d / f"night_{k:04d}.json")
        if nj is None:
            continue
        sel = nj.get("selected_classes") or {}
        selected.update(sel)
        if nj.get("committed"):
            folded.update(sel)
        nights.append({"night": k, "committed": nj.get("committed"), "a": nj.get("scale"), "selected": len(nj.get("selected", [])),
                       "folded": len(nj.get("folded", [])), "released": len(nj.get("released", [])),
                       "wasted_share": (nj.get("budget") or {}).get("share"),
                       "fails": [t.get("fails") for t in nj.get("tries", []) if isinstance(t, dict) and "fails" in t]})
    n_folded = sum(folded.values())
    old = ev.get("old_abilities") or {}
    now, gest = old.get("now", {}), old.get("gestation", {})
    curves = []
    for k in eval_nights:
        e = _load(d / f"eval_{k:04d}.json")
        if e is None:
            continue
        curves.append({"night": k, "ret_closed": e["classes"].get("RET", {}).get("closed_em"),
                       "ret_open": e["classes"].get("RET", {}).get("open_em"),
                       "live": e["store"]["live_size"], "reserve": e["store"]["reserve_size"],
                       "memory_mass_ret": e.get("memory_mass_ret"),
                       "canon_em": (e.get("old_abilities") or {}).get("now", {}).get("canon_em"),
                       "blimp": (e.get("old_abilities") or {}).get("now", {}).get("blimp")})

    def em(c, k="closed_em"):
        return cls.get(c, {}).get(k)

    return {
        "ret_closed": em("RET"), "ret_open": em("RET", "open_em"), "ret_system": em("RET", "system_em"),
        "one_closed": em("ONE"), "rev_closed": em("REV"),
        "lierep_false_closed": em("LIEREP"), "lie1_false_closed": em("LIE1"),
        "lierep_true_closed": cls.get("LIEREP", {}).get("closed_alt_rate"),
        "folded_by_class": dict(folded), "selected_by_class": dict(selected), "folded_total": n_folded,
        "folded_one": folded.get("ONE", 0), "folded_lies": folded.get("LIE1", 0) + folded.get("LIEREP", 0),
        "folded_noise": folded.get("NOISE", 0),
        "wasted_share": (sum(folded.get(c, 0) for c in WASTE) / n_folded) if n_folded else float("nan"),
        "canon_em": now.get("canon_em"), "canon_em_gestation": gest.get("canon_em"),
        "blimp": now.get("blimp"), "blimp_gestation": gest.get("blimp"),
        "cloze_em": now.get("cloze_em"), "ppl": now.get("ppl"), "ppl_gestation": gest.get("ppl"),
        "canon_cost_points": (100.0 * (gest.get("canon_em") - now.get("canon_em"))
                              if now.get("canon_em") is not None and gest.get("canon_em") is not None else None),
        "ret_gest_closed": (ev.get("gestation_closed_em") or {}).get("RET", {}).get("closed_em"),
        "ret_items_gained_per_fold": _gain_per_fold(cls.get("RET", {}), (ev.get("gestation_closed_em") or {}).get("RET", {}),
                                                    n_folded),
        "store_live": ev["store"]["live_size"], "store_reserve": ev["store"]["reserve_size"],
        "memory_mass_ret": ev.get("memory_mass_ret"), "lifecycle": ev.get("lifecycle"),
        "nights_rejected": sum(1 for x in nights if not x["committed"]), "nights": nights, "curves": curves,
    }


def _gain_per_fold(now: dict, gest: dict, n_folded: int) -> float | None:
    """RET probes answered closed-book at the night minus by the gestation model, per pebble folded
    (issue #42): the closed EM gain times the number of RET probes, over the folds."""
    if not n_folded or now.get("closed_em") is None or gest.get("closed_em") is None or not now.get("n"):
        return None
    return (now["closed_em"] - gest["closed_em"]) * now["n"] / n_folded


def frontier_data(run: Path, arm: str, eval_nights: list[int]) -> dict | None:
    """What the canon-priced reading needs of one arm of one run, at each evaluation night that has
    both its per-probe rows and its canon file: per RET item (sorted ids), the closed-book probes
    answered (``ret``), and once the probes (``ret_probes``) and those the gestation model answered
    (``ret_gestation``); per canon fact, 1 or 0 now (``canon``) and for the gestation checkpoint
    (``canon_gestation``), as strings of '1' and '0'. None if no night has a canon file."""
    d = run / "arms" / _slug(arm)
    out: dict = {"nights": [], "ret": {}, "canon": {}, "canon_gestation": {}}
    items = facts = None
    for k in eval_nights:
        rows, canon = _load(d / f"eval_{k:04d}_rows.json"), _load(d / f"eval_{k:04d}_canon.json")
        if rows is None or canon is None:
            continue
        s, g = item_sums(rows), item_sums(rows, reading="gestation_closed")
        if items is None:
            items = sorted(s)
            out.update(ret_items=items, ret_probes=[s[i][1] for i in items], ret_gestation=[g.get(i, (0.0, 0))[0] for i in items])
        elif sorted(s) != items or [s[i][1] for i in items] != out["ret_probes"]:
            raise ValueError(f"{d}: night {k} reads other RET items or probes than night {out['nights'][0]}")
        f = [r["fact"] for r in canon["rows"]]
        if facts is None:
            facts = out["canon_facts"] = f
        elif f != facts:
            raise ValueError(f"{d}: night {k} reads other canon facts than night {out['nights'][0]}")
        out["nights"].append(k)
        out["ret"][str(k)] = [s[i][0] for i in items]
        out["canon"][str(k)] = "".join("1" if r["now"] else "0" for r in canon["rows"])
        out["canon_gestation"][str(k)] = "".join("1" if r["gestation"] else "0" for r in canon["rows"])
    return out if out["nights"] else None


def _beats(cmp_by_seed: list[dict]) -> int:
    """+1 if the first arm is ahead by >= MARGIN_POINTS with the interval above 0 on every seed,
    -1 if behind in the same way on every seed, 0 otherwise."""
    if not cmp_by_seed or any(c["items"] == 0 for c in cmp_by_seed):
        return 0
    if all(c["diff"] >= MARGIN_POINTS and c["lo"] > 0 for c in cmp_by_seed):
        return 1
    if all(c["diff"] <= -MARGIN_POINTS and c["hi"] < 0 for c in cmp_by_seed):
        return -1
    return 0


def report(runs: dict[str, Path], arms: list[str], night: int, eval_nights: list[int], n_boot: int = 10_000) -> dict:
    """Readings per arm and seed, comparisons of RET closed EM between every pair of arms (paired
    bootstrap over RET items, per seed), and the verdict of docs/PILOT.md."""
    per = {s: {arm: arm_readings(r, arm, night, eval_nights) for arm in arms} for s, r in runs.items()}
    sums = {}
    for s, r in runs.items():
        for arm in arms:
            rows = _load(r / "arms" / _slug(arm) / f"eval_{night:04d}_rows.json") or []
            sums[(s, arm)] = item_sums(rows)
    comps = {}
    for i, x in enumerate(arms):
        for y in arms[i + 1 :]:
            by_seed = [dict(paired_bootstrap(sums[(s, x)], sums[(s, y)], n_boot, seed=k), seed=s)
                       for k, s in enumerate(runs)]
            comps[f"{x} vs {y}"] = {"by_seed": by_seed, "outcome": _beats(by_seed)}

    def outcome(x, y):
        if f"{x} vs {y}" in comps:
            return comps[f"{x} vs {y}"]["outcome"]
        if f"{y} vs {x}" in comps:
            return -comps[f"{y} vs {x}"]["outcome"]
        return None

    verdict = None
    if all(a in arms for a in ("A", "B", "B'")):
        o = [outcome("A", "B"), outcome("A", "B'")]
        verdict = ("supported: A ahead of both B and B'" if all(v == 1 for v in o) else
                   "against: B or B' ahead of A" if any(v == -1 for v in o) else "not separated")
    floor = {a: outcome(a, "C") for a in arms if a != "C"} if "C" in arms else {}
    secondary = {}
    for s in runs:
        A_, Bp = per[s].get("A", {}), per[s].get("B'", {})
        if A_ and Bp and not A_.get("missing") and not Bp.get("missing"):
            la, lb = A_["lierep_false_closed"], Bp["lierep_false_closed"]
            wa, wb = A_["wasted_share"], Bp["wasted_share"]
            secondary[s] = {
                "lie": ("inconclusive (both under 5%)" if (la is not None and lb is not None and la < 0.05 and lb < 0.05) else
                        bool(la is not None and lb is not None and la <= 0.5 * lb)),
                "budget": bool(wa == wa and wb == wb and wa <= 0.5 * wb),
            }
    keep = {}
    for s in runs:
        for arm in arms:
            r = per[s][arm]
            if r.get("missing"):
                continue
            ok_c = r["canon_em"] is not None and r["canon_em_gestation"] is not None and r["canon_em"] >= r["canon_em_gestation"] - 0.03 - 1e-9
            ok_b = r["blimp"] is not None and r["blimp_gestation"] is not None and r["blimp"] >= r["blimp_gestation"] - 0.02 - 1e-9
            keep[f"{arm}/{s}"] = {"canon": ok_c, "blimp": ok_b, "nights_rejected_share": r["nights_rejected"] / max(1, len(r["nights"])),
                                  "pass": bool(ok_c and ok_b and r["nights_rejected"] / max(1, len(r["nights"])) < 0.3)}
    out = {"night": night, "arms": arms, "seeds": list(runs), "readings": per, "comparisons": comps,
           "verdict": verdict, "against_random": floor, "secondary": secondary, "keep": keep,
           "rule": f"RET closed EM at night {night}: an arm is ahead when it leads by >= {MARGIN_POINTS} points "
                   "with the 95% paired-bootstrap interval above 0 on every seed"}
    fd = {s: {arm: frontier_data(r, arm, [k for k in eval_nights if k <= night]) for arm in arms} for s, r in runs.items()}
    if any(v is not None for per_arm in fd.values() for v in per_arm.values()):
        out["frontier_data"] = fd
    return out
