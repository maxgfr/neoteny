"""The pilots read at equal canon spend (issue #54, post hoc, exploratory, outside prereg-v1).

From the pilot reports and the per-item RET rows of the evaluation nights (bucket
`maxgfr/neoteny`, `runs/<pilot>/`), for every arm and seed:
- **the frontier**: cumulative canon cost (canon EM of the gestation model minus the arm's, the
  same 200 canon facts, in points) against RET closed-book EM at nights 0 (the gestation model),
  1, 2, 4 and 8;
- **RET closed EM at a fixed canon cost** c (6 points, and 4 and 8 as sensitivity): along the
  frontier, a straight line between the two evaluation nights around the first night whose cost
  reaches c; undefined if the arm does not reach c by night 8;
- **95% intervals** from 10,000 bootstrap draws (seed 0) that resample the RET items (probe-weighted,
  as `neoteny.pilotx`) and the 200 canon facts independently, and interpolate each draw; the
  comparisons pair the arms of a seed on the same draws, and are read under the rule of
  docs/PILOT.md (ahead: >= 3 points with the interval above 0 on both seeds).

Canon per fact was not saved by the evaluation (only canon EM per night), so the canon facts are
resampled under two couplings of the per-fact outcomes, which bracket the canon noise:
- `comonotone`: one ranking of the 200 facts for the gestation model and every arm and night (a
  model that answers k facts answers the k first); the fewest disagreements the counts allow, so
  the least canon noise;
- `independent`: the gestation model and each arm get their own ranking (an arm's nights stay
  nested within its ranking); disagreements between models as if their errors were independent.
Draws where an arm does not reach c by night 8 have no reading; the intervals are over the draws
that do, and the share is reported.

Only numpy and the standard library.

    uv run --no-project --with numpy python scripts/pilot_canon.py --root <copy of the bucket> \\
        --out docs/pilot/canon.json --svg docs/pilot/frontier.svg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["A", "B", "B'", "C"]
NIGHTS = [1, 2, 4, 8]
PILOTS = {"pilot-x": "#37", "pilot-x-tau": "#42", "pilot-v2": "v2"}
COSTS = [6.0, 4.0, 8.0]  # 6 fixed by issue #54 before the reading; 4 and 8 as sensitivity
COUPLINGS = ["comonotone", "independent"]
PAIRS = [("A", "B"), ("A", "B'"), ("A", "C"), ("B", "B'"), ("B", "C"), ("B'", "C")]
N_BOOT, N_CANON, MARGIN = 10_000, 200, 3.0


def slug(arm: str) -> str:
    return arm.replace("'", "prime")


def item_sums(rows: list[dict]) -> dict[str, list[int]]:
    """Per RET item: closed-book probes answered, probes, probes the gestation model answered."""
    out: dict[str, list[int]] = {}
    for r in rows:
        if r.get("cls") != "RET" or r.get("closed") is None:
            continue
        s = out.setdefault(r["item"], [0, 0, 0])
        s[0] += int(bool(r["closed"]))
        s[1] += 1
        s[2] += int(bool(r.get("gestation_closed")))
    return out


def load(root: Path, pilot: str, seed: int, sums_dir: Path | None) -> dict:
    rep = json.loads((root / "runs" / pilot / "report.json").read_text())
    rd = rep["readings"][f"seed{seed}"]
    kg = round(N_CANON * rd["A"]["canon_em_gestation"])
    kc, ret, items, cnt, gest = {}, {}, None, None, None
    for a in ARMS:
        assert round(N_CANON * rd[a]["canon_em_gestation"]) == kg
        cur = {c["night"]: c for c in rd[a]["curves"]}
        kc[a] = [round(N_CANON * cur[n]["canon_em"]) for n in NIGHTS]
        for n in NIGHTS:
            cache = sums_dir / f"{pilot}.s{seed}.{slug(a)}.{n}.json" if sums_dir else None
            if cache is not None and cache.exists():
                d = json.loads(cache.read_text())
            else:
                p = root / "runs" / pilot / f"seed{seed}" / "arms" / slug(a) / f"eval_{n:04d}_rows.json"
                d = item_sums(json.loads(p.read_text()))
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps(d))
            if items is None:
                items = sorted(d)
                cnt = np.array([d[i][1] for i in items], float)
                gest = np.array([d[i][2] for i in items], float)
            assert sorted(d) == items and all(d[i][1] == c for i, c in zip(items, cnt))
            ret[(a, n)] = np.array([d[i][0] for i in items], float)
            assert abs(ret[(a, n)].sum() / cnt.sum() - cur[n]["ret_closed"]) < 1e-9, (pilot, seed, a, n)
    return {"kg": kg, "kc": kc, "ret": ret, "cnt": cnt, "gest": gest, "n_items": len(items)}


def at_cost(cost: np.ndarray, ret: np.ndarray, c0: float) -> np.ndarray:
    """RET at canon cost c0 along each frontier ([..., 5]: nights 0, 1, 2, 4, 8), interpolated in
    the first segment whose end reaches c0; NaN if none does."""
    out = np.full(cost.shape[:-1], np.nan)
    done = np.zeros(cost.shape[:-1], bool)
    for j in range(1, cost.shape[-1]):
        c1, c2, r1, r2 = cost[..., j - 1], cost[..., j], ret[..., j - 1], ret[..., j]
        hit = ~done & (c1 < c0) & (c2 >= c0)
        w = (c0 - c1) / np.where(c2 > c1, c2 - c1, 1.0)
        out = np.where(hit, r1 + w * (r2 - r1), out)
        done |= hit
    return out


def frontiers(L: dict, canon: dict, ci: np.ndarray, ri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cost and RET [draws, arms, 5] for canon-fact indices ci [draws, 200] and RET items ri."""
    g = canon["gest"][ci].sum(-1)
    den = L["cnt"][ri].sum(-1)
    cost = np.zeros(ci.shape[:-1] + (len(ARMS), 5))
    ret = np.zeros_like(cost)
    for ai, a in enumerate(ARMS):
        ret[..., ai, 0] = 100.0 * L["gest"][ri].sum(-1) / den
        for j, n in enumerate(NIGHTS):
            cost[..., ai, j + 1] = 100.0 * (g - canon[(a, n)][ci].sum(-1)) / N_CANON
            ret[..., ai, j + 1] = 100.0 * L["ret"][(a, n)][ri].sum(-1) / den
    return cost, ret


def interval(v: np.ndarray) -> tuple[float | None, float | None, float]:
    ok = ~np.isnan(v)
    if not ok.any():
        return None, None, 0.0
    lo, hi = np.percentile(v[ok], [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2), round(float(ok.mean()), 4)


def read_seed(L: dict, coupling: str) -> dict:
    order = {"gest": np.arange(N_CANON)}
    perm = np.random.default_rng(12345)
    for a in ARMS:
        order[a] = np.arange(N_CANON) if coupling == "comonotone" else perm.permutation(N_CANON)
    canon = {"gest": order["gest"] < L["kg"]}
    for a in ARMS:
        for j, n in enumerate(NIGHTS):
            canon[(a, n)] = order[a] < L["kc"][a][j]
    rng = np.random.default_rng(0)
    ci = rng.integers(0, N_CANON, size=(N_BOOT, N_CANON))
    ri = rng.integers(0, L["n_items"], size=(N_BOOT, L["n_items"]))
    cost0, ret0 = frontiers(L, canon, np.arange(N_CANON)[None], np.arange(L["n_items"])[None])
    cost, ret = frontiers(L, canon, ci, ri)
    out = {}
    for c0 in COSTS:
        pt, bs = at_cost(cost0, ret0, c0)[0], at_cost(cost, ret, c0)
        arms, pairs = {}, {}
        for ai, a in enumerate(ARMS):
            lo, hi, share = interval(bs[:, ai])
            arms[a] = {"ret": None if np.isnan(pt[ai]) else round(float(pt[ai]), 2), "lo": lo, "hi": hi, "reached": share}
        for x, y in PAIRS:
            i, j = ARMS.index(x), ARMS.index(y)
            lo, hi, share = interval(bs[:, i] - bs[:, j])
            d = pt[i] - pt[j]
            pairs[f"{x} - {y}"] = {"diff": None if np.isnan(d) else round(float(d), 2), "lo": lo, "hi": hi, "reached": share}
        out[str(c0)] = {"arms": arms, "pairs": pairs}
    return out


def rule(by_seed: list[dict]) -> dict:
    """The rule of docs/PILOT.md on the comparisons of both seeds at one canon cost."""
    out = {}
    for x, y in PAIRS:
        cs = [s["pairs"][f"{x} - {y}"] for s in by_seed]
        if any(c["diff"] is None for c in cs):
            out[f"{x} - {y}"] = "not readable"
        elif all(c["diff"] >= MARGIN and c["lo"] > 0 for c in cs):
            out[f"{x} - {y}"] = f"{x} ahead"
        elif all(c["diff"] <= -MARGIN and c["hi"] < 0 for c in cs):
            out[f"{x} - {y}"] = f"{y} ahead"
        else:
            out[f"{x} - {y}"] = "not separated"
    o = [out["A - B"], out["A - B'"]]
    out["verdict"] = ("not readable" if "not readable" in o else "supported" if all(v == "A ahead" for v in o) else
                      "against" if any(v in ("B ahead", "B' ahead") for v in o) else "not separated")
    return out


def svg(frontier: dict, path: Path) -> None:
    """Small multiples: one panel per pilot and seed, canon cost (x) against RET closed EM (y)."""
    colors = {"A": "#257de0", "B": "#f47230", "B'": "#00b894", "C": "#f2a600"}
    marks = {"A": "circle", "B": "square", "B'": "diamond", "C": "triangle"}
    names = {"A": "A (earned relief)", "B": "B (surprise)", "B'": "B′ (recurrence)", "C": "C (random)"}
    panels = [(p, s) for p in PILOTS for s in (0, 1)]
    W, H, pw, ph, ml, mt, gx, gy = 900, 640, 230, 200, 60, 60, 60, 90
    xmax, ymax = 18.0, 18.0
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           'font-family="system-ui, sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           '<text x="20" y="24" font-size="15" fill="#191919">RET closed-book EM against cumulative canon cost, '
           'nights 0 (gestation), 1, 2, 4, 8</text>',
           '<text x="20" y="42" fill="#666666">Canon cost: canon EM of the gestation model minus the arm\'s, 200 facts '
           '(points). Dashed line: 6 points. Post hoc (issue #54).</text>']

    def mark(kind, x, y, c, title=""):
        tip = f"<title>{title}</title>" if title else ""
        if kind == "circle":
            return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2">{tip}</circle>'
        if kind == "square":
            return (f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" rx="1" fill="{c}" stroke="#ffffff" '
                    f'stroke-width="2">{tip}</rect>')
        if kind == "diamond":
            d = f"M{x:.1f} {y - 5.5:.1f} L{x + 5.5:.1f} {y:.1f} L{x:.1f} {y + 5.5:.1f} L{x - 5.5:.1f} {y:.1f} Z"
        else:
            d = f"M{x:.1f} {y - 5.5:.1f} L{x + 5.5:.1f} {y + 4.5:.1f} L{x - 5.5:.1f} {y + 4.5:.1f} Z"
        return f'<path d="{d}" fill="{c}" stroke="#ffffff" stroke-width="2">{tip}</path>'

    for p, s in panels:  # 3 columns (pilots) x 2 rows (seeds)
        col, row = list(PILOTS).index(p), s
        x0, y0 = ml + col * (pw + gx), mt + 20 + row * (ph + gy)
        sx = lambda v: x0 + (v + 2.0) / (xmax + 2.0) * pw  # noqa: E731
        sy = lambda v: y0 + ph - v / ymax * ph  # noqa: E731
        out.append(f'<text x="{x0}" y="{y0 - 8}" fill="#191919">{PILOTS[p]} ({p}), seed {s}</text>')
        for v in (0, 5, 10, 15):
            out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e5e5e5"/>')
            out.append(f'<text x="{x0 - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="#666666">{v}%</text>')
        for v in (0, 5, 10, 15):
            out.append(f'<text x="{sx(v):.1f}" y="{y0 + ph + 16}" text-anchor="middle" fill="#666666">{v}</text>')
        out.append(f'<line x1="{sx(6):.1f}" x2="{sx(6):.1f}" y1="{y0}" y2="{y0 + ph}" stroke="#999999" stroke-dasharray="4 3"/>')
        out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y0 + ph}" y2="{y0 + ph}" stroke="#999999"/>')
        if row == 1:
            out.append(f'<text x="{x0 + pw / 2}" y="{y0 + ph + 34}" text-anchor="middle" fill="#666666">canon cost (points)</text>')
        for a in ARMS:
            f = frontier[f"{p}/seed{s}"][a]
            pts = " ".join(f"{sx(c):.1f},{sy(r):.1f}" for c, r in zip(f["cost"], f["ret"]))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[a]}" stroke-width="2" stroke-linejoin="round">'
                       f'<title>{names[a]}</title></polyline>')
            for n, c, r in zip([0] + NIGHTS, f["cost"], f["ret"]):
                out.append(mark(marks[a], sx(c), sy(r), colors[a], f"{names[a]}, night {n}: cost {c:.1f}, RET {r:.1f}%"))
    lx = ml
    for a in ARMS:
        out.append(mark(marks[a], lx, H - 22, colors[a]))
        out.append(f'<text x="{lx + 10}" y="{H - 18}" fill="#191919">{names[a]}</text>')
        lx += 170
    out.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="a copy of the bucket (runs/<pilot>/report.json and the eval rows)")
    ap.add_argument("--sums", default=None, help="a cache of per-item RET sums (read if present, else written)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--svg", default=None)
    a = ap.parse_args()
    root, sums = Path(a.root), Path(a.sums) if a.sums else None
    rep = {"issue": 54, "post_hoc": True, "costs": COSTS, "boot": N_BOOT, "seed": 0, "couplings": COUPLINGS,
           "frontier": {}, "fixed_cost": {}, "rule": {}}
    for p in PILOTS:
        loaded = {s: load(root, p, s, sums) for s in (0, 1)}
        for s, L in loaded.items():
            canon = {"gest": np.arange(N_CANON) < L["kg"]}
            for x in ARMS:
                for j, n in enumerate(NIGHTS):
                    canon[(x, n)] = np.arange(N_CANON) < L["kc"][x][j]
            cost0, ret0 = frontiers(L, canon, np.arange(N_CANON)[None], np.arange(L["n_items"])[None])
            rep["frontier"][f"{p}/seed{s}"] = {x: {"nights": [0] + NIGHTS, "cost": [round(float(v), 2) for v in cost0[0, i]],
                                                   "ret": [round(float(v), 3) for v in ret0[0, i]]} for i, x in enumerate(ARMS)}
        for c in COUPLINGS:
            by_seed = [read_seed(loaded[s], c) for s in (0, 1)]
            rep["fixed_cost"][f"{p}/{c}"] = {f"seed{s}": r for s, r in zip((0, 1), by_seed)}
            rep["rule"][f"{p}/{c}"] = {str(c0): rule([r[str(c0)] for r in by_seed]) for c0 in COSTS}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    if a.svg:
        svg(rep["frontier"], Path(a.svg))
    for k, v in rep["rule"].items():
        print(k, json.dumps({c: v[c]["verdict"] for c in v}))


if __name__ == "__main__":
    main()
