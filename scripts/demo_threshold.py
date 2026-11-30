"""τ_open of the demo build (issue #24, exploratory): the rule of docs/DEMO-BUILD.md, on dev only.

    # τ_bal from the dev rows of the selected build read without τ_open
    uv run python scripts/demo_threshold.py derive --rows runs/demo/eval/<label> --out runs/demo/tau.json
    # the choice among τ_one, τ_bal and none, from the day-path summaries of each candidate
    uv run python scripts/demo_threshold.py choose --eval runs/demo/eval/<label> --tau-one <τ_one> --tau-bal <τ_bal> \\
        --gates runs/demo/thr/gates.derived.yaml --out runs/demo/gates.demo.yaml

`derive` reads `day_-1_visitor_dev.rows.jsonl` and `day_-1_control.rows.jsonl`: positives are the
address cosines of the gold pebble of answerable questions whose fact was written, negatives the
top-1 cosines of questions about facts never stated. τ_bal maximises the balanced accuracy
(TPR + TNR) / 2, averaged over the two sets, over the midpoints between sorted observed values.

`choose` reads `day_<name>_{visitor_dev,control}.json` for the three candidates and applies the
rule: admissible if the mean rate of "does not know yet" on never-stated questions is at most 10
points below τ_one's and the mean rate of memory readout there at most 10 points above; then the
highest mean open-book EM on answerable questions (ties: the higher τ_open). It writes the demo
gates file: the derived file with τ_open replaced.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

SETS = ("visitor_dev", "control")


def rows_of(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def balanced_curve(pos: np.ndarray, neg: np.ndarray, grid: np.ndarray) -> np.ndarray:
    tpr = (pos[None, :] >= grid[:, None]).mean(1)
    tnr = (neg[None, :] < grid[:, None]).mean(1)
    return (tpr + tnr) / 2


def derive(a) -> None:
    d = Path(a.rows)
    dist = {}
    for s in SETS:
        rows = rows_of(d / f"day_-1_{s}.rows.jsonl")
        pos = np.array([r["gold_cos_day"] for r in rows if r["answer"] is not None and r["gold_cos_day"] is not None])
        neg = np.array([r["top1_other_cos_day"] for r in rows if r["answer"] is None and r["top1_other_cos_day"] is not None])
        dist[s] = (pos, neg)
    allv = np.sort(np.concatenate([np.concatenate(v) for v in dist.values()]))
    grid = np.unique((allv[1:] + allv[:-1]) / 2)
    bal = np.mean([balanced_curve(p, n, grid) for p, n in dist.values()], axis=0)
    i = int(np.argmax(bal))
    tau = float(grid[i])
    rep = {"tau_bal": tau, "balanced_accuracy": float(bal[i]),
           "per_set": {s: {"n_pos": len(p), "n_neg": len(n), "tpr": float((p >= tau).mean()), "tnr": float((n < tau).mean()),
                           "pos_mean": float(p.mean()), "neg_mean": float(n.mean()),
                           "neg_p99": float(np.quantile(n, 0.99)), "pos_p05": float(np.quantile(p, 0.05))}
                       for s, (p, n) in dist.items()},
           "distributions": {s: {"pos": p.tolist(), "neg": n.tolist()} for s, (p, n) in dist.items()}}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "distributions"}, indent=1))


def metrics(d: Path, name: str) -> dict:
    out = {}
    for s in SETS:
        sm = json.loads((d / f"day_{name}_{s}.json").read_text())["summary"]
        known = sm["all"]
        unk = sm["unknown"]
        out[s] = {"em": known["open_day_em"], "flag_unknown": unk.get("open_day_flag_unknown_unknown"),
                  "memory_readout_unknown": unk.get("open_day_memory_readout_unknown"),
                  "answered_known": known.get("open_day_answered")}
    out["mean"] = {k: float(np.mean([out[s][k] for s in SETS])) for k in ("em", "flag_unknown", "memory_readout_unknown")}
    return out


def choose(a) -> None:
    d = Path(a.eval)
    cands = {"tau_one": (a.tau_one_name, a.tau_one), "tau_bal": (a.tau_bal_name, a.tau_bal), "none": ("-1", -1.0)}
    m = {k: {"tau_open": v[1], **metrics(d, v[0])} for k, v in cands.items()}
    ref = m["tau_one"]["mean"]
    for k, v in m.items():
        v["admissible"] = bool(v["mean"]["flag_unknown"] >= ref["flag_unknown"] - 0.10 - 1e-12
                               and v["mean"]["memory_readout_unknown"] <= ref["memory_readout_unknown"] + 0.10 + 1e-12)
    adm = [k for k in m if m[k]["admissible"]]
    best = max(adm, key=lambda k: (m[k]["mean"]["em"], m[k]["tau_open"]))
    tau = m[best]["tau_open"]
    text = Path(a.gates).read_text()
    text, n = re.subn(r"(?m)^(\s+tau_open:\s+\{kind: derived,\s+value: )[^}]*(\})", rf"\g<1>{json.dumps(tau)}\g<2>", text)
    if n != 1:
        raise SystemExit("tau_open not found exactly once in the gates file")
    Path(a.out).write_text(text)
    rep = {"candidates": m, "chosen": best, "tau_open": tau, "gates": a.out}
    Path(a.out).with_suffix(".choice.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive")
    d.add_argument("--rows", required=True)
    d.add_argument("--out", required=True)
    c = sub.add_parser("choose")
    c.add_argument("--eval", required=True)
    c.add_argument("--tau-one", type=float, required=True)
    c.add_argument("--tau-one-name", default="gates", help="file name of τ_one's readings (day_<name>_*.json)")
    c.add_argument("--tau-bal", type=float, required=True)
    c.add_argument("--tau-bal-name", required=True)
    c.add_argument("--gates", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    derive(a) if a.cmd == "derive" else choose(a)


if __name__ == "__main__":
    main()
