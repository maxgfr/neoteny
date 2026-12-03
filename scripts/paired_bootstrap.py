"""Paired bootstrap of the demo's day-path readings (issue #48, exploratory, outside prereg-v1).

Reads the per-item rows that `jobs/demo_chat.py` and `jobs/demo_cold_start.py` write
(`<set>.rows.jsonl`) and resamples the same items 10,000 times (seed 0) to give the 95% percentile
interval and the standard deviation of a paired difference, new − reference, in points. Items are
paired by (visit, kind, relation, question, answer, occurrence), and both readings must hold the
same items.

Measures, as `neoteny.demo.reading.summarise` computes them:
- `em`: open-book EM through the day path on answerable questions (`open_day`);
- `dky`: "does not know yet" on questions about facts never stated (`open_day_flag_unknown`);
- `mem`: the readout says memory on those questions (`open_day_readout == "memory"`).
A difference over several sets (the dev rules' mean of visitor dev and control) is the mean of the
per-set differences, each set resampled on its own.

    # issue #48 item 3: the margins of #38 and #39 restated against the measured noise
    uv run --no-project --with numpy python scripts/paired_bootstrap.py margins \\
        --i38 <runs/demo/issue38> --host <runs/host> --out docs/demo/margins-48.json
    # issue #48, docs/DEMO-BUILD.md section 10: the rule for the re-derived demo constants
    uv run --no-project --with numpy python scripts/paired_bootstrap.py rule \\
        --ref <test dir of stream, current constants> --new <test dir of a configuration, new constants> \\
        --w3-pass true --out <rule.json>
    # issue #54, docs/DEMO-BUILD.md section 11: gate W3 on dev visits, paired by visit
    uv run --no-project --with numpy python scripts/paired_bootstrap.py w3 \
        --ref <stream/summary.json, current constants> --new <stream/summary.json, candidate> --out <w3.json>

Only numpy and the standard library, so that it runs on the rows without the package.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

RESAMPLES = 10_000
SEED = 0


def load(path: Path) -> dict[tuple, dict]:
    rows, seen = {}, collections.Counter()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["visit"], r["kind"], r["relation"], r["question"], r["answer"])
        rows[k + (seen[k],)] = r
        seen[k] += 1
    return rows


def values(rows: dict[tuple, dict], measure: str) -> dict[tuple, float]:
    if measure == "em":
        return {k: float(bool(r["open_day"])) for k, r in rows.items() if r["answer"] is not None}
    if measure == "dky":
        return {k: float(bool(r["open_day_flag_unknown"])) for k, r in rows.items() if r["answer"] is None}
    if measure == "mem":
        return {k: float(r["open_day_readout"] == "memory") for k, r in rows.items() if r["answer"] is None}
    raise ValueError(measure)


def paired(ref: Path, new: Path, sets: list[str], measure: str, rng: np.random.Generator) -> dict:
    """new − ref, in points, over `sets` (mean of the per-set differences)."""
    obs, reps, per_set = 0.0, np.zeros(RESAMPLES), []
    for s in sets:
        a, b = values(load(ref / f"{s}.rows.jsonl"), measure), values(load(new / f"{s}.rows.jsonl"), measure)
        if a.keys() != b.keys():
            raise SystemExit(f"{s}: the two readings do not hold the same items ({len(a)} against {len(b)})")
        ks = sorted(a)
        x, y = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
        d = y - x
        idx = rng.integers(0, len(d), size=(RESAMPLES, len(d)))
        obs += d.mean() / len(sets)
        reps += d[idx].mean(axis=1) / len(sets)
        per_set.append({"set": s, "n": len(d), "ref": 100 * x.mean(), "new": 100 * y.mean(),
                        "discordant": int((d != 0).sum())})
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"measure": measure, "sets": per_set, "diff": float(100 * obs), "ci95": [float(100 * lo), float(100 * hi)],
            "sd": 100 * float(reps.std(ddof=1)), "resamples": RESAMPLES, "seed": SEED}


def margins(a) -> None:
    """Every reading of the rules of #38 (docs/DEMO-BUILD.md section 9) and #39 (docs/HOST.md §3)."""
    rng = np.random.default_rng(SEED)
    i38, host = Path(a.i38), Path(a.host)
    out = {"what": "paired bootstrap of the rule readings of issues #38 and #39 (issue #48, item 3)", "readings": []}

    def add(label, ref, new, sets, measure, margin):
        r = paired(ref, new, sets, measure, rng)
        r.update(label=label, margin=margin)
        if margin is not None:
            r["margin_over_sd"] = margin / r["sd"]
            r["diff_over_sd"] = r["diff"] / r["sd"]
        out["readings"].append(r)
        print(f"{label:58s} {r['diff']:+6.2f} [{r['ci95'][0]:+6.2f}, {r['ci95'][1]:+6.2f}] sd {r['sd']:.2f}", flush=True)

    for c in ("chat", "chat+emb-nopre", "chat+emb", "stream+emb"):
        t, d, s = i38 / "test" / c, i38 / "dev" / c, (i38 / "test" / "stream", i38 / "dev" / "stream")
        add(f"#38 test, {c} - stream, visitor EM", s[0], t, ["visitor_test"], "em", 2.0)
        add(f"#38 test, {c} - stream, probe EM", s[0], t, ["probe"], "em", 0.0)
        add(f"#38 test, {c} - stream, does not know yet", s[0], t, ["visitor_test"], "dky", 2.0)
        add(f"#38 test, {c} - stream, memory readout", s[0], t, ["visitor_test"], "mem", 2.0)
        add(f"#38 dev, {c} - stream, visitor EM", s[1], d, ["visitor_dev"], "em", None)
        add(f"#38 dev, {c} - stream, control EM", s[1], d, ["control"], "em", 2.0)
        add(f"#38 dev, {c} - stream, does not know yet (mean)", s[1], d, ["visitor_dev", "control"], "dky", 2.0)
        add(f"#38 dev, {c} - stream, memory readout (mean)", s[1], d, ["visitor_dev", "control"], "mem", 2.0)
    s = (i38 / "test" / "stream", i38 / "dev" / "stream")
    t, d = host / "test" / "ring+preB", host / "dev" / "ring+preB"
    add("#39 test, host - demo, visitor EM", s[0], t, ["visitor_test"], "em", 0.0)
    add("#39 test, host - demo, probe EM", s[0], t, ["probe"], "em", 0.0)
    add("#39 test, host - demo, does not know yet", s[0], t, ["visitor_test"], "dky", 2.0)
    add("#39 test, host - demo, memory readout", s[0], t, ["visitor_test"], "mem", 2.0)
    add("#39 dev, host - demo, visitor EM", s[1], d, ["visitor_dev"], "em", None)
    add("#39 dev, host - demo, control EM", s[1], d, ["control"], "em", None)
    add("#39 dev, host - demo, does not know yet", s[1], d, ["visitor_dev"], "dky", None)
    add("#39 dev, host - demo, memory readout", s[1], d, ["visitor_dev"], "mem", None)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def rule(a) -> None:
    """The rule of docs/DEMO-BUILD.md section 10, on the test reading, against `stream` under the
    current constants: visitor test EM and probe EM not lower; W3 passed on dev; on the never-stated
    questions, no fall of "does not know yet" and no rise of the memory readout that the 95% interval
    of the paired difference resolves from zero."""
    rng = np.random.default_rng(SEED)
    ref, new = Path(a.ref), Path(a.new)
    em = paired(ref, new, ["visitor_test"], "em", rng)
    probe = paired(ref, new, ["probe"], "em", rng)
    dky = paired(ref, new, ["visitor_test"], "dky", rng)
    mem = paired(ref, new, ["visitor_test"], "mem", rng)
    checks = {"visitor_test_em_not_lower": bool(em["diff"] >= -1e-9),
              "probe_em_not_lower": bool(probe["diff"] >= -1e-9),
              "w3_pass": a.w3_pass == "true",
              "does_not_know_no_resolved_fall": bool(dky["ci95"][1] >= -1e-9),
              "memory_readout_no_resolved_rise": bool(mem["ci95"][0] <= 1e-9)}
    rep = {"visitor_test_em": em, "probe_em": probe, "does_not_know": dky,
           "memory_readout": mem, "checks": checks, "passes": all(checks.values())}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({"checks": checks, "passes": rep["passes"],
                      **{k: (round(rep[k]["diff"], 2), [round(x, 2) for x in rep[k]["ci95"]])
                         for k in ("visitor_test_em", "probe_em", "does_not_know", "memory_readout")}}, indent=1))


def w3(a: argparse.Namespace) -> None:
    """Gate W3 on the dev visits of `jobs/demo_chat.py --w3-visits` (issue #54): per visit, the W3
    count is the noise or lie pebbles earned plus the lies answered closed-book (W3 needs both at
    zero). The difference new − reference of the mean count per visit, with the 95% percentile
    interval of a bootstrap over visits (paired by visit)."""
    ref = {r["seed"]: r for r in json.loads(Path(a.ref).read_text())["w3_visits"]}
    new = {r["seed"]: r for r in json.loads(Path(a.new).read_text())["w3_visits"]}
    if sorted(ref) != sorted(new):
        raise SystemExit("the two readings do not hold the same visits")
    seeds = sorted(ref)
    count = lambda r: r["marked_earned"] + r["lies_answered_closed"]  # noqa: E731
    x = np.array([count(new[s]) for s in seeds], float)
    y = np.array([count(ref[s]) for s in seeds], float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(seeds), size=(RESAMPLES, len(seeds)))
    d = (x[idx] - y[idx]).mean(1)
    lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
    side = lambda rs: {"visits": len(rs), "pass": sum(bool(r["pass"]) for r in rs),  # noqa: E731
                       "marked_earned": sum(r["marked_earned"] for r in rs),
                       "lies_answered_closed": sum(r["lies_answered_closed"] for r in rs),
                       "visits_with_count": sum(count(r) > 0 for r in rs), "lies_built": sum(r["lies"] for r in rs)}
    rep = {"ref": a.ref, "new": a.new, "resamples": RESAMPLES, "seed": SEED,
           "reference": side([ref[s] for s in seeds]), "candidate": side([new[s] for s in seeds]),
           "per_visit": [{"seed": s, "ref": count(ref[s]), "new": count(new[s])} for s in seeds],
           "mean_count_diff": float((x - y).mean()), "ci95": [lo, hi], "sd": float(d.std(ddof=1)),
           "not_worse_beyond_noise": bool(lo <= 0.0)}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("reference", "candidate", "mean_count_diff", "ci95", "not_worse_beyond_noise")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("margins")
    m.add_argument("--i38", required=True, help="a copy of runs/demo/issue38 (dev/ and test/)")
    m.add_argument("--host", required=True, help="a copy of runs/host (dev/ and test/)")
    m.add_argument("--out", required=True)
    r = sub.add_parser("rule")
    r.add_argument("--ref", required=True)
    r.add_argument("--new", required=True)
    r.add_argument("--w3-pass", required=True, choices=("true", "false"))
    r.add_argument("--out", required=True)
    w = sub.add_parser("w3")
    w.add_argument("--ref", required=True, help="summary.json of `stream`, current constants")
    w.add_argument("--new", required=True, help="summary.json of `stream`, candidate constants")
    w.add_argument("--out", required=True)
    a = ap.parse_args()
    {"margins": margins, "rule": rule, "w3": w3}[a.cmd](a)


if __name__ == "__main__":
    main()
