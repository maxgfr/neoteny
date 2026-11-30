"""Tables of the demo build (issue #24) from the outputs of jobs/demo_eval.py.

    uv run python scripts/demo_tables.py --eval runs/demo/eval --models base,s1000,s2000,s3000 --tau -1 --sets visitor_dev,control

Prints, per model: G0 open/closed EM, canon EM, BLiMP, perplexity (`world.json`), and for each set
the day-path readings (`day_<tau>_<set>.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--tau", default="-1", help="tau name per model: one value, or label:name pairs")
    ap.add_argument("--sets", default="visitor_dev,control")
    a = ap.parse_args()
    root = Path(a.eval)
    models = a.models.split(",")
    taus = dict(x.split(":") for x in a.tau.split(",")) if ":" in a.tau else {m: a.tau for m in models}
    print("| model | G0 open | G0 closed | canon EM | BLiMP | perplexity |")
    print("|---|---|---|---|---|---|")
    for m in models:
        p = root / m / "world.json"
        if not p.exists():
            continue
        w = json.loads(p.read_text())
        print(f"| {m} | {pct(w['g0']['em_open'])} | {pct(w['g0']['em_closed'])} | {pct(w['g0c']['canon_closed_em'])} | "
              f"{pct(w['blimp']['accuracy'])} | {w['ppl']['ppl'] if isinstance(w['ppl'], dict) else w['ppl']:.1f} |")
    for s in a.sets.split(","):
        print(f"\n{s}\n")
        print("| model | τ | open day | open day, no τ | taught, no τ | memory off | written | 'does not know' on known | "
              "'does not know' on never stated | memory readout on never stated | revision EM | careful / quick |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in models:
            p = root / m / f"day_{taus[m]}_{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            sm = d["summary"]
            al, un, rv = sm["all"], sm["unknown"], sm.get("revision", {})
            print(f"| {m} | {d['tau_open']:.3f} | {pct(al.get('open_day_em'))} | {pct(al.get('open_day_any_em'))} | "
                  f"{pct(al.get('open_teach_any_em'))} | {pct(al.get('closed_em'))} | {pct(al.get('written'))} | "
                  f"{pct(al.get('open_day_flag_unknown_known'))} | {pct(un.get('open_day_flag_unknown_unknown'))} | "
                  f"{pct(un.get('open_day_memory_readout_unknown'))} | {pct(rv.get('open_day_em'))} | "
                  f"{pct(sm.get('style_careful', {}).get('open_day_em'))} / {pct(sm.get('style_quick', {}).get('open_day_em'))} |")


if __name__ == "__main__":
    main()
