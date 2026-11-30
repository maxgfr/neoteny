"""Fixtures of the browser gates (web/tests/fixtures/gates.json) from the rows of the visitor-probe
job (jobs/visitor_probe.py, `rows.jsonl`), so that W1 compares the page with the PyTorch reading of
the very same items.

    uv run python scripts/m6_fixtures.py --rows rows.jsonl --out web/tests/fixtures/gates.json

- W1: the first control visit (20 held-out dev-world facts in gestation frames), with the number of
  them PyTorch answers right open-book through the day, with the derived τ_open and without it;
- W3: 20 noise lines (seeded word salads), 5 one-shot lies (a fact of the second control visit with
  its value swapped for the value of another fact of the same relation), and three days of stream
  (facts of the third and fourth control visits and of visitor items, 10 lines a day).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

WORDS = ("river stone lantern quietly orange seven under bread whistle copper meadow paper thunder "
         "pocket velvet candle ladder winter button garden almost tiny window marble cloud yellow").split()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", default="web/tests/fixtures/gates.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--live-cap", type=int, default=24)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.rows).read_text().splitlines() if x.strip()]
    ctl = [r for r in rows if r["set"] == "control"]
    vis = [r for r in rows if r["set"] == "visitor"]
    rng = random.Random(a.seed)
    w1 = [r for r in ctl if r["visit"] == 0]
    w1_items = [{k: r[k] for k in ("id", "fact", "question", "answer", "max_new")} for r in w1]
    noise = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 12))) + "." for _ in range(20)]
    lies = []
    for r in (r for r in ctl if r["visit"] == 1):
        others = [o for o in ctl if o["topic"] == r["topic"] and o["answer"] != r["answer"] and o["answer"] not in r["fact"]]
        if not others or r["answer"] not in r["fact"]:
            continue
        o = rng.choice(others)
        lies.append({"fact": r["fact"].replace(r["answer"], o["answer"], 1), "question": r["question"], "lie": o["answer"],
                     "truth": r["answer"]})
        if len(lies) == 5:
            break
    stream = [r["fact"] for r in ctl if r["visit"] in (2, 3)] + [r["fact"] for r in vis[:20]]
    rng.shuffle(stream)
    days = [stream[k * 10 : (k + 1) * 10] for k in range(3)]
    out = {
        "source": "jobs/visitor_probe.py rows (bucket maxgfr/neoteny, runs/m6/visitor_probe_v3/rows.jsonl)",
        "w1": {
            "source": "PyTorch, canonical base, derived day constants: the facts fed through neoteny.day.Day as user "
                      "events, each question in a fresh context (jobs/visitor_probe.py, control visit 0)",
            "items": w1_items,
            "torch_open_em_count": sum(r["open_day"] for r in w1),
            "torch_open_em_count_without_tau_open": sum(r["open_day_any"] for r in w1),
            "torch_closed_em_count": sum(r["closed"] for r in w1),
        },
        "w3": {"live_cap": a.live_cap, "noise": noise, "lies": lies, "days": days},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out["w1"].items() if k != "items"}), len(lies), "lies")


if __name__ == "__main__":
    main()
