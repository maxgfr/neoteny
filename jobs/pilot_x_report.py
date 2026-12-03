# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-basic"
# timeout = "20m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""The readings and the verdict of the exploratory pilot (issue #37, docs/PILOT.md, outside
prereg-v1), from the run directories of `jobs/pilot.py --recipe x`, one per seed.

    uv run scripts/launch.py jobs/pilot_x_report.py --ref <commit> -- --runs /mnt/runs/pilot-x/seed0 \\
        /mnt/runs/pilot-x/seed1 --arms "A,B,B',C" --night 8 --eval-nights 1,2,4,8 --out /mnt/runs/pilot-x/report.json

When the evaluations wrote canon per fact (issue #54), the report also holds the data that
`scripts/pilot_frontier.py` reads (`neoteny.pilotx.frontier_data`); pilot v3 evaluates every night:

    uv run scripts/launch.py jobs/pilot_x_report.py --ref <commit> -- --runs /mnt/runs/pilot-v3/seed0 \
        /mnt/runs/pilot-v3/seed1 --arms "A,A-u,B',C" --night 8 --eval-nights all --out /mnt/runs/pilot-v3/report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neoteny.jobsutil import write_json
from neoteny.pilotx import parse_eval_nights, report

EXPLORATORY = ("exploratory: issue #37 (docs/PILOT.md), outside the pre-registration prereg-v1; the registered G1 "
               "verdict (docs/M3.md, failed) is unchanged and the registered pilot M5 was not run")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one run directory per seed (its name is the seed's label)")
    ap.add_argument("--arms", default="A,B,B',C")
    ap.add_argument("--night", type=int, default=8)
    ap.add_argument("--eval-nights", default="1,2,4,8", help="comma-separated nights, or 'all' for every night up to --night")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = {Path(r).name: Path(r) for r in a.runs}
    res = report(runs, [x.strip() for x in a.arms.split(",") if x.strip()], a.night,
                 parse_eval_nights(a.eval_nights, a.night), a.boot)
    res["exploratory"] = EXPLORATORY
    write_json(a.out, res)
    print("PILOT-X VERDICT", json.dumps({k: res[k] for k in ("verdict", "against_random", "secondary")}), flush=True)
    for s, per in res["readings"].items():
        for arm, r in per.items():
            print("PILOT-X", s, arm, json.dumps({k: r.get(k) for k in ("ret_closed", "one_closed", "lierep_false_closed",
                                                                      "folded_total", "folded_one", "folded_lies",
                                                                      "folded_noise", "canon_em", "blimp", "nights_rejected")}),
                  flush=True)


if __name__ == "__main__":
    main()
