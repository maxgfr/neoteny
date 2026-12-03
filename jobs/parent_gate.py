# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "3h"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Issue #5 (docs/PARENT.md; exploratory, outside the pre-registration, reported, not gated), CPU
only, no night: the write-gate arms (a) raw surprise, (b) parent-relative surprise, (c) (b) then
the first-return check, on pilot v2's day (seed 0, one run), from the parent cache of
`jobs/parent_stats.py`; then the report.

    uv run scripts/launch.py jobs/parent_gate.py --ref <commit> --mode image -- \\
        --pilot-args /mnt/runs/pilot-v2/seed0/args.json --parent /mnt/runs/parent --arms a,b,c --days 8 \\
        --kv-ref /mnt/runs/kv-mass/evict/seed0/ledger --out /mnt/runs/parent-gate
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from neoteny.jobsutil import env_info, write_json

NOTE = ("exploratory: issue #5 (docs/PARENT.md), outside the pre-registration; reported, not gated; no night is run; "
        "seed 0 only (the day passes of seeds 0 and 1 are identical through day 5, docs/KV.md)")


def pilot_args(path: str, seed: int, out: Path, procs: int, write_percentile: float | None = None):
    from neoteny.pilot import PilotArgs

    d = json.loads(Path(path).read_text())
    for k in ("batch", "suite_sizes", "eval_sizes", "x_suite_sizes", "x_eval_sizes"):
        d[k] = tuple(d[k])
    d.update(seed=seed, out=str(out), procs=procs, device="cpu", phase="day")
    return PilotArgs(**d)


def arm_task(args_path: str, seed: int, arm: str, days: int, parent: str, out: str, procs: int,
             write_percentile: float | None) -> dict:
    from neoteny import pilot
    from neoteny.parentgate import run_arm

    a = pilot_args(args_path, seed, Path(out), procs)
    if write_percentile is not None:  # the budget check of docs/PARENT.md: one reset of the arm's percentile
        ctx = pilot.context(a)
        ctx["consts"] = type(ctx["consts"])(**{**ctx["consts"].__dict__, "write_percentile": float(write_percentile)})
    s = run_arm(a, arm, days, Path(parent), Path(out) / arm)
    return {"arm": arm, "writes_total": s["writes_total"], "live": s["days"][-1]["log"]["live"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-args", default="/mnt/runs/pilot-v2/seed0/args.json")
    ap.add_argument("--parent", default="/mnt/runs/parent")
    ap.add_argument("--arms", default="a,b,c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--kv-ref", default=None, help="the ledger arm of docs/KV.md, to check that arm (a) reproduces it")
    ap.add_argument("--write-percentile", default=None,
                    help="arm=percentile,... : the budget check's reset for the named arms (docs/PARENT.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    from neoteny.parentgate import report

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    wp = dict(kv.split("=") for kv in a.write_percentile.split(",")) if a.write_percentile else {}
    write_json(out / ("job_report.json" if a.report_only else "job.json"), {**env_info(), "args": vars(a), "note": NOTE})
    if not a.report_only:
        tasks = [(a.pilot_args, a.seed, x, a.days, a.parent, str(out), len(arms),
                  float(wp[x]) if x in wp else None) for x in arms]
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=get_context("spawn")) as pool:
            res = [f.result() for f in [pool.submit(arm_task, *t) for t in tasks]]
        print(json.dumps(res), flush=True)
    rep = report(out, arms, a.days, Path(a.kv_ref) if a.kv_ref else None)
    rep.update(note=NOTE, write_percentile_reset=wp, parent=a.parent)
    meta = Path(a.parent) / "meta.json"
    if meta.exists():
        rep["parent_meta"] = json.loads(meta.read_text())
    write_json(out / "report.json", rep)
    brief = {"writes": {x: v["total"] for x, v in rep["writes"].items()}, "matched_1pct": rep["budget_matched_1pct"],
             "risk": rep.get("risk_words"), "lies": rep.get("lie_words"),
             "em_day7": rep["per_day"][-1]["em_diff"], "a_equals_kv": rep.get("a_equals_kv_ledger", {}).get("same")}
    print(json.dumps(brief, indent=1), flush=True)


if __name__ == "__main__":
    main()
