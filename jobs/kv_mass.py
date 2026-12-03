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
"""Issue #12 (docs/KV.md; exploratory, outside prereg-v1, reported, not gated), CPU only, no night.

    # Part 1: credit readings over the day passes of pilot v2 (its lineage pickles after night 8)
    uv run scripts/launch.py jobs/kv_mass.py --ref <commit> -- --mode credit \\
        --runs /mnt/runs/pilot-v2/seed0 /mnt/runs/pilot-v2/seed1 --arms "A,B,B',C" --night 8 \\
        --out /mnt/runs/kv-mass/credit_pilot_v2.json
    # Part 2: eviction by mass against the ledger's eviction, days 0-7, no night, pilot v2's setup
    uv run scripts/launch.py jobs/kv_mass.py --ref <commit> -- --mode evict \\
        --pilot-args /mnt/runs/pilot-v2/seed0/args.json --seeds 0 1 --days 8 --out /mnt/runs/kv-mass/evict
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from neoteny.jobsutil import env_info, write_json

EXPLORATORY = ("exploratory: issue #12 (docs/KV.md), outside the pre-registration prereg-v1; reported, not gated; "
               "no night is run")


def pilot_args(path: str, seed: int, out: Path, procs: int):
    from neoteny.pilot import PilotArgs

    d = json.loads(Path(path).read_text())
    for k in ("batch", "suite_sizes", "eval_sizes", "x_suite_sizes", "x_eval_sizes"):
        d[k] = tuple(d[k])
    d.update(seed=seed, out=str(out), procs=procs, device="cpu", phase="day")
    return PilotArgs(**d)


def lineage_task(args_path: str, seed: int, name: str, days: int, out: str, procs: int) -> dict:
    from neoteny.kvmass import run_lineage

    a = pilot_args(args_path, seed, Path(out) / f"seed{seed}", procs)
    s = run_lineage(a, name, days, Path(out) / f"seed{seed}" / name)
    return {"seed": seed, "name": name, "live": s["days"][-1]["log"]["live"]}


def seed_check(args_path: str, seeds: list[int], out: str) -> dict:
    """What the seed changes in a day pass: the stream is `data.stream(name)` (no seed), and the
    only seeded input of `neoteny.arms.run_day` is the HUMAN chunk starts of `day_human_source`
    (the cloze draw, seeded, decides which dev documents the days avoid). Compare them per seed."""
    from neoteny.jobsutil import load_data
    from neoteny.pilot import day_human_source

    rec: dict = {"note": EXPLORATORY, "seeds": {}}
    starts = {}
    for s in seeds:
        a = pilot_args(args_path, s, Path(out).parent, 1)
        data = load_data(a.data, a.tokenizer_name)
        events, _, _ = data.stream(a.stream)
        need = 1 + max(int(e["human_index"]) for e in events if e.get("human_index") is not None)
        split, st = day_human_source(a, data, events)
        starts[s] = st[:need]
        rec["seeds"][str(s)] = {"split": split, "chunks_read": need, "first_start": st[0], "last_start": st[need - 1],
                                "events_sha": hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()}
    s0 = seeds[0]
    rec["same_starts"] = {f"{s0}~{s}": starts[s] == starts[s0] for s in seeds[1:]}
    rec["first_different_chunk"] = {f"{s0}~{s}": next((k for k, (x, y) in enumerate(zip(starts[s0], starts[s])) if x != y), None)
                                    for s in seeds[1:]}
    rec["chunks_by_day"] = {}
    for e in events:
        if e.get("human_index") is not None:
            d = str(e["day"])
            rec["chunks_by_day"][d] = max(rec["chunks_by_day"].get(d, -1), int(e["human_index"]))
    rec["same_stream"] = {f"{s0}~{s}": rec["seeds"][str(s)]["events_sha"] == rec["seeds"][str(s0)]["events_sha"] for s in seeds[1:]}
    write_json(out, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["credit", "evict", "seeds"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--arms", default="A,B,B',C")
    ap.add_argument("--night", type=int, default=8)
    ap.add_argument("--pilot-args", default="/mnt/runs/pilot-v2/seed0/args.json")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--names", default="ledger,mass")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true", help="evict: rebuild report.json from the saved days")
    a = ap.parse_args()
    if a.mode == "seeds":
        res = seed_check(a.pilot_args, a.seeds, a.out)
        print(json.dumps(res, indent=1), flush=True)
        return
    if a.mode == "credit":
        from neoteny.kvmass import pilot_credit

        res = pilot_credit([Path(r) for r in a.runs], [x.strip() for x in a.arms.split(",") if x.strip()], a.night)
        res.update(note=EXPLORATORY, source=a.runs, night=a.night, env=env_info())
        write_json(a.out, res)
        print(json.dumps(res["range"], indent=1), flush=True)
        return
    from neoteny.kvmass import report

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [x.strip() for x in a.names.split(",") if x.strip()]
    tasks = [(a.pilot_args, s, n, a.days, str(out), len(a.seeds) * len(names)) for s in a.seeds for n in names]
    write_json(out / ("job_report.json" if a.report_only else "job.json"), {**env_info(), "args": vars(a), "note": EXPLORATORY})
    if a.pilot_args and Path(a.pilot_args).exists():
        write_json(out / "pilot_args.json", json.loads(Path(a.pilot_args).read_text()))
    if not a.report_only:
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=get_context("spawn")) as pool:
            res = [f.result() for f in [pool.submit(lineage_task, *t) for t in tasks]]
        print(json.dumps(res), flush=True)
    rep = report(out, a.seeds, a.days)
    rep.update(note=EXPLORATORY)
    write_json(out / "report.json", rep)
    print(json.dumps({s: v["verdict_words_last_day"] for s, v in rep["seeds"].items()} | {"deterministic": rep["deterministic"]}),
          flush=True)


if __name__ == "__main__":
    main()
