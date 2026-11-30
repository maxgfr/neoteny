"""Checks of gate J0 after scripts/dry_run_all.sh: every job wrote its outputs, every killed job
resumed from its checkpoint, and a resumed run ends where an uninterrupted one ends.

    uv run python scripts/j0_check.py runs/j0/out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from neoteny.export.habit import decode_tensor, read_gguf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    log = (out / "j0.log").read_text()
    checks: dict[str, dict] = {}

    def check(name: str, ok: bool, **info) -> None:
        checks[name] = {"pass": bool(ok), **info}

    # gestation: resumed at step 4, same weights as the straight run
    g = json.loads((out / "gest_kill/seed0/gestation.json").read_text())
    a8 = torch.load(out / "gest/seed0/ckpt_8.pt", weights_only=False)["model"]
    b8 = torch.load(out / "gest_kill/seed0/ckpt_8.pt", weights_only=False)["model"]
    diff = max(float((a8[k] - b8[k]).abs().max()) for k in a8)
    check("gestate", g["resumed_from"] == 4 and g["steps_done"] == 8 and diff < 1e-5, resumed_from=g["resumed_from"],
          max_abs_diff_vs_straight=diff)
    check("smoke", (out / "smoke/smoke.json").exists())
    g0 = json.loads((out / "gest/seed0/g0.json").read_text())
    check("eval_g0", sorted(g0) == ["2", "4", "6", "8"] and "checkpoint 2: already read" in log, checkpoints=sorted(g0))
    tw = json.loads((out / "twin/seed0/g0t.json").read_text())
    check("twin", tw["twin_summary"]["resumed_from"] == 1 and "ppl_ratio" in tw, resumed_from=tw["twin_summary"]["resumed_from"],
          steps=tw["twin_summary"]["steps"])
    thr = json.loads((out / "thr/thresholds.json").read_text())
    check("thresholds", (out / "thr/gates.derived.yaml").exists() and all(v is not None for v in thr["derived"].values()),
          derived=thr["derived"])
    g1 = json.loads((out / "g1/g1.json").read_text())
    check("fold_dose", len(g1["results"]) == 3 and "done before" in log and (out / "g1/gates.final.yaml").exists(),
          configs=[r["config"] for r in g1["results"]], choice=g1["choice"])
    p = json.loads((out / "pilot/progress.json").read_text())
    arms = json.loads((out / "pilot/args.json").read_text())["arms"]
    files_ok = all((out / "pilot/arms" / a_.replace("'", "prime") / f"eval_{n:04d}.json").exists() for a_ in arms for n in (1, 3))
    check("pilot", p["done"] == 3 and "resumed after night 1" in log and files_ok, arms=len(arms), nights=p["done"])
    # resumed pilot against the uninterrupted reference, on the arms both ran
    same = {}
    for arm in ("A", "Bprime", "mass"):
        n1 = json.loads((out / f"pilot/arms/{arm}/night_0003.json").read_text())
        n2 = json.loads((out / f"pilot_ref/arms/{arm}/night_0003.json").read_text())
        _, t1 = read_gguf(out / f"pilot/arms/{arm}/habit-0003.gguf")
        _, t2 = read_gguf(out / f"pilot_ref/arms/{arm}/habit-0003.gguf")
        d = max(float(abs(decode_tensor(*t1[k]) - decode_tensor(*t2[k])).max()) for k in t1)
        same[arm] = {"selected": n1["selected"] == n2["selected"], "committed": n1["committed"] == n2["committed"],
                     "habit_max_abs_diff": d}
    check("pilot_resume_matches_reference", all(v["selected"] and v["committed"] and v["habit_max_abs_diff"] < 1e-3
                                                 for v in same.values()), arms=same)
    # split pilot (days and nights in separate processes) against the same reference: identical
    split = {}
    for arm in ("A", "Bprime", "mass", "F-lex"):
        r = {}
        for n in (1, 2, 3):
            if arm != "F-lex":
                n1 = json.loads((out / f"pilot_split/arms/{arm}/night_{n:04d}.json").read_text())
                n2 = json.loads((out / f"pilot_ref/arms/{arm}/night_{n:04d}.json").read_text())
                for k in ("selected", "committed", "scale", "folded", "released"):
                    r[f"{k}_{n}"] = n1[k] == n2[k]
                _, t1 = read_gguf(out / f"pilot_split/arms/{arm}/habit-{n:04d}.gguf")
                _, t2 = read_gguf(out / f"pilot_ref/arms/{arm}/habit-{n:04d}.gguf")
                r[f"habit_{n}"] = max(float(abs(decode_tensor(*t1[k]) - decode_tensor(*t2[k])).max()) for k in t1) == 0.0
        for n in (1, 3):
            e1 = json.loads((out / f"pilot_split/arms/{arm}/eval_{n:04d}.json").read_text())
            e2 = json.loads((out / f"pilot_ref/arms/{arm}/eval_{n:04d}.json").read_text())
            r[f"eval_{n}"] = e1["classes"] == e2["classes"]
        split[arm] = r
    ps = json.loads((out / "pilot_split/progress.json").read_text())
    check("pilot_split_matches_reference", ps["done"] == 3 and all(all(v.values()) for v in split.values()),
          arms={k: [n for n, ok in v.items() if not ok] for k, v in split.items()})
    pc = json.loads((out / "pilot_control/progress.json").read_text())
    check("pilot_control_stream", pc["done"] == 2)
    ok = all(c["pass"] for c in checks.values())
    rep = {"gate": "J0", "pass": ok, "seconds": a.seconds, "checks": checks}
    (out / "j0.json").write_text(json.dumps(rep, indent=1))
    if not ok:
        print(json.dumps(rep, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
