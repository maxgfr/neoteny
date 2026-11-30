# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "t4-small"
# timeout = "90m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""G1-mini (issue #4): does one fold move facts into the weights at all, on the Poucet-7 K0c
checkpoints (pointer port, data `k0c/data-a3`)? A smoke check outside the pre-registration (wrong
size), not gate G1.

For each gestation seed, in one process environment:
1. `jobs/thresholds.py` on that checkpoint at reduced size: the derived constants the fold reads
   (τ_open, τ_same and the conflict rule for the teacher's read set; the rest is filled so the
   day constants load), with the store of 64 pebbles the checkpoint was trained and evaluated on;
2. `jobs/fold_dose.py --grid mini`: 64 oracle-selected dev facts, V ∈ {4, 24} × steps ∈ {100, 400}
   × capacity ∈ {rank 16, full habit blocks}, closed-book EM on held-out question frames after one
   night, canon EM and BLiMP against the same weights before the night.

The two job scripts are fetched at the pinned commit (as `jobs/k0c.py` does). Outputs go to
`/mnt/g1mini/<run>/seed<k>/{thr,g1}/`; a relaunch skips the configurations already written.

    uv run scripts/launch.py jobs/g1_mini.py --ref <commit> --detach -- --run g1mini-a3 --seeds 0 1 2
    # local fixture dry run:
    uv run python jobs/g1_mini.py --local-scripts jobs --data runs/j0/data --tokenizer-name tokenizer-fixture \\
        --out-root runs/g1mini --run dry --ckpt-pattern runs/j0/out/gest/seed0/ckpt_8.pt --seeds 0 \\
        --thr-n-facts 32 --thr-store 32 --thr-pairs 32 --thr-days 2 --thr-probes 8 --n-facts 8 --canon 8 --blimp 20 --grid fixture
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = "maxgfr/neoteny"


def fetch(ref: str, local: str | None, name: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    if local:
        shutil.copy(Path(local) / name, dest / name)
    else:
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{REPO}/{ref}/jobs/{name}", dest / name)
    return dest / name


def run(cmd: list[str], log: Path) -> int:
    print("+", " ".join(cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        return proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.environ.get("NEOTENY_REF", "main"))
    ap.add_argument("--local-scripts", default=None, help="take the job scripts from this directory")
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/g1mini")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt-pattern", default="/mnt/k0c/k0c-a3/seed{seed}/checkpoint.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    # thresholds at reduced size (store of 64: the K0c training and evaluation store)
    ap.add_argument("--thr-n-facts", type=int, default=256)
    ap.add_argument("--thr-store", type=int, default=64)
    ap.add_argument("--thr-pairs", type=int, default=1000)
    ap.add_argument("--thr-days", type=int, default=2)
    ap.add_argument("--thr-probes", type=int, default=50)
    # the fold-dose grid
    ap.add_argument("--grid", default="mini")
    ap.add_argument("--n-facts", type=int, default=64)
    ap.add_argument("--canon", type=int, default=200)
    ap.add_argument("--blimp", type=int, default=1000)
    ap.add_argument("--fold-seed", type=int, default=0, help="selects the facts and seeds the night; the same for every checkpoint")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    work = Path("/tmp/g1mini") if not a.local_scripts else Path(a.out_root) / "_scripts"
    thr = fetch(a.ref, a.local_scripts, "thresholds.py", work)
    fold = fetch(a.ref, a.local_scripts, "fold_dose.py", work)
    common = ["--data", a.data, "--tokenizer-name", a.tokenizer_name] + (["--device", a.device] if a.device else [])
    unreg = ["--gates-sha256", "unregistered"]
    summary = {"ref": a.ref, "args": vars(a), "seeds": {}}
    for seed in a.seeds:
        root = Path(a.out_root) / a.run / f"seed{seed}"
        ckpt = a.ckpt_pattern.format(seed=seed)
        t0 = time.monotonic()
        rec: dict = {"ckpt": ckpt}
        derived = root / "thr" / "gates.derived.yaml"
        if not derived.exists():
            rc = run([sys.executable, str(thr), *common, "--out-root", str(root), "--run", "thr", "--ckpt", ckpt, *unreg,
                      "--n-facts", str(a.thr_n_facts), "--store-size", str(a.thr_store), "--pairs", str(a.thr_pairs),
                      "--days", str(a.thr_days), "--probes-per-class", str(a.thr_probes)], root / "g1mini.log")
            rec["thresholds_rc"] = rc
            if rc != 0:
                summary["seeds"][seed] = rec
                continue
        rec["thresholds_seconds"] = round(time.monotonic() - t0, 1)
        t1 = time.monotonic()
        rc = run([sys.executable, str(fold), *common, "--out-root", str(root), "--run", "g1", "--ckpt", ckpt,
                  "--gates", str(derived), *unreg, "--grid", a.grid, "--n-facts", str(a.n_facts), "--canon", str(a.canon),
                  "--blimp", str(a.blimp), "--seed", str(a.fold_seed)], root / "g1mini.log")
        rec.update(fold_rc=rc, fold_seconds=round(time.monotonic() - t1, 1))
        for name, p in (("thresholds", root / "thr" / "thresholds.json"), ("g1", root / "g1" / "g1.json")):
            if p.exists():
                d = json.loads(p.read_text())
                rec[name] = d.get("derived") if name == "thresholds" else {k: v for k, v in d.items() if k != "env"}
        summary["seeds"][seed] = rec
        print("SEED", seed, json.dumps({k: v for k, v in rec.items() if k != "g1"}), flush=True)
    out = Path(a.out_root) / a.run / f"summary_{'_'.join(map(str, a.seeds))}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print("G1-MINI", json.dumps({s: (r.get("g1") or {}).get("best_closed_em") for s, r in summary["seeds"].items()}), flush=True)


if __name__ == "__main__":
    main()
