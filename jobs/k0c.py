# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "t4-small"
# timeout = "1h"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Gate K0c (SPEC §4 M0) on HF Jobs: Poucet-7, 2,000 steps, store curriculum to 64, one seed per
process. Reads the data built by jobs/build_data.py from /mnt/data and writes logs and results
to /mnt/k0c/<run>/seed<k>/, then prints them.

    uv run scripts/launch.py jobs/k0c.py -- --run r1 --seeds 0
    # local fixture dry run (seconds):
    uv run python jobs/k0c.py --local-scripts scripts --data data --out-root runs/k0c-dry --run dry \\
        --size fixture --tokenizer-name tokenizer-fixture --seq-len 64 --steps 5 --eval-facts 16 --human-memmap none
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
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{REPO}/{ref}/scripts/{name}", dest / name)
    return dest / name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.environ.get("NEOTENY_REF", "main"))
    ap.add_argument("--local-scripts", default=None)
    ap.add_argument("--data", default="/mnt/data")
    ap.add_argument("--out-root", default="/mnt/k0c")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--size", default="poucet-7")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n-human", type=int, default=24)
    ap.add_argument("--n-episode", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-facts", type=int, default=512)
    ap.add_argument("--max-minutes", type=float, default=52.0)
    ap.add_argument("--human-memmap", default=None)
    ap.add_argument("--port", default=None, choices=["xattn", "pointer"], help="port kind (Amendments 4, 5); default pointer")
    args = ap.parse_args()

    import torch

    data = Path(args.data)
    work = Path("/tmp/k0c") if not args.local_scripts else Path(args.out_root) / "_scripts"
    script = fetch(args.ref, args.local_scripts, "train_local.py", work)
    env_info = {
        "ref": args.ref,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    print(json.dumps(env_info), flush=True)
    results = []
    for seed in args.seeds:
        out = Path(args.out_root) / args.run / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        hm = args.human_memmap or str(data / "memmap/human_train.bin")
        cmd = [
            sys.executable, str(script),
            "--size", args.size, "--steps", str(args.steps), "--seed", str(seed),
            "--n-human", str(args.n_human), "--n-episode", str(args.n_episode), "--seq-len", str(args.seq_len),
            "--store-start", "16", "--store-end", "64",
            "--tokenizer", str(data / args.tokenizer_name / "tokenizer.json"),
            "--world", str(data / "world"), "--human-memmap", hm, "--raw", str(data / "raw"),
            "--eval-every", str(args.eval_every), "--eval-facts", str(args.eval_facts),
            "--log-every", "50", "--max-minutes", str(args.max_minutes), "--out", str(out),
        ] + (["--port", args.port] if args.port else [])
        t0 = time.monotonic()
        print("+", " ".join(cmd), flush=True)
        with open(out / "train.log", "w") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                log.flush()
            rc = proc.wait()
        rec = {"seed": seed, "returncode": rc, "seconds": round(time.monotonic() - t0, 1), **env_info}
        for name in ("summary.json", "eval.json"):
            p = out / name
            if p.exists():
                rec[name.split(".")[0]] = json.loads(p.read_text())
        (out / "result.json").write_text(json.dumps(rec, indent=2))
        results.append(rec)
        print("RESULT", json.dumps({k: v for k, v in rec.items() if k != "eval"}), flush=True)
    (Path(args.out_root) / args.run / f"results_{'_'.join(map(str, args.seeds))}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
