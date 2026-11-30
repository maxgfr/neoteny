# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "l40sx1"
# timeout = "4h"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""The pilot M5 (SPEC §4, §5): every arm of §5.2 (and 'mass', issue #12) for N nights on the dev
stream, one seed, nights looped inside this job, arms as parallel processes (4 per GPU), full
evaluation on nights {1, 2, 4, 8, 10}. Resumes after the last completed night when relaunched.

    uv run scripts/launch.py jobs/pilot.py --ref <commit> -- --run m5 --nights 10 --procs 4 --arms all \\
        --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/g1/gates.final.yaml --gates-sha256 <sha>
    # fixture dry run (plumbing: thresholds overridden so that pebbles can earn on an untrained model):
    uv run python jobs/pilot.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run pilot \\
        --ckpt runs/j0/out/gest/seed0/ckpt_8.pt --gates runs/j0/out/g1/gates.final.yaml --nights 2 --procs 2 --M 4 \\
        --eval-nights 1,2 --override epsilon=0.001 --override returns_required=1 --fixture
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from neoteny import arms as A
from neoteny.config import UNREGISTERED
from neoteny.jobsutil import env_info, write_json
from neoteny.pilot import PilotArgs, run_pilot


def override_gates(src: str, dst: Path, pairs: list[str]) -> str:
    """A copy of the gates file with some values replaced (dry runs only; the copy has its own hash)."""
    text = Path(src).read_text()
    for kv in pairs:
        k, v = kv.split("=", 1)
        text, n = re.subn(rf"(?m)^(\s+{re.escape(k)}:\s+\{{kind: \w+,\s+value: )[^}}]*(\}})", rf"\g<1>{v}\g<2>", text)
        if n != 1:
            raise SystemExit(f"cannot override {k}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    return str(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gates", required=True, help="gates.final.yaml (derived and tuned constants filled)")
    ap.add_argument("--gates-sha256", default=None)
    ap.add_argument("--stream", default="dev", help="dev, or dev_control for the control stream")
    ap.add_argument("--nights", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--arms", default="all", help="all, m7, or a comma-separated list")
    ap.add_argument("--eval-nights", default="1,2,4,8,10")
    ap.add_argument("--M", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-quant", default="q8_0", choices=["q8_0", "f16", "f32", "none"],
                    help="the canonical base of SPEC §8.1 built from a .pt checkpoint (a .gguf --ckpt is used as is)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--override", action="append", default=[], help="name=value (dry runs only)")
    ap.add_argument("--fixture", action="store_true", help="fixture sizes for the suites and the evaluation")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    import torch

    out = Path(a.out_root) / a.run
    gates = a.gates
    if a.override:
        gates = override_gates(a.gates, out / "gates.override.yaml", a.override)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {}
    if a.fixture:
        kw = dict(suite_sizes=(8, 8, 16, 8, 512), eval_sizes=(16, 32, 16, 1024), n_never=16, probes_per_class=4,
                  batch=(4, 2, 2))
    pa = PilotArgs(data=a.data, ckpt=a.ckpt, out=str(out), gates=gates, gates_sha256=UNREGISTERED if a.override else a.gates_sha256,
                   tokenizer_name=a.tokenizer_name, stream=a.stream, nights=a.nights, arms=A.parse_arms(a.arms),
                   procs=a.procs, device=dev, eval_nights=[int(x) for x in a.eval_nights.split(",") if x], M=a.M,
                   seed=a.seed, base_quant=a.base_quant, **kw)
    write_json(out / "job.json", {**env_info(), "args": vars(a)})
    s = run_pilot(pa, resume=not a.no_resume)
    print("RESULT", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
