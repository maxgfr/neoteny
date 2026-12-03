# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "10h"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""The pilot M5 (SPEC §4, §5): every arm of §5.2 (and 'mass', issue #12) for N nights on the dev
stream, one seed, nights looped inside this job, arms as parallel processes (4 per GPU), full
evaluation on nights {1, 2, 4, 8, 10}. Resumes after the last completed night when relaunched.

    # M5 as budgeted (docs/M1.md): this job (cpu-upgrade) runs the day passes and launches each
    # night and its evaluation as an a10g-small job, then waits for it
    uv run scripts/launch.py jobs/pilot.py --ref <commit> -- --run m5 --nights 10 --procs 4 --arms all \\
        --night-runner hf --night-flavor a10g-small --night-procs 4 \\
        --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/g1/gates.final.yaml --gates-sha256 <sha>
    # everything in one GPU job instead
    uv run scripts/launch.py jobs/pilot.py --ref <commit> --flavor l40sx1 --timeout 4h -- --run m5 ... (no --night-runner)
    # exploratory pilot of issue #37 (docs/PILOT.md, outside prereg-v1): arms A, B, B', C with the
    # exploratory night (canon replay, fixed suite, absolute guard, raw-window perplexity)
    uv run scripts/launch.py jobs/pilot.py --ref <commit> -- --run pilot-x/seed0 --recipe x --arms "A,B,B',C" \
        --nights 8 --eval-nights 1,2,4,8 --views 24 --steps 400 --capacity full --seed 0 ... (gates.derived.yaml)
    # the days' HUMAN events read dev chunks outside the evaluation slices (--day-human dev_disjoint,
    # issue #47); the pilots of #37 and #42 read the first dev chunks, which --day-human dev reproduces
    # pilot v3 (issue #54, prereg/prereg-v3.md): arms A, A-u, B', C, an evaluation after every night
    # (--eval-nights all); every evaluation also writes canon EM per fact (eval_NNNN_canon.json)
    uv run scripts/launch.py jobs/pilot.py --ref <commit> -- --run pilot-v3/seed0 --recipe x --arms "A,A-u,B',C" \\
        --nights 8 --eval-nights all --day-human dev_disjoint ... (prereg/prereg-v3.md, "Commands")
    # fixture dry run (plumbing: thresholds overridden so that pebbles can earn on an untrained model):
    uv run python jobs/pilot.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run pilot \\
        --ckpt runs/j0/out/gest/seed0/ckpt_8.pt --gates runs/j0/out/g1/gates.final.yaml --nights 2 --procs 2 --M 4 \\
        --eval-nights 1,2 --override epsilon=0.001 --override returns_required=1 --fixture
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from neoteny import arms as A
from neoteny.config import UNREGISTERED
from neoteny.jobsutil import env_info, write_json
from neoteny.pilot import PilotArgs, parse_eval_nights, run_pilot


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
    ap.add_argument("--eval-nights", default="1,2,4,8,10", help="comma-separated nights, or 'all' for every night (issue #54)")
    ap.add_argument("--M", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-quant", default="q8_0", choices=["q8_0", "f16", "f32", "none"],
                    help="the canonical base of SPEC §8.1 built from a .pt checkpoint (a .gguf --ckpt is used as is)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--override", action="append", default=[], help="name=value (dry runs only)")
    ap.add_argument("--fixture", action="store_true", help="fixture sizes for the suites and the evaluation")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--phase", default="all", choices=["all", "day", "night"], help="neoteny.pilot: what this call runs")
    ap.add_argument("--night-runner", default=None, choices=["hf", "local"],
                    help="split: run the days here and each night in a job (hf) or a subprocess (local)")
    ap.add_argument("--night-flavor", default="a10g-small")
    ap.add_argument("--night-timeout", default="90m")
    ap.add_argument("--night-procs", type=int, default=4)
    ap.add_argument("--night-wait", type=float, default=600.0, help="seconds to wait for a night's progress to show")
    # exploratory (issue #37, docs/PILOT.md, outside prereg-v1); defaults keep the registered pilot
    ap.add_argument("--recipe", default="registered", choices=["registered", "x"])
    ap.add_argument("--views", type=int, default=None, help="V (default: the gates file's fold_views)")
    ap.add_argument("--steps", type=int, default=None, help="night steps (default: the gates file's night_steps)")
    ap.add_argument("--capacity", default=None, help="adapter capacity (default: the gates file's)")
    ap.add_argument("--canon-kind", default="stored")
    ap.add_argument("--guard-em", type=float, default=1.5)
    ap.add_argument("--guard-blimp", type=float, default=2.0)
    ap.add_argument("--ewc-lambda", type=float, default=0.0)
    ap.add_argument("--fisher", default="")
    ap.add_argument("--per-night", action="store_true")
    ap.add_argument("--module-norm", type=float, default=None)
    ap.add_argument("--tau-open", type=float, default=None,
                    help="exploratory (issue #42): τ_open of the day, the night's teacher and the evaluation, instead of the gates file's")
    ap.add_argument("--day-human", default="dev_disjoint", choices=["dev_disjoint", "dev", "train"],
                    help="text of the HUMAN events (issue #47): dev chunks outside the evaluation slices (default), "
                         "the first dev chunks as the pilots of #37 and #42 read them, or train chunks")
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
                  batch=(4, 2, 2), x_suite_sizes=(8, 4, 16, 8, 512), x_eval_sizes=(8, 32, 16, 1024), canon_seqs=8)
    if a.tau_open is not None:
        kw["tau_open"] = a.tau_open
    if a.recipe == "x":
        kw.update(recipe="x", views=a.views, steps=a.steps, capacity=a.capacity, canon_kind=a.canon_kind,
                  guard_em=a.guard_em, guard_blimp=a.guard_blimp, ewc_lambda=a.ewc_lambda, fisher=a.fisher,
                  per_night=a.per_night, module_norm=a.module_norm)
    elif a.views or a.steps or a.capacity:
        kw.update(views=a.views, steps=a.steps, capacity=a.capacity)
    pa = PilotArgs(data=a.data, ckpt=a.ckpt, out=str(out), gates=gates, gates_sha256=UNREGISTERED if a.override else a.gates_sha256,
                   tokenizer_name=a.tokenizer_name, stream=a.stream, nights=a.nights, arms=A.parse_arms(a.arms),
                   procs=a.procs, device=dev, eval_nights=parse_eval_nights(a.eval_nights, a.nights), M=a.M,
                   seed=a.seed, base_quant=a.base_quant, day_human=a.day_human, **kw)
    write_json(out / "job.json", {**env_info(), "args": vars(a)})
    if a.night_runner:
        s = drive(a, pa, out)
    else:
        pa.phase = a.phase
        s = run_pilot(pa, resume=not a.no_resume)
    print("RESULT", json.dumps(s), flush=True)


DRIVER_FLAGS = {"--night-runner": 1, "--night-flavor": 1, "--night-timeout": 1, "--night-procs": 1, "--night-wait": 1,
                "--phase": 1, "--procs": 1, "--no-resume": 0}


def night_argv(argv: list[str], night_procs: int) -> list[str]:
    """The command line of one night job: this job's, without the driver's flags."""
    out, i = [], 0
    while i < len(argv):
        k = argv[i].split("=", 1)[0]
        if k in DRIVER_FLAGS:
            i += 1 + (DRIVER_FLAGS[k] if "=" not in argv[i] else 0)
            continue
        out.append(argv[i])
        i += 1
    return out + ["--phase", "night", "--procs", str(night_procs)]


def done_nights(out: Path) -> int:
    p = out / "progress.json"
    return json.loads(p.read_text())["done"] if p.exists() else 0


def launch_night(a, args: list[str], n: int) -> None:
    """Run the night phase of night n elsewhere and wait for it: an HF job at the pinned commit
    (scripts/launch.py, the same header and dependencies), or a local subprocess (dry runs)."""
    if a.night_runner == "local":
        env = {k: v for k, v in os.environ.items() if k != "NEOTENY_ARGV"}  # scripts/launch.py's argument channel
        rc = subprocess.call([sys.executable, str(Path(__file__).resolve()), *args], env=env)
        if rc != 0:
            raise SystemExit(f"night {n}: the night process failed with code {rc}")
        return
    ref = os.environ.get("NEOTENY_REF")
    if not ref:
        raise SystemExit("--night-runner hf needs NEOTENY_REF (set by scripts/launch.py)")
    work = Path("/tmp/pilot-driver")
    work.mkdir(parents=True, exist_ok=True)
    for rel in ("scripts/launch.py", "jobs/pilot.py"):
        dst = work / Path(rel).name
        if not dst.exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/maxgfr/neoteny/{ref}/{rel}", dst)
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}")
    hf = shutil.which("hf", path=env["PATH"]) or "hf"
    cmd = [sys.executable, str(work / "launch.py"), str(work / "pilot.py"), "--ref", ref, "--flavor", a.night_flavor,
           "--timeout", a.night_timeout, "--detach", "--name", f"pilot-night-{n}", "--", *args]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout + r.stderr, flush=True)
    m = re.search(r"\b([0-9a-f]{24})\b", r.stdout + r.stderr)
    if r.returncode != 0 or not m:
        raise SystemExit(f"night {n}: could not launch the night job")
    job = m.group(1)
    rc = subprocess.call([hf, "jobs", "wait", job], env=env)
    if rc != 0:
        raise SystemExit(f"night {n}: night job {job} did not complete (hf jobs wait: {rc})")


def drive(a, pa, out: Path) -> dict:
    """Days here (CPU), each night in its own run (GPU), alternating until every night is done.
    Resumable: progress.json says which half of which night comes next."""
    args = night_argv(sys.argv[1:], a.night_procs)
    t0 = time.monotonic()
    log = []
    while done_nights(out) < a.nights:
        n = done_nights(out) + 1
        td = time.monotonic()
        pa.phase = "day"
        run_pilot(pa, resume=True)
        day_s = time.monotonic() - td
        tn = time.monotonic()
        launch_night(a, args, n)
        deadline = time.monotonic() + a.night_wait
        while done_nights(out) < n:  # the night job's progress.json, through the bucket mount
            if time.monotonic() > deadline:
                raise SystemExit(f"night {n}: the night job ended but progress.json does not show it")
            time.sleep(5)
        log.append({"night": n, "day_seconds": round(day_s, 1), "night_seconds": round(time.monotonic() - tn, 1)})
        print("DRIVER", json.dumps(log[-1]), flush=True)
    summary = {"nights": done_nights(out), "seconds": round(time.monotonic() - t0, 1), "split": log}
    write_json(out / "driver.json", summary)
    return summary


if __name__ == "__main__":
    main()
