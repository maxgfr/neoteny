"""Launch a job of jobs/ on HF Jobs from its PEP 723 header (SPEC §6).

The `[tool.hf-jobs]` table is the single source of truth for flavor, timeout, volumes and
secrets; `--flavor` and `--timeout` override it for one launch (M1 runs the smoke job on two
flavors). `--ref` pins the neoteny dependency (and the scripts the job fetches) to a pushed
commit: the placeholder `NEOTENY_COMMIT` in the header is replaced in a temporary copy.

Two launch modes (SPEC §4 M1):
- `uv` (default): `hf jobs uv run`; uv resolves the script's dependencies, torch included, on
  every start;
- `image`: `hf jobs run` on a prebuilt PyTorch CUDA image (`--image`, default `PINNED_IMAGE`, the
  torch that uv resolves); pip installs neoteny at the pinned commit next to the image's torch,
  then the job script fetched at the same commit runs.

    uv run scripts/launch.py jobs/k0c.py --ref <commit> -- --run r1 --seeds 0
    uv run scripts/launch.py jobs/k0c.py --ref <commit> --dry-run -- --run r1
    uv run scripts/launch.py jobs/smoke.py --ref <commit> --flavor l40sx1 --mode image -- --run m1-l40s
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = "maxgfr/neoteny"
PINNED_IMAGE = "pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime"
ARGV_ENV = "NEOTENY_ARGV"
# `hf jobs uv run` treats every script argument ending in .py, .sh, .yaml, .yml or .toml as a local
# file to upload, and refuses one that does not exist here (a bucket path such as
# /mnt/runs/g1/gates.final.yaml). In uv mode the arguments therefore travel as JSON in an
# environment variable, and a line put in the temporary copy of the job restores them.
ARGV_SHIM = (f"import json as _json, os as _os, sys as _sys; "
             f"_sys.argv[1:] = _json.loads(_os.environ['{ARGV_ENV}']) if '{ARGV_ENV}' in _os.environ else _sys.argv[1:]\n")


def with_argv_shim(text: str) -> str:
    """The job's text with ARGV_SHIM after `from __future__ import annotations` (or after the
    PEP 723 block when the job has none)."""
    m = re.search(r"(?m)^from __future__ import annotations\s*$\n", text) or BLOCK.search(text)
    sep = "" if text[m.end() - 1] == "\n" else "\n"  # the PEP 723 block's match ends before its newline
    return text[: m.end()] + sep + ARGV_SHIM + text[m.end() :]


BLOCK = re.compile(r"(?m)^# /// script\s*$\n(?P<body>(?:^#(?: .*)?$\n)+?)^# ///\s*$")


def read_header(text: str) -> dict:
    m = BLOCK.search(text)
    if not m:
        raise SystemExit("no PEP 723 script block")
    body = "\n".join(line[2:] if line.startswith("# ") else line[1:] for line in m.group("body").splitlines())
    return tomllib.loads(body)


def build_command(job: Path, meta: dict, ref: str | None, args: list[str], detach: bool, name: str | None,
                  flavor: str | None = None, timeout: str | None = None, mode: str = "uv", image: str | None = None,
                  job_name: str | None = None) -> list[str]:
    hj = meta.get("tool", {}).get("hf-jobs", {})
    timeout = timeout or hj.get("timeout")
    if not timeout:
        raise SystemExit("[tool.hf-jobs] must set a timeout")
    flavor = flavor or hj.get("flavor", "cpu-basic")
    if mode == "image":
        if not ref:
            raise SystemExit("--mode image needs --ref (the commit to install and fetch the job from)")
        cmd = ["hf", "jobs", "run", "--flavor", flavor, "--timeout", timeout]
    else:
        cmd = ["hf", "jobs", "uv", "run", "--flavor", flavor, "--timeout", timeout]
        if image or hj.get("image"):
            cmd += ["--image", image or hj["image"]]
    for v in hj.get("volumes", []):
        cmd += ["-v", v]
    for s in hj.get("secrets", []):
        cmd += ["--secrets", s]
    if ref:
        cmd += ["-e", f"NEOTENY_REF={ref}"]
    if name:
        cmd += ["--name", name]
    if detach:
        cmd.append("--detach")
    if mode == "uv" and args and ARGV_SHIM in job.read_text():
        return cmd + ["-e", f"{ARGV_ENV}={json.dumps(args)}", str(job)]
    if mode == "image":
        # the image's Python is system-managed (PEP 668); the container is disposable
        script = (f"set -e; python3 -m pip install -q --root-user-action=ignore --break-system-packages "
                  f"'neoteny @ https://github.com/{REPO}/archive/{ref}.zip'; "
                  f"python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], \"/tmp/job.py\")' "
                  f"https://raw.githubusercontent.com/{REPO}/{ref}/jobs/{job_name}; "
                  f"exec python3 /tmp/job.py {shlex.join(args)}")
        return cmd + [image or PINNED_IMAGE, "bash", "-c", script]
    return cmd + [str(job)] + args


def main() -> None:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--ref", default=None, help="commit of maxgfr/neoteny to pin")
    ap.add_argument("--dry-run", action="store_true", help="print the command, submit nothing")
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--flavor", default=None, help="override the header's flavor")
    ap.add_argument("--timeout", default=None, help="override the header's timeout")
    ap.add_argument("--mode", default="uv", choices=["uv", "image"])
    ap.add_argument("--image", default=None, help=f"image of --mode image (default {PINNED_IMAGE})")
    a = ap.parse_args(argv)
    job = Path(a.job)
    text = job.read_text()
    meta = read_header(text)
    deps = meta.get("dependencies", [])
    if any("NEOTENY_COMMIT" in d for d in deps):
        if not a.ref:
            raise SystemExit("this job pins neoteny with NEOTENY_COMMIT: pass --ref <pushed commit>")
        text = with_argv_shim(text.replace("NEOTENY_COMMIT", a.ref))
        tmp = Path(tempfile.mkdtemp(prefix="neoteny-job-")) / job.name
        tmp.write_text(text)
        job = tmp
    cmd = build_command(job, meta, a.ref, extra, a.detach, a.name, a.flavor, a.timeout, a.mode, a.image, Path(a.job).name)
    print(shlex.join(cmd), flush=True)
    if a.dry_run:
        return
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
