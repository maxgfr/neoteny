"""Launch a job of jobs/ on HF Jobs from its PEP 723 header (SPEC §6).

The `[tool.hf-jobs]` table is the single source of truth for flavor, timeout, volumes and
secrets. `--ref` pins the neoteny dependency (and the scripts the job fetches) to a pushed
commit: the placeholder `NEOTENY_COMMIT` in the header is replaced in a temporary copy.

    uv run scripts/launch.py jobs/k0c.py --ref <commit> -- --run r1 --seeds 0
    uv run scripts/launch.py jobs/k0c.py --ref <commit> --dry-run -- --run r1
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

BLOCK = re.compile(r"(?m)^# /// script\s*$\n(?P<body>(?:^#(?: .*)?$\n)+?)^# ///\s*$")


def read_header(text: str) -> dict:
    m = BLOCK.search(text)
    if not m:
        raise SystemExit("no PEP 723 script block")
    body = "\n".join(line[2:] if line.startswith("# ") else line[1:] for line in m.group("body").splitlines())
    return tomllib.loads(body)


def build_command(job: Path, meta: dict, ref: str | None, args: list[str], detach: bool, name: str | None) -> list[str]:
    hj = meta.get("tool", {}).get("hf-jobs", {})
    if "timeout" not in hj:
        raise SystemExit("[tool.hf-jobs] must set a timeout")
    cmd = ["hf", "jobs", "uv", "run", "--flavor", hj.get("flavor", "cpu-basic"), "--timeout", hj["timeout"]]
    if hj.get("image"):
        cmd += ["--image", hj["image"]]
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
    a = ap.parse_args(argv)
    job = Path(a.job)
    text = job.read_text()
    meta = read_header(text)
    deps = meta.get("dependencies", [])
    if any("NEOTENY_COMMIT" in d for d in deps):
        if not a.ref:
            raise SystemExit("this job pins neoteny with NEOTENY_COMMIT: pass --ref <pushed commit>")
        text = text.replace("NEOTENY_COMMIT", a.ref)
        tmp = Path(tempfile.mkdtemp(prefix="neoteny-job-")) / job.name
        tmp.write_text(text)
        job = tmp
    cmd = build_command(job, meta, a.ref, extra, a.detach, a.name)
    print(shlex.join(cmd), flush=True)
    if a.dry_run:
        return
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
