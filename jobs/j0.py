# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-basic"
# timeout = "30m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Gate J0 on HF Jobs: scripts/dry_run_all.sh at the pinned commit, in the job environment (the
package installed from the commit archive, as every job installs it). Copies j0.json and the log
to /mnt/j0/<ref>/.

    uv run scripts/launch.py jobs/j0.py --ref <commit> --detach
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


def main() -> None:
    ref = os.environ.get("NEOTENY_REF", "main")
    work = Path("/tmp/j0")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    with urllib.request.urlopen(f"https://github.com/maxgfr/neoteny/archive/{ref}.zip") as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(work)
    repo = next(p for p in work.iterdir() if p.is_dir())
    env = dict(os.environ, PY=sys.executable)
    rc = subprocess.call(["bash", "scripts/dry_run_all.sh", str(work / "run")], cwd=repo, env=env)
    dst = Path(os.environ.get("J0_OUT", "/mnt/j0")) / ref
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("j0.json", "j0.log"):
        p = work / "run" / "out" / name
        if p.exists():
            shutil.copy(p, dst / name)
            if name == "j0.log":
                print(p.read_text()[-4000:])
    print(f"J0 exit code {rc}; outputs in {dst}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
