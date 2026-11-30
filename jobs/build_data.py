# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "1h"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Build the data of SPEC §3.2-3.4 on HF Jobs: corpus download, provisional world, tokenizer,
final world, memmaps, fixture tokenizer. Writes everything to /mnt/data and publishes the
tokenizers to the public dataset repo maxgfr/neoteny-world (tokenizer/).

    uv run scripts/launch.py jobs/build_data.py
    # local dry run on a tiny sample:
    uv run python jobs/build_data.py --local-scripts scripts --work /tmp/bd --out /tmp/bd-out --limit-per-source 200 --no-publish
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
DATASET = "maxgfr/neoteny-world"
SCRIPTS = ["gen_world.py", "build_tokenizer.py", "build_memmaps.py"]


def fetch_scripts(ref: str, local: str | None, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        if local:
            shutil.copy(Path(local) / name, dest / name)
        else:
            url = f"https://raw.githubusercontent.com/{REPO}/{ref}/scripts/{name}"
            urllib.request.urlretrieve(url, dest / name)
    return dest


def run(cmd: list[str], cwd: Path, log: list) -> None:
    t0 = time.monotonic()
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)
    log.append({"cmd": " ".join(cmd), "seconds": round(time.monotonic() - t0, 1)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.environ.get("NEOTENY_REF", "main"))
    ap.add_argument("--local-scripts", default=None)
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--out", default="/mnt/data")
    ap.add_argument("--limit-per-source", type=int, default=0)
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--raw-from", default=None, help="reuse an existing data/raw directory (dry runs)")
    args = ap.parse_args()
    t0 = time.monotonic()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    sd = fetch_scripts(args.ref, args.local_scripts, work / "scripts")
    py = sys.executable
    log: list = []
    lim = ["--limit-per-source", str(args.limit_per_source)] if args.limit_per_source else []

    from neoteny.data.corpus import download

    tt = time.monotonic()
    (work / "data").mkdir(exist_ok=True)
    if args.raw_from:
        if not (work / "data/raw").exists():
            (work / "data/raw").symlink_to(Path(args.raw_from).resolve())
    else:
        download(work / "data/raw")
    log.append({"cmd": "download", "seconds": round(time.monotonic() - tt, 1)})
    run([py, str(sd / "gen_world.py"), "--out", "data/world"], work, log)
    run([py, str(sd / "build_tokenizer.py"), "--no-length-check", *lim], work, log)
    run([py, str(sd / "gen_world.py"), "--out", "data/world", "--tokenizer", "data/tokenizer/tokenizer.json"], work, log)
    run([py, str(sd / "build_memmaps.py"), *lim], work, log)
    run([py, str(sd / "build_tokenizer.py"), "--vocab", "512", "--out", "data/tokenizer-fixture", "--human-fraction", "0.05",
         "--world-repeat", "1", "--no-length-check", *lim], work, log)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("tokenizer", "tokenizer-fixture", "world", "memmap"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
        shutil.copytree(work / "data" / sub, out / sub)
    shutil.copy(work / "data/raw/sources.json", out / "sources.json")
    report = {
        "ref": args.ref,
        "seconds": round(time.monotonic() - t0, 1),
        "steps": log,
        "tokenizer": json.loads((work / "data/tokenizer/build.json").read_text()),
        "memmap": {k: v for k, v in json.loads((work / "data/memmap/meta.json").read_text()).items() if k != "sources"},
        "world_manifest": json.loads((work / "data/world/manifest.json").read_text()),
    }
    report["tokenizer"].pop("over_three_tokens", None)
    (out / "build_report.json").write_text(json.dumps(report, indent=2))

    if not args.no_publish:
        from huggingface_hub import HfApi

        api = HfApi()
        for sub in ("tokenizer", "tokenizer-fixture"):
            api.upload_folder(repo_id=DATASET, repo_type="dataset", folder_path=str(work / "data" / sub), path_in_repo=sub,
                              commit_message=f"Add {sub} built by jobs/build_data.py at {args.ref}")
    print(json.dumps({k: report[k] for k in ("ref", "seconds", "steps", "memmap")}, indent=2))


if __name__ == "__main__":
    main()
