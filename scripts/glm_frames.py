"""Task T1: surface frames for every relation, from GLM 5.3 flash (SPEC §3.3).

Reads neoteny/world/assets/relations.json (T0), writes the cache to data/glm/t1.jsonl and the
validated, de-duplicated frames to neoteny/world/assets/frames.json.

    uv run python scripts/glm_frames.py --concurrency 2
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from neoteny.glm.client import GLMClient
from neoteny.glm.tasks import t1_jobs
from neoteny.glm.validate import FRAME_KINDS, normalise_frame

ASSETS = Path(__file__).resolve().parent.parent / "neoteny" / "world" / "assets"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/glm/t1.jsonl")
    ap.add_argument("--concurrency", type=int, default=2)  # each call is a full CLI process (see neoteny/glm/client.py)
    ap.add_argument("--assets", default=str(ASSETS))
    ap.add_argument("--limit", type=int, default=0, help="only the first N calls (dry run)")
    args = ap.parse_args()

    assets = Path(args.assets)
    relations = json.loads((assets / "relations.json").read_text())["relations"]
    jobs = t1_jobs(relations)
    if args.limit:
        jobs = jobs[: args.limit]
    client = GLMClient(args.cache, concurrency=args.concurrency)
    t0 = time.monotonic()
    res = client.run_many(jobs)
    failed = sorted(k for k, r in res.items() if not r.ok)

    frames: dict[str, dict[str, list[str]]] = {r["id"]: {k: [] for k in FRAME_KINDS} for r in relations}
    seen: dict[str, set] = defaultdict(set)
    n_kept = n_dropped = n_dup = 0
    for key in sorted(res):
        r = res[key]
        if not r.ok:
            continue
        _, rid, kind, _ = key.split(":")
        n_dropped += len(r.value["dropped"])
        for f in r.value["frames"]:
            norm = normalise_frame(f)
            if norm in seen[rid]:  # de-duplicate across calls and kinds of the same relation
                n_dup += 1
                continue
            seen[rid].add(norm)
            frames[rid][kind].append(f)
            n_kept += 1

    if not args.limit:
        (assets / "frames.json").write_text(json.dumps(frames, indent=1) + "\n")
    stats = client.stats()
    stats.update(
        task="T1",
        model=client.model,
        wall_seconds=round(time.monotonic() - t0, 1),
        failed_prompts=failed,
        frames_kept=n_kept,
        frames_dropped_invalid=n_dropped,
        frames_dropped_duplicate=n_dup,
        frame_reject_rate=round((n_dropped + n_dup) / max(1, n_kept + n_dropped + n_dup), 4),
    )
    if not args.limit:
        prov_path = assets / "glm_provenance.json"
        prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
        prov["T1"] = stats
        prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    counts = {k: sum(len(frames[r][k]) for r in frames) for k in FRAME_KINDS}
    print("frames per kind:", counts)
    low = {r: {k: len(v) for k, v in fr.items()} for r, fr in frames.items() if min(len(v) for v in fr.values()) < 5}
    if low:
        print("relations with fewer than 5 frames of some kind:", low)


if __name__ == "__main__":
    main()
