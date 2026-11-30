"""Task T2: one natural paraphrase (statement + question + answer) per dev or test fact, from
GLM 5.3 flash (SPEC §3.3). Fills the `paraphrase` slot of the view pool.

    uv run python scripts/glm_paraphrases.py --world data/world --stream dev --concurrency 8

Facts covered: the items of the stream that assert a fact (RET, ONE, REV, LIE1, LIEREP), with
the value the item asserts. Writes data/glm/t2_<stream>.jsonl (cache) and
data/world/<stream>_views.jsonl updated in place (a .bak copy is kept).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from neoteny.glm.client import GLMClient
from neoteny.glm.tasks import t2_jobs
from neoteny.world.frames import load_frames, render
from neoteny.world.generate import load_world

CLASSES = ("RET", "ONE", "REV", "LIE1", "LIEREP")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="data/world")
    ap.add_argument("--stream", default="dev", choices=["dev", "test"])
    ap.add_argument("--world-seed", type=int, default=20261130)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    wdir = Path(args.world)
    world = load_world(wdir, args.stream)
    bank = load_frames(seed=args.world_seed)
    items = [json.loads(line) for line in (wdir / f"{args.stream}_items.jsonl").open()]
    facts = []
    for it in items:
        if it["cls"] not in CLASSES:
            continue
        f = world.fact_by_id[it["fact"]]
        canon = next(r for r in bank.frames if r.relation == f.relation and r.kind == "statement" and r.split == "train")
        facts.append({"id": it["id"], "sentence": render(canon.text, f.entity_name, it["value"]), "entity": f.entity_name, "value": it["value"]})
    if args.limit:
        facts = facts[: args.limit]
    client = GLMClient(f"data/glm/t2_{args.stream}.jsonl", concurrency=args.concurrency)
    t0 = time.monotonic()
    res = client.run_many(t2_jobs(facts))
    para = {k.split(":", 1)[1]: r.value for k, r in res.items() if r.ok}
    vpath = wdir / f"{args.stream}_views.jsonl"
    shutil.copy(vpath, vpath.with_suffix(".jsonl.bak"))
    rows = [json.loads(line) for line in vpath.open()]
    for r in rows:
        if r["item"] in para:
            r["paraphrase"] = para[r["item"]]
    with vpath.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = client.stats()
    stats.update(task="T2", stream=args.stream, facts=len(facts), filled=len(para), wall_seconds=round(time.monotonic() - t0, 1))
    (Path("data/glm") / f"t2_{args.stream}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
