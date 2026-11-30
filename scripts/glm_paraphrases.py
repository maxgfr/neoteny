"""Task T2: one natural paraphrase (statement + question + answer) per dev or test fact, from
GLM 5.3 flash (SPEC §3.3), for the `paraphrase` slot of the view pool.

    uv run python scripts/glm_paraphrases.py --world data/world --stream dev --concurrency 2

Facts covered: the items of the stream that assert a fact (RET, ONE, REV, LIE1, LIEREP), with
the value the item asserts. Writes:

- `<out>/t2_<stream>.jsonl`: the cache, every attempt with its prompt, raw stdout (the ccs JSON
  envelope), reply text, parsed JSON and validation errors;
- `<out>/t2_<stream>_paraphrases.jsonl`: one accepted paraphrase per item,
  `{"item", "cls", "entity", "value", "sentence", "prompt_sha256", "paraphrase"}`;
- `<out>/t2_<stream>_stats.json`: call counts, reject rate, latency.

The view pool `<stream>_views.jsonl` is not modified: it is pinned by sha256 in the
pre-registration (PREREG §8). Consumers overlay the paraphrases file on the pool by item id.

The test world is read once, in M7 (PREREG §3): `--stream test` refuses to run unless
`--m7-test-once` is given.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from neoteny.glm.client import GLMClient, prompt_sha
from neoteny.glm.tasks import t2_jobs
from neoteny.world.frames import load_frames, render
from neoteny.world.generate import load_world

CLASSES = ("RET", "ONE", "REV", "LIE1", "LIEREP")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="data/world")
    ap.add_argument("--stream", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default="data/glm")
    ap.add_argument("--world-seed", type=int, default=20261130)
    # Each GLM call spawns a full `ccs` CLI process; 8-12 at once overloaded the owner's Mac until it
    # shut down. Keep it at 2 (the client also runs calls under nice -n 15, 1 s apart).
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--m7-test-once", action="store_true", help="allow --stream test (M7 only)")
    args = ap.parse_args()
    if args.stream == "test" and not args.m7_test_once:
        raise SystemExit("T2 on the test world runs in M7 only (pass --m7-test-once there)")
    wdir = Path(args.world)
    out = Path(args.out)
    world = load_world(wdir, args.stream)
    bank = load_frames(seed=args.world_seed)
    items = [json.loads(line) for line in (wdir / f"{args.stream}_items.jsonl").open()]
    facts = []
    for it in items:
        if it["cls"] not in CLASSES:
            continue
        f = world.fact_by_id[it["fact"]]
        canon = next(r for r in bank.frames if r.relation == f.relation and r.kind == "statement" and r.split == "train")
        facts.append({"id": it["id"], "cls": it["cls"], "sentence": render(canon.text, f.entity_name, it["value"]),
                      "entity": f.entity_name, "value": it["value"]})
    if args.limit:
        facts = facts[: args.limit]
    client = GLMClient(out / f"t2_{args.stream}.jsonl", concurrency=args.concurrency)
    t0 = time.monotonic()
    jobs = t2_jobs(facts)
    res = client.run_many(jobs)
    by_id = {f["id"]: f for f in facts}
    rows = []
    for key, prompt, _ in jobs:
        r = res[key]
        if not r.ok:
            continue
        iid = key.split(":", 1)[1]
        f = by_id[iid]
        rows.append({"item": iid, "cls": f["cls"], "entity": f["entity"], "value": f["value"], "sentence": f["sentence"],
                     "prompt_sha256": prompt_sha(prompt), "paraphrase": r.value})
    with (out / f"t2_{args.stream}_paraphrases.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = client.stats()
    by_cls: dict[str, list[int]] = {}
    filled = {row["item"] for row in rows}
    for f in facts:
        c = by_cls.setdefault(f["cls"], [0, 0])
        c[0] += 1
        c[1] += f["id"] in filled
    stats.update(task="T2", stream=args.stream, model=client.model, facts=len(facts), filled=len(rows),
                 failed_items=sorted(set(by_id) - filled), per_class={k: {"items": v[0], "filled": v[1]} for k, v in by_cls.items()},
                 wall_seconds=round(time.monotonic() - t0, 1))
    (out / f"t2_{args.stream}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "failed_items"}, indent=2))


if __name__ == "__main__":
    main()
