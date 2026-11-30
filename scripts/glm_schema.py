"""Task T0: relation schema and closed-class word lists from GLM 5.3 flash (SPEC §3.3).

Writes the cache to data/glm/t0.jsonl and the validated artefacts to
neoteny/world/assets/{relations.json,classes.json}, plus a provenance record.

    uv run python scripts/glm_schema.py --concurrency 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from neoteny.glm.client import GLMClient
from neoteny.glm.tasks import CLASS_SPECS, RELATIONS_PER_TYPE, t0_jobs
from neoteny.glm.validate import ENTITY_TYPES

ASSETS = Path(__file__).resolve().parent.parent / "neoteny" / "world" / "assets"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/glm/t0.jsonl")
    ap.add_argument("--concurrency", type=int, default=2)  # each call is a full CLI process (see neoteny/glm/client.py)
    ap.add_argument("--assets", default=str(ASSETS))
    args = ap.parse_args()

    client = GLMClient(args.cache, concurrency=args.concurrency)
    t0 = time.monotonic()
    res = client.run_many(t0_jobs())
    failed = [k for k, r in res.items() if not r.ok]
    if failed:
        raise SystemExit(f"T0 failed for {failed}; rerun to retry (cache keeps accepted replies)")

    relations = []
    for et in ENTITY_TYPES:
        rels = res[f"relations:{et}"].value["relations"][:RELATIONS_PER_TYPE]
        relations.extend(rels)
    ids = [r["id"] for r in relations]
    assert len(set(ids)) == len(ids) == 8 * RELATIONS_PER_TYPE, ids

    classes = {}
    for cls, (_, keep, _) in CLASS_SPECS.items():
        classes[cls] = res[f"class:{cls}"].value["words"][:keep]

    out = Path(args.assets)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relations.json").write_text(json.dumps({"relations": relations}, indent=2) + "\n")
    (out / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
    stats = client.stats()
    stats["task"] = "T0"
    stats["model"] = client.model
    stats["wall_seconds"] = round(time.monotonic() - t0, 1)
    stats["dropped_relations"] = sum(len(r.value.get("dropped", [])) for k, r in res.items() if k.startswith("relations:"))
    stats["dropped_words"] = sum(len(r.value.get("dropped", [])) for k, r in res.items() if k.startswith("class:"))
    prov_path = out / "glm_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov["T0"] = stats
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    from collections import Counter

    print("value types:", Counter(r["value_type"] for r in relations))


if __name__ == "__main__":
    main()
