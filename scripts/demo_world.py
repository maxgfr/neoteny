"""Build `visitor_world/` of the demo build (issue #24, exploratory) from the GLM 5.3 flash output
of scripts/glm_demo_world.py (its `--export` files) and the M6 visitor probe.

    uv run python scripts/demo_world.py --glm data/demo_world --probe visitor_probe.jsonl --out data/visitor_world

Writes to `--out`:
- `relations.json`, `vocabulary.json`: as GLM wrote them (kin and pet words lowercased, a leading
  "my" removed);
- `frames.jsonl`: the frames kept, with their id and split (neoteny.demo.world.build_frames);
- `frames_dropped.json`: every frame dropped and why (two sentences, a question frame shared by two
  relations, too close to a probe item);
- `eval_dev.jsonl`, `eval_test.jsonl`: the visits of the day-path reading, rendered from dev and
  test frames only (neoteny.demo.world.eval_visits, seed 0);
- `world_stats.json`: counts.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from neoteny.demo.world import VisitorWorld, build_frames, eval_visits

GENDERED = {"he", "she", "him", "his", "her", "hers", "himself", "herself"}


def clean_vocab(vocab: dict[str, list[str]]) -> dict[str, list[str]]:
    out = {}
    for cls, vals in vocab.items():
        seen, keep = set(), []
        for v in vals:
            if cls in ("kin", "animal"):
                v = v.lower()
                for p in ("my ", "our ", "a ", "an ", "the "):
                    if v.startswith(p):
                        v = v[len(p) :]
            if set(v.lower().split()) & GENDERED:  # "her grandmother's necklace": the frames avoid gendered pronouns
                continue
            if v and v.lower() not in seen:
                seen.add(v.lower())
                keep.append(v)
        out[cls] = keep
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glm", required=True, help="folder of scripts/glm_demo_world.py --export")
    ap.add_argument("--probe", required=True, help="visitor_probe/visitor_probe.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-visits", type=int, default=30)
    ap.add_argument("--test-visits", type=int, default=30)
    a = ap.parse_args()
    src, out = Path(a.glm), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rels = json.loads((src / "relations.json").read_text())
    vocab = clean_vocab(json.loads((src / "vocabulary.json").read_text()))
    raw = [json.loads(x) for x in (src / "frames_raw.jsonl").read_text().splitlines() if x.strip()]
    probe = [json.loads(x) for x in Path(a.probe).read_text().splitlines() if x.strip()]
    frames, info = build_frames(raw, probe)
    (out / "relations.json").write_text(json.dumps(rels, indent=1, ensure_ascii=False) + "\n")
    (out / "vocabulary.json").write_text(json.dumps(vocab, indent=1, ensure_ascii=False) + "\n")
    with (out / "frames.jsonl").open("w") as f:
        for fr in frames:
            f.write(json.dumps({"id": fr.id, "relation": fr.relation, "kind": fr.kind, "style": fr.style, "text": fr.text,
                                "split": fr.split}, ensure_ascii=False) + "\n")
    (out / "frames_dropped.json").write_text(json.dumps(info["dropped"], indent=1, ensure_ascii=False) + "\n")
    world = VisitorWorld.load(out)
    stats = {"frames": info["report"], "relations": len(rels), "vocabulary": {k: len(v) for k, v in sorted(vocab.items())},
             "usable_relations": {s: len(world.usable((s,))) for s in ("train", "dev", "test")}}
    for split, n in (("dev", a.dev_visits), ("test", a.test_visits)):
        visits = eval_visits(world, split, n, seed=0)
        with (out / f"eval_{split}.jsonl").open("w") as f:
            for v in visits:
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
        qs = [q for v in visits for q in v["questions"]]
        stats[f"eval_{split}"] = {"visits": len(visits), "lines": sum(len(v["lines"]) for v in visits),
                                  "questions": dict(Counter(q["kind"] for q in qs)),
                                  "styles": dict(Counter(q["style"] for q in qs if q["kind"] != "unknown"))}
    (out / "world_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    for name in ("prompts.jsonl", "raw.jsonl", "stats.json"):
        if (src / name).exists():
            shutil.copyfile(src / name, out / ("glm_" + name))
    shutil.copyfile(src / "frames_raw.jsonl", out / "frames_raw.jsonl")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
