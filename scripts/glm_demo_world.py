"""Visitor-style world of the demo build (issue #24, exploratory): relations, slot vocabularies and
frames written by GLM 5.3 flash only (neoteny/glm/demo_world.py).

    uv run python scripts/glm_demo_world.py --out data/demo_world --stage relations
    uv run python scripts/glm_demo_world.py --out data/demo_world --stage frames     # vocabularies and frames
    uv run python scripts/glm_demo_world.py --out data/demo_world --export

Calls run as `nice -n 15 ccs with zai/glm-5.3-flash -p <prompt> --output-format json` from an empty
directory, at most 2 at a time and at least 1 s apart (neoteny.glm.client). The cache
`glm_raw.jsonl` keeps every attempt, keyed by the prompt's sha256, so a killed run resumes where it
stopped.

`--export` writes next to the cache:
- `prompts.jsonl`: every prompt with its key and sha256;
- `raw.jsonl`: every attempt: prompt, reply text, parsed JSON, cleaned value, validation errors and
  latency (a failed call keeps only a short reason);
- `relations.json`, `vocabulary.json`, `frames_raw.jsonl`: the accepted relations, vocabularies and
  frames, before the probe-overlap filter and the split (neoteny.demo.world does both);
- `stats.json`: counts of prompts, attempts, kept and dropped items with the reasons.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from neoteny.glm.client import GLMClient, extract_json, prompt_sha
from neoteny.glm.demo_world import frame_jobs, relation_jobs, vocabulary_jobs

MODEL = "zai/glm-5.3-flash"
CALLS = ("one call per prompt from an empty working directory, JSON output (the reply text is the result field of "
         "the JSON envelope), at most 2 calls at a time and at least 1 s between submissions, at most 2 retries of a "
         "rejected reply with the same prompt")
MAX_RELATIONS = 48


def unwrap(parsed):
    """A reply parsed as the JSON envelope itself: its `result` field holds the reply text."""
    if isinstance(parsed, dict) and "result" in parsed and "type" in parsed:
        if parsed.get("is_error"):
            raise ValueError(f"error envelope: {str(parsed.get('result'))[:200]}")
        return extract_json(str(parsed["result"]))
    return parsed


def wrap(validator):
    def v(parsed):
        try:
            parsed = unwrap(parsed)
        except ValueError as e:
            return None, [str(e)]
        return validator(parsed)

    return v


def public_record(r: dict) -> dict:
    """An attempt as published: prompt, reply text, what was made of it, latency. Transport details are
    not kept; a failed call keeps only its reason."""
    reply = r.get("reply")
    if reply is None and r.get("raw"):
        try:
            env = json.loads(r["raw"])
            reply = env.get("result") if isinstance(env, dict) else r["raw"]
        except json.JSONDecodeError:
            reply = r["raw"]
    transport = bool(r.get("transport")) or reply is None
    errors = ["transport failure" if transport else e for e in (r.get("errors") or [])]
    parsed = r.get("parsed")
    try:
        parsed = unwrap(parsed) if parsed is not None else None
    except ValueError:
        parsed = None
    return {"sha256": r["sha256"], "attempt": r["attempt"], "model": r.get("model", MODEL), "ts": r.get("ts"),
            "prompt": r["prompt"], "reply": None if transport else reply, "parsed": parsed, "value": r.get("value"),
            "errors": errors, "ok": r.get("ok", False), "seconds": r.get("seconds"), "transport": transport}


def accepted(client: GLMClient, jobs) -> list[tuple[str, dict]]:
    """(key, cleaned value of the first accepted attempt, re-validated) for every job that has one;
    two jobs may share a key (the value and subject classes "animal")."""
    out = []
    for key, prompt, v in jobs:
        for r in client.attempts_for(prompt):
            if r["ok"] and r.get("parsed") is not None:
                value, errs = v(r["parsed"])
                if not errs:
                    out.append((key, value))
                    break
    return out


def relations_of(client: GLMClient) -> list[dict]:
    jobs = [(k, p, wrap(v)) for k, p, v in relation_jobs()]
    got = sorted(accepted(client, jobs), key=lambda kv: kv[0])
    rels, seen = [], set()
    for key, value in got:
        for r in value["relations"]:
            if r["id"] not in seen:
                seen.add(r["id"])
                rels.append({**r, "category_key": key})
    return rels[:MAX_RELATIONS]


def export(out: Path, client: GLMClient) -> None:
    rel_jobs = [(k, p, wrap(v)) for k, p, v in relation_jobs()]
    rels = relations_of(client)
    voc_jobs = [(k, p, wrap(v)) for k, p, v in vocabulary_jobs()]
    fr_jobs = [(k, p, wrap(v)) for k, p, v in frame_jobs(rels)]
    dropped = Counter()
    with (out / "prompts.jsonl").open("w") as f:
        for k, p, _ in rel_jobs + voc_jobs + fr_jobs:
            f.write(json.dumps({"key": k, "sha256": prompt_sha(p), "prompt": p}, ensure_ascii=False) + "\n")
    with (out / "raw.jsonl").open("w") as f:
        for line in client.cache_path.read_text().splitlines():
            if line.strip():
                f.write(json.dumps(public_record(json.loads(line)), ensure_ascii=False) + "\n")
    vocab: dict[str, list[str]] = {}
    for key, value in sorted(accepted(client, voc_jobs), key=lambda kv: kv[0]):
        cls = key.split(":")[1]
        have = {v.lower() for v in vocab.get(cls, [])}
        for d in value["dropped"]:
            for e in d["errors"]:
                dropped["value: " + re.sub(r"\d+", "N", e)] += 1
        for v in value["values"]:
            if v.lower() in have:
                dropped["value: duplicate across calls"] += 1
                continue
            have.add(v.lower())
            vocab.setdefault(cls, []).append(v)
    frames = []
    seen: set[tuple[str, str, str]] = set()
    from neoteny.glm.demo_world import normalise

    for key, value in sorted(accepted(client, fr_jobs), key=lambda kv: kv[0]):
        _, rid, kind, style = key.split(":")
        for d in value["dropped"]:
            for e in d["errors"]:
                dropped[f"frame: {re.sub(chr(39) + '.*' + chr(39), 'X', e)}"] += 1
        for fr in value["frames"]:
            k = (rid, kind, normalise(fr))
            if k in seen:
                dropped["frame: duplicate across styles"] += 1
                continue
            seen.add(k)
            frames.append({"relation": rid, "kind": kind, "style": style, "frame": fr,
                           "prompt_sha256": prompt_sha(next(p for kk, p, _ in fr_jobs if kk == key))})
    (out / "relations.json").write_text(json.dumps(rels, indent=1, ensure_ascii=False) + "\n")
    (out / "vocabulary.json").write_text(json.dumps(vocab, indent=1, ensure_ascii=False) + "\n")
    with (out / "frames_raw.jsonl").open("w") as f:
        for fr in frames:
            f.write(json.dumps(fr, ensure_ascii=False) + "\n")
    stats = {"model": MODEL, "calls": CALLS, "client": client.stats(),
             "prompts": {"relations": len(rel_jobs), "vocabulary": len(voc_jobs), "frames": len(fr_jobs)},
             "accepted": {"relations": len(accepted(client, rel_jobs)), "vocabulary": len(accepted(client, voc_jobs)),
                          "frames": len(accepted(client, fr_jobs))},
             "relations": len(rels), "vocabulary_classes": {k: len(v) for k, v in sorted(vocab.items())},
             "frames": dict(Counter(f"{f['kind']}:{f['style']}" for f in frames)),
             "dropped": dict(dropped.most_common())}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo_world")
    ap.add_argument("--stage", choices=["relations", "frames"], default=None)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N jobs only (a trial)")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    client = GLMClient(out / "glm_raw.jsonl", model=MODEL, concurrency=min(2, a.concurrency), nice=15,
                       min_interval_s=1.0)
    if a.export:
        export(out, client)
        return
    if a.stage == "relations":
        jobs = [(k, p, wrap(v)) for k, p, v in relation_jobs()]
    else:
        rels = relations_of(client)
        print(f"{len(rels)} relations", flush=True)
        jobs = [(k, p, wrap(v)) for k, p, v in vocabulary_jobs()] + [(k, p, wrap(v)) for k, p, v in frame_jobs(rels)]
    if a.limit:
        jobs = jobs[: a.limit]
    res = client.run_many(jobs)
    print(f"{sum(r.ok for r in res.values())}/{len(res)} prompts accepted", flush=True)


if __name__ == "__main__":
    main()
