"""Measure the usable concurrency of GLM 5.3 flash (SPEC §3.3).

Sends `--calls` trivial calls at each concurrency level and records wall-clock, throughput and
failures. Results are appended to data/glm/ratelimit.json. Calls are not cached.

    uv run python scripts/glm_ratelimit.py --levels 4 8 [16]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neoteny.glm.client import GLMClient, extract_json


def probe(client: GLMClient, i: int, level: int) -> dict:
    prompt = f'Reply with exactly this JSON object and nothing else: {{"probe": {i}, "level": {level}}}'
    t0 = time.monotonic()
    try:
        raw, _ = client.call_raw(prompt)
        obj = extract_json(raw)
        ok = obj.get("probe") == i
        err = None if ok else f"unexpected reply {raw[:80]!r}"
    except Exception as e:  # noqa: BLE001
        ok, err = False, f"{type(e).__name__}: {e}"[:300]
    return {"i": i, "ok": ok, "seconds": time.monotonic() - t0, "error": err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--out", default="data/glm/ratelimit.json")
    args = ap.parse_args()

    client = GLMClient(cache_path=Path(args.out).with_suffix(".unused.jsonl"))
    report = []
    for level in args.levels:
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=level) as pool:
            rows = list(pool.map(lambda i: probe(client, i, level), range(args.calls)))
        wall = time.monotonic() - t0
        n_ok = sum(r["ok"] for r in rows)
        lat = sorted(r["seconds"] for r in rows)
        entry = {
            "concurrency": level,
            "calls": args.calls,
            "ok": n_ok,
            "wall_seconds": round(wall, 1),
            "calls_per_minute": round(60 * n_ok / wall, 2),
            "latency_median": round(lat[len(lat) // 2], 2),
            "latency_max": round(lat[-1], 2),
            "errors": [r["error"] for r in rows if r["error"]][:5],
        }
        print(json.dumps(entry), flush=True)
        report.append(entry)

    usable = [e for e in report if e["ok"] == e["calls"]]
    best = max(usable, key=lambda e: e["calls_per_minute"]) if usable else None
    out = {
        "ts": time.time(),
        "levels": report,
        "usable_concurrency": best["concurrency"] if best else 1,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    hist = json.loads(p.read_text()) if p.exists() else []
    hist.append(out)
    p.write_text(json.dumps(hist, indent=2))
    print("usable concurrency:", out["usable_concurrency"])


if __name__ == "__main__":
    main()
