# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
#   "transformers==5.25.1",
# ]
#
# [tool.hf-jobs]
# flavor  = "t4-small"
# timeout = "90m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Issue #5 (docs/PARENT.md; exploratory, outside the pre-registration): the parent's loss on every
event of pilot v2's days, computed once and cached.

For each event (`neoteny.parentgate.event_rows`: the child's decoded string, its UTF-8 bytes and the
decoded text of the child's context window at the event's start), the parent's loss in bits on the
event's tokens after `<|startoftext|>` and the context's tokens (context and event tokenised
apart), and the same with no context. Bits per byte = bits / the event's bytes; per-token losses
are never compared across the two tokenizers (SPEC §2.8).

    uv run scripts/launch.py jobs/parent_stats.py --ref <commit> --mode image -- \\
        --pilot-args /mnt/runs/pilot-v2/seed0/args.json --days 8 --out /mnt/runs/parent
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

MODEL = "LiquidAI/LFM3-1.7B-Base"
REVISION = "52affabf8b04f9e77dda82287582feff984472a0"
LICENSE = "LFM Open License v1.0 (LICENSE of the model repository at the revision)"
TRANSFORMERS = "5.25.1"
NOTE = ("exploratory: issue #5 (docs/PARENT.md), outside the pre-registration; the parent's losses on the events "
        "of pilot v2's days, no parent text generated, nothing trained")


def ensure_transformers() -> None:
    """The image installs neoteny only (scripts/launch.py, image mode): add the pinned transformers."""
    try:
        import transformers

        if transformers.__version__ == TRANSFORMERS:
            return
    except ImportError:
        pass
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--root-user-action=ignore",
                           "--break-system-packages", f"transformers=={TRANSFORMERS}"])


def rows_of(args_path: str, days: int, seed: int) -> list[dict]:
    from neoteny.config import POUCET_30
    from neoteny.jobsutil import load_data
    from neoteny.parentgate import event_rows
    from neoteny.pilot import PilotArgs, day_human_source

    d = json.loads(Path(args_path).read_text())
    for k in ("batch", "suite_sizes", "eval_sizes", "x_suite_sizes", "x_eval_sizes"):
        d[k] = tuple(d[k])
    d.update(seed=seed, procs=1, device="cpu", phase="day")
    a = PilotArgs(**d)
    data = load_data(a.data, a.tokenizer_name)
    events, _, _ = data.stream(a.stream)
    by_day: dict[int, list[dict]] = {}
    for e in events:
        by_day.setdefault(e["day"], []).append(e)
    for k in by_day:
        by_day[k].sort(key=lambda e: e["order"])
    split, starts = day_human_source(a, data, events)
    return event_rows(by_day, data, split, starts, days, POUCET_30.context, POUCET_30.max_span)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-args", default="/mnt/runs/pilot-v2/seed0/args.json")
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--limit", type=int, default=0, help="first N events only (a check)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_of(a.pilot_args, a.days, a.seed)
    if a.limit:
        rows = rows[: a.limit]
    (out / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"events": len(rows), "seconds": round(time.time() - t0, 1)}), flush=True)

    ensure_transformers()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neoteny.jobsutil import env_info, write_json

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True, dtype=dtype).to(dev).eval()
    bos = tok.bos_token_id
    t_load = time.time() - t0

    @torch.no_grad()
    def bits(prefix: list[int], ids: list[int]) -> float:
        """The parent's loss in bits on `ids` after `<|startoftext|>` and `prefix`."""
        if not ids:
            return 0.0
        x = torch.tensor([[bos] + prefix + ids], device=dev)
        logits = model(input_ids=x, use_cache=False, logits_to_keep=len(ids) + 1).logits[0, :-1].float()
        lp = torch.log_softmax(logits, dim=-1)
        gold = torch.tensor(ids, device=dev)
        return float(-lp.gather(1, gold[:, None]).sum()) / math.log(2.0)

    check = " The little dog ran to the park, and the children laughed.\n"
    check_ids = tok(check, add_special_tokens=False).input_ids
    check_bpb = bits([], check_ids) / len(check.encode("utf-8"))
    print(json.dumps({"check_sentence_bpb": check_bpb, "load_seconds": round(t_load, 1)}), flush=True)

    with (out / "stats.jsonl").open("w") as f:
        for i, r in enumerate(rows):
            ev_ids = tok(r["text"], add_special_tokens=False).input_ids
            ctx_ids = tok(r["context"], add_special_tokens=False).input_ids if r["context"] else []
            b_ctx = bits(ctx_ids, ev_ids)
            b_bare = bits([], ev_ids)
            f.write(json.dumps({"day": r["day"], "j": r["j"], "cls": r["cls"], "role": r["role"], "bytes": r["bytes"],
                                "text_sha": r["text_sha"], "context_sha": r["context_sha"], "parent_tokens": len(ev_ids),
                                "context_tokens": len(ctx_ids), "bits_ctx": b_ctx, "bits_bare": b_bare,
                                "bpb_ctx": b_ctx / r["bytes"], "bpb_bare": b_bare / r["bytes"]}) + "\n")
            if i % 500 == 0:
                print(json.dumps({"event": i, "of": len(rows), "bpb_ctx": b_ctx / r["bytes"], "seconds": round(time.time() - t0, 1)}),
                      flush=True)
    write_json(out / "meta.json", {"note": NOTE, "model": MODEL, "revision": REVISION, "license": LICENSE,
                                   "transformers": transformers.__version__, "dtype": a.dtype, "device": dev,
                                   "bos": bos, "events": len(rows), "days": a.days, "seed": a.seed,
                                   "pilot_args": a.pilot_args, "check_sentence": check, "check_sentence_bpb": check_bpb,
                                   "seconds": round(time.time() - t0, 1), "load_seconds": round(t_load, 1), "env": env_info()})
    print(json.dumps({"done": len(rows), "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
