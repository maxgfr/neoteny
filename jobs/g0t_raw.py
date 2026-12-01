# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "45m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""G0t read again with raw windows (exploratory addendum to M2, docs/M2-addendum-g0t.md; the
registered verdict of G0t is unchanged).

M5a found that every perplexity of the project puts `<|bos|>` before text cut from the middle of a
document, which gestation never showed the base (its human batches are raw windows; `<|bos|>` opens
an episode). The no-store twin of G0t was trained on raw windows only. This job reads, on G0t's
slice (the first `--ppl-tokens` dev tokens) and on the same models, the store-off perplexity in
both conventions (`neoteny.suite.window_nll`: `bos`, as M2 and G0t; `raw`, as gestation's human
batches), and BLiMP on G0t's 2,000 pairs:

- `main1500`: the main run at step 1,500, the checkpoint G0t compared (as many human tokens as the
  twin);
- `base6000`: the canonical base (seed 0, step 6,000);
- `twin902`: the no-store twin (902 steps).

CPU, fp32, the checkpoints as saved (as G0t read them). Output: `<out>/g0t_raw.json`.

    uv run scripts/launch.py jobs/g0t_raw.py --ref <commit> --mode image -- --out /mnt/runs/twin/g0t_raw
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from neoteny.eval.blimp import blimp_accuracy, load_blimp, sample_pairs
from neoteny.jobsutil import env_info, load_data, load_model_ckpt, write_json
from neoteny.suite import window_nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--main", default="/mnt/runs/g0/seed0/ckpt_1500.pt")
    ap.add_argument("--base", default="/mnt/runs/g0/seed0/ckpt_6000.pt")
    ap.add_argument("--twin", default="/mnt/runs/twin/seed0/ckpt_902.pt")
    ap.add_argument("--ppl-tokens", type=int, default=65536, help="G0t's slice: the first dev tokens")
    ap.add_argument("--blimp", type=int, default=2000, help="G0t's BLiMP sample (seed 0)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_grad_enabled(False)
    data = load_data(a.data, a.tokenizer_name)
    toks = np.asarray(data.human_tokens("dev"), dtype=np.int64)[: a.ppl_tokens]
    pairs = sample_pairs(load_blimp(Path(a.data) / "blimp" / "blimp.jsonl"), a.blimp, 0)
    res: dict = {"exploratory": "addendum to M2 (docs/M2-addendum-g0t.md); the registered G0t verdict is unchanged",
                 "env": env_info(), "ppl_tokens": int(len(toks)), "blimp_pairs": len(pairs), "models": {}}
    for name, path in (("main1500", a.main), ("base6000", a.base), ("twin902", a.twin)):
        m, _ = load_model_ckpt(path)
        m = m.float().cpu().eval()
        r: dict = {"path": path}
        for conv in ("bos", "raw"):
            nll, pos, _ = window_nll(m, toks, m.cfg.context, bos=conv == "bos")
            late = nll[pos >= 64]
            r[conv] = {"tokens": int(len(nll)), "ppl": float(math.exp(nll.mean())), "ppl_positions_64_plus": float(math.exp(late.mean()))}
        r["blimp"] = float(blimp_accuracy(m, data.tok, pairs)["accuracy"])
        res["models"][name] = r
        print("MODEL", name, json.dumps({k: r[k] for k in ("bos", "raw", "blimp")}), flush=True)
    M = res["models"]
    for ref in ("main1500", "base6000"):
        res[f"{ref}_over_twin"] = {conv: M[ref][conv]["ppl"] / M["twin902"][conv]["ppl"] for conv in ("bos", "raw")}
        res[f"{ref}_blimp_points_below_twin"] = 100 * (M["twin902"]["blimp"] - M[ref]["blimp"])
    res["seconds"] = time.time() - t0
    write_json(Path(a.out) / "g0t_raw.json", res)
    print("G0T RAW", json.dumps({k: v for k, v in res.items() if k.endswith("twin")}), flush=True)


if __name__ == "__main__":
    main()
