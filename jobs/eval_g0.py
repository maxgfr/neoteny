# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "a10g-small"
# timeout = "30m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Gates of M2 at the gestation checkpoints (SPEC §4): G0 at 25/50/75/100% of the steps, K0b,
G0c, G0k, and the language probes (BLiMP, human perplexity). One result file per checkpoint, so a
relaunched job skips the checkpoints already read.

    uv run scripts/launch.py jobs/eval_g0.py --ref <commit> -- --run g0 --gates-sha256 <sha>   # checkpoints at 25/50/75/100% of gestation.steps
    # fixture dry run:
    uv run python jobs/eval_g0.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run gest \\
        --ckpts 4,8 --store-size 32 --n-facts 16 --blimp 50 --ppl-tokens 2048
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neoteny.eval.blimp import blimp_accuracy, load_blimp, sample_pairs
from neoteny.eval.metrics import perplexity
from neoteny.eval.reading_gates import address_pairs, dev_builder, g0, g0c, g0k, k0b
from neoteny.jobsutil import Timer, device_auto, env_info, gates_for_job, load_data, load_model_ckpt, maybe_kill, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpts", default=None, help="default: 25/50/75/100% of gestation.steps")
    ap.add_argument("--gates", default=None)
    ap.add_argument("--gates-sha256", default=None)
    ap.add_argument("--store-size", type=int, default=2048)
    ap.add_argument("--n-facts", type=int, default=512)
    ap.add_argument("--canon", type=int, default=512)
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--blimp", type=int, default=0, help="BLiMP pairs (0: all)")
    ap.add_argument("--ppl-tokens", type=int, default=262144)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    g = gates_for_job(a.gates, a.gates_sha256)
    dev = device_auto(a.device)
    data = load_data(a.data, a.tokenizer_name)
    run = Path(a.out_root) / a.run / f"seed{a.seed}"
    blimp_all = load_blimp(Path(a.data) / "blimp" / "blimp.jsonl")
    pairs = sample_pairs(blimp_all, a.blimp, 0) if a.blimp else blimp_all
    ppl_toks = np.asarray(data.human_tokens("dev"), dtype=np.int64)[: a.ppl_tokens]
    results = {}
    if a.ckpts is None:
        from neoteny.gestation import gestation_steps

        n = gestation_steps(g, None)
        ckpts = sorted({max(1, int(round(f * n))) for f in (0.25, 0.5, 0.75, 1.0)})
    else:
        ckpts = [int(s) for s in a.ckpts.split(",") if s]
    for step in ckpts:
        dst = run / f"g0_{step}.json"
        if dst.exists():
            results[step] = json.loads(dst.read_text())
            print(f"checkpoint {step}: already read", flush=True)
            continue
        t = Timer()
        model, ck = load_model_ckpt(run / f"ckpt_{step}.pt", dev)
        builder = dev_builder(data, model.cfg.context, seed=a.seed)
        r = {"step": step, "env": env_info(), "gates_sha256": g.sha256, "gates_registered": g.registered}
        r["g0"] = g0(model, builder, a.n_facts, a.store_size)
        r["k0b"] = k0b(model, builder, a.n_facts, a.store_size)
        r["g0c"] = g0c(model, data, a.canon)
        r["g0k"] = g0k(address_pairs(model, builder, a.pairs))
        r["blimp"] = {k: v for k, v in blimp_accuracy(model, data.tok, pairs).items() if k != "right"}
        r["ppl"] = perplexity(model, ppl_toks, model.cfg.context)
        r["pass"] = {
            "G0": bool(r["g0"]["em_open"] >= g["g0_open_em"] and r["g0"]["em_closed"] <= r["g0"]["em_trivial"] + g["g0_closed_margin"]),
            "K0b": bool(r["k0b"]["recall_at_4"] >= g["k0b_recall_at_4"]),
            "G0c": bool(r["g0c"]["canon_closed_em"] >= g["g0c_canon_em"]),
            "G0k": bool(r["g0k"]["auc"] >= g["g0k_auc"]) if r["g0k"]["auc"] == r["g0k"]["auc"] else False,
        }
        r["seconds"] = t()
        write_json(dst, r)
        results[step] = r
        print("G0", json.dumps({k: v for k, v in r.items() if k not in ("env",)}), flush=True)
        maybe_kill("ckpt", step)
    write_json(run / "g0.json", {str(k): v for k, v in results.items()})


if __name__ == "__main__":
    main()
