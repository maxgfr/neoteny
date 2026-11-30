# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "l40sx1"
# timeout = "45m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""The no-store twin of gate G0t (SPEC §4 M2): human text only, L_closed only, as many human tokens
as the main gestation had at a checkpoint (`--human-tokens-matched`, default its 25% checkpoint).
With `--main-ckpt`, G0t is read: store-off perplexity ratio main / twin ≤ 1.05 and BLiMP within
2 points. Checkpoints every 400 steps and resumes like gestate.py.

    uv run scripts/launch.py jobs/twin.py --ref <commit> -- --run g0 --human-tokens-matched \\
        --main-ckpt /mnt/runs/g0/seed0/ckpt_3200.pt
    # fixture dry run:
    uv run python jobs/twin.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run twin \\
        --size fixture --human-tokens-matched --main-steps 8 --main-n-human 4 --n-human 4 --seq-len 64 --ckpt-every 2 \\
        --warmup 1 --main-ckpt runs/j0/out/gest/seed0/ckpt_2.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neoteny.eval.blimp import blimp_accuracy, load_blimp, sample_pairs
from neoteny.eval.metrics import perplexity
from neoteny.gestation import cli_main, cli_parser
from neoteny.jobsutil import gates_for_job, load_data, load_model_ckpt, write_json


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--main-ckpt", default=None)
    pre.add_argument("--eval-blimp", type=int, default=2000)
    pre.add_argument("--eval-ppl-tokens", type=int, default=65536)
    known, rest = pre.parse_known_args()
    s = cli_main(twin=True, argv=rest)
    if not known.main_ckpt:
        return
    ap = cli_parser()
    for k in ("--main-steps", "--main-n-human", "--match-fraction"):
        ap.add_argument(k)
    ap.add_argument("--human-tokens-matched", action="store_true")
    a = ap.parse_args(rest)
    g = gates_for_job(a.gates, a.gates_sha256)
    data = load_data(a.data, a.tokenizer_name)
    out = Path(a.out_root) / a.run / f"seed{a.seed}"
    twin, _ = load_model_ckpt(sorted(out.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1])
    main_m, ck = load_model_ckpt(known.main_ckpt)
    toks = np.asarray(data.human_tokens("dev"), dtype=np.int64)[: known.eval_ppl_tokens]
    pairs = sample_pairs(load_blimp(Path(a.data) / "blimp" / "blimp.jsonl"), known.eval_blimp, 0)
    r = {}
    for name, m in (("main", main_m), ("twin", twin)):
        r[name] = {"ppl": perplexity(m, toks, m.cfg.context), "blimp": blimp_accuracy(m, data.tok, pairs)["accuracy"]}
    r["main_step"] = ck["step"]
    r["ppl_ratio"] = r["main"]["ppl"] / r["twin"]["ppl"]
    r["blimp_points"] = 100 * (r["twin"]["blimp"] - r["main"]["blimp"])
    r["g0t_pass"] = bool(r["ppl_ratio"] <= g["g0t_ppl_ratio"] and r["blimp_points"] <= g["g0t_blimp_points"])
    r["twin_summary"] = s
    write_json(out / "g0t.json", r)
    print("G0T", json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
