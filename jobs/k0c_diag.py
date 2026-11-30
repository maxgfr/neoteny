# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-basic"
# timeout = "40m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Teacher-forced diagnosis of K0c checkpoints (issue #10) on HF Jobs.

Loads /mnt/k0c/<run>/seed<k>/checkpoint.pt, rebuilds the K0c evaluation set exactly as the gate
did (`build_eval_set`, seed 1234, held-out question frames), and writes per-position read
statistics (neoteny/data/diagnosis.py) to /mnt/k0c/<out>/diagnosis_seed<k>.json and a summary of
all seeds to /mnt/k0c/<out>/diagnosis.json. The gate's EM is recomputed as a check.

    uv run scripts/launch.py jobs/k0c_diag.py --ref <commit> -- --run k0c-v3-swiglu --out diag-v3-swiglu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def build_builder(data: Path, ckpt_args: dict, seed: int):
    from neoteny.data.episodes import EpisodeBuilder, HumanText
    from neoteny.data.memmap import TokenMemmap
    from neoteny.tokenizer import PoucetTokenizer
    from neoteny.world.frames import load_frames
    from neoteny.world.generate import load_world
    from neoteny.world.schema import load_world_schema

    tok = PoucetTokenizer.from_file(data / "tokenizer" / "tokenizer.json")
    world = data / "world"
    schema = load_world_schema(world)
    bank = load_frames(seed=ckpt_args.get("world_seed", 20261130))
    train, canon = load_world(world, "train"), load_world(world, "canon")
    human = HumanText(TokenMemmap(str(data / "memmap" / "human_train.bin")).tokens, tok.encode("\n")[0])
    return EpisodeBuilder(tok, schema, bank, train, canon, human, seq_len=ckpt_args.get("seq_len", 256), seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/data")
    ap.add_argument("--root", default="/mnt/k0c")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval-facts", type=int, default=512)
    args = ap.parse_args()

    import torch

    from neoteny.config import ModelConfig
    from neoteny.data.diagnosis import diagnose_reading
    from neoteny.data.episodes import evaluate_reading
    from neoteny.model import Poucet

    torch.set_num_threads(max(1, torch.get_num_threads()))
    out_dir = Path(args.root) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    allsum = {}
    for seed in args.seeds:
        t0 = time.monotonic()
        ck = torch.load(Path(args.root) / args.run / f"seed{seed}" / "checkpoint.pt", map_location="cpu", weights_only=False)
        # checkpoints written before Amendment 4 have no port kind: they are pointer models
        cfg = ModelConfig(**{"port_kind": "pointer", **ck["cfg"]})
        model = Poucet(cfg)
        model.load_state_dict(ck["model"])
        model.eval()
        builder = build_builder(Path(args.data), ck["args"], seed)
        gate = evaluate_reading(model, builder, n_facts=args.eval_facts, store_size=ck["args"]["store_end"])
        res = diagnose_reading(model, builder, n_facts=args.eval_facts, store_size=ck["args"]["store_end"])
        res["summary"]["gate_em_open"] = gate["em_open"]
        res["summary"]["gate_em_closed"] = gate["em_closed"]
        res["summary"]["step"] = ck["step"]
        if cfg.port_kind == "pointer":
            res["summary"]["scalars"] = {"tau": float(model.port.tau), "lambda": float(model.port.lam), "b0": float(model.port.b0)}
        else:
            xr = model.xread
            res["summary"]["scalars"] = dict(tau_x=float(xr.tau), lambda_x=float(xr.lam), b_x0=float(xr.b0), g_x=float(xr.gate))
        res["summary"]["seconds"] = round(time.monotonic() - t0, 1)
        (out_dir / f"diagnosis_seed{seed}.json").write_text(json.dumps(res, indent=1))
        allsum[f"seed{seed}"] = res["summary"]
        print("SUMMARY", seed, json.dumps(res["summary"]), flush=True)
    (out_dir / "diagnosis.json").write_text(json.dumps(allsum, indent=2))


if __name__ == "__main__":
    main()
