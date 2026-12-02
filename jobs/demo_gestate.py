# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "l40sx1"
# timeout = "90m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Continued gestation of the demo build (issue #24): exploratory, outside prereg-v1.

Starts from the weights of the canonical base's checkpoint (Poucet-30 seed 0, step 6,000; same
model and tokenizer) with a fresh optimiser, and trains on the original batch of SPEC §3.5
(human text and world episodes, kept as replay so that G0 and canon EM hold) plus visitor
episodes in the page's format (neoteny.demo.episodes), from the visitor-style world of
`visitor_world/` in the dataset maxgfr/neoteny-world (train frames only). Same losses, plus the
sentinel loss at questions about facts never stated. Checkpoints every `--ckpt-every` steps are
kept; a relaunch resumes from the latest.

    uv run scripts/launch.py jobs/demo_gestate.py --ref <commit> -- --run demo --steps 3000 --world-revision <rev>
    # sanity run (a few minutes):
    uv run scripts/launch.py jobs/demo_gestate.py --ref <commit> --timeout 15m -- --run demo-sanity --steps 150 --ckpt-every 150

`--host NAME` (issue #39, docs/HOST.md) grafts a fresh port on a frozen pretrained host of
neoteny.host instead (data-dependent initialisation of the port, the host's weights frozen; pass
the host data directory as `--tokenizer-name`):

    uv run scripts/launch.py jobs/demo_gestate.py --ref <commit> --mode image --flavor a10g-small -- --run host-smol \
        --host smollm2-135m --tokenizer-name /mnt/runs/host/smollm2-135m/data --n-human 0 --steps 1500 --world-revision <rev>
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
from pathlib import Path

import torch

from neoteny.config import MODEL_CONFIGS
from neoteny.data.episodes import HumanText, LossWeights
from neoteny.demo.episodes import DemoEpisodeBuilder
from neoteny.demo.world import VisitorWorld
from neoteny.gestation import GestationArgs, gestate
from neoteny.jobsutil import device_auto, env_info, gates_for_job, load_data, load_torch, write_json
from neoteny.model import Poucet

WORLD_FILES = ("relations.json", "vocabulary.json", "frames.jsonl")


def fetch_world(dataset: str, revision: str | None, local: str | None) -> Path:
    if local:
        return Path(local)
    from huggingface_hub import hf_hub_download

    paths = [hf_hub_download(dataset, f"visitor_world/{f}", repo_type="dataset", revision=revision) for f in WORLD_FILES]
    return Path(paths[0]).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default="/mnt/runs/g0/seed0/ckpt_6000.pt", help="checkpoint of the canonical base")
    ap.add_argument("--host", default=None, help="a pretrained host of neoteny.host (issue #39): its port trains, its weights stay frozen")
    ap.add_argument("--n-reader", type=int, default=None, help="with --host: the port reads hidden_states[n_reader] (default: the host's)")
    ap.add_argument("--dataset", default="maxgfr/neoteny-world")
    ap.add_argument("--world-revision", default=None)
    ap.add_argument("--world-dir", default=None, help="a local visitor_world/ instead of the dataset's")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--n-human", type=int, default=58)
    ap.add_argument("--n-episode", type=int, default=67)
    ap.add_argument("--n-visitor", type=int, default=67)
    ap.add_argument("--store", type=int, default=512)
    ap.add_argument("--visitor-store", type=int, default=256)
    ap.add_argument("--visitor-seqs-per-group", type=int, default=15)
    ap.add_argument("--visitor-facts", type=int, default=96)
    ap.add_argument("--unknown-weight", type=float, default=0.5)
    ap.add_argument("--force-frac", type=float, default=0.15, help="gold forcing decays from 1 to 0 over this fraction of steps")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr-peak", type=float, default=2e-4)
    ap.add_argument("--lr-final", type=float, default=2e-5)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--prefetch", default="auto")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    g = gates_for_job(None, "unregistered")  # exploratory: outside the pre-registration
    dev = device_auto(a.device)
    data = load_data(a.data, a.tokenizer_name)
    world = VisitorWorld.load(fetch_world(a.dataset, a.world_revision, a.world_dir))
    steps = a.steps
    keep = tuple(k / steps for k in range(a.ckpt_every, steps, a.ckpt_every)) + (1.0,)
    ga = GestationArgs(steps=steps, seed=a.seed, n_human=a.n_human, n_episode=a.n_episode, store_start=a.store,
                       store_end=a.store, curriculum_frac=a.force_frac, warmup=a.warmup, lr_peak=a.lr_peak,
                       lr_final=a.lr_final, weight_decay=g["weight_decay"], betas=tuple(g["adam_betas"]),
                       grad_clip=g["grad_clip"], ckpt_every=a.ckpt_every, bf16=True, max_minutes=a.max_minutes,
                       keep_fractions=keep, prefetch=a.prefetch)
    human = HumanText(data.human_tokens("train"), data.newline)
    builder = DemoEpisodeBuilder(data.tok, data.schema, data.bank, data.world("train"), data.world("canon"), human,
                                 seq_len=256, seed=a.seed, world=world, n_visitor=a.n_visitor, visitor_store=a.visitor_store,
                                 visitor_seqs_per_group=a.visitor_seqs_per_group, visitor_facts=a.visitor_facts)
    if a.host:
        from neoteny.host import host_model

        torch.manual_seed(a.seed)
        model = host_model(a.host, a.n_reader)
        if model.cfg.vocab != data.tok.vocab_size:
            raise SystemExit(f"--tokenizer-name holds {data.tok.vocab_size} tokens, the host {model.cfg.vocab}")
        ck = {"model": None, "step": None}
        init = model.cfg.host
    else:
        ck = load_torch(a.init)
        cfg = MODEL_CONFIGS["poucet-30"]
        if ck.get("cfg"):
            from neoteny.config import ModelConfig

            cfg = ModelConfig(**ck["cfg"])
        model = Poucet(cfg)
        init = a.init
    out = Path(a.out_root) / a.run / f"seed{a.seed}"
    info = {**env_info(), "exploratory": True, "prereg": f"outside prereg-v1 (issue {'#39' if a.host else '#24'})", "init": init,
            "init_step": ck.get("step"), "world_revision": a.world_revision, "args": vars(a),
            "relations": len(world.relations), "frames": len(world.frames),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    write_json(out / "job.json", info)
    print(json.dumps(info), flush=True)
    s = gestate(model, data, ga, out, dev, resume=True, builder=builder, init_state=ck["model"],
                loss_weights=LossWeights(unk=a.unknown_weight))
    print("RESULT", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
