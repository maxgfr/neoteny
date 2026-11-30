"""Minimal gestation (SPEC §3.5) for the M0 gates K0g and K0c, on CUDA (HF Jobs, via jobs/k0c.py),
or on MPS / CPU for fixture-size dry runs.

    uv run python scripts/train_local.py --size poucet-7 --steps 2000 --seed 0 --device mps \
        --store-start 16 --store-end 64 --out runs/k0c-s0

fp32 everywhere (no autocast; a T4 has no bf16; no torch.compile). The port is initialised from the data on
the first batch, on CPU. Writes metrics.jsonl, k0g.json, eval.json and a final checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from neoteny.config import MODEL_CONFIGS, load_gates
from neoteny.data.episodes import EpisodeBuilder, HumanText, LossWeights, curriculum, evaluate_reading, gestation_losses, lr_at
from neoteny.data.memmap import TokenMemmap
from neoteny.model import Poucet
from neoteny.tokenizer import PoucetTokenizer
from neoteny.world.frames import load_frames
from neoteny.world.generate import load_world
from neoteny.world.schema import load_world_schema


def human_source(args, tok: PoucetTokenizer) -> HumanText:
    nl = tok.encode("\n")[0]
    if args.human_memmap and Path(args.human_memmap).exists():
        return HumanText(TokenMemmap(args.human_memmap).tokens, nl)
    # small in-memory sample of the human corpus, tokenised with this tokenizer (fixture runs)
    from neoteny.data.corpus import doc_split, iter_documents

    ids: list[int] = []
    for _, doc in iter_documents(args.raw, limit_per_source=args.human_docs):
        if doc_split(doc) == "train":
            ids += tok.encode(doc) + [1]
    return HumanText(np.asarray(ids, dtype=np.uint16), nl)


def build(args):
    tok = PoucetTokenizer.from_file(args.tokenizer)
    cfg = MODEL_CONFIGS[args.size]
    if args.port:
        cfg = dataclasses.replace(cfg, port_kind=args.port)
    assert tok.vocab_size == cfg.vocab, (tok.vocab_size, cfg.vocab)
    schema = load_world_schema(args.world, args.assets) if args.assets else load_world_schema(args.world)
    bank = load_frames(args.assets, seed=args.world_seed) if args.assets else load_frames(seed=args.world_seed)
    train, canon = load_world(args.world, "train"), load_world(args.world, "canon")
    human = human_source(args, tok)
    builder = EpisodeBuilder(tok, schema, bank, train, canon, human, seq_len=args.seq_len, seed=args.seed)
    return tok, cfg, builder


def rel_grad(p: torch.Tensor) -> float:
    if p.grad is None:
        return 0.0
    return float(p.grad.norm() / p.detach().norm().clamp(min=1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="poucet-7")
    ap.add_argument("--port", default=None, choices=["xattn", "pointer"],
                    help="port kind (Amendments 4, 5); default: the model config's (pointer)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
    )
    ap.add_argument("--n-human", type=int, default=12)
    ap.add_argument("--n-episode", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--store-start", type=int, default=16)
    ap.add_argument("--store-end", type=int, default=64)
    ap.add_argument("--curriculum-frac", type=float, default=0.3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--world", default="data/world")
    ap.add_argument("--world-seed", type=int, default=20261130)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--human-memmap", default="data/memmap/human_train.bin")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--human-docs", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-facts", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--k0g-steps", type=int, default=200)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (and evaluate) after this wall-clock")
    ap.add_argument("--out", default="runs/local")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    gates = load_gates()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tok, cfg, builder = build(args)
    model = Poucet(cfg)

    # data-dependent port initialisation on the first batch, on CPU (SPEC §3.5)
    size0, force0, sib0 = curriculum(0, args.steps, args.store_start, args.store_end, args.curriculum_frac)
    first = builder.make_batch(args.n_human, args.n_episode, size0, force0, sib0)
    with torch.no_grad():
        ids = torch.cat([first["human"][:, :-1], first["ep_ids"][:, :-1]], 0)
        rho = model.port.states(model.backbone(ids, reader_only=True)["h_reader"])
        from neoteny.port import pooled

        c = pooled(rho, cfg.pool_window).reshape(-1, cfg.d)
        init_info = model.port.data_init(c, seed=args.seed)
    model.to(args.device)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    g = {k: gates[k] for k in ("lr_peak", "lr_final", "weight_decay", "adam_betas", "grad_clip")}
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": g["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=g["lr_peak"], betas=tuple(g["adam_betas"]),
    )
    w = LossWeights(gates["loss_addr_weight"], gates["loss_read_weight"], gates["infonce_temperature"])
    k0g = []
    log = open(out / "metrics.jsonl", "w")
    evals = []
    t0 = time.monotonic()
    batch = first
    step = 0
    for step in range(args.steps):
        size, force_p, sib = curriculum(step, args.steps, args.store_start, args.store_end, args.curriculum_frac)
        if step > 0:
            batch = builder.make_batch(args.n_human, args.n_episode, size, force_p, sib)
        lr = lr_at(step, args.steps, g["lr_peak"], g["lr_final"], args.warmup)
        for grp in opt.param_groups:
            grp["lr"] = lr
        res = gestation_losses(model, batch, w)
        opt.zero_grad(set_to_none=True)
        res["loss"].backward()
        if step < args.k0g_steps:
            port = model.port
            if cfg.port_kind == "pointer":
                rec = {"W_q": rel_grad(port.q.weight), "W_k": rel_grad(port.k.weight), "b_0": rel_grad(port.b0)}
            else:  # Amendment 4: the cross-attention read
                xr = model.xread
                rec = {"W_x": rel_grad(xr.q.weight), "W_dkv": rel_grad(xr.dkv.weight), "W_uk": rel_grad(xr.uk),
                       "W_uv": rel_grad(xr.uv), "W_o": rel_grad(xr.o.weight), "b_x0": rel_grad(xr.b0), "g_x": rel_grad(xr.gate)}
            k0g.append({"step": step + 1, "W_a": rel_grad(port.addr.weight), **rec})
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), g["grad_clip"])
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            rec = {k: float(v.detach()) for k, v in res.items()}
            rec.update(step=step, lr=lr, store=size, force=force_p, grad_norm=float(gn),
                       **({"tau": float(model.port.tau), "lam": float(model.port.lam), "b0": float(model.port.b0)}
                          if cfg.port_kind == "pointer" else {}),
                       **({"tau_x": float(model.xread.tau), "lam_x": float(model.xread.lam), "b_x0": float(model.xread.b0),
                           "g_x": float(model.xread.gate)} if cfg.port_kind == "xattn" else {}),
                       seconds=round(time.monotonic() - t0, 1))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        stop = args.max_minutes and (time.monotonic() - t0) > 60 * args.max_minutes
        if (args.eval_every and (step + 1) % args.eval_every == 0) or step == args.steps - 1 or stop:
            ev = evaluate_reading(model, builder, n_facts=args.eval_facts, store_size=args.store_end)
            # diagnostic only: the same held-out facts asked with train question frames
            diag = evaluate_reading(model, builder, n_facts=args.eval_facts, store_size=args.store_end, frames="train")
            ev.update(step=step + 1, seconds=round(time.monotonic() - t0, 1),
                      em_open_train_frames=diag["em_open"], em_closed_train_frames=diag["em_closed"])
            evals.append(ev)
            print("EVAL", json.dumps({k: v for k, v in ev.items() if k != "examples"}), flush=True)
            (out / "eval.json").write_text(json.dumps(evals, indent=2))
        if stop:
            break

    (out / "k0g.json").write_text(json.dumps({"init": init_info, "trace": k0g}, indent=1))
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step + 1, "args": vars(args)}, out / "checkpoint.pt")
    summary = {"steps": step + 1, "seconds": round(time.monotonic() - t0, 1), "final_eval": {k: v for k, v in evals[-1].items() if k != "examples"}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
