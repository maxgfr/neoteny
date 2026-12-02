"""Gestation (SPEC §3.5) as a resumable loop for the jobs gestate.py, twin.py and smoke.py.

Every `ckpt_every` steps the model, the optimiser, the episode builder's random state and the step
are written atomically to `<out>/ckpt_<step>.pt`; `resume` restarts from the latest one, so a
preempted or killed job continues exactly where it stopped (the batch stream included). The
checkpoints at 25/50/75/100% of the steps are kept for gate G0; older intermediate ones are
removed.

`twin=True` trains the no-store twin of gate G0t: human text only, L_closed only.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neoteny.data.episodes import EpisodeBuilder, HumanText, LossWeights, curriculum, gestation_losses, lr_at
from neoteny.config import MODEL_CONFIGS
from neoteny.jobsutil import (Data, device_auto, env_info, gates_for_job, latest_step_ckpt, load_data, load_torch, maybe_kill,
                              save_torch, write_json)
from neoteny.model import Poucet
from neoteny.port import pooled
from neoteny.prefetch import Prefetcher


@dataclass
class GestationArgs:
    steps: int
    seed: int = 0
    n_human: int = 154
    n_episode: int = 102
    seq_len: int = 256
    store_start: int = 64
    store_end: int = 512
    curriculum_frac: float = 0.3
    warmup: int = 400
    lr_peak: float = 6e-4
    lr_final: float = 6e-5
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    ckpt_every: int = 400
    log_every: int = 50
    bf16: bool = False
    twin: bool = False
    max_minutes: float = 0.0
    keep_fractions: tuple = (0.25, 0.5, 0.75, 1.0)
    prefetch: str = "auto"  # neoteny.prefetch: off | thread | process | auto (same batches in every mode)


def make_builder(data: Data, a: GestationArgs, human: HumanText) -> EpisodeBuilder:
    return EpisodeBuilder(data.tok, data.schema, data.bank, data.world("train"), data.world("canon"), human,
                          seq_len=a.seq_len, seed=a.seed)


def keep_steps(a: GestationArgs) -> set[int]:
    return {max(1, int(round(f * a.steps))) for f in a.keep_fractions}


def _rng_state(builder: EpisodeBuilder, np_state: dict | None = None) -> dict:
    return {"np": np_state if np_state is not None else builder.rng.bit_generator.state, "torch": torch.get_rng_state()}


def batch_args(a: GestationArgs) -> "callable":
    """The arguments of `make_batch` at a step (the curriculum of SPEC §3.5)."""

    def args_of(step: int) -> tuple:
        size, force_p, sib = curriculum(step, a.steps, a.store_start, a.store_end, a.curriculum_frac)
        return a.n_human, a.n_episode, size, force_p, sib

    return args_of


def _set_rng_state(builder: EpisodeBuilder, st: dict) -> None:
    builder.rng.bit_generator.state = st["np"]
    torch.set_rng_state(st["torch"])


def twin_loss(model, human: torch.Tensor) -> dict:
    out = model(human[:, :-1], reader_only=False)
    loss = F.cross_entropy(out["logits"].float().reshape(-1, out["logits"].shape[-1]), human[:, 1:].reshape(-1))
    return {"loss": loss, "l_closed": loss.detach()}


def gestate(model: Poucet, data: Data, a: GestationArgs, out: str | Path, device: str, resume: bool = True,
            human_split: str = "train", builder: EpisodeBuilder | None = None, init_state: dict | None = None,
            loss_weights: LossWeights | None = None) -> dict:
    """`builder` replaces the episode builder of SPEC §3.5 (the demo build's adds visitor episodes);
    `init_state` (a model state dict) starts a fresh run from those weights instead of the
    data-dependent initialisation (continued gestation)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if builder is None:
        human = HumanText(data.human_tokens(human_split), data.newline)
        builder = make_builder(data, a, human)
    human = builder.human
    # a frozen host (neoteny.host) trains the port only
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr_peak, betas=tuple(a.betas))
    start, resumed_from = 0, None
    last = latest_step_ckpt(out) if resume else None
    if last is not None:
        ck = load_torch(last[1])
        model.load_state_dict(ck["model"])
        model.to(device)
        opt.load_state_dict(ck["opt"])
        _set_rng_state(builder, ck["rng"])
        start, resumed_from = ck["step"], ck["step"]
        print(f"resumed from step {start} ({last[1]})", flush=True)
    elif init_state is not None:
        model.load_state_dict(init_state)
        model.to(device)
        print("started from the given weights", flush=True)
    else:
        if not a.twin:  # data-dependent init of the address on the first batch, on CPU (§3.5)
            size0, force0, sib0 = curriculum(0, a.steps, a.store_start, a.store_end, a.curriculum_frac)
            first = builder.make_batch(a.n_human, a.n_episode, size0, force0, sib0)
            with torch.no_grad():
                at = device if model.cfg.host else "cpu"  # a host is too large for a CPU pass of the batch
                model.to(at)
                ids = torch.cat([first["human"][:, :-1], first["ep_ids"][:, :-1]], 0).to(at)
                rho = model.port.states(model.backbone(ids, reader_only=True)["h_reader"])
                model.port.data_init(pooled(rho, model.cfg.pool_window).reshape(-1, model.cfg.d).cpu(), seed=a.seed)
            builder.rng = np.random.default_rng(a.seed)  # the batch stream starts at step 0 either way
        model.to(device)
    w = loss_weights or LossWeights()
    t0 = time.monotonic()
    log = open(out / "metrics.jsonl", "a")
    kept = keep_steps(a)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if (a.bf16 and device.startswith("cuda")) else nullcontext()
    step = start
    stopped = False
    pre = None if a.twin else Prefetcher(builder, batch_args(a), start, a.steps, a.prefetch)
    try:
        for step in range(start, a.steps):
            size, force_p, sib = curriculum(step, a.steps, a.store_start, a.store_end, a.curriculum_frac)
            lr = lr_at(step, a.steps, a.lr_peak, a.lr_final, a.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            if a.twin:
                ids = torch.from_numpy(np.stack([human.window(builder.rng, a.seq_len + 1) for _ in range(a.n_human)])).to(device)
                np_state = None
                with amp:
                    res = twin_loss(model, ids)
            else:
                batch, np_state = pre.get(step)  # the builder's state after this batch, as the serial loop has it
                with amp:
                    res = gestation_losses(model, batch, w)
            opt.zero_grad(set_to_none=True)
            res["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            done = step + 1
            if step % a.log_every == 0 or done == a.steps:
                rec = {k: float(v.detach()) if torch.is_tensor(v) else v for k, v in res.items()}
                rec.update(step=done, lr=lr, store=size, grad_norm=float(gn), seconds=round(time.monotonic() - t0, 1))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            stopped = bool(a.max_minutes and (time.monotonic() - t0) > 60 * a.max_minutes)
            if done % a.ckpt_every == 0 or done == a.steps or done in kept or stopped:
                ck = {"model": model.state_dict(), "opt": opt.state_dict(), "rng": _rng_state(builder, np_state), "step": done,
                      "cfg": model.cfg.__dict__, "args": a.__dict__}
                save_torch(out / f"ckpt_{done}.pt", ck)
                for p in out.glob("ckpt_*.pt"):  # keep the G0 checkpoints and the latest one
                    s = int(p.stem.split("_")[1])
                    if s != done and s not in kept:
                        p.unlink(missing_ok=True)
                maybe_kill("step", done)
            if stopped:
                break
    finally:
        if pre is not None:
            pre.close()
    log.close()
    summary = {"steps_done": step + 1 if a.steps > start else start, "steps": a.steps, "resumed_from": resumed_from,
               "seconds": round(time.monotonic() - t0, 1), "stopped_on_time": stopped,
               "checkpoints": sorted(p.name for p in out.glob("ckpt_*.pt"))}
    write_json(out / "gestation.json", summary)
    return summary


# ----------------------------------------------------------------- command line (jobs/gestate.py, jobs/twin.py)


def cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--gates", default=None)
    ap.add_argument("--gates-sha256", default=None)
    ap.add_argument("--size", default="poucet-30")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="default: gestation.steps of the gates file (written after M1)")
    ap.add_argument("--ckpt-every", type=int, default=400)
    ap.add_argument("--n-human", type=int, default=None, help="default 154 (gestation, SPEC §3.5) or twin_n_human (twin)")
    ap.add_argument("--n-episode", type=int, default=102)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--store-start", type=int, default=64)
    ap.add_argument("--store-end", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast on CUDA (on by default when gestation.precision is bf16)")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--prefetch", default="auto", choices=["off", "thread", "process", "auto"],
                    help="build the next batches while the GPU runs the step (neoteny.prefetch; same batches)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default=None)
    return ap


def gestation_steps(g, steps: int | None) -> int:
    """The step budget of gestation: `gestation.steps` of the gates file (declared after M1, SPEC
    §4). A registered run may not name another value; an unregistered one (smoke, dry run) may."""
    reg = g.get("steps")
    if steps is None:
        if reg is None:
            raise SystemExit(f"gestation.steps is not set in {g.path}: pass --steps (unregistered runs only)")
        return int(reg)
    if g.registered and reg is not None and int(steps) != int(reg):
        raise SystemExit(f"--steps {steps} differs from the registered gestation.steps {reg}")
    return int(steps)


def cli_main(twin: bool = False, argv=None) -> dict:
    ap = cli_parser()
    if twin:
        ap.add_argument("--main-steps", type=int, default=None, help="steps of the main gestation (default: gestation.steps)")
        ap.add_argument("--main-n-human", type=int, default=154)
        ap.add_argument("--match-fraction", type=float, default=0.25, help="main checkpoint whose human tokens the twin matches")
        ap.add_argument("--human-tokens-matched", action="store_true", help="derive --steps from the main run (G0t)")
    a = ap.parse_args(argv)
    g = gates_for_job(a.gates, a.gates_sha256)
    dev = device_auto(a.device)
    data = load_data(a.data, a.tokenizer_name)
    cfg = MODEL_CONFIGS[a.size]
    if a.n_human is None:
        a.n_human = int(g.get("twin_n_human", 256)) if twin else 154
    if twin and a.human_tokens_matched:
        main_steps = gestation_steps(g, a.main_steps)
        steps = max(1, round(main_steps * a.match_fraction * a.main_n_human / a.n_human))
    else:
        steps = gestation_steps(g, a.steps)
    ga = GestationArgs(steps=steps, seed=a.seed, n_human=a.n_human, n_episode=0 if twin else a.n_episode, seq_len=a.seq_len,
                       store_start=a.store_start, store_end=a.store_end, warmup=a.warmup, lr_peak=g["lr_peak"],
                       lr_final=g["lr_final"], weight_decay=g["weight_decay"], betas=tuple(g["adam_betas"]),
                       grad_clip=g["grad_clip"], ckpt_every=a.ckpt_every, bf16=a.bf16 or g.get("precision") == "bf16", twin=twin, max_minutes=a.max_minutes,
                       curriculum_frac=g["curriculum_fraction"], prefetch=a.prefetch)
    out = Path(a.out_root) / a.run / f"seed{a.seed}"
    torch.manual_seed(a.seed)
    model = Poucet(cfg)
    info = {**env_info(), "gates_sha256": g.sha256, "gates_registered": g.registered, "size": a.size, "twin": twin, "steps": steps, "args": vars(a)}
    write_json(out / "job.json", info)
    print(json.dumps(info), flush=True)
    s = gestate(model, data, ga, out, dev, resume=not a.no_resume)
    print("RESULT", json.dumps(s), flush=True)
    return s
