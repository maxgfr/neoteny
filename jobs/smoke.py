# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "a10g-small"
# timeout = "20m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Smoke job M1 (SPEC §4): throughput and step times that replace the estimates before the
pre-registration is hashed. Within `--minutes`:

- cold start: seconds from process start to the end of the first gestation step, with the time
  spent importing torch; `process_start_unix` lets the launcher add the time from job creation;
- gestation: tokens per second over the steady steps (the batch of §3.5 at the target size), for
  each precision of `--precisions` (bf16 autocast is the §3.5 setting on CUDA); a batch that does not
  fit is recorded as out of memory and halved until it fits;
- fold: seconds per night step (32 + 16 + 16 sequences) and for the teacher cache, for each
  capacity of `--fold-capacities`;
- evaluation: seconds for one reading evaluation (G0-shaped, `--eval-facts` facts), for a closed-book
  probe reading (G1-shaped, `--probe-items` greedy answers) and for `--sentences` sentence
  log-probabilities (the cost of BLiMP pairs);
- day: seconds per event of the forward-only day on CPU;
- peak GPU memory of every phase.

Run it once per flavor (a10g-small, then l40sx1). Writes smoke.json.

    uv run scripts/launch.py jobs/smoke.py --ref <commit> -- --run m1-a10g --minutes 10
    # fixture dry run:
    uv run python jobs/smoke.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run smoke \\
        --size fixture --minutes 0.2 --n-human 4 --n-episode 4 --seq-len 64 --store-size 32 --eval-facts 16 --fold-steps 2 \\
        --gates runs/j0/out/thr/gates.derived.yaml
"""

from __future__ import annotations

import time

T_PROCESS = time.monotonic()
T_UNIX = time.time()
print(f"SMOKE START {T_UNIX:.1f}", flush=True)

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

T_IMPORTED = time.monotonic()

from neoteny.config import MODEL_CONFIGS, UNREGISTERED, DayConstants  # noqa: E402
from neoteny.data.episodes import HumanText, evaluate_reading, gestation_losses  # noqa: E402
from neoteny.day import Day  # noqa: E402
from neoteny.eval.blimp import sentence_logprobs  # noqa: E402
from neoteny.eval.probes import Probe, answer_probes  # noqa: E402
from neoteny.gestation import GestationArgs, make_builder  # noqa: E402
from neoteny.habit import bare_copy  # noqa: E402
from neoteny.jobsutil import device_auto, env_info, gates_for_job, load_data, write_json  # noqa: E402
from neoteny.model import Poucet  # noqa: E402
from neoteny.night import Night, NightConfig, SuiteItems, text_view  # noqa: E402
from neoteny.prefetch import Prefetcher  # noqa: E402
from neoteny.store import Store  # noqa: E402
from neoteny.world.frames import render, split_question  # noqa: E402


def cuda(dev: str) -> bool:
    return dev.startswith("cuda")


def reset_peak(dev: str) -> None:
    if cuda(dev):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_gb(dev: str) -> float | None:
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda(dev) else None


def sync(dev: str) -> None:
    if cuda(dev):
        torch.cuda.synchronize()


def gestation_phase(model, builder, opt, dev: str, precision: str, n_human: int, n_episode: int, store: int,
                    seconds: float, rep: dict, warmup: int = 2, prefetch: str = "off") -> dict:
    """Steps at one precision for `seconds` (at least `warmup` + 3 steps); halves the batch on
    out-of-memory. The batch comes from `neoteny.prefetch` (`off`: built in the loop), then the step
    runs on the GPU (synchronised). `batch_seconds` is the time the loop waited for its batch."""
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if (precision == "bf16" and cuda(dev)) else None
    ooms = []
    while True:
        reset_peak(dev)
        times, n, t0 = [], 0, time.monotonic()
        nh, ne = n_human, n_episode
        mode, _, threads = prefetch.partition("@")  # "process@2": torch.set_num_threads(2) in this phase
        threads0 = torch.get_num_threads()
        if threads:
            torch.set_num_threads(int(threads))
        pre = Prefetcher(builder, lambda step: (nh, ne, store, 0.0, 0.5), 0, 10**9, mode)
        try:
            while time.monotonic() - t0 < seconds or n < warmup + 3:
                ts = time.monotonic()
                batch, _ = pre.get(n)
                tb = time.monotonic()
                if amp:
                    with amp:
                        res = gestation_losses(model, batch)
                else:
                    res = gestation_losses(model, batch)
                opt.zero_grad(set_to_none=True)
                res["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sync(dev)
                te = time.monotonic()
                times.append((te - ts, tb - ts))
                if "cold_start_seconds" not in rep:
                    rep["cold_start_seconds"] = round(te - T_PROCESS, 2)
                n += 1
                del res, batch
            pre.close()
            break
        except torch.cuda.OutOfMemoryError:
            pre.close()
            ooms.append({"n_human": n_human, "n_episode": n_episode, "peak_memory_gb": peak_gb(dev)})
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if n_human + n_episode <= 8:
                return {"precision": precision, "oom": ooms}
            n_human, n_episode = max(1, n_human // 2), max(1, n_episode // 2)
            print(f"OOM at {precision}: batch halved to {n_human} + {n_episode}", flush=True)
    torch.set_num_threads(threads0)
    builds = pre.build_seconds[warmup:] or pre.build_seconds
    steady = times[warmup:] or times
    sps = sum(t for t, _ in steady) / len(steady)
    bs = sum(b for _, b in steady) / len(steady)
    tok = (n_human + n_episode) * builder.T
    return {"precision": precision, "prefetch": prefetch, "torch_threads": int(threads) if threads else threads0,
            "producer_build_seconds": round(sum(builds) / len(builds), 4) if builds else None, "n_human": n_human, "n_episode": n_episode, "steps": n, "warmup_steps": warmup,
            "seconds_per_step": round(sps, 4), "batch_seconds": round(bs, 4), "gpu_seconds_per_step": round(sps - bs, 4),
            "tokens_per_second": round(tok / sps, 1), "gpu_tokens_per_second": round(tok / max(1e-9, sps - bs), 1),
            "peak_memory_gb": peak_gb(dev), "oom": ooms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--gates", default=None, help="a gates file with the day constants (derived or provisional)")
    ap.add_argument("--gates-sha256", default=UNREGISTERED, help="M1 runs before the hash: unregistered by default")
    ap.add_argument("--size", default="poucet-30")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--n-human", type=int, default=154)
    ap.add_argument("--n-episode", type=int, default=102)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--store-size", type=int, default=512)
    ap.add_argument("--precisions", default="bf16,fp32", help="gestation precisions, each for an equal share of the time")
    ap.add_argument("--prefetch-modes", default="off", help="batch prefetch modes (neoteny.prefetch), measured in turn")
    ap.add_argument("--warmup-steps", type=int, default=2, help="untimed steps per precision")
    ap.add_argument("--eval-facts", type=int, default=512)
    ap.add_argument("--probe-items", type=int, default=456, help="closed-book probes (G1 reads 256 facts + 200 canon)")
    ap.add_argument("--sentences", type=int, default=2000, help="sentence log-probabilities (1,000 BLiMP pairs)")
    ap.add_argument("--fold-steps", type=int, default=20)
    ap.add_argument("--fold-capacities", default="rank16,rank64,full")
    ap.add_argument("--fold-pebbles", type=int, default=48)
    ap.add_argument("--day-events", type=int, default=50)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = device_auto(a.device)
    budget = 60 * a.minutes
    g = gates_for_job(a.gates, a.gates_sha256)
    td = time.monotonic()
    data = load_data(a.data, a.tokenizer_name)
    data.human_tokens("train")
    data_seconds = round(time.monotonic() - td, 2)
    cfg = MODEL_CONFIGS[a.size]
    torch.manual_seed(0)
    model = Poucet(cfg).to(dev)
    ga = GestationArgs(steps=10**6, n_human=a.n_human, n_episode=a.n_episode, seq_len=a.seq_len)
    builder = make_builder(data, ga, HumanText(data.human_tokens("train"), data.newline))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rep = {"env": env_info(), "size": a.size, "flavor_device": dev, "args": vars(a), "gates_sha256": g.sha256,
           "gates_registered": g.registered, "process_start_unix": round(T_UNIX, 1),
           "import_torch_seconds": round(T_IMPORTED - T_PROCESS, 2),
           "data_seconds": data_seconds, "memmap_copy_seconds": data.copy_seconds}
    if cuda(dev):
        rep["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    precisions = [p for p in a.precisions.split(",") if p]
    modes = [m for m in a.prefetch_modes.split(",") if m]
    share = budget * 0.4 / max(1, len(precisions) * len(modes))
    rep["gestation_by_precision"] = {}
    for prec in precisions:
        for mode in modes:
            r = gestation_phase(model, builder, opt, dev, prec, a.n_human, a.n_episode, a.store_size, share, rep, a.warmup_steps,
                                mode)
            key = prec if mode == "off" else f"{prec}+prefetch-{mode}"
            rep["gestation_by_precision"][key] = r
            print("GESTATION", key, json.dumps(r), flush=True)
    ok = [r for r in rep["gestation_by_precision"].values() if "tokens_per_second" in r]
    rep["gestation"] = ok[0] if ok else None  # the first precision that ran (bf16 on CUDA by default)
    opt = None
    if cuda(dev):
        torch.cuda.empty_cache()
    model.eval()

    # evaluation: G0-shaped reading
    reset_peak(dev)
    te0 = time.monotonic()
    ev = evaluate_reading(model, builder, n_facts=a.eval_facts, store_size=a.store_size, per_group=max(1, a.store_size // 4))
    sync(dev)
    rep["evaluation"] = {"seconds": round(time.monotonic() - te0, 2), "facts": ev["n"], "peak_memory_gb": peak_gb(dev)}

    consts = DayConstants.from_gates(g, live_cap=1 << 30, reserve_cap=1 << 30) if g.get("tau_open") is not None else \
        DayConstants(tau_open=-1.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.5, live_cap=1 << 30, reserve_cap=1 << 30)

    # evaluation: G1-shaped closed-book probes and sentence log-probabilities
    rng = random.Random(0)
    world = data.world("dev")
    probes, sents = [], []
    for f in rng.sample(list(world.facts), min(len(world.facts), max(a.probe_items, a.sentences))):
        qs = data.bank.get(f.relation, "question", "heldout")
        st = data.bank.get(f.relation, "statement", "train")
        if qs and len(probes) < a.probe_items:
            prompt, answer = split_question(render(rng.choice(qs).text, f.entity_name, f.value))
            probes.append(Probe(f.id, "G1", f.id, "question", prompt, answer, f.relation))
        if st and len(sents) < a.sentences:
            sents.append(render(rng.choice(st).text, f.entity_name, f.value))
    reset_peak(dev)
    te0 = time.monotonic()
    answer_probes(model, data.tok, Store(), consts, probes, data.newline, readings=("closed",))
    sync(dev)
    rep["probe_reading"] = {"seconds": round(time.monotonic() - te0, 2), "items": len(probes), "peak_memory_gb": peak_gb(dev)}
    te0 = time.monotonic()
    with torch.no_grad():
        sentence_logprobs(model, data.tok, sents)
    sync(dev)
    rep["sentence_logprobs"] = {"seconds": round(time.monotonic() - te0, 2), "sentences": len(sents)}

    # day and fold: pebbles taught from train-world statements, one night of fold steps per capacity
    base = bare_copy(model).cpu()
    store = Store()
    day = Day(bare_copy(base), store, consts, data.tok, newline_id=data.newline)
    views = []
    td = time.monotonic()
    for f in builder.facts[: a.fold_pebbles]:
        text, _, _ = builder._statement(f)
        pid = day.teach("", text, "world")
        for _ in range(4):
            t2, _, _ = builder._statement(f)
            views.append(text_view(pid, data.tok.encode(t2), data.newline))
    rep["teach_seconds_per_pebble"] = round((time.monotonic() - td) / max(1, a.fold_pebbles), 4)
    td = time.monotonic()
    day2 = Day(bare_copy(base), store.clone(), consts, data.tok, newline_id=data.newline)  # the fold keeps its own store
    nev = 0
    for f in builder.facts[a.fold_pebbles : a.fold_pebbles + a.day_events]:
        text, _, _ = builder._statement(f)
        nev += len(day2.feed(text + "\n"))
    rep["day"] = {"events": nev, "seconds_per_event": round((time.monotonic() - td) / max(1, nev), 4), "live": len(day2.store.live)}
    rep["fold_by_capacity"] = {}
    for cap in [c for c in a.fold_capacities.split(",") if c]:
        reset_peak(dev)
        ncfg = NightConfig(steps=a.fold_steps, capacity=cap, human_len=a.seq_len, commit=False, release_mode="none")
        night = Night(base, data.tok, ncfg, consts, dev, data.newline)
        res, _ = night.run(1, store, views, [], HumanText(data.human_tokens("train"), data.newline), None,
                           SuiteItems([], [], [], np.zeros(0), a.seq_len), [], float("nan"), {})
        r = {"steps": a.fold_steps, "seconds_per_step": round(res.seconds["fold"] / max(1, a.fold_steps), 4),
             "cache_seconds": res.seconds["cache"], "views": len(views), "peak_memory_gb": peak_gb(dev)}
        rep["fold_by_capacity"][cap] = r
        print("FOLD", cap, json.dumps(r), flush=True)
        del night
        if cuda(dev):
            torch.cuda.empty_cache()
    rep["fold"] = next(iter(rep["fold_by_capacity"].values()), None)
    rep["seconds_total"] = round(time.monotonic() - T_PROCESS, 1)
    out = Path(a.out_root) / a.run
    write_json(out / "smoke.json", rep)
    print("SMOKE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
