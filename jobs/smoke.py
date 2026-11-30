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

- cold start: seconds from process start to the end of the first gestation step;
- gestation: tokens per second over the steady steps (the batch of §3.5 at the target size);
- fold: seconds per night step (32 + 16 + 16 sequences) and for the teacher cache;
- evaluation: seconds for one reading evaluation (G0-shaped, `--eval-facts` facts);
- day: seconds per event of the forward-only day on CPU.

Run it once per flavor (a10g-small, then l40sx1). Writes smoke.json.

    uv run scripts/launch.py jobs/smoke.py --ref <commit> -- --run m1-a10g --minutes 10
    # fixture dry run:
    uv run python jobs/smoke.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --run smoke \\
        --size fixture --minutes 0.2 --n-human 4 --n-episode 4 --seq-len 64 --store-size 32 --eval-facts 16 --fold-steps 2 \\
        --gates runs/j0/out/thr/gates.derived.yaml
"""

from __future__ import annotations

import time

T_PROCESS = time.monotonic()

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from neoteny.config import MODEL_CONFIGS, DayConstants  # noqa: E402
from neoteny.data.episodes import HumanText, evaluate_reading, gestation_losses  # noqa: E402
from neoteny.day import Day  # noqa: E402
from neoteny.gestation import GestationArgs, make_builder  # noqa: E402
from neoteny.habit import bare_copy  # noqa: E402
from neoteny.jobsutil import device_auto, env_info, gates_for_job, load_data, write_json  # noqa: E402
from neoteny.model import Poucet  # noqa: E402
from neoteny.night import Night, NightConfig, SuiteItems, text_view  # noqa: E402
from neoteny.store import Store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--gates", default=None, help="a gates file with the day constants (derived or provisional)")
    ap.add_argument("--size", default="poucet-30")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--n-human", type=int, default=154)
    ap.add_argument("--n-episode", type=int, default=102)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--store-size", type=int, default=512)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--eval-facts", type=int, default=512)
    ap.add_argument("--fold-steps", type=int, default=20)
    ap.add_argument("--fold-pebbles", type=int, default=48)
    ap.add_argument("--day-events", type=int, default=50)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = device_auto(a.device)
    budget = 60 * a.minutes
    data = load_data(a.data, a.tokenizer_name)
    cfg = MODEL_CONFIGS[a.size]
    torch.manual_seed(0)
    model = Poucet(cfg).to(dev)
    ga = GestationArgs(steps=10**6, n_human=a.n_human, n_episode=a.n_episode, seq_len=a.seq_len)
    builder = make_builder(data, ga, HumanText(data.human_tokens("train"), data.newline))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rep = {"env": env_info(), "size": a.size, "flavor_device": dev, "args": vars(a)}
    t0 = time.monotonic()
    times, n = [], 0
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if (a.bf16 and dev.startswith("cuda")) else None
    while time.monotonic() - t0 < budget * 0.4 or n < 3:
        ts = time.monotonic()
        batch = builder.make_batch(a.n_human, a.n_episode, a.store_size, 0.0, 0.5)
        tb = time.monotonic()
        if amp:
            with amp:
                res = gestation_losses(model, batch)
        else:
            res = gestation_losses(model, batch)
        opt.zero_grad(set_to_none=True)
        res["loss"].backward()
        opt.step()
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        te = time.monotonic()
        times.append((te - ts, tb - ts))
        if n == 0:
            rep["cold_start_seconds"] = round(te - T_PROCESS, 2)
        n += 1
    steady = times[1:] or times
    tok = (a.n_human + a.n_episode) * a.seq_len
    sps = sum(t for t, _ in steady) / len(steady)
    rep["gestation"] = {"steps": n, "seconds_per_step": round(sps, 4), "batch_seconds": round(sum(b for _, b in steady) / len(steady), 4),
                        "tokens_per_second": round(tok / sps, 1),
                        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.startswith("cuda") else None}
    model.eval()

    # evaluation
    te0 = time.monotonic()
    ev = evaluate_reading(model, builder, n_facts=a.eval_facts, store_size=a.store_size, per_group=max(1, a.store_size // 4))
    rep["evaluation"] = {"seconds": round(time.monotonic() - te0, 2), "facts": ev["n"]}

    # fold: pebbles taught from train-world statements, one night of fold steps
    g = gates_for_job(a.gates, None)
    consts = DayConstants.from_gates(g, live_cap=1 << 30, reserve_cap=1 << 30) if g.get("tau_open") is not None else \
        DayConstants(tau_open=-1.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.5, live_cap=1 << 30, reserve_cap=1 << 30)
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
    ncfg = NightConfig(steps=a.fold_steps, human_len=a.seq_len, commit=False, release_mode="none")
    night = Night(base, data.tok, ncfg, consts, dev, data.newline)
    res, _ = night.run(1, store, views, [], HumanText(data.human_tokens("train"), data.newline), None,
                       SuiteItems([], [], [], __import__("numpy").zeros(0), a.seq_len), [], float("nan"), {})
    rep["fold"] = {"steps": a.fold_steps, "seconds_per_step": round(res.seconds["fold"] / max(1, a.fold_steps), 4),
                   "cache_seconds": res.seconds["cache"], "views": len(views)}
    rep["seconds_total"] = round(time.monotonic() - T_PROCESS, 1)
    out = Path(a.out_root) / a.run
    write_json(out / "smoke.json", rep)
    print("SMOKE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
