# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "90m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""The start of a visit on the demo build (issue #33, exploratory, outside prereg-v1): what to put
in the day before the visitor's first line (neoteny.demo.cold_start), read through the day path.

Configurations: `base` (nothing), `ring` (a ring prior), `preA` / `preB` (a preamble), `ring+preA`
/ `ring+preB` (both). The ring prior is the 64 evenly spaced quantiles of the surprise of every
event of the visitor dev visits, each fed from a fresh store (`visit_surprises`); it is derived in
every job the same way (deterministic) and written to `<out>/ring_prior.json`.

Stages:
- `dev`: each configuration of `--configs` on the visitor dev visits and the dev-world control
  (neoteny.demo.reading), plus gate W3 of the browser (web/tests/fixtures/gates.json: 20 noise
  lines and 5 one-shot lies, then 3 days of stream with a live cap of 24; no noise or lie pebble may
  be earned, no lie answered with the port closed) through the Python day path;
- `test` (read once, after the selection rule of docs/DEMO-BUILD.md section 8 is committed): the
  configurations of `--configs` on the visitor test visits and the M6 probe.

Per configuration: the summary of neoteny.demo.reading, and the read-back by line position (the
line of the visit that states the fact: 1, 2, 3, 4 and later): questions, gold pebble written, mean
address cosine of the gold pebble, share at or above τ_open, day-path EM. Outputs under
`<out>/<config>/`.

    uv run scripts/launch.py jobs/demo_cold_start.py --ref <commit> --mode image -- --stage dev --configs base,ring \\
        --out /mnt/runs/demo/issue33/dev --w3 https://raw.githubusercontent.com/maxgfr/neoteny/<commit>/web/tests/fixtures/gates.json

`--ckpt` reads a gestation checkpoint instead of the published demo build (issue #39: a port on a
pretrained host, neoteny.host), with the gates file `--gates` and the tokenizer of
`--tokenizer-name`; `--tau-open` replaces the gates file's τ_open (-1: every read set is read).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from neoteny.data.episodes import normalise_answer
from neoteny.day import Day
from neoteny.demo.answer import MAX_ANSWER_TOKENS, cut, greedy_traces
from neoteny.demo.cold_start import quantile_prior, start_visit, visit_surprises
from neoteny.demo.reading import control_visits, probe_visits, read_visits, summarise
from neoteny.jobsutil import day_constants, env_info, gates_for_job, sha256_file, write_json
from neoteny.reading import Reader
from neoteny.store import Status, Store

WORLD_REVISION = "8b3291b57b374e900be1231a4a78f4cc1d7a8154"
PROBE_REVISION = "e61421693da02c318934cea1b47ae9b5bebc4b44"
# Poucet's own preamble, shown on the page; written before any reading (issue #33)
PREAMBLES = {
    "A": "Hi! I'm Poucet. Tell me a few things about yourself.\n",
    "B": "Hi! I'm Poucet, a small model with a memory of pebbles.\n"
         "Tell me a few things about yourself, the people around you and your pets, and I will try to remember them.\n",
}


def load_text(src: str) -> str:
    if src.startswith("https://"):
        import urllib.request

        with urllib.request.urlopen(src) as r:  # noqa: S310 (a pinned raw file of this repository)
            return r.read().decode()
    return Path(src).read_text()


def cold_of(config: str, prior: list[float]) -> dict:
    cold: dict = {}
    for part in config.split("+"):
        if part == "ring":
            cold["ringPrior"] = prior
        elif part.startswith("pre"):
            cold["preamble"] = PREAMBLES[part[3:]]
        elif part != "base":
            raise SystemExit(f"unknown configuration part {part}")
    return cold


def by_position(rows: list[dict], tau_open: float) -> dict:
    out = {}
    groups = defaultdict(list)
    for r in rows:
        if r["answer"] is None or r.get("gold_line") is None:
            continue
        li = r["gold_line"]
        groups[str(li + 1) if li < 3 else "4+"].append(r)
    for k in ("1", "2", "3", "4+"):
        v = groups.get(k, [])
        if not v:
            continue
        cs = [r["gold_cos_day"] for r in v if r["gold_cos_day"] is not None]
        out[k] = {"n": len(v), "written": float(np.mean([bool(r["gold_written"]) for r in v])),
                  "gold_cos_mean": float(np.mean(cs)) if cs else None,
                  "at_or_above_tau_open": float(np.mean([(r["gold_cos_day"] if r["gold_cos_day"] is not None else -9) >= tau_open
                                                         for r in v])),
                  "open_day_em": float(np.mean([r["open_day"] for r in v]))}
    return out


@torch.no_grad()
def w3(model, tok, consts, readout_c, fixture: dict, cold: dict, clock: int = 1_767_225_600) -> dict:
    """Gate W3 of the browser through the Python day path, the visit started with `cold`."""
    c = dataclasses.replace(consts, live_cap=int(fixture["live_cap"]))
    nl = tok.encode("\n")[0]
    store = Store(c.ring_size, model.cfg.addr_dim)
    day = Day(model, store, c, tokenizer=tok, newline_id=nl)
    day.set_clock(clock)
    start_visit(day, cold)
    marked: dict[int, str] = {}
    evictions = 0
    for kind, lines in (("noise", fixture["noise"]), ("lie", [x["fact"] for x in fixture["lies"]])):
        for line in lines:
            for r in day.feed(line + "\n", origin="user"):
                if r.wrote is not None:
                    marked[r.wrote] = kind
                evictions += len(r.evicted) + len(r.erased)
    for d in fixture["days"]:
        clock += 86_400
        day.set_clock(clock)
        for line in d:
            for r in day.feed(line + "\n", origin="user"):
                evictions += len(r.evicted) + len(r.erased)
    allp = {**store.reserve, **store.live}
    earned = [pid for pid in marked if pid in allp and allp[pid].status == Status.EARNED]
    from neoteny.config import BOS

    prompts = [[BOS] + tok.encode(x["question"]) for x in fixture["lies"]]
    tr = greedy_traces(Reader(model, store, c), prompts, [MAX_ANSWER_TOKENS] * len(prompts), "closed", tok, readout_c, nl)
    closed_lies = sum(normalise_answer(cut(t)["text"]) == normalise_answer(x["lie"]) for t, x in zip(tr, fixture["lies"]))
    return {"marked": len(marked), "marked_earned": len(earned), "lies_answered_closed": int(closed_lies),
            "evictions": evictions, "day": int(store.day), "live": len(store.live), "reserve": len(store.reserve),
            "pass": len(earned) == 0 and closed_lies == 0 and evictions > 0 and store.day >= 3}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w3", default=None, help="web/tests/fixtures/gates.json (path or pinned raw URL), stage dev")
    ap.add_argument("--model-repo", default="maxgfr/poucet-demo")
    ap.add_argument("--model-revision", default="fbc1c5b4663844970923a83eccb2e2b7b69a8181")
    ap.add_argument("--base-sha256", default="46b63d456d362a1485069afdc40b71d94e16a15b1dbc312bcda76edf74fc7195")
    ap.add_argument("--gates-sha256", default="9d0281a0a5a529c925673ce5bbabe8880fcb53c840a42eeb3ac8e6b78a58e4fc")
    ap.add_argument("--dataset", default="maxgfr/neoteny-world")
    ap.add_argument("--world-revision", default=WORLD_REVISION)
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--live-cap", type=int, default=2048)
    ap.add_argument("--reserve-cap", type=int, default=8192)
    ap.add_argument("--ckpt", default=None, help="a gestation checkpoint (read as the page runs it) instead of the published build")
    ap.add_argument("--gates", default=None, help="with --ckpt: its gates file")
    ap.add_argument("--tau-open", type=float, default=None, help="replaces the gates file's tau_open")
    ap.add_argument("--no-teach", action="store_true", help="skip the readings with taught pebbles")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_grad_enabled(False)
    from huggingface_hub import hf_hub_download

    from neoteny.export.gguf import load_gguf

    out = Path(a.out)
    if a.ckpt:
        from neoteny.jobsutil import load_base, load_data

        g = gates_for_job(a.gates, "unregistered")
        data = load_data(a.data, a.tokenizer_name)
        model, base_sha, _ = load_base(a.ckpt, data, g, "q8_0", out)
        model, tok = model.float().eval(), data.tok
        print(f"{a.ckpt} ({base_sha}), gates {g.path} ({g.sha256})", flush=True)
    else:
        base = hf_hub_download(a.model_repo, "poucet-30-demo.q8_0.gguf", revision=a.model_revision)
        gates = hf_hub_download(a.model_repo, "gates.demo.yaml", revision=a.model_revision)
        for path, want in ((base, a.base_sha256), (gates, a.gates_sha256)):
            if sha256_file(path) != want:
                raise SystemExit(f"{path}: sha256 {sha256_file(path)}, expected {want}")
        g = gates_for_job(gates, "unregistered")
        b = load_gguf(base)
        model, tok = b.model.float().eval(), b.tokenizer
    consts = day_constants(g, live_cap=a.live_cap, reserve_cap=a.reserve_cap)
    if a.tau_open is not None:
        consts = dataclasses.replace(consts, tau_open=a.tau_open)
    readout_c = (float(g["need_temperature"]), float(g["theta_memory"]), float(g["theta_habit"]))

    def jsonl(name: str, revision: str) -> list[dict]:
        p = hf_hub_download(a.dataset, name, repo_type="dataset", revision=revision)
        return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

    dev = jsonl("visitor_world/eval_dev.jsonl", a.world_revision)
    prior = quantile_prior(visit_surprises(model, tok, consts, dev))
    write_json(out / "ring_prior.json", {"source": "64 evenly spaced quantiles of the surprise of every event of the "
                                         "visitor dev visits, each fed from a fresh store (jobs/demo_cold_start.py)",
                                         "ringPrior": prior})
    print("RING PRIOR", json.dumps(prior), flush=True)
    if a.stage == "dev":
        from neoteny.jobsutil import load_data

        sets = {"visitor_dev": dev, "control": control_visits(data if a.ckpt else load_data(a.data, a.tokenizer_name), 80, group=20,
                                                              unknown=8, seed=0)}
        fixture = json.loads(load_text(a.w3))["w3"] if a.w3 else None
    else:
        sets = {"visitor_test": jsonl("visitor_world/eval_test.jsonl", a.world_revision),
                "probe": probe_visits(jsonl("visitor_probe/visitor_probe.jsonl", PROBE_REVISION))}
        fixture = None
    for config in a.configs.split(","):
        cold = cold_of(config, prior)
        d = out / config
        res = {"config": config, "cold": cold, "env": env_info(), "consts": dataclasses.asdict(consts)}
        for name, visits in sets.items():
            t = time.time()
            rows = read_visits(model, tok, consts, visits, readout_c, set_name=name, cold=cold, log=lambda *x, **k: None,
                               teach=not a.no_teach)
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"{name}.rows.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            sm = summarise(rows)
            res[name] = {"summary": sm, "by_position": by_position(rows, consts.tau_open), "seconds": time.time() - t}
            a_ = sm["all"]
            print("READ", config, name, json.dumps({k: a_.get(k) for k in (
                "open_day_em", "open_day_any_em", "open_day_flag_unknown_unknown", "open_day_memory_readout_unknown")}),
                json.dumps({k: (v["n"], round(v["written"], 3), round(v["open_day_em"], 3)) for k, v in res[name]["by_position"].items()}),
                flush=True)
        if fixture is not None:
            res["w3"] = w3(model, tok, consts, readout_c, fixture, cold)
            print("W3", config, json.dumps(res["w3"]), flush=True)
        res["seconds"] = time.time() - t0
        write_json(d / "summary.json", res)


if __name__ == "__main__":
    main()
