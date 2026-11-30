# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "a10g-small"
# timeout = "75m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Gate G1, the fold-dose sweep (SPEC §4 M3): can one night move facts into the weights?

256 oracle-selected dev facts are taught as pebbles (their first statement, `Day.teach`), then
folded in one night with V pool views each (train-frame renderings), for every configuration of
the grid V ∈ {2, 4, 8, 24} × steps ∈ {100, 400} × capacity ∈ {rank 16, rank 64, full habit
blocks}. Each configuration starts from the gestation checkpoint and keeps the candidate at a = 1
(no line search). Read after the night: closed-book EM on held-out question frames, canon EM and
BLiMP against the same weights before the night, and the most-frequent-value baseline.

Pass: closed EM ≥ 30% for at least one configuration with canon EM and BLiMP each within 3 points.
Choice: the cheapest configuration (fewest steps, then smallest capacity, then fewest views)
within 0.8× of the best EM; it is written into gates.final.yaml (the tuned constants V, night
steps, adapter capacity). One result file per configuration, so a relaunched job resumes.

    uv run scripts/launch.py jobs/fold_dose.py --ref <commit> -- --run g1 --grid prereg \\
        --ckpt /mnt/runs/g0/seed0/ckpt_<steps>.pt --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 <sha of that file>
    # fixture dry run:
    uv run python jobs/fold_dose.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run g1 \\
        --ckpt runs/j0/out/gest/seed0/ckpt_8.pt --gates runs/j0/out/thr/gates.derived.yaml --grid fixture --n-facts 8
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np

from neoteny.config import DayConstants
from neoteny.data.episodes import HumanText
from neoteny.day import Day
from neoteny.eval.baselines import most_frequent_values, trivial_em
from neoteny.eval.blimp import blimp_accuracy, load_blimp, sample_pairs
from neoteny.eval.probes import Probe, answer_probes
from neoteny.habit import bare_copy
from neoteny.jobsutil import Timer, device_auto, env_info, gates_for_job, load_base, load_data, maybe_kill, write_json
from neoteny.night import Night, NightConfig, SuiteItems, text_view
from neoteny.store import Store
from neoteny.world.frames import render, split_question

GRIDS = {
    "prereg": {"views": [2, 4, 8, 24], "steps": [100, 400], "capacity": ["rank16", "rank64", "full"]},
    # G1-mini (issue #4): a reduced grid on the Poucet-7 K0c checkpoints, outside the pre-registration
    "mini": {"views": [4, 24], "steps": [100, 400], "capacity": ["rank16", "full"]},
    "fixture": {"views": [2], "steps": [2], "capacity": ["rank16", "rank64", "full"]},
}
CAP_ORDER = {"rank16": 0, "rank64": 1, "full": 2}


def fill_tuned(src: Path, dst: Path, values: dict) -> None:
    text = src.read_text()
    for name, v in values.items():
        text, n = re.subn(rf"(?m)^(\s+{re.escape(name)}:\s+\{{kind: tuned,\s+value: )null(\}})", rf"\g<1>{json.dumps(v)}\g<2>", text)
        if n != 1:
            raise SystemExit(f"tuned constant {name} not found exactly once in {src}")
    dst.write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gates", required=True, help="gates.derived.yaml from jobs/thresholds.py")
    ap.add_argument("--gates-sha256", default=None)
    ap.add_argument("--grid", default="prereg", choices=sorted(GRIDS))
    ap.add_argument("--n-facts", type=int, default=256)
    ap.add_argument("--canon", type=int, default=200)
    ap.add_argument("--blimp", type=int, default=1000)
    ap.add_argument("--teacher-topk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-quant", default="q8_0", choices=["q8_0", "f16", "f32", "none"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    g = gates_for_job(a.gates, a.gates_sha256)
    dev = device_auto(a.device)
    data = load_data(a.data, a.tokenizer_name)
    out = Path(a.out_root) / a.run
    out.mkdir(parents=True, exist_ok=True)
    base, base_sha, base_file = load_base(a.ckpt, data, g, a.base_quant, out)  # the canonical base (SPEC §8.1)
    for p in base.parameters():
        p.requires_grad_(False)
    consts = DayConstants.from_gates(g, live_cap=1 << 30, reserve_cap=1 << 30)
    rng = random.Random(a.seed)

    # 256 dev facts with a held-out question frame; taught as pebbles (first statement, train frame)
    world = data.world("dev")
    facts = [f for f in world.facts if data.bank.get(f.relation, "question", "heldout") and data.bank.get(f.relation, "statement", "train")]
    rng.shuffle(facts)
    facts = facts[: a.n_facts]
    store = Store()
    day = Day(bare_copy(base), store, consts, data.tok, newline_id=data.newline, clock=1_700_000_000)
    pids, probes, views_by_pid = [], [], {}
    for f in facts:
        st = rng.choice(data.bank.get(f.relation, "statement", "train"))
        pid = day.teach("", render(st.text, f.entity_name, f.value), "world")
        pids.append(pid)
        frs = data.bank.train(f.relation)
        order = rng.sample(frs, len(frs))
        views_by_pid[pid] = [render(order[k % len(order)].text, f.entity_name, f.value) for k in range(24)]
        q = rng.choice(data.bank.get(f.relation, "question", "heldout"))
        prompt, answer = split_question(render(q.text, f.entity_name, f.value))
        probes.append(Probe(f.id, "G1", f.id, "question", prompt, answer, f.relation))
    blimp = sample_pairs(load_blimp(Path(a.data) / "blimp" / "blimp.jsonl"), a.blimp, a.seed)
    canon = []
    for f in rng.sample(list(data.world("canon").facts), min(a.canon, len(data.world("canon").facts))):
        frs = data.bank.get(f.relation, "question", "heldout")
        if frs:
            prompt, answer = split_question(render(rng.choice(frs).text, f.entity_name, f.value))
            canon.append(Probe(f.id, "CANON", f.id, "question", prompt, answer, f.relation))
    mfv = most_frequent_values(data.world("train").facts)
    human = HumanText(data.human_tokens("train"), data.newline)

    def read(model) -> dict:
        r = answer_probes(model, data.tok, Store(), consts, probes + canon, data.newline, readings=("closed",))
        g1 = [x["closed"] for x in r if x["cls"] == "G1"]
        cn = [x["closed"] for x in r if x["cls"] == "CANON"]
        return {"closed_em": float(np.mean(g1)), "canon_em": float(np.mean(cn)) if cn else float("nan"),
                "blimp": blimp_accuracy(model, data.tok, blimp)["accuracy"] if blimp else float("nan")}

    before = read(bare_copy(base).to(dev).eval())
    trivial = float(np.mean(trivial_em([p.relation for p in probes], [p.answer for p in probes], mfv)))
    grid = GRIDS[a.grid]
    configs = list(itertools.product(grid["views"], grid["steps"], grid["capacity"]))
    results = []
    for k, (V, steps, cap) in enumerate(configs):
        name = f"V{V}_s{steps}_{cap}"
        dst = out / f"{name}.json"
        if dst.exists():
            results.append(json.loads(dst.read_text()))
            print(f"{name}: done before", flush=True)
            continue
        t = Timer()
        ncfg = NightConfig(steps=steps, capacity=cap, lr=g["fold_lr"], beta=g["beta_keep"], kl_ce=g["kl_to_ce"],
                           norm_anchor=g["norm_anchor"], batch=tuple(g["fold_batch"]), human_len=base.cfg.context,
                           teacher_topk=a.teacher_topk, seed=a.seed, commit=False, release_mode="none")
        fold = [text_view(pid, data.tok.encode(v), data.newline) for pid in pids for v in views_by_pid[pid][:V]]
        s = store.clone()
        night = Night(base, data.tok, ncfg, consts, dev, data.newline)
        suite = SuiteItems([], [], [], np.zeros(0, np.int64), base.cfg.context)
        res, final = night.run(1, s, fold, [], human, None, suite, [], float("nan"), {})
        m, h = night.model_with(final)
        after = read(m)
        r = {"config": name, "views": V, "steps": steps, "capacity": cap, "before": before, "after": after,
             "trivial_em": trivial, "seconds": t(), "fold_seconds": res.seconds, "adapter_numbers": h.n_numbers(),
             "losses": res.losses[-3:], "norm_anchor_hits": res.norm_anchor_hits,
             "keep_ok": bool(abs(after["canon_em"] - before["canon_em"]) <= g["g1_keep_points"] / 100 + 1e-9
                             and before["blimp"] - after["blimp"] <= g["g1_keep_points"] / 100 + 1e-9)}
        write_json(dst, r)
        results.append(r)
        print("G1", json.dumps({kk: vv for kk, vv in r.items() if kk != "losses"}), flush=True)
        maybe_kill("config", k + 1)
    best = max(r["after"]["closed_em"] for r in results)
    ok = [r for r in results if r["after"]["closed_em"] >= g["g1_closed_em"] and r["keep_ok"]]
    near = [r for r in results if r["after"]["closed_em"] >= g["g1_choice_ratio"] * best and r["keep_ok"]]
    choice = min(near, key=lambda r: (r["steps"], CAP_ORDER[r["capacity"]], r["views"])) if near else None
    summary = {"env": env_info(), "gates_sha256": g.sha256, "gates_registered": g.registered, "ckpt": a.ckpt, "base": str(base_file), "base_sha256": base_sha,
               "grid": a.grid, "n_facts": len(pids),
               "before": before, "trivial_em": trivial, "best_closed_em": best, "g1_pass": bool(ok),
               "choice": choice["config"] if choice else None, "results": [{k: v for k, v in r.items() if k != "losses"} for r in results]}
    if choice is not None:
        fill_tuned(Path(g.path), out / "gates.final.yaml",
                   {"fold_views": choice["views"], "night_steps": choice["steps"], "adapter_capacity": choice["capacity"]})
    write_json(out / "g1.json", summary)
    print("G1 SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
