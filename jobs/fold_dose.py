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

`--grid m3b` (issue #22, docs/M3b.md) is exploratory work outside prereg-v1: the same facts, views,
probes and readings as G1, with canon replay in the keep anchor (stored or generative, β_canon,
share of the batch) and the commit line search a ∈ {1, ½, ¼} read at every a. It writes
`m3b.json` and never `g1.json` or `gates.final.yaml`. The lists `--views`, `--steps`,
`--capacity`, `--replay`, `--beta-canon` and `--canon-share` override the grid's and `--only` keeps
some of its configuration names, so a pruned grid can be run in stages into one run directory
(each configuration has its own result file).

    uv run scripts/launch.py jobs/fold_dose.py --ref <commit> -- --run m3b --grid m3b \\
        --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 <sha> \\
        --views 8 --steps 400 --capacity rank64 --replay stored generative --beta-canon 0.5 2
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
from neoteny.eval.metrics import cloze_items, perplexity
from neoteny.eval.probes import Probe, answer_probes
from neoteny.export.habit import export_peft, load_habit_gguf, read_gguf, write_habit_gguf
from neoteny.habit import Habit, bare_copy
from neoteny.jobsutil import (Timer, device_auto, env_info, gates_for_job, load_base, load_data, maybe_kill, save_torch,
                              write_json)
from neoteny.night import Night, NightConfig, SuiteItems, text_view
from neoteny.replay import REPLAY_KINDS, assert_disjoint, build_keep_canon, split_canon
from neoteny.store import Store
from neoteny.suite import canon_items as suite_canon_items
from neoteny.world.frames import render, split_question

GRIDS = {
    "prereg": {"views": [2, 4, 8, 24], "steps": [100, 400], "capacity": ["rank16", "rank64", "full"]},
    # G1-mini (issue #4): a reduced grid on the Poucet-7 K0c checkpoints, outside the pre-registration
    "mini": {"views": [4, 24], "steps": [100, 400], "capacity": ["rank16", "full"]},
    "fixture": {"views": [2], "steps": [2], "capacity": ["rank16", "rank64", "full"]},
}
CAP_ORDER = {"rank16": 0, "rank64": 1, "full": 2}
# exploratory grids of issue #22 (outside prereg-v1); replay "none" is G1's night with the line search
M3B_GRIDS = {
    "m3b": {"views": [8], "steps": [100, 400], "capacity": ["rank64", "full"], "replay": ["stored", "generative"],
            "beta_canon": [0.5, 2.0], "canon_share": [0.25]},
    "m3b-fixture": {"views": [2], "steps": [2], "capacity": ["rank16", "full"], "replay": ["none", "stored", "generative"],
                    "beta_canon": [2.0], "canon_share": [0.25]},
}
EXPLORATORY = ("exploratory: issue #22, outside the pre-registration prereg-v1; the registered G1 verdict "
               "(docs/M3.md, failed) is unchanged")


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
    ap.add_argument("--grid", default="prereg", choices=sorted(GRIDS) + sorted(M3B_GRIDS))
    ap.add_argument("--n-facts", type=int, default=256)
    ap.add_argument("--canon", type=int, default=200)
    ap.add_argument("--blimp", type=int, default=1000)
    ap.add_argument("--teacher-topk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-quant", default="q8_0", choices=["q8_0", "f16", "f32", "none"])
    ap.add_argument("--device", default=None)
    m3b = ap.add_argument_group("m3b (exploratory, issue #22): lists override the grid's")
    m3b.add_argument("--views", type=int, nargs="+", default=None)
    m3b.add_argument("--steps", type=int, nargs="+", default=None)
    m3b.add_argument("--capacity", nargs="+", default=None)
    m3b.add_argument("--replay", nargs="+", default=None, choices=("none",) + REPLAY_KINDS)
    m3b.add_argument("--beta-canon", type=float, nargs="+", default=None)
    m3b.add_argument("--canon-share", type=float, nargs="+", default=None)
    m3b.add_argument("--only", nargs="+", default=None, help="run only these configuration names of the grid")
    m3b.add_argument("--verify-habit", nargs="+", default=None,
                     help="habit GGUF files to read with G1's readings (the file as the browser loads it), then exit")
    m3b.add_argument("--canon-seqs", type=int, default=512, help="packed canon replay sequences per replay kind")
    m3b.add_argument("--suite-canon", type=int, default=40)
    m3b.add_argument("--suite-canon-frames", default="train", choices=("train", "heldout"),
                     help="question frames of the suite's canon items (train: M3b; heldout: issue #26)")
    m3b.add_argument("--suite-canon-per-fact", type=int, default=1, help="frames per suite canon fact (0: all)")
    m3b.add_argument("--suite-blimp", type=int, default=50)
    m3b.add_argument("--suite-cloze", type=int, default=50)
    m3b.add_argument("--suite-ppl", type=int, default=4096)
    a = ap.parse_args()
    if a.grid not in M3B_GRIDS and any(x is not None for x in (a.views, a.steps, a.capacity, a.replay, a.beta_canon, a.canon_share, a.only)):
        raise SystemExit("--views/--steps/--capacity/--replay/--beta-canon/--canon-share are for the m3b grids only")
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
    canon_facts = rng.sample(list(data.world("canon").facts), min(a.canon, len(data.world("canon").facts)))
    for f in canon_facts:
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
    if a.grid in M3B_GRIDS and a.verify_habit:
        for path in a.verify_habit:  # the exported file, Q8_0 matrices or F16 factors, read back
            kvs, _ = read_gguf(path)
            rank = int(kvs["poucet.habit.rank"])
            m = bare_copy(base).to(dev).eval()
            h = Habit(m, f"rank{rank}" if rank else "full")
            load_habit_gguf(path, h)
            r = {"habit": path, "scale": float(kvs["poucet.habit.scale"]), "before": before, "after": read(m),
                 "exploratory": EXPLORATORY}
            write_json(out / "verify" / (Path(path).parent.name + ".json"), r)
            print("M3B VERIFY", json.dumps(r), flush=True)
        return
    if a.grid in M3B_GRIDS:
        run_m3b(a, g, data, base, consts, dev, out, store, pids, views_by_pid, canon_facts, blimp, human, read, before,
                trivial, base_sha, base_file)
        return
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


def m3b_configs(a) -> list[dict]:
    grid = dict(M3B_GRIDS[a.grid])
    for k in ("views", "steps", "capacity", "replay", "beta_canon", "canon_share"):
        if getattr(a, k) is not None:
            grid[k] = getattr(a, k)
    out, seen = [], set()
    for V, steps, cap, kind, beta, share in itertools.product(grid["views"], grid["steps"], grid["capacity"], grid["replay"],
                                                                grid["beta_canon"], grid["canon_share"]):
        if kind == "none":
            beta, share = 0.0, 0.0
        name = f"V{V}_s{steps}_{cap}_{kind}" + ("" if kind == "none" else f"_b{beta:g}_sh{share:g}")
        if name not in seen:
            seen.add(name)
            out.append({"name": name, "views": V, "steps": steps, "capacity": cap, "replay": kind, "beta_canon": beta,
                        "canon_share": share})
    if a.only is not None:
        unknown = set(a.only) - seen
        if unknown:
            raise SystemExit(f"--only names not in the grid: {sorted(unknown)}")
        out = [c for c in out if c["name"] in set(a.only)]
    return out


def run_m3b(a, g, data, base, consts, dev, out, store, pids, views_by_pid, canon_facts, blimp, human, read, before,
            trivial, base_sha, base_file) -> None:
    """Exploratory grid of issue #22 (outside prereg-v1): G1's night with canon replay in the keep
    anchor and the commit line search, every scale read with G1's readings."""
    print(EXPLORATORY, flush=True)
    t_setup = Timer()
    closed_min, keep_pts = g["g1_closed_em"], g["g1_keep_points"] / 100
    # replay and suite splits of the canon world, disjoint from the canon EM facts by fact id and entity
    replay_facts, suite_facts = split_canon(list(data.world("canon").facts), canon_facts, a.suite_canon, a.seed)
    assert_disjoint(replay_facts, canon_facts, "replay against canon EM")
    # M3b's suite by default (train frames, one per fact); issue #26: --suite-canon-frames heldout
    suite_canon = suite_canon_items(suite_facts, data.bank, data.tok, random.Random(f"{a.seed}:m3b-suite"),
                                    a.suite_canon_frames, a.suite_canon_per_fact)
    # commit suite (SPEC §5.6): canon items of the suite split, BLiMP pairs outside the ones read, cloze, perplexity
    read_pairs = {(p["good"], p["bad"]) for p in blimp}
    rest = [p for p in load_blimp(Path(a.data) / "blimp" / "blimp.jsonl") if (p["good"], p["bad"]) not in read_pairs]
    dev_toks = np.asarray(data.human_tokens("dev")[: a.suite_ppl], dtype=np.int64)
    suite = SuiteItems(suite_canon, sample_pairs(rest, a.suite_blimp, a.seed + 1),
                       cloze_items(data.tok, data.human_docs("dev", 4000), a.suite_cloze, seed=a.seed), dev_toks,
                       base.cfg.context, record_bits=True)
    gm = bare_copy(base).to(dev).eval()
    ppl_gest = perplexity(gm, suite.ppl_tokens, suite.ppl_seq_len) if len(suite.ppl_tokens) > 1 else float("nan")
    configs = m3b_configs(a)
    pools, pool_info = {}, {}
    for kind in sorted({c["replay"] for c in configs} - {"none"}):
        t = Timer()
        pools[kind], pool_info[kind] = build_keep_canon(kind, replay_facts, data.bank, data.tok, data.newline, base.cfg.context,
                                                        a.canon_seqs, a.seed, model=gm)
        pool_info[kind]["seconds"] = t()
        print("POOL", json.dumps(pool_info[kind]), flush=True)
    setup = {"replay_facts": len(replay_facts), "suite_facts": len(suite_facts), "canon_em_facts": len(canon_facts),
             "suite_items": {"canon": len(suite.canon), "blimp": len(suite.blimp), "cloze": len(suite.cloze),
                             "ppl_tokens": int(len(suite.ppl_tokens))},
             "ppl_gest": ppl_gest, "pools": pool_info, "seconds": t_setup()}
    write_json(out / "m3b_setup.json", setup)
    print("M3B SETUP", json.dumps(setup), flush=True)

    def passes(r: dict) -> bool:
        return bool(r["closed_em"] >= closed_min and abs(r["canon_em"] - before["canon_em"]) <= keep_pts + 1e-9
                    and before["blimp"] - r["blimp"] <= keep_pts + 1e-9)

    for k, c in enumerate(configs):
        name = c["name"]
        dst = out / f"{name}.json"
        if dst.exists():
            print(f"{name}: done before", flush=True)
            continue
        t = Timer()
        ncfg = NightConfig(steps=c["steps"], capacity=c["capacity"], lr=g["fold_lr"], beta=g["beta_keep"], kl_ce=g["kl_to_ce"],
                           norm_anchor=g["norm_anchor"], batch=tuple(g["fold_batch"]), scales=tuple(g["commit_scales"]),
                           human_len=base.cfg.context, teacher_topk=a.teacher_topk, seed=a.seed, commit=True,
                           release_mode="none", canon_beta=c["beta_canon"], canon_share=c["canon_share"],
                           probe_all_scales=True)
        fold = [text_view(pid, data.tok.encode(v), data.newline) for pid in pids for v in views_by_pid[pid][: c["views"]]]
        s = store.clone()
        night = Night(base, data.tok, ncfg, consts, dev, data.newline)
        export_dir = out / "export"

        def on_scale(sc, model, habit, name=name):
            r = read(model)
            r["pass"] = passes(r)
            if r["pass"]:  # keep what the browser demo would load: habit GGUF, and PEFT for a LoRA
                d = export_dir / f"{name}_a{sc:g}"
                d.mkdir(parents=True, exist_ok=True)
                save_torch(d / "habit_state.pt", habit.state())
                write_habit_gguf(d / "habit-0001.gguf", habit, base_sha, 1, True, sc, pids, [], g.sha256)
                if habit.kind == "lora":
                    export_peft(habit, d / "peft")
            return r

        res, _ = night.run(1, s, fold, [], human, None, suite, [], ppl_gest, {}, keep_canon=pools.get(c["replay"]),
                           on_scale=on_scale)
        scales = [{"a": tr["a"], "after": tr["probe"], "suite_ok": tr["suite_ok"], "need_ok": tr["need_ok"],
                   "fails": tr["fails"], "need": tr["need"], "suite": tr["suite"]} for tr in res.tries]
        at1 = next(x for x in scales if x["a"] == 1.0)
        chosen = next((x for x in scales if x["a"] == res.scale), None) if res.committed else None
        r = dict(c, before=before, trivial_em=trivial, seconds=t(), night_seconds=res.seconds, exploratory=EXPLORATORY,
                 suite_before=res.suite_before, need_before=res.need_before, scales=scales,
                 commit_off={"a": 1.0, "after": at1["after"], "pass": at1["after"]["pass"]},
                 commit_on={"committed": res.committed, "a": res.scale if res.committed else 0.0,
                            "after": chosen["after"] if chosen else before,
                            "pass": bool(chosen and chosen["after"]["pass"])},
                 losses=res.losses[-3:], norm_anchor_hits=res.norm_anchor_hits)
        write_json(dst, r)
        print("M3B", json.dumps({kk: vv for kk, vv in r.items() if kk not in ("losses", "scales", "suite_before", "before")}),
              flush=True)
        maybe_kill("config", k + 1)
    results = [json.loads(p.read_text()) for p in sorted(out.glob("V*_s*.json"))]
    rows = []
    for r in results:
        for x in r["scales"]:
            rows.append({"config": r["name"], "a": x["a"], **{kk: x["after"][kk] for kk in ("closed_em", "canon_em", "blimp", "pass")},
                         "suite_ok": x["suite_ok"], "need_ok": x["need_ok"], "committed": r["commit_on"]["committed"] and r["commit_on"]["a"] == x["a"]})
    summary = {"exploratory": EXPLORATORY, "env": env_info(), "gates_sha256": g.sha256, "gates_registered": g.registered,
               "ckpt": a.ckpt, "base": str(base_file), "base_sha256": base_sha, "grid": a.grid, "n_facts": len(pids),
               "before": before, "trivial_em": trivial, "setup": setup,
               "any_pass_commit_off": any(r["commit_off"]["pass"] for r in results),
               "any_pass_commit_on": any(r["commit_on"]["pass"] for r in results),
               "any_pass_any_scale": any(x["pass"] for x in rows), "rows": rows,
               "results": [{kk: vv for kk, vv in r.items() if kk != "losses"} for r in results]}
    write_json(out / "m3b.json", summary)
    print("M3B SUMMARY", json.dumps({k: v for k, v in summary.items() if k not in ("results", "rows", "env")}), flush=True)


if __name__ == "__main__":
    main()
