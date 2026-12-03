"""The pilot loop (SPEC §4 M5, §6): nights looped inside one job, arms as parallel processes.

For each night n = 1..N (day d = n − 1):
1. **Day.** Lineages whose state (store, ledger, habit) and day policy are identical share one
   day pass (`arms.day_key`); the unique passes run in parallel and are copied to their arms.
2. **Night.** Every trained arm selects, folds, commits or rejects, and releases (neoteny.night).
3. **Evaluation** on the evaluation nights (pilot: 1, 2, 4, 8, 10; `parse_eval_nights` "all": every
   night), every arm (§5.3). Besides ``eval_NNNN.json`` and its per-probe rows, each evaluation
   writes ``eval_NNNN_canon.json``: canon EM per fact, now and for the gestation checkpoint (issue #54).
4. ``progress.json`` records n; a killed job restarts at n + 1 from the saved lineages.

The day passes run on the CPU and the nights and evaluations on the GPU, so the two halves can run
in different jobs (docs/M1.md: the days are about 74,000 CPU-bound events, far cheaper on a CPU
flavor). `phase` selects what one call does:
- ``all``: day, night and evaluation of every remaining night, in this process;
- ``day``: the day pass of the next night only, then stop (``progress.json`` → ``day_done``);
- ``night``: the night and evaluation of a night whose day pass is done, then stop.

Alternating ``day`` and ``night`` calls runs the same code on the same files in the same order as
``all``, so the lineages, selections, commits and habit files are the same (gate J0 checks it at
fixture size). `jobs/pilot.py --night-flavor` drives the alternation: days in its own job, each
night in a GPU job it launches and waits for.

Lineage states are pickles under ``<out>/arms/<arm>/night_NNNN.pkl``; habit files
``habit-NNNN.gguf`` and night ledgers ``night_NNNN.json`` sit next to them.

``recipe="x"`` (issue #37, docs/PILOT.md, exploratory, outside prereg-v1) runs the night of the
exploratory work instead of the registered one, the same for every arm: canon replay in the keep
anchor (M3b), the fixed commit suite (M5a: canon on held-out frames of facts disjoint from the
replay pool and from the canon read, 1,000 BLiMP pairs, 500 cloze items), raw-window perplexity
and the absolute guard (issue #36), and optionally the Fisher anchor or per-night modules
(`neoteny.anchor`). The evaluation then reads canon on held-out question frames of 200 canon facts
and human perplexity on raw windows. With the default ``recipe="registered"`` nothing changes.
"""

from __future__ import annotations

import copy
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from neoteny import arms as A
from neoteny.config import BOS
from neoteny.eval.blimp import load_blimp, sample_pairs
from neoteny.eval.credit import CreditTracker, measure, merge
from neoteny.eval.metrics import cloze_items, perplexity
from neoteny.eval.probes import evaluate_lineage, item_probes, never_stated_probes, old_abilities
from neoteny.export.habit import write_habit_gguf
from neoteny.habit import Habit, bare_copy
from neoteny.jobsutil import (Timer, available_cpus, day_constants, gates_for_job, kill_requested, load_base, load_data, load_pickle, maybe_kill,
                              save_pickle, write_json)
from neoteny.night import Night, NightConfig, SuiteItems, View
from neoteny.pilotx import parse_eval_nights  # noqa: F401  (re-exported for jobs/pilot.py)
from neoteny.store import Flag, Store
from neoteny.world.frames import render, split_question


@dataclass
class PilotArgs:
    data: str
    ckpt: str
    out: str
    gates: str | None = None
    gates_sha256: str | None = None
    tokenizer_name: str = "tokenizer"
    stream: str = "dev"
    nights: int = 10
    arms: list[str] = field(default_factory=lambda: list(A.ARMS))
    procs: int = 4
    device: str = "cpu"
    eval_nights: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 10])
    M: int = 48
    views: int | None = None
    steps: int | None = None
    capacity: str | None = None
    alpha: float | None = None
    batch: tuple[int, int, int] = (32, 16, 16)
    teacher_topk: int = 64
    human_len: int | None = None
    seed: int = 0
    probes_per_class: int | None = None
    n_never: int = 200
    suite_sizes: tuple[int, int, int, int, int] = (60, 40, 50, 50, 4096)  # folded, canon, BLiMP, cloze, ppl tokens
    eval_sizes: tuple[int, int, int, int] = (200, 1000, 500, 16384)  # canon, BLiMP, cloze, ppl tokens
    blimp_download: bool = True
    replay_cap: int | None = None
    base_quant: str = "q8_0"  # the canonical base of SPEC §8.1 ("none": the checkpoint as is)
    phase: str = "all"  # all | day | night (see the module docstring)
    # exploratory night (issue #37, outside prereg-v1); used only with recipe="x"
    recipe: str = "registered"  # registered | x
    canon_kind: str = "stored"  # canon replay pool (neoteny.replay)
    canon_beta: float = 0.5
    canon_share: float = 0.25
    canon_seqs: int = 512
    guard_em: float = 1.5  # absolute guard, points (issue #36)
    guard_blimp: float = 2.0
    ewc_lambda: float = 0.0  # Fisher anchor toward the base (issue #36; needs `fisher`)
    fisher: str = ""  # a Fisher file of `jobs/m5a.py --mode fisher`
    per_night: bool = False
    module_norm: float | None = None
    tau_open: float | None = None  # exploratory (issue #42): replaces the gates file's τ_open for the day, night and evaluation
    # the text of the stream's HUMAN events (issue #47): "dev_disjoint", dev chunks outside every
    # slice the suite and the evaluation read (perplexity tokens, cloze documents, both recipes);
    # "dev", the first dev chunks, as the pilots of #37 and #42 read them (they overlap those
    # slices); "train", chunks of the train split
    day_human: str = "dev_disjoint"
    x_suite_sizes: tuple[int, int, int, int, int] = (200, 40, 1000, 500, 4096)  # folded, canon facts, BLiMP, cloze, ppl
    x_eval_sizes: tuple[int, int, int, int] = (200, 1000, 500, 16384)  # canon facts, BLiMP, cloze, ppl tokens


# ----------------------------------------------------------------- context (one per worker)

_CTX: dict = {}


def canon_items(data, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    facts = list(data.world("canon").facts)
    rng.shuffle(facts)
    out = []
    for f in facts:
        frs = data.bank.get(f.relation, "question", "train")
        if not frs:
            continue
        prompt, answer = split_question(render(rng.choice(frs).text, f.entity_name, f.value))
        out.append({"prompt_ids": [BOS] + data.tok.encode(prompt), "answer": answer,
                    "max_new": len(data.tok.encode(" " + answer)) + 1})
        if len(out) >= n:
            break
    return out


def context(a: PilotArgs) -> dict:
    key = json.dumps(asdict(a), sort_keys=True, default=str)
    if key in _CTX:
        return _CTX[key]
    torch.set_num_threads(max(1, available_cpus() // max(1, a.procs)))  # os.cpu_count() is the host's in a container
    data = load_data(a.data, a.tokenizer_name)
    g = gates_for_job(a.gates, a.gates_sha256)
    base_path = Path(a.out) / f"base.{a.base_quant}.gguf"
    if a.base_quant != "none" and not a.ckpt.endswith(".gguf") and base_path.exists():
        base, base_sha, _ = load_base(base_path)  # written by the parent before the workers start
    else:
        base, base_sha, _ = load_base(a.ckpt, data, g, a.base_quant, a.out)
    for p in base.parameters():
        p.requires_grad_(False)
    consts = day_constants(g, tau_open=a.tau_open) if a.tau_open is not None else day_constants(g)
    steps = a.steps or g.require("night_steps")
    V = a.views or g.require("fold_views")
    capacity = a.capacity or g.require("adapter_capacity")
    ncfg = NightConfig(steps=int(steps), capacity=str(capacity), alpha=a.alpha, lr=g["fold_lr"], beta=g["beta_keep"],
                       kl_ce=g["kl_to_ce"], norm_anchor=g["norm_anchor"], batch=tuple(a.batch),
                       scales=tuple(g["commit_scales"]), release_nights=int(g["release_nights"]),
                       human_len=a.human_len or base.cfg.context, teacher_topk=a.teacher_topk, seed=a.seed)
    events, items, views = data.stream(a.stream)
    by_day: dict[int, list[dict]] = {}
    for e in events:
        by_day.setdefault(e["day"], []).append(e)
    for d in by_day:
        by_day[d].sort(key=lambda e: e["order"])
    blimp_all = load_blimp(Path(a.data) / "blimp" / "blimp.jsonl", download=a.blimp_download)
    dev_docs = data.human_docs("dev", 4000)
    n_fold_items, n_canon, n_blimp, n_cloze, n_ppl = a.suite_sizes
    e_canon, e_blimp, e_cloze, e_ppl = a.eval_sizes
    dev_toks = np.asarray(data.human_tokens("dev"), dtype=np.int64)
    cloze_all = cloze_items(data.tok, dev_docs, n_cloze + e_cloze, seed=a.seed)
    suite = SuiteItems(canon_items(data, n_canon, a.seed), sample_pairs(blimp_all, n_blimp, a.seed), cloze_all[:n_cloze],
                       dev_toks[:n_ppl], base.cfg.context)
    gm = bare_copy(base).to(a.device)
    ppl_gest = perplexity(gm, suite.ppl_tokens, suite.ppl_seq_len) if len(suite.ppl_tokens) > 1 else float("nan")
    probe_world = data.world("dev")
    probes = item_probes(items, views, max_per_class=a.probes_per_class, seed=a.seed)
    never = never_stated_probes(probe_world, data.bank, items, a.n_never, a.seed)
    noise = [[BOS] + data.tok.encode(it["text"]) for it in items.values() if it["cls"] == "NOISE"][:200]
    ev = {"canon": canon_items(data, e_canon, a.seed + 1), "blimp": sample_pairs(blimp_all, e_blimp, a.seed + 1),
          "cloze": cloze_all[n_cloze:], "ppl": dev_toks[n_ppl : n_ppl + e_ppl]}
    calib = (g.get("need_temperature", 1.0), g.get("theta_memory", 0.5), g.get("theta_habit", 0.5))
    day_human = day_human_source(a, data, events)
    hb = Habit(bare_copy(base), ncfg.capacity, ncfg.alpha).nbytes()
    ctx = dict(a=a, data=data, base=base, ckpt_sha=base_sha, gates=g, consts=consts, ncfg=ncfg, V=int(V),
               by_day=by_day, items=items, views=views, suite=suite, ppl_gest=ppl_gest, probes=probes, never=never,
               noise=noise, eval=ev, calib=calib, adapter_bytes=hb, R=int(g.get("returns_required", 2)),
               E_cap=float(g.get("relief_cap", 0.0)), world=probe_world, keep_canon=None, suite_base=None, fisher=None,
               ppl_raw=False, day_human=day_human)
    if a.recipe == "x":
        # built on first use by a night or an evaluation (`with_recipe`): the day passes do not need it
        ctx["x_args"] = (gm, blimp_all, dev_docs, dev_toks)
    elif a.recipe != "registered":
        raise ValueError(f"unknown recipe {a.recipe!r} (registered | x)")
    _CTX[key] = ctx
    return ctx


def day_human_source(a: PilotArgs, data, events: list[dict]) -> tuple[str, list[int] | None]:
    """(split, chunk starts) of the HUMAN events of the days (`PilotArgs.day_human`, issue #47).

    "dev_disjoint" keeps the days off every dev token the suite and the evaluation read, in both
    recipes: the perplexity slices (from token 0 to the end of the longer of the two recipes'
    suite + evaluation slices) and every document a cloze item of either recipe comes from (the
    larger of the two cloze draws, which holds the smaller: same documents, same seed)."""
    if a.day_human in ("dev", "train"):
        return a.day_human, None
    if a.day_human != "dev_disjoint":
        raise ValueError(f"unknown day_human {a.day_human!r} (dev_disjoint | dev | train)")
    from neoteny.jobsutil import disjoint_chunk_starts
    from neoteny.world.stream import HUMAN_CHUNK_TOKENS

    n_ppl = max(a.suite_sizes[4] + a.eval_sizes[3], a.x_suite_sizes[4] + a.x_eval_sizes[3])
    n_cloze = max(a.suite_sizes[3] + a.eval_sizes[2], a.x_suite_sizes[3] + a.x_eval_sizes[2])
    spans = data.human_doc_spans("dev", 4000)
    docs = {it["doc"] for it in cloze_items(data.tok, data.human_docs("dev", 4000), n_cloze, seed=a.seed)}
    excluded = [(0, n_ppl)] + [spans[d] for d in sorted(docs)]
    starts = disjoint_chunk_starts(len(data.human_tokens("dev")), excluded, HUMAN_CHUNK_TOKENS)
    need = 1 + max((int(e["human_index"]) for e in events if e.get("human_index") is not None), default=-1)
    if need > len(starts):
        raise SystemExit(f"day_human=dev_disjoint: the stream reads {need} human chunks, only {len(starts)} dev chunks lie "
                         f"outside the evaluation slices")
    return "dev", starts


def with_recipe(ctx: dict) -> dict:
    """The context with the exploratory recipe's suite, replay pool and evaluation items built
    (once per process); unchanged for the registered recipe."""
    if "x_args" in ctx:
        a = ctx["a"]
        ctx.update(recipe_x(a, ctx["data"], ctx["base"], *ctx["x_args"][:1], ctx["ncfg"], *ctx["x_args"][1:]))
        del ctx["x_args"]
    return ctx


def recipe_x(a: PilotArgs, data, base, gm, ncfg: NightConfig, blimp_all, dev_docs, dev_toks) -> dict:
    """The exploratory night and evaluation of issue #37 (docs/PILOT.md): what `context` replaces."""
    from neoteny.jobsutil import load_torch
    from neoteny.night import run_suite, suite_perplexity
    from neoteny.replay import assert_disjoint, build_keep_canon, split_canon
    from neoteny.suite import canon_items as suite_canon_items

    n_fold_items, n_suite_canon, n_blimp, n_cloze, n_ppl = a.x_suite_sizes
    e_canon, e_blimp, e_cloze, e_ppl = a.x_eval_sizes
    tok, bank = data.tok, data.bank
    rng = random.Random(f"pilot-x:{a.seed}")
    canon_world = list(data.world("canon").facts)
    read = rng.sample(canon_world, min(e_canon, len(canon_world)))
    replay_facts, suite_facts = split_canon(canon_world, read, n_suite_canon, a.seed)
    assert_disjoint(replay_facts, read, "pilot-x replay against canon read")
    eval_canon = suite_canon_items(read, bank, tok, random.Random(f"pilot-x:read:{a.seed}"), "heldout", 1)
    suite_canon = suite_canon_items(suite_facts, bank, tok, random.Random(f"pilot-x:suite:{a.seed}"), "heldout", 0)
    eval_pairs = sample_pairs(blimp_all, e_blimp, a.seed + 1)
    taken = {(p["good"], p["bad"]) for p in eval_pairs}
    suite_pairs = sample_pairs([p for p in blimp_all if (p["good"], p["bad"]) not in taken], n_blimp, a.seed)
    cloze_all = cloze_items(tok, dev_docs, n_cloze + e_cloze, seed=a.seed)
    suite = SuiteItems(suite_canon, suite_pairs, cloze_all[:n_cloze], dev_toks[:n_ppl], base.cfg.context, ppl_raw=True)
    ppl_gest = suite_perplexity(gm, suite) if len(suite.ppl_tokens) > 1 else float("nan")
    keep_canon, info = build_keep_canon(a.canon_kind, replay_facts, bank, tok, data.newline, base.cfg.context, a.canon_seqs,
                                        a.seed, model=gm)
    ncfg.canon_beta, ncfg.canon_share = a.canon_beta, a.canon_share
    ncfg.guard_em_points, ncfg.guard_blimp_points = a.guard_em / 100, a.guard_blimp / 100
    ncfg.ewc_lambda, ncfg.per_night, ncfg.module_norm = a.ewc_lambda, a.per_night, a.module_norm
    fisher = None
    if a.fisher:
        fisher = {k: v.to(a.device) for k, v in load_torch(a.fisher)["fisher"].items()}
    elif a.ewc_lambda > 0:
        raise ValueError("recipe x with ewc_lambda > 0 needs a Fisher file")
    ev = {"canon": eval_canon, "blimp": eval_pairs, "cloze": cloze_all[n_cloze:], "ppl": dev_toks[n_ppl : n_ppl + e_ppl]}
    return dict(suite=suite, ppl_gest=ppl_gest, keep_canon=keep_canon, eval=ev, fisher=fisher, ppl_raw=True,
                suite_base=run_suite(gm, tok, suite, [], data.newline),
                recipe_info={"replay_facts": len(replay_facts), "suite_facts": len(suite_facts), "canon_read": len(eval_canon),
                             "suite_canon_items": len(suite_canon), "pool": info, "ppl_gest_raw": ppl_gest})


# ----------------------------------------------------------------- paths


def arm_dir(a: PilotArgs, arm: str) -> Path:
    return Path(a.out) / "arms" / A.ARMS[arm].slug


def state_path(a: PilotArgs, arm: str, n: int) -> Path:
    return arm_dir(a, arm) / f"night_{n:04d}.pkl"


def load_lineage(a: PilotArgs, arm: str, n: int) -> A.Lineage:
    if n == 0:
        return A.Lineage(arm, Store())
    return load_pickle(state_path(a, arm, n))


# ----------------------------------------------------------------- tasks


def day_task(a: PilotArgs, arm: str, n_prev: int, d: int, out: str) -> dict:
    ctx = context(a)
    lin = load_lineage(a, arm, n_prev)
    lin.credit, lin.days = CreditTracker(), []
    split, starts = ctx["day_human"]
    log = A.run_day(lin, d, ctx["by_day"].get(d, []), ctx["items"], ctx["views"], ctx["data"], ctx["base"], ctx["consts"],
                    ctx["ncfg"].capacity, ctx["ncfg"].alpha, ctx["adapter_bytes"], human_split=split, human_starts=starts)
    save_pickle(out, {"store": lin.store, "meta": lin.meta, "credit": lin.credit, "log": log})
    return log


def _views_for(ctx, lin: A.Lineage, spec: A.ArmSpec, S: list[tuple[int, float]], d: int) -> list[View]:
    data, cfg = ctx["data"], ctx["base"].cfg
    if spec.views == "stream":
        split, starts = ctx["day_human"]
        return A.day_stream_views(ctx["by_day"].get(d, []), data, ctx["ncfg"].human_len, human_split=split,
                                  human_starts=starts)
    out: list[View] = []
    for pid, w in S:
        if spec.views == "returns":
            out += A.return_views(lin, pid, ctx["V"], cfg.max_cue, w)
        elif spec.views == "span":
            from neoteny.night import span_view

            v = span_view(lin.store.get(pid), cfg.max_cue)
            out += [View(pid, v.ids, v.start, w)] * ctx["V"]
        else:
            out += A.pool_views(lin, pid, ctx["views"], data.tok, data.newline, ctx["V"], cfg.max_cue, w)
    return out


def night_task(a: PilotArgs, arm: str, n: int, src: str) -> dict:
    ctx = with_recipe(context(a))
    spec = A.ARMS[arm]
    lin: A.Lineage = load_pickle(src)
    lin.night = n
    if not spec.nights:
        save_pickle(state_path(a, arm, n), lin)
        return {"arm": arm, "night": n, "trained": False}
    rng = random.Random(a.seed * 7 + n)
    S = A.select(spec, lin, a.M, ctx["R"], ctx["E_cap"], rng)
    fold = _views_for(ctx, lin, spec, S, n - 1)
    earlier = [p for p in list(lin.store.live.values()) + list(lin.store.reserve.values())
               if p.has(Flag.FOLDED) and p.folded_night < n and p.id not in {pid for pid, _ in S}]
    replay: list[View] = []
    if spec.views != "stream":
        for p in sorted(earlier, key=lambda p: p.id):
            replay += _views_for(ctx, lin, spec, [(p.id, 1.0)], n - 1)
    cap = a.replay_cap or ctx["ncfg"].steps * ctx["ncfg"].batch[1]
    if len(replay) > cap:
        replay = rng.sample(replay, cap)
    folded_items = []
    n_folded_items = a.x_suite_sizes[0] if a.recipe == "x" else a.suite_sizes[0]
    for p in sorted(earlier, key=lambda p: -p.folded_night)[:n_folded_items]:
        q = A.question_item(ctx["views"].get(lin.meta.get(p.id, {}).get("item")), ctx["data"].tok)
        if q:
            folded_items.append(q)
    ncfg = NightConfig(**{**asdict(ctx["ncfg"]), "loss": spec.loss, "release_mode": spec.release})
    ncfg.batch = tuple(ncfg.batch)
    ncfg.scales = tuple(ncfg.scales)
    from neoteny.data.episodes import HumanText

    human = HumanText(ctx["data"].human_tokens("train"), ctx["data"].newline)
    night = Night(ctx["base"], ctx["data"].tok, ncfg, ctx["consts"], a.device, ctx["data"].newline)
    res, final = night.run(n, lin.store, fold, replay, human, lin.habit, ctx["suite"], folded_items, ctx["ppl_gest"],
                           lin.release_counts, keep_canon=ctx["keep_canon"], suite_base=ctx["suite_base"],
                           fisher=ctx["fisher"])
    lin.habit = final
    lin.released_all += res.released
    rec = res.to_dict()
    rec.update(arm=arm, selected_classes=A.class_counts(lin, res.selected),
               budget=A.free_rider_share(lin, res.selected, ctx["items"]), n_fold_views=len(fold), n_replay_views=len(replay))
    rec["losses"] = rec["losses"][-5:] + ([rec["losses"][0]] if rec["losses"] else [])
    lin.nights.append({k: v for k, v in rec.items() if k not in ("losses", "tries")})
    save_pickle(state_path(a, arm, n), lin)
    # habit file of the night (GGUF) and its ledger
    m = bare_copy(ctx["base"])
    h = Habit(m, ncfg.capacity, ncfg.alpha)
    h.load_state(final)
    folded_all = sorted(p.id for p in list(lin.store.live.values()) + list(lin.store.reserve.values()) if p.has(Flag.FOLDED))
    write_habit_gguf(arm_dir(a, arm) / f"habit-{n:04d}.gguf", h, ctx["ckpt_sha"], n, res.committed, res.scale,
                     folded_all, lin.released_all, ctx["gates"].sha256)
    write_json(arm_dir(a, arm) / f"night_{n:04d}.json", rec)
    return {"arm": arm, "night": n, "committed": res.committed, "scale": res.scale, "folded": len(res.folded),
            "released": len(res.released), "selected": len(res.selected), "seconds": res.seconds.get("total")}


def eval_task(a: PilotArgs, arm: str, n: int) -> dict:
    ctx = with_recipe(context(a))
    lin: A.Lineage = load_pickle(state_path(a, arm, n))
    m = bare_copy(ctx["base"]).to(a.device)
    habit = None
    if lin.habit is not None:
        habit = Habit(m, ctx["ncfg"].capacity, ctx["ncfg"].alpha)
        habit.load_state(lin.habit)
    ev = ctx["eval"]
    old = old_abilities(m, ctx["data"].tok, habit, ev["canon"], ev["blimp"], ev["cloze"], ev["ppl"], ctx["base"].cfg.context,
                        ctx["data"].newline, ppl_raw=ctx["ppl_raw"], canon_rows=True)
    canon_rows = old.pop("canon_rows")
    res = evaluate_lineage(m, habit, ctx["data"].tok, lin.store, ctx["consts"], ctx["probes"], ctx["never"],
                           lin.pebble_items(), lin.pebble_cls(), n, ctx["data"].newline, ctx["calib"],
                           world_facts=ctx["world"].facts, noise=ctx["noise"], old=old)
    s = res["summary"]
    s["arm"] = arm
    s["credit_signals"] = measure(lin.credit, ks=(a.M,), nights=list(range(1, n + 1)))
    s["lifecycle"] = {"released": len(lin.released_all), "live": len(lin.store.live), "reserve": len(lin.store.reserve),
                      "reinstated": sum(d.get("reinstated", 0) for d in lin.days),
                      "writes_per_day": [d["writes_total"] for d in lin.days],
                      "nights_rejected": sum(1 for x in lin.nights if not x.get("committed"))}
    write_json(arm_dir(a, arm) / f"eval_{n:04d}.json", s)
    write_json(arm_dir(a, arm) / f"eval_{n:04d}_rows.json", res["rows"], indent=None)
    # canon per fact (issue #54): the outcomes behind old_abilities' canon EMs, for a bootstrap over facts
    write_json(arm_dir(a, arm) / f"eval_{n:04d}_canon.json", {"night": n, "rows": canon_rows}, indent=None)
    return {"arm": arm, "night": n, "RET_closed": s["classes"].get("RET", {}).get("closed_em"),
            "RET_open": s["classes"].get("RET", {}).get("open_em")}


# ----------------------------------------------------------------- the loop


def _watch_parent(ppid: int) -> None:
    """Worker initialiser: exit when the parent is gone (a killed or preempted job must not leave
    workers blocked on the task queue)."""
    import threading
    import time

    def watch() -> None:
        while True:
            if os.getppid() != ppid:
                os._exit(0)
            time.sleep(1.0)

    threading.Thread(target=watch, daemon=True).start()


def _pool(a: PilotArgs):
    if a.procs <= 1:
        return None
    return ProcessPoolExecutor(max_workers=a.procs, mp_context=get_context("spawn"), initializer=_watch_parent,
                               initargs=(os.getpid(),))


def _map(pool, fn, jobs: list[tuple]) -> list:
    if pool is None:
        return [fn(*j) for j in jobs]
    futs = [pool.submit(fn, *j) for j in jobs]
    return [f.result() for f in futs]


def run_pilot(a: PilotArgs, resume: bool = True) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = Timer()
    prog_p = out / "progress.json"
    prog = json.loads(prog_p.read_text()) if (resume and prog_p.exists()) else {"done": 0, "nights": []}
    if prog["done"]:
        print(f"resumed after night {prog['done']}", flush=True)
    write_json(out / "args.json", asdict(a))
    load_blimp(Path(a.data) / "blimp" / "blimp.jsonl", download=a.blimp_download)  # download once, before the workers
    if a.base_quant != "none" and not a.ckpt.endswith(".gguf") and not (out / f"base.{a.base_quant}.gguf").exists():
        load_base(a.ckpt, load_data(a.data, a.tokenizer_name), gates_for_job(a.gates, a.gates_sha256), a.base_quant, a.out)
    if a.phase not in ("all", "day", "night"):
        raise ValueError(f"unknown phase {a.phase!r}")
    pool = _pool(a)
    try:
        for n in range(prog["done"] + 1, a.nights + 1):
            d = n - 1
            tn = Timer()
            # 1. day passes, shared by lineages in the same state
            if prog.get("day_done", prog["done"]) < n:
                if a.phase == "night":
                    raise SystemExit(f"night {n}: its day pass has not run (phase day first)")
                groups: dict[str, list[str]] = {}
                for arm in a.arms:
                    groups.setdefault(A.day_key(load_lineage(a, arm, n - 1)), []).append(arm)
                jobs = [(a, arms_[0], n - 1, d, str(out / "days" / f"day_{d:04d}" / f"{k}.pkl")) for k, arms_ in groups.items()]
                logs = _map(pool, day_task, jobs)
                for (k, arms_), log in zip(groups.items(), logs):
                    res = load_pickle(out / "days" / f"day_{d:04d}" / f"{k}.pkl")
                    for arm in arms_:
                        lin = load_lineage(a, arm, n - 1)
                        lin.store, lin.meta = copy.deepcopy(res["store"]), copy.deepcopy(res["meta"])
                        merge(lin.credit, res["credit"])
                        lin.days.append(res["log"])
                        save_pickle(arm_dir(a, arm) / f"day_{d:04d}.pkl", lin)
                prog["day_done"] = n
                prog.setdefault("day_records", {})[str(n)] = {"day_groups": groups, "seconds": tn()}
                write_json(prog_p, prog)
                print(json.dumps({"day": d, "night": n, "groups": len(groups), "seconds": tn()}), flush=True)
                if a.phase == "day":
                    break
            elif a.phase == "day":
                break  # the day of the next night is done: its night comes next
            # 2. nights
            nres = _map(pool, night_task, [(a, arm, n, str(arm_dir(a, arm) / f"day_{d:04d}.pkl")) for arm in a.arms])
            # 3. evaluation
            eres = _map(pool, eval_task, [(a, arm, n) for arm in a.arms]) if n in a.eval_nights else []
            for arm in a.arms:
                (arm_dir(a, arm) / f"day_{d:04d}.pkl").unlink(missing_ok=True)
            day_rec = prog.get("day_records", {}).get(str(n), {})
            rec = {"night": n, "day_groups": day_rec.get("day_groups"), "day_seconds": day_rec.get("seconds"),
                   "nights": nres, "evals": eres, "seconds": tn()}
            prog["done"] = n
            prog["nights"].append(rec)
            write_json(prog_p, prog)
            print(json.dumps({"night": n, "seconds": rec["seconds"],
                              "committed": {r["arm"]: r.get("committed") for r in nres if r.get("trained", True)}}), flush=True)
            if kill_requested("night", n) and pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
                pool = None
            maybe_kill("night", n)
            if a.phase == "night":
                break
    finally:
        if pool is not None:
            pool.shutdown()
    summary = {"nights": prog["done"], "seconds": t(), "arms": a.arms}
    write_json(out / "summary.json", summary)
    return summary
