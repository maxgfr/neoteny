# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "a10g-small"
# timeout = "45m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""M5a (issue #26, docs/M5a.md): exploratory work outside the pre-registration prereg-v1.

The night that M3b found (docs/M3b.md: full habit blocks, 400 steps, canon replay in the keep
anchor at β_canon 0.5, the commit line search) was selected on the readings it was reported on,
with one seed, one night, and a commit suite too noisy (50 BLiMP pairs) and too lenient (canon items
on the replay's train frames) to pick the scale. This job reads it again with a fixed suite.

Two modes, sharing one setup:
- ``--mode confirm``: each configuration of `--configs` (M3b's names) folds, from the canonical
  base, a new draw of 256 dev facts (disjoint by fact id and entity from the 256 of M3b), once per
  seed of `--seeds`, with the line search a ∈ {1, ½, ¼} read at every a. The rule (docs/M5a.md,
  written before the jobs ran): closed-book EM ≥ 30%, canon EM and BLiMP within 3 points of the
  weights before the night, read on the night the line search commits.
- ``--mode nights``: one configuration, `--nights` consecutive nights; night k teaches and folds
  batch k (`--batch` new dev facts, disjoint from the confirmation draw), replays the pebbles folded
  on earlier nights (`L_replay` of SPEC §2.6, `--replay-views` views each) and the canon replay.
  After each night: closed-book EM on every batch so far (the retention matrix), canon EM, BLiMP,
  human perplexity, the committed a, the habit's norm; the habit file of every night is written
  and read back.

The fixed commit suite (SPEC §5.6, `neoteny.suite`): canon items on held-out question frames
(every held-out question frame of 40 canon facts disjoint from the replay pool and from the canon
facts read), 1,000 BLiMP pairs outside the 1,000 read, 500 cloze items, the 4,096-token perplexity
slice, and on later nights the facts folded on earlier nights (one held-out question frame each,
not the one read). Pass: each EM within 3 points, BLiMP within 2, perplexity ratio ≤ 1.05, as
registered; only the sizes and the frames changed.

Perplexity diagnostic: per-token NLL against the gestation model on the suite slice, a disjoint
64k-token dev slice and a 64k-token slice of the keep anchor's training text, split into newline
tokens, first tokens of a line and the rest (`neoteny.suite.nll_change_by_class`).

Issue #36 (docs/NIGHTS.md, exploratory, outside prereg-v1): nights without erosion. Behind options
whose defaults keep M5a's job:
- ``--ppl-raw``: every human-text perplexity (the suite's and the readings') on raw windows;
- ``--guard-em`` / ``--guard-blimp``: the absolute guard, a cumulative budget (points) of the
  suite's canon and cloze EM and BLiMP against the suite read on the base;
- ``--mode fisher``: the diagonal Fisher of the anchor (`neoteny.anchor`) on canon replay sequences
  and raw human windows, saved to ``--fisher``, with the penalty ½ΣFΔW² of the habits of ``--habits``;
- ``--mode grid``: the nights of ``--nights`` for each variant of ``--variants``, one after the
  other, each in its own directory. A variant is ``name:key=value,...`` with keys ``ewc`` (λ of the
  Fisher anchor), ``pn`` (per-night modules) and ``mn`` (the module's norm bound), e.g.
  ``E30:ewc=30`` or ``P05:pn,mn=0.05``. A variant run again with more nights resumes after its last
  night.

Issue #48 (docs/LR.md, exploratory, outside prereg-v1): the night's learning rate over several
nights. Behind options whose defaults keep the jobs above:
- the variant key ``lr``: the night's learning rate (default: the gates file's ``fold_lr``),
  e.g. ``LR1e-4:lr=1e-4``;
- ``--commit-scales``: the scales of the commit line search, tried from the largest (default: the
  gates file's ``commit_scales``), e.g. ``--commit-scales 1 0.75 0.5 0.375 0.25``.

    uv run scripts/launch.py jobs/m5a.py --ref <commit> -- --run m5a/confirm --mode confirm \\
        --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 <sha> \\
        --configs V24_s400_full_generative_b0.5_sh0.25 V8_s400_full_stored_b0.5_sh0.25 --seeds 0 1
    # fixture dry run:
    uv run python jobs/m5a.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out \\
        --gates-sha256 unregistered --run m5a --ckpt runs/j0/out/gest/seed0/ckpt_8.pt \\
        --gates runs/j0/out/thr/gates.derived.yaml --mode nights --fixture
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch

from neoteny.config import DayConstants
from neoteny.data.episodes import HumanText
from neoteny.day import Day
from neoteny.eval.baselines import most_frequent_values, trivial_em
from neoteny.eval.blimp import blimp_accuracy, load_blimp, sample_pairs
from neoteny.eval.metrics import cloze_items, token_nll
from neoteny.eval.probes import Probe, answer_probes
from neoteny.export.habit import file_sha256, load_habit_gguf, write_habit_gguf
from neoteny.habit import Habit, bare_copy
from neoteny.jobsutil import (Timer, device_auto, env_info, gates_for_job, load_base, load_data, load_pickle, load_torch,
                              maybe_kill, save_pickle, save_torch, write_json)
from neoteny.anchor import fisher_diag, state_penalty
from neoteny.night import Night, NightConfig, SuiteItems, run_suite, suite_perplexity, text_view
from neoteny.replay import assert_disjoint, build_keep_canon, entities_of, fact_entities, split_canon
from neoteny.store import Store
from neoteny.suite import canon_items as suite_canon_items
from neoteny.suite import nll_by_position, nll_change_by_class, token_classes, window_nll
from neoteny.world.frames import render, split_question

EXPLORATORY = ("exploratory: issue #26 (M5a), outside the pre-registration prereg-v1; the registered G1 verdict "
               "(docs/M3.md, failed) is unchanged")
EXPLORATORY_36 = ("exploratory: issue #36 (nights without erosion, docs/NIGHTS.md), outside the pre-registration "
                  "prereg-v1; the registered G1 verdict (docs/M3.md, failed) is unchanged")
EXPLORATORY_48 = ("exploratory: issue #48 (the night's learning rate over several nights, docs/LR.md), outside the "
                  "pre-registration prereg-v1; the registered G1 verdict (docs/M3.md, failed) is unchanged")
VARIANT_KEYS = {"ewc": float, "pn": bool, "mn": float, "lr": float}
CONFIG_RE = re.compile(r"V(\d+)_s(\d+)_(full|rank\d+)_(none|stored|generative|sampled)(?:_b([0-9.]+)_sh([0-9.]+))?")
N_VIEWS = 24  # pool views rendered per fact (V ≤ 24)


def parse_config(name: str) -> dict:
    """A configuration of `jobs/fold_dose.py --grid m3b` from its name."""
    m = CONFIG_RE.fullmatch(name)
    if not m:
        raise SystemExit(f"not a configuration name: {name!r} (e.g. V24_s400_full_generative_b0.5_sh0.25)")
    kind = m.group(4)
    if (kind == "none") != (m.group(5) is None):
        raise SystemExit(f"{name}: β_canon and share go with a replay kind, and only with one")
    return {"name": name, "views": int(m.group(1)), "steps": int(m.group(2)), "capacity": m.group(3), "replay": kind,
            "beta_canon": float(m.group(5) or 0.0), "canon_share": float(m.group(6) or 0.0)}


# ----------------------------------------------------------------- fact draws


def eligible_dev_facts(world, bank) -> list:
    """The dev facts G1 draws from (a held-out question frame and a train statement frame)."""
    return [f for f in world.facts if bank.get(f.relation, "question", "heldout") and bank.get(f.relation, "statement", "train")]


def m3b_facts(eligible: list, seed: int = 0, n: int = 256) -> list:
    """The facts that `jobs/fold_dose.py` folded with `--seed seed --n-facts n` (M3b, G1): its first
    draw from `random.Random(seed)` is the shuffle of the eligible facts."""
    facts = list(eligible)
    random.Random(seed).shuffle(facts)
    return facts[:n]


def m5a_pool(eligible: list, exclude: list, draw: int) -> list:
    """Eligible facts sharing no fact id and no entity with `exclude`, in the order of draw `draw`."""
    ids, ents = {f.id for f in exclude}, entities_of(exclude)
    pool = [f for f in eligible if f.id not in ids and not (fact_entities(f) & ents)]
    random.Random(f"m5a-draw:{draw}").shuffle(pool)
    return pool


def fact_material(f, bank, draw: int) -> dict:
    """What is taught and read for one fact, from its own seeded stream: the taught statement (a
    train frame), N_VIEWS pool views (train frames), the probe (a held-out question frame) and the
    suite item of later nights (another held-out question frame when there is one)."""
    rng = random.Random(f"m5a-fact:{draw}:{f.id}")
    st = rng.choice(bank.get(f.relation, "statement", "train"))
    frs = bank.train(f.relation)
    order = rng.sample(frs, len(frs))
    views = [render(order[k % len(order)].text, f.entity_name, f.value) for k in range(N_VIEWS)]
    qs = bank.get(f.relation, "question", "heldout")
    q = rng.choice(qs)
    q2 = rng.choice([x for x in qs if x.id != q.id] or qs)
    return {"fact": f, "statement": render(st.text, f.entity_name, f.value), "views": views,
            "question": split_question(render(q.text, f.entity_name, f.value)), "question_frame": q.id,
            "suite_question": split_question(render(q2.text, f.entity_name, f.value)), "suite_frame": q2.id}


def parse_variant(spec: str) -> dict:
    """``name:key=value,...`` (keys of VARIANT_KEYS; a bare key is a flag) -> {name, ewc, pn, mn, lr}."""
    name, _, body = spec.partition(":")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise SystemExit(f"variant name {name!r}: letters, digits, '_', '.', '-'")
    v = {"name": name, "ewc": 0.0, "pn": False, "mn": None, "lr": None}
    for part in filter(None, body.split(",")):
        k, eq, val = part.partition("=")
        if k not in VARIANT_KEYS:
            raise SystemExit(f"variant {spec!r}: unknown key {k!r} ({', '.join(VARIANT_KEYS)})")
        v[k] = True if VARIANT_KEYS[k] is bool and not eq else VARIANT_KEYS[k](val)
    if v["mn"] is not None and not v["pn"]:
        raise SystemExit(f"variant {spec!r}: mn bounds the per-night module, it needs pn")
    if v["lr"] is not None and not v["lr"] > 0:
        raise SystemExit(f"variant {spec!r}: lr must be positive")
    return v


def commit_scales(spec: list[float] | None, default) -> tuple[float, ...]:
    """The line search's scales, largest first (the night commits the first that passes)."""
    scales = tuple(float(x) for x in (spec if spec else default))
    if not scales or any(not 0 < x <= 1 for x in scales) or len(set(scales)) != len(scales):
        raise SystemExit(f"commit scales {scales}: distinct values in (0, 1]")
    return tuple(sorted(scales, reverse=True))


def tag_of(a, v: dict | None) -> str:
    """The exploratory tag of a nights run: issue #48 when it changes the learning rate or the
    scales, issue #36 for its other variants, M5a otherwise."""
    if getattr(a, "commit_scales", None) or (v is not None and v.get("lr") is not None):
        return EXPLORATORY_48
    return EXPLORATORY_36 if v is not None else EXPLORATORY


def suite_item(tok, prompt: str, answer: str) -> dict:
    from neoteny.config import BOS

    return {"prompt_ids": [BOS] + tok.encode(prompt), "answer": answer, "max_new": len(tok.encode(" " + answer)) + 1}


# ----------------------------------------------------------------- the job


class Setup:
    """Everything both modes read: data, base, eval sets, suite, replay pools, perplexity slices."""

    def __init__(self, a, out: Path) -> None:
        self.a = a
        self.out = out
        self.g = gates_for_job(a.gates, a.gates_sha256)
        self.dev = device_auto(a.device)
        self.data = data = load_data(a.data, a.tokenizer_name)
        self.base, self.base_sha, self.base_file = load_base(a.ckpt, data, self.g, a.base_quant, out)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.ctx = self.base.cfg.context
        self.consts = DayConstants.from_gates(self.g, live_cap=1 << 30, reserve_cap=1 << 30)
        tok, bank = data.tok, data.bank
        t = Timer()

        # facts: M3b's 256 are excluded by fact id and entity; the confirmation batch comes first,
        # the nights' batches after it
        eligible = eligible_dev_facts(data.world("dev"), bank)
        self.excluded = m3b_facts(eligible, a.exclude_seed, a.exclude_n)
        self.pool = m5a_pool(eligible, self.excluded, a.draw)
        assert_disjoint(self.pool, self.excluded, "M5a draw against M3b's facts")
        self.mfv = most_frequent_values(data.world("train").facts)

        # canon EM: 200 canon facts of this draw, one held-out question frame each
        crng = random.Random(f"m5a-canon:{a.draw}")
        canon_world = list(data.world("canon").facts)
        self.canon_facts = crng.sample(canon_world, min(a.canon, len(canon_world)))
        self.canon_probes = []
        for f in self.canon_facts:
            frs = bank.get(f.relation, "question", "heldout")
            if frs:
                prompt, answer = split_question(render(crng.choice(frs).text, f.entity_name, f.value))
                self.canon_probes.append(Probe(f.id, "CANON", f.id, "question", prompt, answer, f.relation))

        # replay and suite splits of the canon world, disjoint from the canon EM facts and each other
        self.replay_facts, self.suite_facts = split_canon(canon_world, self.canon_facts, a.suite_canon, a.draw)
        assert_disjoint(self.replay_facts, self.canon_facts, "replay against canon EM")
        assert_disjoint(self.suite_facts, self.replay_facts, "suite against replay")
        blimp_all = load_blimp(Path(a.data) / "blimp" / "blimp.jsonl")
        self.blimp = sample_pairs(blimp_all, a.blimp, 0)  # M3b's 1,000 pairs (seed 0)
        read_pairs = {(p["good"], p["bad"]) for p in self.blimp}
        rest = [p for p in blimp_all if (p["good"], p["bad"]) not in read_pairs]
        suite_canon = suite_canon_items(self.suite_facts, bank, tok, random.Random(f"m5a-suite:{a.draw}"),
                                        a.suite_canon_frames, a.suite_canon_per_fact)
        heldout_frames = {fr.id for fr in bank.frames if fr.split == "heldout"}
        dev_toks = np.asarray(data.human_tokens("dev"), dtype=np.int64)
        self.suite = SuiteItems(suite_canon, sample_pairs(rest, a.suite_blimp, 1),
                                cloze_items(tok, data.human_docs("dev", 4000), a.suite_cloze, seed=0),
                                dev_toks[: a.suite_ppl], self.ctx, record_bits=True, ppl_raw=a.ppl_raw)
        self.human = HumanText(data.human_tokens("train"), data.newline)

        # gestation readings of the perplexity slices
        self.gm = bare_copy(self.base).to(self.dev).eval()
        train_toks = np.asarray(data.human_tokens("train")[: a.ppl_diag], dtype=np.int64)
        self.slices = {"suite": dev_toks[: a.suite_ppl], "dev64k": dev_toks[a.suite_ppl : a.suite_ppl + a.ppl_diag],
                       "train64k": train_toks}
        self.slices = {k: v for k, v in self.slices.items() if len(v) > 1}
        self.gest_nll, self.classes = {}, {}
        for k, v in self.slices.items():
            self.gest_nll[k], tgt = self.nll(self.gm, v)
            self.classes[k] = token_classes(tgt, data.newline)
        if a.ppl_raw:
            self.ppl_gest = suite_perplexity(self.gm, self.suite) if len(self.suite.ppl_tokens) > 1 else float("nan")
        else:
            self.ppl_gest = float(math.exp(self.gest_nll["suite"].mean())) if "suite" in self.gest_nll else float("nan")
        self.pools: dict = {}
        self.info = {
            "exploratory": EXPLORATORY, "draw": a.draw, "excluded_m3b_facts": len(self.excluded),
            "pool_facts": len(self.pool), "canon_em_facts": len(self.canon_facts), "canon_probes": len(self.canon_probes),
            "replay_facts": len(self.replay_facts), "suite_facts": len(self.suite_facts),
            "suite_items": {"canon": len(self.suite.canon), "canon_frames": a.suite_canon_frames,
                            "canon_frames_heldout": all(it["frame"] in heldout_frames for it in self.suite.canon),
                            "blimp": len(self.suite.blimp), "cloze": len(self.suite.cloze),
                            "ppl_tokens": int(len(self.suite.ppl_tokens))},
            "blimp_read": len(self.blimp), "ppl_gest": self.ppl_gest,
            "ppl_convention": "raw windows" if a.ppl_raw else "BOS + 255 tokens",
            "ppl_slices": {k: int(len(v)) for k, v in self.gest_nll.items()},
            "base": str(self.base_file), "base_sha256": self.base_sha, "gates_sha256": self.g.sha256,
            "gates_registered": self.g.registered, "env": env_info(), "seconds": t(),
        }

    # ------------------------------------------------------------- pieces
    def nll(self, model, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-token NLL of a human slice and the tokens scored: BOS + 255 tokens (M5a), or raw
        windows with `--ppl-raw` (issue #36)."""
        if self.a.ppl_raw:
            nll, _, tgt = window_nll(model, tokens, self.ctx, bos=False)
            return nll, tgt
        nll = token_nll(model, tokens, self.ctx)
        return nll, np.asarray(tokens[: len(nll)])

    def suite_base(self) -> dict:
        """The suite read on the base (the absolute guard's reference, issue #36)."""
        if not hasattr(self, "_suite_base"):
            self._suite_base = run_suite(self.gm, self.data.tok, self.suite, [], self.data.newline)
        return self._suite_base

    def fisher(self, path: Path, kind: str, seed: int) -> tuple[dict, dict]:
        """The diagonal Fisher of the anchor at the base (`neoteny.anchor`): `--fisher-canon` canon
        replay sequences of `kind` and `--fisher-human` raw human windows; loaded from `path` when
        it exists, computed and saved there otherwise."""
        if not hasattr(self, "_fisher"):
            if path.exists():
                d = load_torch(path)
                self._fisher = ({k: v.to(self.dev) for k, v in d["fisher"].items()}, d["info"])
            else:
                t = Timer()
                m = bare_copy(self.base).to(self.dev).eval()
                h = Habit(m, "full")
                canon = self.keep_canon(kind, seed)[: self.a.fisher_canon]
                hrng = np.random.default_rng(self.a.fisher_seed)
                human = [self.human.window(hrng, self.ctx).tolist() for _ in range(self.a.fisher_human)]
                F, info = fisher_diag(m, h, {"canon": canon, "human": human}, self.dev, seed=self.a.fisher_seed)
                info = {"groups": info, "canon_kind": kind, "seed": self.a.fisher_seed, "seconds": t(),
                        "trace": float(sum(float(v.sum()) for v in F.values())), "numbers": int(sum(v.numel() for v in F.values())),
                        "base_sha256": self.base_sha, "exploratory": EXPLORATORY_36}
                save_torch(path, {"fisher": {k: v.cpu() for k, v in F.items()}, "info": info})
                self._fisher = (F, info)
            print("FISHER", json.dumps(self._fisher[1]), flush=True)
        return self._fisher

    def keep_canon(self, kind: str, seed: int):
        if kind == "none":
            return None
        if (kind, seed) not in self.pools:
            t = Timer()
            seqs, info = build_keep_canon(kind, self.replay_facts, self.data.bank, self.data.tok, self.data.newline,
                                          self.ctx, self.a.canon_seqs, seed, model=self.gm)
            info["seconds"] = t()
            self.pools[(kind, seed)] = (seqs, info)
            print("POOL", json.dumps(info), flush=True)
        return self.pools[(kind, seed)][0]

    def night_config(self, c: dict, seed: int, v: dict | None = None) -> NightConfig:
        g = self.g
        v = v or {}
        lr = v.get("lr") if v.get("lr") is not None else g["fold_lr"]
        return NightConfig(steps=c["steps"], capacity=c["capacity"], lr=float(lr), beta=g["beta_keep"],
                           kl_ce=g["kl_to_ce"], norm_anchor=g["norm_anchor"], batch=tuple(g["fold_batch"]),
                           scales=commit_scales(self.a.commit_scales, g["commit_scales"]), human_len=self.ctx,
                           teacher_topk=self.a.teacher_topk,
                           seed=seed, commit=True, release_mode="none", canon_beta=c["beta_canon"],
                           canon_share=c["canon_share"], probe_all_scales=True,
                           guard_em_points=self.a.guard_em / 100, guard_blimp_points=self.a.guard_blimp / 100,
                           ewc_lambda=v.get("ewc", 0.0), per_night=v.get("pn", False), module_norm=v.get("mn"))

    def teach(self, day: Day, mats: list[dict], label: str) -> list[dict]:
        for m in mats:
            m["pid"] = day.teach("", m["statement"], "world")
            prompt, answer = m["question"]
            m["probe"] = Probe(m["fact"].id, label, m["fact"].id, "question", prompt, answer, m["fact"].relation)
            m["batch"] = label
        return mats

    def trivial(self, mats: list[dict]) -> float:
        return float(np.mean(trivial_em([m["fact"].relation for m in mats], [m["question"][1] for m in mats], self.mfv)))

    def read(self, model, batches: dict[str, list[dict]], ppl: bool = False) -> dict:
        """Closed-book EM per batch, canon EM, BLiMP on the pairs read; with `ppl`, the perplexity
        slices against the gestation model, by token class."""
        probes = [m["probe"] for ms in batches.values() for m in ms] + self.canon_probes
        rows = answer_probes(model, self.data.tok, Store(), self.consts, probes, self.data.newline, readings=("closed",))
        out = {"closed_em": {}, "canon_em": float("nan")}
        for label in batches:
            v = [r["closed"] for r in rows if r["cls"] == label]
            out["closed_em"][label] = float(np.mean(v)) if v else float("nan")
        cn = [r["closed"] for r in rows if r["cls"] == "CANON"]
        out["canon_em"] = float(np.mean(cn)) if cn else float("nan")
        out["blimp"] = blimp_accuracy(model, self.data.tok, self.blimp)["accuracy"] if self.blimp else float("nan")
        if ppl:
            out["ppl"] = {k: nll_change_by_class(self.gest_nll[k], self.nll(model, v)[0], self.classes[k])
                          for k, v in self.slices.items()}
        return out

    def passes(self, r: dict, before: dict, label: str) -> bool:
        keep = self.g["g1_keep_points"] / 100
        return bool(r["closed_em"][label] >= self.g["g1_closed_em"] and abs(r["canon_em"] - before["canon_em"]) <= keep + 1e-9
                    and before["blimp"] - r["blimp"] <= keep + 1e-9)


def habit_norms(h: Habit) -> dict:
    """||ΔW||_F / ||W||_F per adapted matrix (mean and max) and over all of them together."""
    per = h.norms()
    num = den = 0.0
    with torch.no_grad():
        for i in h.blocks:
            for t in h.targets:
                num += float(torch.linalg.matrix_norm(h.delta(i, t).float())) ** 2
                den += float(torch.linalg.matrix_norm(h.base_weight(i, t).float())) ** 2
    return {"ratio_mean": float(np.mean(list(per.values()))), "ratio_max": float(max(per.values())),
            "ratio_all": math.sqrt(num / den) if den else float("nan")}


def strip_bits(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "blimp_bits"}


def tries_out(res) -> list[dict]:
    return [{"a": tr["a"], "after": tr.get("probe"), "suite_ok": tr["suite_ok"], "need_ok": tr["need_ok"],
             "fails": tr["fails"], "need": tr["need"], "suite": strip_bits(tr["suite"]),
             "blimp_paired": tr.get("blimp_paired")} for tr in res.tries]


# ----------------------------------------------------------------- confirm


def run_confirm(S: Setup, configs: list[dict], seeds: list[int]) -> None:
    a, out = S.a, S.out
    mats = [fact_material(f, S.data.bank, a.draw) for f in S.pool[: a.n_facts]]
    store = Store()
    day = Day(bare_copy(S.base), store, S.consts, S.data.tok, newline_id=S.data.newline, clock=1_700_000_000)
    S.teach(day, mats, "batch")
    batches = {"batch": mats}
    before = S.read(S.gm, batches, ppl=True)
    setup = dict(S.info, mode="confirm", n_facts=len(mats), trivial_em=S.trivial(mats), before=before,
                 facts=[m["fact"].id for m in mats])
    write_json(out / "m5a_setup.json", setup)
    print("M5A SETUP", json.dumps({k: v for k, v in setup.items() if k not in ("facts", "env", "before")}), flush=True)
    pids = [m["pid"] for m in mats]
    k = 0
    for c in configs:
        for seed in seeds:
            k += 1
            name = f"{c['name']}_seed{seed}"
            dst = out / f"{name}.json"
            if dst.exists():
                print(f"{name}: done before", flush=True)
                continue
            t = Timer()
            night = Night(S.base, S.data.tok, S.night_config(c, seed), S.consts, S.dev, S.data.newline)
            fold = [text_view(m["pid"], S.data.tok.encode(v), S.data.newline) for m in mats for v in m["views"][: c["views"]]]

            def on_scale(sc, model, habit):
                r = S.read(model, batches)
                r["pass"] = S.passes(r, before, "batch")
                return r

            res, final = night.run(1, store.clone(), fold, [], S.human, None, S.suite, [], S.ppl_gest, {},
                                   keep_canon=S.keep_canon(c["replay"], seed), on_scale=on_scale)
            scales = tries_out(res)
            chosen = next((x for x in scales if x["a"] == res.scale), None) if res.committed else None
            m, h = night.model_with(final)
            after = S.read(m, batches, ppl=True) if res.committed else before
            r = dict(c, seed=seed, exploratory=EXPLORATORY, before=before, seconds=t(), night_seconds=res.seconds,
                     suite_before=strip_bits(res.suite_before), need_before=res.need_before, scales=scales,
                     commit_on={"committed": res.committed, "a": res.scale if res.committed else 0.0, "after": after,
                                "pass": bool(chosen and chosen["after"]["pass"]),
                                "fails": chosen["fails"] if chosen else None},
                     at_half=next((x["after"] for x in scales if x["a"] == 0.5), None),
                     habit_norms=habit_norms(h), norm_anchor_hits=res.norm_anchor_hits, losses=res.losses[-3:],
                     folded=len(res.folded), pids=len(pids))
            write_json(dst, r)
            print("M5A CONFIRM", json.dumps({kk: r[kk] for kk in ("name", "seed", "seconds")} |
                                            {"a": r["commit_on"]["a"], "pass": r["commit_on"]["pass"],
                                             "after": {kk: vv for kk, vv in after.items() if kk != "ppl"}}), flush=True)
            maybe_kill("config", k)
    results = [json.loads((out / f"{c['name']}_seed{s}.json").read_text()) for c in configs for s in seeds]
    per = {}
    for c in configs:
        rs = [r for r in results if r["name"] == c["name"]]
        per[c["name"]] = {
            "confirmed": all(r["commit_on"]["pass"] for r in rs),
            "seeds": {str(r["seed"]): {"a": r["commit_on"]["a"], "pass": r["commit_on"]["pass"],
                                       "closed_em": r["commit_on"]["after"]["closed_em"]["batch"],
                                       "canon_em": r["commit_on"]["after"]["canon_em"], "blimp": r["commit_on"]["after"]["blimp"],
                                       "at_half": r["at_half"]} for r in rs},
            "mean_closed_em": float(np.mean([r["commit_on"]["after"]["closed_em"]["batch"] for r in rs])),
            "seeds_passing": sum(r["commit_on"]["pass"] for r in rs),
        }
    best = sorted(per, key=lambda n: (-per[n]["confirmed"], -per[n]["seeds_passing"], -per[n]["mean_closed_em"]))
    summary = {"exploratory": EXPLORATORY, "rule": "closed EM >= 30%, canon EM and BLiMP within 3 points of the weights "
               "before the night, read on the night the line search commits, on every seed",
               "before": {k: v for k, v in before.items() if k != "ppl"}, "configs": per, "best": best[0] if best else None,
               "any_confirmed": any(p["confirmed"] for p in per.values()), "setup": {k: v for k, v in setup.items() if k != "facts"}}
    write_json(out / "m5a_confirm.json", summary)
    print("M5A CONFIRM SUMMARY", json.dumps({k: v for k, v in summary.items() if k not in ("setup",)}), flush=True)


# ----------------------------------------------------------------- nights


def run_nights(S: Setup, c: dict, seed: int, v: dict | None = None, nd: Path | None = None) -> dict:
    """The nights of `--nights` (M5a), or of one variant of issue #36 (`v`, in `nd`)."""
    a, out = S.a, S.out
    nd = nd or out
    tok, nl = S.data.tok, S.data.newline
    tag = tag_of(a, v)
    fisher = S.fisher(Path(a.fisher), c["replay"], seed)[0] if v is not None and (v["ewc"] > 0 or a.fisher) else None
    suite_base = S.suite_base() if (a.guard_em > 0 or a.guard_blimp > 0) else None
    batches: dict[str, list[dict]] = {}
    for k in range(1, a.nights + 1):
        lo = a.n_facts + (k - 1) * a.batch
        fs = S.pool[lo : lo + a.batch]
        if len(fs) < a.batch:
            raise SystemExit(f"the draw has {len(S.pool)} facts, night {k} needs {lo + a.batch}")
        batches[f"N{k}"] = [fact_material(f, S.data.bank, a.draw) for f in fs]
    ids = [m["fact"].id for ms in batches.values() for m in ms]
    assert len(set(ids)) == len(ids)
    store = Store()
    # every batch is taught on its own night; the probes exist from the start so that night 0 reads them all
    for label, ms in batches.items():
        for m in ms:
            prompt, answer = m["question"]
            m["probe"] = Probe(m["fact"].id, label, m["fact"].id, "question", prompt, answer, m["fact"].relation)
    setup_p = nd / "setup.json"
    if setup_p.exists():
        setup = json.loads(setup_p.read_text())
        before = setup["before"]
        missing = {lb: ms for lb, ms in batches.items() if lb not in before["closed_em"]}
        if missing:  # the same run continued with more nights: read the new batches before any night
            before["closed_em"].update(S.read(S.gm, missing)["closed_em"])
            setup["trivial_em"].update({lb: S.trivial(ms) for lb, ms in missing.items()})
            setup["batches"].update({lb: [m["fact"].id for m in ms] for lb, ms in missing.items()})
            setup["nights"] = a.nights
            write_json(setup_p, setup)
    else:
        before = S.read(S.gm, batches, ppl=True)
        setup = dict(S.info, mode="nights", config=c, seed=seed, nights=a.nights, batch=a.batch,
                     replay_views=a.replay_views, before=before,
                     trivial_em={lb: S.trivial(ms) for lb, ms in batches.items()},
                     batches={lb: [m["fact"].id for m in ms] for lb, ms in batches.items()})
        if v is not None:
            setup.update(exploratory=tag, variant=v, guard_points={"em": a.guard_em, "blimp": a.guard_blimp},
                         suite_base=strip_bits(suite_base) if suite_base else None)
        ncfg = S.night_config(c, seed, v)
        setup.update(fold_lr=ncfg.lr, commit_scales=list(ncfg.scales))
        write_json(setup_p, setup)
    print("M5A NIGHTS SETUP", json.dumps({k: v for k, v in setup.items() if k not in ("batches", "env", "before")}), flush=True)
    prev, folded_labels, rows = None, [], []
    for k in range(1, a.nights + 1):
        label = f"N{k}"
        dst = nd / f"night-{k:02d}.json"
        if dst.exists():  # resume: the store and the habit after that night
            r = json.loads(dst.read_text())
            store = load_pickle(nd / f"store-{k:02d}.pkl")
            prev = load_torch(nd / f"habit_state-{k:02d}.pt")
            for m, pid in zip(batches[label], r["pids"]):
                m["pid"] = pid
            if r["committed"]:
                folded_labels.append(label)
            rows.append(r)
            print(f"night {k}: done before", flush=True)
            continue
        t = Timer()
        day = Day(bare_copy(S.base), store, S.consts, tok, newline_id=nl, clock=1_700_000_000 + 86_400 * k)
        S.teach(day, batches[label], label)
        fold = [text_view(m["pid"], tok.encode(v), nl) for m in batches[label] for v in m["views"][: c["views"]]]
        earlier = [m for lb in folded_labels for m in batches[lb]]
        replay = [text_view(m["pid"], tok.encode(v), nl) for m in earlier for v in m["views"][: a.replay_views]]
        folded_items = [suite_item(tok, *m["suite_question"]) for m in earlier]
        seen = {lb: batches[lb] for lb in batches if int(lb[1:]) <= k}
        night = Night(S.base, tok, S.night_config(c, seed, v), S.consts, S.dev, nl)

        def on_scale(sc, model, habit, seen=seen):
            return S.read(model, seen)

        res, final = night.run(k, store, fold, replay, S.human, prev, S.suite, folded_items, S.ppl_gest, {},
                               keep_canon=S.keep_canon(c["replay"], seed), on_scale=on_scale,
                               suite_base=suite_base, fisher=fisher)
        m, h = night.model_with(final)
        after = S.read(m, batches, ppl=True)
        nd.mkdir(parents=True, exist_ok=True)
        hdir = nd / "habits"
        hdir.mkdir(parents=True, exist_ok=True)
        hp = write_habit_gguf(hdir / f"habit-{k:04d}.gguf", h, S.base_sha, k, res.committed, res.scale if res.committed else 0.0,
                              res.folded, res.released, S.g.sha256)
        mb = bare_copy(S.base).to(S.dev).eval()
        hb = Habit(mb, c["capacity"])
        load_habit_gguf(hp, hb)
        readback = S.read(mb, batches)
        if res.committed:
            folded_labels.append(label)
        r = dict(night=k, config=c["name"], seed=seed, exploratory=tag, committed=res.committed,
                 a=res.scale if res.committed else 0.0, folded=len(res.folded), replay_pebbles=len(earlier),
                 replay_views=len(replay), suite_folded_items=len(folded_items), pids=[m["pid"] for m in batches[label]],
                 suite_before=strip_bits(res.suite_before), need_before=res.need_before, need_after=res.need_after,
                 scales=tries_out(res), after=after, readback=readback, habit_norms=habit_norms(h),
                 norm_anchor_hits=res.norm_anchor_hits, habit_file={"path": str(hp), "sha256": file_sha256(hp),
                                                                    "bytes": hp.stat().st_size},
                 losses=res.losses[-3:], night_seconds=res.seconds, seconds=t())
        if v is not None:
            r["variant"] = v
            r["module_norms"] = habit_norms_of(night, final, prev) if v["pn"] else None
            if fisher is not None:
                r["ewc_penalty"] = state_penalty(fisher, final)
        save_torch(nd / f"habit_state-{k:02d}.pt", final)
        save_pickle(nd / f"store-{k:02d}.pkl", store)
        write_json(dst, r)
        prev = final
        rows.append(r)
        print("M5A NIGHT", json.dumps({kk: r[kk] for kk in ("night", "committed", "a", "seconds", "norm_anchor_hits")} |
                                      {"after": {kk: vv for kk, vv in after.items() if kk != "ppl"},
                                       "norms": r["habit_norms"]}), flush=True)
        maybe_kill("night", k)
    labels = list(batches)
    summary = {"exploratory": tag, "config": c, "seed": seed, "before": {kk: vv for kk, vv in before.items() if kk != "ppl"},
               "retention": [{"night": r["night"], "a": r["a"], "committed": r["committed"],
                              **{lb: r["after"]["closed_em"].get(lb) for lb in labels},
                              "canon_em": r["after"]["canon_em"], "blimp": r["after"]["blimp"],
                              "ppl_suite": r["after"]["ppl"].get("suite", {}).get("ppl_after"),
                              "norm_all": r["habit_norms"]["ratio_all"], "norm_max": r["habit_norms"]["ratio_max"],
                              "ewc_penalty": r.get("ewc_penalty")}
                             for r in rows],
               "setup": {kk: vv for kk, vv in setup.items() if kk not in ("batches",)}}
    if v is not None:
        summary["variant"] = v
        summary["own_night"] = {f"N{r['night']}": r["after"]["closed_em"].get(f"N{r['night']}") for r in rows}
    write_json(nd / ("nights.json" if v is not None else "m5a_nights.json"), summary)
    print("M5A NIGHTS SUMMARY" if v is None else f"NIGHTS SUMMARY {v['name']}", json.dumps(summary["retention"]), flush=True)
    return summary


def habit_norms_of(night: Night, final: dict, prev: dict | None) -> dict:
    """||ΔW||_F / ||W||_F of the night's own module (final - prev), for per-night modules."""
    mod = {k: final[k] - (prev[k] if prev is not None else 0.0) for k in final}
    _, h = night.model_with(mod)
    return habit_norms(h)


def run_fisher(S: Setup, c: dict, seed: int, habits: list[str]) -> None:
    """The anchor's Fisher (saved to --fisher) and the penalty ½ΣFΔW² of earlier habits."""
    F, info = S.fisher(Path(S.a.fisher), c["replay"], seed)
    rows = {}
    for p in habits:
        st = load_torch(p)
        rows[p] = {"penalty": state_penalty(F, st), "norm_sq": float(sum(float(v.float().pow(2).sum()) for v in st.values()))}
    flat = torch.cat([v.flatten() for v in F.values()])
    q = torch.quantile(flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:1_000_000].to(flat.device)].float(),
                       torch.tensor([0.5, 0.9, 0.99, 0.999], device=flat.device))
    res = {"exploratory": EXPLORATORY_36, "config": c, "info": info, "habits": rows, "mean": float(flat.mean()),
           "quantiles": {"0.5": float(q[0]), "0.9": float(q[1]), "0.99": float(q[2]), "0.999": float(q[3])}}
    write_json(S.out / "fisher.json", res)
    print("FISHER DONE", json.dumps(res), flush=True)


def run_grid(S: Setup, c: dict, seed: int, variants: list[dict]) -> None:
    """Issue #36: the nights of each variant, one after the other, in their own directories."""
    out = {}
    for v in variants:
        print(f"== variant {v['name']}", json.dumps(v), flush=True)
        out[v["name"]] = run_nights(S, c, seed, v, S.out / v["name"])
    issue48 = bool(S.a.commit_scales) or any(x.get("lr") is not None for x in variants)
    write_json(S.out / "grid.json", {"exploratory": EXPLORATORY_48 if issue48 else EXPLORATORY_36, "config": c, "seed": seed,
                                     "nights": S.a.nights,
                                     "commit_scales": list(commit_scales(S.a.commit_scales, S.g["commit_scales"])),
                                     "guard_points": {"em": S.a.guard_em, "blimp": S.a.guard_blimp},
                                     "ppl_raw": S.a.ppl_raw, "variants": out})
    print("GRID DONE", flush=True)


def run_ppl(a, out: Path) -> None:
    """The perplexity diagnostic (docs/M5a.md): per-token NLL of the gestation model and of each
    habit in `--habits`, on three slices, read with BOS + seq_len - 1 tokens (the suite's and
    M2's perplexity) and as raw windows (the format of gestation's human batches and of the keep
    anchor), by window position and by token class."""
    g = gates_for_job(a.gates, a.gates_sha256)
    dev = device_auto(a.device)
    data = load_data(a.data, a.tokenizer_name)
    base, base_sha, _ = load_base(a.ckpt, data, g, a.base_quant, out)
    ctx = base.cfg.context
    dev_toks = np.asarray(data.human_tokens("dev"), dtype=np.int64)
    slices = {"suite": dev_toks[: a.suite_ppl], "dev64k": dev_toks[a.suite_ppl : a.suite_ppl + a.ppl_diag],
              "train64k": np.asarray(data.human_tokens("train")[: a.ppl_diag], dtype=np.int64)}
    gm = bare_copy(base).to(dev).eval()
    ref = {(k, bos): window_nll(gm, v, ctx, bos) for k, v in slices.items() for bos in (True, False)}
    res = {"exploratory": EXPLORATORY, "base_sha256": base_sha, "gestation": {}, "habits": {}}
    for (k, bos), (nll, pos, tgt) in ref.items():
        res["gestation"][f"{k}/{'bos' if bos else 'raw'}"] = {"tokens": len(nll), "ppl": float(math.exp(nll.mean()))}
    for path in a.habits:
        m = bare_copy(base).to(dev).eval()
        h = Habit(m, "full")
        h.load_state(load_torch(path))
        r = {}
        for (k, bos), (nll0, pos, tgt) in ref.items():
            nll1, pos1, _ = window_nll(m, slices[k], ctx, bos)
            assert len(nll1) == len(nll0) and (pos1 == pos).all()
            cls = token_classes(tgt, data.newline)
            # token_classes looks at the previous token of the target sequence, which is the window's
            # previous target: close enough for the newline / line-start split
            r[f"{k}/{'bos' if bos else 'raw'}"] = {"by_class": nll_change_by_class(nll0, nll1, cls),
                                                   "by_position": nll_by_position(nll0, nll1, pos)}
        res["habits"][path] = r
        print("M5A PPL", path, json.dumps({kk: (round(v["by_class"]["ppl_before"], 2), round(v["by_class"]["ppl_after"], 2))
                                           for kk, v in r.items()}), flush=True)
    write_json(out / "m5a_ppl.json", res)
    print("M5A PPL DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--gates-sha256", default=None)
    ap.add_argument("--base-quant", default="q8_0", choices=["q8_0", "f16", "f32", "none"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--mode", required=True, choices=("confirm", "nights", "ppl", "fisher", "grid"))
    ap.add_argument("--habits", nargs="*", default=[], help="--mode ppl and fisher: habit_state.pt files to read")
    ap.add_argument("--variants", nargs="*", default=[], help="--mode grid: name:key=value,... (ewc, pn, mn)")
    ap.add_argument("--ppl-raw", action="store_true", help="human perplexity on raw windows (issue #36)")
    ap.add_argument("--guard-em", type=float, default=0.0, help="absolute guard: canon and cloze EM budget, points (0: off)")
    ap.add_argument("--guard-blimp", type=float, default=0.0, help="absolute guard: BLiMP budget, points (0: off)")
    ap.add_argument("--fisher", default="", help="the anchor's Fisher: loaded when it exists, else computed and saved")
    ap.add_argument("--fisher-canon", type=int, default=256, help="canon replay sequences of the Fisher")
    ap.add_argument("--fisher-human", type=int, default=256, help="raw human windows of the Fisher")
    ap.add_argument("--fisher-seed", type=int, default=0)
    ap.add_argument("--commit-scales", type=float, nargs="+", default=None,
                    help="scales of the commit line search, largest first (issue #48; default: the gates file's)")
    ap.add_argument("--configs", nargs="+", default=["V24_s400_full_generative_b0.5_sh0.25"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--draw", type=int, default=1, help="the dev-fact and canon draw (M3b's facts are excluded)")
    ap.add_argument("--exclude-seed", type=int, default=0, help="seed of the fold_dose draw to exclude (M3b: 0)")
    ap.add_argument("--exclude-n", type=int, default=256)
    ap.add_argument("--n-facts", type=int, default=256, help="facts of the confirmation batch")
    ap.add_argument("--nights", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256, help="new facts per night (--mode nights)")
    ap.add_argument("--replay-views", type=int, default=4, help="views of each earlier pebble in L_replay")
    ap.add_argument("--canon", type=int, default=200)
    ap.add_argument("--blimp", type=int, default=1000)
    ap.add_argument("--teacher-topk", type=int, default=64)
    ap.add_argument("--canon-seqs", type=int, default=512)
    ap.add_argument("--suite-canon", type=int, default=40)
    ap.add_argument("--suite-canon-frames", default="heldout", choices=("train", "heldout"))
    ap.add_argument("--suite-canon-per-fact", type=int, default=0, help="0: every held-out question frame")
    ap.add_argument("--suite-blimp", type=int, default=1000)
    ap.add_argument("--suite-cloze", type=int, default=500)
    ap.add_argument("--suite-ppl", type=int, default=4096)
    ap.add_argument("--ppl-diag", type=int, default=65536, help="tokens of the dev and train slices of the perplexity diagnostic")
    ap.add_argument("--fixture", action="store_true", help="fixture sizes (dry run)")
    a = ap.parse_args()
    if a.fixture:
        a.exclude_n, a.n_facts, a.batch, a.nights, a.canon, a.blimp = 8, 8, 4, min(a.nights, 3), 8, 20
        a.suite_canon, a.suite_blimp, a.suite_cloze, a.canon_seqs, a.ppl_diag = 4, 10, 4, 8, 512
        a.fisher_canon, a.fisher_human = min(a.fisher_canon, 4), min(a.fisher_human, 4)
        a.configs = [re.sub(r"_s\d+_", "_s2_", n) for n in a.configs]
    configs = [parse_config(n) for n in a.configs] if a.mode != "ppl" else []
    out = Path(a.out_root) / a.run
    out.mkdir(parents=True, exist_ok=True)
    print(EXPLORATORY, flush=True)
    if a.mode == "ppl":
        run_ppl(a, out)
        return
    variants = [parse_variant(x) for x in a.variants]
    if a.mode == "grid" and not variants:
        raise SystemExit("--mode grid needs --variants")
    if a.mode == "fisher" and not a.fisher:
        raise SystemExit("--mode fisher needs --fisher (the file to write)")
    if any(x["ewc"] > 0 for x in variants) and not a.fisher:
        raise SystemExit("a variant with ewc needs --fisher")
    S = Setup(a, out)
    if a.mode == "confirm":
        run_confirm(S, configs, a.seeds)
    elif a.mode in ("fisher", "grid"):
        if len(configs) != 1 or len(a.seeds) != 1:
            raise SystemExit(f"--mode {a.mode} runs one configuration and one seed")
        if a.mode == "fisher":
            run_fisher(S, configs[0], a.seeds[0], a.habits)
        else:
            run_grid(S, configs[0], a.seeds[0], variants)
    else:
        if len(configs) != 1 or len(a.seeds) != 1:
            raise SystemExit("--mode nights runs one configuration and one seed")
        run_nights(S, configs[0], a.seeds[0])


if __name__ == "__main__":
    main()
