"""The night (SPEC §2.6): fold, commit, release.

    teacher  = habit of the previous night, port open, pebble i forced into the read set
    student  = same weights, adapters trainable, port closed
    L_fold   = Σ_{i∈S} π_i · mean_{c ∈ views(i)} Σ_{t∈c} m_t · [KL(p^o_teacher,t ‖ p^c_student,t) − log p^c_student,t(x_{t+1})]
    L_keep   = mean over human text of Σ_t KL(p^c_gestation,t ‖ p^c_student,t)
    L        = L_fold + L_replay + β·L_keep

- Batches of 32 fold views (sampled ∝ π), 16 replay views (pebbles folded on earlier nights, live
  or in reserve, again with their own pebble forced open) and 16 human-text sequences.
- The reader is frozen, so its activations (h after block n_reader) are computed once per night
  and the student runs the habit blocks only. Teacher outputs are cached once per night as the
  top-k of p^o_teacher plus the remaining mass (`teacher_topk`; the KL is then the KL of the two
  distributions coarsened to those k tokens and one tail bucket, exact when k covers the
  vocabulary; docs/SPEC-NOTES.md note 59).
- AdamW, lr 5e-4, cosine to 0 over the night's steps; norm anchor after every step.
- Commit: the largest a in {1, 1/2, 1/4} for which the behavioural suite of §5.6 passes and the
  mean held-out `need` of S fell; otherwise the night is rejected and the habit is unchanged.
- Release: a folded pebble whose held-out need is below ε on two consecutive nights goes to the
  reserve (arms A-rr and A-ir change this rule, `release_mode`).

Exploratory options (issue #22, outside prereg-v1; every default keeps the registered night):
- canon replay in the keep anchor: `canon_beta` > 0 and `canon_share` > 0 add, at every step,
  round(canon_share × the batch of 64) canon-fact sequences (`keep_canon`, built by
  `neoteny.replay`) on top of the human windows, with the loss β_canon · KL(p^c_gestation ‖ p^c_student)
  summed over their tokens;
- `probe_all_scales`: the commit line search tries every a in `scales` (suite, need and the
  caller's `on_scale` reading) and still commits the largest a that passes;
- `SuiteItems.record_bits` (issue #26): the suite keeps the per-pair BLiMP results, and each try of
  the line search records the paired change against the suite before the night (`neoteny.suite`).

Exploratory options of issue #36 (nights without erosion, outside prereg-v1; every default keeps
the night above):
- the absolute guard: `guard_em_points` and `guard_blimp_points` > 0 also hold the suite's canon EM,
  cloze EM and BLiMP within a cumulative budget of the suite read on the base (`suite_base`, the
  first night's suite before the fold), on top of the night-to-night check;
- `SuiteItems.ppl_raw`: the suite's perplexity is read on raw windows (the format of gestation's
  human batches, `neoteny.suite.window_nll`) instead of BOS + 255 tokens; `ppl_gest` must then be
  read the same way;
- `ewc_lambda` > 0 with a Fisher (`neoteny.anchor.fisher_diag`): the loss gains
  λ/2 · Σ F ΔW² over the whole habit, pulling it toward the base (`neoteny.anchor`);
- `per_night`: the night trains a fresh module on top of the frozen sum of the earlier nights
  (`Habit.set_frozen`), the line search scales that module only, and the norm anchor bounds it at
  `module_norm` (default `norm_anchor`). The night still takes and returns the whole habit. For a
  dense delta with the anchor not firing this is the same function and the same gradients as
  training the previous habit further; it differs where something acts on the delta itself (the
  module's norm bound).

Loss variants for the arms of §5.2: ``fold`` (above), ``span_ce`` (arm D: cross-entropy on the
verbatim span, no teacher) and ``stream_ce`` (arm E: cross-entropy on the raw day stream).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from neoteny.anchor import ewc_penalty
from neoteny.config import BOS, PAD, DayConstants
from neoteny.eval.baselines import gestation_reading
from neoteny.eval.blimp import blimp_accuracy
from neoteny.eval.metrics import em, perplexity
from neoteny.habit import Habit, bare_copy
from neoteny.reading import Reader, StoreTensors, open_probs, read_mixture, read_sets
from neoteny.store import Flag, Status, Store
from neoteny.suite import blimp_bits, paired_change


@dataclass
class NightConfig:
    steps: int
    capacity: str = "rank16"
    alpha: float | None = None
    lr: float = 5e-4
    beta: float = 1.0
    kl_ce: float = 1.0
    norm_anchor: float = 0.2
    batch: tuple[int, int, int] = (32, 16, 16)
    scales: tuple[float, ...] = (1.0, 0.5, 0.25)
    release_nights: int = 2
    loss: str = "fold"  # fold | span_ce | stream_ce
    human_len: int = 256
    teacher_topk: int = 64
    weight_decay: float = 0.0
    seed: int = 0
    commit: bool = True  # False: keep the candidate at a = 1 without the suite (gate G1)
    release_mode: str = "rule"  # rule | random (A-rr) | immediate (A-ir) | none
    # exploratory (issue #22, outside prereg-v1); the defaults are the registered night
    canon_beta: float = 0.0  # β_canon, weight of the keep KL on canon replay sequences (0: off)
    canon_share: float = 0.0  # canon replay sequences per step, as a share of the batch of 64
    probe_all_scales: bool = False  # the line search reads every a, then commits the largest that passes
    # exploratory (issue #36, outside prereg-v1); the defaults are the night above
    guard_em_points: float = 0.0  # cumulative budget of canon and cloze EM against the base's suite (0: off)
    guard_blimp_points: float = 0.0  # cumulative budget of BLiMP against the base's suite (0: off)
    ewc_lambda: float = 0.0  # λ of the Fisher anchor toward the base (0: off; needs a Fisher)
    per_night: bool = False  # a fresh module per night over the frozen sum of earlier nights
    module_norm: float | None = None  # norm bound of the night's module (per_night; None: norm_anchor)


@dataclass
class View:
    pid: int  # pebble id (-1: a stream window of arm E)
    ids: list[int]  # the sequence, BOS first
    start: int  # the loss covers the predictions of ids[start:], i.e. positions start-1 .. len-2
    weight: float = 1.0


@dataclass
class NightResult:
    night: int
    committed: bool
    scale: float
    folded: list[int]
    released: list[int]
    selected: list[int]
    suite_before: dict
    suite_after: dict
    need_before: float
    need_after: float
    tries: list[dict] = field(default_factory=list)
    losses: list[dict] = field(default_factory=list)
    seconds: dict = field(default_factory=dict)
    norm_anchor_hits: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------- views


def span_view(p, max_cue: int) -> View:
    """The pebble's own text, cue + span; its loss covers the span (held-out view, arm D)."""
    cue = list(p.cue[-max_cue:])
    if cue and cue[0] == BOS:
        cue = cue[1:]
    ids = [BOS] + cue + list(p.span)
    return View(p.id, ids, 1 + len(cue))


def text_view(pid: int, tokens: list[int], newline: int | None = None, weight: float = 1.0, cue: list[int] | None = None) -> View:
    cue = [t for t in (cue or []) if t != BOS]
    ids = [BOS] + cue + list(tokens) + ([newline] if newline is not None and (not tokens or tokens[-1] != newline) else [])
    return View(pid, ids, 1 + len(cue), weight)


# ----------------------------------------------------------------- teacher cache


@dataclass
class Cached:
    view: View
    h: torch.Tensor  # [T, d] reader activations
    tgt: torch.Tensor  # [T] next tokens (PAD beyond)
    lmask: torch.Tensor  # [T] bool, loss positions
    m: torch.Tensor | None = None  # [T] teacher memory mass
    sup: torch.Tensor | None = None  # [T, k] support tokens of p^o_teacher
    prob: torch.Tensor | None = None  # [T, k] their probabilities


def _batch_ids(views: list[View]) -> tuple[torch.Tensor, list[int]]:
    L = max(len(v.ids) for v in views)
    x = torch.full((len(views), L), PAD, dtype=torch.long)
    for j, v in enumerate(views):
        x[j, : len(v.ids)] = torch.tensor(v.ids)
    return x, [len(v.ids) for v in views]


@torch.no_grad()
def cache_views(model, views: list[View], st: StoreTensors | None, n_cand: int, consts: DayConstants | None,
                teacher: bool, topk: int, device, chunk: int = 64) -> list[Cached]:
    """Reader activations of every view and, with `teacher`, the teacher's p^o (pebble forced)."""
    out: list[Cached] = []
    cfg = model.cfg
    rows_of = {pid: j for j, pid in enumerate(st.ids)} if st is not None else {}
    for c0 in range(0, len(views), chunk):
        vs = views[c0 : c0 + chunk]
        x, lens = _batch_ids(vs)
        x = x.to(device)
        o = model(x)
        for j, v in enumerate(vs):
            T = lens[j] - 1
            tgt = x[j, 1 : T + 1].clone()
            lm = torch.zeros(T, dtype=torch.bool, device=device)
            lm[v.start - 1 :] = True
            c = Cached(v, o["h_reader"][j, :T].float().clone(), tgt, lm)
            if teacher:
                f = rows_of[v.pid]
                rows, scores = read_sets(o["a"][j, :T], st, consts, cfg.top_k, forced=[f] * T, n_cand=n_cand)
                mix = read_mixture(model.port, o["a"][j, :T], o["q"][j, :T], o["logits"][j, :T], tgt, st, rows, scores, cfg.top_k)
                po = open_probs(o["logits"][j, :T], mix)
                k = po.shape[1] if topk <= 0 else min(topk, po.shape[1])
                pr, sup = torch.topk(po, k, dim=1)
                c.m, c.sup, c.prob = mix["mass"].float(), sup, pr.float()
            out.append(c)
    return out


def _pad_cached(cs: list[Cached], device) -> dict:
    T = max(c.h.shape[0] for c in cs)
    B, d = len(cs), cs[0].h.shape[1]
    h = torch.zeros(B, T, d, device=device)
    tgt = torch.full((B, T), PAD, dtype=torch.long, device=device)
    lm = torch.zeros(B, T, dtype=torch.bool, device=device)
    out = {"h": h, "tgt": tgt, "lm": lm}
    teacher = cs[0].sup is not None
    if teacher:
        k = cs[0].sup.shape[1]
        out["m"] = torch.zeros(B, T, device=device)
        out["sup"] = torch.zeros(B, T, k, dtype=torch.long, device=device)
        out["prob"] = torch.zeros(B, T, k, device=device)
    for j, c in enumerate(cs):
        n = c.h.shape[0]
        h[j, :n], tgt[j, :n], lm[j, :n] = c.h, c.tgt, c.lmask
        if teacher:
            out["m"][j, :n], out["sup"][j, :n], out["prob"][j, :n] = c.m, c.sup, c.prob
    return out


# ----------------------------------------------------------------- losses


def coarse_kl(prob: torch.Tensor, sup: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """KL(p ‖ q) with p known on `sup` (prob) and its remaining mass in one tail bucket; q is the
    full student distribution (log). prob, sup [..., k]; logq [..., V]. Returns [...]."""
    lq = logq.gather(-1, sup)
    p = prob.clamp(min=0)
    terms = torch.where(p > 0, p * (torch.log(p.clamp(min=1e-30)) - lq), torch.zeros_like(p))
    r = (1.0 - p.sum(-1)).clamp(min=0)
    q_tail = (1.0 - torch.exp(lq).sum(-1)).clamp(min=1e-12)
    tail = torch.where(r > 1e-9, r * (torch.log(r.clamp(min=1e-30)) - torch.log(q_tail)), torch.zeros_like(r))
    return terms.sum(-1) + tail


def fold_loss(model, batch: dict, kl_ce: float) -> torch.Tensor:
    """Σ_t m_t [KL(p^o_T ‖ p^c_S) − log p^c_S(x)] per view, mean over the views."""
    logits = model.backbone.tail(batch["h"], model.cfg.n_reader).float()
    logq = torch.log_softmax(logits, -1)
    lp = logq.gather(2, batch["tgt"][:, :, None])[:, :, 0]
    kl = coarse_kl(batch["prob"], batch["sup"], logq)
    w = batch["m"] * batch["lm"].float()
    per = (w * (kl_ce * kl - lp)).sum(1)
    return per.mean()


def ce_loss(model, batch: dict) -> torch.Tensor:
    """Σ_t −log p^c_S(x) over the loss positions, mean over the views (arms D and E)."""
    logits = model.backbone.tail(batch["h"], model.cfg.n_reader).float()
    lp = torch.log_softmax(logits, -1).gather(2, batch["tgt"][:, :, None])[:, :, 0]
    return -(lp * batch["lm"].float()).sum(1).mean()


def keep_loss(model, habit: Habit, ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Σ_t KL(p^c_gestation ‖ p^c_student) on human windows, mean over the windows. With `mask`
    [B, T] (right-padded sequences, such as the canon replay of `neoteny.replay`), the sum runs
    over the masked positions only."""
    with torch.no_grad():
        h = model.backbone(ids, reader_only=True)["h_reader"]
        with gestation_reading(habit):
            lg = model.backbone.tail(h, model.cfg.n_reader).float()
        lp_t = torch.log_softmax(lg, -1)
    lq = torch.log_softmax(model.backbone.tail(h, model.cfg.n_reader).float(), -1)
    kl = (torch.exp(lp_t) * (lp_t - lq)).sum(-1)
    if mask is not None:
        kl = kl * mask.float()
    return kl.sum(1).mean()


def pad_sequences(seqs: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded ids [B, T] and the mask of the real tokens."""
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), PAD, dtype=torch.long)
    m = torch.zeros((len(seqs), L), dtype=torch.bool)
    for j, s in enumerate(seqs):
        x[j, : len(s)] = torch.tensor(s)
        m[j, : len(s)] = True
    return x.to(device), m.to(device)


# ----------------------------------------------------------------- commit suite


@dataclass
class SuiteItems:
    """The behavioural commit suite of SPEC §5.6 (fixed per run, except the folded items)."""

    canon: list[dict]  # {prompt_ids, answer, max_new}
    blimp: list[dict]
    cloze: list[dict]
    ppl_tokens: np.ndarray
    ppl_seq_len: int
    record_bits: bool = False  # exploratory (issue #26): keep per-pair BLiMP results for the paired change
    ppl_raw: bool = False  # exploratory (issue #36): perplexity on raw windows, not BOS + seq_len - 1 tokens


@torch.no_grad()
def closed_em_items(model, tok, items: list[dict], newline: int) -> list[int]:
    """Closed-book exact match per item (1 or 0), in the order of `items`."""
    if not items:
        return []
    r = Reader(model, Store(), DayConstants(0, 1, 0, 0, 0), conflict=False)
    gen = r.generate([it["prompt_ids"] for it in items], [it["max_new"] for it in items], newline, "closed")
    return [int(em(tok.decode(g["tokens"]), it["answer"])) for g, it in zip(gen, items)]


def closed_em(model, tok, items: list[dict], newline: int) -> float:
    if not items:
        return float("nan")
    return float(np.mean(closed_em_items(model, tok, items, newline)))


@torch.no_grad()
def run_suite(model, tok, suite: SuiteItems, folded_items: list[dict], newline: int) -> dict:
    t0 = time.monotonic()
    bl = blimp_accuracy(model, tok, suite.blimp) if suite.blimp else {"accuracy": float("nan")}
    out = {
        "folded_em": closed_em(model, tok, folded_items, newline),
        "canon_em": closed_em(model, tok, suite.canon, newline),
        "blimp": bl["accuracy"],
        "cloze_em": closed_em(model, tok, suite.cloze, newline),
        "ppl": suite_perplexity(model, suite) if len(suite.ppl_tokens) > 1 else float("nan"),
        "n_folded": len(folded_items),
    }
    if suite.record_bits and suite.blimp:
        out["blimp_bits"] = blimp_bits(bl["right"])
    out["seconds"] = round(time.monotonic() - t0, 2)
    return out


def suite_perplexity(model, suite: SuiteItems) -> float:
    """The suite's perplexity: BOS + seq_len - 1 tokens (registered), or raw windows (`ppl_raw`)."""
    if not suite.ppl_raw:
        return perplexity(model, suite.ppl_tokens, suite.ppl_seq_len)
    from neoteny.suite import window_nll

    nll = window_nll(model, suite.ppl_tokens, suite.ppl_seq_len, bos=False)[0]
    return float(math.exp(nll.mean())) if len(nll) else float("nan")


def guard_passes(base: dict, after: dict, em_points: float, blimp_points: float) -> tuple[bool, list[str]]:
    """The absolute guard (issue #36): canon and cloze EM within `em_points` of the base's suite,
    BLiMP within `blimp_points`, whatever the nights before did. A budget of 0 is off."""
    fails = []
    if em_points > 0:
        for k in ("canon_em", "cloze_em"):
            b, x = base.get(k, float("nan")), after.get(k, float("nan"))
            if not math.isnan(b) and not math.isnan(x) and x < b - em_points - 1e-9:
                fails.append(f"guard_{k}")
    if blimp_points > 0:
        b, x = base.get("blimp", float("nan")), after.get("blimp", float("nan"))
        if not math.isnan(b) and not math.isnan(x) and x < b - blimp_points - 1e-9:
            fails.append("guard_blimp")
    return not fails, fails


def suite_passes(before: dict, after: dict, ppl_gest: float, em_points: float = 0.03, blimp_points: float = 0.02,
                 ppl_ratio: float = 1.05) -> tuple[bool, list[str]]:
    fails = []
    for k in ("folded_em", "canon_em", "cloze_em"):
        if not math.isnan(before.get(k, float("nan"))) and not math.isnan(after.get(k, float("nan"))):
            if after[k] < before[k] - em_points - 1e-9:
                fails.append(k)
    if not math.isnan(before.get("blimp", float("nan"))) and after["blimp"] < before["blimp"] - blimp_points - 1e-9:
        fails.append("blimp")
    if not math.isnan(after.get("ppl", float("nan"))) and ppl_gest > 0 and after["ppl"] / ppl_gest > ppl_ratio:
        fails.append("ppl")
    return not fails, fails


# ----------------------------------------------------------------- need on held-out views


@torch.no_grad()
def heldout_need(model, views: list[View], store: Store, consts: DayConstants, device) -> dict[int, float]:
    """need(o) = Σ_t [log p^o − log p^c] on each pebble's held-out view, read normally (live store,
    nothing forced). Returns {pid: need}."""
    if not views:
        return {}
    cfg = model.cfg
    st = StoreTensors.live(store, cfg, device)
    out = {}
    x, lens = _batch_ids(views)
    x = x.to(device)
    o = model(x)
    for j, v in enumerate(views):
        T = lens[j] - 1
        tgt = x[j, 1 : T + 1]
        rows, scores = read_sets(o["a"][j, :T], st, consts, cfg.top_k)
        mix = read_mixture(model.port, o["a"][j, :T], o["q"][j, :T], o["logits"][j, :T], tgt, st, rows, scores, cfg.top_k)
        d = (mix["logpo"] - mix["logpc"])[v.start - 1 :]
        out[v.pid] = float(d.sum())
    return out


# ----------------------------------------------------------------- the night


class Night:
    """One night of one lineage. `base` is the gestation model (no hooks); `prev_state` the habit
    of the previous night (None on the first night)."""

    def __init__(self, base, tok, cfg: NightConfig, consts: DayConstants, device, newline: int) -> None:
        self.base = base
        self.tok = tok
        self.cfg = cfg
        self.c = consts
        self.dev = device
        self.newline = newline

    def model_with(self, state: dict | None):
        m = bare_copy(self.base).to(self.dev).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        h = Habit(m, self.cfg.capacity, self.cfg.alpha, seed=self.cfg.seed)
        if state is not None:
            h.load_state(state)
        return m, h

    def run(self, night: int, store: Store, fold: list[View], replay: list[View], human, prev_state: dict | None,
            suite: SuiteItems, folded_items: list[dict], ppl_gest: float, release_state: dict[int, int],
            suite_before: dict | None = None, keep_canon: list[list[int]] | None = None,
            on_scale: Callable | None = None, suite_base: dict | None = None,
            fisher: dict | None = None) -> tuple[NightResult, dict]:
        """`keep_canon`: canon replay sequences for the keep anchor (used when `canon_beta` and
        `canon_share` are set); `on_scale(a, model, habit)`: a reading of the model at every scale
        the line search tries, stored in `tries` as "probe" (exploratory, issue #22).
        `suite_base`: the suite read on the base, for the absolute guard (default: this night's
        suite before the fold, right on a first night); `fisher`: the diagonal Fisher of the anchor
        (`ewc_lambda`), keyed like `Habit.D` (exploratory, issue #36)."""
        t_start = time.monotonic()
        cfg = self.cfg
        if cfg.ewc_lambda > 0 and not fisher:
            raise ValueError("ewc_lambda > 0 needs a Fisher (neoteny.anchor.fisher_diag)")
        model, habit = self.model_with(None if cfg.per_night else prev_state)
        if cfg.per_night:
            habit.set_frozen(prev_state)  # the earlier nights' sum; the night's module starts at zero
        whole = habit.merged_state if cfg.per_night else habit.state
        prev = habit.state()
        rng = random.Random(cfg.seed * 1000 + night)
        torch.manual_seed(cfg.seed * 1000 + night)
        sec = {}
        if not fold and not replay:  # nothing selected and nothing to replay: no fold tonight
            res = NightResult(night, False, 0.0, [], [], [], suite_before or {}, suite_before or {}, 0.0, 0.0,
                              [{"skipped": "nothing to fold"}], [], {"total": round(time.monotonic() - t_start, 2)}, 0)
            res.released = self.release(model, store, [], release_state, rng)
            return res, whole()

        # ---- teacher outputs and reader activations, once per night
        t0 = time.monotonic()
        teacher = cfg.loss == "fold"
        live = [store.live[i] for i in sorted(store.live)]
        extra_ids = sorted({v.pid for v in fold + replay if v.pid >= 0 and v.pid not in store.live})
        extra = [store.get(i) for i in extra_ids]
        st = StoreTensors.build(live + extra, model.cfg.max_span, model.cfg.addr_dim, self.dev) if teacher else None
        fold_c = cache_views(model, fold, st, len(live), self.c, teacher, cfg.teacher_topk, self.dev)
        replay_c = cache_views(model, replay, st, len(live), self.c, teacher, cfg.teacher_topk, self.dev)
        sec["cache"] = round(time.monotonic() - t0, 2)

        # ---- the held-out need of S and the suite before the night
        selected = sorted({v.pid for v in fold if v.pid >= 0})
        hv = [span_view(store.get(i), model.cfg.max_cue) for i in selected]
        t0 = time.monotonic()
        need_prev = heldout_need(model, hv, store, self.c, self.dev)
        if suite_before is None and cfg.commit:
            suite_before = run_suite(model, self.tok, suite, folded_items, self.newline)
        sec["before"] = round(time.monotonic() - t0, 2)

        # ---- fold
        t0 = time.monotonic()
        params = habit.trainable()
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        weights = [max(0.0, c.view.weight) for c in fold_c]
        if fold_c and sum(weights) <= 0:
            weights = [1.0] * len(fold_c)
        nf, nr, nh = cfg.batch
        n_canon = round(cfg.canon_share * sum(cfg.batch)) if keep_canon and cfg.canon_beta > 0 else 0
        crng = random.Random(cfg.seed * 1000 + night + 7)  # its own stream: the registered draws do not move
        losses, anchors = [], 0
        for step in range(cfg.steps if (fold_c or replay_c) else 0):
            lr = 0.5 * cfg.lr * (1 + math.cos(math.pi * step / max(1, cfg.steps)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss = torch.zeros((), device=self.dev)
            rec = {"step": step, "lr": lr}
            if fold_c and nf:
                b = _pad_cached(rng.choices(fold_c, weights=weights, k=nf), self.dev)
                lf = fold_loss(model, b, cfg.kl_ce) if teacher else ce_loss(model, b)
                loss = loss + lf
                rec["fold"] = lf.item()
            if replay_c and nr:
                b = _pad_cached(rng.choices(replay_c, k=nr), self.dev)
                lr_ = fold_loss(model, b, cfg.kl_ce) if teacher else ce_loss(model, b)
                loss = loss + lr_
                rec["replay"] = lr_.item()
            if human is not None and nh and cfg.beta > 0:
                hrng = np.random.default_rng(cfg.seed * 7919 + night * 131 + step)
                ids = torch.from_numpy(np.stack([human.window(hrng, cfg.human_len) for _ in range(nh)])).to(self.dev)
                lk = keep_loss(model, habit, ids)
                loss = loss + cfg.beta * lk
                rec["keep"] = lk.item()
            if n_canon:
                ids, mask = pad_sequences(crng.choices(keep_canon, k=n_canon), self.dev)
                lc = keep_loss(model, habit, ids, mask)
                loss = loss + cfg.canon_beta * lc
                rec["keep_canon"] = lc.item()
            if cfg.ewc_lambda > 0:
                le = ewc_penalty(habit, fisher)
                loss = loss + cfg.ewc_lambda * le
                rec["ewc"] = le.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            bound = cfg.module_norm if (cfg.per_night and cfg.module_norm is not None) else cfg.norm_anchor
            anchors += habit.norm_anchor(bound)
            rec["loss"] = loss.item()
            losses.append(rec)
        for p in params:
            p.requires_grad_(False)
        cand = habit.state()
        sec["fold"] = round(time.monotonic() - t0, 2)

        # ---- commit line search
        t0 = time.monotonic()
        tries, committed, scale = [], False, 0.0
        suite_after, need_after = dict(suite_before or {}), float(np.mean(list(need_prev.values()))) if need_prev else 0.0
        need_before = need_after
        scales = cfg.scales if cfg.commit else (1.0,)
        for a in scales:
            habit.load_interp(prev, cand, a)
            if not cfg.commit:
                committed, scale = True, a
                if on_scale is not None:
                    tries.append({"a": a, "probe": on_scale(a, model, habit)})
                break
            sa = run_suite(model, self.tok, suite, folded_items, self.newline)
            na = heldout_need(model, hv, store, self.c, self.dev)
            mean_na = float(np.mean(list(na.values()))) if na else 0.0
            ok_suite, fails = suite_passes(suite_before, sa, ppl_gest)
            if cfg.guard_em_points > 0 or cfg.guard_blimp_points > 0:
                ok_guard, gfails = guard_passes(suite_base if suite_base is not None else suite_before, sa,
                                                cfg.guard_em_points, cfg.guard_blimp_points)
                ok_suite, fails = ok_suite and ok_guard, fails + gfails
            ok_need = (not na) or mean_na < need_before
            tries.append({"a": a, "suite": sa, "need": mean_na, "suite_ok": ok_suite, "fails": fails, "need_ok": ok_need})
            if habit.kind == "lora" and habit.interp_residual > 0:  # a later LoRA night not exact at rank r (issue #47)
                tries[-1]["interp_residual"] = habit.interp_residual
            if "blimp_bits" in sa and "blimp_bits" in (suite_before or {}):
                tries[-1]["blimp_paired"] = paired_change(suite_before["blimp_bits"], sa["blimp_bits"])
            if on_scale is not None:
                tries[-1]["probe"] = on_scale(a, model, habit)
            if ok_suite and ok_need and not committed:
                committed, scale, suite_after, need_after = True, a, sa, mean_na
                if not cfg.probe_all_scales:
                    break
        if committed and cfg.commit and cfg.probe_all_scales:
            habit.load_interp(prev, cand, scale)  # the search went on past the committed scale
        if not committed:
            habit.load_state(prev)
        final = whole()
        sec["commit"] = round(time.monotonic() - t0, 2)

        # ---- mark folded
        folded = []
        if committed:
            for pid in selected:
                p = store.live.get(pid) or store.reserve.get(pid)
                if p is None:
                    continue
                p.set_flag(Flag.FOLDED)
                p.set_flag(Flag.LAPSED, False)
                p.folded_night = night
                folded.append(pid)
            store.habit_night = night

        # ---- release
        t0 = time.monotonic()
        released = self.release(model, store, folded, release_state, rng)
        sec["release"] = round(time.monotonic() - t0, 2)
        sec["total"] = round(time.monotonic() - t_start, 2)
        res = NightResult(night, committed, scale, folded, released, selected, suite_before or {}, suite_after,
                          need_before, need_after, tries, losses, sec, anchors)
        return res, final

    @torch.no_grad()
    def release(self, model, store: Store, folded_tonight: list[int], counts: dict[int, int], rng: random.Random) -> list[int]:
        mode = self.cfg.release_mode
        if mode == "none":
            return []
        if mode == "immediate":
            out = [pid for pid in folded_tonight if pid in store.live and not store.live[pid].has(Flag.PINNED)]
            for pid in out:
                store.to_reserve(pid, Status.RESERVE)
            return out
        cand = [p for _, p in sorted(store.live.items()) if p.has(Flag.FOLDED) and not p.has(Flag.PINNED)]
        need = heldout_need(model, [span_view(p, model.cfg.max_cue) for p in cand], store, self.c, self.dev)
        due = []
        for p in cand:
            if need.get(p.id, 0.0) < self.c.epsilon:
                counts[p.id] = counts.get(p.id, 0) + 1
            else:
                counts[p.id] = 0
            if counts[p.id] >= self.cfg.release_nights:
                due.append(p.id)
        if mode == "random":  # A-rr: as many releases as the rule, chosen at random among folded pebbles
            due = sorted(rng.sample([p.id for p in cand], min(len(due), len(cand))))
        for pid in due:
            store.to_reserve(pid, Status.RESERVE)
            counts.pop(pid, None)
        return due
