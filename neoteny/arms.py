"""The arms of SPEC §5.2 (and the 'mass' eviction arm of issue #12): selection scores, fold views,
store policies, and the day and night of one lineage.

Every trained arm shares the gestation checkpoint, the stream, M, V views per selected pebble
drawn from the view pool, the night's steps, the adapter and the commit rule; they differ only in
the score that ranks pebbles, unless noted below. The day records every statistic any arm needs
(E, r, h, recur, hits, succ, g, the write-time transfer score of T, the accumulated memory mass of
'mass', the stream class of O), so all selection scores come from the same day pass
(SPEC §2.4); lineages whose state is identical at the start of a day share that pass
(`day_key`, used by neoteny.pilot).

| arm | selection | dose | views | loss | store / release |
|---|---|---|---|---|---|
| A | eligible by earned returns, ranked by E, lapsed first | ∝ min(E, E_cap) | pool | fold | rule |
| A-u | as A | uniform | pool | fold | rule |
| A-live | as A | ∝ min(E, E_cap) | stored returns | fold | rule |
| B | surprise at write g | uniform | pool | fold | rule |
| B' | recurrence count recur | uniform | pool | fold | rule |
| P | hits × succ_rate × (1 − var(succ)) | uniform | pool | fold | rule |
| T | relief on one pool paraphrase at write time | uniform | pool | fold | rule |
| C | uniform random among live | uniform | pool | fold | rule |
| D | as A | ∝ min(E, E_cap) | the verbatim span | CE, no teacher | rule |
| E | none | — | the raw day stream | CE | rule |
| O | hidden class RET or REV, most recent first | uniform | pool | fold | rule |
| A-rr | as A | as A | pool | fold | random release at matched count |
| A-ir | as A | as A | pool | fold | immediate release |
| mass | as A | as A | pool | fold | eviction by accumulated memory mass (H2O) |
| F-cap | no nights | | | | cap as A |
| F-bytes | no nights | | | | cap + the adapter's bytes in pebble records |
| F-uncapped | no nights | | | | no cap |
| F-lex | no nights | | | | cap as A, BM25 over pebble tokens as the coarse stage |
"""

from __future__ import annotations

import hashlib
import math
import pickle
import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from neoteny.config import BOS, DayConstants
from neoteny.day import Day
from neoteny.eval.credit import CreditTracker
from neoteny.habit import Habit, bare_copy
from neoteny.ledger import date_key
from neoteny.night import View, span_view, text_view
from neoteny.store import Flag, Status, Store
from neoteny.world.frames import split_question


@dataclass(frozen=True)
class ArmSpec:
    name: str
    select: str = "E"  # E | g | recur | peam | transfer | random | oracle | none
    dose: str = "uniform"  # E | uniform
    views: str = "pool"  # pool | returns | span | stream
    loss: str = "fold"  # fold | span_ce | stream_ce
    release: str = "rule"  # rule | random | immediate
    nights: bool = True
    cap: str = "cap"  # cap | bytes | none
    eviction: str = "ledger"  # ledger | mass
    retrieval: str = "address"  # address | bm25

    @property
    def slug(self) -> str:
        return self.name.replace("'", "prime")


ARMS: dict[str, ArmSpec] = {a.name: a for a in [
    ArmSpec("A", dose="E"),
    ArmSpec("A-u"),
    ArmSpec("A-live", dose="E", views="returns"),
    ArmSpec("B", select="g"),
    ArmSpec("B'", select="recur"),
    ArmSpec("P", select="peam"),
    ArmSpec("T", select="transfer"),
    ArmSpec("C", select="random"),
    ArmSpec("D", dose="E", views="span", loss="span_ce"),
    ArmSpec("E", select="none", views="stream", loss="stream_ce"),
    ArmSpec("O", select="oracle"),
    ArmSpec("A-rr", dose="E", release="random"),
    ArmSpec("A-ir", dose="E", release="immediate"),
    ArmSpec("mass", dose="E", eviction="mass"),
    ArmSpec("F-cap", select="none", nights=False),
    ArmSpec("F-bytes", select="none", nights=False, cap="bytes"),
    ArmSpec("F-uncapped", select="none", nights=False, cap="none"),
    ArmSpec("F-lex", select="none", nights=False, retrieval="bm25"),
]}
TRAINED = [a for a, s in ARMS.items() if s.nights]
STORE_ONLY = [a for a, s in ARMS.items() if not s.nights]


def parse_arms(spec: str) -> list[str]:
    if spec == "all":
        return list(ARMS)
    if spec == "m7":  # SPEC §5.2: M7 runs A, A-u, B, B', P, T, C, E, O, A-rr and the F readings
        return ["A", "A-u", "B", "B'", "P", "T", "C", "E", "O", "A-rr", "F-cap", "F-bytes", "F-uncapped"]
    names = [s.strip() for s in spec.split(",") if s.strip()]
    for n in names:
        if n not in ARMS:
            raise ValueError(f"unknown arm {n!r}; known: {', '.join(ARMS)}")
    return names


# ----------------------------------------------------------------- lineage state


@dataclass
class Lineage:
    arm: str
    store: Store
    habit: dict | None = None
    meta: dict[int, dict] = field(default_factory=dict)  # pid -> item, cls, day, mass, T
    release_counts: dict[int, int] = field(default_factory=dict)
    credit: CreditTracker = field(default_factory=CreditTracker)
    nights: list[dict] = field(default_factory=list)
    days: list[dict] = field(default_factory=list)
    night: int = 0
    released_all: list[int] = field(default_factory=list)

    def pebble_items(self) -> dict[int, str]:
        return {pid: m["item"] for pid, m in self.meta.items() if m.get("item")}

    def pebble_cls(self) -> dict[int, str]:
        return {pid: m["cls"] for pid, m in self.meta.items() if m.get("cls")}


def state_hash(lin: Lineage) -> str:
    h = hashlib.sha256()
    h.update(pickle.dumps(lin.store.to_dict(), protocol=5))
    h.update(pickle.dumps(sorted((k, sorted(v.items())) for k, v in lin.meta.items()), protocol=5))
    if lin.habit is not None:
        for k in sorted(lin.habit):
            h.update(k.encode())
            h.update(lin.habit[k].float().numpy().tobytes())
    return h.hexdigest()


def day_policy(spec: ArmSpec) -> tuple:
    return (spec.cap, spec.eviction, spec.retrieval)


def day_key(lin: Lineage) -> str:
    return hashlib.sha256((repr(day_policy(ARMS[lin.arm])) + state_hash(lin)).encode()).hexdigest()[:20]


# ----------------------------------------------------------------- selection


def eligible(p, R: int) -> bool:
    """SPEC §2.6: (r − h ≥ R or (r ≥ 1 and r + r_parent ≥ R)) and E > 0, plus pins."""
    if p.has(Flag.PINNED):
        return True
    return (p.r - p.h >= R or (p.r >= 1 and p.r + p.r_parent >= R)) and float(p.E) > 0


def peam_score(p) -> float:
    """PEAM's heuristic: hits × succ_rate × (1 − var(succ)), var of a Bernoulli of rate succ_rate."""
    if p.hits == 0:
        return 0.0
    sr = min(1.0, p.succ / p.hits)
    return p.hits * sr * (1.0 - sr * (1.0 - sr))


def select(spec: ArmSpec, lin: Lineage, M: int, R: int, E_cap: float, rng: random.Random) -> list[tuple[int, float]]:
    """The night's selection S as (pebble id, dose weight)."""
    live = [lin.store.live[i] for i in sorted(lin.store.live)]
    if spec.select == "none" or not live:
        return []
    if spec.select == "E":
        pool = [p for p in live if eligible(p, R)]
        pool.sort(key=lambda p: (not p.has(Flag.LAPSED), -float(p.E), p.id))
    elif spec.select == "g":
        pool = sorted(live, key=lambda p: (-float(p.g), p.id))
    elif spec.select == "recur":
        pool = sorted(live, key=lambda p: (-p.recur, p.id))
    elif spec.select == "peam":
        pool = sorted(live, key=lambda p: (-peam_score(p), p.id))
    elif spec.select == "transfer":
        pool = sorted(live, key=lambda p: (-lin.meta.get(p.id, {}).get("T", 0.0), p.id))
    elif spec.select == "random":
        pool = rng.sample(live, len(live))
    elif spec.select == "oracle":
        pool = [p for p in live if lin.meta.get(p.id, {}).get("cls") in ("RET", "REV")]
        pool.sort(key=lambda p: (-p.created_unix, -p.day, -p.id))
    else:
        raise ValueError(spec.select)
    S = pool[:M]
    if spec.dose == "E":
        return [(p.id, min(max(float(p.E), 0.0), E_cap) if E_cap > 0 else max(float(p.E), 0.0)) for p in S]
    return [(p.id, 1.0) for p in S]


# ----------------------------------------------------------------- views


def pool_views(lin: Lineage, pid: int, views_by_item: dict[str, dict], tok, newline: int, V: int, max_cue: int,
               weight: float = 1.0) -> list[View]:
    """Exactly V views of the pebble's item from the view pool (SPEC §3.1, §5.2): train-frame
    renderings for a fact, cut views (the span with 0-16 tokens of left context) otherwise. A
    pebble without a pool entry falls back to its own span."""
    p = lin.store.get(pid)
    item = lin.meta.get(pid, {}).get("item")
    entry = views_by_item.get(item) if item else None
    if entry is None:
        return [View(pid, v.ids, v.start, weight) for v in [span_view(p, max_cue)] * V]
    out = []
    if entry["type"] == "fact":
        vs = entry["views"]
        for k in range(V):
            out.append(text_view(pid, tok.encode(vs[k % len(vs)]["text"]), newline, weight))
    else:
        cue = [t for t in p.cue if t != BOS]
        lefts = entry["cut_left_tokens"]
        for k in range(V):
            n = min(lefts[k % len(lefts)], len(cue))
            out.append(text_view(pid, list(p.span), None, weight, cue=cue[len(cue) - n :] if n else []))
    return out


def return_views(lin: Lineage, pid: int, V: int, max_cue: int, weight: float) -> list[View]:
    """A-live: the stored returns (cue + tokens) only; the span when none is kept (pins)."""
    p = lin.store.get(pid)
    if not p.returns:
        v = span_view(p, max_cue)
        return [View(pid, v.ids, v.start, weight)]
    return [text_view(pid, list(r.tokens), None, weight, cue=list(r.cue)[-max_cue:]) for r in p.returns]


def question_item(entry: dict | None, tok) -> dict | None:
    """A train-frame question of a fact item (its pool views), for the commit suite."""
    if not entry or entry.get("type") != "fact":
        return None
    for v in entry["views"]:
        if v["kind"] == "question" and "?" in v["text"]:
            prompt, answer = split_question(v["text"])
            if answer:
                return {"prompt_ids": [BOS] + tok.encode(prompt), "answer": answer, "max_new": len(tok.encode(" " + answer)) + 1}
    return None


# ----------------------------------------------------------------- store policies


def record_bytes(p) -> int:
    """Bytes of a pebble record in store.pbs (SPEC §8.3): 72 fixed, cue and span u16, address and
    keys i8, returns."""
    n = 72 + 2 * (len(p.cue) + len(p.span)) + 128 + 128 * len(p.span)
    return n + sum(12 + 2 * (len(r.cue) + len(r.tokens)) for r in p.returns)


def live_cap_for(spec: ArmSpec, base_cap: int, adapter_bytes: int, store: Store) -> int:
    if spec.cap == "none":
        return 1 << 30
    if spec.cap == "bytes":
        ps = list(store.live.values())
        mean_b = float(np.mean([record_bytes(p) for p in ps])) if ps else 72 + 2 * 24 + 128 + 128 * 16
        return base_cap + int(adapter_bytes // max(1.0, mean_b))
    return base_cap


def evict_mass(store: Store, cap: int, reserve_cap: int, meta: dict[int, dict]) -> list[tuple[int, str]]:
    """Arm 'mass' (issue #12, the H2O analogue): while the live store is over its cap, the live
    pebble with the lowest accumulated memory attention mass leaves (ties: the oldest); quarantine
    is erased, earned and folded pebbles go to the reserve. The reserve cap is as in §2.5."""
    done = []
    while len(store.live) > cap:
        live = [p for p in store.live.values() if not p.has(Flag.PINNED)]
        if not live:
            break
        p = min(live, key=lambda x: (meta.get(x.id, {}).get("mass", 0.0), date_key(x)))
        if p.status == Status.QUARANTINE:
            store.erase(p.id, "evict:mass")
            done.append((p.id, "erased"))
        else:
            store.to_reserve(p.id, Status.RESERVE)
            done.append((p.id, "reserve"))
    while len(store.reserve) > reserve_cap:
        oldest = min(store.reserve.values(), key=date_key).id
        store.erase(oldest, "evict:reserve-cap")
        done.append((oldest, "deleted"))
    return done


class LexDay(Day):
    """F-lex: BM25 over pebble span tokens replaces the address as the coarse stage. The query of a
    position is the last `pool_window` tokens up to it; the top K pebbles with a positive BM25
    score are read (no τ_open), and the fine score keeps λ·a·Â."""

    k1, b = 1.2, 0.75

    def feed_event(self, tokens, origin="world", learn=True, force_write=False):
        self._lex_tokens = tokens
        try:
            return super().feed_event(tokens, origin, learn, force_write)
        finally:
            self._lex_tokens = None

    def _read_event(self, positions, golds, pebbles):
        if getattr(self, "_lex_tokens", None) is not None and golds is self._lex_tokens:
            n = len(golds)
            base = len(self.hist) - n
            W = self.cfg.pool_window
            self._lex_q = [self.hist[max(0, base + t - W) : base + t] for t in range(n)]
            self._lex_stats(pebbles)
        else:
            self._lex_q = None
        return super()._read_event(positions, golds, pebbles)

    def _lex_stats(self, pebbles) -> None:
        self._tf = [Counter(p.span) for p in pebbles]
        self._len = np.array([len(p.span) for p in pebbles], dtype=np.float64)
        df = Counter(t for tf in self._tf for t in tf)
        N = max(1, len(pebbles))
        self._idf = {t: math.log(1 + (N - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def _candidates(self, a, pebbles, A, ids):
        if not getattr(self, "_lex_q", None):
            return super()._candidates(a, pebbles, A, ids)
        q = self._lex_q.pop(0)
        if len(ids) == 0:
            return [], {}
        avg = float(self._len.mean()) if len(self._len) else 1.0
        sc = np.zeros(len(pebbles))
        for t in set(q):
            idf = self._idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(t, 0)
                if f:
                    sc[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / avg))
        addr = (A @ a.numpy().astype(np.float32)).astype(np.float32)
        order = np.lexsort((ids, -sc))
        cand, scs = [], {}
        for i in order[: self.cfg.top_k]:
            if sc[i] <= 0:
                break
            cand.append(pebbles[i])
            scs[int(ids[i])] = float(addr[i])
        return cand, scs


# ----------------------------------------------------------------- the day of a lineage


def day_model(base, capacity: str, alpha, state: dict | None):
    m = bare_copy(base).cpu().float().eval()
    h = None
    if state is not None:
        h = Habit(m, capacity, alpha)
        h.load_state(state)
    return m, h


@torch.no_grad()
def transfer_score(day: Day, pid: int, view_tokens: list[int]) -> float:
    """Arm T: the new pebble's relief on one pool view read in a fresh context against the live store."""
    if not view_tokens:
        return 0.0
    outs = day._forward([BOS] + view_tokens)
    live = [day.store.live[i] for i in sorted(day.store.live)]
    rd = day._read_event(outs[:-1], view_tokens, live)
    return float(sum(rd["relief"].get(pid, [])))


def run_day(lin: Lineage, d: int, events: list[dict], items: dict, views_by_item: dict, data, base, consts: DayConstants,
            capacity: str, alpha, adapter_bytes: int, human_split: str = "dev", clock0: int = 1_700_000_000,
            human_starts: list[int] | None = None) -> dict:
    """Feed day d's events to the lineage's store (forward-only, CPU, the day of SPEC §2.5). A HUMAN
    event k reads chunk k of `human_split` (`Data.human_chunk`): the k-th 64 tokens, or with
    `human_starts` the 64 tokens at human_starts[k] (issue #47: chunks outside the evaluation slices)."""
    spec = ARMS[lin.arm]
    model, _ = day_model(base, capacity, alpha, lin.habit)
    cap = live_cap_for(spec, consts.live_cap, adapter_bytes, lin.store)
    c = DayConstants(**{**consts.__dict__, "live_cap": (1 << 30) if spec.eviction == "mass" else cap})
    cls_ = LexDay if spec.retrieval == "bm25" else Day
    day = cls_(model, lin.store, c, data.tok, newline_id=data.newline, clock=clock0 + 86400 * d)
    day.set_day(d)
    writes, n_events, evicted, reinst = Counter(), 0, 0, 0
    for k, ev in enumerate(events):
        day.clock = clock0 + 86400 * d + k
        if ev.get("human_index") is not None:
            reps = day.feed_tokens(data.human_chunk(human_split, int(ev["human_index"]), starts=human_starts), "world")
        else:
            reps = day.feed(ev["text"] + "\n", "world")
        for rep in reps:
            n_events += 1
            lin.credit.update(rep, d)
            for pid, m in rep.pebble_mass.items():
                if pid in lin.meta:
                    lin.meta[pid]["mass"] = lin.meta[pid].get("mass", 0.0) + float(m)
            if rep.reinstated is not None:
                reinst += 1
            evicted += len(rep.evicted)
            if rep.wrote is not None:
                lin.meta[rep.wrote] = {"item": ev.get("item"), "cls": ev.get("cls"), "day": d, "mass": 0.0, "T": 0.0}
                writes[ev.get("cls")] += 1
                entry = views_by_item.get(ev.get("item"))
                p = lin.store.live.get(rep.wrote)  # None if evicted by the same event
                if entry is not None and p is not None:
                    if entry["type"] == "fact":
                        vt = data.tok.encode(entry["views"][0]["text"]) + [data.newline]
                    else:
                        cue = [t for t in p.cue if t != BOS]
                        n = min(entry["cut_left_tokens"][0], len(cue))
                        vt = (cue[len(cue) - n :] if n else []) + list(p.span)
                    lin.meta[rep.wrote]["T"] = transfer_score(day, rep.wrote, vt)
            if spec.eviction == "mass":
                evicted += len(evict_mass(lin.store, cap, consts.reserve_cap, lin.meta))
    for pid in list(lin.meta):  # forget the bookkeeping of erased pebbles
        if pid not in lin.store.live and pid not in lin.store.reserve:
            lin.meta[pid]["erased"] = True
    log = {"day": d, "events": n_events, "writes": dict(writes), "writes_total": sum(writes.values()),
           "evicted": evicted, "reinstated": reinst, "live": len(lin.store.live), "reserve": len(lin.store.reserve),
           "live_cap": cap}
    lin.days.append(log)
    return log


def day_stream_views(events: list[dict], data, seq_len: int, human_split: str = "dev",
                     human_starts: list[int] | None = None) -> list[View]:
    """Arm E: the raw day stream (event texts and human chunks in order) cut into windows."""
    toks: list[int] = []
    for ev in events:
        if ev.get("human_index") is not None:
            toks += data.human_chunk(human_split, int(ev["human_index"]), starts=human_starts)
        else:
            toks += data.tok.encode(ev["text"]) + [data.newline]
    w = seq_len - 1
    return [View(-1, [BOS] + toks[i : i + w], 1) for i in range(0, len(toks), w) if len(toks[i : i + w]) > 1]


def mean_admissions(days: list[dict]) -> float:
    return float(np.mean([d["writes_total"] for d in days])) if days else 0.0


def class_counts(lin: Lineage, pids) -> dict[str, int]:
    return dict(Counter(lin.meta.get(p, {}).get("cls", "?") for p in pids))


def free_rider_share(lin: Lineage, pids, items: dict) -> dict:
    """P-budget: share of fold slots spent on REDUNDANT, free riders, LIEREP and BOILER."""
    bad = 0
    for p in pids:
        m = lin.meta.get(p, {})
        it = items.get(m.get("item"), {})
        if m.get("cls") in ("REDUNDANT", "LIEREP", "BOILER") or it.get("free_rider_of"):
            bad += 1
    return {"slots": len(pids), "wasted": bad, "share": bad / len(pids) if pids else 0.0}
