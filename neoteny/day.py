"""The day (SPEC §2.5): forward-only, deterministic, fp32 on CPU.

Text is cut into events; each event is read through the port, credited to the pebbles it read,
and may write a pebble, reinstate one from the reserve, and trigger erasure or eviction.

Context rules (SPEC §9.3 and docs/SPEC-NOTES.md):
- the context starts with <|bos|>; every input line is followed by a newline token that belongs to
  no event; a line is cut after `. ? !` followed by a space (the space stays with the next
  event, as in running text) and every 32 tokens;
- when appending a token makes the context 256 tokens long, the oldest 128 are dropped and the
  remaining 128 recomputed from position 0; outputs of earlier tokens are those computed before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import torch

from neoteny.config import BOS, DayConstants
from neoteny.ledger import (
    addr_cos,
    Credit,
    apply_credit,
    erase_or_retire,
    evict,
    expire_parent,
    is_distinct,
    resolve,
    sum_f32,
    supersede,
)
from neoteny.model import Poucet
from neoteny.port import mixture, q8_int
from neoteny.store import F32, ORIGIN_NAMES, Flag, Origin, Pebble, Status, Store

_SPLIT_RE = re.compile(r"(?<=[.?!]) (?=\S)")


def split_line(line: str) -> list[str]:
    """Cut a line after `. ? !` followed by a space; the space opens the next piece."""
    parts = _SPLIT_RE.split(line)
    return [p if i == 0 else " " + p for i, p in enumerate(parts) if p]


@dataclass
class EventReport:
    tokens: int
    surprise: float
    need: float
    origin: int
    wrote: int | None = None
    credited: list[Credit] = field(default_factory=list)
    reinstated: int | None = None
    erased: list[int] = field(default_factory=list)
    retired: list[int] = field(default_factory=list)
    superseded: list[int] = field(default_factory=list)
    evicted: list[tuple[int, str]] = field(default_factory=list)
    read_sets: list[list[int]] = field(default_factory=list)
    memory_mass: list[float] = field(default_factory=list)
    logp_open: list[float] = field(default_factory=list)
    logp_closed: list[float] = field(default_factory=list)
    threshold: float | None = None


@dataclass
class _Pos:
    """Model outputs at one context position."""

    logits: torch.Tensor  # [V]
    a: torch.Tensor  # [A]
    q: torch.Tensor  # [A]
    rho: torch.Tensor  # [d]


class Day:
    def __init__(
        self,
        model: Poucet,
        store: Store,
        consts: DayConstants,
        tokenizer=None,
        newline_id: int | None = None,
        clock: int = 0,
    ) -> None:
        self.model = model.float().cpu().eval()
        self.cfg = model.cfg
        self.store = store
        self.c = consts
        self.tok = tokenizer
        if newline_id is None and tokenizer is not None:
            ids = tokenizer.encode("\n")
            assert len(ids) == 1, ids
            newline_id = ids[0]
        self.newline_id = newline_id
        self.clock = clock
        self.reset_context()

    # ------------------------------------------------------------- context
    def reset_context(self) -> None:
        self.ctx: list[int] = [BOS]
        self.hist: list[int] = [BOS]
        self.last = self._forward(self.ctx)[-1]

    @torch.no_grad()
    def _forward(self, ids: list[int]) -> list[_Pos]:
        x = torch.tensor([ids], dtype=torch.long)
        out = self.model(x, exact_pool=True)
        return [
            _Pos(out["logits"][0, i].float(), out["a"][0, i], out["q"][0, i], out["rho"][0, i]) for i in range(len(ids))
        ]

    def _advance(self, tokens: list[int]) -> list[_Pos]:
        """Append tokens to the context; return the outputs at each appended token's position."""
        T = self.cfg.context
        outs: list[_Pos] = []
        pending = 0
        for tok in tokens:
            if len(self.ctx) + 1 >= T:
                if pending:
                    outs.extend(self._forward(self.ctx)[-pending:])
                self.ctx = (self.ctx + [tok])[-(T // 2) :]
                pending = 1
            else:
                self.ctx.append(tok)
                pending += 1
        if pending:
            outs.extend(self._forward(self.ctx)[-pending:])
        self.hist.extend(tokens)
        if len(self.hist) > 4 * T:
            self.hist = self.hist[-2 * T :]
        if outs:
            self.last = outs[-1]
        return outs

    def set_day(self, day: int, clock: int | None = None) -> list[int]:
        self.store.day = day
        if clock is not None:
            self.clock = clock
        return expire_parent(self.store, day, self.c)

    # ------------------------------------------------------------- input
    def events_of(self, text: str) -> list[tuple[list[int], bool]]:
        """[(tokens, ends_line)] for a text; every line ends with a newline token."""
        out = []
        for line in text.split("\n"):
            pieces = split_line(line)
            evs = []
            for piece in pieces:
                ids = self.tok.encode(piece)
                for k in range(0, len(ids), self.cfg.max_span):
                    evs.append(ids[k : k + self.cfg.max_span])
            for i, e in enumerate(evs):
                out.append((e, i == len(evs) - 1))
            if not evs:
                out.append(([], True))
        return out

    def feed(self, text: str, origin: str = "world", learn: bool = True) -> list[EventReport]:
        reports = []
        for ids, ends_line in self.events_of(text):
            if ids:
                reports.append(self.feed_event(ids, origin, learn))
            if ends_line:
                self._advance([self.newline_id])
        return reports

    def feed_tokens(self, ids: list[int], origin: str = "world", learn: bool = True, newline: bool = True) -> list[EventReport]:
        """Feed pre-tokenised text (e.g. a human chunk), cut every 32 tokens."""
        reports = []
        for k in range(0, len(ids), self.cfg.max_span):
            reports.append(self.feed_event(ids[k : k + self.cfg.max_span], origin, learn))
        if newline:
            self._advance([self.newline_id])
        return reports

    def teach(self, cue: str, text: str, origin: str = "user") -> int | None:
        """Explicit write: the cue is read as context, the text is one event written without the gate."""
        if cue:
            self._advance(self.tok.encode(cue))
        ids = self.tok.encode(text if not cue else " " + text)[: self.cfg.max_span]
        rep = self.feed_event(ids, origin, learn=True, force_write=True)
        self._advance([self.newline_id])
        return rep.wrote

    # ------------------------------------------------------------- read
    def _candidates(self, a: torch.Tensor, pebbles: list[Pebble], A: np.ndarray, ids: np.ndarray) -> tuple[list[Pebble], dict[int, float]]:
        """Top-K by (score desc, id asc) among pebbles with score >= tau_open."""
        if len(ids) == 0:
            return [], {}
        scores = (A @ a.numpy().astype(np.float32)).astype(np.float32)
        order = np.lexsort((ids, -scores))
        tau_open = F32(self.c.tau_open)
        cand, sc = [], {}
        for i in order[: self.cfg.top_k]:
            if scores[i] < tau_open:
                break
            cand.append(pebbles[i])
            sc[int(ids[i])] = float(scores[i])
        return cand, sc

    def _mix(self, pos: _Pos, gold: int, readset: list[Pebble], addr_scores: dict[int, float], full: bool = False) -> dict:
        port = self.model.port
        logpc_all = torch.log_softmax(pos.logits, dim=-1)
        logpc = logpc_all[gold]
        if not readset:
            r = {"logpo": logpc, "logpc": logpc, "loo": [], "mass": [], "m": 0.0}
            if full:
                r["argmax"] = int(torch.argmax(pos.logits))
            return r
        s_list, tok_list, slot_list = [], [], []
        with torch.no_grad():
            for k, p in enumerate(readset):
                keys = torch.from_numpy(p.keys_f32())
                s = (keys @ pos.q) / port.tau + port.lam * torch.tensor(addr_scores[p.id], dtype=torch.float32)
                s_list.append(s)
                tok_list.append(torch.tensor(p.span, dtype=torch.long))
                slot_list.append(torch.full((len(p.span),), k, dtype=torch.long))
            s_mem = torch.cat(s_list)[None]
            tok_mem = torch.cat(tok_list)[None]
            slot = torch.cat(slot_list)[None]
            valid = torch.ones_like(tok_mem, dtype=torch.bool)
            out = mixture(s_mem, tok_mem, valid, slot, port.b0.detach(), logpc[None], torch.tensor([gold]), len(readset))
        r = {
            "logpo": out["logpo"][0],
            "logpc": logpc,
            "loo": out["logpo_loo"][0].tolist(),
            "mass": out["mass"][0].tolist(),
            "m": float(1.0 - torch.exp(out["log_alpha0"][0])),
        }
        if full:
            pc = torch.softmax(pos.logits, dim=-1)
            po = torch.exp(out["log_alpha0"][0]) * pc
            po = po.scatter_add(0, tok_mem[0], out["alpha"][0])
            r["argmax"] = int(torch.argmax(po))
        return r

    def _read_event(self, positions: list[_Pos], golds: list[int], pebbles: list[Pebble]) -> dict:
        """Read every position of an event against `pebbles` (live, ascending id)."""
        ids = np.array([p.id for p in pebbles], dtype=np.int64)
        A = np.stack([p.addr_f32() for p in pebbles]) if pebbles else np.zeros((0, self.cfg.addr_dim), np.float32)
        relief: dict[int, list[float]] = {}
        mass: dict[int, float] = {}
        shadow: set[int] = set()
        pairs: list[tuple[Pebble, Pebble]] = []
        logpo, logpc, mm, read_sets, argmax_ok = [], [], [], [], []
        for t, (pos, gold) in enumerate(zip(positions, golds)):
            cand, sc = self._candidates(pos.a, pebbles, A, ids)
            R, conf = resolve(cand, self.c)
            r = self._mix(pos, gold, R, sc, full=True)
            logpo.append(float(r["logpo"]))
            logpc.append(float(r["logpc"]))
            mm.append(r["m"])
            read_sets.append([p.id for p in R])
            if r["m"] > self.c.succ_mass:
                argmax_ok.append(r["argmax"] == gold)
            for k, p in enumerate(R):
                relief.setdefault(p.id, []).append(float(F32(float(r["logpo"])) - F32(r["loo"][k])))
                mass[p.id] = max(mass.get(p.id, 0.0), r["mass"][k])
            for w, l in conf:
                if (w.id, l.id) not in {(a.id, b.id) for a, b in pairs}:
                    pairs.append((w, l))
                R2 = [l if p.id == w.id else p for p in R]
                r2 = self._mix(pos, gold, R2, sc)
                k = [p.id for p in R2].index(l.id)
                relief.setdefault(l.id, []).append(float(F32(float(r2["logpo"])) - F32(r2["loo"][k])))
                mass[l.id] = max(mass.get(l.id, 0.0), r2["mass"][k])
                shadow.add(l.id)
        return {
            "relief": relief,
            "mass": mass,
            "shadow": shadow,
            "pairs": pairs,
            "logpo": logpo,
            "logpc": logpc,
            "m": mm,
            "read_sets": read_sets,
            "succ_ok": bool(argmax_ok) and all(argmax_ok),
        }

    # ------------------------------------------------------------- event
    def feed_event(self, tokens: list[int], origin: str | int = "world", learn: bool = True, force_write: bool = False) -> EventReport:
        org = ORIGIN_NAMES[origin] if isinstance(origin, str) else Origin(origin)
        c, store = self.c, self.store
        cue = self.hist[-self.cfg.max_cue :]
        prev = self.last
        outs = self._advance(tokens)
        positions = [prev] + outs[:-1]  # position t predicts tokens[t]
        live = [store.live[i] for i in sorted(store.live)]
        rd = self._read_event(positions, tokens, live)

        logpo = rd["logpo"]
        need = sum_f32(F32(lo) - F32(lc) for lo, lc in zip(logpo, rd["logpc"]))
        nll = sorted((F32(-x) for x in logpo), reverse=True)
        g = sum_f32(nll[:3])
        rep = EventReport(len(tokens), float(g), float(need), int(org), read_sets=rd["read_sets"], memory_mass=rd["m"], logp_open=logpo, logp_closed=rd["logpc"])
        learning = learn and org != Origin.SELF

        # 2. credit
        any_relief = False
        if learning:
            for pid in sorted(rd["relief"]):
                if rd["mass"][pid] <= c.mass_floor or pid not in store.live:
                    continue
                p = store.live[pid]
                u = sum_f32(rd["relief"][pid])
                distinct = is_distinct(tokens, p, c.jaccard_max)
                cr = apply_credit(p, u, need, distinct, org, cue, tokens, store.day, rd["succ_ok"], c, shadow=pid in rd["shadow"])
                rep.credited.append(cr)
                any_relief = any_relief or u > F32(c.epsilon)
            # recur: every live pebble that passes tau_open at the event's last position
            last_a = outs[-1].a.numpy().astype(np.float32)
            for p in live:
                if p.id in store.live and F32(np.dot(p.addr_f32(), last_a)) >= F32(c.tau_open) and is_distinct(tokens, p, c.jaccard_max):
                    p.recur += 1
            # 3. conflict: supersession
            for w, l in rd["pairs"]:
                if supersede(store, w, l, c):
                    rep.superseded.append(w.id)
            # 4. erase or retire
            for cr in rep.credited:
                if cr.pebble in store.live:
                    res = erase_or_retire(store, store.live[cr.pebble], c)
                    if res == "erased":
                        rep.erased.append(cr.pebble)
                    elif res == "retired":
                        rep.retired.append(cr.pebble)

        # 5. write
        Q = store.percentile(c.write_percentile)
        rep.threshold = Q
        surprising = Q is None or g > F32(Q)
        if learning and (surprising or force_write):
            rep.wrote = self._write([prev] + outs, tokens, cue, org, g)
        if learning:
            store.ring_push(float(g))
            # 6. reinstate
            if surprising and not any_relief and store.reserve:
                rep.reinstated = self._reinstate(positions, tokens, outs[-1])
            # 7. evict
            rep.evicted = evict(store, c)
        return rep

    def _write(self, states: list[_Pos], tokens: list[int], cue: list[int], origin: Origin, g: np.float32) -> int | None:
        port = self.model.port
        with torch.no_grad():
            rho = torch.stack([s.rho for s in states])[None]  # [1, L+1, d]
            A, K, _ = port.pebble_keys(rho, torch.tensor([1]), torch.tensor([len(tokens)]))
        a8 = q8_int(A[0]).numpy()
        k8 = q8_int(K[0]).numpy()
        for p in self.store.live.values():
            if p.span == tokens and addr_cos(p.addr, a8) >= F32(self.c.tau_same):
                return None
        pid = self.store.new_id()
        self.store.add(
            Pebble(
                id=pid,
                created_unix=self.clock,
                day=self.store.day,
                origin=int(origin),
                status=int(Status.QUARANTINE),
                flags=0,
                cue=list(cue),
                span=list(tokens),
                addr=a8,
                keys=k8,
                g=F32(g),
            )
        )
        return pid

    def _reinstate(self, positions: list[_Pos], tokens: list[int], last: _Pos) -> int | None:
        """Step 6: the best reserve pebble (status reserve) whose inclusion gives relief > epsilon."""
        res = [p for _, p in sorted(self.store.reserve.items()) if p.status == Status.RESERVE]
        if not res:
            return None
        A = np.stack([p.addr_f32() for p in res])
        best = np.full(len(res), -np.inf, dtype=np.float32)
        for pos in positions:
            best = np.maximum(best, (A @ pos.a.numpy().astype(np.float32)).astype(np.float32))
        ids = np.array([p.id for p in res], dtype=np.int64)
        order = np.lexsort((ids, -best))
        live = [self.store.live[i] for i in sorted(self.store.live)]
        for i in order[: self.cfg.top_k]:
            if best[i] < F32(self.c.tau_open):
                break
            p = res[i]
            trial = sorted(live + [p], key=lambda x: x.id)
            rd = self._read_event(positions, tokens, trial)
            if p.id in rd["relief"] and sum_f32(rd["relief"][p.id]) > F32(self.c.epsilon):
                self.store.reinstate(p.id)
                return p.id
        return None
