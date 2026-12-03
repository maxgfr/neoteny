"""The day (SPEC §2.5): forward-only, deterministic, fp32 on CPU.

Text is cut into events; each event is read through the port, credited to the pebbles it read,
and may write a pebble, reinstate one from the reserve, and trigger erasure or eviction.

Context rules (SPEC §9.3 and docs/SPEC-NOTES.md):
- the context starts with <|bos|>; a newline ends the event that holds it; text is also cut after
  `. ? !` followed by a space (the space stays with the next event, as in running text) and every
  32 tokens (docs/SPEC-NOTES.md note 8, the engine's `split_events`);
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
from neoteny.store import F32, ORIGIN_NAMES, Flag, Origin, Pebble, Status, Store, inc32

_SPLIT_RE = re.compile(r"(?<=[.?!])(?= )")
_LINE_RE = re.compile(r"(?<=\n)")


def split_line(line: str) -> list[str]:
    """Cut a line after `. ? !` followed by a space; the space opens the next piece (as the engine's
    `split_events`: any space, even one that ends the line)."""
    return [p for p in _SPLIT_RE.split(line) if p]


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
    # per pebble read in the event: alpha mass summed over its read positions, and its exact
    # leave-one-out relief summed over the event (shadow included, mass floor not applied);
    # diagnostics for the arms and the credit measurement of issue #12
    pebble_mass: dict[int, float] = field(default_factory=dict)
    pebble_relief: dict[int, float] = field(default_factory=dict)


@dataclass
class _Pos:
    """Model outputs at one context position."""

    logits: torch.Tensor  # [V]
    a: torch.Tensor  # [A]
    q: torch.Tensor  # [A]
    rho: torch.Tensor  # [d]


class Day:
    # Optional write-gate score (issue #5, neoteny.parentgate): called as gate_score(tokens, rep)
    # after steps 1-4; its value replaces g in step 5 (the ring and the percentile) and so in the
    # reinstatement of step 6. None keeps SPEC §2.5: the gate reads g. The pebble keeps g either way.
    gate_score = None

    def __init__(
        self,
        model: Poucet,
        store: Store,
        consts: DayConstants,
        tokenizer=None,
        newline_id: int | None = None,
        clock: int = 0,
    ) -> None:
        if model.cfg.port_kind != "pointer":
            raise NotImplementedError(
                "the day reads with the pointer port only; the cross-attention day of Amendment 4 is "
                "specified in docs/SPEC-NOTES.md (note 51, optional since Amendment 5)"
            )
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
        """Append tokens to the context; return the outputs at each appended token's position.

        Before a token is appended to a full context (256 tokens), the oldest 128 are dropped and
        the rest is recomputed from position 0; the token then goes at position 128. Outputs of
        tokens appended before the shift are those computed before it."""
        T = self.cfg.context
        outs: list[_Pos] = []
        pending = 0
        for tok in tokens:
            if len(self.ctx) >= T:
                if pending:
                    outs.extend(self._forward(self.ctx)[-pending:])
                self.ctx = self.ctx[T // 2 :]
                pending = 0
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

    def set_day(self, day: int, clock: int | None = None) -> None:
        self.store.day = max(self.store.day, day)
        if clock is not None:
            self.clock = clock

    def set_clock(self, unix: int) -> None:
        """Injected clock: day = floor((clock - birth_unix) / 86400), never decreasing; birth_unix is
        set by the first call on a fresh store."""
        if self.store.birth_unix == 0 and not self.store.live and not self.store.reserve and self.store.next_id == 1:
            self.store.birth_unix = int(unix)
        self.clock = int(unix)
        self.store.day = max(self.store.day, (self.clock - self.store.birth_unix) // 86400)

    # ------------------------------------------------------------- input
    def events_of(self, text: str) -> list[list[int]]:
        """Token lists of the events of a text.

        A newline ends the event that contains it (the newline is the event's last token); after
        `. ? !` followed by a space the event ends and the space opens the next one. Every piece is
        tokenised separately and cut every 32 tokens; empty pieces are dropped."""
        out = []
        for line in (x for x in _LINE_RE.split(text) if x):  # at "\n" only, as the engine
            nl = line.endswith("\n")
            body = line[:-1] if nl else line
            pieces = split_line(body)
            if nl:
                if pieces:
                    pieces[-1] += "\n"
                else:
                    pieces = ["\n"]
            for piece in pieces:
                ids = self.tok.encode(piece)
                for k in range(0, len(ids), self.cfg.max_span):
                    out.append(ids[k : k + self.cfg.max_span])
        return [e for e in out if e]

    def feed(self, text: str, origin: str = "world", learn: bool = True, force_write: bool = False) -> list[EventReport]:
        """Feed text as events. `force_write` writes every learning event as a pebble whatever its
        surprise (the demo's chat mode, issue #38: a visitor's statement is always written and
        credit decides what stays); the ring, the reinstatement and everything else are unchanged."""
        return [self.feed_event(ids, origin, learn, force_write) for ids in self.events_of(text)]

    def feed_tokens(self, ids: list[int], origin: str = "world", learn: bool = True) -> list[EventReport]:
        """Feed pre-tokenised text (e.g. a human chunk), cut every 32 tokens."""
        return [self.feed_event(ids[k : k + self.cfg.max_span], origin, learn) for k in range(0, len(ids), self.cfg.max_span)]

    def _fresh_keys(self, cue: list[int], span: list[int]) -> tuple[np.ndarray, np.ndarray, list[_Pos]]:
        """Keys of a span read in a fresh context `<|bos|> + cue + span` (teach and re-keying)."""
        outs = self._forward([BOS] + cue + span)
        states = outs[len(cue) :]  # the state before the span, then the span
        a8, k8 = self._keys_of(states, len(span))
        return a8, k8, outs

    def _keys_of(self, states: list[_Pos], n: int) -> tuple[np.ndarray, np.ndarray]:
        port = self.model.port
        with torch.no_grad():
            rho = torch.stack([s.rho for s in states])[None]  # [1, n+1, d]
            A, K, _ = port.pebble_keys(rho, torch.tensor([1]), torch.tensor([n]))
        return q8_int(A[0]).numpy(), q8_int(K[0]).numpy()

    def teach(self, cue: str, text: str, origin: str = "user") -> int:
        """Explicit write (SPEC §9.4): bypasses the write gate. Keys come from a fresh context holding
        `<|bos|>`, the cue (its last 16 tokens) and the text (its first 32 tokens); `g` is the
        open-book surprise of that pass against the live store. Returns the id of an identical live
        pebble instead of writing a duplicate. Neither the running context nor the ring changes."""
        cue_ids = self.tok.encode(cue) if cue else []
        return self.teach_tokens(cue_ids, self.tok.encode(text), origin)

    def teach_tokens(self, cue_ids: list[int], ids: list[int], origin: str = "user") -> int:
        """`teach` on token ids (the cue's last 16, the text's first 32): an evaluation store
        written token for token, without a decode and re-encode."""
        org = ORIGIN_NAMES[origin] if isinstance(origin, str) else Origin(origin)
        cue_ids = list(cue_ids)[-self.cfg.max_cue :] if cue_ids else []
        span = list(ids)[: self.cfg.max_span]
        a8, k8, outs = self._fresh_keys(cue_ids, span)
        dup = self._duplicate(span, a8)
        if dup is not None:
            return dup
        positions = outs[len(cue_ids) : len(cue_ids) + len(span)]
        live = [self.store.live[i] for i in sorted(self.store.live)]
        rd = self._read_event(positions, span, live)
        nll = sorted((F32(-x) for x in rd["logpo"]), reverse=True)
        return self._add_pebble(span, cue_ids, a8, k8, org, sum_f32(nll[:3]))

    def rekey(self) -> int:
        """Recompute every pebble's keys from `<|bos|> + cue + span` (after a base change)."""
        n = 0
        for p in list(self.store.live.values()) + list(self.store.reserve.values()):
            p.addr, p.keys, _ = self._fresh_keys(list(p.cue[-self.cfg.max_cue :]), list(p.span))
            n += 1
        self.store.invalidate()
        return n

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
        mass_sum: dict[int, float] = {}
        shadow: set[int] = set()
        pairs: list[tuple[Pebble, Pebble]] = []
        logpo, logpc, mm, read_sets, argmax_ok, Rs, scs = [], [], [], [], [], [], []
        for t, (pos, gold) in enumerate(zip(positions, golds)):
            cand, sc = self._candidates(pos.a, pebbles, A, ids)
            R, conf = resolve(cand, self.c)
            r = self._mix(pos, gold, R, sc, full=True)
            logpo.append(float(r["logpo"]))
            logpc.append(float(r["logpc"]))
            mm.append(r["m"])
            read_sets.append([p.id for p in R])
            Rs.append(R)
            scs.append(sc)
            if r["m"] > self.c.succ_mass:
                argmax_ok.append(r["argmax"] == gold)
            for k, p in enumerate(R):
                relief.setdefault(p.id, []).append(float(F32(float(r["logpo"])) - F32(r["loo"][k])))
                mass[p.id] = max(mass.get(p.id, 0.0), r["mass"][k])
                mass_sum[p.id] = mass_sum.get(p.id, 0.0) + r["mass"][k]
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
            "mass_sum": mass_sum,
            "shadow": shadow,
            "pairs": pairs,
            "logpo": logpo,
            "logpc": logpc,
            "m": mm,
            "read_sets": read_sets,
            "R": Rs,
            "sc": scs,
            "succ_ok": bool(argmax_ok) and all(argmax_ok),
        }

    # ------------------------------------------------------------- event
    def feed_event(self, tokens: list[int], origin: str | int = "world", learn: bool = True, force_write: bool = False) -> EventReport:
        org = ORIGIN_NAMES[origin] if isinstance(origin, str) else Origin(origin)
        c, store = self.c, self.store
        learning = learn and org != Origin.SELF
        expired = expire_parent(store, store.day, c) if learning else []
        # the last <= 16 tokens before the event, a leading <|bos|> excluded (docs/STORE.md)
        start = 1 if self.hist and self.hist[0] == BOS else 0
        cue = self.hist[max(start, len(self.hist) - self.cfg.max_cue) :]
        prev = self.last
        outs = self._advance(tokens)
        positions = [prev] + outs[:-1]  # position t predicts tokens[t]
        live = [store.live[i] for i in sorted(store.live)]
        rd = self._read_event(positions, tokens, live)

        logpo = rd["logpo"]
        need = sum_f32(F32(lo) - F32(lc) for lo, lc in zip(logpo, rd["logpc"]))
        nll = sorted((F32(-x) for x in logpo), reverse=True)
        g = sum_f32(nll[:3])
        rep = EventReport(len(tokens), float(g), float(need), int(org), read_sets=rd["read_sets"], memory_mass=rd["m"],
                          logp_open=logpo, logp_closed=rd["logpc"], erased=list(expired),
                          pebble_mass=dict(rd["mass_sum"]),
                          pebble_relief={pid: float(sum_f32(v)) for pid, v in rd["relief"].items()})

        any_relief = False
        if learning:
            # recur, with the store and the returns as they were at the start of the event
            last_a = outs[-1].a.numpy().astype(np.float32)
            for p in live:
                if F32(np.dot(p.addr_f32(), last_a)) >= F32(c.tau_open) and is_distinct(tokens, p, c.jaccard_max):
                    p.recur = inc32(p.recur)
            # 2. credit
            for pid in sorted(rd["relief"]):
                if rd["mass"][pid] <= c.mass_floor or pid not in store.live:
                    continue
                p = store.live[pid]
                u = sum_f32(rd["relief"][pid])
                distinct = is_distinct(tokens, p, c.jaccard_max)
                cr = apply_credit(p, u, need, distinct, org, cue, tokens, store.day, rd["succ_ok"], c, shadow=pid in rd["shadow"])
                rep.credited.append(cr)
                any_relief = any_relief or u > F32(c.epsilon)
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
        s = g if self.gate_score is None else F32(self.gate_score(tokens, rep))
        Q = store.percentile(c.write_percentile)
        rep.threshold = Q
        surprising = Q is None or s > F32(Q)
        if learning and (surprising or force_write):
            a8, k8 = self._keys_of([prev] + outs, len(tokens))
            if self._duplicate(tokens, a8) is None:
                rep.wrote = self._add_pebble(tokens, cue, a8, k8, org, g)
        if learning:
            store.ring_push(float(s))
            # 6. reinstate
            if surprising and not any_relief and store.reserve:
                rep.reinstated = self._reinstate(positions, tokens, rd)
            # 7. evict
            rep.evicted = evict(store, c)
        return rep

    def _duplicate(self, span: list[int], a8: np.ndarray) -> int | None:
        """A live pebble with the same span and address cosine >= tau_same, if any."""
        for pid in sorted(self.store.live):
            p = self.store.live[pid]
            if p.span == span and addr_cos(p.addr, a8) >= F32(self.c.tau_same):
                return pid
        return None

    def _add_pebble(self, span: list[int], cue: list[int], a8: np.ndarray, k8: np.ndarray, origin: Origin, g) -> int:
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
                span=list(span),
                addr=a8,
                keys=k8,
                g=F32(g),
                last_hit_day=self.store.day,
            )
        )
        return pid

    def _reinstate(self, positions: list[_Pos], tokens: list[int], rd: dict) -> int | None:
        """Step 6. The candidate is the reserve pebble (status reserve) with the highest address score
        at any prediction position (lowest id on ties). Its inclusion appends it to the event's
        recorded read sets at the positions where its score passes tau_open, without displacing the
        top K or applying the conflict rule; it returns if the relief it then earns exceeds epsilon."""
        res = [p for _, p in sorted(self.store.reserve.items()) if p.status == Status.RESERVE]
        if not res:
            return None
        A = np.stack([p.addr_f32() for p in res])
        scores = np.stack([(A @ pos.a.numpy().astype(np.float32)).astype(np.float32) for pos in positions])  # [T, n]
        best = scores.max(0)
        ids = np.array([p.id for p in res], dtype=np.int64)
        i = int(np.lexsort((ids, -best))[0])
        tau_open = F32(self.c.tau_open)
        if best[i] < tau_open:
            return None
        p = res[i]
        terms = []
        for t, (pos, gold) in enumerate(zip(positions, tokens)):
            if scores[t, i] < tau_open:
                continue
            R = rd["R"][t] + [p]
            sc = dict(rd["sc"][t])
            sc[p.id] = float(scores[t, i])
            r = self._mix(pos, gold, R, sc)
            terms.append(float(F32(float(r["logpo"])) - F32(r["loo"][len(R) - 1])))
        if terms and sum_f32(terms) > F32(self.c.epsilon):
            self.store.reinstate(p.id)
            return p.id
        return None
