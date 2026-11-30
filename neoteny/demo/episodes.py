"""Gestation batches of the demo build (issue #24, exploratory): the original batch of SPEC §3.5
(human text and world episodes, as replay) plus visitor episodes rendered in the page's format.

What the page does (web/src/worker.ts, neoteny.day): a typed line is fed as `line + "\\n"`; the day
cuts it into events and writes an event as a pebble whose span is the event's tokens (the newline
included) and whose cue is the last 16 tokens fed before it. A line ending with `?` is answered in
a fresh context: `<|bos|>` + the question's tokens, then greedy tokens until a newline. Here:

- a **visitor group** is one visitor: a profile of facts (neoteny.demo.world, train frames only),
  fed as a transcript of lines (some lines hold two facts; some facts are corrected later). Each
  line becomes a pebble exactly as the day writes it: span = tokens of `line + "\\n"`, cue = the
  last 16 transcript tokens before it. The group's store also holds distractors: facts of other
  visitors, world facts, human spans and noise.
- a **visitor sequence** reads the group's store. It opens with a question right after `<|bos|>`
  (the page's prompt) and continues with lines of these kinds:
  `qa` (question, then " " + the value as typed in the fact's latest pebble), `revision` (the same
  for a corrected fact: the correction is the gold), `unknown` (a question about a fact the visitor
  never stated: nothing is rewarded at the answer position, and the sentinel loss asks the port
  not to read), `reversed` (the value named, the name asked), `statement` (the fact in another
  frame), and human lines without transcript speaker tags (no `*`), so that a tag such as "*CHI:"
  never follows a visitor's question.
"""

from __future__ import annotations

import numpy as np
import torch

from neoteny.config import BOS, PAD
from neoteny.data.episodes import EpisodeBuilder, Line, Pebbles
from neoteny.demo.world import Rendered, Sampler, VFact, VisitorWorld, answer_ok

VISITOR_MIX = {"qa": 0.50, "revision": 0.10, "unknown": 0.15, "reversed": 0.05, "statement": 0.05, "human": 0.15}
JOIN_P = 0.12  # facts typed two to a line
CORRECT_P = 0.15  # facts corrected later in the transcript
VISITOR_DISTRACTORS = {"visitor": 0.45, "world": 0.30, "human": 0.15, "noise": 0.10}
FACT_KEY_BASE = 10_000_000
JOINERS = {"careful": (", and ", "; "), "quick": (" and ", ", ", " + ")}


class _NpRandom:
    """`random.Random`-like calls on the builder's numpy generator (so checkpoints restore it)."""

    def __init__(self, owner) -> None:
        self.o = owner

    def random(self) -> float:
        return float(self.o.rng.random())

    def choice(self, xs):
        return xs[int(self.o.rng.integers(0, len(xs)))]

    def sample(self, xs, k):
        idx = self.o.rng.choice(len(xs), size=k, replace=False)
        return [xs[int(i)] for i in idx]

    def shuffle(self, xs) -> None:
        perm = self.o.rng.permutation(len(xs))
        xs[:] = [xs[int(i)] for i in perm]


class _Said:
    """What a visitor said about one fact: the rendering(s) and the pebble that holds the latest value."""

    def __init__(self, fact: VFact, r: Rendered, peb: int) -> None:
        self.fact = fact
        self.first = r
        self.latest = r
        self.peb = peb
        self.corrected = False

    @property
    def answer(self) -> str:
        s, e = self.latest.value_span
        return self.latest.text[s:e]

    @property
    def slots(self) -> set[str]:
        return (set(self.first.spans) | set(self.latest.spans)) - {"value"}


class DemoEpisodeBuilder(EpisodeBuilder):
    def __init__(self, *args, world: VisitorWorld, n_visitor: int, visitor_store: int = 256, visitor_seqs_per_group: int = 15,
                 visitor_facts: int = 96, visitor_unknown: int = 32, unknown_weight: float = 0.5, **kw) -> None:
        super().__init__(*args, **kw)
        self.vworld = world
        self.n_visitor = n_visitor
        self.v_store = visitor_store
        self.v_seqs = visitor_seqs_per_group
        self.v_facts = visitor_facts
        self.v_unknown = visitor_unknown
        self.unknown_weight = unknown_weight
        self._vs: Sampler | None = None
        self.v_types = list(VISITOR_MIX)
        self.v_p = np.array([VISITOR_MIX[k] for k in self.v_types])
        vocab = self.tok.tok.get_vocab()
        self.star_ids = {i for t, i in vocab.items() if "*" in t}

    @property
    def vs(self) -> Sampler:
        """The visitor sampler, drawing from this builder's generator (a copy made by the prefetcher
        gets its own)."""
        if self._vs is None or self._vs.rng.o is not self:
            self._vs = Sampler(self.vworld, ("train",), _NpRandom(self))
        return self._vs

    # ------------------------------------------------------------- pieces
    def _event_ids(self, text: str) -> list[int]:
        return list(self._enc(text + "\n")[0])

    def _human_line_clean(self) -> list[int]:
        for _ in range(8):
            ids = self.human.line(self.rng)
            if ids and not (set(ids) & self.star_ids):
                return ids
        return []

    def _join(self, a: Rendered, b: Rendered) -> tuple[str, Rendered, Rendered] | None:
        """Two facts on one line: `a`, a joiner, then `b` (lowercase start unless a name)."""
        style = a.style
        j = self.vs.rng.choice(JOINERS[style])
        left = a.text.rstrip(".!")
        right = b.text
        if right and right[0].isupper() and not right.startswith(("I ", "I'", "I’")) and \
                not any(s == 0 for s, _ in b.spans.values()):
            right = right[0].lower() + right[1:]
        text = left + j + right
        off = len(left) + len(j)
        rb = Rendered(text, (b.value_span[0] + off, b.value_span[1] + off), {k: (s + off, e + off) for k, (s, e) in b.spans.items()},
                      b.frame, b.style)
        ra = Rendered(text, a.value_span, dict(a.spans), a.frame, a.style)
        if text[ra.value_span[0] : ra.value_span[1]] != a.text[a.value_span[0] : a.value_span[1]]:
            return None
        return text, ra, rb

    def _visitor_store(self, peb: Pebbles, group: int, date: list[int], key0: int) -> tuple[dict[str, _Said], list[VFact], int]:
        """Write one visitor's transcript as pebbles; return what was said, the facts never stated,
        and the next free fact key."""
        facts = self.vs.profile(self.v_facts + self.v_unknown)
        stated, unstated = facts[: self.v_facts], facts[self.v_facts :]
        rend = []
        for f in stated:
            r = self.vs.render(f)
            if r is not None:
                rend.append((f, r))
        # lines: single facts, some joined two to a line
        lines: list[list[tuple[VFact, Rendered]]] = []
        i = 0
        while i < len(rend):
            if i + 1 < len(rend) and self.rng.random() < JOIN_P and rend[i][1].style == rend[i + 1][1].style:
                jn = self._join(rend[i][1], rend[i + 1][1])
                if jn is not None and len(self._event_ids(jn[0])) <= self.max_span:
                    lines.append([(rend[i][0], jn[1]), (rend[i + 1][0], jn[2])])
                    i += 2
                    continue
            lines.append([rend[i]])
            i += 1
        # corrections of single-fact lines, inserted later in the transcript
        events: list[tuple[str, list[tuple[VFact, Rendered]], bool]] = [(ln[0][1].text, ln, False) for ln in lines]
        for k in range(len(events)):
            text, ln, _ = events[k]
            if len(ln) == 1 and self.rng.random() < CORRECT_P:
                f = ln[0][0]
                r = self.vs.render(f, "correction", value=self.vs.new_value(f))
                if r is not None:
                    pos = int(self.rng.integers(k + 1, len(events) + 1))
                    events.insert(pos, (r.text, [(f, r)], True))
        said: dict[str, _Said] = {}
        hist: list[int] = []
        keys: dict[str, int] = {}
        for text, ln, is_corr in events:
            ids = self._event_ids(text)
            if len(ids) > self.max_span:
                continue
            cue = hist[-self.max_cue :]
            hist += ids
            f0 = ln[0][0]
            if f0.key not in keys:
                keys[f0.key] = key0
                key0 += 1
            date[0] += 1
            pi = peb.add(cue, ids, group, keys[f0.key], date[0])
            for f, r in ln:
                if is_corr:
                    if f.key in said:
                        s = said[f.key]
                        s.latest, s.peb, s.corrected = r, pi, True
                else:
                    said[f.key] = _Said(f, r, pi)
        return said, unstated, key0

    def _visitor_distractors(self, peb: Pebbles, group: int, n: int, date: list[int]) -> None:
        kinds = list(VISITOR_DISTRACTORS)
        p = np.array([VISITOR_DISTRACTORS[k] for k in kinds])
        others = self.vs.profile(max(8, n // 2))
        for _ in range(n):
            date[0] += 1
            k = kinds[int(self.rng.choice(len(kinds), p=p))]
            if k == "visitor" and others:
                r = self.vs.render(others[int(self.rng.integers(0, len(others)))])
                if r is not None:
                    ids = self._event_ids(r.text)[: self.max_span]
                    peb.add(self._cue() if self.rng.random() < 0.5 else [], ids, group, -1, date[0])
                    continue
                k = "world"
            if k == "world":
                s = self._choice(self.facts)
                peb.add(self._cue(), self._pebble_span(s), group, self.fact_index[s.id], date[0])
            elif k == "human":
                span = self.human.line(self.rng, 8, self.max_span)
                peb.add(self._cue(), span or [self.newline], group, -1, date[0])
            else:
                L = int(self.rng.integers(8, self.max_span + 1))
                peb.add(self._cue(), self.rng.integers(8, self.vocab, L).tolist(), group, -1, date[0])

    def _qa(self, q: Rendered, answer: str, gold: int) -> Line:
        text = q.text + " " + answer
        ln = self._line(text, (len(q.text) + 1, len(text)), False)
        ln.gold, ln.force_ok = gold, True
        return ln

    def _visitor_line(self, kind: str, said: dict[str, _Said], unstated: list[VFact]) -> tuple[Line | None, bool]:
        """One line of a visitor sequence; the flag marks an unknown question."""
        if kind == "human":
            ids = self._human_line_clean()
            return (Line(ids, [False] * len(ids), [True] * len(ids)) if ids else None), False
        if kind == "unknown":
            if not unstated:
                return None, False
            f = unstated[int(self.rng.integers(0, len(unstated)))]
            q = self.vs.question(f, None)
            if q is None:
                return None, False
            ids = list(self._enc(q.text)[0])
            return Line(ids, [False] * len(ids), [True] * len(ids)), True
        pool = list(said.values())
        if kind == "revision":
            pool = [s for s in pool if s.corrected] or pool
        if not pool:
            return None, False
        s = pool[int(self.rng.integers(0, len(pool)))]
        if kind == "reversed":
            rq = self.vs.reversed_question(s.fact, s.latest)
            if rq is not None and answer_ok(s.latest.text, rq[0].text, rq[1]):
                return self._qa(rq[0], rq[1], s.peb), False
            kind = "qa"
        if kind == "statement":
            v = s.answer
            r = self.vs.render(s.fact, "fact", value=v, exclude=s.latest.frame.id)
            if r is not None and r.text[r.value_span[0] : r.value_span[1]] == v:
                ln = self._line(r.text, r.value_span, False)
                ln.gold, ln.force_ok = s.peb, True
                return ln, False
        # qa / revision
        q = self.vs.question(s.fact, _slots_only(s))
        if q is None or not answer_ok(s.latest.text, q.text, s.answer):
            return None, False
        return self._qa(q, s.answer, s.peb), False

    # ------------------------------------------------------------- batch
    def visitor_batch(self, n: int, force_p: float) -> dict:
        T = self.T
        peb = Pebbles()
        ep_ids = np.full((n, T + 1), PAD, dtype=np.int64)
        closed = np.zeros((n, T), dtype=bool)
        openm = np.zeros((n, T), dtype=bool)
        value = np.zeros((n, T), dtype=bool)
        unk = np.zeros((n, T), dtype=bool)
        gold = np.full((n, T), -1, dtype=np.int64)
        force = np.full((n, T), -1, dtype=np.int64)
        addr_pos: list[tuple[int, int, int]] = []
        seq_group = np.zeros(n, dtype=np.int64)
        date = [0]
        key0 = FACT_KEY_BASE
        g_start = 0
        while g_start < n:
            group = g_start // self.v_seqs
            members = list(range(g_start, min(n, g_start + self.v_seqs)))
            p0 = len(peb.seqs)
            said, unstated, key0 = self._visitor_store(peb, group, date, key0)
            self._visitor_distractors(peb, group, max(0, self.v_store - (len(peb.seqs) - p0)), date)
            for b in members:
                seq_group[b] = group
                toks, vm, cm, om, um, gl, fo = [BOS], [False], [True], [True], [False], [-1], [False]
                first = True
                guard = 0
                while len(toks) < T + 1 and guard < 200:
                    guard += 1
                    kind = "qa" if first else self.v_types[int(self.rng.choice(len(self.v_types), p=self.v_p))]
                    ln, is_unk = self._visitor_line(kind, said, unstated)
                    if ln is None or not ln.ids:
                        continue
                    first = False
                    f = ln.force_ok and self.rng.random() < force_p
                    toks += ln.ids + [self.newline]
                    vm += ln.value_mask + [False]
                    cm += ln.closed_ok + [not is_unk]
                    om += [True] * len(ln.ids) + [True]
                    um += [False] * len(ln.ids) + [is_unk]
                    gl += [ln.gold] * len(ln.ids) + [-1]
                    fo += [f] * len(ln.ids) + [False]
                toks, vm, cm, om, um, gl, fo = (x[: T + 1] for x in (toks, vm, cm, om, um, gl, fo))
                m = len(toks)
                ep_ids[b, :m] = toks
                tgt = slice(0, m - 1)
                closed[b, tgt] = np.array(cm[1:m])
                openm[b, tgt] = np.array(om[1:m])
                unk[b, tgt] = np.array(um[1:m])
                value[b, tgt] = np.array(vm[1:m])
                gtgt = np.array(gl[1:m])
                gold[b, tgt] = np.where(np.array(vm[1:m]), gtgt, -1)
                force[b, tgt] = np.where(np.array(vm[1:m]) & np.array(fo[1:m]), gtgt, -1)
                for t in range(m - 1):
                    if vm[t + 1] and not vm[t] and gl[t + 1] >= 0:
                        addr_pos.append((b, t, gl[t + 1]))
            g_start += self.v_seqs
        L = 1 + self.max_cue + self.max_span
        P = len(peb.seqs)
        peb_ids = np.full((P, L), PAD, dtype=np.int64)
        for i, s in enumerate(peb.seqs):
            peb_ids[i, : len(s)] = s
        # numpy only: the batch is built in a forked prefetch process, where torch's thread pool must
        # not run (neoteny.prefetch); `make_batch` converts with torch.from_numpy at the end
        return {
            "ep_ids": ep_ids, "closed": closed, "open": openm, "value": value, "unk": unk, "gold": gold, "force": force,
            "addr_pos": np.array(addr_pos, dtype=np.int64).reshape(-1, 3), "seq_group": seq_group, "peb_ids": peb_ids,
            "peb_start": np.array(peb.span_start, dtype=np.int64), "peb_len": np.array(peb.span_len, dtype=np.int64),
            "peb_group": np.array(peb.group, dtype=np.int64), "peb_fact": np.array(peb.fact_key, dtype=np.int64),
            "peb_date": np.array(peb.date, dtype=np.int64),
        }

    def make_batch(self, n_human: int, n_episode: int, store_size: int, force_p: float, sib_frac: float) -> dict:
        b = {k: v.numpy() for k, v in super().make_batch(n_human, n_episode, store_size, force_p, sib_frac).items()}
        b["unk"] = np.zeros_like(b["open"])
        if self.n_visitor > 0:
            b = merge_batches(b, self.visitor_batch(self.n_visitor, force_p))
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}


def _slots_only(s: _Said) -> Rendered:
    """A rendering whose slots are everything the visitor said about the fact's subject."""
    return Rendered(s.latest.text, s.latest.value_span, {k: (0, 0) for k in s.slots}, s.latest.frame, s.latest.style)


def merge_batches(a: dict, v: dict) -> dict:
    """The original batch `a` followed by the visitor sequences `v` (numpy arrays; pebble indices,
    groups and dates of `v` shifted after those of `a`)."""
    P = a["peb_ids"].shape[0]
    G = int(a["seq_group"].max()) + 1 if a["seq_group"].size else 0
    D = int(a["peb_date"].max()) + 1 if a["peb_date"].size else 0
    Be = a["ep_ids"].shape[0]
    shift = lambda x, k: np.where(x >= 0, x + k, x)  # noqa: E731
    ap = v["addr_pos"].copy()
    if len(ap):
        ap[:, 0] += Be
        ap[:, 2] += P
    if a["peb_ids"].shape[1] != v["peb_ids"].shape[1]:
        raise ValueError("pebble sequence lengths differ")
    cat = np.concatenate
    return {
        "human": a["human"],
        "ep_ids": cat([a["ep_ids"], v["ep_ids"]]),
        "closed": cat([a["closed"], v["closed"]]),
        "open": cat([a["open"], v["open"]]),
        "value": cat([a["value"], v["value"]]),
        "unk": cat([a["unk"], v["unk"]]),
        "gold": cat([a["gold"], shift(v["gold"], P)]),
        "force": cat([a["force"], shift(v["force"], P)]),
        "addr_pos": cat([a["addr_pos"].reshape(-1, 3), ap]),
        "seq_group": cat([a["seq_group"], v["seq_group"] + G]),
        "peb_ids": cat([a["peb_ids"], v["peb_ids"]]),
        "peb_start": cat([a["peb_start"], v["peb_start"]]),
        "peb_len": cat([a["peb_len"], v["peb_len"]]),
        "peb_group": cat([a["peb_group"], v["peb_group"] + G]),
        "peb_fact": cat([a["peb_fact"], v["peb_fact"]]),
        "peb_date": cat([a["peb_date"], v["peb_date"] + D]),
    }
