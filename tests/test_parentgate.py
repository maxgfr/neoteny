"""Issue #5 (docs/PARENT.md): the write-gate hook of the day, the event rows the parent reads, and the
report's statistics."""

from types import SimpleNamespace

import numpy as np

from neoteny.config import BOS, DayConstants
from neoteny.day import Day
from neoteny.parentgate import GateDay, auroc, boot_diff, event_class, event_rows
from neoteny.store import Store

NL = 9
CONSTS = dict(tau_open=-1.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.3,
              returns_required=1, live_cap=64, reserve_cap=64)


class Tok:
    """A reversible character tokenizer inside the fixture's vocabulary."""

    def encode(self, s):
        return [NL if ch == "\n" else 100 + ord(ch) - 32 for ch in s]

    def decode(self, ids):
        return "".join("\n" if i == NL else chr(i - 100 + 32) for i in ids if i != BOS)


def _data():
    tok = Tok()
    human = tok.encode("the cat sat on the mat and then it slept for a long time in the sun. " * 2)
    return SimpleNamespace(tok=tok, newline=NL, human_chunk=lambda split, k, starts=None: human[64 * k : 64 * k + 64])


BY_DAY = {
    0: [{"text": "Ines lives in Lyon. She has a dog.", "cls": "RET", "role": "first", "item": "r1"},
        {"human_index": 0, "cls": "HUMAN", "role": "human", "item": "h0"},
        {"text": "plop zib quark", "cls": "NOISE", "role": "noise", "item": "n1"}],
    1: [{"text": "Where does Ines live? In Lyon.", "cls": "RET", "role": "return", "item": "r1"},
        {"human_index": 1, "cls": "HUMAN", "role": "human", "item": "h1"}],
}


def _feed(day, data, events):
    reps = []
    for ev in events:
        if ev.get("human_index") is not None:
            reps += day.feed_tokens(data.human_chunk("dev", ev["human_index"]), "world")
        else:
            reps += day.feed(ev["text"] + "\n", "world")
    return reps


def test_event_rows_follow_the_days_context(fixture_model):
    """The rows' strings and contexts are the ones the day sees at each event's start."""
    data = _data()
    rows = event_rows(BY_DAY, data, "dev", None, 2, fixture_model.cfg.context, fixture_model.cfg.max_span)
    seen = []

    class Spy(Day):
        def feed_event(self, tokens, origin="world", learn=True, force_write=False):
            seen.append((self.tok.decode(tokens), self.tok.decode([t for t in self.ctx if t != BOS])))
            return super().feed_event(tokens, origin, learn, force_write)

    store = Store()
    for d in (0, 1):
        day = Spy(fixture_model, store, DayConstants(**CONSTS), Tok(), newline_id=NL)
        day.set_day(d)
        _feed(day, data, BY_DAY[d])
    assert [(r["text"], r["context"]) for r in rows] == seen
    assert any(len(r["context"]) >= fixture_model.cfg.context // 2 for r in rows)  # the window shifted at least once
    assert [r["j"] for r in rows if r["day"] == 1][0] == 0


def test_gate_hook_none_is_the_raw_gate_and_gatday_matches_the_rows(fixture_model):
    data = _data()
    rows = event_rows(BY_DAY, data, "dev", None, 2, fixture_model.cfg.context, fixture_model.cfg.max_span)
    parent = {(r["day"], r["j"]): {"text_sha": r["text_sha"], "context_sha": r["context_sha"],
                                   "bits_ctx": 2.0 * r["bytes"], "bits_bare": 3.0 * r["bytes"]} for r in rows}

    def run(cls, **kw):
        store = Store()
        out = []
        for d in (0, 1):
            day = cls(fixture_model, store, DayConstants(**CONSTS), Tok(), newline_id=NL, **({**kw, "day_index": d} if kw else {}))
            day.set_day(d)
            out += _feed(day, data, BY_DAY[d])
        return store, out

    s_raw, r_raw = run(Day)
    s_a, r_a = run(GateDay, arm="a", parent=parent)
    assert [r.wrote for r in r_raw] == [r.wrote for r in r_a]
    assert np.array_equal(s_raw.ring_values(), s_a.ring_values())
    s_b, r_b = run(GateDay, arm="b", parent=parent)
    rec = [r.gate_record for r in r_b]
    assert all(abs(x["parent_bpb"] - 2.0) < 1e-12 and abs(x["parent_bpb_bare"] - 3.0) < 1e-12 for x in rec)
    assert all(abs(x["delta"] - (x["child_bpb"] - 2.0)) < 1e-9 for x in rec)
    # the ring holds the arm's score, not g
    assert np.allclose(s_b.ring_values(), np.array([x["delta"] for x in rec], dtype=np.float32))


def test_auroc_and_bootstrap():
    rng = np.random.default_rng(0)
    pos, neg = list(rng.normal(1, 1, 40)), list(rng.normal(0, 1, 50))
    brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg])
    assert abs(auroc(pos, neg) - brute) < 1e-12
    assert auroc([1, 1], [1, 1]) == 0.5
    c = boot_diff(np.array([1, 1, 0, 1]), np.array([0, 1, 0, 0]), n=200)
    assert c["n"] == 4 and abs(c["diff"] - 50.0) < 1e-9 and c["lo"] <= c["diff"] <= c["hi"]


def test_event_class():
    assert event_class("RET", "first") == ["RET", "RET_first"]
    assert event_class("RET", "return") == ["RET", "RET_return"]
    assert event_class("NOISE", "noise") == ["NOISE"]
