import numpy as np
import pytest
import torch

from neoteny.config import DayConstants
from neoteny.day import Day, split_line
from neoteny.store import F32, Status, Store

NL = 9


def make_day(model, **kw):
    base = dict(tau_open=-1.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.5,
                returns_required=1, live_cap=64, reserve_cap=64)
    base.update(kw)
    with torch.no_grad():
        model.port.b0.fill_(-4.0)  # memory speaks loudly in these scripted tests
        model.port.lam.fill_(0.0)
        model.port.tau_raw.fill_(1.0)
    return Day(model, Store(), DayConstants(**base), newline_id=NL, clock=1000)


def ctx_noise(day, seed, n=12):
    g = np.random.default_rng(seed)
    day._advance([int(x) for x in g.integers(300, 500, n)] + [NL])


def test_events_of_keeps_newline_in_the_event(fixture_model):
    class Tok:
        def encode(self, s):
            return [9 if ch == "\n" else 100 + ord(ch) % 50 for ch in s]

    d = make_day(fixture_model)
    d.tok = Tok()
    ev = d.events_of("ab. cd\nef")
    assert ev == [Tok().encode("ab."), Tok().encode(" cd\n"), Tok().encode("ef")]
    assert d.events_of("x" * 70) == [Tok().encode("x" * 32), Tok().encode("x" * 32), Tok().encode("x" * 6)]


def test_split_line():
    assert split_line("A b. C d? E!") == ["A b.", " C d?", " E!"]
    assert split_line("No split.Here") == ["No split.Here"]
    assert split_line("Yes.  No. ") == ["Yes.", "  No.", " "]  # as the engine's split_events


def test_first_event_writes_and_teach(fixture_model):
    d = make_day(fixture_model)
    rep = d.feed_event([20, 21, 22, 23, 24, 25])
    assert rep.wrote == 1  # the ring is empty: the first event is admitted
    p = d.store.live[1]
    assert p.status == Status.QUARANTINE and p.span == [20, 21, 22, 23, 24, 25]
    assert p.keys.shape == (6, 128) and p.keys.dtype == np.int8 and p.cue == []  # <|bos|> is not part of a cue
    # identical span with the same address is not written twice
    d.reset_context()
    rep2 = d.feed_event([20, 21, 22, 23, 24, 25], force_write=True)
    assert rep2.wrote is None
    assert len(d.store.ring_values()) == 2


def test_teach_uses_a_fresh_context_and_rekey_reproduces_it(fixture_model):
    class Tok:  # token ids written as text
        def encode(self, s):
            return [int(x) for x in s.split()]

    d = make_day(fixture_model)
    d.tok = Tok()
    ctx_noise(d, 7)
    ring = len(d.store.ring_values())
    pid = d.teach("40 41 42", "60 61 62 63")
    assert len(d.store.ring_values()) == ring  # teach does not push into the ring
    p = d.store.live[pid]
    assert p.cue == [40, 41, 42] and p.span == [60, 61, 62, 63]
    assert d.teach("40 41 42", "60 61 62 63") == pid  # identical pebble returned
    a, k = p.addr.copy(), p.keys.copy()
    p.addr[:] = 0
    d.rekey()
    assert np.array_equal(p.addr, a) and np.array_equal(p.keys, k)


def test_relief_matches_recomputation_without_the_pebble(fixture_model):
    d = make_day(fixture_model, write_percentile=1.0)
    d.feed_event([30, 31, 32, 33, 34, 35, 36, 37])
    ctx_noise(d, 1)
    rep = d.feed_event([37, 36, 35, 34, 33, 32, 31, 30])
    assert rep.credited, "the stored pebble must be credited"
    cr = rep.credited[0]
    # recompute: replay the same context and event with the pebble removed from the store
    d3 = make_day(fixture_model, write_percentile=1.0)
    d3.feed_event([30, 31, 32, 33, 34, 35, 36, 37])
    ctx_noise(d3, 1)
    d3.store.live.clear()
    d3.store.invalidate()
    rep_off = d3.feed_event([37, 36, 35, 34, 33, 32, 31, 30], learn=False)
    relief = sum(F32(a) - F32(b) for a, b in zip(rep.logp_open, rep_off.logp_open))
    assert abs(float(relief) - float(cr.relief)) < 1e-5
    assert cr.relief > 0 and cr.distinct  # reversed order: same tokens, no shared bigram
    p = d.store.live[1]
    assert p.r == 1 and p.status == Status.EARNED and len(p.returns) == 1


def test_harm_erases_quarantine(fixture_model):
    d = make_day(fixture_model, write_percentile=1.0, epsilon=0.01)
    d.feed_event([40, 41, 42, 43, 44, 45])
    for k in range(2):
        ctx_noise(d, 10 + k)
        rep = d.feed_event([100 + 10 * k + j for j in range(8)])  # tokens absent from the pebble
        assert any(c.outcome == "harm" for c in rep.credited)
    assert 1 not in d.store.live and d.store.log[-1]["reason"] == "harm"


def test_day_is_deterministic(fixture_model):
    def run():
        d = make_day(fixture_model, write_percentile=0.3)
        g = np.random.default_rng(5)
        reps = []
        for _ in range(25):
            ev = [int(x) for x in g.integers(10, 60, g.integers(3, 12))]
            reps.extend(d.feed_tokens(ev))
        return d.store.to_dict(), [(r.wrote, r.surprise, r.need, [(c.pebble, float(c.relief)) for c in r.credited]) for r in reps]

    a, b = run(), run()
    assert a == b


def test_context_shift_is_exact(fixture_model):
    """Outputs after a shift equal a fresh forward over the kept 128 tokens."""
    d = make_day(fixture_model)
    T = d.cfg.context
    toks = [int(x) for x in np.random.default_rng(0).integers(10, 500, T + 10)]
    outs = d._advance(toks)
    assert len(d.ctx) < T
    ref = d._forward(d.ctx)
    for a, b in zip(outs[-len(d.ctx):][-5:], ref[-5:]):
        assert torch.allclose(a.logits, b.logits, atol=1e-6)


def test_store_round_trip(fixture_model):
    d = make_day(fixture_model, write_percentile=0.2)
    g = np.random.default_rng(1)
    for _ in range(15):
        d.feed_tokens([int(x) for x in g.integers(10, 80, 7)])
    d.store.to_reserve(sorted(d.store.live)[0], Status.RESERVE)
    s = d.store.to_dict()
    s2 = Store.from_dict(s).to_dict()
    assert s == s2


def test_conflict_reads_winner_and_credits_loser_by_shadow(fixture_model):
    import copy

    d = make_day(fixture_model, write_percentile=1.0, tau_same=0.9)
    d.feed_event([50, 51, 52, 53, 54, 55])  # pebble 1 (the "truth")
    old = d.store.live[1]
    lie = copy.deepcopy(old)  # same address, different span, later date: conflicts with 1
    lie.id, lie.created_unix, lie.span = d.store.new_id(), old.created_unix + 1, [50, 51, 52, 99, 98, 97]
    d.store.add(lie)
    ctx_noise(d, 3)
    rep = d.feed_event([55, 54, 53, 52, 51, 50])  # supports the truth's tokens
    assert all(2 in rs and 1 not in rs for rs in rep.read_sets if rs)  # later date wins the read
    by = {c.pebble: c for c in rep.credited}
    assert by[1].shadow and by[1].relief > 0 and d.store.live[1].r == 1
    # with r - h >= R (R = 1) the truth now beats the newer pebble
    ctx_noise(d, 4)
    rep2 = d.feed_event([53, 52, 51, 50, 55, 54])
    assert all(1 in rs and 2 not in rs for rs in rep2.read_sets if rs)
