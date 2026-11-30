"""The night (SPEC §2.6): teacher with the pebble forced, coarsened KL, fold, commit, release."""

import numpy as np
import torch

from neoteny.config import FIXTURE, DayConstants
from neoteny.day import Day
from neoteny.habit import bare_copy
from neoteny.night import (Night, NightConfig, SuiteItems, cache_views, coarse_kl, heldout_need, span_view,
                           suite_passes, text_view)
from neoteny.reading import Reader, StoreTensors, open_probs, read_mixture, read_sets
from neoteny.store import Flag, Status, Store

NL = 9


class Human:
    def window(self, rng, n):
        return np.asarray(rng.integers(10, 500, n), dtype=np.int64)


def consts(**kw):
    base = dict(tau_open=-1.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.5, returns_required=1,
                live_cap=64, reserve_cap=64, conflict_enabled=False)
    base.update(kw)
    return DayConstants(**base)


def loud(model):
    with torch.no_grad():
        model.port.b0.fill_(-4.0)
        model.port.lam.fill_(0.0)
        model.port.tau_raw.fill_(1.0)
    return model


def taught(model, spans, c=None):
    store = Store()
    day = Day(bare_copy(model), store, c or consts(), newline_id=NL, clock=1000)
    for s in spans:
        day.feed_event(s, force_write=True)
        day.reset_context()
    return store


def test_coarse_kl_is_exact_on_the_full_support():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(3, 50), -1)
    lq = torch.log_softmax(torch.randn(3, 50), -1)
    exact = (p * (p.log() - lq)).sum(-1)
    sup = torch.arange(50).expand(3, 50)
    assert torch.allclose(coarse_kl(p, sup, lq), exact, atol=1e-5)
    pr, s = torch.topk(p, 10, -1)
    approx = coarse_kl(pr, s, lq)
    assert bool((approx <= exact + 1e-5).all()) and bool((approx >= 0).all())  # coarsening never increases the KL


def test_teacher_forces_the_pebble_and_matches_the_reader(fixture_model):
    m = loud(fixture_model)
    store = taught(m, [[20, 21, 22, 23, 24, 25], [40, 41, 42, 43]])
    st = StoreTensors.live(store, FIXTURE, "cpu")
    ids = [0, 30, 31, 20, 21, 22, 23, 24, 25, NL]
    out = m(torch.tensor([ids]))
    T = len(ids) - 1
    c = consts(tau_open=2.0)  # nothing passes tau_open: only the forced pebble is read
    rows, sc = read_sets(out["a"][0, :T], st, c, FIXTURE.top_k, forced=[0] * T)
    assert all(r == [0] for r in rows)
    v = text_view(1, ids[1:-1], NL)
    cached = cache_views(m, [v], st, len(st), c, True, 0, "cpu")[0]
    mix = read_mixture(m.port, out["a"][0, :T], out["q"][0, :T], out["logits"][0, :T], torch.tensor(ids[1:]), st, rows, sc,
                       FIXTURE.top_k)
    po = open_probs(out["logits"][0, :T], mix)
    dense = torch.zeros_like(po).scatter(1, cached.sup, cached.prob)
    assert torch.allclose(dense, po, atol=1e-6) and torch.allclose(po.sum(-1), torch.ones(T), atol=1e-5)
    assert float(cached.m.min()) > 0.5  # memory speaks where the pebble is forced


def test_reader_open_reading_matches_the_day(fixture_model):
    m = loud(fixture_model)
    c = consts()
    store = taught(m, [[20, 21, 22, 23, 24, 25], [40, 41, 42, 43], [60, 61, 62]], c)
    day = Day(bare_copy(m), store, c, newline_id=NL)
    prompt = [0, 30, 31, 20, 21]
    pos = day._forward(prompt)[-1]
    live = [store.live[i] for i in sorted(store.live)]
    cand, sc = day._candidates(pos.a, live, np.stack([p.addr_f32() for p in live]), np.array([p.id for p in live]))
    r = day._mix(pos, 22, cand, sc, full=True)
    rd = Reader(m, store, c).next_dist([prompt], "open")
    assert abs(float(torch.log(rd["probs"][0, 22])) - float(r["logpo"])) < 1e-4
    assert int(rd["probs"][0].argmax()) == r["argmax"]


def test_one_night_folds_a_pebble_into_the_weights(fixture_model):
    torch.manual_seed(1)
    m = loud(fixture_model)
    span = [100, 101, 102, 103, 104, 105, NL]
    store = taught(m, [span, [40, 41, 42, 43, NL]])
    pid = min(store.live)
    view = text_view(pid, span[:-1], NL)
    c = consts()
    cfg = NightConfig(steps=40, capacity="rank8", lr=5e-3, batch=(4, 0, 2), human_len=16, teacher_topk=0, commit=False,
                      release_mode="none")
    night = Night(bare_copy(m), None, cfg, c, "cpu", NL)
    x = torch.tensor([view.ids])
    with torch.no_grad():
        lp0 = torch.log_softmax(m(x)["logits"][0, :-1], -1).gather(1, x[0, 1:, None]).sum()
    res, final = night.run(1, store, [view], [], Human(), None, SuiteItems([], [], [], np.zeros(0), 16), [], float("nan"), {})
    assert res.committed and res.folded == [pid] and store.live[pid].has(Flag.FOLDED) and store.live[pid].folded_night == 1
    mm, _ = night.model_with(final)
    with torch.no_grad():
        lp1 = torch.log_softmax(mm(x)["logits"][0, :-1], -1).gather(1, x[0, 1:, None]).sum()
    assert float(lp1) > float(lp0) + 1.0  # the closed book learned what the open book said
    assert res.losses[-1]["fold"] < res.losses[0]["fold"]


def test_commit_rejects_when_the_suite_fails(fixture_model):
    m = loud(fixture_model)
    span = [100, 101, 102, 103, NL]
    store = taught(m, [span])
    pid = min(store.live)
    cfg = NightConfig(steps=5, capacity="rank4", lr=5e-2, batch=(2, 0, 0), human_len=16, teacher_topk=0, release_mode="none")
    night = Night(bare_copy(m), None, cfg, consts(), "cpu", NL)
    ppl_tokens = np.arange(10, 200, dtype=np.int64)
    suite = SuiteItems([], [], [], ppl_tokens, 16)
    # a gestation perplexity far below anything reachable: every scale fails the ratio, the night is rejected
    res, final = night.run(1, store, [text_view(pid, span[:-1], NL)], [], None, None, suite, [], 1e-3, {})
    assert not res.committed and [t["a"] for t in res.tries] == [1.0, 0.5, 0.25]
    assert all("ppl" in t["fails"] for t in res.tries)
    assert not store.live[pid].has(Flag.FOLDED)
    assert all(float(v.abs().max()) == 0.0 for k, v in final.items() if k.startswith("B."))  # habit unchanged (B still 0)


def test_suite_rule():
    before = {"folded_em": 0.5, "canon_em": 0.9, "cloze_em": 0.3, "blimp": 0.7, "ppl": 10.0}
    ok, _ = suite_passes(before, dict(before, folded_em=0.48, blimp=0.69), 10.0)
    assert ok
    ok, fails = suite_passes(before, dict(before, canon_em=0.85, blimp=0.67, ppl=10.6), 10.0)
    assert not ok and set(fails) == {"canon_em", "blimp", "ppl"}


def test_release_after_two_nights_below_epsilon(fixture_model):
    m = loud(fixture_model)
    store = taught(m, [[100, 101, 102, NL], [40, 41, 42, NL]])
    for p in store.live.values():
        p.set_flag(Flag.FOLDED)
    cfg = NightConfig(steps=1, capacity="rank4", release_mode="rule")
    night = Night(bare_copy(m), None, cfg, consts(epsilon=1e9), "cpu", NL)  # every need is below this ε
    counts = {}
    import random

    assert night.release(night.model_with(None)[0], store, [], counts, random.Random(0)) == []
    rel = night.release(night.model_with(None)[0], store, [], counts, random.Random(0))
    assert sorted(rel) == [1, 2] and all(store.reserve[i].status == Status.RESERVE for i in rel)
    # immediate release (A-ir) and a need above ε (nothing released)
    store2 = taught(m, [[100, 101, 102, NL]])
    n2 = Night(bare_copy(m), None, NightConfig(steps=1, release_mode="immediate"), consts(), "cpu", NL)
    assert n2.release(n2.model_with(None)[0], store2, [1], {}, random.Random(0)) == [1]


def test_heldout_need_is_positive_when_memory_helps(fixture_model):
    m = loud(fixture_model)
    span = [100, 101, 102, 103, 104, NL]
    store = taught(m, [span])
    v = span_view(store.live[1], FIXTURE.max_cue)
    need = heldout_need(m, [v], store, consts(), "cpu")
    assert need[1] > 0
