"""Exploratory night options of issue #36 (nights without erosion, outside prereg-v1): the absolute
guard, raw-window perplexity in the suite, the Fisher anchor toward the base, and per-night modules."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import neoteny.night as night_mod
from neoteny.anchor import ewc_penalty, fisher_diag, state_penalty
from neoteny.config import BOS, DayConstants
from neoteny.day import Day
from neoteny.habit import Habit, bare_copy
from neoteny.night import Night, NightConfig, SuiteItems, guard_passes, run_suite, suite_perplexity, text_view
from neoteny.store import Store
from neoteny.suite import window_nll

NL = 9
SPAN = [100, 101, 102, 103, 104, 105, NL]


class Human:
    def window(self, rng, n):
        return np.asarray(rng.integers(10, 500, n), dtype=np.int64)


def consts():
    return DayConstants(tau_open=-1.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.5,
                        returns_required=1, live_cap=64, reserve_cap=64, conflict_enabled=False)


def loud(model):
    with torch.no_grad():
        model.port.b0.fill_(-4.0)
        model.port.lam.fill_(0.0)
        model.port.tau_raw.fill_(1.0)
    return model


def taught(model):
    store = Store()
    day = Day(bare_copy(model), store, consts(), newline_id=NL, clock=1000)
    for s in (SPAN, [40, 41, 42, 43, NL]):
        day.feed_event(s, force_write=True)
        day.reset_context()
    return store


def _night(m, cfg, prev=None, suite=None, ppl=float("nan"), **kw):
    store = taught(m)
    pid = min(store.live)
    night = Night(bare_copy(m), None, cfg, consts(), "cpu", NL)
    suite = suite or SuiteItems([], [], [], np.zeros(0), 16)
    return night.run(1, store, [text_view(pid, SPAN[:-1], NL)], [], Human(), prev, suite, [], ppl, {}, **kw)


BASE = dict(steps=6, capacity="full", lr=5e-3, batch=(4, 0, 2), human_len=16, teacher_topk=0, commit=False,
            release_mode="none")
LONG = dict(BASE, steps=40)  # long enough for the fold to lower the held-out need (the commit's need condition)
SMALL = dict(BASE, lr=1e-5)  # small enough that the norm anchor never fires


def _prev(m, scale=1e-4, seed=3):
    _, h = Night(bare_copy(m), None, NightConfig(**BASE), consts(), "cpu", NL).model_with(None)
    g = torch.Generator().manual_seed(seed)
    return {k: scale * torch.randn(v.shape, generator=g) for k, v in h.state().items()}


def test_new_options_default_off():
    cfg = NightConfig(steps=1)
    assert (cfg.guard_em_points, cfg.guard_blimp_points, cfg.ewc_lambda, cfg.per_night, cfg.module_norm) == (0.0, 0.0, 0.0, False, None)
    assert SuiteItems([], [], [], np.zeros(0), 16).ppl_raw is False


def test_guard_rule():
    base = {"canon_em": 0.95, "cloze_em": 0.10, "blimp": 0.70}
    assert guard_passes(base, {"canon_em": 0.10, "cloze_em": 0.0, "blimp": 0.0}, 0.0, 0.0) == (True, [])  # off
    ok, fails = guard_passes(base, {"canon_em": 0.93, "cloze_em": 0.08, "blimp": 0.685}, 0.02, 0.02)
    assert ok and not fails
    ok, fails = guard_passes(base, {"canon_em": 0.92, "cloze_em": 0.05, "blimp": 0.67}, 0.02, 0.02)
    assert not ok and set(fails) == {"guard_canon_em", "guard_cloze_em", "guard_blimp"}
    ok, _ = guard_passes(base, {"canon_em": float("nan"), "cloze_em": float("nan"), "blimp": float("nan")}, 0.02, 0.02)
    assert ok  # nothing read, nothing to hold


def test_guard_rejects_a_night_the_night_to_night_check_passes(fixture_model, monkeypatch):
    m = loud(fixture_model)
    readings = iter([{"canon_em": 0.90, "cloze_em": 0.1, "blimp": 0.7, "folded_em": float("nan"), "ppl": float("nan")}]
                    + [{"canon_em": 0.89, "cloze_em": 0.1, "blimp": 0.7, "folded_em": float("nan"), "ppl": float("nan")}] * 3)
    monkeypatch.setattr(night_mod, "run_suite", lambda *a, **k: dict(next(readings)))
    base = {"canon_em": 0.95, "cloze_em": 0.1, "blimp": 0.7}
    cfg = NightConfig(**{**LONG, "commit": True})
    # each try loses 1 point against the night before (within 3) but 6 against the base
    res, _ = _night(m, NightConfig(**{**cfg.__dict__, "guard_em_points": 0.03}), suite_base=base)
    assert not res.committed and all(t["fails"] == ["guard_canon_em"] for t in res.tries)
    readings = iter([{"canon_em": 0.90, "cloze_em": 0.1, "blimp": 0.7, "folded_em": float("nan"), "ppl": float("nan")}]
                    + [{"canon_em": 0.89, "cloze_em": 0.1, "blimp": 0.7, "folded_em": float("nan"), "ppl": float("nan")}] * 3)
    res, _ = _night(m, cfg, suite_base=base)  # guard off: the registered check alone commits
    assert res.committed and res.scale == 1.0


def test_suite_perplexity_on_raw_windows(fixture_model):
    toks = np.arange(10, 120, dtype=np.int64)
    s_bos = SuiteItems([], [], [], toks, 16)
    s_raw = SuiteItems([], [], [], toks, 16, ppl_raw=True)
    from neoteny.eval.metrics import perplexity

    assert suite_perplexity(fixture_model, s_bos) == pytest.approx(perplexity(fixture_model, toks, 16))
    nll = window_nll(fixture_model, toks, 16, bos=False)[0]
    assert suite_perplexity(fixture_model, s_raw) == pytest.approx(math.exp(nll.mean()))
    assert run_suite(fixture_model, None, s_raw, [], NL)["ppl"] == pytest.approx(math.exp(nll.mean()))


def test_frozen_module_adds_to_the_trainable_one(fixture_model):
    m = bare_copy(fixture_model)
    h = Habit(m, "full")
    prev = {k: 0.01 * torch.randn_like(v) for k, v in h.state().items()}
    x = torch.tensor([[BOS, 20, 21, 22, 23]])
    h.load_state(prev)
    with torch.no_grad():
        ref = m(x)["logits"]
    h2_m = bare_copy(fixture_model)
    h2 = Habit(h2_m, "full")
    h2.set_frozen(prev)
    assert all(float(v.abs().max()) == 0.0 for v in h2.state().values())  # the module starts at zero
    with torch.no_grad():
        got = h2_m(x)["logits"]
    assert torch.allclose(got, ref, atol=1e-5)
    i, t = h2.blocks[0], h2.targets[0]
    assert torch.allclose(h2.delta(i, t), prev[f"D.{h2.key(i, t)}"])
    assert all(torch.allclose(h2.merged_state()[k], prev[k]) for k in prev)
    with torch.no_grad():
        for p in h2.D.values():
            p.fill_(1.0)
    n = h2.norm_anchor(1e-3)  # the bound applies to the module, not to the frozen sum
    assert n == len(h2.D)
    for i in h2.blocks:
        for t in h2.targets:
            k = h2.key(i, t)
            r = float(torch.linalg.matrix_norm(h2.D[k]) / torch.linalg.matrix_norm(h2.base_weight(i, t).float()))
            assert r == pytest.approx(1e-3, rel=1e-4)
    with pytest.raises(ValueError):
        Habit(bare_copy(fixture_model), "rank4").set_frozen(None)


def test_per_night_module_matches_training_the_previous_habit_further(fixture_model):
    m = loud(fixture_model)
    prev = _prev(m)
    torch.manual_seed(1)
    r0, s0 = _night(m, NightConfig(**SMALL), prev=prev)
    torch.manual_seed(1)
    r1, s1 = _night(m, NightConfig(**SMALL, per_night=True), prev=prev)
    assert r0.norm_anchor_hits == 0 and r1.norm_anchor_hits == 0
    assert [x["loss"] for x in r1.losses] == pytest.approx([x["loss"] for x in r0.losses], rel=1e-4, abs=1e-5)
    assert set(s1) == set(s0) and all(torch.allclose(s1[k], s0[k], atol=1e-7) for k in s0)  # the whole habit comes back
    assert any(not torch.allclose(s1[k], prev[k], atol=1e-9) for k in s0)  # and the night did move it  # the whole habit comes back


def test_per_night_line_search_scales_the_module_only(fixture_model):
    m = loud(fixture_model)
    prev = _prev(m)
    cfg = NightConfig(**{**LONG, "commit": True, "per_night": True, "scales": (0.5,)})
    res, final = _night(m, cfg, prev=prev)
    assert res.committed and res.scale == 0.5
    cand_cfg = NightConfig(**LONG, per_night=True)
    torch.manual_seed(0)
    _, full = _night(m, cand_cfg, prev=prev)  # the same fold at a = 1 (the suite does not touch the RNG)
    for k in prev:
        assert torch.allclose(final[k], prev[k] + 0.5 * (full[k] - prev[k]), atol=1e-5)
    # a module bound below the night's movement fires, on the module only
    res2, final2 = _night(m, NightConfig(**LONG, per_night=True, module_norm=1e-4), prev=prev)
    assert res2.norm_anchor_hits > 0
    _, h = Night(bare_copy(m), None, cand_cfg, consts(), "cpu", NL).model_with(None)
    for i in h.blocks:
        for t in h.targets:
            k = f"D.{h.key(i, t)}"
            r = float(torch.linalg.matrix_norm(final2[k] - prev[k]) / torch.linalg.matrix_norm(h.base_weight(i, t).float()))
            assert r <= 1e-4 * (1 + 1e-3)


def _fisher(m, seed=0):
    _, h = Night(bare_copy(m), None, NightConfig(**BASE), consts(), "cpu", NL).model_with(None)
    hm = h._model[0]
    g = np.random.default_rng(0)
    canon = [[BOS] + g.integers(10, 500, 15).tolist() for _ in range(4)]
    human = [g.integers(10, 500, 16).tolist() for _ in range(4)]
    return fisher_diag(hm, h, {"canon": canon, "human": human}, "cpu", seed=seed), h


def test_fisher_is_keyed_like_the_habit_and_positive(fixture_model):
    (F, info), h = _fisher(fixture_model)
    assert all(p.requires_grad for p in h.D.values())  # as the habit was made (left as found)
    assert set(F) == set(h.D) and all(F[k].shape == h.D[k].shape for k in F)
    assert all(bool((v >= 0).all()) for v in F.values()) and sum(float(v.sum()) for v in F.values()) > 0
    assert set(info) == {"canon", "human"} and info["canon"]["sequences"] == 4 and info["human"]["tokens"] == 64
    (F2, _), _ = _fisher(fixture_model)
    assert all(torch.equal(F[k], F2[k]) for k in F)  # seeded
    st = {f"D.{k}": 0.01 * torch.ones_like(v) for k, v in h.D.items()}
    h.load_state(st)
    assert float(ewc_penalty(h, F)) == pytest.approx(state_penalty(F, st), rel=1e-5)
    assert state_penalty(F, st) == pytest.approx(0.5 * 1e-4 * sum(float(v.sum()) for v in F.values()), rel=1e-4)
    h.set_frozen(st)  # with a frozen sum, the penalty is on the whole habit
    with torch.no_grad():
        for p in h.D.values():
            p.zero_()
    assert float(ewc_penalty(h, F)) == pytest.approx(state_penalty(F, st), rel=1e-5)


def test_fisher_anchor_keeps_the_habit_nearer_the_base(fixture_model):
    m = loud(fixture_model)
    (F, _), _ = _fisher(m)
    F = {k: v / max(float(v.mean()), 1e-12) for k, v in F.items()}  # mean 1: λ sets the strength alone
    torch.manual_seed(2)
    r0, s0 = _night(m, NightConfig(**BASE))
    with pytest.raises(ValueError):
        _night(m, NightConfig(**BASE, ewc_lambda=1.0))  # no Fisher given
    torch.manual_seed(2)
    r1, s1 = _night(m, NightConfig(**BASE, ewc_lambda=1e3), fisher=F)
    assert all("ewc" in x for x in r1.losses) and all("ewc" not in x for x in r0.losses)
    assert state_penalty(F, s1) < state_penalty(F, s0)


def _job():
    spec = importlib.util.spec_from_file_location("m5a_job", Path(__file__).parents[1] / "jobs" / "m5a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_variants_parse():
    job = _job()
    assert job.parse_variant("E30:ewc=30") == {"name": "E30", "ewc": 30.0, "pn": False, "mn": None, "lr": None}
    assert job.parse_variant("P05:pn,mn=0.05") == {"name": "P05", "ewc": 0.0, "pn": True, "mn": 0.05, "lr": None}
    assert job.parse_variant("PE:pn,mn=0.05,ewc=10") == {"name": "PE", "ewc": 10.0, "pn": True, "mn": 0.05, "lr": None}
    assert job.parse_variant("LR1e-4:lr=1e-4") == {"name": "LR1e-4", "ewc": 0.0, "pn": False, "mn": None, "lr": 1e-4}
    for bad in ("x:foo=1", "x:mn=0.1", "a/b:ewc=1", "x:lr=0", "x:lr=-1e-4"):
        with pytest.raises(SystemExit):
            job.parse_variant(bad)


def test_commit_scales_and_tag():
    """Issue #48: the line search's scales, largest first, and the run's exploratory tag."""
    job = _job()
    assert job.commit_scales(None, [1.0, 0.5, 0.25]) == (1.0, 0.5, 0.25)
    assert job.commit_scales([0.25, 1, 0.375, 0.75, 0.5], [1.0, 0.5, 0.25]) == (1.0, 0.75, 0.5, 0.375, 0.25)
    for bad in ([0.0, 0.5], [1.5], [0.5, 0.5]):
        with pytest.raises(SystemExit):
            job.commit_scales(bad, [1.0])

    class A:
        commit_scales = None

    assert job.tag_of(A, None) == job.EXPLORATORY
    assert job.tag_of(A, job.parse_variant("E30:ewc=30")) == job.EXPLORATORY_36
    assert job.tag_of(A, job.parse_variant("LR5e-5:lr=5e-5")) == job.EXPLORATORY_48
    A.commit_scales = [1, 0.75]
    assert job.tag_of(A, job.parse_variant("E30:ewc=30")) == job.EXPLORATORY_48
