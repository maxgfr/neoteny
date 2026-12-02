"""Exploratory night options of issue #22 (outside prereg-v1): canon replay in the keep anchor
(stored and generative) and the commit line search read at every scale."""

import random

import numpy as np
import pytest
import torch

from neoteny.config import BOS, DayConstants
from neoteny.day import Day
from neoteny.habit import Habit, bare_copy
from neoteny.night import Night, NightConfig, SuiteItems, keep_loss, pad_sequences, text_view
from neoteny.replay import (assert_disjoint, build_keep_canon, generative_lines, pack_lines, question_prompt, split_canon,
                            stored_lines)
from neoteny.store import Store
from neoteny.world.frames import Frame, FrameBank
from neoteny.world.generate import Fact

NL = 9
SENTINEL = "Zqxvalue"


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


def taught(model, spans):
    store = Store()
    day = Day(bare_copy(model), store, consts(), newline_id=NL, clock=1000)
    for s in spans:
        day.feed_event(s, force_write=True)
        day.reset_context()
    return store


class CharTok:
    """Printable ASCII as token ids 32..126 (inside the fixture vocabulary of 512)."""

    def encode(self, text):
        return [ord(c) for c in text if 32 <= ord(c) < 127]

    def decode(self, ids):
        return "".join(chr(i) if 32 <= i < 127 else "" for i in ids)


def world(n_ent=30, per=3, value=None):
    facts, k = [], 0
    for e in range(n_ent):
        for r in range(per):
            ve = f"c:e{(e + r + 1) % n_ent}" if r == 0 else None
            facts.append(Fact(f"c:f{k}", "canon", f"c:e{e}", f"Ent{e}", "person", f"rel{r}", "person" if ve else "color",
                              value or (f"Ent{(e + r + 1) % n_ent}" if ve else f"blue{r}"), ve))
            k += 1
    return facts


def bank():
    frames = []
    for r in range(3):
        frames += [Frame(f"rel{r}:question:0", f"rel{r}", "question", "What is {E} known for? {V}.", "train"),
                   Frame(f"rel{r}:question:1", f"rel{r}", "question", "Which one does {E} have? {V}.", "train"),
                   Frame(f"rel{r}:question:2", f"rel{r}", "question", "Tell me about {E}? {V}.", "heldout")]
    return FrameBank(frames)


def test_split_is_disjoint_by_fact_and_entity():
    facts = world()
    held = random.Random(0).sample(facts, 12)
    replay, suite = split_canon(facts, held, 5, seed=0)
    assert len(suite) == 5 and replay
    held_ents = {f.entity for f in held} | {f.value_entity for f in held if f.value_entity}
    for f in replay + suite:
        assert f.id not in {h.id for h in held}
        assert f.entity not in held_ents and (f.value_entity is None or f.value_entity not in held_ents)
    assert not ({f.id for f in replay} & {f.id for f in suite})
    with pytest.raises(ValueError, match="shared fact ids"):
        assert_disjoint(replay[:2], replay[1:3])
    same_entity = [f for f in facts if f.entity == held[0].entity and f.id != held[0].id][:1]
    if same_entity:
        with pytest.raises(ValueError, match="shared entities"):
            assert_disjoint(same_entity, held)


def test_lines_use_train_question_frames_and_generation_reads_no_value(fixture_model):
    facts = world(n_ent=6, value=SENTINEL)
    b = bank()
    lines = stored_lines(facts, b, random.Random(0), per_fact=2)
    assert len(lines) == 2 * len(facts) and all(SENTINEL in x for x in lines)
    assert not any(x.startswith("Tell me") for x in lines)  # held-out frames are never replayed
    assert question_prompt("What is {E} known for? {V}.", "Bob") == "What is Bob known for?"
    with pytest.raises(ValueError):
        question_prompt("Is {V} the colour of {E}? yes.", "Bob")
    gen, rows = generative_lines(fixture_model, CharTok(), facts, b, random.Random(0), NL, per_fact=1, max_new=4)
    assert len(rows) == len(gen) <= len(facts)
    assert not any(SENTINEL in x for x in gen)  # the answers come from the model, not the stored value
    assert all(x.startswith(p) for x, (_, p, _) in zip(gen, rows))


def test_pack_lines_and_the_replay_pool(fixture_model):
    rng = random.Random(0)
    lines = [[10 + i, 11 + i, 12 + i] for i in range(20)]
    seqs = pack_lines(lines, 16, NL, 8, rng)
    assert len(seqs) == 8 and all(s[0] == BOS and len(s) <= 16 and s[-1] == NL for s in seqs)
    facts = world(n_ent=6)
    for kind in ("stored", "generative", "sampled"):
        pool, info = build_keep_canon(kind, facts, bank(), CharTok(), NL, 48, 4, seed=0, model=fixture_model)
        assert len(pool) == 4 and info["lines"] > 0 and all(len(s) <= 48 for s in pool)
        assert ("gen_matches_stored" in info) == (kind != "stored")
    with pytest.raises(ValueError):
        build_keep_canon("generative", facts, bank(), CharTok(), NL, 48, 4, seed=0)


def test_masked_keep_loss_ignores_padding(fixture_model):
    m = bare_copy(fixture_model)
    h = Habit(m, "rank4")
    with torch.no_grad():
        for k in h.B:
            h.B[k].normal_(0, 0.05)
    a, b = [BOS, 20, 21, 22, 23, 24], [BOS, 30, 31]
    ids, mask = pad_sequences([a, b], "cpu")
    both = keep_loss(m, h, ids, mask)
    ka = keep_loss(m, h, torch.tensor([a]))
    kb = keep_loss(m, h, torch.tensor([b]))
    assert torch.allclose(both.detach(), (ka + kb).detach() / 2, atol=1e-5)
    assert float(keep_loss(m, h, ids).detach()) != pytest.approx(float(both.detach()))  # without the mask, the padding counts


def _night(m, cfg, keep_canon=None, on_scale=None, suite=None, ppl=float("nan")):
    span = [100, 101, 102, 103, 104, 105, NL]
    store = taught(m, [span, [40, 41, 42, 43, NL]])
    pid = min(store.live)
    night = Night(bare_copy(m), None, cfg, consts(), "cpu", NL)
    suite = suite or SuiteItems([], [], [], np.zeros(0), 16)
    return night.run(1, store, [text_view(pid, span[:-1], NL)], [], Human(), None, suite, [], ppl, {}, keep_canon=keep_canon,
                     on_scale=on_scale)


def test_canon_replay_defaults_keep_the_registered_night(fixture_model):
    m = loud(fixture_model)
    base = dict(steps=6, capacity="rank8", lr=5e-3, batch=(4, 0, 2), human_len=16, teacher_topk=0, commit=False,
                release_mode="none")
    canon = [[BOS, 50, 51, 52, NL, 53, 54, NL], [BOS, 60, 61, NL]]
    r0, s0 = _night(m, NightConfig(**base))
    r1, s1 = _night(m, NightConfig(**base), keep_canon=canon)  # given, but β_canon = 0: unused
    assert [x["loss"] for x in r0.losses] == [x["loss"] for x in r1.losses]
    assert all(torch.equal(s0[k], s1[k]) for k in s0)
    r2, _ = _night(m, NightConfig(**base, canon_beta=2.0, canon_share=0.25), keep_canon=canon)
    assert all("keep_canon" in x for x in r2.losses) and all("keep_canon" not in x for x in r0.losses)
    assert [x["keep"] for x in r2.losses][0] == pytest.approx([x["keep"] for x in r0.losses][0])  # human windows unchanged


def test_line_search_reads_every_scale_and_commits_the_largest_that_passes(fixture_model):
    m = loud(fixture_model)
    seen, states = [], {}

    def on_scale(a, model, habit):
        seen.append(a)
        states[a] = habit.state()
        return {"a": a, "n": habit.n_numbers()}

    cfg = NightConfig(steps=40, capacity="rank8", lr=5e-3, batch=(4, 0, 2), human_len=16, teacher_topk=0, commit=True,
                      probe_all_scales=True, release_mode="none")
    res, final = _night(m, cfg, on_scale=on_scale)
    assert seen == [1.0, 0.5, 0.25] and [t["probe"]["a"] for t in res.tries] == seen
    ok = [t["a"] for t in res.tries if t["suite_ok"] and t["need_ok"]]
    assert res.committed == bool(ok) and ok  # the fold lowers the need at every scale here
    if ok:
        assert res.scale == max(ok)
        night = Night(bare_copy(m), None, cfg, consts(), "cpu", NL)
        _, h = night.model_with(None)
        # the final state is the one read at the committed scale, whatever scale was read last, and
        # its adapter is a times the candidate's (a first night; issue #47)
        assert all(torch.equal(states[res.scale][k], final[k]) for k in final)
        h.load_state(states[1.0])
        cand = {(i, t): h.delta(i, t).detach().clone() for i in h.blocks for t in h.targets}
        h.load_state(final)
        assert all(torch.allclose(h.delta(i, t), res.scale * d, atol=1e-6) for (i, t), d in cand.items())
    # without probe_all_scales the search stops at the first scale that passes (registered behaviour)
    seen.clear()
    res1, _ = _night(m, NightConfig(**{**cfg.__dict__, "probe_all_scales": False}), on_scale=on_scale)
    assert len(res1.tries) == ([t["a"] for t in res1.tries].index(res1.scale) + 1 if res1.committed else 3)
    # commit off (G1): one reading at a = 1
    seen.clear()
    res2, _ = _night(m, NightConfig(**{**cfg.__dict__, "commit": False}), on_scale=on_scale)
    assert seen == [1.0] and res2.committed and res2.scale == 1.0
