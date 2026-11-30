"""The fixed commit suite of M5a (issue #26, exploratory, outside prereg-v1): canon items on held-out
frames, the paired BLiMP change, the per-token perplexity diagnostic, and the fact draws of
jobs/m5a.py."""

import importlib.util
import math
import random
from pathlib import Path

import numpy as np
import pytest

from neoteny.config import BOS
from neoteny.eval.metrics import perplexity, token_nll
from neoteny.night import SuiteItems, run_suite
from neoteny.replay import assert_disjoint
from neoteny.suite import blimp_bits, canon_items, nll_change_by_class, paired_change, token_classes
from neoteny.world.frames import Frame, FrameBank, render, split_question
from neoteny.world.generate import Fact

NL = 9


class CharTok:
    def encode(self, text):
        return [ord(c) for c in text if 32 <= ord(c) < 127]

    def decode(self, ids):
        return "".join(chr(i) if 32 <= i < 127 else "" for i in ids)


def bank():
    frames = []
    for r in range(2):
        for k, split in enumerate(["train", "train", "heldout", "heldout", "heldout"]):
            frames.append(Frame(f"rel{r}:question:{k}", f"rel{r}", "question", f"Q{k} about {{E}}? {{V}}.", split))
        frames.append(Frame(f"rel{r}:statement:0", f"rel{r}", "statement", "{E} has {V}.", "train"))
    return FrameBank(frames)


def facts(n=12, world="dev"):
    return [Fact(f"{world}:f{i}", world, f"{world}:e{i}", f"Ent{i}", "person", f"rel{i % 2}", "color", f"blue{i}")
            for i in range(n)]


def test_canon_items_reproduce_m3b_and_read_heldout_frames():
    b, fs, tok = bank(), facts(), CharTok()
    # per_fact 1 on train frames is M3b's draw, bit for bit
    rng = random.Random("0:m3b-suite")
    old = []
    for f in fs:
        frs = b.get(f.relation, "question", "train")
        prompt, answer = split_question(render(rng.choice(frs).text, f.entity_name, f.value))
        old.append({"prompt_ids": [BOS] + tok.encode(prompt), "answer": answer, "max_new": len(tok.encode(" " + answer)) + 1})
    new = canon_items(fs, b, tok, random.Random("0:m3b-suite"))
    assert [{k: it[k] for k in ("prompt_ids", "answer", "max_new")} for it in new] == old
    # held-out frames: every item is on a held-out frame; per_fact 0 takes all of them
    held = canon_items(fs, b, tok, random.Random(1), frames="heldout", per_fact=0)
    assert len(held) == 3 * len(fs)
    assert all(b.by_id[it["frame"]].split == "heldout" for it in held)
    assert {it["fact"] for it in held} == {f.id for f in fs}
    two = canon_items(fs, b, tok, random.Random(1), frames="heldout", per_fact=2)
    assert len(two) == 2 * len(fs) and len({(it["fact"], it["frame"]) for it in two}) == len(two)
    with pytest.raises(ValueError):
        canon_items(fs, b, tok, random.Random(1), frames="test")


def test_paired_change():
    before, after = blimp_bits([True, True, False, False, True]), blimp_bits([True, False, True, True, True])
    assert (before, after) == ("11001", "10111")
    p = paired_change(before, after)
    assert (p["n"], p["gained"], p["lost"]) == (5, 2, 1)
    assert p["delta_points"] == pytest.approx(20.0)
    assert p["se_points"] == pytest.approx(100 * math.sqrt(3 - 1 / 5) / 5)
    assert paired_change("1" * 1000, "1" * 1000)["se_points"] == 0.0
    # one lost pair of 1,000 is 0.1 points: it cannot fail a 2-point limit
    assert paired_change("1" * 1000, "0" + "1" * 999)["delta_points"] == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        paired_change("10", "1")


def test_token_nll_is_the_perplexity_and_classes_add_up(fixture_model):
    rng = np.random.default_rng(0)
    toks = rng.integers(10, 400, 300)
    toks[::7] = NL
    nll = token_nll(fixture_model, toks, 32)
    assert len(nll) == 300
    assert math.exp(nll.mean()) == pytest.approx(perplexity(fixture_model, toks, 32), rel=1e-5)
    cls = token_classes(toks, NL)
    total = sum(m.astype(int) for m in cls.values())
    assert (total == 1).all()  # a partition of the tokens
    assert cls["newline"].sum() == (toks == NL).sum() and not cls["line_start"][0]
    assert all(cls["line_start"][i] == (toks[i - 1] == NL and toks[i] != NL) for i in range(1, 300))
    after = nll - 0.5 * cls["newline"]
    d = nll_change_by_class(nll, after, cls)
    assert sum(c["contribution"] for c in d["classes"].values()) == pytest.approx(d["delta_nll"])
    assert d["classes"]["line_start"]["contribution"] == 0.0 and d["classes"]["newline"]["contribution"] < 0
    assert d["ppl_after"] < d["ppl_before"]


def test_suite_records_blimp_bits_only_when_asked(fixture_model):
    tok = CharTok()
    pairs = [{"good": "the cat sat", "bad": "cat the sat", "phenomenon": "x"},
             {"good": "a dog ran", "bad": "dog a ran", "phenomenon": "x"}]
    s0 = run_suite(fixture_model, tok, SuiteItems([], pairs, [], np.zeros(0), 16), [], NL)
    assert "blimp_bits" not in s0  # the registered suite's output is unchanged
    s1 = run_suite(fixture_model, tok, SuiteItems([], pairs, [], np.zeros(0), 16, record_bits=True), [], NL)
    assert len(s1["blimp_bits"]) == 2 and set(s1["blimp_bits"]) <= {"0", "1"} and s1["blimp"] == s0["blimp"]


def _job():
    spec = importlib.util.spec_from_file_location("m5a_job", Path(__file__).parents[1] / "jobs" / "m5a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_m5a_draw_excludes_m3b_and_parses_configs():
    job = _job()
    b = bank()
    fs = facts(60)

    class World:
        facts = fs

    eligible = job.eligible_dev_facts(World, b)
    assert eligible == fs
    # fold_dose's draw: random.Random(seed), whose first call shuffles the eligible facts
    rng = random.Random(0)
    ref = list(fs)
    rng.shuffle(ref)
    m3b = job.m3b_facts(eligible, 0, 16)
    assert m3b == ref[:16]
    pool = job.m5a_pool(eligible, m3b, 1)
    assert_disjoint(pool, m3b, "M5a against M3b")
    assert len(pool) == 44 and pool != job.m5a_pool(eligible, m3b, 2)
    mat = job.fact_material(fs[0], b, 1)
    assert mat == job.fact_material(fs[0], b, 1)  # one seeded stream per fact: order does not matter
    assert mat["question_frame"] != mat["suite_frame"] and len(mat["views"]) == job.N_VIEWS
    c = job.parse_config("V24_s400_full_generative_b0.5_sh0.25")
    assert (c["views"], c["steps"], c["capacity"], c["replay"], c["beta_canon"], c["canon_share"]) == (24, 400, "full", "generative", 0.5, 0.25)
    assert job.parse_config("V8_s400_full_none")["beta_canon"] == 0.0
    with pytest.raises(SystemExit):
        job.parse_config("V8_s400_full_none_b0.5_sh0.25")


def test_window_nll_with_and_without_bos(fixture_model):
    from neoteny.suite import nll_by_position, window_nll

    rng = np.random.default_rng(1)
    toks = rng.integers(10, 400, 200)
    nll, pos, tgt = window_nll(fixture_model, toks, 32, bos=True)
    assert np.allclose(nll, token_nll(fixture_model, toks, 32)) and (tgt == toks[: len(tgt)]).all()
    assert pos.max() == 30 and (pos[:31] == np.arange(31)).all()
    raw, rpos, rtgt = window_nll(fixture_model, toks, 32, bos=False)
    assert rpos.max() == 30 and (rtgt[:31] == toks[1:32]).all()  # the first token of each window is context only
    d = nll_by_position(raw, raw - 1.0, rpos)
    assert sum(v["contribution"] for v in d.values()) == pytest.approx(-1.0)
    assert sum(v["share"] for v in d.values()) == pytest.approx(1.0)
