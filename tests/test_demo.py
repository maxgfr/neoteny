"""The demo build (issue #24): GLM frame validation, the visitor world, visitor episodes in the
page's format, the sentinel loss and the day-path reading, at fixture size."""

import json
import random

import numpy as np
import pytest
import torch

from neoteny.config import BOS, FIXTURE, DayConstants
from neoteny.data.episodes import HumanText, gestation_losses
from neoteny.demo.episodes import DemoEpisodeBuilder, merge_batches
from neoteny.demo.reading import read_visits, summarise
from neoteny.demo.world import Frame, Sampler, VisitorWorld, build_frames, eval_visits, fill, probe_overlap
from neoteny.glm.demo_world import (frame_errors, frame_jobs, relation_jobs, validate_frames, validate_relations,
                                    validate_vocabulary, vocabulary_jobs)
from neoteny.model import Poucet
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer

REL_CITY = {"id": "relative_city", "subject": "person", "value_class": "city", "description": "where a relative lives",
            "example_fact": "My sister lives in Lyon.", "example_question": "Where does my sister live?",
            "example_answer": "Lyon"}
REL_PET = {"id": "pet_name", "subject": "pet", "value_class": "pet_name", "description": "a pet's name",
           "example_fact": "My dog is called Rex.", "example_question": "What is my dog called?", "example_answer": "Rex"}
REL_ME = {"id": "my_job", "subject": "me", "value_class": "job", "description": "the visitor's job",
          "example_fact": "I work as a nurse.", "example_question": "What is my job?", "example_answer": "nurse"}

# a tiny world written for the tests (the real one comes from GLM 5.3 flash)
RAW = [
    *({"relation": "relative_city", "kind": "fact", "style": s, "frame": f} for s, f in [
        ("careful", "My {kin} {name} lives in {value}."), ("careful", "My {kin} moved to {value} last year."),
        ("careful", "My {kin} has a flat in {value}."), ("quick", "fyi my {kin} lives in {value}"),
        ("quick", "my {kin} {name} is in {value} now"), ("quick", "btw my {kin} stays in {value}")]),
    *({"relation": "relative_city", "kind": "question", "style": s, "frame": f} for s, f in [
        ("careful", "Where does my {kin} live?"), ("careful", "Which town is my {kin} in?"),
        ("careful", "Where does {name} live?"), ("quick", "where does my {kin} live now?"),
        ("quick", "wheres my {kin} living?"), ("quick", "which city is my {kin} in?")]),
    *({"relation": "relative_city", "kind": "correction", "style": s, "frame": f} for s, f in [
        ("careful", "Actually, my {kin} moved to {value}."), ("quick", "update: my {kin} is in {value} now"),
        ("careful", "Correction: my {kin} lives in {value}.")]),
    *({"relation": "relative_city", "kind": "reversed", "style": "careful", "frame": f} for f in [
        "Who lives in {value}?", "Which of my family is in {value}?", "Who has a flat in {value}?"]),
    *({"relation": "pet_name", "kind": "fact", "style": s, "frame": f} for s, f in [
        ("careful", "My {animal} is called {value}."), ("careful", "We named our {animal} {value}."),
        ("quick", "my {animal}s name is {value}"), ("quick", "our {animal} is {value}")]),
    *({"relation": "pet_name", "kind": "question", "style": s, "frame": f} for s, f in [
        ("careful", "What is my {animal} called?"), ("careful", "What did we name our {animal}?"),
        ("quick", "whats my {animal} called?"), ("quick", "name of my {animal}?")]),
    *({"relation": "my_job", "kind": "fact", "style": s, "frame": f} for s, f in [
        ("careful", "I work as a {value}."), ("careful", "My job is {value}."), ("quick", "im a {value}"),
        ("quick", "i work as {value} these days")]),
    *({"relation": "my_job", "kind": "question", "style": s, "frame": f} for s, f in [
        ("careful", "What is my job?"), ("careful", "What do I do for work?"), ("quick", "whats my job?"),
        ("quick", "what do i do for a living?")]),
]
VOCAB = {"kin": ["sister", "brother", "cousin", "best friend"], "animal": ["dog", "cat"],
         "first_name": ["Amara", "Tomas", "Leila", "Kenji", "Ana"], "pet_name": ["Rex", "Biscuit", "Mochi"],
         "city": ["Lagos", "Porto", "Osaka", "Quito", "Bergen"], "job": ["nurse", "bus driver", "baker", "plumber"]}
PROBE = [{"id": "v0000", "fact": "My sister Amara lives in Lagos with her husband.", "question": "Who has a flat in Lagos?",
          "answer": "Amara"}]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("vw")
    frames, info = build_frames(RAW, PROBE)
    (d / "relations.json").write_text(json.dumps([REL_CITY, REL_PET, REL_ME]))
    (d / "vocabulary.json").write_text(json.dumps(VOCAB))
    with (d / "frames.jsonl").open("w") as f:
        for fr in frames:
            f.write(json.dumps(fr.__dict__ | {}) + "\n")
    return VisitorWorld.load(d), info


@pytest.fixture(scope="module")
def tok():
    corpus = [x["frame"] for x in RAW] + [" ".join(v) for v in VOCAB.values()] + ["hello there, how are you today?"] * 3
    return PoucetTokenizer(train_tokenizer(corpus * 20, vocab_size=512))


def test_frame_validation():
    assert frame_errors("my {kin} {name} lives in {value} now", REL_CITY, "fact")[1] == []
    assert frame_errors("where does {name} live?", REL_CITY, "question")[1] == []
    assert frame_errors("Who lives in {value}?", REL_CITY, "reversed")[1] == []
    assert "needs exactly one {value}" in frame_errors("My {kin} lives there.", REL_CITY, "fact")[1]
    assert any("capitalised" in e for e in frame_errors("My {kin} lives in {value} near Paris.", REL_CITY, "fact")[1])
    assert "gendered pronoun" in frame_errors("My {kin} says she lives in {value}.", REL_CITY, "fact")[1]
    assert any("not allowed" in e for e in frame_errors("Where does {name} live?", REL_PET, "question")[1])
    assert any("needs one of" in e for e in frame_errors("Where do they live?", REL_CITY, "question")[1])
    assert "{value} glued to a word" in frame_errors("My {kin} lives in {value}ville.", REL_CITY, "fact")[1]
    assert "not in the first person" in frame_errors("The {kin} lives in {value}.", REL_CITY, "fact")[1]
    v, errs = validate_frames({"frames": ["My {kin} lives in {value}.", "my {kin} lives in {value}", "bad"]}, REL_CITY, "fact", 1)
    assert errs == [] and len(v["frames"]) == 1 and len(v["dropped"]) == 2
    v, errs = validate_vocabulary({"values": ["Lyon", "lyon", "São Paulo", "she", "Kyoto"]}, "city", 2)
    assert v["values"] == ["Lyon", "Kyoto"] and errs == []
    v, errs = validate_relations({"relations": [REL_CITY, {**REL_CITY, "subject": "boss"}]}, 1)
    assert len(v["relations"]) == 1 and errs == []
    assert len(list(relation_jobs())) == 8 and len(list(vocabulary_jobs())) > 30
    keys = [k for k, _, _ in frame_jobs([REL_CITY, REL_ME])]
    assert "frames:relative_city:reversed:careful" in keys and not any(k.startswith("frames:my_job:reversed") for k in keys)


def test_probe_overlap_and_split(world):
    w, info = world
    dropped = info["dropped"]
    assert any("probe" in r for r in dropped.values())  # "Who has a flat in {value}?" matches the probe question
    assert "relative_city:reversed:careful:02" in dropped
    fr = [Frame("x", "r", "fact", "careful", "My {kin} {name} lives in {value} with her husband.")]
    assert probe_overlap(fr, PROBE)  # template match
    assert not probe_overlap([Frame("y", "r", "fact", "careful", "I work as a {value}.")], PROBE)
    by = {(f.relation, f.kind): {f.split for f in w.frames if (f.relation, f.kind) == (f.relation, f.kind)} for f in w.frames}
    for (rel, kind), _ in by.items():
        splits = [f.split for f in w.frames if f.relation == rel and f.kind == kind]
        if len(splits) >= 3:
            assert {"train", "dev", "test"} <= set(splits)


def test_rendering_binds_subjects_and_answers_are_spans(world):
    w, _ = world
    smp = Sampler(w, ("train", "dev", "test"), random.Random(0))
    facts = smp.profile(6)
    assert len({f.key for f in facts}) == len(facts)
    for f in facts:
        r = smp.render(f)
        q = smp.question(f, r)
        assert r is not None and q is not None
        ans = r.text[r.value_span[0] : r.value_span[1]]
        assert ans.lower() == f.value.lower()
        assert "{" not in r.text and "{" not in q.text and q.text.endswith("?")
    assert fill(Frame("z", "r", "fact", "careful", "I work as a {value}."), {"value": "a nurse"}, False) is None  # "a a"


def test_eval_visits(world):
    w, _ = world
    vs = eval_visits(w, "dev", 2, facts_per_visit=3, corrections=1, unknown=2, seed=0)
    assert vs == eval_visits(w, "dev", 2, facts_per_visit=3, corrections=1, unknown=2, seed=0)
    kinds = {q["kind"] for v in vs for q in v["questions"]}
    assert "fact" in kinds or "revision" in kinds
    for v in vs:
        for q in v["questions"]:
            if q["kind"] == "revision":
                assert q["answer"] != q["old_answer"] and q["answer"] in q["correction_text"]
            if q["kind"] == "unknown":
                assert q["answer"] is None


@pytest.fixture(scope="module")
def builder(world, tok):
    from neoteny.world.frames import load_frames
    from neoteny.world.generate import generate_worlds
    from neoteny.world.schema import ASSETS, load_schema

    if not (ASSETS / "frames.json").exists():
        pytest.skip("GLM frames not generated")
    schema = load_schema()
    bank = load_frames(seed=20261130)
    _, worlds = generate_worlds(schema, 20261130, {"train": (600, 1500), "canon": (150, 400), "dev": (30, 60), "test": (30, 60)})
    human = HumanText(np.asarray(tok.encode("hello there, *CHI: how are you today?\n") * 200, dtype=np.uint16), tok.encode("\n")[0])
    return DemoEpisodeBuilder(tok, schema, bank, worlds["train"], worlds["canon"], human, seq_len=64, seed=0, world=world[0],
                              n_visitor=4, visitor_store=24, visitor_seqs_per_group=2, visitor_facts=6, visitor_unknown=3)


def test_visitor_batch_format(builder, tok):
    v = builder.visitor_batch(4, 1.0)
    nl = tok.encode("\n")[0]
    star = builder.star_ids
    for b in range(4):
        ids = v["ep_ids"][b].tolist()
        assert ids[0] == BOS
        # the first line after <|bos|> is a question answered by a value (the page's prompt)
        first_nl = ids.index(nl)
        assert v["value"][b, : first_nl].any()
        # no transcript speaker tag anywhere in a visitor sequence
        assert not (set(ids) & star)
    # every answer position has its gold pebble in the group's store, and that pebble holds the token
    gold = v["gold"]
    for b, t in zip(*np.nonzero(gold >= 0)):
        p = int(gold[b, t])
        assert int(v["peb_group"][p]) == int(v["seq_group"][b])
        span = v["peb_ids"][p, v["peb_start"][p] : v["peb_start"][p] + v["peb_len"][p]].tolist()
        assert int(v["ep_ids"][b, t + 1]) in span
        assert span[-1] == nl  # pebbles are events of the page: the newline closes the span
    # unknown positions: read, never rewarded (no closed-book target), never values
    u = v["unk"]
    if u.any():
        assert not (v["closed"] & u).any() and not (v["value"] & u).any() and (v["open"][u]).all()


def test_merge_and_losses(builder):
    torch.manual_seed(0)
    model = Poucet(FIXTURE)
    b = builder.make_batch(2, 2, 16, 0.5, 0.25)
    n_orig = 2
    assert b["ep_ids"].shape[0] == n_orig + 4 and b["unk"].shape == b["open"].shape
    assert not b["unk"][:n_orig].any()
    P0 = int((b["peb_group"] < int(b["seq_group"][n_orig])).sum())
    assert (b["gold"][n_orig:][b["gold"][n_orig:] >= 0] >= P0).all()
    res = gestation_losses(model, b)
    res["loss"].backward()
    assert torch.isfinite(res["loss"])
    if b["unk"].any():
        assert "l_unk" in res and float(res["l_unk"]) > 0
    # the visitor part is numpy only (it is built in a forked prefetch process)
    v = builder.visitor_batch(2, 0.0)
    assert all(isinstance(x, np.ndarray) for x in v.values())
    a = {k: x.numpy() for k, x in builder.make_batch(2, 2, 16, 0.5, 0.25).items()}
    m = merge_batches(a, v)
    assert m["ep_ids"].shape[0] == a["ep_ids"].shape[0] + 2


def test_day_path_reading(world, tok):
    torch.manual_seed(0)
    model = Poucet(FIXTURE).float().eval()
    vs = eval_visits(world[0], "dev", 1, facts_per_visit=3, corrections=1, unknown=2, seed=0)
    c = DayConstants(tau_open=0.5, tau_same=0.5, epsilon=1.0, jaccard_max=0.5, write_percentile=0.0, returns_required=1,
                     live_cap=64, reserve_cap=256)
    rows = read_visits(model, tok, c, vs, (1.0, 0.025, 0.7), log=lambda *a, **k: None)
    assert len(rows) == sum(len(v["questions"]) for v in vs)
    s = summarise(rows)
    assert s["all"]["n"] == len(rows)
    for r in rows:
        if r["answer"] is None:
            assert r["open_day"] is False and r["top1_other_cos_day"] is not None
