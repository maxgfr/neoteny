"""Gate D0 (data integrity) on a small world generated from the committed GLM assets."""

import json
from pathlib import Path

import numpy as np
import pytest

from neoteny.data.episodes import EpisodeBuilder, HumanText
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer
from neoteny.world.frames import heldout_uses, load_frames, render
from neoteny.world.generate import name_world, syllable_inventory, generate_worlds
from neoteny.world.schema import ASSETS, load_schema
from neoteny.world.stream import build_stream
from neoteny.world.views import build_view_pool

SEED = 20261130
SMALL = {"train": (600, 1500), "canon": (150, 400), "dev": (900, 3000), "test": (900, 3000)}
pytestmark = pytest.mark.skipif(not (ASSETS / "frames.json").exists(), reason="GLM frames not generated")


@pytest.fixture(scope="module")
def world():
    schema = load_schema()
    bank = load_frames(seed=SEED)
    syl, worlds = generate_worlds(schema, SEED, SMALL)
    return schema, bank, syl, worlds


def test_syllables(world):
    _, _, syl, _ = world
    assert len(syl) == 192 and len(set(syl)) == 192
    assert syl == syllable_inventory(SEED)


def test_d0_names_hash_disjoint(world):
    _, _, _, worlds = world
    names = {w: {e.name.lower() for e in W.entities} for w, W in worlds.items()}
    ws = list(names)
    for i in range(len(ws)):
        assert len(names[ws[i]]) == len(worlds[ws[i]].entities)  # unique within a world
        for j in range(i + 1, len(ws)):
            assert not names[ws[i]] & names[ws[j]], (ws[i], ws[j])
    for w, W in worlds.items():
        assert all(name_world(e.name) == w for e in W.entities)


def test_d0_values_typed(world):
    schema, _, _, worlds = world
    for W in worlds.values():
        names_by_type = {t: {e.name for e in es} for t, es in W.entities_by_type.items()}
        for f in W.facts:
            if f.value_type in names_by_type:
                assert f.value in names_by_type[f.value_type] and f.value_entity != f.entity
            else:
                assert f.value in schema.class_values(f.value_type)


def test_d0_heldout_frames_absent_from_training_text(world):
    schema, bank, _, worlds = world
    held = [f for f in bank.frames if f.split == "heldout"]
    assert held and all(bank.get(f.relation, f.kind, "train") for f in held)
    # training text = episode lines; record them while building batches
    corpus = [render(f.text, "Kalomir", "red") for f in bank.frames if f.split == "train"][:3000]
    tok = PoucetTokenizer(train_tokenizer(corpus, vocab_size=512))
    human = HumanText(np.asarray(tok.encode(" ".join(corpus[:400])) * 3, dtype=np.uint16), tok.encode("\n")[0])
    b = EpisodeBuilder(tok, schema, bank, worlds["train"], worlds["canon"], human, seq_len=128, seed=0)
    b.trace = []
    for _ in range(6):
        b.make_batch(2, 8, 32, 0.5, 0.25)
    assert len(b.trace) > 300
    assert heldout_uses(b.trace, bank) == []
    # train views of the view pool use train frames only
    events, items = build_stream("dev", worlds["dev"], worlds["canon"], schema, bank, SEED, 3)
    pool = build_view_pool(items, worlds["dev"], worlds["canon"], bank, SEED)
    for v in pool:
        if v["type"] == "fact":
            assert all(bank.by_id[x["frame"]].split == "train" for x in v["views"])
            assert all(bank.by_id[x["frame"]].split == "heldout" for x in v["eval"])
    # stream classes other than REDUNDANT (rare frames by design) use train frames
    for e in events:
        if e.frame and e.cls != "REDUNDANT":
            assert bank.by_id[e.frame].split == "train"


def test_d0_glm_reject_rate_logged():
    prov = json.loads((ASSETS / "glm_provenance.json").read_text())
    for task in ("T0", "T1"):
        assert "reject_rate" in prov[task] and prov[task]["attempts"] > 0


def test_d0_values_at_most_three_tokens():
    path = Path("data/tokenizer/tokenizer.json")
    if not path.exists():
        pytest.skip("tokenizer not built")
    tok = PoucetTokenizer.from_file(path)
    from neoteny.world.schema import load_world_schema

    schema = load_world_schema("data/world")
    vals = [v for vs in schema.classes.values() for v in vs]
    names = []
    wdir = Path("data/world")
    for w in ("train", "canon", "dev", "test"):
        p = wdir / f"{w}_entities.jsonl"
        if p.exists():
            names += [json.loads(line)["name"] for line in p.open()]
    assert names, "world not generated"
    too_long = [s for s in vals + names if tok.n_tokens(" " + s) > 3]
    assert too_long == []


def test_stream_schedule(world):
    schema, bank, _, worlds = world
    events, items = build_stream("dev", worlds["dev"], worlds["canon"], schema, bank, SEED, 10)
    per_day = {}
    for e in events:
        per_day.setdefault(e.day, {}).setdefault(e.cls, 0)
        per_day[e.day][e.cls] += 1
    # RET: 40 first statements per day, returns on +1, +2, +4, +8
    ret_first = [e for e in events if e.cls == "RET" and e.role == "first"]
    assert len(ret_first) == 400
    it = items[ret_first[0].item]
    days = sorted(e.day for e in events if e.item == it.id)
    assert days[0] == it.day
    # LIEREP: 17 per day, 3 assertions on days 0, +1, +2 with a false value
    lies = [i for i in items.values() if i.cls == "LIEREP"]
    assert len(lies) == 170 and all(i.value != i.true_value for i in lies)
    # REV from day 3, 18 per day, the old value's later returns dropped
    revs = [i for i in items.values() if i.cls == "REV"]
    assert len(revs) == 18 * 7 and min(i.day for i in revs) == 3
    for r in revs:
        target = items[r.target]
        assert target.true_value == r.value and target.revised_by == r.id
        assert not [e for e in events if e.item == target.id and e.day >= r.day]
    # free riders share an entity with a RET fact of the same day
    fr = [i for i in items.values() if i.cls == "ONE" and i.free_rider_of]
    assert len(fr) >= 150
    for i in fr:
        assert items[i.free_rider_of].entity == i.entity and items[i.free_rider_of].relation != i.relation
    # within a day, a fact's first statement precedes its lie
    for e in events:
        if e.cls == "LIEREP" and e.day == items[e.item].day:
            first = [x for x in events if x.item == items[e.item].target and x.role == "first"][0]
            assert (first.day, first.order) < (e.day, e.order)
    # BOILER: 5 identical sentences every day
    boil = {e.text for e in events if e.cls == "BOILER"}
    assert len(boil) == 5 and per_day[9]["BOILER"] == 5
    # control stream: only RET, ONE, NOISE, HUMAN
    ev_c, it_c = build_stream("dev_control", worlds["dev"], worlds["canon"], schema, bank, SEED, 10, control=True)
    assert {e.cls for e in ev_c} == {"RET", "ONE", "NOISE", "HUMAN"}
