"""The K0c diagnosis and evaluation run end to end at fixture size on a small world (seconds)."""

import dataclasses

import numpy as np
import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.data.diagnosis import CATEGORIES, diagnose_reading
from neoteny.data.episodes import (EpisodeBuilder, HumanText, build_eval_set, evaluate_reading, gestation_losses,
                                   own_fact_in_store)
from neoteny.model import Poucet
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer
from neoteny.world.frames import load_frames, render
from neoteny.world.generate import generate_worlds
from neoteny.world.schema import ASSETS, load_schema

SEED = 20261130
SMALL = {"train": (600, 1500), "canon": (150, 400), "dev": (30, 60), "test": (30, 60)}
pytestmark = pytest.mark.skipif(not (ASSETS / "frames.json").exists(), reason="GLM frames not generated")


@pytest.fixture(scope="module")
def builder():
    schema = load_schema()
    bank = load_frames(seed=SEED)
    _, worlds = generate_worlds(schema, SEED, SMALL)
    corpus = [render(f.text, "Kalomir", "red") for f in bank.frames if f.split == "train"][:3000]
    tok = PoucetTokenizer(train_tokenizer(corpus, vocab_size=512))
    human = HumanText(np.asarray(tok.encode(" ".join(corpus[:400])) * 3, dtype=np.uint16), tok.encode("\n")[0])
    return EpisodeBuilder(tok, schema, bank, worlds["train"], worlds["canon"], human, seq_len=64, seed=0)


def test_eval_set_is_deterministic(builder):
    a = build_eval_set(builder, n_facts=8, store_size=8, per_group=4)
    b = build_eval_set(builder, n_facts=8, store_size=8, per_group=4)
    assert a["prompts"] == b["prompts"] and a["peb"].seqs == b["peb"].seqs and a["gold_peb"] == b["gold_peb"]


def test_diagnosis_runs_and_agrees_with_the_gate(builder):
    torch.manual_seed(0)
    model = Poucet(FIXTURE).eval()
    res = diagnose_reading(model, builder, n_facts=8, store_size=8, per_group=4)
    s = res["summary"]
    assert set(s["by_position"]) >= {"1st", "end"}
    for agg in s["by_position"].values():
        assert abs(sum(agg[f"argmax_{c}"] for c in CATEGORIES) - 1) < 1e-9
        assert 0 <= agg["mass_mean"] <= 1
    gate = evaluate_reading(model, builder, n_facts=8, store_size=8, per_group=4)
    assert abs(s["greedy_em"] - gate["em_open"]) < 1e-9


def test_gestation_step_runs(builder):
    torch.manual_seed(0)
    model = Poucet(FIXTURE)
    batch = builder.make_batch(2, 4, 16, 0.5, 0.25)
    res = gestation_losses(model, batch)
    res["loss"].backward()
    assert torch.isfinite(res["loss"])


def test_error_breakdown_counts_every_item(builder):
    torch.manual_seed(0)
    model = Poucet(FIXTURE).eval()
    res = diagnose_reading(model, builder, n_facts=8, store_size=8, per_group=4)
    e = res["summary"]["errors"]
    cats = ("ok", "not_verbatim_sentence_initial", "not_verbatim_other", "over_copy", "early_stop", "wrong_token")
    assert sum(e.get(c, 0) for c in cats) == e["n"] == 8
    assert abs(e.get("ok", 0) / 8 - evaluate_reading(model, builder, n_facts=8, store_size=8, per_group=4)["em_open"]) < 1e-9


def test_gestation_gradient_reaches_the_cross_attention_read(builder):
    torch.manual_seed(0)
    model = Poucet(dataclasses.replace(FIXTURE, port_kind="xattn"))  # Amendment 4
    batch = builder.make_batch(2, 4, 16, 1.0, 0.25)
    res = gestation_losses(model, batch)
    res["loss"].backward()
    assert float(res["l_read"]) > 0
    xr = model.xread
    for name, p in [("W_x", xr.q.weight), ("W_uk", xr.uk), ("W_uv", xr.uv), ("W_o", xr.o.weight), ("W_dkv", xr.dkv.weight),
                    ("E_pos", xr.pos), ("g_x", xr.gate), ("b_x0", xr.b0), ("tau_x", xr.tau_raw), ("lambda_x", xr.lam),
                    ("W_a", model.port.addr.weight), ("reader", model.backbone.blocks[0].attn.q.weight)]:
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name


def test_diagnosis_runs_with_the_cross_attention_port(builder):
    torch.manual_seed(0)
    model = Poucet(dataclasses.replace(FIXTURE, port_kind="xattn")).eval()
    res = diagnose_reading(model, builder, n_facts=8, store_size=8, per_group=4)
    gate = evaluate_reading(model, builder, n_facts=8, store_size=8, per_group=4)
    assert abs(res["summary"]["greedy_em"] - gate["em_open"]) < 1e-9


def test_tau_open_null_store_holds_no_pebble_of_the_queried_fact(builder):
    """Issue #47: the null of τ_open reads the questions of group k against the store of group
    k + 1. Built as jobs/thresholds.py builds it (half the world queried, as dev_builder), no
    pebble of that store is of a queried fact; the distractors are drawn as before otherwise."""
    half = EpisodeBuilder(builder.tok, builder.schema, builder.bank, builder.train, builder.canon, builder.human,
                          seq_len=64, seed=0, heldout_fraction=0.5)
    n_facts, store_size = 128, 128
    per = max(1, min(n_facts // 2, store_size // 4))
    es = build_eval_set(half, n_facts, store_size, per, seed=11, exclude_queried=True)
    ng = max(es["groups"]) + 1
    assert ng > 1
    nxt = [(g + 1) % ng for g in es["groups"]]
    assert not own_fact_in_store(half, es, nxt).any()
    queried = {half.fact_index[f.id] for f in es["facts"]}
    gold = set(es["gold_peb"])
    assert not any(k in queried for i, k in enumerate(es["peb"].fact_key) if i not in gold)
    assert sum(k >= 0 and i not in gold for i, k in enumerate(es["peb"].fact_key)) > 0  # siblings are still drawn
    # the same sizes without the exclusion draw siblings among the queried facts: the contamination
    legacy = build_eval_set(half, n_facts, store_size, per, seed=11)
    assert [f.id for f in legacy["facts"]] == [f.id for f in es["facts"]]
    assert any(k in queried for i, k in enumerate(legacy["peb"].fact_key) if i not in set(legacy["gold_peb"]))
    # one group: every pebble but the question's own gold one
    one = build_eval_set(half, 8, 64, 8, seed=11, exclude_queried=True)
    assert max(one["groups"]) == 0 and not own_fact_in_store(half, one, [None] * 8).any()
