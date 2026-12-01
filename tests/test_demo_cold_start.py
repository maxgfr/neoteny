"""The start of a visit (issue #33, neoteny.demo.cold_start) at fixture size: the ring prior only
fills an empty ring, the preamble is read but never written, credited or pushed into the ring, and
the shipped file agrees with the page's manifest."""

import json
from pathlib import Path

import torch

from neoteny.config import FIXTURE, DayConstants
from neoteny.day import Day
from neoteny.demo.cold_start import quantile_prior, seed_ring, start_visit
from neoteny.model import Poucet
from neoteny.store import Store
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer

ROOT = Path(__file__).parents[1]


def test_seed_ring_only_when_empty():
    s = Store(512, 8)
    assert not seed_ring(s, [])
    assert seed_ring(s, [3.0, 1.0, 2.0])
    assert s.ring_count == 3 and s.percentile(0.5) == 2.0
    assert not seed_ring(s, [9.0]) and s.ring_count == 3


def test_quantile_prior():
    p = quantile_prior(list(range(1000)), n=4)
    assert p == sorted(p) and len(p) == 4 and abs(p[0] - 124.875) < 1e-3


def test_preamble_is_read_not_learned():
    torch.manual_seed(0)
    tok = PoucetTokenizer(train_tokenizer(["hello there, how are you today?", "my sister lives in lyon"] * 50, vocab_size=300))
    model = Poucet(FIXTURE).float().eval()
    c = DayConstants(tau_open=0.5, tau_same=0.5, epsilon=1.0, jaccard_max=0.5, write_percentile=0.0, returns_required=1,
                     live_cap=64, reserve_cap=256)
    store = Store(c.ring_size, model.cfg.addr_dim)
    day = Day(model, store, c, tokenizer=tok)
    day.set_clock(1_767_225_600)
    start_visit(day, {"ringPrior": [5.0, 6.0], "preamble": "hello there, how are you today?\n"})
    assert store.ring_count == 2 and not store.live and len(day.hist) > 1
    reps = day.feed("my sister lives in lyon\n", origin="user")
    assert any(r.wrote is not None for r in reps) and store.ring_count == 2 + len(reps)


def test_shipped_cold_start_matches_the_manifest():
    shipped = json.loads((ROOT / "docs" / "demo" / "cold_start.json").read_text())
    manifest = json.loads((ROOT / "web" / "public" / "manifest.json").read_text())
    assert manifest["coldStart"] == shipped
    assert len(shipped["ringPrior"]) == 64 and shipped["ringPrior"] == sorted(shipped["ringPrior"])
