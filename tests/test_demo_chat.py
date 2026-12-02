"""Chat mode and the address by meaning (issue #38) at fixture size: a forced write bypasses the
gate and nothing else, a read set chosen outside the model is the only one read, the static
embedder is model2vec's mean of token rows, and the two-sided rule is the one of #24."""

import dataclasses
import json

import numpy as np
import torch

from neoteny.config import BOS, FIXTURE, DayConstants
from neoteny.day import Day
from neoteny.demo.embed import StaticEmbedder, choose, cosines
from neoteny.demo.threshold import two_sided
from neoteny.model import Poucet
from neoteny.reading import Reader
from neoteny.store import Store
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer

CORPUS = ["my sister lives in lyon", "my dog is called rex", "the teacher is kind", "where does my sister live?"] * 50


def setup(write_percentile=0.0):
    torch.manual_seed(0)
    tok = PoucetTokenizer(train_tokenizer(CORPUS, vocab_size=300))
    model = Poucet(FIXTURE).float().eval()
    c = DayConstants(tau_open=0.5, tau_same=0.99, epsilon=1.0, jaccard_max=0.5, write_percentile=write_percentile,
                     returns_required=1, live_cap=64, reserve_cap=256)
    store = Store(c.ring_size, model.cfg.addr_dim)
    day = Day(model, store, c, tokenizer=tok)
    day.set_clock(1_767_225_600)
    return tok, model, c, store, day


def test_force_write_bypasses_the_gate_only():
    tok, model, c, store, day = setup(write_percentile=0.0)
    for _ in range(8):
        store.ring_push(1e9)  # every surprise is below the threshold
    reps = day.feed("my dog is called rex\n", origin="user")
    assert all(r.wrote is None for r in reps)
    n = store.ring_count
    reps = day.feed("my sister lives in lyon\n", origin="user", force_write=True)
    assert all(r.wrote is not None for r in reps) and store.ring_count == n + len(reps)
    # Poucet's own text is never written, forced or not
    assert all(r.wrote is None for r in day.feed("the teacher is kind\n", origin="self", learn=False, force_write=True))


def test_read_set_chosen_outside_the_model():
    tok, model, c, store, day = setup()
    ids = [day.teach("", t, "user") for t in ("my sister lives in lyon\n", "my dog is called rex\n", "the teacher is kind\n")]
    prompt = [BOS] + tok.encode("where does my sister live?")
    rd = Reader(model, store, dataclasses.replace(c, tau_open=-1.0))
    d_all = rd.next_dist([prompt], "open")
    d_none = rd.next_dist([prompt], "open", [[]])
    d_one = rd.next_dist([prompt], "open", [[ids[1]]])
    assert float(d_all["mass"][0]) > 0 and float(d_none["mass"][0]) == 0.0
    assert torch.allclose(d_none["probs"], torch.softmax(d_none["logits"], -1))
    assert 0 < float(d_one["mass"][0]) and not torch.allclose(d_one["probs"], d_all["probs"])
    # τ_open does not apply to a chosen read set
    rd_closed = Reader(model, store, dataclasses.replace(c, tau_open=2.0))
    assert float(rd_closed.next_dist([prompt], "open")["mass"][0]) == 0.0
    assert torch.allclose(rd_closed.next_dist([prompt], "open", [[ids[1]]])["probs"], d_one["probs"])


def tiny_embedder(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.normalizers import BertNormalizer
    from tokenizers.pre_tokenizers import BertPreTokenizer

    vocab = {"[PAD]": 0, "[UNK]": 1, "my": 2, "sister": 3, "lives": 4, "in": 5, "ly": 6, "##on": 7, "dog": 8, "?": 9}
    t = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    t.normalizer = BertNormalizer(lowercase=True)
    t.pre_tokenizer = BertPreTokenizer()
    p = tmp_path / "tokenizer.json"
    t.save(str(p))
    table = np.random.default_rng(0).normal(size=(len(vocab), 4)).astype(np.float32)
    return StaticEmbedder(p, table), table


def test_static_embedding_is_the_normalised_mean_of_token_rows(tmp_path):
    e, table = tiny_embedder(tmp_path)
    assert e.ids("My Sister lives in LYON zzz?") == [2, 3, 4, 5, 6, 7, 9]  # the unknown "zzz" is dropped
    v = e.encode(["my sister", "", "zzz"])
    want = table[[2, 3]].astype(np.float64).mean(0)
    assert np.allclose(v[0], want / np.linalg.norm(want)) and not v[1].any() and not v[2].any()
    cos = cosines(e.encode(["My sister lives in Lyon"]), e.encode(["my sister lives in lyon\n", "my dog\n", ""]))
    assert abs(cos[0, 0] - 1.0) < 1e-12 and cos[0, 2] == 0.0
    assert choose(cos[0], [5, 7, 9], tau=-1.0, k=1) == [5] and len(choose(cos[0], [5, 7, 9], tau=-1.0, k=4)) == 3
    assert choose(np.array([0.5, 0.5, 0.9]), [8, 3, 4], tau=0.5, k=2) == [4, 3]  # ties: the lower id
    assert choose(np.array([0.1, 0.2]), [1, 2], tau=0.5, k=4) == []


def test_two_sided_rule():
    r = two_sided({"a": (np.array([0.8, 0.9]), np.array([0.1, 0.2])), "b": (np.array([0.6, 0.7]), np.array([0.3, 0.5]))})
    assert 0.5 < r["tau"] <= 0.6 and r["balanced_accuracy"] == 1.0
    json.dumps(r)
