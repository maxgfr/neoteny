"""Prefetched gestation batches (neoteny.prefetch) are the serial loop's batches, byte for byte, and
carry the random state a checkpoint after that step saves."""

import copy
import multiprocessing as mp

import numpy as np
import pytest
import torch

from neoteny.data.episodes import EpisodeBuilder, HumanText
from neoteny.gestation import GestationArgs, batch_args
from neoteny.prefetch import Prefetcher
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer
from neoteny.world.frames import load_frames, render
from neoteny.world.generate import generate_worlds
from neoteny.world.schema import ASSETS, load_schema

SEED = 20261130
SMALL = {"train": (600, 1500), "canon": (150, 400), "dev": (30, 60), "test": (30, 60)}
N = 12
pytestmark = pytest.mark.skipif(not (ASSETS / "frames.json").exists(), reason="GLM frames not generated")


@pytest.fixture(scope="module")
def parts():
    schema = load_schema()
    bank = load_frames(seed=SEED)
    _, worlds = generate_worlds(schema, SEED, SMALL)
    corpus = [render(f.text, "Kalomir", "red") for f in bank.frames if f.split == "train"][:3000]
    tok = PoucetTokenizer(train_tokenizer(corpus, vocab_size=512))
    human = HumanText(np.asarray(tok.encode(" ".join(corpus[:400])) * 3, dtype=np.uint16), tok.encode("\n")[0])
    return tok, schema, bank, worlds, human


def make(parts, seed=3):
    tok, schema, bank, worlds, human = parts
    return EpisodeBuilder(tok, schema, bank, worlds["train"], worlds["canon"], human, seq_len=64, seed=seed)


ARGS = GestationArgs(steps=40, n_human=3, n_episode=5, seq_len=64, store_start=8, store_end=24, curriculum_frac=0.3)


def serial(parts, start=0, n=N):
    b = make(parts)
    args_of = batch_args(ARGS)
    for s in range(start):
        b.make_batch(*args_of(s))
    out = []
    for s in range(start, start + n):
        batch = b.make_batch(*args_of(s))
        out.append((batch, copy.deepcopy(b.rng.bit_generator.state)))
    return out


def same(x: dict, y: dict) -> bool:
    return x.keys() == y.keys() and all(
        x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and x[k].numpy().tobytes() == y[k].numpy().tobytes() for k in x)


MODES = ["off", "thread"] + (["process"] if "fork" in mp.get_all_start_methods() else [])


@pytest.mark.parametrize("mode", MODES)
def test_first_batches_are_byte_identical(parts, mode):
    ref = serial(parts)
    b = make(parts)
    pre = Prefetcher(b, batch_args(ARGS), 0, ARGS.steps, mode, depth=3)
    try:
        for s, (rb, rs) in enumerate(ref):
            batch, state = pre.get(s)
            assert same(batch, rb), f"step {s}"
            assert state == rs, f"generator state after step {s}"
    finally:
        pre.close()


@pytest.mark.parametrize("mode", MODES)
def test_resume_from_a_saved_state(parts, mode):
    """A checkpoint saves the state after step k; a prefetcher started from it gives step k+1 on."""
    ref = serial(parts, 0, 8)
    b = make(parts)
    b.rng.bit_generator.state = ref[4][1]  # as `_set_rng_state` restores it after step 5
    pre = Prefetcher(b, batch_args(ARGS), 5, ARGS.steps, mode)
    try:
        for s in range(5, 8):
            batch, state = pre.get(s)
            assert same(batch, ref[s][0]) and state == ref[s][1]
    finally:
        pre.close()


def test_out_of_order_is_refused(parts):
    pre = Prefetcher(make(parts), batch_args(ARGS), 0, ARGS.steps, "thread")
    try:
        with pytest.raises(RuntimeError):
            pre.get(1)
    finally:
        pre.close()
