"""Amendment 4: the cross-attention read (fallback port of SPEC §7 risk 1)."""

import torch

import dataclasses

from neoteny.config import FIXTURE as _FIXTURE
from neoteny.data.episodes import encode_store, select_read, xattn_read
from neoteny.port import q8, xattn_loo_injection

FIXTURE = dataclasses.replace(_FIXTURE, port_kind="xattn")


def _setup(model, seed=0, T=24, P=6):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(8, FIXTURE.vocab, (1, T), generator=g)
    peb_ids = torch.randint(8, FIXTURE.vocab, (P, 20), generator=g)
    start = torch.randint(1, 5, (P,), generator=g)
    length = torch.randint(3, 10, (P,), generator=g)
    with torch.no_grad():
        model.xread.b0.fill_(-2.0)  # memory speaks loudly
        model.xread.gate.fill_(1.0)
    store = encode_store(model, peb_ids, start, length, FIXTURE.max_span)
    out = model(ids)
    allowed = torch.ones(T, P, dtype=torch.bool)
    return ids, store, out, allowed


def test_weights_sum_to_one_and_no_read_is_closed_book(xattn_model):
    m = xattn_model
    ids, store, out, allowed = _setup(m)
    T = ids.shape[1]
    with torch.no_grad():
        xr = xattn_read(m, out["h_keep"][0], out["a"][0], store, allowed, top_k=4)
        tot = xr["beta"].sum(-1) + torch.exp(xr["log_beta0"])
        assert torch.allclose(tot, torch.ones_like(tot), atol=1e-6)
        invalid = ~xr["valid"][:, None, :].expand_as(xr["beta"])
        assert float(xr["beta"][invalid].abs().sum()) == 0.0  # padding and dropped slots get no weight
        # no pebble in reach: the injection is exactly zero and p^o = p^c
        none = xattn_read(m, out["h_keep"][0], out["a"][0], store, torch.zeros_like(allowed), top_k=4)
        assert torch.equal(none["inj"], torch.zeros_like(none["inj"]))
        ol = m.open_logits(out["h_keep"], none["inj"].reshape(1, T, -1))
        assert torch.allclose(ol, out["logits"], atol=1e-6, rtol=0)


def test_leave_one_out_equals_full_recomputation(xattn_model):
    m = xattn_model
    ids, store, out, allowed = _setup(m, seed=1)
    T = ids.shape[1]
    event = torch.zeros(T, dtype=torch.bool)
    event[-8:] = True
    with torch.no_grad():
        h, a = out["h_keep"][0], out["a"][0]
        idx, addr, slot_ok = select_read(a, store["A"], allowed, top_k=4)
        valid = store["mask"][idx] & slot_ok[:, :, None]
        lat = store["C"][idx]
        xr = m.xread.read(h, lat, addr, valid)
        fact = m.open_logits(out["h_keep"], xr["inj"][None])
        pebble = int(idx[-1, 0])  # read at the event's last position
        assert bool((idx[event] == pebble).any())
        # LOO: re-read the event's positions without the pebble, re-run blocks B+1..N only
        inj2 = xattn_loo_injection(m.xread, h, lat, addr, valid, idx, pebble, event, xr["inj"])
        loo = m.open_logits(out["h_keep"], inj2[None])
        # full recomputation of the whole model with the pebble removed from the event's read sets
        out2 = m(ids)
        drop = (idx == pebble)[:, :, None] & event[:, None, None]
        xr2 = m.xread.read(out2["h_keep"][0], lat, addr, valid & ~drop)
        full = m.open_logits(out2["h_keep"], xr2["inj"][None])
    assert torch.allclose(loo, full, atol=1e-6, rtol=0)
    assert torch.equal(loo[0, ~event], fact[0, ~event])  # positions before the event are unchanged
    assert not torch.allclose(loo[0, event], fact[0, event])  # the pebble mattered


def test_weight_absorption_is_exact_and_latents_are_q8_ready(xattn_model):
    m = xattn_model
    ids, store, out, allowed = _setup(m, seed=2)
    with torch.no_grad():
        h, a = out["h_keep"][0], out["a"][0]
        idx, addr, slot_ok = select_read(a, store["A"], allowed, top_k=4)
        valid = store["mask"][idx] & slot_ok[:, :, None]
        lat = store["C"][idx]
        absorbed = m.xread.read(h, lat, addr, valid)["inj"]
        explicit = m.xread.read_unabsorbed(h, lat, addr, valid)
        assert torch.allclose(absorbed, explicit, atol=1e-5, rtol=1e-4)
        # latents are unit vectors (q8 applies as to the keys), zero beyond the span
        n = store["C"].norm(dim=-1)
        assert torch.allclose(n[store["mask"]], torch.ones(int(store["mask"].sum())), atol=1e-5)
        assert float(n[~store["mask"]].abs().max()) == 0.0
        assert float((q8(store["C"]) - store["C"]).abs().max()) <= 0.5 / 127 + 1e-7
