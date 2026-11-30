import numpy as np
import torch

from neoteny.config import FIXTURE
from neoteny.model import Poucet, rope_tables
from neoteny.port import mixture, open_distribution, pooled, pooled_exact, q8, q8_dequant, q8_int, unit


def _random_read(seed=0, N=7, K=4, L=5, V=50):
    g = torch.Generator().manual_seed(seed)
    M = K * L
    s = torch.randn(N, M, generator=g) * 3
    tok = torch.randint(0, V, (N, M), generator=g)
    valid = torch.rand(N, M, generator=g) > 0.2
    slot = torch.arange(K).repeat_interleave(L)[None].expand(N, M).clone()
    logits = torch.randn(N, V, generator=g)
    gold = torch.randint(0, V, (N,), generator=g)
    gold[0] = tok[0, 0]  # at least one copyable gold
    valid[0, 0] = True
    b0 = torch.tensor(1.5)
    return s, tok, valid, slot, logits, gold, b0


def test_mixture_sums_to_one():
    s, tok, valid, slot, logits, gold, b0 = _random_read()
    logpc = torch.log_softmax(logits, -1)
    out = mixture(s, tok, valid, slot, b0, logpc[torch.arange(len(gold)), gold], gold, 4)
    po = open_distribution(logits, torch.exp(out["log_alpha0"]), out["alpha"], tok, valid)
    assert torch.allclose(po.sum(-1), torch.ones(len(gold)), atol=1e-6)
    # log p^o at gold from the closed form equals the full distribution
    assert torch.allclose(out["logpo"], torch.log(po[torch.arange(len(gold)), gold]), atol=1e-5)
    # memory mass = 1 - alpha_0 = sum of slot masses
    assert torch.allclose(out["mass"].sum(1), 1 - torch.exp(out["log_alpha0"]), atol=1e-6)


def test_leave_one_out_equals_recomputation():
    s, tok, valid, slot, logits, gold, b0 = _random_read(seed=3)
    logpc = torch.log_softmax(logits, -1)
    lg = logpc[torch.arange(len(gold)), gold]
    out = mixture(s, tok, valid, slot, b0, lg, gold, 4)
    for k in range(4):
        v2 = valid & (slot != k)
        ref = mixture(s, tok, v2, slot, b0, lg, gold, 4, loo=False)["logpo"]
        assert torch.allclose(out["logpo_loo"][:, k], ref, atol=1e-6)
        # and against the explicit ratio form p^{o,-i} = (p^o - sum_j alpha_ij [z=gold]) / (1 - A_i)
        po = torch.exp(out["logpo"])
        a_i = (out["alpha"] * (valid & (slot == k))).sum(1)
        a_i_gold = (out["alpha"] * (valid & (slot == k) & (tok == gold[:, None]))).sum(1)
        ratio = (po - a_i_gold) / (1 - a_i)
        assert torch.allclose(torch.exp(out["logpo_loo"][:, k]), ratio, atol=1e-5)


def test_empty_read_set_is_closed_book():
    s, tok, valid, slot, logits, gold, b0 = _random_read()
    valid[:] = False
    lg = torch.log_softmax(logits, -1)[torch.arange(len(gold)), gold]
    out = mixture(s, tok, valid, slot, b0, lg, gold, 4)
    assert torch.allclose(out["logpo"], lg)
    assert torch.allclose(out["log_alpha0"], torch.zeros_like(lg))


def test_q8_round_trip_and_rounding():
    x = torch.tensor([0.0, 1.0, -1.0, 0.5, -0.5, 1 / 254, -1 / 254, 2.0, -2.0, 0.123])
    code = q8_int(x)
    assert code.dtype == torch.int8
    # floor(127 x + 0.5): 0.5 -> 64, -0.5 -> -63, +-1/254 -> 1 and 0, clamp at +-127
    assert code.tolist() == [0, 127, -127, 64, -63, 1, 0, 127, -127, 16]
    assert torch.equal(q8(x), q8_dequant(code))
    # round trip: quantising a dequantised code is the identity
    y = torch.randn(1000)
    y = unit(y)
    c1 = q8_int(y)
    assert torch.equal(q8_int(q8_dequant(c1)), c1)
    assert float((q8(y) - y).abs().max()) <= 0.5 / 127 + 1e-7


def test_pooled_matches_exact():
    rho = torch.randn(2, 40, 8)
    assert torch.allclose(pooled(rho, 16), pooled_exact(rho, 16), atol=1e-5)
    # window semantics: position 0 is itself, position 20 averages 5..20
    assert torch.allclose(pooled_exact(rho, 16)[:, 0], rho[:, 0])
    assert torch.allclose(pooled_exact(rho, 16)[:, 20], rho[:, 5:21].mean(1), atol=1e-6)


def test_rope_rotates_pairs_half_apart():
    cos, sin = rope_tables(3, 4, 10000.0)
    assert torch.allclose(cos[0], torch.ones(2)) and torch.allclose(sin[0], torch.zeros(2))
    assert torch.allclose(cos[1, 0], torch.cos(torch.tensor(1.0)))
    assert torch.allclose(cos[1, 1], torch.cos(torch.tensor(0.01)))


def test_fixture_param_count_and_keys(fixture_model):
    m = fixture_model
    n = sum(p.numel() for p in m.parameters())
    assert n == m.cfg.param_count()["total"] + 3  # + the three learned port scalars (pointer port)
    ids = torch.randint(8, 512, (3, 20))
    out = m(ids)
    assert out["logits"].shape == (3, 20, 512)
    assert torch.allclose(out["a"].norm(dim=-1), torch.ones(3, 20), atol=1e-5)
    A, K, mask = m.port.pebble_keys(out["rho"], torch.tensor([1, 4, 10]), torch.tensor([5, 3, 9]))
    assert A.shape == (3, 128) and K.shape == (3, 9, 128)
    assert mask.sum().item() == 17
    # key j of pebble 1 uses the state just before its token j
    rho = out["rho"][1]
    rbar = rho[4:7].mean(0)
    k0 = unit(m.port.k(rho[3]) + m.port.kc(rbar))
    assert torch.allclose(K[1, 0], k0, atol=1e-5)
    assert torch.allclose(A[1], unit(m.port.addr(rbar)), atol=1e-5)


def test_poucet_param_counts_match_spec():
    from neoteny.config import POUCET_7, POUCET_30

    import dataclasses

    # Amendment 1 (SwiGLU, intermediate 1408 / 704 / 192), counted as the engine does (docs/GGUF.md),
    # with the pointer port of SPEC §2.3 (the default, Amendment 5)
    assert POUCET_30.param_count()["total"] == 30_221_696
    assert POUCET_7.param_count()["total"] == 7_081_856
    assert FIXTURE.param_count()["total"] == 287_744
    # Amendment 4: the cross-attention read replaces the pointer's queries and keys
    xat = lambda c: dataclasses.replace(c, port_kind="xattn")  # noqa: E731
    assert xat(POUCET_30).param_count()["total"] == 30_370_176
    assert xat(POUCET_7).param_count()["total"] == 7_188_864
    assert xat(FIXTURE).param_count()["total"] == 363_648


def test_xattn_param_count(xattn_model):
    n = sum(p.numel() for p in xattn_model.parameters())
    assert n == xattn_model.cfg.param_count()["total"] + 4  # + the four learned scalars of the read
