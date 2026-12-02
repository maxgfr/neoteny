"""A port on a pretrained host (issue #39, docs/HOST.md): grouped-query attention, the frozen
backbone, the logits-free forward of training and the host's helpers (no network)."""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F

from neoteny.config import FIXTURE, ModelConfig
from neoteny.data.episodes import host_logp_gold
from neoteny.host import freeze_backbone, load_host_weights, quantise_as_shipped, unprefix_lines
from neoteny.model import Poucet, apply_rope

GQA = dataclasses.replace(FIXTURE, n_heads=4, n_kv_heads=2, host="org/host@0")


def test_grouped_query_attention_repeats_each_key_value_head():
    torch.manual_seed(0)
    m = Poucet(GQA).eval()
    att = m.backbone.blocks[0].attn
    assert att.k.weight.shape == (2 * GQA.d_head, GQA.d)
    B, T, d, H, dh = 2, 7, GQA.d, 4, GQA.d_head
    x = torch.randn(B, T, d)
    cos, sin = m.backbone.rope(T, "cpu")
    q = apply_rope(att.q(x).view(B, T, H, dh).transpose(1, 2), cos, sin)
    k = apply_rope(att.k(x).view(B, T, 2, dh).transpose(1, 2), cos, sin)
    v = att.v(x).view(B, T, 2, dh).transpose(1, 2)
    # transformers' repeat_kv: key/value head j serves query heads 2j and 2j+1
    k = k[:, :, None].expand(B, 2, 2, T, dh).reshape(B, H, T, dh)
    v = v[:, :, None].expand(B, 2, 2, T, dh).reshape(B, H, T, dh)
    ref = att.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))
    assert torch.allclose(att(x, cos, sin), ref, atol=1e-6)


def test_config_without_kv_heads_is_multi_head():
    assert FIXTURE.kv_heads == FIXTURE.n_heads
    assert ModelConfig(**FIXTURE.__dict__).kv_heads == FIXTURE.n_heads


def test_logits_free_forward_and_head():
    torch.manual_seed(0)
    m = Poucet(GQA).eval()
    ids = torch.randint(8, GQA.vocab, (2, 9))
    full = m(ids)
    lean = m(ids, logits=False)
    assert "logits" not in lean
    assert torch.allclose(m.backbone.head(lean["h_out"]), full["logits"], atol=1e-5)
    gold = ids[0, 1:]
    lp = host_logp_gold(m, lean["h_out"][0, :-1], gold, chunk=3)
    want = torch.log_softmax(full["logits"][0, :-1], -1).gather(1, gold[:, None])[:, 0]
    assert torch.allclose(lp, want, atol=1e-5)


def test_host_weights_load_and_freeze():
    torch.manual_seed(0)
    src = Poucet(GQA)
    from neoteny.host import _BLOCK_MAP

    state = {"model.embed_tokens.weight": src.backbone.tok_emb.weight.detach(), "model.norm.weight": src.backbone.out_norm.weight.detach()}
    for i, blk in enumerate(src.backbone.blocks):
        sd = dict(blk.named_parameters())
        for ours, theirs in _BLOCK_MAP.items():
            state[f"model.layers.{i}.{theirs}"] = sd[ours].detach().to(torch.bfloat16).float()
    m = Poucet(GQA)
    load_host_weights(m, state)
    assert not any(p.requires_grad for p in m.backbone.parameters())
    assert all(p.requires_grad for p in m.port.parameters())
    ids = torch.randint(8, GQA.vocab, (1, 6))
    assert torch.equal(m.backbone.tok_emb.weight, src.backbone.tok_emb.weight)
    assert m(ids)["logits"].shape == (1, 6, GQA.vocab)
    freeze_backbone(m)


def test_quantise_as_shipped_rounds_matrices_only():
    torch.manual_seed(0)
    m = Poucet(GQA)
    norm = m.backbone.out_norm.weight.detach().clone()
    w = m.backbone.blocks[0].mlp.up.weight.detach().clone()
    quantise_as_shipped(m)
    assert torch.equal(m.backbone.out_norm.weight, norm)
    q = m.backbone.blocks[0].mlp.up.weight
    assert not torch.equal(q, w)
    # Q8_0: about half a step (max |x| / 127 per block of 32, the scale stored in float16) away
    blocks = w.reshape(-1, 32)
    step = blocks.abs().max(1, keepdim=True).values / 127
    assert ((q.reshape(-1, 32) - blocks).abs() <= step * 0.6 + 1e-6).all()
    assert torch.equal(m.port.addr.weight, m.port.addr.weight.half().float())


def test_unprefix_lines_undoes_the_line_prefix_space():
    from neoteny.tokenizer import prefix_lines

    for text in ["Hi there\nMum said\n\nok two", "", "\n\nx", "x\n"]:
        assert unprefix_lines(prefix_lines(text)) == text
    # a line that already opened with a space loses it (Poucet's text cannot tell the two apart)
    assert unprefix_lines(prefix_lines("a\n b")) == "a\nb"
