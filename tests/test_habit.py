"""Habit adapters (SPEC §2.6) and their export: habit GGUF (docs/GGUF.md §3) and PEFT (Amendment 1)."""

import json

import numpy as np
import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.export.habit import (GGML_F16, GGML_Q8_0, decode_tensor, export_peft, load_habit_gguf, q8_0, read_gguf,
                                  write_habit_gguf)
from neoteny.habit import Habit, bare_copy
from neoteny.model import Poucet


def randomised(h: Habit, seed: int = 0, scale: float = 0.05) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in h.parameters():
            p.copy_(scale * torch.randn(p.shape, generator=g))


def test_lora_hook_equals_merged_weights(fixture_model):
    m = fixture_model
    h = Habit(m, "rank4")
    randomised(h)
    ids = torch.randint(0, FIXTURE.vocab, (2, 16))
    with torch.no_grad():
        ours = m(ids)["logits"]
        merged = bare_copy(m)
        for i in h.blocks:
            for t in h.targets:
                a, b = t.split(".")
                getattr(getattr(merged.backbone.blocks[i], a), b).weight.add_(h.delta(i, t))
        ref = merged(ids)["logits"]
    assert float((ours - ref).abs().max()) < 1e-5
    # the reader is untouched: the port's input is the same with and without the adapter
    with torch.no_grad():
        h.enabled = False
        off = m(ids)
        h.enabled = True
        on = m(ids)
    assert torch.equal(off["h_reader"], on["h_reader"]) and not torch.allclose(off["logits"], on["logits"])
    assert h.blocks == [2, 3] and h.n_numbers() == 2 * (2 * (4 * 64 + 192 * 4) + (4 * 192 + 64 * 4))


def test_full_capacity_and_norm_anchor(fixture_model):
    h = Habit(fixture_model, "full")
    assert set(h.targets) == {"attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down"}
    with torch.no_grad():
        for k in h.D:
            h.D[k].copy_(torch.randn_like(h.D[k]))
    assert h.norm_anchor(0.2) == len(h.D)
    assert max(h.norms().values()) <= 0.2 + 1e-5
    hl = Habit(bare_copy(fixture_model), "rank8")
    randomised(hl, scale=5.0)
    hl.norm_anchor(0.2)
    assert max(hl.norms().values()) <= 0.2 + 1e-4


def test_load_interp_is_the_parameter_line(fixture_model):
    h = Habit(fixture_model, "rank4")
    prev = h.state()
    randomised(h, 1)
    cand = h.state()
    h.load_interp(prev, cand, 0.5)
    for k, v in h.state().items():
        assert torch.allclose(v, prev[k] + 0.5 * (cand[k] - prev[k]))
    h.load_interp(prev, cand, 0.0)
    assert all(torch.equal(v, prev[k]) for k, v in h.state().items())


def test_bare_copy_drops_hooks(fixture_model):
    h = Habit(fixture_model, "rank4")
    randomised(h)
    c = bare_copy(fixture_model)
    h2 = Habit(c, "rank4")
    h2.load_state({k: torch.zeros_like(v) for k, v in h.state().items()})
    ids = torch.randint(0, FIXTURE.vocab, (1, 8))
    with torch.no_grad():
        h.enabled = False
        base = fixture_model(ids)["logits"]
        h.enabled = True
        assert torch.allclose(c(ids)["logits"], base, atol=1e-6)  # the copy carries its own (zero) adapter only


def test_q8_0_matches_the_block_rule():
    x = np.linspace(-1, 1, 64, dtype=np.float32).reshape(2, 32)
    raw = np.frombuffer(q8_0(x), dtype=np.uint8).reshape(2, 34)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    assert np.allclose(d, np.abs(x).max(1) / 127, rtol=1e-3)
    y = decode_tensor(GGML_Q8_0, [2, 32], q8_0(x))
    assert np.abs(y - x).max() <= d.max() / 2 + 1e-6


def test_habit_gguf_round_trip(fixture_model, tmp_path):
    h = Habit(fixture_model, "rank4")
    randomised(h)
    p = write_habit_gguf(tmp_path / "habit-0003.gguf", h, "ab" * 32, 3, True, 0.5, [5, 1], [2], "cd" * 32)
    raw = p.read_bytes()
    assert raw[:4] == b"GGUF" and int.from_bytes(raw[4:8], "little") == 3
    kvs, ts = read_gguf(p)
    assert list(kvs)[0] == "general.architecture" and kvs["general.architecture"] == "poucet-habit"
    assert kvs["poucet.habit.night"] == 3 and kvs["poucet.habit.committed"] is True and kvs["poucet.habit.rank"] == 4
    assert kvs["poucet.habit.folded_ids"] == [1, 5] and kvs["poucet.habit.released_ids"] == [2]
    names = list(ts)
    assert names[:2] == ["habit.blk.2.mlp.gate.A", "habit.blk.2.mlp.gate.B"] and names[-1] == "habit.blk.3.mlp.down.B"
    assert ts["habit.blk.2.mlp.up.B"][0] == GGML_F16 and ts["habit.blk.2.mlp.up.B"][1] == [192, 4]
    h2 = Habit(bare_copy(fixture_model), "rank4")
    load_habit_gguf(p, h2)
    for k, v in h.state().items():
        assert torch.allclose(v, h2.state()[k], atol=1e-3)


def test_full_habit_gguf_carries_the_matrices(fixture_model, tmp_path):
    h = Habit(fixture_model, "full")
    with torch.no_grad():
        for k in h.D:
            h.D[k].copy_(0.01 * torch.randn_like(h.D[k]))
    p = write_habit_gguf(tmp_path / "habit-0001.gguf", h, "0" * 64, 1, True, 1.0, [], [], "0" * 64)
    _, ts = read_gguf(p)
    assert ts["habit.blk.2.attn.q.weight"][0] == GGML_Q8_0 and len(ts) == 14
    h2 = Habit(bare_copy(fixture_model), "full")
    load_habit_gguf(p, h2)
    W = h.base_weight(2, "mlp.down") + h.D[h.key(2, "mlp.down")]
    W2 = h2.base_weight(2, "mlp.down") + h2.D[h2.key(2, "mlp.down")]
    assert float((W - W2).abs().max().detach()) <= float(W.abs().max().detach()) / 127


def test_peft_on_transformers_reproduces_our_adapted_logits(tmp_path):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from neoteny.export.hf import export_hf

    torch.manual_seed(7)
    m = Poucet(FIXTURE).float().eval()
    h = Habit(m, "rank8", alpha=16.0)
    randomised(h, 3, 0.1)
    export_hf(bare_copy(m), tmp_path / "base")
    export_peft(h, tmp_path / "adapter", str(tmp_path / "base"))
    cfg = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert cfg["r"] == 8 and cfg["lora_alpha"] == 16.0 and cfg["layers_to_transform"] == [2, 3]
    hf = transformers.LlamaForCausalLM.from_pretrained(tmp_path / "base", torch_dtype=torch.float32).eval()
    pm = peft.PeftModel.from_pretrained(hf, tmp_path / "adapter").eval()
    ids = torch.randint(0, FIXTURE.vocab, (3, FIXTURE.context))
    with torch.no_grad():
        ours = m(ids)["logits"]
        theirs = pm(ids).logits
        h.enabled = False
        plain = m(ids)["logits"]
    assert float((ours - plain).abs().max()) > 1e-3  # the adapter does something
    print("PEFT max abs diff", float((ours - theirs).abs().max()))
    assert float((ours - theirs).abs().max()) <= 1e-5
