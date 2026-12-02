"""Habit adapters (SPEC §2.6) and their export: habit GGUF (docs/GGUF.md §3) and PEFT (Amendment 1)."""

import json

import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.export.habit import GGML_F16, GGML_Q8_0, export_peft, load_habit_gguf, read_gguf, write_habit_gguf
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


def adapter_outputs(h: Habit, xs: dict) -> dict:
    """What the hooks add to each adapted matrix's output for the inputs `xs` (one per matrix)."""
    out = {}
    bb = h._model[0].backbone
    with torch.no_grad():
        for i in h.blocks:
            for t in h.targets:
                k = h.key(i, t)
                a, b = t.split(".")
                mod = getattr(getattr(bb.blocks[i], a), b)
                out[k] = h._hook(k)(mod, (xs[k],), torch.zeros(xs[k].shape[0], h.base_weight(i, t).shape[0]))
    return out


def inputs(h: Habit, seed: int = 3) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {h.key(i, t): torch.randn(5, h.base_weight(i, t).shape[1], generator=g) for i in h.blocks for t in h.targets}


@pytest.mark.parametrize("capacity", ["rank4", "full"])
def test_load_interp_scales_the_function_by_a(fixture_model, capacity):
    """Issue #47: the committed adapter's output is prev's plus a times the night's change, for any
    a, on the hooked outputs (the LoRA's factors are not on the parameter line)."""
    h = Habit(fixture_model, capacity)
    prev = h.state()  # a first night: B = 0 (LoRA) or ΔW = 0
    randomised(h, 1)
    cand = h.state()
    xs = inputs(h)
    h.load_state(prev)
    y0 = adapter_outputs(h, xs)
    h.load_state(cand)
    y1 = adapter_outputs(h, xs)
    for a in (1.0, 0.5, 0.25, 0.3, 0.0):
        h.load_interp(prev, cand, a)
        ya = adapter_outputs(h, xs)
        for k in ya:
            assert torch.allclose(ya[k], y0[k] + a * (y1[k] - y0[k]), atol=1e-6, rtol=1e-5), (a, k)
        assert h.interp_residual == 0.0
        if h.kind == "lora":  # the rank is kept
            assert all(int(torch.linalg.matrix_rank(h.delta(i, t))) <= h.rank for i in h.blocks for t in h.targets)
    h.load_interp(prev, cand, 0.0)
    assert all(torch.equal(v, prev[k]) for k, v in h.state().items())


def test_load_interp_on_a_later_lora_night(fixture_model):
    """prev ≠ 0: exact when the night's change keeps the rank (shared A, or A in the same row
    space); otherwise the best rank-r factors, with the residual reported."""
    h = Habit(fixture_model, "rank4")
    randomised(h, 1)
    prev = h.state()
    xs = inputs(h)
    y0 = adapter_outputs(h, xs)
    g = torch.Generator().manual_seed(7)
    for case in ("B only", "same row space", "general"):
        cand = {k: v.clone() for k, v in prev.items()}
        for k in h.A:
            cand[f"B.{k}"] = prev[f"B.{k}"] + 0.05 * torch.randn(prev[f"B.{k}"].shape, generator=g)
            if case == "same row space":
                cand[f"A.{k}"] = (torch.eye(h.rank) + 0.3 * torch.randn(h.rank, h.rank, generator=g)) @ prev[f"A.{k}"]
            elif case == "general":
                cand[f"A.{k}"] = 0.05 * torch.randn(prev[f"A.{k}"].shape, generator=g)
        h.load_state(cand)
        y1 = adapter_outputs(h, xs)
        h.load_interp(prev, cand, 0.5)
        ya = adapter_outputs(h, xs)
        if case == "general":
            assert h.interp_residual > 1e-3
            continue
        assert h.interp_residual < 1e-5, case
        for k in ya:
            assert torch.allclose(ya[k], 0.5 * (y0[k] + y1[k]), atol=1e-5, rtol=1e-4), (case, k)


def test_habit_file_carries_the_committed_scale(fixture_model, tmp_path):
    """The habit GGUF's factors already hold a (docs/GGUF.md §3.2): read back, B·A is a times the
    candidate's, which is what the engine and the browser apply."""
    h = Habit(fixture_model, "rank4")
    prev = h.state()
    randomised(h, 1)
    cand = h.state()
    full = {(i, t): h.delta(i, t).detach().clone() for i in h.blocks for t in h.targets}
    h.load_interp(prev, cand, 0.5)
    p = write_habit_gguf(tmp_path / "habit-0001.gguf", h, "ab" * 32, 1, True, 0.5, [], [], "cd" * 32)
    h2 = Habit(bare_copy(fixture_model), "rank4")
    kvs = load_habit_gguf(p, h2)
    assert kvs["poucet.habit.scale"] == 0.5
    for (i, t), d in full.items():
        assert torch.allclose(h2.delta(i, t), 0.5 * d, atol=2e-3 * float(d.abs().max()))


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
    kvs, ts = read_gguf(p)
    assert kvs["poucet.habit.folded_ids"] == [] and kvs["poucet.habit.rank"] == 0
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
