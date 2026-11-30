"""neoteny/export/gguf.py: the GGUF container, the encodings and the base file (SPEC §8.1,
docs/GGUF.md). Byte identity with the engine itself is gate X0 (scripts/parity.sh)."""

import random
import struct

import numpy as np
import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.export.gguf import (
    GGUF,
    T_F16,
    T_F32,
    T_Q4_0,
    T_Q8_0,
    Tensor,
    TokenizerData,
    array,
    canonical_base,
    decode,
    encode,
    export_gguf,
    load_gguf,
    parse,
    quantize_q8_0,
    string,
    u32,
    write,
    STRING,
)
from neoteny.model import Poucet
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer


@pytest.fixture(scope="module")
def tok_data():
    from neoteny.parity.dump import python_tokenizer

    return TokenizerData.from_tokenizer(python_tokenizer(0, vocab=FIXTURE.vocab))


def test_container_layout():
    g = GGUF({"general.architecture": string("poucet"), "k": u32(7), "e": array(STRING, [])},
             [Tensor("w", (3, 2), T_F32, np.arange(6, dtype="<f4").tobytes())])
    b = write(g)
    magic, version, nt, nkv = struct.unpack("<IIQQ", b[:24])
    assert (magic, version, nt, nkv) == (0x46554747, 3, 1, 3)
    assert b"general.alignment" not in b
    assert len(b) % 32 == 0
    h = parse(b)
    assert list(h.kvs) == ["general.architecture", "k", "e"] and h.get("k") == 7 and h.get("e") == []
    assert h.tensor("w").shape == (2, 3) and h.tensor("w").to_numpy()[1, 2] == 5.0
    assert write(h) == b


def test_q8_0_rounds_halves_away_from_zero_exactly():
    # 127 * x / max must land exactly on k + 0.5 for the tie to matter
    x = np.zeros(32, np.float32)
    x[0] = 127.0
    x[1], x[2], x[3] = 2.5, -2.5, 0.49999997
    q = np.frombuffer(quantize_q8_0(x), np.uint8)[2:].view(np.int8)
    assert (q[0], q[1], q[2], q[3]) == (127, 3, -3, 0)  # floor(|x| + 0.5) would give q[3] = 1
    v = decode(T_Q8_0, quantize_q8_0(x), 32)
    assert v[0] == 127.0 and v[1] == 3.0


@pytest.mark.parametrize("ttype", [T_F32, T_F16, T_Q8_0, T_Q4_0])
def test_encode_decode_is_idempotent(ttype):
    x = np.random.default_rng(1).normal(size=256).astype(np.float32)
    once = decode(ttype, encode(ttype, x), x.size)
    assert encode(ttype, once) == encode(ttype, x)  # re-encoding the dequantised values is exact
    tol = {T_F32: 0, T_F16: 1e-3, T_Q8_0: 0.03, T_Q4_0: 0.5}[ttype]
    assert np.max(np.abs(once - x)) <= tol


def test_base_file_round_trips_byte_for_byte(tok_data):
    torch.manual_seed(0)
    m = Poucet(FIXTURE).eval()
    values = {"general.name": "t", "poucet.gate.tau_open": 0.25, "poucet.gate.conflict_enabled": False, "neoteny.seed": 3}
    for quant in ("f32", "q8_0", "f16"):
        data = export_gguf(m, tok_data, quant=quant, values=values)
        g = parse(data)
        keys = list(g.kvs)
        assert len(keys) == 57 and keys[0] == "general.architecture" and keys[-1] == "neoteny.steps"
        assert g.get("poucet.tokenizer.pre") == "line-prefix-punct-v3" and g.get("poucet.activation") == "swiglu"
        assert [t.name for t in g.tensors][:2] == ["tok_emb.weight", "blk.0.attn_norm.weight"]
        assert g.tensor("blk.0.mlp.gate.weight").dims == (FIXTURE.d, FIXTURE.d_mlp)
        base = load_gguf(data)
        assert base.export() == data
        assert base.consts.tau_open == 0.25 and base.consts.conflict_enabled is False
        assert base.values["neoteny.seed"] == 3


def test_loaded_base_computes_like_the_exported_model(tok_data):
    torch.manual_seed(0)
    m = Poucet(FIXTURE).eval()
    x = torch.randint(0, FIXTURE.vocab, (2, 20))
    base = load_gguf(export_gguf(m, tok_data, quant="f32", port_type="f32"))
    with torch.no_grad():
        a, b = m(x), base.model(x)
    assert torch.equal(a["logits"], b["logits"]) and torch.equal(a["a"], b["a"]) and torch.equal(a["q"], b["q"])


def test_canonical_base_is_the_dequantised_q8_0_file(tok_data):
    torch.manual_seed(0)
    m = Poucet(FIXTURE).eval()
    cb = canonical_base(m, tok_data, quant="q8_0")
    w = m.backbone.blocks[1].mlp.down.weight.detach().numpy()
    expect = decode(T_Q8_0, quantize_q8_0(w), w.size).reshape(w.shape)
    assert np.array_equal(cb.model.backbone.blocks[1].mlp.down.weight.detach().numpy(), expect)
    assert canonical_base(cb.model, tok_data, quant="q8_0").export() == cb.export()  # a fixed point


def test_tokenizer_keys_rebuild_the_same_tokenizer(tok_data):
    tok = tok_data.tokenizer()
    texts = ["Is Togon the mentor? Togon.\n", "x<|bos|>ab", "a\n\nb  c", " (x), y's", "é—ç!", ""]
    rng = random.Random(2)
    texts += ["".join(rng.choice("ab Z\n .,é'<|>") for _ in range(rng.randint(0, 30))) for _ in range(300)]
    ref = PoucetTokenizer(train_tokenizer(["tobagon. kilu, salpon!"] * 3, vocab_size=300, min_frequency=1))
    again = TokenizerData.from_tokenizer(ref)
    for t in texts:
        assert again.tokenizer().encode(t) == ref.encode(t), repr(t)
    assert tok.encode("<|bos|>") == [0] and tok_data.types[:8] == [3] * 8


def test_refusals(tok_data):
    torch.manual_seed(0)
    data = export_gguf(Poucet(FIXTURE).eval(), tok_data, quant="f32")
    g = parse(data)
    g.kvs["poucet.tokenizer.pre"] = string("space-prefix-v1")
    with pytest.raises(ValueError, match="line-prefix-punct-v3"):
        load_gguf(write(g))
    g = parse(data)
    g.kvs["poucet.activation"] = string("gelu_tanh")
    with pytest.raises(ValueError, match="gelu_tanh"):
        load_gguf(write(g))
    with pytest.raises(KeyError):
        export_gguf(Poucet(FIXTURE).eval(), tok_data, values={"poucet.vocab_size": 9})
