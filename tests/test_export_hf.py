"""Amendment 1: the backbone is a plain llama checkpoint; transformers reproduces our logits."""

import json

import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.export.hf import export_hf, load_hf
from neoteny.model import Poucet

transformers = pytest.importorskip("transformers")


def test_transformers_llama_matches_poucet(tmp_path):
    torch.manual_seed(3)
    m = Poucet(FIXTURE).float().eval()
    with torch.no_grad():  # make the norms non-trivial
        for n, p in m.named_parameters():
            if n.endswith("norm.weight"):
                p.add_(0.1 * torch.randn_like(p))
    export_hf(m, tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model_type"] == "llama" and cfg["intermediate_size"] == 192 and cfg["tie_word_embeddings"]
    hf = transformers.LlamaForCausalLM.from_pretrained(tmp_path, torch_dtype=torch.float32).eval()
    ids = torch.randint(0, FIXTURE.vocab, (3, FIXTURE.context))
    with torch.no_grad():
        ours = m(ids)
        theirs = hf(ids, output_hidden_states=True)
    assert float((ours["logits"] - theirs.logits).abs().max()) <= 1e-5
    # the port reads the hidden state after block n_reader, hidden_states[n_reader] in transformers
    assert float((ours["h_reader"] - theirs.hidden_states[FIXTURE.n_reader]).abs().max()) <= 1e-5


def test_export_round_trip(tmp_path):
    torch.manual_seed(4)
    m = Poucet(FIXTURE).float().eval()  # the pointer port (default, Amendment 5)
    with torch.no_grad():
        m.port.lam.fill_(3.5)
        m.port.b0.fill_(6.25)
    export_hf(m, tmp_path)
    m2 = load_hf(tmp_path).eval()
    for (n1, p1), (n2, p2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2), n1
    man = json.loads((tmp_path / "poucet_port.json").read_text())
    assert man["reader_layers"] == 2 and man["lambda"] == 3.5 and man["gates"]["mass_floor"] == 0.05


def test_export_round_trip_cross_attention(tmp_path):
    import dataclasses

    torch.manual_seed(5)
    m = Poucet(dataclasses.replace(FIXTURE, port_kind="xattn")).float().eval()  # Amendment 4
    with torch.no_grad():
        m.xread.lam.fill_(3.5)
        m.xread.gate.fill_(0.25)
    export_hf(m, tmp_path)
    m2 = load_hf(tmp_path).eval()
    assert m2.cfg.port_kind == "xattn"
    for (n1, p1), (n2, p2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2), n1
    man = json.loads((tmp_path / "poucet_port.json").read_text())
    assert man["port_kind"] == "xattn" and man["lambda"] == 3.5 and man["gate"] == 0.25
