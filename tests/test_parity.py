"""The parity harness (neoteny/parity) on its own: inputs, the PyTorch dumps and the comparisons.
The cross-implementation gate itself is scripts/parity.sh (CI job `parity`)."""

import json
import unicodedata

import numpy as np
import torch

from neoteny.config import FIXTURE
from neoteny.export.gguf import TokenizerData, export_gguf
from neoteny.export.pbs import read_pbs
from neoteny.model import Poucet
from neoteny.parity import compare, dump


def test_inputs_are_nfc_and_cover_every_class():
    s = dump.make_strings(200, ["vuci gadha vaku kule."], seed=3)
    assert len(s) == 200 and all(unicodedata.normalize("NFC", x) == x for x in s)
    assert any("\n" in x for x in s) and any("<|" in x for x in s) and any(ord(c) > 0x2000 for x in s for c in x)


def test_dump_against_itself(tmp_path):
    torch.manual_seed(0)
    tok = dump.python_tokenizer(0)
    values = {"poucet.gate.tau_open": 0.0, "poucet.store.live_cap": 16, "poucet.store.reserve_cap": 8}
    model = tmp_path / "m.gguf"
    export_gguf(Poucet(FIXTURE).eval(), TokenizerData.from_tokenizer(tok), model, quant="q8_0", values=values)
    w = dump.Words(5)
    stream = tmp_path / "s.jsonl"
    events = [{"origin": ["world", "user", "parent"][i % 3], "unix": 1_780_000_000 + 3_000 * i,
               "text": w.sentence(5) + (" " + w.sentence(4) + "\n" if i % 4 == 0 else ""), "learn": i % 7 != 6}
              for i in range(40)]
    dump.write_stream(stream, events)
    seqs = tmp_path / "q.txt"
    seqs.write_text("0 20 30 40 50 60 70\n1 2 3\n")
    for k in ("x", "y"):
        dump.run(str(model), str(tmp_path / k), tokens=str(seqs), stream=str(stream))
    x, y = tmp_path / "x", tmp_path / "y"
    ev = compare.events(x, y, 0.05)
    assert ev["count_match"] and ev["decisions_identical"] == ev["events"] >= 40 and ev["max_abs_relief"] == 0.0
    st = compare.store(x, y)
    assert st["same_ids"] and st["key_entries_differing"] == 0 and st["E_max_abs"] == 0.0
    assert compare.written_keys(x, y)["entries_differing"] == 0
    assert compare.logits(x, y, FIXTURE.vocab)["max_abs"] == 0.0
    # the state of the stream restores byte for byte, and the reads run against it
    dump.run(str(model), str(tmp_path / "r"), state=str(x / "state.pbs"), tokens=str(seqs))
    assert (tmp_path / "r" / "restored.pbs").read_bytes() == (x / "state.pbs").read_bytes()
    reads = [json.loads(line) for line in (tmp_path / "r" / "reads.jsonl").read_text().split("\n") if line]
    assert len(reads) == 6 + 2 and all(len(r["loo"]) == len(r["read"]) for r in reads)
    s, _ = read_pbs(x / "state.pbs")
    assert len(s.live) <= 16 and len(s.reserve) <= 8
    # the forcing file of P5 lists the reference's events inside the band
    n = dump.forcing(str(x / "events.jsonl"), str(model), str(tmp_path / "f.jsonl"), band=np.inf)
    assert n == sum(e["min_margin"] is not None for e in map(json.loads, (x / "events.jsonl").read_text().split("\n")[:-1]))
