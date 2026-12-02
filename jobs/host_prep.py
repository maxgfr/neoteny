# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
#   "transformers>=4.45",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "45m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""The host data directory of a pretrained host (issue #39, exploratory, outside prereg-v1;
neoteny.host, docs/HOST.md), and two checks before any training:

1. the host data directory: the host's tokenizer.json and neoteny's human text in the host's
   tokens (`neoteny.host.write_host_data`);
2. the host in `neoteny.model.Poucet` gives the logits and `hidden_states[n_reader]` of
   `transformers`' LlamaForCausalLM on the same checkpoint (float32, CPU), and the tokenizer gives
   the ids of `transformers`' tokenizer, on a few lines of the page.

    uv run scripts/launch.py jobs/host_prep.py --ref <commit> --mode image -- --host smollm2-135m --out /mnt/runs/host/smollm2-135m/data
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from neoteny.config import BOS
from neoteny.host import HOSTS, host_model, host_tokenizer, write_host_data
from neoteny.jobsutil import Timer, env_info, load_data, write_json

LINES = ["My sister Ines lives in Lyon.", "btw my next trip is to mombasa", "Where does Ines live?",
         "I am sure my owl is 32 now.", "Hi! I'm Poucet, a small model with a memory of pebbles."]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=sorted(HOSTS))
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-tokens", type=int, default=12_000_000)
    a = ap.parse_args()
    t = Timer()
    torch.set_grad_enabled(False)
    out = Path(a.out)
    rep: dict = {"env": env_info(), "args": vars(a)}
    if not (out / "host.json").exists():
        rep["data"] = write_host_data(load_data(a.data), a.host, out, train_tokens=a.train_tokens)
    else:
        rep["data"] = json.loads((out / "host.json").read_text())
    print("DATA", json.dumps(rep["data"]), t(), flush=True)

    tok = host_tokenizer(a.host)
    rep["newline"] = tok.encode("\n")
    rep["lines"] = {ln: [tok.tok.id_to_token(i) for i in tok.encode(ln + "\n")] for ln in LINES}
    print("TOKENS", json.dumps(rep["lines"], ensure_ascii=False), flush=True)

    try:
        import transformers  # noqa: F401
    except ImportError:  # image mode: the image's Python has torch, not transformers
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "transformers>=4.45"])
    from transformers import AutoModelForCausalLM, AutoTokenizer

    h = HOSTS[a.host]
    ref = AutoModelForCausalLM.from_pretrained(h.repo, revision=h.revision, torch_dtype=torch.float32).eval()
    rtok = AutoTokenizer.from_pretrained(h.repo, revision=h.revision)
    model = host_model(a.host).eval()
    R = model.cfg.n_reader
    checks = []
    for ln in LINES:
        ids = tok.encode(ln + "\n")
        rid = rtok(ln + "\n", add_special_tokens=False)["input_ids"]
        x = torch.tensor([[BOS] + ids])
        o = model(x)
        r = ref(x, output_hidden_states=True)
        checks.append({"line": ln, "ids_equal": ids == rid, "max_abs_logit": float((o["logits"] - r.logits).abs().max()),
                       "max_abs_hidden": float((o["h_reader"] - r.hidden_states[R]).abs().max()),
                       "argmax_equal": bool((o["logits"].argmax(-1) == r.logits.argmax(-1)).all())})
    rep["parity"] = checks
    rep["pass"] = all(c["ids_equal"] and c["argmax_equal"] and c["max_abs_logit"] < 1e-3 for c in checks)
    rep["seconds"] = t()
    write_json(out / "prep.json", rep)
    print("PARITY", json.dumps(checks), "pass", rep["pass"], flush=True)


if __name__ == "__main__":
    main()
