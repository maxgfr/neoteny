# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "20m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Export the demo build of Poucet-30 (issue #24, exploratory, outside prereg-v1) for the page.

Inputs: the selected checkpoint of jobs/demo_gestate.py and the demo build's gates file (the
constants of jobs/thresholds.py derived on this build, with the τ_open chosen on dev). Outputs in
`--out`, as jobs/export_base.py for the canonical base:

- `poucet-30-demo.q8_0.gguf` (the build the page reads), `.f32.gguf`, `.f16.gguf`, with the
  demo build's day constants in their keys;
- the Hugging Face llama export of the Q8_0 file dequantised to fp32 (`config.json`,
  `generation_config.json`, `model.safetensors`, `tokenizer.json`, `port.safetensors`,
  `poucet_port.json`), checked to reload to the same logits;
- `export.json`: sizes, sha256, checks, and `day_constants` (what the page's manifest applies).

With `--repo` the folder is uploaded to that model repository (created public if missing) with
`--card` as README.md.

    uv run scripts/launch.py jobs/demo_export.py --ref <commit> -- --ckpt /mnt/runs/demo/seed0/ckpt_3000.pt \\
        --gates /mnt/runs/demo/gates.demo.yaml --out /mnt/runs/demo/export --repo maxgfr/poucet-demo --card /mnt/runs/demo/README.md
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from neoteny.config import load_gates
from neoteny.export.gguf import TokenizerData, canonical_base, export_gguf, load_gguf, values_from_gates
from neoteny.export.hf import export_hf, load_hf
from neoteny.jobsutil import env_info, load_model_ckpt, sha256_file, write_json
from neoteny.tokenizer import PoucetTokenizer

PAGE_NAMES = {"tau_open": "tauOpen", "tau_same": "tauSame", "epsilon": "epsilon", "jaccard_max": "jaccardMax",
              "write_percentile": "writePercentile", "returns_required": "returnsRequired", "relief_cap": "reliefCap",
              "conflict_enabled": "conflictEnabled", "mass_floor": "massFloor", "need_temperature": "needTemperature",
              "theta_memory": "thetaMemory", "theta_habit": "thetaHabit"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gates", required=True, help="the demo build's gates file")
    ap.add_argument("--tokenizer", default="/mnt/k0c/data-a3/tokenizer/tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="poucet-30-demo")
    ap.add_argument("--commit", default="")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--card", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    g = load_gates(a.gates)
    model, ck = load_model_ckpt(a.ckpt)
    tok = TokenizerData.from_tokenizer(PoucetTokenizer.from_file(a.tokenizer))
    values = {**values_from_gates(g), "neoteny.commit": a.commit, "neoteny.seed": 0, "neoteny.steps": int(ck.get("step") or 0)}
    q8 = out / f"{a.name}.q8_0.gguf"
    base = canonical_base(model, tok, "q8_0", values, path=q8)
    for quant in ("f32", "f16"):
        export_gguf(model, tok, out / f"{a.name}.{quant}.gguf", quant=quant, values=values)
    canon = base.model.eval()
    export_hf(canon, out, a.tokenizer, a.gates)
    back = load_hf(out).eval()
    x = torch.tensor([tok.tokenizer().encode(" my sister lives in Lagos.\n where does my sister live?")])
    checks = {"hf_reload_max_abs_logit_diff": float((canon(x)["logits"] - back(x)["logits"]).abs().max())}
    if checks["hf_reload_max_abs_logit_diff"] > 1e-5:
        raise SystemExit(f"HF export does not reload to the Q8_0 build: {checks['hf_reload_max_abs_logit_diff']}")
    f32 = load_gguf(out / f"{a.name}.f32.gguf").model.eval()
    checks["f32_gguf_vs_checkpoint_max_abs_logit_diff"] = float((f32(x)["logits"] - model(x)["logits"]).abs().max())
    checks["q8_0_vs_checkpoint_max_abs_logit_diff"] = float((canon(x)["logits"] - model(x)["logits"]).abs().max())
    shutil.copyfile(a.gates, out / "gates.demo.yaml")
    day = {PAGE_NAMES[k]: g.get(k) for k in PAGE_NAMES if g.get(k) is not None}
    manifest = {"env": env_info(), "exploratory": True, "prereg": "outside prereg-v1 (issue #24)", "checkpoint": str(a.ckpt),
                "checkpoint_step": ck.get("step"), "gates_sha256": g.sha256, "gguf_keys": values, "day_constants": day,
                "checks": checks,
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.iterdir())
                          if p.is_file() and p.suffix != ".tmp" and p.name not in ("export.json", "README.md")}}
    write_json(out / "export.json", manifest)
    print("EXPORT", json.dumps({k: v for k, v in manifest.items() if k not in ("gguf_keys", "env")}), flush=True)
    if a.repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(a.repo, repo_type="model", private=False, exist_ok=True)
        if a.card:
            shutil.copyfile(a.card, out / "README.md")
        info = api.upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(out),
                                 allow_patterns=["*.gguf", "*.json", "*.safetensors", "*.yaml", "README.md"],
                                 commit_message=f"Poucet-30 demo build (exploratory), step {ck.get('step')}")
        print("UPLOADED", a.repo, getattr(info, "oid", info), flush=True)


if __name__ == "__main__":
    main()
