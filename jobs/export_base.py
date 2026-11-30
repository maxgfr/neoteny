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
"""Export the canonical base of a gestation for publication (SPEC §8.1, Amendment 1).

Inputs: the final gestation checkpoint and the canonical base `base.q8_0.gguf` that
`jobs/eval_g0.py` wrote next to it (the file every step after gestation reads). Outputs in `--out`:

- `poucet-30.q8_0.gguf`: the canonical base, byte for byte (checked: re-exporting the checkpoint
  at Q8_0 with the same keys gives the same bytes);
- `poucet-30.f32.gguf`, `poucet-30.f16.gguf`: the checkpoint at F32 (strict parity reference) and
  F16 (the risk-11 fallback), with the same keys;
- the Hugging Face llama export of the canonical base (the Q8_0 file dequantised to fp32):
  `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`,
  `port.safetensors`, `poucet_port.json` (checked: reloaded, it gives the canonical base's logits);
- `export.json`: sha256 and size of every file, and the checks.

With `--repo` and `--card`, the folder is uploaded to that model repository with the card as its
README.md (the job's HF_TOKEN must be allowed to write to it).

    uv run scripts/launch.py jobs/export_base.py --ref <commit> -- --ckpt /mnt/runs/g0/seed0/ckpt_6000.pt \\
        --base /mnt/runs/g0/seed0/base.q8_0.gguf --out /mnt/runs/g0/seed0/export --repo maxgfr/poucet --card /mnt/runs/g0/seed0/README.md
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from neoteny.export.gguf import TokenizerData, export_gguf, load_gguf
from neoteny.export.hf import export_hf, load_hf
from neoteny.jobsutil import env_info, load_model_ckpt, sha256_file, write_json
from neoteny.tokenizer import PoucetTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True, help="base.q8_0.gguf written by jobs/eval_g0.py")
    ap.add_argument("--tokenizer", default="/mnt/k0c/data-a3/tokenizer/tokenizer.json")
    ap.add_argument("--gates", default=None, help="gates file named in poucet_port.json (default: prereg/gates.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="poucet-30")
    ap.add_argument("--repo", default=None, help="model repository to upload the folder to")
    ap.add_argument("--card", default=None, help="model card, uploaded as README.md")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    model, ck = load_model_ckpt(a.ckpt)
    base = load_gguf(Path(a.base))
    tok = TokenizerData.from_tokenizer(PoucetTokenizer.from_file(a.tokenizer))
    checks = {}

    # the canonical base is the checkpoint at Q8_0 with these keys
    again = export_gguf(model, tok, quant="q8_0", values=base.values)
    checks["q8_0_reexport_identical"] = again == Path(a.base).read_bytes()
    if not checks["q8_0_reexport_identical"]:
        raise SystemExit("re-exporting the checkpoint at Q8_0 does not give the canonical base's bytes")
    shutil.copyfile(a.base, out / f"{a.name}.q8_0.gguf")
    for quant in ("f32", "f16"):
        export_gguf(model, tok, out / f"{a.name}.{quant}.gguf", quant=quant, values=base.values)

    # Hugging Face export of the canonical base (what every later step reads)
    canon = base.model.eval()
    export_hf(canon, out, a.tokenizer, a.gates)
    back = load_hf(out).eval()
    x = torch.tensor([tok.tokenizer().encode(" The flag of Delzade is red.\n What colour is the flag of Delzade?")])
    l0, l1 = canon(x)["logits"], back(x)["logits"]
    checks["hf_reload_max_abs_logit_diff"] = float((l0 - l1).abs().max())
    if checks["hf_reload_max_abs_logit_diff"] > 1e-5:
        raise SystemExit(f"HF export does not reload to the canonical base: {checks['hf_reload_max_abs_logit_diff']}")
    f32 = load_gguf(out / f"{a.name}.f32.gguf").model.eval()
    checks["f32_gguf_vs_checkpoint_max_abs_logit_diff"] = float((f32(x)["logits"] - model(x)["logits"]).abs().max())
    checks["q8_0_vs_checkpoint_max_abs_logit_diff"] = float((l0 - model(x)["logits"]).abs().max())

    manifest = {"env": env_info(), "checkpoint": str(a.ckpt), "checkpoint_step": ck.get("step"), "gguf_keys": base.values,
                "checks": checks,
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.iterdir())
                          if p.is_file() and p.suffix != ".tmp" and p.name not in ("export.json", "README.md")}}
    write_json(out / "export.json", manifest)
    print("EXPORT", json.dumps({k: v for k, v in manifest.items() if k not in ("gguf_keys", "env")}), flush=True)

    if a.repo:
        from huggingface_hub import HfApi

        if a.card:
            shutil.copyfile(a.card, out / "README.md")
        info = HfApi().upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(out),
                                     allow_patterns=["*.gguf", "*.json", "*.safetensors", "README.md"],
                                     commit_message=f"Poucet-30 canonical base (step {ck.get('step')})")
        print("UPLOADED", a.repo, getattr(info, "oid", info), flush=True)


if __name__ == "__main__":
    main()
