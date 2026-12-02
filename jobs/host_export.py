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
"""Export the port trained on a pretrained host (issue #39, exploratory, outside prereg-v1;
docs/HOST.md). The host's weights are not changed, so only the port and its constants are written;
the backbone is the host's checkpoint at the pinned revision.

Outputs in `--out`:

- `port.safetensors` and `poucet_port.json` (neoteny.export.hf: the port's tensors and scalars,
  the reader depth, the gate constants and the Poucet configuration, `host` included);
- `gates.host.yaml`, the build's gates file;
- `export.json`: the host (repository, revision, licence), the checkpoint, the day constants under
  the page's names, the sizes of the weights as the page would download them (backbone in Q8_0,
  port in float16) and the sha256 of every file.

With `--repo` the folder is uploaded to that model repository (`--path-in-repo` for a folder of
it), with `--card` as README.md.

    uv run scripts/launch.py jobs/host_export.py --ref <commit> --mode image -- --ckpt /mnt/runs/host-smol/seed0/ckpt_2400.pt \\
        --gates /mnt/runs/host/gates.host.yaml --out /mnt/runs/host/export --repo maxgfr/poucet --path-in-repo exploratory/host-smollm2 \\
        --card /mnt/runs/host/README.md
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from neoteny.config import load_gates
from neoteny.export.gguf import T_F16, T_F32, T_Q8_0, byte_size
from neoteny.export.hf import PORT_FORMAT, port_manifest, port_state
from neoteny.host import HOSTS
from neoteny.jobsutil import env_info, load_model_ckpt, sha256_file, write_json

PAGE_NAMES = {"tau_open": "tauOpen", "tau_same": "tauSame", "epsilon": "epsilon", "jaccard_max": "jaccardMax",
              "write_percentile": "writePercentile", "returns_required": "returnsRequired", "relief_cap": "reliefCap",
              "conflict_enabled": "conflictEnabled", "mass_floor": "massFloor", "need_temperature": "needTemperature",
              "theta_memory": "thetaMemory", "theta_habit": "thetaHabit"}


def page_bytes(model) -> dict:
    """Bytes of the weights as the page downloads them: backbone matrices in Q8_0, norms float32
    (webslm's Q8_0 export), the port's matrices float16 and its vectors float32."""
    bb = sum(byte_size(T_Q8_0 if p.dim() == 2 else T_F32, p.numel()) for p in model.backbone.parameters())
    port = sum(byte_size(T_F16 if p.dim() == 2 else T_F32, p.numel()) for p in model.port.parameters())
    return {"backbone_q8_0": bb, "port": port, "total": bb + port,
            "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
            "port_parameters": sum(p.numel() for p in model.port.parameters())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="smollm2-135m", choices=sorted(HOSTS))
    ap.add_argument("--commit", default="")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--path-in-repo", default=None)
    ap.add_argument("--card", default=None)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, ck = load_model_ckpt(a.ckpt)
    h = HOSTS[a.host]
    if model.cfg.host != f"{h.repo}@{h.revision}":
        raise SystemExit(f"{a.ckpt} is a port on {model.cfg.host!r}, not on {h.repo}@{h.revision}")
    save_file(port_state(model), str(out / "port.safetensors"), metadata={"format": PORT_FORMAT})
    (out / "poucet_port.json").write_text(json.dumps(port_manifest(model, a.gates), indent=2) + "\n")
    shutil.copyfile(a.gates, out / "gates.host.yaml")
    g = load_gates(a.gates)
    rep = {"env": env_info(), "exploratory": True, "prereg": "outside prereg-v1 (issue #39)",
           "host": {"repo": h.repo, "revision": h.revision, "licence": h.licence, "reader_layers": model.cfg.n_reader,
                    "frozen": True},
           "checkpoint": str(a.ckpt), "checkpoint_step": ck.get("step"), "neoteny_commit": a.commit,
           "gates_sha256": g.sha256, "day_constants": {PAGE_NAMES[k]: g.get(k) for k in PAGE_NAMES if g.get(k) is not None},
           "page_bytes": page_bytes(model),
           "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.iterdir())
                     if p.is_file() and p.suffix != ".tmp" and p.name not in ("export.json", "README.md")}}
    write_json(out / "export.json", rep)
    print("EXPORT", json.dumps({k: v for k, v in rep.items() if k != "env"}), flush=True)
    if a.repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(a.repo, repo_type="model", private=False, exist_ok=True)
        if a.card:
            shutil.copyfile(a.card, out / "README.md")
        info = api.upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(out), path_in_repo=a.path_in_repo,
                                 allow_patterns=["*.json", "*.safetensors", "*.yaml", "README.md"],
                                 commit_message=f"Port on {h.repo} (exploratory, issue #39), step {ck.get('step')}")
        print("UPLOADED", a.repo, a.path_in_repo, getattr(info, "oid", info), flush=True)


if __name__ == "__main__":
    main()
