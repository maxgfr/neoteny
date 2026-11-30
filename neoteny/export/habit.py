"""Habit files (SPEC §8.2, docs/GGUF.md §3, Amendment 1).

- ``habit-NNNN.gguf``: GGUF v3, ``general.architecture = poucet-habit``, the keys of
  docs/GGUF.md §3.1 in canonical order, tensors ``habit.blk.{i}.{t}.A`` [r, in] and ``.B``
  [out, r] in F16 (blocks ascending, targets in the order of §3.2, A before B), or with full-block
  capacity ``habit.blk.{i}.{t}.weight`` (the replacement matrix W + ΔW) in Q8_0.
- A PEFT LoRA adapter (``adapter_config.json`` + ``adapter_model.safetensors``) on the HF llama
  export of `neoteny.export.hf`, loadable by ``peft.PeftModel.from_pretrained``.

The container is written by `neoteny.export.gguf` (docs/GGUF.md §1), the writer of the base files
that gate X0 holds byte-identical to the engine's.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from neoteny.export.gguf import (GGUF, T_F16, T_F32, T_Q8_0, U64, Tensor, array, boolean, decode, encode, f32, parse,
                                 string, u32, write)
from neoteny.habit import FULL_TARGETS, LORA_TARGETS, PEFT_NAMES, Habit

GGML_F32, GGML_F16, GGML_Q8_0 = T_F32, T_F16, T_Q8_0


def read_gguf(path: str | Path) -> tuple[dict, dict[str, tuple[int, list[int], bytes]]]:
    """(key-values as Python values, {name: (type, PyTorch shape, bytes)}) of a GGUF file."""
    g = parse(Path(path).read_bytes())
    return {k: v.py() for k, v in g.kvs.items()}, {t.name: (t.type, list(t.shape), t.data) for t in g.tensors}


def decode_tensor(typ: int, shape: list[int], data: bytes) -> np.ndarray:
    return decode(typ, data, int(np.prod(shape))).reshape(shape)


# ----------------------------------------------------------------- habit GGUF


def habit_tensors(habit: Habit) -> list[Tensor]:
    """docs/GGUF.md §3.2: blocks ascending, targets in the listed order, A before B (F16), or the
    replacement matrices W + ΔW of full blocks (Q8_0)."""
    out = []

    def t(name: str, a: np.ndarray, typ: int) -> Tensor:
        return Tensor(name, tuple(reversed(a.shape)), typ, encode(typ, a))

    for i in habit.blocks:
        for tg in FULL_TARGETS if habit.kind == "full" else LORA_TARGETS:
            k = habit.key(i, tg)
            if habit.kind == "lora":
                out.append(t(f"habit.blk.{i}.{tg}.A", habit.A[k].detach().float().cpu().numpy(), T_F16))
                out.append(t(f"habit.blk.{i}.{tg}.B", habit.B[k].detach().float().cpu().numpy(), T_F16))
            else:
                W = (habit.base_weight(i, tg) + habit.D[k]).detach().float().cpu().numpy()
                out.append(t(f"habit.blk.{i}.{tg}.weight", W, T_Q8_0))
    return out


def write_habit_gguf(path: str | Path, habit: Habit, base_sha256: str, night: int, committed: bool, scale: float,
                     folded_ids, released_ids, prereg_sha256: str) -> Path:
    """A habit file with the keys of docs/GGUF.md §3.1 in canonical order. Full-block capacity
    writes rank 0 and alpha 0 (the file carries matrices, not factors)."""
    kvs = {
        "general.architecture": string("poucet-habit"),
        "poucet.habit.base_sha256": string(base_sha256),
        "poucet.habit.night": u32(night),
        "poucet.habit.rank": u32(habit.rank),
        "poucet.habit.alpha": f32(habit.alpha if habit.kind == "lora" else 0.0),
        "poucet.habit.committed": boolean(committed),
        "poucet.habit.scale": f32(scale),
        "poucet.habit.folded_ids": array(U64, sorted(int(x) for x in folded_ids)),
        "poucet.habit.released_ids": array(U64, sorted(int(x) for x in released_ids)),
        "poucet.habit.prereg_sha256": string(prereg_sha256),
    }
    Path(path).write_bytes(write(GGUF(kvs, habit_tensors(habit))))
    return Path(path)


@torch.no_grad()
def load_habit_gguf(path: str | Path, habit: Habit) -> dict:
    """Load a habit file into `habit` (F16 factors, or the Q8_0 replacement matrices as ΔW against
    the attached base). Returns the key-values."""
    kvs, ts = read_gguf(path)
    assert kvs["general.architecture"] == "poucet-habit"
    for i in habit.blocks:
        for t in habit.targets:
            k = habit.key(i, t)
            if habit.kind == "lora":
                habit.A[k].copy_(torch.from_numpy(decode_tensor(*ts[f"habit.blk.{i}.{t}.A"])))
                habit.B[k].copy_(torch.from_numpy(decode_tensor(*ts[f"habit.blk.{i}.{t}.B"])))
            else:
                W = torch.from_numpy(decode_tensor(*ts[f"habit.blk.{i}.{t}.weight"]))
                habit.D[k].copy_(W.to(habit.D[k].device) - habit.base_weight(i, t).float())
    return kvs


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------- PEFT


def export_peft(habit: Habit, out_dir: str | Path, base_model_path: str = "") -> Path:
    """A PEFT LoRA on the HF llama export (`neoteny.export.hf.export_hf`): target modules
    gate_proj, up_proj, down_proj on layers_to_transform = the habit blocks, r and lora_alpha of
    the habit, names base_model.model.model.layers.{i}.mlp.{t}_proj.lora_{A,B}.weight."""
    if habit.kind != "lora":
        raise ValueError("a PEFT adapter exists for the LoRA capacities only; full blocks ship as matrices")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for i in habit.blocks:
        for t in LORA_TARGETS:
            k = habit.key(i, t)
            pre = f"base_model.model.model.layers.{i}.{PEFT_NAMES[t]}"
            tensors[f"{pre}.lora_A.weight"] = habit.A[k].detach().float().cpu().contiguous()
            tensors[f"{pre}.lora_B.weight"] = habit.B[k].detach().float().cpu().contiguous()
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_path,
        "r": habit.rank,
        "lora_alpha": habit.alpha,
        "lora_dropout": 0.0,
        "target_modules": ["gate_proj", "up_proj", "down_proj"],
        "layers_to_transform": list(habit.blocks),
        "layers_pattern": "layers",
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
        "modules_to_save": None,
        "inference_mode": True,
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out
