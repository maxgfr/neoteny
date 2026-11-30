"""Habit files (SPEC §8.2, docs/GGUF.md §3, Amendment 1).

- ``habit-NNNN.gguf``: GGUF v3, ``general.architecture = poucet-habit``, the keys of
  docs/GGUF.md §3.1 in canonical order, tensors ``habit.blk.{i}.{t}.A`` [r, in] and ``.B``
  [out, r] in F16 (blocks ascending, targets in the order of §3.2, A before B), or with full-block
  capacity ``habit.blk.{i}.{t}.weight`` (the replacement matrix W + ΔW) in Q8_0.
- A PEFT LoRA adapter (``adapter_config.json`` + ``adapter_model.safetensors``) on the HF llama
  export of `neoteny.export.hf`, loadable by ``peft.PeftModel.from_pretrained``.

The container is written here byte by byte (docs/GGUF.md §1: alignment 32, no
``general.alignment`` key, PyTorch [rows, cols] stored as dims [cols, rows]), so the night does
not depend on the base exporter.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from neoteny.habit import FULL_TARGETS, LORA_TARGETS, PEFT_NAMES, Habit

GGUF_MAGIC = 0x46554747
ALIGN = 32
T_U32, T_F32, T_BOOL, T_STRING, T_ARRAY, T_U64 = 4, 6, 7, 8, 9, 10
GGML_F32, GGML_F16, GGML_Q8_0 = 0, 1, 8


def _pad(n: int) -> int:
    return (ALIGN - n % ALIGN) % ALIGN


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, typ: int, value) -> bytes:
    out = _str(key) + struct.pack("<I", typ)
    if typ == T_U32:
        out += struct.pack("<I", int(value))
    elif typ == T_F32:
        out += struct.pack("<f", float(value))
    elif typ == T_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif typ == T_STRING:
        out += _str(value)
    elif typ == T_ARRAY:  # u64 arrays only
        vals = list(value)
        out += struct.pack("<IQ", T_U64, len(vals)) + b"".join(struct.pack("<Q", int(v)) for v in vals)
    else:
        raise ValueError(typ)
    return out


def q8_0(x: np.ndarray) -> bytes:
    """llama.cpp Q8_0 blocks of 32: f16 scale d = max|x| / 127, then 32 int8 round(x / d), rounded
    half away from zero (as gguf-py)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    d = np.abs(x).max(axis=1, keepdims=True) / np.float32(127)
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, np.float32(0), np.float32(1) / d)
    q = np.trunc(x * inv + np.copysign(np.float32(0.5), x * inv)).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def write_gguf(path: str | Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, np.ndarray, int]]) -> None:
    """GGUF v3 with the given key-values and tensors (name, PyTorch-shaped array, ggml type)."""
    head = struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(kvs))
    body = b"".join(_kv(k, t, v) for k, t, v in kvs)
    infos, datas, off = b"", [], 0
    for name, arr, typ in tensors:
        arr = np.ascontiguousarray(arr)
        if typ == GGML_F16:
            data = arr.astype(np.float16).tobytes()
        elif typ == GGML_F32:
            data = arr.astype(np.float32).tobytes()
        elif typ == GGML_Q8_0:
            data = q8_0(arr)
        else:
            raise ValueError(typ)
        dims = list(reversed(arr.shape))
        infos += _str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", typ, off)
        datas.append(data + b"\0" * _pad(len(data)))
        off += len(data) + _pad(len(data))
    meta = head + body + infos
    Path(path).write_bytes(meta + b"\0" * _pad(len(meta)) + b"".join(datas))


def read_gguf(path: str | Path) -> tuple[dict, dict[str, tuple[int, list[int], bytes]]]:
    """Minimal reader for the types written above: (key-values, {name: (type, PyTorch shape, bytes)})."""
    buf = Path(path).read_bytes()
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, buf, pos)
        pos += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def string():
        nonlocal pos
        n = take("<Q")
        s = buf[pos : pos + n].decode("utf-8")
        pos += n
        return s

    magic, version, n_t, n_kv = take("<IIQQ")
    assert magic == GGUF_MAGIC and version == 3, (magic, version)
    kvs = {}
    for _ in range(n_kv):
        k = string()
        t = take("<I")
        if t == T_U32:
            kvs[k] = take("<I")
        elif t == T_F32:
            kvs[k] = take("<f")
        elif t == T_BOOL:
            kvs[k] = bool(take("<B"))
        elif t == T_STRING:
            kvs[k] = string()
        elif t == T_ARRAY:
            et, n = take("<IQ")
            assert et == T_U64
            kvs[k] = [take("<Q") for _ in range(n)]
        else:
            raise ValueError(t)
    infos = []
    for _ in range(n_t):
        name = string()
        nd = take("<I")
        dims = [take("<Q") for _ in range(nd)]
        typ, off = take("<IQ")
        infos.append((name, list(reversed(dims)), typ, off))
    start = pos + _pad(pos)
    out = {}
    for name, shape, typ, off in infos:
        n = int(np.prod(shape))
        nb = {GGML_F16: 2 * n, GGML_F32: 4 * n, GGML_Q8_0: n // 32 * 34}[typ]
        out[name] = (typ, shape, buf[start + off : start + off + nb])
    return kvs, out


def decode_tensor(typ: int, shape: list[int], data: bytes) -> np.ndarray:
    if typ == GGML_F16:
        return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
    if typ == GGML_F32:
        return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(shape)


# ----------------------------------------------------------------- habit GGUF


def habit_tensors(habit: Habit) -> list[tuple[str, np.ndarray, int]]:
    out = []
    for i in habit.blocks:
        for t in FULL_TARGETS if habit.kind == "full" else LORA_TARGETS:
            k = habit.key(i, t)
            if habit.kind == "lora":
                out.append((f"habit.blk.{i}.{t}.A", habit.A[k].detach().float().cpu().numpy(), GGML_F16))
                out.append((f"habit.blk.{i}.{t}.B", habit.B[k].detach().float().cpu().numpy(), GGML_F16))
            else:
                W = (habit.base_weight(i, t) + habit.D[k]).detach().float().cpu().numpy()
                out.append((f"habit.blk.{i}.{t}.weight", W, GGML_Q8_0))
    return out


def write_habit_gguf(path: str | Path, habit: Habit, base_sha256: str, night: int, committed: bool, scale: float,
                     folded_ids, released_ids, prereg_sha256: str) -> Path:
    kvs = [
        ("general.architecture", T_STRING, "poucet-habit"),
        ("poucet.habit.base_sha256", T_STRING, base_sha256),
        ("poucet.habit.night", T_U32, night),
        ("poucet.habit.rank", T_U32, habit.rank),
        ("poucet.habit.alpha", T_F32, habit.alpha if habit.kind == "lora" else 0.0),
        ("poucet.habit.committed", T_BOOL, committed),
        ("poucet.habit.scale", T_F32, scale),
        ("poucet.habit.folded_ids", T_ARRAY, sorted(int(x) for x in folded_ids)),
        ("poucet.habit.released_ids", T_ARRAY, sorted(int(x) for x in released_ids)),
        ("poucet.habit.prereg_sha256", T_STRING, prereg_sha256),
    ]
    write_gguf(path, kvs, habit_tensors(habit))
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
