"""GGUF files of Poucet (SPEC §8.1, docs/GGUF.md): read and write, byte for byte like the engine.

The container is written with numpy and `struct` rather than the `gguf` package named in SPEC §8:
the bytes are what gate X0 checks, and a hand-written writer pins every one of them (key order,
value types, packed offsets, padding, Q8_0 rounding) independently of the package's version. The
layout is the one of `crates/poucet-gguf` used with `GgufWriter::without_alignment_key()`, which
is also what `gguf.GGUFWriter` writes for the default alignment:

    u32 "GGUF" | u32 3 | u64 n_tensors | u64 n_kv | kv... | tensor infos... | pad to 32 | data
    (each tensor padded with zeros to a multiple of 32; no `general.alignment` key)

Base files (`export_gguf`, `load_gguf`) carry the 57 keys of docs/GGUF.md §2.1 in that order and
the tensors of §2.3 in that order. `load_gguf` dequantises every tensor to float32 and returns a
PyTorch `Poucet`: this is the canonical base rule of SPEC §8.1 (after gestation every later step
uses the Q8_0 file dequantised to fp32, so what is evaluated is what ships); `canonical_base` does
the export and the reload in one call.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from neoteny.config import DayConstants, ModelConfig
from neoteny.model import Poucet
from neoteny.tokenizer import PRE_TOKENIZER_NAME, PoucetTokenizer, tokenizer_from_vocab

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
ALIGNMENT = 32
FORMAT_VERSION = 1

# value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
_SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<B",
           U64: "<Q", I64: "<q", F64: "<d"}

# tensor types
T_F32, T_F16, T_Q4_0, T_Q8_0, T_BF16 = 0, 1, 2, 8, 30
TYPE_NAMES = {"f32": T_F32, "f16": T_F16, "q4_0": T_Q4_0, "q8_0": T_Q8_0, "bf16": T_BF16}
QK = 32  # values per Q8_0 / Q4_0 block
_BLOCK_BYTES = {T_Q8_0: 2 + QK, T_Q4_0: 2 + QK // 2}

TOKEN_NORMAL, TOKEN_CONTROL, TOKEN_USER_DEFINED = 1, 3, 4


# ----------------------------------------------------------------------------- values


@dataclass(frozen=True)
class Value:
    """A typed metadata value. For arrays `elem` is the element type and `value` a list."""

    type: int
    value: Any
    elem: int | None = None

    def py(self) -> Any:
        if self.type == ARRAY:
            return list(self.value)
        if self.type == BOOL:
            return bool(self.value)
        return self.value


def u32(x: int) -> Value:
    return Value(U32, int(x))


def f32(x: float) -> Value:
    return Value(F32, float(np.float32(x)))


def string(s: str) -> Value:
    return Value(STRING, str(s))


def boolean(b: bool) -> Value:
    return Value(BOOL, bool(b))


def array(elem: int, items: Iterable) -> Value:
    return Value(ARRAY, list(items), elem)


@dataclass
class Tensor:
    name: str
    dims: tuple[int, ...]  # ggml order: dims[0] is the innermost (column) dimension
    type: int
    data: bytes

    @property
    def shape(self) -> tuple[int, ...]:
        """The PyTorch shape (reversed dims)."""
        return tuple(reversed(self.dims))

    def to_numpy(self) -> np.ndarray:
        return decode(self.type, self.data, int(np.prod(self.dims))).reshape(self.shape)


@dataclass
class GGUF:
    kvs: dict[str, Value] = field(default_factory=dict)  # insertion order is file order
    tensors: list[Tensor] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        v = self.kvs.get(key)
        return default if v is None else v.py()

    def tensor(self, name: str) -> Tensor:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(f"tensor {name} not in the file")


# ----------------------------------------------------------------------------- encodings


def f16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> binary16, round to nearest even (numpy's conversion, as the engine's)."""
    return np.asarray(x, dtype=np.float32).astype(np.float16)


def _round_half_away(x: np.ndarray) -> np.ndarray:
    """roundf: halves away from zero, exactly (no `floor(|x| + 0.5)` double rounding)."""
    t = np.trunc(x)
    frac = np.abs(x - t)  # exact for |x| < 2^23
    return t + np.where(frac >= np.float32(0.5), np.sign(x), np.float32(0.0)).astype(np.float32)


def quantize_q8_0(x: np.ndarray) -> bytes:
    """ggml `quantize_row_q8_0_ref`: per block of 32, d = max|x| / 127, q = round(x / d) computed as
    roundf(x * (1/d)) in float32, stored as f16 d then 32 int8."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, QK)
    amax = np.max(np.abs(x), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    q = np.clip(_round_half_away((x * idv[:, None]).astype(np.float32)), -128, 127).astype(np.int8)
    out = np.empty((x.shape[0], 2 + QK), dtype=np.uint8)
    out[:, :2] = f16_bits(d).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(x: np.ndarray) -> bytes:
    """ggml `quantize_row_q4_0_ref`: d = (first value of largest magnitude) / -8,
    q = min(15, trunc(x / d + 8.5)); byte j holds element j (low nibble) and j + 16 (high)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, QK)
    idx = np.argmax(np.abs(x), axis=1)  # first index of the largest magnitude
    mx = x[np.arange(x.shape[0]), idx]
    d = (mx / np.float32(-8.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    v = ((x * idv[:, None]).astype(np.float32) + np.float32(8.5)).astype(np.float32)
    q = np.minimum(np.clip(np.trunc(v), -128, 127), 15).astype(np.uint8)
    out = np.empty((x.shape[0], 2 + QK // 2), dtype=np.uint8)
    out[:, :2] = f16_bits(d).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[:, : QK // 2] | (q[:, QK // 2 :] << 4)
    return out.tobytes()


def encode(ttype: int, values: np.ndarray) -> bytes:
    v = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if ttype == T_F32:
        return v.astype("<f4").tobytes()
    if ttype == T_F16:
        return f16_bits(v).astype("<f2").tobytes()
    if ttype == T_BF16:
        bits = v.view(np.uint32).astype(np.uint64)
        lsb = (bits >> 16) & 1
        out = ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)
        nan = np.isnan(v)
        out[nan] = ((v.view(np.uint32)[nan] >> 16).astype(np.uint16)) | 0x40
        return out.astype("<u2").tobytes()
    if ttype == T_Q8_0:
        return quantize_q8_0(v)
    if ttype == T_Q4_0:
        return quantize_q4_0(v)
    raise ValueError(f"cannot encode tensor type {ttype}")


def decode(ttype: int, data: bytes, n: int) -> np.ndarray:
    """Raw tensor bytes -> float32 values, exactly as the engine dequantises them at load."""
    buf = np.frombuffer(data, dtype=np.uint8)
    if ttype == T_F32:
        return np.frombuffer(data, dtype="<f4").astype(np.float32)[:n].copy()
    if ttype == T_F16:
        return np.frombuffer(data, dtype="<f2").astype(np.float32)[:n]
    if ttype == T_BF16:
        return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)[:n].copy()
    if ttype in (T_Q8_0, T_Q4_0):
        blocks = buf.reshape(-1, _BLOCK_BYTES[ttype])
        d = blocks[:, :2].copy().view("<f2").astype(np.float32)[:, 0]
        if ttype == T_Q8_0:
            q = blocks[:, 2:].view(np.int8).astype(np.float32)
        else:
            lo = (blocks[:, 2:] & 0x0F).astype(np.int8) - 8
            hi = (blocks[:, 2:] >> 4).astype(np.int8) - 8
            q = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (q * d[:, None]).astype(np.float32).reshape(-1)[:n]
    raise ValueError(f"cannot decode tensor type {ttype}")


def byte_size(ttype: int, n: int) -> int:
    if ttype in _BLOCK_BYTES:
        if n % QK:
            raise ValueError(f"{n} values is not a multiple of the block size {QK}")
        return n // QK * _BLOCK_BYTES[ttype]
    return n * {T_F32: 4, T_F16: 2, T_BF16: 2}[ttype]


# ----------------------------------------------------------------------------- container


def _put_str(out: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    out += struct.pack("<Q", len(b)) + b


def _put_value(out: bytearray, vtype: int, v: Any, elem: int | None = None) -> None:
    if vtype == STRING:
        _put_str(out, v)
    elif vtype == ARRAY:
        # an empty array is written with element type u8, as poucet-gguf does
        et = U8 if (elem is None or not v) else elem
        out += struct.pack("<IQ", et, len(v))
        for item in v:
            _put_value(out, et, item)
    elif vtype == BOOL:
        out += struct.pack("<B", 1 if v else 0)
    else:
        out += struct.pack(_SCALAR[vtype], v)


def write(g: GGUF) -> bytes:
    """Serialise keys then tensors in the given order (packed, alignment 32, no alignment key)."""
    head = bytearray()
    head += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(g.tensors), len(g.kvs))
    for k, v in g.kvs.items():
        _put_str(head, k)
        head += struct.pack("<I", v.type)
        _put_value(head, v.type, v.value, v.elem)
    offset = 0
    names = set()
    for t in g.tensors:
        if t.name in names:
            raise ValueError(f"duplicate tensor {t.name}")
        names.add(t.name)
        n = int(np.prod(t.dims))
        if byte_size(t.type, n) != len(t.data):
            raise ValueError(f"tensor {t.name}: {len(t.data)} bytes for {t.dims} of type {t.type}")
        _put_str(head, t.name)
        head += struct.pack("<I", len(t.dims)) + b"".join(struct.pack("<Q", d) for d in t.dims)
        head += struct.pack("<IQ", t.type, offset)
        offset += -(-len(t.data) // ALIGNMENT) * ALIGNMENT
    head += b"\0" * (-len(head) % ALIGNMENT)
    body = bytearray()
    for t in g.tensors:
        body += t.data + b"\0" * (-len(t.data) % ALIGNMENT)
    return bytes(head + body)


class _Reader:
    def __init__(self, b: bytes) -> None:
        self.b, self.pos = b, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.b):
            raise ValueError("GGUF: unexpected end of data")
        s = self.b[self.pos : self.pos + n]
        self.pos += n
        return s

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.unpack("<Q")).decode("utf-8")

    def value(self, vtype: int) -> tuple[Any, int | None]:
        if vtype == STRING:
            return self.string(), None
        if vtype == ARRAY:
            et, n = self.unpack("<I"), self.unpack("<Q")
            if et in _SCALAR and et != BOOL:
                fmt = _SCALAR[et]
                size = struct.calcsize(fmt)
                vals = list(struct.unpack("<" + fmt[1] * n, self.take(size * n))) if n else []
                return vals, et
            return [self.value(et)[0] for _ in range(n)], et
        if vtype == BOOL:
            return bool(self.unpack("<B")), None
        return self.unpack(_SCALAR[vtype]), None


def parse(data: bytes) -> GGUF:
    r = _Reader(data)
    if r.unpack("<I") != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version = r.unpack("<I")
    if version != GGUF_VERSION:
        raise ValueError(f"GGUF version {version} is not supported")
    n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
    g = GGUF()
    for _ in range(n_kv):
        k = r.string()
        vt = r.unpack("<I")
        v, et = r.value(vt)
        g.kvs[k] = Value(vt, v, et)
    align = int(g.get("general.alignment", ALIGNMENT))
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.unpack("<I")
        dims = tuple(r.unpack("<Q") for _ in range(nd))
        infos.append((name, dims, r.unpack("<I"), r.unpack("<Q")))
    start = -(-r.pos // align) * align
    for name, dims, tt, off in infos:
        n = byte_size(tt, int(np.prod(dims)))
        a = start + off
        if a + n > len(data):
            raise ValueError(f"tensor {name} runs past the end of the file")
        g.tensors.append(Tensor(name, dims, tt, bytes(data[a : a + n])))
    return g


# ----------------------------------------------------------------------------- tokenizer keys


@dataclass
class TokenizerData:
    """`tokenizer.ggml.*` of a base file: byte-level token strings, merges `"left right"` in rank
    order, token types (1 normal, 3 control, 4 user-defined)."""

    tokens: list[str]
    merges: list[str]
    types: list[int]
    bos: int = 0
    eos: int = 1
    pad: int = 2

    @classmethod
    def from_tokenizer(cls, tok) -> "TokenizerData":
        """From a `tokenizers.Tokenizer` (or a PoucetTokenizer) trained by neoteny.tokenizer."""
        t = getattr(tok, "tok", tok)
        js = json.loads(t.to_str())
        vocab = js["model"]["vocab"]
        tokens = [""] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        types = [TOKEN_NORMAL] * len(tokens)
        for a in js.get("added_tokens", []):
            if a["id"] >= len(tokens):
                raise ValueError(f"added token {a['content']!r} is outside the BPE vocabulary")
            tokens[a["id"]] = a["content"]
            types[a["id"]] = TOKEN_CONTROL if a.get("special") else TOKEN_USER_DEFINED
        merges = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in js["model"]["merges"]]
        return cls(tokens, merges, types)

    def tokenizer(self) -> PoucetTokenizer:
        """The Hugging Face tokenizer of these keys, with the pipeline of neoteny.tokenizer."""
        return PoucetTokenizer(tokenizer_from_vocab(self.tokens, self.merges, self.types))


# ----------------------------------------------------------------------------- base file


# docs/GGUF.md §2.1, keys 26-45 and 54-57 (the ones a caller may set), with their types and the
# engine's defaults
_GATE_KEYS: list[tuple[str, int, Any]] = [
    ("poucet.gate.tau_open", F32, 0.5),
    ("poucet.gate.tau_same", F32, 0.95),
    ("poucet.gate.epsilon", F32, 0.05),
    ("poucet.gate.jaccard_max", F32, 0.5),
    ("poucet.gate.write_percentile", F32, 0.5),
    ("poucet.gate.returns_required", U32, 2),
    ("poucet.gate.relief_cap", F32, 10.0),
    ("poucet.gate.mass_floor", F32, 0.05),
    ("poucet.gate.conflict_enabled", BOOL, True),
    ("poucet.store.live_cap", U32, 2048),
    ("poucet.store.reserve_cap", U32, 8192),
    ("poucet.store.ring_size", U32, 512),
    ("poucet.need.temperature", F32, 1.0),
    ("poucet.need.theta_memory", F32, 0.5),
    ("poucet.need.theta_habit", F32, 0.5),
    ("poucet.parent.credit", F32, 0.5),
    ("poucet.parent.expiry_days", U32, 7),
]
_HABIT_KEYS: list[tuple[str, int, Any]] = [
    ("poucet.habit.targets", ARRAY, ["mlp.gate", "mlp.up", "mlp.down"]),
    ("poucet.habit.rank", U32, 16),
    ("poucet.habit.alpha", F32, 16.0),
]
_META_KEYS: list[tuple[str, int, Any]] = [
    ("general.name", STRING, "poucet"),
    ("general.version", STRING, ""),
    ("general.license", STRING, "Apache-2.0"),
    ("neoteny.prereg_sha256", STRING, ""),
    ("neoteny.commit", STRING, ""),
    ("neoteny.seed", U32, 0),
    ("neoteny.steps", U32, 0),
]
SETTABLE = {k: (t, d) for k, t, d in _GATE_KEYS + _HABIT_KEYS + _META_KEYS}

# names of gates.yaml constants for the keys above (prereg/gates.yaml, SPEC §2.9)
GATES_YAML_NAMES = {
    "poucet.gate.tau_open": "tau_open",
    "poucet.gate.tau_same": "tau_same",
    "poucet.gate.epsilon": "epsilon",
    "poucet.gate.jaccard_max": "jaccard_max",
    "poucet.gate.write_percentile": "write_percentile",
    "poucet.gate.returns_required": "returns_required",
    "poucet.gate.relief_cap": "relief_cap",
    "poucet.gate.mass_floor": "mass_floor",
    "poucet.gate.conflict_enabled": "conflict_enabled",
    "poucet.store.live_cap": "live_cap_browser",
    "poucet.store.reserve_cap": "reserve_cap_browser",
    "poucet.store.ring_size": "ring_size",
    "poucet.need.temperature": "need_temperature",
    "poucet.need.theta_memory": "theta_memory",
    "poucet.need.theta_habit": "theta_habit",
    "poucet.parent.credit": "parent_credit",
    "poucet.parent.expiry_days": "parent_expiry_days",
}


def values_from_gates(gates) -> dict[str, Any]:
    """Key values from a loaded prereg/gates.yaml (`neoteny.config.Gates`); constants that are
    still null (derived after gestation) are left out, so the engine's defaults apply."""
    out = {}
    for key, name in GATES_YAML_NAMES.items():
        v = gates.get(name)
        if v is not None:
            out[key] = v
    if gates.sha256:
        out["neoteny.prereg_sha256"] = gates.sha256
    return out


def _typed(key: str, vtype: int, v: Any) -> Value:
    if vtype == ARRAY:
        return array(STRING, v)
    if vtype == F32:
        return f32(v)
    if vtype == U32:
        return u32(v)
    if vtype == BOOL:
        return boolean(v)
    return string(v)


def base_tensor_types(quant: str = "q8_0", port_type: str | None = None) -> dict[str, int]:
    """Tensor type per role (docs/GGUF.md §2.3): `matrix` (embedding and block matrices), `port`
    (the five port matrices; F32 in f32 files and F16 otherwise unless `port_type` says), `vector`
    (norms and biases, always F32)."""
    m = TYPE_NAMES[quant]
    p = TYPE_NAMES[port_type] if port_type else (T_F32 if m == T_F32 else T_F16)
    return {"matrix": m, "port": p, "vector": T_F32}


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().contiguous().numpy()


def base_tensors(model: Poucet, types: dict[str, int]) -> list[Tensor]:
    """The tensors of a base file in canonical order."""
    cfg = model.cfg
    if cfg.port_kind != "pointer":
        raise NotImplementedError(
            "only the pointer port has a GGUF layout the engine reads (Amendment 5; the "
            "cross-attention port of Amendment 4 is docs/SPEC-NOTES.md note 51, optional)"
        )
    bb, port = model.backbone, model.port
    out: list[tuple[str, torch.Tensor, int]] = [("tok_emb.weight", bb.tok_emb.weight, types["matrix"])]
    for i, b in enumerate(bb.blocks):
        out += [
            (f"blk.{i}.attn_norm.weight", b.attn_norm.weight, types["vector"]),
            (f"blk.{i}.attn.q.weight", b.attn.q.weight, types["matrix"]),
            (f"blk.{i}.attn.k.weight", b.attn.k.weight, types["matrix"]),
            (f"blk.{i}.attn.v.weight", b.attn.v.weight, types["matrix"]),
            (f"blk.{i}.attn.o.weight", b.attn.o.weight, types["matrix"]),
            (f"blk.{i}.mlp_norm.weight", b.mlp_norm.weight, types["vector"]),
            (f"blk.{i}.mlp.gate.weight", b.mlp.gate.weight, types["matrix"]),
            (f"blk.{i}.mlp.up.weight", b.mlp.up.weight, types["matrix"]),
            (f"blk.{i}.mlp.down.weight", b.mlp.down.weight, types["matrix"]),
        ]
    out += [("out_norm.weight", bb.out_norm.weight, types["vector"]), ("port.norm.weight", port.norm.weight, types["vector"])]
    for name, lin in (("addr", port.addr), ("q", port.q), ("qc", port.qc), ("k", port.k), ("kc", port.kc)):
        out.append((f"port.{name}.weight", lin.weight, types["port"]))
    for name, lin in (("addr", port.addr), ("q", port.q), ("k", port.k)):
        out.append((f"port.{name}.bias", lin.bias, types["vector"]))
    tensors = []
    for name, w, tt in out:
        a = _np(w)
        tensors.append(Tensor(name, tuple(reversed(a.shape)), tt, encode(tt, a)))
    return tensors


def base_keys(model: Poucet, tok: TokenizerData, values: dict[str, Any] | None = None) -> dict[str, Value]:
    """The 57 keys of docs/GGUF.md §2.1, in canonical order."""
    cfg, port = model.cfg, model.port
    vals = dict(values or {})
    unknown = set(vals) - set(SETTABLE)
    if unknown:
        raise KeyError(f"keys that cannot be set: {sorted(unknown)}")

    def v(key: str) -> Value:
        t, d = SETTABLE[key]
        return _typed(key, t, vals.get(key, d))

    kv: dict[str, Value] = {"general.architecture": string("poucet")}
    for k in ("general.name", "general.version", "general.license"):
        kv[k] = v(k)
    kv.update({
        "poucet.format_version": u32(FORMAT_VERSION),
        "poucet.vocab_size": u32(cfg.vocab),
        "poucet.context_length": u32(cfg.context),
        "poucet.embedding_length": u32(cfg.d),
        "poucet.block_count": u32(cfg.n_blocks),
        "poucet.reader_block_count": u32(cfg.n_reader),
        "poucet.attention.head_count": u32(cfg.n_heads),
        "poucet.feed_forward_length": u32(cfg.d_mlp),
        "poucet.attention.layer_norm_rms_epsilon": f32(cfg.rms_eps),
        "poucet.rope.freq_base": f32(cfg.rope_base),
        "poucet.activation": string("swiglu"),
        "poucet.tie_embeddings": boolean(True),
        "poucet.port.address_dim": u32(cfg.addr_dim),
        "poucet.port.key_dim": u32(cfg.key_dim),
        "poucet.port.pool_window": u32(cfg.pool_window),
        "poucet.port.top_k": u32(cfg.top_k),
        "poucet.port.max_span": u32(cfg.max_span),
        "poucet.port.max_cue": u32(cfg.max_cue),
        "poucet.port.tau": f32(float(port.tau.detach())),
        "poucet.port.lambda": f32(float(port.lam.detach())),
        "poucet.port.sentinel_bias": f32(float(port.b0.detach())),
    })
    for k, _, _ in _GATE_KEYS + _HABIT_KEYS:
        kv[k] = v(k)
    if len(tok.tokens) != cfg.vocab:
        raise ValueError(f"{len(tok.tokens)} tokens for a vocabulary of {cfg.vocab}")
    kv.update({
        "tokenizer.ggml.model": string("gpt2"),
        "tokenizer.ggml.tokens": array(STRING, tok.tokens),
        "tokenizer.ggml.merges": array(STRING, tok.merges),
        "tokenizer.ggml.token_type": array(I32, tok.types),
        "tokenizer.ggml.bos_token_id": u32(tok.bos),
        "tokenizer.ggml.eos_token_id": u32(tok.eos),
        "tokenizer.ggml.padding_token_id": u32(tok.pad),
        "poucet.tokenizer.pre": string(PRE_TOKENIZER_NAME),
    })
    for k in ("neoteny.prereg_sha256", "neoteny.commit", "neoteny.seed", "neoteny.steps"):
        kv[k] = v(k)
    return kv


def export_gguf(
    model: Poucet,
    tok: TokenizerData,
    path: str | Path | None = None,
    quant: str = "q8_0",
    port_type: str | None = None,
    values: dict[str, Any] | None = None,
) -> bytes:
    """Write a base file (SPEC §8.1, docs/GGUF.md §2). `values` sets keys 2-4, 26-45 and 54-57
    (defaults otherwise); `quant` is the type of the embedding and block matrices."""
    g = GGUF(base_keys(model, tok, values), base_tensors(model, base_tensor_types(quant, port_type)))
    data = write(g)
    if path is not None:
        Path(path).write_bytes(data)
    return data


@dataclass
class Base:
    """A base file loaded into PyTorch (every tensor dequantised to float32)."""

    model: Poucet
    tokenizer: PoucetTokenizer
    tok_data: TokenizerData
    consts: DayConstants
    values: dict[str, Any]  # the settable keys as stored
    types: dict[str, int]  # tensor name -> ggml type
    sha256: bytes
    gguf: GGUF

    @property
    def quant(self) -> str:
        return {v: k for k, v in TYPE_NAMES.items()}[self.types["tok_emb.weight"]]

    @property
    def port_type(self) -> str:
        return {v: k for k, v in TYPE_NAMES.items()}[self.types["port.addr.weight"]]

    def export(self, model: Poucet | None = None) -> bytes:
        """Write this base again (or `model` with this base's keys and tensor types)."""
        return export_gguf(model or self.model, self.tok_data, quant=self.quant, port_type=self.port_type, values=self.values)


def _check(g: GGUF) -> None:
    if g.get("general.architecture") != "poucet":
        raise ValueError(f"general.architecture is {g.get('general.architecture')!r}, expected 'poucet'")
    if g.get("poucet.activation", "swiglu") != "swiglu":
        raise ValueError(f"poucet.activation {g.get('poucet.activation')!r} is not supported (llama SwiGLU)")
    if g.get("poucet.port.kind", "pointer") != "pointer":
        raise ValueError("only the pointer port is supported in a GGUF base (Amendment 5)")
    pre = g.get("poucet.tokenizer.pre")
    if pre != PRE_TOKENIZER_NAME:
        raise ValueError(f"poucet.tokenizer.pre is {pre!r}; only {PRE_TOKENIZER_NAME!r} is supported")
    if g.get("tokenizer.ggml.model") != "gpt2":
        raise ValueError("tokenizer.ggml.model must be 'gpt2'")


def load_gguf(src: str | Path | bytes, name: str | None = None) -> Base:
    """Load a base file into a PyTorch Poucet on CPU, every tensor dequantised to float32 exactly as
    the engine does it at load (the canonical base rule of SPEC §8.1)."""
    data = Path(src).read_bytes() if isinstance(src, (str, Path)) else bytes(src)
    g = parse(data)
    _check(g)
    gi = g.get
    eps = float(np.float32(gi("poucet.attention.layer_norm_rms_epsilon", 1e-5)))
    nb, nr = int(gi("poucet.block_count")), int(gi("poucet.reader_block_count"))
    cfg = ModelConfig(
        name=name or str(gi("general.name", "poucet")),
        d=int(gi("poucet.embedding_length")),
        n_reader=nr,
        n_habit=nb - nr,
        n_heads=int(gi("poucet.attention.head_count")),
        d_mlp=int(gi("poucet.feed_forward_length")),
        vocab=int(gi("poucet.vocab_size")),
        context=int(gi("poucet.context_length")),
        addr_dim=int(gi("poucet.port.address_dim", 128)),
        key_dim=int(gi("poucet.port.key_dim", 128)),
        pool_window=int(gi("poucet.port.pool_window", 16)),
        top_k=int(gi("poucet.port.top_k", 4)),
        max_span=int(gi("poucet.port.max_span", 32)),
        max_cue=int(gi("poucet.port.max_cue", 16)),
        rms_eps=eps,
        rope_base=float(gi("poucet.rope.freq_base", 10000.0)),
        port_kind="pointer",
    )
    model = Poucet(cfg).float().eval()
    tensors = {t.name: t for t in g.tensors}

    def load(param: torch.Tensor, name: str) -> None:
        t = tensors[name]
        a = t.to_numpy()
        if tuple(a.shape) != tuple(param.shape):
            raise ValueError(f"tensor {name}: shape {a.shape}, expected {tuple(param.shape)}")
        param.copy_(torch.from_numpy(np.ascontiguousarray(a)))

    with torch.no_grad():
        bb, port = model.backbone, model.port
        load(bb.tok_emb.weight, "tok_emb.weight")
        for i, b in enumerate(bb.blocks):
            load(b.attn_norm.weight, f"blk.{i}.attn_norm.weight")
            for m in ("q", "k", "v", "o"):
                load(getattr(b.attn, m).weight, f"blk.{i}.attn.{m}.weight")
            load(b.mlp_norm.weight, f"blk.{i}.mlp_norm.weight")
            for m in ("gate", "up", "down"):
                load(getattr(b.mlp, m).weight, f"blk.{i}.mlp.{m}.weight")
        load(bb.out_norm.weight, "out_norm.weight")
        load(port.norm.weight, "port.norm.weight")
        for m in ("addr", "q", "qc", "k", "kc"):
            load(getattr(port, m).weight, f"port.{m}.weight")
        for m in ("addr", "q", "k"):
            load(getattr(port, m).bias, f"port.{m}.bias")
        port.tau_raw.fill_(float(gi("poucet.port.tau")))
        port.lam.fill_(float(gi("poucet.port.lambda")))
        port.b0.fill_(float(gi("poucet.port.sentinel_bias")))

    tok_data = TokenizerData(
        tokens=list(gi("tokenizer.ggml.tokens")),
        merges=list(gi("tokenizer.ggml.merges")),
        types=[int(x) for x in gi("tokenizer.ggml.token_type", [TOKEN_NORMAL] * cfg.vocab)],
        bos=int(gi("tokenizer.ggml.bos_token_id", 0)),
        eos=int(gi("tokenizer.ggml.eos_token_id", 1)),
        pad=int(gi("tokenizer.ggml.padding_token_id", 2)),
    )
    values = {k: g.get(k) for k in SETTABLE if k in g.kvs}
    vd = {k: values.get(k, d) for k, (_, d) in SETTABLE.items()}
    consts = DayConstants(
        tau_open=vd["poucet.gate.tau_open"],
        tau_same=vd["poucet.gate.tau_same"],
        epsilon=vd["poucet.gate.epsilon"],
        jaccard_max=vd["poucet.gate.jaccard_max"],
        write_percentile=vd["poucet.gate.write_percentile"],
        returns_required=int(vd["poucet.gate.returns_required"]),
        mass_floor=vd["poucet.gate.mass_floor"],
        ring_size=int(vd["poucet.store.ring_size"]),
        parent_credit=vd["poucet.parent.credit"],
        parent_expiry_days=int(vd["poucet.parent.expiry_days"]),
        live_cap=int(vd["poucet.store.live_cap"]),
        reserve_cap=int(vd["poucet.store.reserve_cap"]),
        conflict_enabled=bool(vd["poucet.gate.conflict_enabled"]),
    )
    return Base(
        model=model,
        tokenizer=tok_data.tokenizer(),
        tok_data=tok_data,
        consts=consts,
        values=values,
        types={t.name: t.type for t in g.tensors},
        sha256=hashlib.sha256(data).digest(),
        gguf=g,
    )


def canonical_base(model: Poucet, tok: TokenizerData, quant: str = "q8_0", values: dict[str, Any] | None = None,
                   path: str | Path | None = None) -> Base:
    """The canonical base of SPEC §8.1: export at `quant`, then load back dequantised to fp32."""
    data = export_gguf(model, tok, path=path, quant=quant, values=values)
    return load_gguf(data, name=model.cfg.name)
