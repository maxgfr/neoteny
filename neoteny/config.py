"""Model sizes (SPEC §2.2) and the pre-registered constants (`prereg/gates.yaml`, SPEC §2.9)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
GATES_PATH = REPO_ROOT / "prereg" / "gates.yaml"
HASHES_PATH = REPO_ROOT / "prereg" / "HASHES"
if not GATES_PATH.exists():  # installed wheel: the files are shipped inside the package
    GATES_PATH = Path(__file__).resolve().parent / "_prereg" / "gates.yaml"
    HASHES_PATH = Path(__file__).resolve().parent / "_prereg" / "HASHES"
UNREGISTERED = "unregistered"  # --gates-sha256 of a run outside the pre-registration (M0/M1 smoke, dry runs)

# Special tokens (SPEC §3.4).
BOS, EOS, PAD, SEP = 0, 1, 2, 3
SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|sep|>", "<|r0|>", "<|r1|>", "<|r2|>", "<|r3|>"]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d: int
    n_reader: int  # blocks 1..n_reader feed the port
    n_habit: int  # blocks after the reader
    n_heads: int
    d_mlp: int
    vocab: int
    context: int
    # port (SPEC §2.3, declared constants of §2.9)
    addr_dim: int = 128
    key_dim: int = 128
    pool_window: int = 16
    top_k: int = 4
    max_span: int = 32
    max_cue: int = 16
    # numerics
    rms_eps: float = 1e-5
    rope_base: float = 10000.0
    # learned port scalars: initial values and the clamp of tau
    tau_init: float = 0.1
    tau_min: float = 0.02
    tau_max: float = 1.0
    lambda_init: float = 5.0
    b0_init: float = 7.0
    init_std: float = 0.02
    # port kind: "pointer", the sentinel pointer of SPEC §2.3 (default, Amendment 5), or "xattn",
    # the cross-attention read before the last two blocks (the fallback port of SPEC §7 risk 1,
    # Amendment 4), kept as the measured alternative
    port_kind: str = "pointer"
    xattn_heads: int = 4
    xattn_head_dim: int = 64
    xattn_latent: int = 128  # MLA latent per memory token, stored as q8
    xattn_gate_init: float = 0.1
    # grouped-query attention: key/value heads (0: one per query head, as every Poucet size)
    n_kv_heads: int = 0
    # a pretrained host the port is grafted on (issue #39): "<hub repo>@<revision>", frozen in
    # training; "" for Poucet's own backbone
    host: str = ""

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @property
    def xattn_after(self) -> int:
        """Number of blocks before the cross-attention read: all but the last two."""
        return self.n_blocks - 2

    @property
    def n_blocks(self) -> int:
        return self.n_reader + self.n_habit

    @property
    def d_head(self) -> int:
        return self.d // self.n_heads

    def param_count(self) -> dict[str, int]:
        d, m = self.d, self.d_mlp
        dkv = self.kv_heads * self.d_head
        block = 2 * d * d + 2 * d * dkv + 3 * d * m + 2 * d  # attention + SwiGLU (gate, up, down) + 2 norms
        # port tensors only; the three learned scalars (tau, lambda, b_0) are file metadata
        A = self.addr_dim
        port = d + A * d + A  # RMSNorm_port, W_a, b_a (shared by both ports)
        if self.port_kind == "pointer":
            port += 4 * A * d + 2 * A  # W_q, b_q, U_q, W_k, b_k, U_k
        else:
            # Amendment 4: span-position embedding, RMSNorm_m, W_dkv; RMSNorm_x, W_x, b_x; W_uk,
            # W_uv; W_o. The four learned scalars (tau_x, lambda_x, b_x0, g_x) are file metadata
            H, dh, r = self.xattn_heads, self.xattn_head_dim, self.xattn_latent
            port += self.max_span * d + d + r * d + d + H * dh * d + H * dh + 2 * H * dh * r + d * H * dh
        emb = self.vocab * d
        return {
            "blocks": self.n_blocks * block,
            "embedding": emb,
            "port": port,
            "out_norm": d,
            "total": self.n_blocks * block + emb + port + d,
        }


# MLP widths of Amendment 1 (SwiGLU; multiples of 32 for Q8_0 blocks).
POUCET_30 = ModelConfig("poucet-30", d=512, n_reader=4, n_habit=4, n_heads=8, d_mlp=1408, vocab=8192, context=256)
POUCET_7 = ModelConfig("poucet-7", d=256, n_reader=3, n_habit=3, n_heads=4, d_mlp=704, vocab=8192, context=256)
FIXTURE = ModelConfig("fixture", d=64, n_reader=2, n_habit=2, n_heads=2, d_mlp=192, vocab=512, context=64)

MODEL_CONFIGS = {c.name: c for c in (POUCET_30, POUCET_7, FIXTURE)}


# ---------------------------------------------------------------------- gates.yaml


@dataclass
class Constant:
    name: str
    kind: str  # declared | derived | tuned | learned
    value: Any


@dataclass
class Gates:
    """Flat view of prereg/gates.yaml. Derived and tuned constants are None until filled."""

    constants: dict[str, Constant] = field(default_factory=dict)
    sha256: str = ""
    path: str = ""
    registered: bool = False  # set by `check_registered`: a fill-in of the hashed prereg/gates.yaml

    def __getitem__(self, name: str) -> Any:
        return self.constants[name].value

    def get(self, name: str, default: Any = None) -> Any:
        c = self.constants.get(name)
        return default if c is None or c.value is None else c.value

    def require(self, name: str) -> Any:
        c = self.constants[name]
        if c.value is None:
            raise ValueError(f"constant {name!r} ({c.kind}) is not set in {self.path}")
        return c.value

    def kind(self, name: str) -> str:
        return self.constants[name].kind


def load_gates(path: str | Path = GATES_PATH, expect_sha256: str | None = None) -> Gates:
    """Load gates.yaml. If `expect_sha256` is given, refuse a file with another hash (§5.7)."""
    p = Path(path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expect_sha256 is not None and sha != expect_sha256:
        raise ValueError(f"{p}: sha256 {sha} differs from the expected {expect_sha256}")
    doc = yaml.safe_load(raw)
    g = Gates(sha256=sha, path=str(p))
    for section, entries in doc.items():
        if section == "version" or not isinstance(entries, dict):
            continue
        for name, spec in entries.items():
            if not isinstance(spec, dict) or "kind" not in spec:
                raise ValueError(f"{p}: {section}.{name} has no kind")
            if spec["kind"] not in ("declared", "derived", "tuned", "learned"):
                raise ValueError(f"{p}: {section}.{name}: unknown kind {spec['kind']!r}")
            if name in g.constants:
                raise ValueError(f"{p}: duplicate constant {name}")
            g.constants[name] = Constant(name, spec["kind"], spec.get("value"))
    return g


_FILLED = re.compile(r"(\{kind: (?:derived|tuned),\s+value: )[^}]*(\})")


def skeleton(text: str) -> str:
    """gates.yaml with every derived and tuned value reset to null. A derived or final copy
    (jobs/thresholds.py, jobs/fold_dose.py) only fills those values, so its skeleton is the
    skeleton of the file it was made from."""
    return _FILLED.sub(r"\g<1>null\g<2>", text)


def registered_hashes(path: str | Path = HASHES_PATH) -> dict[str, str]:
    """prereg/HASHES (`sha256sum` format: `<sha256>  <path>`) as {path: sha256}; empty before the
    first hash (SPEC §5.7)."""
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            sha, name = line.split(maxsplit=1)
            out[name.lstrip("*")] = sha
    return out


def check_registered(g: Gates, prereg: str | Path = GATES_PATH, hashes: str | Path = HASHES_PATH) -> None:
    """SPEC §5.7: the gates file a job runs on is the hashed prereg/gates.yaml or a copy of it whose
    only changes are derived or tuned values. Raises ValueError otherwise."""
    reg = {n: h for n, h in registered_hashes(hashes).items() if n.endswith("gates.yaml")}
    pre = Path(prereg).read_bytes()
    if hashlib.sha256(pre).hexdigest() not in reg.values():
        raise ValueError(f"{prereg} is not the file hashed in {hashes} (sha256 {hashlib.sha256(pre).hexdigest()})")
    if skeleton(Path(g.path).read_text()) != skeleton(pre.decode()):
        raise ValueError(f"{g.path} differs from the registered {prereg} in more than its derived and tuned values")
    g.registered = True


@dataclass
class DayConstants:
    """The constants the day loop reads (SPEC §2.5). Built from gates.yaml or set in tests."""

    tau_open: float
    tau_same: float
    epsilon: float
    jaccard_max: float
    write_percentile: float
    returns_required: int = 2
    mass_floor: float = 0.05
    succ_mass: float = 0.5
    erase_margin: int = 2
    returns_kept: int = 4
    ring_size: int = 512
    parent_credit: float = 0.5
    parent_expiry_days: int = 7
    live_cap: int = 2048
    reserve_cap: int = 8192
    conflict_enabled: bool = True

    @classmethod
    def from_gates(cls, g: Gates, **overrides: Any) -> "DayConstants":
        names = {f.name for f in fields(cls)}
        kw = {}
        for n in names:
            if n in overrides:
                kw[n] = overrides[n]
            elif n in g.constants and g.constants[n].value is not None:
                kw[n] = g.constants[n].value
        try:
            return cls(**kw)
        except TypeError as e:
            raise ValueError(f"day constants not set in {g.path}: {e}") from e
