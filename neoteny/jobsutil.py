"""Helpers shared by the HF job scripts (SPEC §6): data loading, the gates hash check, checkpoints
written atomically to the bucket, resume, and the kill switch of the J0 dry runs.

Data layout (the bucket's `k0c/data-a3/` after Amendments 2-3, or a fixture built by
`neoteny.fixture`):

    <data>/tokenizer/tokenizer.json         (fixture: tokenizer-fixture/)
    <data>/world/                           worlds, streams, view pools (scripts/gen_world.py)
    <data>/memmap/human_{train,dev,test}.bin
    <data>/blimp/blimp.jsonl                cached BLiMP pairs (downloaded once when missing)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from neoteny.config import MODEL_CONFIGS, UNREGISTERED, DayConstants, Gates, check_registered, load_gates

KILL_ENV = "NEOTENY_KILL_AFTER"
KILL_CODE = 99


# ----------------------------------------------------------------- gates


def gates_for_job(path: str | None, sha256: str | None) -> Gates:
    """gates.yaml (or a derived copy) for a job (SPEC §5.7). The job refuses to start unless its
    command line names the file's sha256 (`--gates-sha256`), and the file is the hashed
    prereg/gates.yaml of prereg/HASHES or a copy that only fills derived and tuned values.
    `--gates-sha256 unregistered` runs outside the pre-registration (smoke checks before the hash,
    dry runs); the outputs then record `gates_sha256` with `registered: false`."""
    g = load_gates(path) if path else load_gates()
    if not sha256:
        raise SystemExit(f"--gates-sha256 is required: the sha256 of {g.path} ({g.sha256}), "
                         f"or '{UNREGISTERED}' for a run outside the pre-registration")
    if sha256 == UNREGISTERED:
        print(f"gates {g.path} (sha256 {g.sha256}): unregistered run, outside the pre-registration", flush=True)
        return g
    if g.sha256 != sha256:
        raise SystemExit(f"gates file {g.path} has sha256 {g.sha256}, the job was launched for {sha256}")
    try:
        check_registered(g)
    except ValueError as e:
        raise SystemExit(f"gates file refused: {e}") from e
    return g


def day_constants(g: Gates, **overrides) -> DayConstants:
    return DayConstants.from_gates(g, **overrides)


# ----------------------------------------------------------------- files


def write_json(path: str | Path, obj, indent: int = 1) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, default=_json_default))
    _replace(tmp, p)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def _replace(tmp: Path, dst: Path) -> None:
    try:
        os.replace(tmp, dst)
    except OSError:  # some bucket mounts do not rename over a file
        dst.write_bytes(tmp.read_bytes())
        tmp.unlink(missing_ok=True)


def save_torch(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(obj, buf)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(buf.getvalue())
    _replace(tmp, p)


def load_torch(path: str | Path):
    return torch.load(str(path), map_location="cpu", weights_only=False)


def save_pickle(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(pickle.dumps(obj, protocol=5))
    _replace(tmp, p)


def load_pickle(path: str | Path):
    return pickle.loads(Path(path).read_bytes())


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kill_requested(stage: str, value: int) -> bool:
    return os.environ.get(KILL_ENV, "") == f"{stage}:{value}"


def maybe_kill(stage: str, value: int) -> None:
    """J0: `NEOTENY_KILL_AFTER=<stage>:<value>` ends the process right after that checkpoint was
    written, as a preemption would, so that the next run must resume from it."""
    spec = os.environ.get(KILL_ENV, "")
    if spec and spec == f"{stage}:{value}":
        print(f"KILLED after {stage} {value} ({KILL_ENV})", flush=True)
        sys.stdout.flush()
        os._exit(KILL_CODE)


class Timer:
    def __init__(self) -> None:
        self.t0 = time.monotonic()

    def __call__(self) -> float:
        return round(time.monotonic() - self.t0, 2)


def available_cpus() -> int:
    """CPUs this process may use: the cgroup quota when there is one (an HF Jobs container reports
    the host's 64 CPUs in os.cpu_count() and its affinity, while cpu-upgrade is limited to 8 by
    /sys/fs/cgroup/cpu.max), else the affinity, else os.cpu_count()."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def device_auto(arg: str | None = None) -> str:
    if arg:
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def env_info() -> dict:
    return {"torch": torch.__version__, "cuda": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "ref": os.environ.get("NEOTENY_REF"), "python": sys.version.split()[0]}


# ----------------------------------------------------------------- checkpoints of gestation


def latest_step_ckpt(directory: str | Path) -> tuple[int, Path] | None:
    d = Path(directory)
    best = None
    for p in d.glob("ckpt_*.pt"):
        try:
            s = int(p.stem.split("_")[1])
        except ValueError:
            continue
        if best is None or s > best[0]:
            best = (s, p)
    return best


def load_model_ckpt(path: str | Path, device: str = "cpu"):
    """A Poucet from a gestation checkpoint (`neoteny.gestation`) or a K0c `checkpoint.pt`."""
    from neoteny.config import ModelConfig
    from neoteny.model import Poucet

    ck = load_torch(path)
    cfg = ModelConfig(**ck["cfg"])
    m = Poucet(cfg)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


# ----------------------------------------------------------------- data


@dataclass
class Data:
    root: Path
    tok: object
    newline: int
    schema: object
    bank: object
    worlds: dict = field(default_factory=dict)
    human: dict = field(default_factory=dict)  # split -> np.memmap uint16
    human_idx: dict = field(default_factory=dict)
    local: Path | None = None  # local copy of the memmaps (see `load_data`)
    copy_seconds: dict = field(default_factory=dict)
    memmap_root: Path | None = None  # the memmaps of a host data directory (neoteny.host), else <root>/memmap

    def _memmap_file(self, name: str) -> Path:
        """`memmap/<name>`, copied once to local disk when `local` is set: gestation reads random
        windows of human_train.bin (465 MB), and on the bucket mount each cold read is a network
        round trip (M1 measured 10-40 s per batch of 256 sequences before the copy)."""
        src = (self.memmap_root or self.root / "memmap") / name
        if self.local is None or not src.exists():
            return src
        dst = self.local / name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            t0 = time.monotonic()
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            self.copy_seconds[name] = round(time.monotonic() - t0, 2)
            print(f"copied {src} to {dst} in {self.copy_seconds[name]} s", flush=True)
        return dst

    def world(self, name: str):
        if name not in self.worlds:
            from neoteny.world.generate import load_world

            self.worlds[name] = load_world(self.root / "world", name)
        return self.worlds[name]

    def stream(self, name: str) -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
        w = self.root / "world"
        events = [json.loads(line) for line in (w / f"{name}_events.jsonl").read_text().splitlines() if line]
        items = {d["id"]: d for d in (json.loads(line) for line in (w / f"{name}_items.jsonl").read_text().splitlines() if line)}
        base = name.replace("_control", "")
        vp = w / f"{base}_views.jsonl"
        views = {}
        if vp.exists():
            views = {d["item"]: d for d in (json.loads(line) for line in vp.read_text().splitlines() if line)}
        if name.endswith("_control"):
            # the control stream has its own items; give them fact views built the same way
            views.update(control_views(self, items, base))
        return events, items, views

    def human_tokens(self, split: str) -> np.ndarray:
        if split not in self.human:
            self.human[split] = np.memmap(self._memmap_file(f"human_{split}.bin"), dtype=np.uint16, mode="r")
            ip = self._memmap_file(f"human_{split}.idx")
            self.human_idx[split] = np.fromfile(ip, dtype=np.int64) if ip.exists() else None
        return self.human[split]

    def human_docs(self, split: str, n: int) -> list[np.ndarray]:
        toks = self.human_tokens(split)
        idx = self.human_idx.get(split)
        if idx is None or len(idx) < 2:
            return [np.asarray(toks[i : i + 256], dtype=np.int64) for i in range(0, min(len(toks), 256 * n), 256)]
        return [np.asarray(toks[idx[i] : idx[i + 1]], dtype=np.int64) for i in range(min(n, len(idx) - 1))]

    def human_doc_spans(self, split: str, n: int) -> list[tuple[int, int]]:
        """Token spans [start, end) of the documents `human_docs(split, n)` returns."""
        toks = self.human_tokens(split)
        idx = self.human_idx.get(split)
        if idx is None or len(idx) < 2:
            return [(i, min(i + 256, len(toks))) for i in range(0, min(len(toks), 256 * n), 256)]
        return [(int(idx[i]), int(idx[i + 1])) for i in range(min(n, len(idx) - 1))]

    def human_chunk(self, split: str, k: int, n: int = 64, starts: list[int] | None = None) -> list[int]:
        """Human chunk k of a split: the k-th run of n tokens (wrapping), or with `starts` the n
        tokens at starts[k] (chunks chosen outside the evaluation slices, `disjoint_chunk_starts`)."""
        toks = self.human_tokens(split)
        if starts is not None:
            if k >= len(starts):
                raise IndexError(f"human chunk {k}: only {len(starts)} chunks of {split} are outside the evaluation slices")
            s = int(starts[k])
            return [int(t) for t in toks[s : s + n]]
        n_chunks = max(1, len(toks) // n)
        s = (k % n_chunks) * n
        return [int(t) for t in toks[s : s + n]]


def disjoint_chunk_starts(n_tokens: int, excluded: list[tuple[int, int]], n: int = 64) -> list[int]:
    """Starts of consecutive n-token chunks of a split of `n_tokens` tokens, in order, none of which
    overlaps an excluded span [start, end) (issue #47: the day's human text kept out of the text its
    evaluation reads)."""
    spans = sorted((max(0, int(a)), int(b)) for a, b in excluded if int(b) > int(a))
    out, s, j = [], 0, 0
    while s + n <= n_tokens:
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        if j < len(spans) and spans[j][0] < s + n:  # overlaps: restart after the excluded span
            s = spans[j][1]
            continue
        out.append(s)
        s += n
    return out


def control_views(data: Data, items: dict[str, dict], world_name: str) -> dict[str, dict]:
    from neoteny.world.stream import Item
    from neoteny.world.views import build_view_pool

    its = {k: Item(**{kk: vv for kk, vv in v.items() if kk in Item.__dataclass_fields__}) for k, v in items.items()}
    pool = build_view_pool(its, data.world(world_name), data.world("canon"), data.bank, 20261130)
    return {d["item"]: d for d in pool}


LOCAL_DATA_ENV = "NEOTENY_LOCAL_DATA"


def load_data(root: str | Path, tokenizer: str = "tokenizer", world_seed: int = 20261130) -> Data:
    """Data under `root`. Memmaps under the bucket mount (`/mnt`) are copied to local disk on first
    use (`$NEOTENY_LOCAL_DATA`, default /tmp/neoteny-data; set it to `off` to read in place)."""
    from neoteny.tokenizer import PoucetTokenizer
    from neoteny.world.frames import load_frames
    from neoteny.world.schema import load_world_schema

    root = Path(root)
    tdir = root / tokenizer  # an absolute `tokenizer` names a host data directory (neoteny.host)
    tok = PoucetTokenizer.from_file(tdir / "tokenizer.json")
    mroot = tdir / "memmap" if (tdir / "memmap").is_dir() else None
    env = os.environ.get(LOCAL_DATA_ENV)
    local = None
    if env != "off" and (env or str(root.resolve()).startswith("/mnt/")):
        key = str(root.resolve()) + (f"|{mroot.resolve()}" if mroot else "")
        local = Path(env or "/tmp/neoteny-data") / hashlib.sha256(key.encode()).hexdigest()[:12]
    return Data(root, tok, tok.encode("\n")[0], load_world_schema(root / "world"), load_frames(seed=world_seed), local=local,
                memmap_root=mroot)


def model_config(size: str):
    return MODEL_CONFIGS[size]


def load_base(path: str | Path, data: Data | None = None, gates: Gates | None = None, quant: str = "q8_0",
              out_dir: str | Path | None = None):
    """The base every step after gestation reads (SPEC §8.1, canonical base rule): a base GGUF
    loaded with every tensor dequantised to float32, or a gestation checkpoint exported at `quant`
    into `out_dir` and loaded back the same way (`quant = "none"` keeps the checkpoint as is).
    Returns (model on CPU, sha256 of the file that habit files name as their base, that file)."""
    p = Path(path)
    if p.suffix == ".gguf":
        from neoteny.export.gguf import load_gguf

        return load_gguf(p).model.eval(), sha256_file(p), p
    model, _ = load_model_ckpt(p, "cpu")
    if quant == "none":
        return model, sha256_file(p), p
    if model.cfg.host:  # a port on a pretrained host (neoteny.host): the weights as the page runs them
        if quant != "q8_0":
            raise SystemExit(f"a host checkpoint is read as q8_0 or none, not {quant}")
        from neoteny.host import quantise_as_shipped

        quantise_as_shipped(model)
        return model.eval(), sha256_file(p), p
    from neoteny.export.gguf import TokenizerData, canonical_base, values_from_gates

    dst = Path(out_dir or p.parent) / f"base.{quant}.gguf"
    dst.parent.mkdir(parents=True, exist_ok=True)
    values = values_from_gates(gates) if gates is not None else None
    b = canonical_base(model, TokenizerData.from_tokenizer(data.tok), quant, values, path=dst)
    return b.model.eval(), sha256_file(dst), dst
