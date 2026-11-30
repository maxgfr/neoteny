"""Reference dumps of the parity gate (SPEC §10), from PyTorch on CPU in fp32.

Three commands, run by scripts/parity.sh:

    python -m neoteny.parity.dump inputs --model M.gguf --stream-base S.jsonl --out DIR
        the inputs of the gate: strings.jsonl (P1, 10,000 NFC strings), sequences.txt (P2, P3),
        stream-a.jsonl (P4, P5: about 500 events from an empty store) and stream-b.jsonl (P6: the
        next 100+ events, run on a state saved by another implementation)
    python -m neoteny.parity.dump run --model M.gguf [--state S.pbs] [--strings F] [--tokens F]
        [--stream F] --out DIR
        the dumps of `poucet parity dump` (docs/PARITY.md), same files, same formats
    python -m neoteny.parity.dump x0 --model M.gguf --state S.pbs --stream-base S.jsonl --out DIR
        the Python half of gate X0: M and S read and written again, and a fresh PyTorch model with
        a tokenizer trained by `tokenizers`, exported (f32 and q8_0) with a day state, for the
        engine to read and rewrite byte for byte

The base is loaded with `neoteny.export.gguf.load_gguf` (dequantised to fp32: the canonical base
rule of SPEC §8.1); the day is `neoteny.day.Day`; states are read and written with
`neoteny.export.pbs`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

from typing import Callable

from neoteny.config import FIXTURE, REPO_ROOT
from neoteny.day import Day, EventReport
from neoteny.export.gguf import Base, TokenizerData, export_gguf, load_gguf
from neoteny.export.pbs import read_pbs, state_hash, write_pbs
from neoteny.model import Poucet
from neoteny.store import F32, Origin, Status, Store
from neoteny.tokenizer import PoucetTokenizer, train_tokenizer

ORIGINS = {int(o): o.name.lower() for o in Origin}
ORIGINS[int(Origin.SELF)] = "self"
STATUSES = {int(s): s.name.lower() for s in Status}


def _f(x) -> float | None:
    """A float32 value as JSON (null if not finite)."""
    v = float(np.float32(x))
    return v if np.isfinite(v) else None


def _jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------- run


def new_day(base: Base, store: Store | None = None) -> Day:
    return Day(base.model, store or Store(ring_size=base.consts.ring_size, addr_dim=base.model.cfg.addr_dim),
               base.consts, tokenizer=base.tokenizer)


def outputs(day: Day, seq: list[int]):
    """Per-token outputs of a sequence run in a fresh, empty context (nothing prepended), with the
    context shift of SPEC §9.3, as the engine's `Model::advance`."""
    day.ctx, day.hist = [], []
    return day._advance(list(seq))


def dump_tokens(base: Base, strings: list[str]) -> str:
    return "".join(_jdump({"ids": ids}) + "\n" for ids in base.tokenizer.encode_batch(strings))


def dump_logits(day: Day, seqs: list[list[int]]) -> bytes:
    rows = [torch.stack([o.logits for o in outputs(day, s)]).numpy().astype("<f4") for s in seqs]
    return b"".join(r.tobytes() for r in rows)


def dump_reads(day: Day, seqs: list[list[int]]) -> str:
    """P3: the read predicting token t+1 of each sequence against the loaded store."""
    out = []
    live = [day.store.live[i] for i in sorted(day.store.live)]
    ids = np.array([p.id for p in live], dtype=np.int64)
    A = np.stack([p.addr_f32() for p in live]) if live else np.zeros((0, day.cfg.addr_dim), np.float32)
    from neoteny.ledger import resolve

    for si, seq in enumerate(seqs):
        if len(seq) < 2:
            continue
        outs = outputs(day, seq)
        for t in range(len(seq) - 1):
            pos, gold = outs[t], seq[t + 1]
            cand, sc = day._candidates(pos.a, live, A, ids)
            R, _ = resolve(cand, day.c)
            r = day._mix(pos, gold, R, sc)
            out.append(_jdump({
                "seq": si, "t": t, "gold": gold,
                "read": [p.id for p in R],
                "addr": [_f(sc[p.id]) for p in R],
                "log_po": _f(r["logpo"]), "log_pc": _f(r["logpc"]),
                "loo": [_f(x) for x in r["loo"]],
                "item_mass": [_f(x) for x in r["mass"]],
                "mass": _f(r["m"]),
            }) + "\n")
    return "".join(out)


def min_margin(rep: EventReport, eps: float) -> float | None:
    """The engine's `min_margin`: smallest |g - Q| (write gate) and | |u| - eps | (credits)."""
    if not rep.learn:
        return None
    m = []
    if rep.threshold is not None:
        m.append(abs(F32(rep.surprise) - F32(rep.threshold)))
    m += [abs(abs(F32(c.relief)) - F32(eps)) for c in rep.credited]
    return float(min(m)) if m else None


def event_json(i: int, rep: EventReport, eps: float) -> str:
    erased = list(rep.erased) + [pid for pid, how in rep.evicted if how in ("erased", "deleted")]
    to_reserve = list(rep.superseded) + list(rep.retired) + [pid for pid, how in rep.evicted if how == "reserve"]
    return _jdump({
        "event": i, "tokens": rep.tokens, "origin": ORIGINS[rep.origin], "learn": rep.learn,
        "surprise": _f(rep.surprise), "need": _f(rep.need),
        "threshold": None if rep.threshold is None else _f(rep.threshold),
        "wrote": rep.wrote,
        "credited": [{"pebble": c.pebble, "relief": _f(c.relief), "distinct": bool(c.distinct), "shadow": bool(c.shadow)}
                     for c in rep.credited],
        "reinstated": rep.reinstated, "erased": erased, "to_reserve": to_reserve, "superseded": list(rep.superseded),
        "min_margin": min_margin(rep, eps),
        "reads": [list(r) for r in rep.read_sets],
        "log_po": [_f(x) for x in rep.logp_open],
        "log_pc": [_f(x) for x in rep.logp_closed],
    }) + "\n"


def pebble_json(base: Base, p) -> str:
    return _jdump({
        "id": p.id, "created_unix": p.created_unix, "day": p.day, "origin": ORIGINS[p.origin],
        "status": STATUSES[p.status], "flags": int(p.flags), "cue": list(p.cue), "span": list(p.span),
        "text": base.tokenizer.decode(p.span), "E": _f(p.E), "r": p.r, "h": p.h, "r_parent": p.r_parent,
        "hits": p.hits, "recur": p.recur, "succ": p.succ, "idle": p.idle, "g": _f(p.g),
        "supersedes": p.supersedes, "last_hit_day": p.last_hit_day, "folded_night": p.folded_night,
        "returns": len(p.returns),
    }) + "\n"


def parse_stream(text: str) -> list[dict]:
    out, unix = [], 0
    for line in text.split("\n"):
        if not line.strip():
            continue
        j = json.loads(line)
        unix = int(j.get("unix", unix))
        out.append({"origin": j.get("origin", "world"), "unix": unix, "text": j["text"], "learn": j.get("learn", True)})
    return out


def replay(day: Day, events: list[dict], written: list[str] | None = None) -> str:
    """Feed a stream (clock set before each line); returns the events.jsonl lines. With `written`,
    appends one written.jsonl line per pebble written (hex of its int8 address and keys after the
    stream line, `null` if the line already erased it), as the engine's `replay_with_writes`."""
    lines, i = [], 0
    for ev in events:
        day.set_clock(ev["unix"])
        reps = day.feed(ev["text"], ev["origin"], ev["learn"])
        for rep in reps:
            rep.learn = bool(ev["learn"]) and ev["origin"] != "self"
            lines.append(event_json(i, rep, day.c.epsilon))
            i += 1
        if written is not None:
            for rep in reps:
                if rep.wrote is None:
                    continue
                p = day.store.live.get(rep.wrote) or day.store.reserve.get(rep.wrote)
                keys = None if p is None else (np.asarray(p.addr, np.int8).tobytes() + np.asarray(p.keys, np.int8).tobytes()).hex()
                written.append(_jdump({"id": rep.wrote, "keys": keys}) + "\n")
    return "".join(lines)


def run(model: str, out: str, state: str | None = None, strings: str | None = None, tokens: str | None = None,
        stream: str | None = None) -> None:
    torch.set_num_threads(1)  # deterministic CPU reductions
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    base = load_gguf(model)
    store = None
    if state:
        store, sha = read_pbs(state, dim=base.model.cfg.addr_dim)
    day = new_day(base, store)
    if state and sha != base.sha256:
        day.rekey()
    restored = write_pbs(day.store, base.sha256)
    (o / "restored.pbs").write_bytes(restored)
    manifest = {"base_sha256": base.sha256.hex(), "vocab_size": base.model.cfg.vocab, "kernel_order": "torch",
                "restored_sha256": state_hash(restored)}
    if strings:
        ss = [json.loads(line) for line in Path(strings).read_text(encoding="utf-8").split("\n") if line.strip()]
        ss = [s if isinstance(s, str) else s["text"] for s in ss]
        (o / "tokens.jsonl").write_text(dump_tokens(base, ss), encoding="utf-8")
        manifest["strings"] = len(ss)
    if tokens:
        seqs = [[int(x) for x in re.split(r"[ ,\t]+", line.strip()) if x] for line in Path(tokens).read_text().splitlines()
                if line.strip()]
        (o / "logits.f32").write_bytes(dump_logits(day, seqs))
        manifest["sequence_lengths"] = [len(s) for s in seqs]
        if day.store.live or day.store.reserve:
            (o / "reads.jsonl").write_text(dump_reads(day, seqs), encoding="utf-8")
    if stream:
        day.reset_context()
        written: list[str] = []
        (o / "events.jsonl").write_text(replay(day, parse_stream(Path(stream).read_text(encoding="utf-8")), written),
                                        encoding="utf-8")
        (o / "written.jsonl").write_text("".join(written), encoding="utf-8")
        snap = write_pbs(day.store, base.sha256)
        (o / "state.pbs").write_bytes(snap)
        manifest["state_sha256"] = state_hash(snap)
        pebbles = sorted(list(day.store.live.values()) + list(day.store.reserve.values()), key=lambda p: p.id)
        (o / "pebbles.jsonl").write_text("".join(pebble_json(base, p) for p in pebbles), encoding="utf-8")
    (o / "manifest.json").write_text(json.dumps(manifest))


# ----------------------------------------------------------------------------- inputs


class Words:
    """Made-up words of 1-3 syllables (seeded), for names and random text."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        cons, vow = "bcdfghjklmnprstvz", "aeiou"
        syl = set()
        while len(syl) < 48:
            s = self.rng.choice(cons) + (self.rng.choice(cons) if self.rng.random() < 0.25 else "") + self.rng.choice(vow)
            syl.add(s)
        self.syl = sorted(syl)

    def word(self) -> str:
        return "".join(self.rng.choice(self.syl) for _ in range(self.rng.randint(1, 3)))

    def name(self) -> str:
        return self.word().capitalize()

    def sentence(self, n: int) -> str:
        return " ".join(self.word() for _ in range(n)) + self.rng.choice(".....?!")


def _prose_lines() -> list[str]:
    """Human-written prose of this repository (README and docs), one paragraph line per entry."""
    out = []
    for p in sorted([REPO_ROOT / "README.md", *(REPO_ROOT / "docs").rglob("*.md")]):
        for line in p.read_text(encoding="utf-8").split("\n"):
            line = line.strip()
            if len(line) >= 8:
                out.append(line)
    return out


def _world_lines(w: Words) -> list[str]:
    frames = json.loads((REPO_ROOT / "neoteny" / "world" / "assets" / "frames.json").read_text())
    out = []
    for rel in sorted(frames):
        for kind in sorted(frames[rel]):
            for f in frames[rel][kind]:
                out.append(f.replace("{E}", w.name()).replace("{V}", w.name()))
    return out


SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|sep|>", "<|reserved_0|>", "<|r0|>"]


def _random_unicode(rng: random.Random) -> str:
    blocks = [(0x20, 0x7E), (0xA0, 0xFF), (0x100, 0x17F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x5FF),
              (0x600, 0x6FF), (0x900, 0x97F), (0x300, 0x36F), (0x2000, 0x206F), (0x20A0, 0x20CF),
              (0x2190, 0x21FF), (0x3040, 0x30FF), (0x4E00, 0x4FFF), (0xAC00, 0xAD00), (0x1F300, 0x1F64F),
              (0x1F900, 0x1F9FF), (0x10000, 0x1007F)]
    n = rng.randint(1, 40)
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.15:
            out.append(rng.choice(" \n\t  .,;:!?'\"()-"))
        elif r < 0.18:
            out.append(rng.choice(SPECIALS))
        else:
            lo, hi = rng.choice(blocks)
            out.append(chr(rng.randint(lo, hi)))
    return "".join(out)


def _edge(rng: random.Random, w: Words) -> str:
    pieces = ["", " ", "  ", "\n", "\n\n", " \n", "\n ", "\t", "\r\n", "...", "?!", "--", "''", "(", ")", "@", "~",
              "\\", "`", "{", "}", "[", "]", "|", "<", ">", "<|", "|>", "<|bos", "bos|>", "é", "—", "’", " ",
              "​", "\x00", "\x1f", "\x7f"] + SPECIALS
    return "".join(rng.choice(pieces) if rng.random() < 0.6 else rng.choice([w.word(), w.name(), " " + w.word()])
                   for _ in range(rng.randint(0, 12)))


def make_strings(n: int, stream_texts: list[str], seed: int = 0) -> list[str]:
    """P1 inputs: prose (README and docs), world lines (frames with made-up names, and the stream),
    mixed Unicode, and edge cases (whitespace, punctuation runs, special tokens), all NFC."""
    rng, w = random.Random(seed), Words(seed + 1)
    prose, world = _prose_lines(), _world_lines(w) + stream_texts
    out = []
    for i in range(n):
        k = i % 10
        if k < 3:
            lines = [rng.choice(prose) for _ in range(rng.randint(1, 3))]
            s = "\n".join(lines) + ("\n" if rng.random() < 0.3 else "")
        elif k < 6:
            s = rng.choice(world)
            if rng.random() < 0.3:
                s += rng.choice(["\n", " ", "\n" + rng.choice(world)])
        elif k < 9:
            s = _random_unicode(rng)
        else:
            s = _edge(rng, w)
        out.append(unicodedata.normalize("NFC", s))
    return out


def make_sequences(base: Base, n: int = 64, seed: int = 0) -> list[list[int]]:
    """P2/P3 inputs at fixture scale: half text (made-up sentences after <|bos|>), a quarter random
    ids, all of the context length; the last eighth 2.5 contexts long, to cross context shifts."""
    rng, w = random.Random(seed), Words(seed + 2)
    T, V, tok = base.model.cfg.context, base.model.cfg.vocab, base.tokenizer
    out = []
    for i in range(n):
        L = T if i < n - n // 8 else T * 5 // 2
        if i % 2 == 0 or i >= n - n // 8:
            ids = [tok.bos_id]
            while len(ids) < L:
                ids += tok.encode(w.sentence(rng.randint(3, 9)) + rng.choice([" ", " ", "\n"]))
        else:
            ids = [rng.randrange(V) for _ in range(L)]
        out.append(ids[:L])
    return out


def _enrich(ev: dict, rng: random.Random, w: Words) -> dict:
    """Punctuation inside sentences (Amendment 2) and line breaks (Amendment 3) in a stream line."""
    t = ev["text"]
    r = rng.random()
    words = t.split(" ")
    if r < 0.15 and len(words) > 2:
        k = rng.randrange(1, len(words) - 1)
        words[k] = rng.choice(["(" + words[k] + ")", words[k] + ",", words[k] + "'s", '"' + words[k] + '"', words[k] + ":"])
        t = " ".join(words)
    elif r < 0.25:
        t = t + "\n" + w.sentence(rng.randint(3, 6))
    elif r < 0.32:
        t = t + "\n"
    elif r < 0.36:
        t = "\n" + t
    elif r < 0.40:
        t = t + " " + w.sentence(3) + "\n\n" + w.sentence(4)
    return dict(ev, text=t)


def make_streams(base_stream: list[dict], count: Callable[[str], int], seed: int = 0, n_a: int = 500,
                 n_b: int = 120) -> tuple[list[dict], list[dict]]:
    """Stream A (at least n_a events from an empty store, P4) and stream B (at least n_b more events,
    P6), from `poucet stream` lines enriched with punctuation and newlines. `count(text)` is the
    number of events of a text."""
    rng, w = random.Random(seed), Words(seed + 3)
    a, b, na, nb = [], [], 0, 0
    for ev in base_stream:
        ev = _enrich(ev, rng, w)
        if na < n_a:
            a.append(ev)
            na += count(ev["text"])
        elif nb < n_b:
            b.append(ev)
            nb += count(ev["text"])
    if nb < n_b:
        raise ValueError(f"the base stream gives {na} + {nb} events, fewer than {n_a} + {n_b}")
    return a, b


def write_stream(path: Path, events: list[dict]) -> None:
    path.write_text("".join(_jdump(ev) + "\n" for ev in events), encoding="utf-8")


def inputs(model: str, stream_base: str, out: str, n_strings: int = 10000, seed: int = 0) -> None:
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    base = load_gguf(model)
    events = parse_stream(Path(stream_base).read_text(encoding="utf-8"))
    day = new_day(base)
    a, b = make_streams(events, lambda t: len(day.events_of(t)), seed)
    write_stream(o / "stream-a.jsonl", a)
    write_stream(o / "stream-b.jsonl", b)
    strings = make_strings(n_strings, [ev["text"] for ev in a + b], seed)
    (o / "strings.jsonl").write_text("".join(_jdump(s) + "\n" for s in strings), encoding="utf-8")
    seqs = make_sequences(base, seed=seed)
    (o / "sequences.txt").write_text("".join(" ".join(map(str, s)) + "\n" for s in seqs))


# ----------------------------------------------------------------------------- P5


def forcing(reference: str, model: str, out: str, band: float = 1e-3) -> int:
    """The forcing file of gate P5: every event of the reference run whose decision statistic lies
    within `band` of its threshold (`min_margin`), with the reference's write-gate decision and the
    branch of step 2 of each credit. Returns the number of events written."""
    from neoteny.export.gguf import parse

    eps = np.float32(parse(Path(model).read_bytes()).get("poucet.gate.epsilon", 0.05))
    lines = []
    for line in Path(reference).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        e = json.loads(line)
        if e["min_margin"] is None or e["min_margin"] >= band:
            continue
        write = e["threshold"] is None or np.float32(e["surprise"]) > np.float32(e["threshold"])
        credits = [[c["pebble"], "positive" if np.float32(c["relief"]) > eps else "harm" if np.float32(c["relief"]) < -eps
                    else "small"] for c in e["credited"]]
        lines.append(_jdump({"event": e["event"], "write": bool(write), "credits": credits}) + "\n")
    Path(out).write_text("".join(lines))
    return len(lines)


# ----------------------------------------------------------------------------- X0


def hf_export(model: str, out: str) -> None:
    """The Hugging Face llama export of a base file (Amendment 1), for the webslm path of the parity
    harness: `config.json`, `model.safetensors` (the canonical base, every tensor dequantised to
    float32), `tokenizer.json`, and the port sidecar."""
    from neoteny.export.hf import export_hf

    base = load_gguf(model)
    o = Path(out)
    export_hf(base.model, o)
    base.tokenizer.save(o / "tokenizer.json")


@torch.no_grad()
def habit_files(model: str, out: str, seed: int = 0) -> None:
    """A random rank-16 habit on a base file, written both ways (Amendment 1): the habit GGUF the
    engine applies (`habit.gguf`, F16 factors) and the PEFT LoRA webslm applies (`peft/`). The
    factors are rounded to float16 first, so both files carry the same values."""
    from neoteny.export.habit import export_peft, write_habit_gguf
    from neoteny.habit import Habit

    base = load_gguf(model)
    habit = Habit(base.model, "rank16", seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    for k in habit.A:
        habit.A[k].copy_(habit.A[k].half().float())
        habit.B[k].copy_((torch.randn(habit.B[k].shape, generator=g) * 0.05).half().float())
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    write_habit_gguf(o / "habit.gguf", habit, base.sha256.hex(), night=1, committed=True, scale=1.0,
                     folded_ids=[], released_ids=[], prereg_sha256="")
    export_peft(habit, o / "peft")


def python_tokenizer(seed: int = 0, vocab: int = 512) -> PoucetTokenizer:
    """A tokenizer trained by `tokenizers` (the build of SPEC §3.4 at fixture size)."""
    w = Words(seed + 4)
    texts = _world_lines(w)[:2000] + [w.sentence(random.Random(seed + i).randint(3, 9)) for i in range(2000)]
    return PoucetTokenizer(train_tokenizer(texts, vocab_size=vocab, min_frequency=2))


def x0(model: str, state: str, stream_base: str, out: str, seed: int = 0) -> None:
    """Python half of X0. Writes model.gguf and state.pbs (the inputs read and written again), and
    py-model.f32.gguf, py-model.q8_0.gguf, py-state.pbs (a fresh PyTorch model with a tokenizer
    trained by `tokenizers`, and the store of a short day on its canonical q8_0 base)."""
    torch.set_num_threads(1)
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    base = load_gguf(model)
    (o / "model.gguf").write_bytes(base.export())
    s, sha = read_pbs(state, dim=base.model.cfg.addr_dim)
    (o / "state.pbs").write_bytes(write_pbs(s, sha))

    torch.manual_seed(seed)
    m = Poucet(FIXTURE).float().eval()
    tok = python_tokenizer(seed)
    td = TokenizerData.from_tokenizer(tok)
    values = {"general.name": "poucet-fixture-py", "poucet.gate.tau_open": 0.0, "poucet.gate.returns_required": 1,
              "poucet.store.live_cap": 64, "poucet.store.reserve_cap": 32, "neoteny.seed": seed}
    export_gguf(m, td, o / "py-model.f32.gguf", quant="f32", values=values)
    q8 = export_gguf(m, td, o / "py-model.q8_0.gguf", quant="q8_0", values=values)
    cb = load_gguf(q8)  # the canonical base: the q8_0 file dequantised to fp32
    assert cb.export() == q8, "q8_0 export -> load -> export is not the identity"
    day = new_day(cb)
    events = parse_stream(Path(stream_base).read_text(encoding="utf-8"))[:60]
    replay(day, events)
    (o / "py-state.pbs").write_bytes(write_pbs(day.store, cb.sha256))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m neoteny.parity.dump", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("inputs")
    pi.add_argument("--model", required=True)
    pi.add_argument("--stream-base", required=True)
    pi.add_argument("--out", required=True)
    pi.add_argument("--n-strings", type=int, default=10000)
    pi.add_argument("--seed", type=int, default=0)
    pr = sub.add_parser("run")
    pr.add_argument("--model", required=True)
    pr.add_argument("--out", required=True)
    for k in ("state", "strings", "tokens", "stream"):
        pr.add_argument(f"--{k}")
    pf = sub.add_parser("force")
    for k in ("reference", "model", "out"):
        pf.add_argument(f"--{k}", required=True)
    px = sub.add_parser("x0")
    for k in ("model", "state", "stream-base", "out"):
        px.add_argument(f"--{k}", required=True)
    ph = sub.add_parser("hf")
    for k in ("model", "out"):
        ph.add_argument(f"--{k}", required=True)
    pb = sub.add_parser("habit")
    for k in ("model", "out"):
        pb.add_argument(f"--{k}", required=True)
    pb.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        inputs(a.model, a.stream_base, a.out, a.n_strings, a.seed)
    elif a.cmd == "run":
        run(a.model, a.out, a.state, a.strings, a.tokens, a.stream)
    elif a.cmd == "force":
        forcing(a.reference, a.model, a.out)
    elif a.cmd == "hf":
        hf_export(a.model, a.out)
    elif a.cmd == "habit":
        habit_files(a.model, a.out, a.seed)
    else:
        x0(a.model, a.state, a.stream_base, a.out)


if __name__ == "__main__":
    main()
