"""Surface frames (GLM task T1) and their 70/30 train / held-out split per relation (SPEC §3.1)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from neoteny.glm.validate import FRAME_KINDS
from neoteny.world.schema import ASSETS

HELDOUT_FRACTION = 0.3


@dataclass(frozen=True)
class Frame:
    id: str  # "<relation>:<kind>:<index in the asset list>"
    relation: str
    kind: str  # statement | question | reversed | usage
    text: str
    split: str  # train | heldout


class FrameBank:
    def __init__(self, frames: list[Frame]) -> None:
        self.frames = frames
        self.by_id = {f.id: f for f in frames}
        self._index: dict[tuple[str, str, str], list[Frame]] = {}
        for f in frames:
            self._index.setdefault((f.relation, f.kind, f.split), []).append(f)

    def get(self, relation: str, kind: str, split: str) -> list[Frame]:
        return self._index.get((relation, kind, split), [])

    def train(self, relation: str, kinds: tuple[str, ...] = ("statement", "question", "usage")) -> list[Frame]:
        return [f for k in kinds for f in self.get(relation, k, "train")]


def _order_key(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def load_frames(assets: str | Path = ASSETS, seed: int = 0) -> FrameBank:
    """Load frames.json and split every (relation, kind) list 70% train / 30% held-out.

    The split is a deterministic function of the frame text and `seed`; at least one frame of
    each kind is held out and at least one is kept for training.
    """
    raw = json.loads((Path(assets) / "frames.json").read_text())
    frames: list[Frame] = []
    for rel in sorted(raw):
        for kind in FRAME_KINDS:
            texts = raw[rel].get(kind, [])
            order = sorted(range(len(texts)), key=lambda i: _order_key(seed, texts[i]))
            n_held = max(1, round(HELDOUT_FRACTION * len(texts))) if len(texts) >= 2 else 0
            held = set(order[:n_held])
            for i, t in enumerate(texts):
                frames.append(Frame(f"{rel}:{kind}:{i}", rel, kind, t, "heldout" if i in held else "train"))
    return FrameBank(frames)


def render(text: str, entity: str, value: str) -> str:
    """Fill a frame. The first character is upper-cased (a value may open the sentence)."""
    s = text.replace("{E}", entity).replace("{V}", value)
    return s[:1].upper() + s[1:]


def render_span(text: str, entity: str, value: str) -> tuple[str, tuple[int, int]]:
    """Fill a frame and return the character span of the value in the result."""
    i_v = text.index("{V}")
    before = text[:i_v].replace("{E}", entity)
    out = render(text, entity, value)
    return out, (len(before), len(before) + len(value))


def split_question(rendered: str) -> tuple[str, str]:
    """Split a rendered question frame into (prompt ending with '?', answer without the full stop).

    The answer is generated after the prompt with its leading space, as one pre-token.
    """
    i = rendered.rindex("?")
    return rendered[: i + 1], rendered[i + 2 :].rstrip(".")


def heldout_uses(trace, bank: "FrameBank") -> list[tuple[str, str]]:
    """Entries of a rendering trace [(text, frame id, entity, value)] that come from a held-out
    frame, or whose text equals a held-out frame of the same relation filled with the same entity
    and value (case and final full stop ignored). Returns (text, frame id) pairs."""

    def norm(t: str) -> str:
        return " ".join(t.lower().rstrip(".").split())

    hits = []
    for text, fid, ent, val in trace:
        fr = bank.by_id[fid]
        if fr.split != "train":
            hits.append((text, fid))
            continue
        t = norm(text)
        for kind in ("statement", "question", "reversed", "usage"):
            for h in bank.get(fr.relation, kind, "heldout"):
                if norm(render(h.text, ent, val)) == t:
                    hits.append((text, h.id))
    return hits
