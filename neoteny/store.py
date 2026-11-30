"""The pebble table (SPEC §2.4): live store, reserve, ring buffer of surprises.

Numbers that persist are kept in the widths of §2.4: E and g are float32 (numpy scalars), the
counters are Python ints clamped to their unsigned widths, keys are int8 codes of q8.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag

import numpy as np

F32 = np.float32


class Origin(IntEnum):
    WORLD = 0
    USER = 1
    PARENT = 2
    SELF = 3


class Status(IntEnum):
    QUARANTINE = 0
    EARNED = 1
    RESERVE = 2
    RETIRED = 3


class Flag(IntFlag):
    NONE = 0
    PINNED = 1
    LAPSED = 2
    FOLDED = 4
    SUPERSEDED = 8


ORIGIN_NAMES = {"world": Origin.WORLD, "user": Origin.USER, "parent": Origin.PARENT, "self": Origin.SELF}

_U16, _U32 = 0xFFFF, 0xFFFFFFFF


def inc16(x: int, by: int = 1) -> int:
    return min(_U16, x + by)


def inc32(x: int, by: int = 1) -> int:
    return min(_U32, x + by)


@dataclass
class Return:
    cue: list[int]
    tokens: list[int]
    relief: np.float32
    day: int
    origin: int


@dataclass
class Pebble:
    id: int
    created_unix: int
    day: int
    origin: int
    status: int
    flags: int
    cue: list[int]
    span: list[int]
    addr: np.ndarray  # int8 [addr_dim]
    keys: np.ndarray  # int8 [len(span), key_dim]
    E: np.float32 = field(default_factory=lambda: F32(0.0))
    r: int = 0
    h: int = 0
    r_parent: int = 0
    hits: int = 0
    recur: int = 0
    succ: int = 0
    idle: int = 0
    g: np.float32 = field(default_factory=lambda: F32(0.0))
    supersedes: int = 0
    last_hit_day: int = 0
    folded_night: int = 0
    returns: list[Return] = field(default_factory=list)

    # ---- convenience
    def has(self, flag: Flag) -> bool:
        return bool(self.flags & flag)

    def set_flag(self, flag: Flag, on: bool = True) -> None:
        self.flags = int(self.flags | flag) if on else int(self.flags & ~flag)

    @property
    def net(self) -> int:
        return self.r - self.h

    def addr_f32(self) -> np.ndarray:
        return self.addr.astype(np.float32) / F32(127.0)

    def keys_f32(self) -> np.ndarray:
        return self.keys.astype(np.float32) / F32(127.0)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in ("addr", "keys", "returns", "E", "g")}
        d["E"] = float(self.E)
        d["g"] = float(self.g)
        d["addr"] = self.addr.astype(int).tolist()
        d["keys"] = self.keys.astype(int).tolist()
        d["returns"] = [
            {"cue": r.cue, "tokens": r.tokens, "relief": float(r.relief), "day": r.day, "origin": r.origin} for r in self.returns
        ]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Pebble":
        d = dict(d)
        d["E"] = F32(d["E"])
        d["g"] = F32(d["g"])
        d["addr"] = np.asarray(d["addr"], dtype=np.int8)
        d["keys"] = np.asarray(d["keys"], dtype=np.int8).reshape(len(d["span"]), -1)
        d["returns"] = [Return(r["cue"], r["tokens"], F32(r["relief"]), r["day"], r["origin"]) for r in d["returns"]]
        return cls(**d)


class Store:
    """Live store and reserve, keyed by pebble id.

    The live store is read in ascending id order. The reserve is kept in release order (oldest
    released first), which is the order the reserve cap deletes in.
    """

    def __init__(self, ring_size: int = 512, addr_dim: int = 128) -> None:
        self.live: dict[int, Pebble] = {}
        self.reserve: dict[int, Pebble] = {}
        self.ring = np.zeros(ring_size, dtype=np.float32)
        self.ring_head = 0  # next slot to write
        self.ring_count = 0
        self.next_id = 1
        self.day = 0
        self.birth_unix = 0
        self.habit_night = 0
        self.addr_dim = addr_dim
        self.log: list[dict] = []  # deletions and other bookkeeping events
        self._cache: tuple | None = None

    # ------------------------------------------------------------- ring
    def ring_push(self, g: float) -> None:
        self.ring[self.ring_head] = F32(g)
        self.ring_head = (self.ring_head + 1) % len(self.ring)
        self.ring_count = min(len(self.ring), self.ring_count + 1)

    def ring_values(self) -> np.ndarray:
        """Values in insertion order (oldest first)."""
        n, size = self.ring_count, len(self.ring)
        if n < size:
            return self.ring[:n].copy()
        return np.concatenate([self.ring[self.ring_head :], self.ring[: self.ring_head]])

    def percentile(self, p: float) -> float | None:
        """Sort the ring and take index floor(p * (n - 1)) (SPEC §9.3); None if the ring is empty.

        p and n - 1 are multiplied in float32, as the engine does.
        """
        n = self.ring_count
        if n == 0:
            return None
        vals = np.sort(self.ring[:n] if n < len(self.ring) else self.ring)
        idx = int(np.floor(F32(p) * F32(n - 1)))
        return float(vals[min(max(idx, 0), n - 1)])

    # ------------------------------------------------------------- table
    def new_id(self) -> int:
        i = self.next_id
        self.next_id += 1
        return i

    def add(self, p: Pebble) -> None:
        self.live[p.id] = p
        self.invalidate()

    def to_reserve(self, pid: int, status: Status) -> Pebble:
        p = self.live.pop(pid)
        p.status = int(status)
        self.reserve[pid] = p
        self.invalidate()
        return p

    def reinstate(self, pid: int) -> Pebble:
        p = self.reserve.pop(pid)
        p.status = int(Status.EARNED)
        p.set_flag(Flag.LAPSED)
        self.live[pid] = p
        self.invalidate()
        return p

    def erase(self, pid: int, reason: str) -> None:
        p = self.live.pop(pid, None) or self.reserve.pop(pid)
        self.log.append({"op": "erase", "id": pid, "reason": reason, "day": self.day, "status": p.status})
        self.invalidate()

    def invalidate(self) -> None:
        self._cache = None

    def live_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """(ids ascending [P] int64, dequantised addresses [P, addr_dim] float32)."""
        if self._cache is None:
            ids = np.array(sorted(self.live), dtype=np.int64)
            if len(ids):
                A = np.stack([self.live[int(i)].addr_f32() for i in ids])
            else:
                A = np.zeros((0, self.addr_dim), dtype=np.float32)
            self._cache = (ids, A)
        return self._cache

    def reserve_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        ids = np.array(sorted(self.reserve), dtype=np.int64)
        if len(ids):
            A = np.stack([self.reserve[int(i)].addr_f32() for i in ids])
        else:
            A = np.zeros((0, self.addr_dim), dtype=np.float32)
        return ids, A

    def get(self, pid: int) -> Pebble:
        return self.live.get(pid) or self.reserve[pid]

    # ------------------------------------------------------------- state
    def to_dict(self) -> dict:
        return {
            "next_id": self.next_id,
            "day": self.day,
            "birth_unix": self.birth_unix,
            "habit_night": self.habit_night,
            "ring_head": self.ring_head,
            "ring_count": self.ring_count,
            "ring": self.ring.astype(float).tolist(),
            "live": [self.live[i].to_dict() for i in sorted(self.live)],
            "reserve": [p.to_dict() for p in self.reserve.values()],  # release order
        }

    @classmethod
    def from_dict(cls, d: dict, addr_dim: int = 128) -> "Store":
        s = cls(ring_size=len(d["ring"]), addr_dim=addr_dim)
        s.next_id, s.day, s.birth_unix, s.habit_night = d["next_id"], d["day"], d["birth_unix"], d["habit_night"]
        s.ring_head, s.ring_count = d["ring_head"], d["ring_count"]
        s.ring = np.asarray(d["ring"], dtype=np.float32)
        s.live = {p["id"]: Pebble.from_dict(p) for p in d["live"]}
        s.reserve = {p["id"]: Pebble.from_dict(p) for p in d["reserve"]}
        return s

    def clone(self) -> "Store":
        return copy.deepcopy(self)
