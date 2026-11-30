"""`store.pbs`, the PBS1 store file (SPEC §8.3, byte layout in docs/STORE.md): read and write, byte
for byte like `crates/poucet-engine/src/state.rs`.

    header  2,120 bytes: "PBS1" | u32 version | u8[32] base_sha256 | u32 habit_night | u64 birth_unix
            | u32 day | u64 next_id | u32 n_pebbles | u16 ring_head | u16 ring_count | f32 ring[512]
    record  per pebble in increasing id order: 72-byte fixed part, cue u16[], span u16[], addr i8[dim],
            keys i8[L*dim], then the returns {u32 day | f32 relief | u8 origin | u8 n_cue | u8 n_tok
            | u8 pad | u16 toks[]}
    trailer u32 crc32 (zlib) of every preceding byte

Live pebbles (status quarantine or earned) and the reserve (reserve or retired) share one list in the
file; `read_pbs` puts each pebble in `Store.live` or `Store.reserve` by its status. Floats are copied
bit for bit (`struct` '<f').
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np

from neoteny.store import F32, Origin, Pebble, Return, Status, Store

MAGIC = b"PBS1"
VERSION = 1
RING = 512
HEADER = struct.Struct("<4sI32sIQIQIHH")  # then f32 ring[512]
HEADER_BYTES = HEADER.size + 4 * RING
FIXED = struct.Struct("<QQIBBHBBBBfHHHHIIHHfQII")
RETURN = struct.Struct("<IfBBBB")
assert HEADER_BYTES == 2120 and FIXED.size == 72 and RETURN.size == 12


def write_pbs(store: Store, base_sha256: bytes, path: str | Path | None = None) -> bytes:
    """Serialise a store. `base_sha256` is the SHA-256 of the base GGUF its keys were computed with."""
    if len(base_sha256) != 32:
        raise ValueError("base_sha256 must be 32 bytes")
    if len(store.ring) != RING:
        raise ValueError(f"PBS1 fixes the ring at {RING} entries, the store has {len(store.ring)}")
    pebbles = sorted(list(store.live.values()) + list(store.reserve.values()), key=lambda p: p.id)
    out = bytearray()
    out += HEADER.pack(MAGIC, VERSION, bytes(base_sha256), store.habit_night, store.birth_unix, store.day,
                       store.next_id, len(pebbles), store.ring_head, store.ring_count)
    out += np.asarray(store.ring, dtype="<f4").tobytes()
    for p in pebbles:
        if not 1 <= len(p.span) <= 255 or len(p.cue) > 255 or len(p.returns) > 255:
            raise ValueError(f"pebble {p.id}: span, cue or returns out of range")
        out += FIXED.pack(
            p.id, p.created_unix, p.day, int(p.origin), int(p.status), int(p.flags),
            len(p.cue), len(p.span), len(p.returns), 0,
            float(F32(p.E)), p.r, p.h, p.r_parent, 0, p.hits, p.recur, p.succ, p.idle,
            float(F32(p.g)), p.supersedes, p.last_hit_day, p.folded_night,
        )
        out += np.asarray(p.cue, dtype="<u2").tobytes() + np.asarray(p.span, dtype="<u2").tobytes()
        addr = np.asarray(p.addr, dtype=np.int8).reshape(-1)
        keys = np.asarray(p.keys, dtype=np.int8).reshape(len(p.span), -1)
        if keys.shape[1] != addr.shape[0]:
            raise ValueError(f"pebble {p.id}: keys of width {keys.shape[1]}, address of {addr.shape[0]}")
        out += addr.tobytes() + keys.tobytes()
        for r in p.returns:
            out += RETURN.pack(r.day, float(F32(r.relief)), int(r.origin), len(r.cue), len(r.tokens), 0)
            out += np.asarray(list(r.cue) + list(r.tokens), dtype="<u2").tobytes()
    out += struct.pack("<I", zlib.crc32(bytes(out)) & 0xFFFFFFFF)
    data = bytes(out)
    if path is not None:
        Path(path).write_bytes(data)
    return data


class _R:
    def __init__(self, b: bytes) -> None:
        self.b, self.pos = b, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.b):
            raise ValueError("PBS1: unexpected end of data")
        s = self.b[self.pos : self.pos + n]
        self.pos += n
        return s

    def unpack(self, st: struct.Struct) -> tuple:
        return st.unpack(self.take(st.size))

    def u16s(self, n: int) -> list[int]:
        return np.frombuffer(self.take(2 * n), dtype="<u2").astype(int).tolist()

    def i8s(self, n: int) -> np.ndarray:
        return np.frombuffer(self.take(n), dtype=np.int8).copy()


def read_pbs(src: str | Path | bytes, dim: int = 128) -> tuple[Store, bytes]:
    """Parse a PBS1 file. Returns the store and its base_sha256. Rejects what the engine rejects:
    bad magic or version, CRC mismatch, ids out of order or >= next_id, an empty span, ring
    indices out of range, unknown origin or status, trailing bytes."""
    data = Path(src).read_bytes() if isinstance(src, (str, Path)) else bytes(src)
    if len(data) < HEADER_BYTES + 4:
        raise ValueError("PBS1: file too short")
    crc = struct.unpack("<I", data[-4:])[0]
    if zlib.crc32(data[:-4]) & 0xFFFFFFFF != crc:
        raise ValueError("PBS1: CRC mismatch")
    r = _R(data[:-4])
    magic, version, sha, night, birth, day, next_id, n, head, count = r.unpack(HEADER)
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"PBS1: bad magic or version ({magic!r}, {version})")
    if head >= RING or count > RING:
        raise ValueError("PBS1: ring indices out of range")
    s = Store(ring_size=RING, addr_dim=dim)
    s.ring = np.frombuffer(r.take(4 * RING), dtype="<f4").astype(np.float32).copy()
    s.ring_head, s.ring_count = head, count
    s.habit_night, s.birth_unix, s.day, s.next_id = night, birth, day, next_id
    last = 0
    for _ in range(n):
        (pid, created, pday, origin, status, flags, n_cue, n_span, n_ret, _pad, E, rr, hh, rp, _pad2,
         hits, recur, succ, idle, g, supersedes, last_hit, folded) = r.unpack(FIXED)
        if pid <= last or pid >= next_id:
            raise ValueError(f"PBS1: pebble id {pid} out of order or >= next_id")
        if n_span == 0:
            raise ValueError(f"PBS1: pebble {pid} has an empty span")
        Origin(origin)
        Status(status)
        last = pid
        cue, span = r.u16s(n_cue), r.u16s(n_span)
        addr = r.i8s(dim)
        keys = r.i8s(n_span * dim).reshape(n_span, dim)
        returns = []
        for _ in range(n_ret):
            rday, relief, rorg, rc, rt, _ = r.unpack(RETURN)
            Origin(rorg)
            toks = r.u16s(rc + rt)
            returns.append(Return(toks[:rc], toks[rc:], F32(relief), rday, rorg))
        p = Pebble(id=pid, created_unix=created, day=pday, origin=origin, status=status, flags=flags,
                   cue=cue, span=span, addr=addr, keys=keys, E=F32(E), r=rr, h=hh, r_parent=rp, hits=hits,
                   recur=recur, succ=succ, idle=idle, g=F32(g), supersedes=supersedes, last_hit_day=last_hit,
                   folded_night=folded, returns=returns)
        (s.live if status in (Status.QUARANTINE, Status.EARNED) else s.reserve)[pid] = p
    if r.pos != len(r.b):
        raise ValueError("PBS1: trailing bytes after the last record")
    s.invalidate()
    return s, sha


def state_hash(data: bytes) -> str:
    """`stateHash()` of the engine: hex SHA-256 of the PBS1 bytes."""
    return hashlib.sha256(data).hexdigest()
