"""neoteny/export/pbs.py: the PBS1 store file (SPEC §8.3, docs/STORE.md). Byte identity with the
engine's `state.rs` is checked by gates X0 and P6 (scripts/parity.sh)."""

import struct
import zlib

import numpy as np
import pytest

from neoteny.export.pbs import HEADER_BYTES, read_pbs, state_hash, write_pbs
from neoteny.store import F32, Flag, Pebble, Return, Status, Store

SHA = bytes(range(32))


def pebble(pid, L=3, status=Status.QUARANTINE, n_ret=0):
    rng = np.random.default_rng(pid)
    return Pebble(
        id=pid, created_unix=1_780_000_000 + pid, day=2, origin=1, status=int(status), flags=int(Flag.PINNED),
        cue=[5, 6], span=list(range(10, 10 + L)), addr=rng.integers(-127, 128, 128).astype(np.int8),
        keys=rng.integers(-127, 128, (L, 128)).astype(np.int8), E=F32(1.25), r=2, h=1, r_parent=3, hits=7,
        recur=4, succ=1, idle=9, g=F32(-3.5), supersedes=0, last_hit_day=2, folded_night=0,
        returns=[Return([1, 2], [3, 4, 5], F32(0.5 - k), k, 0) for k in range(n_ret)],
    )


def store():
    s = Store()
    s.next_id, s.day, s.birth_unix, s.habit_night = 9, 3, 1_780_000_000, 2
    for g in (1.5, 2.5, -1.0):
        s.ring_push(g)
    s.add(pebble(2, L=1))
    s.add(pebble(5, L=32, status=Status.EARNED, n_ret=4))
    s.add(pebble(7))
    s.to_reserve(7, Status.RETIRED)
    return s


def test_layout_and_round_trip():
    s = store()
    b = write_pbs(s, SHA)
    assert b[:4] == b"PBS1" and len(b) == HEADER_BYTES + (72 + 4 + 2 + 128 + 128) + (72 + 4 + 64 + 128 + 4096 + 4 * 22) \
        + (72 + 4 + 6 + 128 + 384) + 4
    assert struct.unpack("<I", b[-4:])[0] == zlib.crc32(b[:-4])
    t, sha = read_pbs(b)
    assert sha == SHA and sorted(t.live) == [2, 5] and sorted(t.reserve) == [7]
    assert t.to_dict() == s.to_dict()
    assert write_pbs(t, sha) == b
    assert state_hash(b) == state_hash(write_pbs(t, sha))


def test_a_full_pebble_is_4824_bytes():
    s = Store()
    p = pebble(1, L=32, n_ret=4)
    p.cue = list(range(16))
    for r in p.returns:
        r.cue, r.tokens = list(range(16)), list(range(32))
    s.add(p)
    s.next_id = 2
    assert len(write_pbs(s, SHA)) - HEADER_BYTES - 4 == 4824


@pytest.mark.parametrize("damage", ["crc", "magic", "trailing", "order"])
def test_refusals(damage):
    b = bytearray(write_pbs(store(), SHA))
    if damage == "crc":
        b[100] ^= 1
    elif damage == "magic":
        b[0:4] = b"PBS2"
        b[-4:] = struct.pack("<I", zlib.crc32(bytes(b[:-4])))
    elif damage == "trailing":
        b = b[:-4] + b"\0" + struct.pack("<I", zlib.crc32(bytes(b[:-4]) + b"\0"))
    else:  # next_id below the ids
        b[56:64] = struct.pack("<Q", 3)
        b[-4:] = struct.pack("<I", zlib.crc32(bytes(b[:-4])))
    with pytest.raises(ValueError):
        read_pbs(bytes(b))
