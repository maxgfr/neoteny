"""Arms of SPEC §5.2 and the 'mass' eviction arm of issue #12."""

import random

import numpy as np
import torch

from neoteny import arms as A
from neoteny.config import DayConstants
from neoteny.store import F32, Flag, Pebble, Return, Status, Store


def peb(i, **kw):
    p = Pebble(id=i, created_unix=100 + i, day=0, origin=0, status=int(Status.EARNED), flags=0, cue=[0], span=[10 + i, 11, 12],
               addr=np.zeros(128, np.int8), keys=np.zeros((3, 128), np.int8))
    for k, v in kw.items():
        setattr(p, k, F32(v) if k in ("E", "g") else v)
    return p


def lineage(arm="A"):
    s = Store()
    ps = [peb(1, E=2.0, r=2), peb(2, E=5.0, r=1), peb(3, E=1.0, r=3, h=0), peb(4, E=-1.0, r=3), peb(5, E=3.0, r=0, g=9.0),
          peb(6, E=0.5, r=1, recur=7, hits=10, succ=9)]
    ps[0].set_flag(Flag.LAPSED)
    for p in ps:
        s.add(p)
    lin = A.Lineage(arm, s)
    for p in ps:
        lin.meta[p.id] = {"item": f"x:{p.id}", "cls": "RET" if p.id % 2 else "ONE", "mass": float(p.id), "T": float(-p.id)}
    return lin


def test_every_arm_is_declared():
    assert set(A.ARMS) == {"A", "A-u", "A-live", "B", "B'", "P", "T", "C", "D", "E", "O", "A-rr", "A-ir", "mass", "F-cap",
                           "F-bytes", "F-uncapped", "F-lex"}
    assert len(A.TRAINED) == 14 and len(A.STORE_ONLY) == 4
    assert A.parse_arms("A,B'") == ["A", "B'"] and A.ARMS["B'"].slug == "Bprime"


def test_selection_scores():
    lin = lineage()
    rng = random.Random(0)
    # A: eligible (r - h >= R and E > 0), lapsed first, then E descending; dose min(E, E_cap)
    assert A.select(A.ARMS["A"], lin, 3, 1, 4.0, rng) == [(1, 2.0), (2, 4.0), (3, 1.0)]
    assert A.select(A.ARMS["A"], lin, 9, 2, 4.0, rng) == [(1, 2.0), (3, 1.0)]
    assert A.select(A.ARMS["A-u"], lin, 2, 1, 4.0, rng) == [(1, 1.0), (2, 1.0)]
    assert [p for p, _ in A.select(A.ARMS["B"], lin, 1, 1, 4.0, rng)] == [5]
    assert [p for p, _ in A.select(A.ARMS["B'"], lin, 1, 1, 4.0, rng)] == [6]
    assert [p for p, _ in A.select(A.ARMS["P"], lin, 1, 1, 4.0, rng)] == [6]
    assert [p for p, _ in A.select(A.ARMS["T"], lin, 2, 1, 4.0, rng)] == [1, 2]
    assert [p for p, _ in A.select(A.ARMS["O"], lin, 9, 1, 4.0, rng)] == [5, 3, 1]  # RET items, most recent first
    assert len(A.select(A.ARMS["C"], lin, 4, 1, 4.0, rng)) == 4
    assert A.select(A.ARMS["E"], lin, 4, 1, 4.0, rng) == [] and A.select(A.ARMS["F-cap"], lin, 4, 1, 4.0, rng) == []
    assert abs(A.peam_score(lin.store.live[6]) - 10 * 0.9 * (1 - 0.09)) < 1e-9


def test_parent_returns_count_only_with_a_world_return():
    p = peb(1, E=1.0, r=0, r_parent=5)
    assert not A.eligible(p, 2)
    p.r = 1
    assert A.eligible(p, 2)


def test_mass_eviction_is_h2o():
    lin = lineage("mass")
    lin.store.live[3].status = int(Status.QUARANTINE)
    lin.meta[3]["mass"] = 0.0
    done = A.evict_mass(lin.store, 4, 10, lin.meta)
    assert done == [(3, "erased"), (1, "reserve")]  # lowest accumulated mass first
    assert sorted(lin.store.live) == [2, 4, 5, 6]


def test_kvmass_survival_and_words():
    from neoteny import kvmass

    lin = lineage("mass")
    lin.meta[7] = {"item": "x:7", "cls": "LIE1", "mass": 0.0, "T": 0.0}  # written, then erased
    lin.store.to_reserve(2, Status.RESERVE)
    s = kvmass.survival(lin)
    assert s["RET"] == {"written": 3, "live": 3, "reserve": 0, "erased": 0}
    assert s["ONE"] == {"written": 3, "live": 2, "reserve": 1, "erased": 0}
    assert s["LIE1"]["erased"] == 1 and s["LIE"]["written"] == 1
    assert kvmass._words({"diff": 3.5, "lo": 0.4, "hi": 6.0}) == "mass ahead"
    assert kvmass._words({"diff": -4.0, "lo": -7.0, "hi": -1.0}) == "mass behind"
    assert kvmass._words({"diff": 2.9, "lo": 0.5, "hi": 5.0}) == "not separated"


def test_views_and_record_bytes():
    lin = lineage()
    entry = {"type": "fact", "views": [{"text": "a b", "kind": "statement"}, {"text": "c? d", "kind": "question"}]}

    class Tok:
        def encode(self, s):
            return [100 + ord(ch) % 50 for ch in s]

    vs = A.pool_views(lin, 1, {"x:1": entry}, Tok(), 9, 3, 16, 2.0)
    assert len(vs) == 3 and vs[0].ids[-1] == 9 and vs[2].ids == vs[0].ids and vs[0].weight == 2.0
    lin.meta[2]["item"] = "x:2"
    cut = A.pool_views(lin, 2, {"x:2": {"type": "cut", "cut_left_tokens": [0, 5]}}, Tok(), 9, 2, 16)
    assert cut[0].ids == [0] + lin.store.live[2].span
    q = A.question_item(entry, Tok())
    assert q["answer"] == "d"
    lin.store.live[1].returns.append(Return([0, 5], [7, 8, 9], F32(1.0), 1, 0))
    rv = A.return_views(lin, 1, 4, 16, 1.0)
    assert len(rv) == 1 and rv[0].ids == [0, 5, 7, 8, 9] and rv[0].start == 2
    assert A.record_bytes(lin.store.live[2]) == 72 + 2 * 4 + 128 + 128 * 3
    assert A.live_cap_for(A.ARMS["F-bytes"], 10, 10_000, lin.store) > 10
    assert A.live_cap_for(A.ARMS["F-uncapped"], 10, 0, lin.store) > 10**6


def test_lexical_day_reads_by_bm25(fixture_model):
    with torch.no_grad():
        fixture_model.port.b0.fill_(-4.0)
    c = DayConstants(tau_open=2.0, tau_same=0.99, epsilon=0.05, jaccard_max=0.5, write_percentile=0.0, returns_required=1,
                     conflict_enabled=False)
    s = Store()
    lex = A.LexDay(fixture_model, s, c, newline_id=9)
    lex.feed_event([100, 101, 102, 103], force_write=True)
    lex.feed_event([200, 201, 202, 203], force_write=True)
    lex.reset_context()
    rep = lex.feed_event([5, 100, 101, 7])
    # tau_open = 2 blocks every address read; BM25 still finds pebble 1 from the shared tokens
    assert any(1 in r for r in rep.read_sets) and not any(2 in r for r in rep.read_sets)
    from neoteny.day import Day

    plain = Day(fixture_model, s, c, newline_id=9)
    assert not any(plain.feed_event([5, 100, 101, 7]).read_sets[i] for i in range(4))


def test_day_key_shares_identical_states():
    a, b = A.Lineage("A", Store()), A.Lineage("B'", Store())
    assert A.day_key(a) == A.day_key(b)
    assert A.day_key(a) != A.day_key(A.Lineage("mass", Store()))
    assert A.day_key(a) != A.day_key(A.Lineage("F-lex", Store()))


def test_day_human_chunks_avoid_the_evaluation_slices():
    """Issue #47: the days' human chunks skip every excluded span, in order, without wrapping."""
    from neoteny.jobsutil import disjoint_chunk_starts

    starts = disjoint_chunk_starts(1000, [(0, 100), (300, 350), (340, 400), (990, 1200)], 64)
    assert starts == [100, 164, 228, 400, 464, 528, 592, 656, 720, 784, 848, 912]
    for s in starts:
        assert all(s + 64 <= a or s >= b for a, b in [(0, 100), (300, 400), (990, 1200)])
    assert disjoint_chunk_starts(200, [], 64) == [0, 64, 128]
