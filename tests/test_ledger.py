import numpy as np

from neoteny.config import DayConstants
from neoteny.ledger import (
    apply_credit,
    beats,
    erase_or_retire,
    evict,
    is_distinct,
    jaccard,
    keep_return,
    resolve,
    sum_f32,
    supersede,
)
from neoteny.store import F32, Flag, Origin, Pebble, Return, Status, Store


def C(**kw):
    base = dict(tau_open=0.0, tau_same=0.9, epsilon=0.1, jaccard_max=0.5, write_percentile=0.5, returns_required=2)
    base.update(kw)
    return DayConstants(**base)


def peb(pid, span=(1, 2, 3), addr=None, created=0, status=Status.QUARANTINE, **kw):
    if addr is None:
        addr = np.zeros(128, np.int8)
        addr[pid % 128] = 127
    return Pebble(pid, created, 0, 0, int(status), 0, [], list(span), np.asarray(addr, np.int8),
                  np.zeros((len(span), 128), np.int8), **kw)


def test_jaccard_and_distinct():
    assert jaccard([1, 2, 3], [1, 2, 3]) == F32(1.0)
    assert jaccard([1, 2, 3], [3, 2, 1]) == F32(0.0)
    assert jaccard([1, 2, 3, 4], [1, 2, 9, 9]) == F32(1 / 5)
    p = peb(1, span=(1, 2, 3, 4))
    assert not is_distinct([1, 2, 3, 4], p, 0.5)
    assert is_distinct([4, 3, 2, 1], p, 0.5)
    p.returns.append(Return([], [4, 3, 2, 1], F32(1), 0, 0))
    assert not is_distinct([4, 3, 2, 1], p, 0.5)


def test_credit_positive_distinct_earns():
    c = C()
    p = peb(1)
    cr = apply_credit(p, F32(0.5), F32(0.4), True, Origin.WORLD, [7], [4, 5, 6], 3, True, c)
    assert cr.outcome == "positive" and p.r == 1 and p.status == Status.EARNED
    assert p.E == F32(0.5) and p.hits == 1 and p.succ == 1 and p.last_hit_day == 3
    assert len(p.returns) == 1 and p.returns[0].tokens == [4, 5, 6]


def test_credit_parent_half_and_r_parent():
    c = C()
    p = peb(1)
    apply_credit(p, F32(0.5), F32(0.4), True, Origin.PARENT, [], [4, 5], 0, False, c)
    assert p.E == F32(0.25) and p.r == 0 and p.r_parent == 1


def test_credit_positive_not_distinct_keeps_quarantine():
    c = C()
    p = peb(1)
    apply_credit(p, F32(0.5), F32(0.4), False, Origin.WORLD, [], [1, 2, 3], 0, False, c)
    assert p.r == 0 and p.status == Status.QUARANTINE and p.E == F32(0.5)


def test_credit_harm_and_idle():
    c = C()
    p = peb(1)
    apply_credit(p, F32(-0.3), F32(0.0), True, Origin.WORLD, [], [9], 0, False, c)
    assert p.h == 1 and p.E == F32(-0.3)
    apply_credit(p, F32(0.05), F32(0.05), True, Origin.WORLD, [], [9], 0, False, c)
    assert p.idle == 1
    # |u| <= eps but need > eps: consulted and needed, but not because of p -> no idle
    apply_credit(p, F32(0.05), F32(0.5), True, Origin.WORLD, [], [9], 0, False, c)
    assert p.idle == 1


def test_keep_best_four_returns():
    p = peb(1)
    for i, rel in enumerate([0.5, 0.1, 0.9, 0.3, 0.7, 0.2]):
        keep_return(p, Return([], [i], F32(rel), i, 0), 4)
    assert [float(r.relief) for r in p.returns] == [F32(0.9), F32(0.7), F32(0.5), F32(0.3)]  # highest first
    keep_return(p, Return([], [9], F32(0.7), 9, 0), 4)  # a tie keeps the older return first
    assert [r.tokens for r in p.returns] == [[2], [4], [9], [0]]


def test_conflict_rule():
    c = C(tau_same=0.9)
    same = np.zeros(128, np.int8)
    same[0] = 127
    old = peb(1, span=(1, 2), addr=same, created=10)
    new = peb(2, span=(1, 3), addr=same, created=20)
    other = peb(3, span=(5, 6), created=5)
    R, pairs = resolve([old, new, other], c)
    assert [p.id for p in R] == [2, 3]  # later date wins
    assert pairs[0][0].id == 2 and pairs[0][1].id == 1
    old.r = 2  # net returns >= R beats a newcomer without
    R, pairs = resolve([old, new, other], c)
    assert [p.id for p in R] == [1, 3]
    # identical spans never conflict
    twin = peb(4, span=(1, 2), addr=same, created=30)
    R, _ = resolve([old, twin], c)
    assert {p.id for p in R} == {1, 4}
    # switched off
    R, pairs = resolve([old, new], C(conflict_enabled=False))
    assert len(R) == 2 and pairs == []


def test_supersede_moves_earned_winner_to_reserve():
    c = C()
    s = Store()
    w = peb(1, created=10, status=Status.EARNED, r=2)
    l = peb(2, created=20, r=0)
    s.add(w)
    s.add(l)
    assert not supersede(s, w, l, c)
    l.r = 2
    assert beats(l, w, 2)
    assert supersede(s, w, l, c)
    assert 1 in s.reserve and s.reserve[1].status == Status.RETIRED and s.reserve[1].has(Flag.SUPERSEDED)
    assert l.supersedes == 1


def test_erase_or_retire():
    c = C()
    s = Store()
    q = peb(1, h=2)
    e = peb(2, h=3, r=1, status=Status.EARNED)
    pin = peb(3, h=5)
    pin.set_flag(Flag.PINNED)
    ok = peb(4, h=1)
    for p in (q, e, pin, ok):
        s.add(p)
    assert erase_or_retire(s, q, c) == "erased" and 1 not in s.live and 1 not in s.reserve
    assert erase_or_retire(s, e, c) == "retired" and s.reserve[2].status == Status.RETIRED
    assert erase_or_retire(s, pin, c) is None and erase_or_retire(s, ok, c) is None


def test_eviction_order():
    c = C(live_cap=3, reserve_cap=1)
    s = Store()
    qneg = peb(1, h=1)  # quarantine, r - h < 0
    q_old = peb(2)
    folded_busy = peb(3, status=Status.EARNED, idle=1)
    folded_busy.set_flag(Flag.FOLDED)
    folded_idle = peb(4, status=Status.EARNED, idle=5)
    folded_idle.set_flag(Flag.FOLDED)
    earned_low = peb(5, status=Status.EARNED, E=F32(0.1))
    earned_high = peb(6, status=Status.EARNED, E=F32(2.0))
    q_new = peb(7)
    for p in (qneg, q_old, folded_busy, folded_idle, earned_low, earned_high, q_new):
        s.add(p)
    done = evict(s, c)
    # quarantine with r - h < 0, then quarantine oldest first, then the idlest folded (to reserve)
    assert [d[0] for d in done[:4]] == [1, 2, 7, 4]
    assert sorted(s.live) == [3, 5, 6] and list(s.reserve) == [4]
    s.add(peb(8, status=Status.EARNED, E=F32(0.0)))
    done = evict(s, c)
    # the remaining folded pebble goes; the reserve cap deletes the oldest by (created_unix, id)
    assert done == [(3, "reserve"), (3, "deleted")]
    assert sorted(s.live) == [5, 6, 8] and list(s.reserve) == [4]
    s.add(peb(9, status=Status.EARNED, E=F32(0.0), created=5))
    done = evict(s, c)
    # earned and unfolded: the lowest E, oldest on ties (8 is older than 9)
    assert done == [(8, "reserve"), (4, "deleted")]


def test_percentile_and_ring():
    s = Store(ring_size=4)
    assert s.percentile(0.5) is None
    for g in [5.0, 1.0, 3.0]:
        s.ring_push(g)
    assert s.percentile(0.5) == 3.0  # sorted [1,3,5], floor(0.5*2)=1
    for g in [7.0, 9.0]:
        s.ring_push(g)  # ring now [9,1,3,7] (5 dropped)
    assert sorted(s.ring_values().tolist()) == [1.0, 3.0, 7.0, 9.0]
    assert s.percentile(0.95) == 7.0  # floor(0.95*3)=2
    assert s.percentile(1.0) == 9.0


def test_sum_f32_is_sequential():
    xs = [1e8, 1.0, -1e8, 1.0]
    assert sum_f32(xs) == F32(1.0)  # (1e8 + 1) rounds to 1e8 in float32, then -1e8, then +1
