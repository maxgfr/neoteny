"""Ledger rules of the day (SPEC §2.5 steps 2-4 and 7): credit, distinctness, conflict winner,
supersession, erase/retire, eviction order. Pure functions over `Pebble` and `Store`.

Arithmetic is float32 where the engine stores float32 (E, relief sums, Jaccard), so that the
same decisions come out of the Rust engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from neoteny.config import DayConstants
from neoteny.store import F32, Flag, Origin, Pebble, Return, Status, Store, inc16, inc32


def sum_f32(xs: Iterable[float]) -> np.float32:
    """Sum in index order, in float32."""
    acc = F32(0.0)
    for x in xs:
        acc = F32(acc + F32(x))
    return acc


def bigrams(tokens: Sequence[int]) -> set[tuple[int, int]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def jaccard(a: Sequence[int], b: Sequence[int]) -> np.float32:
    """Bigram Jaccard |A & B| / |A | B| in float32; 0 when both have no bigram."""
    A, B = bigrams(a), bigrams(b)
    union = len(A | B)
    if union == 0:
        return F32(0.0)
    return F32(F32(len(A & B)) / F32(union))


def is_distinct(event_tokens: Sequence[int], p: Pebble, jaccard_max: float) -> bool:
    """o is distinct from pebble p: bigram Jaccard with its span and every stored return < J_max."""
    jm = F32(jaccard_max)
    if not jaccard(event_tokens, p.span) < jm:
        return False
    return all(jaccard(event_tokens, r.tokens) < jm for r in p.returns)


@dataclass
class Credit:
    pebble: int
    relief: np.float32
    distinct: bool
    outcome: str  # positive | harm | idle | none
    shadow: bool = False


def apply_credit(
    p: Pebble,
    u: np.float32,
    need: np.float32,
    distinct: bool,
    origin: int,
    event_cue: list[int],
    event_tokens: list[int],
    day: int,
    succ_ok: bool,
    c: DayConstants,
    shadow: bool = False,
) -> Credit:
    """Step 2 of the day for one pebble that held mass > mass_floor at some position."""
    eps = F32(c.epsilon)
    p.hits = inc32(p.hits)
    p.last_hit_day = day
    outcome = "none"
    if u > eps:
        cw = F32(c.parent_credit) if origin == Origin.PARENT else F32(1.0)
        p.E = F32(p.E + F32(cw * u))
        outcome = "positive"
        if distinct:
            if origin == Origin.PARENT:
                p.r_parent = inc16(p.r_parent)
            else:
                p.r = inc16(p.r)
            keep_return(p, Return(list(event_cue), list(event_tokens), F32(u), day, int(origin)), c.returns_kept)
            p.idle = 0
            if p.status == Status.QUARANTINE:
                p.status = int(Status.EARNED)
    elif u < -eps:
        p.E = F32(p.E + u)
        p.h = inc16(p.h)
        outcome = "harm"
    elif need <= eps:
        p.idle = inc16(p.idle)
        outcome = "idle"
    if succ_ok:
        p.succ = inc16(p.succ)
    return Credit(p.id, F32(u), distinct, outcome, shadow)


def keep_return(p: Pebble, ret: Return, n_keep: int) -> None:
    """Keep the n_keep returns with the highest relief, highest first (ties: the earlier one stays
    first), the order of the engine and of the PBS1 file (docs/STORE.md)."""
    p.returns.append(ret)
    p.returns.sort(key=lambda r: -float(r.relief))  # stable
    del p.returns[n_keep:]


# ----------------------------------------------------------------- conflict


def date_key(p: Pebble) -> tuple[int, int]:
    return (p.created_unix, p.id)


def beats(a: Pebble, b: Pebble, returns_required: int) -> bool:
    """True if a wins over b in a conflict: net returns >= R first, then the later date."""
    ea, eb = a.net >= returns_required, b.net >= returns_required
    if ea != eb:
        return ea
    return date_key(a) > date_key(b)


def addr_cos(a: np.ndarray, b: np.ndarray) -> np.float32:
    """"Address cosine" of two stored int8 addresses, as the engine computes it: the float32 dot
    product of the dequantised q8 vectors, without renormalisation (consistent with a_t.A_i).
    Two identical codes give |q8(A)|^2, slightly below 1 (about 0.995)."""
    return F32(np.dot(a.astype(np.float32) / F32(127.0), b.astype(np.float32) / F32(127.0)))


def conflict_components(
    cand: list[Pebble], tau_same: float
) -> list[list[Pebble]]:
    """Connected components of the conflict graph over the candidates (address dot >= tau_same and
    different spans). Components are listed in candidate order; singletons included."""
    n = len(cand)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ts = F32(tau_same)
    for i in range(n):
        for j in range(i + 1, n):
            if cand[i].span != cand[j].span and addr_cos(cand[i].addr, cand[j].addr) >= ts:
                parent[find(i)] = find(j)
    comps: dict[int, list[Pebble]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(cand[i])
    return list(comps.values())


def resolve(cand: list[Pebble], c: DayConstants) -> tuple[list[Pebble], list[tuple[Pebble, Pebble]]]:
    """R_t = resolve(cand_t). Returns (read set in candidate order, [(winner, most recent loser)])."""
    if not c.conflict_enabled or len(cand) < 2:
        return list(cand), []
    keep: set[int] = set()
    pairs = []
    for comp in conflict_components(cand, c.tau_same):
        w = comp[0]
        for p in comp[1:]:
            if beats(p, w, c.returns_required):
                w = p
        keep.add(w.id)
        losers = [p for p in comp if p.id != w.id]
        if losers:
            pairs.append((w, max(losers, key=date_key)))
    return [p for p in cand if p.id in keep], pairs


def supersede(store: Store, winner: Pebble, loser: Pebble, c: DayConstants) -> bool:
    """After crediting: if the old loser now wins and the old winner was earned, the old winner is
    marked superseded and retired to the reserve. Returns True if it happened."""
    if winner.id not in store.live or loser.id not in store.live:
        return False
    if beats(loser, winner, c.returns_required) and winner.status == Status.EARNED and not winner.has(Flag.PINNED):
        winner.set_flag(Flag.SUPERSEDED)
        loser.supersedes = winner.id
        store.to_reserve(winner.id, Status.RETIRED)
        return True
    return False


# ----------------------------------------------------------------- erase, evict


def erase_or_retire(store: Store, p: Pebble, c: DayConstants) -> str | None:
    """Step 4: h - r >= erase_margin. Quarantine -> erased; earned -> reserve as retired."""
    if p.id not in store.live or p.has(Flag.PINNED):
        return None
    if p.h - p.r >= c.erase_margin:
        if p.status == Status.QUARANTINE:
            store.erase(p.id, "harm")
            return "erased"
        store.to_reserve(p.id, Status.RETIRED)
        return "retired"
    return None


def evict(store: Store, c: DayConstants) -> list[tuple[int, str]]:
    """Step 7: bring the live store to its cap, then the reserve to its cap. Ties go to the oldest
    pebble by (created_unix, id); the reserve cap deletes the oldest reserve or retired pebble."""
    done = []
    while len(store.live) > c.live_cap:
        live = sorted((p for p in store.live.values() if not p.has(Flag.PINNED)), key=date_key)
        q_neg = [p for p in live if p.status == Status.QUARANTINE and p.net < 0]
        if q_neg:
            store.erase(q_neg[0].id, "evict:quarantine-negative")
            done.append((q_neg[0].id, "erased"))
            continue
        q = [p for p in live if p.status == Status.QUARANTINE]
        if q:
            store.erase(q[0].id, "evict:quarantine-oldest")
            done.append((q[0].id, "erased"))
            continue
        folded = [p for p in live if p.has(Flag.FOLDED)]
        if folded:
            p = min(folded, key=lambda x: (-x.idle, date_key(x)))
            store.to_reserve(p.id, Status.RESERVE)
            done.append((p.id, "reserve"))
            continue
        earned = [p for p in live if p.status == Status.EARNED and not p.has(Flag.FOLDED)]
        if earned:
            p = min(earned, key=lambda x: (float(x.E), date_key(x)))
            store.to_reserve(p.id, Status.RESERVE)
            done.append((p.id, "reserve"))
            continue
        break  # only pinned pebbles left
    while len(store.reserve) > c.reserve_cap:
        oldest = min(store.reserve.values(), key=date_key).id
        store.erase(oldest, "evict:reserve-cap")
        done.append((oldest, "deleted"))
    return done


def expire_parent(store: Store, day: int, c: DayConstants) -> list[int]:
    """Parent pebbles expire after parent_expiry_days unless a world or user return confirmed them."""
    gone = []
    for pid, p in sorted(store.live.items()):
        if p.origin == Origin.PARENT and p.r == 0 and not p.has(Flag.PINNED) and day - p.day >= c.parent_expiry_days:
            store.erase(pid, "parent-expiry")
            gone.append(pid)
    return gone
