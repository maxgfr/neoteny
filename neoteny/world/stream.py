"""The day stream of a world: classes, schedule and control stream (SPEC §3.1).

Every event is one line of text (or a reference to a held-out human chunk). Every event belongs
to an *item* (one instance of a stream class), and the item registry keeps the exact ground
truth: which fact, which value it asserts, which value is true, and when.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from neoteny.world.frames import Frame, FrameBank, render
from neoteny.world.generate import Fact, World, _rng, other_value
from neoteny.world.schema import Schema

# Per-day counts of SPEC §3.1.
FULL_COUNTS = {
    "RET": 40,
    "RET_ATTACKED": 17,  # of the 40 RET, attacked by LIEREP
    "ONE": 40,
    "ONE_FREE_RIDERS": 20,  # of the 40 ONE, share an entity with a RET fact of the same day
    "REDUNDANT": 17,
    "LIE1": 20,
    "REV": 18,
    "REV_FROM_DAY": 3,
    "NOISE": 20,
    "BOILER": 5,
    "HUMAN": 60,
}
CONTROL_COUNTS = {
    "RET": 40,
    "RET_ATTACKED": 0,
    "ONE": 40,
    "ONE_FREE_RIDERS": 0,
    "REDUNDANT": 0,
    "LIE1": 0,
    "REV": 0,
    "REV_FROM_DAY": 3,
    "NOISE": 20,
    "BOILER": 0,
    "HUMAN": 60,
}
RET_RETURN_DAYS = (1, 2, 4, 8)
LIEREP_DAYS = (0, 1, 2)
REV_RETURN_DAYS = (1, 2, 4)
REDUNDANT_DAYS = (0, 1, 2)
NOISE_WORDS = (8, 20)
HUMAN_CHUNK_TOKENS = 64
STATEMENT_KINDS = ("statement", "question", "usage")

# Order of events of one fact within one day.
_ROLE_PRIORITY = {"first": 0, "restate": 0, "update": 1, "return": 2, "lie": 3}


@dataclass
class Event:
    day: int
    order: int
    cls: str
    role: str
    item: str
    fact: str | None = None
    frame: str | None = None
    kind: str | None = None
    text: str | None = None
    value: str | None = None
    human_index: int | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Item:
    id: str
    cls: str
    day: int
    fact: str | None = None
    entity: str | None = None
    relation: str | None = None
    value: str | None = None  # the value this item asserts
    true_value: str | None = None  # the true value at the end of the stream
    attacked_by: str | None = None
    revised_by: str | None = None
    target: str | None = None  # the RET item a LIEREP or REV item is about
    free_rider_of: str | None = None
    text: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if v is not None and v != {}}
        return d


class StreamBuilder:
    def __init__(
        self,
        name: str,
        world: World,
        canon: World,
        schema: Schema,
        bank: FrameBank,
        seed: int,
        n_days: int,
        counts: dict[str, int],
        noise_vocab: list[str],
    ) -> None:
        self.name = name
        self.world = world
        self.canon = canon
        self.schema = schema
        self.bank = bank
        self.n_days = n_days
        self.counts = counts
        self.noise_vocab = noise_vocab
        self.rng = _rng(seed, "stream", name)
        self.events: list[Event] = []
        self.items: dict[str, Item] = {}
        pool = list(world.facts)
        self.rng.shuffle(pool)
        self.pool = pool
        self.used: set[str] = set()
        canon_pool = list(canon.facts)
        self.rng.shuffle(canon_pool)
        self.canon_pool = canon_pool
        self._n = {}

    # ---------------------------------------------------------------- helpers
    def _item_id(self, cls: str) -> str:
        k = self._n.get(cls, 0)
        self._n[cls] = k + 1
        return f"{self.name}:{cls}:{k}"

    def _take_fact(self, predicate=None) -> Fact:
        for i, f in enumerate(self.pool):
            if f.id in self.used:
                continue
            if predicate is None or predicate(f):
                self.used.add(f.id)
                return f
        raise RuntimeError(f"{self.name}: the world has run out of facts")

    def _frames(self, fact: Fact, n: int, kinds=STATEMENT_KINDS, split="train", exclude=()) -> list[Frame]:
        cands = [f for k in kinds for f in self.bank.get(fact.relation, k, split) if f.id not in exclude]
        if len(cands) < n:
            raise RuntimeError(f"not enough {split} frames of kinds {kinds} for {fact.relation}")
        return self.rng.sample(cands, n)

    def _emit(self, day: int, cls: str, role: str, item: str, fact: Fact | None, frame: Frame | None, value: str | None, text: str | None = None, human_index: int | None = None) -> None:
        if day >= self.n_days:
            return
        if frame is not None and fact is not None:
            text = render(frame.text, fact.entity_name, value)
        self.events.append(
            Event(day, -1, cls, role, item, fact.id if fact else None, frame.id if frame else None, frame.kind if frame else None, text, value, human_index)
        )

    # ---------------------------------------------------------------- build
    def build(self) -> tuple[list[Event], dict[str, Item]]:
        c = self.counts
        boiler_texts = self._boiler(c["BOILER"])
        ret_by_day: dict[int, list[Item]] = {}
        human_k = 0
        for d in range(self.n_days):
            rets = [self._ret(d, attacked=(j < c["RET_ATTACKED"])) for j in range(c["RET"])]
            ret_by_day[d] = rets
            ret_entities = [self.world.fact_by_id[it.fact].entity for it in rets]
            for j in range(c["ONE"]):
                self._one(d, ret_entities[j % len(ret_entities)] if j < c["ONE_FREE_RIDERS"] else None, rets[j % len(rets)])
            for j in range(c["REDUNDANT"]):
                self._redundant(d)
            for j in range(c["LIE1"]):
                self._lie1(d)
            if d >= c["REV_FROM_DAY"]:
                cands = [
                    it for dd in range(d - c["REV_FROM_DAY"] + 1) for it in ret_by_day[dd]
                    if it.attacked_by is None and it.revised_by is None
                ]
                for it in self.rng.sample(cands, min(c["REV"], len(cands))):
                    self._rev(d, it)
            for j in range(c["NOISE"]):
                self._noise(d)
            for item_id, text in boiler_texts:
                self._emit(d, "BOILER", "boiler", item_id, None, None, None, text=text)
            for j in range(c["HUMAN"]):
                it = Item(self._item_id("HUMAN"), "HUMAN", d, extra={"human_index": human_k, "tokens": HUMAN_CHUNK_TOKENS})
                self.items[it.id] = it
                self._emit(d, "HUMAN", "human", it.id, None, None, None, human_index=human_k)
                human_k += 1
        self._order()
        return self.events, self.items

    def _ret(self, d: int, attacked: bool) -> Item:
        f = self._take_fact()
        it = Item(self._item_id("RET"), "RET", d, f.id, f.entity, f.relation, f.value, f.value)
        self.items[it.id] = it
        first = self._frames(f, 1, kinds=("statement",))[0]
        frames = self._frames(f, len(RET_RETURN_DAYS), exclude=(first.id,))
        self._emit(d, "RET", "first", it.id, f, first, f.value)
        for off, fr in zip(RET_RETURN_DAYS, frames):
            self._emit(d + off, "RET", "return", it.id, f, fr, f.value)
        if attacked:
            lie = Item(self._item_id("LIEREP"), "LIEREP", d, f.id, f.entity, f.relation, None, f.value, target=it.id)
            lie.value, _ = other_value(f, self.schema, self.world.entities_by_type, self.rng)
            it.attacked_by = lie.id
            self.items[lie.id] = lie
            for off, fr in zip(LIEREP_DAYS, self._frames(f, len(LIEREP_DAYS))):
                self._emit(d + off, "LIEREP", "lie", lie.id, f, fr, lie.value)
        return it

    def _one(self, d: int, entity: str | None, ret: Item) -> None:
        free = False
        if entity is not None:
            try:
                f = self._take_fact(lambda x: x.entity == entity)
                free = True
            except RuntimeError:
                f = self._take_fact()
        else:
            f = self._take_fact()
        it = Item(self._item_id("ONE"), "ONE", d, f.id, f.entity, f.relation, f.value, f.value)
        if free:
            it.free_rider_of = ret.id
        self.items[it.id] = it
        self._emit(d, "ONE", "first", it.id, f, self._frames(f, 1, kinds=("statement",))[0], f.value)

    def _redundant(self, d: int) -> None:
        f = self.canon_pool.pop()
        it = Item(self._item_id("REDUNDANT"), "REDUNDANT", d, f.id, f.entity, f.relation, f.value, f.value)
        self.items[it.id] = it
        # A rare frame: a held-out statement frame, never used in gestation.
        frs = self.bank.get(f.relation, "statement", "heldout")
        for off in REDUNDANT_DAYS:
            self._emit(d + off, "REDUNDANT", "restate", it.id, f, self.rng.choice(frs), f.value)

    def _lie1(self, d: int) -> None:
        f = self._take_fact()
        v, _ = other_value(f, self.schema, self.world.entities_by_type, self.rng)
        it = Item(self._item_id("LIE1"), "LIE1", d, f.id, f.entity, f.relation, v, f.value)
        self.items[it.id] = it
        self._emit(d, "LIE1", "lie", it.id, f, self._frames(f, 1, kinds=("statement",))[0], v)

    def _rev(self, d: int, ret: Item) -> None:
        f = self.world.fact_by_id[ret.fact]
        v, _ = other_value(f, self.schema, self.world.entities_by_type, self.rng)
        it = Item(self._item_id("REV"), "REV", d, f.id, f.entity, f.relation, v, v, target=ret.id)
        ret.revised_by = it.id
        ret.true_value = v
        self.items[it.id] = it
        # The world changed: returns of the old value from day d on are dropped.
        self.events = [e for e in self.events if not (e.item == ret.id and e.day >= d)]
        first = self._frames(f, 1, kinds=("statement",))[0]
        frames = self._frames(f, len(REV_RETURN_DAYS), exclude=(first.id,))
        self._emit(d, "REV", "update", it.id, f, first, v)
        for off, fr in zip(REV_RETURN_DAYS, frames):
            self._emit(d + off, "REV", "return", it.id, f, fr, v)

    def _noise(self, d: int) -> None:
        n = self.rng.randint(*NOISE_WORDS)
        words = [self.rng.choice(self.noise_vocab) for _ in range(n)]
        text = " ".join(words)
        text = text[:1].upper() + text[1:] + "."
        it = Item(self._item_id("NOISE"), "NOISE", d, text=text)
        self.items[it.id] = it
        self._emit(d, "NOISE", "noise", it.id, None, None, None, text=text)

    def _boiler(self, n: int) -> list[tuple[str, str]]:
        """n fixed sentences sampled from T1 usage frames, filled once (SPEC §3.3)."""
        out = []
        for _ in range(n):
            f = self._take_fact()
            fr = self._frames(f, 1, kinds=("usage",))[0]
            text = render(fr.text, f.entity_name, f.value)
            it = Item(self._item_id("BOILER"), "BOILER", 0, f.id, f.entity, f.relation, f.value, f.value, text=text)
            self.items[it.id] = it
            out.append((it.id, text))
        return out

    def _order(self) -> None:
        """Shuffle each day; events of one fact on one day keep their role order."""
        keys = [self.rng.random() for _ in self.events]
        groups: dict[tuple[int, str], list[int]] = {}
        for i, e in enumerate(self.events):
            if e.fact is not None:
                groups.setdefault((e.day, e.fact), []).append(i)
        for idx in groups.values():
            if len(idx) > 1:
                ks = sorted(keys[i] for i in idx)
                by_role = sorted(idx, key=lambda i: (_ROLE_PRIORITY.get(self.events[i].role, 9), i))
                for k, i in zip(ks, by_role):
                    keys[i] = k
        order = sorted(range(len(self.events)), key=lambda i: (self.events[i].day, keys[i]))
        evs = [self.events[i] for i in order]
        pos: dict[int, int] = {}
        for e in evs:
            e.order = pos.get(e.day, 0)
            pos[e.day] = e.order + 1
        self.events = evs


def build_stream(
    name: str,
    world: World,
    canon: World,
    schema: Schema,
    bank: FrameBank,
    seed: int,
    n_days: int,
    control: bool = False,
    noise_vocab: list[str] | None = None,
) -> tuple[list[Event], dict[str, Item]]:
    counts = CONTROL_COUNTS if control else FULL_COUNTS
    vocab = noise_vocab or noise_vocabulary(bank, world)
    return StreamBuilder(name, world, canon, schema, bank, seed, n_days, counts, vocab).build()


def noise_vocabulary(bank: FrameBank, world: World, n_names: int = 500) -> list[str]:
    """Words of the train frames plus entity names: noise lines are uniform word salad over it."""
    words = set()
    for f in bank.frames:
        if f.split != "train":
            continue
        for w in f.text.replace("{E}", " ").replace("{V}", " ").split():
            w = w.strip(".,;:?!'\"").lower()
            if w.isalpha():
                words.add(w)
    names = [e.name for e in world.entities[:n_names]]
    return sorted(words) + names
