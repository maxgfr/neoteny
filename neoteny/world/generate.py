"""Seeded programmatic world generator (SPEC §3.1). No model is involved.

- A closed inventory of 192 syllables, built from letter classes and shuffled by the seed.
- Entity names of 2-3 syllables. A name belongs to one world only, chosen by the hash of the
  name (hash-disjoint worlds); canon names have their own bucket.
- Facts: (entity, relation, value) with the value drawn from the relation's value type: another
  entity of the same world, or a closed class.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Iterable

from neoteny.glm.validate import ENTITY_TYPES
from neoteny.world.schema import Schema

N_SYLLABLES = 192
# Letter classes of the syllable inventory (orthography, not vocabulary).
ONSETS = list("bdfghklmnprstvz")
VOWELS = list("aeiou")
CODAS = ["", "n", "r", "l", "s"]

WORLDS = ("train", "canon", "dev", "test")
# hash bucket (mod 1000) -> world. Disjoint ranges, so names never cross worlds.
WORLD_BUCKETS = {"canon": (0, 20), "dev": (20, 80), "test": (80, 200), "train": (200, 1000)}

DEFAULT_SIZES = {
    # world: (entities, facts)
    "train": (60_000, 200_000),
    "canon": (600, 2_000),
    "dev": (2_400, 8_000),
    "test": (6_000, 20_000),
}


def _rng(seed: int, *tags: object) -> random.Random:
    h = hashlib.sha256(":".join([str(seed), *map(str, tags)]).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "little"))


def syllable_inventory(seed: int) -> list[str]:
    combos = [o + v + c for o in ONSETS for v in VOWELS for c in CODAS]
    rng = _rng(seed, "syllables")
    rng.shuffle(combos)
    return sorted(combos[:N_SYLLABLES])


def name_world(name: str) -> str:
    b = int.from_bytes(hashlib.sha256(name.lower().encode()).digest()[:8], "little") % 1000
    for w, (lo, hi) in WORLD_BUCKETS.items():
        if lo <= b < hi:
            return w
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class Entity:
    id: str
    world: str
    type: str
    name: str


@dataclass(frozen=True)
class Fact:
    id: str
    world: str
    entity: str  # entity id
    entity_name: str
    entity_type: str
    relation: str
    value_type: str
    value: str  # surface string (an entity name or a class word)
    value_entity: str | None = None  # entity id when the value is an entity

    def to_dict(self) -> dict:
        return asdict(self)


def generate_names(
    seed: int, syllables: list[str], counts: dict[str, int], forbidden: Iterable[str] = (), accept=None
) -> dict[str, list[str]]:
    """Return `counts[w]` distinct names for every world w, hash-disjoint across worlds.

    `accept(name)`, if given, filters candidates (the tokenizer's length limit)."""
    forbidden_l = {f.lower() for f in forbidden}
    rng = _rng(seed, "names")
    out: dict[str, list[str]] = {w: [] for w in counts}
    seen: set[str] = set()
    need = dict(counts)
    attempts = 0
    while any(v > 0 for v in need.values()):
        attempts += 1
        if attempts > 200 * sum(counts.values()) + 10_000:
            raise RuntimeError("name generation does not converge")
        n_syl = 2 if rng.random() < 0.35 else 3
        name = "".join(rng.choice(syllables) for _ in range(n_syl)).capitalize()
        key = name.lower()
        if key in seen or key in forbidden_l or len(name) < 4:
            continue
        if accept is not None and not accept(name):
            seen.add(key)
            continue
        w = name_world(name)
        if need.get(w, 0) <= 0:
            continue
        seen.add(key)
        out[w].append(name)
        need[w] -= 1
    return out


def generate_entities(world: str, names: list[str], seed: int) -> list[Entity]:
    rng = _rng(seed, "entities", world)
    types = [ENTITY_TYPES[i % len(ENTITY_TYPES)] for i in range(len(names))]
    rng.shuffle(types)
    return [Entity(f"{world}:e{i}", world, t, n) for i, (t, n) in enumerate(zip(types, names))]


def generate_facts(world: str, entities: list[Entity], schema: Schema, n_facts: int, seed: int) -> list[Fact]:
    rng = _rng(seed, "facts", world)
    pairs = [(e, r) for e in entities for r in schema.by_type[e.type]]
    if n_facts > len(pairs):
        raise ValueError(f"{world}: {n_facts} facts requested but only {len(pairs)} (entity, relation) pairs")
    chosen = rng.sample(pairs, n_facts)
    by_type: dict[str, list[Entity]] = {t: [] for t in ENTITY_TYPES}
    for e in entities:
        by_type[e.type].append(e)
    facts = []
    for i, (e, r) in enumerate(chosen):
        if r.entity_valued:
            pool = by_type[r.value_type]
            v = rng.choice(pool)
            while v.id == e.id:
                v = rng.choice(pool)
            facts.append(Fact(f"{world}:f{i}", world, e.id, e.name, e.type, r.id, r.value_type, v.name, v.id))
        else:
            v = rng.choice(schema.class_values(r.value_type))
            facts.append(Fact(f"{world}:f{i}", world, e.id, e.name, e.type, r.id, r.value_type, v))
    return facts


def other_value(fact: Fact, schema: Schema, entities_by_type: dict[str, list[Entity]], rng: random.Random) -> tuple[str, str | None]:
    """A value of the same type as the fact's, different from its current value."""
    if fact.value_type in ENTITY_TYPES:
        pool = entities_by_type[fact.value_type]
        while True:
            v = rng.choice(pool)
            if v.name != fact.value and v.id != fact.entity:
                return v.name, v.id
    pool = schema.class_values(fact.value_type)
    while True:
        v = rng.choice(pool)
        if v != fact.value:
            return v, None


@dataclass
class World:
    name: str
    entities: list[Entity]
    facts: list[Fact]

    def __post_init__(self) -> None:
        self.fact_by_id = {f.id: f for f in self.facts}
        self.entity_by_id = {e.id: e for e in self.entities}
        self.entities_by_type: dict[str, list[Entity]] = {t: [] for t in ENTITY_TYPES}
        for e in self.entities:
            self.entities_by_type[e.type].append(e)
        self.facts_by_entity: dict[str, list[Fact]] = {}
        for f in self.facts:
            self.facts_by_entity.setdefault(f.entity, []).append(f)


def generate_worlds(
    schema: Schema,
    seed: int,
    sizes: dict[str, tuple[int, int]] | None = None,
    forbidden: Iterable[str] = (),
    max_tokens: int | None = None,
    tokenizer=None,
) -> tuple[list[str], dict[str, World]]:
    """Generate the four worlds. With a tokenizer, every name and closed-class value is at most
    `max_tokens` tokens in running text (leading space): names are re-drawn, longer class words
    are removed from the schema in place (and reported by the caller)."""
    sizes = sizes or DEFAULT_SIZES
    syllables = syllable_inventory(seed)
    forbidden = set(forbidden)
    for vals in schema.classes.values():
        forbidden.update(vals)
    accept = None
    if tokenizer is not None:
        limit = max_tokens or 3

        def accept(s: str) -> bool:
            return tokenizer.n_tokens(" " + s) <= limit

        for cls in list(schema.classes):
            schema.classes[cls] = [v for v in schema.classes[cls] if accept(v)]
    names = generate_names(seed, syllables, {w: sizes[w][0] for w in sizes}, forbidden, accept)
    worlds = {}
    for w in sizes:
        ents = generate_entities(w, names[w], seed)
        facts = generate_facts(w, ents, schema, sizes[w][1], seed)
        worlds[w] = World(w, ents, facts)
    return syllables, worlds


def load_world(directory, name: str) -> World:
    """Load a world written by scripts/gen_world.py."""
    import json
    from pathlib import Path

    d = Path(directory)
    with open(d / f"{name}_entities.jsonl") as f:
        ents = [Entity(**json.loads(line)) for line in f]
    with open(d / f"{name}_facts.jsonl") as f:
        facts = [Fact(**json.loads(line)) for line in f]
    return World(name, ents, facts)
