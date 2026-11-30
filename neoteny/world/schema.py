"""Relation schema and closed classes of the world (SPEC §3.1).

The relations and the closed-class word lists come from GLM task T0 and are committed under
`neoteny/world/assets/`. Numbers 1-99 are generated here. The eight entity types are declared by
the specification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from neoteny.glm.validate import CLOSED_CLASSES, ENTITY_TYPES

ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class Relation:
    id: str
    subject_type: str
    value_type: str
    canonical_statement: str
    canonical_question: str

    @property
    def entity_valued(self) -> bool:
        return self.value_type in ENTITY_TYPES


@dataclass
class Schema:
    relations: list[Relation]
    classes: dict[str, list[str]]  # colour, month, craft, number

    def __post_init__(self) -> None:
        self.by_id = {r.id: r for r in self.relations}
        self.by_type = {t: [r for r in self.relations if r.subject_type == t] for t in ENTITY_TYPES}

    def class_values(self, value_type: str) -> list[str]:
        return self.classes[value_type]

    @property
    def entity_types(self) -> list[str]:
        return list(ENTITY_TYPES)


def load_schema(assets: str | Path = ASSETS) -> Schema:
    assets = Path(assets)
    rels = json.loads((assets / "relations.json").read_text())["relations"]
    relations = [Relation(**r) for r in rels]
    classes = json.loads((assets / "classes.json").read_text())
    classes = dict(classes)
    classes["number"] = [str(i) for i in range(1, 100)]
    for c in CLOSED_CLASSES:
        if c not in classes:
            raise ValueError(f"closed class {c!r} missing from {assets / 'classes.json'}")
    if len(relations) != 40 or len({r.id for r in relations}) != 40:
        raise ValueError("the schema must hold 40 distinct relations")
    return Schema(relations, classes)


def load_world_schema(world_dir: str | Path, assets: str | Path = ASSETS) -> Schema:
    """The schema as a generated world used it: closed classes restricted to the words that passed
    the tokenizer's length limit (`classes_used.json` written by scripts/gen_world.py)."""
    schema = load_schema(assets)
    p = Path(world_dir) / "classes_used.json"
    if p.exists():
        used = json.loads(p.read_text())["classes"]
        for c, vals in used.items():
            schema.classes[c] = list(vals)
    return schema
