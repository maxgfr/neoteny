"""Prompts of the GLM data tasks T0, T1, T2 (SPEC §3.3).

The prompts describe the format of what is wanted; they contain no example data, so every
relation, word and frame in the world comes from GLM.
"""

from __future__ import annotations

import json
from functools import partial

from neoteny.glm.validate import (
    CLOSED_CLASSES,
    ENTITY_TYPES,
    VALUE_TYPES,
    validate_class_words,
    validate_frames,
    validate_paraphrase,
    validate_relations,
    validate_visitor_items,
)

# ---------------------------------------------------------------------- T0

RELATIONS_PER_TYPE = 5  # 8 types x 5 = 40 relations
RELATIONS_ASKED = 8  # oversampled; the first 5 valid ones (in reply order) are kept

CLASS_SPECS = {
    # class -> (words asked, words kept, description used in the prompt)
    "colour": (16, 12, "basic colour names, as one lowercase word each"),
    "month": (12, 12, "the names of the twelve months of the year in calendar order, capitalised"),
    "craft": (
        56,
        40,
        "crafts or trades practised in a pre-industrial village, each as one lowercase noun "
        "naming the activity (the word must complete the sentence 'Her craft is ___.')",
    ),
}

_ENTITY_GLOSS = {
    "person": "a person",
    "town": "a town",
    "river": "a river",
    "guild": "a guild of craftspeople",
    "ship": "a sailing ship",
    "festival": "a yearly festival",
    "tool": "a named tool or heirloom object",
    "creature": "a named animal or creature",
}


def relations_prompt(subject_type: str) -> str:
    vt = ", ".join(VALUE_TYPES)
    return f"""Propose relations for a fictional pre-industrial world.

For the entity type "{subject_type}" ({_ENTITY_GLOSS[subject_type]}), give {RELATIONS_ASKED} different relations. Each relation links one entity of that type to exactly one value. The value type must be one of: {vt}.
- An entity type ({", ".join(ENTITY_TYPES)}) means the value is the invented name of another entity of that type.
- "colour" is a colour word, "number" is a whole number from 1 to 99, "month" is a month of the year, "craft" is a trade or craft.
Use a variety of value types. Every relation must be a stable fact with a single answer.

For each relation write:
- "id": "{subject_type}." followed by a short snake_case name,
- "subject_type": "{subject_type}",
- "value_type": one of the value types above,
- "canonical_statement": one plain English sentence stating the fact, with the placeholder {{E}} for the entity name and {{V}} for the value,
- "canonical_question": one English question asking for the value, containing {{E}}, followed by a space and its answer written as {{V}} and a full stop.
Each sentence must contain {{E}} exactly once and {{V}} exactly once, use only ASCII, contain no digits and no proper nouns other than the placeholders.

Reply with JSON only, no comment, in this form:
{{"relations": [{{"id": "...", "subject_type": "{subject_type}", "value_type": "...", "canonical_statement": "...", "canonical_question": "... ? {{V}}."}}]}}"""


def class_prompt(cls: str) -> str:
    n_ask, _, desc = CLASS_SPECS[cls]
    return f"""List {n_ask} common English words for the class "{cls}": {desc}.
Each word must be a single common dictionary word made of letters only, with no spaces, hyphens or digits, and all words must be different.

Reply with JSON only, no comment, in this form:
{{"class": "{cls}", "words": ["...", "..."]}}"""


def t0_jobs() -> list:
    """(key, prompt, validator) for every T0 call."""
    jobs = []
    for et in ENTITY_TYPES:
        jobs.append(
            (f"relations:{et}", relations_prompt(et), partial(validate_relations, subject_type=et, n_min=RELATIONS_PER_TYPE))
        )
    for cls, (_, keep, _) in CLASS_SPECS.items():
        jobs.append((f"class:{cls}", class_prompt(cls), partial(validate_class_words, cls=cls, n_min=keep)))
    return jobs


# ---------------------------------------------------------------------- T1

FRAMES_PER_CALL = 10
# kind -> number of calls per relation (x 10 frames each)
FRAME_CALLS = {"statement": 3, "question": 3, "reversed": 1, "usage": 1}
MIN_VALID_FRAMES = 7

_KIND_TEXT = {
    "statement": "statements that express the fact directly",
    "question": (
        "questions that ask for the value, each followed by a space and its answer written as "
        "{V} and a full stop (the sentence must end with '? {V}.')"
    ),
    "reversed": (
        "reversed questions that ask which entity has the value, each followed by a space and its "
        "answer written as {E} and a full stop (the sentence must end with '? {E}.'); "
        "the question itself contains {V}"
    ),
    "usage": (
        "sentences about something else that mention the fact only in passing, "
        "as part of a small everyday scene"
    ),
}

# Style hints that keep repeated calls for the same relation and kind apart.
_BATCH_STYLE = [
    "Keep them short and plain.",
    "Use varied sentence openings and word order.",
    "Use a different verb or turn of phrase in each one, some longer with a subordinate clause.",
]


def frames_prompt(relation: dict, kind: str, batch: int) -> str:
    style = _BATCH_STYLE[batch % len(_BATCH_STYLE)]
    vt = relation["value_type"]
    vdesc = (
        f"the invented name of a {vt}" if vt in ENTITY_TYPES else {
            "colour": "a colour word",
            "number": "a whole number",
            "month": "a month of the year",
            "craft": "a craft or trade",
        }[vt]
    )
    return f"""Here is a relation of a fictional pre-industrial world and its canonical sentence.
Relation: {relation["id"]}
Canonical sentence: {relation["canonical_statement"]}
{{E}} stands for the invented name of the {relation["subject_type"]}, and {{V}} stands for {vdesc}.

Write {FRAMES_PER_CALL} different English sentences of this kind: {_KIND_TEXT[kind]}.
Keep the placeholders {{E}} and {{V}}: each sentence contains {{E}} exactly once and {{V}} exactly once.
Use only ASCII, at most 24 words, no digits, and no names or proper nouns other than the placeholders. {style} (set {batch + 1})

Reply with JSON only, no comment, in this form:
{{"relation": "{relation["id"]}", "kind": "{kind}", "frames": ["...", "..."]}}"""


def t1_jobs(relations: list[dict]) -> list:
    jobs = []
    for rel in relations:
        for kind, n_calls in FRAME_CALLS.items():
            for b in range(n_calls):
                jobs.append(
                    (
                        f"frames:{rel['id']}:{kind}:{b}",
                        frames_prompt(rel, kind, b),
                        partial(validate_frames, relation=rel["id"], kind=kind, n_min=MIN_VALID_FRAMES),
                    )
                )
    return jobs


# ---------------------------------------------------------------------- T2


def paraphrase_prompt(fact_sentence: str, entity: str, value: str) -> str:
    return f"""Rewrite this fact in your own words as one statement and one question with its answer. Keep the two names exactly as written.
Fact: {fact_sentence}
Names to keep exactly: {json.dumps(entity)} and {json.dumps(value)}.
The statement must contain both names. The question must contain {json.dumps(entity)}, must not contain the answer, and must end with a question mark. The answer is exactly {json.dumps(value)}.

Reply with JSON only, no comment, in this form:
{{"statement": "...", "question": "...?", "answer": "..."}}"""


def t2_jobs(facts: list[dict]) -> list:
    """facts: dicts with keys id, sentence, entity, value."""
    return [
        (
            f"paraphrase:{f['id']}",
            paraphrase_prompt(f["sentence"], f["entity"], f["value"]),
            partial(validate_paraphrase, entity=f["entity"], value=f["value"]),
        )
        for f in facts
    ]


__all__ = [
    "CLASS_SPECS",
    "CLOSED_CLASSES",
    "FRAME_CALLS",
    "RELATIONS_PER_TYPE",
    "t0_jobs",
    "t1_jobs",
    "t2_jobs",
]


# ---------------------------------------------------------------------- visitor probe (M6)

VISITOR_ITEMS_PER_PROMPT = 10
VISITOR_MIN_VALID = 6

# Each prompt asks for one everyday topic in one typing style, so the set covers many topics and
# many ways of typing. 16 topics x 2 styles = 32 prompts of 10 items.
VISITOR_TOPICS = [
    "where family members live (siblings, parents, grandparents, cousins)",
    "pets: their names, kinds and colours",
    "jobs and workplaces of the visitor and of people they know",
    "favourite things: food, colour, song, film, season",
    "hobbies, clubs and teams the visitor or their friends belong to",
    "friends and neighbours: their names and what they do",
    "trips and holidays: places visited or planned, and when",
    "birthdays, anniversaries and other dates (months or days of the week)",
    "home and garden: rooms, plants, furniture, objects kept somewhere",
    "vehicles and getting around: car, bike, bus line, the way to work",
    "school and learning: teachers, subjects, languages, instruments",
    "children and grandchildren: names, ages, schools, activities",
    "objects with a story: gifts, heirlooms, where something is kept",
    "weekly routine: what happens on which day, where, with whom",
    "food and cooking: recipes, a café or shop the visitor likes, a dish someone makes",
    "childhood: hometown, first pet, best friend, first job",
]
VISITOR_STYLES = [
    "carefully written: capital letters and a final full stop, questions starting with what, where, who, which "
    "or when",
    "typed quickly in a chat box: often all lowercase, sometimes no final full stop, contractions such as "
    "\"what's\" or \"whats\", and some facts starting with words like \"remember that\", \"note:\" or \"fyi\"",
]


def visitor_prompt(topic: str, style: str, n: int = VISITOR_ITEMS_PER_PROMPT) -> str:
    return f"""A small language model in a web page keeps a memory of what visitors tell it. A visitor types a short fact about their own life, and later asks a question to check that the model remembers it. Write {n} such pairs, the way real visitors would type them.

Topic: {topic}.
Typing style: {style}.

Rules for each pair:
- "fact": one sentence in the first person (with I, my, we or our) stating one concrete fact, 3 to 20 words. Use everyday English. Invent first names, pet names and place names freely, from many cultures and languages; use real town or country names if you like. No famous people, no street addresses, no phone numbers or e-mail addresses, nothing about health.
- "question": what the same visitor would type later to check the model remembers, 2 to 12 words, ending with "?". It must not contain the answer.
- "answer": the words of the fact that answer the question, copied exactly from the fact (same spelling and capitals), 1 to 3 words, without final punctuation. The answer must not be a pronoun.
- Every pair is about a different fact; vary the sentence shapes, the verbs and the question words.

Reply with JSON only, in this format:
{{"items": [{{"fact": "...", "question": "...", "answer": "..."}}, ...]}}"""


def visitor_jobs():
    for ti, topic in enumerate(VISITOR_TOPICS):
        for si, style in enumerate(VISITOR_STYLES):
            yield (f"visitor:{ti:02d}:{si}", visitor_prompt(topic, style),
                   partial(validate_visitor_items, n_min=VISITOR_MIN_VALID))
