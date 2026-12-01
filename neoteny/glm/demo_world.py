"""GLM 5.3 flash tasks of the visitor-style world of the demo build (issue #24, exploratory).

GLM writes *frames* (sentences with slots) and *slot vocabularies*, never finished items: the
items are rendered programmatically (`neoteny.demo.world`), so every gold answer is a slot value
copied verbatim into the fact.

Three tasks, run in this order (`scripts/glm_demo_world.py`):

- **relations**: for each of 8 everyday categories, 6 personal relations a visitor might tell the
  demo about (`{"relations": [{"id", "subject", "value_class", "description", "example_fact",
  "example_question", "example_answer"}]}`). The subject is one of `SUBJECTS`; the value class is
  one of `VALUE_CLASSES`.
- **vocabulary**: words or short phrases of one slot class (`{"class": ..., "values": [...]}`): the
  value classes and the subject classes `kin` and `animal`. Names and towns are asked by world
  region so that they come from many cultures.
- **frames**: for one relation, one kind and one typing style, sentences with slots
  (`{"frames": [...]}`). Kinds: `fact` (first-person statement, one `{value}`), `question` (no
  `{value}`, ends with `?`), `correction` (a later message that changes the value: one `{value}`),
  `reversed` (a question that contains `{value}` and asks for the person or the pet).

Slots: `{value}` (the relation's value class); `{kin}` and `{name}` (a person: a role word such as
"sister" or "colleague", and a first name); `{animal}` and `{pet}` (a pet: its kind and its name).
"""

from __future__ import annotations

import re
from functools import partial
from typing import Any

# ---------------------------------------------------------------------- inventory

SUBJECTS = {
    "me": "the visitor themselves (I, my)",
    "we": "the visitor's household or family as a group (we, our)",
    "person": "someone the visitor knows: a relative, friend, neighbour or colleague",
    "pet": "one of the visitor's pets",
}

# value classes GLM may choose from (the slot {value}); each gets a vocabulary
VALUE_CLASSES = {
    "first_name": "a person's first name",
    "pet_name": "a pet's name",
    "city": "a real town or city anywhere in the world",
    "country": "a real country",
    "job": "a job or occupation, 1 to 3 words (nurse, bus driver)",
    "workplace": "a kind of workplace, 1 to 3 words (a bakery, the hospital, a bike shop)",
    "colour": "a colour",
    "food": "a food or dish, 1 to 3 words",
    "drink": "a drink, 1 to 3 words",
    "animal": "a kind of animal",
    "sport": "a sport",
    "instrument": "a musical instrument",
    "language": "a language",
    "school_subject": "a school or university subject",
    "hobby": "a hobby, as a noun, 1 to 3 words (pottery, chess, bird watching)",
    "activity": "something someone does, as a verb phrase in the third person, 2 to 3 words (bakes bread, plays chess)",
    "month": "a month of the year",
    "weekday": "a day of the week",
    "number": "a whole number from 2 to 99 written in digits",
    "time_of_day": "a time of day, 1 to 3 words (7 am, noon, half past six)",
    "place_at_home": "a place in a home where things are kept, 1 to 3 words (the attic, the blue drawer)",
    "shop_or_cafe": "an invented name of a small shop, cafe or restaurant, 1 to 3 words",
    "school_or_club": "an invented name of a school, club or team, 1 to 3 words",
    "title": "an invented title of a book, film or song, 1 to 3 words",
    "music_genre": "a music genre",
    "vehicle": "a vehicle, 1 to 3 words (a red scooter, an old van)",
    "plant": "a flower, tree or garden plant",
    "season": "a season of the year",
    "object": "an object someone owns or was given, 1 to 3 words (a silver watch, the old piano)",
    "event": "a kind of event or occasion, 1 to 3 words (a wedding, the school fair)",
}

SUBJECT_CLASSES = {
    "kin": "a word for someone a person knows, used after \"my\": relatives, friends, neighbours, colleagues "
           "(sister, grandfather, best friend, flatmate, boss), 1 to 2 words, lowercase",
    "animal": "a kind of pet animal, used after \"my\" (dog, cat, parrot), 1 to 2 words, lowercase",
}

RELATION_CATEGORIES = [
    "family members: where they live, where they work and what they do",
    "pets: their names, kinds, colours, ages, food and habits",
    "birthdays, anniversaries, appointments and other dates",
    "favourite things and preferences: food, drinks, colours, music, films, books, seasons",
    "jobs, workplaces, colleagues and the way to work",
    "hobbies, sports, clubs, instruments and languages",
    "schools, studies, teachers and children's activities",
    "plans, trips, weekly routines and the household (where things are kept, what happens on which day)",
]
RELATIONS_PER_CALL = 6

# vocabulary calls: (class, hint, n); names and towns by region for diversity
NAME_REGIONS = ["Western and Northern Europe", "Southern and Eastern Europe", "West, East and Southern Africa",
                "North Africa and the Middle East", "South Asia", "East and South-East Asia",
                "Latin America and the Caribbean", "North America and Oceania"]
CITY_REGIONS = ["Europe", "Africa", "Asia", "the Americas", "the Middle East and Oceania"]


def vocabulary_calls() -> list[tuple[str, str, str, int]]:
    """(key, class, extra hint, number of values) of every vocabulary call."""
    calls = []
    for i, r in enumerate(NAME_REGIONS):
        calls.append((f"vocab:first_name:{i}", "first_name", f"common first names from {r}, women's and men's", 40))
    for i, r in enumerate(CITY_REGIONS):
        calls.append((f"vocab:city:{i}", "city", f"towns and cities of {r}, large and small", 40))
    for i, r in enumerate(["dogs and cats", "small pets and birds", "pets in many languages and cultures"]):
        calls.append((f"vocab:pet_name:{i}", "pet_name", f"names people give to {r}", 40))
    for cls in VALUE_CLASSES:
        if cls in ("first_name", "city", "pet_name"):
            continue
        n = {"month": 12, "weekday": 7, "season": 4, "colour": 30, "number": 40}.get(cls, 40)
        calls.append((f"vocab:{cls}:0", cls, "", n))
        if cls in ("shop_or_cafe", "school_or_club", "title", "object", "activity", "food", "job"):
            calls.append((f"vocab:{cls}:1", cls, "different from the most obvious ones", n))
    for cls in SUBJECT_CLASSES:
        calls.append((f"vocab:{cls}:0", cls, "", 40 if cls == "kin" else 25))
    return calls


STYLES = {
    "careful": "carefully written: capital letter at the start, a final full stop for facts, questions starting "
               "with what, where, who, which, when, how or whose",
    "quick": "typed quickly in a chat box: all lowercase, often no final full stop, contractions without "
             "apostrophes (whats, im, dont), short words (bc, tmrw, pls), and some facts starting with \"fyi\", "
             "\"btw\", \"note:\" or \"remember that\"",
}
FRAME_KINDS = ("fact", "question", "correction", "reversed")
FRAMES_PER_CALL = {"fact": 10, "question": 10, "correction": 8, "reversed": 8}


# ---------------------------------------------------------------------- prompts


def relations_prompt(category: str, n: int = RELATIONS_PER_CALL) -> str:
    classes = "\n".join(f"- {k}: {v}" for k, v in VALUE_CLASSES.items())
    subjects = "\n".join(f"- {k}: {v}" for k, v in SUBJECTS.items())
    return f"""A small language model in a web page keeps a memory of what visitors tell it about their own life. We are listing the kinds of personal facts visitors tell it.

Category: {category}.

Propose {n} different kinds of facts (relations) of this category. Each relation links a subject to one value.

Subjects (choose one per relation):
{subjects}

Value classes (choose one per relation):
{classes}

For each relation give:
- "id": a short snake_case name (for example "relative_city");
- "subject": one of me, we, person, pet;
- "value_class": one of the value classes above;
- "description": what the fact says, in a few words;
- "example_fact": one example sentence in the first person stating the fact;
- "example_question": the question a visitor would ask later to check that the model remembers it;
- "example_answer": the words of the example fact that answer the question.

No secrets, nothing about health, money, passwords or addresses, no real or famous people.

Reply with JSON only, in this format:
{{"relations": [{{"id": "...", "subject": "...", "value_class": "...", "description": "...", "example_fact": "...", "example_question": "...?", "example_answer": "..."}}]}}"""


def vocabulary_prompt(cls: str, hint: str, n: int) -> str:
    desc = VALUE_CLASSES.get(cls) or SUBJECT_CLASSES[cls]
    extra = f" Give {hint}." if hint else ""
    return f"""List {n} different values of this class, for filling in example sentences: {desc}.{extra}

Rules: each value is 1 to 3 words, written as it would appear in the middle of an English sentence, with plain letters, digits, spaces, hyphens or apostrophes only (no accents). No famous people, no brand names, nothing offensive.

Reply with JSON only, in this format:
{{"class": "{cls}", "values": ["...", "..."]}}"""


def _slot_rules(rel: dict, kind: str) -> str:
    subj = rel["subject"]
    vc = rel["value_class"]
    lines = []
    if subj == "person":
        name_ok = vc != "first_name"
        lines.append("- the person is written {kin} (a word such as sister, colleague or best friend, always after "
                     "\"my\" or \"our\": \"my {kin}\")" + (" and may also be named with {name} (a first name), as in "
                                                            "\"my {kin} {name}\"" if name_ok else "")
                     + "; never use he, she, him, his or her for the person");
        if kind in ("fact", "correction"):
            lines.append("- every sentence contains {kin}" + (" ; some also contain {name}" if name_ok else ""))
        elif kind == "question":
            lines.append("- every question contains {kin}" + (" or {name} or both" if name_ok else ""))
        else:
            lines.append("- the question asks who: its answer is the person, so it contains neither {kin} nor {name}")
    elif subj == "pet":
        pet_ok = vc != "pet_name"
        lines.append("- the pet is written {animal} (a word such as dog or cat, after \"my\" or \"our\": \"my "
                     "{animal}\")" + (" and may also be named with {pet}, as in \"my {animal} {pet}\"" if pet_ok else "")
                     + "; never use he, she, him, his or her for the pet")
        if kind in ("fact", "correction"):
            lines.append("- every sentence contains {animal}" + (" ; some also contain {pet}" if pet_ok else ""))
        elif kind == "question":
            lines.append("- every question contains {animal}" + (" or {pet} or both" if pet_ok else ""))
        else:
            lines.append("- the question asks which pet: its answer is the pet, so it contains neither {animal} nor {pet}")
    else:
        lines.append("- the subject is the visitor (" + ("I, my, me" if subj == "me" else "we, our, us") + "); no other slot")
    if kind in ("fact", "correction", "reversed"):
        lines.append("- the value is written {value}, exactly once")
    else:
        lines.append("- the question never contains {value}")
    return "\n".join(lines)


def frames_prompt(rel: dict, kind: str, style: str, n: int | None = None) -> str:
    n = n or FRAMES_PER_CALL[kind]
    what = {
        "fact": f"{n} different sentences in which the visitor tells the model this fact, in the first person "
                "(I, my, we, our), 3 to 20 words each",
        "question": f"{n} different questions the visitor would type later to check that the model remembers this "
                    "fact, 2 to 12 words each, each ending with \"?\"; the answer to each question is the value",
        "correction": f"{n} different sentences in which the visitor later corrects or updates this fact with a new "
                      "value, in the first person, 3 to 20 words each (for example starting with \"actually\", "
                      "\"correction:\", \"update:\", \"not anymore,\" or \"oops,\")",
        "reversed": f"{n} different questions that name the value and ask which person or pet it belongs to, "
                    "2 to 12 words each, each ending with \"?\"",
    }[kind]
    vc = rel["value_class"]
    return f"""A small language model in a web page keeps a memory of what visitors tell it about their own life. Write sentence templates with slots in curly braces; a program fills the slots later.

Relation: {rel['description']} (subject: {rel['subject']}; value: {VALUE_CLASSES[vc]}).
Example fact: {rel['example_fact']}
Example question: {rel['example_question']} Answer: {rel['example_answer']}

Write {what}.
Typing style: {STYLES[style]}.

Slots:
{_slot_rules(rel, kind)}
- use no slot other than these, and no other names of people, pets or places

Vary the sentence shapes, the verbs and the question words. Use everyday English.

Reply with JSON only, in this format:
{{"frames": ["...", "..."]}}"""


# ---------------------------------------------------------------------- validation

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
_SLOT_RE = re.compile(r"\{([^{}]*)\}")
_CHARS_RE = re.compile(r"^[A-Za-z0-9 ,.'!?:;\-()&{}]+$")
_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 '\-]*[A-Za-z0-9]$|^[A-Za-z0-9]$")
_GENDERED = {"he", "she", "him", "his", "her", "hers", "himself", "herself"}
_FIRST_PERSON = re.compile(r"(?i)(?<![\w'])(i|i'm|im|i've|ive|i'd|id|i'll|my|me|mine|we|we're|were|our|ours|us)(?![\w'])")
FRAME_WORDS = {"fact": (3, 20), "correction": (3, 20), "question": (2, 12), "reversed": (2, 12)}


def frame_slots(frame: str) -> list[str]:
    return _SLOT_RE.findall(frame)


def normalise(s: str) -> str:
    """Case, punctuation and spacing ignored (de-duplication)."""
    return " ".join(re.sub(r"[^a-z0-9{}\s]", " ", s.lower()).split())


def relation_errors(r: Any) -> tuple[dict | None, list[str]]:
    if not isinstance(r, dict):
        return None, ["not an object"]
    out = {k: " ".join(str(r.get(k, "")).split()) for k in
           ("id", "subject", "value_class", "description", "example_fact", "example_question", "example_answer")}
    errs = []
    if not _ID_RE.match(out["id"]):
        errs.append("bad id")
    if out["subject"] not in SUBJECTS:
        errs.append(f"subject {out['subject']!r}")
    if out["value_class"] not in VALUE_CLASSES:
        errs.append(f"value class {out['value_class']!r}")
    for k in ("description", "example_fact", "example_question", "example_answer"):
        if not out[k]:
            errs.append(f"empty {k}")
    if out["example_answer"] and out["example_answer"].rstrip(".") not in out["example_fact"]:
        errs.append("example answer not in the example fact")
    return out, errs


def validate_relations(obj: Any, n_min: int = 4) -> tuple[Any, list[str]]:
    if not isinstance(obj, dict) or not isinstance(obj.get("relations"), list):
        return None, ["missing 'relations' list"]
    kept, dropped, seen = [], [], set()
    for r in obj["relations"]:
        clean, errs = relation_errors(r)
        if not errs and clean["id"] in seen:
            errs = ["duplicate id"]
        if errs:
            dropped.append({"relation": r, "errors": errs})
        else:
            seen.add(clean["id"])
            kept.append(clean)
    out = {"relations": kept, "dropped": dropped}
    return out, ([] if len(kept) >= n_min else [f"only {len(kept)} valid relations, need {n_min}"])


def value_errors(v: Any) -> list[str]:
    if not isinstance(v, str):
        return ["not a string"]
    v = " ".join(v.split())
    if not _VALUE_RE.match(v):
        return ["characters outside letters, digits, spaces, hyphens and apostrophes"]
    if not 1 <= len(v.split()) <= 3:
        return [f"{len(v.split())} words"]
    if v.lower() in _GENDERED or v.lower() in {"i", "me", "my", "we", "our", "us", "you", "it", "they"}:
        return ["pronoun"]
    return []


def validate_vocabulary(obj: Any, cls: str, n_min: int) -> tuple[Any, list[str]]:
    if not isinstance(obj, dict) or not isinstance(obj.get("values"), list):
        return None, ["missing 'values' list"]
    kept, dropped, seen = [], [], set()
    for v in obj["values"]:
        errs = value_errors(v)
        if not errs:
            v = " ".join(v.split())
            if cls == "number" and not (v.isdigit() and 2 <= int(v) <= 99):
                errs = ["not a number from 2 to 99"]
            elif normalise(v) in seen:
                errs = ["duplicate"]
        if errs:
            dropped.append({"value": v, "errors": errs})
        else:
            seen.add(normalise(v))
            kept.append(v)
    out = {"class": cls, "values": kept, "dropped": dropped}
    return out, ([] if len(kept) >= n_min else [f"only {len(kept)} valid values, need {n_min}"])


def allowed_slots(rel: dict, kind: str) -> tuple[set[str], list[set[str]]]:
    """(slots allowed in a frame, alternatives of which at least one slot must appear)."""
    subj, vc = rel["subject"], rel["value_class"]
    value = {"value"} if kind in ("fact", "correction", "reversed") else set()
    if subj == "person":
        ids = {"kin"} | ({"name"} if vc != "first_name" else set())
        if kind == "reversed":
            return value, []
        return ids | value, ([{"kin"}] if kind in ("fact", "correction") else [ids])
    if subj == "pet":
        ids = {"animal"} | ({"pet"} if vc != "pet_name" else set())
        if kind == "reversed":
            return value, []
        return ids | value, ([{"animal"}] if kind in ("fact", "correction") else [ids])
    return value, []


def frame_errors(frame: Any, rel: dict, kind: str) -> tuple[str | None, list[str]]:
    if not isinstance(frame, str):
        return None, ["not a string"]
    f = " ".join(frame.split())
    errs = []
    if not f or not _CHARS_RE.match(f):
        return f, ["characters outside letters, digits and plain punctuation"]
    slots = frame_slots(f)
    allowed, required = allowed_slots(rel, kind)
    bad = [s for s in slots if s not in allowed]
    if bad:
        errs.append(f"slot not allowed: {bad[0]!r}")
    if any(slots.count(s) > 1 for s in set(slots)):
        errs.append("a slot appears twice")
    if kind in ("fact", "correction", "reversed") and slots.count("value") != 1:
        errs.append("needs exactly one {value}")
    for alt in required:
        if not alt & set(slots):
            errs.append(f"needs one of {sorted(alt)}")
    if re.search(r"[{}]", _SLOT_RE.sub("", f)):
        errs.append("unbalanced braces")
    lo, hi = FRAME_WORDS[kind]
    n = len(f.split())
    if not lo <= n <= hi:
        errs.append(f"{n} words")
    words = {w.lower() for w in re.findall(r"[A-Za-z']+", _SLOT_RE.sub(" ", f))}
    if words & _GENDERED:
        errs.append("gendered pronoun")
    if kind in ("question", "reversed"):
        if not f.endswith("?") or f.count("?") != 1:
            errs.append("question does not end with a single '?'")
    else:
        if "?" in f:
            errs.append("question mark in a statement")
        if not _FIRST_PERSON.search(_SLOT_RE.sub(" ", f)):
            errs.append("not in the first person")
    # proper nouns other than the slots: a capitalised word that is not sentence-initial and not I
    toks = re.findall(r"\{[^{}]*\}|[A-Za-z']+|[.?!:]", f)
    start = True
    for t in toks:
        if t in ".?!:":
            start = True
            continue
        if t.startswith("{"):
            start = False
            continue
        if t[0].isupper() and not start and not re.match(r"^I('|$)", t):
            errs.append(f"capitalised word {t!r}")
            break
        start = False
    # the value slot must be a whole word: not glued to letters
    if re.search(r"[A-Za-z0-9]\{value\}|\{value\}[A-Za-z0-9]", f):
        errs.append("{value} glued to a word")
    return f, errs


def validate_frames(obj: Any, rel: dict, kind: str, n_min: int) -> tuple[Any, list[str]]:
    if not isinstance(obj, dict) or not isinstance(obj.get("frames"), list):
        return None, ["missing 'frames' list"]
    kept, dropped, seen = [], [], set()
    for fr in obj["frames"]:
        clean, errs = frame_errors(fr, rel, kind)
        if not errs:
            k = normalise(clean)
            if k in seen:
                errs = ["duplicate"]
            else:
                seen.add(k)
                kept.append(clean)
        if errs:
            dropped.append({"frame": fr, "errors": errs})
    out = {"relation": rel["id"], "kind": kind, "frames": kept, "dropped": dropped}
    return out, ([] if len(kept) >= n_min else [f"only {len(kept)} valid frames, need {n_min}"])


# ---------------------------------------------------------------------- jobs


def relation_jobs():
    for i, cat in enumerate(RELATION_CATEGORIES):
        yield f"relations:{i}", relations_prompt(cat), partial(validate_relations, n_min=4)


def vocabulary_jobs():
    for key, cls, hint, n in vocabulary_calls():
        yield key, vocabulary_prompt(cls, hint, n), partial(validate_vocabulary, cls=cls, n_min=max(3, int(0.6 * n)))


def frame_jobs(relations: list[dict]):
    for rel in relations:
        for kind in FRAME_KINDS:
            if kind == "reversed" and rel["subject"] not in ("person", "pet"):
                continue
            for style in (("careful", "quick") if kind in ("fact", "question", "correction") else ("careful",)):
                n = FRAMES_PER_CALL[kind]
                yield (f"frames:{rel['id']}:{kind}:{style}", frames_prompt(rel, kind, style, n),
                       partial(validate_frames, rel=rel, kind=kind, n_min=max(3, n // 2)))
