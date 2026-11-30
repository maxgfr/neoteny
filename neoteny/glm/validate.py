"""Validation of GLM replies (SPEC §3.3).

Every validator takes the parsed JSON of one reply and returns `(cleaned, errors)`. An empty
error list accepts the reply. Individual frames that fail are dropped and counted in the cleaned
value, so the reject rate can be reported at both levels (reply and frame).
"""

from __future__ import annotations

import re
from typing import Any

ENTITY_TYPES = ["person", "town", "river", "guild", "ship", "festival", "tool", "creature"]
CLOSED_CLASSES = ["colour", "number", "month", "craft"]
VALUE_TYPES = ENTITY_TYPES + CLOSED_CLASSES
FRAME_KINDS = ["statement", "question", "reversed", "usage"]

MAX_FRAME_WORDS = 24
_ID_RE = re.compile(r"^[a-z]+\.[a-z][a-z_]*[a-z]$")
_WORD_RE = re.compile(r"^[A-Za-z]+$")
_SLOT_RE = re.compile(r"\{[^{}]*\}")


def _slots(s: str) -> list[str]:
    return _SLOT_RE.findall(s)


def _is_ascii(s: str) -> bool:
    return all(32 <= ord(c) < 127 for c in s)


def normalise_frame(frame: str) -> str:
    """Normalisation used for de-duplication: case, punctuation and spacing ignored."""
    s = frame.lower()
    s = re.sub(r"[^a-z{}\s]", " ", s)
    return " ".join(s.split())


def _word_count(frame: str) -> int:
    return len(frame.replace("{E}", "X").replace("{V}", "X").split())


def _proper_noun_errors(frame: str) -> list[str]:
    """Reject capitalised words that are not sentence-initial (a heuristic for proper nouns).

    The placeholders are removed first. The pronoun "I" is allowed.
    """
    s = _SLOT_RE.sub(" ", frame)
    tokens = re.findall(r"[A-Za-z']+|[.?!]", s)
    sentence_start = True
    for tok in tokens:
        if tok in ".?!":
            sentence_start = True
            continue
        if tok[0].isupper() and not sentence_start and tok != "I":
            return [f"capitalised word {tok!r}"]
        sentence_start = False
    return []


def frame_errors(frame: Any, kind: str) -> list[str]:
    if not isinstance(frame, str):
        return ["not a string"]
    f = frame.strip()
    errs: list[str] = []
    if not _is_ascii(f):
        errs.append("non-ASCII")
    slots = _slots(f)
    if sorted(slots) != ["{E}", "{V}"]:
        errs.append(f"slots {slots}")
    if any(c.isdigit() for c in f):
        errs.append("digit")
    if _word_count(f) > MAX_FRAME_WORDS:
        errs.append("too long")
    if "\n" in f:
        errs.append("newline")
    if kind == "question" and not re.search(r"\?\s+\{V\}\.?$", f):
        errs.append("question does not end with the answer slot {V}")
    if kind == "reversed" and not re.search(r"\?\s+\{E\}\.?$", f):
        errs.append("reversed question does not end with the answer slot {E}")
    if kind in ("statement", "usage") and "?" in f:
        errs.append("question mark in a statement")
    if not errs:
        errs += _proper_noun_errors(f)
    return errs


def clean_frame(frame: str) -> str:
    f = " ".join(frame.strip().split())
    f = re.sub(r"\s+([?.!,;:])", r"\1", f)  # no space before punctuation
    if not f.endswith((".", "?", "!")):
        f += "."
    return f


# ---------------------------------------------------------------------- T0


def validate_relations(obj: Any, subject_type: str, n_min: int) -> tuple[Any, list[str]]:
    """T0 relations for one entity type."""
    if not isinstance(obj, dict) or not isinstance(obj.get("relations"), list):
        return None, ["missing 'relations' list"]
    kept, dropped = [], []
    seen_ids, seen_stmt = set(), set()
    for r in obj["relations"]:
        errs = []
        if not isinstance(r, dict):
            dropped.append({"item": r, "errors": ["not an object"]})
            continue
        rid = str(r.get("id", "")).strip()
        st = str(r.get("subject_type", "")).strip()
        vt = str(r.get("value_type", "")).strip()
        cs = str(r.get("canonical_statement", "")).strip()
        cq = str(r.get("canonical_question", "")).strip()
        if not _ID_RE.match(rid) or not rid.startswith(subject_type + "."):
            errs.append(f"bad id {rid!r}")
        if st != subject_type:
            errs.append(f"subject_type {st!r}")
        if vt not in VALUE_TYPES:
            errs.append(f"value_type {vt!r}")
        errs += [f"statement: {e}" for e in frame_errors(cs, "statement")]
        errs += [f"question: {e}" for e in frame_errors(cq, "question")]
        if rid in seen_ids or normalise_frame(cs) in seen_stmt:
            errs.append("duplicate")
        if errs:
            dropped.append({"item": r, "errors": errs})
            continue
        seen_ids.add(rid)
        seen_stmt.add(normalise_frame(cs))
        kept.append(
            {
                "id": rid,
                "subject_type": st,
                "value_type": vt,
                "canonical_statement": clean_frame(cs),
                "canonical_question": clean_frame(cq),
            }
        )
    out = {"relations": kept, "dropped": dropped}
    if len(kept) < n_min:
        return out, [f"only {len(kept)} valid relations, need {n_min}"]
    return out, []


def validate_class_words(obj: Any, cls: str, n_min: int) -> tuple[Any, list[str]]:
    """T0 closed-class word list: single dictionary words, distinct."""
    if not isinstance(obj, dict) or not isinstance(obj.get("words"), list):
        return None, ["missing 'words' list"]
    if obj.get("class") not in (None, cls):
        return None, [f"class {obj.get('class')!r} != {cls!r}"]
    kept, dropped, seen = [], [], set()
    for w in obj["words"]:
        w2 = str(w).strip()
        if not _WORD_RE.match(w2) or len(w2) < 3:
            dropped.append(w2)
            continue
        if cls != "month":
            w2 = w2.lower()
        if w2.lower() in seen:
            dropped.append(w2)
            continue
        seen.add(w2.lower())
        kept.append(w2)
    out = {"class": cls, "words": kept, "dropped": dropped}
    if len(kept) < n_min:
        return out, [f"only {len(kept)} valid words, need {n_min}"]
    return out, []


# ---------------------------------------------------------------------- T1


def validate_frames(obj: Any, relation: str, kind: str, n_min: int) -> tuple[Any, list[str]]:
    if not isinstance(obj, dict) or not isinstance(obj.get("frames"), list):
        return None, ["missing 'frames' list"]
    if obj.get("relation") not in (None, relation):
        return None, [f"relation {obj.get('relation')!r} != {relation!r}"]
    if obj.get("kind") not in (None, kind):
        return None, [f"kind {obj.get('kind')!r} != {kind!r}"]
    kept, dropped, seen = [], [], set()
    for f in obj["frames"]:
        errs = frame_errors(f, kind)
        if not errs:
            f2 = clean_frame(f)
            key = normalise_frame(f2)
            if key in seen:
                errs = ["duplicate"]
            else:
                seen.add(key)
                kept.append(f2)
        if errs:
            dropped.append({"frame": f, "errors": errs})
    out = {"relation": relation, "kind": kind, "frames": kept, "dropped": dropped}
    if len(kept) < n_min:
        return out, [f"only {len(kept)} valid frames, need {n_min}"]
    return out, []


# ---------------------------------------------------------------------- T2


def _norm_answer(s: str) -> str:
    return " ".join(str(s).strip().rstrip(".!?").split()).lower()


def validate_paraphrase(obj: Any, entity: str, value: str) -> tuple[Any, list[str]]:
    if not isinstance(obj, dict):
        return None, ["not an object"]
    st = str(obj.get("statement", "")).strip()
    q = str(obj.get("question", "")).strip()
    a = str(obj.get("answer", "")).strip()
    errs = []
    if entity not in st or value not in st:
        errs.append("statement lacks the entity or the value verbatim")
    if entity not in q:
        errs.append("question lacks the entity verbatim")
    if value in q:
        errs.append("question gives the answer away")
    if not q.endswith("?"):
        errs.append("question does not end with '?'")
    if _norm_answer(a) != _norm_answer(value):
        errs.append(f"answer {a!r} != value {value!r}")
    if not (_is_ascii(st) and _is_ascii(q)):
        errs.append("non-ASCII")
    if "\n" in st or "\n" in q:
        errs.append("newline")
    return {"statement": st, "question": q, "answer": value}, errs


# ---------------------------------------------------------------------- visitor probe (M6)

VISITOR_FACT_WORDS = (3, 20)
VISITOR_QUESTION_WORDS = (2, 12)
VISITOR_ANSWER_WORDS = (1, 3)
_VISITOR_CHAR_RE = re.compile(r"^[\w ,.'’!?:;\-()&]+$")
_PRONOUNS = {"i", "me", "my", "mine", "we", "us", "our", "you", "your", "he", "she", "it", "they", "them", "his",
             "her", "their"}


def _words(s: str) -> list[str]:
    return s.split()


def visitor_item_errors(item: Any) -> tuple[dict | None, list[str]]:
    """One visitor item: a first-person fact, a question about it, and a gold answer that is a
    verbatim span of the fact (SPEC §11, issue #20)."""
    if not isinstance(item, dict):
        return None, ["not an object"]
    fact = " ".join(str(item.get("fact", "")).split())
    q = " ".join(str(item.get("question", "")).split())
    a = " ".join(str(item.get("answer", "")).split()).rstrip(".!,;:")
    errs: list[str] = []
    for name, s in (("fact", fact), ("question", q), ("answer", a)):
        if not s:
            errs.append(f"empty {name}")
        elif not _VISITOR_CHAR_RE.match(s) or "_" in s:
            errs.append(f"{name} has characters outside letters, digits and plain punctuation")
    if errs:
        return None, errs
    lo, hi = VISITOR_FACT_WORDS
    if not lo <= len(_words(fact)) <= hi:
        errs.append(f"fact has {len(_words(fact))} words")
    lo, hi = VISITOR_QUESTION_WORDS
    if not lo <= len(_words(q)) <= hi:
        errs.append(f"question has {len(_words(q))} words")
    lo, hi = VISITOR_ANSWER_WORDS
    if not lo <= len(_words(a)) <= hi:
        errs.append(f"answer has {len(_words(a))} words")
    if "?" in fact:
        errs.append("question mark in the fact")
    if not q.endswith("?") or q.count("?") != 1:
        errs.append("question does not end with a single '?'")
    if a not in fact:
        errs.append("answer is not a verbatim span of the fact")
    elif not re.search(r"(?<![\w’'])" + re.escape(a) + r"(?![\w’'])", fact):
        errs.append("answer is not a whole-word span of the fact")
    if re.search(r"(?<!\w)" + re.escape(a.lower()) + r"(?!\w)", q.lower()):
        errs.append("question gives the answer away")
    if a.lower() in _PRONOUNS:
        errs.append("answer is a pronoun")
    if not re.search(r"(?i)\b(i|i'm|i’m|my|me|we|our|us|mine)\b", fact):
        errs.append("fact is not in the first person")
    return {"fact": fact, "question": q, "answer": a}, errs


def validate_visitor_items(obj: Any, n_min: int) -> tuple[Any, list[str]]:
    """A reply of the visitor task: `{"items": [...]}`. Items that fail are dropped and counted;
    the reply is accepted when at least `n_min` items are valid."""
    if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
        return None, ["missing 'items' list"]
    kept, dropped, seen = [], [], set()
    for it in obj["items"]:
        clean, errs = visitor_item_errors(it)
        if not errs:
            key = " ".join(re.sub(r"[^\w\s]", " ", clean["fact"].lower()).split())
            if key in seen:
                errs = ["duplicate fact"]
            else:
                seen.add(key)
                kept.append(clean)
        if errs:
            dropped.append({"item": it, "errors": errs})
    out = {"items": kept, "dropped": dropped}
    if len(kept) < n_min:
        return out, [f"only {len(kept)} valid items, need {n_min}"]
    return out, []
