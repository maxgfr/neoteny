"""The visitor-style world of the demo build (issue #24, exploratory).

GLM 5.3 flash wrote relations, slot vocabularies and frames (`neoteny/glm/demo_world.py`,
`scripts/glm_demo_world.py`); everything else is programmatic and seeded:

- **probe overlap**: a frame is dropped when one of its renderings could be an item of the M6
  visitor probe (`visitor_probe/visitor_probe.jsonl`, the final test): its text, each slot
  matching as many words as its fillers can have (name 1, kin or animal 1 to 2, value 1 to 3),
  matches a probe fact or question exactly (case and punctuation ignored), or it shares at least 2 literal word 3-grams with a probe text and these make at least
  half of its own literal 3-grams;
- **split**: frames are split by frame id (sha256 of the id), per relation and kind, 70% train,
  15% dev, 15% test, with at least one dev and one test frame where a relation and kind has 3
  frames or more;
- **rendering**: a visitor's facts bind each person (`{kin}`, `{name}`) and pet (`{animal}`,
  `{pet}`) once, so all the facts of a visit agree; a fact fills a fact frame, its question fills a
  question frame of the same relation whose slots all appear in the fact, and the gold answer is
  the value exactly as it was typed in the fact. Quickly typed frames lowercase the filled names
  and values half of the time.

Eval visits (`eval_visits`) follow the M6 day-path procedure: lines fed in order, then questions
asked each in a fresh context; they hold facts, later corrections of some facts (gold: the new
value), and questions about facts never stated (no gold answer: the unknown readout).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

SLOT_RE = re.compile(r"\{([a-z_]+)\}")
SPLITS = ("train", "dev", "test")
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
KINDS = ("fact", "question", "correction", "reversed")
_DOUBLE = re.compile(r"(?i)(?<![\w'])(a|an|the|my|our|your)\s+(a|an|the|my|our|your)(?![\w'])")
_INNER_BREAK = re.compile(r"[.?!]\s+\S")
QUICK_LOWER_P = 0.5


# ---------------------------------------------------------------------- frames


@dataclass
class Frame:
    id: str
    relation: str
    kind: str
    style: str
    text: str
    split: str = "train"

    @property
    def slots(self) -> set[str]:
        return set(SLOT_RE.findall(self.text))


def _words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9{}_ ]", " ", s.lower().replace("'", "").replace("’", "")).split()


SLOT_WORDS = {"name": 1, "pet": 1, "kin": 2, "animal": 2, "value": 3}


def frame_pattern(text: str) -> re.Pattern:
    """The frame as a regex over normalised words; a slot matches as many words as its fillers can
    have (a name 1, a kin or animal word 1 to 2, a value 1 to 3): a probe text that matches is a
    possible rendering of the frame."""
    parts = []
    for w in _words(text):
        m = SLOT_RE.fullmatch(w)
        if m:
            parts.append(r"\S+(?: \S+){0,%d}" % (SLOT_WORDS.get(m.group(1), 3) - 1))
        else:
            parts.append(re.escape(w))
    return re.compile("^" + " ".join(parts) + "$")


def literal_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """Word n-grams of a frame that contain no slot (or of a plain text)."""
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1) if not any(SLOT_RE.fullmatch(x) for x in w[i : i + n])}


def probe_overlap(frames: list[Frame], probe: list[dict], min_shared: int = 2, min_share: float = 0.5) -> dict[str, str]:
    """frame id -> reason, for every frame too close to a probe item (see the module docstring)."""
    texts = []
    for it in probe:
        for k in ("fact", "question"):
            t = " ".join(_words(it[k]))
            texts.append((it["id"], k, t, literal_ngrams(it[k])))
    out = {}
    for fr in frames:
        pat = frame_pattern(fr.text)
        own = literal_ngrams(fr.text)
        for pid, k, t, grams in texts:
            if pat.match(t):
                out[fr.id] = f"template matches probe {k} {pid}"
                break
            shared = own & grams
            if own and len(shared) >= min_shared and len(shared) / len(own) >= min_share:
                out[fr.id] = f"shares {len(shared)} of {len(own)} word 3-grams with probe {k} {pid}"
                break
    return out


def _h(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little") / 2**64


def assign_splits(frames: list[Frame]) -> None:
    groups: dict[tuple[str, str], list[Frame]] = {}
    for fr in frames:
        groups.setdefault((fr.relation, fr.kind), []).append(fr)
    for grp in groups.values():
        grp.sort(key=lambda f: _h(f.id))
        n = len(grp)
        n_test = max(1, round(SPLIT_FRACTIONS[2] * n)) if n >= 3 else 0
        n_dev = max(1, round(SPLIT_FRACTIONS[1] * n)) if n >= 3 else 0
        for i, fr in enumerate(grp):
            fr.split = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")


def build_frames(raw: list[dict], probe: list[dict]) -> tuple[list[Frame], dict]:
    """Frames of `frames_raw.jsonl` with ids, the probe-overlap filter and the split."""
    frames, dropped, count = [], {}, {}
    for r in raw:
        k = (r["relation"], r["kind"], r["style"])
        count[k] = count.get(k, 0) + 1
        fr = Frame(f"{r['relation']}:{r['kind']}:{r['style']}:{count[k] - 1:02d}", r["relation"], r["kind"], r["style"], r["frame"])
        if _INNER_BREAK.search(fr.text):
            dropped[fr.id] = "two sentences (the page would cut it into two events)"
            continue
        frames.append(fr)
    # a question frame written for two relations cannot tell them apart: dropped from both
    rels_of: dict[str, set[str]] = {}
    for fr in frames:
        if fr.kind in ("question", "reversed"):
            rels_of.setdefault(" ".join(_words(fr.text)), set()).add(fr.relation)
    ambiguous = {fr.id: "question frame shared by two relations" for fr in frames
                 if fr.kind in ("question", "reversed") and len(rels_of[" ".join(_words(fr.text))]) > 1}
    dropped.update(ambiguous)
    frames = [f for f in frames if f.id not in ambiguous]
    over = probe_overlap(frames, probe)
    dropped.update(over)
    kept = [f for f in frames if f.id not in over]
    assign_splits(kept)
    report = {"frames_raw": len(raw), "dropped": len(dropped), "dropped_two_sentences": sum("two sentences" in v for v in dropped.values()),
              "dropped_ambiguous": len(ambiguous), "dropped_probe_overlap": len(over), "kept": len(kept),
              "by_split": {s: sum(f.split == s for f in kept) for s in SPLITS},
              "by_kind_split": {f"{k}:{s}": sum(f.kind == k and f.split == s for f in kept) for k in KINDS for s in SPLITS}}
    return kept, {"report": report, "dropped": dropped}


# ---------------------------------------------------------------------- world


@dataclass
class VisitorWorld:
    relations: dict[str, dict]
    vocab: dict[str, list[str]]
    frames: list[Frame]
    _by: dict = field(default_factory=dict)

    @classmethod
    def load(cls, root: str | Path) -> "VisitorWorld":
        root = Path(root)
        rels = {r["id"]: r for r in json.loads((root / "relations.json").read_text())}
        vocab = json.loads((root / "vocabulary.json").read_text())
        frames = [Frame(**{k: d[k] for k in ("id", "relation", "kind", "style", "text", "split")})
                  for d in (json.loads(x) for x in (root / "frames.jsonl").read_text().splitlines() if x.strip())]
        return cls(rels, vocab, frames)

    def get(self, relation: str, kind: str, splits: tuple[str, ...]) -> list[Frame]:
        key = (relation, kind, splits)
        if key not in self._by:
            self._by[key] = [f for f in self.frames if f.relation == relation and f.kind == kind and f.split in splits]
        return self._by[key]

    def usable(self, splits: tuple[str, ...]) -> list[str]:
        """Relations with at least one fact frame and one question frame in `splits`."""
        return sorted(r for r in self.relations if self.get(r, "fact", splits) and self.get(r, "question", splits)
                      and self.vocab.get(self.relations[r]["value_class"]))


@dataclass
class VFact:
    relation: str
    subject: dict[str, str]  # kin/name or animal/pet; empty for me/we
    value: str
    key: str  # relation and subject: one fact per key in a visit

    @property
    def subject_key(self) -> str:
        return self.subject.get("kin") or self.subject.get("animal") or "self"


@dataclass
class Rendered:
    text: str
    value_span: tuple[int, int] | None
    spans: dict[str, tuple[int, int]]
    frame: Frame
    style: str


def fill(frame: Frame, values: dict[str, str], lower: bool) -> Rendered | None:
    out, spans, pos = [], {}, 0
    for m in SLOT_RE.finditer(frame.text):
        out.append(frame.text[pos : m.start()])
        name = m.group(1)
        if name not in values:
            return None
        v = values[name]
        if lower:
            v = v.lower()
        start = sum(len(x) for x in out)
        out.append(v)
        spans[name] = (start, start + len(v))
        pos = m.end()
    out.append(frame.text[pos:])
    text = "".join(out)
    if _DOUBLE.search(text):
        return None
    if text and text[0].islower() and frame.style == "careful":
        text = text[0].upper() + text[1:]
    return Rendered(text, spans.get("value"), spans, frame, frame.style)


class Sampler:
    """Visitors, their facts and the renderings of a split (seeded `random.Random`)."""

    def __init__(self, world: VisitorWorld, splits: tuple[str, ...], rng: random.Random) -> None:
        self.w = world
        self.splits = splits
        self.rng = rng
        self.relations = world.usable(splits)

    def _value(self, cls: str) -> str:
        return self.rng.choice(self.w.vocab[cls])

    def new_value(self, fact: VFact) -> str:
        cls = self.w.relations[fact.relation]["value_class"]
        for _ in range(20):
            v = self._value(cls)
            if v.lower() != fact.value.lower():
                return v
        return fact.value

    def profile(self, n: int, kin_pool: int = 6, pet_pool: int = 2) -> list[VFact]:
        """`n` facts of one visitor; at most one per relation and subject."""
        people = {k: self._value("first_name") for k in self.rng.sample(self.w.vocab["kin"], min(kin_pool, len(self.w.vocab["kin"])))}
        pets = {a: self._value("pet_name") for a in self.rng.sample(self.w.vocab["animal"], min(pet_pool, len(self.w.vocab["animal"])))}
        facts, keys = [], set()
        for _ in range(n * 20):
            if len(facts) >= n:
                break
            rel = self.w.relations[self.rng.choice(self.relations)]
            subj: dict[str, str] = {}
            if rel["subject"] == "person":
                k = self.rng.choice(sorted(people))
                subj = {"kin": k, "name": people[k]}
            elif rel["subject"] == "pet":
                a = self.rng.choice(sorted(pets))
                subj = {"animal": a, "pet": pets[a]}
            if rel["value_class"] == "first_name" and rel["subject"] == "person":
                value = subj.pop("name")
            elif rel["value_class"] == "pet_name" and rel["subject"] == "pet":
                value = subj.pop("pet")
            else:
                value = self._value(rel["value_class"])
            key = f"{rel['id']}|{subj.get('kin') or subj.get('animal') or ''}"
            if key in keys:
                continue
            keys.add(key)
            facts.append(VFact(rel["id"], subj, value, key))
        return facts

    def render(self, fact: VFact, kind: str = "fact", value: str | None = None, exclude: str | None = None,
               tries: int = 12) -> Rendered | None:
        frames = [f for f in self.w.get(fact.relation, kind, self.splits) if f.id != exclude]
        if not frames:
            return None
        vals = {**fact.subject, "value": fact.value if value is None else value}
        for _ in range(tries):
            fr = self.rng.choice(frames)
            r = fill(fr, vals, lower=fr.style == "quick" and self.rng.random() < QUICK_LOWER_P)
            if r is not None and r.value_span is not None:
                return r
        return None

    def question(self, fact: VFact, said: Rendered | None, tries: int = 12) -> Rendered | None:
        """A question about `fact` whose slots all appear in `said` (the rendered fact), or any
        question of the relation about the fact's subject when `said` is None (never stated)."""
        allowed = set(said.spans) - {"value"} if said is not None else set(fact.subject)
        frames = [f for f in self.w.get(fact.relation, "question", self.splits) if f.slots <= allowed]
        if not frames:
            return None
        for _ in range(tries):
            fr = self.rng.choice(frames)
            r = fill(fr, fact.subject, lower=fr.style == "quick" and self.rng.random() < QUICK_LOWER_P)
            if r is not None:
                return r
        return None

    def reversed_question(self, fact: VFact, said: Rendered) -> tuple[Rendered, str] | None:
        """A question naming the value as typed and asking for the subject; the answer is the name
        (or the pet's name) as typed in the fact."""
        who = "name" if "name" in said.spans else ("pet" if "pet" in said.spans else None)
        if who is None:
            return None
        frames = self.w.get(fact.relation, "reversed", self.splits)
        if not frames:
            return None
        value = said.text[said.value_span[0] : said.value_span[1]]
        for _ in range(8):
            fr = self.rng.choice(frames)
            r = fill(fr, {"value": value}, lower=False)
            if r is not None:
                s, e = said.spans[who]
                return r, said.text[s:e]
        return None


def answer_ok(fact_text: str, question: str, answer: str) -> bool:
    """The gold answer is a whole-word span of the fact and does not occur in the question."""
    if not re.search(r"(?<![\w'])" + re.escape(answer) + r"(?![\w'])", fact_text):
        return False
    return not re.search(r"(?<![\w'])" + re.escape(answer.lower()) + r"(?![\w'])", question.lower())


# ---------------------------------------------------------------------- eval visits


def eval_visits(world: VisitorWorld, split: str, n_visits: int, facts_per_visit: int = 20, corrections: int = 4,
                unknown: int = 8, seed: int = 0) -> list[dict]:
    """Visits of the day-path reading: `lines` (fed in order: the facts, then corrections) and
    `questions` (kind `fact`, `revision` or `unknown`; `answer` None for unknown)."""
    rng = random.Random(f"{seed}:{split}")
    smp = Sampler(world, (split,), rng)
    visits = []
    for v in range(n_visits):
        facts = smp.profile(facts_per_visit + unknown)
        stated, unstated = facts[:facts_per_visit], facts[facts_per_visit:]
        lines, qs = [], []
        said: dict[str, Rendered] = {}
        for f in stated:
            r = smp.render(f)
            q = smp.question(f, r) if r else None
            if r is None or q is None:
                continue
            ans = r.text[r.value_span[0] : r.value_span[1]]
            if not answer_ok(r.text, q.text, ans):
                continue
            said[f.key] = r
            lines.append({"text": r.text, "kind": "fact", "fact": f.key, "frame": r.frame.id})
            qs.append({"question": q.text, "answer": ans, "kind": "fact", "fact": f.key, "relation": f.relation,
                       "style": r.style, "fact_text": r.text, "fact_frame": r.frame.id, "question_frame": q.frame.id})
        # corrections of some stated facts, fed after all facts; their question's gold becomes the new value
        cands = [q for q in qs if q["kind"] == "fact"]
        rng.shuffle(cands)
        n_corr = 0
        for q in cands:
            if n_corr >= corrections:
                break
            f = next(x for x in stated if x.key == q["fact"])
            nv = smp.new_value(f)
            r = smp.render(f, "correction", value=nv)
            if r is None:
                continue
            ans = r.text[r.value_span[0] : r.value_span[1]]
            if not answer_ok(r.text, q["question"], ans) or ans.lower() == q["answer"].lower():
                continue
            lines.append({"text": r.text, "kind": "correction", "fact": f.key, "frame": r.frame.id})
            q.update(kind="revision", answer=ans, old_answer=q["answer"], correction_text=r.text, correction_frame=r.frame.id)
            n_corr += 1
        for f in unstated:
            q = smp.question(f, None)
            if q is None:
                continue
            qs.append({"question": q.text, "answer": None, "kind": "unknown", "fact": f.key, "relation": f.relation,
                       "style": q.style, "question_frame": q.frame.id})
        visits.append({"visit": f"{split}{v:03d}", "split": split, "lines": lines, "questions": qs})
    return visits
