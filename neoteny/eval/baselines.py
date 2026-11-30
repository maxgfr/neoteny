"""Baselines on every table (SPEC §5.4): the most frequent value per relation, the gestation
checkpoint closed-book (the habit adapter disabled), and the same weights with the port closed
(the "closed" reading of the probes)."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager

from neoteny.data.episodes import normalise_answer


def most_frequent_values(facts) -> dict[str, str]:
    by_rel: dict[str, Counter] = {}
    for f in facts:
        by_rel.setdefault(f.relation, Counter())[f.value] += 1
    return {r: c.most_common(1)[0][0] for r, c in by_rel.items()}


def trivial_em(relations: list[str], answers: list[str], mfv: dict[str, str]) -> list[bool]:
    return [normalise_answer(mfv.get(r, "")) == normalise_answer(a) for r, a in zip(relations, answers)]


@contextmanager
def gestation_reading(habit):
    """Read the gestation checkpoint: the adapter switched off for the duration."""
    if habit is None:
        yield
        return
    was = habit.enabled
    habit.enabled = False
    try:
        yield
    finally:
        habit.enabled = was
