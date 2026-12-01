"""The start of a visit on the demo build (issue #33): what the day holds before the visitor's
first line. Exploratory, outside prereg-v1.

A visit starts with a running context holding only `<|bos|>` and, on a fresh store, an empty ring
of surprises. Two things can be put there, by the Python day path and by the page alike
(`Session.startVisit` in web/src/session.ts):

- a *ring prior*: surprise values written into the ring of a fresh store (only when the ring is
  empty), so that the write gate's percentile has a history from the first line on;
- a *preamble*: fixed text fed as Poucet's own events (origin `self`, no learning: nothing is
  written, credited or pushed into the ring), so that the visitor's first lines are keyed in a
  context that already holds text, as the lines of a training episode are.

`docs/demo/cold_start.json` holds what the page ships (`web/public/manifest.json`, `coldStart`).
"""

from __future__ import annotations

import numpy as np

from neoteny.store import F32


def seed_ring(store, prior: list[float] | None) -> bool:
    """Write `prior` into the ring if it is empty (a fresh store). Returns whether it did."""
    if not prior or store.ring_count > 0:
        return False
    for g in prior:
        store.ring_push(float(g))
    return True


def start_visit(day, cold: dict | None) -> None:
    """The start of a visit: seed the ring of a fresh store, then feed the preamble as Poucet's
    own text. `cold` = {"ringPrior": [...], "preamble": "..."}; either may be absent."""
    if not cold:
        return
    seed_ring(day.store, cold.get("ringPrior"))
    if cold.get("preamble"):
        day.feed(cold["preamble"], origin="self", learn=False)


def visit_surprises(model, tok, consts, visits: list[dict], clock: int = 1_767_225_600) -> list[float]:
    """The surprise `g` of every event of the visits' lines, each visit fed through the day from a
    fresh store with nothing at its start (the values a ring prior is drawn from)."""
    from neoteny.day import Day
    from neoteny.store import Store

    nl = tok.encode("\n")[0]
    out = []
    for v in visits:
        day = Day(model, Store(consts.ring_size, model.cfg.addr_dim), consts, tokenizer=tok, newline_id=nl)
        day.set_clock(clock)
        for ln in v["lines"]:
            out += [r.surprise for r in day.feed(ln["text"] + "\n", origin="user")]
    return out


def quantile_prior(values: list[float], n: int = 64) -> list[float]:
    """`n` evenly spaced quantiles ((i + 0.5) / n, linear interpolation) of surprise values,
    rounded to float32 (the ring holds float32), in ascending order."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    q = np.quantile(v, (np.arange(n) + 0.5) / n)
    return [float(F32(x)) for x in q]
