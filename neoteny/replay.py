"""Canon replay for the keep anchor of the night (exploratory, issue #22, outside prereg-v1).

The registered keep anchor is a KL to the gestation model on human text only. Canon replay adds
the same KL on canon-fact question-and-answer lines, in the gestation episode format (one line is
`prompt + " " + answer`, lines joined by newlines after BOS; `neoteny.data.episodes`, the "canon"
occasion), with train question frames only. Two sources of lines:
- ``stored``: the canon world's stored values (the gestation data is kept);
- ``generative`` / ``sampled``: no stored value is read; the frozen gestation model answers the
  question frame itself, greedily or by sampling at temperature 1 (a deployed Poucet may not
  carry its gestation data).

The facts come from a replay split of the canon world that is disjoint, by fact id and by every
entity mentioned (subject, and value when it is an entity), from the canon facts used to measure
canon EM, and from the canon items of the commit suite. `assert_disjoint` checks it.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

import torch

from neoteny.config import BOS, EOS, PAD
from neoteny.world.frames import FrameBank, render, split_question

REPLAY_KINDS = ("stored", "generative", "sampled")


def fact_entities(f) -> set[str]:
    """Entity ids a fact mentions: its subject, and its value when the value is an entity."""
    return {f.entity} | ({f.value_entity} if getattr(f, "value_entity", None) else set())


def entities_of(facts: Iterable) -> set[str]:
    out: set[str] = set()
    for f in facts:
        out |= fact_entities(f)
    return out


def assert_disjoint(a: Iterable, b: Iterable, what: str = "replay") -> None:
    """Raise if two fact sets share a fact id or a mentioned entity."""
    a, b = list(a), list(b)
    ids = {f.id for f in a} & {f.id for f in b}
    if ids:
        raise ValueError(f"{what}: {len(ids)} shared fact ids, e.g. {sorted(ids)[:3]}")
    ents = entities_of(a) & entities_of(b)
    if ents:
        raise ValueError(f"{what}: {len(ents)} shared entities, e.g. {sorted(ents)[:3]}")


def split_canon(facts: list, held: list, n_suite: int, seed: int) -> tuple[list, list]:
    """(replay, suite) facts from `facts` (the canon world), both disjoint by fact id and by
    entity from `held` (the canon EM facts) and from each other. The suite takes `n_suite` facts
    first (greedily, in a seeded order), the replay split every remaining fact that shares no
    entity with the held-out or suite facts."""
    held_ids, held_ents = {f.id for f in held}, entities_of(held)
    pool = [f for f in facts if f.id not in held_ids and not (fact_entities(f) & held_ents)]
    rng = random.Random(seed)
    rng.shuffle(pool)
    suite, suite_ents = [], set()
    for f in pool:
        if len(suite) >= n_suite:
            break
        suite.append(f)
        suite_ents |= fact_entities(f)
    suite_ids = {f.id for f in suite}
    replay = [f for f in pool if f.id not in suite_ids and not (fact_entities(f) & suite_ents)]
    assert_disjoint(replay, held, "replay against canon EM")
    assert_disjoint(suite, held, "suite against canon EM")
    assert_disjoint(replay, suite, "replay against suite")
    return replay, suite


def question_prompt(frame_text: str, entity: str) -> str:
    """The prompt of a question frame (up to and including '?'), rendered without the value."""
    i = frame_text.rindex("?")
    head = frame_text[: i + 1]
    if "{V}" in head:
        raise ValueError(f"question frame with the value before '?': {frame_text!r}")
    return render(head, entity, "")


def question_prompts(facts: list, bank: FrameBank, rng: random.Random, per_fact: int = 1) -> list[tuple[object, str]]:
    """(fact, prompt) pairs on train question frames, `per_fact` distinct frames per fact when
    there are enough. The value is never read here."""
    out = []
    for f in facts:
        frs = [fr for fr in bank.get(f.relation, "question", "train") if "{V}" not in fr.text[: fr.text.rindex("?") + 1]]
        for fr in rng.sample(frs, min(per_fact, len(frs))):
            out.append((f, question_prompt(fr.text, f.entity_name)))
    return out


def stored_lines(facts: list, bank: FrameBank, rng: random.Random, per_fact: int = 1) -> list[str]:
    """Gestation-format canon lines `prompt + " " + answer` with the stored values."""
    out = []
    for f in facts:
        frs = [fr for fr in bank.get(f.relation, "question", "train") if "{V}" not in fr.text[: fr.text.rindex("?") + 1]]
        for fr in rng.sample(frs, min(per_fact, len(frs))):
            prompt, answer = split_question(render(fr.text, f.entity_name, f.value))
            out.append(prompt + " " + answer)
    return out


@torch.no_grad()
def generate_closed(model, prompts: list[list[int]], max_new: int, newline: int, temperature: float = 0.0,
                    seed: int = 0, batch: int = 256) -> list[list[int]]:
    """Closed-book continuations of each prompt (port closed, no store): greedy at temperature 0,
    sampled otherwise; until `max_new` tokens, a newline or EOS (not included)."""
    dev = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    out: list[list[int]] = [[] for _ in prompts]
    for b0 in range(0, len(prompts), batch):
        idx = list(range(b0, min(len(prompts), b0 + batch)))
        seqs = {i: list(prompts[i]) for i in idx}
        live = list(idx)
        for _ in range(max_new):
            if not live:
                break
            L = max(len(seqs[i]) for i in live)
            x = torch.full((len(live), L), PAD, dtype=torch.long)
            for j, i in enumerate(live):
                x[j, : len(seqs[i])] = torch.tensor(seqs[i])
            logits = model(x.to(dev))["logits"].float()
            last = logits[torch.arange(len(live)), torch.tensor([len(seqs[i]) - 1 for i in live])].cpu()
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(last / temperature, -1), 1, generator=g)[:, 0]
            else:
                nxt = last.argmax(-1)
            keep = []
            for j, i in enumerate(live):
                t = int(nxt[j])
                if t in (newline, EOS):
                    continue
                out[i].append(t)
                seqs[i].append(t)
                keep.append(i)
            live = keep
    return out


def generative_lines(model, tok, facts: list, bank: FrameBank, rng: random.Random, newline: int, per_fact: int = 1,
                     temperature: float = 0.0, max_new: int = 4, seed: int = 0) -> tuple[list[str], list[tuple[object, str, str]]]:
    """Canon lines whose answers the frozen gestation model writes itself (no stored value read).
    Returns the lines and (fact, prompt, generated answer) for diagnostics."""
    pairs = question_prompts(facts, bank, rng, per_fact)
    gen = generate_closed(model, [[BOS] + tok.encode(p) for _, p in pairs], max_new, newline, temperature, seed)
    lines, rows = [], []
    for (f, p), ids in zip(pairs, gen):
        ans = tok.decode(ids).strip()
        if not ans:
            continue
        lines.append(p + " " + ans)
        rows.append((f, p, ans))
    return lines, rows


def pack_lines(line_ids: list[list[int]], length: int, newline: int, n_seqs: int, rng: random.Random) -> list[list[int]]:
    """`n_seqs` sequences [BOS] + line + newline + line + newline ..., each at most `length`
    tokens, lines drawn at random (with replacement across sequences)."""
    if not line_ids:
        return []
    out = []
    for _ in range(n_seqs):
        seq = [BOS]
        for _ in range(4 * length):
            ln = rng.choice(line_ids)
            if len(seq) + len(ln) + 1 > length:
                if len(seq) > 1:
                    break
                ln = ln[: length - 2]
            seq += list(ln) + [newline]
        out.append(seq)
    return out


def build_keep_canon(kind: str, facts: list, bank: FrameBank, tok, newline: int, length: int, n_seqs: int, seed: int,
                     model=None, per_fact: int = 2) -> tuple[list[list[int]], dict]:
    """The packed canon replay sequences of one replay kind, and a summary (line count, and for
    the generative kinds the share of generated answers equal to the stored value, read for the
    report only)."""
    if kind not in REPLAY_KINDS:
        raise ValueError(f"unknown replay kind {kind!r} ({', '.join(REPLAY_KINDS)})")
    rng = random.Random(f"{seed}:{kind}")
    info: dict = {"kind": kind, "facts": len(facts)}
    if kind == "stored":
        lines = stored_lines(facts, bank, rng, per_fact)
    else:
        if model is None:
            raise ValueError("generative replay needs the gestation model")
        lines, rows = generative_lines(model, tok, facts, bank, rng, newline, per_fact,
                                       temperature=0.0 if kind == "generative" else 1.0, seed=seed)
        info["gen_matches_stored"] = (sum(a.lower() == f.value.lower() for f, _, a in rows) / len(rows)) if rows else float("nan")
        info["examples"] = [p + " " + a for _, p, a in rows[:5]]
    ids = [tok.encode(x) for x in lines]
    info["lines"] = len(lines)
    seqs = pack_lines(ids, length, newline, n_seqs, rng)
    info["seqs"] = len(seqs)
    info["tokens_per_seq"] = (sum(len(s) for s in seqs) / len(seqs)) if seqs else 0.0
    return seqs, info
