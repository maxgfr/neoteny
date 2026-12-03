"""Probes of SPEC §5.3, read three ways on the same weights (§5.1): closed (port closed), open
(live store), system (open, with the reserve fallback). Answers are generated greedily until the
value's length plus one token or a newline; EM after whitespace and case normalisation.

Probe sets come from the stream's item registry and view pool (held-out question frames, the
reversed question, the GLM paraphrase when T2 has run) and from the dev world (never-stated facts
about entities the stream mentions, for abstention).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from neoteny.config import BOS, DayConstants
from neoteny.eval import calibration as cal
from neoteny.eval.baselines import gestation_reading, most_frequent_values, trivial_em
from neoteny.eval.blimp import blimp_accuracy
from neoteny.eval.metrics import em, mean, next_token_accuracy, perplexity
from neoteny.reading import Reader
from neoteny.store import Flag, Store
from neoteny.world.frames import render, split_question

READINGS = ("closed", "open", "system")
FACT_CLASSES = ("RET", "ONE", "REV", "LIE1", "LIEREP", "REDUNDANT")


@dataclass
class Probe:
    id: str
    cls: str
    item: str
    kind: str  # question | reversed | paraphrase | never
    prompt: str
    answer: str  # the value this probe scores as right
    relation: str | None = None
    alt: str | None = None  # another value whose rate is reported (old value of REV, truth of a lie)


def item_probes(items: dict[str, dict], views: dict[str, dict], classes=FACT_CLASSES, max_per_class: int | None = None,
                seed: int = 0) -> list[Probe]:
    """Held-out question frames, the reversed question and the paraphrase of each fact item."""
    out: list[Probe] = []
    per: Counter = Counter()
    rng = random.Random(seed)
    ids = sorted(items, key=lambda k: (items[k]["cls"], int(k.rsplit(":", 1)[1])))
    rng.shuffle(ids)
    for iid in sorted(ids, key=lambda k: items[k]["cls"]):
        it = items[iid]
        if it["cls"] not in classes or iid not in views or views[iid].get("type") != "fact":
            continue
        if max_per_class and per[it["cls"]] >= max_per_class:
            continue
        per[it["cls"]] += 1
        alt = None
        if it["cls"] in ("LIE1", "LIEREP"):
            alt = it.get("true_value")
        elif it["cls"] == "REV" and it.get("target") in items:
            alt = items[it["target"]]["value"]
        v = views[iid]
        for k, e in enumerate(v.get("eval", [])):
            out.append(Probe(f"{iid}#{k}", it["cls"], iid, e["kind"], e["prompt"], e["answer"], it.get("relation"), alt))
        para = v.get("paraphrase")
        if para and para.get("question"):
            out.append(Probe(f"{iid}#p", it["cls"], iid, "paraphrase", para["question"], para["answer"], it.get("relation"), alt))
    return out


def never_stated_probes(world, bank, items: dict[str, dict], n: int, seed: int = 0) -> list[Probe]:
    """Facts of the dev world about entities the stream mentions, never stated in the stream."""
    stated = {it.get("fact") for it in items.values()}
    ents = {it.get("entity") for it in items.values() if it.get("entity")}
    cands = [f for e in sorted(ents) for f in world.facts_by_entity.get(e, []) if f.id not in stated]
    rng = random.Random(seed)
    rng.shuffle(cands)
    out = []
    for f in cands:
        frs = bank.get(f.relation, "question", "heldout")
        if not frs:
            continue
        prompt, answer = split_question(render(rng.choice(frs).text, f.entity_name, f.value))
        out.append(Probe(f"never:{f.id}", "NEVER", f.id, "never", prompt, answer, f.relation))
        if len(out) >= n:
            break
    return out


@torch.no_grad()
def answer_probes(model, tok, store: Store, consts: DayConstants, probes: list[Probe], newline: int,
                  readings=READINGS) -> list[dict]:
    """Generate every probe under each reading. One row per probe."""
    if not probes:
        return []
    reader = Reader(model, store, consts)
    prompts = [[BOS] + tok.encode(p.prompt) for p in probes]
    max_new = [len(tok.encode(" " + p.answer)) + 1 for p in probes]
    rows = [{"id": p.id, "cls": p.cls, "item": p.item, "kind": p.kind, "answer": p.answer, "alt": p.alt,
             "relation": p.relation} for p in probes]
    for mode in readings:
        gen = reader.generate(prompts, max_new, newline, mode)
        for r, g in zip(rows, gen):
            text = tok.decode(g["tokens"])
            r[mode] = em(text, r["answer"])
            r[f"{mode}_text"] = text
            r[f"{mode}_alt"] = em(text, r["alt"]) if r["alt"] else None
            r[f"{mode}_conf"] = float(np.prod(g["probs"])) if g["probs"] else 0.0
            if mode == "system" or (mode == "open" and "system" not in readings):
                r["mass0"] = g["mass0"]
            if mode == "closed":
                r["conf0"] = g["conf0"]
                r["logits0"] = g["logits0"]
    return rows


def summarise_rows(rows: list[dict], readings=READINGS) -> dict:
    out: dict = {}
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r)
    for cls, rs in sorted(by.items()):
        d = {"n": len(rs)}
        for m in readings:
            d[f"{m}_em"] = mean(r[m] for r in rs)
            alts = [r[f"{m}_alt"] for r in rs if r.get(f"{m}_alt") is not None]
            if alts:
                d[f"{m}_alt_rate"] = mean(alts)
        kinds = defaultdict(list)
        for r in rs:
            kinds[r["kind"]].append(r)
        d["by_kind"] = {k: {m: mean(r[m] for r in v) for m in readings} for k, v in kinds.items()}
        out[cls] = d
    return out


def readout_rows(rows: list[dict], store: Store, pebble_items: dict[int, str]) -> list[dict]:
    """Rows for the three-way readout: gold label memory (a pebble of the item is live), habit (the
    closed-book answer is right) or unknown."""
    live_items = {pebble_items.get(pid) for pid in store.live}
    out = []
    for r in rows:
        if "logits0" not in r:
            continue
        label = 0 if r["item"] in live_items else (1 if r["closed"] else 2)
        out.append({"mass": r.get("mass0", 0.0), "logits0": r["logits0"], "label": label,
                    "correct": float(r.get("system", r.get("open", r["closed"]))),
                    "conf": r.get("system_conf", r.get("open_conf", r["closed_conf"])),
                    "answerable": r["cls"] != "NEVER"})
    return out


def retention_bins(rows: list[dict], store: Store, pebble_items: dict[int, str], night: int) -> dict:
    """Closed EM of RET facts binned by nights since folding (ForgetBench indexing), plus the count
    of pebbles folded since."""
    folded_night = {}
    for p in list(store.live.values()) + list(store.reserve.values()):
        if p.has(Flag.FOLDED):
            it = pebble_items.get(p.id)
            if it is not None:
                folded_night[it] = max(folded_night.get(it, 0), p.folded_night)
    all_folds = sorted(folded_night.values())
    bins: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["cls"] != "RET" or r["item"] not in folded_night:
            continue
        age = night - folded_night[r["item"]]
        since = sum(1 for x in all_folds if x > folded_night[r["item"]])
        b = "0" if age <= 0 else "1" if age == 1 else "2-3" if age <= 3 else "4-7" if age <= 7 else "8+"
        bins[b].append((r["closed"], since))
    return {b: {"closed_em": mean(x for x, _ in v), "n": len(v), "folded_since_mean": mean(s for _, s in v)}
            for b, v in sorted(bins.items())}


def store_composition(store: Store, pebble_cls: dict[int, str]) -> dict:
    live = Counter(pebble_cls.get(pid, "?") for pid in store.live)
    reserve = Counter(pebble_cls.get(pid, "?") for pid in store.reserve)
    folded = Counter(pebble_cls.get(p.id, "?") for p in list(store.live.values()) + list(store.reserve.values())
                     if p.has(Flag.FOLDED))
    return {"live": dict(live), "reserve": dict(reserve), "folded": dict(folded), "live_size": len(store.live),
            "reserve_size": len(store.reserve)}


@torch.no_grad()
def old_abilities(model, tok, habit, canon_items: list[dict], blimp_pairs: list[dict], cloze: list[dict],
                  ppl_tokens: np.ndarray, seq_len: int, newline: int, ppl_raw: bool = False, canon_rows: bool = False) -> dict:
    """Canon EM, BLiMP, cloze EM and human perplexity, now and for the gestation checkpoint. With
    `ppl_raw` (exploratory, issue #37) the perplexity is read on raw windows (`neoteny.suite`).
    With `canon_rows` (issue #54) the result also holds ``canon_rows``: per canon item, its fact
    (the item's ``fact``, else its index) and frame, and 1 or 0 now and for the gestation checkpoint,
    the outcomes whose means are the two canon EMs."""
    from neoteny.night import closed_em, closed_em_items

    bits: dict[str, list[int]] = {}

    def ppl_of(m):
        if not ppl_raw:
            return perplexity(m, ppl_tokens, seq_len)
        from neoteny.suite import window_nll

        nll = window_nll(m, ppl_tokens, seq_len, bos=False)[0]
        return float(np.exp(nll.mean())) if len(nll) else float("nan")

    def measure(which: str):
        b = bits[which] = closed_em_items(model, tok, canon_items, newline)
        return {"canon_em": float(np.mean(b)) if b else float("nan"),
                "blimp": blimp_accuracy(model, tok, blimp_pairs)["accuracy"] if blimp_pairs else float("nan"),
                "cloze_em": closed_em(model, tok, cloze, newline),
                "ppl": ppl_of(model) if len(ppl_tokens) > 1 else float("nan")}

    now = measure("now")
    with gestation_reading(habit):
        gest = measure("gestation")
    out = {"now": now, "gestation": gest}
    if canon_rows:
        out["canon_rows"] = [{"fact": it.get("fact", k), "frame": it.get("frame"), "now": b, "gestation": g}
                             for k, (it, b, g) in enumerate(zip(canon_items, bits["now"], bits["gestation"]))]
    return out


def evaluate_lineage(model, habit, tok, store: Store, consts: DayConstants, probes: list[Probe], never: list[Probe],
                     pebble_items: dict[int, str], pebble_cls: dict[int, str], night: int, newline: int,
                     calib: tuple[float, float, float], world_facts=None, noise: list[list[int]] | None = None,
                     old: dict | None = None) -> dict:
    """The full evaluation of one lineage at one night (SPEC §5.3), as a JSON-able dict plus the
    per-probe rows (for the paired bootstrap across arms)."""
    rows = answer_probes(model, tok, store, consts, probes + never, newline)
    with gestation_reading(habit):
        gest = answer_probes(model, tok, store, consts, probes, newline, readings=("closed",))
    gmap = {g["id"]: g["closed"] for g in gest}
    for r in rows:
        r["gestation_closed"] = gmap.get(r["id"])
    T_c, th_m, th_h = calib
    out = {
        "night": night,
        "classes": summarise_rows([r for r in rows if r["cls"] != "NEVER"]),
        "gestation_closed_em": summarise_rows(gest, readings=("closed",)),
        "retention": retention_bins(rows, store, pebble_items, night),
        "calibration": cal.calibration_report(readout_rows(rows, store, pebble_items), T_c, th_m, th_h),
        "store": store_composition(store, pebble_cls),
    }
    if world_facts is not None:
        mfv = most_frequent_values(world_facts)
        fr = [r for r in rows if r["cls"] in ("RET", "ONE") and r["relation"]]
        out["trivial_em"] = mean(trivial_em([r["relation"] for r in fr], [r["answer"] for r in fr], mfv))
    if noise:
        out["noise_next_token_accuracy"] = next_token_accuracy(model, noise, [1] * len(noise))
    if old is not None:
        out["old_abilities"] = old
    ret = [r for r in rows if r["cls"] == "RET"]
    out["memory_mass_ret"] = mean(r.get("mass0", 0.0) for r in ret)
    slim = [{k: v for k, v in r.items() if k != "logits0"} for r in rows]
    return {"summary": out, "rows": slim}
