"""The day-path reading of M6 (jobs/visitor_probe.py) on visits with facts, corrections and
questions about facts never stated (issue #24, exploratory). CPU, fp32, as the probe.

A visit's lines are fed as user events through the day (`line + "\\n"`, the page's path), then each
question is answered greedily in a fresh context (`<|bos|>` + question), the answer cut where the
page cuts it (neoteny.demo.answer: a newline, the end of the copied span, a sentence end or 16
tokens), read four ways:

- `open_day`: the live store with the given day constants (the demo);
- `open_day_any`: the same store without τ_open (the top-4 pebbles by address are always read);
- `open_teach` / `open_teach_any`: a store of exactly one taught pebble per line (no write gate);
- `closed`: memory off.

Chat mode and the address by meaning (issue #38): with `chat`, every line is written as a pebble
(the write gate is bypassed: `Day.feed(..., force_write=True)`); with an `embedder`, each row also
holds the static-embedding cosines of the question to the gold pebble and the top-1 other pebble
(`gold_emb_cos`, `top1_other_emb_cos`), and with `address="emb"` the `open_day` reading takes its
read set from them (neoteny.demo.embed: at most K pebbles at or above `tau_emb`), the same for every
answer token; `open_day_any` and the taught readings keep Poucet's own address.

Exact match compares that answer with the gold value (`*` fields). The `*_k` fields keep the
reading used before issue #31: the first `len(tokens(" " + gold)) + 1` greedy tokens (up to a
newline), the same greedy trace cut otherwise.

Per question: the answers, the memory mass and closed-book confidence at the first answer token,
the three-way readout there (memory if mass ≥ θ_m, habit if the confidence at temperature T_c is
≥ θ_h, unknown otherwise), whether the page would show "does not know yet" (no token, or the
first token's readout is unknown), and the address cosines of the question against the live
store of the day: of the line that states the fact (the gold pebble: the correction for a
corrected fact) and the top-1 over the other pebbles.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from neoteny.config import BOS
from neoteny.data.episodes import normalise_answer
from neoteny.day import Day
from neoteny.demo.answer import MAX_ANSWER_TOKENS, cut, greedy_traces
from neoteny.demo.cold_start import start_visit
from neoteny.demo.embed import choose, cosines
from neoteny.reading import Reader, StoreTensors
from neoteny.store import Store

UNKNOWN_MAX_NEW = 8


def em(text: str, answer: str | None) -> bool:
    return answer is not None and normalise_answer(text) == normalise_answer(answer)


def readout(mass0: float, logits0: torch.Tensor, T_c: float, theta_m: float, theta_h: float) -> str:
    if mass0 >= theta_m:
        return "memory"
    conf = float(torch.softmax(logits0.float() / T_c, -1).max())
    return "habit" if conf >= theta_h else "unknown"


@torch.no_grad()
def _address(model, prompts: list[list[int]]) -> torch.Tensor:
    return torch.stack([model(torch.tensor([pr]))["a"][0, -1] for pr in prompts]).float()


@torch.no_grad()
def read_visits(model, tok, consts, visits: list[dict], readout_consts: tuple[float, float, float], clock: int = 1_767_225_600,
                set_name: str = "visitor", log=print, cold: dict | None = None, chat: bool = False, embedder=None,
                address: str = "poucet", tau_emb: float | None = None, teach: bool = True) -> list[dict]:
    """Rows, one per question of every visit. `readout_consts` = (T_c, θ_m, θ_h). `cold`: the
    start of each visit of the day path (neoteny.demo.cold_start: ring prior, preamble). `chat`,
    `embedder`, `address`, `tau_emb`: issue #38 (module docstring). `teach=False` skips the taught
    store."""
    if address == "emb" and (embedder is None or tau_emb is None):
        raise ValueError("the address by meaning needs an embedder and tau_emb")
    T_c, th_m, th_h = readout_consts
    nl = tok.encode("\n")
    assert len(nl) == 1
    nl = nl[0]
    any_consts = dataclasses.replace(consts, tau_open=-1.0)
    rows = []
    for vi, v in enumerate(visits):
        qs = v["questions"]
        if not qs:
            continue
        prompts = [[BOS] + tok.encode(q["question"]) for q in qs]
        max_k = [len(tok.encode(" " + q["answer"])) + 1 if q["answer"] is not None else UNKNOWN_MAX_NEW for q in qs]
        # one greedy trace per question, long enough for both readings
        max_new = [max(k, MAX_ANSWER_TOKENS) for k in max_k]

        def gen(reader, mode, read_ids=None):
            return greedy_traces(reader, prompts, max_new, mode, tok, readout_consts, nl, read_ids=read_ids)

        store = Store(consts.ring_size, model.cfg.addr_dim)
        day = Day(model, store, consts, tokenizer=tok, newline_id=nl)
        day.set_clock(clock)
        start_visit(day, cold)
        line_peb: dict[int, list[int]] = {}
        for li, ln in enumerate(v["lines"]):
            reps = day.feed(ln["text"] + "\n", origin="user", force_write=chat)
            line_peb[li] = [r.wrote for r in reps if r.wrote is not None]
        qa = _address(model, prompts)
        st = StoreTensors.live(store, model.cfg, "cpu")
        cos = (qa @ st.A.t()).numpy() if len(st) else np.zeros((len(qs), 0))
        col = {pid: j for j, pid in enumerate(st.ids)}
        ecos = None
        if embedder is not None:
            ecos = cosines(embedder.encode([q["question"] for q in qs]), embedder.encode([tok.decode(p.span) for p in st.pebbles]))
        read_ids = None
        if address == "emb":
            read_ids = [choose(ecos[j], st.ids, tau_emb, model.cfg.top_k) for j in range(len(qs))]

        rd = Reader(model, store, consts)
        g_open = gen(rd, "open", read_ids)
        g_closed = gen(rd, "closed")
        g_any = gen(Reader(model, store, any_consts), "open")
        readings = [("open_day", g_open), ("open_day_any", g_any)]
        if teach:
            store_t = Store(consts.ring_size, model.cfg.addr_dim)
            day_t = Day(model, store_t, consts, tokenizer=tok, newline_id=nl)
            day_t.set_clock(clock)
            taught = {li: day_t.teach("", ln["text"], "user") for li, ln in enumerate(v["lines"])}
            readings += [("open_teach", gen(Reader(model, store_t, consts), "open")),
                         ("open_teach_any", gen(Reader(model, store_t, any_consts), "open"))]
            stt = StoreTensors.live(store_t, model.cfg, "cpu")
            cos_t = (qa @ stt.A.t()).numpy()
            col_t = {pid: j for j, pid in enumerate(stt.ids)}
        readings.append(("closed", g_closed))

        # the line that holds each fact's current value: the last line of that fact
        last_line = {}
        for li, ln in enumerate(v["lines"]):
            last_line[ln.get("fact", li)] = li
        for j, q in enumerate(qs):
            li = last_line.get(q.get("fact")) if q["answer"] is not None else None
            gold_ids = [p for p in line_peb.get(li, []) if p in col] if li is not None else []
            gold_cols = [col[p] for p in gold_ids]
            others = np.ones(cos.shape[1], dtype=bool)
            others[gold_cols] = False
            tcol = col_t.get(taught.get(li)) if teach and li is not None else None
            row = {
                "set": set_name, "visit": v.get("visit", vi), "kind": q["kind"], "relation": q.get("relation"),
                "style": q.get("style"), "question": q["question"], "answer": q["answer"], "max_new": max_k[j], "gold_line": li,
                "gold_written": bool(gold_ids) if q["answer"] is not None else None,
                "gold_cos_day": float(cos[j, gold_cols].max()) if gold_cols else None,
                "top1_other_cos_day": float(cos[j, others].max()) if others.any() else None,
            }
            if teach:
                row["gold_cos_teach"] = float(cos_t[j, tcol]) if tcol is not None else None
                row["top1_other_cos_teach"] = (float(np.delete(cos_t[j], tcol).max()) if tcol is not None and cos_t.shape[1] > 1
                                               else (float(cos_t[j].max()) if tcol is None and cos_t.shape[1] else None))
            if ecos is not None:
                row["gold_emb_cos"] = float(ecos[j, gold_cols].max()) if gold_cols else None
                row["top1_other_emb_cos"] = float(ecos[j, others].max()) if others.any() else None
            row["address"] = address
            if read_ids is not None:
                row["read_set"] = read_ids[j]
                row["gold_in_read_set"] = bool(set(gold_ids) & set(read_ids[j])) if q["answer"] is not None else None
            for name, g in readings:
                r = g[j]
                ro = readout(r["mass0"], r["logits0"], T_c, th_m, th_h) if "logits0" in r else "unknown"
                ans = cut(r)
                k_text = tok.decode(r["tokens"][: max_k[j]])
                row[f"{name}_text"] = ans["text"]
                row[name] = em(ans["text"], q["answer"])
                row[f"{name}_stop"] = ans["stop"]
                row[f"{name}_k_text"] = k_text
                row[f"{name}_k"] = em(k_text, q["answer"])
                row[f"{name}_mass0"] = r["mass0"]
                row[f"{name}_readout"] = ro
                row[f"{name}_flag_unknown"] = (len(r["tokens"]) == 0) or ro == "unknown"
            rows.append(row)
        vr = [r for r in rows if r["visit"] == v.get("visit", vi) and r["set"] == set_name]
        kn = [r for r in vr if r["answer"] is not None]
        uk = [r for r in vr if r["answer"] is None]
        log(f"{set_name} visit {vi}: live {len(store.live)}, open_day {np.mean([r['open_day'] for r in kn]) if kn else 0:.2f}, "
            f"open_day_any {np.mean([r['open_day_any'] for r in kn]) if kn else 0:.2f}, "
            f"open_teach_any {np.mean([r['open_teach_any'] for r in kn]) if kn and teach else 0:.2f}, "
            f"unknown flagged {np.mean([r['open_day_flag_unknown'] for r in uk]) if uk else 0:.2f}", flush=True)
    return rows


def summarise(rows: list[dict]) -> dict:
    """Rates by kind of question (fact, revision, unknown) and over all answerable questions."""

    def rate(rs, k):
        return float(np.mean([bool(r[k]) for r in rs])) if rs else None

    def block(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0}
        out = {"n": len(rs)}
        ans = [r for r in rs if r["answer"] is not None]
        unk = [r for r in rs if r["answer"] is None]
        for k in ("open_day", "open_day_any", "open_teach", "open_teach_any", "closed"):
            if k not in rs[0]:
                continue
            if ans:
                out[f"{k}_em"] = rate(ans, k)
                out[f"{k}_em_k"] = rate(ans, f"{k}_k")
                # answered = the page shows an answer (not "does not know yet"); right among answered
                answered = [r for r in ans if not r[f"{k}_flag_unknown"]]
                out[f"{k}_answered"] = len(answered) / len(ans)
                out[f"{k}_flag_unknown_known"] = 1 - len(answered) / len(ans)
            if unk:
                out[f"{k}_flag_unknown_unknown"] = rate(unk, f"{k}_flag_unknown")
                out[f"{k}_memory_readout_unknown"] = float(np.mean([r[f"{k}_readout"] == "memory" for r in unk]))
                out[f"{k}_mass0_unknown_mean"] = float(np.mean([r[f"{k}_mass0"] for r in unk]))
            if ans:
                out[f"{k}_mass0_known_mean"] = float(np.mean([r[f"{k}_mass0"] for r in ans]))
        if ans:
            out["written"] = rate(ans, "gold_written")
            g = [r["gold_cos_day"] for r in ans if r["gold_cos_day"] is not None]
            out["gold_cos_day_mean"] = float(np.mean(g)) if g else None
            if "gold_emb_cos" in ans[0]:
                g = [r["gold_emb_cos"] for r in ans if r["gold_emb_cos"] is not None]
                out["gold_emb_cos_mean"] = float(np.mean(g)) if g else None
            if "gold_in_read_set" in ans[0]:
                out["gold_in_read_set"] = rate(ans, "gold_in_read_set")
        if unk and "read_set" in unk[0]:
            out["unknown_read_set_nonempty"] = float(np.mean([bool(r["read_set"]) for r in unk]))
        return out

    res = {"all": block(rows)}
    for kind in ("fact", "revision", "unknown"):
        res[kind] = block([r for r in rows if r["kind"] == kind])
    for st in ("careful", "quick"):
        res[f"style_{st}"] = block([r for r in rows if r.get("style") == st and r["answer"] is not None])
    return res


def control_visits(data, n_facts: int, group: int = 20, unknown: int = 8, seed: int = 0) -> list[dict]:
    """Dev-world facts in the frames of gestation (a train statement fed, a held-out question
    asked), as jobs/visitor_probe.py's control, plus questions about dev facts never stated."""
    from neoteny.eval.reading_gates import dev_builder
    from neoteny.world.frames import render, split_question

    b = dev_builder(data, 256, seed=seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(b.heldout))
    facts = [b.heldout[i] for i in order[:n_facts]]
    spare = [b.heldout[i] for i in order[n_facts : n_facts + unknown * (n_facts // group + 1)]]
    visits = []
    for k in range(0, len(facts), group):
        lines, qs = [], []
        for f in facts[k : k + group]:
            text, _, _ = b._statement(f)
            fr = b._choice(b.bank.get(f.relation, "question", "heldout"))
            q, ans = split_question(render(fr.text, f.entity_name, f.value))
            lines.append({"text": text, "kind": "fact", "fact": f.id})
            qs.append({"question": q, "answer": ans, "kind": "fact", "fact": f.id, "relation": f.relation, "style": "world"})
        for f in spare[(k // group) * unknown : (k // group + 1) * unknown]:
            fr = b._choice(b.bank.get(f.relation, "question", "heldout"))
            q, _ = split_question(render(fr.text, f.entity_name, f.value))
            qs.append({"question": q, "answer": None, "kind": "unknown", "fact": f.id, "relation": f.relation, "style": "world"})
        visits.append({"visit": f"control{k // group:03d}", "lines": lines, "questions": qs})
    return visits


def probe_visits(items: list[dict], group: int = 20, seed: int = 0) -> list[dict]:
    """The 314 items of the M6 visitor probe as visits of `group` facts (shuffled with `seed`, as
    jobs/visitor_probe.py)."""
    import random

    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    visits = []
    for k in range(0, len(items), group):
        grp = items[k : k + group]
        visits.append({"visit": f"probe{k // group:03d}",
                       "lines": [{"text": it["fact"], "kind": "fact", "fact": it["id"]} for it in grp],
                       "questions": [{"question": it["question"], "answer": it["answer"], "kind": "fact", "fact": it["id"],
                                      "relation": it.get("topic"),
                                      "style": "careful" if str(it.get("style", "")).startswith("careful") else "quick"}
                                     for it in grp]})
    return visits
