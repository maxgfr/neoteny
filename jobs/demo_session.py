# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "30m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Replay visitor sessions on the demo build through the reference day path (issue #31).

A session is a list of lines typed into the page, in order, in one visit: a line ending with `?`
is asked (a fresh context `<|bos|>` + question, memory on and memory off, the answer cut by
neoteny.demo.answer), any other line is fed as a user event (`line + "\\n"`) through the day
(neoteny.day.Day), exactly as the page does. The model is the page's file
(`poucet-30-demo.q8_0.gguf` of maxgfr/poucet-demo at the manifest's revision, sha256 checked) with
the demo build's day constants (`gates.demo.yaml` of the same revision, sha256 checked) and the
browser caps.

Per question the replay records the address cosine of the question to every live pebble, the
candidates (top-4 at or above τ_open), the read set after the conflict rule and the conflicts it
resolved, and the answer read four ways: the page's (`open`), the same store read without the
conflict rule (`open_no_conflict`), without τ_open (`open_any`), and memory off (`closed`); each
with its tokens, their memory mass and readout, the raw greedy text (until a newline or 16
tokens: what the page showed before issue #31) and the answer.

Sessions:
- `--issue31`: the five lines of issue #31;
- `--examples FILE_OR_URL` (web/public/examples.json): every suggested fact, then every suggested
  question, in one visit (the way a visitor uses "Try these"), and each pair alone; a question
  passes if its answer is shown and matches the expected value exactly (the question about a fact
  never stated passes if the page says "does not know yet");
- `--session NAME=FILE` (a JSON list of lines);
- `--select`: choose the suggested pairs again, by the rule of docs/DEMO-BUILD.md (section 7), in
  the page's default mode (`--manifest`: a chat mode if its block's `default` is true).
  Candidates, in this order: the pairs of `--examples`, then pairs of the dev eval visits (dev
  frames only: a fact line holding one fact never corrected and its question, answered right on
  the dev day path in its own visit, `--dev-rows`; in visit and line order). The list is built
  from empty: the first candidate such that every pair of the list and it pass in one session
  (all the facts in order, then all the questions and the questions about facts never stated) is
  appended, and the scan starts again from the top, until `--pairs` pairs or no candidate fits.
  Relations and named persons or pets are never repeated. Writes `<out>/examples.json`.

Modes (issue #38): with `--manifest`, the sessions are replayed on the stream path (the manifest's
`coldStart`, the write gate, Poucet's address) and in each chat mode the manifest has: `chat`
(every statement written, its own start of a visit, Poucet's address) and `chatMeaning` (the
same, the read set of a question chosen by the static embedding of its `address` at `tauEmb`,
neoteny.demo.embed).

Outputs: `<out>/sessions.json`, `<out>/reference.json` (the answers of every session, compact:
the reference the page's replay in CI is held to; the chat modes under `chat_mode` and
`chat_meaning_mode`) and one line per
session in the log (`SESSION {...}`).

    uv run scripts/launch.py jobs/demo_session.py --ref <commit> -- --out /mnt/runs/demo/issue31 --issue31 \\
        --examples https://raw.githubusercontent.com/maxgfr/neoteny/<commit>/web/public/examples.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from neoteny.config import BOS
from neoteny.data.episodes import normalise_answer
from neoteny.day import Day
from neoteny.demo.answer import MAX_ANSWER_TOKENS, cut, greedy_traces
from neoteny.demo.cold_start import start_visit
from neoteny.demo.embed import StaticEmbedder, choose, cosines
from neoteny.jobsutil import day_constants, env_info, gates_for_job, sha256_file, write_json
from neoteny.ledger import addr_cos, resolve
from neoteny.reading import Reader, StoreTensors
from neoteny.store import Store

VARIANTS = ("open", "open_no_conflict", "open_any", "closed")
WORLD_REVISION = "8b3291b57b374e900be1231a4a78f4cc1d7a8154"
ISSUE31 = [
    "btw my next trip is to mombasa",
    "My sister Ines lives in Lyon.",
    "Which city am I planning a trip to?",
    "Where does Ines live?",
    "What is my teacher's first name?",
]


def load_text(src: str) -> str:
    if src.startswith("https://"):
        with urllib.request.urlopen(src) as r:  # noqa: S310 (a pinned raw file of this repository)
            return r.read().decode()
    return Path(src).read_text()


class Replay:
    def __init__(self, model, tok, consts, readout_c, clock: int, cold: dict | None = None, write_all: bool = False,
                 embedder: StaticEmbedder | None = None, tau_emb: float | None = None, top_k: int = 4) -> None:
        """`write_all`, `embedder`, `tau_emb`, `top_k`: chat mode (issue #38)."""
        self.model, self.tok, self.c, self.readout_c, self.clock = model, tok, consts, readout_c, clock
        self.cold = cold
        self.write_all, self.embedder, self.tau_emb, self.top_k = write_all, embedder, tau_emb, top_k
        nl = tok.encode("\n")
        assert len(nl) == 1
        self.nl = nl[0]

    def text(self, ids) -> str:
        return self.tok.decode(list(ids))

    @torch.no_grad()
    def run(self, lines: list[str], expected: dict | None = None, variants: tuple[str, ...] = VARIANTS) -> dict:
        m, tok, c = self.model, self.tok, self.c
        store = Store(c.ring_size, m.cfg.addr_dim)
        day = Day(m, store, c, tokenizer=tok, newline_id=self.nl)
        clock = self.clock
        day.set_clock(clock)
        start_visit(day, self.cold)
        out = []
        for line in lines:
            clock += 20
            day.set_clock(clock)
            if not line.endswith("?"):
                reps = day.feed(line + "\n", origin="user", force_write=self.write_all)
                out.append({"line": line, "kind": "fed", "wrote": [r.wrote for r in reps if r.wrote is not None],
                            "events": [{"tokens": r.tokens, "surprise": r.surprise, "threshold": r.threshold, "wrote": r.wrote,
                                        "read_sets": r.read_sets, "credited": [cr.pebble for cr in r.credited],
                                        "superseded": r.superseded, "erased": r.erased} for r in reps]})
                continue
            out.append(self.ask(store, line, expected, variants))
        live = [store.live[i] for i in sorted(store.live)]
        return {
            "lines": out,
            "pebbles": [{"id": p.id, "text": self.text(p.span), "cue": self.text(p.cue), "status": int(p.status)} for p in live],
            "pebble_addr_cos": [[float(addr_cos(p.addr, q.addr)) for q in live] for p in live],
        }

    @torch.no_grad()
    def ask(self, store: Store, q: str, expected: dict | None, variants: tuple[str, ...] = VARIANTS) -> dict:
        m, c = self.model, self.c
        prompt = [BOS] + self.tok.encode(q)
        st = StoreTensors.live(store, m.cfg, "cpu")
        a = m(torch.tensor([prompt]))["a"][0, -1].float()
        scores = (st.A @ a).numpy() if len(st) else np.zeros(0, np.float32)
        order = sorted(range(len(st)), key=lambda j: (-scores[j], st.ids[j]))
        cand = [st.pebbles[j] for j in order[: m.cfg.top_k] if scores[j] >= np.float32(c.tau_open)]
        chosen = None
        if self.embedder is not None:
            ecos = cosines(self.embedder.encode([q]), self.embedder.encode([self.text(p.span) for p in st.pebbles]))[0]
            chosen = choose(ecos, st.ids, self.tau_emb, self.top_k)
            col = {pid: j for j, pid in enumerate(st.ids)}
            cand = sorted((st.pebbles[col[i]] for i in chosen), key=lambda p: (-scores[col[p.id]], p.id))[: m.cfg.top_k]
        R, pairs = resolve(cand, c)
        row = {
            "line": q, "kind": "asked",
            "address": [{"id": st.ids[j], "cos": float(scores[j]), "text": self.text(st.pebbles[j].span)} for j in order],
            "candidates": [p.id for p in cand], "read_set": [p.id for p in R],
            "conflicts": [{"winner": w.id, "loser": l.id} for w, l in pairs],
        }
        if chosen is not None:
            row["by_meaning"] = [{"id": i, "cos": float(ecos[col[i]])} for i in chosen]
        read_ids = None if chosen is None else [chosen]
        readers = {
            "open": lambda: (Reader(m, store, c), "open"),
            "open_no_conflict": lambda: (Reader(m, store, c, conflict=False), "open"),
            "open_any": lambda: (Reader(m, store, dataclasses.replace(c, tau_open=-1.0)), "open"),
            "closed": lambda: (Reader(m, store, c), "closed"),
        }
        for name in variants:
            rd, mode = readers[name]()
            ids = read_ids if name in ("open", "open_no_conflict") else None
            tr = greedy_traces(rd, [prompt], [MAX_ANSWER_TOKENS], mode, self.tok, self.readout_c, self.nl, read_ids=ids)[0]
            ans = cut(tr)
            unknown = len(tr["tokens"]) == 0 or tr["readout"][0] == "unknown"
            row[name] = {
                "raw": "".join(tr["pieces"]), "end": tr["end"],
                "trace": [{"id": t, "text": p, "mass": round(x, 4), "readout": r}
                          for t, p, x, r in zip(tr["tokens"], tr["pieces"], tr["mass"], tr["readout"])],
                "answer": ans["text"], "ids": ans["tokens"], "stop": ans["stop"], "unknown": unknown,
                "shown": "does not know yet" if unknown else ans["text"].strip(),
            }
        if expected is not None and q in expected:
            gold = expected[q]
            o = row["open"]
            row["expected"] = gold
            row["pass"] = o["unknown"] if gold is None else (not o["unknown"] and normalise_answer(o["answer"]) == normalise_answer(gold))
        return row


def pair_fact(examples: dict, question: str) -> str | None:
    """The fact line of a suggested question: examples.json lists the facts in the order of their
    questions; the question about a fact never stated (expected null) comes last, without a fact."""
    qs = [q for q in examples["questions"] if examples["expected"].get(q) is not None]
    return examples["facts"][qs.index(question)] if question in qs else None


def session_lines(pairs: list[dict], unknown: list[str]) -> list[str]:
    """Every suggested fact in order, then every suggested question, as a visitor uses "Try these"."""
    return [p["fact"] for p in pairs] + [p["question"] for p in pairs] + unknown


def all_pass(rp: Replay, pairs: list[dict], unknown: list[str]) -> tuple[bool, dict]:
    exp = {p["question"]: p["answer"] for p in pairs} | {q: None for q in unknown}
    s = rp.run(session_lines(pairs, unknown), exp, variants=("open",))
    passed = {x["line"]: x["pass"] for x in s["lines"] if x["kind"] == "asked"}
    return all(passed.values()), passed


def candidates(world_revision: str, dev_rows: str, dataset: str) -> list[dict]:
    """Dev pairs: a fact line holding one fact never corrected and its question, answered right on
    the dev day path in its own visit; in visit and line order."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset, "visitor_world/eval_dev.jsonl", repo_type="dataset", revision=world_revision)
    visits = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    right = {(r["visit"], r["question"]) for r in map(json.loads, Path(dev_rows).read_text().splitlines())
             if r["answer"] is not None and r["open_day"]}
    out = []
    for v in visits:
        assert v["split"] == "dev"
        for li, ln in enumerate(v["lines"]):
            same = [x for x in v["lines"] if x["fact"] == ln["fact"]]
            if ln["kind"] != "fact" or len(same) != 1 or ln["frame"].count(":") != 3:
                continue
            for q in v["questions"]:
                if q["kind"] == "fact" and q["fact"] == ln["fact"] and q["answer"] and (v["visit"], q["question"]) in right:
                    out.append({"fact": ln["text"], "question": q["question"], "answer": q["answer"], "key": ln["fact"],
                                "frames": [ln["frame"], q["question_frame"]], "visit": v["visit"], "line": li})
    return out


def select(rp: Replay, examples: dict, pool: list[dict], n_pairs: int) -> tuple[list[dict], list[str], list[dict]]:
    """The selection rule of `--select` (module docstring). Returns the pairs, the questions about
    facts never stated, and a log of the steps."""
    exp = examples["expected"]
    unknown = [q for q in examples["questions"] if exp.get(q) is None]
    current = [{"fact": pair_fact(examples, q), "question": q, "answer": exp[q], "key": examples["frames"][q][0].split(":")[0] + "|",
                "frames": examples["frames"][q], "visit": "examples"} for q in examples["questions"] if exp.get(q) is not None]
    order = current + [c for c in pool if c["question"] not in {p["question"] for p in current}]
    unknown_rel = {examples["frames"][q][0].split(":")[0] for q in unknown}
    pairs: list[dict] = []
    log = []

    def compatible(c: dict) -> bool:
        rel, kin = c["key"].split("|")
        if rel in unknown_rel or any(p["key"].split("|")[0] == rel or p["question"] == c["question"] for p in pairs):
            return False
        # a person or pet already named by a suggested fact is not bound a second time
        return not (kin and any(re.search(rf"\b{re.escape(kin)}\b", p["fact"].lower()) for p in pairs))

    added = True
    while added and len(pairs) < n_pairs:
        added = False
        for c in order:
            if not compatible(c):
                continue
            ok, passed = all_pass(rp, pairs + [c], unknown)
            log.append({"pairs": len(pairs), "candidate": c["question"], "visit": c["visit"], "ok": ok})
            if ok:
                pairs.append(c)
                added = True
                print(f"added {c['question']!r} ({c['visit']}) after {len(log)} checks", flush=True)
                break
    return pairs, unknown, log


def compact(session: dict) -> list[dict]:
    """What the page shows for each line of a session: the reference of web/tests/session.node.ts."""
    out = []
    for x in session["lines"]:
        if x["kind"] == "fed":
            out.append({"line": x["line"], "wrote": len(x["wrote"])})
        else:
            out.append({"line": x["line"], **{lane: {k: x[lane][k] for k in ("unknown", "answer", "ids", "stop")}
                                             for lane in ("open", "closed")}, "expected": x.get("expected", "-"),
                        **({"by_meaning": [y["id"] for y in x["by_meaning"]]} if "by_meaning" in x else {})})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-repo", default="maxgfr/poucet-demo")
    ap.add_argument("--model-revision", default="fbc1c5b4663844970923a83eccb2e2b7b69a8181")
    ap.add_argument("--base-file", default="poucet-30-demo.q8_0.gguf")
    ap.add_argument("--base-sha256", default="46b63d456d362a1485069afdc40b71d94e16a15b1dbc312bcda76edf74fc7195")
    ap.add_argument("--gates-file", default="gates.demo.yaml")
    ap.add_argument("--gates-sha256", default="9d0281a0a5a529c925673ce5bbabe8880fcb53c840a42eeb3ac8e6b78a58e4fc")
    ap.add_argument("--live-cap", type=int, default=2048)
    ap.add_argument("--reserve-cap", type=int, default=8192)
    ap.add_argument("--clock", type=int, default=1_767_225_600)
    ap.add_argument("--issue31", action="store_true")
    ap.add_argument("--examples", default=None)
    ap.add_argument("--session", action="append", default=[], help="NAME=FILE (a JSON list of lines)")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--pairs", type=int, default=7)
    ap.add_argument("--dataset", default="maxgfr/neoteny-world")
    ap.add_argument("--world-revision", default=WORLD_REVISION)
    ap.add_argument("--dev-rows", default="/mnt/runs/demo/eval_thr/s3000/day_0.5942675769329071_visitor_dev.rows.jsonl")
    ap.add_argument("--manifest", default=None,
                    help="web/public/manifest.json (path or pinned raw URL): the start of a visit (`coldStart`)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_grad_enabled(False)
    from huggingface_hub import hf_hub_download

    from neoteny.export.gguf import load_gguf

    base = hf_hub_download(a.model_repo, a.base_file, revision=a.model_revision)
    gates = hf_hub_download(a.model_repo, a.gates_file, revision=a.model_revision)
    for path, want in ((base, a.base_sha256), (gates, a.gates_sha256)):
        if sha256_file(path) != want:
            raise SystemExit(f"{path}: sha256 {sha256_file(path)}, expected {want}")
    g = gates_for_job(gates, "unregistered")  # the demo build's gates: exploratory, outside prereg-v1
    consts = day_constants(g, live_cap=a.live_cap, reserve_cap=a.reserve_cap)
    readout_c = (float(g["need_temperature"]), float(g["theta_memory"]), float(g["theta_habit"]))
    b = load_gguf(base)
    manifest = json.loads(load_text(a.manifest)) if a.manifest else {}
    model, tok = b.model.float().eval(), b.tokenizer
    out = Path(a.out)
    modes: dict[str, Replay] = {"stream": Replay(model, tok, consts, readout_c, a.clock, manifest.get("coldStart"))}
    # the chat modes (issue #38): manifest block, page mode, reference key
    chat_blocks = {"chat": ("chat", "chat_mode"), "chat-meaning": ("chatMeaning", "chat_meaning_mode")}
    default = "stream"
    for mode, (key, _) in chat_blocks.items():
        chat = manifest.get(key)
        if not chat:
            continue
        ad = chat.get("address")
        emb = None
        if ad:
            emb = StaticEmbedder.from_hub(ad["repo"], ad["revision"], {f: x["sha256"] for f, x in ad["files"].items()})
        modes[mode] = Replay(model, tok, consts, readout_c, a.clock, chat.get("coldStart"), write_all=chat["writeEveryStatement"],
                             embedder=emb, tau_emb=ad["tauEmb"] if ad else None, top_k=ad["topK"] if ad else 4)
        if chat.get("default") and default == "stream":
            default = mode
    examples = json.loads(load_text(a.examples)) if a.examples else None
    selection = None
    if examples is not None and a.select:
        pool = candidates(a.world_revision, a.dev_rows, a.dataset)
        pairs, unknown, log = select(modes[default], examples, pool, a.pairs)
        print("SELECTED", default, json.dumps([p["question"] for p in pairs]), f"(pool {len(pool)})", flush=True)
        selection = {"mode": default, "pool": len(pool), "log": log}
        examples = {
            "source": examples["source"],
            "facts": [p["fact"] for p in pairs],
            "questions": [p["question"] for p in pairs] + unknown,
            "expected": {p["question"]: p["answer"] for p in pairs} | {q: None for q in unknown},
            "frames": {p["question"]: p["frames"] for p in pairs} | {q: examples["frames"][q] for q in unknown},
        }
        write_json(out / "examples.json", examples, indent=2)

    by_mode: dict[str, dict[str, dict]] = {}
    for mode, rp in modes.items():
        sessions: dict[str, dict] = {}
        if a.issue31:
            sessions["issue31"] = rp.run(ISSUE31)
        for spec in a.session:
            name, path = spec.split("=", 1)
            sessions[name] = rp.run(json.loads(load_text(path)))
        if examples is not None:
            exp = examples["expected"]
            sessions["examples_together"] = rp.run(examples["facts"] + examples["questions"], exp)
            for i, q in enumerate(examples["questions"]):
                f = pair_fact(examples, q)
                sessions[f"examples_alone_{i}"] = rp.run(([f] if f else []) + [q], exp)
        for name, s_ in sessions.items():
            print("SESSION", mode, name, json.dumps([
                {"line": x["line"], "wrote": x["wrote"]} if x["kind"] == "fed" else
                {"line": x["line"], "candidates": x["candidates"], "read_set": x["read_set"], "conflicts": x["conflicts"],
                 "address": [(y["id"], round(y["cos"], 3)) for y in x["address"]],
                 **({"by_meaning": [(y["id"], round(y["cos"], 3)) for y in x["by_meaning"]]} if "by_meaning" in x else {}),
                 **{k: x[k]["shown"] for k in VARIANTS}, "open_raw": x["open"]["raw"], "pass": x.get("pass")}
                for x in s_["lines"]], ensure_ascii=False), flush=True)
        by_mode[mode] = sessions

    def passes(sessions: dict) -> dict | None:
        together = sessions.get("examples_together")
        return None if together is None else {x["line"]: x["pass"] for x in together["lines"] if x["kind"] == "asked"}

    def ref_of(sessions: dict) -> dict:
        return {k: compact(v) for k, v in sessions.items() if k == "issue31" or k == "examples_together"}

    summary = {
        "env": env_info(), "model_repo": a.model_repo, "model_revision": a.model_revision, "base_sha256": a.base_sha256,
        "gates_sha256": a.gates_sha256, "consts": dataclasses.asdict(consts),
        "readout": dict(zip(("T_c", "theta_m", "theta_h"), readout_c)), "max_answer_tokens": MAX_ANSWER_TOKENS,
        "clock": a.clock, "default_mode": default, "examples_together_pass": {m: passes(v) for m, v in by_mode.items()},
        "selection": selection, "sessions": by_mode, "seconds": time.time() - t0,
    }
    write_json(out / "sessions.json", summary)
    ref = {"about": "Reference answers of jobs/demo_session.py (the Python day path) for web/tests/session.node.ts",
           "model_repo": a.model_repo, "model_revision": a.model_revision, "clock": a.clock, "clock_step": 20,
           "default_mode": default, "cold_start": manifest.get("coldStart"), "sessions": ref_of(by_mode["stream"])}
    for mode, (key, ref_key) in chat_blocks.items():
        if mode in by_mode:
            ref[ref_key] = {"chat": manifest[key], "sessions": ref_of(by_mode[mode])}
    write_json(out / "reference.json", ref, indent=1)
    print("PASS", json.dumps(summary["examples_together_pass"]), flush=True)

if __name__ == "__main__":
    main()
