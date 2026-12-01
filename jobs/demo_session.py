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
- `--session NAME=FILE` (a JSON list of lines).

Outputs: `<out>/sessions.json` and one line per session in the log (`SESSION {...}`).

    uv run scripts/launch.py jobs/demo_session.py --ref <commit> -- --out /mnt/runs/demo/issue31 --issue31 \\
        --examples https://raw.githubusercontent.com/maxgfr/neoteny/<commit>/web/public/examples.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from neoteny.config import BOS
from neoteny.data.episodes import normalise_answer
from neoteny.day import Day
from neoteny.demo.answer import MAX_ANSWER_TOKENS, cut, greedy_traces
from neoteny.jobsutil import day_constants, env_info, gates_for_job, sha256_file, write_json
from neoteny.ledger import addr_cos, resolve
from neoteny.reading import Reader, StoreTensors
from neoteny.store import Store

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
    def __init__(self, model, tok, consts, readout_c, clock: int) -> None:
        self.model, self.tok, self.c, self.readout_c, self.clock = model, tok, consts, readout_c, clock
        nl = tok.encode("\n")
        assert len(nl) == 1
        self.nl = nl[0]

    def text(self, ids) -> str:
        return self.tok.decode(list(ids))

    @torch.no_grad()
    def run(self, lines: list[str], expected: dict | None = None) -> dict:
        m, tok, c = self.model, self.tok, self.c
        store = Store(c.ring_size, m.cfg.addr_dim)
        day = Day(m, store, c, tokenizer=tok, newline_id=self.nl)
        clock = self.clock
        day.set_clock(clock)
        out = []
        for line in lines:
            clock += 20
            day.set_clock(clock)
            if not line.endswith("?"):
                reps = day.feed(line + "\n", origin="user")
                out.append({"line": line, "kind": "fed", "wrote": [r.wrote for r in reps if r.wrote is not None],
                            "events": [{"tokens": r.tokens, "surprise": r.surprise, "threshold": r.threshold, "wrote": r.wrote,
                                        "read_sets": r.read_sets, "credited": [cr.pebble for cr in r.credited],
                                        "superseded": r.superseded, "erased": r.erased} for r in reps]})
                continue
            out.append(self.ask(store, line, expected))
        live = [store.live[i] for i in sorted(store.live)]
        return {
            "lines": out,
            "pebbles": [{"id": p.id, "text": self.text(p.span), "cue": self.text(p.cue), "status": int(p.status)} for p in live],
            "pebble_addr_cos": [[float(addr_cos(p.addr, q.addr)) for q in live] for p in live],
        }

    @torch.no_grad()
    def ask(self, store: Store, q: str, expected: dict | None) -> dict:
        m, c = self.model, self.c
        prompt = [BOS] + self.tok.encode(q)
        st = StoreTensors.live(store, m.cfg, "cpu")
        a = m(torch.tensor([prompt]))["a"][0, -1].float()
        scores = (st.A @ a).numpy() if len(st) else np.zeros(0, np.float32)
        order = sorted(range(len(st)), key=lambda j: (-scores[j], st.ids[j]))
        cand = [st.pebbles[j] for j in order[: m.cfg.top_k] if scores[j] >= np.float32(c.tau_open)]
        R, pairs = resolve(cand, c)
        row = {
            "line": q, "kind": "asked",
            "address": [{"id": st.ids[j], "cos": float(scores[j]), "text": self.text(st.pebbles[j].span)} for j in order],
            "candidates": [p.id for p in cand], "read_set": [p.id for p in R],
            "conflicts": [{"winner": w.id, "loser": l.id} for w, l in pairs],
        }
        variants = {
            "open": (Reader(m, store, c), "open"),
            "open_no_conflict": (Reader(m, store, c, conflict=False), "open"),
            "open_any": (Reader(m, store, dataclasses.replace(c, tau_open=-1.0)), "open"),
            "closed": (Reader(m, store, c), "closed"),
        }
        for name, (rd, mode) in variants.items():
            tr = greedy_traces(rd, [prompt], [MAX_ANSWER_TOKENS], mode, self.tok, self.readout_c, self.nl)[0]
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
    rp = Replay(b.model.float().eval(), b.tokenizer, consts, readout_c, a.clock)

    sessions: dict[str, dict] = {}
    if a.issue31:
        sessions["issue31"] = rp.run(ISSUE31)
    for spec in a.session:
        name, path = spec.split("=", 1)
        sessions[name] = rp.run(json.loads(load_text(path)))
    examples = None
    if a.examples:
        examples = json.loads(load_text(a.examples))
        exp = examples["expected"]
        sessions["examples_together"] = rp.run(examples["facts"] + examples["questions"], exp)
        # each pair alone: the fact (from the question's frames) and its question
        for i, q in enumerate(examples["questions"]):
            facts = [f for f in examples["facts"] if exp.get(q) is not None and _same_pair(examples, f, q)]
            sessions[f"examples_alone_{i}"] = rp.run(facts + [q], exp)
    for name, s in sessions.items():
        print("SESSION", name, json.dumps([
            {"line": x["line"], "wrote": x["wrote"]} if x["kind"] == "fed" else
            {"line": x["line"], "candidates": x["candidates"], "read_set": x["read_set"], "conflicts": x["conflicts"],
             "address": [(y["id"], round(y["cos"], 3)) for y in x["address"]],
             **{k: x[k]["shown"] for k in ("open", "open_no_conflict", "open_any", "closed")},
             "open_raw": x["open"]["raw"], "pass": x.get("pass")}
            for x in s["lines"]], ensure_ascii=False), flush=True)
    together = sessions.get("examples_together")
    summary = {
        "env": env_info(), "model_repo": a.model_repo, "model_revision": a.model_revision, "base_sha256": a.base_sha256,
        "gates_sha256": a.gates_sha256, "consts": dataclasses.asdict(consts),
        "readout": dict(zip(("T_c", "theta_m", "theta_h"), readout_c)), "max_answer_tokens": MAX_ANSWER_TOKENS,
        "examples_together_pass": None if together is None else
        {x["line"]: x["pass"] for x in together["lines"] if x["kind"] == "asked"},
        "sessions": sessions, "seconds": time.time() - t0,
    }
    write_json(Path(a.out) / "sessions.json", summary)
    print("PASS", json.dumps(summary["examples_together_pass"]), flush=True)


def _same_pair(examples: dict, fact: str, question: str) -> bool:
    """The fact line of a suggested question: examples.json lists facts and questions in the same
    order, the last question (a fact never stated) having no fact."""
    qs = [q for q in examples["questions"] if examples["expected"].get(q) is not None]
    return question in qs and examples["facts"].index(fact) == qs.index(question)


if __name__ == "__main__":
    main()
