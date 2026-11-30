# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "45m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Visitor-phrasing probe of M6 (issue #20): how the canonical base reads facts and questions
typed the way a visitor types them into the browser demo. No training; CPU, fp32.

Base: `poucet-30.q8_0.gguf` of the public model repository maxgfr/poucet (the canonical base,
sha256 checked). Items: `visitor_probe/visitor_probe.jsonl` of the dataset maxgfr/neoteny-world (GLM 5.3 flash,
scripts/glm_visitor.py): a first-person fact, a question, and a gold answer that is a verbatim span
of the fact. Items are shuffled (seed) and cut into visits of `--group` facts. Each visit starts
from an empty store with the derived day constants (runs/thr/gates.derived.yaml) and the browser
caps (SPEC §2.9), and is read three ways:

- `open_day`: the demo's path. Each fact is fed as a user event (`fact + "\\n"`) through the day
  (`neoteny.day.Day`: running context, write gate, credit), then every question is answered in a
  fresh context (`<|bos|>` + question) reading the live store, greedily, as the page does;
- `open_teach`: the same questions against a store holding exactly one pebble per fact of the
  visit, written with `teach` (empty cue, no write gate): the reading alone, without the gate;
- `closed`: memory off (port closed), the same weights;
- `*_any`: the same two stores read without the address threshold τ_open (the top-4 pebbles by
  address are always read), as gate G0 reads its store;
- control (`--control N`): N held-out dev-world facts in the frames of gestation (a train
  statement frame fed, a held-out question frame asked), through exactly the same procedure, so
  that a low score on the visitor items can be told apart from a fault of the procedure;
- address diagnostics: the cosine between the question's address query and the address of each
  taught pebble (rank of the fact's own pebble, its cosine against τ_open).

Exact match as every reading of the project (neoteny.data.episodes.normalise_answer): greedy
tokens up to the answer's length plus one or a newline, first line, whitespace and case folded,
final punctuation dropped. The first visit is the reference of the browser gate W1 (its 20 items
are written to `w1.json`). Outputs: `<out>/summary.json`, `<out>/rows.jsonl`, `<out>/w1.json`.

    uv run scripts/launch.py jobs/visitor_probe.py --ref <commit> --detach -- \\
        --gates-sha256 d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d \\
        --revision e61421693da02c318934cea1b47ae9b5bebc4b44
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from neoteny.config import BOS
from neoteny.data.episodes import normalise_answer
from neoteny.day import Day
from neoteny.jobsutil import day_constants, env_info, gates_for_job, sha256_file, write_json
from neoteny.reading import Reader, StoreTensors
from neoteny.store import Store


def em(text: str, answer: str) -> bool:
    return normalise_answer(text) == normalise_answer(answer)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="a local base file instead of the model repository's")
    ap.add_argument("--model-repo", default="maxgfr/poucet")
    ap.add_argument("--model-revision", default="485880dfc13fd911489dcff3d704b7717360df2a")
    ap.add_argument("--base-sha256", default="6ce261973265aec6feda1bae9b9d5f2b49fd287b1b8d8658f91aab4407a8fb69")
    ap.add_argument("--gates", default="/mnt/runs/thr/gates.derived.yaml")
    ap.add_argument("--gates-sha256", required=True)
    ap.add_argument("--dataset", default="maxgfr/neoteny-world")
    ap.add_argument("--revision", default=None, help="dataset revision (default: main)")
    ap.add_argument("--items", default=None, help="a local visitor_probe.jsonl instead of the dataset")
    ap.add_argument("--out", default="/mnt/runs/m6/visitor_probe")
    ap.add_argument("--group", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clock", type=int, default=1_767_225_600, help="injected clock of every visit")
    ap.add_argument("--live-cap", type=int, default=2048)
    ap.add_argument("--reserve-cap", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--control", type=int, default=80, help="dev-world control items (0: none)")
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    a = ap.parse_args()
    t0 = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)
    g = gates_for_job(a.gates, a.gates_sha256)
    consts = day_constants(g, live_cap=a.live_cap, reserve_cap=a.reserve_cap)
    open_consts = dataclasses.replace(consts, tau_open=-1.0)

    from huggingface_hub import hf_hub_download

    from neoteny.export.gguf import load_gguf

    if a.base is None:
        a.base = hf_hub_download(a.model_repo, "poucet-30.q8_0.gguf", revision=a.model_revision)
    if sha256_file(a.base) != a.base_sha256:
        raise SystemExit(f"{a.base}: sha256 {sha256_file(a.base)}, expected {a.base_sha256}")
    base = load_gguf(a.base)
    model, tok = base.model.float().eval(), base.tokenizer
    newline = tok.encode("\n")
    assert len(newline) == 1
    nl = newline[0]

    if a.items:
        path = Path(a.items)
    else:
        path = Path(hf_hub_download(a.dataset, "visitor_probe/visitor_probe.jsonl", repo_type="dataset",
                                    revision=a.revision))
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rng = random.Random(a.seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    groups = [items[k : k + a.group] for k in range(0, len(items), a.group)]
    print(f"{len(items)} items in {len(groups)} visits of {a.group}", flush=True)

    rows = []

    def run_set(name: str, groups: list[list[dict]]) -> None:
        for gi, grp in enumerate(groups):
            prompts = [[BOS] + tok.encode(it["question"]) for it in grp]
            max_new = [len(tok.encode(" " + it["answer"])) + 1 for it in grp]

            # the demo's path: facts fed as user events through the day
            store = Store(consts.ring_size, model.cfg.addr_dim)
            day = Day(model, store, consts, tokenizer=tok, newline_id=nl)
            day.set_clock(a.clock)
            wrote = []
            for it in grp:
                reps = day.feed(it["fact"] + "\n", origin="user")
                wrote.append([r.wrote for r in reps if r.wrote is not None])
            live_day = len(store.live)
            rd = Reader(model, store, consts)
            gen_open = rd.generate(prompts, max_new, nl, "open")
            gen_closed = rd.generate(prompts, max_new, nl, "closed")
            # the same store read without the address threshold (top-4 always, as gate G0 reads)
            gen_open0 = Reader(model, store, open_consts).generate(prompts, max_new, nl, "open")

            # the reading alone: one taught pebble per fact
            store_t = Store(consts.ring_size, model.cfg.addr_dim)
            day_t = Day(model, store_t, consts, tokenizer=tok, newline_id=nl)
            day_t.set_clock(a.clock)
            taught = [day_t.teach("", it["fact"], "user") for it in grp]
            gen_teach = Reader(model, store_t, consts).generate(prompts, max_new, nl, "open")
            gen_teach0 = Reader(model, store_t, open_consts).generate(prompts, max_new, nl, "open")
            # address diagnostics: cosine of the question's address query with every taught pebble
            st = StoreTensors.live(store_t, model.cfg, "cpu")
            with torch.no_grad():
                qa = torch.stack([model(torch.tensor([pr]))["a"][0, -1] for pr in prompts]).float()
            cos = (qa @ st.A.t()).numpy()
            col = {pid: j for j, pid in enumerate(st.ids)}

            for j, it in enumerate(grp):
                dec = lambda r: tok.decode(r["tokens"])  # noqa: E731
                row = {
                    "set": name, "visit": gi, "id": it["id"], "fact": it["fact"], "question": it["question"], "answer": it["answer"],
                    "style": it["style"] if name == "control" else ("careful" if it["style"].startswith("carefully") else "quick"), "topic": it["topic"],
                    "max_new": max_new[j], "pebbles_written": wrote[j],
                    "open_day_text": dec(gen_open[j]), "open_day": em(dec(gen_open[j]), it["answer"]),
                    "open_day_mass0": gen_open[j]["mass0"],
                    "open_teach_text": dec(gen_teach[j]), "open_teach": em(dec(gen_teach[j]), it["answer"]),
                    "open_day_any_text": dec(gen_open0[j]), "open_day_any": em(dec(gen_open0[j]), it["answer"]),
                    "open_teach_any_text": dec(gen_teach0[j]), "open_teach_any": em(dec(gen_teach0[j]), it["answer"]),
                    "open_teach_mass0": gen_teach[j]["mass0"], "open_teach_any_mass0": gen_teach0[j]["mass0"],
                    "gold_address_cos": float(cos[j, col[taught[j]]]),
                    "gold_address_rank": int((cos[j] > cos[j, col[taught[j]]]).sum()) + 1,
                    "top1_address_cos": float(cos[j].max()),
                    "closed_text": dec(gen_closed[j]), "closed": em(dec(gen_closed[j]), it["answer"]),
                    "closed_conf0": gen_closed[j]["conf0"],
                    "answer_tokens": max_new[j] - 1,
                }
                rows.append(row)
            vr = [r for r in rows if r["visit"] == gi and r["set"] == name]
            print(f"{name} visit {gi}: live {live_day}, gold cos {np.mean([r['gold_address_cos'] for r in vr]):.3f}, "
                  f"open_day_any {np.mean([r['open_day_any'] for r in vr]):.2f}, "
                  f"open_day {np.mean([r['open_day'] for r in vr]):.2f}, "
                  f"open_teach {np.mean([r['open_teach'] for r in vr]):.2f}, "
                  f"closed {np.mean([r['closed'] for r in vr]):.2f}", flush=True)


    run_set("visitor", groups)
    if a.control:
        # control: dev-world facts in the frames of gestation (a train statement frame, a held-out
        # question frame), read by exactly the same procedure
        from neoteny.eval.reading_gates import dev_builder
        from neoteny.jobsutil import load_data
        from neoteny.world.frames import render, split_question

        data = load_data(a.data, a.tokenizer_name)
        b = dev_builder(data, model.cfg.context, seed=a.seed)
        rng2 = np.random.default_rng(a.seed)
        ctrl = []
        for f in [b.heldout[i] for i in rng2.permutation(len(b.heldout))[: a.control]]:
            text, _, _ = b._statement(f)
            fr = b._choice(b.bank.get(f.relation, "question", "heldout"))
            q, ans = split_question(render(fr.text, f.entity_name, f.value))
            ctrl.append({"id": f"c{len(ctrl):04d}", "fact": text, "question": q, "answer": ans, "style": "world",
                         "topic": f.relation})
        run_set("control", [ctrl[k : k + a.group] for k in range(0, len(ctrl), a.group)])

    def rate(rs, k):
        return float(np.mean([r[k] for r in rs])) if rs else float("nan")

    def block(rs):
        if not rs:
            return {"n": 0}
        cosg = np.array([r["gold_address_cos"] for r in rs])
        return {"n": len(rs), "open_day_em": rate(rs, "open_day"), "open_teach_em": rate(rs, "open_teach"),
                "open_day_any_em": rate(rs, "open_day_any"), "open_teach_any_em": rate(rs, "open_teach_any"),
                "closed_em": rate(rs, "closed"),
                "written": float(np.mean([bool(r["pebbles_written"]) for r in rs])),
                "read_at_first_token": float(np.mean([r["open_day_mass0"] > 0 for r in rs])),
                "gold_cos_mean": float(cosg.mean()), "gold_cos_median": float(np.median(cosg)),
                "gold_cos_above_tau_open": float(np.mean(cosg >= consts.tau_open)),
                "gold_rank1": float(np.mean([r["gold_address_rank"] == 1 for r in rs])),
                "gold_recall_at_4": float(np.mean([r["gold_address_rank"] <= 4 for r in rs]))}

    vis = [r for r in rows if r["set"] == "visitor"]
    ctl = [r for r in rows if r["set"] == "control"]
    by = defaultdict(list)
    for r in vis:
        by[("style", r["style"])].append(r)
        by[("answer_tokens", min(r["answer_tokens"], 4))].append(r)
        by[("topic", r["topic"])].append(r)
    out = Path(a.out)
    summary = {
        "env": env_info(), "gates_sha256": g.sha256, "base": a.base, "base_sha256": sha256_file(a.base),
        "model_repo": a.model_repo, "model_revision": a.model_revision,
        "dataset": a.dataset, "revision": a.revision, "items_sha256": sha256_file(path), "seed": a.seed,
        "group": a.group, "clock": a.clock, "consts": {k: getattr(consts, k) for k in consts.__dataclass_fields__},
        "all": block(vis), "control": block(ctl),
        "by_style": {k[1]: block(v) for k, v in by.items() if k[0] == "style"},
        "by_answer_tokens": {str(k[1]): block(v) for k, v in sorted(by.items(), key=lambda kv: str(kv[0])) if k[0] == "answer_tokens"},
        "by_topic": {k[1]: block(v) for k, v in by.items() if k[0] == "topic"},
        "w1_reference": block([r for r in vis if r["visit"] == 0]),
        "seconds": time.time() - t0,
    }
    write_json(out / "summary.json", summary)
    with (out / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    w1 = [{k: r[k] for k in ("id", "fact", "question", "answer", "max_new", "open_day", "open_day_text", "open_day_any",
                             "open_day_any_text", "closed", "closed_text")}
          for r in vis if r["visit"] == 0]
    write_json(out / "w1.json", {"items": w1, "open_em": summary["w1_reference"]["open_day_em"],
                                 "open_em_any": summary["w1_reference"]["open_day_any_em"],
                                 "clock": a.clock, "gates_sha256": g.sha256})
    print("SUMMARY", json.dumps({k: summary[k] for k in ("all", "control", "by_style", "w1_reference", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
