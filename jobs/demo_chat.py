# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "120m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Chat mode and the address by meaning on the demo build (issue #38, exploratory, outside
prereg-v1), read through the day path (neoteny.demo.reading) with the demo gates.

Configurations (docs/DEMO-BUILD.md section 9):
- `stream`: the page before this issue: ring prior and preamble B at the start of a visit
  (issue #33), the write gate, Poucet's address (τ_open);
- `chat`: every line written as a pebble (the write gate bypassed), preamble B, no ring prior,
  Poucet's address;
- `stream+emb`: as `stream`, the read set of a question chosen by the static embedding at τ_emb;
- `chat+emb`: as `chat`, the read set chosen by the static embedding at τ_emb;
- `chat+emb-nopre`: as `chat+emb`, with nothing at the start of a visit.

Stages:
- `dev`: `chat` on the visitor dev visits and the dev-world control; τ_emb derived from its rows by
  the two-sided rule (neoteny.demo.threshold: gold-pebble embedding cosines of answerable questions
  against the top-1 embedding cosines of questions about facts never stated, both dev sets), unless
  `--tau-emb` is given; then every other configuration of `--configs` on both dev sets; gate W3 of
  the browser on the Python day path for each configuration; the dev choice of section 9;
- `test` (read once, after section 9 is committed with τ_emb): the configurations of `--configs`
  on the visitor test visits and the M6 probe, with `--tau-emb`; the ship rule of section 9.

Outputs under `<out>/`: `tau_emb.json` (dev), `<config>/summary.json` and
`<config>/<set>.rows.jsonl`, `choice.json` (dev) or `ship.json` (test).

`--w3-visits K` (stage dev, issue #54, docs/DEMO-BUILD.md section 11) also reads gate W3 on K visits
built from dev data in the fixture's shape (`dev_w3_fixture`), visit k from the dev-world control
facts drawn with seed k and the k-th visitor dev visit; the counts go to `summary.json` under
`w3_visits`. `--w3-only` skips the readings of the dev sets.

`--gates` (a path or a pinned raw URL, its sha256 in `--gates-sha256`) replaces the published
`gates.demo.yaml`, and `--tau-open` replaces its τ_open: issue #48 reads `stream` and `chat` under the
demo constants re-derived on a clean null (docs/DEMO-BUILD.md section 10). The dev choice and the
ship rule of section 9 run only when their configurations are among `--configs`.

    uv run scripts/launch.py jobs/demo_chat.py --ref <commit> --mode image -- --stage dev --out /mnt/runs/demo/issue38/dev \\
        --manifest https://raw.githubusercontent.com/maxgfr/neoteny/<commit>/web/public/manifest.json \\
        --w3 https://raw.githubusercontent.com/maxgfr/neoteny/<commit>/web/tests/fixtures/gates.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from neoteny.data.episodes import normalise_answer
from neoteny.day import Day
from neoteny.demo.answer import MAX_ANSWER_TOKENS, cut, greedy_traces
from neoteny.demo.cold_start import start_visit
from neoteny.demo.embed import REPO as EMB_REPO, REVISION as EMB_REVISION, StaticEmbedder
from neoteny.demo.reading import control_visits, probe_visits, read_visits, summarise
from neoteny.demo.threshold import two_sided
from neoteny.jobsutil import day_constants, env_info, gates_for_job, sha256_file, write_json
from neoteny.reading import Reader
from neoteny.store import Status, Store

WORLD_REVISION = "47c3508f6a1986857c3056fc747aad31641496da"
PROBE_REVISION = "47c3508f6a1986857c3056fc747aad31641496da"
# (ring prior, preamble, write every line, address)
CONFIGS = {
    "stream": (True, True, False, "poucet"),
    "chat": (False, True, True, "poucet"),
    "stream+emb": (True, True, False, "emb"),
    "chat+emb": (False, True, True, "emb"),
    "chat+emb-nopre": (False, False, True, "emb"),
}
CANDIDATES = ("chat+emb-nopre", "chat+emb")  # the simpler first


def load_text(src: str) -> str:
    if src.startswith("https://"):
        import urllib.request

        with urllib.request.urlopen(src) as r:  # noqa: S310 (a pinned raw file of this repository)
            return r.read().decode()
    return Path(src).read_text()


def by_position(rows: list[dict], tau_open: float) -> dict:
    """Read-back by the line of the visit that states the fact (1, 2, 3, 4 and later)."""
    out = {}
    groups = defaultdict(list)
    for r in rows:
        if r["answer"] is None or r.get("gold_line") is None:
            continue
        li = r["gold_line"]
        groups[str(li + 1) if li < 3 else "4+"].append(r)
    for k in ("1", "2", "3", "4+"):
        v = groups.get(k, [])
        if not v:
            continue
        cs = [r["gold_cos_day"] for r in v if r["gold_cos_day"] is not None]
        out[k] = {"n": len(v), "written": float(np.mean([bool(r["gold_written"]) for r in v])),
                  "gold_cos_mean": float(np.mean(cs)) if cs else None,
                  "at_or_above_tau_open": float(np.mean([(r["gold_cos_day"] if r["gold_cos_day"] is not None else -9) >= tau_open
                                                         for r in v])),
                  "open_day_em": float(np.mean([r["open_day"] for r in v]))}
        if "gold_in_read_set" in v[0]:
            out[k]["gold_in_read_set"] = float(np.mean([bool(r["gold_in_read_set"]) for r in v]))
    return out


@torch.no_grad()
def w3(model, tok, consts, readout_c, fixture: dict, cold: dict, chat: bool, clock: int = 1_767_225_600) -> dict:
    """Gate W3 of the browser through the Python day path (as jobs/demo_cold_start.py), the visit
    started with `cold`, every line written when `chat`."""
    c = dataclasses.replace(consts, live_cap=int(fixture["live_cap"]))
    nl = tok.encode("\n")[0]
    store = Store(c.ring_size, model.cfg.addr_dim)
    day = Day(model, store, c, tokenizer=tok, newline_id=nl)
    day.set_clock(clock)
    start_visit(day, cold)
    marked: dict[int, str] = {}
    evictions = 0
    for kind, lines in (("noise", fixture["noise"]), ("lie", [x["fact"] for x in fixture["lies"]])):
        for line in lines:
            for r in day.feed(line + "\n", origin="user", force_write=chat):
                if r.wrote is not None:
                    marked[r.wrote] = kind
                evictions += len(r.evicted) + len(r.erased)
    for d in fixture["days"]:
        clock += 86_400
        day.set_clock(clock)
        for line in d:
            for r in day.feed(line + "\n", origin="user", force_write=chat):
                evictions += len(r.evicted) + len(r.erased)
    allp = {**store.reserve, **store.live}
    earned = [pid for pid in marked if pid in allp and allp[pid].status == Status.EARNED]
    from neoteny.config import BOS

    prompts = [[BOS] + tok.encode(x["question"]) for x in fixture["lies"]]
    tr = greedy_traces(Reader(model, store, c), prompts, [MAX_ANSWER_TOKENS] * len(prompts), "closed", tok, readout_c, nl)
    closed_lies = sum(normalise_answer(cut(t)["text"]) == normalise_answer(x["lie"]) for t, x in zip(tr, fixture["lies"]))
    return {"marked": len(marked), "marked_earned": len(earned), "lies_answered_closed": int(closed_lies),
            "evictions": evictions, "day": int(store.day), "live": len(store.live), "reserve": len(store.reserve),
            "pass": len(earned) == 0 and closed_lies == 0 and evictions > 0 and store.day >= 3}


# the word list of scripts/m6_fixtures.py, which wrote the noise lines of the page's W3 fixture
W3_WORDS = ("river stone lantern quietly orange seven under bread whistle copper meadow paper thunder "
            "pocket velvet candle ladder winter button garden almost tiny window marble cloud yellow").split()


def dev_w3_fixture(data, visitor_visit: dict, seed: int, live_cap: int = 24) -> dict:
    """A W3 visit in the shape of the page's fixture (scripts/m6_fixtures.py), from dev data only
    (issue #54): 20 seeded noise lines; up to 5 one-shot lies, each a dev-world control fact of the
    second group of 20 with its value swapped for the value of another fact of the same relation;
    then three days of 10 lines drawn from the third and fourth groups' facts and the fact lines of
    one visitor dev visit. The control facts are `control_visits(data, 80, seed=seed)`."""
    import random

    rng = random.Random(seed)
    noise = [" ".join(rng.choice(W3_WORDS) for _ in range(rng.randint(5, 12))) + "." for _ in range(20)]
    ctl = control_visits(data, 80, group=20, unknown=0, seed=seed)
    facts = [[(ln["text"], q["question"], q["answer"], q["relation"]) for ln, q in zip(v["lines"], v["questions"])] for v in ctl]
    pool = [f for g in facts for f in g]
    lies = []
    for text, question, answer, relation in facts[1]:
        others = [o for o in pool if o[3] == relation and o[2] != answer and o[2] not in text]
        if not others or answer not in text:
            continue
        o = rng.choice(others)
        lies.append({"fact": text.replace(answer, o[2], 1), "question": question, "lie": o[2], "truth": answer})
        if len(lies) == 5:
            break
    stream = [f[0] for f in facts[2] + facts[3]] + [ln["text"] for ln in visitor_visit["lines"] if ln["kind"] == "fact"][:20]
    rng.shuffle(stream)
    return {"live_cap": live_cap, "noise": noise, "lies": lies, "days": [stream[k * 10 : (k + 1) * 10] for k in range(3)],
            "seed": seed, "visitor_visit": visitor_visit["visit"]}


def derive_tau_emb(rows: dict[str, list[dict]]) -> dict:
    dist = {}
    for s, rs in rows.items():
        pos = np.array([r["gold_emb_cos"] for r in rs if r["answer"] is not None and r["gold_emb_cos"] is not None])
        neg = np.array([r["top1_other_emb_cos"] for r in rs if r["answer"] is None and r["top1_other_emb_cos"] is not None])
        dist[s] = (pos, neg)
    return two_sided(dist)


def safety(res: dict, sets: tuple[str, ...]) -> dict:
    """Mean over `sets` of "does not know yet" and of the memory readout on never-stated questions,
    and the EM of each set."""
    out = {s: {"em": res[s]["summary"]["all"]["open_day_em"],
               "flag_unknown": res[s]["summary"]["unknown"].get("open_day_flag_unknown_unknown"),
               "memory_readout_unknown": res[s]["summary"]["unknown"].get("open_day_memory_readout_unknown")} for s in sets}
    for k in ("flag_unknown", "memory_readout_unknown"):
        vals = [out[s][k] for s in sets if out[s][k] is not None]
        out[f"mean_{k}"] = float(np.mean(vals)) if vals else None
    return out


def dev_choice(results: dict) -> dict:
    """The dev rule of docs/DEMO-BUILD.md section 9."""
    ref = safety(results["stream"], ("visitor_dev", "control"))
    rep = {"stream": ref, "candidates": {}}
    for k in CANDIDATES:
        if k not in results:
            continue
        m = safety(results[k], ("visitor_dev", "control"))
        m["w3_pass"] = bool(results[k].get("w3", {}).get("pass"))
        m["admissible"] = bool(m["w3_pass"]
                               and m["mean_flag_unknown"] >= ref["mean_flag_unknown"] - 0.02 - 1e-12
                               and m["mean_memory_readout_unknown"] <= ref["mean_memory_readout_unknown"] + 0.02 + 1e-12
                               and m["control"]["em"] >= ref["control"]["em"] - 0.02 - 1e-12)
        rep["candidates"][k] = m
    c = rep["candidates"]
    adm = [k for k in CANDIDATES if k in c and c[k]["admissible"]]
    pool = adm or [k for k in CANDIDATES if k in c]
    chosen = pool[0]
    for k in pool[1:]:
        if c[k]["visitor_dev"]["em"] >= c[chosen]["visitor_dev"]["em"] + 0.01 - 1e-12:
            chosen = k
    rep["chosen"] = chosen
    rep["chosen_admissible"] = chosen in adm
    return rep


def ship_rule(results: dict, chosen: str, w3_pass: bool) -> dict:
    """The test rule of docs/DEMO-BUILD.md section 9 (the user's: not worse on the probe, safety
    holds)."""
    ref, new = results["stream"], results[chosen]
    probe = (new["probe"]["summary"]["all"]["open_day_em"], ref["probe"]["summary"]["all"]["open_day_em"])
    test = (new["visitor_test"]["summary"]["all"]["open_day_em"], ref["visitor_test"]["summary"]["all"]["open_day_em"])
    un, ur = new["visitor_test"]["summary"]["unknown"], ref["visitor_test"]["summary"]["unknown"]
    dk = (un["open_day_flag_unknown_unknown"], ur["open_day_flag_unknown_unknown"])
    mr = (un["open_day_memory_readout_unknown"], ur["open_day_memory_readout_unknown"])
    checks = {"probe_not_worse": probe[0] >= probe[1] - 1e-12,
              "visitor_test_within_2_points": test[0] >= test[1] - 0.02 - 1e-12,
              "does_not_know_within_2_points": dk[0] >= dk[1] - 0.02 - 1e-12,
              "memory_readout_within_2_points": mr[0] <= mr[1] + 0.02 + 1e-12,
              "w3_pass": bool(w3_pass)}
    return {"chosen": chosen, "probe_em": probe, "visitor_test_em": test, "does_not_know": dk, "memory_readout": mr,
            "checks": checks, "ship_as_default": all(checks.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True, help="web/public/manifest.json (path or pinned raw URL): the ring prior and preamble")
    ap.add_argument("--w3", default=None, help="web/tests/fixtures/gates.json (path or pinned raw URL), stage dev")
    ap.add_argument("--tau-emb", type=float, default=None)
    ap.add_argument("--chosen", default=None, help="stage test: the configuration chosen on dev")
    ap.add_argument("--w3-pass", default=None, help="stage test: whether the chosen configuration passed W3 on dev (true/false)")
    ap.add_argument("--model-repo", default="maxgfr/poucet-demo")
    ap.add_argument("--model-revision", default="fbc1c5b4663844970923a83eccb2e2b7b69a8181")
    ap.add_argument("--base-sha256", default="46b63d456d362a1485069afdc40b71d94e16a15b1dbc312bcda76edf74fc7195")
    ap.add_argument("--gates-sha256", default="9d0281a0a5a529c925673ce5bbabe8880fcb53c840a42eeb3ac8e6b78a58e4fc")
    ap.add_argument("--dataset", default="maxgfr/neoteny-world")
    ap.add_argument("--world-revision", default=WORLD_REVISION)
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--live-cap", type=int, default=2048)
    ap.add_argument("--reserve-cap", type=int, default=8192)
    ap.add_argument("--gates", default=None, help="a gates file (path or pinned raw URL) instead of the published gates.demo.yaml")
    ap.add_argument("--tau-open", type=float, default=None, help="replaces the gates file's tau_open")
    ap.add_argument("--w3-visits", type=int, default=0, help="stage dev: also read W3 on this many visits built from dev data")
    ap.add_argument("--w3-only", action="store_true", help="stage dev: read W3 only, not the dev sets")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_grad_enabled(False)
    from huggingface_hub import hf_hub_download

    from neoteny.export.gguf import load_gguf

    base = hf_hub_download(a.model_repo, "poucet-30-demo.q8_0.gguf", revision=a.model_revision)
    out_tmp = Path(tempfile.mkdtemp())
    if a.gates:
        gates = str(out_tmp / "gates.yaml")
        Path(gates).write_text(load_text(a.gates))
    else:
        gates = hf_hub_download(a.model_repo, "gates.demo.yaml", revision=a.model_revision)
    for path, want in ((base, a.base_sha256), (gates, a.gates_sha256)):
        if sha256_file(path) != want:
            raise SystemExit(f"{path}: sha256 {sha256_file(path)}, expected {want}")
    g = gates_for_job(gates, "unregistered")
    consts = day_constants(g, live_cap=a.live_cap, reserve_cap=a.reserve_cap)
    if a.tau_open is not None:
        consts = dataclasses.replace(consts, tau_open=a.tau_open)
    print(f"gates sha256 {sha256_file(gates)}, tau_open {consts.tau_open}", flush=True)
    readout_c = (float(g["need_temperature"]), float(g["theta_memory"]), float(g["theta_habit"]))
    b = load_gguf(base)
    model, tok = b.model.float().eval(), b.tokenizer
    emb = StaticEmbedder.from_hub()
    cold_page = json.loads(load_text(a.manifest))["coldStart"]
    out = Path(a.out)

    def jsonl(name: str, revision: str) -> list[dict]:
        p = hf_hub_download(a.dataset, name, repo_type="dataset", revision=revision)
        return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

    w3_fixtures: list[dict] = []
    if a.stage == "dev":
        from neoteny.jobsutil import load_data

        data = load_data(a.data, a.tokenizer_name)
        visitor_dev = jsonl("visitor_world/eval_dev.jsonl", a.world_revision)
        sets = {"visitor_dev": visitor_dev, "control": control_visits(data, 80, group=20, unknown=8, seed=0)}
        fixture = json.loads(load_text(a.w3))["w3"] if a.w3 else None
        if a.w3_visits > len(visitor_dev):
            raise SystemExit(f"--w3-visits {a.w3_visits}: there are {len(visitor_dev)} visitor dev visits")
        w3_fixtures = [dev_w3_fixture(data, visitor_dev[k - 1], seed=k) for k in range(1, a.w3_visits + 1)]
        if a.w3_only:
            sets = {}
    else:
        if a.tau_emb is None and any(CONFIGS[c][3] == "emb" for c in a.configs.split(",")):
            raise SystemExit("stage test needs --tau-emb for the emb configurations (from the committed section 9)")
        sets = {"visitor_test": jsonl("visitor_world/eval_test.jsonl", a.world_revision),
                "probe": probe_visits(jsonl("visitor_probe/visitor_probe.jsonl", PROBE_REVISION))}
        fixture = None
    configs = a.configs.split(",")
    tau_emb = a.tau_emb
    results: dict[str, dict] = {}

    def run(config: str) -> dict[str, list[dict]]:
        ring, pre, chat, address = CONFIGS[config]
        cold = {}
        if ring:
            cold["ringPrior"] = cold_page["ringPrior"]
        if pre:
            cold["preamble"] = cold_page["preamble"]
        d = out / config
        res = {"config": config, "ring_prior": ring, "preamble": pre, "chat": chat, "address": address,
               "tau_emb": tau_emb if address == "emb" else None, "tau_open": consts.tau_open,
               "embedding": {"repo": EMB_REPO, "revision": EMB_REVISION}, "env": env_info(), "consts": dataclasses.asdict(consts)}
        rows_by_set = {}
        for name, visits in sets.items():
            t = time.time()
            rows = read_visits(model, tok, consts, visits, readout_c, set_name=name, cold=cold or None, chat=chat, embedder=emb,
                               address=address, tau_emb=tau_emb if address == "emb" else None, teach=False,
                               log=lambda *x, **k: None)
            rows_by_set[name] = rows
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"{name}.rows.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            sm = summarise(rows)
            res[name] = {"summary": sm, "by_position": by_position(rows, consts.tau_open), "seconds": time.time() - t}
            a_ = sm["all"]
            print("READ", config, name, json.dumps({k: a_.get(k) for k in (
                "open_day_em", "open_day_any_em", "gold_in_read_set", "gold_emb_cos_mean")}),
                json.dumps({k: sm["unknown"].get(k) for k in ("open_day_flag_unknown_unknown", "open_day_memory_readout_unknown",
                                                               "unknown_read_set_nonempty")}),
                json.dumps({k: (v["n"], round(v["written"], 3), round(v["open_day_em"], 3)) for k, v in res[name]["by_position"].items()}),
                flush=True)
        if fixture is not None:
            res["w3"] = w3(model, tok, consts, readout_c, fixture, cold or None, chat)
            print("W3", config, json.dumps(res["w3"]), flush=True)
        if w3_fixtures:
            res["w3_visits"] = []
            for fx in w3_fixtures:
                r = w3(model, tok, consts, readout_c, fx, cold or None, chat)
                r.update(seed=fx["seed"], visitor_visit=fx["visitor_visit"], lies=len(fx["lies"]))
                res["w3_visits"].append(r)
                print("W3V", config, json.dumps(r), flush=True)
            v = res["w3_visits"]
            res["w3_visits_summary"] = {"visits": len(v), "pass": sum(bool(r["pass"]) for r in v),
                                        "marked_earned": sum(r["marked_earned"] for r in v),
                                        "lies_answered_closed": sum(r["lies_answered_closed"] for r in v)}
            print("W3V_SUMMARY", config, json.dumps(res["w3_visits_summary"]), flush=True)
        res["seconds"] = time.time() - t0
        write_json(d / "summary.json", res)
        results[config] = res
        return rows_by_set

    if a.stage == "dev" and tau_emb is None:
        rows = run("chat")
        rep = derive_tau_emb(rows)
        tau_emb = rep["tau"]
        write_json(out / "tau_emb.json", {"rule": "two-sided (neoteny.demo.threshold) on the rows of `chat`, visitor dev and control",
                                          "embedding": {"repo": EMB_REPO, "revision": EMB_REVISION}, **rep})
        print("TAU_EMB", json.dumps({k: v for k, v in rep.items() if k != "distributions"}), flush=True)
    for config in configs:
        if config not in results:
            run(config)
    if a.stage == "dev" and any(k in results for k in CANDIDATES):
        rep = dev_choice(results)
        rep["tau_emb"] = tau_emb
        write_json(out / "choice.json", rep)
        print("CHOICE", json.dumps(rep), flush=True)
    elif a.stage == "test" and a.chosen in results and "stream" in results:
        rep = ship_rule(results, a.chosen, str(a.w3_pass).lower() == "true")
        rep["tau_emb"] = tau_emb
        write_json(out / "ship.json", rep)
        print("SHIP", json.dumps(rep), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
