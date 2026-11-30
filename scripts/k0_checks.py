"""Mac-side M0 gates (SPEC §4): K0a, K0g, K0c summaries and D0 on the generated world.

    uv run python scripts/k0_checks.py k0a --size poucet-30 --tokenizer data/tokenizer/tokenizer.json
    uv run python scripts/k0_checks.py k0g --run runs/k0g-fixture
    uv run python scripts/k0_checks.py k0c --runs runs/k0c-s0 runs/k0c-s1 runs/k0c-s2
    uv run python scripts/k0_checks.py d0

Every subcommand prints one JSON record and appends it to runs/m0_gates.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from neoteny.config import BOS, MODEL_CONFIGS, PAD, load_gates

RESULTS = Path("runs/m0_gates.jsonl")


def emit(rec: dict) -> None:
    rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(json.dumps(rec, indent=2))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def mean_sq_cos(A: torch.Tensor) -> float:
    A = A / A.norm(dim=1, keepdim=True).clamp(min=1e-12)
    G = A @ A.t()
    n = G.shape[0]
    off = G[~torch.eye(n, dtype=torch.bool)]
    return float((off**2).mean())


def cmd_k0a(args) -> None:
    from neoteny.data.episodes import EpisodeBuilder, HumanText
    from neoteny.data.memmap import TokenMemmap
    from neoteny.model import Poucet
    from neoteny.port import pooled
    from neoteny.tokenizer import PoucetTokenizer
    from neoteny.world.frames import load_frames, render
    from neoteny.world.generate import load_world
    from neoteny.world.schema import load_world_schema

    g = load_gates()
    cfg = MODEL_CONFIGS[args.size]
    tok = PoucetTokenizer.from_file(args.tokenizer)
    assert tok.vocab_size == cfg.vocab
    schema, bank = load_world_schema(args.world), load_frames(seed=args.world_seed)
    train, canon = load_world(args.world, "train"), load_world(args.world, "canon")
    nl = tok.encode("\n")[0]
    if Path(args.human_memmap).exists() and cfg.vocab == 8192:
        human = HumanText(TokenMemmap(args.human_memmap).tokens, nl)
    else:
        from neoteny.data.corpus import doc_split, iter_documents

        ids = []
        for _, doc in iter_documents(args.raw, limit_per_source=args.human_docs):
            if doc_split(doc) == "train":
                ids += tok.encode(doc) + [1]
        human = HumanText(np.asarray(ids, dtype=np.uint16), nl)
    builder = EpisodeBuilder(tok, schema, bank, train, canon, human, seq_len=cfg.context, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    facts = [train.facts[i] for i in rng.choice(len(train.facts), g["k0a_facts"], replace=False)]
    seqs = []
    for f in facts:
        fr = bank.get(f.relation, "statement", "train")[int(rng.integers(0, len(bank.get(f.relation, "statement", "train"))))]
        seqs.append([BOS] + tok.encode(render(fr.text, f.entity_name, f.value))[: cfg.max_span])
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    start = torch.ones(len(seqs), dtype=torch.long)
    lens = torch.tensor([len(s) - 1 for s in seqs])
    res = {"gate": "K0a", "size": args.size, "facts": len(facts), "threshold": g["k0a_max_sq_cosine"], "seeds": []}
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = Poucet(cfg).eval()
        with torch.no_grad():
            rho = model(ids, reader_only=True)["rho"]
            A_raw, _, _ = model.port.pebble_keys(rho, start, lens)
            raw = mean_sq_cos(A_raw)
            b = builder.make_batch(args.n_human, args.n_episode, 16, 1.0, 0.0)
            x = torch.cat([b["human"][:, :-1], b["ep_ids"][:, :-1]], 0)
            r0 = model(x, reader_only=True)["rho"]
            model.port.data_init(pooled(r0, cfg.pool_window).reshape(-1, cfg.d), seed=seed)
            A, _, _ = model.port.pebble_keys(rho, start, lens)
            val = mean_sq_cos(A)
        res["seeds"].append({"seed": seed, "mean_sq_cos_data_init": val, "mean_sq_cos_random_init": raw})
    res["value"] = max(s["mean_sq_cos_data_init"] for s in res["seeds"])
    res["pass"] = res["value"] < res["threshold"]
    emit(res)


def cmd_k0g(args) -> None:
    g = load_gates()
    d = json.loads((Path(args.run) / "k0g.json").read_text())
    tr = d["trace"]
    names = ["W_a", "W_q", "W_k", "b_0"]
    at50 = {n: tr[49][n] for n in names} if len(tr) >= 50 else {}
    mins = {n: min(t[n] for t in tr) for n in names}
    ok50 = bool(at50) and all(v > g["k0g_min_rel_grad_step50"] for v in at50.values())
    okmin = all(v >= g["k0g_floor_rel_grad"] for v in mins.values())
    emit({"gate": "K0g", "run": args.run, "steps": len(tr), "at_step_50": at50, "min_over_steps": mins,
          "thresholds": {"step50": g["k0g_min_rel_grad_step50"], "floor": g["k0g_floor_rel_grad"]},
          "pass": ok50 and okmin})


def cmd_k0c(args) -> None:
    g = load_gates()
    seeds = []
    for r in args.runs:
        p = Path(r) / "eval.json"
        if not p.exists():
            continue
        ev = json.loads(p.read_text())[-1]
        s = json.loads((Path(r) / "summary.json").read_text()) if (Path(r) / "summary.json").exists() else {}
        ok = ev["em_open"] >= g["k0c_open_em"] and ev["em_closed"] <= ev["em_trivial"] + g["k0c_closed_margin"]
        seeds.append({"run": r, "step": ev["step"], "em_open": ev["em_open"], "em_closed": ev["em_closed"],
                      "em_trivial": ev["em_trivial"], "n": ev["n"], "seconds": s.get("seconds"), "pass": ok})
    n_pass = sum(s["pass"] for s in seeds)
    emit({"gate": "K0c", "seeds": seeds, "seeds_passing": n_pass, "required": g["k0c_seeds_required"],
          "seeds_planned": g["k0c_seeds"], "pass": n_pass >= g["k0c_seeds_required"]})


def cmd_d0(args) -> None:
    from neoteny.data.episodes import EpisodeBuilder, HumanText
    from neoteny.data.memmap import TokenMemmap
    from neoteny.tokenizer import PoucetTokenizer
    from neoteny.world.frames import heldout_uses, load_frames
    from neoteny.world.generate import load_world, name_world
    from neoteny.world.schema import ASSETS, load_world_schema

    schema, bank = load_world_schema(args.world), load_frames(seed=args.world_seed)
    tok = PoucetTokenizer.from_file(args.tokenizer)
    worlds = {w: load_world(args.world, w) for w in ("train", "canon", "dev", "test")}
    names = {w: {e.name.lower() for e in W.entities} for w, W in worlds.items()}
    overlap = {f"{a}/{b}": len(names[a] & names[b]) for a in names for b in names if a < b}
    wrong_bucket = sum(name_world(e.name) != w for w, W in worlds.items() for e in W.entities)
    vals = sorted({v for vs in schema.classes.values() for v in vs} | {e.name for W in worlds.values() for e in W.entities})
    lens = np.array([tok.n_tokens(" " + v) for v in vals])
    human = HumanText(TokenMemmap(args.human_memmap).tokens, tok.encode("\n")[0])
    b = EpisodeBuilder(tok, schema, bank, worlds["train"], worlds["canon"], human, seed=0)
    b.trace = []
    for _ in range(args.batches):
        b.make_batch(4, 32, 512, 0.5, 0.5)
    held = [f for f in bank.frames if f.split == "heldout"]
    hits = heldout_uses(b.trace, bank)
    prov = json.loads((ASSETS / "glm_provenance.json").read_text())
    rec = {
        "gate": "D0",
        "name_overlap": overlap,
        "names_in_wrong_bucket": int(wrong_bucket),
        "names_and_values": len(vals),
        "max_tokens": int(lens.max()),
        "over_three_tokens": int((lens > 3).sum()),
        "training_lines_checked": len(b.trace),
        "heldout_frame_hits": len(hits),
        "glm_reject_rate": {t: prov[t]["reject_rate"] for t in prov},
        "glm_frame_reject_rate": prov.get("T1", {}).get("frame_reject_rate"),
    }
    rec["pass"] = (sum(overlap.values()) == 0 and wrong_bucket == 0 and rec["over_three_tokens"] == 0 and not hits)
    emit(rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("k0a")
    a.add_argument("--size", default="poucet-30")
    a.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    a.add_argument("--world", default="data/world")
    a.add_argument("--world-seed", type=int, default=20261130)
    a.add_argument("--human-memmap", default="data/memmap/human_train.bin")
    a.add_argument("--raw", default="data/raw")
    a.add_argument("--human-docs", type=int, default=2000)
    a.add_argument("--n-human", type=int, default=8)
    a.add_argument("--n-episode", type=int, default=8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    gk = sub.add_parser("k0g")
    gk.add_argument("--run", required=True)
    c = sub.add_parser("k0c")
    c.add_argument("--runs", nargs="+", required=True)
    d = sub.add_parser("d0")
    d.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    d.add_argument("--world", default="data/world")
    d.add_argument("--world-seed", type=int, default=20261130)
    d.add_argument("--human-memmap", default="data/memmap/human_train.bin")
    d.add_argument("--batches", type=int, default=20)
    args = ap.parse_args()
    {"k0a": cmd_k0a, "k0g": cmd_k0g, "k0c": cmd_k0c, "d0": cmd_d0}[args.cmd](args)


if __name__ == "__main__":
    main()
