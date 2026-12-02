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
"""Derived constants of SPEC §2.9 on the dev world, written as gates.derived.yaml (a copy of
gates.yaml with the derived values filled in) next to thresholds.json (every distribution).

| constant | rule |
|---|---|
| τ_open | 99th percentile of the top-1 address cosine when the store holds no pebble of the queried fact |
| τ_same | 99th percentile of the address cosine between sibling facts (≤ 1% false conflicts) |
| conflict_enabled | G0k: AUC of the address cosine, same fact against sibling, ≥ 0.98 |
| ε | 99th percentile of |relief| under the permutation null (a random pebble forced into the read set) |
| J_max | 99th percentile of bigram Jaccard between two different frames of the same fact |
| Q | the largest write percentile that admits ≥ 95% of the first statements of new dev facts (day pass 1, every event written) |
| R | smallest R in {1, 2, 3} for which a pebble whose item never returns becomes eligible with probability < 1% (day pass 2) |
| E_cap | 95th percentile of E over pebbles with E > 0 (day pass 2) |
| live_cap, reserve_cap | 3 × mean daily admissions (day pass 2), and 4 × live_cap |
| T_c, θ_m, θ_h | temperature scaling of the first answer token, then maximum macro-F1 of the three-way readout, on dev probes |

    uv run scripts/launch.py jobs/thresholds.py --ref <commit> -- --run thr --ckpt /mnt/runs/g0/seed0/ckpt_<steps>.pt --gates-sha256 <sha>
    # fixture dry run:
    uv run python jobs/thresholds.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered --run thr \\
        --ckpt runs/j0/out/gest/seed0/ckpt_8.pt --n-facts 32 --store-size 32 --pairs 32 --days 2
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from neoteny import arms as A
from neoteny.config import GATES_PATH, DayConstants
from neoteny.data.episodes import build_eval_set, encode_eval_store, own_fact_in_store
from neoteny.eval import calibration as cal
from neoteny.eval.probes import answer_probes, item_probes, never_stated_probes
from neoteny.eval.reading_gates import address_pairs, dev_builder, g0k
from neoteny.jobsutil import Timer, device_auto, env_info, gates_for_job, load_base, load_data, write_json
from neoteny.ledger import jaccard
from neoteny.port import q8
from neoteny.reading import StoreTensors, read_mixture
from neoteny.store import Pebble, Store
from neoteny.world.frames import render

NEVER_RETURNS = ("ONE", "LIE1", "NOISE", "HUMAN")


def pct(x, q) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    return float(x[min(len(x) - 1, int(np.floor(q * (len(x) - 1))))]) if len(x) else float("nan")


def fill_derived(src: Path, dst: Path, values: dict) -> None:
    text = src.read_text()
    for name, v in values.items():
        val = json.dumps(v) if not isinstance(v, bool) else ("true" if v else "false")
        text, n = re.subn(rf"(?m)^(\s+{re.escape(name)}:\s+\{{kind: derived,\s+value: )null(\}})", rf"\g<1>{val}\g<2>", text)
        if n != 1:
            raise SystemExit(f"derived constant {name} not found exactly once in {src}")
    dst.write_text(text)


@torch.no_grad()
def eval_store_pebbles(model, builder, es) -> tuple[dict, list[Pebble]]:
    st = encode_eval_store(model, builder, es["peb"])
    pebs = []
    for i in range(len(es["peb"].seqs)):
        n = es["peb"].span_len[i]
        s0 = es["peb"].span_start[i]
        span = es["peb"].seqs[i][s0 : s0 + n]
        from neoteny.port import q8_int

        pebs.append(Pebble(i + 1, i, 0, 0, 1, 0, es["peb"].seqs[i][1:s0], list(span), q8_int(st["A"][i]).cpu().numpy(),
                           q8_int(st["K"][i, :n]).cpu().numpy()))
    return st, pebs


@torch.no_grad()
def tau_open_null(model, builder, es, st, dev) -> tuple[list[float], np.ndarray]:
    """Top-1 address cosine of every question of `es` against the store of the next group (one
    group: the whole store without the question's gold pebble), and whether that store holds a
    pebble of the question's own fact."""
    A_q = q8(st["A"])
    groups = np.array(es["groups"])
    ng = int(groups.max()) + 1
    top1, allowed_groups = [], []
    for i, prompt in enumerate(es["prompts"]):
        av = model(torch.tensor([prompt], device=dev))["a"][0, -1]
        other = (int(groups[i]) + 1) % ng if ng > 1 else None
        allowed_groups.append(other)
        if other is not None:
            allowed = st["group"] == other
        else:
            allowed = torch.ones_like(st["group"], dtype=torch.bool)
            allowed[es["gold_peb"][i]] = False
        top1.append(float((A_q[allowed] @ av).max()))
    return top1, own_fact_in_store(builder, es, allowed_groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out-root", default="/mnt/runs")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gates", default=None)
    ap.add_argument("--gates-sha256", default=None)
    ap.add_argument("--n-facts", type=int, default=1024)
    ap.add_argument("--store-size", type=int, default=2048)
    ap.add_argument("--pairs", type=int, default=2000)
    ap.add_argument("--days", type=int, default=3, help="dev days of the two day passes")
    ap.add_argument("--probes-per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-quant", default="q8_0", choices=["q8_0", "f16", "f32", "none"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    t = Timer()
    g = gates_for_job(a.gates, a.gates_sha256)
    dev = device_auto(a.device)
    data = load_data(a.data, a.tokenizer_name)
    out = Path(a.out_root) / a.run
    model, base_sha, base_file = load_base(a.ckpt, data, g, a.base_quant, out)  # the canonical base (SPEC §8.1)
    model = model.to(dev)
    cfg = model.cfg
    builder = dev_builder(data, cfg.context, seed=a.seed)
    rep: dict = {"env": env_info(), "ckpt": a.ckpt, "base": str(base_file), "base_sha256": base_sha, "gates_sha256": g.sha256, "gates_registered": g.registered}

    # τ_open: queries of group k read against the store of group k+1, which holds none of their
    # facts. The set keeps every queried fact out of the distractors (issue #47): the sibling draws
    # range over the whole world, so without the exclusion a group's store can hold a pebble of a
    # queried fact of another group, and its top-1 cosine is then not a null reading.
    per = max(1, min(a.n_facts // 2, a.store_size // 4))
    es = build_eval_set(builder, a.n_facts, a.store_size, per, seed=a.seed + 11, exclude_queried=True)
    st, pebs = eval_store_pebbles(model, builder, es)
    top1, own = tau_open_null(model, builder, es, st, dev)
    if own.any():
        raise SystemExit(f"τ_open null: {int(own.sum())} of {len(own)} questions read a store holding their own fact")
    tau_open = pct(top1, 0.99)
    # the same reading on the set as drawn before issue #47 (siblings over every fact), for the record
    es_legacy = build_eval_set(builder, a.n_facts, a.store_size, per, seed=a.seed + 11)
    st_legacy = encode_eval_store(model, builder, es_legacy["peb"])
    top1_legacy, own_legacy = tau_open_null(model, builder, es_legacy, st_legacy, dev)
    tau_open_null_rep = {
        "rule": "99th percentile of the top-1 address cosine when the store holds no pebble of the queried fact",
        "n": len(top1), "contaminated": int(own.sum()), "contaminated_share": float(own.mean()), "tau_open": tau_open,
        "legacy": {"note": "the set as drawn before issue #47: sibling distractors over every fact, queried ones included",
                   "n": len(top1_legacy), "contaminated": int(own_legacy.sum()),
                   "contaminated_share": float(own_legacy.mean()), "tau_open": pct(top1_legacy, 0.99),
                   "tau_open_clean_part": pct(np.asarray(top1_legacy)[~own_legacy], 0.99) if (~own_legacy).any() else None,
                   "top1": top1_legacy, "contaminated_mask": own_legacy.tolist()},
    }
    print("TAU_OPEN", json.dumps({k: v for k, v in tau_open_null_rep.items() if k != "legacy"}),
          json.dumps({k: v for k, v in tau_open_null_rep["legacy"].items() if k not in ("top1", "contaminated_mask")}),
          flush=True)

    # τ_same and G0k from sibling / same-fact address pairs
    pairs = address_pairs(model, builder, a.pairs, seed=a.seed)
    tau_same = pct(pairs["sibling"], 0.99)
    auc = g0k(pairs)["auc"]
    conflict = bool(auc >= g["g0k_auc"])

    # J_max: two different train frames of the same fact
    rng = np.random.default_rng(a.seed)
    jac = []
    for f in [builder.train.facts[i] for i in rng.permutation(len(builder.train.facts))[: a.pairs]]:
        frs = data.bank.train(f.relation)
        if len(frs) < 2:
            continue
        i, j = rng.choice(len(frs), 2, replace=False)
        x = data.tok.encode(render(frs[i].text, f.entity_name, f.value))
        y = data.tok.encode(render(frs[j].text, f.entity_name, f.value))
        jac.append(float(jaccard(x, y)))
    jaccard_max = pct(jac, 0.99)

    # ε: a random pebble of the store forced into the read set of each question event (prompt +
    # answer, teacher-forced); its exact leave-one-out relief summed over the event
    c0 = DayConstants(tau_open=tau_open, tau_same=tau_same, epsilon=0.0, jaccard_max=jaccard_max, write_percentile=0.0,
                      conflict_enabled=conflict)
    stt = StoreTensors.build(pebs, cfg.max_span, cfg.addr_dim, dev)
    from neoteny.reading import read_sets

    null = []
    for i, prompt in enumerate(es["prompts"]):
        seq = prompt + data.tok.encode(" " + es["answers"][i]) + [data.newline]
        x = torch.tensor([seq], device=dev)
        o = model(x)
        T = len(seq) - 1
        gold = x[0, 1:]
        rnd = int(rng.integers(0, len(pebs)))
        rows, sc = read_sets(o["a"][0, :T], stt, c0, cfg.top_k, forced=[rnd] * T)
        m1 = read_mixture(model.port, o["a"][0, :T], o["q"][0, :T], o["logits"][0, :T], gold, stt, rows, sc, cfg.top_k)
        m0 = read_mixture(model.port, o["a"][0, :T], o["q"][0, :T], o["logits"][0, :T], gold, stt, [r[1:] for r in rows], sc,
                          cfg.top_k)
        null.append(float((m1["logpo"] - m0["logpo"]).sum()))
    epsilon = pct(np.abs(null), 0.99)

    # day pass 1: every event written (percentile 0), g of every event and of first statements
    events, items, views = data.stream("dev")
    by_day: dict[int, list] = {}
    for e in events:
        by_day.setdefault(e["day"], []).append(e)
    base = model.cpu()
    big = 1 << 30
    c1 = DayConstants(tau_open=tau_open, tau_same=tau_same, epsilon=epsilon, jaccard_max=jaccard_max, write_percentile=0.0,
                      conflict_enabled=conflict, live_cap=big, reserve_cap=big)
    lin = A.Lineage("A", Store())
    g_all, g_first = [], []
    from neoteny.day import Day

    for d in range(min(a.days, len(by_day))):
        day = Day(base, lin.store, c1, data.tok, newline_id=data.newline, clock=1_700_000_000 + 86400 * d)
        day.set_day(d)
        for ev in sorted(by_day[d], key=lambda e: e["order"]):
            if ev.get("human_index") is not None:
                reps = day.feed_tokens(data.human_chunk("dev", int(ev["human_index"])), "world")
            else:
                reps = day.feed(ev["text"] + "\n", "world")
            for k, r in enumerate(reps):
                g_all.append(r.surprise)
                if ev.get("role") in ("first", "update") and ev["cls"] in ("RET", "ONE", "REV", "LIE1"):
                    g_first.append(r.surprise)
    write_percentile = 0.0
    for p in np.linspace(0.0, 0.99, 100):
        q = pct(g_all, p)
        if np.mean(np.asarray(g_first) > q) >= 0.95:
            write_percentile = float(round(p, 2))
    # day pass 2 with the derived write percentile: admissions, E, r - h
    c2 = DayConstants(tau_open=tau_open, tau_same=tau_same, epsilon=epsilon, jaccard_max=jaccard_max,
                      write_percentile=write_percentile, conflict_enabled=conflict, live_cap=big, reserve_cap=big,
                      returns_required=1)
    lin = A.Lineage("A", Store())
    for d in range(min(a.days, len(by_day))):
        A.run_day(lin, d, sorted(by_day[d], key=lambda e: e["order"]), items, views, data, base, c2, "rank16", None, 0)
    adm = A.mean_admissions(lin.days)
    live_cap = max(1, int(round(g["live_cap_multiplier"] * adm)))
    reserve_cap = 4 * live_cap
    pebs2 = list(lin.store.live.values()) + list(lin.store.reserve.values())
    never = [p for p in pebs2 if lin.meta.get(p.id, {}).get("cls") in NEVER_RETURNS]
    R = 3
    for r in (1, 2, 3):
        if not never or np.mean([A.eligible(p, r) for p in never]) < 0.01:
            R = r
            break
    Es = [float(p.E) for p in pebs2 if float(p.E) > 0]
    E_cap = pct(Es, 0.95) if Es else 0.0

    # T_c, θ_m, θ_h on dev probes (store after pass 2)
    model = base.to(dev)
    c3 = DayConstants(**{**c2.__dict__, "returns_required": R})
    probes = item_probes(items, views, max_per_class=a.probes_per_class, seed=a.seed)
    nev = never_stated_probes(data.world("dev"), data.bank, items, a.probes_per_class, a.seed)
    rows = answer_probes(model, data.tok, lin.store, c3, probes + nev, data.newline)
    live_items = {lin.meta.get(pid, {}).get("item") for pid in lin.store.live}
    lg = torch.stack([r["logits0"] for r in rows]) if rows else torch.zeros(0, cfg.vocab)
    first_tok = torch.tensor([data.tok.encode(" " + r["answer"])[0] for r in rows], dtype=torch.long)
    T_c = cal.fit_temperature(lg, first_tok) if rows else 1.0
    conf = [float(torch.softmax(r["logits0"] / T_c, -1).max()) for r in rows]
    labels = [0 if r["item"] in live_items else (1 if r["closed"] else 2) for r in rows]
    th_m, th_h, f1 = cal.fit_readout([r.get("mass0", 0.0) for r in rows], conf, labels)

    derived = {"tau_open": tau_open, "tau_same": tau_same, "epsilon": epsilon, "jaccard_max": jaccard_max,
               "write_percentile": write_percentile, "returns_required": R, "relief_cap": E_cap,
               "conflict_enabled": conflict, "need_temperature": T_c, "theta_memory": th_m, "theta_habit": th_h,
               "live_cap": live_cap, "reserve_cap": reserve_cap}
    src = Path(g.path)
    out.mkdir(parents=True, exist_ok=True)
    fill_derived(src if src.exists() else GATES_PATH, out / "gates.derived.yaml", derived)
    rep.update(derived=derived, tau_open_null=tau_open_null_rep, g0k_auc=auc, readout_macro_f1=f1, mean_daily_admissions=adm, seconds=t(),
               distributions={"top1_no_pebble": top1, "sibling_cos": pairs["sibling"], "same_cos": pairs["same"],
                              "jaccard": jac, "null_relief": null, "g_all": g_all, "g_first": g_first, "E": Es},
               derived_sha256=__import__("hashlib").sha256((out / "gates.derived.yaml").read_bytes()).hexdigest())
    write_json(out / "thresholds.json", rep)
    print("DERIVED", json.dumps(derived), flush=True)


if __name__ == "__main__":
    main()
