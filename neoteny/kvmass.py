"""Issue #12 (docs/KV.md; exploratory, outside prereg-v1, reported, not gated): attention mass
against exact leave-one-out relief, and eviction by mass against the ledger's eviction.

- `pilot_credit`: the readings of `neoteny.eval.credit.credit_readings` on the lineages of a pilot
  run (their credit trackers accumulate the day passes of every night).
- `run_lineage`: the days of one lineage with no night (the base throughout), from an empty store,
  under pilot v2's setup (`neoteny.pilot.context` on the pilot's own arguments). After each day it
  records survival by class, RET coverage, and open-book EM on RET through the day path's reading.
  `ledger` is arm A's day (the eviction of SPEC §2.5 step 7); `mass` is arm 'mass'
  (`neoteny.arms.evict_mass`).
- `report`: mass − ledger per day (paired bootstrap over RET items), the words of docs/KV.md, and
  the seed-determinism check.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neoteny import arms as A
from neoteny.eval.credit import class_group, credit_readings

ARM_OF = {"ledger": "A", "mass": "mass"}
MARGIN_POINTS = 3.0


def pilot_credit(runs: list[Path], arms: list[str], night: int) -> dict:
    from neoteny.jobsutil import load_pickle

    out: dict = {"lineages": {}}
    for run in runs:
        for arm in arms:
            lin = load_pickle(Path(run) / "arms" / A.ARMS[arm].slug / f"night_{night:04d}.pkl")
            out["lineages"][f"{Path(run).name}/{arm}"] = credit_readings(lin.credit, lin.pebble_cls())
            del lin
    out["range"] = readings_range(out["lineages"])
    return out


def readings_range(lineages: dict[str, dict]) -> dict:
    """Min and max over lineages of the scalar readings (Spearman, top-k overlap, stability mean)."""
    vals: dict[str, list[float]] = {}
    for r in lineages.values():
        if "spearman" not in r:
            continue
        for k, v in r["spearman"].items():
            vals.setdefault(f"spearman {k}", []).append(v)
        for f, d in r["topk_overlap_with_relief"].items():
            for s in ("mass", "reads", "surprise", "chance"):
                vals.setdefault(f"top {f} {s}", []).append(d[s])
        vals.setdefault("stability per_day_mean", []).append(r["stability"]["per_day_mean"])
        for k in ("negative_share_all", "negative_share_top10_mass"):
            vals.setdefault(k, []).append(r["relief_sign"][k])
    return {k: [float(np.nanmin(v)), float(np.nanmax(v))] for k, v in vals.items()}


def survival(lin: A.Lineage) -> dict:
    """Per stream class (and LIE = LIE1 + LIEREP): pebbles written so far, live, in the reserve, erased."""
    out: dict[str, dict] = {}
    for pid, m in lin.meta.items():
        where = "live" if pid in lin.store.live else "reserve" if pid in lin.store.reserve else "erased"
        for c in {m.get("cls") or "?", "LIE" if m.get("cls") in ("LIE1", "LIEREP") else None} - {None}:
            s = out.setdefault(c, {"written": 0, "live": 0, "reserve": 0, "erased": 0})
            s["written"] += 1
            s[where] += 1
    return dict(sorted(out.items()))


def ret_coverage(lin: A.Lineage, items: dict, d: int) -> dict:
    stated = {iid for iid, it in items.items() if it["cls"] == "RET" and int(it["day"]) <= d}
    live = {lin.meta.get(pid, {}).get("item") for pid in lin.store.live}
    kept = stated & live
    return {"stated": len(stated), "with_live_pebble": len(kept), "share": len(kept) / len(stated) if stated else float("nan")}


def _em(rows: list[dict], key: str) -> float:
    xs = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(xs)) if xs else float("nan")


def run_lineage(a, name: str, days: int, out: Path) -> dict:
    """Days 0..days-1 of one lineage, no night; per-day records under `out`."""
    from neoteny.eval.probes import answer_probes
    from neoteny.habit import bare_copy
    from neoteny.jobsutil import Timer, save_pickle, write_json
    from neoteny.pilot import context
    from neoteny.store import Store

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = context(a)
    lin = A.Lineage(ARM_OF[name], Store())
    split, starts = ctx["day_human"]
    data, items = ctx["data"], ctx["items"]
    probes = [p for p in ctx["probes"] if p.cls == "RET"]
    model = bare_copy(ctx["base"]).cpu().float().eval()
    item_day = {iid: int(it["day"]) for iid, it in items.items()}
    recs = []
    for d in range(days):
        t = Timer()
        log = A.run_day(lin, d, ctx["by_day"].get(d, []), items, ctx["views"], data, ctx["base"], ctx["consts"],
                        ctx["ncfg"].capacity, ctx["ncfg"].alpha, ctx["adapter_bytes"], human_split=split, human_starts=starts)
        t_day = t()
        final = d == days - 1
        ask = probes if final else [p for p in probes if item_day.get(p.item, 1 << 30) <= d]
        rows = answer_probes(model, data.tok, lin.store, ctx["consts"], ask, data.newline,
                             readings=("closed", "open") if final else ("open",))
        rows = [{k: v for k, v in r.items() if k != "logits0"} for r in rows]
        for r in rows:
            r["stated_by_day"] = item_day.get(r["item"], 1 << 30) <= d
        seen = [r for r in rows if r["stated_by_day"]]
        rec = {"day": d, "log": log, "survival": survival(lin), "ret_coverage": ret_coverage(lin, items, d),
               "open_em_stated": _em(seen, "open"), "probes_stated": len(seen),
               "items_stated": len({r["item"] for r in seen}), "seconds_day": t_day, "seconds": t()}
        if final:
            rec.update(open_em_all=_em(rows, "open"), closed_em_all=_em(rows, "closed"), closed_em_stated=_em(seen, "closed"),
                       probes_all=len(rows), items_all=len({r["item"] for r in rows}))
        write_json(out / f"day_{d:04d}.json", rec)
        write_json(out / f"day_{d:04d}_rows.json", rows, indent=None)
        recs.append(rec)
        print(json.dumps({"lineage": name, "seed": a.seed, "day": d, "live": log["live"], "reserve": log["reserve"],
                          "open_em_stated": rec["open_em_stated"], "seconds": rec["seconds"]}), flush=True)
    summary = {"name": name, "arm": lin.arm, "seed": a.seed, "days": recs,
               "credit": credit_readings(lin.credit, lin.pebble_cls(), n_days=days)}
    write_json(out / "summary.json", summary)
    save_pickle(out / "lineage.pkl", lin)
    return summary


def _rows(p: Path) -> list[dict]:
    return json.loads(Path(p).read_text())


def _row_key(r: dict) -> tuple:
    return (r["id"], r.get("open"), r.get("open_text"))


def _words(c: dict) -> str:
    if c["diff"] >= MARGIN_POINTS and c["lo"] > 0:
        return "mass ahead"
    if c["diff"] <= -MARGIN_POINTS and c["hi"] < 0:
        return "mass behind"
    return "not separated"


def report(root: Path, seeds: list[int], days: int, n_boot: int = 10_000) -> dict:
    """mass − ledger open-book EM on RET per day and seed (items stated by that day; at the last
    day also all items), survival side by side, and whether the seeds gave the same run."""
    from neoteny.pilotx import item_sums, paired_bootstrap

    root = Path(root)
    out: dict = {"seeds": {}, "deterministic": {}}
    for s in seeds:
        per = []
        for d in range(days):
            rl = _rows(root / f"seed{s}" / "ledger" / f"day_{d:04d}_rows.json")
            rm = _rows(root / f"seed{s}" / "mass" / f"day_{d:04d}_rows.json")
            jl = json.loads((root / f"seed{s}" / "ledger" / f"day_{d:04d}.json").read_text())
            jm = json.loads((root / f"seed{s}" / "mass" / f"day_{d:04d}.json").read_text())
            st = [r for r in rl if r["stated_by_day"]], [r for r in rm if r["stated_by_day"]]
            c = paired_bootstrap(item_sums(st[1], "RET", "open"), item_sums(st[0], "RET", "open"), n=n_boot, seed=s)
            rec = {"day": d, "open_em_stated": {"ledger": jl["open_em_stated"], "mass": jm["open_em_stated"]},
                   "mass_minus_ledger_stated": c, "words_stated": _words(c),
                   "ret_coverage": {"ledger": jl["ret_coverage"], "mass": jm["ret_coverage"]},
                   "survival": {"ledger": jl["survival"], "mass": jm["survival"]},
                   "live": {"ledger": jl["log"]["live"], "mass": jm["log"]["live"]},
                   "reserve": {"ledger": jl["log"]["reserve"], "mass": jm["log"]["reserve"]}}
            if d == days - 1:
                ca = paired_bootstrap(item_sums(rm, "RET", "open"), item_sums(rl, "RET", "open"), n=n_boot, seed=s)
                rec.update(open_em_all={"ledger": jl["open_em_all"], "mass": jm["open_em_all"]},
                           closed_em_all={"ledger": jl["closed_em_all"], "mass": jm["closed_em_all"]},
                           mass_minus_ledger_all=ca, words_all=_words(ca))
            per.append(rec)
        out["seeds"][str(s)] = {"days": per, "verdict_words_last_day": per[-1]["words_stated"]}
        for name in ("ledger", "mass"):
            sm = json.loads((root / f"seed{s}" / name / "summary.json").read_text())
            out["seeds"][str(s)].setdefault("credit", {})[name] = sm["credit"]
    if len(seeds) > 1:
        s0 = seeds[0]
        for s in seeds[1:]:
            same = True
            for name in ("ledger", "mass"):
                for d in range(days):
                    a = _rows(root / f"seed{s0}" / name / f"day_{d:04d}_rows.json")
                    b = _rows(root / f"seed{s}" / name / f"day_{d:04d}_rows.json")
                    ja = json.loads((root / f"seed{s0}" / name / f"day_{d:04d}.json").read_text())
                    jb = json.loads((root / f"seed{s}" / name / f"day_{d:04d}.json").read_text())
                    if sorted(map(_row_key, a)) != sorted(map(_row_key, b)) or ja["survival"] != jb["survival"]:
                        same = False
            out["deterministic"][f"{s0}~{s}"] = same
    out["class_groups"] = {c: class_group(c) for c in ("RET", "ONE", "NOISE", "LIE1", "LIEREP", "HUMAN")}
    return out
